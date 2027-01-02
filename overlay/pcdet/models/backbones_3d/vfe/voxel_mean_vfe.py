"""Points -> voxel tokens with no learned point encoder (docs/HEAD3D_PLAN.md).

Replaces DynamicVoxelVFE (a VoxelNet-style PointNet per voxel, 2 x 128-channel layers). That was a
second learned encoder in front of the transformer, so the transformer was not the main encoder.
Here each voxel's token is just the mean of its points' features, as in ViT, where a patch is
flattened and linearly embedded:

    token = mean over the voxel's points of (x, y, z, intensity)       4 numbers, no parameters
            x, y, z rescaled to [-1, 1] over POINT_CLOUD_RANGE (NORMALIZE_XYZ)
    [EMBED_DIM > 0]  token = Linear(4 -> EMBED_DIM)                    the "patch embedding"

EMBED_DIM is 0 (no linear layer) for encoders that already start with their own input layer
(sparse conv / dense stem conv / SST input_proj / PTv3 embedding). DSVT has none (it expects
d_model channels in), so its configs set EMBED_DIM: 128. Every encoder therefore gets exactly one
linear map from the 4 raw numbers to its width before its first mixing layer.

Voxels are built on the GPU from batch_dict['points'] (batch, x, y, z, intensity); points outside
the grid are dropped. Output: voxel_features (N, C), voxel_coords (N, 4) as (batch, z, y, x).

Point tokens (TOKEN_SIZE, e.g. [0.01, 0.01, 0.01]): for encoders built for raw points (PTv3). Tokens
are made on this much finer grid instead of the head's 0.1 x 0.1 x 0.5 m voxels; at 1 cm, 98.9 % of
Diver3D points keep a token of their own (measured on 400 frames: ~6,100 points -> ~6,000 tokens per
frame, vs ~1,600 voxels), so each point is a token. PTv3 still needs integer grid coordinates for its
space-filling-curve ordering; 1 cm is the closest it gets to "no grid". Also writes
token_head_coords (each token's cell on the head grid) and token_voxel_size.

Earlier frames (HISTORY_FRAMES: 5 = now + 4 earlier, with DATA_CONFIG.HISTORY): points then carry a frame index as 5th number. Tokens are
made from the current frame only, exactly as without history; all frames together become raw_grid for SonarHistory.

Config keys: NORMALIZE_XYZ (True), EMBED_DIM (0), TOKEN_SIZE (None = the head's voxel size), HISTORY_FRAMES (0)
"""
import torch
import torch.nn as nn

from .vfe_template import VFETemplate


class VoxelMeanVFE(VFETemplate):
    def __init__(self, model_cfg, num_point_features, voxel_size, grid_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.frames = int(model_cfg.get('HISTORY_FRAMES', 0))
        assert num_point_features == (5 if self.frames else 4) or not self.frames, 'HISTORY_FRAMES needs x, y, z, intensity, timestamp'
        self.num_point_features = 4 if self.frames else num_point_features
        self.normalize_xyz = bool(model_cfg.get('NORMALIZE_XYZ', True))
        self.embed_dim = int(model_cfg.get('EMBED_DIM', 0))
        self.register_buffer('voxel_size', torch.tensor(voxel_size, dtype=torch.float32), persistent=False)
        self.register_buffer('pc_min', torch.tensor(point_cloud_range[:3], dtype=torch.float32), persistent=False)
        self.register_buffer('pc_max', torch.tensor(point_cloud_range[3:6], dtype=torch.float32), persistent=False)
        self.register_buffer('grid', torch.tensor([int(g) for g in grid_size], dtype=torch.long), persistent=False)
        self.embed = nn.Linear(num_point_features, self.embed_dim) if self.embed_dim > 0 else None
        token = model_cfg.get('TOKEN_SIZE', None)
        self.point_tokens = token is not None
        if self.point_tokens:                                      # tokens on a finer grid than the head's
            t = torch.tensor(token, dtype=torch.float32)
            n = torch.round((self.pc_max - self.pc_min) / t).long()
            self.register_buffer('token_size', t, persistent=False)
            self.register_buffer('token_grid', n, persistent=False)

    def get_output_feature_dim(self):
        return self.embed_dim if self.embed_dim > 0 else self.num_point_features

    def forward(self, batch_dict, **kwargs):
        points = batch_dict['points']                              # (P, 1 + C): batch, x, y, z, ...
        if self.frames:
            from ...fusion.sonar_history import raw_cells
            batch_dict['raw_grid'] = raw_cells(points, self.pc_min, self.voxel_size, self.grid, batch_dict['batch_size'], self.frames)
            points = points[points[:, 5] == 0]                     # the encoder sees the current frame only
        feats = points[:, 1:1 + self.num_point_features].float()
        size, grid = (self.token_size, self.token_grid) if self.point_tokens else (self.voxel_size, self.grid)
        idx = torch.floor((feats[:, :3] - self.pc_min) / size).long()   # (x, y, z)
        keep = ((idx >= 0) & (idx < grid)).all(1)
        feats, idx, b = feats[keep], idx[keep], points[keep, 0].long()

        nx, ny, nz = (int(v) for v in grid)
        key = ((b * nz + idx[:, 2]) * ny + idx[:, 1]) * nx + idx[:, 0]
        uniq, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        if self.normalize_xyz:
            feats = feats.clone()
            feats[:, :3] = (feats[:, :3] - self.pc_min) / (self.pc_max - self.pc_min) * 2 - 1
        mean = feats.new_zeros(uniq.shape[0], feats.shape[1]).index_add_(0, inv, feats) / cnt[:, None].float()

        x = uniq % nx
        y = (uniq // nx) % ny
        z = (uniq // (nx * ny)) % nz
        bb = uniq // (nx * ny * nz)
        coords = torch.stack([bb, z, y, x], 1)
        batch_dict['voxel_features'] = self.embed(mean) if self.embed is not None else mean
        batch_dict['voxel_coords'] = coords.int()
        if self.point_tokens:
            # where each token sits on the head's grid (several tokens per head cell; VoxelToGrid3D max-pools)
            centre = (coords[:, [3, 2, 1]].float() + 0.5) * self.token_size          # metres from pc_min
            head = torch.minimum(torch.floor(centre / self.voxel_size).long(), self.grid - 1)
            batch_dict['token_voxel_size'] = self.token_size
            batch_dict['token_head_coords'] = torch.stack([bb, head[:, 2], head[:, 1], head[:, 0]], 1)
        return batch_dict
