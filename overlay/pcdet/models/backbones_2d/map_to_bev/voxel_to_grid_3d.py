"""Encoder output -> dense 3D feature grid for CenterHead3D (docs/HEAD3D_PLAN.md).

No height collapse and no BEV: the grid keeps all Z = 10 height cells. This step has no
parameters; it only puts each voxel's feature at its (z, y, x) cell, zeros where empty, so every
encoder (sparse or dense) hands the head the same (B, C, Z, Y, X) tensor.

It lives in map_to_bev only because that is OpenPCDet's slot between the 3D encoder and the head.

Reads, in this order:
    spatial_features_3d     (B, C, Z, Y, X) from dense encoders (DenseMixerMiddle with KEEP_HEIGHT)
    encoded_spconv_tensor   sparse conv / hybrid encoders (SonarSparseMiddle, SonarHybridMiddle)
    voxel_features + token_head_coords   point tokens (PTv3 on points): element-wise max over the
                            tokens that fall in each head cell (no parameters)
    voxel_features + voxel_coords   per-voxel transformers (DSVT, SST, PTv3)
Writes spatial_features_3d. Encoders must not have downsampled the grid (asserted).

Config keys: NUM_FEATURES: C, the encoder's output channels
"""
import torch.nn as nn


class VoxelToGrid3D(nn.Module):
    def __init__(self, model_cfg, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.shape = tuple(int(v) for v in grid_size[::-1])       # (Z, Y, X)
        self.num_bev_features = model_cfg.NUM_FEATURES             # name OpenPCDet uses for the head's input

    def forward(self, batch_dict, **kwargs):
        if 'spatial_features_3d' in batch_dict:
            grid = batch_dict['spatial_features_3d']
            assert tuple(grid.shape[2:]) == self.shape, (grid.shape, self.shape)
        else:
            if 'encoded_spconv_tensor' in batch_dict:
                t = batch_dict['encoded_spconv_tensor']
                assert tuple(t.spatial_shape) == self.shape, (t.spatial_shape, self.shape)
                feats, coords = t.features, t.indices.long()
            elif 'token_head_coords' in batch_dict:                # point tokens: several per head cell
                feats, coords = batch_dict['voxel_features'], batch_dict['token_head_coords'].long()
            else:
                feats, coords = batch_dict['voxel_features'], batch_dict['voxel_coords'].long()
            Z, Y, X = self.shape
            assert coords.shape[0] == 0 or coords[:, 1].max() < Z and coords[:, 2].max() < Y and coords[:, 3].max() < X, 'grid was downsampled'
            B = batch_dict['batch_size']
            flat = ((coords[:, 0] * Z + coords[:, 1]) * Y + coords[:, 2]) * X + coords[:, 3]
            grid = feats.new_zeros(B * Z * Y * X, feats.shape[1])
            if 'token_head_coords' in batch_dict:                 # element-wise max over a cell's tokens
                grid = grid.scatter_reduce(0, flat[:, None].expand_as(feats), feats, reduce='amax', include_self=False)
            else:
                grid[flat] = feats
            grid = grid.view(B, Z, Y, X, -1).permute(0, 4, 1, 2, 3).contiguous()
        assert grid.shape[1] == self.num_bev_features, (grid.shape, self.num_bev_features)
        batch_dict['spatial_features_3d'] = grid.float()
        return batch_dict
