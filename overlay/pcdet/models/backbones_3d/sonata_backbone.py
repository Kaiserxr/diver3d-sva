"""Pointcept's self-supervised PTv3 encoders as an OpenPCDet 3D encoder (docs/HEAD3D_PLAN.md, pretrained
section). MODEL picks the vendored network:
    sonata  Sonata (Wu et al., CVPR 2025), ./sonata: pretrained without labels on ~140k point clouds,
            mostly indoor scans.
    utonia  Utonia (Pointcept, 2026), ./utonia: Sonata's PTv3 + 3D RoPE on the coordinates, pretrained
            without labels on indoor scans, outdoor LiDAR and objects together.

Both release an encoder only (5 stages, output at stride 16). Every token gets back the features of
every stage it belongs to (stride 1, 2, 4, 8, 16 concatenated, the "hypercolumn" both projects' demos
use; e.g. 48+96+192+384+512 = 1232 channels for Sonata), then one new Linear + BN + GELU brings that
to OUT_CHANNELS for the head. That projection is the only new layer in front of the head.

Input: point tokens from VoxelMeanVFE (TOKEN_SIZE, NORMALIZE_XYZ False): per cell the mean x, y, z in
metres and intensity in [0, 1]. Both models take 9 numbers per point, coord (3) + color (3) + normal (3),
built here as each project's own inference transform does:
    coord   xyz * COORD_SCALE, then (CENTER_SHIFT) shifted per frame so x / y are centred and z starts at
            0. Sonata: scale 1, shift, 2 cm grid. Utonia's recipe for outdoor LiDAR: scale 0.2, no shift
            (sensor stays at the origin), 1 cm grid on the scaled coords = 5 cm in metres.
    color   COLOR 'intensity': intensity repeated 3 times (already in [0, 1]); 'zero': 0
    normal  0 (sonar has none; both projects say to use zeros when normals are missing)
The token grid must equal the model's grid in metres: TOKEN_SIZE = grid / COORD_SCALE.

Config keys:
    MODEL: sonata | utonia
    PRETRAINED: path to the released .pth (absolute, or relative to the repo's pretrained/). The network
                is built from the checkpoint's own 'config', so this file is needed even for LOAD_WEIGHTS False.
    LOAD_WEIGHTS: True = fine-tune the released weights; False = same network, random init (baseline)
    COORD_SCALE (1.0), CENTER_SHIFT (True), COLOR ('intensity'), OUT_CHANNELS (128)
    ENC_PATCH_SIZE: override the patch size (lower it if out of memory)
    DROP_PATH: override the checkpoint's stochastic depth
"""
import logging
import os

import torch
import torch.nn as nn

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), *(['..'] * 4)))


def resolve(path):
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(REPO, 'pretrained', path)


class SonataBackbone(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, voxel_size, point_cloud_range, **kwargs):
        super().__init__()
        log = logging.getLogger(__name__)
        self.model_cfg = model_cfg
        name = str(model_cfg.get('MODEL', 'sonata')).lower()
        if name == 'sonata':
            from .sonata import PointTransformerV3              # needs spconv + torch_scatter + addict
        elif name == 'utonia':
            from .utonia import PointTransformerV3
        else:
            raise ValueError(f'MODEL must be sonata or utonia, not {name}')
        assert input_channels == 4, 'expects (x, y, z, intensity) tokens'
        self.coord_scale = float(model_cfg.get('COORD_SCALE', 1.0))
        self.center_shift = bool(model_cfg.get('CENTER_SHIFT', True))
        self.color = str(model_cfg.get('COLOR', 'intensity'))
        assert self.color in ('intensity', 'zero'), self.color

        path = resolve(model_cfg.PRETRAINED)
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        cfg = dict(ckpt['config'])
        cfg.update(enable_flash=False, upcast_attention=True, upcast_softmax=True,
                   enc_mode=True, traceable=True, mask_token=False)
        if 'freeze_encoder' in cfg:
            cfg['freeze_encoder'] = False
        if model_cfg.get('ENC_PATCH_SIZE', None):
            cfg['enc_patch_size'] = tuple(model_cfg.ENC_PATCH_SIZE)
        if model_cfg.get('DROP_PATH', None) is not None:
            cfg['drop_path'] = model_cfg.DROP_PATH
        assert cfg['in_channels'] == 9, cfg['in_channels']
        self.sonata = PointTransformerV3(**cfg)          # attribute name kept from the first version: checkpoint keys
        if model_cfg.get('LOAD_WEIGHTS', True):
            sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in ckpt['state_dict'].items()}
            sd = {k: v for k, v in sd.items() if not k.startswith('embedding.mask_token')}
            missing, unexpected = self.sonata.load_state_dict(sd, strict=False)
            msg = f'{name}: loaded {len(sd) - len(unexpected)} tensors from {path}; missing {missing}; unexpected {unexpected}'
            assert not missing and not unexpected, msg
        else:
            msg = f'{name}: architecture from {path}, weights NOT loaded (random init)'
        n_par = sum(p.numel() for p in self.sonata.parameters())
        msg = f'{msg}; {n_par / 1e6:.1f}M params'
        log.info(msg)
        print(msg)
        print(f'{name} config:', cfg)

        hyper = sum(cfg['enc_channels'])
        out = int(model_cfg.get('OUT_CHANNELS', 128))
        self.proj = nn.Sequential(nn.Linear(hyper, out, bias=False), nn.BatchNorm1d(out), nn.GELU())
        self.num_point_features = out

    def forward(self, batch_dict):
        feats = batch_dict['voxel_features']                  # (N, 4): mean x, y, z in metres, intensity
        coords = batch_dict['voxel_coords'].long()            # (batch, z, y, x) on the token grid
        assert batch_dict.get('token_voxel_size') is not None, 'expects point tokens (VoxelMeanVFE TOKEN_SIZE)'
        order = torch.argsort(coords[:, 0], stable=True)
        cs, f = coords[order], feats[order]
        grid_coord = cs[:, [3, 2, 1]].int()                    # token cell = the model's grid cell

        xyz = f[:, :3] * self.coord_scale
        if self.center_shift:                                  # Sonata's CenterShift(apply_z=True), per frame
            xyz = xyz.clone()
            for b in torch.unique(cs[:, 0]):
                m = cs[:, 0] == b
                lo, hi = xyz[m].min(0).values, xyz[m].max(0).values
                xyz[m] -= torch.stack([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        color = f[:, 3:4].expand(-1, 3) if self.color == 'intensity' else torch.zeros_like(xyz)
        feat = torch.cat([xyz, color, torch.zeros_like(xyz)], 1)

        point = self.sonata({'feat': feat, 'coord': xyz, 'grid_coord': grid_coord, 'batch': cs[:, 0]})
        while 'pooling_parent' in point.keys():                 # hypercolumn: stride 16 -> 1
            parent = point.pop('pooling_parent')
            inverse = point.pop('pooling_inverse')
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        assert point.feat.shape[0] == feats.shape[0], 'encoder did not return one feature per input token'
        y = self.proj(point.feat)
        out = torch.empty_like(y)
        out[order] = y
        batch_dict['voxel_features'] = out
        return batch_dict
