"""Sonata (Wu et al., CVPR 2025) as an OpenPCDet 3D encoder: PTv3 pretrained by self-distillation
(no labels) on ~140k point clouds, mostly indoor scans (docs/HEAD3D_PLAN.md, pretrained section). Vendored model: ./sonata.

The released model is an encoder only (5 stages, output at stride 16). Every token gets back the
features of every stage it belongs to (stride 1, 2, 4, 8, 16 concatenated: 48+96+192+384+512 = 1232
channels, the "hypercolumn" Sonata's own demos use), then one new Linear + BN + GELU brings that to
OUT_CHANNELS for the head. That projection is the only new layer in front of the head.

Input: 2 cm point tokens (VoxelMeanVFE TOKEN_SIZE [0.02, 0.02, 0.02], NORMALIZE_XYZ False), as Sonata's
GridSample(0.02). Sonata takes 9 numbers per point: coord (3, per frame shifted so x/y are centred and
z starts at 0, Sonata's CenterShift), color (3, in [0, 1]) and normal (3). Sonar has no color or normals:
color = intensity repeated 3 times (already in [0, 1]), normal = 0. That keeps the pretrained first
layer; the price is a domain gap (indoor RGB-D vs sonar), which is exactly what this run measures.

Config keys:
    PRETRAINED: path to sonata.pth (absolute, or relative to the repo's pretrained/). The network
                is built from the checkpoint's own 'config', so this file is needed even for LOAD_WEIGHTS False.
    LOAD_WEIGHTS: True = fine-tune the released weights; False = same network, random init (baseline)
    OUT_CHANNELS: 128     ENC_PATCH_SIZE: override the patch size (Sonata's README: lower it if out of memory)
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
        from .sonata import PointTransformerV3                 # needs spconv + torch_scatter + addict
        log = logging.getLogger(__name__)
        self.model_cfg = model_cfg
        assert input_channels == 4, 'expects (x, y, z, intensity) tokens'
        path = resolve(model_cfg.PRETRAINED)
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        cfg = dict(ckpt['config'])
        cfg.update(enable_flash=False, upcast_attention=True, upcast_softmax=True,
                   enc_mode=True, traceable=True, freeze_encoder=False, mask_token=False)
        if model_cfg.get('ENC_PATCH_SIZE', None):
            cfg['enc_patch_size'] = tuple(model_cfg.ENC_PATCH_SIZE)
        if model_cfg.get('DROP_PATH', None) is not None:
            cfg['drop_path'] = model_cfg.DROP_PATH
        assert cfg['in_channels'] == 9, cfg['in_channels']
        self.sonata = PointTransformerV3(**cfg)
        if model_cfg.get('LOAD_WEIGHTS', True):
            sd = {k: v for k, v in ckpt['state_dict'].items() if not k.startswith('embedding.mask_token')}
            sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
            missing, unexpected = self.sonata.load_state_dict(sd, strict=False)
            msg = f'Sonata: loaded {len(sd) - len(unexpected)} tensors from {path}; missing {missing}; unexpected {unexpected}'
            assert not missing and not unexpected, msg
        else:
            msg = f'Sonata: architecture from {path}, weights NOT loaded (random init)'
        log.info(msg)
        print(msg)
        print('Sonata config:', cfg)

        self.register_buffer('pc_min', torch.tensor(point_cloud_range[:3], dtype=torch.float32), persistent=False)
        hyper = sum(cfg['enc_channels'])
        out = int(model_cfg.get('OUT_CHANNELS', 128))
        self.proj = nn.Sequential(nn.Linear(hyper, out, bias=False), nn.BatchNorm1d(out), nn.GELU())
        self.num_point_features = out

    def forward(self, batch_dict):
        feats = batch_dict['voxel_features']                  # (N, 4): x, y, z in metres, intensity
        coords = batch_dict['voxel_coords'].long()            # (batch, z, y, x) on the 2 cm token grid
        tok = batch_dict.get('token_voxel_size')
        assert tok is not None, 'Sonata expects point tokens (VoxelMeanVFE TOKEN_SIZE)'
        order = torch.argsort(coords[:, 0], stable=True)
        cs, f = coords[order], feats[order]
        grid_coord = cs[:, [3, 2, 1]].int()
        coord = (grid_coord.float() + 0.5) * tok + self.pc_min

        xyz = f[:, :3].clone()                                 # Sonata's CenterShift(apply_z=True), per frame
        for b in torch.unique(cs[:, 0]):
            m = cs[:, 0] == b
            lo, hi = xyz[m].min(0).values, xyz[m].max(0).values
            xyz[m] -= torch.stack([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        inten = f[:, 3:4]
        feat = torch.cat([xyz, inten.expand(-1, 3), torch.zeros_like(xyz)], 1)

        point = self.sonata({'feat': feat, 'coord': coord, 'grid_coord': grid_coord, 'batch': cs[:, 0]})
        while 'pooling_parent' in point.keys():                 # hypercolumn: stride 16 -> 1
            parent = point.pop('pooling_parent')
            inverse = point.pop('pooling_inverse')
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        assert point.feat.shape[0] == feats.shape[0], 'Sonata did not return one feature per input token'
        y = self.proj(point.feat)
        out = torch.empty_like(y)
        out[order] = y
        batch_dict['voxel_features'] = out
        return batch_dict
