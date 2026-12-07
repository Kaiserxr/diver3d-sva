"""LitePT (Yue et al., CVPR 2026) as an OpenPCDet 3D encoder, optionally starting from released weights
(docs/HEAD3D_PLAN.md, pretrained section).

LitePT = PTv3's U-Net with convolution in the early, high-resolution stages and PTv3-style patch
attention with PointROPE in the late stages (the full version of what h3d_hybrid_rope does in one scale).
Vendored model: ./litept (MIT); see litept/model.py for the small changes (flash-attn optional).

Input: point tokens from VoxelMeanVFE with TOKEN_SIZE [0.05, 0.05, 0.05] and NORMALIZE_XYZ False, i.e.
exactly what the released nuScenes model was trained on: per 5 cm cell, (x, y, z) in metres in the sensor
frame + intensity in [0, 1] (nuScenes "strength" / 255). Output: one feature per token (dec_channels[0]),
same tokens, same order; VoxelToGrid3D max-pools them onto the head grid.

Config keys: the LitePT constructor arguments in upper case (IN_CHANNELS, ORDER, STRIDE, ENC_DEPTHS,
ENC_CHANNELS, ENC_NUM_HEAD, ENC_PATCH_SIZE, ENC_CONV, ENC_ATTN, ENC_ROPE_FREQ, DEC_DEPTHS, DEC_CHANNELS,
DEC_NUM_HEAD, DEC_PATCH_SIZE, DEC_CONV, DEC_ATTN, DEC_ROPE_FREQ, MLP_RATIO, DROP_PATH, SHUFFLE_ORDERS);
defaults = LitePT-S as released for nuScenes semantic segmentation.
    PRETRAINED: path to a released checkpoint (model_best.pth), or empty = train from scratch. Absolute,
                or relative to the repo's pretrained/ folder (scripts/get_pretrained.sh downloads there).
                Only the backbone is loaded (keys 'module.backbone.*'); the segmentation head is not used.
"""
import logging
import os
from collections import OrderedDict

import torch
import torch.nn as nn

LITEPT_S = dict(
    IN_CHANNELS=4, ORDER=['z', 'z-trans', 'hilbert', 'hilbert-trans'], STRIDE=[2, 2, 2, 2],
    ENC_DEPTHS=[2, 2, 2, 6, 2], ENC_CHANNELS=[36, 72, 144, 252, 504], ENC_NUM_HEAD=[2, 4, 8, 14, 28],
    ENC_PATCH_SIZE=[1024] * 5, ENC_CONV=[True, True, True, False, False], ENC_ATTN=[False, False, False, True, True],
    ENC_ROPE_FREQ=[100.0] * 5, DEC_DEPTHS=[0, 0, 0, 0], DEC_CHANNELS=[72, 72, 144, 252], DEC_NUM_HEAD=[4, 4, 8, 14],
    DEC_PATCH_SIZE=[1024] * 4, DEC_CONV=[False] * 4, DEC_ATTN=[False] * 4, DEC_ROPE_FREQ=[100.0] * 4,
    MLP_RATIO=4, DROP_PATH=0.3, SHUFFLE_ORDERS=True)

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), *(['..'] * 4)))


def resolve(path):
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(REPO, 'pretrained', path)


class LitePTBackbone(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, voxel_size, point_cloud_range, **kwargs):
        super().__init__()
        from .litept.model import LitePT                      # needs spconv + torch_scatter + addict
        self.model_cfg = model_cfg
        c = {k: model_cfg.get(k, v) for k, v in LITEPT_S.items()}
        assert c['IN_CHANNELS'] == input_channels, (c['IN_CHANNELS'], input_channels)
        self.register_buffer('pc_min', torch.tensor(point_cloud_range[:3], dtype=torch.float32), persistent=False)
        self.litept = LitePT(
            in_channels=c['IN_CHANNELS'], order=tuple(c['ORDER']), stride=tuple(c['STRIDE']),
            enc_depths=tuple(c['ENC_DEPTHS']), enc_channels=tuple(c['ENC_CHANNELS']),
            enc_num_head=tuple(c['ENC_NUM_HEAD']), enc_patch_size=tuple(c['ENC_PATCH_SIZE']),
            enc_conv=tuple(c['ENC_CONV']), enc_attn=tuple(c['ENC_ATTN']), enc_rope_freq=tuple(c['ENC_ROPE_FREQ']),
            dec_depths=tuple(c['DEC_DEPTHS']), dec_channels=tuple(c['DEC_CHANNELS']),
            dec_num_head=tuple(c['DEC_NUM_HEAD']), dec_patch_size=tuple(c['DEC_PATCH_SIZE']),
            dec_conv=tuple(c['DEC_CONV']), dec_attn=tuple(c['DEC_ATTN']), dec_rope_freq=tuple(c['DEC_ROPE_FREQ']),
            mlp_ratio=c['MLP_RATIO'], drop_path=c['DROP_PATH'], shuffle_orders=c['SHUFFLE_ORDERS'], enc_mode=False)
        self.num_point_features = c['DEC_CHANNELS'][0]
        if model_cfg.get('PRETRAINED', ''):
            self.load_pretrained(resolve(model_cfg.PRETRAINED))

    def load_pretrained(self, path):
        log = logging.getLogger(__name__)
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=True)
        except Exception:                                      # Pointcept saves a few non-tensor objects too
            log.warning('LitePT: weights_only load failed, loading %s as a full pickle', path)
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
        sd = ckpt.get('state_dict', ckpt)
        prefix = 'module.backbone.'
        weights = OrderedDict((k[len(prefix):], v) for k, v in sd.items() if k.startswith(prefix))
        assert weights, f'no {prefix}* keys in {path}'
        missing, unexpected = self.litept.load_state_dict(weights, strict=False)
        msg = f'LitePT: loaded {len(weights) - len(unexpected)} tensors from {path}; missing {missing}; unexpected {unexpected}'
        log.info(msg)
        print(msg)
        assert not missing and not unexpected, 'pretrained LitePT does not match this configuration'

    def forward(self, batch_dict):
        feats = batch_dict['voxel_features']
        coords = batch_dict['voxel_coords'].long()            # (batch, z, y, x) on the token grid
        tok = batch_dict.get('token_voxel_size')
        assert tok is not None, 'LitePT expects point tokens (VoxelMeanVFE TOKEN_SIZE)'
        order = torch.argsort(coords[:, 0], stable=True)       # Pointcept wants points grouped by frame
        cs = coords[order]
        grid_coord = cs[:, [3, 2, 1]].int()                    # (x, y, z)
        point = self.litept({
            'feat': feats[order],
            'grid_coord': grid_coord,
            'coord': (grid_coord.float() + 0.5) * tok + self.pc_min,   # cell centres, metres
            'grid_size': float(tok[0]),
            'batch': cs[:, 0],
        })
        assert point.feat.shape[0] == feats.shape[0], 'LitePT did not return one feature per input token'
        out = torch.empty((feats.shape[0], point.feat.shape[1]), dtype=point.feat.dtype, device=point.feat.device)
        out[order] = point.feat
        batch_dict['voxel_features'] = out
        return batch_dict
