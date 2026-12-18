"""CenterPoint head on the 3D voxel grid (docs/HEAD3D_PLAN.md).

OpenPCDet's CenterHead works on a 2D bird's-eye-view map, so height must first be collapsed into
channels. This head keeps the grid 3D (Z = 10 cells of 0.5 m) and finds divers as peaks in a 3D
heatmap, so the pipeline is just  points -> voxel tokens -> transformer encoder -> this head.

    input   spatial_features_3d (B, C, Z, Y, X) from VoxelToGrid3D
    shared  Conv3d 3^3 C -> SHARED_CONV_CHANNEL, BN, ReLU
    heads   (NUM_CONV - 1) x [Conv3d 3^3, BN, ReLU], then Conv3d 3^3 -> out, one per output:
              hm      num_class   3D centre heatmap (sigmoid)
              center  3           offset of the box centre inside its voxel (x, y, z), in voxels
              dim     3           log of box size (dx, dy, dz) in metres
              rot     2           (cos, sin) of yaw

Targets (as CenterPoint, plus z):
    - each box centre falls in voxel (i, j, k); a 3D Gaussian peaking at 1 there is drawn in
      the heatmap (element-wise max where boxes overlap)
    - Gaussian radius in x/y: CenterPoint's gaussian_radius on the box footprint,
      at least MIN_RADIUS cells. In z: the same radius in metres converted to z cells,
      at least MIN_RADIUS_Z (z cells are 5x taller than x/y cells)
    - regression targets at the centre voxel only: offset (3), log size (3), cos, sin
Loss: CenterNet focal loss on the heatmap + L1 on the regression (code_weights per number),
      as OpenPCDet's CenterHead.
Decoding: sigmoid heatmap, keep 3D local maxima (3^3 max pool), top MAX_OBJ_PER_SAMPLE peaks
      above SCORE_THRESH, read the regression there, then the usual rotated NMS.

SO3: True (with DATA_CONFIG.SO3_BOXES: True) predicts the diver's real tilted box instead of the
upright yaw-only box around it. Only the regression changes; heatmap, centre and NMS are the same:
    dim     log of (length, width, height) along the body axes ex, ey, ez
    rot     6 numbers: ez (feet -> head), then ex (chest normal). Decoded by Gram-Schmidt, ez first:
            b3 = ez / |ez|, b1 = ex made perpendicular to b3 and normalised, b2 = b3 x b1
    loss    L1 as before. Turning the box 180 deg about ez gives the same box, and the scorer counts
            both as correct, so ex is compared with the nearer of +ex and -ex
    output  pred_boxes (N, 19): enclosing yaw box (7, used by NMS) | l, w, h | R = [ex ey ez] row-major

Config keys: as CenterHead (SHARED_CONV_CHANNEL, NUM_HM_CONV, SEPARATE_HEAD_CFG, TARGET_ASSIGNER_CONFIG,
             LOSS_CONFIG, POST_PROCESSING) plus TARGET_ASSIGNER_CONFIG.MIN_RADIUS_Z (1) and
             HM_INIT_BIAS (-4.6: initial heatmap probability 0.01; CenterPoint's 2D value is -2.19).
             FEATURE_MAP_STRIDE must be 1 (the grid is never downsampled).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import kaiming_normal_

from ..model_utils import centernet_utils, model_nms_utils
from ...utils import loss_utils


class SeparateHead3D(nn.Module):
    def __init__(self, cin, head_dict, init_bias=-2.19, use_bias=False):
        super().__init__()
        self.head_dict = head_dict
        for name, cfg in head_dict.items():
            layers = []
            for _ in range(cfg['num_conv'] - 1):
                layers += [nn.Conv3d(cin, cin, 3, padding=1, bias=use_bias), nn.BatchNorm3d(cin), nn.ReLU()]
            layers.append(nn.Conv3d(cin, cfg['out_channels'], 3, padding=1, bias=True))
            fc = nn.Sequential(*layers)
            if name == 'hm':
                fc[-1].bias.data.fill_(init_bias)
            else:
                for m in fc.modules():
                    if isinstance(m, nn.Conv3d):
                        kaiming_normal_(m.weight.data)
                        if m.bias is not None:
                            nn.init.constant_(m.bias, 0)
            setattr(self, name, fc)

    def forward(self, x):
        return {name: getattr(self, name)(x) for name in self.head_dict}


def gaussian_3d(radius, device):
    """(2rz+1, 2ry+1, 2rx+1) Gaussian with peak 1, sigma = diameter / 6 per axis (as CenterPoint)."""
    axes = []
    for r in radius:                                               # (rz, ry, rx)
        d = 2 * r + 1
        t = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        axes.append(torch.exp(-t ** 2 / (2 * (d / 6.0) ** 2)))
    g = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    g[g < torch.finfo(g.dtype).eps * g.max()] = 0
    return g


def draw_gaussian_3d(heatmap, centre, radius):
    """heatmap (Z, Y, X); centre (k, j, i) integer voxel; radius (rz, ry, rx). In place, element-wise max."""
    Z, Y, X = heatmap.shape
    g = gaussian_3d(radius, heatmap.device)
    lo = [min(c, r) for c, r in zip(centre, radius)]
    hi = [min(n - c, r + 1) for c, n, r in zip(centre, (Z, Y, X), radius)]
    (k, j, i), (rz, ry, rx) = centre, radius
    region = heatmap[k - lo[0]:k + hi[0], j - lo[1]:j + hi[1], i - lo[2]:i + hi[2]]
    patch = g[rz - lo[0]:rz + hi[0], ry - lo[1]:ry + hi[1], rx - lo[2]:rx + hi[2]]
    if min(region.shape) > 0:
        torch.max(region, patch, out=region)
    return heatmap


def gather_5d(feat, ind):
    """feat (B, C, Z, Y, X), ind (B, M) into flattened Z*Y*X -> (B, M, C)."""
    B, C = feat.shape[:2]
    f = feat.view(B, C, -1).permute(0, 2, 1)
    return f.gather(1, ind[:, :, None].expand(-1, -1, C))


def rot6d_to_matrix(a):
    """(..., 6) = raw ez, raw ex -> rotation matrix (..., 3, 3) with columns ex, ey, ez."""
    ez = F.normalize(a[..., :3], dim=-1, eps=1e-6)
    ex = a[..., 3:] - (a[..., 3:] * ez).sum(-1, keepdim=True) * ez
    ex = F.normalize(ex, dim=-1, eps=1e-6)
    return torch.stack([ex, torch.cross(ez, ex, dim=-1), ez], -1)


def enclosing_yaw_boxes(center, lwh, R):
    """Upright box around each tilted box, as diver3d_utils.so3_to_yaw_box: (..., 7)."""
    s = torch.tensor([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)],
                     dtype=lwh.dtype, device=lwh.device)
    rel = (s * lwh[..., None, :]) @ R.transpose(-1, -2)            # (..., 8, 3) corners around the centre
    xx, yy, xy = (rel[..., 0] ** 2).sum(-1), (rel[..., 1] ** 2).sum(-1), (rel[..., 0] * rel[..., 1]).sum(-1)
    yaw = 0.5 * torch.atan2(2 * xy, xx - yy)                       # main horizontal direction of the corners
    c, n = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    u, v = rel[..., 0] * c + rel[..., 1] * n, -rel[..., 0] * n + rel[..., 1] * c
    half = torch.stack([u.amax(-1), v.amax(-1), rel[..., 2].amax(-1)], -1)     # symmetric about the centre
    return torch.cat([center, 2 * half, yaw[..., None]], -1)


class CenterHead3D(nn.Module):
    def __init__(self, model_cfg, input_channels, num_class, class_names, grid_size, point_cloud_range, voxel_size,
                 predict_boxes_when_training=False, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_class = num_class
        self.class_names = class_names
        self.grid = [int(v) for v in grid_size]                    # (nx, ny, nz)
        self.pc_range = [float(v) for v in point_cloud_range]
        self.voxel_size = [float(v) for v in voxel_size]
        tcfg = model_cfg.TARGET_ASSIGNER_CONFIG
        assert tcfg.get('FEATURE_MAP_STRIDE', 1) == 1, 'CenterHead3D works on the full-resolution grid'
        assert not predict_boxes_when_training, 'no second stage for CenterHead3D'

        c = model_cfg.SHARED_CONV_CHANNEL
        use_bias = model_cfg.get('USE_BIAS_BEFORE_NORM', False)
        self.shared_conv = nn.Sequential(nn.Conv3d(input_channels, c, 3, padding=1, bias=use_bias),
                                         nn.BatchNorm3d(c), nn.ReLU())
        self.head_order = list(model_cfg.SEPARATE_HEAD_CFG.HEAD_ORDER)
        assert self.head_order == ['center', 'dim', 'rot'], self.head_order
        head_dict = copy.deepcopy(model_cfg.SEPARATE_HEAD_CFG.HEAD_DICT)
        self.so3 = bool(model_cfg.get('SO3', False))
        self.code_size = 12 if self.so3 else 8                     # offset 3, log size 3, rotation 6 or 2
        assert head_dict['rot']['out_channels'] == self.code_size - 6, 'rot: 6 channels with SO3, else 2'
        assert len(model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['code_weights']) == self.code_size
        head_dict['hm'] = dict(out_channels=num_class, num_conv=model_cfg.NUM_HM_CONV)
        # heatmap prior: CenterPoint's -2.19 (p = 0.1 everywhere) is for 2D maps. The 3D grid has ~40x more
        # cells than the old 60 x 50 BEV map, so p = 0.1 makes the negative focal loss start ~40x larger and
        # swamp the first steps; -4.6 (p = 0.01) starts it near the 2D head's level.
        self.head = SeparateHead3D(c, head_dict, init_bias=model_cfg.get('HM_INIT_BIAS', -4.6), use_bias=use_bias)
        self.hm_loss_func = loss_utils.FocalLossCenterNet()
        self.forward_ret_dict = {}

    # ---------------------------------------------------------------- targets
    def assign_targets(self, gt_boxes):
        """gt_boxes (B, M, 8): x, y, z, dx, dy, dz, yaw, class (1-based; 0 rows are padding).
        SO3: (B, M, 19): the same 7, 2 unused, l, w, h, ez (3), ex (3), class."""
        assert gt_boxes.shape[-1] == (19 if self.so3 else 8), \
            f'DENSE_HEAD.SO3 and DATA_CONFIG.SO3_BOXES must match (gt_boxes has {gt_boxes.shape[-1]} columns)'
        tcfg = self.model_cfg.TARGET_ASSIGNER_CONFIG
        nx, ny, nz = self.grid
        vx, vy, vz = self.voxel_size
        x0, y0, z0 = self.pc_range[:3]
        M = tcfg.NUM_MAX_OBJS
        B = gt_boxes.shape[0]
        gt = gt_boxes.detach().cpu().float()
        heat = torch.zeros(B, self.num_class, nz, ny, nx)
        boxes = torch.zeros(B, M, self.code_size)
        inds = torch.zeros(B, M, dtype=torch.long)
        masks = torch.zeros(B, M, dtype=torch.long)
        for b in range(B):
            g = gt[b]
            g = g[(g[:, 3] > 0) & (g[:, 4] > 0) & (g[:, 5] > 0)]
            for m in range(min(M, g.shape[0])):
                row = g[m].tolist()
                (x, y, z, dx, dy, dz, yaw), cls = row[:7], row[-1]
                cx = min(max((x - x0) / vx, 0.0), nx - 0.5)
                cy = min(max((y - y0) / vy, 0.0), ny - 0.5)
                cz = min(max((z - z0) / vz, 0.0), nz - 0.5)
                i, j, k = int(cx), int(cy), int(cz)
                r = centernet_utils.gaussian_radius(torch.tensor([dx / vx]), torch.tensor([dy / vy]),
                                                    min_overlap=tcfg.GAUSSIAN_OVERLAP)
                rxy = max(int(r.item()), tcfg.MIN_RADIUS)
                rz = max(int(rxy * vx / vz), tcfg.get('MIN_RADIUS_Z', 1))
                draw_gaussian_3d(heat[b, int(cls) - 1], (k, j, i), (rz, rxy, rxy))
                inds[b, m] = (k * ny + j) * nx + i
                masks[b, m] = 1
                size, rot = (row[9:12], row[12:18]) if self.so3 else ((dx, dy, dz), (np.cos(yaw), np.sin(yaw)))
                boxes[b, m] = torch.tensor([cx - i, cy - j, cz - k, *np.log(size), *rot])
        dev = gt_boxes.device
        return {'heatmap': heat.to(dev), 'boxes': boxes.to(dev), 'inds': inds.to(dev), 'masks': masks.to(dev)}

    # ---------------------------------------------------------------- loss
    def get_loss(self):
        p, t = self.forward_ret_dict['pred'], self.forward_ret_dict['target']
        w = self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS
        hm = torch.clamp(p['hm'].float().sigmoid(), min=1e-4, max=1 - 1e-4)
        hm_loss = self.hm_loss_func(hm, t['heatmap']) * w['cls_weight']
        pred = torch.cat([p[n] for n in self.head_order], 1).float()     # (B, code_size, Z, Y, X)
        pred, gt = gather_5d(pred, t['inds']), t['boxes']
        if self.so3:                                                # ex or -ex, whichever is nearer
            ex, px = gt[..., 9:12], pred[..., 9:12].detach()
            flip = (px + ex).abs().sum(-1, keepdim=True) < (px - ex).abs().sum(-1, keepdim=True)
            gt = torch.cat([gt[..., :9], torch.where(flip, -ex, ex)], -1)
        reg = loss_utils._reg_loss(pred, gt, t['masks'])            # (code_size,)
        loc_loss = (reg * reg.new_tensor(w['code_weights'])).sum() * w['loc_weight']
        loss = hm_loss + loc_loss
        tb = {'hm_loss_head_0': hm_loss.item(), 'loc_loss_head_0': loc_loss.item(), 'rpn_loss': loss.item()}
        return loss, tb

    # ---------------------------------------------------------------- decoding
    @torch.no_grad()
    def generate_predicted_boxes(self, batch_size, p):
        pcfg = self.model_cfg.POST_PROCESSING
        nx, ny, nz = self.grid
        vx, vy, vz = self.voxel_size
        x0, y0, z0 = self.pc_range[:3]
        hm = p['hm'].float().sigmoid()                              # (B, K, Z, Y, X)
        hm = hm * (F.max_pool3d(hm, 3, stride=1, padding=1) == hm)  # 3D local maxima only
        B, K = hm.shape[:2]
        n = min(pcfg.MAX_OBJ_PER_SAMPLE, hm[0].numel())
        scores, idx = hm.view(B, -1).topk(n)
        cls = idx // (nz * ny * nx)
        cell = idx % (nz * ny * nx)
        i, j, k = cell % nx, (cell // nx) % ny, cell // (nx * ny)
        off = gather_5d(p['center'].float(), cell)
        dim = gather_5d(p['dim'].float(), cell).exp()
        rot = gather_5d(p['rot'].float(), cell)
        x = (i + off[..., 0]) * vx + x0
        y = (j + off[..., 1]) * vy + y0
        z = (k + off[..., 2]) * vz + z0
        if self.so3:
            centre, R = torch.stack([x, y, z], -1), rot6d_to_matrix(rot)
            box = torch.cat([enclosing_yaw_boxes(centre, dim, R), dim, R.flatten(-2)], -1)     # (B, n, 19)
        else:
            yaw = torch.atan2(rot[..., 1], rot[..., 0])
            box = torch.cat([x[..., None], y[..., None], z[..., None], dim, yaw[..., None]], -1)   # (B, n, 7)

        lim = box.new_tensor(pcfg.POST_CENTER_LIMIT_RANGE)
        keep = (box[..., :3] >= lim[:3]).all(-1) & (box[..., :3] <= lim[3:]).all(-1) & (scores > pcfg.SCORE_THRESH)
        out = []
        for b in range(batch_size):
            bx, sc, lb = box[b, keep[b]], scores[b, keep[b]], cls[b, keep[b]]
            sel, sel_scores = model_nms_utils.class_agnostic_nms(box_scores=sc, box_preds=bx,
                                                                 nms_config=pcfg.NMS_CONFIG, score_thresh=None)
            out.append({'pred_boxes': bx[sel], 'pred_scores': sel_scores, 'pred_labels': lb[sel] + 1})
        return out

    def forward(self, data_dict):
        x = self.shared_conv(data_dict['spatial_features_3d'])
        pred = self.head(x)
        self.forward_ret_dict['pred'] = pred
        if self.training:
            self.forward_ret_dict['target'] = self.assign_targets(data_dict['gt_boxes'])
        else:
            data_dict['final_box_dicts'] = self.generate_predicted_boxes(data_dict['batch_size'], pred)
        return data_dict
