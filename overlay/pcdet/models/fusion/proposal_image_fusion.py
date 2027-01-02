"""Second stage: every diver the sonar proposes looks at its own part of the photo (docs/FUSION.md).

    1. query     the box itself + its score, and with a live sonar model its feature at the box centre (128 numbers)
    2. window    the box projected into the photo with the calibration of its recording session, widened by MARGIN_PX
    3. look      cross-attention from the query to all DINOv3 patches. Patches far from the window count less
                 (soft Gaussian, as TransFusion's SMCA), so a wrong calibration shifts the focus but blinds nothing
    4. gate      one number in 0..1 per proposal and channel: how much of the photo to let in (as DinoRADE's adaptive
                 fusion / MoME's router). Starts nearly closed. Exactly 0 without a photo or outside its view
    5. refine    change of score, and small corrections of centre, size and rotation. Starts at zero: an untrained
                 fusion model gives exactly the sonar model's boxes and scores

The sonar model and DINOv3 are frozen; only this module learns. Only nn.Linear and nn.LayerNorm hold weights:
OpenPCDet's adam_onecycle silently skips a bare nn.Parameter (and nn.MultiheadAttention has one).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov3_encoder import DINOv3Encoder
from .geometry import boxes_to_photo, iou_3d


def mlp(cin, hidden, out):
    return nn.Sequential(nn.Linear(cin, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, out))


def rot6d_to_matrix(a):
    """raw ez, raw ex -> [ex ey ez], as CenterHead3D."""
    ez = F.normalize(a[..., :3], dim=-1, eps=1e-6)
    ex = F.normalize(a[..., 3:] - (a[..., 3:] * ez).sum(-1, keepdim=True) * ez, dim=-1, eps=1e-6)
    return torch.stack([ex, torch.cross(ez, ex, dim=-1), ez], -1)


class ProposalImageFusion(nn.Module):
    def __init__(self, model_cfg, input_channels, point_cloud_range):
        super().__init__()
        self.cfg = model_cfg
        d = self.dim = model_cfg.get('DIM', 128)
        self.heads = model_cfg.get('NUM_HEADS', 8)
        assert d % self.heads == 0
        self.max_prop = model_cfg.get('MAX_PROPOSALS', 50)
        self.margin = float(model_cfg.get('MARGIN_PX', 60))
        self.shift = tuple(model_cfg.get('SHIFT_PX', (0, 0)))    # test only: move every window, to imitate a bad calibration
        self.use_photo = bool(model_cfg.get('USE_PHOTO', True))  # False: the sonar-only control with the same refine head
        self.register_buffer('pc_range', torch.tensor(point_cloud_range, dtype=torch.float32), persistent=False)

        self.has_grid = input_channels > 0                       # False: ready-made boxes, no sonar features
        # Against memorising the 21 train scenes (first runs got worse every epoch):
        self.where = model_cfg.get('QUERY_POSITION', 'absolute')             # 'range': only how far the box is, and its rotation seen from the sonar
        self.noise = float(model_cfg.get('BOX_NOISE', 0.0))                  # training: the given boxes are shaken a little
        self.parts = list(model_cfg.get('CORRECT', ['score', 'box']))        # what the photo stage may change
        assert self.where in ('absolute', 'range') and self.parts and set(self.parts) <= {'score', 'box'}
        self.query = mlp(input_channels + (3 if self.where == 'absolute' else 1) + 3 + 9 + 1, d, d)
        self.drop = nn.Dropout(model_cfg.get('DROPOUT', 0.0))
        if self.use_photo:
            self.image_encoder = DINOv3Encoder(model_cfg.IMAGE_ENCODER)
            self.image_in = nn.Sequential(nn.Linear(self.image_encoder.dim, d), nn.LayerNorm(d))
            self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            # DIVER_MAP: WEIGHT > 0: also learn, for every patch, "is there a diver here?". Taught by ALL labelled divers projected into the
            # photo, also those the sonar missed. DINOv3 is a general model, so this is the only part that knows divers
            self.map_weight = float(model_cfg.get('DIVER_MAP', 0.0))
            self.diver_map = mlp(self.image_encoder.dim, 64, 1) if self.map_weight > 0 else None
            self.look_out = mlp(d + 2 * self.heads + (3 if self.map_weight > 0 else 0), d, d)        # + where each head looked, relative to the window
            self.gate = mlp(2 * d + 1, d, d)
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias, model_cfg.get('GATE_INIT', -2.0))      # sigmoid(-2) = 0.12
        self.refine = mlp(d, d, 1 + 3 + 3 + 6)                   # score | centre | log size | rotation
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('no_turn', torch.tensor([0., 0., 1., 1., 0., 0.]), persistent=False)
        self.ret = {}

    # ------------------------------------------------------------- 1. proposals -> queries
    def _pad(self, dicts, dev):
        n = max(1, min(self.max_prop, max(len(d['pred_scores']) for d in dicts)))
        box, score, valid = torch.zeros(len(dicts), n, 19, device=dev), torch.zeros(len(dicts), n, device=dev), \
            torch.zeros(len(dicts), n, dtype=torch.bool, device=dev)
        for b, d in enumerate(dicts):
            top = d['pred_scores'].argsort(descending=True)[:n]
            box[b, :len(top)], score[b, :len(top)], valid[b, :len(top)] = d['pred_boxes'][top].float(), d['pred_scores'][top].float(), True
        box[~valid] = box.new_tensor([0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1])      # harmless filler
        return box, score, valid

    @staticmethod
    def _seen_from_sonar(ctr, R):
        """Rotation relative to the line of sight: the same diver pose looks the same at every bearing."""
        a = torch.atan2(ctr[..., 1], ctr[..., 0])
        c, s, o, i = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
        return torch.stack([c, s, o, -s, c, o, o, o, i], -1).unflatten(-1, (3, 3)) @ R

    def _shake(self, box):
        """Centre by NOISE x size, size by NOISE, rotation by about NOISE rad per axis. The targets are made from the shaken boxes."""
        ctr, lwh, R = box[..., :3], box[..., 7:10], box[..., 10:19].unflatten(-1, (3, 3))
        n = lambda like: torch.randn_like(like) * self.noise
        turn = rot6d_to_matrix(n(ctr.new_zeros(*ctr.shape[:-1], 6)) + self.no_turn)
        return torch.cat([ctr + (R @ (n(ctr) * lwh)[..., None])[..., 0], box[..., 3:7], lwh * n(lwh).exp(), (R @ turn).flatten(-2)], -1)

    def _read_grid(self, grid, xyz):
        """grid (B, C, Z, Y, X), xyz (B, Q, 3) -> (B, Q, C), trilinear."""
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        g = (xyz - lo) / (hi - lo) * 2 - 1
        return F.grid_sample(grid, g[:, :, None, None], align_corners=False, padding_mode='border')[..., 0, 0].transpose(1, 2)

    # ------------------------------------------------------------- 2-3. window and attention
    def _look(self, q, feats, window, mirrored):
        B, Q, d = q.shape
        h, w = feats.shape[1:3]
        p = self.image_encoder.patch
        u = (torch.arange(w, device=q.device) + .5) * p
        v = (torch.arange(h, device=q.device) + .5) * p
        c = window[..., :2] + window.new_tensor(self.shift)
        half = window[..., 2:] + self.margin
        du = (u - c[..., :1]) / half[..., :1]                                       # (B, Q, w): 1 = edge of the window
        dv = (v - c[..., 1:]) / half[..., 1:]
        bias = -(dv[..., :, None] ** 2 + du[..., None, :] ** 2).flatten(2)          # (B, Q, hw)

        f = self.image_in(feats.flatten(1, 2))                                      # (B, hw, d)
        split = lambda t: t.view(B, -1, self.heads, d // self.heads).transpose(1, 2)
        att = split(self.q(q)) @ split(self.k(f)).transpose(-1, -2) / math.sqrt(d // self.heads)
        att = (att + bias[:, None]).softmax(-1)                                     # (B, heads, Q, hw)
        seen = (att @ split(self.v(f))).transpose(1, 2).reshape(B, Q, d)
        a = att.view(B, self.heads, Q, h, w)
        at_u = torch.einsum('bnqw,bqw->bqn', a.sum(3), du) * mirrored[:, None, None]     # mirrored scene: left = right
        at_v = torch.einsum('bnqh,bqh->bqn', a.sum(4), dv)
        extra = []
        if self.diver_map is not None:
            m = self.diver_map(feats.flatten(1, 2))[..., 0]                         # (B, hw) logits
            self.map_logits = m.view(B, h, w)
            m = m.detach()                                                          # only the labels teach the map
            in_window = (bias.exp() * m[:, None]).sum(-1) / bias.exp().sum(-1).clamp(min=1e-6)
            best = (m[:, None] + bias).amax(-1)
            extra = [torch.stack([in_window, best, in_window - m.mean(-1, keepdim=True)], -1) / 5]
        return self.look_out(torch.cat([seen, at_u, at_v, *extra], -1)), att

    # ------------------------------------------------------------- all
    def forward(self, batch_dict):
        dicts = batch_dict['final_box_dicts']
        box, score, valid = self._pad(dicts, self.pc_range.device)
        ctr, lwh, R = box[..., :3], box[..., 7:10], box[..., 10:19].unflatten(-1, (3, 3))
        if self.training and self.noise > 0:
            box = self._shake(box)
            ctr, lwh, R = box[..., :3], box[..., 7:10], box[..., 10:19].unflatten(-1, (3, 3))
        logit = torch.logit(score.clamp(1e-4, 1 - 1e-4))
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        sonar = [self._read_grid(batch_dict['spatial_features_3d'].float(), ctr)] if self.has_grid else []
        if self.where == 'range':
            place, turn = ctr.norm(dim=-1, keepdim=True) / hi[0], self._seen_from_sonar(ctr, R)
        else:
            place, turn = (ctr - lo) / (hi - lo), R
        x = self.query(torch.cat([*sonar, place, lwh.log(), turn.flatten(-2), logit[..., None]], -1))

        info = {}
        if self.use_photo:
            M = batch_dict['aug_to_raw'].float()
            window, visible = boxes_to_photo(ctr, lwh, R, M, batch_dict['sonar_to_camera'].float())
            on = valid & visible & (batch_dict['photo_ok'].view(-1, 1) > 0)
            feats = self.image_encoder(batch_dict['photo'])
            seen, att = self._look(x, feats, window, torch.linalg.det(M[:, :3, :3]).sign())
            g = torch.sigmoid(self.gate(torch.cat([x, seen, logit[..., None]], -1))) * on[..., None]
            x = x + g * seen
            info = {'gate': g.mean(-1), 'window': window, 'photo_used': on}
            if self.cfg.get('KEEP_ATTENTION', False):
                info['attention'] = att
        r = self.refine(self.drop(x))
        keep = r.new_tensor([float('score' in self.parts)] + [float('box' in self.parts)] * 12)
        r = r * keep                                                         # a part that is switched off stays as the sonar gave it
        new_logit = logit + r[..., 0]
        self.ret = {'box': box, 'valid': valid, 'logit': new_logit, 'reg': r[..., 1:], **info}
        if self.training:
            self.ret['gt_boxes'] = batch_dict['gt_boxes']
            if self.use_photo and self.diver_map is not None:
                self.ret['map_loss'] = self._map_loss(batch_dict)
        else:
            batch_dict['final_box_dicts'] = self._decode(dicts)
        batch_dict['fusion_info'] = {k: v.detach() for k, v in info.items()}
        return batch_dict

    @torch.no_grad()
    def _decode(self, dicts):
        from ..dense_heads.center_head_3d import enclosing_yaw_boxes
        t = self.ret
        box, reg = t['box'], t['reg']
        ctr, lwh, R = box[..., :3], box[..., 7:10], box[..., 10:19].unflatten(-1, (3, 3))
        ctr = ctr + (R @ (reg[..., :3] * lwh)[..., None])[..., 0]                   # moved along the diver's own axes
        lwh = lwh * reg[..., 3:6].clamp(-1, 1).exp()
        R = R @ rot6d_to_matrix(reg[..., 6:] + self.no_turn)
        new = torch.cat([enclosing_yaw_boxes(ctr, lwh, R), lwh, R.flatten(-2)], -1)
        out = []
        for b, d in enumerate(dicts):
            s, order = torch.sigmoid(t['logit'][b, t['valid'][b]]).sort(descending=True)
            top = d['pred_scores'].argsort(descending=True)[:len(s)]
            out.append({'pred_boxes': new[b, t['valid'][b]][order], 'pred_scores': s, 'pred_labels': d['pred_labels'][top][order]})
        return out

    # ------------------------------------------------------------- loss
    @torch.no_grad()
    def _targets(self):
        """Each real diver is given to the one proposal that overlaps it most; every other proposal is "not a diver".
        Score target: 0 at overlap 0.2, 0.5 at 0.35 (the AP3D line), 1 at 0.5 and above."""
        t = self.ret
        box, gt = t['box'], t['gt_boxes'].float()
        B, Q = box.shape[:2]
        score, reg, pos = box.new_zeros(B, Q), box.new_zeros(B, Q, 12), torch.zeros(B, Q, dtype=torch.bool, device=box.device)
        for b in range(B):
            g = gt[b][gt[b, :, 3] > 0]
            keep = t['valid'][b].nonzero()[:, 0]
            if len(g) == 0 or len(keep) == 0:
                continue
            c, s, R = box[b, keep, :3], box[b, keep, 7:10], box[b, keep, 10:19].view(-1, 3, 3)
            gc, gs, gR = g[:, :3], g[:, 9:12], rot6d_to_matrix(g[:, 12:18])
            iou = iou_3d(c, s, R, gc, gs, gR)
            left = iou.clone()
            for _ in range(min(left.shape)):
                i, j = divmod(int(left.argmax()), left.shape[1])
                if left[i, j] < 0.1:
                    break
                k = keep[i]
                left[i], left[:, j] = -1, -1
                pos[b, k] = True
                score[b, k] = ((iou[i, j] - 0.2) / 0.3).clamp(0, 1)
                turn = R[i].T @ gR[j]
                if turn[0, 0] < 0:                                                  # half a turn about ez: the same box
                    turn = turn * turn.new_tensor([-1, -1, 1])
                reg[b, k] = torch.cat([(R[i].T @ (gc[j] - c[i])) / s[i], (gs[j] / s[i]).log(), turn[:, 2], turn[:, 0]])
        return score, reg, pos

    def _map_loss(self, batch_dict):
        """Patches inside a projected label: diver. Patches within MARGIN_PX around it: not counted (the calibration is ~50 px off). Rest: not a diver.
        Divers and background weigh the same."""
        g = batch_dict['gt_boxes'].float()
        m = self.map_logits
        on = batch_dict['photo_ok'].view(-1) > 0
        if not on.any():
            return m.sum() * 0
        real = g[..., 3] > 0
        lwh = torch.where(real[..., None], g[..., 9:12], torch.ones_like(g[..., 9:12]))
        six = torch.where(real[..., None], g[..., 12:18], self.no_turn.expand_as(g[..., 12:18]))
        win, visible = boxes_to_photo(g[..., :3], lwh, rot6d_to_matrix(six), batch_dict['aug_to_raw'].float(), batch_dict['sonar_to_camera'].float())
        real = real & visible
        p = self.image_encoder.patch
        u = (torch.arange(m.shape[2], device=m.device) + .5) * p
        v = (torch.arange(m.shape[1], device=m.device) + .5) * p

        def covered(margin):
            a = (u - win[..., :1]).abs() <= win[..., 2:3] + margin                  # (B, M, w)
            b = (v - win[..., 1:2]).abs() <= win[..., 3:4] + margin
            return (a[:, :, None] & b[..., None] & real[..., None, None]).any(1)   # (B, h, w)
        yes, near = covered(0), covered(self.margin)
        on = on[:, None, None]
        loss = F.binary_cross_entropy_with_logits(m, yes.float(), reduction='none')
        mean = lambda w: (loss * w).sum() / w.sum().clamp(min=1)
        return (mean(yes & on) + mean(~near & on)) / 2

    def get_loss(self):
        t = self.ret
        score, reg, pos = self._targets()
        n = t['valid'].sum().clamp(min=1)
        cls = (F.binary_cross_entropy_with_logits(t['logit'], score, reduction='none') * t['valid']).sum() / n
        pred = torch.cat([t['reg'][..., :6], t['reg'][..., 6:] + self.no_turn], -1)
        box = (F.smooth_l1_loss(pred, reg, beta=0.1, reduction='none').sum(-1) * pos).sum() / pos.sum().clamp(min=1)
        loss = cls * self.cfg.get('CLS_WEIGHT', 1.0) + box * self.cfg.get('REG_WEIGHT', 1.0)
        tb = {'fusion_loss': loss.item(), 'fusion_cls': cls.item(), 'fusion_reg': box.item(),
              'proposals': float(n), 'matched': float(pos.sum())}
        if 'map_loss' in t:
            loss = loss + self.map_weight * t['map_loss']
            tb['diver_map'] = t['map_loss'].item()
        if 'gate' in t and t['photo_used'].any():
            tb['gate_mean'] = t['gate'][t['photo_used']].mean().item()
        return loss, tb
