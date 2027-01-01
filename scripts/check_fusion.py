"""Checks of the sonar + camera fusion code (docs/FUSION.md) on real frames. No training result comes out of this.

    cd third_party/OpenPCDet/tools
    python ../../../scripts/check_fusion.py --photos <folder with Person*/scene_*> [--calib <cal-v2.yaml>] [--random-dino] [--fake-encoder]

--random-dino   DINOv3 with random weights (when the gated weights are not there): shapes only
--fake-encoder  a random linear layer instead of Utonia, so it runs on a CPU without spconv
Reads train and val frames only.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument('--photos', required=True)
ap.add_argument('--calib')
ap.add_argument('--data', default='../data/diver3d')
ap.add_argument('--cfg', default='cfgs/diver3d_models/fusion_utonia_small_dinov3s.yaml')
ap.add_argument('--random-dino', action='store_true')
ap.add_argument('--fake-encoder', action='store_true')
a = ap.parse_args()

from pcdet.config import cfg, cfg_from_yaml_file                       # noqa: E402
from pcdet.datasets import __all__ as DATASETS                         # noqa: E402
from pcdet.models import backbones_3d, build_network                   # noqa: E402
from pcdet.models.fusion.geometry import boxes_to_photo, iou_3d        # noqa: E402
from pcdet.models.fusion.proposal_image_fusion import rot6d_to_matrix  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
cfg_from_yaml_file(a.cfg, cfg)
cfg.DATA_CONFIG.CAMERA.PHOTO_ROOT = a.photos
cfg.DATA_CONFIG.CAMERA.DROP_PROB = 0.0
if a.calib:
    cfg.DATA_CONFIG.CAMERA.CALIB_FILE = a.calib
cfg.MODEL.FUSION.KEEP_ATTENTION = True
if a.random_dino:
    cfg.MODEL.FUSION.IMAGE_ENCODER.WEIGHTS = 'random'
if a.fake_encoder:
    class FakeEncoder(nn.Module):
        def __init__(self, model_cfg, input_channels, **kw):
            super().__init__()
            self.num_point_features, self.lin = 128, nn.Linear(4, 128)

        def forward(self, d):
            d['voxel_features'] = torch.relu(self.lin(d['voxel_features'][:, -4:]))
            d['voxel_features'] = d['voxel_features'] + 1e-3 * torch.randn_like(d['voxel_features'])     # not repeatable, like Utonia
            return d
    backbones_3d.__all__['SonataBackbone'] = FakeEncoder

ok_all = True


def check(name, ok, info=''):
    global ok_all
    ok_all &= bool(ok)
    print(f'{"PASS" if ok else "FAIL"}  {name}  {info}')


def so3(rows):
    r = torch.as_tensor(np.asarray(rows)).float()
    return r[..., :3], r[..., 9:12], rot6d_to_matrix(r[..., 12:18])


def dataset(training, **cam):
    c = copy.deepcopy(cfg.DATA_CONFIG)
    c.CAMERA = type(c.CAMERA)({**c.CAMERA, **cam})
    return DATASETS[c.DATASET](dataset_cfg=c, class_names=cfg.CLASS_NAMES, training=training, root_path=Path(a.data), logger=None)


# ---- 1. frames: the photo belongs to the frame, and augmented labels project onto the same pixels as the raw ones
train, val = dataset(True), dataset(False)
raw = json.load(open(Path(a.data) / 'annotations' / 'gt_train.json', encoding='utf-8'))['results']
from pcdet.datasets.diver3d.diver3d_utils import so3_gt_row            # noqa: E402
withd = [i for i, t in enumerate(train.tokens) if len(raw[t]) == 1]
err, flips, items = [], 0, []
for i in np.random.default_rng(1).choice(withd, 24, replace=False):
    s = train[i]
    if len(s['gt_boxes']) == 0:
        continue
    items.append(s)
    M, T = torch.from_numpy(s['aug_to_raw'])[None], torch.from_numpy(s['sonar_to_camera'])[None]
    flips += int(np.linalg.det(s['aug_to_raw'][:3, :3]) < 0)
    b = raw[s['frame_id']][0]
    w1, _ = boxes_to_photo(*[t[None] for t in so3(s['gt_boxes'][:, :18])], M, T)
    w0, _ = boxes_to_photo(*[t[None] for t in so3(so3_gt_row(b['center'], b['dimensions'], b['quaternion'])[None])], torch.eye(4)[None], T)
    err.append((w1 - w0).abs().max().item())
check('augmented and raw labels project to the same window', max(err) < 0.5, f'largest difference {max(err):.3f} px over {len(err)} frames, {flips} mirrored')
# the same pixels as OpenCV, which the calibration file names as its reference
import cv2                                                             # noqa: E402
from pcdet.models.fusion.geometry import DIST, LENS, project          # noqa: E402
K, far = np.array([[LENS[0], 0, LENS[2]], [0, LENS[1], LENS[3]], [0, 0, 1]]), []
for scene, T in train.photos.calib.items():
    p = np.random.default_rng(0).uniform([1, -2, -1.5], [10, 2, 1.5], (200, 3))
    cam = p @ T[:3, :3].T + T[:3, 3]
    ok = np.hypot(cam[:, 0], cam[:, 1]) / cam[:, 2] < 0.9
    ref = cv2.projectPoints(cam[ok], np.zeros(3), np.zeros(3), K, np.array(DIST))[0][:, 0]
    far.append(np.abs(project(torch.from_numpy(p[ok]), torch.from_numpy(T).double())[0].numpy() - ref).max())
check('projection equals OpenCV in every session', max(far) < 0.01, f'largest difference {max(far):.5f} px, {len(far)} scenes')
need = {t.split('/')[0] for d in (train, val) for t in d.tokens}
check('every train and val scene has a calibration', need <= set(train.photos.calib), f'{len(need)} scenes')
check('photo loaded', all(s['photo_ok'] == 1 and s['photo'].shape == (3, 720, 1280) for s in items), str(items[0]['photo'].shape))
t0 = val[0]
wrong, none = dataset(False, MODE='wrong')[0], dataset(False, MODE='none')[0]
check('mode wrong gives another photo, mode none gives none', wrong['photo_ok'] == 1 and (wrong['photo'] != t0['photo']).any() and none['photo_ok'] == 0)

# ---- 2. our quick overlap against the official scorer
sys.path.insert(0, str(Path(a.data) / 'tools'))
import diver3d_eval as E                                               # noqa: E402
from pcdet.datasets.diver3d.diver3d_utils import so3_box_to_record     # noqa: E402
c, s, R = so3(np.concatenate([x['gt_boxes'][:, :18] for x in items]))
g = torch.Generator().manual_seed(0)
c2, s2 = c + 0.15 * torch.randn(c.shape, generator=g), s * (1 + 0.15 * torch.randn(s.shape, generator=g))
R2 = R @ rot6d_to_matrix(torch.tensor([0., 0, 1, 1, 0, 0]) + 0.15 * torch.randn(len(c), 6, generator=g))
box = lambda c, s, R: E._box_from_record(so3_box_to_record(torch.cat([torch.zeros(7), s, R.flatten()]).numpy() + np.r_[c.numpy(), np.zeros(16)], 1.0), True)
off = np.array([E.iou_3d(box(*x), box(*y)) for x, y in zip(zip(c, s, R), zip(c2, s2, R2))])
own = iou_3d(c, s, R, c2, s2, R2).diag().numpy()
check('quick overlap agrees with the official scorer', np.abs(own - off).max() < 0.03, f'overlaps {off.min():.2f}-{off.max():.2f}, largest difference {np.abs(own - off).max():.3f}')

# ---- 3. the model
model = build_network(cfg.MODEL, 1, train).to(dev)
n = {k: sum(p.numel() for p in model.parameters() if p.requires_grad == k) for k in (True, False)}
check('only the fusion module is trainable', all(k.startswith('fusion.') and 'image_encoder' not in k for k, p in model.named_parameters() if p.requires_grad),
      f'{n[True]:,} trainable, {n[False]:,} frozen')
print('      sonar modules:', [type(m).__name__ for m in model.module_list])


def batch(items):
    b = train.collate_batch(items)
    return {k: (torch.from_numpy(v).float().to(dev) if isinstance(v, np.ndarray) and v.dtype.kind in 'fiub' else v) for k, v in b.items()}


def proposals(module, inp, out):
    """An untrained sonar head finds nothing, so stand in for it: labels with noise, plus false alarms."""
    g, dicts, r = out['gt_boxes'], [], torch.Generator().manual_seed(3)
    for b in range(out['batch_size']):
        x = g[b][g[b, :, 3] > 0]
        rows = [torch.cat([x[:, :7], x[:, 9:12], rot6d_to_matrix(x[:, 12:18]).flatten(1)], 1)]
        rows[0][:, :3] += torch.randn(len(x), 3, generator=r).to(dev) * 0.1
        for _ in range(3):
            f = rows[0][:1].clone() if len(x) else torch.tensor([[4., 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1]], device=dev)
            f[:, 0] += 2 + 3 * torch.rand(1, generator=r).item()
            rows.append(f)
        rows = torch.cat(rows)
        dicts.append({'pred_boxes': rows, 'pred_scores': torch.rand(len(rows), generator=r).to(dev) * .5 + .3, 'pred_labels': torch.ones(len(rows), dtype=torch.long, device=dev)})
    out['final_box_dicts'] = dicts
    return out


seen = {}
h1 = model.dense_head.register_forward_hook(lambda m, i, o: seen.update(raw_head=len(o['final_box_dicts'])))
h2 = model.dense_head.register_forward_hook(proposals)
h3 = model.fusion.image_encoder.register_forward_hook(lambda m, i, o: seen.update(patches=tuple(o.shape)))
model.eval()
B = batch(items[:2])
t = time.time()
with torch.no_grad():
    out, _ = model(dict(B))
sec, info, ref = time.time() - t, model.fusion.ret, proposals(None, None, dict(B))['final_box_dicts']
print('      shapes: photo', tuple(B['photo'].shape), '-> patches', seen['patches'], '| sonar grid', tuple(model.fusion.ret['box'].shape[:1]) + (128, 10, 100, 120),
      '| proposals', tuple(info['box'].shape), '| attention', tuple(info['attention'].shape), f'| {sec:.1f} s on {dev}')
check('real sonar head ran', seen['raw_head'] == 2)
check('3,600 patches of 384', seen['patches'] == (2, 45, 80, 384))
same = all((torch.sort(o['pred_scores'])[0] - torch.sort(r['pred_scores'])[0]).abs().max() < 1e-4 and
           (o['pred_boxes'][:, [0, 1, 2, 7, 8, 9]].sort(0)[0] - r['pred_boxes'][:, [0, 1, 2, 7, 8, 9]].sort(0)[0]).abs().max() < 1e-3 for o, r in zip(out, ref))
check('untrained fusion returns exactly the sonar boxes and scores', same)

# ---- 4. it learns, and only from what it should
sys.path.insert(0, '.')
from train_utils.optimization import build_optimizer                   # noqa: E402
opt = build_optimizer(model, cfg.OPTIMIZATION)
inopt = {id(p) for g in opt.param_groups for p in g['params']}
missing = [k for k, p in model.named_parameters() if p.requires_grad and id(p) not in inopt]
check("OpenPCDet's optimizer holds every trainable weight", not missing, str(missing[:3]))
frozen = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('fusion.') or 'image_encoder' in k}
model.train()
check('sonar and DINOv3 stay in test mode while training', not any(m.training for x in model.module_list for m in x.modules()) and not model.fusion.image_encoder.vit.training)
opt2 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 2e-3)
losses = []
for k in range(8):
    ret, tb, _ = model(dict(B))
    opt2.zero_grad()
    ret['loss'].backward()
    opt2.step()
    losses.append(ret['loss'].item())
nog = [k for k, p in model.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
check('every trainable weight gets a gradient', not nog, str(nog[:4]))
check('8 steps on the same 2 frames lower the loss', losses[-1] < losses[0], f'{losses[0]:.3f} -> {losses[-1]:.3f} (memorising 2 frames: not a result)')
check('sonar and DINOv3 weights did not move', all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items() if k != 'global_step'))
print('     ', {k: round(v, 3) for k, v in tb.items()})

# ---- 5. without a photo nothing of the image can get through
model.eval()
with torch.no_grad():
    # The sonar part runs once and its output is reused: Utonia shuffles its point order at random in every forward
    # pass, also in test mode, so two runs of the whole model differ a little even with the same photo.
    S = dict(B)
    for m in model.module_list:
        S = m(S)
    S2 = dict(B)
    for m in model.module_list:
        S2 = m(S2)
    print(f'      sonar grid, largest difference between two identical runs: {(S["spatial_features_3d"] - S2["spatial_features_3d"]).abs().max().item():.2g}')
    other = torch.randint(0, 255, B['photo'].shape, device=dev).float()
    fuse = lambda **kw: model.fusion({**S, **kw})['final_box_dicts']
    no = torch.zeros_like(B['photo_ok'])
    o1, o2, o3, o4 = fuse(photo_ok=no), fuse(photo_ok=no, photo=other), fuse(), fuse()
eq = lambda x, y: max((p['pred_boxes'] - q['pred_boxes']).abs().max().item() + (p['pred_scores'] - q['pred_scores']).abs().max().item() for p, q in zip(x, y))
check('same input twice: the fusion part gives the same output', eq(o3, o4) == 0, f'difference {eq(o3, o4):.2g}')
check('no photo: the output does not depend on the image', eq(o1, o2) == 0, f'difference {eq(o1, o2):.2g}')
check('with a photo: the output does', eq(o1, o3) > 0, f'difference {eq(o1, o3):.2g}')
empty = batch([{**items[0], 'gt_boxes': items[0]['gt_boxes'][:0]}])
h2.remove()
model.train()
ret, _, _ = model(empty)
check('a frame without divers and without proposals gives a finite loss', torch.isfinite(ret['loss']).item(), f'{ret["loss"].item():.3f}')
print('\nALL PASSED' if ok_all else '\nSOMETHING FAILED')
sys.exit(not ok_all)
