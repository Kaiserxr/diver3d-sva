"""Checks of the fusion stage on ready-made sonar boxes (docs/FUSION.md). No training result comes out of this.

    cd third_party/OpenPCDet/tools
    python ../../../scripts/check_fusion_boxes.py                       # with the real files, after queue_folds.sh
    python ../../../scripts/check_fusion_boxes.py --fake-boxes DIR      # before: makes noisy labels as boxes in DIR
    options: --random-dino  --photos DIR  --calib FILE  --data DIR
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--photos')
ap.add_argument('--calib')
ap.add_argument('--data', default='../data/diver3d')
ap.add_argument('--cfg', default='cfgs/diver3d_models/fusion_boxes_dinov3s.yaml')
ap.add_argument('--fake-boxes')
ap.add_argument('--random-dino', action='store_true')
a = ap.parse_args()

from pcdet.config import cfg, cfg_from_yaml_file                                         # noqa: E402
from pcdet.datasets import __all__ as DATASETS                                           # noqa: E402
from pcdet.datasets.diver3d.copy_paste import CopyPaste                                  # noqa: E402
from pcdet.datasets.diver3d.diver3d_utils import quat_to_rotmat                          # noqa: E402
from pcdet.datasets.diver3d.proposals import GROUPS, hold_out_tokens                     # noqa: E402
from pcdet.models import build_network                                                   # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
cfg_from_yaml_file(a.cfg, cfg)
if a.photos:
    cfg.DATA_CONFIG.CAMERA.PHOTO_ROOT = a.photos
if a.calib:
    cfg.DATA_CONFIG.CAMERA.CALIB_FILE = a.calib
if a.random_dino:
    cfg.MODEL.FUSION.IMAGE_ENCODER.WEIGHTS = 'random'
cfg.DATA_CONFIG.CAMERA.DROP_PROB = 0.0
ok_all = True


def check(name, ok, info=''):
    global ok_all
    ok_all &= bool(ok)
    print(f'{"PASS" if ok else "FAIL"}  {name}  {info}', flush=True)


read = lambda p: json.load(open(p, encoding='utf-8'))['results']
split = json.load(open(Path(a.data) / 'splits.json'))
gt = {s: read(Path(a.data) / 'annotations' / f'gt_{s}.json') for s in ('train', 'val')}

# ---- 1. the three groups
allg = sum(GROUPS.values(), [])
check('the groups cover the train scenes once, no val or test scene', sorted(allg) == sorted(split['train']) and not set(allg) & set(split['val'] + split['test']))
tokens, ok, seen = sorted(gt['train']), True, []
for g in GROUPS:
    tr, te = hold_out_tokens(tokens, g, 'train', True), hold_out_tokens(tokens, g, 'train', False)
    src = {t.split('/')[0] for t in CopyPaste(gt['train'], tr, None, cfg.DATA_CONFIG.POINT_CLOUD_RANGE).src}
    ok &= not ({t.split('/')[0] for t in tr} | src) & set(GROUPS[g]) and {t.split('/')[0] for t in te} == set(GROUPS[g]) and len(tr) + len(te) == len(tokens)
    seen += te
    print(f'      without {g}: {len(tr)} frames to train on, {len(te)} to write boxes for')
check('a held-out group is never trained on, also not through copy-paste', ok and sorted(seen) == tokens)
check('no group held out, or val: every frame is used', hold_out_tokens(tokens, 'none', 'train', True) == tokens and
      hold_out_tokens(sorted(gt['val']), 'A', 'val', False) == sorted(gt['val']))

# ---- 2. the boxes follow the frame's augmentation
if a.fake_boxes:
    r = np.random.default_rng(0)
    Path(a.fake_boxes).mkdir(parents=True, exist_ok=True)
    for s in gt:
        out = {}
        for t, bs in gt[s].items():
            out[t] = [{'center': (np.array(b['center']) + r.normal(0, .1, 3)).tolist(), 'dimensions': b['dimensions'], 'quaternion': b['quaternion'],
                       'score': float(r.uniform(.4, .9))} for b in bs if r.random() < .85]
            if r.random() < .5:
                out[t].append({'center': r.uniform([2, -2, -1], [8, 2, 1]).tolist(), 'dimensions': [.9, .8, 1.7], 'quaternion': [1, 0, 0, 0], 'score': float(r.uniform(.05, .5))})
        json.dump({'results': out}, open(Path(a.fake_boxes) / f'{s}.json', 'w'))
    cfg.DATA_CONFIG.PROPOSALS = type(cfg.DATA_CONFIG)({'train': f'{a.fake_boxes}/train.json', 'test': f'{a.fake_boxes}/val.json'})


def dataset(training, **cam):
    c = copy.deepcopy(cfg.DATA_CONFIG)
    c.CAMERA = type(c.CAMERA)({**c.CAMERA, **cam})
    return DATASETS[c.DATASET](dataset_cfg=c, class_names=cfg.CLASS_NAMES, training=training, root_path=Path(a.data), logger=None)


train, val = dataset(True), dataset(False)
both = [i for i, t in enumerate(train.tokens) if gt['train'][t] and train.proposals.boxes[t]]
worst, hand, flips, items = 0, 0, 0, []
for i in np.random.default_rng(1).choice(both, 24, replace=False):
    s = train[i]
    items.append(s)
    M = s['aug_to_raw']
    flips += np.linalg.det(M[:3, :3]) < 0
    raw = sorted(train.proposals.boxes[s['frame_id']], key=lambda b: -b['score'])
    for b, p in zip(raw, s['proposals']):
        R, R0 = p[6:15].reshape(3, 3), quat_to_rotmat(b['quaternion'])
        hand = max(hand, abs(np.linalg.det(R) - 1))
        back = np.r_[M[:3, :3] @ p[:3] + M[:3, 3] - b['center'], (M[:3, :3] @ R[:, 0]) - R0[:, 0], (M[:3, :3] @ R[:, 2]) - R0[:, 2], p[3:6] - b['dimensions'], p[15] - b['score']]
        worst = max(worst, np.abs(back).max())
check('undoing the augmentation gives back every box', worst < 1e-3 and hand < 1e-3, f'largest difference {worst:.1e} over 24 frames, {flips} mirrored')
check('val boxes are not moved', np.allclose(val[0]['aug_to_raw'], np.eye(4)))
lost = [len(s['gt_boxes']) - len(gt['train'][s['frame_id']]) for s in items]
check('no labelled diver is lost', not any(lost))

# ---- 3. the model
model = build_network(cfg.MODEL, 1, train).to(dev)
n = {k: sum(p.numel() for p in model.parameters() if p.requires_grad == k) for k in (True, False)}
check('only the fusion module is trainable, no sonar network', all(k.startswith('fusion.') and 'image_encoder' not in k for k, p in model.named_parameters() if p.requires_grad)
      and not model.module_list, f'{n[True]:,} trainable, {n[False]:,} frozen')


def batch(items):
    b = train.collate_batch(items)
    return {k: (torch.from_numpy(v).float().to(dev) if isinstance(v, np.ndarray) and v.dtype.kind in 'fiub' else v) for k, v in b.items()}


with_miss = {**items[1], 'proposals': items[1]['proposals'] * 0}                         # the sonar model found nothing
B = batch([items[0], with_miss])
model.eval()
t = time.time()
with torch.no_grad():
    run = lambda **kw: model({**B, **kw})[0]
    out = run()
    sec = time.time() - t
    p0 = B['proposals'][0][B['proposals'][0][:, 15] > 0]
    same = len(out[0]['pred_scores']) == len(p0) and len(out[1]['pred_scores']) == 0 and (out[0]['pred_scores'] - p0[:, 15]).abs().max() < 1e-4 \
        and (out[0]['pred_boxes'][:, [0, 1, 2, 7, 8, 9]] - p0[:, :6]).abs().max() < 1e-3 and (out[0]['pred_boxes'][:, 10:] - p0[:, 6:15]).abs().max() < 1e-3
    check('untrained fusion returns exactly the given boxes; a frame without boxes gives none', same, f'{sec:.1f} s on {dev}')
    other, no = torch.randint(0, 255, B['photo'].shape, device=dev).float(), torch.zeros_like(B['photo_ok'])
opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 2e-3)
frozen = {k: v.clone() for k, v in model.state_dict().items() if 'image_encoder' in k}
model.fusion.noise, model.fusion.drop.p = 0.0, 0.0                 # memorising needs fixed targets: shaken boxes change them every step
model.train()
loss = []
for _ in range(6):
    ret, tb, _ = model(dict(B))
    opt.zero_grad()
    ret['loss'].backward()
    opt.step()
    loss.append(ret['loss'].item())
check('6 steps on the same 2 frames lower the loss', loss[-1] < loss[0], f'{loss[0]:.3f} -> {loss[-1]:.3f} (memorising: not a result)')
nog = [k for k, p in model.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
check('every trainable weight gets a gradient', not nog, str(nog[:4]))
check('DINOv3 did not move', all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items()))
model.eval()
with torch.no_grad():
    d = lambda x, y: (x[0]['pred_scores'] - y[0]['pred_scores']).abs().max().item() + (x[0]['pred_boxes'] - y[0]['pred_boxes']).abs().max().item()
    o = run()
    check('same input twice: same output', d(o, run()) == 0)
    check('no photo: the output does not depend on the image', d(run(photo_ok=no), run(photo_ok=no, photo=other)) == 0)
    check('with a photo: the output does', d(o, run(photo_ok=no)) > 0)
c = copy.deepcopy(cfg.MODEL)
c.FUSION.USE_PHOTO = False
ctrl = build_network(c, 1, dataset(True, MODE='none')).to(dev)
ret, _, _ = ctrl.train()({k: v for k, v in B.items()})
ret['loss'].backward()
check('the control without a photo builds and trains, without DINOv3', torch.isfinite(ret['loss']).item() and not any('image_encoder' in k for k in ctrl.state_dict()),
      f'{sum(p.numel() for p in ctrl.parameters() if p.requires_grad):,} trainable')
ret, _, _ = model.train()(batch([{**with_miss, 'gt_boxes': with_miss['gt_boxes'][:0]}]))
check('a frame without divers and without boxes gives a finite loss', torch.isfinite(ret['loss']).item())
# ---- 4. the options against memorising the train scenes (v2 config)
c = copy.deepcopy(cfg.MODEL)
c.FUSION.update({'USE_PHOTO': False, 'QUERY_POSITION': 'range', 'BOX_NOISE': 0.05, 'DROPOUT': 0.1, 'CORRECT': ['score']})
v2 = build_network(c, 1, dataset(True, MODE='none')).to(dev)
torch.nn.init.normal_(v2.fusion.refine[-1].weight, std=0.1)                              # as if trained
with torch.no_grad():
    o = v2.eval()(dict(B))[0][0]
    sb, so = p0[p0[:, 15].argsort(descending=True)], o['pred_scores']
    near = torch.cdist(o['pred_boxes'][:, :3], sb[:, :3]).argmin(1)
    check('score only: every box stays, scores change', (o['pred_boxes'][:, 7:10] - sb[near, 3:6]).abs().max() < 1e-4 and (so - sb[near, 15]).abs().max() > 1e-4)
    z = torch.tensor(0.4)
    Z = torch.tensor([[z.cos(), -z.sin(), 0], [z.sin(), z.cos(), 0], [0, 0, 1.]], device=dev)
    P2 = B['proposals'].clone()
    P2[..., :3], P2[..., 6:15] = P2[..., :3] @ Z.T, (Z @ P2[..., 6:15].unflatten(-1, (3, 3))).flatten(-2)
    o2 = v2({**B, 'proposals': P2})[0][0]
    check('range query: the same diver at another bearing gets the same score', (o2['pred_scores'] - so).abs().max() < 1e-4)
box, _, valid = v2.fusion._pad(v2.to_box_dicts(B['proposals']), dev)
shaken = v2.fusion._shake(box)[valid]
R = shaken[:, 10:19].view(-1, 3, 3)
check('shaken boxes are valid boxes', (R @ R.transpose(1, 2) - torch.eye(3, device=dev)).abs().max() < 1e-4 and (shaken[:, 7:10] > 0).all() and 0 < (shaken - box[valid]).abs().max() < 1)
ret, _, _ = v2.train()(dict(B))
ret['loss'].backward()
check('v2 without a photo trains', torch.isfinite(ret['loss']).item() and v2.fusion.refine[-1].weight.grad[0].abs().sum() > 0 and v2.fusion.refine[-1].weight.grad[1:].abs().sum() == 0)
# ---- 5. the diver map (v3 config)
c = copy.deepcopy(cfg.MODEL)
c.FUSION.update({'DIVER_MAP': 0.5, 'QUERY_POSITION': 'range', 'BOX_NOISE': 0.05, 'DROPOUT': 0.1})
v3 = build_network(c, 1, train).to(dev).train()
B = batch([items[0], items[2]])
loss = []
opt = torch.optim.Adam([p for p in v3.parameters() if p.requires_grad], 2e-3)
for _ in range(8):
    ret, tb, _ = v3(dict(B))
    opt.zero_grad()
    ret['loss'].backward()
    opt.step()
    loss.append(tb['diver_map'])
check('diver map learns on 2 frames', loss[-1] < loss[0] * 0.95, f'{loss[0]:.3f} -> {loss[-1]:.3f} (memorising: not a result)')
nog = [k for k, p in v3.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
check('v3: every trainable weight gets a gradient', not nog, str(nog[:4]))
ret, tb, _ = v3({**B, 'photo_ok': torch.zeros_like(B['photo_ok'])})
check('no photo: the map is not trained', tb['diver_map'] == 0 and torch.isfinite(ret['loss']).item())
print('\nALL PASSED' if ok_all else '\nSOMETHING FAILED')
sys.exit(not ok_all)
