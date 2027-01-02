"""Checks of the sonar model with earlier frames (docs/HISTORY.md). No training result comes out of this.

    cd third_party/OpenPCDet/tools
    python ../../../scripts/check_history.py                     # real Utonia, on the GPU; also prints memory and time per step
    options: --fake-encoder (no Utonia, runs on a CPU)  --data DIR  --cfg FILE
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='../data/diver3d')
ap.add_argument('--cfg', default='cfgs/diver3d_models/h3d_utonia_small_hist4.yaml')
ap.add_argument('--fake-encoder', action='store_true')
ap.add_argument('--batch', type=int, default=4)
a = ap.parse_args()

from easydict import EasyDict                                                            # noqa: E402

from pcdet.config import cfg_from_yaml_file                                              # noqa: E402
from pcdet.datasets import __all__ as DATASETS                                           # noqa: E402
from pcdet.models import backbones_3d, build_network                                     # noqa: E402

if a.fake_encoder:
    class Fake(torch.nn.Module):
        def __init__(self, input_channels, **kw):
            super().__init__()
            assert input_channels == 4
            self.lin, self.num_point_features = torch.nn.Linear(4, 128), 128

        def forward(self, b):
            b['voxel_features'] = self.lin(b['voxel_features'])
            return b
    backbones_3d.__all__['SonataBackbone'] = Fake
dev, ok_all = 'cuda' if torch.cuda.is_available() else 'cpu', True


def check(name, ok, info=''):
    global ok_all
    ok_all &= bool(ok)
    print(f'{"PASS" if ok else "FAIL"}  {name}  {info}', flush=True)


def load(path, training):
    c = EasyDict(LOCAL_RANK=0, ROOT_DIR=Path('..').resolve())
    cfg_from_yaml_file(path, c)
    return c, DATASETS['Diver3DDataset'](dataset_cfg=c.DATA_CONFIG, class_names=c.CLASS_NAMES, training=training, root_path=Path(a.data), logger=None)


old = 'cfgs/diver3d_models/h3d_utonia_small_pre_lr2e-4_aug_ema_rot6d_paste.yaml'
cfg, train = load(a.cfg, True)
_, val = load(a.cfg, False)
_, val_old = load(old, False)
back = val.back
print(f'frames back: {back}')

same = right = True
for i in (0, 1, 500, 1200):
    s, o = val[i]['points'], val_old[i]['points']
    same &= np.array_equal(s[s[:, 4] == 0][:, :4], o[:, :4])
    scene, f = val.tokens[i].split('/')
    for n, b in enumerate(back):
        p = np.fromfile(f'{a.data}/scenes/{scene}/sonar/frame_{max(int(f) - b, 0):06d}.bin', np.float32).reshape(-1, 4)
        got = s[s[:, 4] == n + 1][:, :4]
        want = {x.tobytes() for x in p}
        right &= len(got) > 0.5 * len(p) and all(x.tobytes() in want for x in got)
check('val: the current frame is exactly what the model without history gets', same)
check('val: every other point comes from the right EARLIER frame', right and all(b > 0 for b in back))

kept, moved, n_paste = [], [], 0
if back:
    from pcdet.datasets.diver3d.copy_paste import in_box
    from pcdet.datasets.diver3d.diver3d_utils import quat_to_rotmat
    rng = np.random.default_rng(0)
    empty = [t for t in train.tokens if not train.gt[t] and int(t[-6:]) > 5]
    for t in rng.choice(empty, 40, replace=False):
        past = train.get_past(t)
        pts, C, D, R = train.paste.paste_one(train.get_points(t), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3, 3)), rng, past=past)
        if len(C):
            n_paste += 1
            grow = D[0] + 0.6                                                   # a diver may move between frames
            kept.append(in_box(pts[:, :3], C[0], grow, R[0]).sum())
            moved.append([in_box(p[:, :3], C[0], grow, R[0]).sum() for _, p in past])
    r = np.median(np.array(moved) / np.maximum(np.array(kept)[:, None], 1), 0)
    check('training: a pasted diver is there in the earlier frames too', n_paste > 20 and (r > 0.5).all(), f'{n_paste} pastes, points near the diver against the current frame, per earlier frame: {np.round(r, 2)}')

items = [train[i] for i in range(0, 40 * a.batch, 40)]
B = train.collate_batch(items)
B = {k: (torch.from_numpy(v).float().to(dev) if isinstance(v, np.ndarray) and v.dtype.kind in 'fiub' else v) for k, v in B.items()}
check('training batch has every frame index', sorted(B['points'][:, 5].unique().tolist()) == list(range(len(back) + 1)), f'{len(B["points"]) / a.batch:.0f} points per sample')
model = build_network(cfg.MODEL, 1, train).to(dev)
side = sum(p.numel() for p in model.map_to_bev_module.parameters())
print(f'      side branch {side:,} weights, whole model {sum(p.numel() for p in model.parameters()):,}')
seen = {}
model.backbone_3d.register_forward_pre_hook(lambda m, x: seen.update(f=x[0]['voxel_features'].clone()))
model.train()
opt = torch.optim.AdamW(model.parameters(), 2e-4)
loss = []
for k in range(4):
    if k == 2 and dev == 'cuda':
        torch.cuda.synchronize()
    t = time.time() if k == 2 else (t if k > 2 else 0)
    ret, _, _ = model(dict(B))
    opt.zero_grad()
    ret['loss'].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 35)
    opt.step()
    loss.append(ret['loss'].item())
sec = (time.time() - t) / 2
mem = f', peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB' if dev == 'cuda' else ''
check('4 steps on one batch lower the loss', loss[-1] < loss[0] and np.isfinite(loss).all(), f'{loss[0]:.2f} -> {loss[-1]:.2f}, {sec:.2f} s per step on {dev}{mem}')
nog = [k for k, p in model.map_to_bev_module.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
check('every weight of the side branch gets a gradient', not nog, str(nog[:3]))
f = seen['f']
n0 = B['points'][B['points'][:, 5] == 0]
check('the encoder gets the current frame only', len(f) <= len(n0) and f.shape[1] == 4)
if back:
    model.eval()
    with torch.no_grad():
        P = {**B, 'points': torch.cat([n0, B['points'][B['points'][:, 5] > 0] * torch.tensor([1, 1, 1, 1, 0, 1.], device=dev)])}
        g = [model.map_to_bev_module.history(model.vfe(dict(x))['raw_grid']) for x in (B, P, {**B, 'points': n0})]
    check('the side branch reacts to the earlier frames', (g[0] - g[1]).abs().max() > 0 and (g[0] - g[2]).abs().max() > 0)
print('\nALL PASSED' if ok_all else '\nSOMETHING FAILED')
sys.exit(not ok_all)
