#!/usr/bin/env python
"""What kind of rotation mistakes does a model make, and do they cost it detections? (CPU only)

    python scripts/rotation_errors.py                    # Utonia-small seed 666, yaw-only vs 6D head
    python scripts/rotation_errors.py --runs CONFIG:TAG CONFIG:TAG --epochs 12

Uses the saved val predictions (score > 0.3). Each detection is matched to a diver by bird's-eye-view
overlap (IoU >= 0.35), NOT by 3D overlap: 3D matching would hide exactly the boxes whose rotation is
wrong. Divers are grouped by their true posture = angle between feet->head axis and vertical:
upright < 30 deg, tilted 30-60, flat >= 60 (the axis is taken without a sign, as in failure_stats.py).

    divers     labelled divers, summed over epochs
    found BEV  share matched from above (right place)
    found 3D   share of all divers whose matched box also has 3D IoU >= 0.35
    tilt pred  median predicted angle from vertical (compare with 'tilt true')
    axis err   median angle between predicted and true body axis, ignoring head/feet swaps
    head/feet  share of matched boxes with head and feet swapped (axis error > 90 deg before folding)
    chest err  median rotation error about the body axis, 0-90 deg (45 = guessing)
    +true rot  'found 3D' if the matched boxes had the true rotation (6D runs only): what the rotation costs
"""
import argparse
import dataclasses
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import failure_stats as fs                                  # noqa: E402

OUT_ROOT = fs.REPO / 'third_party' / 'OpenPCDet' / 'output' / 'diver3d_models'
POSTURES = ['upright', 'tilted', 'flat']
DEFAULT = ['h3d_utonia_small_pre_lr2e-4_aug_ema:runP_s666', 'h3d_utonia_small_pre_lr2e-4_aug_ema_rot6d:runP_s666']


def deg(c):
    return math.degrees(math.acos(min(1.0, max(-1.0, float(c)))))


def _init(data, split):
    fs._init(data)
    if split != 'val':
        fs._gt = fs._scorer.load_boxes(str(Path(data) / 'annotations' / f'gt_{split}.json'), require_score=False, max_file_mb=0)


def analyse(job):
    """[(posture, matched BEV, 3D IoU, true tilt, pred tilt, signed axis err, chest err, 3D IoU with true R)] per diver."""
    path, oracle = job
    s, rows = fs._scorer, []
    for t, preds in s.load_boxes(path, require_score=True, max_file_mb=0).items():
        gts = fs._gt.get(t)
        if not gts:
            continue
        preds = sorted((b for b in preds if b.score > 0.3), key=lambda b: -b.score)
        match = {}
        if preds:
            m = s._greedy_match(s._iou_matrix(preds, gts, s.iou_bev), fs.MATCH_IOU)
            match = {int(j): preds[i] for i, j in enumerate(m) if j >= 0}
        for j, g in enumerate(gts):
            p, true = match.get(j), deg(abs(g.R[2, 2]))
            if p is None:
                rows.append((fs.posture(g), 0, 0, true, *[math.nan] * 3, 0))
                continue
            pz, gz = p.R[:, 2], g.R[:, 2]
            axis = deg(pz @ gz)
            z = pz if pz @ gz >= 0 else -pz                 # fold head/feet, then turn the true box onto this axis
            v, c = np.cross(gz, z), float(gz @ z)
            K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            ex = (np.eye(3) + K + K @ K / (1 + c)) @ g.R[:, 0]
            o = s.iou_3d(dataclasses.replace(p, R=g.R, _corners=None), g) if oracle else math.nan
            rows.append((fs.posture(g), 1, s.iou_3d(p, g), true, deg(abs(pz[2])), axis, deg(abs(ex @ p.R[:, 0])), o))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', default=DEFAULT, metavar='CONFIG:TAG')
    ap.add_argument('--epochs', default='6-12')
    ap.add_argument('--data', default=str(fs.REPO / 'third_party' / 'OpenPCDet' / 'data' / 'diver3d'))
    ap.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))     # leaves cores for training
    ap.add_argument('--split', default='val', choices=['val', 'train'])
    ap.add_argument('--pred-file', default=fs.PRED_FILE, help='path inside the run folder; {} = epoch')
    a = ap.parse_args()
    lo, _, hi = a.epochs.partition('-')
    jobs, owner = [], []
    for r in a.runs:
        cfg, tag = r.split(':')
        files = [OUT_ROOT / cfg / tag / a.pred_file.format(e) for e in range(int(lo), int(hi or lo) + 1)]
        files = [f for f in files if f.is_file()]
        if not files:
            sys.exit(f'no saved predictions for {r}')
        jobs += [(str(f), 'rot6d' in cfg) for f in files]
        owner += [r] * len(files)
    rows = {r: [] for r in a.runs}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.data, a.split)) as pool:
        for r, out in zip(owner, pool.map(analyse, jobs)):
            rows[r] += out
    for r in a.runs:
        print(f'\n{r}  ({a.split}, {owner.count(r)} epochs)')
        print(f'{"posture":8s} {"divers":>7s} {"found BEV":>9s} {"found 3D":>8s} {"tilt true":>9s} {"tilt pred":>9s} '
              f'{"axis err":>8s} {"head/feet":>9s} {"chest err":>9s} {"+true rot":>9s}')
        for p in POSTURES + ['all']:
            x = np.array([v[1:] for v in rows[r] if p in (v[0], 'all')], float)
            if not len(x):
                continue
            m = x[x[:, 0] > 0]
            med = lambda v: f'{np.median(v):.0f}' if len(v) else '-'                # noqa: E731
            print(f'{p:8s} {len(x):7d} {x[:, 0].mean():9.2f} {(x[:, 1] >= 0.35).mean():8.2f} {med(m[:, 2]):>9s} '
                  f'{med(m[:, 3]):>9s} {med(np.minimum(m[:, 4], 180 - m[:, 4])):>8s} '
                  f'{(m[:, 4] > 90).mean() if len(m) else 0:9.2f} {med(m[:, 5]):>9s} '
                  + (f'{(x[:, 6] >= 0.35).mean():9.2f}' if 'rot6d' in r else f'{"-":>9s}'))


if __name__ == '__main__':
    main()
