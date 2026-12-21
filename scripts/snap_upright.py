#!/usr/bin/env python
"""Does the 6D head lose only because it tips upright divers over? (CPU only, no training)

    python scripts/snap_upright.py                       # the six 6D runs (Utonia-small, -tiny x 3 seeds)
    python scripts/snap_upright.py --runs CONFIG:TAG ... --snap 0 20 30 40 50 90 --epochs 6-12

Takes the saved val predictions (score > 0.3, as the main report columns) and, for every predicted box
whose body axis is less than SNAP degrees from vertical, makes it exactly upright: body axis straight
up, chest direction kept (projected to horizontal), centre, size and score unchanged. Then scores it
with the official scorer. SNAP 0 = predictions as they are (must equal the report); SNAP 90 = every
box upright (the 6D head's size and position with yaw-only rotation). Head/feet swaps become upright too.

Prints AP3D@0.35 / AP3D@0.50 / SDS / TILT per SNAP, mean over epochs, per run and per model.
Compare with yaw-only: Utonia-small 0.569, Utonia-tiny 0.577 (AP3D@0.35, 3 seeds).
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
DEFAULT = [f'h3d_utonia_{m}_pre_lr2e-4_aug_ema_rot6d:runP_s{s}' for m in ('small', 'tiny') for s in (666, 1234, 2024)]
METRICS = [('AP3D@0.35', 'AP3D@0.35'), ('AP3D@0.50', 'AP3D@0.50'), ('SDS', 'SDS'), ('TILT', 'TILT_deg')]


def tilt_deg(R):
    """Angle between the body axis (ez, no sign) and vertical."""
    return math.degrees(math.acos(min(1.0, abs(float(R[2, 2])))))


def upright(R):
    """Same chest direction, body axis straight up."""
    ex = np.array([R[0, 0], R[1, 0], 0.0])
    if np.linalg.norm(ex) < 1e-6:                           # chest points straight up/down: use ey instead
        ey = np.array([R[0, 1], R[1, 1], 0.0])
        ex = np.array([ey[1], -ey[0], 0.0])
    ex /= np.linalg.norm(ex)
    ez = np.array([0.0, 0.0, 1.0])
    return np.column_stack([ex, np.cross(ez, ex), ez])


def snap(boxes, limit):
    return [dataclasses.replace(b, R=upright(b.R), _corners=None) if tilt_deg(b.R) < limit else b for b in boxes]


def score(job):
    """{snap: {metric: value}} for one prediction file."""
    path, snaps = job
    s = fs._scorer
    pred = s.load_boxes(path, require_score=True, max_file_mb=0)
    pred = {t: [b for b in v if b.score > 0.3] for t, v in pred.items() if t in fs._gt}
    gt = {t: fs._gt[t] for t in pred}
    out = {}
    for lim in snaps:
        r = s.evaluate(gt, {t: snap(v, lim) for t, v in pred.items()}, verbose=False)
        out[lim] = {name: float(r[key]) for name, key in METRICS}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', default=DEFAULT, metavar='CONFIG:TAG')
    ap.add_argument('--snap', nargs='+', type=float, default=[0, 20, 30, 40, 50, 90], metavar='DEG')
    ap.add_argument('--epochs', default='6-12')
    ap.add_argument('--data', default=str(fs.REPO / 'third_party' / 'OpenPCDet' / 'data' / 'diver3d'))
    ap.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))     # leaves cores for training
    a = ap.parse_args()
    lo, _, hi = a.epochs.partition('-')
    jobs, owner = [], []
    for r in a.runs:
        cfg, tag = r.split(':')
        files = [OUT_ROOT / cfg / tag / fs.PRED_FILE.format(e) for e in range(int(lo), int(hi or lo) + 1)]
        files = [f for f in files if f.is_file()]
        if not files:
            print(f'(skipped {r}: no saved predictions)')
            continue
        jobs += [(str(f), a.snap) for f in files]
        owner += [r] * len(files)
    if not jobs:
        sys.exit('no saved predictions found')
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=fs._init, initargs=(a.data,)) as pool:
        for r, out in zip(owner, pool.map(score, jobs)):
            res.setdefault(r, []).append(out)

    def row(label, outs, lim):
        v = [np.mean([o[lim][m] for o in outs]) for m, _ in METRICS]
        return f'  {label:>10s} {v[0]:10.3f} {v[1]:10.3f} {v[2]:7.3f} {v[3]:7.1f}'

    head = f'  {"snap below":>10s} {"AP3D@0.35":>10s} {"AP3D@0.50":>10s} {"SDS":>7s} {"TILT":>7s}'
    for r, outs in res.items():
        print(f'\n{r}  ({len(outs)} epochs)\n{head}')
        for lim in a.snap:
            print(row('none' if lim == 0 else f'{lim:g} deg', outs, lim))
    models = {}
    for r, outs in res.items():
        models.setdefault(r.split(':')[0], []).append(outs)
    for m, runs in models.items():
        if len(runs) < 2:
            continue
        print(f'\n{m}  (mean of {len(runs)} seeds; +- = std over seeds of AP3D@0.35)\n{head}')
        for lim in a.snap:
            per_seed = [np.mean([o[lim]['AP3D@0.35'] for o in outs]) for outs in runs]
            print(row('none' if lim == 0 else f'{lim:g} deg', [o for outs in runs for o in outs], lim)
                  + f'   +-{np.std(per_seed, ddof=1):.3f}')


if __name__ == '__main__':
    main()
