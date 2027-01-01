#!/usr/bin/env python
"""Collect the sonar boxes for the fusion stage (called by queue_folds.sh; CPU only).

    python scripts/make_fusion_boxes.py --data DATA --out DIR --groups A.json B.json C.json --val val.json

X.json holds the boxes of the model trained WITHOUT group X, on group X. Writes DIR/train.json and DIR/val.json and
scores every 4th frame of both with the official tool (as our usual val score): train should now look about as hard as val.
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--groups', nargs=3, required=True, metavar=('A', 'B', 'C'))
ap.add_argument('--val', required=True)
a = ap.parse_args()

repo = Path(__file__).resolve().parent.parent
src = (repo / 'overlay/pcdet/datasets/diver3d/proposals.py').read_text(encoding='utf-8')
space = {}
exec(src[src.index('GROUPS = {'):src.index('COLS =')], space)           # the groups, without importing pcdet
sys.path.insert(0, str(Path(a.data) / 'tools'))
import diver3d_eval as E                                                # noqa: E402

read = lambda p: json.load(open(p, encoding='utf-8'))['results']
split = json.load(open(Path(a.data) / 'splits.json'))
train = {}
for g, path in zip('ABC', a.groups):
    part = read(path)
    scenes = {t.split('/')[0] for t in part}
    assert scenes == set(space['GROUPS'][g]), f'{path} does not hold exactly the scenes of group {g}'
    train.update(part)
parts = {'train': train, 'val': read(a.val)}
os.makedirs(a.out, exist_ok=True)
for name, boxes in parts.items():
    gt_path = Path(a.data) / 'annotations' / f'gt_{name}.json'
    gt = read(gt_path)
    assert set(boxes) == set(gt), f'{name}: {len(boxes)} frames with boxes, {len(gt)} labelled frames'
    assert not {t.split('/')[0] for t in boxes} & set(split['test'])
    out = Path(a.out) / f'{name}.json'
    with open(str(out) + '.part', 'w', encoding='utf-8') as f:
        json.dump({'results': boxes}, f)
    os.replace(str(out) + '.part', out)
    some = sorted(gt)[::4]
    G, P = E.load_boxes(str(gt_path), require_score=False, max_file_mb=0), E.load_boxes(str(out), require_score=True, max_file_mb=0)
    r = E.evaluate({t: G[t] for t in some}, {t: P[t] for t in some}, verbose=False)
    m = r['_meta']
    n = sum(map(len, boxes.values()))
    print(f"{name:5s} {len(boxes)} frames, {n / len(boxes):.1f} boxes per frame | every 4th frame: SDS {r['SDS']:.3f}  AP3D@0.35 {r['AP3D@0.35']:.3f}  "
          f"AP3D@0.50 {r['AP3D@0.50']:.3f} | {m['num_true_positives']} of {m['num_gt_boxes']} divers found", flush=True)
