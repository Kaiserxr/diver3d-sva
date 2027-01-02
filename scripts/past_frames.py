#!/usr/bin/env python
"""Use the sonar points and the earlier frames to improve ready-made boxes. CPU only, nothing is trained (docs/FUSION.md).

    python scripts/past_frames.py --data DATA --train fusion_boxes/train.json --out DIR sonar=fusion_boxes/val.json [name=val_boxes.json ...]

The few numbers below are chosen on the TRAIN boxes (written by models that never saw those scenes), never on val.
Three results per file, all reported separately:
    points    one frame: a box with few sonar points in it loses score (fewer are expected far away)
    past      + the same diver in EARLIER frames: steadier score, size, rotation, height; a short gap is bridged
    offline   the same with later frames too. Needs the future, so never mix it with the other two
Ideas from APC_TDC's public method description (point-count rescoring, per-track averaging); this is our own code.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

START = dict(n0=0, rpow=1.0, gate=0.8, skip=2, w_score=0, a=0.0, prior=0.0, w_dim=0, w_rot=0, w_z=0, w_xy=0, fill=0, decay=0.7)
POINTS = [('n0', [0, 100, 250, 500, 1000, 2000]), ('rpow', [0.0, 1.0, 2.0])]
TRACK = [('a', [0.0, 0.3, 0.5, 0.7, 0.9]), ('w_score', [5, 15, 40, 100]), ('prior', [0.0, 1.0, 3.0, 8.0]), ('w_dim', [0, 5, 15, 50, 200]), ('w_rot', [0, 2, 5, 10, 20]),
         ('w_z', [0, 1, 2, 5]), ('w_xy', [0, 1, 2]), ('fill', [0, 1, 2, 4, 8]), ('decay', [0.5, 0.7, 0.9]), ('gate', [0.5, 0.8, 1.2]), ('skip', [1, 2, 5, 10])]
RZ = np.array([-1., -1., 1.])                              # half a turn about the body axis: the same box


def quat_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read(path):
    """-> {token: (n, 17)}: centre 3 | l, w, h | R row-major 9 | score | points inside (filled later)."""
    out = {}
    for t, bs in json.load(open(path, encoding='utf-8'))['results'].items():
        out[t] = np.array([[*b['center'], *b['dimensions'], *quat_to_R(b['quaternion']).ravel(), b['score'], 0.] for b in bs], float).reshape(-1, 17)
    return out


def count_points(job):
    data, items = job
    res = {}
    for t, b in items:
        scene, frame = t.split('/')
        p = np.fromfile(f'{data}/scenes/{scene}/sonar/frame_{frame}.bin', np.float32).reshape(-1, 4)[:, :3].astype(float) if len(b) else None
        res[t] = [int((np.abs((p - x[:3]) @ x[6:15].reshape(3, 3)) <= x[3:6] / 2).all(1).sum()) for x in b]
    return res


def mean_rotation(Rs):
    """Steady rotation of a track: the most typical one, then the average of those within 60 degrees of it. Flat rows (n, 9)."""
    A = Rs.reshape(-1, 3, 3)
    tr = np.einsum('aij,bij->ab', A, A)
    tr2 = np.einsum('aij,bij->ab', A, A * RZ)
    m = np.maximum(tr, tr2).sum(1).argmax()
    B = np.where((tr2[m] > tr[m])[:, None, None], A * RZ, A)
    B = B[np.maximum(tr[m], tr2[m]) > 2.0]                 # trace 2 = 60 degrees
    U, _, Vt = np.linalg.svd(B.sum(0))
    return (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).ravel()


def link(frames, gate, skip):
    """frames {number: (n, 17)} -> tracks, each a list of (frame, row). Goes forward in time only."""
    live, done = [], []
    for f in sorted(frames):
        b = frames[f]
        keep = []
        for tr in live:
            (keep if f - tr[-1][0] <= skip + 1 else done).append(tr)
        live = keep
        free_b, free_t = set(range(len(b))), set(range(len(live)))
        if len(b) and live:
            d = np.linalg.norm(b[:, None, :3] - np.array([tr[-1][1][:3] for tr in live])[None], axis=-1)
            for k in np.argsort(d, axis=None, kind='stable'):
                i, j = divmod(int(k), len(live))
                if d[i, j] > gate:
                    break
                if i in free_b and j in free_t:
                    live[j].append((f, b[i]))
                    free_b.discard(i), free_t.discard(j)
        live += [[(f, b[i])] for i in sorted(free_b)]
    return done + live


def rescore(b, p):
    if p['n0'] == 0 or len(b) == 0:
        return b
    b = b.copy()
    n = b[:, 16] * (np.linalg.norm(b[:, :3], axis=1) / 3) ** p['rpow']
    b[:, 15] *= n / (n + p['n0'])
    return b


def improve(boxes, p, mode, only=None):
    """boxes {token: (n, 17)} -> same, mode points | past | offline. only: the frames that are needed (tracks still use all)."""
    boxes = {t: rescore(b, p) for t, b in boxes.items()}
    if mode == 'points':
        return boxes
    scenes, out = {}, {t: [] for t in (boxes if only is None else only)}
    for t, b in boxes.items():
        s, f = t.split('/')
        scenes.setdefault(s, {})[int(f)] = b
    both = mode == 'offline'
    for s, frames in scenes.items():
        for tr in link(frames, p['gate'], p['skip']):
            F, X = np.array([f for f, _ in tr]), np.array([x for _, x in tr])

            def near(f, w):                                # members of the track this frame may look at
                return X[np.searchsorted(F, f - w):np.searchsorted(F, f + w if both else f, 'right')]

            def smooth(f, x):
                x = x.copy()
                if p['w_score'] and p['a']:
                    first, last = max(f - p['w_score'], F[0]), min(f + p['w_score'], F[-1]) if both else f
                    x[15] = (1 - p['a']) * x[15] + p['a'] * near(f, p['w_score'])[:, 15].sum() / (last - first + 1 + p['prior'])      # missed frames count as 0
                for w, cut in ((p['w_xy'], slice(0, 2)), (p['w_z'], slice(2, 3)), (p['w_dim'], slice(3, 6))):
                    if w:
                        x[cut] = np.median(near(f, w)[:, cut], axis=0)
                if p['w_rot']:
                    x[6:15] = mean_rotation(near(f, p['w_rot'])[:, 6:15])
                return x

            for k, f in enumerate(F):
                last = f if both and k + 1 == len(F) else min(f + p['fill'], F[k + 1] - 1 if k + 1 < len(F) else 10 ** 9)
                want = [g for g in range(f, last + 1) if g in frames and f'{s}/{g:06d}' in out]
                if not want:
                    continue
                y = smooth(f, X[k])
                if want[0] == f:
                    out[f'{s}/{f:06d}'].append(y)
                # bridge a gap: the last box stays for a few frames. Online: also when the track has ended, as that is not known yet
                for g in want[int(want[0] == f):]:
                    z = y.copy()
                    z[15] *= p['decay'] ** (g - f)
                    here = frames[g]
                    if len(here) == 0 or np.linalg.norm(here[:, :3] - z[:3], axis=1).min() > 0.5:
                        out[f'{s}/{g:06d}'].append(z)
    return {t: np.array(sorted(b, key=lambda x: -x[15])).reshape(-1, 17) for t, b in out.items()}


def write_boxes(path, boxes):
    """Submission format, as queue_folds.sh writes it."""
    def q(R):
        R = R.reshape(3, 3)
        K = np.array([[R[0, 0] + R[1, 1] + R[2, 2], 0, 0, 0], [R[2, 1] - R[1, 2], R[0, 0] - R[1, 1] - R[2, 2], 0, 0],
                      [R[0, 2] - R[2, 0], R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0],
                      [R[1, 0] - R[0, 1], R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1]]]) / 3
        v = np.linalg.eigh(K, UPLO='L')[1][:, -1]                                # (w, x, y, z)
        return (v if v[0] >= 0 else -v).tolist()
    out = {t: [{'center': x[:3].tolist(), 'dimensions': x[3:6].tolist(), 'quaternion': q(x[6:15]), 'score': float(min(max(x[15], 0), 1))} for x in b] for t, b in boxes.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({'results': out}, open(path, 'w', encoding='utf-8'))


def score(data, gt, boxes, step, bev=True):
    sys.path.insert(0, f'{data}/tools')
    import diver3d_eval as E
    if not bev:
        E.iou_bev = lambda a, b: 0.0                       # SDS does not use the bird's-eye view; saves time in the worker processes
    some = sorted(gt)[::step]
    make = lambda x: E.Box(x[:3], x[3:6], x[6:15].reshape(3, 3), float(x[15]))
    G = {t: [E._box_from_record(b, False) for b in gt[t]] for t in some}
    return E.evaluate(G, {t: [make(x) for x in boxes[t]] for t in some}, verbose=False)


CTX, TUNE_STEP = {}, 12                                   # every 12th train frame is scored while choosing (1,739 frames)


def setup(data, split, boxes):
    gt = json.load(open(f'{data}/annotations/gt_{split}.json', encoding='utf-8'))['results']
    CTX.update(data=data, boxes=boxes, gt={t: gt[t] for t in sorted(gt)[::TUNE_STEP]})


def trial(job):
    p, mode = job
    return score(CTX['data'], CTX['gt'], improve(CTX['boxes'], p, mode, CTX['gt']), 1, bev=False)['SDS']


def choose(pool, p, mode, table, rounds):
    """One number at a time, keep what raises the SDS of the TRAIN boxes by at least 0.0005."""
    best = trial_one = list(pool.map(trial, [(p, mode)]))[0]
    for _ in range(rounds):
        before = best
        for name, values in table:
            tries = [{**p, name: v} for v in values if v != p[name]]
            if name == 'a':                                # a score window is needed before its weight can matter
                tries = [{**q, 'w_score': q['w_score'] or 15} for q in tries]
            got = list(pool.map(trial, [(q, mode) for q in tries]))
            k = int(np.argmax(got))
            if got[k] > best + 0.0005:
                best, p = got[k], tries[k]
        if best < before + 0.001:
            break
    print(f'  {mode:8s} train SDS {trial_one:.4f} -> {best:.4f}', flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--write', help='also write DIR/train.json and DIR/val.json: the boxes after "past", from --train and the first val file, as input for the photo stage')
    ap.add_argument('--only-given', action='store_true', help='just score the files as they are')
    ap.add_argument('val', nargs='+', metavar='NAME=FILE')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def load(path):
        b = read(path)
        items = sorted(b.items())
        with ProcessPoolExecutor(a.jobs) as ex:
            for res in ex.map(count_points, [(a.data, items[k::a.jobs * 4]) for k in range(a.jobs * 4)]):
                for t, n in res.items():
                    b[t][:, 16] = n
        return b

    test = set(json.load(open(f'{a.data}/splits.json'))['test'])
    chosen = out / 'chosen_on_train.json'
    if chosen.exists():
        P = json.load(open(chosen))
        print(f'numbers chosen earlier: {chosen} (delete it to choose again)')
    else:
        train = load(a.train)
        assert not {t.split('/')[0] for t in train} & test
        print(f'choosing on {len(train)} train frames ({time.time() - t0:.0f} s)', flush=True)
        with ProcessPoolExecutor(a.jobs, initializer=setup, initargs=(a.data, 'train', train)) as pool:
            P = {'points': choose(pool, dict(START), 'points', POINTS, a.rounds)}
            for mode in ('past', 'offline'):
                P[mode] = choose(pool, P['points'], mode, TRACK, a.rounds)
        json.dump(P, open(chosen, 'w'), indent=1)
    for m in P:
        print(f'  {m}: ' + ' '.join(f'{k}={v}' for k, v in P[m].items() if v != START[k] or k == 'n0'))

    gt = json.load(open(f'{a.data}/annotations/gt_val.json', encoding='utf-8'))['results']
    if a.write:
        write_boxes(Path(a.write) / 'train.json', improve(load(a.train), P['past'], 'past'))
        write_boxes(Path(a.write) / 'val.json', improve(load(a.val[0].split('=', 1)[1]), P['past'], 'past'))
        print(f'boxes after "past" written to {a.write}')
    rows, jobs = [], []
    with ProcessPoolExecutor(a.jobs) as ex:
        for spec in a.val:
            name, path = spec.split('=', 1)
            b = load(path)
            assert set(b) == set(gt), f'{path}: {len(b)} frames, but all {len(gt)} val frames are needed (DATA_CONFIG.SUBSAMPLE.test 1)'
            for mode in ('as given', 'points', 'past', 'offline')[:1 if a.only_given else 4]:
                new = b if mode == 'as given' else improve(b, P[mode], mode)
                if mode != 'as given':
                    np.savez_compressed(out / f'{name}_{mode}.npz', **{t.replace('/', '_'): x[:, :16].astype(np.float32) for t, x in new.items() if len(x)})
                jobs.append((name, mode, [ex.submit(score, a.data, gt, new, step) for step in (4, 1)]))
        print(f'\n{"val boxes":22s} {"":9s} | every 4th frame: SDS  AP.35  AP.50 | all frames: SDS  AP.35  AP.50   ATE   ASE  AOE3D')
        for name, mode, (q, f) in jobs:
            q, f = q.result(), f.result()
            print(f'{name:22s} {mode:9s} |          {q["SDS"]:.4f}  {q["AP3D@0.35"]:.3f}  {q["AP3D@0.50"]:.3f} |     {f["SDS"]:.4f}  {f["AP3D@0.35"]:.3f}  '
                  f'{f["AP3D@0.50"]:.3f} {f["ATE_m"]:.3f} {f["ASE"]:.3f} {f["AOE3D_deg"]:5.1f}', flush=True)
            rows.append({'boxes': name, 'mode': mode, 'quarter': {k: v for k, v in q.items() if k != '_meta'}, 'all': {k: v for k, v in f.items() if k != '_meta'}})
    json.dump(rows, open(out / 'scores.json', 'w'), indent=1)
    print(f'\ndone in {(time.time() - t0) / 60:.1f} min; scores in {out / "scores.json"}')


if __name__ == '__main__':
    main()
