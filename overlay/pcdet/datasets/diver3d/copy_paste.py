"""Copy-paste and small-tilt augmentation for Diver3D (training only, numpy only).

Copy-paste: cut a labelled diver out of one training frame and put it into another, seen from the same side:
turned about the sonar's vertical axis to a new bearing and moved along its line of sight. Every diver keeps its
full rotation, so this works for the yaw-only and the 6D head alike (boxes are made afterwards).

Adapted from APC_TDC, code/d3d/data.py, paste_divers / augment (https://github.com/seantangth/
Diver3D-MaCVi2027-APC_TDC, commit 7d444da, MIT licence, copyright 2026 Tze-Hsiang Tang). Same: bearing and range
ranges, thinning with distance, the shadow behind a pasted diver, the 1.3 m gap, pitch / roll +-3 deg half of the time.
Different here:
    - a frame is filled up to a random 1..MAX_DIVERS divers instead of 4 going down to 1 at the end of training
      (we stop at epoch 12 of 20, so that schedule would never reach its end)
    - postures are drawn equally often (upright < 30 deg, tilted 30-60, flat >= 60)
    - a paste is refused if it would hide more than 20% of a labelled diver's points, or if more than 25% of its
      own points would lie behind something nearer (APC compares box centres only)
    - no point cache: the source frame is read when it is needed (~7,000 points)
"""
import numpy as np

from .diver3d_utils import posture_of, quat_to_rotmat

MIN_POINTS, MIN_KEPT = 50, 30             # points a source diver needs / still needs after thinning
FOV_BEARING, FOV_ELEV = 45.0, 20.0        # half field of view, deg
CELL = 2.0                                # deg, angular cells of the "is something in front" test


def rot(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i] = R[j, j] = c
    R[i, j], R[j, i] = -s, s
    return R


def polar(xyz):
    """bearing (deg), elevation (deg), range (m)."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    flat = np.hypot(xyz[:, 0], xyz[:, 1])
    return np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), np.degrees(np.arctan2(xyz[:, 2], flat)), np.hypot(flat, xyz[:, 2])


def in_box(xyz, c, d, R):
    return (np.abs((xyz.astype(np.float64) - c) @ R) <= d / 2).all(1)


def _cells(b, e):
    ib = np.clip(((b + 50) / CELL).astype(int), 0, 49)
    ie = np.clip(((e + 25) / CELL).astype(int), 0, 24)
    return ib * 25 + ie


class CopyPaste:
    def __init__(self, gt, tokens, read_points, pc_range, max_divers=4):
        """gt: {token: [box record]}; tokens: the training frames; read_points(token) -> (N, >= 3)."""
        self.read, self.max_divers = read_points, max_divers
        self.lo, self.hi = np.array(pc_range[:3], float), np.array(pc_range[3:], float)
        src = [(t, b) for t in tokens for b in gt[t]]
        self.src = [t for t, _ in src]
        self.gt, self.iid = gt, [b.get('instance_id') for _, b in src]
        self.c = np.array([b['center'] for _, b in src], float)
        self.d = np.array([b['dimensions'] for _, b in src], float)
        self.R = np.array([quat_to_rotmat(b['quaternion']) for _, b in src])
        post = np.array([posture_of(b['quaternion']) for _, b in src])
        self.by_posture = [np.flatnonzero(post == k) for k in range(3)]
        self.by_posture = [i for i in self.by_posture if len(i)]

    def _candidate(self, rng):
        """A source diver and its new place: (index, centre, rotation, turn, range factor), or None if it does not fit."""
        ids = self.by_posture[rng.integers(len(self.by_posture))]
        k = int(ids[rng.integers(len(ids))])
        b0 = polar(self.c[k])[0][0]
        turn = rng.uniform(-40, 40) - b0 if rng.random() < 0.8 else rng.uniform(-8, 8)
        s = rng.uniform(0.85, 1.3)
        Rg = rot(2, turn)
        c = Rg @ self.c[k] * s
        b, e, _ = polar(c)
        ok = abs(b[0]) < FOV_BEARING - 3 and abs(e[0]) < FOV_ELEV - 2 and \
            (c > self.lo + [0.6, 0.5, 0.4]).all() and (c < self.hi - [0.6, 0.5, 0.4]).all()
        return (k, c, Rg @ self.R[k], s) if ok else None

    def _paste_past(self, past, k, c, Rn, s, rng):
        """The same diver in the earlier frames of its own recording, moved exactly as in the current frame, so its motion is real.
        past: [(frames back, points)], changed in place. Not there earlier: nothing is pasted in that frame."""
        Rg = Rn @ self.R[k].T
        scene, frame = self.src[k].split('/')
        for n, (back, pts) in enumerate(past):
            t = f'{scene}/{max(int(frame) - back, 0):06d}'
            old = [b for b in self.gt.get(t, []) if b.get('instance_id') == self.iid[k]]
            if self.iid[k] is None or not old:
                continue
            src = self.read(t)
            src = src[in_box(src[:, :3], np.array(old[0]['center'], float), np.array(old[0]['dimensions'], float), quat_to_rotmat(old[0]['quaternion']))]
            if s > 1:
                src = src[rng.random(len(src)) < s ** -2]
            if len(src) < 10:
                continue
            new = src.copy()
            new[:, :3] = (src[:, :3].astype(np.float64) - self.c[k]) @ Rg.T + c
            nb, ne, nr = polar(new[:, :3])
            pb, pe, pr = polar(pts[:, :3])
            gone = (pr > nr.min() - 0.2) & (pb > nb.min() - 0.5) & (pb < nb.max() + 0.5) & (pe > ne.min() - 0.5) & (pe < ne.max() + 0.5)
            past[n] = (back, np.concatenate([pts[~gone], new]))

    def paste_one(self, pts, C, D, R, rng, tries=20, past=None):
        for _ in range(tries):
            cand = self._candidate(rng)
            if cand is None:
                continue
            k, c, Rn, s = cand
            if len(C) and np.linalg.norm(C - c, axis=1).min() < 1.3:
                continue
            src = self.read(self.src[k])
            src = src[in_box(src[:, :3], self.c[k], self.d[k], self.R[k])]
            if len(src) < MIN_POINTS:
                continue
            if s > 1:                                              # farther away: fewer beams hit it
                src = src[rng.random(len(src)) < s ** -2]
            if len(src) < MIN_KEPT:
                continue
            xyz = (src[:, :3].astype(np.float64) - self.c[k]) @ self.R[k] @ Rn.T + c
            nb, ne, nr = polar(xyz)
            pb, pe, pr = polar(pts[:, :3])
            near = np.full(50 * 25, np.inf)
            np.minimum.at(near, _cells(pb, pe), pr)
            if (near[_cells(nb, ne)] < nr - 0.3).mean() > 0.25:    # it would stand behind something
                continue
            gone = (pr > nr.min() - 0.2) & (pb > nb.min() - 0.5) & (pb < nb.max() + 0.5) & \
                   (pe > ne.min() - 0.5) & (pe < ne.max() + 0.5)   # its acoustic shadow
            gone |= in_box(pts[:, :3], c, self.d[k], Rn)
            hides = False
            for j in range(len(C)):
                m = in_box(pts[:, :3], C[j], D[j], R[j])
                hides |= m.any() and gone[m].mean() > 0.2
            if hides:
                continue
            new = src.copy()
            new[:, :3] = xyz
            pts = np.concatenate([pts[~gone], new])
            if past:
                self._paste_past(past, k, c, Rn, s, rng)
            return pts, np.vstack([C, c]), np.vstack([D, self.d[k]]), np.concatenate([R, Rn[None]])
        return pts, C, D, R

    def __call__(self, pts, C, D, R, rng, past=None):
        for _ in range(int(rng.integers(1, self.max_divers + 1)) - len(C)):
            pts, C, D, R = self.paste_one(pts, C, D, R, rng, past=past)
        return pts, C, D, R


def small_tilt(pts, C, R, rng, max_deg, prob=0.5):
    """Tip the whole scene about the sonar (pitch and roll, each up to max_deg). Yaw is OpenPCDet's own augmentation."""
    if rng.random() >= prob:
        return pts, C, R
    G = rot(1, rng.uniform(-max_deg, max_deg)) @ rot(0, rng.uniform(-max_deg, max_deg))
    pts = pts.copy()
    pts[:, :3] = pts[:, :3].astype(np.float64) @ G.T
    return pts, C @ G.T, G @ R
