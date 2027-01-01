"""Photo of a sonar frame, for sonar + camera fusion (docs/FUSION.md). RESEARCH ONLY: the MaCVi challenge
forbids the rig's camera images, so a model that uses this must never be submitted there.

DATA_CONFIG.CAMERA:
    PHOTO_ROOT  folder with Person*/scene_XXXX/camera/frame_NNNNNN.jpg (uScenes); never copied into the repo
    CALIB_FILE  sonar -> camera calibration, one per recording session (extrinsics_uscenes_sessions_cal-v2.yaml)
    MODE        photo (default) | none (sonar only) | wrong (a photo from another scene; a control test)
    DROP_PROB   training only: chance that a frame comes without its photo (default 0)

Adds to each frame:
    photo        (3, 720, 1280) uint8 RGB; zeros when there is none
    photo_ok     1.0 if photo is a real one
    sonar_to_camera  (4, 4) rotation and offset of the session this frame was recorded in
    aug_to_raw   (4, 4) matrix that undoes this frame's flip, yaw and shift. The sonar points are augmented, the
                 photo is not, so every 3D position goes through it before it is projected (DeepFusion's InverseAug).
                 OpenPCDet's lidar_aug_matrix is not used: it leaves our flip out unless a flip along y is also on.
"""
from pathlib import Path

import numpy as np

H, W = 720, 1280


def aug_to_raw(flip, rot, shift):
    """Inverse of: mirror y -> -y, then yaw by rot, then add shift."""
    c, s = np.cos(rot), np.sin(rot)
    A = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1, -1 if flip else 1, 1])
    M = np.eye(4)
    M[:3, :3] = A.T                                    # A is orthogonal
    M[:3, 3] = -A.T @ np.asarray(shift, dtype=np.float64).reshape(3)
    return M.astype(np.float32)


def load_calibration(path):
    """-> {scene: (4, 4)}. The file's lens must be the one written in models/fusion/geometry.py."""
    import yaml

    from ...models.fusion.geometry import DIST, LENS
    with open(path, encoding='utf-8') as f:
        sessions = yaml.safe_load(f)['sessions']
    out = {}
    for name, c in sessions.items():
        K, R = np.array(c['K']), np.array(c['R'])
        assert np.allclose([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], LENS) and np.allclose(c['dist'], DIST), f'{name}: another lens'
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.linalg.det(R) > 0, f'{name}: R is not a rotation'
        T = np.eye(4, dtype=np.float32)
        T[:3, :3], T[:3, 3] = R, c['t']
        for scene in c['scenes']:
            assert scene not in out, f'{scene} is in two sessions'
            out[scene] = T
    return out


class PhotoLoader:
    def __init__(self, cfg, training):
        self.mode = cfg.get('MODE', 'photo')
        assert self.mode in ('photo', 'none', 'wrong'), self.mode
        self.drop = float(cfg.get('DROP_PROB', 0.0)) if training else 0.0
        self.calib = load_calibration(cfg.CALIB_FILE)
        root = Path(cfg.PHOTO_ROOT)
        self.scenes = {p.name: p for p in root.glob('Person*/scene_*')}
        if self.mode != 'none' and not self.scenes:
            raise FileNotFoundError(f'no Person*/scene_* folders in CAMERA.PHOTO_ROOT = {root}')

    def path(self, token):
        scene, frame = token.split('/')
        return self.scenes[scene] / 'camera' / f'frame_{frame}.jpg' if scene in self.scenes else None

    def __call__(self, token, tokens, rng):
        """-> photo, photo_ok. A missing or unreadable photo counts as "no photo", never as an error."""
        blank = np.zeros((3, H, W), dtype=np.uint8), 0.0
        if self.mode == 'none' or (self.drop > 0 and rng.random() < self.drop):
            return blank
        if self.mode == 'wrong':                       # same frame -> same wrong photo, always from another scene
            i, n, scene = tokens.index(token), len(tokens), token.split('/')[0]
            token = next(tokens[(i + n // 2 + k) % n] for k in range(n) if tokens[(i + n // 2 + k) % n].split('/')[0] != scene)
        path = self.path(token)
        if path is None or not path.exists():
            return blank
        import cv2
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return blank
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)), 1.0
