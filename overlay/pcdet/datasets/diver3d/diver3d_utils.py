"""
Box conversions between Diver3D (full SO(3)) and OpenPCDet (yaw-only, or yaw box + full rotation). numpy only.

OpenPCDet box: (x, y, z, dx, dy, dz, heading), z = box centre, dz vertical.
Diver3D box:   centre, dimensions (length, width, height) along R = [ex ey ez], quaternion (w, x, y, z).
"""

import numpy as np

_CORNERS = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])


def quat_to_rotmat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def so3_to_yaw_box(center, dimensions, quaternion):
    """Tightest yaw-only box enclosing the SO(3) box.

    Heading is the principal horizontal direction of the 8 corners, so dx is the
    longest horizontal extent (a lying diver gets dx ~ body length, dz ~ thickness).
    """
    R = quat_to_rotmat(quaternion)
    corners = (_CORNERS * np.asarray(dimensions)) @ R.T + np.asarray(center)
    xy = corners[:, :2] - corners[:, :2].mean(0)
    _, vecs = np.linalg.eigh(xy.T @ xy)
    d = vecs[:, 1]
    yaw = np.arctan2(d[1], d[0])
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    local = corners @ Rz                      # corners in the yawed frame
    lo, hi = local.min(0), local.max(0)
    ctr = Rz @ ((lo + hi) / 2)
    return np.array([*ctr, *(hi - lo), yaw], dtype=np.float32)


# ---- full-rotation boxes (DATA_CONFIG.SO3_BOXES, for CenterHead3D with SO3: True) ----
# gt row: yaw box (7) | 2 zeros | length, width, height (3) | ez (3) | ex (3)
# The yaw box still goes through OpenPCDet's augmentation, range mask and NMS, and draws the heatmap.
# The 2 zeros sit where OpenPCDet expects a velocity, which its augmentations rotate and flip; they
# leave later columns alone, so ez / ex are augmented by augment_so3_rows afterwards.
# The yaw box encloses a symmetric box, so both have the same centre.
SO3_COLS = 18


def so3_gt_row(center, dimensions, quaternion):
    R = quat_to_rotmat(quaternion)
    return np.array([*so3_to_yaw_box(center, dimensions, quaternion), 0, 0, *dimensions, *R[:, 2], *R[:, 0]],
                    dtype=np.float32)


def augment_so3_rows(boxes, flip=False, rot=0.0):
    """Apply the frame's left-right mirror (y -> -y), then its yaw rotation, to ez and ex. In place.

    A mirrored diver is still a right-handed box if its left and right swap: ez and ex are mirrored,
    and ey = ez x ex then comes out as minus the mirrored ey (extents unchanged).
    """
    c, s = np.cos(rot), np.sin(rot)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    for a in (12, 15):
        v = boxes[:, a:a + 3].astype(np.float64)
        if flip:
            v[:, 1] *= -1
        boxes[:, a:a + 3] = v @ Rz.T
    return boxes


def rotmat_to_quat(R):
    """3x3 rotation -> (w, x, y, z), w >= 0 (largest-component method, safe at 180 deg)."""
    m = np.asarray(R, dtype=np.float64)
    K = np.array([
        [m[0, 0] + m[1, 1] + m[2, 2], m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]],
        [m[2, 1] - m[1, 2], m[0, 0] - m[1, 1] - m[2, 2], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]],
        [m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], m[1, 2] + m[2, 1]],
        [m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1]]])
    q = np.linalg.eigh(K)[1][:, -1]
    return q if q[0] >= 0 else -q


def so3_box_to_record(box, score):
    """CenterHead3D SO3 prediction (yaw box 7 | l, w, h | R row-major 9) -> submission record."""
    return {
        "center": [float(v) for v in box[:3]],
        "dimensions": [float(v) for v in box[7:10]],
        "quaternion": [float(v) for v in rotmat_to_quat(np.asarray(box[10:19]).reshape(3, 3))],
        "score": float(score),
    }


def yaw_box_to_record(box, score):
    """OpenPCDet yaw box -> Diver3D submission record (R = Rz(yaw), so ez is sonar z-up)."""
    x, y, z, dx, dy, dz, yaw = [float(v) for v in box[:7]]
    return {
        "center": [x, y, z],
        "dimensions": [dx, dy, dz],
        "quaternion": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))],
        "score": float(score),
    }
