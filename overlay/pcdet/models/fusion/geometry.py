"""Where a sonar box is in the photo, and how much two tilted boxes overlap (docs/FUSION.md)."""
import torch

# Lens of the uScenes camera at 1280 x 720 (uScenes paper, Table II): fx, fy, cx, cy | k1, k2, p1, p2, k3
LENS = (922.26, 920.86, 694.06, 387.33)
DIST = (-0.3496, 0.3192, -0.0045, -0.0051, -0.2017)
# Sonar -> camera. NOT official: fitted by us on 206 training frames (3D diver box against the photo's 2D box).
# Centre error, median: train 53 px, val 88 px, and it differs from scene to scene (docs/FUSION.md).
# Three rotations (rad, about the camera's right / down / forward axes), then the offset (m).
SONAR_TO_CAMERA = (-0.09076, -0.02967, -0.00349, 0.198, 0.028, 0.492)
AXES = ((0., -1., 0.), (0., 0., -1.), (1., 0., 0.))       # sonar x forward, y left, z up -> camera right, down, forward
MIN_DEPTH = 0.15                                           # m; nearer (or behind) is clamped


def rotvec_to_matrix(v):
    v = torch.as_tensor(v)
    x, y, z = v
    o = torch.zeros((), dtype=v.dtype, device=v.device)
    return torch.linalg.matrix_exp(torch.stack([torch.stack([o, -z, y]), torch.stack([z, o, -x]), torch.stack([-y, x, o])]))


def project(xyz, calib=SONAR_TO_CAMERA):
    """xyz (..., 3) in the raw sonar frame -> pixels (..., 2), depth (...)."""
    k = torch.as_tensor(calib, dtype=torch.float64, device=xyz.device)
    R = (rotvec_to_matrix(k[:3]) @ torch.tensor(AXES, dtype=torch.float64, device=xyz.device)).to(xyz.dtype)
    cam = xyz @ R.T + k[3:].to(xyz.dtype)
    z = cam[..., 2].clamp(min=MIN_DEPTH)
    x, y = cam[..., 0] / z, cam[..., 1] / z
    k1, k2, p1, p2, k3 = DIST
    r2 = (x * x + y * y).clamp(max=0.55)                   # the lens polynomial folds back outside the photo
    f = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    u = LENS[0] * (x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + LENS[2]
    v = LENS[1] * (y * f + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + LENS[3]
    return torch.stack([u, v], -1), cam[..., 2]


def corners(center, lwh, R):
    """(..., 3), (..., 3), (..., 3, 3) -> (..., 8, 3)."""
    s = torch.tensor([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)], dtype=lwh.dtype, device=lwh.device)
    return (s * lwh[..., None, :]) @ R.transpose(-1, -2) + center[..., None, :]


def boxes_to_photo(center, lwh, R, aug_to_raw, hw=(720, 1280)):
    """Augmented boxes (B, Q, ...) -> window (B, Q, 4) = centre u, v and half width, height in pixels (cut at the
    photo's edge), and visible (B, Q)."""
    c = corners(center, lwh, R)                            # (B, Q, 8, 3)
    M = aug_to_raw[:, None]
    uv, _ = project(c @ M[..., :3, :3].transpose(-1, -2) + M[..., None, :3, 3])
    _, depth = project(center[..., None, :] @ M[..., :3, :3].transpose(-1, -2) + M[..., None, :3, 3])
    lim = uv.new_tensor([hw[1], hw[0]])
    lo, hi = uv.amin(-2), uv.amax(-2)
    visible = (depth[..., 0] > MIN_DEPTH) & (hi > 0).all(-1) & (lo < lim).all(-1)
    lo, hi = torch.minimum(lo.clamp(min=0), lim), torch.minimum(hi.clamp(min=0), lim)
    return torch.cat([(lo + hi) / 2, (hi - lo) / 2], -1), visible


@torch.no_grad()
def iou_3d(ca, sa, Ra, cb, sb, Rb, n=16):
    """Overlap of tilted boxes, (A) x (B): n^3 points of each a-box are tested against each b-box.
    For training targets only (error about 0.01); results are always scored with the official tool."""
    if len(ca) == 0 or len(cb) == 0:
        return ca.new_zeros(len(ca), len(cb))
    t = (torch.arange(n, device=ca.device, dtype=ca.dtype) + .5) / n - .5
    g = torch.stack(torch.meshgrid(t, t, t, indexing='ij'), -1).view(-1, 3)
    p = (g * sa[:, None]) @ Ra.transpose(1, 2) + ca[:, None]                       # (A, n^3, 3)
    q = torch.einsum('abpi,bij->abpj', p[:, None] - cb[None, :, None], Rb)         # in each b-box's own axes
    inside = (q.abs() <= sb[None, :, None] / 2).all(-1).to(ca.dtype).mean(-1)
    va, vb = sa.prod(-1)[:, None], sb.prod(-1)[None]
    inter = inside * va
    return inter / (va + vb - inter).clamp(min=1e-6)
