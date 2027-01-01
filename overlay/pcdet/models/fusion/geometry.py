"""Where a sonar box is in the photo, and how much two tilted boxes overlap (docs/FUSION.md)."""
import torch

# Lens of the uScenes camera at 1280 x 720 (uScenes paper, Table II): fx, fy, cx, cy | k1, k2, p1, p2, k3
LENS = (922.261619665, 920.864914444, 694.05896885, 387.332395799)
DIST = (-0.349595584842, 0.319228422849, -0.004518539593, -0.005072261612, -0.201692910507)
R_CULL = 1.03                                              # the lens formula folds back beyond this distance from the axis
MIN_DEPTH = 0.15                                           # m; nearer (or behind) is clamped


def project(xyz, sonar_to_camera):
    """xyz (..., 3) in the raw sonar frame, sonar_to_camera (..., 4, 4) -> pixels (..., 2), depth (...)."""
    T = sonar_to_camera.to(xyz.dtype)
    cam = (T[..., :3, :3] @ xyz[..., None])[..., 0] + T[..., :3, 3]
    z = cam[..., 2].clamp(min=MIN_DEPTH)
    x, y = cam[..., 0] / z, cam[..., 1] / z
    k1, k2, p1, p2, k3 = DIST
    r2 = (x * x + y * y).clamp(max=R_CULL ** 2)
    f = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    u = LENS[0] * (x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + LENS[2]
    v = LENS[1] * (y * f + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + LENS[3]
    return torch.stack([u, v], -1), cam[..., 2]


def corners(center, lwh, R):
    """(..., 3), (..., 3), (..., 3, 3) -> (..., 8, 3)."""
    s = torch.tensor([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)], dtype=lwh.dtype, device=lwh.device)
    return (s * lwh[..., None, :]) @ R.transpose(-1, -2) + center[..., None, :]


def boxes_to_photo(center, lwh, R, aug_to_raw, sonar_to_camera, hw=(720, 1280)):
    """Augmented boxes (B, Q, ...), two matrices per frame (B, 4, 4) -> window (B, Q, 4) = centre u, v and half width, height in pixels (cut at the
    photo's edge), and visible (B, Q)."""
    c = corners(center, lwh, R)                            # (B, Q, 8, 3)
    M, T = aug_to_raw[:, None], sonar_to_camera[:, None, None]
    uv, _ = project(c @ M[..., :3, :3].transpose(-1, -2) + M[..., None, :3, 3], T)
    _, depth = project(center[..., None, :] @ M[..., :3, :3].transpose(-1, -2) + M[..., None, :3, 3], T)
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
