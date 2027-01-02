"""Side branch for the sonar model: the raw cells of this frame and a few EARLIER ones (docs/HISTORY.md).

    Utonia sees the current frame only, as before -------------------+
    raw cells of frames t, t-1, ... -> small 3D U-Net (this file) ---+-> concatenated -> CenterHead3D

It runs next to the pretrained encoder, not in front of or behind it, so the encoder still gets raw points and the head still
gets the encoder's features unchanged. Why raw cells: the encoder's features are max-pooled into the head's cells, which
loses how many points a cell had and how strong they were; and stacking the cells of 5 frames is what gave APC_TDC its
largest single gain. Here only earlier frames are used.

Input grid (B, 6 x FRAMES, Z, Y, X) from VoxelMeanVFE: per frame log point count, mean and largest intensity, mean offset in the cell.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def raw_cells(points, pc_min, cell, grid, batch_size, frames):
    """points (P, 6): batch, x, y, z, intensity, frame index (0 = now) -> (B, 6 * frames, Z, Y, X)."""
    nx, ny, nz = (int(v) for v in grid)
    u = (points[:, 1:4].float() - pc_min) / cell
    i = torch.floor(u).long()
    f = points[:, 5].round().long()
    keep = ((i >= 0) & (i < grid)).all(1) & (f >= 0) & (f < frames)
    i, u, f, b, s = i[keep], u[keep], f[keep], points[keep, 0].long(), points[keep, 4].float()
    flat = (((b * frames + f) * nz + i[:, 2]) * ny + i[:, 1]) * nx + i[:, 0]
    n = batch_size * frames * nz * ny * nx
    add = lambda v: v.new_zeros(n).index_add_(0, flat, v)
    count = add(torch.ones_like(s))
    d = count.clamp(min=1)
    off = u - i - 0.5                                                          # -0.5 .. 0.5
    out = [torch.log1p(count) / 3, add(s) / d, s.new_zeros(n).scatter_reduce(0, flat, s, 'amax'), *(add(off[:, k]) / d for k in range(3))]
    return torch.stack(out, 1).view(batch_size, frames, nz, ny, nx, 6).permute(0, 1, 5, 2, 3, 4).flatten(1, 2)


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.BatchNorm3d(cout), nn.ReLU())


class SonarHistory(nn.Module):
    """Small 3D U-Net; halves x and y twice (a diver moves up to ~1 m in 4 frames), never z."""

    def __init__(self, frames, out_channels=64, width=32):
        super().__init__()
        w, half = width, (1, 2, 2)
        self.stem = nn.Sequential(conv(6 * frames, w), conv(w, w))
        self.down1 = nn.Sequential(conv(w, 2 * w, half), conv(2 * w, 2 * w))
        self.down2 = nn.Sequential(conv(2 * w, 3 * w, half), conv(3 * w, 3 * w))
        self.up1 = conv(5 * w, 2 * w)
        self.up0 = conv(3 * w, out_channels)

    def forward(self, x):
        a = self.stem(x)
        b = self.down1(a)
        c = self.down2(b)
        b = self.up1(torch.cat([b, F.interpolate(c, b.shape[2:], mode='nearest')], 1))
        return self.up0(torch.cat([a, F.interpolate(b, a.shape[2:], mode='nearest')], 1))
