"""Locate low obstacles on a level toy field from a single delivered V25 image."""

import torch
from torch import nn
from torch.nn import functional as F

from . import depth as camera


class ToyDepth(nn.Module):
    """Return eight (forward m, left m, confidence) rows at exposure time.

    The only input is 42x72 optical Z. Fit the local support plane to infer
    tilt and camera height. The score measures geometric support, not a
    calibrated probability. A zero row means no detection.
    """

    def __init__(self, mount=None, pitch_deg=None):
        super().__init__()
        mount, pitch = camera.camera_pose("tof_v25", mount, pitch_deg)
        unit, length = camera._rays(pitch, camera="tof_v25")
        rays = torch.as_tensor(unit * length[:, None], dtype=torch.float32)
        self.register_buffer("mount", torch.tensor(mount, dtype=torch.float32), persistent=False)
        self.register_buffer("rays", rays, persistent=False)
        # Prefer a consistent pixel when adjacent candidates saturate.
        self.register_buffer("tie", torch.linspace(0., .001, len(rays)), persistent=False)
        self.register_buffer("gram", (rays[:, :, None]*rays[:, None]).flatten(1), persistent=False)

    def _plane(self, z, keep):
        # For each nominal ray r, solve the normal equations for r.w = 1/Z.
        # Cofactors keep the small batched 3x3 solve on the device, even with
        # singular frames. Reject poorly constrained, steep or implausible fits.
        count = keep.sum(1, keepdim=True)
        weights = keep.float() / count.clamp_min(1)
        mat = (weights @ self.gram).reshape(-1, 3, 3)
        rhs = (weights / z) @ self.rays
        adj = torch.linalg.cross(mat.roll(-1, 1), mat.roll(1, 1))
        det = (adj[:, 0]*mat[:, 0]).sum(1, keepdim=True)
        coeff = (adj*rhs[:, None]).sum(-1) / det.clamp_min(1.e-7)
        height = torch.rsqrt(coeff.square().sum(1, keepdim=True).clamp_min(1.e-6))
        up = -coeff * height
        ok = ((count >= 64) & (det > 1.e-4) & (up[:, 2:3] > .75)
              & (height > .17) & (height < .60))
        relief = height + z * (up @ self.rays.T)
        return up, relief, ok

    def forward(self, depth):
        """Input [N, 42, 72], in metres. Output [N, 8, 3] in the heading frame."""
        if depth.ndim != 3 or depth.shape[1:] != (camera.HEIGHT, camera.WIDTH):
            raise ValueError("ToyDepth expects [N, 42, 72] optical depth")
        n = depth.shape[0]
        z = depth.float().flatten(1)
        valid = (z >= camera.NEAR) & (z < 1.40)
        z = torch.where(valid, z, 1.)
        _, initial, _ = self._plane(z, valid)
        up, relief, ok = self._plane(z, valid & (initial < .018))
        # Body heading projected onto the estimated plane gives +X. The
        # cross product of the upward normal and heading gives +Y (left).
        nx, ny, nz = up.unbind(1)
        scale = torch.rsqrt((1. - nx.square()).clamp_min(.01))
        zero = torch.zeros_like(nx)
        left = torch.stack((zero, nz, -ny), 1) * scale[:, None]
        ahead = torch.linalg.cross(left, up)
        basis = torch.stack((ahead, left), 1)
        xy = (basis @ self.rays.T)*z[:, None] + (basis @ self.mount)[:, :, None]
        x, y = xy.unbind(1)
        visible = valid & ok & (x >= .35) & (x <= 1.55) & (y.abs() <= .80)
        # Demand support from another elevated pixel. Bound by the largest
        # toy height plus margin to exclude gross discontinuities.
        signal = torch.where(visible & (relief < .10), ((relief-.012)/.018).clamp(0., 1.), 0.)
        features = torch.stack((signal, signal*x, signal*y), 1)
        sums = F.avg_pool2d(features.view(n, 3, camera.HEIGHT, camera.WIDTH), 3, 1, 1,
                            divisor_override=1).flatten(2)
        mass = sums[:, 0]
        score = signal * (mass - signal).clamp(0., 1.)
        rank = score + .01 * mass + self.tie
        local = F.max_pool2d(rank.view(n, 1, camera.HEIGHT, camera.WIDTH), 5, 1, 2).flatten(1)
        peaks = torch.where((score > (.25 + .30*(z-.60).clamp_min(0.))) & (rank == local), rank, 0.)
        value, ids = peaks.topk(16, dim=1)
        # Group peaks in metres, avoiding multiple rows per nearby large toy.
        pos = (sums[:, 1:].transpose(1, 2).gather(1, ids[..., None].expand(-1, -1, 2))
               / mass.gather(1, ids).clamp_min(.01)[..., None])
        delta = pos[:, None] - pos[:, :, None]
        duplicate = (delta.square().sum(-1) < .075**2).tril(-1).any(-1)
        best, idx = value.masked_fill(duplicate, 0.).topk(8, dim=1)
        center = pos.gather(1, idx[..., None].expand(-1, -1, 2))
        conf = score.gather(1, ids.gather(1, idx))
        result = torch.cat((center, conf[..., None]), -1)
        return torch.where((best > 0.)[..., None], result, 0.)
