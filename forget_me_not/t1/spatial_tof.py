"""Camera-only front relief for the T1 V25 policy, in metres.

Assumes a locally flat floor. Estimate the plane from this exposure alone,
including camera pitch/roll. No simulator pose, box, label or state history
is available here. Use the same estimator on real and simulated ToF frames.
"""
from functools import lru_cache
import math

import torch

from .depth import FAR, HEIGHT, NEAR, V25_HFOV, V25_VFOV, WIDTH

# Include the lower image and four rows above the optical axis for body pitch.
_START = HEIGHT // 2 - 4
_CHUNK = 256
_MIN_SUPPORT = 64


@lru_cache(maxsize=8)
def _rays(device):
    # Axial depth Z multiplies (forward, left, up) = (1, u, v).
    def axis(n, fov):
        pixels = torch.arange(n, dtype=torch.float32, device=device)
        return (1. - (pixels + .5) * (2. / n)) * math.tan(math.radians(fov / 2))

    v, u = torch.meshgrid(axis(HEIGHT, V25_VFOV)[_START:], axis(WIDTH, V25_HFOV), indexing="ij")
    p, q = u[::2, ::2].flatten(), v[::2, ::2].flatten()
    # Precomputed moments avoid a batched solver, device synchronization,
    # and TF32 rounding in the plane fit.
    moments = torch.stack((torch.ones_like(p), p, q, p*p, p*q, q*q))
    return u.flatten(), v.flatten(), moments


def _plane(z, moments):
    # On a plane, 1/Z = a + b*u + c*v. Eliminate the intercept and solve
    # the centered 2x2 normal equations on a half-resolution sample in XY.
    valid = (z >= NEAR) & (z < 1.65)
    inv = torch.where(valid, z.reciprocal(), 0.)
    weights = valid.float()
    for iteration in range(3):
        n, su, sv, suu, suv, svv = (weights[:, None]*moments).sum(-1).unbind(1)
        t, tu, tv = ((weights*inv)[:, None]*moments[:3]).sum(-1).unbind(1)
        k = n.clamp_min(1.).reciprocal()
        uu, uv, vv = suu - su*su*k, suv - su*sv*k, svv - sv*sv*k
        du, dv = tu - su*t*k, tv - sv*t*k
        det = uu*vv - uv*uv
        denom = det.clamp_min(1.e-6)
        b, c = (du*vv - dv*uv)/denom, (dv*uu - du*uv)/denom
        a = (t - b*su - c*sv)*k
        norm = (a*a + b*b + c*c).sqrt().clamp_min(1.e-6)
        if iteration < 2:
            # Suppress raised surfaces, retaining a small weight for
            # recovery when the first estimate cuts through a toy.
            fit = a[:, None] + b[:, None]*moments[1] + c[:, None]*moments[2]
            h = (1. - fit*z)/norm[:, None]
            weights = valid*.01 + (valid & (h < .012) & (h > -.04))

    # Reject narrow strips, insufficient support, vertical surfaces and
    # planes outside the plausible 22–45 cm T1 camera height envelope.
    ok = ((n >= _MIN_SUPPORT) & (det*k*k > .001) & (c < -.65*norm)
          & (norm >= 1./.45) & (norm <= 1./.22))
    return (a/norm)[:, None], (b/norm)[:, None], (c/norm)[:, None], norm.reciprocal()[:, None], ok[:, None]


def _relief(images, mount_xy):
    u, v, moments = _rays(images.device)
    z = images[:, _START:, :].float()
    z = torch.where(torch.isfinite(z), z, FAR)
    nx, ny, nz, offset, ok = _plane(z[:, ::2, ::2].flatten(1), moments)
    z = z.flatten(1)
    down = nx + ny*u + nz*v
    h = offset - down*z
    # Use the horizontal projection of the optical axis as forward and
    # the orthogonal horizontal direction as left. Yaw is body-relative.
    scale = (ny.square() + nz.square()).clamp_min(1.e-6).rsqrt()
    x = mount_xy[0] + (1. - nx*down)*scale*z
    y = mount_xy[1] + (ny*v - nz*u)*scale*z
    # Same X-major 3x9 front cells as the last 27 toy_map targets.
    ix, iy = ((x - .40)/.30).floor(), ((y + .54)/.12).floor()
    valid = (ok & (z >= NEAR) & (z < 1.65) & (h > .0125)
             & (ix >= 0) & (ix < 3) & (iy >= 0) & (iy < 9))
    index = (ix*9 + iy).long().clamp_(0, 26)
    out = z.new_zeros((len(z), 27))
    out.scatter_reduce_(1, index, torch.where(valid, h.clamp_max(.08), 0.), reduce="amax")
    return out


@torch.no_grad()
def relief_grid(depth, *, mount_xy=(.286, 0.)):
    """Return [..., 27] float32 top relief from [..., 42, 72] or [..., 3024].

    Inputs are reduced V25 optical Z in metres. Supply the nominal mounting
    offset in body metres, never the episode-specific simulated extrinsics.
    Zeros include unseen cells and failed fits. This is an observation feature,
    not a guarantee of traversability. Invoke only for new camera frames.
    """
    if depth.shape[-2:] == (HEIGHT, WIDTH):
        shape = depth.shape[:-2]
    elif depth.shape[-1:] == (HEIGHT * WIDTH,):
        shape = depth.shape[:-1]
    else:
        raise ValueError("Expected reduced 42x72 V25 optical depth or 3024 flattened values")
    if depth.numel() == 0:
        return depth.new_zeros((*shape, 27), dtype=torch.float32)
    images = depth.reshape(-1, HEIGHT, WIDTH)
    with torch.autocast(device_type=depth.device.type, enabled=False):
        if len(images) <= _CHUNK:
            out = _relief(images, mount_xy)
        else:
            out = torch.cat([_relief(part, mount_xy) for part in images.split(_CHUNK)])
    return out.reshape(*shape, 27)
