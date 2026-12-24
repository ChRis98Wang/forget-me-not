"""Camera-only front relief for the T1 V25 policy, in metres.

Assumes a locally flat floor. Estimate the plane from this exposure alone,
including camera pitch/roll. No simulator pose, box, label or state history
is available here. Use the same estimator on real and simulated ToF frames.
"""
from functools import lru_cache
import math

import torch
import torch.nn.functional as F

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


def _project(images, mount_xy):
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
    return x, y, h, ok & (z >= NEAR) & (z < 1.65)


def _relief(x, y, h, usable):
    # Same X-major 3x9 front cells as the last 27 toy_map targets.
    ix, iy = ((x - .40)/.30).floor(), ((y + .54)/.12).floor()
    valid = usable & (h > .0125) & (ix >= 0) & (ix < 3) & (iy >= 0) & (iy < 9)
    index = (ix*9 + iy).long().clamp_(0, 26)
    out = h.new_zeros((len(h), 27))
    out.scatter_reduce_(1, index, torch.where(valid, h.clamp_max(.08), 0.), reduce="amax")
    return out


def _footholds(x, y, h, usable):
    """Signed local support from this exposure alone. X is the wheel rolling axis."""
    # Rasterize an extra 3 rows and 2 columns per edge to check the whole
    # footprint even for targets on the border of the returned 12 x 24 map.
    ix, iy = ((x-.56)/.04).floor()+3, ((y+.48)/.04).floor()+2
    live = usable & (ix >= 0) & (ix < 18) & (iy >= 0) & (iy < 28)
    index = (ix*28+iy).long().clamp_(0, 18*28-1)

    def raster(value):
        cells = h.new_zeros((len(h), 18*28))
        cells.scatter_reduce_(1, index, torch.where(live, value, 0.), reduce="amax")
        return cells.view(-1, 1, 18, 28)

    # A return close to the fitted floor supports a candidate. Low outliers,
    # invalid depth and occluded patches never count as evidence of free space.
    floor = raster((h.abs() <= .0125).float())
    # Preserve even weak raised returns as a veto. Attenuate the confidence
    # of near-threshold returns, saturating around the shortest toys.
    danger = raster(torch.where(h > .0125, (.25 + 50.*(h-.0125)).clamp_max(1.), 0.))
    center = floor[:, :, 3:-3, 2:-2] > 0.

    def score(radius):
        # Front half extents (22,22) mm, rear (70,15) mm plus a 10 mm
        # margin. Include every 40 mm cell intersecting those rectangles.
        window = (radius*2+1, 3)
        crop = slice(3-radius, 3-radius+12)
        coverage = F.avg_pool2d(floor, window, stride=1)[:, :, crop, 1:-1]
        hit = F.max_pool2d(danger, window, stride=1)[:, :, crop, 1:-1]
        nearby = F.max_pool2d(danger, (window[0]+2, 5), stride=1)
        if radius == 1:
            nearby = nearby[:, :, 1:-1]
        supported = center & (coverage >= .5)
        if radius == 2:
            # Long wheel contacts require actual ground evidence fore and aft.
            axial = floor[:, :, :, 2:-2]
            supported &= ((axial[:, :, 1:13] + axial[:, :, 2:14] > 0.)
                          & (axial[:, :, 4:16] + axial[:, :, 5:17] > 0.))
        benefit = coverage*(1. - .35*nearby)
        return torch.where(hit > 0., -hit, torch.where(supported, benefit, 0.))

    return torch.cat((score(1), score(2)), dim=1)


def _grids(depth, mount_xy, with_scores, exposure_pose=None):
    if depth.shape[-2:] == (HEIGHT, WIDTH):
        shape = depth.shape[:-2]
    elif depth.shape[-1:] == (HEIGHT * WIDTH,):
        shape = depth.shape[:-1]
    else:
        raise ValueError("Expected reduced 42x72 V25 optical depth or 3024 flattened values")
    if depth.numel() == 0:
        empty = depth.new_zeros((*shape, 27), dtype=torch.float32)
        return (empty, depth.new_zeros((*shape, 2, 12, 24), dtype=torch.float32)) if with_scores else empty
    images = depth.reshape(-1, HEIGHT, WIDTH)
    if exposure_pose is not None:
        if exposure_pose.shape != (*shape, 3):
            raise ValueError("Expected one relative exposure pose per frame")
        exposure_pose = exposure_pose.reshape(-1, 3)
    relief, scores = [], []
    with torch.autocast(device_type=depth.device.type, enabled=False):
        for chunk, part in enumerate(images.split(_CHUNK)):
            rays = _project(part, mount_xy)
            relief.append(_relief(*rays))
            if with_scores:
                x, y, h, usable = rays
                # FMN tags refer to delivery. Transform the measured surface
                # before testing footprints, leaving the V4 input unchanged.
                if exposure_pose is not None:
                    pose = exposure_pose[chunk*_CHUNK:(chunk+1)*_CHUNK]
                    ok = pose.isfinite().all(-1, keepdim=True)
                    dx, dy, yaw = torch.where(ok, pose, 0.).split(1, dim=-1)
                    c, s = yaw.cos(), yaw.sin()
                    x, y = c*x - s*y + dx, s*x + c*y + dy
                    usable = usable & ok
                scores.append(_footholds(x, y, h, usable))
    out = (relief[0] if len(relief) == 1 else torch.cat(relief)).reshape(*shape, 27)
    if not with_scores:
        return out
    signed = scores[0] if len(scores) == 1 else torch.cat(scores)
    return out, signed.reshape(*shape, 2, 12, 24)


@torch.no_grad()
def relief_grid(depth, *, mount_xy=(.286, 0.)):
    """Return [..., 27] float32 top relief from [..., 42, 72] or [..., 3024].

    Inputs are reduced V25 optical Z in metres. Supply the nominal mounting
    offset in body metres, never the episode-specific simulated extrinsics.
    Zeros include unseen cells and failed fits. This is an observation feature,
    not a guarantee of traversability. Invoke only for new camera frames.
    """
    return _grids(depth, mount_xy, False)


@torch.no_grad()
def foothold_grids(depth, *, mount_xy=(.286, 0.), exposure_pose=None):
    """Return V4 relief in metres and camera-only foot/wheel scores from the same projection.

    Optional exposure_pose [..., 3] is the GRU-estimated camera-time base
    pose in the delivery frame, in metres and radians. Only the scores move.
    Scores [..., 2, 12, 24] are local evidence in [-1,1], not calibrated
    probabilities. Positive requires observed ground support. Negative means
    a raised surface intersects the footprint and margin. Zero is unknown.
    Front feet use channel 0 and rear wheels channel 1. At 4 cm pitch,
    x increases from .56 to 1.04 m and y from -.48 to .48 m (outer edges).
    """
    return _grids(depth, mount_xy, True, exposure_pose)
