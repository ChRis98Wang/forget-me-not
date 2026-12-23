"""GPU front ToF for T1. Optical Z, metres, 10 Hz captures on the 50 Hz clock.

All modes use the full V25 pixel grid and the same reduction as MJX.
The enhanced mode adds *uncalibrated stress tests*. It does not simulate phase,
IR transport or physical multiple returns. Neither material nor normal data is
passed on to the policy. Only reduce_depth() belongs in real sensor inference.
"""
from functools import lru_cache
import math

import numpy as np
import torch

from . import depth, tof_reduce, vision_dr

_RAW, _POLICY = tof_reduce.RAW_SHAPE, tof_reduce.POLICY_SHAPE
_NEAR, _FAR = tof_reduce.NEAR, tof_reduce.FAR
_TICKS = 5
_RAW_CHUNK = 64  # cap full-size noise buffers, independent of the RL batch


def describe(preset, renderer, *, enhanced=True):
    """Keep evaluation, checkpoint and TensorBoard-run metadata consistent."""
    info = vision_dr.describe(preset)
    info.update(lab_tof="enhanced" if enhanced else "v25", renderer=renderer, full_grid=True,
                raw_width=_RAW[1], raw_height=_RAW[0],
                policy_shape=list(_POLICY), fixed_fov_deg=[depth.V25_HFOV, depth.V25_VFOV],
                optical_z_m=[_NEAR, _FAR], invalid_m=_FAR,
                geometry="Static terrain only, no robot occlusion",
                resize=tof_reduce.RESIZE)
    if enhanced and preset == "v25":
        info.update(latency="V25 plus bounded +/-1 tick jitter on heavy episodes",
                    artifacts="Uncalibrated edge mixing, low return, corner bias and freezing",
                    material="Terrain normals and synthetic per-box reflectance",
                    max_hold_probability=.04, max_extra_low_signal_loss=.35, max_edge_mix_probability=.34)
    return info


def _valid(z):
    if z.ndim != 3 or z.shape[1:] not in (_RAW, _POLICY):
        raise ValueError("Expected optical Z in metres [B,190,288] or [B,42,72]")
    z = z.float()
    # Reject short raw returns before synthetic noise or plane fitting.
    valid = z >= _NEAR if z.shape[1:] == _RAW else z > 0
    return torch.where(torch.isfinite(z) & valid, z.clamp(_NEAR, _FAR), _FAR)


@lru_cache(maxsize=8)
def _pixels(raw, device):
    # Coordinates for noise counters only. Raw depth is never indexed down here.
    rows, cols = (np.arange(_RAW[0]), np.arange(_RAW[1])) if raw else (depth.V25_ROWS, depth.V25_COLS)
    y = torch.as_tensor(rows, device=device, dtype=torch.int32)[:, None]
    x = torch.as_tensor(cols, device=device, dtype=torch.int32)[None, :]
    return y, x


def _neighbors(z):
    # Keep boundaries independent. Zero padding would look like a close obstacle.
    return (torch.cat((z[..., 1:], z[..., -1:]), -1),
            torch.cat((z[:, 1:], z[:, -1:]), 1))


@lru_cache(maxsize=8)
def _tiles(device):
    rows, live, dy, dx = tof_reduce.tile_grid()
    return (torch.as_tensor(rows, device=device, dtype=torch.long),
            torch.as_tensor(live, device=device)[None],
            torch.as_tensor(dy, device=device)[None],
            torch.as_tensor(dx, device=device))


def _reduce(z):
    """Plane-aware decimation without assuming the camera is level."""
    rows, live, dy, dx = _tiles(z.device)
    t = z.index_select(1, rows).view(len(z), _POLICY[0], dy.shape[-2], _POLICY[1], dx.numel()).transpose(2, 3)
    valid = live & (t < _FAR)
    inv = t.reciprocal()

    def slope(a, b, ok):
        # Inverse optical depth is affine over a pinhole image of a plane.
        # Estimate both gradients robustly inside this footprint only.
        delta = torch.where(ok, a-b, torch.nan)
        estimate = delta.flatten(-2).nanmedian(-1).values.nan_to_num()
        support = ok.sum((-1, -2), dtype=torch.float32)
        return torch.where(support >= 4, estimate, 0.)[..., None, None]

    sy = slope(inv[..., 1:, :], inv[..., :-1, :], valid[..., 1:, :] & valid[..., :-1, :])
    sx = slope(inv[..., 1:], inv[..., :-1], valid[..., 1:] & valid[..., :-1])
    centre = inv - sy * dy - sx * dx
    flat = torch.where(centre == inv, t, centre.clamp_min(1./_FAR).reciprocal())
    flat = torch.where(valid, flat, _FAR)

    def pair(a, b):
        near = torch.minimum(a, b)
        ok = (a < _FAR) & (b < _FAR) & ((a-b).abs() <= (.025 * near).clamp_min(.018))
        return torch.where(ok, (a+b)*.5, _FAR).amin((-1, -2))
    anchor = torch.minimum(pair(flat[..., 1:], flat[..., :-1]), pair(flat[..., 1:, :], flat[..., :-1, :]))
    band = (.04 * anchor).clamp_min(.035)[..., None, None]
    keep = ((flat - anchor[..., None, None]).abs() <= band) & valid
    count = keep.sum((-1, -2), dtype=torch.float32)
    # The local slope belongs to the majority surface. Extrapolating it
    # onto a small foreground object can move the object in depth.
    minority = count < .55 * valid.sum((-1, -2), dtype=torch.float32)
    values = torch.where(minority[..., None, None], t, flat)
    result = torch.where(keep, values, 0.).sum((-1, -2)) / count.clamp_min(1)
    return torch.where((anchor < _FAR) & (count >= 2), result.clamp(_NEAR, _FAR), _FAR)


def reduce_depth(z, enhanced=True, *, preview=None):
    """Reduce a raw batch once. The legacy enhanced flag does not affect resizing."""
    z = _valid(z)
    if z.shape[1:] == _POLICY:
        return z
    if preview is not None:
        preview.copy_(z)
    if len(z) > _RAW_CHUNK:
        return torch.cat([_reduce(x) for x in z.split(_RAW_CHUNK)])
    return _reduce(z)


# Signed int32 with logical shifts, matching vision_dr's modular uint32 draws.
# Some torch devices lack add and rshift for uint32. All lanes use independent
# counters so capture order, chunk boundaries and partial resets do not matter.
def _mix(x):
    x = (x ^ ((x >> 16) & 0xffff)) * 0x7feb352d
    x = (x ^ ((x >> 15) & 0x1ffff)) * 0x846ca68b
    return x ^ ((x >> 16) & 0xffff)


def _pair(x):
    return (x & 0xffff).float() / 65536., ((x >> 16) & 0xffff).float() / 65536.


def _jittered_ticks(ticks, strength, key, steps):
    draw, _ = _pair(_mix(key ^ steps ^ 0x1de48720))
    jump = (draw < .15 * strength).int() - (draw > 1 - .15 * strength).int()
    return torch.minimum((ticks + jump).clamp_min(2), (3 + 3 * strength).int())


def _frozen(frame, strength, steps):
    freeze, _ = _pair(_mix(frame ^ 0x357b1a45))
    return (steps > 0) & (freeze < .04 * strength)


def _hole(p, frame, y, x):
    area, aspect = _pair(frame)
    area = area * p["hole_fraction"] * (_RAW[0] * _RAW[1])
    aspect = .5 + 1.5 * aspect
    w, h = torch.sqrt(area * aspect).round(), torch.sqrt(area / aspect).round()
    u, v = _pair(_mix(frame ^ 0x735a2d97))
    left, top = (u * (_RAW[1] + 1 - w)).floor(), (v * (_RAW[0] + 1 - h)).floor()
    return (x >= left) & (x < left + w) & (y >= top) & (y < top + h)


def _artifacts(z, y, x, strength, fly, normals, reflectance, speed):
    """Heuristic flying pixels, low signal dropout and positive corner bias."""
    right, down = _neighbors(z)
    dx, dy = right - z, down - z
    # Both sides of an occlusion can mix. A large depth increment alone
    # also occurs near the horizon on flat floors. Reject locally affine
    # inverse depth so those surfaces do not acquire false edges.
    left = torch.cat((z[..., :1], z[..., :-1]), -1)
    up = torch.cat((z[:, :1], z[:, :-1]), 1)

    def jump(a, b):
        gap = torch.where((a-z).abs() > (b-z).abs(), a-z, b-z)
        curved = (z/a + z/b - 2).abs() > .018
        return torch.where(curved, gap, 0.)

    gx, gy = jump(right, left), jump(down, up)
    # Replicated padding lacks the opposing ray needed to estimate curvature.
    # Keep the orthogonal direction live on each border.
    gx[..., 0] = gx[..., -1] = 0.
    gy[:, 0] = gy[:, -1] = 0.
    gap = torch.where(gx.abs() > gy.abs(), gx, gy)
    edge = gap.abs() > .04
    # Estimate the incidence cosine from the depth gradient if the renderer
    # did not supply camera-frame normals. Each Z is axial, not radial.
    tx = math.tan(math.radians(depth.V25_HFOV / 2))
    ty = math.tan(math.radians(depth.V25_VFOV / 2))
    u = ((x + .5) * (2 / _RAW[1]) - 1.) * tx
    v = ((y + .5) * (2 / _RAW[0]) - 1.) * ty
    inv_len = torch.rsqrt(1 + u*u + v*v)
    if normals is None:
        a = dx * (z.shape[2] / (2 * tx)) / z
        b = dy * (z.shape[1] / (2 * ty)) / z
        cosine = inv_len * torch.rsqrt(a*a + b*b + (1 + a*u + b*v).square())
    else:
        nx, ny, nz = torch.nan_to_num(normals.float()).unbind(1)
        cosine = (u*nx + v*ny + nz).abs() * inv_len
        cosine = cosine * torch.rsqrt((nx*nx + ny*ny + nz*nz).clamp_min(1.e-8))
        cosine = cosine.nan_to_num().clamp(0, 1)
    signal = cosine if reflectance is None else cosine * reflectance.nan_to_num().clamp(0, 1)
    loss = .35 * strength * (1 - signal / .25).clamp(0, 1)
    motion = 0. if speed is None else speed.nan_to_num().abs()[:, None, None].clamp_max(1.)
    chance = strength * (.16 + .18 * motion)
    mixed = edge & (fly < chance)
    alpha = .25 + .5 * (fly / chance.clamp_min(1.e-6)).clamp_max(1.)
    # Corner proxy only on the lower image, with both returns in range.
    # A missing background produces a hole rather than a fictitious return.
    far = z + gap >= _FAR
    corner = edge & ~far & (v > 0) & (z < 2.)
    bias = corner * strength * signal * gap.abs().clamp_max(.20) * .12
    return z + torch.where(mixed, alpha * gap, bias), loss, mixed & far


class ActiveToF:
    """Reset every lane before its first capture. Extrinsics and delayed poses
    are applied by the caller before rendering. Read latency(ids) for the next
    capture in 20 ms ticks. Calling latency alone never advances frame history.
    """
    preset = "v25"

    def __init__(self, count, seed, device, enhanced=True):
        self.episodes = vision_dr.Episodes(count, seed, "v25")
        self.enhanced = enhanced
        self.ids = torch.arange(count, device=device)
        self.steps = torch.zeros(count, dtype=torch.int32, device=device)
        self.previous = torch.full((count, *_POLICY), _FAR, device=device, dtype=torch.float32)
        self.raw_preview = None  # Optional playback buffer, allocated by ToyCamera.
        self.params = {}

    def reset(self, mask, control_steps=0, *, packed=False):
        """Resample V25 parameters for reset rows, returning the full NumPy arrays."""
        mask = np.asarray(mask, bool)
        p = self.episodes.reset(mask, control_steps)
        ids = torch.from_numpy(np.flatnonzero(mask)).to(self.ids.device, non_blocking=packed)
        self.steps.index_fill_(0, ids, 0)
        self.previous.index_fill_(0, ids, _FAR)
        fields = ("key", "latency", "strength", "scale", "sigma", "hole_fraction", "pixel_drop")
        if packed:
            # One independent host snapshot per reset. Preserve all 32 bits
            # of each RNG key instead of converting it to a float value.
            bits = np.stack([p[k].view(np.int32) for k in fields])
            rows = torch.from_numpy(bits).to(self.ids.device, non_blocking=True)
            for k, row in zip(fields, rows.unbind()):
                self.params[k] = row if k in ("key", "latency") else row.view(torch.float32)
        else:
            for k in fields:
                values = p[k].view(np.int32) if k == "key" else p[k]
                self.params[k] = torch.as_tensor(values, device=self.ids.device)
        return p

    def _ids(self, ids):
        if ids is None:
            return self.ids
        ids = torch.as_tensor(ids, device=self.ids.device)
        if ids.dtype == torch.bool:
            if ids.shape != self.ids.shape:
                raise ValueError("Expected a full environment mask")
            return self.ids[ids]
        if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a vector of environment indices")
        return ids.long()

    def latency(self, ids=None):
        ids = self._ids(ids)
        ticks = self.params["latency"][ids]
        if self.enhanced:
            ticks = _jittered_ticks(ticks, self.params["strength"][ids], self.params["key"][ids], self.steps[ids])
        return ticks.long()

    def schedule(self, ids, ticks):
        """Delay and hold flags for a known CPU schedule, without a CUDA readback.

        ticks must be the lane's control tick since reset at a scheduled
        exposure. Use capture() or skip() exactly once per scheduled lane.
        """
        p = self.episodes.params
        base = torch.from_numpy(p["latency"][ids])
        if not self.enhanced:
            return base.numpy(), np.zeros(len(ids), dtype=bool)
        key = torch.from_numpy(p["key"][ids].view(np.int32))
        strength = torch.from_numpy(p["strength"][ids])
        steps = torch.as_tensor(ticks, dtype=torch.int32)
        delay = _jittered_ticks(base, strength, key, steps)
        hold = _frozen(_mix(key + steps * 0x9e3779b9), strength, steps)
        return delay.numpy(), hold.numpy()

    def skip(self, ids):
        """Consume a scheduled frame counter without overwriting a held image."""
        self.steps.index_add_(0, ids, torch.full_like(ids, _TICKS, dtype=self.steps.dtype))

    def _expose(self, z, ids, normals, reflectance, speed):
        z = _valid(z)
        raw = z.shape[1:] == _RAW
        y, x = _pixels(raw, z.device)
        p = {k: v[ids, None, None] for k, v in self.params.items()}
        steps = self.steps[ids, None, None]
        frame = _mix(p["key"] + steps * 0x9e3779b9)
        counter = frame + y * _RAW[1] + x + 1
        lost, fly = _pair(_mix(counter))
        invalid = (z >= _FAR) | _hole(p, frame, y, x)
        drop = p["pixel_drop"]
        if self.enhanced:
            z, extra_drop, edge_loss = _artifacts(z, y, x, p["strength"], fly,
                                                  normals, reflectance, speed)
            invalid = invalid | edge_loss
            drop = drop + extra_drop
        a, b = _pair(_mix(counter ^ 0x68bc21eb))
        noise = (-2 * (a + .5 / 65536.).log()).sqrt() * (2 * math.pi * b).cos()
        noisy = z * p["scale"] + noise * (p["sigma"] * (z / _FAR))
        image = torch.where(invalid | (lost < drop), _FAR, noisy.clamp(_NEAR, _FAR))
        preview = image if raw and self.raw_preview is not None else None
        if raw:
            image = _reduce(image)
        if self.enhanced:
            hold = _frozen(frame, p["strength"], steps)
            image = torch.where(hold, self.previous[ids], image)
            self.previous.index_copy_(0, ids, image)
            if preview is not None:
                self.preview_held = hold
                preview = torch.where(hold, self.raw_preview[ids], preview)
        if preview is not None:
            self.raw_preview.index_copy_(0, ids, preview)
        self.steps.index_copy_(0, ids, steps[:, 0, 0] + _TICKS)
        return image

    @torch.no_grad()
    def capture(self, z, ids=None, *, normals=None, reflectance=None, speed=None):
        """Consume only due rows in ids order. ids must be distinct.

        z [B,H,W], normals [B,3,H,W] in camera right/down/forward coordinates,
        reflectance [B,H,W] in [0,1], speed [B] in m/s. Returns [B,42,72].
        Use long indices instead of masks to avoid a GPU nonzero synchronization.
        """
        ids = self._ids(ids)
        if z.ndim != 3 or z.shape[1:] not in (_RAW, _POLICY) or len(z) != len(ids):
            raise ValueError("Expected one V25 optical Z image per selected environment")
        if normals is not None and normals.shape != (len(ids), 3, *z.shape[1:]):
            raise ValueError("Expected normals [B,3,H,W]")
        if reflectance is not None and reflectance.shape != z.shape:
            raise ValueError("Expected reflectance [B,H,W]")
        if speed is not None and speed.shape != ids.shape:
            raise ValueError("Expected speed [B]")
        if not len(ids):
            return self.previous[:0]
        if z.shape[1:] == _RAW and len(ids) > _RAW_CHUNK:
            out = []
            for start in range(0, len(ids), _RAW_CHUNK):
                s = slice(start, start + _RAW_CHUNK)
                args = [v[s] if v is not None else None for v in (normals, reflectance, speed)]
                out.append(self._expose(z[s], ids[s], *args))
            return torch.cat(out)
        return self._expose(z, ids, normals, reflectance, speed)
