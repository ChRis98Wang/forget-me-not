"""Warp implementation of tof_reduce for an already exposed raw V25 batch.

Each thread reduces one 4x4 or 5x4 footprint. Intermediate depths, pair
supports and both lower medians stay local to that thread.
"""
from functools import lru_cache

import torch
import warp as wp

from . import tof_reduce

wp.set_module_options({"enable_backward": False, "fast_math": False, "fuse_fp": False})
_Tile = wp.types.vector(length=20, dtype=wp.float32)
_Pairs = wp.types.vector(length=16, dtype=wp.float32)


@wp.func
def _slope(delta: _Pairs, count: int):
    # Fixed comparator network. Invalid pairs are +10, beyond every
    # possible inverse-depth difference in the 0.25..6 m range.
    values = delta
    for level in range(4):
        for sub in range(wp.static(level + 1)):
            for i in range(16):
                j = wp.static(i ^ (1 << (level - sub)))
                if wp.static(i < j):
                    a = values[i]
                    b = values[j]
                    if wp.static((i & (2 << level)) == 0):
                        values[i] = wp.min(a, b)
                        values[j] = wp.max(a, b)
                    else:
                        values[j] = wp.min(a, b)
                        values[i] = wp.max(a, b)
    if count < 4:
        return 0.0
    return values[(count - 1) // 2]


@wp.func
def _anchor(a: float, b: float):
    tolerance = wp.max(0.025 * wp.min(a, b), 0.018)
    if a < 6.0 and b < 6.0 and wp.abs(a-b) <= tolerance:
        return 0.5 * (a+b)
    return 6.0


@wp.kernel(enable_backward=False)
def _reduce(z: wp.array3d[float], dy: wp.array2d[float], out: wp.array3d[float]):
    b, r, c = wp.tid()
    # Round the exact rational edges to nearest, no ties for 190/42.
    start = (r * 190 + 21) // 42
    stop = ((r + 1) * 190 + 21) // 42
    raw = _Tile()
    inv = _Tile()
    live = int(0)
    for i in range(20):
        y = start + wp.static(i // 4)
        d = z[b, wp.min(y, 189), c * 4 + wp.static(i % 4)]
        ok = y < stop and d >= 0.25 and d < 6.0
        live += int(ok)
        raw[i] = d if ok else 6.0
        inv[i] = 1.0 / raw[i]

    vertical = _Pairs(10.0)
    horizontal = _Pairs(10.0)
    ny = int(0)
    nx = int(0)
    for i in range(16):
        ok_y = raw[i] < 6.0 and raw[i+4] < 6.0
        vertical[i] = inv[i+4] - inv[i] if ok_y else 10.0
        ny += int(ok_y)
    for j in range(15):
        k = wp.static(j + j // 3)
        ok_x = raw[k] < 6.0 and raw[k+1] < 6.0
        horizontal[j] = inv[k+1] - inv[k] if ok_x else 10.0
        nx += int(ok_x)
    sy = _slope(vertical, ny)
    sx = _slope(horizontal, nx)
    flat = _Tile()
    nearest = float(6.0)
    for a in range(20):
        centre = inv[a] - sy * dy[r, wp.static(a // 4)] - sx * wp.static(float(a % 4) - 1.5)
        t = raw[a]
        if t < 6.0 and centre != inv[a]:
            t = 1.0 / wp.max(centre, 1.0 / 6.0)
        flat[a] = t
        if wp.static(a >= 4):
            nearest = wp.min(nearest, _anchor(t, flat[a-4]))
        if wp.static(a % 4 != 0):
            nearest = wp.min(nearest, _anchor(t, flat[a-1]))
    band = wp.max(0.04 * nearest, 0.035)
    count = int(0)
    original = float(0.0)
    corrected = float(0.0)
    for q in range(20):
        if raw[q] < 6.0 and wp.abs(flat[q]-nearest) <= band:
            count += 1
            original += raw[q]
            corrected += flat[q]
    result = float(6.0)
    if nearest < 6.0 and count >= 2:
        total = original if float(count) < 0.55 * float(live) else corrected
        result = wp.clamp(total / float(count), 0.25, 6.0)
    out[b, r, c] = result


@lru_cache(maxsize=8)
def _dy(device):
    return torch.as_tensor(tof_reduce.tile_grid()[2].reshape(42, 5), device=device)


def reduce(z):
    if z.ndim != 3 or z.shape[1:] != (190, 288) or z.dtype != torch.float32:
        raise ValueError("Expected float32 V25 frames [B,190,288]")
    out = z.new_empty((len(z), 42, 72))
    if len(z):
        wp.init()
        stream = wp.stream_from_torch(torch.cuda.current_stream(z.device)) if z.is_cuda else None
        wp.launch(_reduce, dim=tuple(out.shape), device=str(z.device), stream=stream,
                  inputs=[wp.from_torch(z), wp.from_torch(_dy(z.device))], outputs=[wp.from_torch(out)])
    return out
