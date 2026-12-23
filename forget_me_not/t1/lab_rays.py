"""Full-grid V25 camera for T1's static, axis-aligned courses. Warp CPU/CUDA.

The input camera frame follows BASELINK (+X forward, +Y left, +Z up).
Output normals use optical axes (right, down, forward). Reflectances are
synthetic per-surface priors, not measured near-IR materials. This renderer
sees terrain only, like the native MuJoCo group-0 depth camera.
"""
import math

import torch
import warp as wp

from . import challenges, depth, lab_tof
from .env import _PIT

_X = wp.constant(math.tan(math.radians(depth.V25_HFOV / 2)))
_Y = wp.constant(math.tan(math.radians(depth.V25_VFOV / 2)))
_RAW_W, _RAW_H = wp.constant(depth.V25_WIDTH), wp.constant(depth.V25_HEIGHT)
_NEAR, _FAR = wp.constant(depth.NEAR), wp.constant(depth.FAR)
_PIT_Z = wp.constant(_PIT)


@wp.func
def _cell(x: float, y: float, period: float):
    if period > 0.0:
        # The visual layout contains one [0, period)^2 copy. Unwrapped cell
        # coordinates preserve the tile offset when the ray crosses a seam.
        return int(wp.floor(x * (32.0 / period))), int(wp.floor(y * (32.0 / period)))
    # 16 x 8 bins (25 cm each), covering x=[0.5,4.5), y=[-1,1).
    return int(wp.floor((x - 0.5) * 4.0)), int(wp.floor((y + 1.0) * 4.0))


@wp.kernel(enable_backward=False)
def _bin_toys(layout: wp.array3d[float], ids: wp.array[wp.int64],
              period: float, heads: wp.array2d[int], links: wp.array2d[int]):
    b, i = wp.tid()
    lane = ids[b]
    if lane < wp.int64(0) or lane >= wp.int64(layout.shape[0]):
        return
    n = int(lane)
    top = layout[n, i, 4]
    if top > 0.0:
        x, y = _cell(layout[n, i, 0], layout[n, i, 1], period)
        nx, ny = 16, 8
        if period > 0.0:
            nx, ny = 32, 32
            # A coordinate just below the seam can round to cell 32.
            x, y = wp.min(x, 31), wp.min(y, 31)
        if (x < 0 or x >= nx or y < 0 or y >= ny or top > 0.079
                or layout[n, i, 2] > 0.049 or layout[n, i, 3] > 0.049):
            wp.atomic_max(heads, b, nx * ny, 1)
        else:
            links[b, i] = wp.atomic_exch(heads, b, x * ny + y, i)


@wp.func
def _box_hit(layout: wp.array3d[float], n: int, i: int, o: wp.vec3,
             inv: wp.vec3, base: float, best: float, face: wp.vec3, hit_id: int):
    x, y = layout[n, i, 0] - o[0], layout[n, i, 1] - o[1]
    rx, ry = layout[n, i, 2], layout[n, i, 3]
    a = wp.cw_mul(wp.vec3(x - rx, y - ry, base - o[2]), inv)
    b = wp.cw_mul(wp.vec3(x + rx, y + ry, layout[n, i, 4] - o[2]), inv)
    lo, hi = wp.min(a, b), wp.max(a, b)
    near, far = wp.max(lo), wp.min(hi)
    t = near if near > 0.0 else far
    if far >= near and t > 0.0 and (t < best or (t == best and i < hit_id)):
        axis = wp.argmax(lo) if near > 0.0 else wp.argmin(hi)
        normal = wp.vec3(0.0)
        normal[axis] = wp.sign(inv[axis]) * (-1.0 if near > 0.0 else 1.0)
        return t, normal, i
    return best, face, hit_id


@wp.func
def _trace_hit(origin: wp.array[wp.vec3], rotation: wp.array[wp.mat33], layout: wp.array3d[float],
               stones: wp.array[wp.bool], ids: wp.array[wp.int64], challenge: bool, toys: bool, period: float,
               heads: wp.array2d[int], links: wp.array2d[int], b: int, row: int, col: int):
    u = ((float(col) + 0.5) * (2.0 / float(_RAW_W)) - 1.0) * _X
    v = ((float(row) + 0.5) * (2.0 / float(_RAW_H)) - 1.0) * _Y
    lane = ids[b]
    if lane < wp.int64(0) or lane >= wp.int64(layout.shape[0]):
        # Avoid undefined device memory reads for a malformed scheduler ID.
        # Expose a numeric fault to the environment for this lane.
        return float(wp.NAN), wp.vec3(0.0), int(-3)
    n = int(lane)
    o, r = origin[b], rotation[b]
    d = r * wp.vec3(1.0, -u, -v)  # Unnormalized: the ray parameter is optical Z.
    inv = wp.vec3(0.0)
    for j in range(3):
        inv[j] = 1.0 / d[j] if wp.abs(d[j]) >= 1.0e-9 else 1.0e9
    floor_z = _PIT_Z if stones[n] and not challenge else 0.0
    extent = 12.0 if challenge else 5.0
    best = float(_FAR)
    face = wp.vec3(0.0)
    hit_id = int(-2)
    if d[2] < 0.0:
        t = (floor_z - o[2]) * inv[2]
        p = o + d * t
        if 0.0 < t and t < best and (period > 0.0 or (wp.abs(p[0]) <= extent and wp.abs(p[1]) <= extent)):
            best, face, hit_id = t, wp.vec3(0.0, 0.0, 1.0), -1

    if toys and period > 0.0 and heads[b, heads.shape[1]-1] != -1:
        # A box outside the terrain generator's contract invalidates the
        # periodic grid. Surface a numeric fault instead of hiding an object.
        return float(wp.NAN), wp.vec3(0.0), int(-3)
    if toys and heads[b, heads.shape[1]-1] == -1:
        # Only the ray segment crossing z=[0,8 cm] can see a toy. Expand
        # its XY envelope by the largest possible half extent in a bin.
        t0 = -o[2] * inv[2]
        t1 = (0.08 - o[2]) * inv[2]
        enter, leave = wp.max(wp.min(t0, t1), 0.0), wp.min(wp.max(t0, t1), best)
        if leave >= enter:
            a, c = o + d * enter, o + d * leave
            x0, y0 = _cell(wp.min(a[0], c[0]) - 0.05, wp.min(a[1], c[1]) - 0.05, period)
            x1, y1 = _cell(wp.max(a[0], c[0]) + 0.05, wp.max(a[1], c[1]) + 0.05, period)
            if period <= 0.0:
                x0, y0 = wp.max(x0, 0), wp.max(y0, 0)
                x1, y1 = wp.min(x1, 15), wp.min(y1, 7)
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    key = ix * 8 + iy
                    local = o
                    if period > 0.0:
                        # Signed world cells, including negative quadrants.
                        # Offsets are exact multiples of the layout period.
                        key = (ix & 31) * 32 + (iy & 31)
                        local = o - wp.vec3(wp.floor(float(ix) / 32.0) * period,
                                            wp.floor(float(iy) / 32.0) * period, 0.0)
                    i = heads[b, key]
                    while i >= 0:
                        best, face, hit_id = _box_hit(layout, n, i, local, inv, floor_z, best, face, hit_id)
                        i = links[b, i]
    elif challenge or stones[n]:
        for i in range(layout.shape[1]):
            if not challenge or layout[n, i, 4] > 0.0:
                best, face, hit_id = _box_hit(layout, n, i, o, inv, floor_z, best, face, hit_id)

    # A too-close occluder is a missing return, even if a valid surface lies behind it.
    if best < _NEAR:
        best, face, hit_id = float(_FAR), wp.vec3(0.0), -2
    return best, face, hit_id


@wp.kernel(enable_backward=False)
def _trace_z(origin: wp.array[wp.vec3], rotation: wp.array[wp.mat33], layout: wp.array3d[float],
             stones: wp.array[wp.bool], ids: wp.array[wp.int64], challenge: bool, toys: bool, period: float,
             heads: wp.array2d[int], links: wp.array2d[int], z: wp.array3d[float]):
    b, row, col = wp.tid()
    best, face, hit_id = _trace_hit(origin, rotation, layout, stones, ids, challenge, toys, period,
                                    heads, links, b, row, col)
    z[b, row, col] = best


@wp.kernel(enable_backward=False)
def _trace(origin: wp.array[wp.vec3], rotation: wp.array[wp.mat33], layout: wp.array3d[float],
           stones: wp.array[wp.bool], ids: wp.array[wp.int64], challenge: bool, toys: bool, period: float,
           heads: wp.array2d[int], links: wp.array2d[int], z: wp.array3d[float],
           normals: wp.array4d[float], reflectance: wp.array3d[float]):
    b, row, col = wp.tid()
    best, face, hit_id = _trace_hit(origin, rotation, layout, stones, ids, challenge, toys, period,
                                    heads, links, b, row, col)
    z[b, row, col] = best
    local = wp.transpose(rotation[b]) * face if hit_id != -3 else wp.vec3(0.0)
    normals[b, 0, row, col] = -local[1]
    normals[b, 1, row, col] = -local[2]
    normals[b, 2, row, col] = local[0]
    albedo = 0.55 if hit_id == -1 else 0.0
    if hit_id >= 0:
        n = int(ids[b])
        albedo = 0.12 + 0.8 * float((hit_id * 37 + n * 13 + 19) % 101) / 100.0
    reflectance[b, row, col] = albedo


def render_chunk(depth_only):
    # Depth-only can trace 4x more lanes than the five-channel renderer
    # without raising its output footprint. Exposure/reduction stay bounded.
    return lab_tof._RAW_CHUNK * (4 if depth_only else 1)


def render(origin, rotation, layout, stones, ids, challenge=None, *, depth_only=False, precision_walk=False):
    """Trace all 190 x 288 pixels for each selected environment on the current stream.

    origin[B,3] and rotation[B,3,3] already include mount/extrinsics.
    ids[B] indexes layout[N,K,5] and stones[N], with valid lane IDs supplied
    by the scheduler. Return optical Z [B,H,W], normals [B,3,H,W], albedo [B,H,W].
    V25 without extra artifacts can request depth_only for (Z, None, None).
    Precision walking supplies a single 2D periodic copy on the infinite
    floor. Its active parts have half extents <=49 mm and height <=79 mm.
    """
    device, b = origin.device, ids.numel()
    if challenge not in (None, *challenges.TASKS):
        raise ValueError(f"Unknown T1 challenge {challenge!r}")
    if (origin.shape != (b, 3) or rotation.shape != (b, 3, 3) or layout.ndim != 3
            or layout.shape[-1] != 5 or stones.shape != (len(layout),) or ids.ndim != 1):
        raise ValueError("Expected packed camera poses and a full T1 terrain batch")
    if any(t.device != device for t in (rotation, layout, stones, ids)):
        raise ValueError("Camera and terrain tensors must share a device")
    if (any(t.dtype != torch.float32 for t in (origin, rotation, layout))
            or ids.dtype != torch.long or stones.dtype != torch.bool):
        raise TypeError("Use float32 geometry, int64 IDs and boolean stone masks")
    h, w = depth.V25_HEIGHT, depth.V25_WIDTH
    z = origin.new_empty((b, h, w))
    normals = None if depth_only else origin.new_empty((b, 3, h, w))
    reflectance = None if depth_only else torch.empty_like(z)
    if b == 0:
        return z, normals, reflectance

    wp.init()
    toys = challenge == "toys"
    period = 0.
    if precision_walk:
        from .precision_terrain import PERIOD
        if not toys or PERIOD <= 0.:
            raise ValueError("Precision walking requires a periodic toy terrain")
        period = float(PERIOD)
    heads = torch.full((b, 1025 if precision_walk else 129), -1, device=device, dtype=torch.int32)
    links = torch.empty((b, layout.shape[1]), device=device, dtype=torch.int32)
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None
    args = [wp.from_torch(t.contiguous()) for t in (layout, stones, ids, heads, links)]
    boxes, mask, lanes, grid, next_box = args
    if toys and layout.shape[1]:
        wp.launch(_bin_toys, dim=(b, layout.shape[1]), inputs=[boxes, lanes, period, grid, next_box],
                  device=str(device), stream=stream)
    outputs = (z,) if depth_only else (z, normals, reflectance)
    wp.launch(_trace_z if depth_only else _trace, dim=(b, h, w), device=str(device), stream=stream,
              inputs=[wp.from_torch(origin.contiguous(), dtype=wp.vec3),
                      wp.from_torch(rotation.contiguous(), dtype=wp.mat33), boxes, mask, lanes,
                      challenge is not None, toys, period, grid, next_box],
              outputs=[wp.from_torch(t) for t in outputs])
    return z, normals, reflectance
