"""Fused enhanced V25 exposure for the Toy distillation renderer.

Keep lab_tof.ActiveToF as the source of episode parameters, latency and history.
This path consumes its counter exactly once per delivered lane, just like
ActiveToF.capture. Only the noisy full-resolution optical depth needs a
full-sized intermediate. No per-camera generator and no host readback.
"""
import math

import torch
import warp as wp

from . import lab_tof
from .lab_rays import _FAR, _NEAR, _RAW_H, _RAW_W, _X, _Y

# Keep the arithmetic order of the reference path around discrete thresholds.
wp.set_module_options({"enable_backward": False, "fuse_fp": False, "max_unroll": 20})
_TWO_PI = wp.constant(2. * math.pi)
_TICKS = wp.constant(lab_tof._TICKS)
_HEIGHT = wp.constant(lab_tof._POLICY[0])
_Deltas = wp.types.vector(16, wp.float32)
_Bin = wp.types.vector(20, wp.float32)


@wp.func
def _mix(x: wp.uint32):
    x = (x ^ (x >> wp.uint32(16))) * wp.uint32(0x7feb352d)
    x = (x ^ (x >> wp.uint32(15))) * wp.uint32(-2073254261)  # 0x846ca68b
    return x ^ (x >> wp.uint32(16))


@wp.func
def _pair(bits: wp.uint32):
    return float(bits & wp.uint32(0xffff)) / 65536., float(bits >> wp.uint32(16)) / 65536.


@wp.kernel
def _exposure(ids: wp.array[wp.int64], steps: wp.array[int], key: wp.array[int],
              strength: wp.array[float], hole_fraction: wp.array[float], metadata: wp.array2d[int]):
    b = wp.tid()
    lane = int(ids[b])
    step = steps[lane]
    frame = _mix(wp.uint32(key[lane]) + wp.uint32(step) * wp.uint32(-1640531527))  # 0x9e3779b9
    area, aspect = _pair(frame)
    area = area * hole_fraction[lane] * float(_RAW_H * _RAW_W)
    aspect = .5 + 1.5 * aspect
    w, h = wp.rint(wp.sqrt(area * aspect)), wp.rint(wp.sqrt(area / aspect))
    u, v = _pair(_mix(frame ^ wp.uint32(0x735a2d97)))
    left = int(wp.floor(u * (float(_RAW_W + 1) - w)))
    top = int(wp.floor(v * (float(_RAW_H + 1) - h)))
    freeze, _ = _pair(_mix(frame ^ wp.uint32(0x357b1a45)))
    metadata[b, 0] = int(frame)
    metadata[b, 1] = left
    metadata[b, 2] = top
    metadata[b, 3] = left + int(w)
    metadata[b, 4] = top + int(h)
    metadata[b, 5] = int(step > 0 and freeze < .04 * strength[lane])
    steps[lane] = step + _TICKS


@wp.func
def _valid(z: float):
    return wp.where(z >= _NEAR and z < _FAR, z, _FAR)


@wp.func
def _jump(z: float, a: float, b: float):
    gap = wp.where(wp.abs(a-z) > wp.abs(b-z), a-z, b-z)
    return wp.where(wp.abs(z / a + z / b - 2.) > .018, gap, 0.)


@wp.func
def _finite(x: float):
    return wp.where(wp.isfinite(x), x, 0.)


@wp.kernel
def _pixels(raw: wp.array3d[float], normals: wp.array4d[float], rho: wp.array3d[float],
            motion: wp.array[float], ids: wp.array[wp.int64], metadata: wp.array2d[int],
            strength: wp.array[float], pixel_drop: wp.array[float], scale: wp.array[float],
            sigma: wp.array[float], noisy: wp.array3d[float]):
    b, y, x = wp.tid()
    z = _valid(raw[b, y, x])
    if (z >= _FAR or (x >= metadata[b, 1] and x < metadata[b, 3]
                     and y >= metadata[b, 2] and y < metadata[b, 4])):
        noisy[b, y, x] = _FAR
        return
    lane = int(ids[b])
    counter = wp.uint32(metadata[b, 0]) + wp.uint32(y * _RAW_W + x + 1)
    lost, fly = _pair(_mix(counter))
    drop = pixel_drop[lane]
    s = strength[lane]
    if s > 0.:
        gx, gy = float(0.), float(0.)
        if x > 0 and x < _RAW_W - 1:
            gx = _jump(z, _valid(raw[b, y, x+1]), _valid(raw[b, y, x-1]))
        if y > 0 and y < _RAW_H - 1:
            gy = _jump(z, _valid(raw[b, y+1, x]), _valid(raw[b, y-1, x]))
        gap = wp.where(wp.abs(gx) > wp.abs(gy), gx, gy)
        u = ((float(x) + .5) * (2. / float(_RAW_W)) - 1.) * _X
        v = ((float(y) + .5) * (2. / float(_RAW_H)) - 1.) * _Y
        nx = _finite(normals[b, 0, y, x])
        ny = _finite(normals[b, 1, y, x])
        nz = _finite(normals[b, 2, y, x])
        cosine = wp.abs(u*nx + v*ny + nz) * (1. / wp.sqrt(1. + u*u + v*v))
        cosine = cosine * (1. / wp.sqrt(wp.max(nx*nx + ny*ny + nz*nz, 1.e-8)))
        signal = wp.clamp(cosine, 0., 1.) * wp.clamp(_finite(rho[b, y, x]), 0., 1.)
        drop += .35 * s * wp.clamp(1. - signal / .25, 0., 1.)
        chance = s * (.16 + .18 * wp.min(wp.abs(_finite(motion[b])), 1.))
        if wp.abs(gap) > .04:
            if fly < chance:
                if z + gap >= _FAR:
                    noisy[b, y, x] = _FAR
                    return
                z += (.25 + .5 * fly / wp.max(chance, 1.e-6)) * gap
            elif z + gap < _FAR and v > 0. and z < 2.:
                z += s * signal * wp.min(wp.abs(gap), .20) * .12
    if lost < drop:
        noisy[b, y, x] = _FAR
        return
    a, c = _pair(_mix(counter ^ wp.uint32(0x68bc21eb)))
    gaussian = wp.sqrt(-2. * wp.log(a + .5 / 65536.)) * wp.cos(_TWO_PI * c)
    noisy[b, y, x] = wp.clamp(z * scale[lane] + gaussian * (sigma[lane] * (z / _FAR)), _NEAR, _FAR)


@wp.func
def _slope(a: _Deltas, count: int):
    # Bitonic sorting network. Missing adjacent pairs use a sentinel of 10,
    # outside the range of possible inverse-depth differences (-4, 4).
    if count < 4:
        return 0.
    for stage in range(4):
        for sub in range(wp.static(stage + 1)):
            stride = wp.static(1 << (stage - sub))
            for k in range(8):
                i = wp.static(k + (k // stride) * stride)
                j = wp.static(i + stride)
                lo, hi = wp.min(a[i], a[j]), wp.max(a[i], a[j])
                if wp.static((i & (2 << stage)) == 0):
                    a[i] = lo
                    a[j] = hi
                else:
                    a[i] = hi
                    a[j] = lo
    # Only ranks 1..7 are possible. A dynamic subscript spills the entire
    # vector to CUDA local memory, twice for every output pixel.
    rank = (count-1) // 2
    median = a[1]
    for r in range(2, 8):
        median = wp.where(r == rank, a[r], median)
    return median


@wp.func
def _support(a: float, b: float):
    if a < _FAR and b < _FAR and wp.abs(a-b) <= wp.max(.025 * wp.min(a, b), .018):
        return (a+b) * .5
    return _FAR


@wp.func
def _reduce(raw: wp.array3d[float], b: int, column: int, first: int, height: int, offset: int):
    # Each thread owns a non-overlapping 4x4 or 5x4 tile, including all of
    # its pair tests. The short tiles have a synthetic invalid final row.
    t, flat = _Bin(), _Bin()
    dx, dy = _Deltas(10.), _Deltas(10.)
    nx, ny, valid = int(0), int(0), int(0)
    for i in range(20):
        y = wp.static(i // 4)
        x = wp.static(i % 4)
        z = float(_FAR)
        if y < height:
            z = raw[b, first + y, column * 4 + x]
        t[i] = z
        valid += int(z < _FAR)
        if wp.static(i >= 4):
            if z < _FAR and t[i-4] < _FAR:
                dy[i-4] = 1. / z - 1. / t[i-4]
                ny += 1
        if wp.static(x > 0):
            if z < _FAR and t[i-1] < _FAR:
                dx[i-y-1] = 1. / z - 1. / t[i-1]
                nx += 1
    if valid < 2:
        return _FAR
    sx, sy = _slope(dx, nx), _slope(dy, ny)
    anchor = float(_FAR)
    for j in range(20):
        inv = 1. / t[j]
        delta_y = float(offset + (j // 4) * 2 * _HEIGHT) / float(2 * _HEIGHT)
        corrected = inv - sy * delta_y - sx * (float(j % 4) - 1.5)
        f = wp.where(corrected == inv, t[j], 1. / wp.max(corrected, 1. / _FAR))
        flat[j] = wp.where(t[j] < _FAR, f, _FAR)
        if wp.static(j >= 4):
            anchor = wp.min(anchor, _support(flat[j], flat[j-4]))
        if wp.static(j % 4 > 0):
            anchor = wp.min(anchor, _support(flat[j], flat[j-1]))
    if anchor >= _FAR:
        return _FAR
    band = wp.max(.04 * anchor, .035)
    total, original, count = float(0.), float(0.), float(0.)
    for k in range(20):
        if t[k] < _FAR and wp.abs(flat[k]-anchor) <= band:
            total += flat[k]
            original += t[k]
            count += 1.
    if count < 2.:
        return _FAR
    return wp.clamp(wp.where(count < .55 * float(valid), original, total) / count, _NEAR, _FAR)


@wp.kernel
def _deliver(noisy: wp.array3d[float], ids: wp.array[wp.int64], metadata: wp.array2d[int],
             previous: wp.array3d[float], image: wp.array3d[float]):
    b, row, col = wp.tid()
    lane = int(ids[b])
    if metadata[b, 5] != 0:
        image[lane, row, col] = previous[lane, row, col]
        return
    first = int(wp.rint(float(row * _RAW_H) / float(_HEIGHT)))
    end = int(wp.rint(float((row + 1) * _RAW_H) / float(_HEIGHT)))
    # Form the numerator in integer arithmetic to avoid cancellation in
    # (first + .5) - ((row + .5) * 190 / 42) near the lower image edge.
    offset = (first * 2 + 1) * _HEIGHT - (row * 2 + 1) * _RAW_H
    z = _reduce(noisy, b, col, first, end-first, offset)
    previous[lane, row, col] = z
    image[lane, row, col] = z


def deliver(sensor, raw, ids, normals, rho, motion, image, stream):
    """Update image[ids] and V25 state directly, consuming each counter once."""
    n = len(ids)
    if (raw.shape != (n, *lab_tof._RAW) or normals.shape != (n, 3, *lab_tof._RAW)
            or rho.shape != raw.shape or motion.shape != (n,) or image.shape != sensor.previous.shape
            or ids.shape != (n,) or ids.dtype != torch.long or ids.device != raw.device
            or sensor.steps.device != raw.device or not sensor.enhanced
            or any(a.dtype != torch.float32 or a.device != raw.device for a in (raw, normals, rho, motion, image))):
        raise ValueError("Expected packed enhanced V25 frames with int64 lane IDs on the sensor device")
    if not n:
        return
    metadata = raw.new_empty((len(ids), 6), dtype=torch.int32)
    noisy = torch.empty_like(raw)
    args = dict(device=str(raw.device), stream=stream)

    # Reuse borrowed descriptors across launches. The sensor owns all
    # per-episode tensors and all intermediates use the current Torch stream.
    def desc(a):
        return wp.from_torch(a, return_ctype=True)

    p = sensor.params
    lanes, info, s, depth = map(desc, (ids, metadata, p["strength"], noisy))
    wp.launch(_exposure, dim=n, **args, inputs=[
        lanes, desc(sensor.steps), desc(p["key"]), s, desc(p["hole_fraction"]), info])
    wp.launch(_pixels, dim=raw.shape, **args, inputs=[
        desc(raw), desc(normals), desc(rho), desc(motion), lanes, info,
        s, desc(p["pixel_drop"]), desc(p["scale"]), desc(p["sigma"]), depth])
    wp.launch(_deliver, dim=(n, *image.shape[1:]), **args, inputs=[
        depth, lanes, info, desc(sensor.previous), desc(image)])
