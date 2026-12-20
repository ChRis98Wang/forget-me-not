"""Plane-aware T1 ToF reduction shared by NumPy and JAX. All depths are optical Z in metres."""
import numpy as np

RAW_SHAPE = (190, 288)
POLICY_SHAPE = (42, 72)
NEAR, FAR = .25, 6.
RESIZE = "Non-overlapping bins, local inverse-Z slopes and supported foreground mean, v1"

# Each raw pixel centre belongs to exactly one bin. Pad the twenty shorter
# bins with one masked row so all reductions have the same static shape.
_H, _W = POLICY_SHAPE
_EDGES = np.rint(np.arange(_H + 1) * RAW_SHAPE[0] / _H).astype(np.int32)
_ROWS = _EDGES[:-1, None] + np.arange(5, dtype=np.int32)
_LIVE = (_ROWS < _EDGES[1:, None])[:, None, :, None]
_DY = (_ROWS + .5 - ((np.arange(_H) + .5) * RAW_SHAPE[0] / _H)[:, None]).astype(np.float32)[:, None, :, None]
_DX = np.arange(-1.5, 2., dtype=np.float32)
_INDEX = _ROWS.clip(max=RAW_SHAPE[0] - 1).ravel()


def tile_grid():
    """Row indices, live mask, dy and dx for device backends. Treat as read-only."""
    return _INDEX, _LIVE, _DY, _DX


def _slope(xp, a, b, ok):
    # torch.nanmedian takes the lower middle value for even sample counts.
    # At most 16 adjacent pairs per bin, so only the eight smallest matter.
    delta = xp.where(ok, a - b, xp.inf)
    delta = delta.reshape(delta.shape[:-2] + (delta.shape[-2] * delta.shape[-1],))
    support = ok.sum(axis=(-1, -2), dtype=xp.int32)
    if xp is np:
        ordered = np.sort(delta, axis=-1)
    else:
        from jax import lax
        ordered = -lax.top_k(-delta, 8)[0]
    rank = xp.maximum(support - 1, 0) // 2
    median = xp.take_along_axis(ordered, rank[..., None], axis=-1)[..., 0]
    return xp.where(support >= 4, median, 0.)[..., None, None]


def _pair(xp, a, b):
    # Reject isolated spikes. Never span a tile boundary or bridge a hole.
    tolerance = xp.maximum(.025 * xp.minimum(a, b), .018)
    ok = (a < FAR) & (b < FAR) & (xp.abs(a - b) <= tolerance)
    return xp.where(ok, (a + b) * .5, FAR).min(axis=(-1, -2))


def reduce_depth(xp, z):
    """Reduce (..., 190, 288) raw depth to (..., 42, 72) float32, without adding noise."""
    z = xp.asarray(z, dtype=xp.float32)
    if z.shape[-2:] != RAW_SHAPE:
        raise ValueError("Expected optical Z in metres with final dimensions (190, 288)")
    z = xp.where((z >= NEAR) & (z < FAR), z, FAR)
    rows = xp.take(z, xp.asarray(_INDEX), axis=-2)
    t = rows.reshape(z.shape[:-2] + (_H, 5, _W, 4)).swapaxes(-3, -2)
    valid = xp.asarray(_LIVE) & (t < FAR)

    # Inverse depth is affine on a plane. Estimate its slopes within the bin
    # and evaluate the supported surface at the nominal policy pixel centre.
    inv = 1. / t
    sy = _slope(xp, inv[..., 1:, :], inv[..., :-1, :], valid[..., 1:, :] & valid[..., :-1, :])
    sx = _slope(xp, inv[..., 1:], inv[..., :-1], valid[..., 1:] & valid[..., :-1])
    centre = inv - sy * xp.asarray(_DY) - sx * xp.asarray(_DX)
    # A zero correction should preserve the original float32 measurement.
    corrected = xp.where(centre == inv, t, 1. / xp.maximum(centre, 1. / FAR))
    flat = xp.where(valid, corrected, FAR)
    anchor = xp.minimum(_pair(xp, flat[..., 1:], flat[..., :-1]),
                        _pair(xp, flat[..., 1:, :], flat[..., :-1, :]))
    band = xp.maximum(.04 * anchor, .035)
    keep = valid & (xp.abs(flat - anchor[..., None, None]) <= band[..., None, None])
    count = keep.sum(axis=(-1, -2), dtype=xp.float32)
    # Keep a small foreground object at its own depth, independent of the
    # dominant surface's slope. Require at least two supporting returns.
    minority = count < .55 * valid.sum(axis=(-1, -2), dtype=xp.float32)
    values = xp.where(minority[..., None, None], t, flat)
    mean = xp.where(keep, values, 0.).sum(axis=(-1, -2)) / xp.maximum(count, 1.)
    return xp.where((anchor < FAR) & (count >= 2), xp.clip(mean, NEAR, FAR), FAR)
