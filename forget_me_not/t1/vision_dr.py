"""T1 ToF stress envelopes in optical Z metres. These are engineering priors.

Calibration, noise amplitude and fault rates are fixed for one episode.
Counter-based frame noise lets CPU and MJX reproduce each capture without
sharing any random draws with the terrain or physical randomization.
"""
import numpy as np

from .depth import FAR, NEAR


PRESETS = ("off", "deploy", "strong")
MAX_LATENCY = 4
_EDGE_M = .04
# Each interval is sampled uniformly once per episode. Pixel sizes refer to
# the 42 x 72 depth image seen by the policy, after camera rectification.
_RANGES = {
    "deploy": dict(mount=(-.005, .005), pitch=(-1.5, 1.5), scale=(.99, 1.01),
                   bias=(-.008, .008), sigma=(.002, .006), quantum=(.001, .002),
                   pixel_drop=(0., .02), edge=(0., .12), patch=(0., .15),
                   patch_width=(3, 8), patch_height=(2, 5), freeze=(0., .03), latency=(0, 2)),
    "strong": dict(mount=(-.010, .010), pitch=(-3., 3.), scale=(.98, 1.02),
                   bias=(-.015, .015), sigma=(.005, .012), quantum=(.002, .005),
                   pixel_drop=(0., .06), edge=(0., .25), patch=(0., .35),
                   patch_width=(4, 14), patch_height=(3, 9), freeze=(0., .08), latency=(0, MAX_LATENCY)),
}


def describe(preset):
    if preset not in PRESETS:
        raise ValueError(f"Unknown T1 vision preset {preset!r}")
    if preset == "off":
        return dict(preset=preset)
    return dict(preset=preset, per_episode_uniform={k: list(v) for k, v in _RANGES[preset].items()},
                units="mount XYZ delta, bias, quantum and sigma in m, pitch delta in deg, patch size in policy pixels",
                latency="uniform integer 50 Hz control ticks, inclusive, reset history primed with initial pose",
                noise="triangular, std(z) = sigma * (0.75 + 0.25*z*z)",
                edge_threshold_m=_EDGE_M, invalid_m=FAR,
                probabilities="pixel_drop per pixel, edge per discontinuity, patch and freeze per exposure",
                freeze="repeat last delivered frame on a scheduled exposure except at reset")


class Episodes:
    """Keep the same per-world calibration through partial resets."""
    def __init__(self, count, seed, preset):
        describe(preset)
        self.preset = preset
        self.rng = [np.random.default_rng([seed + i, 0x544F46]) for i in range(count)]
        self.params = {k: np.zeros((count, 3) if k == "mount" else count, np.float32)
                       for k in _RANGES["deploy"]}
        self.params["latency"] = np.zeros(count, np.int32)
        self.params["scale"].fill(1.)
        self.params["key"] = np.zeros(count, np.uint32)

    def reset(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self.rng),):
            raise ValueError("Expected one reset flag per T1")
        if self.preset != "off":
            ranges = _RANGES[self.preset]
            for i in np.flatnonzero(mask):
                rng = self.rng[i]
                self.params["key"][i] = rng.integers(2**32, dtype=np.uint32)
                for name, (low, high) in ranges.items():
                    if name in ("patch_width", "patch_height", "latency"):
                        value = rng.integers(low, high + 1)
                    else:
                        value = rng.uniform(low, high, size=3 if name == "mount" else None)
                    self.params[name][i] = value
        return self.params


def _mix(xp, x):
    """32-bit integer mixer with intentional modular multiplication."""
    x = (x ^ (x >> xp.uint32(16))) * xp.uint32(0x7feb352d)
    x = (x ^ (x >> xp.uint32(15))) * xp.uint32(0x846ca68b)
    return x ^ (x >> xp.uint32(16))


def _pair(xp, bits):
    lo = bits & xp.uint32(0xffff)
    hi = bits >> xp.uint32(16)
    return lo.astype(xp.float32) / 65536., hi.astype(xp.float32) / 65536.


def _valid_depth(xp, z):
    return xp.clip(xp.where(xp.isfinite(z) & (z > 0), z, FAR), NEAR, FAR).astype(xp.float32)


def corrupt(xp, p, steps, clean, previous):
    """Corrupt scheduled N x H x W captures. The caller holds intervening frames.

    Steps are per-world 50 Hz policy indices. An exposure lost in transport
    repeats the last delivered image on the same 10 Hz clock. The first
    image is always new, so no image can leak across episodes.
    """
    z = _valid_depth(xp, clean)
    _, h, w = z.shape

    def param(name):
        return p[name][:, None, None]

    frame = _mix(xp, p["key"] + steps.astype(xp.uint32) * xp.uint32(0x9e3779b9))
    freeze, patch = _pair(xp, frame)
    u, v = _pair(xp, _mix(xp, frame ^ xp.uint32(0x735a2d97)))
    x = xp.arange(w)[None, None, :]
    y = xp.arange(h)[None, :, None]
    left = xp.floor(u * (w + 1 - p["patch_width"]))[:, None, None]
    top = xp.floor(v * (h + 1 - p["patch_height"]))[:, None, None]
    hole = ((patch < p["patch"])[:, None, None]
            & (x >= left) & (x < left + param("patch_width"))
            & (y >= top) & (y < top + param("patch_height")))

    # Mix two independent counters per pixel. There is no host-side image RNG.
    pixel = xp.arange(h*w, dtype=xp.uint32).reshape(1, h, w)
    counter = frame[:, None, None] + pixel + xp.uint32(1)
    lost, fly = _pair(xp, _mix(xp, counter))
    a, b = _pair(xp, _mix(xp, counter ^ xp.uint32(0x68bc21eb)))

    # At a depth step, mixed returns interpolate foreground and background.
    # A missing neighbour produces a hole instead. Never wrap around the image.
    right = xp.concatenate((z[:, :, 1:], z[:, :, -1:]), axis=2)
    down = xp.concatenate((z[:, 1:], z[:, -1:]), axis=1)
    other = xp.where(xp.abs(right - z) > xp.abs(down - z), right, down)
    mixed = (xp.abs(other - z) > _EDGE_M) & (fly < param("edge"))
    invalid = (z >= FAR) | hole | (lost < param("pixel_drop")) | (mixed & (other >= FAR))
    alpha = .25 + .5 * fly / xp.maximum(param("edge"), 1e-6)
    z = xp.where(mixed, z + alpha * (other - z), z)
    jitter = (a - b) * 2.4494897 * param("sigma") * (.75 + .25 * z * z)
    z = z * param("scale") + param("bias") + jitter
    quantum = param("quantum")
    z = xp.where(quantum > 0, xp.rint(z / xp.maximum(quantum, 1e-6)) * quantum, z)
    z = xp.where(invalid, FAR, xp.clip(z, NEAR, FAR))
    if previous is not None:
        hold = ((steps > 0) & (freeze < p["freeze"]))[:, None, None]
        z = xp.where(hold, _valid_depth(xp, previous), z)
    return z.astype(xp.float32)
