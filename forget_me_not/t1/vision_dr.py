"""T1 ToF stress envelopes in optical Z metres. These are engineering priors.

Calibration, noise amplitude and fault rates are fixed for one episode.
Counter-based frame noise lets CPU and MJX reproduce each capture without
sharing any random draws with the terrain or physical randomization.
"""
import numpy as np

from . import depth
from .depth import FAR, NEAR
from .tof_reduce import POLICY_SHAPE, RAW_SHAPE, RESIZE, reduce_depth


PRESETS = ("off", "deploy", "strong", "v25")
MAX_LATENCY = 4
V25_RAMP_STEPS = 30_000
_LIGHT_PROBABILITY = .30
_V25_POSE = dict(mount=.003, roll=2., pitch=3., yaw=2.)
# Endpoints for linear interpolation, including at cold start.
_V25_LIMITS = dict(scale_error=(.01, .02), sigma=(.030, .050),
                   pixel_drop=(.015, .030), hole_fraction=(.02, .04), max_latency=(3, 6))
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


def max_latency(preset):
    """Maximum history offset in 50 Hz ticks, shared by native and batched simulation."""
    return _V25_LIMITS["max_latency"][1] if preset == "v25" else MAX_LATENCY


def v25_progress(control_steps):
    """Fraction of the light-to-heavy ramp available to newly reset episodes."""
    if not np.isfinite(control_steps) or control_steps < 0:
        raise ValueError("Expected nonnegative elapsed control steps")
    return min(control_steps / V25_RAMP_STEPS, 1.)


def describe(preset):
    if preset not in PRESETS:
        raise ValueError(f"Unknown T1 vision preset {preset!r}")
    if preset == "off":
        return dict(preset=preset)
    if preset == "v25":
        return dict(
            preset=preset, raw_width=depth.V25_WIDTH, raw_height=depth.V25_HEIGHT,
            fixed_fov_deg=[depth.V25_HFOV, depth.V25_VFOV], optical_z_m=[NEAR, FAR], invalid_m=FAR,
            light_probability=_LIGHT_PROBABILITY, heavy_probability=1. - _LIGHT_PROBABILITY,
            ramp_control_steps=V25_RAMP_STEPS,
            reset="Independent per episode. Heavy limits interpolate from light to full at reset",
            pose_symmetric_limits=_V25_POSE.copy(),
            units="Translation per axis and sigma in m, roll/pitch/yaw in deg, latency in 20 ms ticks",
            light_limits={k: pair[0] for k, pair in _V25_LIMITS.items()},
            heavy_limits={k: pair[1] for k, pair in _V25_LIMITS.items()},
            latency="Uniform integer 2 to floor(max_latency), inclusive. History primed at reset",
            sampling="Uniform symmetric pose and scale error. Uniform sigma and pixel_drop from zero to limit",
            noise="Independent Gaussian, assumed std(z) = sigma * z / 6 for valid optical depths in metres",
            hole="One raw rectangle per frame, uniform area fraction from zero to limit before rounding, "
                 "uniform aspect ratio 0.5 to 2, uniform placement within frame",
            full_grid=True, policy_shape=list(POLICY_SHAPE), resize=RESIZE)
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
        self.light_probability = _LIGHT_PROBABILITY
        self.rng = [np.random.default_rng([seed + i, 0x544F46]) for i in range(count)]
        fields = _RANGES["deploy"]
        if preset == "v25":
            # A zero quantum also identifies the tolerance for unquantized CPU/JAX comparisons.
            fields = (*_V25_POSE, "scale", "sigma", "pixel_drop", "hole_fraction", "strength", "quantum")
        self.params = {k: np.zeros((count, 3) if k == "mount" else count, np.float32)
                       for k in fields}
        if preset == "v25":
            self.params["heavy"] = np.zeros(count, bool)
        self.params["latency"] = np.zeros(count, np.int32)
        self.params["scale"].fill(1.)
        self.params["key"] = np.zeros(count, np.uint32)

    def reset(self, mask, control_steps=0):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self.rng),):
            raise ValueError("Expected one reset flag per T1")
        if self.preset == "v25":
            ramp = v25_progress(control_steps)
            for i in np.flatnonzero(mask):
                rng, p = self.rng[i], self.params
                p["key"][i] = rng.integers(2**32, dtype=np.uint32)
                heavy = rng.random() >= self.light_probability
                strength = ramp if heavy else 0.
                p["heavy"][i], p["strength"][i] = heavy, strength
                limits = {k: low + strength * (high - low) for k, (low, high) in _V25_LIMITS.items()}
                for name, bound in _V25_POSE.items():
                    p[name][i] = rng.uniform(-bound, bound, size=3 if name == "mount" else None)
                p["scale"][i] = 1. + rng.uniform(-limits["scale_error"], limits["scale_error"])
                p["sigma"][i] = rng.uniform(0., limits["sigma"])
                p["pixel_drop"][i] = rng.uniform(0., limits["pixel_drop"])
                p["hole_fraction"][i] = limits["hole_fraction"]
                p["latency"][i] = rng.integers(2, int(limits["max_latency"]) + 1)
        elif self.preset != "off":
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


def _v25_corrupt(xp, p, frame, z):
    """Apply sensor faults on the exposure grid, before any reduction."""
    h, w = RAW_SHAPE
    if z.shape[1:] == POLICY_SHAPE:
        # Compatibility for previously reduced frames. These coordinates
        # only select noise counters, never pixels from a raw image.
        rows, cols = depth.V25_ROWS, depth.V25_COLS
        z = _valid_depth(xp, z)
    elif z.shape[1:] == RAW_SHAPE:
        rows, cols = np.arange(h), np.arange(w)
        # Invalid raw returns must stay invalid even under scale/noise drift.
        z = xp.where(xp.isfinite(z) & (z >= NEAR) & (z < FAR), z, FAR).astype(xp.float32)
    else:
        raise ValueError("Expected V25 raw or policy image size")
    x = xp.asarray(cols, dtype=xp.int32)[None, None, :]
    y = xp.asarray(rows, dtype=xp.int32)[None, :, None]

    # The area cap applies before independent rounding of both side lengths.
    area_draw, aspect_draw = _pair(xp, frame)
    area = area_draw * p["hole_fraction"] * (h*w)
    aspect = .5 + 1.5 * aspect_draw
    width = xp.rint(xp.sqrt(area * aspect))[:, None, None]
    height = xp.rint(xp.sqrt(area / aspect))[:, None, None]
    u, v = _pair(xp, _mix(xp, frame ^ xp.uint32(0x735a2d97)))
    left = xp.floor(u[:, None, None] * (w + 1 - width))
    top = xp.floor(v[:, None, None] * (h + 1 - height))
    hole = (x >= left) & (x < left + width) & (y >= top) & (y < top + height)

    counter = frame[:, None, None] + (y * w + x).astype(xp.uint32) + xp.uint32(1)
    lost, _ = _pair(xp, _mix(xp, counter))
    a, b = _pair(xp, _mix(xp, counter ^ xp.uint32(0x68bc21eb)))
    # Box-Muller with open-interval radial draws to avoid log(0).
    gaussian = xp.sqrt(-2. * xp.log(a + .5 / 65536.)) * xp.cos(2. * np.pi * b)
    std = p["sigma"][:, None, None] * (z / FAR)
    faulty = z * p["scale"][:, None, None] + gaussian * std
    invalid = (z >= FAR) | hole | (lost < p["pixel_drop"][:, None, None])
    return xp.where(invalid, FAR, xp.clip(faulty, NEAR, FAR)).astype(xp.float32)


def corrupt(xp, p, steps, clean, previous):
    """Produce N x 42 x 72 policy frames. The caller holds intervening frames.

    V25 simulations pass full N x 190 x 288 optical Z captures. All V25
    sensor faults precede reduction. Already reduced inputs keep their size.
    Steps are per-world 50 Hz policy indices. An exposure lost in transport
    repeats the last delivered image on the same 10 Hz clock. The first
    image is always new, so no image can leak across episodes.
    """
    def param(name):
        return p[name][:, None, None]

    frame = _mix(xp, p["key"] + steps.astype(xp.uint32) * xp.uint32(0x9e3779b9))
    if "hole_fraction" in p:
        noisy = _v25_corrupt(xp, p, frame, clean)
        if noisy.shape[1:] == RAW_SHAPE:
            return reduce_depth(xp, noisy)
        return noisy
    z = _valid_depth(xp, clean)
    _, h, w = z.shape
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
