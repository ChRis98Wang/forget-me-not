"""Public Q1 V3 control and rectified depth interface. All lengths in metres."""
from dataclasses import dataclass

import numpy as np

DT = 0.02
FRAME_STRIDE = 5
_SIDES = ("left", "right")
_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
JOINTS = (
    *(f"{side}_{name}_joint" for side in _SIDES for name in _LEG),
    "waist_roll_joint", "waist_yaw_joint",
    *(f"{side}_{name}_joint" for side in _SIDES for name in _ARM),
)
NOMINAL = np.array(
    [-.20, 0., 0., .40, -.225, 0.] * 2 + [0., 0.]
    + [.12, .17, 0., .45, .12, -.17, 0., .45], dtype=np.float32,
)
ACTION_SCALE = np.array(
    [.50, .32, .33, .55, .32, .25] * 2 + [.18, .40]
    + [.45, .16, .35, .44] * 2, dtype=np.float32,
)
# Measured V3 ankle-frame footprint. Match the Z of the four flat contact spheres.
SOLE_POINTS = np.array([
    [94.907, 24.442, -41.1], [63.939, 31.476, -41.1],
    [-38.975, 30.323, -41.1], [-53.843, 16.948, -41.1],
    [-53.840, -16.956, -41.1], [-38.965, -30.326, -41.1],
    [63.982, -31.451, -41.1], [95.638, -23.684, -41.1],
]) * .001
SOLE_CENTER = np.array([.0225, 0., -.0411])


# Climb only. Increase available flexion progressively outside small corrections.
# These targets are inside the verified mechanical stops. No additional torque.
CLIMB_LOW = np.array(
    [-2.30, -.52, -.75, .10, -.70, -.29] + [-2.30, -.80, -.75, .10, -.70, -.29]
    + [-.21, -.85] + [-2.45, .01, -1.15, -.76] + [-2.45, -1.22, -1.15, -.76], np.float32,
)
CLIMB_HIGH = np.array(
    [.80, .80, .75, 2.30, .37, .29] + [.80, .52, .75, 2.30, .37, .29]
    + [.21, .85] + [1.38, 1.22, 1.15, 1.48] + [1.38, -.01, 1.15, 1.48], np.float32,
)


def action_target(action, mode="walk"):
    """Sensor-v1 residual to position command. The task selects the control map."""
    a = np.asarray(action, dtype=np.float32)
    if a.shape != (22,) or not np.isfinite(a).all():
        raise ValueError("Q1 expects 22 finite residual actions")
    a = np.clip(a, -1., 1.)
    if mode in ("climb", "traverse"):
        span = np.where(a >= 0., CLIMB_HIGH - NOMINAL, NOMINAL - CLIMB_LOW)
        scale = np.minimum(ACTION_SCALE, span)
        return np.clip(NOMINAL + a * (scale + np.abs(a) * (span - scale)), CLIMB_LOW, CLIMB_HIGH)
    target = NOMINAL + ACTION_SCALE * a
    target[[3, 9]] = np.maximum(target[[3, 9]], .1)
    return target


@dataclass(frozen=True)
class Camera:
    """Simulated pelvis-rigid rectified ToF. Supply calibrated parameters explicitly."""
    width: int = 288
    height: int = 190
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    offset: tuple[float, float, float] = (.085, 0., .39)
    pitch: float = 1.10
    near: float = .15
    far: float = 5.

    def __post_init__(self):
        if not all(isinstance(n, int) and n > 0 for n in (self.width, self.height)):
            raise ValueError("invalid sensor dimensions")
        object.__setattr__(self, "offset", tuple(self.offset))
        for key, default in (("fx", self.width * .60), ("fy", self.width * .60),
                             ("cx", (self.width - 1) / 2), ("cy", (self.height - 1) / 2)):
            if getattr(self, key) is None:
                object.__setattr__(self, key, default)
        params = (*self.offset, self.pitch, self.near, self.far, self.fx, self.fy, self.cx, self.cy)
        if (len(self.offset) != 3 or not np.isfinite(params).all()
                or min(self.fx, self.fy, self.near) <= 0 or self.near >= self.far):
            raise ValueError("invalid depth calibration")

    def rays(self):
        """Unnormalised FLU rays. Point in pelvis = offset + depth_z * ray."""
        v, u = np.indices((self.height, self.width), dtype=np.float64)
        x, y = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        return np.stack([c - s * y, -x, -s - c * y], -1)


ACTOR_SHAPES = {
    "imu": (6,), "q": (22,), "dq": (22,), "action": (22,),
    "command": (3,), "goal": (2,), "gait": (3,), "valid": (1,),
    "age": (1,), "depth": None,
}


def validate_actor(obs, camera=None):
    """Check the sensor boundary before tensorisation, including replay/shadow."""
    if set(obs) != set(ACTOR_SHAPES):
        raise ValueError(f"unexpected or missing actor keys: {set(obs) ^ set(ACTOR_SHAPES)}")
    for key, shape in ACTOR_SHAPES.items():
        x = np.asarray(obs[key])
        if (shape is not None and x.shape != shape) or not np.isfinite(x).all():
            raise ValueError(f"bad sensor field {key}")
    depth = np.asarray(obs["depth"])
    if depth.ndim != 2 or not depth.size or (depth < 0).any():
        raise ValueError("expected non-negative optical Z image")
    if camera is not None and depth.shape != (camera.height, camera.width):
        raise ValueError("depth calibration mismatch")
    if (obs["valid"][0] not in (0, 1) or obs["age"][0] < 0
            or bool(obs["valid"][0]) != bool(depth.any())):
        raise ValueError("depth validity or exposure age mismatch")


def gait_frequency(command):
    """Full left-to-left stride cycles per second."""
    return float(np.clip(1.10 + .95 * np.linalg.norm(command[:2]), 1.18, 1.62))
