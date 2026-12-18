"""QYRO T1-V2 diagonal trot, in cycles and radians.

The 50 Hz policy observes phase t. advance() and targets() compute the joint
command for phase t+1. The post-step contact reward uses that same phase.
See assets/README.md for geometry and the local T1 gait baseline.
"""
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

DT = 0.02
RECOVERY_LIFT = 0.45  # Fraction of nominal clearance while stepping in place.
MJCF = Path(__file__).parent / "assets" / "t1.xml"
LEGS = ("FL", "FR", "RL", "RR")
MOTORS = tuple(f"{leg}_{part}" for leg in LEGS for part in ("HIP_ROLL", "HIP_PITCH", "KNEE"))
_xml = ElementTree.parse(MJCF)
HOME = np.fromstring(_xml.find("./keyframe/key[@name='home']").attrib["ctrl"], sep=" ")
LIMITS = np.array([
    np.fromstring(_xml.find(f"./actuator/position[@name='{name}']").attrib["ctrlrange"], sep=" ")
    for name in MOTORS
])
_OFFSETS = np.array([0.0, 0.5, 0.5, 0.0])
_THIGH = np.array([0.215] * 2 + [0.235] * 2)
_SHANK = np.array([np.hypot(0.021555, 0.21228)] * 2 + [0.245] * 2)
_BIAS = np.array([np.arctan2(0.021555, 0.21228)] * 2 + [0.0] * 2)
_HEIGHT = np.array([0.378] * 2 + [0.330] * 2)
_X = np.array([0.0066] * 2 + [-0.0068] * 2)
SCALE = np.tile([0.20, 0.28, 0.32], 4)


@dataclass(frozen=True)
class GaitState:
    phase: float = 0.0
    speed: float = 0.0
    recovery: bool = False


def advance(state, vx, frequency=1.65, *, recovery=False):
    """Ramp the signed command at 1 m/s². Allow in-place steps without longitudinal drive."""
    vx = float(np.float32(vx))
    if not 0.5 <= frequency <= 4 or not -0.5 <= vx <= 0.5:
        raise ValueError("Expected frequency [0.5,4] Hz and vx in [-0.5,0.5] m/s")
    speed = state.speed + float(np.clip(vx - state.speed, -DT, DT))
    if abs(speed) < 1e-8:
        speed = 0.0
        if not recovery:
            return GaitState(state.phase, speed)
    return GaitState((state.phase + frequency * DT) % 1.0, speed, bool(recovery))


def clock(state, duty=0.60):
    """Return per-leg support flags, desired clearance (m) and swing progress."""
    if not 0.5 <= duty < 0.85:
        raise ValueError("Expected support fraction in [0.5,0.85)")
    u = (state.phase + _OFFSETS - 0.5 * (duty - 0.5)) % 1.0
    t = np.clip(u / (1.0 - duty), 0.0, 1.0)
    stance = u >= 1.0 - duty
    progress = np.where(stance, (1.0 - u) / duty, t * t * (3.0 - 2.0 * t))
    scale = min(abs(state.speed) / 0.2, 1.0)
    lift = 0.079 * max(scale, RECOVERY_LIFT if state.recovery else 0.)
    clearance = np.where(stance, 0.0, lift * np.sin(np.pi * t) ** 2)
    return stance | (state.speed == 0.0 and not state.recovery), clearance, progress


def reference(state, frequency=1.65, duty=0.60):
    """Sagittal IK. Reverse stride for negative vx, preserving the support bias."""
    if state.speed == 0.0 and not state.recovery:
        return HOME.copy()
    _, clearance, progress = clock(state, duty)
    # With passive rear wheels, mirroring the fore-aft bias tips the body
    # backwards. Keep the bias and halve the stride for reverse walking.
    center = -0.055 * min(abs(state.speed) / 0.2, 1.0)
    gain = 2.0 if state.speed > 0.0 else 1.0
    stride = np.clip(gain * state.speed * duty / frequency, -0.18, 0.18)
    dx = _X + center + (progress - 0.5) * stride
    dz = _HEIGHT - clearance
    cosine = (dx**2 + dz**2 - _THIGH**2 - _SHANK**2) / (2 * _THIGH * _SHANK)
    knee = -np.arccos(np.clip(cosine, -0.999, 0.999))
    pitch = np.arctan2(-dx, dz) - np.arctan2(_SHANK * np.sin(knee), _THIGH + _SHANK * np.cos(knee))
    return np.stack((np.zeros(4), pitch, knee - _BIAS), axis=1).ravel()


def clipped_action(action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (12,) or not np.isfinite(action).all():
        raise ValueError("Expected 12 finite leg residuals")
    return np.clip(action, -1.0, 1.0)


def targets(state, action, frequency=1.65, duty=0.60):
    """Return 12 absolute target angles after residual and joint-limit clipping."""
    angles = reference(state, frequency, duty) + SCALE * clipped_action(action)
    return np.clip(angles, LIMITS[:, 0], LIMITS[:, 1])


def proprio(omega, gravity, q, qd, prev, state):
    """Body gyro in rad/s, unit projected gravity, 12 leg angles/speeds, previous residual, clock."""
    angle = 2.0 * np.pi * state.phase
    obs = np.concatenate((omega, gravity, np.asarray(q) - HOME, qd, clipped_action(prev),
                          [np.sin(angle), np.cos(angle)])).astype(np.float32)
    if obs.shape != (44,) or not np.isfinite(obs).all():
        raise ValueError("Expected finite 44D T1 observation")
    return obs
