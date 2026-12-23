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
FAST_ACCEL = 2.0  # m/s², only when entering/leaving the faster forward gait.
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
    fast: bool = False
    twist: tuple[float, float, float] | None = None


def cadence(xp, speed, frequency):
    """Continuous phase. At 1 m/s use at least 3.5 Hz with the original 18 cm stroke."""
    blend = xp.clip((speed - .28) / .72, 0., 1.)
    return frequency + xp.maximum(0., 3.5 - frequency) * blend


def ramp(xp, speed, vx, fast):
    change = DT
    if fast:
        change = xp.where((speed > .280001) | (vx > .280001), FAST_ACCEL * DT, DT)
    return speed + xp.clip(vx - speed, -change, change)


def advance(state, vx, frequency=1.65, *, recovery=False, fast=False):
    """Ramp the clock speed. Only the opt-in FMN forward gait can exceed 0.5 m/s."""
    vx = float(np.float32(vx))
    limit = 1. if fast else .5
    if not 0.5 <= frequency <= 4 or not -.5 <= vx <= limit:
        raise ValueError(f"Expected frequency [0.5,4] Hz and vx in [-0.5,{limit}] m/s")
    speed = float(ramp(np, state.speed, vx, fast))
    if abs(speed) < (1.e-7 if fast else 1.e-8):
        speed = 0.0
        if not recovery:
            return GaitState(state.phase, speed)
    if fast:
        frequency = float(cadence(np, speed, frequency))
    return GaitState((state.phase + frequency * DT) % 1.0, speed, bool(recovery), fast)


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
    if state.fast:
        frequency = cadence(np, state.speed, frequency)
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


def walk_speed(xp, cmd):
    """Equivalent nonnegative clock speed, including turns about the base."""
    vx, vy, wz = (cmd[..., i] for i in range(3))
    return xp.minimum(1., xp.sqrt(vx*vx + vy*vy + (.23*wz)**2))


def walk_blend(xp, previous, cmd):
    """Bound vector changes even on 180-degree switches at constant speed."""
    dv = cmd[..., :2] - previous[..., :2]
    norm = xp.sqrt((dv*dv).sum(axis=-1) + 1.e-12)
    step = xp.where((walk_speed(xp, previous) > .280001) |
                    (walk_speed(xp, cmd) > .280001), FAST_ACCEL*DT, DT)
    gain = xp.minimum(1., step/norm)
    v = previous[..., :2] + dv*gain[..., None]
    w = previous[..., 2] + xp.clip(cmd[..., 2] - previous[..., 2], -4.*DT, 4.*DT)
    twist = xp.stack((v[..., 0], v[..., 1], w), axis=-1)
    return xp.where(xp.abs(twist) < 1.e-6, 0., twist)


def walk_advance(state, cmd3, frequency=1.65):
    twist = walk_blend(np, np.asarray(state.twist or (0., 0., 0.)), cmd3)
    speed = float(walk_speed(np, twist))
    phase = (state.phase + cadence(np, speed, frequency)*DT) % 1. if speed else state.phase
    return GaitState(float(phase), speed, fast=True, twist=tuple(twist))


def walk_ik(xp, phase, speed, cmd, frequency, duty, constants, *, with_planar=False):
    """Shared NumPy/Torch diagonal gait with roll compensation for offset hips."""
    offsets, mid, height, thigh, shank, bias, home, *_ = constants
    u = (phase[..., None] + offsets - .5*(duty-.5)) % 1.
    stance = u >= 1. - duty
    t = xp.clip(u/(1.-duty), 0., 1.)
    progress = xp.where(stance, (1.-u)/duty, t*t*(3.-2.*t))
    scale = xp.clip(speed[..., None]/.2, 0., 1.)
    lift = xp.where(stance, 0., .079*scale*xp.sin(np.pi*t)**2)
    # Position measured from BASELINK. Lateral distance from each hip roll
    # joint to its sole is nonzero, so the sagittal leg length changes in roll.
    x0 = xp.asarray([.18, .18, -.18, -.18], dtype=xp.float32)
    y0 = xp.asarray([.16615, -.16615, .134065, -.134365], dtype=xp.float32)
    offset = xp.asarray([.10615, -.10615, .077065, -.077365], dtype=xp.float32)
    vx, vy, wz = (cmd[..., i, None] for i in range(3))
    interval = duty / cadence(xp, speed, frequency)[..., None]
    fore = (vx-wz*y0)*interval
    side = (vy+wz*x0)*interval
    stroke_x = xp.clip(xp.where(fore > 0., 2.*fore, fore), -.18, .18)
    stroke_y = xp.clip(side, -.115, .115)
    # Passive rear wheels roll freely along X. Shift support aft by up to
    # another 2 cm in a sidestep; keep the original fore/aft reference.
    lateral = vy / xp.maximum(speed[..., None], 1.e-6)
    dx = mid - (.055 + .020*lateral**2)*scale + (progress-.5)*stroke_x
    dy = offset + (progress-.5)*stroke_y
    dz = height - lift
    sagittal = xp.sqrt(xp.maximum(.001, dy*dy + dz*dz - offset*offset))
    roll = xp.arctan2(dy, dz) - xp.arctan2(offset, sagittal)
    cosine = (dx*dx + sagittal*sagittal - thigh*thigh - shank*shank)/(2.*thigh*shank)
    knee = -xp.arccos(xp.clip(cosine, -.999, .999))
    pitch = xp.arctan2(-dx, sagittal) - xp.arctan2(shank*xp.sin(knee), thigh+shank*xp.cos(knee))
    q = xp.stack((roll, pitch, knee-bias), axis=-1).reshape((*cmd.shape[:-1], 12))
    stopped = speed[..., None] == 0.
    result = xp.where(stopped, home, q), stance | stopped, lift
    if with_planar:
        # Nominal XY in the body frame before adding policy residuals.
        # x0 already includes the mid-stance sagittal offset.
        xy = xp.stack((x0 + dx - mid, y0 + (progress-.5)*stroke_y), axis=-1)
        return (*result, xy)
    return result


def walk_reference(state, cmd3, frequency=1.65, duty=.60):
    return walk_ik(np, np.asarray(state.phase), np.asarray(state.speed), np.asarray(state.twist or cmd3),
                   frequency, duty, (_OFFSETS, _X, _HEIGHT, _THIGH, _SHANK, _BIAS, HOME))[0]
