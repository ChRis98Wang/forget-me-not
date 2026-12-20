"""Direct stair velocity commands with optional tilt-based training speedup."""
import numpy as np

from . import challenges

BLOCK = 120   # 2.4 s at 50 Hz
BLOCKS = 12   # different schedules for outbound and reverse
MAX_VY = .06
MAX_WZ = .20
RAMP_TICKS = 50   # 1 second at 50 Hz, once per travel stage
_TILT_CUTOFF = float(np.cos(np.deg2rad(12.)))
_TILT_FULL = float(np.cos(np.deg2rad(4.)))
KEYS = ("vx_mae", "vy_mae", "wz_mae")


def generator(seed):
    return np.random.default_rng([seed, 0x53504545])


def sample(rng, speed, fixed=False):
    """The signs of lateral/yaw pulses balance within each speed block."""
    program = np.zeros((2 * BLOCKS, 3), np.float32)
    if fixed:
        program[:, 0] = speed
    else:
        program[:, 0] = speed * rng.uniform(.7, 1.3, len(program))
        program[:, 1] = rng.uniform(-MAX_VY, MAX_VY, len(program))
        program[:, 2] = rng.uniform(-MAX_WZ, MAX_WZ, len(program))
        program[rng.random(len(program)) < .40, 1:] = 0.
    return program


def upright_gain(xp, upright):
    """From R[2, 2] (negative projected gravity z). Full within 4°, off at 12°."""
    return xp.clip((xp.asarray(upright) - _TILT_CUTOFF) / (_TILT_FULL - _TILT_CUTOFF), 0., 1.)


def command(xp, program, stage, tick, *, adaptive=False, upright=1.,
            forward_cap=.40, reverse_cap=.30):
    """Heading-frame vx, vy in m/s and gyro z in rad/s. Caps apply only in adaptive mode."""
    stage, tick = xp.asarray(stage), xp.asarray(tick)
    row = (stage == 2) * BLOCKS + (tick // BLOCK) % BLOCKS
    cmd = xp.take_along_axis(program, row[..., None, None], axis=-2)[..., 0, :]
    # + - - + cancels the commanded yaw integral and its first moment.
    quarter = (tick % BLOCK) // (BLOCK // 4)
    sign = xp.where(stage == 1, 0, xp.where((quarter == 0) | (quarter == 3), 1, -1))
    cmd = cmd * xp.asarray(xp.stack((1 - stage, sign, sign), axis=-1), dtype=xp.float32)
    if not adaptive:
        return cmd

    # Only ramp the bonus. The gait controller already limits acceleration from rest.
    t = xp.clip(tick / RAMP_TICKS, 0., 1.)
    straight = 1. - xp.maximum(xp.abs(cmd[..., 1]) / .045, xp.abs(cmd[..., 2]) / .15)
    gain = t*t*(3. - 2.*t) * upright_gain(xp, upright) * xp.maximum(straight, 0.)
    base = xp.abs(cmd[..., 0])
    # Keep slow blocks at .14 m/s. A nominal .20 block can reach the full cap.
    demand = xp.clip((base - .14) / .06, 0., 1.)
    ceiling = xp.clip(xp.where(stage == 2, reverse_cap, forward_cap), 0., .5)
    bonus = demand * xp.maximum(ceiling - base, 0.)
    vx = xp.sign(cmd[..., 0]) * xp.minimum(base + gain * bonus, ceiling)
    return xp.asarray(xp.stack((vx, cmd[..., 1], cmd[..., 2]), axis=-1), dtype=cmd.dtype)


def tracking(xp, cmd, rotation, qvel, *, travel_vx=None):
    """Score the pre-action setpoint, including the last tick before a stage switch."""
    yaw = xp.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])
    c, s = xp.cos(yaw), xp.sin(yaw)
    vx = qvel[..., 0] * c + qvel[..., 1] * s
    vy = qvel[..., 1] * c - qvel[..., 0] * s
    dx, dy, dw = vx - cmd[..., 0], vy - cmd[..., 1], qvel[..., 5] - cmd[..., 2]
    motion = xp.exp(-((dx/.18)**2 + (dy/.12)**2))
    forward = qvel[..., 0] if travel_vx is None else travel_vx
    progress = xp.sign(cmd[..., 0]) * forward / xp.maximum(xp.abs(cmd[..., 0]), .05)
    travel = challenges.progress_reward(xp, progress, cmd[..., 0] == 0., qvel)
    shaping = travel - .35 * (1. - xp.exp(-(dw/.25)**2))
    return motion, shaping, dict(vx_mae=xp.abs(dx), vy_mae=xp.abs(dy), wz_mae=xp.abs(dw))
