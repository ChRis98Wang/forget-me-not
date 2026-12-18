"""Direct stair velocity commands, independent of robot pose and terrain geometry."""
import numpy as np

BLOCK = 120   # 2.4 s at 50 Hz
BLOCKS = 12   # different schedules for outbound and reverse
MAX_VY = .06
MAX_WZ = .20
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


def command(xp, program, stage, tick):
    """Heading-frame vx, vy in m/s and gyro z in rad/s. Stage 1 is a full stop."""
    stage, tick = xp.asarray(stage), xp.asarray(tick)
    row = (stage == 2) * BLOCKS + (tick // BLOCK) % BLOCKS
    cmd = xp.take_along_axis(program, row[..., None, None], axis=-2)[..., 0, :]
    # + - - + cancels the commanded yaw integral and its first moment.
    quarter = (tick % BLOCK) // (BLOCK // 4)
    sign = xp.where(stage == 1, 0, xp.where((quarter == 0) | (quarter == 3), 1, -1))
    return cmd * xp.stack((1 - stage, sign, sign), axis=-1).astype(xp.float32)


def tracking(xp, cmd, rotation, qvel):
    """Score the pre-action setpoint, including the last tick before a stage switch."""
    yaw = xp.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])
    c, s = xp.cos(yaw), xp.sin(yaw)
    vx = qvel[..., 0] * c + qvel[..., 1] * s
    vy = qvel[..., 1] * c - qvel[..., 0] * s
    dx, dy, dw = vx - cmd[..., 0], vy - cmd[..., 1], qvel[..., 5] - cmd[..., 2]
    motion = xp.exp(-((dx/.18)**2 + (dy/.12)**2))
    progress = xp.sign(cmd[..., 0]) * qvel[..., 0] / xp.maximum(xp.abs(cmd[..., 0]), .05)
    shaping = .45 * xp.clip(progress, -1., 1.) - .35 * (1. - xp.exp(-(dw/.25)**2))
    return motion, shaping, dict(vx_mae=xp.abs(dx), vy_mae=xp.abs(dy), wz_mae=xp.abs(dw))
