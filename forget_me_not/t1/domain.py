"""T1 episode dynamics, command transport and proprioceptive measurements.

All random streams are separate from terrain, gait and camera sampling. Only
measurements are delayed/noised. The simulator, targets and PPO labels stay clean.
"""
import numpy as np

from . import gait

PRESETS = ("off", "deploy", "wbc")
DELAY_TICKS = (4, 5, 6, 7, 8, 10)
# Actuated joints in the T1 V2 model. Two free wheels are interleaved.
DOF = np.array([6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18])
WHEELS = np.array([15, 19])
PUSH_PERIOD, PUSH_DURATION = 1500, 50  # ticks at 500 Hz
PUSH_RANGE = (15., 15., 25., 2.5, 2.5, 1.5)
NOISE_STD = (.025,) * 3 + (.006,) * 3 + (.005,) * 12 + (.10,) * 12
BIAS = (.015,) * 3 + (.010,) * 2 + (0.,) + (.005,) * 12 + (0.,) * 12


def describe(preset):
    if preset not in PRESETS:
        raise ValueError(f"Unknown T1 DR preset {preset}")
    if preset == "off":
        return {"preset": "off"}
    # deploy starts narrower for transferring a solved policy. wbc spans
    # the user's WBC envelopes where the MuJoCo model has a counterpart.
    wide = preset == "wbc"
    return dict(preset=preset, schema=1, physics_ms=2, control_ms=20,
                mu=[.1 if wide else .3, 1.5], rolling=[.005, .03],
                solref_damping=[.75, 1.1], condim=6,
                mass=[.8, 1.2] if wide else [.9, 1.1],
                inertia=[.8, 1.2] if wide else [.9, 1.1],
                payload=[-.5, 1.], com=[-.010, .010] if wide else [-.005, .005],
                kp=[.8, 1.2], kd=[.8, 1.2], strength=[.9, 1.2],
                motor_offset=[-.01, .01], armature=[.8, 1.2],
                damping=[.0, .04], friction=[.0, .08],
                q0=[-.20, .20] if wide else [-.07, .07],
                rear_inward_roll_max=.10 if wide else .07, wheel0=[-2., 2.],
                delay_ticks=list(DELAY_TICKS), feedback_frames=[0] if wide else [0, 1],
                sensor_std=list(NOISE_STD), sensor_bias_max=list(BIAS),
                push_first_tick=[500, 1000], push_period_ticks=PUSH_PERIOD,
                push_duration_ticks=PUSH_DURATION, wrench_max=list(PUSH_RANGE))


class Episodes:
    """Only draw new parameters for reset rows. Never draw in the step loop."""

    def __init__(self, count, seed, preset):
        self.preset = preset
        self.spec = describe(preset)
        self.rng = [np.random.default_rng([seed + i, 0x54D2]) for i in range(count)]
        self.values = {}

    def reset(self, mask):
        if np.shape(mask) != (len(self.rng),):
            raise ValueError("Expected one reset flag per T1")
        ids = np.flatnonzero(mask)
        if not len(ids) or self.spec["preset"] == "off":
            return self.values
        spec = self.spec
        # One fixed-size block per lane, independent of the order of resets.
        raw = np.stack([self.rng[i].random(256, dtype=np.float32) for i in ids])
        cursor = 0

        def put(name, values):
            if name not in self.values:
                self.values[name] = np.zeros((len(self.rng), *values.shape[1:]), values.dtype)
            self.values[name][ids] = values

        def take(*shape):
            nonlocal cursor
            start = cursor
            cursor += int(np.prod(shape))
            return raw[:, start:cursor].reshape(len(ids), *shape)

        for name, shape in (
            ("mu", ()), ("rolling", ()), ("solref_damping", ()), ("payload", ()),
            ("mass", (17,)), ("inertia", (17,)), ("com", (17, 3)),
            ("kp", (12,)), ("kd", (12,)), ("strength", (12,)), ("motor_offset", (12,)),
            ("armature", (12,)), ("damping", (12,)), ("friction", (12,)),
            ("q0", (12,)), ("wheel0", (2,)),
        ):
            lo, hi = spec[name]
            if name == "q0":
                # Simultaneously tucking both rear legs can start with the
                # knee cylinders interpenetrating. Narrow only inward roll.
                lo, hi = np.full(12, lo, np.float32), np.full(12, hi, np.float32)
                lo[6], hi[9] = -spec["rear_inward_roll_max"], spec["rear_inward_roll_max"]
            put(name, lo + (hi - lo) * take(*shape))
        for name, choices in (("delay", DELAY_TICKS), ("feedback_delay", spec["feedback_frames"])):
            put(name, np.asarray(choices, np.int32)[(take() * len(choices)).astype(np.int32)])
        lo, hi = spec["push_first_tick"]
        put("push_tick", lo + (take() * (hi - lo + 1)).astype(np.int32))
        put("wrench", (2 * take(6) - 1) * np.asarray(PUSH_RANGE, np.float32))
        put("sensor_bias", (2 * take(30) - 1) * np.asarray(BIAS, np.float32))
        put("key", (take() * 2.**32).astype(np.uint32))
        return self.values


def validate(m):
    if not (m.nbody == 18 and m.nv == 20 and m.nu == 12 and m.body("BASELINK").id == 1
            and np.array_equal(m.jnt_dofadr[m.actuator_trnid[:, 0]], DOF)
            and np.array_equal(m.jnt_qposadr[m.actuator_trnid[:, 0]], DOF + 1)
            and np.isclose(m.opt.timestep, .002)):
        raise ValueError("DR expects T1 V2 joint order and 500 Hz physics")


def model_fields(xp, base, p):
    """Construct batched fields from the pristine model on either backend."""
    n = p["kp"].shape[0]

    def expand(field):
        return xp.broadcast_to(field, (n, *field.shape))

    def legs(field, values):
        return xp.concatenate((expand(field[:6]), values[:, :9], expand(field[15:16]),
                               values[:, 9:], expand(field[19:])), axis=1)

    # Set both sides of each geom pair. MuJoCo combines equal-priority
    # friction using max, so changing only the floor cannot reach low mu.
    fr = expand(base.geom_friction)
    mu = xp.broadcast_to(p["mu"][:, None], fr.shape[:2])
    rolling = xp.broadcast_to(p["rolling"][:, None], fr.shape[:2])
    sr = expand(base.geom_solref)
    mass = base.body_mass[1:] * p["mass"]
    gain, bias = expand(base.actuator_gainprm), expand(base.actuator_biasprm)
    kp = gain[..., 0] * p["kp"] * p["strength"]
    kd = -bias[..., 2] * p["kd"] * p["strength"]
    return dict(
        geom_friction=xp.stack((mu, fr[..., 1], rolling), -1),
        geom_solref=xp.stack((sr[..., 0], xp.broadcast_to(p["solref_damping"][:, None], mu.shape)), -1),
        body_mass=xp.concatenate((expand(base.body_mass[:1]), mass[:, :1] + p["payload"][:, None], mass[:, 1:]), 1),
        body_inertia=xp.concatenate((expand(base.body_inertia[:1]), base.body_inertia[1:] * p["inertia"][..., None]), 1),
        body_ipos=xp.concatenate((expand(base.body_ipos[:1]), base.body_ipos[1:] + p["com"]), 1),
        dof_armature=legs(base.dof_armature, base.dof_armature[DOF] * p["armature"]),
        dof_damping=legs(base.dof_damping, p["damping"]),
        dof_frictionloss=legs(base.dof_frictionloss, p["friction"]),
        actuator_gainprm=xp.concatenate((kp[..., None], gain[..., 1:]), -1),
        actuator_biasprm=xp.concatenate((xp.stack((kp * p["motor_offset"], -kp, -kd), -1), bias[..., 3:]), -1),
    )


class WarpConstants:
    """Refresh MuJoCo's mass-dependent solver constants only on reset.

    Setting the fields on an MJX model alone leaves contact inverse weights
    and subtree masses at the XML values. Reuse one small native data buffer.
    """
    names = ("body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0")

    def __init__(self, model, count):
        import copy
        import mujoco
        self.base = model
        self.scratch = copy.copy(model)
        self.data = mujoco.MjData(self.scratch)
        self.values = {name: np.broadcast_to(getattr(model, name), (count, *getattr(model, name).shape))
                       .astype(np.float32) for name in self.names}

    def reset(self, mask, p):
        import mujoco
        ids = np.flatnonzero(mask)
        if len(ids):
            fields = model_fields(np, self.base, {k: v[ids] for k, v in p.items()})
            for row, lane in enumerate(ids):
                for name in ("body_mass", "body_inertia", "body_ipos", "dof_armature"):
                    getattr(self.scratch, name)[:] = fields[name][row]
                mujoco.mj_setConst(self.scratch, self.data)
                for name in self.names:
                    self.values[name][lane] = getattr(self.scratch, name)
        return self.values


def initial(p, starts):
    """Exact T1 forward kinematics at reset (base yaw only), including wheel tilt."""
    q = np.clip(starts[:, DOF + 1] + p["q0"], *gait.LIMITS.T)
    starts[:, DOF + 1] = q
    roll, pitch, knee = q.reshape(-1, 4, 3).transpose(2, 0, 1)
    down = gait._THIGH * np.cos(pitch) + gait._SHANK * np.cos(pitch + knee + gait._BIAS)
    side = np.array([.10615, -.10615, .077065, -.077365])
    c, s = np.cos(roll), np.sin(roll)
    bottom = down * c - side * s
    bottom[:, :2] += .022
    bottom[:, 2:] += .07 * np.abs(c[:, 2:]) + .015 * np.abs(s[:, 2:])
    starts[:, 2] = np.maximum(starts[:, 2], bottom.max(axis=1) + .001)
    vel = np.zeros((len(starts), 20), dtype=starts.dtype)
    vel[:, WHEELS] = p["wheel0"]
    return vel


def apply_native(model, data, p):
    import mujoco
    validate(model)
    for name, value in model_fields(np, model, p).items():
        getattr(model, name)[:] = value[0]
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qvel[:] = initial(p, data.qpos[None])[0]


def wrench(xp, p, tick):
    """A 100 ms world-frame push every 3 s, alternating direction, including lift."""
    t = tick - p["push_tick"]
    active = (t >= 0) & (t % PUSH_PERIOD < PUSH_DURATION)
    sign = xp.where((t // PUSH_PERIOD) % 2 == 0, 1., -1.)
    force = p["wrench"] * xp.where(active, sign, 0.).astype(xp.float32)[:, None]
    return xp.concatenate((force[:, :2], xp.abs(force[:, 2:3]), force[:, 3:]), 1)


def feedback(xp, p, steps, proprio, previous):
    """Delay measured channels only. Previous residual and gait clock are local."""
    # Stateless per-episode integer hash. A second read at the same timestamp
    # (e.g. partial reset of another world) must not introduce new noise.
    h = p["key"][:, None] ^ (steps.astype(xp.uint32)[:, None] * xp.uint32(0x9E3779B9))
    h = h ^ (xp.arange(30, dtype=xp.uint32) * xp.uint32(0x85EBCA6B))
    h = (h ^ (h >> 16)) * xp.uint32(0x7FEB352D)
    h = (h ^ (h >> 15)) * xp.uint32(0x846CA68B)
    h = h ^ (h >> 16)
    noise = ((h >> 8).astype(xp.float32) * (2. / 2**24) - 1.) * 1.7320508
    sample = proprio[:, :30] + p["sensor_bias"] + noise * xp.asarray(NOISE_STD, xp.float32)
    gravity = sample[:, 3:6]
    gravity = gravity / xp.maximum(xp.linalg.norm(gravity, axis=1, keepdims=True), 1.e-6)
    sample = xp.concatenate((sample[:, :3], gravity, sample[:, 6:]), 1)
    if previous is None:
        previous = sample
    delayed = xp.where(((steps > 0) & (p["feedback_delay"] > 0))[:, None], previous, sample)
    return xp.concatenate((delayed, proprio[:, 30:]), 1), sample
