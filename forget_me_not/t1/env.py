"""Single QYRO T1-V2 CPU simulation, with independent policy and camera clocks.

The robot faces +X throughout the out-and-back task. Contact, height, velocity
and pose supervision come from MuJoCo; the deployable input is restricted to
proprio, command, depth and fresh. No auto-reset.
"""
import math
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from . import depth, gait, precision, route

_CAMERA_STEPS = 5
_PIT = -0.24
_BASE_TURN = 1.8
_START_EDGE, _END_EDGE = 0.35, 1.45
_AXIS = np.linspace(-0.48, 0.48, 9)
_GRID = np.stack(np.meshgrid(_AXIS, _AXIS, indexing="ij"), axis=-1).reshape(-1, 2)
_RADII = np.array([0.022, 0.022, 0.07, 0.07])


def _layout(rng, difficulty=1., approach_m=.30, precision_level=None):
    """Two pads and independent left/right footholds (x, y, half sizes, top)."""
    boxes = [(_START_EDGE - 0.75, 0, 0.75, 0.60, 0), (_END_EDGE + 0.75, 0, 0.75, 0.60, 0)]
    if precision_level is not None and precision_level > 10:
        result = precision.layout(rng, boxes, precision_level)
        result[:, 0] += approach_m
        return result
    for x in np.linspace(_START_EDGE + 0.11, _END_EDGE - 0.11, 5):
        for side in (-1, 1):
            boxes.append((x + rng.uniform(-0.008, 0.008), side * rng.uniform(0.14, 0.18),
                          rng.uniform(0.081, 0.10), rng.uniform(0.088, 0.12), rng.uniform(-0.02, 0.02)))
    boxes = np.array(boxes)
    # Interpolate from two wide, nearly contiguous lanes to individual
    # stones. Sample the same layout at every level for paired evaluation.
    if difficulty < 1.:
        easy = np.array([(x, side * .16, .109, .158, 0.)
                         for x in np.linspace(_START_EDGE + .11, _END_EDGE - .11, 5)
                         for side in (-1, 1)])
        boxes[2:] = easy + difficulty * (boxes[2:] - easy)
    # Give the camera a view of the first pair before it is below the FOV.
    boxes[:, 0] += approach_m
    return boxes


def _scene(boxes):
    root = ET.parse(gait.MJCF)
    world = root.find("worldbody")
    for geom in world.iter("geom"):
        geom.set("group", "1")
    level = _PIT if len(boxes) else 0.0
    ET.SubElement(world, "geom", type="plane", name="floor", size="5 5 0.1",
                  group="0", pos=f"0 0 {level}", rgba="0.32 0.37 0.4 1")
    for i, (x, y, rx, ry, z) in enumerate(boxes):
        ET.SubElement(world, "geom", type="box", name=f"tile_{i}", group="0",
                      pos=f"{x} {y} {(z + level) / 2}", size=f"{rx} {ry} {(z - level) / 2}",
                      rgba="0.57 0.66 0.7 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root.getroot(), encoding="unicode"))
    if tuple(model.actuator(i).name for i in range(model.nu)) != gait.MOTORS:
        raise ValueError("T1 actuator names must follow FL FR RL RR, then roll pitch knee")
    return model


class T1Env:
    """Cross the course, hold the far pad, then reverse to the starting pad.

    A reset samples a new terrain layout. Steps 0, 5, 10, ... of each local
    episode deliver new depth. obs['pose'] is [world x, y, z, yaw] in SI units.
    """

    def __init__(self, terrain="flat", seed=0, wait_s=1.0, frequency=1.65, duty=0.60, speed=0.2,
                 difficulty=1.0, approach_m=.30, camera="legacy", mount=None, pitch_deg=None, stable=False,
                 precision_level=None):
        self.stable = stable
        if precision_level is not None:
            if not isinstance(precision_level, int) or not 10 <= precision_level <= precision.MAX_LEVEL:
                raise ValueError(f"Expected precision_level in [10,{precision.MAX_LEVEL}]")
            if precision_level > 10 and (terrain != "stones" or difficulty != 1.):
                raise ValueError("Precision levels above 10 require stones and difficulty=1")
        self.precision_level = precision_level
        if terrain not in ("flat", "stones"):
            raise ValueError("Expected flat or stones")
        if not math.isfinite(wait_s) or wait_s < 0 or not 0 < speed <= 0.5:
            raise ValueError("Expected nonnegative wait_s and speed in (0,0.5] m/s")
        if not 0.5 <= frequency <= 4 or not 0.5 <= duty < 0.85:
            raise ValueError("Expected frequency [0.5,4] Hz and duty [0.5,0.85)")
        if not 0. <= difficulty <= 1.:
            raise ValueError("Expected stone difficulty in [0,1]")
        if not 0. <= approach_m <= .6:
            raise ValueError("Expected approach_m in [0,0.6]")
        self.camera = camera
        self.mount, self.pitch_deg = depth.camera_pose(camera, mount, pitch_deg)
        self.approach_m = approach_m if terrain == "stones" else 0.
        self.turn = _BASE_TURN + self.approach_m
        self.difficulty = difficulty
        self.terrain, self.rng = terrain, np.random.default_rng(seed)
        self.frequency, self.duty, self.speed = frequency, duty, speed
        self.wait_steps = math.ceil(wait_s / gait.DT)
        self.max_steps = self.wait_steps + math.ceil((4 * self.turn / speed + 2) / gait.DT)
        self.model = None
        self._done = True

    def _build(self):
        self.boxes = (_layout(self.rng, self.difficulty, self.approach_m, self.precision_level)
                      if self.terrain == "stones" else np.empty((0, 5)))
        self.model = model = _scene(self.boxes)
        self.data = mujoco.MjData(model)
        self.substeps = round(gait.DT / model.opt.timestep)
        if not np.isclose(self.substeps * model.opt.timestep, gait.DT):
            raise ValueError("Policy period must be a multiple of the physics timestep")
        joints = model.actuator_trnid[:, 0]
        self._q = model.jnt_qposadr[joints]
        self._qd = model.jnt_dofadr[joints]
        self._foot = {model.geom("foot_" + name).id: i for i, name in enumerate(gait.LEGS)}
        self._sites = [model.site("sole_" + name).id for name in gait.LEGS]
        self._base = model.body("BASELINK").id
        self._floor = model.geom("floor").id

    def reset(self):
        if self.model is None or self.terrain == "stones":
            self._build()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        if self.stable:
            y, yaw = route.spawn(self.rng)
            self.data.qpos[1] = y
            self.data.qpos[3:7] = (math.cos(yaw/2), 0., 0., math.sin(yaw/2))
        mujoco.mj_forward(self.model, self.data)
        self.state = gait.GaitState()
        self.prev = np.zeros(12, dtype=np.float32)
        self.steps = self.waited = 0
        self._last_contacts = np.zeros(4, dtype=bool)
        self.stage = "out"
        self._done = False
        return self._observe()

    @property
    def vx(self):
        return {"out": self.speed, "wait": 0.0, "back": -self.speed}[self.stage]

    def height_at(self, xy):
        if len(self.boxes) == 0:
            return np.zeros(len(xy))
        inside = (np.abs(xy[:, None, :] - self.boxes[:, :2]) <= self.boxes[:, 2:4]).all(axis=-1)
        return np.where(inside, self.boxes[:, 4], _PIT).max(axis=1)

    def _observe(self):
        d = self.data
        r = d.xmat[self._base].reshape(3, 3)
        yaw = math.atan2(r[1, 0], r[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        xy = _GRID @ [[c, s], [-s, c]] + d.qpos[:2]
        fresh = self.steps % _CAMERA_STEPS == 0
        if fresh:
            self._depth = depth.render(self.model, d, camera=self.camera, mount=self.mount, pitch_deg=self.pitch_deg)
        return dict(
            proprio=gait.proprio(d.qvel[3:6], -r[2], d.qpos[self._q], d.qvel[self._qd], self.prev, self.state),
            command=(route.command(np, self.vx, d.qpos[1], yaw).astype(np.float32)
                     if self.stable else np.array([self.vx, 0, 0], dtype=np.float32)),
            depth=self._depth.copy(),
            fresh=fresh,
            height=(self.height_at(xy) + 0.4 - d.qpos[2]).astype(np.float32),
            pose=np.array([*d.qpos[:3], yaw], dtype=np.float32),
            velocity=(r.T @ d.qvel[:3]).astype(np.float32),
        )

    def _physics(self):
        """Average solver contact loads over all physical substeps, in world Z."""
        d, m = self.data, self.model
        loads = np.zeros(4)
        force = np.empty(6)
        pit = False
        for _ in range(self.substeps):
            mujoco.mj_step(m, d)
            for i in range(d.ncon):
                con = d.contact[i]
                a, b = con.geom
                if m.geom_bodyid[a] == 0:
                    terrain, limb, sign = a, b, 1.0
                elif m.geom_bodyid[b] == 0:
                    terrain, limb, sign = b, a, -1.0
                else:
                    continue
                if self.terrain == "stones" and terrain == self._floor and con.dist <= 0:
                    pit = True
                if limb in self._foot:
                    mujoco.mj_contactForce(m, d, i, force)
                    loads[self._foot[limb]] += sign * (force[:3] @ con.frame[2::3])
        mujoco.mj_forward(m, d)
        return loads / self.substeps > 2.0, pit

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping or after the episode ends")
        a = gait.clipped_action(action)
        d = self.data
        vx = self.vx
        self.state = gait.advance(self.state, vx, self.frequency)
        d.ctrl[:] = gait.targets(self.state, a, self.frequency, self.duty)
        contacts, pit = self._physics()
        self.steps += 1
        x, y, z = d.qpos[:3]
        R = d.xmat[self._base].reshape(3, 3)
        fall = bool(z < 0.205 or R[2, 2] < 0.62 or pit)
        exits = route.exits(np, x, y, R[0, 0], self.turn, ("out", "wait", "back").index(self.stage))
        outside = bool(exits["outside"])
        if self.stage == "out" and x >= self.turn:
            self.stage = "wait" if self.wait_steps else "back"
        elif self.stage == "wait":
            self.waited += 1
            if self.waited >= self.wait_steps:
                self.stage = "back"
        success = bool(self.stage == "back" and abs(x) <= 0.08 and abs(y) < 0.22 and R[0, 0] > 0.85
                       and not (fall or outside))
        terminated = fall or outside or success
        truncated = self.steps >= self.max_steps and not terminated
        self._done = terminated or truncated

        stance, clearance, _ = gait.clock(self.state, self.duty)
        sync = float(np.mean(contacts == stance))
        soles = d.site_xpos[self._sites]
        ground = self.height_at(soles[:, :2])
        # Measure clearance from the nominal deck when the foot is over a gap.
        error = (soles[:, 2] - _RADII) - np.maximum(ground, -0.02) - clearance
        velocity = R.T @ d.qvel[:3]
        if self.stable:
            velocity = d.qvel[:3]
        motion = np.exp(-((velocity[0] - vx) / 0.2) ** 2 - (velocity[1] / 0.22) ** 2)
        # At gamma=.99 a perfect nonterminal step is worth at most 2.65.
        # Credit its discounted continuation on success so loitering near
        # home cannot earn a higher return than completing the trip.
        finish = 2.65 * .99 / (1. - .99) + 10.
        reward = (1.4 * motion + 0.9 * sync - 7.0 * np.abs(error).mean()
                  - 2.5 * (1 - R[2, 2]) - 15 * (z - 0.37) ** 2
                  - 0.035 * np.sum(d.qvel[3:6] ** 2) - 0.1 * np.mean(a**2)
                  - 0.08 * np.mean((a - self.prev) ** 2) - 1.5 * y**2 + 0.35 * R[0, 0]
                  - 8.0 * (fall or outside) + finish * success)
        if self.stable:
            # Offset the additional maximum per-step progress when finishing.
            reward += route.shaping(np, vx, y, R[0, 0], d.qvel[:3]) + .45*99*success
        self.prev = a
        if self.stage == "back":
            progress = 1 + max(0, self.turn - x) / (self.turn - 0.08)
        else:
            progress = 1 if self.stage == "wait" else x / self.turn
        info = dict(success=success, fall=fall, outside=outside, progress=float(np.clip(progress / 2, 0, 1)),
                    gait_match=sync, stage=self.stage, contacts=contacts, stance=stance)
        info.update(exits)
        if self.precision_level is not None:
            scores = (precision.score(np, self.boxes, soles, stance, contacts, self._last_contacts,
                                      self.precision_level, True)
                      if self.terrain == "stones" else dict.fromkeys(precision.KEYS, 0.))
            self._last_contacts = contacts.copy()
            reward -= scores["support_cost"]
            info.update(scores)
        return self._observe(), float(reward), terminated, truncated, info
