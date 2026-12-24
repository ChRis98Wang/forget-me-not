"""Single QYRO T1-V2 CPU simulation, with independent policy and camera clocks.

The robot faces +X throughout the out-and-back task. Contact, height, velocity
and pose supervision come from MuJoCo; the deployable input is restricted to
proprio, command, depth and fresh. No auto-reset.
"""
import math
from collections import deque
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .toy_map import toy_heights
from . import challenges, depth, domain, gait, route, stair_speed, waypoint, vision_dr as vision

_CAMERA_STEPS = 5
_PIT = -0.24
_BASE_TURN = 1.8
_STAGES = ("out", "wait", "back")
_START_EDGE, _END_EDGE = 0.35, 1.45
_AXIS = np.linspace(-0.48, 0.48, 9)
_GRID = np.stack(np.meshgrid(_AXIS, _AXIS, indexing="ij"), axis=-1).reshape(-1, 2)
_RADII = np.array([0.022, 0.022, 0.07, 0.07])


def _layout(rng, difficulty=1., approach_m=.30):
    """Two pads and independent left/right footholds (x, y, half sizes, top)."""
    boxes = [(_START_EDGE - 0.75, 0, 0.75, 0.60, 0), (_END_EDGE + 0.75, 0, 0.75, 0.60, 0)]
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


def _scene(boxes, challenge=None, rolling=False):
    root = ET.parse(gait.MJCF)
    if rolling:
        # MuJoCo only allocates rolling friction constraints at condim=6.
        root.find("default/geom").set("condim", "6")
    world = root.find("worldbody")
    for geom in world.iter("geom"):
        geom.set("group", "1")
    level = _PIT if len(boxes) and not challenge else 0.0
    ET.SubElement(world, "geom", type="plane", name="floor", size="12 12 0.1" if challenge else "5 5 0.1",
                  group="0", pos=f"0 0 {level}", rgba="0.32 0.37 0.4 1")
    for i, (x, y, rx, ry, z) in enumerate(boxes):
        center, half = (z + level)/2, (z - level)/2
        if challenge == "toys" and z < 0:
            center, half = -2., .01
        color = "0.94 0.38 0.12 1" if challenge == "toys" else "0.57 0.66 0.7 1"
        ET.SubElement(world, "geom", type="box", name=f"tile_{i}", group="0",
                      pos=f"{x} {y} {center}", size=f"{rx} {ry} {half}", rgba=color)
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
                 difficulty=1.0, approach_m=.30, camera=None, mount=None, pitch_deg=None, stable=False,
                 dr_preset="off", vision_dr="off", command_mode="velocity", vision_steps=0,
                 stair_velocity=False, fixed_speed=False, adaptive_speed=False, forward_cap=.40, reverse_cap=.30,
                 toy_corridor=False, route_guard=False, waypoint_forward_cap=None):
        if command_mode not in ("velocity", "waypoint"):
            raise ValueError("Expected velocity or waypoint command_mode")
        if stair_velocity and (terrain not in challenges.TASKS or command_mode != "velocity"):
            raise ValueError("Direct velocity commands require a challenge terrain and velocity mode")
        speed_limit = .50 if fixed_speed else .35
        if stair_velocity and not .10 <= speed <= speed_limit:
            raise ValueError(f"Expected direct speed in [0.10, {speed_limit:.2f}] m/s")
        if fixed_speed and not stair_velocity:
            raise ValueError("fixed_speed requires stair_velocity")
        if adaptive_speed and not (stair_velocity or (command_mode == "waypoint" and terrain in challenges.TASKS)):
            raise ValueError("Adaptive speed requires a waypoint challenge or direct stair velocity")
        if not (.10 <= forward_cap <= .50 and .10 <= reverse_cap <= .50):
            raise ValueError("Direct velocity caps must be in [0.10, 0.50] m/s")
        self.adaptive_speed = adaptive_speed and not fixed_speed
        self.toy_corridor = toy_corridor and terrain == "toys" and command_mode == "waypoint"
        # Checkpoint evaluation can override the terrain.
        self.route_guard = route_guard and self.toy_corridor
        if waypoint_forward_cap is not None and not speed <= waypoint_forward_cap <= 1.:
            raise ValueError("Waypoint forward cap must lie between nominal speed and 1.0 m/s")
        self.waypoint_forward_cap = (waypoint_forward_cap if self.adaptive_speed and
                                     terrain == "toys" and command_mode == "waypoint" else None)
        self.forward_cap, self.reverse_cap = forward_cap, reverse_cap
        self.stair_velocity, self.fixed_speed = stair_velocity, fixed_speed
        self.speed_rng = stair_speed.generator(seed) if stair_velocity else None
        self.command_mode = command_mode
        self.wp_rng = waypoint.generator(seed) if command_mode == "waypoint" else None
        self.stable = stable or stair_velocity or command_mode == "waypoint"
        self.challenge = terrain if terrain in challenges.TASKS else None
        if terrain not in ("flat", "stones", *challenges.TASKS):
            raise ValueError("Expected flat or stones, or a challenge terrain (stairs, bridge, toys)")
        if not math.isfinite(wait_s) or wait_s < 0 or not 0 < speed <= 0.5:
            raise ValueError("Expected nonnegative wait_s and speed in (0,0.5] m/s")
        if not 0.5 <= frequency <= 4 or not 0.5 <= duty < 0.85:
            raise ValueError("Expected frequency [0.5,4] Hz and duty [0.5,0.85)")
        max_difficulty = challenges.MAX_STAIR_DIFFICULTY if terrain in challenges.STAIRS else 1.
        if terrain == "toys":
            challenges.toy_level(difficulty)
        elif not 0. <= difficulty <= max_difficulty:
            raise ValueError(f"Expected {terrain} difficulty in [0,{max_difficulty:g}]")
        if not 0. <= approach_m <= .6:
            raise ValueError("Expected approach_m in [0,0.6]")
        if camera is None:
            camera = "tof_v25" if vision_dr == "v25" else "legacy"
        if vision_dr == "v25" and camera != "tof_v25":
            raise ValueError("V25 vision requires the fixed tof_v25 camera")
        if not isinstance(vision_steps, (int, np.integer)) or vision_steps < 0:
            raise ValueError("Expected a nonnegative control step count for vision")
        self.vision_steps = int(vision_steps)
        self.camera = camera
        self.mount, self.pitch_deg = depth.camera_pose(camera, mount, pitch_deg)
        self.dr = None if dr_preset == "off" else domain.Episodes(1, seed, dr_preset)
        self.visual = None if vision_dr == "off" else vision.Episodes(1, seed, vision_dr)
        self._visual_seed = seed
        self.enhanced_tof = False
        self.approach_m = approach_m if terrain != "flat" else 0.
        self.turn = _BASE_TURN + self.approach_m
        if self.challenge:
            self.turn = challenges.turn_distance(terrain, approach_m)
        self.difficulty = difficulty
        self.terrain, self.rng = terrain, np.random.default_rng(seed)
        self.frequency, self.duty, self.speed = frequency, duty, speed
        self.wait_steps = math.ceil(wait_s / gait.DT)
        self.max_steps = self.wait_steps + math.ceil((4 * self.turn / speed + 2) / gait.DT)
        self.model = None
        self._done = True

    def use_enhanced_tof(self):
        """Opt in before the first reset without changing the saved env schema.

        MuJoCo sees static terrain only. Training lane 0's per-box reflectance
        proxies are synthetic, with no calibrated near-IR material model.
        """
        if self.model is not None:
            raise RuntimeError("Select enhanced ToF before the first reset")
        if self.camera != "tof_v25" or (self.visual is not None and self.visual.preset != "v25"):
            raise ValueError("Enhanced ToF requires tof_v25 with --vision-dr v25 or off")
        if self.visual is not None:
            from .lab_tof import ActiveToF
            self.visual = ActiveToF(1, self._visual_seed, "cpu")
        self.enhanced_tof = True

    def _build(self):
        self.boxes = _layout(self.rng, self.difficulty, self.approach_m) if self.terrain == "stones" else np.empty((0, 5))
        if self.challenge:
            self.boxes = challenges.layout(self.challenge, self.rng, self.difficulty, self.approach_m)
        self.model = model = _scene(self.boxes, self.challenge, rolling=self.dr is not None)
        self._toys = ({model.geom(f"tile_{i}").id: i for i in range(len(self.boxes))}
                      if self.terrain == "toys" else {})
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
        self._reflectance = None
        if self.enhanced_tof and self.visual is not None:
            # Match the deterministic material assignment in lab_rays._trace for lane 0.
            self._reflectance = np.zeros(model.ngeom, np.float32)
            self._reflectance[self._floor] = .55
            for i in range(len(self.boxes)):
                self._reflectance[model.geom(f"tile_{i}").id] = .12 + .8 * ((i*37 + 19) % 101) / 100.

    def reset(self):
        # Randomized models must start from the nominal MJCF every episode.
        if self.model is None or self.terrain != "flat" or self.dr is not None:
            self._build()
        if self.dr is None:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        else:
            self.dr_state = self.dr.reset(np.ones(1, bool))
            domain.apply_native(self.model, self.data, self.dr_state)
            self._last_ctrl = gait.HOME.copy()
            self._previous_sensor = None
        if self.visual is not None:
            self.visual_state = self.visual.reset(np.ones(1, bool), self.vision_steps)
        if self.stable:
            y, yaw = route.spawn(self.rng)
            self.data.qpos[1] = y
            self.data.qpos[3:7] = (math.cos(yaw/2), 0., 0., math.sin(yaw/2))
        mujoco.mj_forward(self.model, self.data)
        self.state = gait.GaitState()
        self.prev = np.zeros(12, dtype=np.float32)
        self.steps = self.waited = 0
        self.toy_cooldown = np.zeros(len(self._toys), dtype=np.int32)
        self.toy_count = 0
        self.toy_segment_hit = False
        self.toy_peak = 0.
        self.stage = "out"
        if self.stair_velocity:
            self.program = stair_speed.sample(self.speed_rng, self.speed, self.fixed_speed)
            self.stage_tick = 0
        if self.command_mode == "waypoint":
            self.path = waypoint.make_path(self.terrain, self.turn, self.boxes, self.wp_rng)
            self.wp_index = 1
        self._done = False
        return self._observe()

    def _waypoint_command(self, yaw):
        return waypoint.command(np, self.path, self.wp_index, _STAGES.index(self.stage),
                                self.data.qpos[:2], yaw, (self.max_steps-self.steps)*gait.DT)

    def _stair_command(self):
        return stair_speed.command(np, self.program, _STAGES.index(self.stage), self.stage_tick,
                                   adaptive=self.adaptive_speed, upright=self._upright,
                                   forward_cap=self.forward_cap, reverse_cap=self.reverse_cap)

    def _gait_request(self):
        if self.stair_velocity:
            return float(self._stair_command()[0]), False
        if self.command_mode == "waypoint":
            r = self.data.xmat[self._base].reshape(3, 3)
            cmd = self._waypoint_command(math.atan2(r[1, 0], r[0, 0]))
            return float(waypoint.gait_speed(np, cmd, self._cruise)), bool(waypoint.recovery(np, cmd))
        return {"out": self.speed, "wait": 0.0, "back": -self.speed}[self.stage], False

    @property
    def vx(self):
        return self._gait_request()[0]

    def height_at(self, xy):
        if len(self.boxes) == 0:
            return np.zeros(len(xy))
        inside = (np.abs(xy[:, None, :] - self.boxes[:, :2]) <= self.boxes[:, 2:4]).all(axis=-1)
        return np.where(inside, self.boxes[:, 4], 0. if self.challenge else _PIT).max(axis=1)

    def _observe(self):
        d = self.data
        r = d.xmat[self._base].reshape(3, 3)
        yaw = math.atan2(r[1, 0], r[0, 0])
        if self._toys:
            surface = toy_heights(np, d.qpos[:3], yaw, self.boxes)
        else:
            c, s = math.cos(yaw), math.sin(yaw)
            surface = self.height_at(_GRID @ [[c, s], [-s, c]] + d.qpos[:2])
        fresh = self.steps % _CAMERA_STEPS == 0
        if self.visual is not None:
            pose = (d.xpos[self._base].copy(), r.copy())
            if self.steps == 0:
                length = vision.max_latency(self.visual.preset) + 1
                self._poses = deque([pose] * length, maxlen=length)
            else:
                self._poses.appendleft(pose)
        if fresh:
            mount, pitch = self.mount, self.pitch_deg
            capture, roll, camera_yaw = None, 0., 0.
            if self.visual is not None:
                mount = mount + self.visual_state["mount"][0]
                pitch = np.clip(pitch + self.visual_state["pitch"][0], -90., 90.)
                if self.visual.preset == "v25":
                    roll, camera_yaw = self.visual_state["roll"][0], self.visual_state["yaw"][0]
                lag = self.visual.latency()[0] if self.enhanced_tof else self.visual_state["latency"][0]
                capture = self._poses[int(lag)]
            raw_v25 = self.visual is not None and self.visual.preset == "v25"
            frame = depth.render(self.model, d, mount=mount, pitch_deg=pitch, pose=capture,
                                 camera=self.camera, roll_deg=roll, yaw_deg=camera_yaw,
                                 raw=self.enhanced_tof or raw_v25,
                                 reflectance=self._reflectance)
            if self.enhanced_tof:
                import torch
                from .lab_tof import reduce_depth
                if self.visual is None:
                    frame = reduce_depth(torch.from_numpy(frame[None]))[0].numpy()
                else:
                    raw, normals, signal = (torch.from_numpy(a[None]) for a in frame)
                    speed = torch.tensor([math.hypot(*d.qvel[:2])], dtype=torch.float32)
                    frame = self.visual.capture(raw, normals=normals, reflectance=signal, speed=speed)[0].numpy()
            elif self.visual is not None:
                previous = self._depth if self.steps else frame
                frame = vision.corrupt(np, self.visual_state, np.array([self.steps], np.int32),
                                       frame[None], None if raw_v25 else previous[None])[0]
            self._depth = frame
        proprio = gait.proprio(d.qvel[3:6], -r[2], d.qpos[self._q], d.qvel[self._qd], self.prev, self.state)
        if self.dr is not None:
            noisy, self._previous_sensor = domain.feedback(
                np, self.dr_state, np.array([self.steps], np.int32), proprio[None], self._previous_sensor)
            proprio = noisy[0]
        self._upright = -proprio[5]  # Use the same delivered IMU sample as the controller.
        if self.command_mode == "waypoint":
            cmd = self._waypoint_command(yaw)
            self._cruise = (waypoint.cruise(np, cmd, self.speed, self._upright,
                                            forward_cap=self.waypoint_forward_cap, previous=self.state.speed)
                            if self.adaptive_speed else self.speed)
        return dict(
            proprio=proprio,
            command=(self._stair_command() if self.stair_velocity else
                     cmd if self.command_mode == "waypoint" else
                     route.command(np, self.vx, d.qpos[1], yaw).astype(np.float32)
                     if self.stable else np.array([self.vx, 0, 0], dtype=np.float32)),
            depth=self._depth.copy(),
            fresh=fresh,
            height=(surface + 0.4 - d.qpos[2]).astype(np.float32),
            pose=np.array([*d.qpos[:3], yaw], dtype=np.float32),
            velocity=(r.T @ d.qvel[:3]).astype(np.float32),
        )

    def _physics(self, issued):
        """Average solver contact loads over all physical substeps, in world Z."""
        d, m = self.data, self.model
        loads = np.zeros(4)
        force = np.empty(6)
        pit = False
        self.tick_events = 0
        self.tick_peak = 0.
        toy_forces = np.zeros(len(self._toys))
        # Optional offline V6 evaluation only. Per-limb contacts bypass the
        # object cooldown, matching the training label across all substeps.
        limb_touch = getattr(self, "limb_toy_touch", None)
        if limb_touch is not None:
            limb_touch.fill(False)
        # Optional counterfactual simulation audit. FL, FR, RL, RR, then all other links.
        peaks = getattr(self, "tick_toy_peaks", None)
        if peaks is not None:
            peaks.fill(0.)
        if self.dr is None:
            d.ctrl[:] = issued
        else:
            delay = int(self.dr_state["delay"][0])
            ticks = self.steps * self.substeps + np.arange(self.substeps, dtype=np.int32)
            pushes = domain.wrench(np, self.dr_state, ticks)
        for substep in range(self.substeps):
            if self.dr is not None:
                d.ctrl[:] = self._last_ctrl if substep < delay else issued
                d.xfrc_applied[self._base] = pushes[substep]
            mujoco.mj_step(m, d)
            toy_forces.fill(0.)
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
                if limb in self._foot or terrain in self._toys:
                    mujoco.mj_contactForce(m, d, i, force)
                if terrain in self._toys:
                    index = self._toys[terrain]
                    magnitude = np.linalg.norm(force[:3])
                    toy_forces[index] = max(toy_forces[index], magnitude)
                    if peaks is not None:
                        group = self._foot.get(limb, 4)
                        peaks[group] = max(peaks[group], magnitude)
                    if limb_touch is not None and limb in self._foot and magnitude > challenges.TOY_THRESHOLD:
                        limb_touch[self._foot[limb]] = True
                elif limb in self._foot:
                    loads[self._foot[limb]] += sign * (force[:3] @ con.frame[2::3])
            if self._toys:
                self.toy_cooldown, events = challenges.contact_events(np, self.toy_cooldown, toy_forces, self.substeps)
                self.tick_events += int(events)
                self.tick_peak = max(self.tick_peak, float(toy_forces.max()))
        if self.dr is not None:
            self._last_ctrl = issued
            d.xfrc_applied[self._base] = 0.
        self.toy_count += self.tick_events
        self.toy_peak = max(self.toy_peak, self.tick_peak)
        mujoco.mj_forward(m, d)
        return loads / self.substeps > 2.0, pit

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping or after the episode ends")
        a = gait.clipped_action(action)
        d = self.data
        wp = self.command_mode == "waypoint"
        stage = _STAGES.index(self.stage)
        if wp or self.stair_velocity:
            before = d.qpos[:2].copy()
        if wp:
            index = self.wp_index
        if self.stair_velocity:
            cmd = self._stair_command()
            vx, recovery = float(cmd[0]), False
        else:
            vx, recovery = self._gait_request()
        self.state = gait.advance(self.state, vx, self.frequency, recovery=recovery,
                                  fast=self.waypoint_forward_cap is not None)
        issued = gait.targets(self.state, a, self.frequency, self.duty)
        contacts, pit = self._physics(issued)
        self.steps += 1
        self.vision_steps += 1
        x, y, z = d.qpos[:3]
        R = d.xmat[self._base].reshape(3, 3)
        if self.terrain in challenges.STAIRS:
            probes = d.qpos[:2] + np.array([[-.18, 0.], [.18, 0.]])
            z -= self.height_at(probes).mean()
        was_back = self.stage == "back"
        fall = bool(z < 0.205 or R[2, 2] < 0.62 or pit)
        exits = route.exits(np, x, y, R[0, 0], self.turn, _STAGES.index(self.stage))
        outside = bool(exits["outside"])
        if wp:
            new_stage, new_index, waited, home, hit, distance = waypoint.advance(
                np, self.path, index, stage, self.waited, self.wait_steps, d.qpos[:2], d.qvel, R[0, 0])
            self.stage, self.wp_index, self.waited = _STAGES[int(new_stage)], int(new_index), int(waited)
        elif self.stage == "out" and x >= self.turn:
            self.stage = "wait" if self.wait_steps else "back"
        elif self.stage == "wait":
            if self.challenge:
                self.waited = int(challenges.dwell(np, self.waited, True, self.wait_steps, d.qvel))
            else:
                self.waited += 1
            if self.waited >= self.wait_steps:
                self.stage = "back"
        if self.stair_velocity:
            self.stage_tick = self.stage_tick + 1 if stage == _STAGES.index(self.stage) else 0
        if not wp:
            home = self.stage == "back" and abs(x) <= 0.08 and abs(y) < 0.22 and R[0, 0] > 0.85
        success = bool(home and not (fall or outside))
        terminated = fall or outside or success
        truncated = self.steps >= self.max_steps and not terminated
        self._done = terminated or truncated

        stance, clearance, _ = gait.clock(self.state, self.duty)
        sync = float(np.mean(contacts == stance))
        soles = d.site_xpos[self._sites]
        ground = 0. if self._toys else self.height_at(soles[:, :2])
        # Measure clearance from the nominal deck when the foot is over a gap.
        error = (soles[:, 2] - _RADII) - np.maximum(ground, -0.02) - clearance
        if self.challenge:
            error = np.where(stance, error, np.minimum(error, 0.))
        if wp:
            motion, cross, heading, shaping = waypoint.tracking(
                np, self.path, index, stage, before, d.qpos[:2], R, d.qvel, self._cruise,
                challenge=bool(self.challenge), toy_corridor=self.toy_corridor, route_guard=self.route_guard)
        elif self.stair_velocity:
            cross, heading = y, R[0, 0]
            motion, shaping, tracking = stair_speed.tracking(
                np, cmd, R, d.qvel, travel_vx=(x-before[0])/gait.DT)
        else:
            cross, heading = y, R[0, 0]
            velocity = d.qvel[:3] if self.stable else R.T @ d.qvel[:3]
            motion = np.exp(-((velocity[0] - vx) / 0.2) ** 2 - (velocity[1] / 0.22) ** 2)
            if self.stable:
                shaping = route.shaping(np, vx, y, R[0, 0], d.qvel[:3])
        # At gamma=.99 a perfect nonterminal step is worth at most 2.65.
        # Credit its discounted continuation on success so loitering near
        # home cannot earn a higher return than completing the trip.
        finish = 2.65 * .99 / (1. - .99) + 10.
        reward = (1.4 * motion + 0.9 * sync - 7.0 * np.abs(error).mean()
                  - 2.5 * (1 - R[2, 2]) - 15 * (z - 0.37) ** 2
                  - 0.035 * np.sum(d.qvel[3:6] ** 2) - 0.1 * np.mean(a**2)
                  - 0.08 * np.mean((a - self.prev) ** 2) - 1.5 * cross**2 + 0.35 * heading
                  - 8.0 * (fall or outside) + finish * success)
        if self.stable:
            # Offset the additional maximum per-step progress when finishing.
            reward += shaping + .45*99*success
        route_metrics = {}
        if self.challenge and (wp or self.stair_velocity):
            route_metrics = challenges.route_events(np, stage, _STAGES.index(self.stage),
                                                    hit if wp else False, home, fall or outside,
                                                    truncated, vx, d.qvel, R)
            reward += route_metrics["gate_reward"]
        arrived = success
        first_hit = self.tick_events > 0 and self.tick_events == self.toy_count
        if self._toys:
            gate = route_metrics.get("gate_reward", 0.)
            segment_hit = None
            if self.toy_corridor:
                segment_hit, self.toy_segment_hit = challenges.toy_segment(
                    self.toy_segment_hit, self.tick_events, self.tick_peak, gate)
            adjustment, terms = challenges.toy_reward(
                np, soles, self.boxes, self.tick_events, self.tick_peak, first_hit, R[:2, 0],
                stage, self.toy_count, arrived, gate,
                toy_corridor=self.toy_corridor, segment_hit=segment_hit)
            reward += adjustment
            route_metrics.update(terms)
            success = arrived and self.toy_count == 0
        self.prev = a
        if self.stage == "back":
            progress = 1 + max(0, self.turn - x) / (self.turn - 0.08)
        else:
            progress = 1 if self.stage == "wait" else x / self.turn
        info = dict(success=success, fall=fall, outside=outside, progress=float(np.clip(progress / 2, 0, 1)),
                    gait_match=sync, stage=self.stage, contacts=contacts, stance=stance)
        info.update(exits)
        info.update(route_metrics)
        if self.stair_velocity:
            info.update(tracking)
        if wp:
            info.update(waypoint_hit=bool(hit and not (fall or outside)), waypoint_switch=self.wp_index != index,
                        waypoint_error_m=float(distance))
            info.update(waypoint.timeouts(truncated, stage, index, cross))
        info.update(arrived=arrived, gentle=arrived and self.toy_count <= 2 and self.toy_peak <= 60.,
                    toy_events=self.tick_events, toy_back_events=self.tick_events if was_back else 0,
                    toy_peak_n=self.tick_peak, toy_first_hit=bool(first_hit))
        return self._observe(), float(reward), terminated, truncated, info
