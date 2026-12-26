"""QYRO Q1 V3 free-base MuJoCo training environment, one episode at a time."""
import mujoco as mj
import numpy as np

from .contract import Camera, DT, JOINTS, NOMINAL, action_target, validate_actor
from .course import Terrain
from .gait import FootSensors, GaitScore
from .navigation import DailyNavigator, Navigator, heading
from .objectives import TaskMonitor, make_route
from .registry import task_spec
from .scenes import sample_scene
from .prepare import FOOT_SPHERE_RADIUS, load_model
from .randomization import Dynamics, SensorQueue


class Q1Env:
    def __init__(self, model_path, task, seed=0, level=0, dr=True, max_steps=1200, camera=None, *, task_id=None):
        if task not in ("fmn", "long") or max_steps < 1:
            raise ValueError("expected task fmn/long and a positive episode horizon")
        self.spec = task_spec(task, task_id)
        self.task_id = self.spec.id
        self.task, self.level, self.dr = task, level, dr
        self.camera = camera or Camera()
        self.rays = self.camera.rays()
        self.max_steps = max_steps
        self.seeds = np.random.SeedSequence(seed)
        self.source = load_model(model_path)
        self.done = True

    @property
    def pose(self):
        d = self.data
        return np.array([*d.qpos[:3], np.arctan2(d.xmat[1, 3], d.xmat[1, 0])])

    def reset(self, *, seed=None, level=None, stand=None):
        if seed is not None:
            self.seeds = np.random.SeedSequence(seed)
        if level is not None:
            self.level = level
        # Pair scenes and pushes across camera calibrations and policy comparisons.
        # The number of pixels, noise draws or steps in one episode must not affect the next.
        streams = self.seeds.spawn(1)[0].spawn(6)
        terrain_rng, physics_rng, rng, self.push_rng, proprio_rng, depth_rng = (
            np.random.default_rng(stream) for stream in streams
        )
        spec = self.spec
        if self.level not in spec.levels:
            raise ValueError(f"{self.task_id} requires a level in {spec.levels}")
        sample_stand = (spec.classic or spec.id == "flat") and self.level == 0
        self.stand = bool(sample_stand and rng.random() < .1) if stand is None else bool(stand)
        self.terrain = (Terrain.sample(terrain_rng, self.level) if spec.classic
                        else sample_scene(spec.scene, terrain_rng, self.level))
        route = make_route(self.terrain, spec, self.stand)
        self.final_goal = route[-1].copy()
        self.model = m = mj.MjModel.from_xml_string(self.terrain.xml(self.source))
        names = tuple(m.joint(i).name for i in range(1, m.njnt))
        if (names != JOINTS or (m.nq, m.nv, m.nu) != (29, 28, 0)
                or m.body("pelvis").id != 1 or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
                or not np.array_equal(m.jnt_qposadr[1:], np.arange(7, 29))
                or not np.array_equal(m.jnt_dofadr[1:], np.arange(6, 28))):
            raise ValueError("Q1 V3 joint map mismatch")
        self.dynamics = Dynamics.apply(m, physics_rng, self.dr)
        self.substeps = round(DT / m.opt.timestep)
        self.data = d = mj.MjData(m)
        self.feet = FootSensors(m, spec.climbing)
        d.qpos[7:] = NOMINAL
        mj.mj_forward(m, d)
        # Place the lowest flat sole at a light preload. Do not pin the pelvis.
        spawn_z = float(self.terrain.height(0., 0.))
        d.qpos[2] += spawn_z - d.geom_xpos[self.feet.geoms, 2].min() + FOOT_SPHERE_RADIUS - .0002
        mj.mj_forward(m, d)
        self.feet.record(d, d.qvel)
        self.start_z = float(d.qpos[2] - spawn_z)
        self.tick = self.hold = self.away_hold = 0
        self.outbound_reached = self.done = False
        self.push_at = int(self.push_rng.integers(90, 201))
        self.push = np.zeros(3)
        self.release_at = -1
        self.action = np.zeros(22, np.float32)
        self.sensors = SensorQueue(self.camera, self.rays, proprio_rng, depth_rng,
                                   self.dynamics.delays, self.dr)
        speed = 0. if self.stand else rng.uniform(.24, .51)
        duty = rng.uniform(.56, .64)
        phase = rng.choice([0., .5])
        if spec.classic:
            self.nav = Navigator(m, route[0], speed, duty, phase, self.task == "fmn" and not self.stand)
        else:
            if spec.climbing or spec.scene.startswith("stairs"):
                speed *= .68
            self.nav = DailyNavigator(m, route, speed, duty, phase, spec.mode, self.level, rng)
        self.monitor = TaskMonitor(spec, route, m, self.start_z, self.stand)
        self.obs = self._observe()
        info = self._info(self.pose)
        self.gait = GaitScore(info)
        return self.obs, info

    def _observe(self):
        obs = self.sensors.proprioception(self.data)
        goal, command, gait = self.nav.observe(obs["imu"], obs["q"])
        obs.update(goal=goal, command=command, gait=gait, action=self.action.copy())
        obs.update(self.sensors.expose(self.tick, self.model, self.data, self.nav.returning))
        validate_actor(obs, self.camera)
        return obs

    @property
    def stage(self):
        if self.stand:
            return "stand"
        if self.spec.classic:
            return "return" if self.nav.returning else "outbound"
        return self.nav.stage

    def _info(self, old):
        pose = self.pose
        info = self.feet.read(self.data, self.terrain, pose)
        delta = (pose[:2] - old[:2]) @ heading(old[3])
        angle = pose[3] - old[3]
        level = np.eye(3)
        level[:2, :2] = heading(pose[3]).T
        info["foot_rotation"] = level @ self.data.xmat[self.feet.ids].reshape(2, 3, 3)
        velocity = self.data.qvel[:3] @ self.data.xmat[1].reshape(3, 3)
        z = pose[2] - self.terrain.height(*pose[:2])
        critic = np.array([*velocity, z, *info["contact"], *info["toe_clearance"], *info["slip"],
                           self.dynamics.mass, self.dynamics.friction], np.float32)
        info.update(critic=critic, delta=np.array([*delta, np.arctan2(np.sin(angle), np.cos(angle))],
                                               np.float32),
                    touchdown=np.zeros(2, bool), success=False, fell=False, settled=False,
                    returning=self.nav.returning, stand=self.stand, metrics={},
                    outbound_reached=self.outbound_reached)
        info.update(task_id=self.task_id, level=self.level, mode=self.spec.mode, stage=self.stage,
                    goal_error_m=float(np.linalg.norm(pose[:2] - self.final_goal)),
                    collision=False, on_platform=False, task_reward=0., task_metrics={},
                    termination="running", **self.monitor.fields())
        return info

    def _finish_round_trip(self, info):
        pose = self.pose
        away = np.linalg.norm(pose[:2] - self.terrain.goal)
        home = np.linalg.norm(pose[:2])
        base_height = pose[2] - max(0., float(self.terrain.height(*pose[:2])))
        fell = (self.data.xmat[1, 8] < .62 or base_height < .63 * self.start_z
                or info["body_hit"] or abs(pose[1]) > .65
                or (self.level > 0 and np.any(info["contact"] & (info["foot_world"][:, 2] < -.25))))
        stable = (info["double_support"] and self.data.xmat[1, 8] > .94
                  and np.linalg.norm(self.data.qvel[:3]) < .12 and info["slip"].max() < .10)
        self.away_hold = self.away_hold + 1 if away <= .12 and stable else 0
        self.outbound_reached |= self.away_hold >= 10
        if self.stand:
            at_goal = home <= .10
        else:
            at_goal = self.outbound_reached and self.nav.returning and home <= .12
        self.hold = self.hold + 1 if at_goal and stable else 0
        settled = self.hold >= (150 if self.stand else 50)
        info.update(success=bool(settled and not fell), settled=bool(settled), fell=bool(fell),
                    outbound_reached=bool(self.outbound_reached),
                    goal_error_m=float(home if self.stand or self.nav.returning else away))
        return bool(fell or settled)

    def _push(self):
        if self.dr and self.tick == self.push_at:
            angle = self.push_rng.uniform(-np.pi, np.pi)
            self.push = self.push_rng.uniform(8., 24.) * np.array([np.cos(angle), np.sin(angle), 0.])
            self.push_at += int(self.push_rng.integers(90, 201))
            self.release_at = self.tick + 4
        if self.tick == self.release_at:
            self.push[:] = 0.
        self.data.xfrc_applied[1, :3] = self.push

    def step(self, action):
        if self.done:
            raise RuntimeError("reset before stepping or after a terminal transition")
        m, d, dyn = self.model, self.data, self.dynamics
        target = np.clip(action_target(action, self.spec.mode), *m.jnt_range[1:].T)
        self.action = np.clip(np.asarray(action, np.float32), -1., 1.)
        old = self.pose
        self._push()
        self.feet.clear()
        for _ in range(self.substeps):
            tau = dyn.kp * (target - d.qpos[7:]) - dyn.kd * d.qvel[6:]
            d.qfrc_applied[6:] = np.clip(tau, -dyn.limits, dyn.limits)
            velocity = d.qvel.copy()
            mj.mj_step(m, d)
            self.feet.record(d, velocity)
        self.tick += 1
        mj.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or abs(d.time - self.tick * DT) > 1e-5:
            raise FloatingPointError("non-finite or reset MuJoCo state")
        stage = self.stage
        previous, self.obs = self.obs, self._observe()
        info = self._info(old)
        score = self.gait.score(info, previous, self.action, d, dyn.mass, old[3],
                                d.qfrc_applied[6:] / dyn.limits)
        if self.spec.mode == "round_trip":
            terminated = self._finish_round_trip(info)
            info["collision"] = bool(self.monitor.record_contacts(info))
            self.monitor.progress = float(np.clip(
                1. - info["goal_error_m"] / max(.01, np.linalg.norm(self.terrain.goal)), 0., 1.))
            if info["fell"]:
                info["termination"] = "fall"
            elif info["success"]:
                info["termination"] = "success"
        else:
            terminated = self.monitor.step(self, info, previous, stage)
        info.update(self.monitor.fields())
        truncated = not terminated and self.tick >= self.max_steps
        if truncated:
            info["termination"] = "timeout"
        self.done = terminated or truncated
        reward = score + info["task_reward"] - 1.5 * info["fell"] + 2. * info["success"]
        return self.obs, float(reward), terminated, truncated, info
