"""Episode-level physics/latency and sample-level noise for Q1 V3."""
from collections import deque
from copy import copy
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .contract import DT, FRAME_STRIDE

# Simulation tuning, not measured motor gains.
KP = np.array([70, 70, 50, 85, 90, 45] * 2 + [65, 55] + [28, 25, 20, 18] * 2, float)
KD = np.array([3, 3, 2, 3.5, 4, 2.0] * 2 + [3, 2.5] + [1.4, 1.3, 1., .9] * 2)
ARMATURE = np.array([.012, .012, .01, .012, .008, .008] * 2 + [.012, .012] + [.006] * 8)


@dataclass
class Dynamics:
    mass: float
    friction: float
    com_shift: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    limits: np.ndarray
    delays: dict

    @classmethod
    def apply(cls, model, rng, enabled):
        """Called on a freshly compiled model, before MjData creation."""
        source_mass = float(mj.mj_getTotalmass(model))
        if abs(source_mass - 16.917288) > 1e-5:
            raise ValueError(f"unexpected V3 mass {source_mass}")
        torque = model.jnt_actfrcrange[1:, 1].copy()
        friction = .6
        shift = np.zeros(3)
        kp, kd = KP.copy(), KD.copy()
        delays = dict(imu=0, q=0, dq=0, depth=0)
        if enabled:
            target = rng.uniform(13.92, 19.92)
            mj.mj_setTotalmass(model, target)  # rescales moving body masses and inertias
            friction = rng.uniform(.30, 1.50)
            shift = rng.uniform(-1, 1, 3) * [.008, .008, .005]
            model.body_ipos[model.body("pelvis").id] += shift
            kp *= rng.uniform(.80, 1.20, 22)
            kd *= rng.uniform(.80, 1.20, 22)
            torque *= rng.uniform(.75, 1., 22)
            delays = {name: int(rng.integers(0, 3)) for name in delays}
        model.geom_friction[:, 0] = friction
        model.dof_armature[6:] = ARMATURE
        mj.mj_setConst(model, mj.MjData(model))
        mass = float(mj.mj_getTotalmass(model))
        if not 13.92 <= mass <= 19.92 or (enabled and not np.isclose(mass, target)):
            raise ValueError("mass randomization failed")
        return cls(mass, float(friction), shift, kp, kd, torque, delays)


class SensorQueue:
    def __init__(self, camera, rays, proprio_rng, depth_rng, delays, randomize):
        self.camera = camera
        self.norm = np.linalg.norm(rays, axis=-1).reshape(-1)
        self.unit = rays.reshape(-1, 3) / self.norm[:, None]
        self.ids = np.empty(self.norm.size, dtype=np.int32)
        self.distance = np.empty_like(self.norm)
        self.rng, self.depth_rng, self.dr = proprio_rng, depth_rng, randomize
        self.delays = delays
        self.history = {k: deque(maxlen=delay+1) for k, delay in delays.items() if k != "depth"}
        self.zero = np.zeros((camera.height, camera.width), dtype=np.float32)
        self.last = self.zero
        self.stamp = 0
        self.pending = None
        self.ray_model = None

    def proprioception(self, data):
        imu = np.concatenate((data.qvel[3:6], -data.xmat[1, 6:9]))
        values = dict(imu=imu, q=data.qpos[7:].copy(), dq=data.qvel[6:].copy())
        if self.dr:
            imu += self.rng.normal(scale=[.012] * 3 + [.006] * 3)
            imu[3:] /= np.linalg.norm(imu[3:])
            values["q"] += self.rng.normal(0, .002, 22)
            values["dq"] += self.rng.normal(0, .045, 22)
        for name, value in values.items():
            self.history[name].append(value.astype(np.float32))
        return {key: queue[0].copy() for key, queue in self.history.items()}

    def _depth(self, model, data):
        # First hit over the actual collision scene, including the robot. Mask
        # self-occluded rays rather than looking through a wrist at the floor.
        rot = data.xmat[1].reshape(3, 3)
        source = data.qpos[:3] + rot @ self.camera.offset
        rays = (self.unit @ rot.T).ravel()
        if self.ray_model is None:
            # In 3.8 and 3.11 the moving-body BVH broad phase can cull rotated
            # wrists. Bypass it for rays only. Never modify the physics model.
            self.ray_model = copy(model)
            self.ray_model.body_bvhadr[1:] = -1
        mj.mj_multiRay(self.ray_model, data, source, rays, None, True, -1, self.ids,
                       self.distance, None, len(rays) // 3, self.camera.far * self.norm.max())
        depth = self.distance / self.norm
        valid = ((self.ids >= 0) & (model.geom_bodyid[self.ids] == 0)
                 & (depth >= self.camera.near) & (depth <= self.camera.far))
        return np.where(valid, depth, 0.).reshape(self.zero.shape).astype(np.float32)

    def expose(self, tick, model, data, blind=False):
        if blind:
            self.pending = None
            self.last = self.zero
        else:
            if tick % FRAME_STRIDE == 0:
                depth = self._depth(model, data)
                if self.dr:
                    valid = (depth > 0) & (self.depth_rng.random(depth.shape) >= .015)
                    depth[valid] += self.depth_rng.normal(0, .004, depth.shape)[valid]
                    depth[~valid] = 0.
                    depth[(depth < self.camera.near) | (depth > self.camera.far)] = 0.
                self.pending = (tick, depth)
            if self.pending is not None and tick >= self.pending[0] + self.delays["depth"]:
                self.stamp, self.last = self.pending
                self.pending = None
        return dict(depth=self.last.copy(), valid=np.array([self.last.any()], np.float32),
                    age=np.array([(tick - self.stamp) * DT], np.float32))
