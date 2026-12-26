"""Generate body-relative commands from starting waypoints, encoders and IMU only."""
import mujoco as mj
import numpy as np

from .contract import DT, SOLE_CENTER, gait_frequency
from .prepare import FOOT_BODIES


def heading(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


class Navigator:
    """Isolated FK scratch state. Never pass live simulation data to this class."""

    def __init__(self, model, goal, speed, duty, phase, round_trip):
        self.model = model
        self.fk = mj.MjData(model)
        self.fk.qpos[:3] = 0.
        self.ankles = [model.body(name).id for name in FOOT_BODIES]
        self.xy = np.zeros(2)
        self.yaw = 0.
        self.last_feet = None
        self.goal = np.array(goal)
        self.speed = speed
        self.duty = duty
        self.phase = phase
        self.round_trip = round_trip
        self.returning = False
        self.dwell = 0

    def _track(self, imu, q):
        # Resolve roll and pitch using projected gravity. Integrate the heading rate.
        up = -imu[3:].astype(float)
        up /= max(np.linalg.norm(up), 1e-6)
        side = np.array([0., up[2], -up[1]])
        side /= max(np.linalg.norm(side), 1e-6)
        level = np.stack([np.cross(side, up), side, up])
        self.fk.qpos[7:] = q
        mj.mj_kinematics(self.model, self.fk)
        feet = (self.fk.xpos[self.ankles]
                + self.fk.xmat[self.ankles].reshape(2, 3, 3) @ SOLE_CENTER) @ level.T
        if self.last_feet is not None:
            yaw_rate = (up[1:] @ imu[1:3]) / max(.36, 1. - up[0] ** 2)
            self.yaw += np.clip(yaw_rate, -4., 4.) * DT
        feet[:, :2] = feet[:, :2] @ heading(self.yaw).T
        if self.last_feet is not None:
            # Lower foot is likelier to be stationary. No contact bit or force.
            z = (feet[:, 2] + self.last_feet[:, 2]) * .5
            weights = np.exp(-(z - z.min()) / .009)
            delta = np.average(self.last_feet[:, :2] - feet[:, :2], weights=weights, axis=0)
            self.xy += np.clip(delta, -.026, .026)
        self.last_feet = feet

    def observe(self, imu, q):
        self._track(imu, q)
        dist = np.linalg.norm(self.goal - self.xy)
        self.dwell = self.dwell + 1 if dist <= .10 else 0
        if self.round_trip and not self.returning and self.dwell >= 10:
            self.returning = True
            self.goal[:] = 0.
            self.dwell = 0
        goal = (self.goal - self.xy) @ heading(self.yaw)
        dist = np.linalg.norm(goal)
        cmd = np.zeros(3)
        if self.speed and dist > .10:
            cmd[:2] = min(self.speed, 1.45 * dist) * goal / dist
            cmd[1] = np.clip(cmd[1], -.18, .18)
            # Keep the original forward orientation, including reverse traversal.
            cmd[2] = np.clip(-1.6 * self.yaw, -.65, .65)
            gait = [np.sin(2*np.pi*self.phase), np.cos(2*np.pi*self.phase), self.duty]
            self.phase = (self.phase + DT * gait_frequency(cmd)) % 1.
        else:
            gait = [0., 1., 1.]
        return tuple(np.asarray(a, np.float32) for a in (goal, cmd, gait))
