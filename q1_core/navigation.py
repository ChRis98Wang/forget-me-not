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


class DailyNavigator(Navigator):
    """Open-loop commands or sparse user waypoints tracked by the onboard FK estimate.

    Receives no terrain, contact or simulator state. Waypoint switches, including
    the pause before descending a platform, never depend on a privileged outcome.
    """

    def __init__(self, model, route, speed, duty, phase, mode, level, rng):
        super().__init__(model, route[0], speed, duty, phase, False)
        self.route = np.asarray(route, float).copy()
        self.index = self.tick = self.segment = 0
        self.mode = mode
        self.stage = "approach"
        self.stops = {}
        self.program = []
        if mode == "velocity":
            sign = rng.choice((-1., 1.))
            v = rng.uniform(.20, .26) + .045 * level
            side = sign * (.13 + .03 * level)
            turn = -sign * (.48 + .15 * level)
            self.program = [
                (25, (0., 0., 0.), "ready"),
                (85, (v, 0., 0.), "forward"),
                (85, (0., side, 0.), "lateral"),
                (80, (-.74 * v, 0., 0.), "reverse"),
                (75, (0., 0., turn), "turn"),
                (85, (.73 * v, -.65 * side, -.4 * turn), "diagonal"),
            ]
        if mode == "start_stop":
            self.stops[0] = 65
        if mode == "traverse":
            self.stops[len(route) - 2] = 95

    def _velocity(self):
        elapsed = self.tick
        for i, (length, cmd, name) in enumerate(self.program):
            if elapsed < length:
                self.stage, self.segment = name, i
                # A short command preview, not a world-space target.
                return np.asarray(cmd[:2]) * .8, np.asarray(cmd)
            elapsed -= length
        self.stage, self.segment = "stop", len(self.program)
        return np.zeros(2), np.zeros(3)

    def _waypoint(self):
        if self.mode == "start_stop" and self.tick < 25:
            self.stage = "ready"
            return np.zeros(2), np.zeros(3)
        local = (self.goal - self.xy) @ heading(self.yaw)
        dist = np.linalg.norm(local)
        last = self.index == len(self.route) - 1
        hold = self.stops.get(self.index, 0)
        if dist <= (.10 if last or hold else .17):
            if last:
                self.stage = "stop"
                return local, np.zeros(3)
            self.dwell += 1
            if self.dwell <= hold:
                self.stage = "pause" if self.mode == "start_stop" else "top_pause"
                return local, np.zeros(3)
            self.index += 1
            self.dwell = 0
            self.goal[:] = self.route[self.index]
            local = (self.goal - self.xy) @ heading(self.yaw)
            dist = np.linalg.norm(local)
        else:
            self.dwell = 0
        self.stage = "move"
        if self.mode == "start_stop":
            self.stage = "restart" if self.index else "start"
        elif self.mode in ("climb", "traverse"):
            self.stage = "descend" if self.mode == "traverse" and self.index == len(self.route)-1 else "ascend"
        cmd = np.zeros(3)
        cmd[:2] = min(self.speed, 1.45 * dist) * local / max(1.e-5, dist)
        cmd[1] = np.clip(cmd[1], -.20, .20)
        desired = np.arctan2(local[1], local[0])
        cmd[2] = np.clip(1.45 * desired, -.75, .75) if dist > .20 else 0.
        return local, cmd

    def observe(self, imu, q):
        self._track(imu, q)
        if not self.speed:
            self.stage = "stand"
            goal, cmd = np.zeros(2), np.zeros(3)
        elif self.mode == "velocity":
            goal, cmd = self._velocity()
        else:
            goal, cmd = self._waypoint()
        if np.linalg.norm(cmd) > 1.e-5:
            gait = [np.sin(2*np.pi*self.phase), np.cos(2*np.pi*self.phase), self.duty]
            self.phase = (self.phase + DT * gait_frequency(cmd)) % 1.
        else:
            gait = [0., 1., 1.]
        self.tick += 1
        return tuple(np.asarray(a, np.float32) for a in (goal, cmd, gait))
