"""Torch reward, gait and observation math for the T1 Isaac Lab backend.

The input pose / joint arrays are in the T1 MJCF convention, independent
of Isaac Lab's world origins. The camera is scheduled by the environment.
"""
from functools import lru_cache
import math

import torch

from .toy_map import toy_heights
from . import precision_walk as walk
from . import challenges, gait, route, stair_speed, waypoint
from .env import T1Env, _BASE_TURN, _CAMERA_STEPS, _GRID, _PIT, _RADII


class _TorchOps:
    """Small array adapter for the task functions shared with NumPy and JAX."""

    def __init__(self, device=None):
        self.device = device
        self._vectors = {}

    def __getattr__(self, name):
        return getattr(torch, name)

    def asarray(self, value, dtype=None):
        if isinstance(value, torch.Tensor):
            return value if dtype is None else value.to(dtype)
        # The sole radii in challenges.toy_cost are static, not per-step uploads.
        if isinstance(value, list):
            key = tuple(value), dtype
            if key not in self._vectors:
                self._vectors[key] = torch.as_tensor(value, device=self.device, dtype=dtype)
            return self._vectors[key]
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    @staticmethod
    def take_along_axis(a, index, axis):
        return torch.take_along_dim(a, index.long(), dim=axis)

    @staticmethod
    def min(a, axis):
        return a.amin(dim=axis)

    @staticmethod
    def maximum(a, b):
        if not isinstance(a, torch.Tensor):
            return b.clamp_min(a) if isinstance(b, torch.Tensor) else max(a, b)
        return torch.maximum(a, b) if isinstance(b, torch.Tensor) else a.clamp_min(b)

    @staticmethod
    def minimum(a, b):
        if not isinstance(a, torch.Tensor):
            return b.clamp_max(a)
        return torch.minimum(a, b) if isinstance(b, torch.Tensor) else a.clamp_max(b)


# Stateless helpers such as challenges.contact_events only receive tensors.
xp = _TorchOps()


def terrain_boxes(layout, stones, challenge=None):
    """Center and half-size of each terrain box, hiding inactive boxes below the floor."""
    top = layout[..., 4]
    if challenge:
        z = torch.where(top > 0, top*.5, -2.)
        half = torch.where(top > 0, top*.5, .01)
    else:
        z = torch.where(stones[:, None], (top + _PIT)*.5, -2.)
        half = (top - _PIT)*.5
    return (torch.cat((layout[..., :2], z[..., None]), -1),
            torch.cat((layout[..., 2:4], half[..., None]), -1))


def ground(xy, layout, stones, challenge=None):
    """Vertical surface height beneath [world, point, XY] queries."""
    if not layout.shape[1]:
        return torch.zeros_like(xy[..., 0])
    inside = ((xy[:, :, None] - layout[:, None, :, :2]).abs() <= layout[:, None, :, 2:4]).all(-1)
    if challenge:
        return torch.where(inside, layout[:, None, :, 4], 0.).amax(-1).clamp_min(0.)
    height = torch.where(inside, layout[:, None, :, 4], _PIT).amax(-1)
    return torch.where(stones[:, None], height, 0.)


@lru_cache(maxsize=8)
def _gait_constants(device):
    return tuple(torch.as_tensor(x, dtype=torch.float32, device=device)
                 for x in (gait._OFFSETS, gait._X, gait._HEIGHT, gait._THIGH, gait._SHANK,
                           gait._BIAS, gait.HOME, gait.SCALE, gait.LIMITS))


def targets(phase, speed, vx, action, frequency, duty, recovery=False, *, fast=False):
    """Advance the 50 Hz diagonal gait clock, solve leg IK, apply residuals."""
    offsets, mid, height, thigh, shank, bias, home, scale_q, limits = _gait_constants(action.device)
    speed = gait.ramp(xp, speed, vx, fast)
    speed = torch.where(speed.abs() < 1.e-7, 0., speed)
    if fast:
        frequency = gait.cadence(xp, speed, frequency)
    moving = (speed != 0.) | recovery
    phase = torch.where(moving, (phase + frequency * gait.DT) % 1., phase)
    u = (phase[:, None] + offsets - .5 * (duty - .5)) % 1.
    t = (u / (1. - duty)).clamp(0., 1.)
    stance = u >= 1. - duty
    progress = torch.where(stance, (1. - u) / duty, t * t * (3. - 2. * t))
    scale = (speed.abs() / .2).clamp_max(1.)[:, None]
    if isinstance(recovery, torch.Tensor):
        lift_scale = torch.maximum(scale, gait.RECOVERY_LIFT * recovery[..., None])
    else:
        lift_scale = scale.clamp_min(gait.RECOVERY_LIFT) if recovery else scale
    lift = torch.where(stance, 0., .079 * lift_scale * torch.sin(math.pi * t)**2)
    stride = (torch.where(speed > 0., 2., 1.) * speed * duty / frequency).clamp(-.18, .18)
    dx = mid - .055 * scale + (progress - .5) * stride[:, None]
    dz = height - lift
    cosine = (dx**2 + dz**2 - thigh**2 - shank**2) / (2 * thigh * shank)
    knee = -torch.acos(cosine.clamp(-.999, .999))
    pitch = torch.atan2(-dx, dz) - torch.atan2(shank*torch.sin(knee), thigh + shank*torch.cos(knee))
    reference = torch.stack((torch.zeros_like(pitch), pitch, knee - bias), -1).reshape(-1, 12)
    ctrl = torch.where(moving[:, None], reference, home) + scale_q * action
    return ctrl.clamp(limits[:, 0], limits[:, 1]), phase, speed, stance | ~moving[:, None], lift


class Task:
    def __init__(self, m, cfg, device):
        cfg = dict(cfg)
        self.precision_walk = cfg.pop("precision_walk", False)
        self.walk_reward_v2 = cfg.pop("walk_reward_v2", True)
        self.walk_reward_v3 = cfg.pop("walk_reward_v3", False)
        self.walk_reward_v4 = cfg.pop("walk_reward_v4", False)
        self.walk_reward_v7 = cfg.pop("walk_reward_v7", False)
        spec = T1Env(**cfg)
        self.xp = _TorchOps(device)
        self.frequency, self.duty, self.speed = spec.frequency, spec.duty, spec.speed
        self.approach = cfg.get("approach_m", .30)
        self.challenge, self.turn = spec.challenge, spec.turn
        self.wait = spec.wait_steps
        self.limits = tuple(self.wait + math.ceil((4*turn/self.speed + 2)/gait.DT)
                            for turn in (_BASE_TURN, _BASE_TURN + self.approach))
        if self.challenge:
            self.limits = (spec.max_steps, spec.max_steps)
        self.stable = spec.stable
        self.stair_velocity, self.fixed_speed = spec.stair_velocity, spec.fixed_speed
        self.waypoint = spec.command_mode == "waypoint"
        self.adaptive_speed = spec.adaptive_speed
        self.waypoint_forward_cap = spec.waypoint_forward_cap
        self.toy_corridor = spec.toy_corridor
        self.route_guard = spec.route_guard
        self.forward_cap, self.reverse_cap = spec.forward_cap, spec.reverse_cap
        self.mount, self.pitch = spec.mount, spec.pitch_deg
        joints = m.actuator_trnid[:, 0]
        self.q = torch.as_tensor(m.jnt_qposadr[joints], dtype=torch.long, device=device)
        self.qd = torch.as_tensor(m.jnt_dofadr[joints], dtype=torch.long, device=device)
        self.base = m.body("BASELINK").id
        self.sites = torch.tensor([m.site("sole_" + leg).id for leg in gait.LEGS], device=device)
        self.probes = torch.tensor([[-.18, 0.], [.18, 0.]], dtype=torch.float32, device=device)
        self.grid, self.home, self.radii = (
            torch.as_tensor(x, dtype=torch.float32, device=device) for x in (_GRID, gait.HOME, _RADII)
        )

    def command(self, stage):
        return (1 - stage).float() * self.speed

    def direct_command(self, task, upright):
        return stair_speed.command(self.xp, task["program"], task["stage"], task["stage_tick"],
                                   adaptive=self.adaptive_speed, upright=upright,
                                   forward_cap=self.forward_cap, reverse_cap=self.reverse_cap)

    def cruise(self, state, obs):
        if self.adaptive_speed:
            return waypoint.cruise(self.xp, obs["command"], self.speed, -obs["proprio"][:, 5],
                                   forward_cap=self.waypoint_forward_cap, previous=state["speed"])
        return torch.full_like(state["speed"], self.speed)

    def targets(self, state, action):
        if self.precision_walk:
            const = _gait_constants(action.device)
            cmd = state["walk_cmd"]
            speed = gait.walk_speed(xp, cmd)
            phase = (state["phase"] + gait.cadence(xp, speed, self.frequency)*gait.DT*(speed > 0.)) % 1.
            plan = gait.walk_ik(self.xp, phase, speed, cmd, self.frequency, self.duty, const,
                                with_planar=self.walk_reward_v4)
            angles, stance, lift = plan[:3]
            if self.walk_reward_v4:
                state["ik_xy"] = plan[3]
            scale, limits = const[-2:]
            ctrl = (angles + scale*action).clamp(limits[:, 0], limits[:, 1])
            return ctrl, phase, speed, stance, lift
        recovery = False
        if self.stair_velocity:
            vx = state["velocity_cmd"][:, 0]
        elif self.waypoint:
            vx = waypoint.gait_speed(self.xp, state["wp_command"], state["wp_cruise"])
            recovery = waypoint.recovery(self.xp, state["wp_command"])
        else:
            vx = self.command(state["stage"])
        return targets(state["phase"], state["speed"], vx, action, self.frequency, self.duty, recovery,
                       fast=self.waypoint_forward_cap is not None)

    def observe(self, data, task, *, field=None, reset=False):
        r = data.xmat[:, self.base].reshape(-1, 3, 3)
        xyz, v = data.qpos[:, :3], data.qvel
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        layout, stones = task["layout"], task["stones"]
        if self.precision_walk and xyz.is_cuda:
            from .precision_heights import heights
            surface = heights(xyz, yaw, field.maps)
        elif self.challenge == "toys":
            if self.precision_walk:
                layout = field.nearby(xyz[:, :2])
            surface = toy_heights(self.xp, xyz, yaw, layout)
        else:
            c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
            gx, gy = self.grid.T
            xy = torch.stack((c*gx - s*gy, s*gx + c*gy), -1) + xyz[:, None, :2]
            surface = ground(xy, layout, stones, self.challenge)
        height = surface + .4 - xyz[:, 2:3]
        phi = (2 * math.pi * task["phase"])[:, None]
        p = torch.cat((v[:, 3:6], -r[:, 2], data.qpos[:, self.q] - self.home,
                       v[:, self.qd], task["prev"], torch.sin(phi), torch.cos(phi)), -1)
        fresh = task["steps"] % _CAMERA_STEPS == 0
        if self.precision_walk:
            cmd = walk.command(self, task, xyz, yaw, reset)
        elif self.waypoint:
            limit = torch.where(stones, self.limits[1], self.limits[0])
            cmd = waypoint.command(self.xp, task["path"], task["wp_index"], task["stage"],
                                   xyz[:, :2], yaw, (limit-task["steps"])*gait.DT)
        elif self.stair_velocity:
            cmd = self.direct_command(task, r[:, 2, 2])
        else:
            vx = self.command(task["stage"])
            if self.stable:
                cmd = route.command(self.xp, vx, xyz[:, 1], yaw)
            else:
                zeros = torch.zeros_like(vx)
                cmd = torch.stack((vx, zeros, zeros), -1)
        return dict(proprio=p, command=cmd, fresh=fresh, height=height,
                    velocity=torch.einsum("bji,bj->bi", r, v[:, :3]),
                    pose=torch.cat((xyz, yaw[:, None]), -1))

    def finish(self, data, task, action, phase, speed, stance, lift, contacts, pit, before=None):
        x, y, z = data.qpos[:, :3].T
        r = data.xmat[:, self.base].reshape(-1, 3, 3)
        stones, stage = task["stones"], task["stage"]
        turn = self.turn if self.challenge else _BASE_TURN + torch.where(stones, self.approach, 0.)
        if self.challenge in challenges.STAIRS:
            probes = data.qpos[:, None, :2] + self.probes
            z = z - ground(probes, task["layout"], stones, self.challenge).mean(-1)
        fall = (z < .205) | (r[:, 2, 2] < .62) | (stones & pit)
        exits = route.exits(self.xp, x, y, r[:, 0, 0], turn, stage)
        outside = exits["outside"]
        extra = {}
        if self.waypoint:
            path, index = task["path"], task["wp_index"]
            motion, cross, heading, shaping = waypoint.tracking(
                self.xp, path, index, stage, before, data.qpos[:, :2], r, data.qvel, task["wp_cruise"],
                challenge=bool(self.challenge), toy_corridor=self.toy_corridor, route_guard=self.route_guard)
            stage, next_index, waited, home, hit, distance = waypoint.advance(
                self.xp, path, index, stage, task["waited"], self.wait, data.qpos[:, :2], data.qvel, r[:, 0, 0])
            # torch.where with two integer literals promotes the index to int64.
            # Keep the state buffer type fixed across partial resets and rollouts.
            next_index = next_index.to(index.dtype)
            task = dict(task, wp_index=next_index)
            extra.update(waypoint_hit=hit & ~(fall | outside), waypoint_switch=next_index != index,
                         waypoint_error_m=distance)
        else:
            waited = task["waited"] + (stage == 1)
            if self.challenge:
                waited = challenges.dwell(self.xp, task["waited"], stage == 1, self.wait, data.qvel)
            stage = torch.where((stage == 0) & (x >= turn), 1 if self.wait else 2,
                                torch.where((stage == 1) & (waited >= self.wait), 2, stage))
            home = (stage == 2) & (torch.abs(x) <= .08) & (torch.abs(y) < .22) & (r[:, 0, 0] > .85)
            cross, heading = y, r[:, 0, 0]
            if self.stair_velocity:
                motion, shaping, tracking = stair_speed.tracking(
                    self.xp, task["velocity_cmd"], r, data.qvel, travel_vx=(x-before[:, 0])/gait.DT)
                extra.update(tracking)
                task = dict(task, stage_tick=torch.where(stage == task["stage"], task["stage_tick"]+1, 0))
            else:
                vx = self.command(task["stage"])
                v = data.qvel[:, :3] if self.stable else torch.einsum("bji,bj->bi", r, data.qvel[:, :3])
                motion = torch.exp(-((v[:, 0] - vx)/.2)**2 - (v[:, 1]/.22)**2)
                if self.stable:
                    shaping = route.shaping(self.xp, vx, y, r[:, 0, 0], data.qvel[:, :3])
        success = home & ~(fall | outside)
        term = fall | outside | success
        steps = task["steps"] + 1
        timeout = (steps >= torch.where(stones, self.limits[1], self.limits[0])) & ~term
        if self.waypoint:
            extra.update(waypoint.timeouts(timeout, task["stage"], index, cross))
        sync = (contacts == stance).float().mean(-1)
        soles = data.site_xpos[:, self.sites]
        floor = (torch.zeros_like(soles[..., 2]) if self.challenge == "toys" else
                 ground(soles[..., :2], task["layout"], stones, self.challenge))
        error = soles[..., 2] - self.radii - floor.clamp_min(-.02) - lift
        if self.challenge:
            error = torch.where(stance, error, error.clamp_max(0.))
        reward = (1.4*motion + .9*sync - 7.*torch.abs(error).mean(-1)
                  - 2.5*(1-r[:, 2, 2]) - 15*(z-.37)**2
                  - .035*(data.qvel[:, 3:6]**2).sum(-1) - .1*(action**2).mean(-1)
                  - .08*((action-task["prev"])**2).mean(-1) - 1.5*cross**2 + .35*heading
                  - 8.*(fall | outside) + (2.65*.99/.01 + 10.)*success)
        if self.stable:
            reward += shaping + .45*99*success
        if self.challenge and (self.waypoint or self.stair_velocity):
            vx = (waypoint.gait_speed(self.xp, task["wp_command"], task["wp_cruise"]) if self.waypoint
                  else task["velocity_cmd"][:, 0])
            gate = hit if self.waypoint else torch.zeros_like(home)
            extra.update(challenges.route_events(self.xp, task["stage"], stage, gate,
                                                 home, fall | outside, timeout, vx, data.qvel, r))
            reward += extra["gate_reward"]
        progress = torch.where(stage == 2, 1 + (turn-x).clamp_min(0.)/(turn-.08),
                               torch.where(stage == 1, 1., x/turn))
        if self.challenge == "toys":
            events, peak = task["events"], task["peak"]
            total = task["total"] + events
            worst = torch.maximum(task["worst"], peak)
            arrived = success
            success = arrived & (total == 0)
            first_hit = (events > 0) & (task["total"] == 0)
            gate = extra.get("gate_reward", 0.*peak)
            segment_hit = None
            if self.toy_corridor:
                segment_hit, next_hit = challenges.toy_segment(task["toy_segment_hit"], events, peak, gate)
                task = dict(task, toy_segment_hit=next_hit)
            adjustment, terms = challenges.toy_reward(
                self.xp, soles, task["layout"], events, peak, first_hit, r[:, :2, 0],
                task["stage"], total, arrived, gate,
                toy_corridor=self.toy_corridor, segment_hit=segment_hit)
            reward += adjustment
            extra.update(terms, toy_first_hit=first_hit)
            extra.update(arrived=arrived, gentle=arrived & (total <= 2) & (worst <= 60.),
                         toy_events=events, toy_back_events=events*(task["stage"] == 2), toy_peak_n=peak)
            task = dict(task, total=total, worst=worst)
        metrics = dict(**extra, reward=reward, timeout=timeout, done=term | timeout,
                       success=success, fall=fall, gait_match=sync, **exits)
        task = dict(task, stage=stage, waited=waited, steps=steps, prev=action, speed=speed, phase=phase)
        return task, metrics, torch.clip(progress / 2., 0., 1.)
