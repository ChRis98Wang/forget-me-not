"""Stateful, single-robot inference. No transport, timing loop or actuator I/O."""

import math

import numpy as np
import torch

from . import gait, route, stair_speed, waypoint
from .depth import CAMERAS, FAR, HEIGHT, NEAR, V25_HEIGHT, V25_WIDTH, WIDTH, preprocess_tof


def _vector(value, length, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (length,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {length} finite values for {name}")
    return value


class T1Controller:
    """Call reset on episode boundaries, then step once per 20 ms control tick.

    The two timestamps are seconds on one monotonic clock. Supply a new
    exposure at 10 Hz, or repeat the last one with its original timestamp.
    Defaults for acceptable latency and camera timeout are simulation
    assumptions. A timing fault raises before producing joint angles.
    """

    def __init__(self, policy, *, device="cpu", frequency=1.65, duty=0.60,
                 max_age_s=0.15, timeout_s=0.50, stable=False, speed=0.2, stair_velocity=False,
                 adaptive_speed=False, enhanced_tof=False, waypoint_forward_cap=None, precision_walk=False):
        self.stable = stable
        self.command_mode = policy.command_mode
        if stair_velocity and self.command_mode != "velocity":
            raise ValueError("Expected a velocity policy for direct stair control")
        self.stair_velocity = stair_velocity
        self.adaptive_speed = adaptive_speed
        self.speed = speed
        if waypoint_forward_cap is not None and not (
                self.command_mode == "waypoint" and adaptive_speed and speed <= waypoint_forward_cap <= 1.):
            raise ValueError("Expected adaptive waypoints with a forward cap from nominal to 1.0 m/s")
        self.waypoint_forward_cap = waypoint_forward_cap
        if precision_walk and waypoint_forward_cap is None:
            raise ValueError("Continuous precision walking requires adaptive waypoint control")
        self.precision_walk = precision_walk
        if policy.camera not in CAMERAS:
            raise ValueError(f"Unknown camera {policy.camera!r}")
        self.camera = policy.camera
        if enhanced_tof and self.camera != "tof_v25":
            raise ValueError("Enhanced depth preprocessing requires tof_v25")
        self.enhanced_tof = enhanced_tof
        if not 0 < speed <= .5:
            raise ValueError("Expected speed in (0, 0.5] m/s")
        if not 0.5 <= frequency <= 4 or not 0.5 <= duty < 0.85:
            raise ValueError("Expected frequency [0.5,4] Hz and duty [0.5,0.85)")
        if not 0 < max_age_s < timeout_s < math.inf:
            raise ValueError("Expected 0 < max_age_s < timeout_s")
        self.frequency, self.duty = frequency, duty
        self.max_age_s, self.timeout_s = max_age_s, timeout_s
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        self.reset()

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu", **timing):
        """Load the actor and matching gait parameters from a T1 training run."""
        from .policy import T1Policy

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        env = ckpt["env"]
        model = T1Policy(profile=ckpt["profile"], command_mode=env.get("command_mode", "velocity"),
                         camera=env.get("camera", "legacy"))
        model.load_deployment(ckpt)
        precision = env.get("precision_walk", ckpt.get("training", {}).get("precision_walk", False))
        cap = env.get("waypoint_forward_cap")
        if precision and cap is not None:
            from .precision_terrain import LEVELS, V3_LEVELS
            level = (ckpt.get("curriculum") or {}).get("level", 4)
            levels = V3_LEVELS if env.get("walk_reward_v3") else LEVELS
            if level not in levels:
                raise ValueError("Unknown precision walking level in checkpoint")
            cap = min(cap, levels[level][1])
        return cls(model, device=device, frequency=env["frequency"], duty=env["duty"],
                   stable=env.get("stable", False), speed=env.get("speed", .2),
                   stair_velocity=env.get("stair_velocity", False),
                   enhanced_tof=ckpt.get("training", {}).get("lab_tof") == "enhanced",
                   waypoint_forward_cap=cap, precision_walk=precision,
                   adaptive_speed=env.get("adaptive_speed", False), **timing)

    @torch.inference_mode()
    def reset(self):
        self.memory = self.policy.initial(1)
        self.state = gait.GaitState()
        self.prev = np.zeros(12, dtype=np.float32)
        self.time_s = self.depth_time_s = self._depth = None

    def _frame(self, now, frame, stamp):
        if (frame is None) != (stamp is None):
            raise ValueError("Provide depth_m and its exposure time together")
        if stamp is not None:
            if not math.isfinite(stamp) or stamp > now:
                raise ValueError("Exposure time must be finite and no later than the control tick")
            if (self.depth_time_s is None or stamp > self.depth_time_s) and now - stamp <= self.max_age_s:
                z = np.asarray(frame, dtype=np.float32)
                if self.enhanced_tof and z.shape == (V25_HEIGHT, V25_WIDTH):
                    # Hardware already includes optical noise and timing. Apply
                    # only the deterministic spatial reducer used in training.
                    from .lab_tof import reduce_depth
                    raw = torch.as_tensor(np.ascontiguousarray(z)[None], device=self.device)
                    return reduce_depth(raw), stamp, True
                if self.camera == "tof_v25" and z.shape != (HEIGHT, WIDTH):
                    z = preprocess_tof(z, camera=self.camera)
                if z.shape != (HEIGHT, WIDTH) or not ((z >= NEAR) & (z <= FAR)).all():
                    raise ValueError("Expected 42×72 optical depth in metres from preprocess_tof")
                return torch.tensor(z[None], device=self.device), stamp, True
        if self._depth is None:
            raise ValueError("First control tick requires a recent depth frame")
        if now - self.depth_time_s > self.timeout_s:
            raise TimeoutError("Camera timeout. Reset before starting a new sequence")
        return self._depth, self.depth_time_s, False

    @torch.inference_mode()
    def step(self, *, time_s, omega, gravity, q, qd, command, route_pose=None, depth_m=None, depth_time_s=None):
        """Return 12 absolute joint targets in gait.MOTORS order, in radians.

        Inputs are body gyro (rad/s), unit projected gravity, 12 actuated leg
        positions (rad) and velocities (rad/s), and optional axial depth.
        Supply 42×72 processed depth in metres. The tof_v25 preset also
        accepts raw (190, 288) optical Z in metres on the original pixel grid.
        Both modes use the same plane-aware reduction. For preprocessed
        inputs use depth.preprocess_tof(raw, camera="tof_v25").
        Waypoint policies take [x_h, y_h, sin(delta_yaw), cos(delta_yaw), seconds_left]
        relative to the current heading, in metres (5 m radius). Supply the
        desired heading minus the current heading, including while reversing.
        The caller updates this local target each tick. For precision walking,
        supply an omnidirectional target, even beyond 5 m. The controller
        projects longer vectors onto the 5 m radius and rescales travel
        time, preserving the 2 s settling allowance and expired deadlines.
        Direct velocity policies take [vx, vy, gyro_z] in heading-frame m/s and
        body rad/s, without route_pose. Use all-zero command to stop.
        Legacy velocity policies take [vx, 0, 0] in m/s. Stable legacy policies
        additionally need route_pose=(lateral error in m, heading error in rad)
        relative to the original outbound path even during return.
        """
        if not math.isfinite(time_s):
            raise ValueError("Expected finite control time")
        if self.time_s is not None and abs(time_s - self.time_s - gait.DT) > gait.DT / 2:
            raise ValueError("Expected consecutive 50 Hz ticks. Reset after a discontinuity")
        omega = _vector(omega, 3, "omega")
        gravity = _vector(gravity, 3, "gravity")
        if abs(np.linalg.norm(gravity) - 1) > 0.05:
            raise ValueError("Use unit projected gravity, not linear acceleration")
        q = _vector(q, 12, "q")
        qd = _vector(qd, 12, "qd")
        if self.command_mode == "waypoint":
            if route_pose is not None:
                raise ValueError("Waypoint commands already use the heading frame. Omit route_pose")
            command = _vector(command, 5, "waypoint command")
            distance = math.hypot(*command[:2])
            if distance > waypoint.MAX_DISTANCE and self.precision_walk:
                gain = waypoint.MAX_DISTANCE / distance
                command = command.copy()
                command[:2] *= gain
                # Match the settling allowance in waypoint.walk_velocity.
                # In particular, never turn an expired command into a move.
                if command[4] > 2.:
                    command[4] = 2. + (command[4] - 2.) * gain
            elif distance > waypoint.MAX_DISTANCE + 1.e-6:
                raise ValueError(f"Expected a waypoint within a {waypoint.MAX_DISTANCE:g} m radius")
            if abs(math.hypot(*command[2:4]) - 1.) > 1.e-4:
                raise ValueError("Expected a unit waypoint heading pair [sin(delta_yaw), cos(delta_yaw)]")
            if not 0. <= command[4] <= np.finfo(np.float32).max:
                raise ValueError("Expected nonnegative waypoint time in seconds representable in float32")
            command = command.astype(np.float32)
            if self.precision_walk:
                cmd3 = waypoint.walk_velocity(np, command, self.speed, -np.float32(gravity[2]),
                                               forward_cap=self.waypoint_forward_cap, previous=self.state.speed)
            else:
                cruise = (waypoint.cruise(np, command, self.speed, -np.float32(gravity[2]),
                                          forward_cap=self.waypoint_forward_cap, previous=self.state.speed)
                          if self.adaptive_speed else self.speed)
                vx = waypoint.gait_speed(np, command, cruise)
        elif self.stair_velocity:
            if route_pose is not None:
                raise ValueError("Direct velocity commands do not use route_pose")
            command = _vector(command, 3, "command")
            vx, vy, wz = command
            if abs(vy) > stair_speed.MAX_VY + 1e-7 or abs(wz) > stair_speed.MAX_WZ + 1e-7:
                raise ValueError("Direct commands require |vy| <= .06 m/s and |gyro_z| <= .20 rad/s")
            if vx == 0. and (vy != 0. or wz != 0.):
                raise ValueError("Use [0,0,0] to stop. No in-place turning or pure lateral gait")
            if abs(vx) > .5:
                raise ValueError("Expected |vx| <= .5 m/s")
        else:
            command = _vector(command, 3, "command")
            if np.any(command[1:] != 0):
                raise ValueError("The T1 out-and-back task supports [vx, 0, 0] only")
            vx = command[0]
            if self.stable:
                y, yaw = _vector(route_pose, 2, "route_pose")
                command = route.command(np, vx, y, yaw)
        x = gait.proprio(omega, gravity, q, qd, self.prev, self.state)
        if self.precision_walk:
            next_state = gait.walk_advance(self.state, cmd3, self.frequency)
        else:
            recover = self.command_mode == "waypoint" and waypoint.recovery(np, command)
            next_state = gait.advance(self.state, vx, self.frequency, recovery=recover,
                                      fast=self.waypoint_forward_cap is not None)
        depth, stamp, fresh = self._frame(time_s, depth_m, depth_time_s)
        timing = {}
        if fresh and getattr(self.policy, "foothold_memory", False):
            timing["depth_age"] = torch.tensor([round((time_s-stamp)/gait.DT)], device=self.device)
        proprio = torch.as_tensor(x[None], device=self.device)
        if fresh and getattr(self.policy, "dynamic_footholds", False):
            from .dynamic_footholds import query_geometry
            twist = torch.as_tensor([next_state.twist], dtype=torch.float32, device=self.device)
            centres, path = query_geometry(proprio, twist, self.frequency, self.duty)
            timing["query_geometry"] = torch.cat((centres.flatten(1), path.flatten(1)), -1)
        mean, memory, _ = self.policy.act(
            proprio,
            torch.as_tensor(command[None], dtype=torch.float32, device=self.device),
            depth, torch.tensor([fresh], device=self.device), self.memory, **timing,
        )
        raw_action = mean[0].cpu().numpy()
        if not np.isfinite(raw_action).all():
            raise FloatingPointError("Non-finite policy action. Reset the controller before restarting")
        action = gait.clipped_action(raw_action)
        if self.precision_walk:
            ref = gait.walk_reference(next_state, cmd3, self.frequency, self.duty)
            angles = np.clip(ref + gait.SCALE * action, gait.LIMITS[:, 0], gait.LIMITS[:, 1])
        else:
            angles = gait.targets(next_state, action, self.frequency, self.duty)
        if not np.isfinite(angles).all():
            raise FloatingPointError("Non-finite joint target. Reset the controller before restarting")
        self.prev, self.state, self.memory = action, next_state, memory
        self._depth, self.depth_time_s, self.time_s = depth, stamp, time_s
        return angles
