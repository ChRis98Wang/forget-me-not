"""Forget-Me-Not student for Toy, with direct joint positions at 50 Hz.

The 12 outputs are normalized about ONE constant stance. They never use
a per-phase reference, IK, wheel command, simulator state or teacher code.
"""
from functools import lru_cache
import math

import numpy as np
import torch

from forget_me_not.algorithms.modules.memory_backbones.odometer import (
    MIRROR_STEP_SIGNS, lt_pose_move_torch,
)

from . import gait, waypoint
from .depth import FAR, NEAR
from .inference import T1Controller, _vector
from .policy import T1Policy
from .sync_read import HISTORY, SyncReader

FORMAT = "fmn_toy_joint_v1"


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _normalization(device, dtype):
    return (torch.tensor(gait.HOME, device=device, dtype=dtype),
            torch.tensor(gait.SCALE, device=device, dtype=dtype))


def student_observation(ang_vel_local, gravity_projected, joint_q, joint_qd, previous_q_command, phase):
    """Build 44 sensor/clock features. Phase in cycles, previous target in radians.

    On reset, set previous_q_command to the home stance. At following
    ticks use the last issued command, including teacher takeovers during
    training. The simulated actuator delay happens downstream of this.
    """
    home, scale = _normalization(joint_q.device, joint_q.dtype)
    angle = phase * (2 * math.pi)
    return torch.cat((ang_vel_local, gravity_projected, joint_q - home, joint_qd,
                      (previous_q_command - home) / scale, angle.sin()[..., None],
                      angle.cos()[..., None]), dim=-1)


class JointStudent(T1Policy):
    """Keep the FMN act/packed-replay API. Decode its raw means to radians."""

    action_contract = FORMAT

    def __init__(self, profile="small", lo=None, hi=None, *, sync_read=False, plan_frequency=None):
        if type(sync_read) is not bool:
            raise ValueError("Expected boolean sync_read")
        super().__init__(profile=profile, command_mode="waypoint", camera="tof_v25")
        self.sync_read = sync_read
        if sync_read:
            self.sync_reader = SyncReader(self.actor)
        self.critic.requires_grad_(False)
        self.log_std.requires_grad_(False)
        home, scale = _normalization(self.scale.device, self.scale.dtype)
        self.register_buffer("home", home.clone(), persistent=False)
        self.register_buffer("joint_scale", scale.clone(), persistent=False)
        # Keep constants on the actor's device instead of constructing three
        # CPU tensors and copying them to CUDA on every odometer tick.
        self.register_buffer("_step_bound", home.new_tensor(self.actor.odometer_step_bounds[:3]), persistent=False)
        self.register_buffer("_step_sign", home.new_tensor(MIRROR_STEP_SIGNS[:3]), persistent=False)
        if (lo is None) != (hi is None):
            raise ValueError("Supply both lower and upper actuator limits")
        if lo is None:
            lo, hi = gait.LIMITS.T
        for name, limits in (("lo", lo), ("hi", hi)):
            bound = torch.as_tensor(limits, device=home.device, dtype=home.dtype)
            if bound.shape not in ((12,), (4, 3)):
                raise ValueError("Expected 12 leg limits in FL, FR, RL, RR order")
            self.register_buffer(name, bound.detach().reshape(12).clone())
        self.validate_limits()
        if plan_frequency is not None:
            self.enable_plan_action(plan_frequency)

    def enable_plan_action(self, frequency):
        from .distill_plan_head import PlanAction
        if self.plan_action is not None:
            raise ValueError("Student already uses the plan action head")
        # Keep the subsequent rollout RNG identical to the ordinary Trot student.
        with torch.random.fork_rng(devices=[]):
            self.plan_action = PlanAction(self.actor.memory_dim, frequency).to(self.home)

    @classmethod
    def from_payload(cls, ck):
        """Use the same strict architecture selection in play, robot and training."""
        if ck.get("format") != FORMAT:
            raise ValueError(f"Expected a distilled {FORMAT} checkpoint")
        cfg = ck.get("config", {})
        plan = cfg.get("plan_action", False)
        if type(plan) is not bool or (plan and cfg.get("gait") != "trot-precision"):
            raise ValueError("Plan-conditioned actions require a precision Trot student")
        model = cls(ck["profile"], sync_read=cfg.get("sync_read", False),
                    plan_frequency=ck["frequency"] if plan else None)
        model.load_state_dict(ck["student"], strict=True)
        if plan and "auxiliary" in ck:
            for name, tensor in model.plan_action.predictor.state_dict().items():
                other = ck["auxiliary"].get("foothold." + name)
                if other is None or not torch.equal(tensor, other):
                    raise ValueError("Student and auxiliary foothold weights disagree")
        model.validate_limits()
        return model

    def validate_limits(self):
        ok = (torch.isfinite(self.lo) & torch.isfinite(self.hi) &
              (self.lo < self.hi) & (self.lo <= self.home) & (self.home <= self.hi))
        if not ok.all():
            raise ValueError("Expected finite leg command limits containing the home pose")

    def decode(self, mean, *, clamp=True):
        """12 absolute joint angles in radians. Use clamp=False only for regression."""
        angles = self.home + self.joint_scale * mean
        return angles.clamp(self.lo, self.hi) if clamp else angles

    def _sample_odometer(self, encoded, odo):
        """Evaluate both reflected views in a single GRU gate, as in packed replay."""
        a = self.actor
        width = a.odometer_hidden_dim
        h, mirrored, total, started = odo.split((width, width, 3, 1), -1)
        both = a._side_odometer_gate(encoded, torch.cat((h, mirrored), 0))
        raw = a.odometer_increment_scale * a.odo_head(both)[:, :3]
        normal, reflected = (self._step_bound * (raw / self._step_bound).tanh()).chunk(2)
        step = .5 * started * (normal + self._step_sign * reflected)
        # The reference is stationary. Keep its integrated pose in the state
        # even though the policy head consumes masked odometry.
        total = lt_pose_move_torch(total, torch.cat((step, torch.zeros_like(step)), -1))
        return step, torch.cat((*both.chunk(2), total, torch.ones_like(started)), -1)[None]

    @torch.no_grad()
    def sample_inplace(self, obs, state, fresh_ids):
        """Consume one tick on private rollout storage. Snapshot once before collecting.

        Each choice owns its storage for subsequent imitation or PPO replay.
        The public act() used on the robot and during replay remains functional.
        """
        a = self.actor
        if not (a.odometer_mirror and a.odometer_integrate == "lt_pose"
                and a.odometer_reference_step == "none" and a.odometer_head_mask
                and a.odometer_policy_input and a.odometer_gyro is None):
            raise ValueError("In-place collection requires the standard T1 odometer")
        mean, updated, aux = self._actor_tick(
            obs["proprio"], obs["command"], obs["depth"], obs["fresh"], state,
            fresh_ids=fresh_ids, depth_age_s=obs.get("depth_age_s"),
            rollout_odometer=self._sample_odometer,
        )
        return mean, updated, aux["choice"]


class JointController(T1Controller):
    """Single-robot inference, reusing only the FMN camera and timing interface."""

    action_contract = FORMAT

    def __init__(self, policy, *, frequency, device="cpu", max_age_s=.15, timeout_s=.50, initial_phase=0.):
        if getattr(policy, "sync_read", False) and max_age_s > (HISTORY + 1) * gait.DT:
            raise ValueError("Fresh frame age exceeds available odometry history")
        self.initial_phase = initial_phase
        super().__init__(policy, device=device, frequency=frequency, enhanced_tof=True,
                         max_age_s=max_age_s, timeout_s=timeout_s)
        self.policy.validate_limits()

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu", **timing):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        config = ckpt.get("config", {})
        policy = JointStudent.from_payload(ckpt)
        if config.get("gait") == "cat-smooth" and config.get("teacher_speed", .2) > .5:
            timing.setdefault("initial_phase", .25)
        return cls(policy, frequency=ckpt["frequency"], device=device, **timing)

    @torch.inference_mode()
    def reset(self, phase=None):
        """Clear all history at the stored gait's support phase or an explicit alternate."""
        if phase is None:
            phase = self.initial_phase
        if not 0. <= phase < 1.:
            raise ValueError("Expected initial phase in [0,1)")
        self.phase = self.policy.home.new_full((1,), phase)
        self.memory = self.policy.initial(1)
        self.previous_q_command = self.policy.home[None]
        self.time_s = self.depth_time_s = self._depth = None

    def _frame(self, now, frame, stamp):
        # Let the standard timing and V25 shape checks run first. A raw
        # exposure with only isolated returns can be empty after reduction.
        z, stamp, fresh = super()._frame(now, frame, stamp)
        if self.policy.sync_read and fresh and not ((z >= NEAR) & (z < FAR)).any():
            raise ValueError("No usable ToF optical Z in metres after preprocessing")
        return z, stamp, fresh

    @torch.inference_mode()
    def step(self, *, time_s, omega, gravity, q, qd, command, depth_m=None, depth_time_s=None):
        """Return a NumPy vector of 12 absolute angles (radians) in gait.MOTORS order.

        Supply body gyro, unit projected gravity, leg q/qd and heading-frame
        [x_h, y_h, sin(yaw_error), cos(yaw_error), remaining_seconds]. Use a
        common monotonic clock for ticks and new optical-Z depth exposures
        (190×288 V25 raw or 42×72 processed, metres). Synchronized students
        reject fresh frames with no valid return on the policy grid. No actuator I/O.
        """
        if not math.isfinite(time_s) or (
            self.time_s is not None and abs(time_s - self.time_s - gait.DT) > gait.DT / 2
        ):
            raise ValueError("Expected consecutive 50 Hz ticks. Reset after a discontinuity")
        gravity = _vector(gravity, 3, "gravity")
        if abs(np.linalg.norm(gravity) - 1.) > .05:
            raise ValueError("Expected unit projected gravity")
        command = _vector(command, 5, "waypoint command")
        if (math.hypot(*command[:2]) > waypoint.MAX_DISTANCE + 1.e-6 or
                abs(math.hypot(*command[2:4]) - 1.) > 1.e-4 or
                not 0. <= command[4] <= np.finfo(np.float32).max):
            raise ValueError("Expected a waypoint within 5 m, a unit heading pair and nonnegative time")
        values = np.concatenate((_vector(omega, 3, "omega"), gravity, _vector(q, 12, "q"),
                                 _vector(qd, 12, "qd"), command))
        inputs = torch.as_tensor(values[None], dtype=torch.float32, device=self.device)
        gyro, g, pos, vel, cmd = inputs.split((3, 3, 12, 12, 5), dim=-1)
        x = student_observation(gyro, g, pos, vel, self.previous_q_command, self.phase)
        depth, stamp, fresh = self._frame(time_s, depth_m, depth_time_s)
        timing = {"depth_age_s": x.new_tensor([time_s - stamp])} if self.policy.sync_read else {}
        mean, memory, _ = self.policy.act(x, cmd, depth, torch.tensor([fresh], device=self.device), self.memory, **timing)
        angles = self.policy.decode(mean)
        result = angles[0].cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite student command")
        self.phase = (self.phase + gait.DT * self.frequency) % 1.
        self.previous_q_command, self.memory = angles, memory
        self._depth, self.depth_time_s, self.time_s = depth, stamp, time_s
        return result
