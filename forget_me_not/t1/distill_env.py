"""Direct position control on the Toy Lab 3.1 backend, without the TGI reward loop.

Import only after resolving the Toy checkout. The standalone student has no
dependency on this module. Keep terminal conditions in sync with Task.reward.
"""
import json
from types import SimpleNamespace

import torch

from qyro_t1.lab_env import LabEnv
from qyro_t1.leg_control import LegControl
from t1 import leg_ik, waypoints, world_reference
from t1.course import FINISH
from t1.sim import SUBSTEPS

from .distill_teacher import encode_command, supervision_targets
from .distill_course import domain_mix, episode_seconds, gait_name


class StudentLabEnv(LabEnv):
    """Toy has a process-wide deploy mix. Lab allows one active scene per process."""
    full_probability = .75

    def reset(self, mask=None, *, ids=None):
        # DeployDynamics samples on the host side of the reset graph. Scope
        # the override to that call, including partial and fault resets.
        from t1 import dynamics
        previous = dynamics.WEAK_SHARE
        try:
            dynamics.WEAK_SHARE = 1. - self.full_probability
            return super().reset(mask, ids=ids)
        finally:
            dynamics.WEAK_SHARE = previous


class JointControl(LegControl):
    """Reuse the Lab-initialized model views, contact buffers and DR machinery."""

    # Optional Toy evaluator instrumentation. Never enable for training.
    foot_observer = None

    def __init__(self, wired, labels, *, terrain=False, contact=False, foothold=False):
        # LabEnv has already wired the device buffers and contact callback.
        # Retain their owners. Mutable episode state is initialized on reset.
        self._wired = wired
        self.labels = labels
        self.foothold_labels = foothold
        self.terrain_labels, self.contact_labels = terrain, contact
        self.risk = None
        self.fast_distill = False
        self.label_graph = None
        self.pending_plan = None
        self.last_reset_ids = None
        lo, hi = leg_ik.limits(wired.lo)
        self.lo = torch.maximum(wired.lo, lo.flatten())
        self.hi = torch.minimum(wired.hi, hi.flatten())

    def __getattr__(self, name):
        return getattr(self._wired, name)

    def reset(self, env_ids=None):
        self.pending_plan = None
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.n, device=self.device)
            env_ids = ids if env_ids is None else ids[env_ids]
        self.last_reset_ids = env_ids
        self.did_reset = True
        super().reset(env_ids)

    def sync_target(self, ids=None):
        # Start the physical delay line from the same fixed stance on both
        # eval arms. No teacher reference is injected into the first action.
        if ids is None:
            ids = slice(None)
        home = self.feedback.home
        self._lab_ctrl[ids] = home
        self.feedback.previous_target[ids] = home

    @torch.no_grad()
    def plan_inputs(self):
        """Reuse the camera pose for feedback, preserving Lab's post-reset sample."""
        before = self.state()
        if self.feedback is None:
            return before, before
        if self._observed is None:
            self._observed = self.feedback.observe(before)
        return self._observed, before

    def process_actions(self, angles):
        self.did_reset = False
        self.last_reset_ids = None
        pending, self.pending_plan = self.pending_plan, None
        self.before = self.state() if pending is None else pending[0]
        if pending is None:
            self.policy_state()
        self._observed = None
        self.target = angles.clamp(self.lo, self.hi)
        if self.labels:
            # Only the frozen teacher reads these buffers. Carry its plan
            # from the true pre-step pose, as in the original Task.reward.
            self.held = (world_reference.prepare(self.task, self.before, self.phase, self.held, route=self.route)
                         if pending is None else pending[1])
            self.prev = encode_command(self, self.target)
        self._commands = self.feedback.command_sequence(self.target)
        self.episodes.begin_step()
        self.wheel_labels.begin_step()
        self.substep = 0
        self.accum = 0.

    def sample_forces(self):
        # Keep original debouncing at 250 Hz. Skip body attribution and
        # termination guards since training continues through contact.
        self.episodes.observe_peaks(self.fast_contacts.toy_peaks)
        return self.fast_contacts.forces.clone()

    @torch.no_grad()
    def _label_step(self, before, after, held, contact_s):
        """Training labels only. The scene, its maps and the risk head are frozen."""
        targets = {}
        if self.foothold_labels:
            from .distill_aux import foothold_label
            delta, valid = foothold_label(held, before[1])
            targets.update(foothold_delta=delta, foothold_valid=valid)
        if self.terrain_labels or self.contact_labels:
            targets.update(supervision_targets(
                self.task, before, after, {"toy_contact_s": contact_s}, terrain=self.terrain_labels,
                contact=self.contact_labels, risk=self.risk, fast=self.fast_distill,
            ))
        return targets

    def finish_step(self):
        sample = self.accum + self.sample_forces()
        forces = sample[..., :3] / SUBSTEPS
        after = self.state()
        p, rotation = after[:2]
        fall = (p[:, 2] < .205) | (rotation[:, 2, 2] < .62)
        outside = (p[:, 1].abs() > self.task.half_width - .14) | (p[:, 0] < -.3)
        goal = (p[:, 0] > FINISH + .22) & ~outside & ~fall
        timeout = self._env.episode_length_buf >= self._env.max_episode_length
        done = goal | fall | outside | timeout
        dx = p[:, 0] - self.before[0][:, 0]
        episode = self.episodes.finish_step(dx)
        self.info = dict(**episode, step_dx_m=dx, goal=goal, outside=outside & ~fall, fall=fall,
                         timeout=timeout & ~(fall | outside | goal),
                         target_blocked=torch.zeros_like(done))
        if self.foot_observer is not None:
            self.info.update(self.foot_observer(self, after, forces, sample[:, :4, 3] > 0))
        if self.foothold_labels or self.terrain_labels or self.contact_labels:
            inputs = self.before, after, self.held, episode["toy_contact_s"]
            self.info.update(self._label_step(*inputs) if self.label_graph is None
                             else self.label_graph.run(self._label_step, *inputs))
        # Lab checks finite reward/forces before auto-reset. Expose invalid
        # state to its quarantine path even though we never optimize reward.
        sentinel = self.qpos.sum(-1) * 0. + self.qvel.sum(-1) * 0.
        self.transition = dict(done=done, forces=forces, reward=sentinel)
        self.phase = self.task.advance(self.phase)
        self.route = waypoints.advance(self.route, after, finish_lead_m=self.task.finish_lead_m,
                                       fan_fov_deg=self.task.fan_fov_deg)
        return done


def scene(args, seed, toys, teacher):
    # Toy's standalone teacher evaluator can override the shared deadline for
    # paired runs. Construct Lab with the budget before drawing any DR pulses.
    schedule = getattr(args, "progressive_timeout", False)
    seconds = getattr(args, "episode_seconds", None)
    if seconds is None:
        seconds = episode_seconds(toys, schedule)
    settings = getattr(teacher, "settings", {})
    speed = settings.get("speed", getattr(args, "teacher_speed", .2))
    gait = gait_name(speed, settings.get("gait", getattr(args, "student_gait", None)))
    adaptive = getattr(args, "adaptive_speed", None)
    if adaptive is None:
        adaptive = getattr(teacher, "adaptive_speed", False)
    cfg = SimpleNamespace(device=args.device, num_envs=args.num_envs, out=args.out,
                          dr_profile="deploy", waypoint_mode="fan", gait=gait,
                          teacher_speed=speed, adaptive_speed=adaptive, episode_seconds=seconds,
                          toy_shapes=getattr(args, "toy_shapes", None) or getattr(teacher, "toy_shapes", "classic"),
                          finish_lead_m=getattr(args, "finish_lead_m", .15),
                          fan_fov_deg=getattr(args, "fan_fov_deg", 112),
                          contact_cone=getattr(args, "contact_cone", "pyramidal"),
                          limit_n=.5, continue_on_contact=True, lab_graph=args.lab_graph)
    progressive = getattr(args, "progressive_dr", False)
    full, heavy = domain_mix(toys, progressive)
    if getattr(args, "full_share", None) is not None:
        full = args.full_share
        if not args.eval or not 0. <= full <= 1.:
            raise ValueError("Physical mix override requires evaluation and a probability")
    if getattr(args, "eval_full_dr", False):
        if not args.eval or teacher is not None or full != 1. or args.vision_dr != "v25":
            raise ValueError("Full DR requires autonomous student evaluation with full physics and V25")
        heavy = 1.
    env = StudentLabEnv(cfg, seed, toys, warming=False)
    try:
        if getattr(env, "contact_cone", "pyramidal") != cfg.contact_cone:
            raise ValueError(f"Update the Toy C-DR checkout for the requested {cfg.contact_cone} contact cone")
        if (env.max_episode_length != round(seconds / env.step_dt)
                or getattr(env.legs.task, "finish_lead_m", None) != cfg.finish_lead_m
                or getattr(env.legs.task, "fan_fov_deg", None) != cfg.fan_fov_deg
                or getattr(env.legs.task, "toy_shapes", "classic") != cfg.toy_shapes
                or getattr(env.legs.task, "adaptive_speed", False) != adaptive
                or env.legs.settings["gait"] != cfg.gait
                or env.legs.settings["speed"] != speed):
            raise ValueError("Update the Toy C-DR checkout for matching deadline, waypoint, toy shapes and gait")
        env.full_probability = full
        # The camera meshes are read-only and independent of the Toy layout.
        # Keep them on the training stream across map rebuilds, outside the policy.
        if not args.eval_teacher and getattr(args, "robot_mesh_dir", None) is not None:
            from .distill_robot_mesh import RobotMesh
            if getattr(args, "_robot_mesh", None) is None:
                args._robot_mesh = RobotMesh(env.sim.mj_model, args.robot_mesh_dir, args.device)
            env.robot_mesh = args._robot_mesh
        env.legs = JointControl(env.legs, teacher is not None,
                                terrain=not args.eval and args.terrain_weight > 0,
                                contact=not args.eval and args.risk_weight > 0,
                                foothold=not args.eval and getattr(args, "foothold_weight", 0.) > 0)
        if teacher is not None:
            teacher.bind(env.legs)
        env.reset()
        if args.out:
            from t1.domain import manifest
            from . import lab_tof
            path = args.out / "dr_resolved.json"
            if progressive or schedule:
                path = args.out / f"dr_resolved_{toys}.json"
            if not path.exists():
                dr = manifest(env, "deploy", seed, toys, stage="eval" if args.eval else "train")
                geometry = getattr(args, "vision_geometry", {"renderer": "warp_toy_bvh"})
                vision = lab_tof.describe(args.vision_dr, renderer=geometry["renderer"])
                if not args.eval_teacher and geometry["renderer"] == "warp_toy_mesh":
                    vision["geometry"] = "Triangle floor and toys"
                    if "robot_mesh_sha256" in geometry:
                        vision["geometry"] += " with exposure-aligned 16 T1 limb STLs, excluding camera housing"
                        vision["robot_mesh_sha256"] = geometry["robot_mesh_sha256"]
                vision["active"] = not args.eval_teacher
                dr.update(task="toys-distill", vision=vision, eval_full_dr=getattr(args, "eval_full_dr", False),
                          episode_seconds=seconds, finish_lead_m=cfg.finish_lead_m, contact_cone=cfg.contact_cone,
                          fan_fov_deg=cfg.fan_fov_deg, toy_shapes=cfg.toy_shapes, teacher_speed=speed, gait=cfg.gait,
                          adaptive_speed=adaptive, teacher_only=args.eval_teacher, continue_on_contact=True)
                if not args.eval_teacher and getattr(args, "sync_read", False):
                    from .distill_navigation import describe
                    dr["student_navigation_dr"] = describe()
                    vision["timing"] = "exposure timestamp, skip duplicate and frozen frames"
                dr["domains"].update(weak_episode_share=1. - full, full_episode_share=full)
                if args.vision_dr == "v25":
                    dr["vision"].update(light_probability=1. - heavy, heavy_probability=heavy)
                    if args.eval and not args.eval_teacher:
                        dr["vision"]["heavy_strength_at_reset"] = 1.
                path.write_text(json.dumps(dr, indent=2, allow_nan=False))
                if progressive or schedule:
                    (args.out / "dr_resolved.json").write_text(path.read_text())
        return env
    except BaseException:
        env.close()
        raise
