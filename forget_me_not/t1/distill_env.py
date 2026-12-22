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
from .distill_course import domain_mix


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

    def __init__(self, wired, labels, *, terrain=False, contact=False):
        # LabEnv has already wired the device buffers and contact callback.
        # Retain their owners. Mutable episode state is initialized on reset.
        self._wired = wired
        self.labels = labels
        self.terrain_labels, self.contact_labels = terrain, contact
        self.risk = None
        lo, hi = leg_ik.limits(wired.lo)
        self.lo = torch.maximum(wired.lo, lo.flatten())
        self.hi = torch.minimum(wired.hi, hi.flatten())

    def __getattr__(self, name):
        return getattr(self._wired, name)

    def reset(self, env_ids=None):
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

    def process_actions(self, angles):
        self.did_reset = False
        self.before = self.state()
        self.policy_state()
        self._observed = None
        self.target = angles.clamp(self.lo, self.hi)
        if self.labels:
            # Only the frozen teacher reads these buffers. Carry its plan
            # from the true pre-step pose, as in the original Task.reward.
            self.held = world_reference.prepare(self.task, self.before, self.phase, self.held)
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

    def finish_step(self):
        forces = (self.accum + self.sample_forces())[..., :3] / SUBSTEPS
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
        if self.terrain_labels or self.contact_labels:
            self.info.update(supervision_targets(
                self.task, self.before, after, episode, terrain=self.terrain_labels,
                contact=self.contact_labels, risk=self.risk,
            ))
        # Lab checks finite reward/forces before auto-reset. Expose invalid
        # state to its quarantine path even though we never optimize reward.
        sentinel = self.qpos.sum(-1) * 0. + self.qvel.sum(-1) * 0.
        self.transition = dict(done=done, forces=forces, reward=sentinel)
        self.phase = self.task.advance(self.phase)
        self.route = waypoints.advance(self.route, after)
        return done


def scene(args, seed, toys, teacher):
    cfg = SimpleNamespace(device=args.device, num_envs=args.num_envs, out=args.out,
                          dr_profile="deploy", waypoint_mode="fan", gait="cat-smooth",
                          limit_n=.5, continue_on_contact=True, lab_graph=args.lab_graph)
    progressive = getattr(args, "progressive_dr", False)
    full, heavy = domain_mix(toys, progressive)
    if getattr(args, "full_share", None) is not None:
        full = args.full_share
        if not args.eval or not 0. <= full <= 1.:
            raise ValueError("Physical mix override requires evaluation and a probability")
    env = StudentLabEnv(cfg, seed, toys, warming=False)
    try:
        env.full_probability = full
        env.legs = JointControl(env.legs, teacher is not None,
                                terrain=not args.eval and args.terrain_weight > 0,
                                contact=not args.eval and args.risk_weight > 0)
        if teacher is not None:
            teacher.bind(env.legs)
        env.reset()
        if args.out:
            from t1.domain import manifest
            from .vision_dr import describe
            path = args.out / "dr_resolved.json"
            if progressive:
                path = args.out / f"dr_resolved_{toys}.json"
            if not path.exists():
                dr = manifest(env, "deploy", seed, toys, stage="eval" if args.eval else "train")
                dr.update(task="toys-distill", vision=describe(args.vision_dr),
                          teacher_only=args.eval_teacher, continue_on_contact=True)
                dr["domains"]["weak_episode_share"] = 1. - full
                if args.vision_dr == "v25":
                    dr["vision"].update(light_probability=1. - heavy, heavy_probability=heavy)
                path.write_text(json.dumps(dr, indent=2, allow_nan=False))
                if progressive:
                    (args.out / "dr_resolved.json").write_text(path.read_text())
        return env
    except BaseException:
        env.close()
        raise
