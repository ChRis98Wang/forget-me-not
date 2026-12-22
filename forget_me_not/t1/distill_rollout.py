"""Online dataset aggregation and evaluation on the same deploy-randomized scenes."""
import numpy as np
import torch

from .distill_camera import ToyCamera
from .distill_policy import student_observation
from .train import _local_step, _sample_action


def episode_totals(info, mask):
    goals = info["goal"] & mask
    events = info["episode_toy_events"]
    peak = info["episode_peak_toy_force_n"]
    counts = [mask, goals, goals & (events == 0), goals & (events <= 2) & (peak <= 60.),
              mask & info["fall"], mask & info["outside"], mask & info["timeout"],
              mask & info["numeric_reset"], mask * events, mask * peak]
    return torch.stack([x.sum() for x in counts])


def report(totals):
    n, goals, clean, gentle, falls, outside, timeout, faults, events, peak = totals.tolist()
    return dict(episodes=int(n), goals=int(goals), clean_goals=int(clean), gentle_goals=int(gentle),
                falls=int(falls), outside=int(outside), timeouts=int(timeout), faults=int(faults),
                goal_rate=goals / n if n else None, clean_goal_rate=clean / n if n else None,
                gentle_goal_rate=gentle / n if n else None, events_per_episode=events / n if n else None,
                mean_peak_n=peak / n if n else None)


class Stream:
    """Keep memories and control authority across truncations, never across episodes."""

    def __init__(self, env, teacher, model, seed, vision_dr, *, demo_fraction=0.):
        self.env, self.teacher, self.model = env, teacher, model
        n = env.num_envs
        self.reset = torch.ones(n, device=env.device, dtype=torch.bool)
        self.no_reset = np.zeros(n, dtype=bool)
        self.takeover = torch.zeros_like(self.reset)
        self.rng = torch.Generator(device=env.device).manual_seed(seed + 301)
        # A fixed subset per layout keeps whole demonstration trajectories in
        # the data even after the hand-off. Never replace a student mid-episode.
        self.demo_count = min(n - 1, round(n * demo_fraction))
        self.demo = torch.zeros_like(self.reset)
        if self.demo_count:
            self.demo[torch.randperm(n, device=env.device, generator=self.rng)[:self.demo_count]] = True
        self.previous_pose = None
        if model is not None:
            self.state = model.initial(n)
            self.previous_q = model.home.expand(n, 12)
            self.camera = ToyCamera(env.legs.task.toys, n, env.device, seed, vision_dr=vision_dr)

    def _student(self, legs, measured, control_steps):
        _, rotation, _, omega, q, qd = measured
        obs = dict(
            proprio=student_observation(
                (rotation.transpose(-1, -2) @ omega[..., None]).squeeze(-1), -rotation[:, 2],
                q.index_select(1, legs.actuated), qd.index_select(1, legs.actuated),
                self.previous_q, legs.phase),
            command=legs.task.waypoint(measured, remaining=legs.remaining, route=legs.route),
        )
        # Ground truth enters the renderer and auxiliary targets only.
        p, R, v = legs.state()[:3]
        reset = self.reset if legs.did_reset else self.no_reset
        obs["depth"], obs["fresh"] = self.camera.capture(p, R, v, reset, control_steps)
        mean, self.state, obs["choice"] = _sample_action(self.model, obs, self.state, self.camera.fresh_ids)
        pose = torch.cat((p, torch.atan2(R[:, 1, 0], R[:, 0, 0])[:, None]), -1)
        prior = self.previous_pose if self.previous_pose is not None else pose
        obs["motion"] = _local_step(prior, pose).masked_fill_(self.reset[:, None], 0.)
        self.previous_pose = pose
        return self.model.decode(mean), obs

    @torch.no_grad()
    def _step(self, control_steps, beta):
        legs = self.env.legs
        measured = legs.policy_state()
        if self.model is not None:
            command, row = self._student(legs, measured, control_steps)
        else:
            row = {}
        if self.teacher is not None:
            expert = self.teacher.angles(legs, measured)
            if self.model is None:
                command = expert
            else:
                # Sample one controller per episode. Label student-visited
                # states with the teacher too, without switching mid-stride.
                if legs.did_reset:
                    use = torch.rand(self.reset.shape, device=self.env.device, generator=self.rng) < beta
                    self.takeover = torch.where(self.reset, use | self.demo, self.takeover)
                command = torch.where(self.takeover[:, None], expert, command)
                # Only supervision consumes the phase mask. Align with the
                # next-phase target computed by Teacher.angles.
                stance, _, _ = legs.task.gait.clock(legs.task.advance(legs.phase))
                row.update(swing=~stance, takeover=self.takeover, teacher=expert, valid=~legs.external_block & torch.isfinite(expert).all(-1))
        self.env.step(command)
        self.reset = row["done"] = legs.transition["done"]
        if self.model is not None and self.teacher is not None:
            # Training targets belong to the just-executed transition. Never
            # attach them to the student observation used to choose an action.
            for name in ("terrain_target", "contact_target", "teacher_risk"):
                if name in legs.info:
                    row[name] = legs.info[name]
        if self.model is not None:
            self.previous_q = legs.target
            if legs.did_reset:
                self.previous_q = torch.where(self.reset[:, None], self.model.home, legs.target)
                self.state.masked_fill_(self.reset[:, None], 0.)
        return row

    @torch.no_grad()
    def collect(self, steps, control_steps, beta):
        initial = self.state.detach()
        rows = []
        summaries, demos = [], []
        for tick in range(steps):
            rows.append(self._step(control_steps + tick, beta))
            # Separate student-only episodes even during the hand-off.
            summaries.append(episode_totals(self.env.legs.info, self.reset & ~self.takeover))
            demos.append(episode_totals(self.env.legs.info, self.reset & self.takeover))
        batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        if self.env.rejected:
            batch["valid"][:, sorted(self.env.rejected)] = False
        totals = torch.stack((torch.stack(summaries).sum(0), torch.stack(demos).sum(0)))
        stats = report(totals[0])
        stats["teacher_only"] = report(totals[1])
        stats["teacher_fraction"] = batch["takeover"].float().mean().item()
        return initial, batch, stats

    @torch.no_grad()
    def evaluate(self):
        """Score exactly the first traversal per lane, including all timeouts."""
        from .vision_dr import V25_RAMP_STEPS

        pending = torch.ones_like(self.reset)
        results = []
        for tick in range(self.env.max_episode_length):
            self._step(V25_RAMP_STEPS + tick, None)
            results.append(episode_totals(self.env.legs.info, pending & self.reset))
            pending &= ~self.reset
            if tick % 20 == 19 and not pending.any():
                break
        if pending.any():
            raise RuntimeError("Missing terminal records at the traversal time limit")
        return torch.stack(results).sum(0)
