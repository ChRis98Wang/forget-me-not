"""Online dataset aggregation and evaluation on the same deploy-randomized scenes."""
import math

import numpy as np
import torch

from .distill_camera import ToyCamera
from .distill_frames import DepthFrames
from .distill_navigation import NavigationBias
from .distill_policy import student_observation
from .distill_speed import SampleClock, StaticGraph
from .train import _local_step, _sample_action


def _gentle_checks(info, goals):
    return goals & (info["episode_toy_events"] <= 2), goals & (info["episode_peak_toy_force_n"] <= 60.)


def _gentle(info, goals):
    events_ok, peak_ok = _gentle_checks(info, goals)
    return events_ok & peak_ok


def traversal_reward(info):
    """Post-distillation only, from the executed transition before Lab resets."""
    return (5. * info["step_dx_m"] - .005 + 4. * info["goal"]
            + 2. * _gentle(info, info["goal"]) - 4. * info["fall"]
            - 3. * info["outside"] - 2. * info["timeout"]
            - .25 * info["toy_events"] - .20 * info["toy_event_severity_delta"]
            - .5 * info["toy_contact_s"])


_TOTALS_WIDTH = 12


def episode_totals(info, mask):
    goals = info["goal"] & mask
    events = info["episode_toy_events"]
    peak = info["episode_peak_toy_force_n"]
    events_ok, peak_ok = _gentle_checks(info, goals)
    # Reduce all flags together, including the two marginal pass counts.
    # Their intersection is the original gentle count. Keep the first ten
    # totals in the same order for evaluators and old recorded rollouts.
    flags = torch.stack((mask, goals, goals & (events == 0), events_ok & peak_ok,
                         mask & info["fall"], mask & info["outside"], mask & info["timeout"],
                         mask & info["numeric_reset"], events_ok, peak_ok))
    counts = flags.flatten(1).sum(1)
    sums = torch.stack(((mask * events).sum(), (mask * peak).sum()))
    return torch.cat((counts[:8], sums, counts[8:]))


_TERMINAL_FIELDS = ("goal", "fall", "outside", "timeout", "numeric_reset",
                    "episode_toy_events", "episode_peak_toy_force_n")


def _terminal_totals(rows, like):
    if not rows:
        return torch.zeros(2, _TOTALS_WIDTH, device=like.device), torch.zeros(4, device=like.device)
    done, demos, full, records = zip(*rows)
    done, demos = torch.stack(done), torch.stack(demos)
    info = {key: torch.stack([r[key] for r in records]) for key in _TERMINAL_FIELDS}
    student = done & ~demos
    totals = torch.stack((episode_totals(info, student), episode_totals(info, done & demos)))
    strong = student & torch.stack(full)
    goals = strong & info["goal"]
    return totals, torch.stack((strong.sum(), goals.sum(), _gentle(info, goals).sum(),
                                (strong & info["timeout"]).sum()))


def report(totals):
    n, goals, clean, gentle, falls, outside, timeout, faults, events, peak, *checks = totals.tolist()
    # Old ten-field totals cannot distinguish the three failure modes.
    failures = {}
    if checks:
        events_ok, peak_ok = checks
        failures = dict(arrival_events_only=int(peak_ok - gentle),
                        arrival_peak_only=int(events_ok - gentle),
                        arrival_both=int(goals - events_ok - peak_ok + gentle))
    return dict(episodes=int(n), goals=int(goals), clean_goals=int(clean), gentle_goals=int(gentle),
                falls=int(falls), outside=int(outside), timeouts=int(timeout), faults=int(faults),
                goal_rate=goals / n if n else None, clean_goal_rate=clean / n if n else None,
                gentle_goal_rate=gentle / n if n else None, events_per_episode=events / n if n else None,
                mean_peak_n=peak / n if n else None, **failures)


def _physical_dr(legs):
    """Sample the live solver and delay line before the first step can reset any lane."""
    dynamics, feedback = legs.dynamics, legs.feedback
    mu = dynamics.sim.model.geom_friction[:, dynamics.floor, 0]
    return dict(dr_physics_full_share=dynamics.intensity.eq(1.).float().mean(),
                dr_floor_mu_min=mu.amin(), dr_floor_mu_max=mu.amax(),
                dr_command_ms_mean=4 * feedback.cmd_ticks.float().mean(),
                dr_feedback_ms_mean=20 * feedback.obs_ticks.float().mean())


def _vision_dr(camera, control_steps):
    """The first exposure draws camera parameters, even after a map transition."""
    if camera.visual is None:
        return {}
    from .vision_dr import v25_progress

    p = camera.visual.episodes.params
    return dict(dr_vision_ramp=v25_progress(control_steps),
                dr_vision_heavy_share=float(p["heavy"].mean()),
                dr_vision_strength_mean=float(p["strength"].mean()),
                dr_vision_delay_ms_mean=float(p["latency"].mean() * 20))


def _exposure_stats(age, fresh, dt):
    """Report delivered image rate and age, counting held ticks only in the latter."""
    count = fresh.float().sum()
    return dict(dr_tof_fresh_hz=count / (fresh.numel() * dt),
                dr_tof_age_ms_mean=age.mean() * 1000., dr_tof_age_ms_max=age.amax() * 1000.,
                dr_tof_timeout_share=(age > .5).float().mean())


class Stream:
    """Keep memories and control authority across truncations, never across episodes."""

    def __init__(self, env, teacher, model, seed, vision_dr, *, demo_fraction=0., vision_seed_mode="layout",
                 heavy_probability=None, ppo=None, fast_distill=False, teacher_graph=False, fused_tof=False,
                 precision_distill=False):
        self.env, self.teacher, self.model = env, teacher, model
        self.precision_distill = precision_distill
        self.fast = fast_distill
        self.clock = None
        self.teacher_graph = StaticGraph() if teacher_graph else None
        if self.fast:
            env.legs.fast_distill = True
            env.legs.label_graph = StaticGraph() if teacher_graph else None
        self.ppo = ppo
        if ppo is not None and (demo_fraction or teacher is None or model is None):
            raise ValueError("PPO requires autonomous students and a teacher for labels only")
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
        self.navigation = None
        if model is not None:
            self.state = model.initial(n)
            self.previous_q = model.home.expand(n, 12)
            # Episodes adds the lane index to its seed. Reserve 32 low bits
            # for lanes, so consecutive layouts cannot reuse a shifted batch.
            # Leave the map, physical DR and takeover generators unchanged.
            if vision_seed_mode not in ("layout", "legacy"):
                raise ValueError("Unknown ToF seed mode")
            camera_seed = (int(seed) << 32) if vision_seed_mode == "layout" else seed
            self.robot_mesh = getattr(env, "robot_mesh", None)
            self.camera = ToyCamera(env.legs.task.toys, n, env.device, camera_seed, vision_dr=vision_dr,
                                    mesh=getattr(model, "sync_read", False), robot_mesh=self.robot_mesh,
                                    fused_tof=fused_tof)
            if getattr(model, "sync_read", False):
                self.navigation = NavigationBias(seed, env.legs.dynamics.intensity)
            if heavy_probability is not None and self.camera.visual is not None:
                self.camera.visual.episodes.light_probability = 1. - heavy_probability

    def graph_replays(self):
        return dict(teacher_graph_replays_this_iter=self.teacher_graph.replays if self.teacher_graph else 0,
                    label_graph_replays_this_iter=getattr(getattr(self.env.legs, "label_graph", None), "replays", 0))

    def _sensors(self, legs, measured):
        _, rotation, _, omega, q, qd = measured
        command = legs.task.waypoint(measured, remaining=legs.remaining, route=legs.route)
        return dict(
            proprio=student_observation(
                (rotation.transpose(-1, -2) @ omega[..., None]).squeeze(-1), -rotation[:, 2],
                q.index_select(1, legs.actuated), qd.index_select(1, legs.actuated),
                self.previous_q, legs.phase),
            command=self.navigation(command) if self.navigation is not None else command,
        )

    def _student(self, legs, measured, control_steps, *, state=None):
        obs = self._sensors(legs, measured)
        # Ground truth enters the renderer and auxiliary targets only.
        if state is None:
            state = legs.state()
        p, R, v = state[:3]
        reset = self.reset if legs.did_reset else self.no_reset
        if self.clock:
            self.clock.end("other")
        obs["depth"], obs["fresh"] = self.camera.capture(
            p, R, v, reset, control_steps, joints=state[4] if self.robot_mesh is not None else None)
        if self.clock:
            self.clock.end("camera")
        if getattr(self.model, "sync_read", False):
            obs["depth_age_s"] = self.camera.depth_age_s
        if self.fast:
            mean, self.state, obs["choice"] = self.model.sample_inplace(obs, self.state, self.camera.fresh_device_ids)
        else:
            mean, self.state, obs["choice"] = _sample_action(self.model, obs, self.state, self.camera.fresh_ids)
        if self.clock:
            self.clock.end("student")
        pose = torch.cat((p, torch.atan2(R[:, 1, 0], R[:, 0, 0])[:, None]), -1)
        prior = self.previous_pose if self.previous_pose is not None else pose
        obs["motion"] = _local_step(prior, pose).masked_fill_(self.reset[:, None], 0.)
        self.previous_pose = pose
        if self.ppo is not None:
            from .distill_ppo import sample_action
            obs["action"], obs["logp"] = sample_action(mean, self.ppo.std, self.rng)
            return self.model.decode(obs["action"]), obs
        return self.model.decode(mean), obs

    @torch.no_grad()
    def _step(self, control_steps, beta):
        legs = self.env.legs
        measured, before = legs.plan_inputs() if self.fast else (legs.policy_state(), None)
        if self.model is not None:
            command, row = self._student(legs, measured, control_steps, state=before)
        else:
            row = {}
        if self.teacher is not None:
            if self.clock:
                self.clock.end("other")
            if self.fast:
                inputs = (measured, before, legs.prev, legs.phase, legs.held, legs.route,
                          legs.remaining, legs.external_block)
                if self.teacher_graph is None:
                    expert, lock, swing = self.teacher.plan_step(legs, *inputs)
                else:
                    expert, lock, swing = self.teacher_graph.run(
                        lambda *args: self.teacher.plan_step(legs, *args), *inputs)
                legs.pending_plan = (before, lock)
            else:
                expert = self.teacher.angles(legs, measured)
            if self.clock:
                self.clock.end("teacher")
            if self.model is None:
                command = expert
            else:
                # Sample one controller per episode. Label student-visited
                # states with the teacher too, without switching mid-stride.
                if legs.did_reset and self.ppo is None:
                    use = torch.rand(self.reset.shape, device=self.env.device, generator=self.rng) < beta
                    self.takeover = torch.where(self.reset, use | self.demo, self.takeover)
                command = torch.where(self.takeover[:, None], expert, command)
                # Only supervision consumes the phase mask. Align with the
                # next-phase target computed by Teacher.angles.
                if not self.fast:
                    stance, _, _ = legs.task.gait.clock(legs.task.advance(legs.phase))
                    swing = ~stance
                row.update(swing=swing, takeover=self.takeover, teacher=expert, valid=~legs.external_block & torch.isfinite(expert).all(-1))
        if self.clock:
            self.clock.end("other")
        self.env.step(command)
        if self.clock:
            self.clock.end("env")
        self.reset = row["done"] = legs.transition["done"]
        if self.ppo is not None:
            row["reward"] = traversal_reward(legs.info)
        if self.model is not None and self.teacher is not None:
            # Training targets belong to the just-executed transition. Never
            # attach them to the student observation used to choose an action.
            if "step_dx_m" in legs.info:
                row["step_dx_m"] = legs.info["step_dx_m"]
            if self.precision_distill:
                # ToyEpisodes snapshots the executed transition before autoreset.
                # Only replay's offline loss sees these three labels.
                for name in ("toy_events", "toy_contact_s", "episode_peak_toy_force_n"):
                    row[name] = legs.info[name]
            for name in ("terrain_target", "contact_target", "teacher_risk", "foothold_delta", "foothold_valid"):
                if name in legs.info:
                    row[name] = legs.info[name]
        if self.model is not None:
            self.previous_q = legs.target
            if legs.did_reset:
                if self.navigation is not None:
                    self.navigation.reset(self.reset, legs.dynamics.intensity)
                self.previous_q = torch.where(self.reset[:, None], self.model.home, legs.target)
                if self.fast and legs.last_reset_ids is not None:
                    self.state.index_fill_(0, legs.last_reset_ids, 0.)
                else:
                    self.state.masked_fill_(self.reset[:, None], 0.)
        return row

    @torch.no_grad()
    def collect(self, steps, control_steps, beta, profile=False):
        if self.ppo is not None and beta:
            raise ValueError("No teacher takeovers during on-policy fine-tuning")
        self.clock = SampleClock(self.env.device) if profile else None
        # Replay needs the pre-rollout recurrent state even after in-place writes.
        initial = self.state.detach().clone() if self.fast else self.state.detach()
        rows = []
        frames = DepthFrames() if self.fast else None
        terminals = []
        summaries, demos, full = [], [], []
        physical = _physical_dr(self.env.legs)
        for tick in range(steps):
            # Lab resets finished lanes within step(). Snapshot *before* that
            # reset, or the student's outcome is credited to the next domain.
            if tick == 0 or self.env.legs.did_reset:
                is_full = self.env.legs.dynamics.intensity.eq(1.)
            rows.append(self._step(control_steps + tick, beta))
            if frames is not None:
                frames.append(rows[-1].pop("depth"), self.camera.fresh_device_ids, self.camera.fresh_ids)
            if tick == 0:
                dr = _vision_dr(self.camera, control_steps)
            # Separate student-only episodes even during the hand-off.
            info = self.env.legs.info
            if self.fast:
                if self.env.legs.did_reset:
                    # Snapshot the just-finished transitions before the counters
                    # are reused. Reduce all terminal ticks once per rollout.
                    terminals.append((self.reset, self.takeover, is_full,
                                      {key: info[key].clone() for key in _TERMINAL_FIELDS}))
                continue
            autonomous = self.reset & ~self.takeover
            summaries.append(episode_totals(info, autonomous))
            demos.append(episode_totals(info, self.reset & self.takeover))
            if self.env.legs.did_reset:
                done = autonomous & is_full
                goals = done & info["goal"]
                full.append(torch.stack((done, goals, _gentle(info, goals), done & info["timeout"])))
        batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        if frames is not None:
            rows.clear()
            batch["depth_frames"] = frames.pack()
        if self.env.rejected:
            batch["valid"][:, sorted(self.env.rejected)] = False
        if self.ppo is not None:
            from .distill_ppo import value
            legs = self.env.legs
            # policy_state caches the sample used at the next control tick.
            batch["bootstrap"] = value(self.model, **self._sensors(legs, legs.policy_state()))
        if self.fast:
            totals, counts = _terminal_totals(terminals, self.reset)
        else:
            totals = torch.stack((torch.stack(summaries).sum(0), torch.stack(demos).sum(0)))
            counts = torch.stack(full).sum((0, 2)) if full else totals.new_zeros(4)
        stats = report(totals[0])
        stats["teacher_only"] = report(totals[1])
        # Same host read as the DR counters. Use pre-reset world X motion,
        # excluding invalid labels and lanes rejected anywhere in this rollout.
        speeds = {}
        if "step_dx_m" in batch:
            dx = batch.pop("step_dx_m")
            for name, controlled in (("student", ~batch["takeover"]), ("teacher", batch["takeover"])):
                good = controlled & batch["valid"] & torch.isfinite(dx)
                speeds[name + "_forward_mps"] = (torch.where(good, dx, 0.).sum(), good.sum())
        if "depth_age_s" in batch:
            physical.update(_exposure_stats(batch["depth_age_s"], batch["fresh"], self.env.step_dt))
        snapshot = torch.stack((*physical.values(), batch["takeover"].float().mean(),
                                *(v for pair in speeds.values() for v in pair), *counts)).tolist()
        dr.update(zip(physical, snapshot))
        stats["teacher_fraction"] = snapshot[len(physical)]
        for i, name in enumerate(speeds):
            start = len(physical) + 1 + 2 * i
            distance, ticks = snapshot[start:start + 2]
            if ticks and math.isfinite(distance):
                dr[name] = distance / (ticks * self.env.step_dt)
        for name, value in zip(("episodes", "goals", "gentle_goals", "timeouts"), snapshot[-4:]):
            dr["dr_full_" + name] = int(value)
            dr["dr_weak_" + name] = stats[name] - int(value)
        stats["domain"] = dr
        if self.clock:
            self.clock.end("other")
        return initial, batch, stats

    @torch.no_grad()
    def evaluate(self, *, check_camera=None):
        """Score exactly the first traversal per lane, including all timeouts."""
        from .vision_dr import V25_RAMP_STEPS

        pending = torch.ones_like(self.reset)
        results = []
        for tick in range(self.env.max_episode_length):
            self._step(V25_RAMP_STEPS + tick, None)
            if tick == 0 and check_camera is not None:
                check_camera(self.camera)
            results.append(episode_totals(self.env.legs.info, pending & self.reset))
            pending &= ~self.reset
            if tick % 20 == 19 and not pending.any():
                break
        if pending.any():
            raise RuntimeError("Missing terminal records at the traversal time limit")
        return torch.stack(results).sum(0)
