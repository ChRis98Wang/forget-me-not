"""Recurrent PPO on MuJoCo, MJX-Warp or Isaac Lab with the upstream Forget-Me-Not Torch actor."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Normal

from .curriculum import EpisodeTracker
from . import challenges, route, stair_speed, waypoint
from .vector import VectorEnv
from .packed import _frame_schedule, integrated_steps, packed_replay, packed_value


def stack_obs(rows, device):
    return {k: torch.as_tensor(np.stack([o[k] for o in rows]), device=device) for k in rows[0]}


def _value(model, obs):
    return model.value(obs["proprio"], obs["command"], obs["height"], obs["velocity"])


def _act(model, obs, state, choice=None, fresh_ids=None):
    return model.act(obs["proprio"], obs["command"], obs["depth"], obs["fresh"],
                     state, replay_choice=choice, fresh_ids=fresh_ids)


def _sample_action(model, obs, state, fresh_ids, width=128):
    """Bound temporary copies of the full 200-token state at large env counts."""
    if len(state) <= width:
        mean, updated, aux = _act(model, obs, state, fresh_ids=fresh_ids)
        return mean, updated, aux["choice"]
    updated = torch.empty_like(state)
    means, choices = [], []
    for start in range(0, len(state), width):
        part = slice(start, start + width)
        ids = [i - start for i in fresh_ids if start <= i < start + width]
        partial = {k: v[part] for k, v in obs.items()}
        mean, next_state, aux = _act(model, partial, state[part], fresh_ids=ids)
        updated[part] = next_state
        del next_state
        means.append(mean)
        choices.append(aux["choice"])
    return torch.cat(means), updated, torch.cat(choices)


def _distribution(model, mean):
    return Normal(mean, model.log_std.clamp(-5., -.5).exp(), validate_args=False)


def _local_step(old, new):
    """SE(2) displacement from the previous measurement, in its yaw frame."""
    dx, dy, _, angle = (new - old).unbind(-1)
    c, s = old[..., 3].cos(), old[..., 3].sin()
    return torch.stack((c * dx + s * dy, c * dy - s * dx,
                        torch.atan2(angle.sin(), angle.cos())), -1)


def advantages(reward, value, bootstrap, done, gamma=.99, lam=.95):
    """Use the chosen continuation value once and stop GAE at every reset."""
    delta = reward + gamma * bootstrap - value
    gae = torch.zeros_like(reward)
    carry = 0.
    for i in reversed(range(len(delta))):
        carry = delta[i] + gamma * lam * (~done[i]) * carry
        gae[i] = carry
    return gae


def _device_obs(rows, device):
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in rows.items()}


class _DepthFrames:
    """One live image per robot, plus a time-major buffer of actual arrivals."""

    def __init__(self, depth, steps, stride, relief_dim=0):
        self.current = depth
        self.counts = np.zeros(len(depth), dtype=np.int64)
        self.frames = depth.new_zeros(((steps + stride - 1) // stride, *depth.shape))
        self.relief = (depth.new_zeros((*self.frames.shape[:2], relief_dim)) if relief_dim else None)

    def record(self, fresh_ids, relief=None):
        if not fresh_ids:
            return
        ids = np.asarray(fresh_ids, dtype=np.int64)
        slots = self.counts[ids]
        last = int(slots.max())
        if last >= len(self.frames):
            # Early resets can advance the camera ahead of its nominal stride.
            self.frames.resize_(last + max(2, last // 4), *self.current.shape)
            self.frames[last:].zero_()
            if self.relief is not None:
                self.relief.resize_(len(self.frames), *self.relief.shape[1:])
                self.relief[last:].zero_()
        if len(ids) == len(self.current) and slots.min() == last:
            self.frames[last].copy_(self.current)
            if self.relief is not None:
                self.relief[last].copy_(relief)
        else:
            index = torch.from_numpy(np.stack((slots, ids))).to(self.frames.device, non_blocking=True)
            self.frames[index[0], index[1]] = self.current.index_select(0, index[1])
            if self.relief is not None:
                self.relief[index[0], index[1]] = relief.index_select(0, index[1])
        self.counts[ids] += 1

    def advance(self, images, ids):
        # The CPU already knows which rows changed. Avoid copying held frames
        # back to the GPU at every intermediate 50 Hz control tick.
        device = self.current.device
        if len(ids) == len(self.current):
            self.current = torch.from_numpy(images).to(device, non_blocking=True)
        elif len(ids):
            index = torch.from_numpy(ids).to(device, non_blocking=True)
            fresh = torch.from_numpy(images[ids]).to(device, non_blocking=True)
            self.current.index_copy_(0, index, fresh)
        return self.current

    def result(self):
        return self.frames[:max(1, int(self.counts.max()))]


class _ToyEpisodeTracker(EpisodeTracker):
    """Attribute first contacts to completed trips, even across rollout boundaries."""

    def __init__(self, count, config, course=None):
        super().__init__(count, config, course)
        self._first_phase = np.zeros(count, np.uint8)  # 0 clean, 1 outward/wait, 2 back
        self._finished_phase = []

    def record_contacts(self, batch):
        # One host transfer per rollout. Match EpisodeTracker.finished ordering
        # (tick, then environment index), including contacts on terminal ticks.
        done, first, back = torch.stack((batch["done"].bool(), batch["toy_first_hit"].bool(),
                                          batch["toy_back_events"] > 0)).cpu().numpy()
        for end, hit, returning in zip(done, first, back):
            self._first_phase[hit] = 1 + returning[hit]
            self._finished_phase.extend(self._first_phase[end])
            self._first_phase[end] = 0

    def metrics(self):
        entered = np.asarray([trip[2] for trip in self.finished], dtype=bool)
        phase = np.asarray(self._finished_phase, dtype=np.uint8)
        if len(entered) != len(phase):
            raise RuntimeError("Toy contact and episode counters are out of sync")
        result = super().metrics()
        result.update(reversals=int(entered.sum()),
                      toy_clean_reversals=int((entered & (phase != 1)).sum()),
                      toy_ended_first_out_wait=int((phase == 1).sum()),
                      toy_ended_first_back=int((phase == 2).sum()))
        self._finished_phase.clear()
        return result


@dataclass
class Stream:
    envs: VectorEnv
    obs: dict
    state: torch.Tensor
    prior_pose: torch.Tensor
    fresh_ids: list
    tracker: EpisodeTracker
    engine: str = "mujoco"
    critic_state: torch.Tensor | None = None

    @classmethod
    def start(cls, model, count, env_cfg, seed, workers=0, course=None, engine="mujoco",
              *, lab_tof_mode="v25", lab_graph=True, lab_fused_tof=False):
        state = model.initial(count)
        if engine == "mjx-warp":
            if workers:
                raise ValueError("MJX-Warp uses a single batched simulation. Set --workers 0")
            try:
                from .mjx_env import WarpEnv
            except ImportError as exc:
                raise ValueError(f"Run ./t1.sh install mjx before using MJX-Warp ({exc})") from exc
            envs = WarpEnv(count, env_cfg, seed, state.device)
        elif engine == "isaaclab":
            if workers:
                raise ValueError("Isaac Lab uses one batched simulation. Set --workers 0")
            try:
                from .lab_env import LabEnv
            except ImportError as exc:
                raise ValueError(f"Run ./t1.sh lab install before using Isaac Lab ({exc})") from exc
            envs = LabEnv(count, env_cfg, seed, state.device, lab_tof_mode=lab_tof_mode,
                          graph=lab_graph, fused_tof=lab_fused_tof)
            envs.record_toy_touch = model.collision_probability
            if model.foothold_memory:
                envs.depth_age_ticks = torch.zeros(count, dtype=torch.long, device=state.device)
        elif engine == "mujoco":
            envs = VectorEnv(count, dict(env_cfg), seed, workers)
        else:
            raise ValueError(f"Unknown physics engine: {engine}")
        try:
            obs = envs.reset() if engine != "mujoco" else _device_obs(envs.reset(), state.device)
            trips = env_cfg.get("terrain") == "toys" and not env_cfg.get("precision_walk")
            tracker = _ToyEpisodeTracker if trips else EpisodeTracker
            return cls(envs, obs, state, obs["pose"], list(range(count)),
                       tracker(count, env_cfg, course), engine)
        except BaseException:
            envs.close()
            raise


@torch.no_grad()
def collect(model, stream, steps, *, compact=False, kv_budget=None, timer=None):
    """In compact mode return depth_frames [frames, env, H, W] instead of dense depth."""
    warmup = getattr(model, "risk_warmup", False)
    initial = stream.state.detach()
    data, time_limits = [], []
    cfg = stream.tracker.config
    # Missing a route deadline is a task failure. An artificial cutoff in
    # the other tasks still bootstraps once from the final observation.
    deadline = cfg.get("terrain") in challenges.TASKS and (
        cfg.get("command_mode") == "waypoint" or cfg.get("stair_velocity", False))
    device = initial.device
    if model.fmn_toys:
        from .fmn_value import online_value
        if not compact or cfg.get("terrain") != "toys" or cfg.get("command_mode") != "waypoint":
            raise ValueError("FMN toys needs packed replay and a toy waypoint task")
        if stream.critic_state is None:
            stream.critic_state = model.critic.initial_state(len(initial))[0]
        # Both live banks advance in place. Preserve one detached snapshot
        # for replay, including the poses and held observations at tick zero.
        # Replay reads the recorded local scores. No per-epoch copy of the
        # entire 200-slot measured patch history is needed.
        initial = (torch.cat((initial[:, :model.actor.state_dim], initial[:, -model.depth_dim:]), -1)
                   if model.foothold_memory else initial.clone())
        critic_initial = stream.critic_state.detach().clone()
    if compact:
        camera = _DepthFrames(stream.obs["depth"], steps, model.actor.frame_stride, model.recorded_dim)
    actor_kv = critic_kv = None
    stream.kv_mib = 0.
    if model.fmn_toys and kv_budget is not None:
        from .rollout_kv import RolloutKV
        # Reserve room for the remaining rollout, temporaries and reset bursts.
        # Keep one bank when two would exceed the allocator budget. Only the
        # critic uses privileged inputs, so its cache cannot affect policy KL.
        actor_bytes, critic_bytes = (RolloutKV.nbytes(bank, len(initial), initial.dtype)
                                     for bank in (model.actor, model.critic))
        reserve = 2 * 2**30
        if kv_budget.can_fit(critic_bytes + reserve):
            try:
                critic_kv = RolloutKV(model.critic, stream.critic_state)
                stream.kv_mib = critic_bytes / 2**20
                # Check again after the critic's real allocation, including
                # any differences between the estimated and allocated sizes.
                if kv_budget.can_fit(actor_bytes + reserve):
                    actor_kv = RolloutKV(model.actor, stream.state)
                    stream.kv_mib += actor_bytes / 2**20
            except torch.cuda.OutOfMemoryError:
                # Nothing advanced. Drop both caches if even the temporary
                # space required to initialize a projection wasn't available.
                actor_kv = critic_kv = None
                stream.kv_mib = 0.
            if critic_kv is None:
                torch.cuda.empty_cache()
    if stream.engine != "mujoco":
        stream.envs.faults = 0
    if stream.engine == "isaaclab":
        stream.envs.phase_timer = timer
    for tick in range(steps):
        if timer:
            timer.mark("other")
        obs = stream.obs
        target_step = _local_step(stream.prior_pose, obs["pose"])
        if model.fmn_toys:
            ids = torch.as_tensor(stream.fresh_ids, dtype=torch.long).to(device, non_blocking=True)
            mean, new_state, choice = model.sample_inplace(
                obs["proprio"], obs["command"], obs["depth"], obs["fresh"], stream.state, ids, kv=actor_kv,
                depth_age=getattr(stream.envs, "depth_age_ticks", None), query_geometry=obs.get("query_geometry"))
            v, stream.critic_state, critic_choice = online_value(
                model, obs, stream.critic_state, target_step, ids, kv=critic_kv)
        else:
            mean, new_state, choice = _sample_action(model, obs, stream.state, stream.fresh_ids)
        if compact:
            # Snapshot measured relief before the live bank is reset. It is
            # deterministic, never uses labels, and is shared by all PPO epochs.
            grid = new_state[:, -model.recorded_dim:] if model.spatial_toys else None
            camera.record(stream.fresh_ids, grid)
        dist = _distribution(model, mean)
        raw = dist.sample()
        # Keep the pre-clipping Gaussian variable for likelihood ratios.
        action = raw.clamp(-1, 1)
        if warmup:
            # Training labels only. Snapshot before a segment can end/reset.
            clean = ~stream.envs.state["dirty"]
        if timer:
            timer.mark("policy")
        if stream.engine != "mujoco":
            stream.envs.tick = tick
            # Preserve +/-inf through clipping so policy faults fail closed.
            rows, info, done, timeouts, fresh = stream.envs.step_torch(
                torch.where(torch.isfinite(raw), action, raw), stream.tracker)
            if timer:
                timer.mark("other" if stream.engine == "isaaclab" else "env")
            mask = info["done"]
            if not deadline and timeouts.any():
                ids = np.flatnonzero(timeouts)
                time_limits.append((tick, ids, _value(model, rows)[ids]))
            if done.any():
                rows = stream.envs.reset_done(done, stream.tracker.config)
                if timer:
                    timer.mark("reset")
            stream.obs = rows
        else:
            rows, rewards, terms, timeouts, infos = stream.envs.step(action.cpu().numpy())
            if timer:
                timer.mark("env")
            done = terms | timeouts
            stream.tracker.step(rewards, done, infos)
            if not deadline and timeouts.any():
                terminal = {k: rows[k][timeouts] for k in ("proprio", "command", "velocity", "height")}
                time_limits.append((tick, np.flatnonzero(timeouts), _value(model, _device_obs(terminal, device))))
            if done.any():
                reset = stream.envs.reset_done(done, dict(stream.tracker.config))
                for key in rows:
                    rows[key][done] = reset[key]
            mask = torch.from_numpy(done).to(device, non_blocking=True)
            info = dict(reward=rewards, timeout=timeouts, done=mask,
                        **{k: [i[k] for i in infos] for k in ("fall", "success", "gait_match", *route.KEYS)})
            if deadline:
                info.update({k: [i[k] for i in infos] for k in challenges.ROUTE_KEYS})
            if stream.tracker.config.get("stair_velocity"):
                info.update({k: [i[k] for i in infos] for k in stair_speed.KEYS})
            if stream.tracker.config.get("command_mode") == "waypoint":
                info.update({k: [i[k] for i in infos] for k in (*waypoint.KEYS, *waypoint.TIMEOUT_KEYS)})
            if stream.tracker.config.get("terrain") == "toys":
                info.update({k: [i[k] for i in infos] for k in challenges.TOY_KEYS})
            fresh = np.flatnonzero(rows["fresh"])
            if compact:
                images = rows.pop("depth")
            stream.obs = _device_obs(rows, device)
        data.append(dict(**obs, raw=raw, choice=choice, old_logp=dist.log_prob(raw).sum(-1),
                         target_step=target_step, **info))
        if warmup:
            data[-1].update(clean_start=clean, roll_mean=mean[:, :6:3])
        if model.fmn_toys:
            data[-1].update(value=v, critic_choice=critic_choice)
            if done.any():
                reset_ids = torch.from_numpy(np.flatnonzero(done)).to(device, non_blocking=True)
                new_state.index_fill_(0, reset_ids, 0.)
                stream.critic_state.index_fill_(0, reset_ids, 0.)
                if actor_kv is not None:
                    actor_kv.reset(reset_ids)
                if critic_kv is not None:
                    critic_kv.reset(reset_ids)
        if compact:
            data[-1].pop("depth")
            if stream.engine != "mujoco":
                camera.current = stream.obs["depth"]
            else:
                stream.obs["depth"] = camera.advance(images, fresh)
        stream.fresh_ids = fresh.tolist()
        if done.any():
            stream.state = new_state if model.fmn_toys else new_state.masked_fill_(mask[:, None], 0.)
            stream.prior_pose = torch.where(mask[:, None], stream.obs["pose"], obs["pose"])
        else:
            stream.state, stream.prior_pose = new_state, obs["pose"]
    if stream.engine == "isaaclab":
        stream.envs.phase_timer = None
    del actor_kv, critic_kv
    batch = {}
    for key, first in data[0].items():
        values = [row[key] for row in data]
        batch[key] = (torch.stack(values) if isinstance(first, torch.Tensor)
                      else torch.from_numpy(np.asarray(values)).to(device, non_blocking=True))
    del data, values, first
    if isinstance(stream.tracker, _ToyEpisodeTracker):
        stream.tracker.record_contacts(batch)
    if compact:
        batch["depth_frames"] = camera.result()
        if camera.relief is not None:
            measured = camera.relief[:len(batch["depth_frames"])]
            batch["relief_frames"] = measured[..., -model.relief_dim:]
            if model.foothold_memory:
                batch["foothold_frames"] = measured[..., -(model.foothold_dim+model.relief_dim):-model.relief_dim]
            if model.collision_probability:
                # Score the actual forecasts collected before this PPO update.
                # Only prior observations need to be replayed across epochs.
                start = model.risk_recorded_dim
                if warmup:
                    from . import first_hit
                    batch["risk_frames"] = measured[..., :start].unflatten(-1, (model.foothold_dim, 2))
                    batch["first_frames"] = measured[..., start+model.contact_dim:start+model.motion_dim]
                    batch["first_bin"] = first_hit.assignment(batch["raw"], batch.pop("roll_mean"))
                    batch["first_target"], batch["first_valid"] = first_hit.targets(
                        batch.pop("clean_start"), batch["toy_first_hit"],
                        batch["segment_done"] | batch["done"], batch["numeric_reset"])
                else:
                    pair = measured[..., :start].unflatten(-1, (2, model.foothold_dim, 2))
                    batch["risk_frames"], batch["risk_memory_frames"] = pair.unbind(-3)
                batch["contact_frames"] = measured[..., start:start+model.contact_dim]
                if model.dynamic_footholds:
                    start += model.motion_dim
                    tracks = measured[..., start:start+model.track_dim]
                    batch["track_frames"] = tracks[..., :-14]
                    batch["sweep_frames"] = tracks[..., -14:]
                if "limb_toy_touch" in batch:
                    from .collision_risk import contact_targets
                    if model.dynamic_footholds:
                        batch["first_limb_touch"] = batch["limb_toy_touch"] & batch["toy_first_hit"][..., None]
                    batch["contact_target"], batch["contact_valid"] = contact_targets(
                        batch.pop("limb_toy_touch"), batch["done"], batch["numeric_reset"])
    if model.fmn_toys:
        batch["critic_initial"] = critic_initial[None]
        # Do not write the next observation twice at a rollout boundary.
        final, _, _ = online_value(model, stream.obs, stream.critic_state,
                                   _local_step(stream.prior_pose, stream.obs["pose"]),
                                   stream.fresh_ids, peek=True)
    else:
        batch["value"] = _value(model, batch)
        final = _value(model, stream.obs)
    bootstrap = torch.cat((batch["value"][1:], final[None]))
    bootstrap.masked_fill_(batch["done"], 0.)
    for tick, ids, values in time_limits:
        bootstrap[tick, ids] = values
    batch["bootstrap"] = bootstrap
    estimate = advantages
    if stream.engine == "isaaclab" and model.fmn_toys and initial.is_cuda:
        from .lab_gae import lab_advantages
        estimate = lab_advantages
    gae = estimate(batch["reward"], batch["value"], bootstrap, batch["done"],
                   lam=model.gae_lambda if model.fmn_toys else .95)
    batch["returns"] = gae + batch["value"]
    batch["adv"] = (gae - gae.mean()) / gae.std(unbiased=False).clamp_min(1e-6)
    return initial, batch


def replay(model, initial, batch):
    """Unroll each environment in order. Keep pre-rollout history as constant keys."""
    state = initial.detach()
    records = []
    arrivals, resets = torch.stack((batch["fresh"], batch["done"])).cpu().numpy()
    for i, done in enumerate(batch["done"]):
        obs = {key: batch[key][i] for key in ("proprio", "command", "depth", "fresh")}
        mean, state, aux = _act(model, obs, state, batch["choice"][i],
                                 np.flatnonzero(arrivals[i]).tolist())
        records.append(dict(mean=mean, **aux))
        if resets[i].any():
            state = state.masked_fill(done[:, None], 0.)
    return {k: torch.stack([r[k] for r in records]) for k in records[0]}


def _integrate(pose, step):
    c, s = pose[:, 2].cos(), pose[:, 2].sin()
    dx, dy, da = step.unbind(-1)
    return pose + torch.stack((dx*c - dy*s, dx*s + dy*c, da), -1)


def odometer_loss(prediction, target, done, *, packed=False, schedule=None):
    # Re-anchor each replay segment. Pose integration uses each path's own heading.
    delta = ((prediction - target) / .01).square().mean()
    if packed:
        if schedule is not None:
            residual = schedule.actor_motion - schedule.critic_motion
        else:
            residual = integrated_steps(prediction, done) - integrated_steps(target, done)
        return delta + 10 * residual.square().mean()
    q = p = torch.zeros_like(target[0])
    errors = []
    for estimate, label, reset in zip(prediction, target, done):
        p, q = _integrate(p, estimate), _integrate(q, label)
        errors.append(p - q)
        p, q = p * ~reset[:, None], q * ~reset[:, None]
    return delta + 10 * torch.stack(errors).square().mean()


def toy_map_loss(pred, target, pose, fresh):
    """Balanced local relief on each fresh camera frame, in metres.

    The usual all-tick height loss still constrains absolute base height.
    Remove the common vertical error here, so raising the whole prediction
    cannot substitute for locating a toy. No new inputs to policy.act().
    """
    floor = .4 - pose[..., 2:3]
    occupied = target - floor > .0125  # halfway to the shortest 25 mm toy
    residual = pred - target
    relief = residual - residual.mean(-1, keepdim=True)
    err = F.smooth_l1_loss(relief, torch.zeros_like(relief), beta=.02, reduction="none")

    def group(mask):
        count = mask.sum(-1)
        return (err*mask).sum(-1)/count.clamp_min(1), (count > 0).float()

    toy, has_toy = group(occupied)
    free, has_free = group(~occupied)
    per_frame = (toy + free)/(has_toy + has_free)
    # Equal weight per trajectory, independent of microbatch splits and resets.
    loss = ((per_frame*fresh).sum(0)/fresh.sum(0).clamp_min(1)).mean()
    valid = fresh[..., None]
    found = (pred.detach() - floor > .0125) & valid
    actual = occupied & valid
    # Aggregate fractions before taking ratios across unequal microbatches.
    return loss, dict(toy_map_loss=loss, map_tp=(found & actual).float().mean(),
                      map_found=found.float().mean(), map_true=actual.float().mean(),
                      map_valid=fresh.float().mean())


def occupancy_loss(logits, height, pose, fresh, *, contrast=False):
    """Classify toy cells from h_k. Simulation labels are training targets only."""
    valid = fresh[..., None]
    occupied = (height - (.4 - pose[..., 2:3])) > .0125
    # Correct for the positive-class weight so the decision boundary at
    # unshifted logit 0 corresponds to a probability of one half.
    err = F.binary_cross_entropy_with_logits(logits + math.log(4.), occupied.float(), reduction="none")
    loss = (err * (1. + 3.*occupied)).mean(-1)
    loss = ((loss*fresh).sum(0) / fresh.sum(0).clamp_min(1)).mean()
    stats = {"toy_occ_loss": loss}
    spatial = []
    for zone, cells in (("near", slice(0, 54)), ("front", slice(54, 81))):
        pred = (logits[..., cells].detach() > 0) & valid
        target = occupied[..., cells] & valid
        for label, mask in (("tp", pred & target), ("pred", pred), ("target", target)):
            stats[f"occ_{zone}_{label}"] = mask.float().mean()
        if contrast:
            # A frame-wide bias or a constant per-zone prediction cannot
            # improve this term. Compare occupied vs free cells only in
            # mixed, fresh frames. Keep the original calibrated BCE above.
            x = logits[..., cells]
            x = x - x.mean(-1, keepdim=True)
            free = ~target & valid
            positives, negatives = target.sum(-1), free.sum(-1)
            mixed = (positives > 0) & (negatives > 0)
            score = .5 * ((F.softplus(-x)*target).sum(-1)/positives.clamp_min(1)
                          + (F.softplus(x)*free).sum(-1)/negatives.clamp_min(1))
            spatial.append(((score*mixed).sum(0)/mixed.sum(0).clamp_min(1)).mean())
    if contrast:
        stats["toy_occ_contrast"] = torch.stack(spatial).mean()
    return loss, stats


def clearance_loss(pred, labels, schedule):
    """Regress signed ground clearance in units of 6 cm from camera-rate h_k.

    Weight collision and near-miss candidates fourfold. Normalize within
    each frame, then across valid frames per lane, so resets and uneven PPO
    microbatches do not change how much each trajectory contributes.
    """
    valid = schedule.valid
    target = labels.detach()[schedule.frame_t, schedule.rows]
    target = torch.where(valid[..., None], target.clamp(-.06, .06), 0.)
    risk = target <= .01
    weight = 1. + 3.*risk
    err = F.smooth_l1_loss(pred, target/.06, beta=1./6, reduction="none")
    frame = (err * weight).sum(-1) / weight.sum(-1)
    loss = ((frame * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
    # Aggregate fractions over the fixed number of control ticks before
    # dividing. Padded frame counts can differ between microbatches.
    estimate = pred.detach().clamp(-1., 1.) * .06
    found = (estimate <= .01) & valid[..., None]
    risk = risk & valid[..., None]
    n = labels.numel()
    return loss, dict(clearance_loss=loss, clearance_tp=(found & risk).sum()/n,
                      clearance_pred=found.sum()/n, clearance_target=risk.sum()/n,
                      clearance_abs=((estimate-target).abs() * valid[..., None]).sum()/n,
                      clearance_valid=valid.sum() / labels.shape[:2].numel())


def _loss(model, initial, batch, *, frames=None, cuts=None):
    schedule = None
    if frames is None:
        out = replay(model, initial, batch)
    else:
        if model.fmn_toys:
            schedule = _frame_schedule(batch, frames, cuts=cuts)
        out = packed_replay(model, initial, batch, frames, cuts, schedule=schedule)
    dist = _distribution(model, out["mean"])
    logratio = dist.log_prob(batch["raw"]).sum(-1) - batch["old_logp"]
    ratio = logratio.exp()
    adv = batch["adv"]
    policy = -torch.minimum(ratio * adv, ratio.clamp(.9, 1.1) * adv).mean()
    values = (packed_value(model, batch, frames, schedule=schedule)
              if model.fmn_toys else _value(model, batch))
    critic = .5 * F.mse_loss(values, batch["returns"])
    height = F.smooth_l1_loss(out["height"], batch["height"], beta=.05)
    velocity = F.mse_loss(out["velocity"], batch["velocity"][..., :2])
    still = (batch["velocity"][..., :2].norm(dim=-1) < .05).float()
    stationary = F.binary_cross_entropy_with_logits(out["stationary"], still)
    odo = odometer_loss(out["step"], batch["target_step"], batch["done"], packed=frames is not None,
                        schedule=schedule)
    entropy = dist.entropy().sum(-1).mean()
    loss = policy + critic + 2 * height + velocity + .1 * stationary + odo - .002 * entropy
    stats = dict(loss=loss, policy=policy, critic=critic, height_loss=height, velocity_loss=velocity,
                 odometer_loss=odo, standing_loss=stationary, approx_kl=(ratio-1-logratio).mean(),
                 clip_fraction=((ratio - 1).abs() > .1).float().mean(), entropy=entropy)
    if "toy_events" in batch:
        aux, metrics = toy_map_loss(out["height"], batch["height"], batch["pose"], batch["fresh"])
        loss = loss + 6.*aux
        stats.update(metrics, loss=loss)
    if model.fmn_toys:
        occ, metrics = occupancy_loss(out["toy_logits"], batch["height"], batch["pose"], batch["fresh"],
                                      contrast=model.walk_reward_v3)
        loss = loss + .2*occ
        if model.walk_reward_v3:
            loss = loss + .1*metrics["toy_occ_contrast"]
        stats.update(metrics, loss=loss)
        if model.precision_walk:
            clearance, metrics = clearance_loss(out["clearance_frames"], batch["clearance"], schedule)
            loss = loss + .1*clearance
            stats.update(metrics, loss=loss)
            if model.collision_probability:
                from . import collision_risk
                labels = batch["clearance"][schedule.frame_t, schedule.rows]
                nll = collision_risk.loss(out["risk_logits"], schedule.valid, labels)
                loss = loss + collision_risk.COLLISION_METADATA["collision_loss_weight"]*nll
                idx = schedule.frame_t, schedule.rows
                valid = schedule.valid & batch["contact_valid"][idx]
                motion = out["motion_logits"]
                if model.dynamic_footholds:
                    motion, sweep = motion.split((model.motion_dim, 14), dim=-1)
                    if model.risk_warmup:
                        from . import first_hit
                        motion, first = motion.split((model.contact_dim, model.first_risk_dim), dim=-1)
                        first_loss = first_hit.loss(first, batch, schedule)
                        loss = loss + .1*first_loss
                        stats["first200_loss"] = first_loss
                    # Geometric sweep, including inter-sample motion. These
                    # labels exist even when the rollout ends on this frame.
                    target = batch["sweep_clearance"][idx] < .01
                    sweep_loss = collision_risk.contact_loss(sweep, schedule.valid, target)
                    loss = loss + .10*sweep_loss
                    stats["wheel_sweep_loss"] = sweep_loss
                ce = collision_risk.contact_loss(motion, valid, batch["contact_target"][idx])
                loss = loss + collision_risk.COLLISION_METADATA["contact_loss_weight"]*ce
                stats.update(collision_loss=nll, contact200_loss=ce, loss=loss)
                if getattr(model, "risk_field_v7", False) and "risk_field_logits" in out:
                    from .risk_field_v7 import risk_field_v7_loss
                    rf_loss, rf_brier = risk_field_v7_loss(
                        out["risk_field_logits"], batch["height"], batch["pose"][..., 2:3]
                    )
                    loss = loss + 0.25 * rf_loss
                    stats.update(risk_field_loss=rf_loss, risk_field_brier=rf_brier, loss=loss)
    return loss, {k: v.detach() for k, v in stats.items()}


# Diagnostics stay in the rollout and are reduced once after PPO. toy_events
# selects the toy map objective. It is not a policy input.
_REPLAY_KEYS = ("fresh", "done", "proprio", "command", "height", "velocity", "pose",
                "target_step", "depth_frames", "relief_frames", "foothold_frames", "risk_memory_frames",
                "track_frames", "sweep_clearance", "contact_target", "contact_valid", "depth", "choice", "critic_choice",
                "first_bin", "first_target", "first_valid",
                "critic_initial", "raw", "adv", "returns", "old_logp", "toy_events", "clearance")


def _backward_minibatch(model, initial, replay_data, start, size, width, order, indices, arrivals, done):
    """Accumulate complete sequences. All results are local until the whole minibatch fits."""
    sums = None
    for lo in range(start, start + size, width):
        part = slice(lo, min(lo + width, start + size))
        host = order[part] if order is not None else part
        rows = indices[part] if indices is not None else part
        frames = max(1, int(arrivals[host].max())) if arrivals is not None else None
        boundaries = done[:-1, host] if done is not None else None
        cuts = (np.flatnonzero(boundaries.any(axis=1)) + 1).tolist() if boundaries is not None else None
        if indices is None:
            state = initial[rows]
            data = {k: v[:, rows] for k, v in replay_data.items()}
        else:
            state = initial.index_select(0, rows)
            data = {}
            for key, value in replay_data.items():
                if key == "critic_initial":
                    data[key] = value[0].index_select(0, rows)[None]
                else:
                    if key in ("depth_frames", "relief_frames", "foothold_frames", "risk_memory_frames", "track_frames"):
                        value = value[:frames]
                    data[key] = value[:, rows]
        if model.fmn_toys and state.is_cuda:
            data["_boundaries"] = boundaries
        loss, metrics = _loss(model, state, data, frames=frames, cuts=cuts)
        weight = (part.stop - part.start) / size
        (weight * loss).backward()
        # A single vector accumulation instead of two kernels per scalar.
        values = torch.stack(tuple(metrics.values()))
        if sums is None:
            sums = values * weight
        else:
            sums.add_(values, alpha=weight)
        del state, data, loss
    return tuple(metrics), sums


@torch.no_grad()
def _clip_if_accepted(groups, kl, target_kl, max_norm):
    """One host check for KL and all group norms. Do not mutate rejected gradients."""
    norms = []
    for group in groups:
        grads = [p.grad for p in group["params"] if p.grad is not None]
        norms.append(torch.nn.utils.get_total_norm(grads) if grads else kl.new_zeros(()))
    actual_kl, *values = torch.stack([kl, *norms]).cpu().tolist()
    if target_kl and not actual_kl <= target_kl:
        return False
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError("Non-finite PPO gradient norm before optimizer step")
    for group, norm in zip(groups, norms):
        torch.nn.utils.clip_grads_with_norm_(group["params"], max_norm, norm)
    return True


def update(model, optimizer, initial, batch, epochs, batch_envs=None, *, packed=False, minibatches=1,
           target_kl=0., auto_batch_envs=False):
    """One optimizer step per minibatch. Microbatches keep complete trajectories."""
    if model.fmn_toys and not packed:
        raise ValueError("FMN toys needs packed replay")
    count = len(initial)
    if minibatches < 1 or count % minibatches:
        raise ValueError("minibatches must be a positive divisor of the environment count")
    size = count // minibatches
    width = min(batch_envs or size, size)
    replay_data = {k: batch[k] for k in _REPLAY_KEYS if k in batch}
    arrivals = done = order = indices = None
    if packed:
        fresh, done = torch.stack((batch["fresh"], batch["done"])).cpu().numpy()
        arrivals = fresh.sum(0)
    applied = retries = microbatches = 0
    stopped = False
    totals = None
    for _ in range(epochs):
        if minibatches > 1:
            shuffle = torch.randperm(count, device="cpu")
            order = shuffle.numpy()
            indices = shuffle.to(initial.device, non_blocking=True)
        for start in range(0, count, size):
            while True:
                optimizer.zero_grad(set_to_none=True)
                try:
                    keys, sums = _backward_minibatch(
                        model, initial, replay_data, start, size, width, order, indices, arrivals, done)
                    break
                except torch.cuda.OutOfMemoryError:
                    if not auto_batch_envs or width == 1:
                        raise
                # Leave the exception scope to release its traceback. Discard
                # the entire partial gradient, never redo an Adam step or shuffle.
                optimizer.zero_grad(set_to_none=True)
                model.actor.aux_terrain_prediction = None
                model.actor.aux_odometry_prediction = None
                model.actor.aux_stationary_logit = None
                torch.cuda.empty_cache()
                width //= 2
                retries += 1
            microbatches += math.ceil(size / width)
            totals = sums.clone() if totals is None else totals.add_(sums)
            kl = sums[keys.index("approx_kl")]
            if applied == 0:
                first_kl = kl
            # Clip each optimizer group independently, including the optional
            # spatial heads. A KL rejection still cancels the entire minibatch.
            if model.fmn_toys and kl.is_cuda and hasattr(torch.nn.utils, "clip_grads_with_norm_"):
                accepted = _clip_if_accepted(optimizer.param_groups, kl, target_kl, 3.)
            else:
                accepted = not target_kl or kl.item() <= target_kl
                if accepted:
                    for group in optimizer.param_groups:
                        torch.nn.utils.clip_grad_norm_(group["params"], 3. if model.fmn_toys else 1.,
                                                      error_if_nonfinite=True)
            if not accepted:
                optimizer.zero_grad(set_to_none=True)
                stopped = True
                break
            optimizer.step()
            applied += 1
        if stopped:
            break
    stats = dict(zip(keys, (totals / (applied + int(stopped))).unbind()))
    if model.fmn_toys:
        stats.update(batch_envs_used=kl.new_tensor(width), batch_retries=kl.new_tensor(retries),
                     ppo_microbatches=kl.new_tensor(microbatches))
        stats.update(first_minibatch_kl=first_kl, ppo_planned_steps=kl.new_tensor(epochs * minibatches),
                     actor_lr=kl.new_tensor(optimizer.param_groups[0]["lr"]))
        if getattr(model, "spatial_toys", False):
            stats["aux_head_lr"] = kl.new_tensor(optimizer.param_groups[-1]["lr"])
    if target_kl or model.fmn_toys:
        stats.update(ppo_steps=kl.new_tensor(applied), kl_stop=kl.new_tensor(int(stopped)),
                     last_minibatch_kl=kl)
    for key in (*route.KEYS, "numeric_reset", "epa_reset"):
        if key in batch and key != "outside":
            stats[key] = batch[key].mean() if key == "abs_y" else batch[key].sum()
    if "gate_reward" in batch:
        stats.update(mean_abs_target_vx=batch["target_vx_abs"].float().mean(),
                     mean_abs_measured_vx=batch["measured_vx_abs"].float().mean(),
                     peak_target_vx=batch["target_vx_abs"].max(),
                     gates_paid=(batch["gate_reward"] > 0).sum())
        if model.fmn_toys:
            fast = batch["target_vx_abs"] > .5
            n = fast.sum()
            stats.update(fast_cmd_fraction=fast.float().mean(), fast_cmd_steps=n,
                         fast_target_abs_vx=(fast * batch["target_vx_abs"]).sum() / n.clamp_min(1),
                         fast_measured_abs_vx=(fast * batch["measured_vx_abs"]).sum() / n.clamp_min(1))
    if "vx_mae" in batch:
        stats.update({k: batch[k].float().mean() for k in stair_speed.KEYS})
        for i, name in enumerate(("vx", "vy", "wz")):
            stats["mean_abs_cmd_" + name] = batch["command"][..., i].abs().mean()
    if "waypoint_hit" in batch:
        stats.update({k: batch[k].sum() for k in waypoint.TIMEOUT_KEYS if k in batch})
        hits = batch["waypoint_hit"].sum()
        stats.update(waypoint_hits=hits, waypoint_switches=batch["waypoint_switch"].sum(),
                     mean_waypoint_hit_error_m=(batch["waypoint_error_m"] * batch["waypoint_hit"]).sum()
                     / hits.clamp_min(1))
    if "foothold_frames" in batch and "clearance" in batch:
        from .foothold_memory import diagnostics
        schedule = _frame_schedule(batch, len(batch["foothold_frames"]), cuts=[])
        labels = batch["clearance"][schedule.frame_t, schedule.rows]
        stats.update(diagnostics(batch["foothold_frames"].transpose(0, 1), schedule.valid, labels))
        if model.collision_probability:
            from . import risk_metrics
            stats.update(risk_metrics.diagnostics(batch["risk_frames"].transpose(0, 1), schedule.valid, labels))
            if model.risk_warmup:
                from . import first_hit
                stats.update(first_hit.diagnostics(batch, schedule))
            else:
                prior = batch["risk_memory_frames"].transpose(0, 1)
                available = (prior[..., 0] >= 0.) & schedule.valid[..., None] & labels.isfinite()
                stats["risk_memory_known"] = available.sum()
                stats["risk_memory_coverage"] = available.sum() / stats["collision_candidates"].clamp_min(1)
                err = prior[..., 0] - (labels <= 0.).float()
                stats["risk_memory_error_sum"] = torch.where(available, err.square(), 0.).sum()
                stats["risk_memory_brier"] = stats["risk_memory_error_sum"] / available.sum().clamp_min(1)
            idx = schedule.frame_t, schedule.rows
            if model.dynamic_footholds:
                stats.update(risk_metrics.dynamic_diagnostics(batch, schedule, model.foot_centres))
            stats.update(risk_metrics.contact_diagnostics(batch["contact_frames"].transpose(0, 1),
                         schedule.valid & batch["contact_valid"][idx], batch["contact_target"][idx]))
    if "relief_frames" in batch:
        # Sensor-only 20 mm detections vs delivery-time labels. Keep separate
        # from the learned occupancy head, including during zero predictions.
        live = batch["fresh"].bool()
        slot = (live.long().cumsum(0)-1).clamp_min(0)
        measured = batch["relief_frames"][slot, torch.arange(count, device=slot.device)] > .5
        measured &= live[..., None]
        labels = batch["height"][..., 54:] - (.4-batch["pose"][..., 2:3])
        target = (labels > .0125) & live[..., None]
        matched = (target & measured).sum()
        stats.update(tof_relief_active_rate=measured.sum()/(27*live.sum()).clamp_min(1),
                     tof_relief_precision=matched/measured.sum().clamp_min(1),
                     tof_relief_recall=matched/target.sum().clamp_min(1))
    if model.fmn_toys:
        for zone in ("near", "front"):
            tp = stats.pop(f"occ_{zone}_tp")
            for key, metric in (("pred", "precision"), ("target", "recall")):
                denom = stats.pop(f"occ_{zone}_{key}")
                stats[f"toy_occ_{zone}_{metric}"] = tp / denom.clamp_min(1.e-9)
                if "map_valid" in stats:
                    name = "pred" if key == "pred" else "positive"
                    stats[f"toy_occ_{zone}_{name}_rate"] = denom / stats["map_valid"].clamp_min(1.e-9)
    if "toy_events" in batch:
        tp, actual = stats.pop("map_tp"), stats.pop("map_true")
        stats.update(toy_map_precision=tp/stats.pop("map_found").clamp_min(1.e-9),
                     toy_map_recall=tp/actual.clamp_min(1.e-9),
                     toy_map_positive_rate=actual/stats.pop("map_valid").clamp_min(1.e-9))
        stats.update({k: batch[k].float().mean() for k in challenges.TOY_REWARD_KEYS})
        # A rollout includes unfinished episodes. Count only the first
        # transition to a dirty trip and attribute it to that tick's stage.
        first = batch["toy_first_hit"].bool()
        back = batch["toy_back_events"] > 0
        stats.update(toy_first_hits=first.sum(), toy_first_back_hits=(first & back).sum(),
                     toy_first_out_wait_hits=(first & ~back).sum(),
                     toy_events=batch["toy_events"].sum(), toy_back_events=batch["toy_back_events"].sum(),
                     toy_out_wait_events=(batch["toy_events"] - batch["toy_back_events"]).sum(),
                     toy_peak_n=batch["toy_peak_n"].max(), arrivals=batch["arrived"].sum(),
                     gentle_arrivals=batch["gentle"].sum())
    stats.update(reward=batch["reward"].mean(), gait_match=batch["gait_match"].float().mean(),
                 episodes=batch["done"].sum(), successes=batch["success"].sum(), falls=batch["fall"].sum(),
                 outside=batch["outside"].sum(), timeouts=batch["timeout"].sum(),
                 camera_frames=batch["fresh"].sum())
    if model.precision_walk:
        # A completed segment is a curriculum sample. Only real resets
        # terminate GAE and clear the actor and critic banks.
        segments = batch["segment_done"].sum()
        stats.update(walk_resets=stats["episodes"], episodes=segments, segments=segments,
                     mean_target_speed_mps=batch["target_speed_mps"].mean(),
                     mean_measured_speed_mps=batch["measured_speed_mps"].mean(),
                     goal_outside_fov_rate=batch["goal_outside_fov"].float().mean(),
                     clean_distance_m=batch["clean_distance_m"].mean())
        for key in ("front_landings", "front_unsafe", "rear_hits", "distance_m"):
            stats[key] = batch[key].sum()
        if model.walk_reward_v3:
            for key in ("first_front", "first_rear", "first_body"):
                stats[key] = batch[key].sum()
            for key in ("uwb_age_ms", "uwb_error_mm", "toy_clean_progress"):
                stats[key] = batch[key].mean()
        if "toy_adjustment" in batch:
            for key in ("toy_adjustment", "toy_rush_cost", "toy_shuffle_cost"):
                stats[key] = batch[key].mean()
            for key in ("practice_segments", "practice_wins", "return_segments", "return_wins"):
                stats[key] = batch[key].sum()
        if "return_steps" in batch:
            for key in ("return_steps", "return_vx_sum", "return_target_vx_sum", "return_dirty_arrivals",
                        "return_timeouts", "return_falls", "return_outside"):
                stats[key] = batch[key].sum()
            stats["toy_wheel_sweep_bonus"] = batch["toy_wheel_sweep_bonus"].mean()
        if "blind_segment" in batch:
            blind, wins = batch["blind_segment"].sum(), batch["blind_success"].sum()
            stats.update(out_of_fov_segments=blind, out_of_fov_wins=wins,
                         in_fov_segments=segments-blind, in_fov_wins=stats["successes"]-wins)
        tp = stats.pop("clearance_tp")
        stats.update(clearance_risk_precision=tp/stats.pop("clearance_pred").clamp_min(1.e-9),
                     clearance_risk_recall=tp/stats.pop("clearance_target").clamp_min(1.e-9),
                     clearance_mae_mm=1000.*stats.pop("clearance_abs")/stats.pop("clearance_valid").clamp_min(1.e-9),
                     front_unsafe_per_100=100.*stats["front_unsafe"]/stats["front_landings"].clamp_min(1),
                     rear_hits_per_10m=torch.where(stats["distance_m"] > 0,
                                                   10.*stats["rear_hits"]/stats["distance_m"].clamp_min(1.e-9), 0.))
    return dict(zip(stats, torch.stack([v.float() for v in stats.values()]).cpu().tolist()))


def adapt_actor_lr(optimizer, metrics, target_kl, base_lr):
    """Adapt only the actor. The critic, GRU and separate spatial heads keep their own rates."""
    group = optimizer.param_groups[0]
    lr = group["lr"]
    # A rejection before the first step is a rollout/replay disagreement.
    # Decreasing the learning rate cannot repair that disagreement.
    if metrics["ppo_steps"] > 0:
        kl = max(metrics["approx_kl"], metrics["last_minibatch_kl"])
        if metrics["kl_stop"]:
            lr *= max(.35, min(.8, .8 * math.sqrt(target_kl / max(kl, 1.e-12))))
        elif kl < .35 * target_kl:
            lr *= 1.05
        elif kl > .90 * target_kl:
            lr *= .95
        group["lr"] = max(.01 * base_lr, min(base_lr, lr))
    return group["lr"]


# Keep the supervised decoders at a fixed learning rate. V6 uses their
# detached forecasts in a separate PPO-trained, KL-limited embedding.
SPATIAL_HEAD_LR = 1.e-3


def make_optimizer(model, lr, *, fused=None):
    groups = {"actor": [], "critic": [], "odo": []}
    # Preserve the historical group order and parameter order for existing
    # checkpoints. The shared visual backbone stays under the PPO KL guard.
    if getattr(model, "spatial_toys", False):
        groups["spatial"] = []
    for name, param in model.named_parameters():
        key = "critic" if name.startswith("critic.") else "odo" if name.startswith("actor.odo_") else "actor"
        if "spatial" in groups and name.startswith(("toy_occ.", "toy_clearance.", "risk_head.", "risk_field_head.")):
            key = "spatial"
        groups[key].append(param)
    specs = [{"params": params, "lr": SPATIAL_HEAD_LR if name == "spatial" else lr}
             for name, params in groups.items()]
    return torch.optim.Adam(specs, lr=lr, fused=fused)


if __name__ == "__main__":
    from .runner import main
    main()
