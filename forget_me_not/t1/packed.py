"""Batched recurrent replay for T1, following the upstream JAX _sequence_selection.

The rollout still uses the online actor and records slot replacements. During
PPO those choices are frozen. This permits a causal, parallel attention pass
over new camera frames, projecting each old key/value just once per layer.
"""
import numpy as np
import torch

from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import (
    age_rel_features_torch, pose_features_torch,
)


def _episode_gru(x, h, weights, training, boundaries):
    """Run all episodes, including the mirrored lanes, in one unpadded GRU.

    boundaries is done[:-1] already on the host. Split AFTER terminal ticks.
    Only the first segment of each lane inherits its rollout-boundary state.
    """
    ticks, lanes, _ = x.shape
    n = lanes // 2
    resets, ids = np.nonzero(boundaries)
    # Source rows for each segment in x.view(time * lanes, features).
    start = np.r_[np.zeros(n, np.int64), resets + 1]
    lane = np.r_[np.arange(n), ids]
    by_lane = np.lexsort((start, lane))
    end = np.full(len(start), ticks, dtype=np.int64)
    prev, following = by_lane[:-1], by_lane[1:]
    end[prev] = np.where(lane[prev] == lane[following], start[following], ticks)
    length = end - start
    order = np.argsort(-length, kind="stable")
    # Construct exactly ticks * n gather indices, even on reset storms.
    sizes = np.cumsum(np.bincount(length)[::-1])[::-1][1:].copy()
    time = np.repeat(np.arange(len(sizes)), sizes)
    segment = order[np.arange(ticks*n) - (np.cumsum(sizes)-sizes)[time]]
    flat = (start[segment] + time) * lanes + lane[segment]
    pairs = np.stack((flat, flat+n), axis=1).ravel()
    inverse = np.empty_like(pairs)
    inverse[pairs] = np.arange(len(pairs))
    first = np.stack((lane[order], lane[order]+n), axis=1)
    first[start[order] != 0] = lanes
    mapping = torch.from_numpy(np.concatenate((pairs, inverse, first.ravel()))).to(x.device, non_blocking=True)
    take, restore, source = mapping.split([ticks*lanes, ticks*lanes, first.size])
    padded = torch.cat((h, h.new_zeros(1, h.shape[1])))
    y, _ = torch.gru(x.flatten(0, 1).index_select(0, take), torch.from_numpy(2*sizes),
                     padded.index_select(0, source)[None], weights, True, 1, 0., training, False)
    return y.index_select(0, restore).view(ticks, lanes, -1)


def odometer_steps(a, p, init_odo, done, cuts=None, *, boundaries=None):
    """Return predicted local [dx, dy, dyaw] for [time, env, 44] scaled observations.

    The T1 action head masks the integrated pose. Replay needs only increments,
    with the first increment after each reset zero. Keep gradients within each
    episode, sharing the actor's existing GRU weights between the two views.
    """
    width = a.odometer_hidden_dim
    h = torch.cat(init_odo[:, :2*width].chunk(2, -1), dim=0)
    # Batch both reflections and all control ticks for the input projections.
    x = a.odo_encoder(torch.cat((p, a.mirror_observation(p)), dim=1))
    keep = (~done[:-1]).unsqueeze(-1)
    keep_both = torch.cat((keep, keep), dim=1)
    # The upstream gate order is PyTorch's reset/update/candidate. Share the
    # original parameters so checkpoints and optimizer state are unchanged.
    # Only the candidate has a recurrent bias. Fused GRU calls span all ticks
    # between resets. At a boundary reset only the environments that ended.
    recurrent_bias = torch.nn.functional.pad(a.odo_gru_candidate_bias, (2 * width, 0))
    weights = [a.odo_gru_input.weight, a.odo_gru_recurrent.weight,
               a.odo_gru_input.bias, recurrent_bias]
    if cuts is None:
        cuts = (np.flatnonzero(done[:-1].cpu().numpy().any(axis=1)) + 1).tolist()
    if boundaries is not None and len(cuts) >= 3:
        # Large microbatches often contain resets on many different ticks.
        # One packed call avoids reloading recurrent weights at every cut.
        hidden = _episode_gru(x, h, weights, a.training, boundaries)
    else:
        h = h[None]
        trajectory = []
        start = 0
        for stop in (*cuts, len(p)):
            if start:
                h = h * keep_both[start - 1]
            output, h = torch.gru(x[start:stop], h, weights, True, 1, 0., a.training, False, False)
            trajectory.append(output)
            start = stop

        hidden = trajectory[0] if len(trajectory) == 1 else torch.cat(trajectory)
    raw = a.odometer_increment_scale * a.odo_head(hidden)[..., :3]
    # Scalars avoid Python-tuple-to-device transfers inside the recurrent loop.
    dx, dy, yaw = (b * torch.tanh(v / b) for v, b in zip(raw.unbind(-1), a.odometer_step_bounds[:3]))
    x, mx = dx.chunk(2, 1)
    y, my = dy.chunk(2, 1)
    z, mz = yaw.chunk(2, 1)
    started = torch.cat((init_odo[None, :, -1:], keep), dim=0)
    return started * (0.5 * torch.stack((x + mx, y - my, z - mz), dim=-1))


def _reset_origin(done, t):
    # For tick i subtract the prefix ending at the most recent done strictly before i.
    stop = torch.where(done, t + 1, 0).cummax(0).values
    return torch.cat((torch.zeros_like(stop[:1]), stop[:-1]))


def integrated_steps(step, done):
    """Exclusive reset at done, matching a running SE(2) sum inclusive of this tick."""
    times = torch.arange(len(done), device=done.device)[:, None]
    return _integrate(step, _reset_origin(done, times))


def _integrate(step, origin):
    def segmented_sum(x):
        prefix = x.cumsum(0)
        if origin is None:
            return prefix
        baseline = torch.cat((torch.zeros_like(prefix[:1]), prefix))
        return prefix - baseline.gather(0, origin)

    dx, dy, yaw = step.unbind(-1)
    heading = segmented_sum(yaw)
    prior = heading - yaw
    c, s = prior.cos(), prior.sin()
    return torch.stack((segmented_sum(c*dx - s*dy), segmented_sum(s*dx + c*dy), heading), -1)


def _metadata(a, mem, flags, schedule, choices, motion):
    """All camera queries see exactly the keys retained before their own update."""
    frame_t, valid, rows = schedule.frame_t, schedule.valid, schedule.rows
    count, frames = frame_t.shape
    size, long = a.memory_length, a.long_term_length
    dev = mem.device
    j = torch.arange(frames, device=dev)[None, :]
    keys = torch.arange(size + frames, device=dev)
    key_ok = torch.cat((flags > .5, valid), 1)
    # Query j sees the preceding 40 plus itself. Its selection can replace
    # a long-term slot with key long+j, but only *after* this query.
    recent = (keys >= long + j[..., None]) & (keys <= size + j[..., None])
    initial = keys[:long].expand(count, 1, long)
    replace = choices[frame_t, rows] & valid[..., None]
    writes = torch.where(replace, long + j[..., None], -1)
    slots = torch.cat((initial, writes[:, :-1]), 1).cummax(1).values
    visible = recent.expand(count, -1, -1).scatter(2, slots, True)
    if schedule.frame_ep is not None:
        ep = schedule.frame_ep
        key_ep = torch.cat((ep.new_zeros((count, size)), ep), 1)
        visible = visible & (ep[..., None] == key_ep[:, None])
    visible = visible & key_ok[:, None]

    # All keys left over from previous episodes are masked. A shared clock
    # offset per new episode cancels in pairwise ages, including after reset.
    _, n, tau, _ = a._split_selection(mem)
    query_number = n.round().long()[:, None] + 1 + j
    key_number = torch.cat((tau.round().long(), query_number), 1)
    age = (query_number[..., None] - key_number[:, None]).clamp_min(0)

    query_pose = motion[frame_t, rows]
    key_pose = torch.cat((a._split_pose(mem).transpose(1, 2), query_pose), 1)
    x, y, yaw = (key_pose[:, None] - query_pose[:, :, None]).unbind(-1)
    angle = query_pose[..., 2:3]
    c, s = angle.cos(), angle.sin()
    poses = pose_features_torch(c*x + s*y, c*y - s*x, yaw, a.pose_tag)
    return age, visible, poses


def packed_replay(model, initial, batch, frames=None, cuts=None, *, schedule=None):
    """Jointly evaluate all new tokens, holding the readout between arrivals."""
    a = model.actor
    if not (a.odometer_policy_input and a.odometer_mirror and a.odometer_head_mask and a.age_rel and
            a.selection == "attention_score" and a.pose_code == "logit+read" and not a.age_head):
        raise ValueError("Packed T1 replay requires the T1 small or paper actor configuration")
    # Live V5 states also have a packed patch bank between GRU and vision.
    # PPO snapshots can omit that bank because the exact queries are recorded.
    memory, odo = initial.detach()[:, :a.state_dim].split(
        (a.state_dim - a.odometer_side_state_dim, a.odometer_side_state_dim), -1)
    vision = initial.detach()[:, -model.depth_dim:]
    done = batch["done"]
    steps, count = done.shape
    p = batch["proprio"] * model.scale
    increment = odometer_steps(a, p, odo, done, cuts, boundaries=batch.get("_boundaries"))

    if schedule is None:
        schedule = _frame_schedule(batch, frames, cuts=cuts)
        motion = schedule.integrate(increment.detach())
    else:
        # Only the odometer loss backpropagates through pose integration.
        schedule.actor_motion = schedule.integrate(increment)
        motion = schedule.actor_motion.detach()
    frames = schedule.frame_t.shape[1]
    if "depth_frames" in batch:
        image = batch["depth_frames"][:frames].transpose(0, 1)
    else:
        image = batch["depth"][schedule.frame_t, schedule.rows]
    image = image.flatten(2)
    relief = batch.get("relief_frames")
    if relief is not None:
        relief = relief[:frames].transpose(0, 1)
    feet = batch.get("foothold_frames")
    if feet is not None:
        feet = feet[:frames].transpose(0, 1)
    latent = model.visual_features(image, relief, feet)
    encoded_command = model.encode_command(batch["command"])
    if model.collision_probability:
        prior = None
        if not model.risk_warmup:
            if "risk_memory_frames" not in batch:
                raise ValueError("V6 replay requires recorded risk memory")
            prior = batch["risk_memory_frames"][:frames].transpose(0, 1)
        local = torch.cat((p, encoded_command), -1)[schedule.frame_t, schedule.rows]
        tracks = batch.get("track_frames")
        if tracks is not None:
            tracks = tracks[:frames].transpose(0, 1)
        latent, risk_logits, motion_logits = model.risk_features(latent, feet, prior, local, tracks)
    held_features = schedule.hold(model.policy_vision(vision), model.policy_vision(latent))
    features = torch.cat((p, encoded_command, held_features), -1)
    readout = _memory_readout(a, memory, model.memory_inputs(features), schedule, batch["choice"], motion)
    hidden = a._head_input(readout, a.residual_encoder(features))
    # The T1 head explicitly masks the integrated odometry estimate.
    head = torch.cat((hidden, hidden.new_zeros(steps, count, a.odometer_width)), -1)
    out = dict(mean=a.module(head), height=a.aux_terrain_prediction,
               velocity=a.aux_odometry_prediction, stationary=a.aux_stationary_logit,
               step=increment, choice=batch["choice"])
    if model.collision_probability:
        out["risk_logits"] = risk_logits
        out["motion_logits"] = motion_logits
    if model.fmn_toys:
        # Supervise h_k alone, never the 50 Hz bypass or the privileged critic.
        memory_features = a._memory_features(readout
        if getattr(model, "risk_field_v7", False):
            from .risk_field_v7 import anisotropic_dilate_and_sample_12d
            rf_logits = model.risk_field_head(memory_features)
            out["risk_field_logits"] = rf_logits
            out["mean"] = out["mean"] + model.risk_field_residual(anisotropic_dilate_and_sample_12d(rf_logits)))
        out["toy_logits"] = model.toy_occ(memory_features)
        if model.precision_walk:
            # Keep the 196-wide prediction at camera rate. Padded slots for
            # asynchronous lanes are masked by schedule.valid in the loss.
            h = memory_features[schedule.frame_t, schedule.rows]
            out["clearance_frames"] = model.toy_clearance(h)
    return out


def _memory_readout(a, memory, features, schedule, choices, motion):
    """Read a single FMN bank. Actor and critic never share inputs, weights or slot choices."""
    cache, flags, held, _ = a._unpack(memory[None])
    h = a.embedding(a.memory_encoder(features[schedule.frame_t, schedule.rows]))
    age, mask, poses = _metadata(a, memory, flags, schedule, choices, motion)
    codes = a.age_codes(age)
    if a.age_rel:
        lifetime = a.learned_age_offset(torch.cat((cache[:, 0], h), 1))
        rel = age_rel_features_torch(age, lifetime[:, None], a.age_rel_seconds, a.recent_length)
    for layer, block in enumerate(a.layers):
        h, _ = a._selection_block(
            block, h, cache[:, layer], a.relative_table, codes, mask, None,
            pose=(poses, a.pose_proj[layer], a.pose_bias[layer], a.pose_read[layer]),
            rel=(rel, a.age_rel_map[layer]) if a.age_rel else None,
        )
    return schedule.hold(held, a.down_projection(a.final_norm(h)))


def packed_value(model, batch, frames=None, *, schedule=None):
    """Replay the training-only value function using true *past* body increments."""
    from .fmn_value import features
    c = model.critic
    if schedule is None:
        schedule = _frame_schedule(batch, frames)
    schedule.critic_motion = schedule.integrate(batch["target_step"])
    x = features(c, batch["proprio"] * model.scale, model.encode_command(batch["command"]),
                 batch["height"], batch["velocity"])
    h = _memory_readout(c, batch["critic_initial"][0].detach(), x, schedule,
                        batch["critic_choice"], schedule.critic_motion.detach())
    return c.module(c._head_input(h, c.residual_encoder(x))).squeeze(-1)


class _FrameSchedule:
    """One microbatch's camera ticks, held readout indices and exclusive resets."""

    def __init__(self, frame_t, valid, rows, frame_ep, origin, index, reuse):
        self.frame_t, self.valid, self.rows = frame_t, valid, rows
        self.frame_ep, self.origin = frame_ep, origin
        # Flatten the camera table once for all three gathers (depth, actor,
        # critic). Slot zero within each environment holds its initial state.
        self.index = (rows.T * (frame_t.shape[1] + 1) + index).flatten()
        self.reuse = reuse
        self.actor_motion = self.critic_motion = None

    def integrate(self, step):
        return _integrate(step, self.origin)

    def hold(self, start, values):
        table = torch.cat((start[:, None], values), 1).flatten(0, 1)
        held = table.index_select(0, self.index).view(-1, *start.shape)
        return held if self.reuse is None else held * self.reuse


def _frame_schedule(batch, frames, *, cuts=None):
    fresh, done = batch["fresh"], batch["done"]
    steps, count = fresh.shape
    # Use real arrivals. Resets may give extra frames midway through a rollout.
    index = fresh.long().cumsum(0)
    if frames is None:
        frames = len(batch["depth_frames"]) if "depth_frames" in batch else max(1, int(index[-1].max()))
    times = torch.arange(steps, device=fresh.device)[:, None]
    ordered = torch.where(fresh, times, steps).T.sort(1).values[:, :frames]
    valid = ordered < steps
    frame_t = ordered.clamp_max(steps - 1)
    rows = torch.arange(count, device=fresh.device)[:, None]
    # Empty cuts were already checked on the host by update(). A final-tick
    # done affects only the next rollout. Never rescan CUDA flags on the host.
    frame_ep = origin = reuse = None
    if cuts is None or len(cuts):
        origin = _reset_origin(done, times)
        # The first tick of each episode is also its unique ID in this batch.
        frame_ep = origin[frame_t, rows]
        last_ep = torch.cat((frame_ep.new_zeros(count, 1), frame_ep), 1)[rows.T, index]
        reuse = (origin == last_ep)[..., None]
    return _FrameSchedule(frame_t, valid, rows, frame_ep, origin, index, reuse)
