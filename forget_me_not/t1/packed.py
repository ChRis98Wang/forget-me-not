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


def odometer_steps(a, p, init_odo, done, cuts=None):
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


def integrated_steps(step, done):
    """Exclusive reset at done, matching a running SE(2) sum inclusive of this tick."""
    t = torch.arange(len(done), device=done.device)[:, None]
    # For tick i subtract the prefix ending at the most recent done strictly before i.
    stop = torch.where(done, t + 1, 0).cummax(0).values
    origin = torch.cat((torch.zeros_like(stop[:1]), stop[:-1]))

    def segmented_sum(x):
        prefix = x.cumsum(0)
        baseline = torch.cat((torch.zeros_like(prefix[:1]), prefix))
        return prefix - baseline.gather(0, origin)

    dx, dy, yaw = step.unbind(-1)
    heading = segmented_sum(yaw)
    c, s = (heading - yaw).cos(), (heading - yaw).sin()
    return torch.stack((segmented_sum(c*dx - s*dy), segmented_sum(s*dx + c*dy), heading), -1)


def _metadata(a, mem, flags, frame_t, valid, episode, choices, motion):
    """All camera queries see exactly the keys retained before their own update."""
    count, frames = frame_t.shape
    size, long = a.memory_length, a.long_term_length
    dev = mem.device
    j = torch.arange(frames, device=dev)[None, :]
    keys = torch.arange(size + frames, device=dev)
    rows = torch.arange(count, device=dev)[:, None]
    ep = episode[frame_t, rows]
    key_ep = torch.cat((ep.new_zeros((count, size)), ep), 1)
    key_ok = torch.cat((flags > .5, valid), 1)
    # Query j sees the preceding 40 plus itself. Its selection can replace
    # a long-term slot with key long+j, but only *after* this query.
    recent = (keys >= long + j[..., None]) & (keys <= size + j[..., None])
    initial = keys[:long].expand(count, 1, long)
    replace = choices[frame_t, rows] & valid[..., None]
    writes = torch.where(replace, long + j[..., None], -1)
    slots = torch.cat((initial, writes[:, :-1]), 1).cummax(1).values
    visible = recent.expand(count, -1, -1).scatter(2, slots, True)
    visible = visible & (ep[..., None] == key_ep[:, None]) & key_ok[:, None]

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


def packed_replay(model, initial, batch, frames=None, cuts=None):
    """Jointly evaluate all new tokens, holding the readout between arrivals."""
    a = model.actor
    if not (a.odometer_policy_input and a.odometer_mirror and a.odometer_head_mask and a.age_rel and
            a.selection == "attention_score" and a.pose_code == "logit+read" and not a.age_head):
        raise ValueError("Packed T1 replay requires the T1 small or paper actor configuration")
    memory, odo, vision = initial.detach().split(
        (a.state_dim - a.odometer_side_state_dim, a.odometer_side_state_dim, model.depth_dim), -1)
    done = batch["done"]
    steps, count = done.shape
    p = batch["proprio"] * model.scale
    increment = odometer_steps(a, p, odo, done, cuts)

    frame_t, valid, episode, hold = _frame_schedule(batch, frames)
    b = torch.arange(count, device=p.device)
    frames = frame_t.shape[1]
    if "depth_frames" in batch:
        image = batch["depth_frames"][:frames].transpose(0, 1)
    else:
        image = batch["depth"][frame_t, b[:, None]]
    image = image.flatten(2)
    latent = a.observation_encoders["actor_obs_camera_depth"](model.encode_depth(image))
    features = torch.cat((p, model.encode_command(batch["command"]), hold(vision, latent)), -1)
    readout = _memory_readout(a, memory, features, frame_t, valid, episode, batch["choice"],
                              increment, done, hold)
    hidden = a._head_input(readout, a.residual_encoder(features))
    # The T1 head explicitly masks the integrated odometry estimate.
    head = torch.cat((hidden, hidden.new_zeros(steps, count, a.odometer_width)), -1)
    out = dict(mean=a.module(head), height=a.aux_terrain_prediction,
               velocity=a.aux_odometry_prediction, stationary=a.aux_stationary_logit,
               step=increment, choice=batch["choice"])
    if model.fmn_toys:
        # Supervise h_k alone, never the 50 Hz bypass or the privileged critic.
        out["toy_logits"] = model.toy_occ(a._memory_features(readout))
    return out


def _memory_readout(a, memory, features, frame_t, valid, episode, choices, increment, done, hold):
    """Read a single FMN bank. Actor and critic never share inputs, weights or slot choices."""
    cache, flags, held, _ = a._unpack(memory[None])
    b = torch.arange(frame_t.shape[0], device=frame_t.device)
    h = a.embedding(a.memory_encoder(features[frame_t, b[:, None]]))
    age, mask, poses = _metadata(a, memory, flags, frame_t, valid, episode,
                                 choices, integrated_steps(increment.detach(), done))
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
    return hold(held, a.down_projection(a.final_norm(h)))


def packed_value(model, batch, frames=None):
    """Replay the training-only value function using true *past* body increments."""
    from .fmn_value import features
    c = model.critic
    done = batch["done"]
    frame_t, valid, episode, hold = _frame_schedule(batch, frames)
    x = features(c, batch["proprio"] * model.scale, model.encode_command(batch["command"]),
                 batch["height"], batch["velocity"])
    h = _memory_readout(c, batch["critic_initial"][0].detach(), x, frame_t, valid, episode,
                        batch["critic_choice"], batch["target_step"], done, hold)
    return c.module(c._head_input(h, c.residual_encoder(x))).squeeze(-1)


def _frame_schedule(batch, frames):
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
    b = torch.arange(count, device=fresh.device)
    episode = done.long().cumsum(0) - done.long()
    frame_ep = episode[frame_t, b[:, None]]
    last_ep = torch.cat((frame_ep.new_zeros(count, 1), frame_ep), 1)[b, index]
    reuse = (episode == last_ep)[..., None]

    def hold(start, values):
        return torch.cat((start[:, None], values), 1)[b, index] * reuse

    return frame_t, valid, episode, hold
