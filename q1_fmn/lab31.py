"""Tensor-batched Q1 FMN actor and recurrent PPO for the Isaac Lab runner."""

import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from q1_core import ACTOR_SHAPES, JOINTS, Camera

from .policy import (
    ACTOR_KEYS, AGE_MAX_S, TIME_EPS, ForgetMeNotPolicy, MemoryBlock, PolicyConfig,
    pose_step_torch, proprio_fields, relative_pose_features, se2_compose_torch, se2_inverse_torch,
)
from .ppo import CLIP_RATIO, GAMMA, GAE_LAMBDA, TrainingHeads, bounded_log_prob


def _flat(fields: tuple[Tensor, ...], obs: Mapping[str, Tensor]) -> Tensor:
    return torch.cat((*fields, obs["command"], obs["goal"].clamp(-10.0, 10.0) * 0.2,
                      torch.log1p(obs["age"]), obs["valid"]), dim=-1)


@dataclass(frozen=True)
class BatchMemory:
    stack: Tensor
    stamp: Tensor
    valid: Tensor
    score: Tensor
    pose: Tensor
    readout: Tensor
    attention: Tensor
    last_query: Tensor
    last_capture: Tensor

    def select(self, indices: Tensor) -> "BatchMemory":
        return BatchMemory(*(getattr(self, field.name)[indices] for field in fields(self)))

    def clear(self, indices: Tensor) -> "BatchMemory":
        values = {field.name: getattr(self, field.name).index_fill(0, indices, 0) for field in fields(self)
                  if field.name not in ("last_query", "last_capture")}
        return BatchMemory(**values, last_query=self.last_query.index_fill(0, indices, -math.inf),
                           last_capture=self.last_capture.index_fill(0, indices, -math.inf))


@dataclass(frozen=True)
class BatchState:
    memory: BatchMemory
    odo_hidden: Tensor
    odo_pose: Tensor
    pose_history: Tensor
    depth: Tensor
    tick: Tensor

    def select(self, indices: Tensor) -> "BatchState":
        return BatchState(self.memory.select(indices), self.odo_hidden[indices], self.odo_pose[indices],
                          self.pose_history[indices], self.depth[indices], self.tick[indices])

    def clear(self, indices: Tensor) -> "BatchState":
        return BatchState(self.memory.clear(indices), self.odo_hidden.index_fill(0, indices, 0),
                          self.odo_pose.index_fill(0, indices, 0), self.pose_history.index_fill(0, indices, 0),
                          self.depth.index_fill(0, indices, 0), self.tick.index_fill(0, indices, 0))


@dataclass(frozen=True)
class BatchDecision:
    queried: Tensor
    captured: Tensor
    destination: Tensor

    def select(self, indices: Tensor) -> "BatchDecision":
        return BatchDecision(self.queried[indices], self.captured[indices], self.destination[indices])


@dataclass(frozen=True)
class BatchOutput:
    mean: Tensor
    state: BatchState
    decision: BatchDecision
    odometer_increment: Tensor


def _attention(layer: MemoryBlock, query: Tensor, cache: Tensor, valid: Tensor,
               relative: Tensor, ages: Tensor, poses: Tensor) -> tuple[Tensor, Tensor]:
    q_in = layer.attention_norm(query)
    kv_in = torch.cat((layer.attention_norm(cache), q_in[:, None]), dim=1)
    q = layer.q_proj(q_in).unflatten(-1, (layer.heads, layer.head_dim))
    shape = (layer.heads, layer.head_dim)
    k = layer.k_proj(kv_in).unflatten(-1, shape)
    v = layer.v_proj(kv_in).unflatten(-1, shape)
    relative_key = layer.r_proj(relative).unflatten(-1, shape)
    position_query = q + layer.position_bias
    content = torch.einsum("bhd,bnhd->bhn", q + layer.content_bias, k)
    position = torch.einsum("bhd,bnhd->bhn", position_query, relative_key)
    age_query = torch.einsum("bhd,hdf->bhf", position_query, layer.age_map)
    pose_query = torch.einsum("bhd,hdf->bhf", q + layer.pose_bias, layer.pose_map)
    position = position + torch.einsum("bhf,bnf->bhn", age_query, ages)
    pose_logits = torch.einsum("bhf,bnf->bhn", pose_query, poses)
    logits = (content + position + pose_logits) * layer.head_dim ** -0.5
    attention = logits.masked_fill(~valid[:, None], -torch.inf).softmax(dim=-1)
    read = torch.einsum("bhn,bnhd->bhd", attention, v).flatten(1)
    pose_read = torch.einsum("bhn,bnf->bhf", attention, poses).flatten(1)
    query = query + layer.out_proj(read) + F.linear(pose_read, layer.pose_read)
    return query + layer.feedforward(query), attention


class BatchedPolicy(ForgetMeNotPolicy):
    """FMN with one recurrent state per tensor row and the original actor weights."""

    def zero_state(self, num_envs: int) -> BatchState:
        zero = self.nominal.new_zeros
        config = self.config
        size = self.memory.size
        clock = zero((num_envs,), dtype=torch.float64)
        no_event = torch.full_like(clock, -math.inf)
        memory = BatchMemory(
            zero((num_envs, size, config.layers, config.width)),
            zero((num_envs, size), dtype=clock.dtype), zero((num_envs, size), dtype=torch.bool),
            zero((num_envs, size)), zero((num_envs, size, 3)), zero((num_envs, config.readout_dim)),
            zero((num_envs, config.heads, size + 1)), no_event, no_event,
        )
        return BatchState(memory, zero((num_envs, 2, config.odometer_dim)), zero((num_envs, 3)),
                          zero((num_envs, self.POSE_HISTORY, 3)), zero((num_envs, config.depth_dim)),
                          zero((num_envs,), dtype=torch.long))

    def _odometer(self, fields: tuple[Tensor, ...], hidden: Tensor) -> tuple[Tensor, Tensor]:
        odometer = self.odometer
        imu, q, dq, action, gait = fields
        joints = tuple(odometer.joint_signs * source[:, odometer.permutation] for source in (q, dq, action))
        phase = torch.where(gait[:, 2:] >= 1.0, gait[:, :2], -gait[:, :2])
        mirrored = torch.cat((imu * odometer.imu_signs, *joints, phase, gait[:, 2:]), dim=-1)
        data = torch.stack((torch.cat(fields, dim=-1), mirrored), dim=1)
        encoded = odometer.encoder(data)
        hidden = odometer.cell(encoded.flatten(0, 1), hidden.flatten(0, 1)).unflatten(0, (-1, 2))
        original, reflected = (odometer.step_bounds * torch.tanh(odometer.output(hidden) * 0.1)).unbind(dim=1)
        return 0.5 * (original + odometer.step_signs * reflected), hidden

    def _encode_depth(self, depth: Tensor) -> Tensor:
        valid = depth > 0.0
        scaled = torch.where(valid, depth.clamp_max(5.0) * 0.2, 0.0)
        return self.depth_encoder(torch.stack((scaled, valid.float()), dim=1))

    def _capture_pose(self, history: Tensor, age: Tensor, tick: Tensor) -> Tensor:
        offset = torch.minimum(age / self.config.control_dt, tick.clamp_max(self.POSE_HISTORY - 1))
        whole = offset.floor()
        after = self.POSE_HISTORY - 1 - whole.long()
        before = (after - 1).clamp_min(0)
        rows = torch.arange(history.shape[0], device=history.device)
        after_pose, before_pose = history[rows, after], history[rows, before]
        fraction = (offset - whole).to(history.dtype)[:, None]
        delta = (before_pose[:, 2:] - after_pose[:, 2:] + math.pi) % (2.0 * math.pi) - math.pi
        return torch.cat((torch.lerp(after_pose[:, :2], before_pose[:, :2], fraction),
                          after_pose[:, 2:] + fraction * delta), dim=-1)

    def _age_features(self, ages: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor]:
        frames = ages / self.config.camera_period
        near = (frames < self.config.recent + TIME_EPS)[..., None]
        phase = frames[..., None] * self.memory.frequencies
        sinusoidal = torch.cat((phase.sin(), phase.cos()), dim=-1) * near
        learned_life = self.memory.age_offset(tokens.detach()).squeeze(-1)
        relative = 2.0 * torch.log1p(ages) / math.log1p(AGE_MAX_S) - 1.0 - learned_life
        log_age = torch.stack((relative, (4.0 * relative).tanh(), (32.0 * relative).tanh(),
                               torch.ones_like(relative)), dim=-1) * ~near
        return sinusoidal, log_age

    def _destination(self, valid: Tensor, stamp: Tensor, scores: Tensor, age: Tensor) -> Tensor:
        long = self.config.long
        empty = ~valid[:, :long]
        old = age[:, :long] >= self.memory.age_floor
        protected = old & (old.sum(dim=1, keepdim=True) == 1)
        candidates = scores[:, :long].masked_fill(protected, torch.inf)
        lowest = candidates.amin(dim=1, keepdim=True)
        tied = candidates == lowest
        replacement = stamp[:, :long].masked_fill(~tied, torch.inf).argmin(dim=1)
        has_empty = empty.any(dim=1)
        destination = torch.where(has_empty, empty.long().argmax(dim=1), replacement)
        accepted = valid[:, long] & (has_empty | (scores[:, long] > lowest[:, 0]))
        return torch.where(accepted, destination, -1)

    def _write(self, buffer: Tensor, new: Tensor, destination: Tensor) -> Tensor:
        long = self.config.long
        rows = torch.arange(buffer.shape[0], device=buffer.device)
        safe_slot = destination.clamp_min(0)
        promoted = torch.where((destination >= 0).reshape(-1, *([1] * (buffer.ndim - 2))),
                               buffer[:, long], buffer[rows, safe_slot])
        index = safe_slot.reshape(-1, *([1] * (buffer.ndim - 1))).expand_as(buffer[:, :1])
        carry = buffer[:, :long].scatter(1, index, promoted[:, None])
        return torch.cat((carry, buffer[:, long + 1:], new[:, None]), dim=1)

    def _query(self, state: BatchMemory, feature: Tensor, now: Tensor,
               pose: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        age = (now[:, None] - state.stamp).clamp_min(0.0).to(feature.dtype) * state.valid
        ages = F.pad(age, (0, 1))
        valid = F.pad(state.valid, (0, 1), value=True)
        relative = se2_compose_torch(se2_inverse_torch(pose)[:, None], state.pose)
        poses = relative_pose_features(F.pad(relative, (0, 0, 0, 1)))
        query = self.memory.embedding(feature)
        relative, age_features = self._age_features(ages, torch.cat((state.stack[:, :, 0], query[:, None]), dim=1))
        tokens = []
        for index, layer in enumerate(self.memory.blocks):
            tokens.append(query)
            query, attention = _attention(layer, query, state.stack[:, :, index], valid, relative, age_features, poses)
            if index == 0:
                elapsed = (now - state.last_query).clamp_max(self.memory.span_seconds)
                decay = torch.exp2(-elapsed / self.memory.span_seconds).to(feature.dtype)
                scores = decay[:, None] * state.score + attention[:, :, :-1].detach().mean(dim=1)
        return self.memory.readout(query), attention.detach(), scores, torch.stack(tokens, dim=1), age

    def _remember(self, state: BatchMemory, feature: Tensor, now: Tensor, pose: Tensor,
                  queried: Tensor, captured: Tensor, capture_indices: Tensor, capture_time: Tensor,
                  capture_poses: Tensor | None, replay: BatchDecision | None) -> tuple[BatchMemory, BatchDecision]:
        query_indices = queried.nonzero(as_tuple=True)[0]
        destination = torch.full_like(now, -1, dtype=torch.long)
        if query_indices.numel():
            queried_state = state.select(query_indices)
            readout, attention, scores, tokens, age = self._query(
                queried_state, feature[query_indices], now[query_indices], pose[query_indices],
            )
            state = replace(state, score=state.score.index_copy(0, query_indices, scores),
                            readout=state.readout.index_copy(0, query_indices, readout),
                            attention=state.attention.index_copy(0, query_indices, attention),
                            last_query=state.last_query.index_copy(0, query_indices, now[query_indices]))
            if capture_poses is not None:
                local = torch.searchsorted(query_indices, capture_indices)
                valid, stamp = state.valid[capture_indices], state.stamp[capture_indices]
                slots = (self._destination(valid, stamp, scores[local], age[local])
                         if replay is None else replay.destination[capture_indices])
                destination = destination.index_copy(0, capture_indices, slots)
                new_stamp = capture_time[capture_indices]

                def capture(buffer: Tensor, new: Tensor) -> Tensor:
                    return buffer.index_copy(0, capture_indices, self._write(buffer[capture_indices], new, slots))

                state = replace(
                    state,
                    stack=capture(state.stack, tokens[local]), stamp=capture(state.stamp, new_stamp),
                    valid=capture(state.valid, torch.ones_like(slots, dtype=torch.bool)),
                    score=capture(state.score, scores.new_zeros(slots.shape)), pose=capture(state.pose, capture_poses),
                    last_capture=state.last_capture.index_copy(0, capture_indices, new_stamp),
                )
        return state, BatchDecision(queried, captured, destination)

    def forward(self, obs: Mapping[str, Tensor], state: BatchState | None = None, *,
                reset: Tensor | None = None, replay: BatchDecision | None = None) -> BatchOutput:
        if set(obs) != set(ACTOR_KEYS):
            raise ValueError(f"unexpected or missing actor keys: {set(obs) ^ set(ACTOR_KEYS)}")
        batch = obs["q"].shape[0]
        for key, shape in ACTOR_SHAPES.items():
            data = obs[key]
            shape_ok = data.shape == (batch, *shape) if shape is not None else (
                data.ndim == 3 and data.shape[0] == batch and min(data.shape[1:]) > 0
            )
            if data.dtype != torch.float32 or data.device != self.nominal.device or not shape_ok:
                raise ValueError(f"bad batched actor field {key}")
        if reset is not None and (reset.shape != (batch,) or reset.dtype != torch.bool
                                  or reset.device != self.nominal.device):
            raise ValueError("FMN reset requires one boolean per batch row on the actor device")
        if state is None:
            state = self.zero_state(batch)
        elif reset is not None:
            reset_indices = reset.nonzero(as_tuple=True)[0]
            if reset_indices.numel():
                state = state.clear(reset_indices)

        proprio = proprio_fields(obs, self.nominal)
        increment, hidden = self._odometer(proprio, state.odo_hidden)
        increment = increment * (state.tick != 0)[:, None]
        pose = pose_step_torch(state.odo_pose, increment.detach())
        history = torch.cat((state.pose_history[:, 1:], pose[:, None]), dim=1)
        now = state.tick.to(torch.float64) * self.config.control_dt
        age = obs["age"][:, 0].to(now.dtype)
        capture_time = now - age
        visible = (obs["valid"][:, 0] != 0) & (capture_time >= -TIME_EPS)
        captured = visible & (capture_time > state.memory.last_capture + TIME_EPS)
        queried = captured | (now - state.memory.last_query >= self.config.camera_period - TIME_EPS)
        if replay is not None:
            torch._assert_async(((queried == replay.queried) & (captured == replay.captured)).all(),
                                "FMN PPO replay must use the original camera packet sequence")
        capture_indices = captured.nonzero(as_tuple=True)[0]
        encoded = state.depth
        capture_poses = None
        if capture_indices.numel():
            encoded = encoded.index_copy(0, capture_indices, self._encode_depth(obs["depth"][capture_indices]))
            capture_poses = self._capture_pose(history[capture_indices], age[capture_indices], state.tick[capture_indices])
        feature = torch.cat((_flat(proprio, obs), torch.where(visible[:, None], encoded, 0.0)), dim=-1)
        memory, decision = self._remember(state.memory, feature, now, pose, queried, captured, capture_indices,
                                          capture_time, capture_poses, replay)
        odometry = torch.cat((pose[:, :2] * 0.2, pose[:, 2:].sin(), pose[:, 2:].cos()), dim=-1)
        mean = self.actor_head(torch.cat((feature, memory.readout, odometry), dim=-1))
        return BatchOutput(mean, BatchState(memory, hidden, pose, history, encoded, state.tick + 1), decision, increment)


@dataclass(frozen=True)
class _ActionSample:
    obs: dict[str, Tensor]
    reset: Tensor
    decision: BatchDecision
    critic_input: Tensor
    delta: Tensor
    terrain: Tensor
    velocity: Tensor
    stationary: Tensor
    latent: Tensor
    log_prob: Tensor
    value: Tensor


@dataclass(frozen=True)
class _Transition:
    sample: _ActionSample
    reward: Tensor
    next_value: Tensor
    ended: Tensor


def _advantages(rollout: list[_Transition]) -> tuple[Tensor, Tensor, Tensor]:
    running = torch.zeros_like(rollout[0].reward)
    advantages = []
    for transition in reversed(rollout):
        residual = transition.reward + GAMMA * transition.next_value - transition.sample.value
        running = residual + GAMMA * GAE_LAMBDA * ~transition.ended * running
        advantages.append(running)
    raw = torch.stack(advantages[::-1])
    old_value = torch.stack([transition.sample.value for transition in rollout])
    standardized = (raw - raw.mean()) / raw.std(unbiased=False).clamp_min(1e-6) if raw.numel() > 1 else raw
    return standardized, raw + old_value, old_value


class Agent:
    """Native rollout interface with actor-only inference and asymmetric PPO."""

    FORMAT = "q1-fmn-lab31-v1"
    REPLAY_BATCH_ENVS = 32

    def __init__(self, model_path: str, camera: Camera, num_envs: int, device: str,
                 lr: float = 3e-4, epochs: int = 2):
        if min(num_envs, epochs) < 1:
            raise ValueError("FMN PPO requires positive environment and epoch counts")
        # The runner uses the robot model path to construct the physical scene.
        self.num_envs, self.epochs = num_envs, epochs
        self.camera = camera
        config = PolicyConfig()
        self.policy = BatchedPolicy(config).to(device)
        self.heads = TrainingHeads(config.readout_dim).to(device)
        self.parameters = list(self.policy.parameters()) + list(self.heads.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=lr)
        self._state: BatchState | None = None
        self._initial_state: BatchState | None = None
        self._pending: _ActionSample | None = None
        self._rollout: list[_Transition] = []

    def _value_input(self, obs: Mapping) -> Tensor:
        packet = obs["policy"]
        critic = obs["critic"]["critic"] * self.heads.critic_scale
        return torch.cat((_flat(proprio_fields(packet, self.heads.nominal), packet), critic), dim=-1)

    @torch.no_grad()
    def act(self, obs: Mapping, reset: Tensor, training: bool) -> Tensor:
        if self._pending is not None or (not training and self._rollout):
            raise RuntimeError("FMN requires record after each training action and update before evaluation")
        packet = obs["policy"]
        if packet["depth"].shape != (self.num_envs, self.camera.height, self.camera.width):
            raise ValueError("batched FMN depth does not match the configured camera or environment count")
        if training and not self._rollout:
            self._initial_state = self._state
        output = self.policy(packet, self._state, reset=reset)
        self._state = output.state
        if not training:
            return output.mean.tanh()

        distribution = self.policy.distribution(output.mean)
        latent = distribution.sample()
        privileged = obs["critic"]
        velocity = privileged["critic"][:, :2].clone()
        stationary = ((velocity.norm(dim=-1) < 0.03) & (packet["imu"][:, 2].abs() < 0.05)).float()
        critic_input = self._value_input(obs)
        self._pending = _ActionSample(
            {key: packet[key].clone() for key in ACTOR_KEYS}, reset.clone(), output.decision,
            critic_input, privileged["delta"].clone(), privileged["fmn"].clone(), velocity, stationary,
            latent, bounded_log_prob(distribution, latent), self.heads.value(critic_input).squeeze(-1),
        )
        return latent.tanh()

    @torch.no_grad()
    def record(self, rewards: Tensor, terminated: Tensor, truncated: Tensor,
               final_obs: Mapping | None, next_obs: Mapping) -> None:
        if self._pending is None:
            raise RuntimeError("FMN record requires a pending training action")
        next_value = self.heads.value(self._value_input(next_obs)).squeeze(-1)
        timeout = truncated & ~terminated
        if final_obs is None:
            next_value = next_value.masked_fill(timeout, 0.0)
        else:
            final_value = self.heads.value(self._value_input(final_obs)).squeeze(-1)
            next_value = torch.where(timeout, final_value, next_value)
        self._rollout.append(_Transition(self._pending, rewards.sum(dim=-1),
                                         next_value.masked_fill(terminated, 0.0), terminated | truncated))
        self._pending = None

    def _minibatch(self, indices: Tensor, advantage: Tensor, returns: Tensor, old_value: Tensor,
                   transitions: int, odometry_samples: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        state = None if self._initial_state is None else self._initial_state.select(indices)
        pose = advantage.new_zeros((indices.numel(), 3))
        predicted_pose = target_pose = pose
        means, readouts, increments, integrated = [], [], [], []
        samples = [transition.sample for transition in self._rollout]
        for sample in samples:
            reset = sample.reset[indices]
            packet = {key: data[indices] for key, data in sample.obs.items()}
            output = self.policy(packet, state, reset=reset, replay=sample.decision.select(indices))
            state = output.state
            means.append(output.mean)
            readouts.append(state.memory.readout)
            step = output.odometer_increment
            target = sample.delta[indices]
            learning = ~reset
            predicted_pose = pose_step_torch(predicted_pose, step)
            predicted_pose = torch.where(reset[:, None], pose, predicted_pose)
            target_pose = pose_step_torch(target_pose, target)
            target_pose = torch.where(reset[:, None], pose, target_pose)
            incremental = F.smooth_l1_loss(20.0 * step, 20.0 * target, reduction="none").mean(dim=-1)
            planar = F.smooth_l1_loss(4.0 * predicted_pose[:, :2], 4.0 * target_pose[:, :2], reduction="none").mean(dim=-1)
            yaw = 1.0 - (predicted_pose[:, 2] - target_pose[:, 2]).cos()
            increments.append(incremental * learning)
            integrated.append((planar + yaw) * learning)

        def collect(field: str) -> Tensor:
            return torch.stack([getattr(sample, field)[indices] for sample in samples])

        distribution = self.policy.distribution(torch.stack(means))
        difference = bounded_log_prob(distribution, collect("latent")) - collect("log_prob")
        ratio = difference.exp()
        adv = advantage[:, indices]
        policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO) * adv)
        value = self.heads.value(collect("critic_input")).squeeze(-1)
        original = old_value[:, indices]
        clipped_value = original + (value - original).clamp(-CLIP_RATIO, CLIP_RATIO)
        target_return = returns[:, indices]
        critic_loss = torch.maximum((value - target_return).square(), (clipped_value - target_return).square())
        memory = torch.stack(readouts)
        terrain = F.smooth_l1_loss(self.heads.terrain(memory), collect("terrain"), reduction="none").mean(dim=-1)
        velocity = F.smooth_l1_loss(self.heads.velocity(memory), collect("velocity"), reduction="none").mean(dim=-1)
        stationary = F.binary_cross_entropy_with_logits(self.heads.stationary(memory).squeeze(-1),
                                                        collect("stationary"), reduction="none")
        entropy = distribution.entropy().sum(dim=-1)
        losses = {
            "actor_loss": policy_loss.sum() / transitions,
            "critic_loss": critic_loss.sum() / transitions,
            "terrain_loss": terrain.sum() / transitions,
            "velocity_loss": velocity.sum() / transitions,
            "stationary_loss": stationary.sum() / transitions,
            "odo_increment_loss": torch.stack(increments).sum() / odometry_samples,
            "odo_pose_loss": torch.stack(integrated).sum() / odometry_samples,
            "entropy": entropy.sum() / transitions,
        }
        losses["loss"] = (losses["actor_loss"] + 0.5 * losses["critic_loss"] - 0.003 * losses["entropy"]
                          + 0.4 * losses["terrain_loss"] + 0.15 * losses["velocity_loss"] + 0.03 * losses["stationary_loss"]
                          + losses["odo_increment_loss"] + 0.5 * losses["odo_pose_loss"])
        return difference.detach().abs().amax(), losses

    def update(self) -> dict[str, float]:
        if not self._rollout or self._pending is not None:
            raise RuntimeError("FMN update requires at least one fully recorded transition")
        advantage, returns, old_value = _advantages(self._rollout)
        transitions = advantage.numel()
        odometry_samples = torch.stack([~row.sample.reset for row in self._rollout]).sum().clamp_min(1)
        all_indices = torch.arange(self.num_envs, device=advantage.device)
        replay_error = advantage.new_zeros(())
        for epoch in range(self.epochs):
            self.optimizer.zero_grad(set_to_none=True)
            totals = {}
            # Accumulate gradients by environment. Every chunk retains the full time chain.
            for indices in all_indices.split(self.REPLAY_BATCH_ENVS):
                error, losses = self._minibatch(indices, advantage, returns, old_value, transitions, odometry_samples)
                if epoch == 0:
                    replay_error = torch.maximum(replay_error, error)
                loss = losses["loss"]
                torch._assert_async(torch.isfinite(loss), "FMN PPO loss has a nonfinite value")
                loss.backward()
                for key, value in losses.items():
                    totals[key] = totals.get(key, 0.0) + value.detach()
            norm = nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
            self.optimizer.step()

        self._initial_state = None
        self._rollout.clear()
        totals.update(gradient_norm=norm, rollout_replay_log_prob_error=replay_error)
        return {name: float(value) for name, value in totals.items()}

    def state_dict(self) -> dict:
        return {
            "format": self.FORMAT, "joints": list(JOINTS), "actor_keys": list(ACTOR_KEYS),
            "policy_config": asdict(self.policy.config), "camera": asdict(self.camera),
            "policy": self.policy.state_dict(), "heads": self.heads.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: Mapping) -> None:
        if (state.get("format") != self.FORMAT or state.get("joints") != list(JOINTS)
                or state.get("actor_keys") != list(ACTOR_KEYS)
                or state.get("policy_config") != asdict(self.policy.config)
                or state.get("camera") != asdict(self.camera)):
            raise ValueError("FMN checkpoint format, camera, or policy layout does not match the agent")
        self.policy.load_state_dict(state["policy"])
        self.heads.load_state_dict(state["heads"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._state = self._initial_state = self._pending = None
        self._rollout.clear()
