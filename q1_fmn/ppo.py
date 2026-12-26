"""Recurrent PPO for the Q1 FMN actor and simulation-only training heads."""

import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from forget_me_not.algorithms.modules.memory_backbones.odometer import pose_step_torch
from q1_core import JOINTS, NOMINAL
from q1_core.registry import INPUT_VERSION, task_spec

from .policy import (ACTOR_KEYS, FLAT_DIM, ActorState, ForgetMeNotPolicy, MemoryDecision,
                     PolicyConfig, actor_tensors, flat_fields, proprio_fields)
from .task import LEGACY_TASK, TERRAIN_DIM, Curriculum, EpisodeStats, episode_seed, task_metadata, terrain_target


CHECKPOINT_FORMAT = "q1-fmn-ppo-v1"
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RATIO = 0.2


class TrainingHeads(nn.Module):
    """Asymmetric critic and auxiliary decoders. The actor never calls these heads."""

    def __init__(self, readout_dim: int):
        super().__init__()
        self.register_buffer("nominal", torch.tensor(NOMINAL, dtype=torch.float32))
        self.register_buffer("critic_scale", torch.tensor([1, 1, 1, 2, 1, 1, 5, 5, 1, 1, 0.04, 1]))
        self.value = nn.Sequential(nn.Linear(FLAT_DIM + 12, 128), nn.ELU(), nn.Linear(128, 128),
                                   nn.ELU(), nn.Linear(128, 1))
        self.terrain = nn.Linear(readout_dim, TERRAIN_DIM)
        self.velocity = nn.Linear(readout_dim, 2)
        self.stationary = nn.Linear(readout_dim, 1)

    def value_input(self, obs, critic) -> Tensor:
        packet = actor_tensors(obs, self.nominal.device)
        critic = np.asarray(critic, dtype=np.float32)
        if critic.shape != (12,) or not np.isfinite(critic).all():
            raise ValueError("FMN critic targets must contain 12 finite values")
        critic = torch.as_tensor(critic, device=self.nominal.device) * self.critic_scale
        return torch.cat((flat_fields(proprio_fields(packet, self.nominal), packet), critic))


def bounded_log_prob(distribution, latent: Tensor) -> Tensor:
    correction = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
    return (distribution.log_prob(latent) - correction).sum(dim=-1)


@dataclass
class RolloutRow:
    observation: dict[str, np.ndarray]
    critic_input: Tensor
    odometry_target: Tensor
    terrain_target: Tensor
    velocity_target: Tensor
    stationary_target: Tensor
    capture_decision: MemoryDecision
    latent: Tensor
    old_log_prob: Tensor
    value: Tensor
    next_value: Tensor
    reward: float
    reset: bool
    terminated: bool
    truncated: bool


class EnvironmentCursor:
    """Keep episode state across collection chunks and reset on either episode end."""

    def __init__(self, env, curriculum: Curriculum, seed_offset: int = 0, *, root_seed: int | None = None):
        if env.task_id != curriculum.spec.id:
            raise ValueError("FMN environment and curriculum require the same task")
        self.env, self.curriculum = env, curriculum
        self.state: ActorState | None = None
        self.observation = self.info = self.stats = None
        self.started_episodes = seed_offset
        self.root_seed = root_seed

    def reset(self, *, seed: int | None = None, stand: bool | None = None) -> None:
        options = {"level": self.curriculum.level}
        if seed is None and self.root_seed is not None:
            seed = episode_seed(self.root_seed, self.env.task_id, self.curriculum.level,
                                self.started_episodes, stream="train")
        if seed is not None:
            options["seed"] = seed
        if stand is not None:
            options["stand"] = stand
        self.state = None
        self.observation, self.info = self.env.reset(**options)
        self.stats = EpisodeStats(self.curriculum.level, bool(self.info["stand"]), self.env.task_id,
                                  episode_index=self.started_episodes, episode_seed=seed)
        self.started_episodes += 1

    def advance(self, action: np.ndarray, output, long_entries: int) -> tuple[float, bool, bool]:
        old_obs = self.observation
        self.observation, reward, terminated, truncated, self.info = self.env.step(action)
        reward = self.stats.step(self.env, old_obs, self.observation, reward, self.info, output)
        self.stats.observe_memory(output, long_entries)
        self.state = output.state.detach()
        return reward, bool(terminated), bool(truncated)


@torch.no_grad()
def collect(policy: ForgetMeNotPolicy, heads: TrainingHeads, cursor: EnvironmentCursor,
            steps: int) -> tuple[list[RolloutRow], ActorState | None, list[dict]]:
    if steps < 1:
        raise ValueError("FMN rollout must have at least one policy step")
    start_state = cursor.state
    rows, episodes = [], []
    device = policy.nominal.device
    for _ in range(steps):
        if cursor.observation is None:
            cursor.reset()
        obs = {key: value.copy() for key, value in cursor.observation.items()}
        reset = cursor.state is None
        value_input = heads.value_input(obs, cursor.info["critic"])
        value = heads.value(value_input).squeeze()
        output = policy(obs, cursor.state)
        distribution = policy.distribution(output.mean)
        latent = distribution.sample()
        probability = bounded_log_prob(distribution, latent)
        delta = torch.as_tensor(np.asarray(cursor.info["delta"], dtype=np.float32).copy(), device=device)
        if delta.shape != (3,) or not torch.isfinite(delta).all():
            raise ValueError("FMN odometry target must be a finite SE(2) increment")
        terrain = torch.as_tensor(terrain_target(cursor.env), device=device)
        velocity = torch.as_tensor(np.asarray(cursor.info["critic"][:2], dtype=np.float32).copy(), device=device)
        stationary = ((velocity.norm() < 0.03) & (abs(float(obs["imu"][2])) < 0.05)).float()
        reward, terminated, truncated = cursor.advance(latent.tanh().cpu().numpy(), output, policy.config.long)
        next_input = heads.value_input(cursor.observation, cursor.info["critic"])
        next_value = heads.value(next_input).squeeze()
        rows.append(RolloutRow(obs, value_input, delta, terrain, velocity, stationary, output.decision,
                               latent, probability, value, next_value, reward, reset, terminated, truncated))
        if terminated or truncated:
            result = cursor.stats.summary(cursor.info, terminated, truncated)
            episodes.append(result)
            cursor.curriculum.observe(result)
            cursor.state = cursor.observation = None
    return rows, start_state, episodes


def advantages(rows: list[RolloutRow]) -> tuple[Tensor, Tensor]:
    reversed_advantages = []
    running = rows[0].value.new_zeros(())
    for row in reversed(rows):
        bootstrap = 0.0 if row.terminated else row.next_value
        residual = row.reward + GAMMA * bootstrap - row.value
        continued = not (row.terminated or row.truncated)
        running = residual + GAMMA * GAE_LAMBDA * continued * running
        reversed_advantages.append(running)
    raw_advantages = torch.stack(reversed_advantages[::-1])
    returns = raw_advantages + torch.stack([row.value for row in rows])
    normalized = raw_advantages
    if len(rows) > 1:
        normalized = (raw_advantages - raw_advantages.mean()) / raw_advantages.std(unbiased=False).clamp_min(1e-6)
    return normalized, returns


def update(policy: ForgetMeNotPolicy, heads: TrainingHeads, optimizer: torch.optim.Optimizer,
           rows: list[RolloutRow], initial_state: ActorState | None, epochs: int) -> dict[str, float]:
    if not rows or epochs < 1:
        raise ValueError("FMN update requires at least one rollout row and epoch")
    adv, returns = advantages(rows)
    old_prob = torch.stack([row.old_log_prob for row in rows])
    old_value = torch.stack([row.value for row in rows])
    critic_inputs = torch.stack([row.critic_input for row in rows])
    terrain_truth = torch.stack([row.terrain_target for row in rows])
    velocity_truth = torch.stack([row.velocity_target for row in rows])
    stationary_truth = torch.stack([row.stationary_target for row in rows])
    parameters = list(policy.parameters()) + list(heads.parameters())
    replay_error = 0.0
    for epoch in range(epochs):
        state = initial_state
        odometry_origin = torch.zeros_like(rows[0].odometry_target)
        predicted_pose = target_pose = odometry_origin
        means, readouts, incremental, integrated = [], [], [], []
        for row in rows:
            if row.reset:
                state = None
                predicted_pose = target_pose = odometry_origin
            output = policy(row.observation, state, replay=row.capture_decision)
            state = output.state
            means.append(output.mean)
            readouts.append(state.memory.readout)
            if not row.reset:
                step = output.odometer_increment
                target = row.odometry_target
                predicted_pose = pose_step_torch(predicted_pose, step)
                target_pose = pose_step_torch(target_pose, target)
                incremental.append(F.smooth_l1_loss(20.0 * step, 20.0 * target))
                planar = F.smooth_l1_loss(4.0 * predicted_pose[:2], 4.0 * target_pose[:2])
                yaw = 1.0 - torch.cos(predicted_pose[2] - target_pose[2])
                integrated.append(planar + yaw)

        distribution = policy.distribution(torch.stack(means))
        log_prob = bounded_log_prob(distribution, torch.stack([row.latent for row in rows]))
        difference = log_prob - old_prob
        if epoch == 0:
            replay_error = float(difference.detach().abs().max())
        ratio = difference.exp()
        actor_loss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO) * adv).mean()
        value = heads.value(critic_inputs).squeeze(-1)
        clipped_value = old_value + (value - old_value).clamp(-CLIP_RATIO, CLIP_RATIO)
        critic_loss = torch.maximum((value - returns).square(), (clipped_value - returns).square()).mean()
        memory = torch.stack(readouts)
        terrain_loss = F.smooth_l1_loss(heads.terrain(memory), terrain_truth)
        velocity_loss = F.smooth_l1_loss(heads.velocity(memory), velocity_truth)
        stationary_loss = F.binary_cross_entropy_with_logits(heads.stationary(memory).squeeze(-1), stationary_truth)
        incremental_loss = torch.stack(incremental).mean() if incremental else value.new_zeros(())
        integrated_loss = torch.stack(integrated).mean() if integrated else value.new_zeros(())
        entropy = distribution.entropy().sum(dim=-1).mean()
        loss = (actor_loss + 0.5 * critic_loss - 0.003 * entropy + 0.4 * terrain_loss + 0.15 * velocity_loss
                + 0.03 * stationary_loss + incremental_loss + 0.5 * integrated_loss)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("FMN PPO loss has a nonfinite value")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()

    return {
        "loss": float(loss.detach()), "actor_loss": float(actor_loss.detach()),
        "critic_loss": float(critic_loss.detach()), "terrain_loss": float(terrain_loss.detach()),
        "velocity_loss": float(velocity_loss.detach()), "stationary_loss": float(stationary_loss.detach()),
        "odo_increment_loss": float(incremental_loss.detach()), "odo_pose_loss": float(integrated_loss.detach()),
        "gradient_norm": float(norm), "rollout_replay_log_prob_error": replay_error,
    }


def save_checkpoint(path: Path, policy: ForgetMeNotPolicy, heads: TrainingHeads,
                    optimizer: torch.optim.Optimizer, curriculum: Curriculum,
                    camera: dict, *, iteration: int, steps: int, episodes: int, root_seed: int | None = None) -> None:
    record = {
        "format": CHECKPOINT_FORMAT, "joints": list(JOINTS), "policy_config": asdict(policy.config),
        **task_metadata(curriculum.spec.id),
        "actor_keys": list(ACTOR_KEYS), "camera": camera, "policy": policy.state_dict(),
        "heads": heads.state_dict(), "optimizer": optimizer.state_dict(), "curriculum": curriculum.state_dict(),
        "iteration": iteration, "steps": steps, "episodes": episodes, "torch_rng": torch.get_rng_state(),
    }
    if root_seed is not None:
        record["root_seed"] = root_seed
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(record, file)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, device: torch.device) -> tuple[ForgetMeNotPolicy, dict]:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (record.get("format") != CHECKPOINT_FORMAT or record.get("joints") != list(JOINTS)
            or record.get("actor_keys") != list(ACTOR_KEYS)):
        raise ValueError(f"Invalid Q1 FMN checkpoint or observation/actuator layout: {path}")
    if "task_id" not in record and "task_input_version" not in record:
        record.update(task_metadata(LEGACY_TASK))
    if not isinstance(record.get("task_id"), str) or record.get("task_input_version") != INPUT_VERSION:
        raise ValueError(f"Invalid Q1 FMN checkpoint task input version: {path}")
    task_spec("fmn", record["task_id"])
    policy = ForgetMeNotPolicy(PolicyConfig(**record["policy_config"]))
    policy.load_state_dict(record["policy"])
    return policy.to(device), record
