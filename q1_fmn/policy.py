"""Q1 adaptation of the upstream Forget-Me-Not Transformer-XL and side odometer.

The attention, selection and age/pose encodings follow the Apache-2.0 upstream
modules in forget_me_not/algorithms. This implementation separates the live
camera clock and actor contract from Holosoma's fixed-stride JAX runner.
"""

import math
from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from forget_me_not.algorithms.modules.memory_backbones.odometer import (
    pose_step_torch,
    se2_compose_torch,
    se2_inverse_torch,
)
from q1_core import JOINTS, NOMINAL, validate_actor
from q1_core.contract import DT, FRAME_STRIDE


ACTION_DIM = len(JOINTS)
PROPRIO_DIM = 6 + 3 * ACTION_DIM + 3
FLAT_DIM = PROPRIO_DIM + 3 + 2 + 1 + 1
ACTOR_KEYS = ("imu", "q", "dq", "action", "command", "goal", "depth", "age", "valid", "gait")
AGE_MAX_S = 120.0
POSE_WAVELENGTHS_M = (0.5, 2.0, 8.0, 32.0, 128.0)
POSE_DIM = 4 + 4 * len(POSE_WAVELENGTHS_M)
AGE_DIM = 4
SPAN_FLOOR_FRACTION = 1000.0 / 1320.0
TIME_EPS = 1e-5


@dataclass(frozen=True)
class PolicyConfig:
    width: int = 64
    layers: int = 3
    heads: int = 4
    feedforward: int = 256
    depth_dim: int = 32
    readout_dim: int = 64
    odometer_dim: int = 64
    recent: int = 40
    long: int = 160
    long_stride: int = 8
    control_dt: float = DT
    camera_period: float = DT * FRAME_STRIDE

    def __post_init__(self) -> None:
        dimensions = (self.width, self.layers, self.heads, self.feedforward, self.depth_dim,
                      self.readout_dim, self.odometer_dim, self.recent, self.long)
        if min(dimensions) < 1 or self.width < 2 or self.width % 2 or self.width % self.heads:
            raise ValueError("FMN dimensions must be positive with even width divisible by heads")
        if self.long_stride < 2:
            raise ValueError("FMN long-term stride must be at least two camera frames")
        if not (0.0 < self.control_dt <= self.camera_period < math.inf):
            raise ValueError("FMN needs finite positive control and camera periods")

    @classmethod
    def profile(cls, name: str, **changes) -> "PolicyConfig":
        profiles = {
            "q1": cls(),
            "paper": cls(width=256, layers=6, heads=8, feedforward=1024, depth_dim=64, odometer_dim=256),
            "smoke": cls(width=32, layers=2, heads=4, feedforward=64, depth_dim=16,
                         readout_dim=16, odometer_dim=32, recent=2, long=4),
        }
        return replace(profiles[name], **changes)


def relative_pose_features(pose: Tensor) -> Tensor:
    x, y, yaw = pose.unbind(dim=-1)
    radius = torch.sqrt(x.square() + y.square() + 1e-6)
    scale = torch.log1p(radius / 2.0) / radius
    features = [yaw.cos(), yaw.sin(), x * scale, y * scale]
    for wavelength in POSE_WAVELENGTHS_M:
        phase_x, phase_y = 2.0 * math.pi * x / wavelength, 2.0 * math.pi * y / wavelength
        features.extend((phase_x.sin(), phase_x.cos(), phase_y.sin(), phase_y.cos()))
    return torch.stack(features, dim=-1)


def actor_tensors(obs: Mapping[str, np.ndarray], device: torch.device) -> dict[str, Tensor]:
    validate_actor(obs)
    if any(np.asarray(obs[key]).dtype != np.float32 for key in ACTOR_KEYS):
        raise ValueError("FMN actor fields must use float32")
    return {key: torch.as_tensor(obs[key], dtype=torch.float32, device=device) for key in ACTOR_KEYS}


def proprio_fields(obs: Mapping[str, Tensor], nominal: Tensor) -> tuple[Tensor, ...]:
    return obs["imu"], obs["q"] - nominal, obs["dq"] * 0.05, obs["action"], obs["gait"]


def flat_fields(fields: tuple[Tensor, ...], obs: Mapping[str, Tensor]) -> Tensor:
    return torch.cat((*fields, obs["command"], obs["goal"].clamp(-10.0, 10.0) * 0.2,
                      torch.log1p(obs["age"]), obs["valid"]))


class SideOdometer(nn.Module):
    """Mirror-equivariant GRU predicting the local SE(2) step from proprioception."""

    def __init__(self, width: int):
        super().__init__()
        names = list(JOINTS)
        mirror = [name.replace("left_", "right_", 1) if name.startswith("left_")
                  else name.replace("right_", "left_", 1) for name in names]
        signs = [-1.0 if "roll" in name or "yaw" in name else 1.0 for name in names]
        self.register_buffer("permutation", torch.tensor([names.index(name) for name in mirror]))
        self.register_buffer("joint_signs", torch.tensor(signs))
        self.register_buffer("imu_signs", torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]))
        self.register_buffer("step_signs", torch.tensor([1.0, -1.0, -1.0]))
        self.register_buffer("step_bounds", torch.tensor([0.10, 0.10, 0.40]))
        self.encoder = nn.Sequential(nn.Linear(PROPRIO_DIM, width), nn.ELU())
        self.cell = nn.GRUCell(width, width)
        self.output = nn.Linear(width, 3)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def forward(self, fields: tuple[Tensor, ...], hidden: Tensor) -> tuple[Tensor, Tensor]:
        imu, q, dq, action, gait = fields
        joints = tuple(self.joint_signs * source[self.permutation] for source in (q, dq, action))
        phase = torch.where(gait[2] >= 1.0, gait[:2], -gait[:2])
        mirrored = torch.cat((imu * self.imu_signs, *joints, phase, gait[2:]))
        data = torch.stack((torch.cat(fields), mirrored))
        hidden = self.cell(self.encoder(data), hidden)
        original, reflected = self.step_bounds * torch.tanh(self.output(hidden) * 0.1)
        return 0.5 * (original + self.step_signs * reflected), hidden


class MemoryBlock(nn.Module):
    """One Transformer-XL layer with relative age and SE(2) logit/read terms."""

    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.width // config.heads
        self.attention_norm = nn.LayerNorm(config.width)
        self.q_proj = nn.Linear(config.width, config.width, bias=False)
        self.k_proj = nn.Linear(config.width, config.width, bias=False)
        self.v_proj = nn.Linear(config.width, config.width, bias=False)
        self.r_proj = nn.Linear(config.width, config.width, bias=False)
        self.out_proj = nn.Linear(config.width, config.width, bias=False)
        head_shape = (self.heads, self.head_dim)
        self.content_bias = nn.Parameter(torch.zeros(*head_shape))
        self.position_bias = nn.Parameter(torch.zeros(*head_shape))
        self.age_map = nn.Parameter(torch.zeros(*head_shape, AGE_DIM))
        self.pose_map = nn.Parameter(torch.zeros(*head_shape, POSE_DIM))
        self.pose_bias = nn.Parameter(torch.zeros(*head_shape))
        self.pose_read = nn.Parameter(torch.zeros(config.width, self.heads * POSE_DIM))
        self.feedforward = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, config.feedforward),
                                         nn.GELU(), nn.Linear(config.feedforward, config.width))

    def forward(self, query: Tensor, cache: Tensor, valid: Tensor, relative: Tensor,
                ages: Tensor, poses: Tensor) -> tuple[Tensor, Tensor]:
        q_in = self.attention_norm(query)
        kv_in = torch.cat((self.attention_norm(cache), q_in[None]))
        q = self.q_proj(q_in).view(self.heads, self.head_dim)
        shape = (-1, self.heads, self.head_dim)
        k = self.k_proj(kv_in).view(shape)
        v = self.v_proj(kv_in).view(shape)
        relative_key = self.r_proj(relative).view(shape)
        content = torch.einsum("hd,nhd->hn", q + self.content_bias, k)
        position_query = q + self.position_bias
        position = torch.einsum("hd,nhd->hn", position_query, relative_key)
        position = position + torch.einsum("hd,hdf,nf->hn", position_query, self.age_map, ages)
        pose_logits = torch.einsum("hd,hdf,nf->hn", q + self.pose_bias, self.pose_map, poses)
        logits = (content + position + pose_logits) * self.head_dim ** -0.5
        attention = logits.masked_fill(~valid, -torch.inf).softmax(dim=-1)
        read = torch.einsum("hn,nhd->hd", attention, v).flatten()
        pose_read = torch.einsum("hn,nf->hf", attention, poses).flatten()
        query = query + self.out_proj(read) + F.linear(pose_read, self.pose_read)
        return query + self.feedforward(query), attention


@dataclass(frozen=True)
class MemoryState:
    stack: Tensor
    stamp: Tensor
    valid: Tensor
    score: Tensor
    pose: Tensor
    readout: Tensor
    attention: Tensor
    last_query: float = -math.inf
    last_capture: float = -math.inf

    def detach(self) -> "MemoryState":
        return replace(self, stack=self.stack.detach(), readout=self.readout.detach())


@dataclass(frozen=True)
class MemoryDecision:
    queried: bool
    captured: bool
    destination: int = -1


class AttentionMemory(nn.Module):
    """Recent FIFO, decayed-attention long-term store and real per-entry ages."""

    def __init__(self, config: PolicyConfig, input_dim: int):
        super().__init__()
        self.config = config
        self.size = config.recent + config.long
        self.span_seconds = (config.recent + config.long_stride * config.long) * config.camera_period
        self.age_floor = SPAN_FLOOR_FRACTION * self.span_seconds
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(0, config.width, 2) / config.width)
        self.register_buffer("frequencies", frequencies)
        self.embedding = nn.Linear(input_dim, config.width)
        self.age_offset = nn.Linear(config.width, 1)
        nn.init.zeros_(self.age_offset.weight)
        nn.init.zeros_(self.age_offset.bias)
        self.blocks = nn.ModuleList(MemoryBlock(config) for _ in range(config.layers))
        self.readout = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, config.readout_dim))

    def zero_state(self) -> MemoryState:
        zero = self.frequencies.new_zeros
        return MemoryState(zero((self.config.layers, self.size, self.config.width)), zero(self.size),
                           zero(self.size).bool(), zero(self.size), zero((self.size, 3)),
                           zero(self.config.readout_dim), zero((self.config.heads, self.size + 1)))

    def _encoding(self, ages: Tensor, input_tokens: Tensor) -> tuple[Tensor, Tensor]:
        frames = ages / self.config.camera_period
        near = frames < self.config.recent + TIME_EPS
        phase = frames[:, None] * self.frequencies
        sinusoidal = torch.cat((phase.sin(), phase.cos()), dim=-1) * near[:, None]
        log_age = 2.0 * torch.log1p(ages) / math.log1p(AGE_MAX_S) - 1.0
        learned_life = self.age_offset(input_tokens.detach()).squeeze(-1)
        relative = log_age - learned_life
        log_features = torch.stack((relative, (4.0 * relative).tanh(), (32.0 * relative).tanh(),
                                    torch.ones_like(relative)), dim=-1) * (~near[:, None])
        return sinusoidal, log_features

    def _destination(self, state: MemoryState, scores: Tensor, ages: Tensor) -> int:
        long = self.config.long
        if not bool(state.valid[long]):
            return -1
        empty = (~state.valid[:long]).nonzero().flatten()
        if empty.numel():
            return int(empty[0])
        old = ages[:long] >= self.age_floor
        protected = old & (old.sum() == 1)
        candidates = scores[:long].masked_fill(protected, torch.inf)
        lowest = candidates.min()
        if bool(scores[long] <= lowest):
            return -1
        tied = candidates == lowest
        return int(state.stamp[:long].masked_fill(~tied, torch.inf).argmin())

    def _write(self, tensor: Tensor, new: Tensor, slot: int, axis: int = 0) -> Tensor:
        long = self.config.long
        queue = tensor.movedim(axis, 0)
        carry = queue[:long]
        if slot >= 0:
            carry = torch.cat((carry[:slot], queue[long:long + 1], carry[slot + 1:]))
        return torch.cat((carry, queue[long + 1:], new[None])).movedim(0, axis)

    def forward(self, state: MemoryState, feature: Tensor, now: float, pose: Tensor, *,
                capture: float | None = None, capture_pose: Tensor | None = None,
                replay: MemoryDecision | None = None) -> tuple[MemoryState, MemoryDecision]:
        query_due = capture is not None or now - state.last_query >= self.config.camera_period - TIME_EPS
        if replay is not None and (replay.queried != query_due or replay.captured != (capture is not None)):
            raise ValueError("FMN PPO replay must use the original camera packet sequence")
        if not query_due:
            return state, MemoryDecision(False, False)

        valid = torch.cat((state.valid, state.valid.new_ones(1)))
        age = (now - state.stamp).clamp_min(0.0) * state.valid
        ages = torch.cat((age, age.new_zeros(1)))
        relative_pose = se2_compose_torch(se2_inverse_torch(pose.detach()), state.pose)
        pose_tags = relative_pose_features(torch.cat((relative_pose, relative_pose.new_zeros((1, 3)))))
        query = self.embedding(feature)
        relative, age_features = self._encoding(ages, torch.cat((state.stack[0], query[None])))
        layer_tokens = []
        first_attention = None
        for index, layer in enumerate(self.blocks):
            layer_tokens.append(query)
            query, attention = layer(query, state.stack[index], valid, relative, age_features, pose_tags)
            if index == 0:
                first_attention = attention
        elapsed = min(self.span_seconds, now - state.last_query)
        decay = 2.0 ** (-elapsed / self.span_seconds)
        scores = decay * state.score + first_attention[:, :-1].detach().mean(dim=0)
        result = replace(state, score=scores, readout=self.readout(query), attention=attention.detach(), last_query=now)
        if capture is None:
            return result, MemoryDecision(True, False)

        slot = self._destination(state, scores, age) if replay is None else replay.destination
        if capture_pose is None or not -1 <= slot < self.config.long:
            raise ValueError("FMN camera insertion is missing a capture pose or has an invalid replay slot")
        result = replace(result,
                         stack=self._write(state.stack, torch.stack(layer_tokens), slot, axis=1),
                         stamp=self._write(state.stamp, state.stamp.new_tensor(capture), slot),
                         valid=self._write(state.valid, state.valid.new_tensor(True), slot),
                         score=self._write(scores, scores.new_zeros(()), slot),
                         pose=self._write(state.pose, capture_pose.detach(), slot), last_capture=capture)
        return result, MemoryDecision(True, True, slot)


@dataclass(frozen=True)
class ActorState:
    memory: MemoryState
    odo_hidden: Tensor
    odo_pose: Tensor
    pose_history: Tensor
    depth: Tensor
    tick: int = 0

    def detach(self) -> "ActorState":
        return replace(self, memory=self.memory.detach(), odo_hidden=self.odo_hidden.detach(),
                       odo_pose=self.odo_pose.detach(), depth=self.depth.detach())


@dataclass(frozen=True)
class ActorOutput:
    mean: Tensor
    state: ActorState
    decision: MemoryDecision
    odometer_increment: Tensor


class ForgetMeNotPolicy(nn.Module):
    """Stateful Q1 actor. Forward accepts only the shared onboard observation packet."""

    POSE_HISTORY = 64

    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config
        self.register_buffer("nominal", torch.tensor(NOMINAL, dtype=torch.float32))
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(32 * 3 * 4, config.depth_dim), nn.ELU(),
        )
        self.odometer = SideOdometer(config.odometer_dim)
        self.memory = AttentionMemory(config, FLAT_DIM + config.depth_dim)
        self.actor_head = nn.Sequential(nn.Linear(FLAT_DIM + config.depth_dim + config.readout_dim + 4, 128),
                                        nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, ACTION_DIM))
        nn.init.normal_(self.actor_head[-1].weight, std=0.005)
        nn.init.zeros_(self.actor_head[-1].bias)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), math.log(0.18)))

    def zero_state(self) -> ActorState:
        zero = self.nominal.new_zeros
        return ActorState(self.memory.zero_state(), zero((2, self.config.odometer_dim)), zero(3),
                          zero((0, 3)), zero(self.config.depth_dim))

    def _encode_depth(self, depth: Tensor) -> Tensor:
        valid = depth > 0.0
        scaled = torch.where(valid, depth.clamp_max(5.0) * 0.2, 0.0)
        return self.depth_encoder(torch.stack((scaled, valid.float()))[None])[0]

    def _capture_pose(self, history: Tensor, age: float) -> Tensor:
        # Interpolate positions and the shortest yaw arc at acquisition time.
        offset = min(age / self.config.control_dt, len(history) - 1)
        after = len(history) - 1 - math.floor(offset)
        before = max(after - 1, 0)
        fraction = offset - math.floor(offset)
        after_pose, before_pose = history[after], history[before]
        angle_delta = (before_pose[2] - after_pose[2] + math.pi) % (2.0 * math.pi) - math.pi
        return torch.cat((torch.lerp(after_pose[:2], before_pose[:2], fraction),
                          (after_pose[2] + fraction * angle_delta).view(1)))

    def forward(self, obs: Mapping[str, np.ndarray], state: ActorState | None = None, *,
                replay: MemoryDecision | None = None) -> ActorOutput:
        data = actor_tensors(obs, self.nominal.device)
        state = self.zero_state() if state is None else state
        fields = proprio_fields(data, self.nominal)
        flat = flat_fields(fields, data)
        increment, hidden = self.odometer(fields, state.odo_hidden)
        if state.tick == 0:
            increment = increment * 0.0
        odo_pose = pose_step_torch(state.odo_pose, increment)
        history = torch.cat((state.pose_history[-(self.POSE_HISTORY - 1):], odo_pose.detach()[None]))

        now = state.tick * self.config.control_dt
        age = float(obs["age"][0])
        capture = now - age
        is_valid = bool(obs["valid"][0]) and capture >= -TIME_EPS
        is_new = is_valid and capture > state.memory.last_capture + TIME_EPS
        encoded = self._encode_depth(data["depth"]) if is_new else state.depth
        visible_depth = encoded if is_valid else torch.zeros_like(encoded)
        feature = torch.cat((flat, visible_depth))
        # Keep the position of a delayed observation in the estimated frame at acquisition.
        memory, decision = self.memory(state.memory, feature, now, odo_pose,
                                       capture=capture if is_new else None,
                                       capture_pose=self._capture_pose(history, age) if is_new else None,
                                       replay=replay)
        pose = odo_pose.detach()
        odometry = torch.cat((pose[:2] * 0.2, pose[2:].sin(), pose[2:].cos()))
        mean = self.actor_head(torch.cat((feature, memory.readout, odometry)))
        return ActorOutput(mean, ActorState(memory, hidden, odo_pose, history, encoded, state.tick + 1),
                           decision, increment)

    def distribution(self, mean: Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(mean, self.log_std.clamp(-4.0, 0.5).exp())
