"""Training-only FMN critic with independent memory and simulator pose tags."""
from copy import deepcopy

import torch
from torch import nn

from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import (
    ForgetMeNotMemory, pose_advance_torch,
)
from forget_me_not.algorithms.modules.memory_backbones.transformer_xl import relative_encodings


def build_critic(cfg, command_dim=5):
    """Torch counterpart of the stones copy_actor / true_step configuration."""
    cfg = deepcopy(cfg)
    cfg.input_dim, cfg.output_dim = ["critic_obs"], [1]
    cfg.observation_encoders = {"terrain_height_samples": [64]}
    cfg.observation_encoder_cnn_channels = [4, 8]
    cfg.observation_encoder_cnn_strides = None
    cfg.aux_terrain_decoder = cfg.aux_standing_head = False
    cfg.aux_odometry_head = 0
    cfg.odometer = None
    cfg.txl_age_code = "sine"
    cfg.txl_pose_step_term = "odometer_step_true"
    terms = dict(proprio=44, command=command_dim, velocity=3,
                 terrain_height_samples=81, odometer_step_true=3)
    critic = ForgetMeNotMemory(
        {"critic_obs": sum(terms.values())}, cfg, {"critic_obs": 1},
        obs_term_dims={"critic_obs": terms},
        obs_term_shapes={"critic_obs": {"terrain_height_samples": (1, 9, 9)}},
    )
    # Match the upstream RecurrentCritic initialization. The pose projections
    # and transformer-specific scales are initialized by the backbone last.
    for layer in critic.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            nn.init.orthogonal_(layer.weight, gain=1. if layer is critic.module[-1] else 2**.5)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    critic.init_backbone_parameters()
    table = relative_encodings(critic.code_count, critic.d_model, positions=critic.code_positions())
    critic.register_buffer("relative_table", table, persistent=False)
    return critic


def features(critic, scaled_p, encoded_cmd, height, velocity):
    """Privileged observations for the value function. Displacements only tag the bank."""
    terrain = critic.observation_encoders["critic_obs_terrain_height_samples"](5. * height)
    return torch.cat((scaled_p, encoded_cmd, velocity, terrain), dim=-1)


@torch.no_grad()
def online_value(model, obs, state, step, fresh_ids, *, peek=False, kv=None):
    """Advance the critic in place, or peek at a bootstrap value without consuming it.

    Keep a separate copy of the rollout's initial state for PPO. Only rows with
    a new camera frame need to move their full layer caches on this tick.
    """
    c = model.critic
    x = features(c, obs["proprio"] * model.scale, model.encode_command(obs["command"]),
                 obs["height"], obs["velocity"])
    ids = torch.as_tensor(fresh_ids, dtype=torch.long, device=state.device)
    choices = state.new_zeros((len(state), c.long_term_length), dtype=torch.bool)
    _, flags, readout, _ = c._unpack(state[None])
    if peek:
        readout = readout.clone()
    elif len(ids) < len(state):
        # The full backbone advances pose tags for fresh rows itself.
        tags = c._split_pose(state)
        moved = pose_advance_torch(tags, step) * (flags[:, None] > .5)
        if len(ids):
            moved.index_copy_(0, ids, tags.index_select(0, ids))
        tags.copy_(moved)
    # A bootstrap peek must not consume a frame or edit the live cache.
    if peek:
        kv = None
    full = len(ids) == len(state)
    chunk = kv.chunk if kv is not None else 128
    for start in range(0, len(ids), chunk):
        part = slice(start, start + chunk)
        rows = part if full else ids[part]
        if kv is not None:
            active = state
        else:
            active = state[part].clone() if full else state.index_select(0, rows)
            active[:, c.cache_state_dim + c.memory_dim] = c.frame_stride
        token = c.memory_encoder(x[rows])
        c._pose_step = step[rows]
        current, updated, chosen = c._backbone_step(
            token, active[None], return_choice=True, kv=kv.rows(c, rows) if kv is not None else None)
        choices[rows] = chosen
        if peek:
            readout[rows] = current
        elif kv is None:
            # readout is a view of the same storage and receives this update.
            state[rows] = updated[0]
        del active, updated
    value = c.module(c._head_input(readout, c.residual_encoder(x))).squeeze(-1)
    return value, state, choices
