"""Run the author's Torch ForgetMeNotMemory on an asynchronous T1 sensor stream.

Only a newly arrived depth image creates a token. At intermediate control
ticks the GRU still updates the old tokens' poses, and the residual branch
sees the latest proprioception (including the gait clock).
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import yaml

from .depth import FAR, NEAR
from .toy_memory import STATE, ToyMemory

from forget_me_not.algorithms.modules.memory import AuxTerrainTarget
from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import (
    ForgetMeNotMemory, pose_advance_torch,
)


@lru_cache(maxsize=1)
def _preset():
    config = Path(__file__).resolve().parents[2] / "configs/stones/fgn.yaml"
    if not config.is_file():  # Installed wheel has the exact actor subtree.
        with Path(__file__).with_name("assets").joinpath("stones_actor.yaml").open() as f:
            return yaml.safe_load(f)
    with config.open() as f:
        return yaml.safe_load(f)["algo"]["config"]["module_dict"]["actor"]


def actor_config(profile):
    cfg = deepcopy(_preset())
    if profile == "small":
        # Preserve the full 40 + 160 temporal capacity even on CPU.
        cfg.update(txl_d_model=64, txl_nhead=4, txl_num_layers=2,
                   txl_dim_feedforward=128, obs_encoding_dim=96)
        cfg["layer_config"]["hidden_dims"] = [128, 64]
        cfg["odometer"].update(hidden_dim=64, encoding_dim=64)
    elif profile != "paper":
        raise ValueError("profile should be small or paper")
    cfg["output_dim"] = [12]
    cfg["odometer"]["input_terms"] = ["proprio"]
    cfg["odometer"]["gyro_waist_dofs"] = []
    for key in ("odometer", "layer_config"):
        cfg[key] = SimpleNamespace(**cfg[key])
    return SimpleNamespace(**cfg)


def _mirror():
    # Reflection across the sagittal plane. Angular velocity is axial.
    indices, sign = list(range(6)), [-1, 1, -1, 1, -1, 1]
    for offset in (6, 18, 30):
        for leg in (1, 0, 3, 2):
            indices.extend(range(offset + leg * 3, offset + leg * 3 + 3))
            sign.extend([-1, 1, 1])
    # Left/right reflection is a half-cycle shift of a diagonal trot.
    return indices + [42, 43], sign + [-1, -1]


class T1Policy(nn.Module):
    """Asymmetric actor-critic. Only value() has access to simulation labels."""

    def __init__(self, profile="small", command_mode="velocity", camera="legacy", *,
                 toy_memory=False, mount=None, pitch_deg=None, delayed=True):
        super().__init__()
        self.profile = profile
        self.camera = camera
        if command_mode not in ("velocity", "waypoint"):
            raise ValueError(f"Unsupported command mode {command_mode!r}")
        self.command_mode = command_mode
        self.command_dim = 5 if command_mode == "waypoint" else 3
        if command_mode == "waypoint":
            self.register_buffer("waypoint_scale", torch.tensor([.2, .2, 1., 1., .02]), persistent=False)
        cfg = actor_config(profile)
        terms = {"proprio": 44, "command": self.command_dim, "camera_depth": 42 * 72}
        self.actor = a = ForgetMeNotMemory(
            {"actor_obs": sum(terms.values())}, cfg, {"actor_obs": 1},
            obs_term_dims={"actor_obs": terms},
            obs_term_shapes={"actor_obs": {"camera_depth": (1, 42, 72)}},
            aux_terrain_target=AuxTerrainTarget(0, 81, tuple(range(45, 81)), tuple(range(36))),
        )
        a.set_odometer_mirror(*_mirror())
        a.init_backbone_parameters()
        a.init_side_odometer()
        # Start close to the T1 IK baseline, not a random absolute posture.
        nn.init.orthogonal_(a.module[-1].weight, gain=0.01)
        nn.init.zeros_(a.module[-1].bias)
        self.depth_dim = cfg.observation_encoders["camera_depth"][-1]
        self.log_std = nn.Parameter(torch.full((12,), -2.6))
        self.critic = nn.Sequential(nn.Linear(44 + self.command_dim + 81 + 3, 256), nn.ELU(),
                                    nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
        self.register_buffer("scale", torch.tensor([.25] * 3 + [1.] * 15 + [.05] * 12 + [1.] * 14))

        self.toy = None
        if toy_memory:
            if camera != "tof_v25":
                raise ValueError("Toy memory needs the fixed V25 intrinsics")
            self.toy = ToyMemory(self.command_dim, a.memory_dim, mount, pitch_deg, delayed)

    @classmethod
    def from_checkpoint(cls, ckpt):
        env = ckpt["env"]
        model = cls(ckpt["profile"], env.get("command_mode", "velocity"), env.get("camera", "legacy"),
                    toy_memory=ckpt.get("training", {}).get("toy_memory", False),
                    mount=env.get("mount"), pitch_deg=env.get("pitch_deg"),
                    delayed=env.get("vision_dr") == "v25")
        model.load_state_dict(ckpt["model"], strict=True)
        return model

    def load_transfer(self, state_dict, source_mode):
        """Load weights for a fresh run. Normal checkpoint resumes always load strictly."""
        source_toy = any(k.startswith("toy.") for k in state_dict)
        if self.toy is not None and not source_toy:
            # Initialize only the new sensor branch. Keep strict validation
            # of every source key and all ordinary checkpoint resumes.
            state_dict = dict(state_dict, **{"toy."+k: v for k, v in self.toy.state_dict().items()})
        if source_mode == self.command_mode:
            return self.load_state_dict(state_dict, strict=True)
        if (source_mode, self.command_mode) != ("velocity", "waypoint"):
            raise ValueError(f"Unsupported command transfer {source_mode!r} to {self.command_mode!r}")
        # Only these projections consume [proprio, command, vision or critic labels].
        # Preserve both flanks and initialize the new columns to zero, equivalent
        # to the source policy evaluated with a zero velocity command.
        weights = state_dict.copy()
        start = self.scale.numel()
        for name in ("actor.memory_encoder.0.weight", "actor.residual_encoder.0.weight", "critic.0.weight"):
            old = weights.get(name)
            rows, width = self.get_parameter(name).shape
            if old is None or old.shape != (rows, width - self.command_dim + 3):
                raise ValueError(f"Expected a matching velocity checkpoint at {name}")
            weights[name] = torch.cat((old[:, :start], old.new_zeros((rows, self.command_dim)), old[:, start+3:]), 1)
        if source_toy and self.toy is not None:
            # Local features are followed by the command, with no trailing columns.
            name = "toy.correct.0.weight"
            old = weights.get(name)
            rows, width = self.get_parameter(name).shape
            if old is None or old.shape != (rows, width - self.command_dim + 3):
                raise ValueError(f"Expected a matching velocity checkpoint at {name}")
            weights[name] = torch.cat((old[:, :-3], old.new_zeros((rows, self.command_dim))), 1)
        return self.load_state_dict(weights, strict=True)

    def encode_depth(self, image):
        """V25 keeps the complete 0.25–6 m interval, including its far return."""
        if self.camera == "tof_v25":
            return (image.clamp(NEAR, FAR) - (NEAR+FAR)/2) / ((FAR-NEAR)/2)
        return (image.clamp(.2, 4.) - 2.1) / 1.9

    def encode_command(self, command):
        """Normalize heading-frame xy by 5 m and remaining time by 50 s at the network boundary."""
        if command.shape[-1] != self.command_dim:
            raise ValueError(f"Expected {self.command_dim} values for {self.command_mode} commands")
        return command * self.waypoint_scale if self.command_mode == "waypoint" else command

    def initial(self, batch_size):
        """Per-robot TXL, GRU, latest CNN feature and optional obstacle buffer."""
        width = self.actor.state_dim + self.depth_dim + (STATE if self.toy is not None else 0)
        return self.scale.new_zeros((batch_size, width))

    def value(self, proprio, command, height, velocity):
        x = torch.cat((proprio * self.scale, self.encode_command(command), 5 * height, velocity), -1)
        return self.critic(x).squeeze(-1)

    def act(self, proprio, command, depth, fresh, state, *, replay_choice=None, fresh_ids=None,
            replay_evidence=None):
        """Process one 20 ms tick. Inputs are batched; depth is optical Z in metres.

        During replay pass each tick's original aux['choice']. Reset done rows to
        zero before the next episode. Detach state only at rollout boundaries.
        When the CPU already knows which rows got a frame, pass their indices
        in fresh_ids (equivalent to fresh.nonzero().flatten().tolist()). This
        avoids a device-to-host synchronization on each CUDA control tick.
        """
        if self.toy is not None:
            state, toy_state = state[:, :-STATE], state[:, -STATE:]
        mean, updated, aux = self.base_act(proprio, command, depth, fresh, state,
                                           replay_choice=replay_choice, fresh_ids=fresh_ids)
        if self.toy is not None:
            delta, logits, toy_state = self.toy_act(proprio, command, depth, fresh, updated, toy_state,
                                                   aux["step"], fresh_ids, replay_evidence)
            updated = torch.cat((updated, toy_state), -1)
            mean = mean + delta
            aux.update(toy_delta=delta, toy_logits=logits)
        return mean, updated, aux

    def toy_act(self, proprio, command, depth, fresh, updated, toy_state, step, fresh_ids, evidence=None):
        if evidence is None:
            ids = fresh.nonzero(as_tuple=True)[0] if fresh_ids is None else fresh_ids
            full = len(ids) == len(proprio)
            image = None
            if full:
                image = depth
            elif len(ids):
                ids = torch.as_tensor(ids, dtype=torch.long).to(depth.device, non_blocking=True)
                image = depth.index_select(0, ids)
            toy_state, evidence = self.toy.observe(toy_state, step.detach(), image, ids, full=full)
        start = self.actor.cache_state_dim
        readout = updated[:, start:start + self.actor.memory_dim]
        if torch.is_grad_enabled():
            readout = readout.clone()
        delta, logits = self.toy(evidence, readout, proprio*self.scale, self.encode_command(command))
        return delta, logits, toy_state

    def base_act(self, proprio, command, depth, fresh, state, *, replay_choice=None, fresh_ids=None):
        """Original FMN update, allowing large rollouts to chunk the TXL only."""
        a = self.actor
        n = a.state_dim - a.odometer_side_state_dim
        memory, odo, vision = state.split((n, a.odometer_side_state_dim, self.depth_dim), dim=-1)
        p = proprio * self.scale
        x = a.odo_encoder(torch.cat((p, a.mirror_observation(p)), dim=0))
        # Recurrent Linear and LayerNorm save their inputs for backward.
        # A tiny view would pin the whole 200-token state for every 50 Hz tick.
        if torch.is_grad_enabled():
            odo = odo.clone()
        increments, next_odo = a._side_odometer_step(
            torch.cat(x.chunk(2), dim=-1), odo[None], a.reference_step_input(p)
        )
        step = increments[:, :3]
        ids = fresh.nonzero(as_tuple=True)[0] if fresh_ids is None else fresh_ids
        count = len(ids)
        full = count > 0 and count == len(p)
        if count:
            if not full:
                ids = torch.as_tensor(ids, dtype=torch.long).to(p.device, non_blocking=True)
            image = (depth if full else depth.index_select(0, ids)).flatten(1)
            latent = a.observation_encoders["actor_obs_camera_depth"](self.encode_depth(image))
            vision = latent if full else vision.index_copy(0, ids, latent)
        features = torch.cat((p, self.encode_command(command), vision), dim=-1)
        residual = a.residual_encoder(features)
        if count:
            token = a.memory_encoder(features if full else features.index_select(0, ids))
            # Only change the counter on a private copy. index_select already
            # returns independent storage for asynchronous arrivals.
            active = memory.clone() if full else memory.index_select(0, ids)
            active[:, a.cache_state_dim + a.memory_dim] = a.frame_stride
            a._pose_step = step.detach() if full else step.detach().index_select(0, ids)
            if replay_choice is not None and not full:
                replay_choice = replay_choice.index_select(0, ids)
            _, new, selected = a._backbone_step(
                token, active[None], sequence_grad=True, return_choice=True,
                replay_choice=replay_choice,
            )
        if full:
            # The backbone already advanced every pose and produced every row.
            updated = torch.cat((new[0], next_odo[0], vision), -1)
            choice = selected
        else:
            # Hold the cache and move pose tags on non-camera ticks. Assemble
            # once, then patch any fresh rows before using the new tensor.
            valid = memory[:, a.cache_state_dim - a.memory_length:a.cache_state_dim] > .5
            tags = pose_advance_torch(a._split_pose(memory), step.detach()) * valid[:, None]
            updated = torch.cat((memory[:, :-3*a.memory_length], tags.flatten(1), next_odo[0], vision), -1)
            choice = p.new_zeros((len(p), a.long_term_length), dtype=torch.bool)
            if count:
                updated[:, :n].index_copy_(0, ids, new[0])
                choice.index_copy_(0, ids, selected)
        readout = updated[:, a.cache_state_dim:a.cache_state_dim + a.memory_dim]
        if torch.is_grad_enabled():
            readout = readout.clone()
        head = a._with_estimate(a._head_input(readout, residual), increments)
        mean = a.module(head)
        aux = dict(height=a.aux_terrain_prediction, velocity=a.aux_odometry_prediction,
                   stationary=a.aux_stationary_logit, step=step, choice=choice)
        return mean, updated, aux
