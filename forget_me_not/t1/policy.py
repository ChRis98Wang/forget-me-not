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

from forget_me_not.algorithms.modules.memory import AuxTerrainTarget
from forget_me_not.algorithms.modules.memory_backbones.odometer import (
    MIRROR_STEP_SIGNS, lt_pose_estimate_torch, lt_pose_move_torch,
)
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

    def __init__(self, profile="small", command_mode="velocity", camera="legacy"):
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
        # Rollout constants follow the module to CUDA. Creating them from
        # Python tuples inside the 50 Hz loop forces host-to-device copies.
        self.register_buffer("step_bounds", torch.tensor(a.odometer_step_bounds), persistent=False)
        self.register_buffer("mirror_signs", torch.tensor(MIRROR_STEP_SIGNS), persistent=False)
        # Start close to the T1 IK baseline, not a random absolute posture.
        nn.init.orthogonal_(a.module[-1].weight, gain=0.01)
        nn.init.zeros_(a.module[-1].bias)
        self.depth_dim = cfg.observation_encoders["camera_depth"][-1]
        self.collision_probability = False
        self.dynamic_footholds = False
        self.risk_field_v7 = False
        self.risk_warmup = False
        self.risk_alpha = 1.
        self.residual_only_dim = 0
        self.track_dim = 0
        self.risk_mode = "full"
        self.contact_dim = 0
        self.first_risk_dim = 0
        self.risk_dim = 0  # size of one raw probability map
        self.foothold_memory = False
        self.foothold_mode = "full"  # only changed by offline paired evaluation
        self.patch_dim = self.foothold_dim = self.history_dim = 0
        self.spatial_toys = False
        self.relief_dim = 0
        self.log_std = nn.Parameter(torch.full((12,), -2.6))
        self.critic = nn.Sequential(nn.Linear(44 + self.command_dim + 81 + 3, 256), nn.ELU(),
                                    nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
        self.register_buffer("scale", torch.tensor([.25] * 3 + [1.] * 15 + [.05] * 12 + [1.] * 14))

    def enable_fmn_toys(self, *, precision_walk=False, walk_reward_v3=False):
        """Attach training modules only. The deployable actor and its state stay identical."""
        from .fmn_value import build_critic
        if self.command_mode != "waypoint":
            raise ValueError("FMN toys requires a 5D waypoint")
        if walk_reward_v3 and not precision_walk:
            raise ValueError("V3 requires precision walking")
        self.walk_reward_v3 = walk_reward_v3
        self.gae_lambda = .90 if walk_reward_v3 else .70
        self.critic = build_critic(actor_config(self.profile), self.command_dim)
        self.toy_occ = nn.Linear(self.actor.memory_dim, 81)
        # Start near the observed sparse L0 prior. Keep a gradient to h_k at step one.
        nn.init.normal_(self.toy_occ.weight, std=.02)
        nn.init.constant_(self.toy_occ.bias, -3.)
        if precision_walk:
            # One signed distance per candidate, indexed by [leg, dx, dy].
            # Train only on new camera tokens. No extra state or rollout compute.
            self.toy_clearance = nn.Linear(self.actor.memory_dim, 4 * 7 * 7)
            nn.init.normal_(self.toy_clearance.weight, std=.01)
            nn.init.zeros_(self.toy_clearance.bias)

    @property
    def precision_walk(self):
        return hasattr(self, "toy_clearance")

    @property
    def fmn_toys(self):
        return hasattr(self, "toy_occ")

    @torch.no_grad()
    def enable_spatial_toys(self, mount=None, *, preserve=False):
        """Extend both actor paths with measured V25 relief, keeping the CNN intact.

        Call after an optional old actor transfer and before creating the
        optimizer. Zero new columns on migration to preserve the old actions.
        """
        from .depth import camera_pose
        if self.spatial_toys or self.command_mode != "waypoint" or self.camera != "tof_v25":
            raise ValueError("Spatial toys requires a V25 waypoint actor and one setup call")
        self.relief_mount = camera_pose(self.camera, mount)[0][:2]
        self.relief_dim = 27
        self.depth_dim += self.relief_dim
        for encoder in (self.actor.memory_encoder, self.actor.residual_encoder):
            old = encoder[0]
            wide = nn.Linear(old.in_features + self.relief_dim, old.out_features,
                             device=old.weight.device, dtype=old.weight.dtype)
            wide.weight[:, :old.in_features].copy_(old.weight)
            wide.bias.copy_(old.bias)
            if preserve:
                wide.weight[:, old.in_features:].zero_()
            encoder[0] = wide
        self.spatial_toys = True

    @torch.no_grad()
    def enable_foothold_memory(self, *, preserve=False):
        """Add the V5 ToF patch bank to a V4 actor without changing its old inputs."""
        from . import foothold_memory as fm
        if self.foothold_memory or not self.spatial_toys or self.actor.selection != "attention_score":
            raise ValueError("Foothold memory requires the V4 spatial actor and one setup call")
        self.foothold_memory = True
        self.foothold_dim = fm.POINTS
        self.patch_dim = self.actor.memory_length * fm.WIDTH
        self.history_dim = 3*fm.LAG_TICKS
        self.depth_dim += self.foothold_dim
        for name, buf in zip(("foot_centres", "foot_offsets", "foot_channels"), fm.candidates(self.scale.device)):
            self.register_buffer(name, buf, persistent=False)
        # Keep the last 27 values as the held V4 relief for Play and logging.
        for encoder in (self.actor.memory_encoder, self.actor.residual_encoder):
            old = encoder[0]
            wide = nn.Linear(old.in_features+self.foothold_dim, old.out_features,
                             device=old.weight.device, dtype=old.weight.dtype)
            split = old.in_features-self.relief_dim
            wide.weight[:, :split].copy_(old.weight[:, :split])
            wide.weight[:, -self.relief_dim:].copy_(old.weight[:, split:])
            wide.bias.copy_(old.bias)
            if preserve:
                wide.weight[:, split:-self.relief_dim].zero_()
            encoder[0] = wide

    @torch.no_grad()
    def enable_collision_probability(self, *, dynamic_footholds=False, risk_warmup=False):
        """V6/V7 write forecasts to FMN. V8 routes them only to the action branch."""
        from . import collision_risk as risk
        if self.collision_probability or not self.foothold_memory:
            raise ValueError("Collision probability requires the V5 actor and one setup call")
        if risk_warmup and not dynamic_footholds:
            raise ValueError("V8 requires dynamic footholds")
        self.collision_probability = True
        self.risk_dim = risk.RISK_DIM
        self.contact_dim = 4
        self.dynamic_footholds = dynamic_footholds
        self.risk_warmup = risk_warmup
        self.risk_alpha = 0. if risk_warmup else 1.
        self.first_risk_dim = 4 if risk_warmup else 0
        self.risk_head = risk.RiskHead(self.depth_dim, dynamic=dynamic_footholds,
                                       first_risk_dim=self.first_risk_dim).to(self.scale.device)
        if dynamic_footholds:
            self.track_dim = 28 + 70 + 14  # coords, observed tracks, sweep predictions
        # PPO trains this embedding. Only the proper scoring loss trains
        # the forecast head, preventing reward from shaping its probability.
        fields = risk.POINTS*(2 if risk_warmup else 5) + self.motion_dim + self.track_dim
        self.risk_embedding = nn.Sequential(nn.Linear(fields, risk.EMBED, bias=False), nn.ELU()).to(self.scale.device)
        if risk_warmup:
            # The transient camera cache keeps one raw prediction for diagnostics.
            # The persistent patch bank and Transformer have exactly the V5 layout.
            self.residual_only_dim = risk.EMBED
            encoders = (self.actor.residual_encoder,)
        else:
            extra = 8 + 14 if dynamic_footholds else 0
            self.patch_dim += self.actor.memory_length * (risk.POINTS+self.contact_dim+extra)
            encoders = (self.actor.memory_encoder, self.actor.residual_encoder)
        self.depth_dim += risk.EMBED + self.risk_recorded_dim + self.motion_dim + self.track_dim
        for encoder in encoders:
            old = encoder[0]
            wide = nn.Linear(old.in_features+risk.EMBED, old.out_features,
                             device=old.weight.device, dtype=old.weight.dtype)
            split = old.in_features if risk_warmup else old.in_features - self.foothold_dim - self.relief_dim
            wide.weight[:, :split].copy_(old.weight[:, :split])
            wide.weight[:, split+risk.EMBED:].copy_(old.weight[:, split:])
            wide.bias.copy_(old.bias)
            encoder[0] = wide

    @torch.no_grad()
    def enable_risk_field_v7(self):
        """Attach proprio+ToF-only 2D continuous risk field head + zero-init 12D action residual."""
        from .risk_field_v7 import RiskFieldV7Head, ZeroInitRiskFieldResidual
        if getattr(self, "risk_field_v7", False):
            return
        if not self.dynamic_footholds:
            raise ValueError("RiskField V7 requires dynamic_footholds (V7)")
        dev = self.scale.device
        mem_dim = self.actor._memory_features(torch.zeros(1, self.actor.memory_dim, device=dev)).shape[-1]
        self.risk_field_v7 = True
        self.risk_field_head = RiskFieldV7Head(mem_dim).to(dev)
        self.risk_field_residual = ZeroInitRiskFieldResidual(12, self.log_std.numel()).to(dev)

    @property
    def motion_dim(self):
        return self.contact_dim + self.first_risk_dim

    @property
    def risk_recorded_dim(self):
        return self.risk_dim if self.risk_warmup else 2*self.risk_dim

    @property
    def recorded_dim(self):
        return self.risk_recorded_dim + self.motion_dim + self.track_dim + self.foothold_dim + self.relief_dim

    def _risk_map(self, state, index):
        if not self.collision_probability:
            raise ValueError("Expected a V6 actor")
        start = state.shape[-1] - self.recorded_dim + index*self.risk_dim
        return state[:, start:start+self.risk_dim].reshape(len(state), 4, 7, 7, 2)

    def held_risk(self, state):
        """Latest collision and <1 cm probabilities, before any history fusion."""
        return self._risk_map(state, 0)

    def held_risk_memory(self, state):
        """Probability pair read from *prior* slots. A missing pair is (-1, -1)."""
        if self.risk_warmup:
            raise ValueError("V8 does not retain historical forecasts")
        return self._risk_map(state, 1)

    def held_contact_risk(self, state):
        """Probability of force above threshold at each limb within the next 200 ms."""
        if not self.collision_probability:
            raise ValueError("Expected a V6 actor")
        start = state.shape[-1] - self.recorded_dim + self.risk_recorded_dim
        return state[:, start:start+self.contact_dim]

    def held_first_risk(self, state):
        """V8 first toy hit in the next 200 ms by FL/FR hip-roll innovation sign."""
        if not self.risk_warmup:
            raise ValueError("Expected a V8 actor")
        start = state.shape[-1] - self.recorded_dim + self.risk_recorded_dim + self.contact_dim
        return state[:, start:start+self.first_risk_dim]

    def held_tracks(self, state):
        """V7 centres, passive wheel paths, measured scores and predicted swept risk."""
        if not self.dynamic_footholds:
            raise ValueError("Expected a V7 actor")
        start = state.shape[-1] - self.recorded_dim + self.risk_recorded_dim + self.motion_dim
        raw = state[:, start:start+self.track_dim]
        return (raw[:, :8].reshape(-1, 4, 2), raw[:, 8:28].reshape(-1, 2, 5, 2),
                raw[:, 28:98].reshape(-1, 2, 7, 5), raw[:, 98:].reshape(-1, 2, 7))

    def risk_features(self, base, feet, prior, local, tracks=None):
        """Predict once per new frame. History is a separate actor cue.

        Keep past predictions out of the forecast model itself, so revisiting
        a location cannot recursively turn a guess into a confident label.
        """
        from .collision_risk import probabilities
        if prior is None and not self.risk_warmup:
            raise ValueError("V6 needs aligned prior risk maps for replay")
        visual = base
        if self.dynamic_footholds:
            if tracks is None or tracks.shape[-1] != 98:
                raise ValueError("V7 requires the recorded query coordinates and wheel observations")
            visual = torch.cat((base, tracks), -1)
        if self.risk_warmup:
            # Neither the auxiliary losses nor their labels update the backbone.
            visual = visual.detach()
        logits = self.risk_head(visual, feet)
        prob = probabilities(logits.detach())
        motion = self.risk_head.motion(torch.cat((visual, local, prob.flatten(-2)), -1))
        forecasts = motion.detach().float().sigmoid()
        extra = ()
        if self.dynamic_footholds:
            sweep = self.risk_head.sweep(visual)
            motion = torch.cat((motion, sweep), -1)
            extra = (tracks, sweep.detach().float().sigmoid())
        evidence, history = prob, ()
        if not self.risk_warmup:
            if self.risk_mode != "full":
                prior = torch.full_like(prior, -1.)
            present = (prior[..., :1] >= 0.).float()
            evidence = torch.cat((prob, prior.clamp_min(0.), present), -1)
            history = (prior.flatten(-2),)
        action_forecasts = forecasts
        if self.risk_warmup and self.risk_mode == "pooled":
            # Matched evaluation: retain overall first-hit probability but
            # remove the sign contrast. Keep the logged raw forecasts intact.
            limbs, first = forecasts.split((self.contact_dim, self.first_risk_dim), dim=-1)
            action_forecasts = torch.cat((limbs, first.mean(-1, keepdim=True).expand_as(first)), -1)
        embedded = self.risk_embedding(torch.cat((evidence.flatten(-2), action_forecasts, *extra), -1))
        if self.risk_mode == "off":
            embedded = torch.zeros_like(embedded)
        split = base.shape[-1] - self.foothold_dim - self.relief_dim
        return torch.cat((base[..., :split], embedded, prob.flatten(-2), *history,
                          forecasts, *extra, base[..., split:]), -1), logits, motion

    def policy_vision(self, vision):
        """Omit raw maps. V8 applies the current rollout gate even to held frames."""
        if not self.collision_probability:
            return vision
        if self.risk_warmup:
            end = vision.shape[-1] - self.recorded_dim
            start = end - self.residual_only_dim
            embedded = vision[..., start:end]
            if self.risk_alpha == 0. or self.risk_mode == "off":
                embedded = torch.zeros_like(embedded)
            else:
                embedded = self.risk_alpha * embedded
            return torch.cat((vision[..., :start], vision[..., -(self.foothold_dim+self.relief_dim):],
                              embedded), -1)
        return torch.cat((vision[..., :-self.recorded_dim],
                          vision[..., -(self.foothold_dim+self.relief_dim):]), -1)

    def memory_inputs(self, features):
        """The V8 gate has no path into the Transformer, even at full strength."""
        return features[..., :-self.residual_only_dim] if self.residual_only_dim else features

    def held_footholds(self, state):
        """Signed FL/FR/RL/RR scores supplied to both actor paths on this control tick."""
        if not self.foothold_memory:
            raise ValueError("Expected a V5 actor")
        return state[:, -self.relief_dim-self.foothold_dim:-self.relief_dim].reshape(len(state), 4, 7, 7)

    def patch_bank(self, state):
        start = self.actor.state_dim
        return state[:, start:start+self.patch_dim].view(len(state), self.actor.memory_length, -1)

    def visual_features(self, image, relief=None, footholds=None):
        """Process only new frames. A cached grid is the same sensor transform used on rollout."""
        cnn = self.actor.observation_encoders["actor_obs_camera_depth"](self.encode_depth(image))
        if not self.spatial_toys:
            return cnn
        if relief is None:
            from .spatial_tof import relief_grid
            relief = relief_grid(image, mount_xy=self.relief_mount) / .04
        if self.foothold_memory:
            if footholds is None:
                raise ValueError("V5 replay requires the recorded, pose-aligned foothold scores")
            return torch.cat((cnn, footholds, relief), dim=-1)
        return torch.cat((cnn, relief), dim=-1)

    def load_deployment(self, ckpt):
        """Never construct or run a privileged memory critic for evaluation."""
        training = ckpt.get("training", {})
        dynamic = training.get("dynamic_footholds", False)
        warmup = training.get("risk_warmup", False)
        if warmup:
            alpha = training.get("risk_alpha")
            if (warmup is not True or dynamic is not True or training.get("first_risk_version") != 1
                    or type(alpha) not in (int, float) or not 0. <= alpha <= 1.):
                raise ValueError("V8 requires dynamic footholds, first_risk_version=1 and risk_alpha in [0, 1]")
        if (dynamic != ckpt.get("env", {}).get("walk_reward_v7", False)
                or dynamic and not training.get("collision_probability")):
            raise ValueError("Inconsistent V7/V8 dynamic foothold metadata")
        if "deployment" in ckpt:
            if warmup != (ckpt["deployment"] == "t1_precision_warmup_v1"):
                raise ValueError("Inconsistent V8 deployment schema")
            if (dynamic and not warmup) != (ckpt["deployment"] == "t1_precision_dynamic_v1"):
                raise ValueError("Inconsistent V7 deployment schema")
        if ckpt.get("training", {}).get("spatial_toys"):
            self.enable_spatial_toys(ckpt["env"].get("mount"))
        if ckpt.get("training", {}).get("foothold_memory"):
            self.enable_foothold_memory()
        if ckpt.get("training", {}).get("collision_probability"):
            from .collision_risk import COLLISION_METADATA
            if any(ckpt["training"].get(k) != v for k, v in COLLISION_METADATA.items()):
                raise ValueError("Invalid V6 probability schema")
            self.enable_collision_probability(dynamic_footholds=dynamic, risk_warmup=warmup)
            if warmup:
                self.risk_alpha = float(alpha)
        weights = ckpt["model"]
        if ckpt.get("training", {}).get("fmn_toys"):
            self.critic = None
            weights = {k: v for k, v in weights.items()
                       if not k.startswith(("critic.", "toy_occ.", "toy_clearance."))}
        self.load_state_dict(weights, strict=True)

    def load_transfer(self, state_dict, source_mode):
        """Load weights for a fresh run. Normal checkpoint resumes always load strictly."""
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
        """One row per robot: FMN cache, GRU, optional ToF patches, held visual features."""
        return self.scale.new_zeros((batch_size, self.actor.state_dim + self.patch_dim + self.history_dim + self.depth_dim))

    def value(self, proprio, command, height, velocity):
        if self.fmn_toys:
            raise ValueError("Use online_value with the critic's own history")
        x = torch.cat((proprio * self.scale, self.encode_command(command), 5 * height, velocity), -1)
        return self.critic(x).squeeze(-1)

    def _rollout_odometer(self, x, odo):
        """Same mirrored GRU and LT pose as _side_odometer_step, in one batch."""
        a = self.actor
        width = a.odometer_hidden_dim
        h, mirrored, total, started = odo.split((width, width, 3, 1), -1)
        hidden = a._side_odometer_gate(x, torch.cat((h, mirrored)))
        raw = a.odometer_increment_scale * a.odo_head(hidden)
        bounded = self.step_bounds * torch.tanh(raw / self.step_bounds)
        left, right = bounded.chunk(2)
        step = .5 * (started * left + self.mirror_signs * (started * right))
        # T1 reference_step=none. Keep all six dimensions of the upstream
        # odometer and leave the stationary reference displacement at zero.
        step = torch.cat((step[:, :3], torch.zeros_like(step[:, 3:])), -1)
        total = lt_pose_move_torch(total, step)
        increments = torch.cat((step, lt_pose_estimate_torch(total)), -1)
        state = torch.cat((*hidden.chunk(2), total, torch.ones_like(started)), -1)
        return increments, state[None]

    def _tick_features(self, proprio, command, depth, fresh, state, fresh_ids, *, inplace=False, depth_age=None, query_geometry=None):
        """Compute all 50 Hz features together and encode only newly delivered frames."""
        a = self.actor
        n = a.state_dim - a.odometer_side_state_dim
        memory, odo, _, history, vision = state.split(
            (n, a.odometer_side_state_dim, self.patch_dim, self.history_dim, self.depth_dim), dim=-1)
        p = proprio * self.scale
        encoded_command = self.encode_command(command)
        x = a.odo_encoder(torch.cat((p, a.mirror_observation(p)), dim=0))
        # Recurrent Linear and LayerNorm save their inputs for backward.
        # A tiny view would pin the whole 200-token state for every 50 Hz tick.
        if torch.is_grad_enabled():
            odo = odo.clone()
        if inplace and a.odometer_integrate == "lt_pose" and a.odometer_reference_step == "none":
            increments, next_odo = self._rollout_odometer(x, odo)
        else:
            increments, next_odo = a._side_odometer_step(
                torch.cat(x.chunk(2), dim=-1), odo[None], a.reference_step_input(p)
            )
        ids = fresh.nonzero(as_tuple=True)[0] if fresh_ids is None else fresh_ids
        next_history = history
        if self.foothold_memory:
            from . import foothold_memory as fm
            next_history = fm.advance_history(history, increments[:, :3])
            if inplace:
                history.copy_(next_history)
        captured = bonus = None
        count = len(ids)
        full = count > 0 and count == len(p)
        if count:
            if not full:
                ids = torch.as_tensor(ids, dtype=torch.long).to(p.device, non_blocking=True)
            image = (depth if full else depth.index_select(0, ids)).flatten(1)
            if self.foothold_memory:
                from . import spatial_tof
                offset = None if depth_age is None else fm.exposure_pose(next_history, depth_age, None if full else ids)
                relief, scores = spatial_tof.foothold_grids(image, mount_xy=self.relief_mount, exposure_pose=offset)
                captured = fm.encode(scores)
                centres = tracks = None
                if self.dynamic_footholds:
                    from .dynamic_footholds import wheel_tracks
                    if query_geometry is None:
                        raise ValueError("V7 requires live gait query coordinates on fresh frames")
                    query = query_geometry if full else query_geometry.index_select(0, ids)
                    centres = query[:, :8].view(count, 4, 2)
                    tracks = wheel_tracks(query[:, 8:].reshape(count, 2, 5, 2))
                geometry = (self.foot_centres if centres is None else centres, self.foot_offsets, self.foot_channels)
                remember = self.collision_probability and not self.risk_warmup
                feet, bonus, *past = fm.lookup(a, memory, self.patch_bank(state), increments[:, :3],
                                               None if full else ids, geometry, risk=remember, tracks=tracks)
                if self.foothold_mode != "full":
                    bonus = None  # use original attention-only ranking
                    if self.foothold_mode == "off":
                        feet = torch.zeros_like(feet)
                latent = self.visual_features(image, relief/.04, feet)
                if self.collision_probability:
                    from .collision_risk import store
                    local = torch.cat((p, encoded_command), -1)
                    if not full:
                        local = local.index_select(0, ids)
                    evidence = None
                    if self.dynamic_footholds:
                        observed = past[1] if self.foothold_mode != "off" else torch.zeros_like(past[1])
                        evidence = torch.cat((query, observed), -1)
                    latent, _, _ = self.risk_features(latent, feet, past[0], local, evidence)
                    if remember:
                        sweep = self.held_tracks(latent)[-1] if self.dynamic_footholds else None
                        captured = store(captured, self.held_risk(latent).flatten(1, 3), feet,
                                         self.held_contact_risk(latent), centres, sweep)
            else:
                latent = self.visual_features(image)
            if inplace:
                if full:
                    vision.copy_(latent)
                else:
                    vision.index_copy_(0, ids, latent)
            else:
                vision = latent if full else vision.index_copy(0, ids, latent)
        features = torch.cat((p, encoded_command, self.policy_vision(vision)), dim=-1)
        residual = a.residual_encoder(features)
        token = None
        if count:
            inputs = self.memory_inputs(features)
            token = a.memory_encoder(inputs if full else inputs.index_select(0, ids))
        if inplace:
            odo.copy_(next_odo[0])
        return memory, next_odo, vision, increments, residual, token, ids, captured, bonus, next_history

    @torch.no_grad()
    def sample_inplace(self, proprio, command, depth, fresh, state, fresh_ids=None, *, kv=None, depth_age=None, query_geometry=None):
        """Sample a rollout tick in the caller's live state. Snapshot before collection.

        The caller resets finished rows. As in act(), fresh_ids, if supplied,
        are the indices of the True entries of fresh, in ascending order.
        """
        a = self.actor
        memory, _, _, increments, residual, token, ids, captured, bonus, _ = self._tick_features(
            proprio, command, depth, fresh, state, fresh_ids, inplace=True, depth_age=depth_age,
            query_geometry=query_geometry)
        step = increments[:, :3]
        count = len(ids)
        full = count == len(state)
        if not full:
            # Move only the small pose tags, never the held Transformer cache.
            # The backbone advances fresh rows itself, exactly once.
            tags = a._split_pose(memory)
            valid = memory[:, a.cache_state_dim - a.memory_length:a.cache_state_dim] > .5
            moved = pose_advance_torch(tags, step) * valid[:, None]
            tags.copy_(torch.where(fresh[:, None, None], tags, moved) if count else moved)

        choice = state.new_zeros((len(state), a.long_term_length), dtype=torch.bool)
        chunk = kv.chunk if kv is not None else 128
        for start in range(0, count, chunk):
            # Bound peak memory even on synchronized first frames.
            part = slice(start, start + chunk)
            rows = part if full else ids[part]
            a._pose_step = step[part] if full else step.index_select(0, rows)
            if kv is not None:
                # The cached attention path edits just the selected slots in
                # the live bank. Never gather 200 x 6 complete layer inputs.
                active = memory
            else:
                active = memory[part] if full else memory.index_select(0, rows)
                active[:, a.cache_state_dim + a.memory_dim] = a.frame_stride
            _, new, selected = a._backbone_step(
                token[part], active[None], sequence_grad=True, return_choice=True,
                kv=kv.rows(a, rows) if kv is not None else None,
                retention_bonus=None if bonus is None else bonus[part])
            if kv is None:
                memory[rows] = new[0]
            choice[rows] = selected
            del active, new

        if captured is not None:
            from .foothold_memory import advance
            advance(self.patch_bank(state), ids, a.long_term_length, choice if full else choice[ids], captured)

        # Skip the auxiliary training decoders. Keep the same action head.
        readout = memory[:, a.cache_state_dim:a.cache_state_dim + a.memory_dim]
        mem_feat = a._memory_features(readout)
        combined = a._combine_memory(mem_feat, residual)
        mean = a.module(a._with_estimate(combined, increments))
        if getattr(self, "risk_field_v7", False):
            from .risk_field_v7 import anisotropic_dilate_and_sample_12d
            rf_logits = self.risk_field_head(mem_feat)
            mean = mean + self.risk_field_residual(anisotropic_dilate_and_sample_12d(rf_logits))
        return mean, state, choice

    def act(self, proprio, command, depth, fresh, state, *, replay_choice=None, fresh_ids=None, depth_age=None,
            query_geometry=None):
        """Process one 20 ms tick. Inputs are batched; depth is optical Z in metres.

        During replay pass each tick's original aux['choice']. Reset done rows to
        zero before the next episode. Detach state only at rollout boundaries.
        For V5, depth_age is the per-robot delivery minus exposure time
        rounded to 20 ms ticks. Omit only for synchronous images.
        When the CPU already knows which rows got a frame, pass their indices
        in fresh_ids (equivalent to fresh.nonzero().flatten().tolist()). This
        avoids a device-to-host synchronization on each CUDA control tick.
        """
        a = self.actor
        memory, next_odo, vision, increments, residual, token, ids, captured, bonus, history = self._tick_features(
            proprio, command, depth, fresh, state, fresh_ids, depth_age=depth_age, query_geometry=query_geometry)
        step = increments[:, :3]
        count = len(ids)
        full = count > 0 and count == len(state)
        if count:
            # Only change the counter on a private copy. index_select already
            # returns independent storage for asynchronous arrivals.
            active = memory.clone() if full else memory.index_select(0, ids)
            active[:, a.cache_state_dim + a.memory_dim] = a.frame_stride
            a._pose_step = step.detach() if full else step.detach().index_select(0, ids)
            if replay_choice is not None and not full:
                replay_choice = replay_choice.index_select(0, ids)
            _, new, selected = a._backbone_step(
                token, active[None], sequence_grad=True, return_choice=True,
                replay_choice=replay_choice, retention_bonus=bonus,
            )
        patches = state[:, a.state_dim:a.state_dim+self.patch_dim].detach()
        if captured is not None:
            from .foothold_memory import advance
            patches = patches.clone()
            advance(patches.view(len(state), a.memory_length, -1), ids, a.long_term_length, selected, captured)
        if full:
            # The backbone already advanced every pose and produced every row.
            updated = torch.cat((new[0], next_odo[0], patches, history, vision), -1)
            choice = selected
        else:
            # Hold the cache and move pose tags on non-camera ticks. Assemble
            # once, then patch any fresh rows before using the new tensor.
            valid = memory[:, a.cache_state_dim - a.memory_length:a.cache_state_dim] > .5
            tags = pose_advance_torch(a._split_pose(memory), step.detach()) * valid[:, None]
            updated = torch.cat((memory[:, :-3*a.memory_length], tags.flatten(1), next_odo[0], patches, history, vision), -1)
            choice = state.new_zeros((len(state), a.long_term_length), dtype=torch.bool)
            if count:
                updated[:, :memory.shape[-1]].index_copy_(0, ids, new[0])
                choice.index_copy_(0, ids, selected)
        readout = updated[:, a.cache_state_dim:a.cache_state_dim + a.memory_dim]
        if torch.is_grad_enabled():
            readout = readout.clone()
        head = a._with_estimate(a._head_input(readout, residual), increments)
        mean = a.module(head)
        rf_logits = None
        if getattr(self, "risk_field_v7", False):
            from .risk_field_v7 import anisotropic_dilate_and_sample_12d
            rf_logits = self.risk_field_head(a._memory_features(readout))
            mean = mean + self.risk_field_residual(anisotropic_dilate_and_sample_12d(rf_logits))
        aux = dict(height=a.aux_terrain_prediction, velocity=a.aux_odometry_prediction,
                   stationary=a.aux_stationary_logit, step=step, choice=choice)
        if rf_logits is not None:
            aux["risk_field_logits"] = rf_logits
        return mean, updated, aux
