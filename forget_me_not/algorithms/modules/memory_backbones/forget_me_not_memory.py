import math

import torch
from torch import nn
from torch.nn import functional as F

from forget_me_not.algorithms.modules.memory_backbones.transformer_xl import MASKED_SCORE, TransformerXLModule, relative_encodings
from forget_me_not.algorithms.modules.memory import register_memory_module

# The option "attention_score" is the attention-based selection of entries of Forget-Me-Not
SELECTION_MODES = ("learned", "attention_score", "regress", "regress_c", "fifo")
SCORED_MODES = ("learned", "regress", "regress_c")
HEAD_MODES = ("regress", "regress_c")
REGRESS_COEF = 1.0
FLOOR_FRACTION = 1000.0 / 1320.0
AGE_HEAD_UNIT_S = 10.0
AGE_HEAD_CONTROL_HZ = 50.0
AGE_HEAD_EPS = 1e-4
AGE_HEAD_LOG_MAX_S = 120.0  # age at which the log encoding is 1
AGE_REL_SLOPES = (4.0, 32.0)
AGE_REL_FEATURES = 2 + len(AGE_REL_SLOPES)
CODE_BIN_FACTOR = 2  # age bins per long-term entry
SCORE_BOUND = 6.0


def age_rel_features_torch(age, life, seconds, recent_length):
    """Return the age encoding of long-term entries: log(age) minus the learned age offset life."""
    u = 2.0 * torch.log(1.0 + age.to(torch.float32) * seconds) / math.log(1.0 + AGE_HEAD_LOG_MAX_S) - 1.0 - life.to(torch.float32)
    columns = [u] + [torch.tanh(slope * u) for slope in AGE_REL_SLOPES] + [torch.ones_like(u)]
    return torch.stack(columns, dim=-1) * (age > recent_length).to(torch.float32)[..., None]


def selection_mode(module_config):
    return str(getattr(module_config, "txl_entry_selection", "") or "")


POSE_MODES = ("logit", "logit+read")
POSE_RADIUS_M = 2.0
POSE_WAVELENGTHS_M = (0.5, 2.0, 8.0)
POSE_FEATURES = 4 + 4 * len(POSE_WAVELENGTHS_M)
POSE_TAGS = ("long",)
POSE_LONG_WAVELENGTHS_M = (0.5, 2.0, 8.0, 32.0, 128.0)
POSE_LONG_FEATURES = 4 + 4 * len(POSE_LONG_WAVELENGTHS_M)
POSE_LONG_FLOOR_M = 1e-3


def pose_mode(module_config):
    return str(getattr(module_config, "txl_pose_code", "") or "")


def pose_tag(module_config):
    return str(getattr(module_config, "txl_pose_tag", "") or "")


def pose_feature_count(tag=""):
    return POSE_LONG_FEATURES if tag else POSE_FEATURES


def pose_advance_torch(pose, step):
    """Return the pose tags [B, 3, M] (x, y, yaw) in the robot's frame after its step [B, 3]."""
    cos, sin = torch.cos(step[:, 2:3]), torch.sin(step[:, 2:3])
    dx, dy = pose[:, 0] - step[:, 0:1], pose[:, 1] - step[:, 1:2]
    yaw = pose[:, 2] - step[:, 2:3]
    turn = 2.0 * math.pi
    yaw = torch.where(yaw >= math.pi, yaw - turn, torch.where(yaw < -math.pi, yaw + turn, yaw))
    return torch.stack((cos * dx + sin * dy, cos * dy - sin * dx, yaw), dim=1)


def pose_features_torch(x, y, yaw, tag=""):
    """Return the encoding of the pose tags x, y (m) and yaw (rad). tag: "" or "long"."""
    if tag:
        radius = torch.sqrt(POSE_LONG_FLOOR_M**2 + x * x + y * y)
        scale = torch.log1p(radius / POSE_RADIUS_M) / radius
        wavelengths = POSE_LONG_WAVELENGTHS_M
    else:
        scale = torch.rsqrt(POSE_RADIUS_M**2 + x * x + y * y)
        wavelengths = POSE_WAVELENGTHS_M
    parts = [torch.cos(yaw), torch.sin(yaw), x * scale, y * scale]
    for wavelength in wavelengths:
        rate = 2.0 * math.pi / wavelength
        parts += [torch.sin(rate * x), torch.cos(rate * x), torch.sin(rate * y), torch.cos(rate * y)]
    return torch.stack(parts, dim=-1)


@register_memory_module("FORGET_ME_NOT")
class ForgetMeNotMemory(TransformerXLModule):
    """The Forget-Me-Not memory with the attention-based selection of entries."""

    supports_side_odometer = True

    @property
    def selection_state_dim(self) -> int:
        entries = int(self.module_config_dict.txl_memory_length)
        if pose_mode(self.module_config_dict):
            return 1 + entries + (entries if selection_mode(self.module_config_dict) == "attention_score" else 0) + 3 * entries
        return 1 + entries + (entries if selection_mode(self.module_config_dict) == "attention_score" else 0)

    @property
    def trailing_backbone_state_dim(self) -> int:
        return self.selection_state_dim

    @property
    def state_dim(self) -> int:
        return self.backbone_state_dim + self.selection_state_dim + self.odometer_side_state_dim

    def _build_memory_backbone(self, module_config):
        super()._build_memory_backbone(module_config)
        mode = selection_mode(module_config)
        if mode not in SELECTION_MODES:
            raise ValueError(f"FORGET_ME_NOT needs txl_entry_selection in {SELECTION_MODES}, got '{mode}'")
        if not (self.dilated and self.long_term_pool == "sample") or self.gru_gate \
                or getattr(self, "multiscale", False) or getattr(self, "long_term_groups", None) is not None:
            raise ValueError("FORGET_ME_NOT is built on the dilated 'sample' memory with one coarse ring only (txl_long_term_stride >= 2), "
                             "without GTrXL gates, the count bias or several scales")
        if self.frame_stride < 2:
            raise ValueError("FORGET_ME_NOT needs txl_frame_stride > 1 (the ring state)")
        if int(getattr(module_config, "backbone_frame_stride", 1) or 1) != 1:
            raise ValueError("FORGET_ME_NOT keeps the Transformer-XL's own txl_frame_stride; backbone_frame_stride must be 1")
        self.selection = mode
        self.replay_masks = bool(getattr(module_config, "txl_replay_masks", False))
        self.span_entries = float(self.recent_length + self.long_term_stride * self.long_term_length)
        self.span_floor_entries = int(round(FLOOR_FRACTION * self.span_entries))
        if mode == "fifo" and self.span_floor_entries <= self.recent_length + self.long_term_length:
            raise ValueError("txl_entry_selection 'fifo': the span floor would act (its age is not above txl_memory_length entries)")
        half_life = getattr(module_config, "txl_attention_score_half_life_entries", None)
        if half_life is not None:
            if isinstance(half_life, bool) or int(half_life) != half_life or int(half_life) < 1:
                raise ValueError(f"txl_attention_score_half_life_entries is None (the memory's span) or an integer >= 1, got {half_life!r}")
            if mode in SCORED_MODES:
                raise ValueError(f"txl_attention_score_half_life_entries is the half-life of the attention score (txl_entry_selection 'attention_score'); "
                                 f"'{mode}' keeps by a learned score with no such decay")
        self.attention_score_half_life_entries = self.span_entries if half_life is None else float(int(half_life))
        self.code_bins = CODE_BIN_FACTOR * self.long_term_length
        self.code_count = self.recent_length + 1 + self.code_bins
        if mode == "learned":
            self.selection_score = nn.Parameter(torch.zeros(self.d_model))
        elif mode in HEAD_MODES:
            self.selection_head = nn.Parameter(torch.zeros(self.d_model))
        self.age_head = bool(getattr(module_config, "txl_age_head", False))
        self.age_head_code = str(getattr(module_config, "txl_age_head_code", "linear") or "linear")
        if self.age_head_code not in ("linear", "log"):
            raise ValueError(f"txl_age_head_code is 'linear' or 'log', got {self.age_head_code!r}")
        if self.age_head_code != "linear" and not self.age_head:
            raise ValueError("txl_age_head_code needs txl_age_head")
        self.age_code = str(getattr(module_config, "txl_age_code", "sine") or "sine")
        if self.age_code not in ("sine", "log_far", "log_rel", "none"):
            raise ValueError(f"txl_age_code is 'sine', 'log_far', 'log_rel' or 'none', got {self.age_code!r}")
        self.age_far = self.age_code == "log_far"
        self.age_none = self.age_code == "none"
        if self.age_none:
            self.register_buffer("age_near_rows", (torch.arange(self.code_count) <= self.recent_length).to(torch.float32), persistent=False)
        self.age_rel = self.age_code == "log_rel"
        if self.age_rel:
            self.register_buffer("age_near_rows", (torch.arange(self.code_count) <= self.recent_length).to(torch.float32), persistent=False)
            self.age_rel_seconds = self.frame_stride / AGE_HEAD_CONTROL_HZ
            self.age_offset = nn.Parameter(torch.zeros(self.d_model + 1))
            self.age_rel_map = nn.Parameter(torch.zeros(len(self.layers), self.d_model, AGE_REL_FEATURES))
            # Positions and sinusoidal codes never change. Avoid a CPU to GPU
            # copy (and synchronization) for every camera frame or PPO slice.
            fixed = relative_encodings(self.code_count, self.d_model, positions=self.code_positions())
            self.register_buffer("relative_table", fixed * self.age_near_rows[:, None], persistent=False)
        if self.age_far:
            far = torch.arange(self.code_count) > self.recent_length
            seconds = self.code_positions() * (self.frame_stride / AGE_HEAD_CONTROL_HZ)
            code = 2.0 * torch.log(1.0 + seconds) / math.log(1.0 + AGE_HEAD_LOG_MAX_S) - 1.0
            self.register_buffer("age_far_table", (torch.stack((code, torch.ones_like(code)), dim=1) * far[:, None]).to(torch.float32), persistent=False)
            self.register_buffer("age_near_rows", (~far).to(torch.float32), persistent=False)
            self.age_far_map = nn.Parameter(torch.zeros(len(self.layers), self.d_model, 2))
        if self.age_head:
            self.age_head_scale = self.frame_stride / (AGE_HEAD_CONTROL_HZ * AGE_HEAD_UNIT_S)
            self.age_head_seconds = self.frame_stride / AGE_HEAD_CONTROL_HZ
            self.age_head_map = nn.Parameter(torch.zeros(self.down_projection.out_features, 2))
        self.pose_code = pose_mode(module_config)
        self.pose_tag = pose_tag(module_config)
        if self.pose_tag and (self.pose_tag not in POSE_TAGS or not self.pose_code):
            raise ValueError(f"ModuleConfig.txl_pose_tag is '' (off) or one of {POSE_TAGS} and needs txl_pose_code, got '{self.pose_tag}'")
        if self.pose_code:
            if self.pose_code not in POSE_MODES:
                raise ValueError(f"ModuleConfig.txl_pose_code is '' (off) or one of {POSE_MODES}, got '{self.pose_code}'")
            self.pose_step_term = str(getattr(module_config, "txl_pose_step_term", "") or "")
            if self.pose_step_term:
                if int(getattr(self, "odometer_side_state_dim", 0) or 0):
                    raise ValueError("txl_pose_step_term gives the pose code the observation's true own step: not with a side odometer "
                                     "(ModuleConfig.odometer), whose estimate is the actor's step")
                if getattr(self, "pose_step_indices", None) is None:
                    raise ValueError(f"txl_pose_step_term: the observation term {self.pose_step_term!r} was not found (MemoryModule._cut_pose_step)")
            elif not int(getattr(self, "odometer_side_state_dim", 0) or 0) or getattr(self, "odometer_integrate", None) != "lt_pose":
                raise ValueError("txl_pose_code reads the side odometer's own estimate of the robot's step: it needs ModuleConfig.odometer in "
                                 "the pose form (OdometerConfig.integrate 'pose' with target 'lt')")
            heads = self.layers[0].num_heads
            self.pose_proj = nn.Parameter(torch.zeros(self.num_layers, self.d_model, pose_feature_count(self.pose_tag)))
            self.pose_bias = nn.Parameter(torch.zeros(self.num_layers, heads, self.d_model // heads))
            if self.pose_code == "logit+read":
                self.pose_read = nn.Parameter(torch.zeros(self.num_layers, self.d_model, heads * pose_feature_count(self.pose_tag)))
            # The robot's step from the learned odometer or the true one, [B, 3] or [T, B, 3]
            self._pose_step = None
            self._pose_steps = None

    def code_positions(self):
        code = torch.arange(self.code_count, dtype=torch.float32)
        long_term = self.recent_length + 1 + self.long_term_stride * (code - self.recent_length - 1) + (self.long_term_stride - 1) / 2.0
        return torch.where(code <= self.recent_length, code, long_term)

    def age_codes(self, age):
        """Map ages in camera frames to codes: the age up to K, then one code per R frames."""
        k, stride = self.recent_length, self.long_term_stride
        bins = torch.clamp(torch.div(age - k - 1, stride, rounding_mode="floor"), 0, self.code_bins - 1)
        return torch.where(age <= k, age, k + 1 + bins)

    def age_stats(self, probabilities, age):
        p = probabilities.to(torch.float32)
        a = age.to(torch.float32) * self.age_head_scale
        if self.age_head_code == "log":
            # log(1 + x) and not log1p, for the export
            a = 2.0 * torch.log(1.0 + age.to(torch.float32) * self.age_head_seconds) / math.log(1.0 + AGE_HEAD_LOG_MAX_S) - 1.0
        mean = (p * a).sum(dim=-1, keepdim=True)
        variance = (p * (a - mean) ** 2).sum(dim=-1, keepdim=True)
        return torch.cat((mean, variance / torch.sqrt(variance + AGE_HEAD_EPS)), dim=-1)

    def persistence(self, x0):
        """Return the learned score of each entry from its first-layer input x0 [..., D]."""
        v = x0.float()
        centered = v - v.mean(dim=-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        weight = self.selection_head if self.selection in HEAD_MODES else self.selection_score
        z = (normalized * weight.float()).sum(dim=-1) / math.sqrt(self.d_model)
        return SCORE_BOUND * torch.tanh(z / SCORE_BOUND)

    def learned_age_offset(self, x0):
        """Return the learned age offset of each entry from its latent x0 [..., D]."""
        weight = self.age_offset.to(torch.float32)
        return torch.matmul(x0.detach().to(torch.float32), weight[:-1]) / math.sqrt(self.d_model) + weight[-1]

    def decay_bias(self, p, age):
        return (1.0 - torch.exp(-p)) * age / self.span_entries

    def priority(self, p, tau, age):
        grid = (torch.remainder(tau, self.long_term_stride) == 0).to(torch.float32)
        return (grid - 0.5) - torch.exp(-p) * age / self.span_entries

    def replaced_entry(self, kept_valid, score, tau, age, entry):
        """Return the long-term entry [B] to replace and its score. An empty place comes first."""
        # A long-term entry stays while it is the only one that is at least span_floor_entries old
        old = kept_valid & (age >= self.span_floor_entries)
        protected = old & (old.sum(dim=1, keepdim=True) == 1)
        has_empty = (~kept_valid).any(dim=1)
        first_empty = torch.argmax((~kept_valid).to(torch.int64), dim=1)
        eligible = kept_valid & ~protected
        key = torch.where(eligible, score, torch.full_like(score, math.inf))
        lowest = key.min(dim=1).values
        ties = eligible & (key == lowest[:, None])
        replaced_entry_full = torch.argmin(torch.where(ties, tau.to(torch.float32), torch.full_like(score, math.inf)), dim=1)
        replaced_entry = torch.where(has_empty, first_empty, replaced_entry_full)
        return replaced_entry, torch.where(has_empty, torch.full_like(lowest, entry), lowest)

    def _split_selection(self, state):
        """Split the state into the Transformer-XL part, the number of the newest entry [B],
        the number of each entry [B, M] and the attention scores [B, M] or None."""
        own_dim, entries = self.backbone_state_dim, self.memory_length
        selection = state[:, own_dim : own_dim + self.selection_state_dim]
        attention_score = selection[:, 1 + entries : 1 + 2 * entries] if self.selection == "attention_score" else None
        return state[:, :own_dim], selection[:, 0], selection[:, 1 : 1 + entries], attention_score

    def _split_pose(self, state):
        entries = self.memory_length
        start = self.backbone_state_dim + self.selection_state_dim - 3 * entries
        return state[:, start : start + 3 * entries].reshape(state.shape[0], 3, entries)

    def _selection_block(self, block, h, cache, relative, codes, mask, bias, pose=None, far=None, rel=None,
                         *, kv=None, layer=None):
        """One or several queries. Batched replay supplies per-query ages, masks and poses."""
        if codes.ndim == 2:
            codes, mask = codes[:, None], mask[:, None]
            if bias is not None:
                bias = bias[:, None]
            if pose is not None:
                pose = (pose[0][:, None], *pose[1:])
            if rel is not None:
                rel = (rel[0][:, None], rel[1])
        batch, steps, d_model = h.shape
        normalized = block.attention_norm(h)
        q = block.q_proj(normalized).view(batch, steps, block.num_heads, block.head_dim)
        if kv is None:
            keys_input = torch.cat((block.attention_norm(cache), normalized), dim=1)
            k, v, r = block.k_proj(keys_input), block.v_proj(keys_input), block.r_proj(relative)
        else:
            k, v, r = kv.project(layer, normalized)
        k = k.view(batch, -1, block.num_heads, block.head_dim)
        v = v.view(batch, -1, block.num_heads, block.head_dim)
        if far is not None:
            r = r + far.to(r.dtype)
        r = r.view(-1, block.num_heads, block.head_dim)
        content = torch.einsum("bthd,bjhd->bhtj", q + block.content_bias, k)
        by_code = torch.einsum("bthd,khd->bhtk", q + block.position_bias, r)
        position = torch.gather(by_code, 3, codes[:, None].expand(batch, block.num_heads, steps, -1))
        if rel is not None:
            # Age encoding of the long-term entries: log(age) minus the learned age offset
            weights = torch.einsum("bthd,hdf->bthf", q + block.position_bias, rel[1].to(q.dtype).reshape(block.num_heads, block.head_dim, -1))
            position = position + torch.einsum("bthf,btjf->bhtj", weights.to(torch.float32), rel[0]).to(position.dtype)
        if pose is None:
            scores = (content + position) * block.head_dim**-0.5
        else:
            # Attention logits of the pose tags: (q + v) . (W phi)
            coefficients = torch.einsum("bthd,hdf->bthf", q + pose[2], pose[1].reshape(block.num_heads, block.head_dim, -1))
            scores = (content + position + torch.einsum("bthf,btjf->bhtj", coefficients, pose[0])) * block.head_dim**-0.5
        if bias is not None:
            scores = scores + bias[:, None]
        scores = scores.masked_fill(~mask[:, None], MASKED_SCORE)
        probabilities = torch.softmax(scores, dim=-1)
        attended = torch.einsum("bhtj,bjhd->bthd", probabilities, v).reshape(batch, steps, d_model)
        if pose is not None and pose[3] is not None:
            # Add the attention-weighted mean of the pose tag encodings to the output
            mix = torch.einsum("bhtj,btjf->bthf", probabilities, pose[0]).reshape(batch, steps, -1)
            h = h + block.out_proj(attended) + torch.matmul(mix, pose[3].t())
        else:
            h = h + block.out_proj(attended)
        h = h + block.ffn_out(F.gelu(block.ffn_in(block.ffn_norm(h))))
        return h, probabilities

    def _selection_attend(self, x, cache, valid, age, p, pose=None, *, kv=None):
        """Run all layers for one new entry. x [B, E], cache [B, L, M, D], valid, age, p [B, M].
        Return the memory readout, the layer inputs [B, L, D], the first-layer attention [B, M]."""
        batch = x.shape[0]
        features = None
        if pose is not None:
            # The new entry is the last key and has the zero pose tag
            own = torch.cat((pose, pose.new_zeros((batch, 3, 1))), dim=2)
            features = pose_features_torch(own[:, 0], own[:, 1], own[:, 2], self.pose_tag)
        codes = torch.cat((self.age_codes(age), age.new_zeros((batch, 1))), dim=1)
        mask = torch.cat((valid, valid.new_ones((batch, 1))), dim=1)
        bias = None
        if p is not None:
            bias = torch.cat((self.decay_bias(p, age.to(torch.float32)), p.new_zeros((batch, 1))), dim=1)
        if hasattr(self, "relative_table"):
            relative = self.relative_table
        else:
            relative = relative_encodings(self.code_count, self.d_model, x.device, self.code_positions().to(x.device))
            if self.age_far or self.age_none:
                relative = relative * self.age_near_rows.to(relative.dtype)[:, None]
        h = self.embedding(x)[:, None]
        rel_features = None
        if self.age_rel:
            old = cache[:, 0] if kv is None else cache[kv.ids, 0]
            lifetime = self.learned_age_offset(torch.cat((old, h), dim=1))
            rel_features = age_rel_features_torch(torch.cat((age, age.new_zeros((batch, 1))), dim=1), lifetime,
                                                  self.age_rel_seconds, self.recent_length)
        layer_inputs, attention_score = [], None
        for layer, block in enumerate(self.layers):
            layer_inputs.append(h[:, 0])
            far = torch.matmul(self.age_far_table, self.age_far_map[layer].to(torch.float32).t()) if self.age_far else None
            rel = (rel_features, self.age_rel_map[layer]) if self.age_rel else None
            pose_info = None if features is None else (
                features, self.pose_proj[layer], self.pose_bias[layer],
                self.pose_read[layer] if self.pose_code == "logit+read" else None)
            h, probabilities = self._selection_block(
                block, h, cache[:, layer], relative, codes, mask, bias,
                pose=pose_info, far=far, rel=rel, kv=kv, layer=layer)
            if layer == 0:
                attention_score = probabilities[:, :, 0, : self.memory_length].mean(dim=1)
        readout = self.down_projection(self.final_norm(h))[:, 0]
        if self.age_head:
            stats = self.age_stats(probabilities[:, :, 0].mean(dim=1), torch.cat((age, age.new_zeros((batch, 1))), dim=1))
            readout = readout + torch.matmul(stats, self.age_head_map.to(torch.float32).t()).to(readout.dtype)
        return readout, torch.stack(layer_inputs, dim=1), attention_score

    def _backbone_step(self, x, hidden, *, sequence_grad=False, replay_choice=None, return_choice=False, kv=None,
                       retention_bonus=None):
        # T1 torch PPO: opt-in gradients within the current rollout, and replay
        # its discrete slot decisions across PPO epochs. Original defaults stay unchanged.
        if kv is None:
            own, n, tau, attention_score = self._split_selection(hidden[0])
            cache, flags, held, counter = self._unpack(own[None])
            tags = self._split_pose(hidden[0]) if self.pose_code else None
            if not sequence_grad:
                cache = cache.detach()
        else:
            cache, flags, held, counter, n, tau, attention_score, tags = kv.read(hidden[0])
        batch, long_term_length, recent_length, stride = x.shape[0], self.long_term_length, self.recent_length, self.long_term_stride
        is_camera_frame = counter >= self.frame_stride
        valid = flags > 0.5
        n_query = torch.round(n) + 1.0  # number of the new entry in the episode
        tau_index = torch.round(tau)
        age = torch.clamp(n_query[:, None] - tau_index, min=0).long()  # [B, M], in camera frames
        p = self.persistence(cache[:, 0]) if self.selection in SCORED_MODES else None
        pose = None
        if self.pose_code:
            # The robot's step moves all pose tags into the robot's current frame
            if self._pose_step is None:
                raise ValueError("txl_pose_code: the core got no own-step estimate (MemoryModule._side_forward sets it before the core's step)")
            pose = pose_advance_torch(tags.float(), self._pose_step.detach().float()) * valid[:, None, :].to(torch.float32)
        readout, frame, attention = self._selection_attend(
            x, cache, valid, age, p if self.selection == "learned" else None, pose, kv=kv)

        # Attention-based selection of entries
        long_term, recent = cache[:, :, :long_term_length], cache[:, :, long_term_length:]
        departing = recent[:, :, 0]
        leaves = is_camera_frame & valid[:, long_term_length]
        if attention_score is not None:
            # Decay the attention scores and add the new attention weights
            gamma = 2.0 ** (-1.0 / self.attention_score_half_life_entries)
            attention_score = torch.where(is_camera_frame[:, None] & valid, gamma * attention_score + attention, attention_score)
            score, entry = attention_score, -math.inf
        elif self.selection == "fifo":
            score, entry = -age.to(torch.float32), -math.inf
        else:
            score, entry = self.priority(p, tau_index, age.to(torch.float32)), 0.0
        if retention_bonus is not None:
            # Optional T1 actor only. Retention does not alter attention
            # logits or accumulate repeated bonuses in the next state.
            if attention_score is None or retention_bonus.shape != (batch, long_term_length+1):
                raise ValueError("Expected a retention bonus for each long-term key and one FIFO candidate")
            rank = attention_score[:, :long_term_length+1]
            score = rank / (1. + rank) + retention_bonus
        replaced_entry, replaced_entry_score = self.replaced_entry(valid[:, :long_term_length], score[:, :long_term_length], tau_index[:, :long_term_length], age[:, :long_term_length], entry)
        # The leaving entry replaces a long-term entry only if its own score is higher
        enters = leaves & (score[:, long_term_length] > replaced_entry_score)
        chosen = enters[:, None] & (torch.arange(long_term_length, device=x.device)[None, :] == replaced_entry[:, None])

        if replay_choice is not None:
            chosen = replay_choice
        if kv is not None:
            # Only fresh rows enter the optional T1 rollout projection cache.
            kv.advance(chosen, cache, frame)
        else:
            next_long_term = torch.where(chosen[:, None, :, None], departing[:, :, None, :], long_term)
            next_recent = torch.where(is_camera_frame[:, None, None, None],
                                      torch.cat((recent[:, :, 1:], frame[:, :, None]), dim=2), recent)
        long_term_flags = flags[:, :long_term_length]
        next_long_term_flags = torch.where(chosen, torch.ones_like(long_term_flags), long_term_flags)
        next_long_term_tau = torch.where(chosen, tau_index[:, long_term_length : long_term_length + 1], tau[:, :long_term_length])
        recent_flags, recent_tau = flags[:, long_term_length:], tau[:, long_term_length:]
        next_recent_flags = torch.where(is_camera_frame[:, None], torch.cat((recent_flags[:, 1:], recent_flags.new_ones((batch, 1))), dim=1), recent_flags)
        next_recent_tau = torch.where(is_camera_frame[:, None], torch.cat((recent_tau[:, 1:], n_query[:, None]), dim=1), recent_tau)
        readout = torch.where(is_camera_frame[:, None], readout, held)
        next_counter = torch.where(is_camera_frame, torch.ones_like(counter), counter + 1)
        next_n = torch.where(is_camera_frame, n_query, n)
        next_rho = self.departure_phase(next_n)
        parts = [torch.cat((next_long_term_flags, next_recent_flags), dim=1),
                 readout, next_counter[:, None], next_rho[:, None], next_n[:, None], torch.cat((next_long_term_tau, next_recent_tau), dim=1)]
        if attention_score is not None:
            next_long_term_attention_score = torch.where(chosen, attention_score[:, long_term_length : long_term_length + 1], attention_score[:, :long_term_length])
            recent_attention_score = attention_score[:, long_term_length:]
            next_recent_attention_score = torch.where(is_camera_frame[:, None], torch.cat((recent_attention_score[:, 1:], recent_attention_score.new_zeros((batch, 1))), dim=1), recent_attention_score)
            parts.append(torch.cat((next_long_term_attention_score, next_recent_attention_score), dim=1))
        if pose is not None:
            # Each pose tag moves with its entry
            long_term_pose, recent_pose = pose[:, :, :long_term_length], pose[:, :, long_term_length:]
            next_long_term_pose = torch.where(chosen[:, None, :], recent_pose[:, :, :1], long_term_pose)
            next_recent_pose = torch.where(is_camera_frame[:, None, None], torch.cat((recent_pose[:, :, 1:], recent_pose.new_zeros((batch, 3, 1))), dim=2), recent_pose)
            next_valid = (torch.cat((next_long_term_flags, next_recent_flags), dim=1) > 0.5).to(pose.dtype)
            parts.append((torch.cat((next_long_term_pose, next_recent_pose), dim=2) * next_valid[:, None, :]).flatten(1))
        if kv is None:
            parts.insert(0, torch.cat((next_long_term, next_recent), dim=2).flatten(1))
            result = readout, torch.cat(parts, dim=-1)[None]
        else:
            # The subset's tokens were advanced in place in the full bank.
            kv.write(parts)
            result = readout, hidden
        return (*result, chosen) if return_choice else result

    def departure_phase(self, n):
        return torch.remainder(torch.clamp(torch.round(n) - self.recent_length, min=0), self.long_term_stride)

    def _backbone_sequence(self, x, dones, hidden):
        from forget_me_not.algorithms.modules.memory import MemoryModule

        if getattr(self, "pose_code", ""):
            if self._pose_steps is None or self._pose_steps.shape[0] != x.shape[0]:
                raise ValueError("txl_pose_code: the segment got no own-step estimates (MemoryModule._side_forward sets them before the core's segment)")
            outputs = []
            for step in range(x.shape[0]):
                self._pose_step = self._pose_steps[step]
                memory, hidden = self._backbone_step(x[step], hidden)
                hidden = hidden * (~dones[step]).to(hidden.dtype)[None, :, :]
                outputs.append(memory)
            return torch.stack(outputs), hidden
        return MemoryModule._backbone_sequence(self, x, dones, hidden)

    def _step(self, x, hidden):
        memory, next_hidden = self._backbone_step(x, hidden)
        return memory, next_hidden, None

    def _sequence(self, x, dones, hidden):
        memory, next_hidden = self._backbone_sequence(x, dones, hidden)
        return memory, next_hidden, None
