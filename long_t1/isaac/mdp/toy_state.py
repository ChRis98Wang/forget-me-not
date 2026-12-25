"""Extended T1State integrating V25TensorToF, deploy physical DR, and toy collision tracking."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..toy_tof import V25TensorToF
from ..toy_world import ToyFieldSpec
from .state import T1State
from .toy_curriculums import ToyCurriculum
from .toy_dr import (
    DeployPhysicalDRCfg,
    V25VisualDRCfg,
    sample_physical_dr,
    tier_for_toy_count,
)
from .toy_rewards import (
    ToyRewardCfg,
    compute_proximity_penalty_np,
    compute_route_guard_np,
    update_collision_debouncer_np,
)


class T1ToyState(T1State):
    def __init__(self, env: Any) -> None:
        self.toy_spec = ToyFieldSpec()
        self.toy_reward_cfg = ToyRewardCfg(
            route_guard_enabled=bool(getattr(env.cfg, "route_guard_enabled", True))
        )
        self.phys_dr_cfg = DeployPhysicalDRCfg()
        self.v25_cfg = V25VisualDRCfg()
        self.toy_curriculum = ToyCurriculum(
            start_level=int(getattr(env.cfg, "toy_start_level", 0)),
            progressive_dr=bool(getattr(env.cfg, "progressive_dr", True)),
        )
        super().__init__(env)

        n = env.num_envs
        dev = env.device
        self._toy_rng = np.random.default_rng(int(getattr(env.cfg, "seed", 2026)))

        self.camera = V25TensorToF(
            cfg=self.camera_cfg,
            num_envs=n,
            device=str(dev),
            v25_cfg=self.v25_cfg,
            layout_seed=int(getattr(env.cfg, "layout_seed", 2026)),
            progressive_dr=self.toy_curriculum.progressive_dr,
        )

        self.toy_collision_events = torch.zeros(n, dtype=torch.int32, device=dev)
        self.toy_peak_force_n = torch.zeros(n, dtype=torch.float32, device=dev)
        self.in_toy_contact = torch.zeros(n, dtype=torch.bool, device=dev)
        self.new_collision_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.collision_log_peak_delta = torch.zeros(n, dtype=torch.float32, device=dev)
        self.toy_proximity_risk = torch.zeros(n, dtype=torch.float32, device=dev)
        self.foothold_edt_risk = torch.zeros(n, dtype=torch.float32, device=dev)
        self.route_guard_reward = torch.zeros(n, dtype=torch.float32, device=dev)
        self.light_touch_ok = torch.zeros(n, dtype=torch.bool, device=dev)
        self.just_achieved_clean_arrival = torch.zeros(n, dtype=torch.bool, device=dev)

        self._clear_time_np = np.zeros(n, dtype=np.float32)
        self._event_peak_np = np.zeros(n, dtype=np.float32)
        self._prev_lat_err_np = np.zeros(n, dtype=np.float32)
        self._clean_bonus_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.phys_dr = sample_physical_dr(
            n,
            toy_count=self.toy_curriculum.toy_count,
            rng=self._toy_rng,
            cfg=self.phys_dr_cfg,
            progressive_dr=self.toy_curriculum.progressive_dr,
        )

    def reset_toy_metrics(self, env_ids: Tensor) -> None:
        id_np = env_ids.detach().cpu().numpy().astype(np.int64)
        self.toy_collision_events[env_ids] = 0
        self.toy_peak_force_n[env_ids] = 0.0
        self.in_toy_contact[env_ids] = False
        self.new_collision_event[env_ids] = False
        self.collision_log_peak_delta[env_ids] = 0.0
        self.toy_proximity_risk[env_ids] = 0.0
        self.foothold_edt_risk[env_ids] = 0.0
        self.route_guard_reward[env_ids] = 0.0
        self.light_touch_ok[env_ids] = False
        self.just_achieved_clean_arrival[env_ids] = False
        self._clean_bonus_paid[env_ids] = False
        self._clear_time_np[id_np] = 0.0
        self._event_peak_np[id_np] = 0.0
        self._prev_lat_err_np[id_np] = 0.0

        toy_cnt = self.toy_curriculum.toy_count
        self.camera.reset_v25(env_ids, toy_count=toy_cnt)
        tier = tier_for_toy_count(toy_cnt, progressive_dr=self.toy_curriculum.progressive_dr)
        self.limit[env_ids] = int(round(tier.timeout_s / 0.02))

    def update_toy_signals(self, feet_xy: Tensor, foot_forces_n: Tensor, base_xy: Tensor) -> None:
        boxes_np = self.boxes.detach().cpu().numpy()
        feet_np = feet_xy.detach().cpu().numpy()
        forces_np = foot_forces_n.detach().cpu().numpy()
        base_np = base_xy.detach().cpu().numpy()

        n = feet_np.shape[0]
        min_dist = np.full(n, 10.0, dtype=np.float32)
        toy_contact_force = np.zeros(n, dtype=np.float32)

        for i in range(n):
            active = boxes_np[i][boxes_np[i, :, 4] > 0.0]
            if len(active) == 0:
                continue
            cx = active[:, 0][None, :]
            cy = active[:, 1][None, :]
            hx = active[:, 2][None, :]
            hy = active[:, 3][None, :]

            dx = np.maximum(0.0, np.abs(feet_np[i, :, 0:1] - cx) - hx)
            dy = np.maximum(0.0, np.abs(feet_np[i, :, 1:2] - cy) - hy)
            d = np.hypot(dx, dy)
            min_dist[i] = float(d.min())

            touching_foot = (d.min(axis=1) <= 0.025) & (forces_np[i] > self.toy_reward_cfg.collision_force_threshold_n)
            if np.any(touching_foot):
                toy_contact_force[i] = float(forces_np[i, touching_foot].max())

        new_ev, log_delta, active_c, next_in, next_clear, next_peak = update_collision_debouncer_np(
            contact_force_n=toy_contact_force,
            in_contact=self.in_toy_contact.detach().cpu().numpy(),
            clear_time_s=self._clear_time_np,
            event_peak_n=self._event_peak_np,
            dt=0.02,
            threshold_n=self.toy_reward_cfg.collision_force_threshold_n,
            debounce_s=self.toy_reward_cfg.collision_debounce_s,
        )
        self._clear_time_np = next_clear
        self._event_peak_np = next_peak

        dev = self.toy_collision_events.device
        self.new_collision_event = torch.from_numpy(new_ev).to(dev)
        self.in_toy_contact = torch.from_numpy(next_in).to(dev)
        self.collision_log_peak_delta = torch.from_numpy(log_delta).to(dev)
        self.toy_collision_events += self.new_collision_event.int()
        self.toy_peak_force_n = torch.maximum(
            self.toy_peak_force_n,
            torch.from_numpy(toy_contact_force).to(dev),
        )

        prox = compute_proximity_penalty_np(
            min_dist,
            warn_dist=self.toy_reward_cfg.proximity_warn_dist_m,
            peak_dist=self.toy_reward_cfg.proximity_peak_dist_m,
        )
        self.toy_proximity_risk = torch.from_numpy(prox).to(dev)

        lat_err = base_np[:, 1]
        guard = compute_route_guard_np(
            lat_err,
            self._prev_lat_err_np,
            free_half_m=self.toy_reward_cfg.route_guard_free_half_m,
            clip_val=self.toy_reward_cfg.route_guard_clip,
        )
        self._prev_lat_err_np = lat_err.copy()
        self.route_guard_reward = torch.from_numpy(guard).to(dev)

        reached = base_xy[:, 0] > self.toy_spec.arrival_x
        if self.toy_reward_cfg.strict_zero_collision:
            clean = reached & (self.toy_collision_events == 0)
        else:
            clean = (
                reached
                & (self.toy_collision_events <= self.toy_reward_cfg.light_touch_max_events)
                & (self.toy_peak_force_n <= self.toy_reward_cfg.light_touch_max_peak_n)
            )
        self.light_touch_ok = clean
        self.just_achieved_clean_arrival = clean & (~self._clean_bonus_paid)
        self._clean_bonus_paid |= clean
