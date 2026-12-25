"""Horizon-split reward functions for LoNG-Risk-Foothold (precision foot placement)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ToyRewardCfg:
    collision_force_threshold_n: float = 0.5
    collision_debounce_s: float = 0.020
    light_touch_max_events: int = 2
    light_touch_max_peak_n: float = 60.0
    collision_event_penalty: float = 0.25
    collision_log_peak_weight: float = 0.20
    collision_duration_weight: float = 0.50
    proximity_warn_dist_m: float = 0.24
    proximity_peak_dist_m: float = 0.06
    proximity_weight: float = 0.60
    foothold_edt_shaping_weight: float = 0.35
    light_touch_bonus: float = 2.0
    zero_collision_bonus: float = 20.0
    strict_zero_collision: bool = False
    route_guard_enabled: bool = True
    route_guard_free_half_m: float = 0.14
    route_guard_clip: float = 0.12


def compute_proximity_penalty_np(
    min_dist_to_toy_m: np.ndarray,
    warn_dist: float = 0.24,
    peak_dist: float = 0.06,
) -> np.ndarray:
    span = max(1e-6, warn_dist - peak_dist)
    return np.clip((warn_dist - min_dist_to_toy_m) / span, 0.0, 1.0).astype(np.float32)


def compute_route_guard_np(
    lateral_err_m: np.ndarray,
    prev_lateral_err_m: np.ndarray,
    free_half_m: float = 0.14,
    clip_val: float = 0.12,
) -> np.ndarray:
    excess_now = np.maximum(0.0, np.abs(lateral_err_m) - free_half_m)
    excess_prev = np.maximum(0.0, np.abs(prev_lateral_err_m) - free_half_m)
    return np.clip(excess_prev - excess_now, -clip_val, clip_val).astype(np.float32)


def update_collision_debouncer_np(
    contact_force_n: np.ndarray,
    in_contact: np.ndarray,
    clear_time_s: np.ndarray,
    event_peak_n: np.ndarray,
    dt: float,
    threshold_n: float = 0.5,
    debounce_s: float = 0.020,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    over = contact_force_n > threshold_n
    new_event = over & (~in_contact)
    next_clear = np.where(over, 0.0, clear_time_s + dt).astype(np.float32)
    still_in = np.where(over, True, in_contact & (next_clear < debounce_s))
    prev_peak = np.where(new_event, 0.0, event_peak_n)
    next_peak = np.where(still_in, np.maximum(prev_peak, contact_force_n), 0.0).astype(np.float32)
    log_delta = np.where(over, np.maximum(0.0, np.log1p(next_peak) - np.log1p(prev_peak)), 0.0).astype(np.float32)
    return new_event, log_delta, over, still_in, next_clear, next_peak


def toy_stability(env: Any) -> Any:
    from .rewards import stability as base_stability
    from .state import task_state

    state = task_state(env)
    base = base_stability(env)
    cfg: ToyRewardCfg = state.toy_reward_cfg

    edt_risk = getattr(state, "foothold_edt_risk", 0.0)
    step_pen = (
        cfg.collision_event_penalty * state.new_collision_event.float()
        + cfg.collision_log_peak_weight * state.collision_log_peak_delta
        + cfg.collision_duration_weight * state.in_toy_contact.float() * env.step_dt
        + cfg.proximity_weight * state.toy_proximity_risk * env.step_dt
        + cfg.foothold_edt_shaping_weight * edt_risk * env.step_dt
    )
    out = base - step_pen
    env.extras["reward_channels"][:, 0] = out
    return out


def toy_navigation(env: Any) -> Any:
    from .rewards import navigation as base_navigation
    from .state import task_state

    state = task_state(env)
    base = base_navigation(env)
    cfg: ToyRewardCfg = state.toy_reward_cfg

    bonus_val = cfg.zero_collision_bonus if cfg.strict_zero_collision else cfg.light_touch_bonus
    arrival_bonus = bonus_val * state.just_achieved_clean_arrival.float()
    guard = state.route_guard_reward if cfg.route_guard_enabled else 0.0
    out = base + arrival_bonus + guard
    env.extras["reward_channels"][:, 1] = out
    return out
