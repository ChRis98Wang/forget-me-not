"""Domain randomization (deploy physical DR + V25 visual DR + progressive DR)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProgressiveDRTier:
    max_toys: int
    phys_full_prob: float
    vision_heavy_prob: float
    timeout_s: float
    reach_target: float
    light_touch_target: float
    reach_floor: float
    light_touch_floor: float


PROGRESSIVE_DR_TIERS: tuple[ProgressiveDRTier, ...] = (
    ProgressiveDRTier(8, 0.20, 0.30, 22.0, 0.75, 0.50, 0.65, 0.40),
    ProgressiveDRTier(12, 0.40, 0.50, 22.0, 0.75, 0.45, 0.65, 0.35),
    ProgressiveDRTier(20, 0.40, 0.50, 20.0, 0.75, 0.45, 0.65, 0.35),
    ProgressiveDRTier(32, 0.60, 0.70, 20.0, 0.70, 0.40, 0.60, 0.30),
    ProgressiveDRTier(48, 0.60, 0.70, 18.0, 0.65, 0.35, 0.55, 0.25),
    ProgressiveDRTier(96, 0.75, 0.70, 18.0, 0.65, 0.35, 0.55, 0.25),
)


def tier_for_toy_count(toy_count: int, progressive_dr: bool = True) -> ProgressiveDRTier:
    if not progressive_dr:
        return ProgressiveDRTier(
            max_toys=96,
            phys_full_prob=0.75,
            vision_heavy_prob=0.70,
            timeout_s=18.0,
            reach_target=0.80,
            light_touch_target=0.65,
            reach_floor=0.65,
            light_touch_floor=0.40,
        )
    for tier in PROGRESSIVE_DR_TIERS:
        if toy_count <= tier.max_toys:
            return tier
    return PROGRESSIVE_DR_TIERS[-1]


@dataclass(frozen=True)
class DeployPhysicalDRCfg:
    weak_scale: float = 0.20
    sliding_friction: tuple[float, float] = (0.30, 1.50)
    rolling_friction: tuple[float, float] = (0.005, 0.030)
    contact_damping_ratio: tuple[float, float] = (0.75, 1.10)
    link_mass_scale: tuple[float, float] = (0.90, 1.10)
    link_inertia_scale: tuple[float, float] = (0.90, 1.10)
    base_added_mass_kg: tuple[float, float] = (-0.50, 1.00)
    base_com_offset_m: tuple[float, float] = (-0.005, 0.005)
    kp_base: float = 80.0
    kd_base: float = 4.0
    effort_limit_nm: float = 32.0
    kp_scale: tuple[float, float] = (0.80, 1.20)
    kd_scale: tuple[float, float] = (0.80, 1.20)
    motor_strength_scale: tuple[float, float] = (0.90, 1.20)
    pd_pos_bias_rad: tuple[float, float] = (-0.01, 0.01)
    armature_scale: tuple[float, float] = (0.80, 1.20)
    joint_damping: tuple[float, float] = (0.0, 0.04)
    joint_friction: tuple[float, float] = (0.0, 0.08)
    init_joint_offset_rad: tuple[float, float] = (-0.07, 0.07)
    init_wheel_vel_rad_s: tuple[float, float] = (-2.0, 2.0)
    action_delay_ms: tuple[int, ...] = (0, 8, 12, 16, 20)
    feedback_delay_ms: tuple[int, ...] = (0, 20)
    gyro_bias_rad_s: float = 0.015
    gyro_noise_rad_s: float = 0.025
    gravity_xy_bias: float = 0.010
    gravity_xy_noise: float = 0.006
    joint_pos_bias_rad: float = 0.005
    joint_pos_noise_rad: float = 0.005
    joint_vel_noise_rad_s: float = 0.10
    waypoint_xy_bias_m: float = 0.02
    waypoint_yaw_bias_deg: float = 2.0
    push_first_s: tuple[float, float] = (1.0, 2.0)
    push_interval_s: float = 3.0
    push_duration_s: float = 0.10
    push_force_xy_n: float = 15.0
    push_force_z_n: tuple[float, float] = (0.0, 25.0)
    push_torque_xyz_nm: tuple[float, float, float] = (2.5, 2.5, 1.5)


@dataclass(frozen=True)
class V25VisualDRCfg:
    ramp_control_steps: int = 30000
    extrinsic_xyz_m: float = 0.003
    extrinsic_rpy_deg: tuple[float, float, float] = (2.0, 3.0, 2.0)
    light_depth_scale_err: float = 0.01
    light_range_noise_max_m: float = 0.030
    light_drop_prob_max: float = 0.015
    light_hole_area_max: float = 0.020
    light_delay_ms: tuple[int, ...] = (40, 60)
    heavy_depth_scale_err: float = 0.02
    heavy_range_noise_max_m: float = 0.050
    heavy_drop_prob_max: float = 0.030
    heavy_hole_area_max: float = 0.040
    heavy_delay_ms: tuple[int, ...] = (40, 60, 80, 100, 120)
    depth_min_m: float = 0.25
    depth_max_m: float = 5.0


def layout_env_seed(layout_seed: int, env_id: int) -> int:
    return ((int(layout_seed) & 0xFFFFFFFF) << 32) + int(env_id)


def sample_physical_dr(
    num_envs: int,
    toy_count: int,
    rng: np.random.Generator,
    cfg: DeployPhysicalDRCfg = DeployPhysicalDRCfg(),
    progressive_dr: bool = True,
) -> dict[str, np.ndarray]:
    tier = tier_for_toy_count(toy_count, progressive_dr=progressive_dr)
    is_full = rng.random(num_envs) < tier.phys_full_prob
    strength = np.where(is_full, 1.0, cfg.weak_scale).astype(np.float32)

    def u_centered(bounds: tuple[float, float], center: float, shape: tuple[int, ...] = ()) -> np.ndarray:
        s = strength.reshape((num_envs,) + (1,) * len(shape))
        lo = center + (bounds[0] - center) * s
        hi = center + (bounds[1] - center) * s
        return rng.uniform(lo, hi, size=(num_envs,) + shape).astype(np.float32)

    action_delays = rng.choice(cfg.action_delay_ms, size=(num_envs,)).astype(np.int32)
    action_delays = np.where(is_full, action_delays, 0).astype(np.int32)
    fb_delays = rng.choice(cfg.feedback_delay_ms, size=(num_envs,)).astype(np.int32)
    fb_delays = np.where(is_full, fb_delays, 0).astype(np.int32)

    yaw_rad = math.radians(cfg.waypoint_yaw_bias_deg)
    return {
        "strength": strength,
        "sliding_friction": u_centered(cfg.sliding_friction, 0.90),
        "rolling_friction": u_centered(cfg.rolling_friction, 0.015),
        "contact_damping_ratio": u_centered(cfg.contact_damping_ratio, 0.95),
        "link_mass_scale": u_centered(cfg.link_mass_scale, 1.0, (14,)),
        "link_inertia_scale": u_centered(cfg.link_inertia_scale, 1.0, (14,)),
        "base_added_mass_kg": u_centered(cfg.base_added_mass_kg, 0.0),
        "base_com_offset_m": u_centered(cfg.base_com_offset_m, 0.0, (3,)),
        "kp_scale": u_centered(cfg.kp_scale, 1.0, (12,)),
        "kd_scale": u_centered(cfg.kd_scale, 1.0, (12,)),
        "motor_strength_scale": u_centered(cfg.motor_strength_scale, 1.0, (12,)),
        "pd_pos_bias_rad": u_centered(cfg.pd_pos_bias_rad, 0.0, (12,)),
        "armature_scale": u_centered(cfg.armature_scale, 1.0, (12,)),
        "joint_damping": u_centered(cfg.joint_damping, 0.0, (12,)),
        "joint_friction": u_centered(cfg.joint_friction, 0.0, (12,)),
        "init_joint_offset_rad": u_centered(cfg.init_joint_offset_rad, 0.0, (12,)),
        "init_wheel_vel_rad_s": u_centered(cfg.init_wheel_vel_rad_s, 0.0, (2,)),
        "action_delay_ms": action_delays,
        "feedback_delay_ms": fb_delays,
        "gyro_bias_rad_s": u_centered((-cfg.gyro_bias_rad_s, cfg.gyro_bias_rad_s), 0.0, (3,)),
        "gravity_xy_bias": u_centered((-cfg.gravity_xy_bias, cfg.gravity_xy_bias), 0.0, (2,)),
        "joint_pos_bias_rad": u_centered((-cfg.joint_pos_bias_rad, cfg.joint_pos_bias_rad), 0.0, (12,)),
        "waypoint_xy_bias_m": u_centered((-cfg.waypoint_xy_bias_m, cfg.waypoint_xy_bias_m), 0.0, (2,)),
        "waypoint_yaw_bias_rad": u_centered((-yaw_rad, yaw_rad), 0.0),
    }


def sample_v25_visual_dr(
    env_ids: np.ndarray,
    toy_count: int,
    layout_seed: int,
    env_control_steps: np.ndarray,
    cfg: V25VisualDRCfg = V25VisualDRCfg(),
    progressive_dr: bool = True,
) -> dict[str, np.ndarray]:
    tier = tier_for_toy_count(toy_count, progressive_dr=progressive_dr)
    n = len(env_ids)
    ramp = np.clip(env_control_steps.astype(np.float32) / max(1, cfg.ramp_control_steps), 0.0, 1.0)

    is_heavy = np.zeros(n, dtype=bool)
    ext_xyz = np.zeros((n, 3), dtype=np.float32)
    ext_rpy = np.zeros((n, 3), dtype=np.float32)
    depth_scale = np.ones(n, dtype=np.float32)
    noise_max = np.zeros(n, dtype=np.float32)
    drop_prob = np.zeros(n, dtype=np.float32)
    hole_area = np.zeros(n, dtype=np.float32)
    delay_steps = np.zeros(n, dtype=np.int32)

    rpy_rad = np.radians(cfg.extrinsic_rpy_deg).astype(np.float32)
    for i, eid in enumerate(env_ids):
        rng = np.random.default_rng(layout_env_seed(layout_seed, int(eid)) ^ int(env_control_steps[i]))
        heavy = bool(rng.random() < tier.vision_heavy_prob)
        is_heavy[i] = heavy
        r = float(ramp[i]) if heavy else 1.0

        ext_xyz[i] = rng.uniform(-cfg.extrinsic_xyz_m, cfg.extrinsic_xyz_m, size=3)
        ext_rpy[i] = rng.uniform(-rpy_rad, rpy_rad)

        scale_err = (cfg.heavy_depth_scale_err * r) if heavy else cfg.light_depth_scale_err
        depth_scale[i] = float(1.0 + rng.uniform(-scale_err, scale_err))
        noise_max[i] = float(
            rng.uniform(0.0, cfg.heavy_range_noise_max_m * r if heavy else cfg.light_range_noise_max_m)
        )
        drop_prob[i] = float(
            rng.uniform(0.0, cfg.heavy_drop_prob_max * r if heavy else cfg.light_drop_prob_max)
        )
        hole_area[i] = float(
            rng.uniform(0.0, cfg.heavy_hole_area_max * r if heavy else cfg.light_hole_area_max)
        )
        delays = cfg.heavy_delay_ms if heavy else cfg.light_delay_ms
        delay_ms = int(rng.choice(delays))
        delay_steps[i] = max(1, int(round(delay_ms / 20.0)))

    return {
        "is_heavy": is_heavy,
        "extrinsic_xyz_m": ext_xyz,
        "extrinsic_rpy_rad": ext_rpy,
        "depth_scale": depth_scale,
        "range_noise_max_m": noise_max,
        "drop_prob": drop_prob,
        "hole_area": hole_area,
        "delay_steps": delay_steps,
    }


def apply_v25_depth_corruption_np(
    depth: np.ndarray,
    params: dict[str, np.ndarray],
    rng: np.random.Generator,
    depth_min: float = 0.25,
    depth_max: float = 5.0,
) -> np.ndarray:
    out = depth.astype(np.float32, copy=True)
    n, h, w = out.shape
    valid = np.isfinite(out) & (out >= depth_min) & (out <= depth_max)

    scale = params["depth_scale"][:, None, None]
    out = np.where(valid, out * scale, out)

    sigma_max = params["range_noise_max_m"][:, None, None]
    sigma = sigma_max * np.clip(out, 0.0, depth_max) / 6.0
    noise = rng.normal(0.0, 1.0, size=out.shape).astype(np.float32) * sigma
    out = np.where(valid, out + noise, out)

    drop_p = params["drop_prob"][:, None, None]
    dropped = rng.random(size=out.shape) < drop_p
    out = np.where(dropped, np.nan, out)

    total_px = h * w
    for i in range(n):
        area_frac = float(params["hole_area"][i])
        if area_frac <= 1e-6:
            continue
        target_px = max(1, int(round(area_frac * total_px)))
        aspect = float(rng.uniform(0.5, 2.0))
        ph = max(1, min(h, int(round(math.sqrt(target_px / aspect)))))
        pw = max(1, min(w, int(round(target_px / max(1, ph)))))
        y0 = int(rng.integers(0, max(1, h - ph + 1)))
        x0 = int(rng.integers(0, max(1, w - pw + 1)))
        out[i, y0 : y0 + ph, x0 : x0 + pw] = np.nan

    still_valid = np.isfinite(out) & (out >= depth_min) & (out <= depth_max)
    return np.where(still_valid, out, np.nan).astype(np.float32)


def sample_push_wrench(
    num_envs: int,
    strength: np.ndarray,
    rng: np.random.Generator,
    cfg: DeployPhysicalDRCfg = DeployPhysicalDRCfg(),
) -> tuple[np.ndarray, np.ndarray]:
    s = strength[:, None].astype(np.float32)
    fxy = rng.uniform(-cfg.push_force_xy_n, cfg.push_force_xy_n, size=(num_envs, 2)).astype(np.float32)
    fz = rng.uniform(cfg.push_force_z_n[0], cfg.push_force_z_n[1], size=(num_envs, 1)).astype(np.float32)
    forces = np.concatenate([fxy, fz], axis=-1) * s

    t_lim = np.asarray(cfg.push_torque_xyz_nm, dtype=np.float32)[None, :]
    torques = rng.uniform(-t_lim, t_lim, size=(num_envs, 3)).astype(np.float32) * s
    return forces, torques
