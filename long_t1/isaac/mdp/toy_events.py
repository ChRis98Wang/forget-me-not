"""Reset and interval push events applying forget-me-not deploy physical DR."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from .events import reset_robot
from .state import task_state
from .toy_dr import sample_physical_dr, sample_push_wrench


def reset_toy_robot(env: Any, env_ids: Tensor) -> None:
    reset_robot(env, env_ids)
    state = task_state(env)
    n = len(env_ids)
    if n == 0:
        return

    state.reset_toy_metrics(env_ids)
    sampled = sample_physical_dr(
        num_envs=n,
        toy_count=state.toy_curriculum.toy_count,
        rng=state._toy_rng,
        cfg=state.phys_dr_cfg,
        progressive_dr=state.toy_curriculum.progressive_dr,
    )
    id_np = env_ids.detach().cpu().numpy().astype(np.int64)
    for k, v in sampled.items():
        state.phys_dr[k][id_np] = v

    robot = env.scene["robot"]
    dev = env.device
    kp = torch.from_numpy(sampled["kp_scale"] * state.phys_dr_cfg.kp_base).to(dev)
    kd = torch.from_numpy(sampled["kd_scale"] * state.phys_dr_cfg.kd_base).to(dev)
    if hasattr(robot, "write_joint_stiffness_to_sim"):
        robot.write_joint_stiffness_to_sim(kp, joint_ids=state.leg_ids, env_ids=env_ids)
        robot.write_joint_damping_to_sim(kd, joint_ids=state.leg_ids, env_ids=env_ids)

    q_off = torch.from_numpy(sampled["init_joint_offset_rad"]).to(dev)
    w_vel = torch.from_numpy(sampled["init_wheel_vel_rad_s"]).to(dev)
    q_pos = robot.data.joint_pos[env_ids].clone()
    q_vel = robot.data.joint_vel[env_ids].clone()
    q_pos[:, state.leg_ids] += q_off
    q_vel[:, state.wheel_ids] += w_vel
    robot.write_joint_state_to_sim(q_pos, q_vel, env_ids=env_ids)


def apply_toy_push(env: Any, env_ids: Tensor) -> None:
    state = task_state(env)
    n = len(env_ids)
    if n == 0:
        return
    id_np = env_ids.detach().cpu().numpy().astype(np.int64)
    strength = state.phys_dr["strength"][id_np]
    forces_np, torques_np = sample_push_wrench(n, strength, state._toy_rng, state.phys_dr_cfg)

    dev = env.device
    forces = torch.from_numpy(forces_np).to(dev).unsqueeze(1)
    torques = torch.from_numpy(torques_np).to(dev).unsqueeze(1)
    robot = env.scene["robot"]
    if hasattr(robot, "set_external_force_and_torque"):
        robot.set_external_force_and_torque(forces, torques, body_ids=[0], env_ids=env_ids)
