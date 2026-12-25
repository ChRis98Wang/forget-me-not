"""V25 visual-DR-enabled TensorToF subclass for LoNG-Toy-T1-v0."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from .mdp.toy_dr import (
    V25VisualDRCfg,
    apply_v25_depth_corruption_np,
    sample_v25_visual_dr,
)
from .tof import DepthSource, TensorToF


def _rpy_to_quat_wxyz(rpy: Tensor) -> Tensor:
    half = 0.5 * rpy
    cr, cp, cy = torch.cos(half[:, 0]), torch.cos(half[:, 1]), torch.cos(half[:, 2])
    sr, sp, sy = torch.sin(half[:, 0]), torch.sin(half[:, 1]), torch.sin(half[:, 2])
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.stack([w, x, y, z], dim=-1)


def _quat_mul_wxyz(q1: Tensor, q2: Tensor) -> Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


class V25TensorToF(TensorToF):
    def __init__(
        self,
        cfg: dict[str, Any],
        num_envs: int,
        device: str,
        v25_cfg: V25VisualDRCfg = V25VisualDRCfg(),
        layout_seed: int = 2026,
        progressive_dr: bool = True,
    ) -> None:
        super().__init__(cfg=cfg, num_envs=num_envs, device=device)
        self.v25_cfg = v25_cfg
        self.layout_seed = int(layout_seed)
        self.progressive_dr = bool(progressive_dr)
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self._rng = np.random.default_rng(self.layout_seed)
        self._env_steps = np.zeros(num_envs, dtype=np.int64)
        self._v25_params: dict[str, np.ndarray] = sample_v25_visual_dr(
            env_ids=np.arange(num_envs),
            toy_count=4,
            layout_seed=self.layout_seed,
            env_control_steps=self._env_steps,
            cfg=self.v25_cfg,
            progressive_dr=self.progressive_dr,
        )
        self._per_env_queue: list[list[tuple[int, Tensor, Tensor, Tensor]]] = [[] for _ in range(num_envs)]
        self._tick = 0

    def reset_v25(self, ids: Tensor, toy_count: int) -> None:
        self.reset(ids)
        id_np = ids.detach().cpu().numpy().astype(np.int64)
        sampled = sample_v25_visual_dr(
            env_ids=id_np,
            toy_count=toy_count,
            layout_seed=self.layout_seed,
            env_control_steps=self._env_steps[id_np],
            cfg=self.v25_cfg,
            progressive_dr=self.progressive_dr,
        )
        for k, v in sampled.items():
            self._v25_params[k][id_np] = v
        for eid in id_np:
            self._per_env_queue[int(eid)].clear()

    def update(
        self,
        pos: Tensor,
        quat: Tensor,
        boxes: Tensor,
        *,
        source: DepthSource | None = None,
    ) -> tuple[Tensor, Tensor]:
        self._env_steps += 1
        self._tick += 1
        self._now = self._tick * 0.02

        if (self._tick - 1) % 5 == 0:
            if source is not None:
                depth, cam_pose = source()
                depth = depth.clone()
                cam_pos = cam_pose[:, :3].clone()
                cam_quat = cam_pose[:, 3:7].clone()
            else:
                depth, cam_pose = self._analytic_depth(pos, quat, boxes)
                cam_pos = cam_pose[:, :3]
                cam_quat = cam_pose[:, 3:7]

            corrupted_np = apply_v25_depth_corruption_np(
                depth.detach().cpu().numpy(),
                self._v25_params,
                self._rng,
                depth_min=self.v25_cfg.depth_min_m,
                depth_max=self.v25_cfg.depth_max_m,
            )
            corrupted = torch.from_numpy(corrupted_np).to(device=self._device, dtype=depth.dtype)

            ext_xyz = torch.from_numpy(self._v25_params["extrinsic_xyz_m"]).to(self._device, dtype=cam_pos.dtype)
            ext_rpy = torch.from_numpy(self._v25_params["extrinsic_rpy_rad"]).to(self._device, dtype=cam_pos.dtype)
            cam_pos = cam_pos + ext_xyz
            cam_quat = _quat_mul_wxyz(cam_quat, _rpy_to_quat_wxyz(ext_rpy))

            delays = self._v25_params["delay_steps"]
            for i in range(self._num_envs):
                ready = self._tick + int(delays[i])
                self._per_env_queue[i].append((ready, corrupted[i], cam_pos[i], cam_quat[i]))

        delivered_ids: list[int] = []
        delivered_depth: list[Tensor] = []
        delivered_pose: list[Tensor] = []
        for i in range(self._num_envs):
            q = self._per_env_queue[i]
            latest = None
            while q and q[0][0] <= self._tick:
                latest = q.pop(0)
            if latest is not None:
                _, d_i, p_i, q_i = latest
                delivered_ids.append(i)
                delivered_depth.append(d_i)
                delivered_pose.append(torch.cat([p_i, q_i], dim=-1))

        if delivered_ids:
            idx = torch.tensor(delivered_ids, device=self._device, dtype=torch.long)
            self.sensor.push(
                torch.stack(delivered_depth, dim=0),
                torch.stack(delivered_pose, dim=0),
                self._now,
                env_ids=idx,
            )

        return self._project(pos, quat)
