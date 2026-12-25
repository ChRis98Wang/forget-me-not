"""2D Continuous EDT Risk Field & Dual-Channel SRU Decoder Adapter for LoNG-Risk-Foothold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LoNGRiskGridSpec:
    x_min: float = -0.36
    x_max: float = 0.84
    y_min: float = -0.45
    y_max: float = 0.45
    nx: int = 40
    ny: int = 30
    edt_r0_m: float = 0.015
    edt_sigma_m: float = 0.035
    front_foot_kernel: tuple[int, int] = (3, 3)
    rear_wheel_kernel: tuple[int, int] = (5, 3)

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / self.nx

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / self.ny

    def cell_centers_local(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.x_min + (np.arange(self.nx, dtype=np.float32) + 0.5) * self.dx
        ys = self.y_min + (np.arange(self.ny, dtype=np.float32) + 0.5) * self.dy
        return np.meshgrid(xs, ys, indexing="ij")


def compute_long_edt_target_np(
    boxes_local: np.ndarray,
    spec: LoNGRiskGridSpec = LoNGRiskGridSpec(),
) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = spec.cell_centers_local()
    active = boxes_local[boxes_local[:, 4] > 0.0]
    if active.shape[0] == 0:
        margin = np.full((spec.nx, spec.ny), 10.0, dtype=np.float32)
        return margin, np.zeros((spec.nx, spec.ny), dtype=np.float32)

    cx = active[:, 0][None, None, :]
    cy = active[:, 1][None, None, :]
    hx = active[:, 2][None, None, :]
    hy = active[:, 3][None, None, :]
    dx = np.maximum(0.0, np.abs(gx[:, :, None] - cx) - hx)
    dy = np.maximum(0.0, np.abs(gy[:, :, None] - cy) - hy)
    margin = np.hypot(dx, dy).min(axis=-1).astype(np.float32)
    excess = np.maximum(0.0, margin - spec.edt_r0_m)
    prob = np.exp(-0.5 * (excess / max(1e-6, spec.edt_sigma_m)) ** 2).astype(np.float32)
    return margin, np.clip(prob, 0.0, 1.0)


def _max_pool2d_np(grid: np.ndarray, kx: int, ky: int) -> np.ndarray:
    px, py = kx // 2, ky // 2
    h, w = grid.shape
    padded = np.pad(grid, ((px, px), (py, py)), mode="edge")
    out = np.full_like(grid, -np.inf)
    for ix in range(kx):
        for iy in range(ky):
            out = np.maximum(out, padded[ix : ix + h, iy : iy + w])
    return out.astype(np.float32)


def dilate_long_foot_wheel_np(
    toy_prob: np.ndarray,
    spec: LoNGRiskGridSpec = LoNGRiskGridSpec(),
) -> tuple[np.ndarray, np.ndarray]:
    return (
        _max_pool2d_np(toy_prob, spec.front_foot_kernel[0], spec.front_foot_kernel[1]),
        _max_pool2d_np(toy_prob, spec.rear_wheel_kernel[0], spec.rear_wheel_kernel[1]),
    )


def _bilinear_sample(grid: np.ndarray, x: float, y: float, spec: LoNGRiskGridSpec) -> float:
    fx = float(np.clip((x - spec.x_min) / spec.dx - 0.5, 0.0, spec.nx - 1.0001))
    fy = float(np.clip((y - spec.y_min) / spec.dy - 0.5, 0.0, spec.ny - 1.0001))
    x0, y0 = int(np.floor(fx)), int(np.floor(fy))
    x1, y1 = min(x0 + 1, spec.nx - 1), min(y0 + 1, spec.ny - 1)
    wx, wy = fx - x0, fy - y0
    return float(
        (1 - wx) * (1 - wy) * grid[x0, y0]
        + wx * (1 - wy) * grid[x1, y0]
        + (1 - wx) * wy * grid[x0, y1]
        + wx * wy * grid[x1, y1]
    )


def sample_long_12d_risk_grad_np(
    p_front: np.ndarray,
    p_rear: np.ndarray,
    leg_xy_local: np.ndarray,
    spec: LoNGRiskGridSpec = LoNGRiskGridSpec(),
    rear_leg_indices: tuple[int, int] = (2, 3),
) -> np.ndarray:
    ex, ey = spec.dx, spec.dy
    out = np.zeros((4, 3), dtype=np.float32)
    for i in range(4):
        field = p_rear if i in rear_leg_indices else p_front
        lx, ly = float(leg_xy_local[i, 0]), float(leg_xy_local[i, 1])
        out[i, 0] = _bilinear_sample(field, lx, ly, spec)
        out[i, 1] = (_bilinear_sample(field, lx + ex, ly, spec) - _bilinear_sample(field, lx - ex, ly, spec)) / (2.0 * ex)
        out[i, 2] = (_bilinear_sample(field, lx, ly + ey, spec) - _bilinear_sample(field, lx, ly - ey, spec)) / (2.0 * ey)
    return out.reshape(-1)


def compute_foothold_edt_shaping_np(
    p_front_gt: np.ndarray,
    p_rear_gt: np.ndarray,
    leg_xy_local: np.ndarray,
    leg_in_stance: np.ndarray,
    spec: LoNGRiskGridSpec = LoNGRiskGridSpec(),
    rear_leg_indices: tuple[int, int] = (2, 3),
) -> float:
    vals = []
    for i in range(4):
        if not bool(leg_in_stance[i]):
            continue
        field = p_rear_gt if i in rear_leg_indices else p_front_gt
        vals.append(_bilinear_sample(field, float(leg_xy_local[i, 0]), float(leg_xy_local[i, 1]), spec))
    return float(np.mean(vals)) if vals else 0.0


def build_long_torch_risk_modules() -> tuple[Any, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DualChannelLoNGDecoderHead(nn.Module):
        def __init__(self, hidden_dim: int = 512, nx: int = 40, ny: int = 30) -> None:
            super().__init__()
            self.nx, self.ny = nx, ny
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, 512),
                nn.ELU(),
                nn.Linear(512, 2 * nx * ny),
            )

        def forward(self, sru_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.mlp(sru_hidden).view(-1, 2, self.nx, self.ny)
            return out[:, 0], out[:, 1]

        @staticmethod
        def loss(
            pred_h: torch.Tensor,
            gt_h: torch.Tensor,
            pred_risk_logits: torch.Tensor,
            gt_risk_prob: torch.Tensor,
            edge_thresh_m: float = 0.015,
            hazard_thresh_m: float = 0.030,
            risk_weight: float = 1.0,
        ) -> torch.Tensor:
            edge_w = torch.where(gt_h.abs() > edge_thresh_m, 2.0, 1.0)
            haz_w = torch.where(gt_h > hazard_thresh_m, 3.0, 1.0)
            h_loss = (F.smooth_l1_loss(pred_h, gt_h, beta=0.05, reduction="none") * edge_w * haz_w).mean()
            r_loss = F.binary_cross_entropy_with_logits(pred_risk_logits, gt_risk_prob)
            return h_loss + risk_weight * r_loss

    class LoNGFootholdActorAdapter(nn.Module):
        def __init__(self, risk_dim: int = 12, action_dim: int = 12, hidden: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(risk_dim, hidden), nn.ELU(), nn.Linear(hidden, action_dim))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, base_action: torch.Tensor, leg_risk_grad_12d: torch.Tensor) -> torch.Tensor:
            return base_action + self.net(leg_risk_grad_12d.detach())

    return DualChannelLoNGDecoderHead, LoNGFootholdActorAdapter
