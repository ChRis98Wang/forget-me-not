"""2D Continuous EDT Risk Field, 4-ch SE(2) Rolling Evidence Grid, Anisotropic Dilation,
12D (p, grad_x, grad_y) Leg Sampler, and 40/120 ms Rear-Wheel Swept Risk for FMN-V7-RiskField.

Core geometry & math are pure NumPy (zero-dependency testable); PyTorch FiLM Conv head
and zero-init residual adapter are enabled automatically when torch is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RiskFieldGridSpec:
    x_min: float = -0.36
    x_max: float = 0.92
    y_min: float = -0.48
    y_max: float = 0.48
    nx: int = 32
    ny: int = 24
    edt_r0_m: float = 0.015
    edt_sigma_m: float = 0.035
    ttl_s: float = 2.4
    front_foot_kernel: tuple[int, int] = (3, 3)   # 24 mm disc
    rear_wheel_kernel: tuple[int, int] = (5, 3)   # 144 x 34 mm X-aligned rect

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / self.nx

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / self.ny

    def cell_centers_local(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.x_min + (np.arange(self.nx, dtype=np.float32) + 0.5) * self.dx
        ys = self.y_min + (np.arange(self.ny, dtype=np.float32) + 0.5) * self.dy
        return np.meshgrid(xs, ys, indexing="ij")  # [nx, ny]


def compute_toy_edt_margin_np(
    boxes_local: np.ndarray,
    spec: RiskFieldGridSpec = RiskFieldGridSpec(),
) -> np.ndarray:
    """Exact analytical Euclidean distance from each grid cell center to nearest toy box edge."""
    gx, gy = spec.cell_centers_local()  # [nx, ny]
    active = boxes_local[boxes_local[:, 4] > 0.0]
    if active.shape[0] == 0:
        return np.full((spec.nx, spec.ny), 10.0, dtype=np.float32)

    cx = active[:, 0][None, None, :]
    cy = active[:, 1][None, None, :]
    hx = active[:, 2][None, None, :]
    hy = active[:, 3][None, None, :]

    dx = np.maximum(0.0, np.abs(gx[:, :, None] - cx) - hx)
    dy = np.maximum(0.0, np.abs(gy[:, :, None] - cy) - hy)
    dist = np.hypot(dx, dy)  # [nx, ny, M]
    return dist.min(axis=-1).astype(np.float32)


def margin_to_soft_risk_np(
    margin_m: np.ndarray,
    r0_m: float = 0.015,
    sigma_m: float = 0.035,
) -> np.ndarray:
    """Convert Euclidean distance-to-toy-edge (m) into smooth probability P_toy*(x, y) in [0, 1]."""
    excess = np.maximum(0.0, np.asarray(margin_m, dtype=np.float32) - r0_m)
    prob = np.exp(-0.5 * (excess / max(1e-6, sigma_m)) ** 2)
    return np.clip(prob, 0.0, 1.0).astype(np.float32)


def _max_pool2d_np(grid: np.ndarray, kx: int, ky: int) -> np.ndarray:
    """Zero-parameter axis-aligned max pooling over [..., H, W] array."""
    px, py = kx // 2, ky // 2
    orig_shape = grid.shape
    h, w = orig_shape[-2], orig_shape[-1]
    flat = grid.reshape(-1, h, w)
    padded = np.pad(flat, ((0, 0), (px, px), (py, py)), mode="edge")
    out = np.full_like(flat, -np.inf)
    for ix in range(kx):
        for iy in range(ky):
            out = np.maximum(out, padded[:, ix : ix + h, iy : iy + w])
    return out.reshape(orig_shape).astype(np.float32)


def dilate_foot_and_wheel_np(
    toy_prob: np.ndarray,
    spec: RiskFieldGridSpec = RiskFieldGridSpec(),
) -> tuple[np.ndarray, np.ndarray]:
    """Derive front-foot (disc) and rear-wheel (X-elongated rect) risk fields from P_toy with zero params."""
    p_front = _max_pool2d_np(toy_prob, spec.front_foot_kernel[0], spec.front_foot_kernel[1])
    p_rear = _max_pool2d_np(toy_prob, spec.rear_wheel_kernel[0], spec.rear_wheel_kernel[1])
    return p_front, p_rear


def _bilinear_sample_2d_np(grid: np.ndarray, x: np.ndarray, y: np.ndarray, spec: RiskFieldGridSpec) -> np.ndarray:
    """Bilinear sample [nx, ny] grid at local (x, y) coordinates."""
    fx = (x - spec.x_min) / spec.dx - 0.5
    fy = (y - spec.y_min) / spec.dy - 0.5
    fx = np.clip(fx, 0.0, spec.nx - 1.0001)
    fy = np.clip(fy, 0.0, spec.ny - 1.0001)

    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, spec.nx - 1)
    y1 = np.minimum(y0 + 1, spec.ny - 1)
    wx = fx - x0
    wy = fy - y0

    v00 = grid[x0, y0]
    v10 = grid[x1, y0]
    v01 = grid[x0, y1]
    v11 = grid[x1, y1]
    return ((1 - wx) * (1 - wy) * v00 + wx * (1 - wy) * v10 + (1 - wx) * wy * v01 + wx * wy * v11).astype(np.float32)


def sample_leg_risk_and_grad_np(
    p_front: np.ndarray,
    p_rear: np.ndarray,
    leg_xy_local: np.ndarray,
    spec: RiskFieldGridSpec = RiskFieldGridSpec(),
    rear_leg_indices: tuple[int, int] = (2, 3),
) -> np.ndarray:
    """Sample (p_i, dp/dx, dp/dy) at 4 leg touchdown centers -> [12] float32."""
    eps_x = spec.dx
    eps_y = spec.dy
    out = np.zeros((4, 3), dtype=np.float32)
    for i in range(4):
        field = p_rear if i in rear_leg_indices else p_front
        lx = np.array([leg_xy_local[i, 0]], dtype=np.float32)
        ly = np.array([leg_xy_local[i, 1]], dtype=np.float32)
        p0 = _bilinear_sample_2d_np(field, lx, ly, spec)[0]
        px_p = _bilinear_sample_2d_np(field, lx + eps_x, ly, spec)[0]
        px_m = _bilinear_sample_2d_np(field, lx - eps_x, ly, spec)[0]
        py_p = _bilinear_sample_2d_np(field, lx, ly + eps_y, spec)[0]
        py_m = _bilinear_sample_2d_np(field, lx, ly - eps_y, spec)[0]
        out[i, 0] = p0
        out[i, 1] = (px_p - px_m) / (2.0 * eps_x)
        out[i, 2] = (py_p - py_m) / (2.0 * eps_y)
    return out.reshape(-1)


def sample_rear_wheel_sweep_risk_np(
    p_rear: np.ndarray,
    rear_xy_local: np.ndarray,
    base_vel_xy_local: np.ndarray,
    horizons_s: tuple[float, ...] = (0.04, 0.12),
    spec: RiskFieldGridSpec = RiskFieldGridSpec(),
) -> np.ndarray:
    """V7 passive rear-wheel swept trajectory risk over 40 ms / 120 ms horizons -> [2, len(horizons)]."""
    out = np.zeros((2, len(horizons_s)), dtype=np.float32)
    for wi in range(2):
        x0, y0 = float(rear_xy_local[wi, 0]), float(rear_xy_local[wi, 1])
        for hi, dt in enumerate(horizons_s):
            ts = np.linspace(0.0, dt, 3, dtype=np.float32)
            xs = x0 + base_vel_xy_local[0] * ts
            ys = y0 + base_vel_xy_local[1] * ts
            vals = _bilinear_sample_2d_np(p_rear, xs, ys, spec)
            out[wi, hi] = float(vals.max())
    return out


class RollingEvidenceGrid2D:
    """4-channel heading-frame rolling evidence grid [4, nx, ny]:
      ch0: max_relief_height_m, ch1: support_conf, ch2: min_age_norm, ch3: observed_mask
    50 Hz SE(2) inverse warp + 10 Hz dense scatter write (no 4-veto bottleneck).
    """

    def __init__(self, spec: RiskFieldGridSpec = RiskFieldGridSpec()) -> None:
        self.spec = spec
        self.grid = np.zeros((4, spec.nx, spec.ny), dtype=np.float32)

    def reset(self) -> None:
        self.grid.fill(0.0)

    def warp_se2(self, dx: float, dy: float, dyaw: float, dt: float = 0.02) -> None:
        gx, gy = self.spec.cell_centers_local()
        c, s = float(np.cos(dyaw)), float(np.sin(dyaw))
        x_prev = c * gx - s * gy + dx
        y_prev = s * gx + c * gy + dy

        in_bounds = (
            (x_prev >= self.spec.x_min)
            & (x_prev <= self.spec.x_max)
            & (y_prev >= self.spec.y_min)
            & (y_prev <= self.spec.y_max)
        )
        warped = np.zeros_like(self.grid)
        for ch in range(4):
            warped[ch] = _bilinear_sample_2d_np(self.grid[ch], x_prev, y_prev, self.spec) * in_bounds

        obs = warped[3] > 0.25
        age = np.where(obs, warped[2] + dt / self.spec.ttl_s, 1.0)
        alive = obs & (age < 1.0)
        warped[0] = np.where(alive, warped[0], 0.0)
        warped[1] = np.where(alive, warped[1], 0.0)
        warped[2] = np.where(alive, age, 0.0)
        warped[3] = alive.astype(np.float32)
        self.grid = warped

    def write_dense_tof_points(self, pts_xyz_local: np.ndarray) -> None:
        if pts_xyz_local.size == 0:
            return
        ix = np.floor((pts_xyz_local[:, 0] - self.spec.x_min) / self.spec.dx).astype(np.int32)
        iy = np.floor((pts_xyz_local[:, 1] - self.spec.y_min) / self.spec.dy).astype(np.int32)
        valid = (ix >= 0) & (ix < self.spec.nx) & (iy >= 0) & (iy < self.spec.ny)
        ix, iy, z = ix[valid], iy[valid], pts_xyz_local[valid, 2]
        for x_i, y_i, z_i in zip(ix, iy, z):
            if self.grid[3, x_i, y_i] < 0.5:
                self.grid[0, x_i, y_i] = float(z_i)
            else:
                self.grid[0, x_i, y_i] = max(float(self.grid[0, x_i, y_i]), float(z_i))
            self.grid[1, x_i, y_i] = 1.0
            self.grid[2, x_i, y_i] = 0.0
            self.grid[3, x_i, y_i] = 1.0


def build_torch_modules() -> tuple[Any, Any]:
    """Optional PyTorch FiLM RiskFieldHead (~15K params) + ZeroInitFootholdResidual."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RiskFieldHead(nn.Module):
        def __init__(self, mem_dim: int = 128) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(4, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
            self.film = nn.Linear(mem_dim, 64)
            self.conv3 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
            self.out = nn.Conv2d(16, 1, kernel_size=1)

        def forward(self, evidence: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
            h = F.elu(self.conv1(evidence))
            h = F.elu(self.conv2(h))
            gamma, beta = self.film(mem).chunk(2, dim=-1)
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
            h = F.elu(self.conv3(h))
            return self.out(h)

        @staticmethod
        def masked_soft_bce(logits: torch.Tensor, target: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
            raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            denom = observed_mask.sum().clamp_min(1.0)
            return (raw * observed_mask).sum() / denom

    class ZeroInitFootholdResidual(nn.Module):
        def __init__(self, in_dim: int = 16, action_dim: int = 12, hidden: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, action_dim))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, risk_features_detached: torch.Tensor) -> torch.Tensor:
            return self.net(risk_features_detached.detach())

    return RiskFieldHead, ZeroInitFootholdResidual
