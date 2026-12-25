"""GPU-native 2D continuous risk field head & detached 12D (p, grad_x, grad_y) foothold residual for V7.

Deployment contract (Sim2Real safe):
- Inference uses ONLY FMN memory features (derived strictly from 50 Hz proprio + 10 Hz ToF).
- Zero privileged sim tensors (boxes, world pose, contact forces) enter the Actor path.
- RiskFieldV7Head is supervised strictly by continuous soft-target BCE (detached from PPO action loss).
- ZeroInitRiskFieldResidual starts at exact zero output so iteration 0 matches V7 cleanly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Nominal 4-leg touchdown coordinates in normalized [-1, 1] grid coordinates on the 9x9 local map
# Order: FL, FR, RL, RR (row=x forward, col=y lateral)
_NOMINAL_LEG_GRID_XY = (
    (0.35, 0.35),   # Front-Left
    (0.35, -0.35),  # Front-Right
    (-0.40, 0.35),  # Rear-Left wheel
    (-0.40, -0.35), # Rear-Right wheel
)


class RiskFieldV7Head(nn.Module):
    """Maps FMN proprio+ToF memory features [..., mem_dim] -> [..., 1, 9, 9] toy-body risk logits."""

    def __init__(self, mem_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(mem_dim, 81)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, memory_features: torch.Tensor) -> torch.Tensor:
        prefix = memory_features.shape[:-1]
        x = self.proj(memory_features).reshape(-1, 1, 9, 9)
        logits = self.conv(x)
        return logits.reshape(*prefix, 1, 9, 9)


def anisotropic_dilate_and_sample_12d(risk_logits: torch.Tensor) -> torch.Tensor:
    """Zero-parameter front-foot (3x3) & rear-wheel (5x3) dilation + detached 12D (p, dp/dx, dp/dy)."""
    prefix = risk_logits.shape[:-3]
    p_toy = torch.sigmoid(risk_logits.detach()).reshape(-1, 1, 9, 9)

    p_front = F.max_pool2d(p_toy, kernel_size=3, stride=1, padding=1)
    p_rear = F.max_pool2d(p_toy, kernel_size=(5, 3), stride=1, padding=(2, 1))

    # Central-difference spatial gradients (dx along H/dim=-2, dy along W/dim=-1)
    def grad_xy(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gx = 0.5 * (F.pad(field, (0, 0, 0, 2), mode="replicate")[:, :, 2:, :]
                    - F.pad(field, (0, 0, 2, 0), mode="replicate")[:, :, :-2, :])
        gy = 0.5 * (F.pad(field, (0, 2, 0, 0), mode="replicate")[:, :, :, 2:]
                    - F.pad(field, (2, 0, 0, 0), mode="replicate")[:, :, :, :-2])
        return gx, gy

    fgx, fgy = grad_xy(p_front)
    rgx, rgy = grad_xy(p_rear)

    front_pack = torch.cat((p_front, fgx, fgy), dim=1)  # [N, 3, 9, 9]
    rear_pack = torch.cat((p_rear, rgx, rgy), dim=1)    # [N, 3, 9, 9]

    n = p_toy.shape[0]
    feats = []
    for i, (gx_n, gy_n) in enumerate(_NOMINAL_LEG_GRID_XY):
        pack = rear_pack if i >= 2 else front_pack
        # grid_sample expects (x=col/W, y=row/H) in [-1, 1]
        grid = pack.new_tensor([[[[gy_n, gx_n]]]]).expand(n, 1, 1, 2)
        sampled = F.grid_sample(pack, grid, mode="bilinear", padding_mode="border", align_corners=True)
        feats.append(sampled.reshape(n, 3))

    return torch.cat(feats, dim=-1).reshape(*prefix, 12)


class ZeroInitRiskFieldResidual(nn.Module):
    """Zero-initialized residual injecting detached 12D (p, grad_x, grad_y) into 12D leg action mean."""

    def __init__(self, in_dim: int = 12, action_dim: int = 12, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, action_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat_12d: torch.Tensor) -> torch.Tensor:
        return self.net(feat_12d.detach())


def risk_field_v7_loss(
    risk_logits: torch.Tensor,
    height_81: torch.Tensor,
    pose_z: torch.Tensor,
    toy_thresh_m: float = 0.015,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training-only continuous soft-field BCE loss + Brier score from privileged 9x9 terrain height."""
    relief = (height_81 - (0.4 - pose_z)).reshape(-1, 1, 9, 9)
    occ = (relief > toy_thresh_m).float()
    # Multi-ring smooth decay around each toy cell on GPU (1.0 on toy, ~0.65 ring-1, ~0.30 ring-2)
    ring1 = F.max_pool2d(occ, kernel_size=3, stride=1, padding=1)
    ring2 = F.max_pool2d(ring1, kernel_size=3, stride=1, padding=1)
    target = torch.clamp(occ + 0.65 * (ring1 - occ) + 0.30 * (ring2 - ring1), 0.0, 1.0)

    logits_flat = risk_logits.reshape(-1, 1, 9, 9)
    loss = F.binary_cross_entropy_with_logits(logits_flat, target)
    brier = (torch.sigmoid(logits_flat) - target).pow(2).mean()
    return loss, brier
