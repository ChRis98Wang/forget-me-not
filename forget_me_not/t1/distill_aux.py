"""Training-only decoders. Never register these on the deployable JointStudent."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MemoryHeads(nn.Module):
    """Decode four foot patches at camera rate and contact probability at control rate."""

    def __init__(self, memory_dim, terrain_weight, risk_weight, teacher_fraction):
        super().__init__()
        self.terrain_weight = terrain_weight
        self.risk_weight = risk_weight
        self.teacher_fraction = teacher_fraction
        self.terrain = self.risk = None
        if terrain_weight:
            self.terrain = nn.Linear(memory_dim, 4 * 9 * 9)
            nn.init.normal_(self.terrain.weight, std=.005)
            nn.init.zeros_(self.terrain.bias)
        if risk_weight:
            # Live proprioception disambiguates the five ticks sharing a readout.
            self.risk = nn.Sequential(nn.Linear(memory_dim + 44, 64), nn.ELU(), nn.Linear(64, 1))
            nn.init.constant_(self.risk[-1].bias, math.log(.01 / .99))

    def forward(self, memory, proprio):
        terrain = self.terrain(memory) if self.terrain is not None else None
        risk = None
        if self.risk is not None:
            risk = self.risk(torch.cat((memory, proprio), -1)).squeeze(-1)
        return terrain, risk

    def loss_sums(self, predictions, labels, frame_scale):
        """Gradients reach the memory, never the labels. Sum over lanes and time."""
        terrain, logits = predictions
        valid = labels["valid"]
        cost, stats = 0., {}
        if terrain is not None:
            frames = (valid & labels["fresh"])[..., None]
            target = labels["terrain_target"]
            if target.shape != terrain.shape:
                raise ValueError("Expected four 9x9 terrain labels per observation")
            target = torch.where(frames, target.detach(), 0.)
            # One output unit is 5 cm. Give sparse raised cells extra weight
            # so predicting a flat floor everywhere is less attractive.
            error = torch.where(frames, terrain, 0.) - target / .05
            raised = target > .005
            cell_loss = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.2, reduction="none")
            height = (cell_loss * (1. + 3. * raised)).mean(-1).sum() * frame_scale
            cost = cost + self.terrain_weight * height
            mae_cm = error.detach().abs() * 5.
            stats.update(terrain_loss=height.detach(),
                         terrain_mae_cm=mae_cm.mean(-1).sum() * frame_scale,
                         raised_error_cm=(mae_cm * raised).sum(), raised_cells=raised.sum())
        if logits is not None:
            real = labels["contact_target"]
            if real.shape != logits.shape or ("teacher_risk" in labels and labels["teacher_risk"].shape != logits.shape):
                raise ValueError("Expected one contact label per executed control interval")
            real = torch.where(valid, real.detach(), 0.)
            mix = self.teacher_fraction if "teacher_risk" in labels else 0.
            target = real
            if mix:
                soft = torch.where(valid, labels["teacher_risk"].detach(), 0.)
                target = torch.lerp(real, soft, mix)
            logits = torch.where(valid, logits, 0.)
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            risk = torch.where(valid, bce, 0.).sum()
            cost = cost + self.risk_weight * risk
            prob = torch.where(valid, logits.detach().sigmoid(), 0.)
            stats.update(risk_bce=risk.detach(), risk_brier=(prob - real).square().sum(),
                         risk_predicted_rate=prob.sum(), risk_contact_rate=real.sum())
        return cost, stats
