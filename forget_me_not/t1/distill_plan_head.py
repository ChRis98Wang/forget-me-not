"""Swing-only joint correction from the student's own four predicted foot plans."""
import math

import torch
from torch import nn

from .gait import DT


class PlanAction(nn.Module):
    """Map each yaw-frame lift-off to landing XY prediction to its leg's three joints."""

    def __init__(self, memory_dim: int, frequency: float):
        super().__init__()
        if not 0.5 <= frequency <= 4.0:
            raise ValueError("Expected a Trot frequency in [0.5, 4] Hz")
        self.frequency = float(frequency)
        self.register_buffer("_offsets", torch.tensor([0., .5, .5, 0.]), persistent=False)
        # Exact MemoryHeads.foothold contract, including the 10 cm output unit.
        self.predictor = nn.Sequential(nn.Linear(memory_dim + 44, 64), nn.ELU(), nn.Linear(64, 8))
        self.mapper = nn.Sequential(nn.Linear(44 + 5, 64), nn.ELU(), nn.Linear(64, 4 * 3 * 2))
        nn.init.zeros_(self.mapper[-1].weight)
        nn.init.zeros_(self.mapper[-1].bias)

    @torch.no_grad()
    def _swing_gate(self, proprio):
        """Match Toy PrecisionTrot.clock at the next 50 Hz tick, in FL/FR/RL/RR order."""
        sine, cosine = proprio[..., -2:].unbind(-1)
        phase = torch.atan2(sine, cosine) / math.tau
        upcoming = (phase + DT * self.frequency) % 1.
        # 60% stance, with the 10% double-support interval centred on each beat.
        u = (upcoming[..., None] + self._offsets - .05) % 1.
        wave = torch.sin(math.pi * (u / .40)).square()
        # The plan is supervised only in swing. Also silence uninitialized clock rows.
        active = (u < .40) & ((sine != 0.) | (cosine != 0.))[..., None]
        return torch.where(active, wave * (1. + .35 * (1. - wave)), 0.)

    def forward(self, memory_features, scaled_proprio_44, command_5):
        """Return [..., 12] radians for a tick or sequence, given encoded waypoint commands."""
        shape = memory_features.shape[:-1]
        if (scaled_proprio_44.shape != (*shape, 44) or command_5.shape != (*shape, 5)
                or memory_features.shape[-1] != self.predictor[0].in_features - 44):
            raise ValueError("Expected aligned memory, 44 proprioceptive and 5 waypoint features")
        # Only the supervised foothold loss trains the predictor. Keep the plan
        # in its original units and clip outlier displacements at 50 cm per axis.
        with torch.no_grad():
            xy = self.predictor(torch.cat((memory_features, scaled_proprio_44), -1))
            xy = xy.unflatten(-1, (4, 2)).clamp(-5., 5.)
        matrix = self.mapper(torch.cat((scaled_proprio_44, command_5), -1)).unflatten(-1, (4, 3, 2))
        # No additive path around the plan. Zero XY gives zero correction.
        mapped = (matrix * xy.unsqueeze(-2)).sum(-1)
        gate = self._swing_gate(scaled_proprio_44)
        return (.08 * gate[..., None] * mapped.tanh()).flatten(-2)
