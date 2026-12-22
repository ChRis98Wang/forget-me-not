"""Causal obstacle memory and a local, shared residual head for the flat toy field.

Sensor front end and odometry alignment run only at collection/inference.
PPO reuses the exact 18x18 evidence delivered to the policy at each tick.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import gait
from .toy_depth import ToyDepth

FRAMES = 384
POINTS = 8
SIDE = 18
EVIDENCE = SIDE * SIDE
# Recent increments are used to align delayed exposures. Never read the
# simulator's sampled latency or any ground-truth pose at inference.
LAG = 3
STATE = FRAMES * POINTS * 3 + (LAG - 1) * 3 + EVIDENCE


def advance(points, step):
    """Move heading-frame landmarks by the inverse robot motion."""
    c, s = step[:, 2:3].cos(), step[:, 2:3].sin()
    x = points[..., 0] - step[:, 0:1]
    y = points[..., 1] - step[:, 1:2]
    return torch.stack((c*x + s*y, c*y - s*x, points[..., 2]), -1)


def row_index(x):
    # Twice the resolution of the auxiliary map along both axes.
    return torch.where(x < .4, (x+.56)/.08, 12. + (x-.4)/.15)


def raster(points):
    """Quantize only when reading. Moving points avoids repeated image blur."""
    x, y, score = points.unbind(-1)
    i, j = row_index(x).floor().long(), ((y+.54)/.06).floor().long()
    valid = (i >= 0) & (i < SIDE) & (j >= 0) & (j < SIDE)
    cell = (i*SIDE+j).clamp(0, EVIDENCE-1)
    votes = score.new_zeros((len(points), EVIDENCE))
    votes.scatter_add_(1, cell, score * valid)
    return -torch.expm1(-votes)


class ToyMemory(nn.Module):
    """Per-foot correction driven by depth evidence and proprioceptive FK."""

    def __init__(self, command_dim, memory_dim, mount=None, pitch_deg=None, delayed=True):
        super().__init__()
        self.depth = ToyDepth(mount, pitch_deg)
        self.delayed = delayed

        def constant(name, array):
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float32), persistent=False)

        constant("home", gait.HOME)
        constant("thigh", gait._THIGH)
        constant("shank", gait._SHANK)
        constant("bias", gait._BIAS)
        constant("hip_x", [.1734, .1734, -.1732, -.1732])
        constant("hip_y", [.06, -.06, .057, -.057])
        constant("side", [.10615, -.10615, .03365+.068415-.025, -.03395-.068415+.025])
        constant("leg_id", [[1, 1], [1, -1], [-1, 1], [-1, -1]])
        x, y = torch.meshgrid(torch.arange(-3, 4)*.08, torch.arange(-2, 3)*.06, indexing="ij")
        constant("patch", torch.stack((x, y), -1).reshape(1, 1, -1, 2))
        # Calibrate the geometric prior from local patterns and the TXL readout.
        self.calibrate = nn.Sequential(nn.Conv2d(1, 12, 4, 2, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))
        self.context = nn.Linear(memory_dim, 81)
        # A shared policy for each leg, conditioned on local evidence, occupancy,
        # front/rear, left/right, clock, proprioception and original command.
        self.correct = nn.Sequential(nn.Linear(2*35 + 2 + 44 + command_dim, 96), nn.ELU(),
                                     nn.Linear(96, 64), nn.ELU(), nn.Linear(64, 3))
        for layer in (self.context, self.calibrate[-1], self.correct[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @torch.no_grad()
    def observe(self, state, step, image, ids, *, full=False):
        """Advance all worlds, prepend measurements only for genuine arrivals."""
        old, lag, _ = state.split((FRAMES*POINTS*3, (LAG-1)*3, EVIDENCE), -1)
        cloud = advance(old.view(len(step), -1, 3), step)
        # Downweight stale evidence, retaining the outbound leg for reversal.
        cloud[..., 2].mul_(.9995)
        recent = torch.cat((lag, step), -1)
        if image is not None:
            hits = self.depth(image)
            if self.delayed:
                history = recent if full else recent.index_select(0, ids)
                for delta in history.split(3, -1):
                    hits = advance(hits, delta)
            past = cloud if full else cloud.index_select(0, ids)
            shifted = torch.cat((hits, past[:, :-POINTS]), dim=1)
            if full:
                cloud = shifted
            else:
                cloud.index_copy_(0, ids, shifted)
        grid = raster(cloud)
        return torch.cat((cloud.flatten(1), recent[:, 3:], grid), -1), grid

    def feet(self, p):
        """Project four sole centres into the gravity-level body heading frame."""
        roll, pitch, knee = (p[:, 6:18]+self.home).reshape(-1, 4, 3).unbind(-1)
        angle = pitch + knee + self.bias
        x = self.hip_x - self.thigh*pitch.sin() - self.shank*angle.sin()
        down = self.thigh*pitch.cos() + self.shank*angle.cos()
        y = self.hip_y + self.side*roll.cos() + down*roll.sin()
        z = self.side*roll.sin() - down*roll.cos()
        up = F.normalize(-p[:, 3:6], dim=-1)
        nx, ny, nz = up.unbind(-1)
        left = F.normalize(torch.stack((torch.zeros_like(nx), nz, -ny), -1), dim=-1)
        heading = torch.linalg.cross(left, up)
        basis = torch.stack((heading, left), -1)
        return torch.stack((x, y, z), -1) @ basis

    def forward(self, evidence, readout, proprio, command):
        shape = evidence.shape[:-1]
        grid = evidence.reshape(-1, 1, SIDE, SIDE)
        prior = 7.*F.max_pool2d(grid, 2) - 3.5
        logits = (prior + self.calibrate(grid)).flatten(1) + self.context(readout.reshape(len(grid), -1))
        p = proprio.reshape(-1, 44)
        xy = self.feet(p)[:, :, None] + self.patch
        # grid_sample uses horizontal (body Y), vertical (body X) coordinates.
        coords = torch.stack((xy[..., 1]/.54, row_index(xy[..., 0])/9.-1.), -1)
        patch = F.grid_sample(grid, coords, align_corners=False).squeeze(1)
        occ = F.grid_sample(logits.sigmoid().view(-1, 1, 9, 9), coords, align_corners=False).squeeze(1)
        shared = torch.cat((p, command.reshape(len(grid), -1)), -1)
        features = torch.cat((patch, occ, self.leg_id.expand(len(grid), -1, -1),
                              shared[:, None].expand(-1, 4, -1)), -1)
        # No evidence near this leg -> exactly its original policy output.
        # Bound each correction in normalized residual-action units.
        gate = (2.*patch.amax(-1, keepdim=True)).clamp_max(1.)
        delta = .45*gate*self.correct(features).tanh()
        return delta.reshape(*shape, 12), logits.reshape(*shape, 81)
