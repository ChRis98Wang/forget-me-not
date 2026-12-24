"""Training-only comparison of measured and nominal rear wheel tracks."""
import torch

from .gait import DT
from .precision_walk import clearance


SWEEP_TICKS = round(.20 / DT)


def reset(s, ids):
    """Allocate once and invalidate only the physical reset lanes."""
    if "wheel_gaps" not in s:
        goal = s["goal"]
        s["wheel_path"] = goal.new_zeros(len(goal), 4, 2)
        s["wheel_extents"] = goal.new_zeros(len(goal), 2, 2)
        s["wheel_gaps"] = goal.new_zeros(len(goal), SWEEP_TICKS, 2, 2)
    s["wheel_gaps"][ids] = 0.
    s["wheel_path"][ids] = 0.
    s["wheel_extents"][ids] = 0.


def wheel_bonus(s, xy, reference, rx, ry, stance, contacts, collision, novel):
    """Credit a safer, supported sweep only while earning new progress.

    Each entry compares two physical wheels and two IK references at the
    same base poses. Cover the segment between sampled centres with a box
    enlarged by the larger of the endpoint extents. This is a conservative
    planar proxy between control ticks. Substep contact still vetoes credit.
    """
    current = torch.cat((xy[:, 2:], reference[:, 2:]), 1)
    previous = s["wheel_path"]
    extents = torch.stack((rx[:, 2:], ry[:, 2:]), -1)
    radius = torch.maximum(s["wheel_extents"], extents).repeat(1, 2, 1)
    sweep = radius + .5*(current - previous).abs()
    gap = clearance(.5*(current + previous), s["layout"], sweep[..., 0], sweep[..., 1])
    actual, nominal = gap.chunk(2, dim=1)
    # An airborne nominal wheel need not avoid a low toy at ground level.
    # Exclude these samples from the comparison, retaining actual clearance.
    nominal = nominal.masked_fill(~(stance[:, 2:] & contacts[:, 2:]), .06)
    pair = torch.stack((actual, nominal), 1)
    pair = pair.masked_fill((collision | (s["steps"] == 0))[:, None, None], 0.)
    history = torch.cat((s["wheel_gaps"][:, 1:], pair[:, None]), 1)
    s.update(wheel_path=current, wheel_extents=extents, wheel_gaps=history)
    swept, baseline = history.amin(1).unbind(1)
    safe = contacts[:, 2:] & (swept >= .01)
    avoided = ((.01 - baseline) / .03).clamp(0., 1.)
    return .12 * novel * (safe * avoided).sum(-1)
