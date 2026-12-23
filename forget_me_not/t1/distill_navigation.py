"""Student-side waypoint estimation error for simulated traversals only."""
import math

import torch

from .waypoint import MAX_DISTANCE


POSITION_M = .02
HEADING_DEG = 2.


def describe():
    return dict(position_per_axis_m=POSITION_M, heading_deg=HEADING_DEG,
                distribution="uniform symmetric per episode, scaled by physical intensity",
                frame="heading", calibration="simulation prior", source="student command only")


class NavigationBias:
    """A constant heading-frame offset and heading error, independent per lane."""

    def __init__(self, seed, intensity):
        self.rng = torch.Generator(device=intensity.device).manual_seed(int(seed) + 0x4E4156)
        self.limits = intensity.new_tensor([POSITION_M, POSITION_M, math.radians(HEADING_DEG)])
        self.error = self._draw(intensity)

    def _draw(self, intensity):
        x = torch.rand(len(intensity), 3, device=intensity.device, generator=self.rng)
        return (2 * x - 1.) * self.limits * intensity[:, None]

    def reset(self, mask, intensity):
        self.error = torch.where(mask[:, None], self._draw(intensity), self.error)

    def __call__(self, command):
        x, y, sine, cosine, remaining = command.unbind(-1)
        dx, dy, heading = self.error.unbind(-1)
        c, s = heading.cos(), heading.sin()
        x, y = x - dx, y - dy
        gain = (MAX_DISTANCE / (x.square() + y.square() + 1.e-8).sqrt()).clamp_max(1.)
        return torch.stack(((x*c + y*s)*gain, (y*c - x*s)*gain, sine*c - cosine*s,
                            cosine*c + sine*s, remaining), -1)
