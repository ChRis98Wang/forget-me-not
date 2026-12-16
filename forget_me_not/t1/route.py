"""Route feedback shared by NumPy and JAX. Requires an external pose estimate on hardware."""
import math

import numpy as np


def spawn(rng):
    return rng.uniform(-.05, .05), rng.uniform(-math.radians(5), math.radians(5))


def command(xp, vx, y, yaw):
    # Keep the same world heading when reversing. Keep nominal vx for
    # gait timing and project the lateral correction into the heading frame.
    c, s = xp.cos(yaw), xp.sin(yaw)
    vy = xp.clip(-1.2*y, -.14, .14)
    return xp.stack((vx, vy*c - vx*s, xp.clip(-2*yaw, -.6, .6)), axis=-1)


def shaping(xp, vx, y, heading_cos, world_v):
    # Signed world progress saturates at command speed. No credit during dwell.
    ratio = xp.sign(vx)*world_v[..., 0]/xp.maximum(xp.abs(vx), .05)
    lateral = world_v[..., 1] - xp.clip(-1.2*y, -.14, .14)
    return (.45*xp.clip(ratio, -1., 1.) - 6.*y**2 - 1.8*(1.-heading_cos)
            - .35*(1.-xp.exp(-(lateral/.12)**2)))


def exits(xp, x, y, heading_cos, turn, stage):
    # Mutually exclusive primary reason, then stage before any transition.
    lat = xp.abs(y) > .42
    lon = ((x < -.4) | (x > turn+.4)) & ~lat
    pad = (stage == 1) & (x < turn-.18) & ~(lat | lon)
    heading = (heading_cos < .5) & ~(lat | lon | pad)
    outside = lat | lon | pad | heading
    return dict(outside=outside, exit_lateral=lat, exit_longitudinal=lon,
                exit_pad=pad, exit_heading=heading, exit_out=outside & (stage == 0),
                exit_wait=outside & (stage == 1), exit_back=outside & (stage == 2),
                exit_lat_back=lat & (stage == 2), abs_y=xp.abs(y))


KEYS = tuple(exits(np, 0., 0., 1., 1., 0))
