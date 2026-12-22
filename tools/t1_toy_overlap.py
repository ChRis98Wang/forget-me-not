"""Paired footprint geometry on the nominal waypoint route, without a policy.

Each foot retains its home offset while the base follows five straight segments
with the prescribed heading. No swing height, corner interpolation, tracking error
or contact dynamics. The return retraces the same XY area. This measures geometric
overlap, not a predicted impact or failure rate.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forget_me_not.t1 import challenges, waypoint  # noqa: E402
from forget_me_not.t1.env import T1Env  # noqa: E402


def swept_overlap(path, toys, feet):
    """Separating axis test of each swept sole rectangle vs each toy."""
    d = np.diff(path, axis=1)
    length = np.linalg.norm(d, axis=-1)[:, :, None, None]
    c, s = (d[..., i, None, None] / length for i in (0, 1))
    center = (path[:, 1:] + path[:, :-1]) * .5
    fx, fy = feet.T[:, :, None]
    x = center[..., 0, None, None] + c*fx - s*fy
    y = center[..., 1, None, None] + s*fx + c*fy
    dx = toys[:, None, None, :, 0] - x
    dy = toys[:, None, None, :, 1] - y
    hx, hy = (toys[:, None, None, :, i] for i in (2, 3))
    # Same nominal front and rear half-sizes as challenges.toy_cost.
    rx = length/2 + np.array([.022, .022, .070, .070])[:, None]
    ry = np.array([.022, .022, .015, .015])[:, None]
    a, b = np.abs(c), np.abs(s)
    overlap = ((np.abs(dx) <= hx+a*rx+b*ry) & (np.abs(dy) <= hy+b*rx+a*ry)
               & (np.abs(c*dx+s*dy) <= rx+a*hx+b*hy) & (np.abs(c*dy-s*dx) <= ry+b*hx+a*hy))
    return overlap.any(axis=1)


def audit(seed=42, samples=10000):
    env = T1Env(terrain="toys", difficulty=.4, approach_m=.5, camera="tof_v25", command_mode="waypoint")
    env.reset()
    rotation = env.data.body("BASELINK").xmat.reshape(3, 3)
    feet = ((env.data.site_xpos[env._sites] - env.data.qpos[:3]) @ rotation)[:, :2]
    batches = []
    for first in range(seed, seed+samples, 250):
        seeds = range(first, min(first+250, seed+samples))
        boxes = np.stack([challenges.layout("toys", np.random.default_rng(i), .4, .5)[:16] for i in seeds])
        paths = np.array([waypoint.make_path("toys", env.turn, b, waypoint.generator(i))
                          for i, b in zip(seeds, boxes)], float)
        batches.append(swept_overlap(paths, boxes, feet))
    overlaps = np.concatenate(batches)
    for count in (1, 2, 3, 4, 6, 8, 12, 16):
        seen = overlaps[:, :, :count]
        print(f"{count:2d} toys  XY overlap {seen.any((1, 2)).sum()}/{samples}  "
              f"front {seen[:, :2].any((1, 2)).sum()}  rear {seen[:, 2:].any((1, 2)).sum()}  "
              f"mean toys intersected {seen.any(1).sum(-1).mean():.4f}")


if __name__ == "__main__":
    audit()
