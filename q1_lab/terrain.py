"""Generate a bank of lanes per world once, then gather lane data on device."""
from dataclasses import dataclass
import math
import zlib

import numpy as np
import torch

from q1_core.course import Terrain
from q1_core.scenes import sample_scene


@dataclass
class Lane:
    level: int
    offset: float
    floor: float
    spawn: float
    end: float
    route: np.ndarray
    # xmin xmax ymin ymax z_at_center dz/dx dz/dy
    tiles: list
    gates: list


def layout(spec, level, rng):
    t = Terrain.sample(rng, level) if spec.classic else sample_scene(spec.scene, rng, level)
    route = t.goal[None] if spec.classic else t.waypoints
    if spec.mode == "traverse":
        route = np.vstack((route, t.exit_goal))
    if spec.mode == "start_stop":
        route = np.vstack((t.goal * .45, t.goal))
    field = getattr(t, "_heightfield", None)
    boxes = t.boxes[:-1] if field is not None else t.boxes
    tiles = [(*row, 0., 0.) for row in boxes]
    gates = []
    if spec.scene in ("threshold", "hurdles", "low_steps", "stairs_up", "stairs_down", "mixed"):
        for a, b, c, d, _ in boxes[:1 if spec.scene == "mixed" else None]:
            if .1 < (a + b) / 2 < route[-1, 0] - .2:
                gates.append(((a + b) / 2, c + .08, d - .08))
    if spec.scene == "corridor":
        a, b, c = boxes[0, :3]
        gates.extend((x, boxes[1, 3], c) for x in np.linspace(a + .08, b - .08, 3))
    if spec.scene == "rubble":
        gates.extend((x, -.53, .53) for x in (.82, 1.88, 2.97))
    if field is not None:
        a, b, c, d = field.bounds
        gates.extend((x, c + .07, d - .07) for x in np.linspace(a + .23, b - .23, 3))
        # Newton convex collision tiles: exact longitudinal slope, piecewise
        # planar strips for changing bank angles or irregular surfaces.
        rows, cols = field.heights.shape
        xs = np.linspace(a, b, cols)
        ys = np.linspace(c, d, 9 if spec.scene == "cross_slope" else rows)
        for x0, x1 in zip(xs, xs[1:]):
            for y0, y1 in zip(ys, ys[1:]):
                mid = (y0 + y1) * .5
                if spec.scene == "cross_slope" and x0 == xs[1]:
                    lo, hi = t.height((x0 + x1) * .5, np.array([y0, y1]))
                    tiles.append((x0, x1, y0, y1, (lo + hi) / 2, 0., (hi - lo) / (y1 - y0)))
                else:
                    lo, hi = t.height(np.array([x0, x1]), mid)
                    if max(lo, hi) > 1.e-5:
                        tiles.append((x0, x1, y0, y1, (lo + hi) / 2, (hi - lo) / (x1 - x0), 0.))
    return Lane(level, 0., t.floor, float(t.height(0., 0.)), float(t.height(*route[-1])),
                np.asarray(route), tiles, sorted(gates))


def lanes(spec, seed, level, variants, split):
    result = []
    for lev in (spec.levels if level < 0 else (level,)):
        for index in range(variants):
            key = (zlib.crc32(spec.id.encode()), int(split), lev, index)
            lane = layout(spec, lev, np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key)))
            lane.offset = 10. * len(result)
            result.append(lane)
    return result


def solids(lane):
    """Return collision boxes with a tilted top surface and XYZW orientations."""
    yield (2., lane.offset, lane.floor - .08), (14., 9.95, .16), (0., 0., 0., 1.)
    for a, b, c, d, z, sx, sy in lane.tiles:
        # Rigid tile with its upper face over the requested XY footprint.
        ax, ay = math.atan(sy), -math.atan(sx)
        h = .035 if sx or sy else (z - lane.floor) / 2
        if h < 1.e-6:
            continue
        pos = ((a + b) / 2 - math.sin(ay) * h, lane.offset + (c + d) / 2 + math.sin(ax) * h,
             z - math.cos(ax + ay) * h)
        yield pos, ((b - a) / math.cos(ay), (d - c) / math.cos(ax), 2 * h), (
            math.sin(ax / 2), math.sin(ay / 2), 0., math.cos((ax + ay) / 2))


class Bank:
    def __init__(self, courses, device):
        def tensor(value):
            return torch.tensor(np.asarray(value), device=device, dtype=torch.float32)
        def pad(key, width, empty):
            rows = [getattr(t, key) for t in courses]
            out = np.full((len(rows), max(1, max(map(len, rows))), width), empty, dtype=float)
            for i, items in enumerate(rows):
                if len(items):
                    out[i, :len(items)] = items
            return tensor(out)
        self.tiles = pad("tiles", 7, 0.)
        self.gates = pad("gates", 3, 1.e5)
        self.route = pad("route", 2, 0.)
        self.last = tensor([len(t.route) - 1 for t in courses]).long()
        self.count = tensor([len(t.gates) for t in courses]).long()
        for key in ("offset", "floor", "spawn", "end"):
            setattr(self, key, tensor([getattr(t, key) for t in courses]))

    def height(self, lanes, xy):
        # Chunk geometry (not worlds) to bound workspace on the training device.
        shape = xy.shape[:-1]
        x, y = xy.reshape(len(lanes), -1, 2).unbind(-1)
        x, y = x[..., None], y[..., None]
        h = self.floor[lanes, None]
        for tiles in self.tiles[lanes].split(8, dim=1):
            a, b, c, d, z, k, l = tiles[:, None].unbind(-1)
            inside = (b > a) & (x >= a) & (x <= b) & (y >= c) & (y <= d)
            height = z + (x - (a + b) * .5) * k + (y - (c + d) * .5) * l
            h = torch.maximum(h, height.masked_fill(~inside, -torch.inf).amax(-1))
        return h.reshape(shape)
