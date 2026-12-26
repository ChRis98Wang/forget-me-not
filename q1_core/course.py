"""One source of geometry for simulation, optical depth and privileged labels."""
from dataclasses import dataclass
from functools import lru_cache
from xml.etree import ElementTree as ET

import numpy as np

from .contract import SOLE_CENTER, SOLE_POINTS


@dataclass
class Terrain:
    boxes: np.ndarray  # xmin, xmax, ymin, ymax, z_top
    goal: np.ndarray   # start-local, known to the navigator before moving

    @classmethod
    def sample(cls, rng, level):
        if level not in (0, 1, 2, 3):
            raise ValueError("level must be 0 (flat), 1/2 (stones) or 3 (stairs)")
        y = rng.uniform(-.10, .10)
        if level == 0:
            return cls(np.empty((0, 5)), np.array([rng.uniform(1.4, 2.2), y]))
        boxes = [[-.46, .35, -.38, .38, 0.]]
        edge, top = .35, 0.
        for i in range(7):
            if level < 3:
                pad = .34 if level == 1 else .245
                gap = rng.uniform(.025, .045) if level == 1 else rng.uniform(.045, .075)
                width = rng.uniform(.27, .32) if level == 1 else rng.uniform(.21, .26)
                center = y * (i + 1) / 8. + rng.uniform(-.045, .045) * level
                top = rng.uniform(-.009, .009) * level
            else:
                gap, width, pad = 0., .285, .38
                center = y * (i + 1) / 8.
                top = .035 * min(i + 1, 7 - i)
            x = edge + gap
            edge = x + width
            boxes.append([x, edge, center - pad, center + pad, top])
        boxes.append([edge, edge + .72, y - .39, y + .39, 0.])
        return cls(np.asarray(boxes), np.array([edge + .35, y]))

    @property
    def floor(self):
        return -.45 if len(self.boxes) else 0.

    def height(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        z = np.full_like(x, self.floor, dtype=float)
        for a, b, c, d, h in self.boxes:
            hit = (a <= x) & (x <= b) & (c <= y) & (y <= d)
            z = np.where(hit, np.maximum(z, h), z)
        return z

    def xml(self, source):
        root = ET.fromstring(source)
        floor = root.find(".//geom[@name='floor']")
        floor.set("pos", f"0 0 {self.floor}")
        world = root.find("worldbody")
        for i, (a, b, c, d, top) in enumerate(self.boxes):
            center = [(a + b) / 2, (c + d) / 2, (top + self.floor) / 2]
            half = [(b - a) / 2, (d - c) / 2, (top - self.floor) / 2]
            ET.SubElement(world, "geom", name=f"step_{i}", type="box", priority="1",
                          pos=" ".join(map(str, center)), size=" ".join(map(str, half)))
        # No actuator in the source. Integrate torque-limited position servos at 500 Hz.
        ET.SubElement(root, "option", timestep=".002", integrator="implicitfast")
        return ET.tostring(root, encoding="unicode")


def shoelace(xy):
    following = np.roll(xy, -1, axis=0)
    cross = xy[:, 0] * following[:, 1] - xy[:, 1] * following[:, 0]
    return abs(float(cross.sum())) / 2


def clip_rectangle(vertices, rectangle):
    """Clip a convex polygon to axis-aligned bounds using half-plane intersections."""
    result = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    x0, x1, y0, y1 = rectangle
    for axis, edge, sign in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
        if len(result) == 0:
            break
        clipped = []
        previous = result[-1]
        previous_offset = sign * (previous[axis] - edge)
        for current in result:
            offset = sign * (current[axis] - edge)
            if (offset >= 0) != (previous_offset >= 0):
                fraction = previous_offset / (previous_offset - offset)
                clipped.append(previous + fraction * (current - previous))
            if offset >= 0:
                clipped.append(current)
            previous, previous_offset = current, offset
        result = np.asarray(clipped, dtype=np.float64).reshape(-1, 2)
    return result


def support_fraction(terrain, footprint, support_height, *, tol=.008):
    """Integrate area over the exact terrain rectangle boundaries under a convex shoe."""
    total = shoelace(footprint)
    if total <= 1e-9:
        return 0.
    lower, upper = footprint.min(0), footprint.max(0)
    boxes = np.asarray(terrain.boxes).reshape(-1, 5)
    near = boxes[(boxes[:, 0] < upper[0]) & (boxes[:, 1] > lower[0])
                 & (boxes[:, 2] < upper[1]) & (boxes[:, 3] > lower[1])]
    edges = ((lower[0], upper[0], near[:, :2]), (lower[1], upper[1], near[:, 2:4]))
    bounds = [np.unique(np.concatenate(([lo, hi], np.clip(box.ravel(), lo, hi)))) for lo, hi, box in edges]
    xs, ys = bounds
    boxes_x, boxes_y = np.meshgrid((xs[1:] + xs[:-1]) * .5, (ys[1:] + ys[:-1]) * .5, indexing="ij")
    heights = terrain.height(boxes_x, boxes_y)
    occupied = (heights > -.30) & (np.abs(heights - support_height) <= tol)
    contact_area = 0.
    for ix, iy in np.argwhere(occupied):
        clipped = clip_rectangle(footprint, (xs[ix], xs[ix + 1], ys[iy], ys[iy + 1]))
        contact_area += shoelace(clipped)
    return float(np.clip(contact_area / total, 0., 1.))


def polygon_center(xy):
    following = np.roll(xy, -1, axis=0)
    cross = xy[:, 0] * following[:, 1] - xy[:, 1] * following[:, 0]
    return ((xy + following) * cross[:, None]).sum(0) / (3 * cross.sum())


def sole_quadrature(vertices, resolution=0.014):
    """Area of each clipped square and its centroid over the actual sole polygon."""
    xy = np.asarray(vertices, dtype=np.float64)[:, :2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    xs = np.linspace(low[0], high[0], int(np.ceil((high[0] - low[0]) / resolution)) + 1)
    ys = np.linspace(low[1], high[1], int(np.ceil((high[1] - low[1]) / resolution)) + 1)
    centers, weights = [], []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            clipped = clip_rectangle(xy, (x0, x1, y0, y1))
            area = shoelace(clipped)
            if area > 1e-12:
                centers.append(polygon_center(clipped))
                weights.append(area)
    return np.asarray(centers, np.float32), np.asarray(weights, np.float32)


@lru_cache(maxsize=1)
def _weighted_sole():
    xy, weights = sole_quadrature(SOLE_POINTS)
    points = np.column_stack((xy, np.full(len(xy), SOLE_CENTER[2])))
    return points - SOLE_CENTER, weights.astype(float)


def landing_fraction(terrain, info, side, tol=.008):
    """Diagnostic only. Estimate contact area at the actual first loaded substep."""
    center = info["landing_world"][side]
    rotation = info["landing_rotation"][side]
    if getattr(terrain, "_heightfield", None) is None:
        polygon = center + (SOLE_POINTS - SOLE_CENTER) @ rotation.T
        return support_fraction(terrain, polygon[:, :2], info["landing_surface"][side], tol=tol)
    # A pitched shoe can be flush with a ramp whose two ends differ in height.
    offsets, weights = _weighted_sole()
    samples = center + offsets @ rotation.T
    z = terrain.height(samples[:, 0], samples[:, 1])
    supported = (z > -.30) & (np.abs(z - samples[:, 2]) <= tol)
    return float(np.average(supported, weights=weights))
