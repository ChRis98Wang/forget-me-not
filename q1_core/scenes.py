"""Sample Q1 courses with the same geometry for physics, rays and height queries."""
from dataclasses import dataclass
from operator import index
from xml.etree import ElementTree as ET

import numpy as np

from .course import Terrain


def _xml_vector(values):
    return " ".join(str(float(value)) for value in values)


@dataclass(frozen=True)
class _Block:
    name: str
    bounds: tuple[float, float, float, float]
    top: float

    @property
    def extent(self):
        return (*self.bounds, self.top)

    def add_geom(self, world, floor):
        x0, x1, y0, y1 = self.bounds
        center = ((x0 + x1) / 2, (y0 + y1) / 2, (self.top + floor) / 2)
        size = ((x1 - x0) / 2, (y1 - y0) / 2, (self.top - floor) / 2)
        color = ".56 .40 .29 1" if self.name.startswith("barrier_") else ".47 .52 .55 1"
        ET.SubElement(world, "geom", name=self.name, type="box", priority="1",
                      pos=_xml_vector(center), size=_xml_vector(size), rgba=color)


@dataclass(frozen=True)
class _Heightfield:
    name: str
    bounds: tuple[float, float, float, float]
    heights: np.ndarray     # rows from ymin to ymax, columns from xmin to xmax

    @property
    def extent(self):
        return (*self.bounds, float(self.heights.max()))

    def add_geom(self, world, assets):
        x0, x1, y0, y1 = self.bounds
        rows, cols = self.heights.shape
        low, high = self.heights.min(), self.heights.max()
        # MJCF elevation lists image rows from north to south. MjModel stores them reversed.
        ET.SubElement(assets, "hfield", name=self.name, nrow=str(rows), ncol=str(cols),
                      size=_xml_vector(((x1 - x0) / 2, (y1 - y0) / 2, high - low, .08)),
                      elevation=_xml_vector(((self.heights[::-1] - low) / (high - low)).flat))
        ET.SubElement(world, "geom", name=self.name, type="hfield", priority="1",
                      pos=_xml_vector(((x0 + x1) / 2, (y0 + y1) / 2, low)),
                      hfield=self.name, rgba=".47 .52 .55 1")

    def sample(self, x, y):
        x0, x1, y0, y1 = self.bounds
        rows, cols = self.heights.shape
        dx, dy = (x1 - x0) / (cols - 1), (y1 - y0) / (rows - 1)
        gx = np.clip((x - x0) / dx, 0, cols - 1)
        gy = np.clip((y - y0) / dy, 0, rows - 1)
        i = np.minimum(gx.astype(np.intp), cols - 2)
        j = np.minimum(gy.astype(np.intp), rows - 2)
        u, v = gx - i, gy - j
        z00, z10 = self.heights[j, i], self.heights[j, i + 1]
        z01, z11 = self.heights[j + 1, i], self.heights[j + 1, i + 1]
        # MuJoCo splits each cell along the lower-left to upper-right diagonal.
        sx = np.where(u > v, z10 - z00, z11 - z01)
        sy = np.where(u > v, z11 - z10, z01 - z00)
        inside = (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
        return np.where(inside, z00 + sx * u + sy * v, -np.inf), sx / dx, sy / dy


class SceneTerrain(Terrain):
    """Start-local course. Boxes are XY bounds and max Z for each added geom."""

    def __init__(self, name, level, waypoints, blocks=(), heightfield=None, *, floor=0., exit_goal=None):
        self.name = name
        self.level = level
        self.waypoints = np.asarray(waypoints, dtype=float).reshape(-1, 2)
        self.exit_goal = None if exit_goal is None else np.asarray(exit_goal, dtype=float)
        self._floor = float(floor)
        self._blocks = tuple(blocks)
        self._heightfield = heightfield
        extents = [block.extent for block in self._blocks]
        if heightfield is not None:
            extents.append(heightfield.extent)
        super().__init__(np.asarray(extents, dtype=float).reshape(-1, 5), self.waypoints[-1])
        self.spawn_z = float(self.height(0., 0.))
        self.end_z = float(self.height(*self.goal))

    @property
    def floor(self):
        return self._floor

    def _block_height(self, x, y):
        z = np.full(x.shape, self.floor, dtype=float)
        for block in self._blocks:
            x0, x1, y0, y1 = block.bounds
            inside = (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
            z = np.where(inside, np.maximum(z, block.top), z)
        return z

    def height(self, x, y):
        """Topmost solid surface, with NumPy broadcasting in both coordinates."""
        x, y = np.broadcast_arrays(x, y)
        z = self._block_height(x, y)
        if self._heightfield is not None:
            slope_z, _, _ = self._heightfield.sample(x, y)
            z = np.maximum(z, slope_z)
        return z

    def normal(self, x, y):
        """Unit top-surface normal; returns shape ``broadcast(x, y).shape + (3,)``."""
        x, y = np.broadcast_arrays(x, y)
        normal = np.zeros(x.shape + (3,))
        normal[..., 2] = 1.
        if self._heightfield is not None:
            slope_z, sx, sy = self._heightfield.sample(x, y)
            sloped = slope_z > self._block_height(x, y)
            normal[..., 0] = np.where(sloped, -sx, 0.)
            normal[..., 1] = np.where(sloped, -sy, 0.)
        return normal / np.linalg.norm(normal, axis=-1, keepdims=True)

    def xml(self, source):
        root = ET.fromstring(source)
        world = root.find("worldbody")
        root.find("worldbody/geom[@name='floor']").set("pos", f"0 0 {self.floor}")
        for block in self._blocks:
            block.add_geom(world, self.floor)
        if self._heightfield is not None:
            assets = root.find("asset")
            if assets is None:
                assets = ET.SubElement(root, "asset")
            self._heightfield.add_geom(world, assets)
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        option.set("timestep", ".002")
        option.set("integrator", "implicitfast")
        return ET.tostring(root, encoding="unicode")


def _flat(rng, level):
    return [(rng.uniform(1.4, 2.) + .23 * level, rng.uniform(-.10, .10) * (1 + .2 * level))], ()


def _threshold(rng, level):
    start = rng.uniform(.72, .90)
    end = start + .11 + .012 * level
    height = (.017, .027, .037, .048)[level] + rng.uniform(-.002, .002)
    block = _Block("step_threshold", (start, end, -.66, .66), height)
    return [(end + .82, rng.uniform(-.07, .07))], [block]


def _hurdles(rng, level):
    start = rng.uniform(.66, .82)
    spacing = rng.uniform(.58, .68, 5)
    heights = .03 + .019 * level + rng.uniform(-.006, .006, 5)
    offsets = rng.uniform(-.035, .035, 5)
    blocks = []
    for i in range(2 + level):
        width = .08 + .008 * level
        offset = offsets[i]
        blocks.append(_Block(f"step_hurdle_{i}", (start, start + width, offset - .64, offset + .64), heights[i]))
        start += spacing[i]
    return [(blocks[-1].bounds[1] + .82, 0.)], blocks


def _low_steps(rng, level):
    start = rng.uniform(.61, .73)
    riser = (.020, .030, .041, .051)[level] + rng.uniform(-.002, .002)
    tread = rng.uniform(.34, .39)
    blocks = []
    for i, steps in enumerate((1, 2, 2, 1)):
        x0 = start + i * tread
        blocks.append(_Block(f"step_low_{i}", (x0, start + (i + 1) * tread, -.62, .62), steps * riser))
    return [(blocks[-1].bounds[1] + .82, 0.)], blocks


def _corridor(rng, level):
    start = rng.uniform(.48, .56)
    end = start + rng.uniform(2.20, 2.40) + .16 * level
    y = rng.uniform(-.06, .06)
    half = (.49, .43, .37, .32)[level]
    height = .72 + .06 * level
    walls = [_Block("barrier_wall_left", (start, end, y + half, y + half + .12), height),
             _Block("barrier_wall_right", (start, end, y - half - .12, y - half), height)]
    return [(end + .76, y)], walls


def _furniture_block(name, start, end, side, intrusion, top):
    ymin, ymax = (-intrusion, .82 + intrusion) if side > 0 else (-.82 - intrusion, intrusion)
    return _Block(name, (start, end, ymin, ymax), top)


def _furniture(rng, level):
    start = rng.uniform(.89, .98)
    side = rng.choice((-1, 1))
    widths = rng.uniform(.30, .39, 3) + .025 * level
    turn_space = rng.uniform(.87, .93)
    same_side_space = rng.uniform(.18, .25)
    intrusion = rng.uniform(.02, .035, 3) + .018 * level
    heights = rng.uniform(.37, .48, 3) + .055 * level
    count = (1, 2, 2, 3)[level]
    blocks, route = [], []
    for i in range(count):
        end = start + widths[i]
        pass_y = -side * (.48 + .013 * level)
        blocks.append(_furniture_block(f"barrier_furniture_{i}", start, end, side, intrusion[i], heights[i]))
        if i < 2:
            route.append((start - .32, pass_y))
        if i == 0 or i == count - 1:
            route.append((end + .32, pass_y))
        if i == 0:
            start, side = end + turn_space, -side
        else:
            start = end + same_side_space
    route.append((blocks[-1].bounds[1] + .76, 0.))
    return route, blocks


def _clutter(rng, level):
    side = rng.choice((-1, 1))
    turn_x = (1.18, 2.58, 3.30)
    turn_y = ((.14, -.15, .12), (.14, -.15, .12), (.44, -.15, .12), (.47, -.46, .12))[level]
    blocking_rows = (1, 5)[:max(0, level - 1)]
    blockers = [2 * row + (side * turn_y[j] < 0) for j, row in enumerate(blocking_rows)]
    waypoints = [(0., 0.)]
    for j, (x, y) in enumerate(zip(turn_x, turn_y)):
        # A straight segment passes each blocking box before the next turn.
        if j < len(blockers):
            waypoints.extend(((x - .22, y * side), (x + .22, y * side)))
        else:
            waypoints.append((x, y * side))
    route = np.array([*waypoints, (4.08, 0.)])
    cells = rng.permutation(16)
    jitter = rng.uniform(-.02, .02, 16)
    widths = rng.uniform(.09, .20, 16)
    offset = rng.uniform(0., .12, 16)
    lengths = rng.uniform(.11, .24, 16)
    heights = rng.uniform(.16, .31, 16) + .04 * level
    selected = [*blockers, *(i for i in cells if i not in blockers)][:6 + 3 * level]
    blocks = []
    for i in selected:
        x = .83 + (i // 2) * .35 + jitter[i]
        x0, x1 = x - widths[i] / 2, x + widths[i] / 2
        # Keep the box corners clear when the route approaches on a diagonal.
        padding = .30 if level >= 2 and i not in blockers else 0.
        lo, hi = x0 - padding, x1 + padding
        samples = np.concatenate(([lo, hi], route[(lo < route[:, 0]) & (route[:, 0] < hi), 0]))
        path_y = np.interp(samples, *route.T)
        margin = .34 if i in blockers else .46 - .025 * level + offset[i]
        length = .30 + offset[i] if i in blockers else lengths[i]
        if i % 2:
            y0 = path_y.max() + margin
            y1 = y0 + length
        else:
            y1 = path_y.min() - margin
            y0 = y1 - length
        blocks.append(_Block(f"barrier_clutter_{i}", (x0, x1, y0, y1), heights[i]))
    return route[1:], blocks


def _ramp_field(name, x, width, tread, angle):
    peak = tread * np.tan(np.deg2rad(angle))
    heights = np.tile([0., peak, peak, 0.], (2, 1))
    return _Heightfield(name, (x, x + 3 * tread, -width / 2, width / 2), heights)


def _ramp(rng, level):
    start = rng.uniform(.60, .72)
    tread = rng.uniform(.77, .91)
    angle = 6. + 3.6 * level + rng.uniform(-.5, .5)
    field = _ramp_field("step_ramp", start, 1.22, tread, angle)
    return [(field.bounds[1] + .78, 0.)], field


def _cross_slope(rng, level):
    start = rng.uniform(.61, .73)
    tread = rng.uniform(.74, .82)
    width = 1.24
    angle = 5. + 3.15 * level + rng.uniform(-.5, .5)
    peak = width * np.tan(np.deg2rad(angle))
    heights = np.array([[0., 0., 0., 0.], [0., peak, peak, 0.]])
    if rng.random() < .5:
        heights = heights[::-1, :]
    field = _Heightfield("step_cross_slope", (start, start + 3 * tread, -width / 2, width / 2), heights)
    return [(field.bounds[1] + .78, 0.)], field


def _rough(rng, level):
    start = rng.uniform(.56, .67)
    end = start + rng.uniform(2.33, 2.53)
    heights = np.zeros((7, 10))
    heights[1:-1, 1:-1] = rng.uniform(.08, 1., (5, 8)) * (.023, .039, .058, .079)[level]
    field = _Heightfield("step_rough", (start, end, -.66, .66), heights)
    return [(end + .81, 0.)], field


def _rubble(rng, level):
    cells = rng.permutation(40)
    x_jitter = rng.uniform(-.05, .05, 40)
    y_jitter = rng.uniform(-.015, .015, 40)
    half_x = rng.uniform(.043, .108, 40)
    half_y = rng.uniform(.028, .074, 40)
    heights = rng.uniform(.28, 1., 40) * (.020, .033, .048, .065)[level]
    blocks = []
    for i in cells[:12 + 7 * level]:
        row, col = divmod(i, 5)
        x, y = .73 + row * .33 + x_jitter[i], -.48 + col * .24 + y_jitter[i]
        bounds = (x - half_x[i], x + half_x[i], y - half_y[i], y + half_y[i])
        blocks.append(_Block(f"step_rubble_{i}", bounds, heights[i]))
    return [(3.94, 0.)], blocks


def _stairs(rng, level, *, up):
    start = rng.uniform(.65, .75)
    tread = rng.uniform(.335, .37) - .008 * level
    riser = (.031, .041, .051, .063)[level] + rng.uniform(-.002, .002)
    count = 3 + level
    # The final raised tread is extended for stairs_up. For stairs_down the first
    # raised tread extends behind the start, allowing both soles to spawn on it.
    steps = range(1, count + 1) if up else range(count, 0, -1)
    blocks = []
    for i, steps_high in enumerate(steps):
        x0 = start + i * tread if up else start + (i - 1) * tread
        if not up and i == 0:
            x0 = -.74
        x1 = start + (i + 1) * tread if up else start + i * tread
        if up and i == count - 1:
            x1 = x0 + 1.16
        blocks.append(_Block(f"step_stairs_{i}", (x0, x1, -.65, .65), steps_high * riser))
    end = blocks[-1].bounds[1]
    return [(end - .54 if up else end + .76, rng.uniform(-.05, .05))], blocks


def _stones(rng, level):
    x = .65
    blocks = [_Block("step_start", (-.74, x, -.56, .56), 0.)]
    center = rng.uniform(-1., 1., 8) * (.045 + .02 * level)
    gaps = rng.uniform(.027, .044, 9) + .018 * level
    lengths = rng.uniform(.34, .37, 8) - .023 * level
    half = rng.uniform(.40, .45, 8) - .049 * level
    heights = rng.uniform(-1., 1., 8) * (.006 + .008 * level)
    for i in range((6, 7, 7, 8)[level]):
        x0, x1 = x + gaps[i], x + gaps[i] + lengths[i]
        bounds = (x0, x1, center[i] - half[i], center[i] + half[i])
        blocks.append(_Block(f"step_stone_{i}", bounds, heights[i]))
        x = x1
    x += gaps[-1]
    y = rng.uniform(-.06, .06)
    blocks.append(_Block("step_landing", (x, x + 1.12, y - .56, y + .56), 0.))
    return [(x + .57, y)], blocks


def _gaps(rng, level):
    x = rng.uniform(.65, .75)
    blocks = [_Block("step_start", (-.74, x, -.62, .62), 0.)]
    widths = rng.uniform(.037, .050, 5) + .028 * level
    spacing = rng.uniform(.57, .66, 5)
    for i in range(2 + level):
        x0, x1 = x + widths[i], x + widths[i] + spacing[i]
        if i == level + 1:
            x1 = x0 + 1.16
        blocks.append(_Block(f"step_gap_landing_{i}", (x0, x1, -.62, .62), 0.))
        x = x1
    return [(x - .56, rng.uniform(-.065, .065))], blocks


def _mixed(rng, level):
    sill = rng.uniform(.65, .73)
    blocks = [_Block("step_threshold", (sill, sill + .12, -.66, .66), .022 + .008 * level)]
    start = rng.uniform(1.60, 1.71)
    end = start + .31 + .028 * level
    side = rng.choice((-1, 1))
    blocks.append(_furniture_block("barrier_furniture", start, end, side, .028 + .017 * level, .38 + .045 * level))
    pass_y = -side * (.46 + .015 * level)
    field = _ramp_field("step_ramp", end + .57, 1.32, .57, 5. + 2.6 * level)
    route = [(start - .33, pass_y), (end + .33, pass_y), (field.bounds[1] + .74, 0.)]
    return route, blocks, field


def _platform(rng, level):
    start = rng.uniform(.80, .90)
    end = start + 1.10
    y = rng.uniform(-.035, .035)
    top = (.10, .20, .30, .40, .50)[level]
    blocks = [_Block("platform", (start, end, y - .55, y + .55), top)]
    return [((start + end) / 2, y)], blocks, (end + .70, y)


_SAMPLERS = {
    "flat": _flat,
    "threshold": _threshold,
    "hurdles": _hurdles,
    "low_steps": _low_steps,
    "corridor": _corridor,
    "furniture": _furniture,
    "clutter": _clutter,
    "ramp": _ramp,
    "cross_slope": _cross_slope,
    "rough": _rough,
    "rubble": _rubble,
    "stairs_up": lambda rng, level: _stairs(rng, level, up=True),
    "stairs_down": lambda rng, level: _stairs(rng, level, up=False),
    "stones": _stones,
    "gaps": _gaps,
    "mixed": _mixed,
    "platform": _platform,
}
SCENE_NAMES = tuple(_SAMPLERS)


def sample_scene(name, rng, level):
    """Return a paired, start-local Q1 course for a NumPy random generator."""
    if name not in _SAMPLERS:
        raise ValueError(f"unknown Q1 scene {name!r}. Expected one of {SCENE_NAMES}")
    level = index(level)
    max_level = 4 if name == "platform" else 3
    if not 0 <= level <= max_level:
        raise ValueError(f"{name} level must be between 0 and {max_level}")

    sampler = _SAMPLERS[name]
    if name == "platform":
        route, blocks, exit_goal = sampler(rng, level)
        return SceneTerrain(name, level, route, blocks, exit_goal=exit_goal)
    if name == "mixed":
        route, blocks, field = sampler(rng, level)
        return SceneTerrain(name, level, route, blocks, field)
    if name in ("ramp", "cross_slope", "rough"):
        route, field = sampler(rng, level)
        return SceneTerrain(name, level, route, heightfield=field)
    route, blocks = sampler(rng, level)
    floor = -.45 if name in ("stones", "gaps") else 0.
    return SceneTerrain(name, level, route, blocks, floor=floor)
