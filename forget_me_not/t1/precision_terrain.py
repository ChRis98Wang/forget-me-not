"""Periodic 2-D toy field. Every sensor and physical proxy uses the same boxes."""
import numpy as np
import torch

PERIOD = 7.8
CELLS = 12
CELL = PERIOD / CELLS
PARTS = 20
SLOTS = 9 * PARTS
# Density is specified as the equivalent number in the old 2.6 x 1.1 m patch.
LEVELS = {4: (16, .35), 5: (16, .50), 6: (24, .60), 7: (32, .75),
          8: (48, .85), 9: (64, 1.)}
LEGACY_OBJECTIVE = "omni_footprint_v1"
OBJECTIVE = "omni_footprint_v2"
V3_OBJECTIVE = "omni_footprint_v3"
V4_OBJECTIVE = "omni_footprint_v4"
V7_OBJECTIVE = "omni_footprint_v7"
# V3 uses the original L4-L9 fields unmodified. Keep LEVELS as the legacy
# contract so existing runs cannot silently enter the new preparation stages.
V3_LEVELS = {0: (2, .20), 1: (4, .22), 2: (8, .25), 3: (12, .30), **LEVELS}
# Minimum distance, maximum distance (m), maximum unsigned target bearing (deg).
PREPARATION = {0: (.8, 1.2, 0), 1: (1., 1.5, 30), 2: (1., 2., 60), 3: (1., 2.5, 90)}

# Non-overlapping prisms, each (left, right, bottom, top, relative height).
# Compound shapes share an owner id for contact accounting, including at seams.
SHAPES = {
    "bar": [(0, 1, .19, .81, 1)],
    "block": [(0, 1, 0, 1, 1)],
    "elbow": [(0, .39, 0, 1, 1), (.39, 1, 0, .37, .8)],
    "tee": [(0, 1, .64, 1, .85), (.32, .68, 0, .64, 1)],
    "step": [(0, .55, 0, 1, .55), (.55, 1, 0, 1, 1)],
    "zigzag": [(0, .68, 0, .5, 1), (.32, 1, .5, 1, .8)],
    "cross": [(.32, .68, 0, 1, 1), (0, .32, .31, .69, .8), (.68, 1, .31, .69, .8)],
    "fork": [(0, 1, 0, .29, .8), (0, .27, .29, 1, 1), (.73, 1, .29, 1, 1)],
    "car": [(0, .24, .10, .90, .55), (.24, .73, 0, 1, 1), (.73, 1, .10, .90, .6)],
    "pyramid": [(0, .28, 0, 1, .5), (.28, .7, 0, 1, 1), (.7, 1, 0, 1, .5)],
}


def sample_scene(rng, level):
    """One randomized periodic map. Limit every cell to 10 toys / 20 parts."""
    density, _ = V3_LEVELS[level]
    n = CELLS**2
    count = round(density * PERIOD**2 / (2.6 * 1.1))
    counts = np.full(n, count // n)
    counts[rng.permutation(n)[:count % n]] += 1
    cells, obj = np.nonzero(np.arange(10) < counts[:, None])
    # Pair 3-piece shapes with single solids. Odd leftover objects have two parts.
    kind = rng.integers(2, 6, len(obj))
    triples = np.flatnonzero((obj % 2 == 0) & (obj+1 < counts[cells]) & (rng.random(len(obj)) < .55))
    kind[triples] = rng.integers(6, len(SHAPES), len(triples))
    kind[triples+1] = rng.integers(0, 2, len(triples))
    parts = np.array(list(map(len, SHAPES.values())))[kind]
    ids = np.repeat(np.arange(len(obj)), parts)
    k = np.arange(len(ids)) - np.repeat(np.cumsum(parts)-parts, parts)
    template = np.zeros((len(SHAPES), 3, 5))
    for i, shape in enumerate(SHAPES.values()):
        template[i, :len(shape)] = shape
    left, right, lo, hi, rel = template[kind[ids], k].T
    # One silhouette per jittered site. Reflect and swap axes for all parts together.
    sites = rng.random((n, 16)).argsort(axis=1)[cells, obj]
    lattice = np.column_stack((cells // CELLS, cells % CELLS))
    grid = np.column_stack((sites // 4, sites % 4))
    span = rng.uniform(.057, .096, (len(obj), 2))
    centre = lattice*CELL + (grid+.5)*(CELL/4)
    centre += rng.uniform(-1., 1., span.shape) * (CELL/8 - span*.5 - .003)
    top = rng.uniform(.029, .075, len(obj))
    mirror = rng.choice([-1, 1], span.shape)
    swap = rng.integers(2, size=len(obj))[ids, None].astype(bool)
    delta = .5*np.column_stack((left+right-1, lo+hi-1))
    size = .5*np.column_stack((right-left, hi-lo))
    xy = centre[ids] + np.where(swap, delta[:, ::-1], delta)*span[ids]*mirror[ids]
    half = np.where(swap, size[:, ::-1], size)*span[ids]
    # Clear entire objects at the initial stance, not isolated pieces.
    live = (np.minimum(centre, PERIOD-centre) - .5*span > .355).any(-1)
    boxes = np.zeros((n, PARTS, 5), np.float32)
    boxes[..., 2:] = [.01, .01, -1.]
    owners = np.zeros((n, PARTS), np.int32)
    slot = np.arange(len(ids)) - (np.cumsum(2*counts)-2*counts)[cells[ids]]
    where = cells[ids], slot
    boxes[where] = np.column_stack((xy, half, np.where(live[ids], rel*top[ids], -1.)))
    owners[where] = obj[ids]
    return boxes, owners


class Field:
    """Full map for rays; a 3x3 cell collision window follows each base independently."""

    def __init__(self, count, device, seed):
        self.device = device
        self.maps = torch.empty((count, CELLS**2, PARTS, 5), device=device)
        self.owners = torch.empty(self.maps.shape[:-1], device=device, dtype=torch.int32)
        self.center = np.zeros((count, 2), dtype=np.int64)
        self.offset = np.array([(i, j) for i in range(3) for j in range(3)], dtype=np.int64)
        self.cols = torch.arange(CELLS**2, device=device)
        self.slots = torch.arange(9, device=device, dtype=torch.int32)*PARTS
        self.rng = np.random.default_rng([seed, 0xF00D])
        self.cache = None

    def reset(self, ids, level):
        # A small bank amortizes CPU generation. Assign a fresh random combination
        # of cells per world, keeping the safety patch at the periodic origin.
        if self.cache is None or self.cache[0] != level:
            maps, owners = zip(*(sample_scene(self.rng, level) for _ in range(24)))
            self.cache = (level, torch.as_tensor(np.stack(maps), device=self.device),
                          torch.as_tensor(np.stack(owners), device=self.device))
        pick = torch.from_numpy(self.rng.integers(24, size=(len(ids), CELLS**2))).to(
            self.device, non_blocking=True)
        self.maps[ids] = self.cache[1][pick, self.cols]
        self.owners[ids] = self.cache[2][pick, self.cols]

    def refresh(self, state, lanes, xy, ids, reset=False):
        """Keep cooldowns on surviving cells. New cells are always out of reach."""
        cell = np.floor(xy / CELL).astype(np.int64)
        # The tracker has both old and new cells on the host. Pack indices,
        # periodic offsets and optional cooldown masks in one small upload
        # instead of synchronizing twice and launching per-cell index math.
        local = cell[:, None, :] - 1
        absolute = local + (self.offset - local) % 3
        wrapped = absolute % CELLS
        packed = np.empty((len(cell), 9, 3 if reset else 4), dtype=np.int64)
        packed[..., 0] = wrapped[..., 0]*CELLS + wrapped[..., 1]
        packed[..., 1:3] = absolute - wrapped
        if not reset:
            packed[..., 3] = np.abs(absolute - self.center[lanes, None, :]).max(-1) <= 1
        self.center[lanes] = cell
        data = torch.from_numpy(packed).to(self.device, non_blocking=True)
        key = data[..., 0]
        owners = self.owners[ids[:, None], key]
        boxes = self.maps[ids[:, None], key]
        boxes[..., :2] += (data[..., 1:3].float()*CELL)[:, :, None, :]
        state["layout"][ids] = boxes.flatten(1, 2)
        state["toy_object"][ids] = (owners + self.slots[None, :, None]).flatten(1)
        if not reset:
            held = state["cooldown"][ids].view(-1, 9, PARTS)
            state["cooldown"][ids] = (held * data[..., 3:4].int()).flatten(1)

    def nearby(self, xy):
        # 7x7 cells cover every corner of the rotated 9x9 auxiliary map.
        center = torch.floor(xy / CELL).long()
        grid = torch.arange(-3, 4, device=self.device)
        cells = center[:, None, :] + torch.cartesian_prod(grid, grid)
        offset = cells % CELLS
        key = offset[..., 0]*CELLS + offset[..., 1]
        boxes = self.maps[torch.arange(len(xy), device=self.device)[:, None], key]
        boxes[..., :2] += ((cells - offset).float()*CELL)[:, :, None, :]
        return boxes.flatten(1, 2)
