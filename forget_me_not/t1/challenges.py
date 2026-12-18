"""Static out-and-back courses. Values in metres, all boxes stand on z=0."""
import numpy as np

STAIRS = ("stairs", "bridge")
MAX_STAIR_LEVEL = 18
MAX_STAIR_DIFFICULTY = MAX_STAIR_LEVEL / 10.
TASKS = (*STAIRS, "toys")
COUNTS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96)
TOY_KEYS = ("toy_events", "toy_back_events", "toy_peak_n", "arrived", "gentle")
TOY_THRESHOLD = .5


def entrance(approach):
    # Leave the first obstacle in view of the front ToF at reset.
    return max(.86, .4 + approach)


def turn_distance(name, approach):
    # Include the longest sampled flight and room for the trailing wheels.
    return entrance(approach) + {"stairs": 1.80, "bridge": 3.70, "toys": 3.25}[name]


def layout(name, rng, difficulty, approach):
    start = entrance(approach)
    if name in STAIRS:
        # Randomize the edges, not the order. The top is wide enough for a dwell.
        edge = start + rng.uniform(0., .06)
        # Preserve level 0..10 layouts. Above 12 cm, raise the riser only.
        tread = rng.uniform(.31, .35) - .04*min(difficulty, 1.)
        rise = .02 + .10*difficulty
        top_width = rng.uniform(.78, .88) if name == "bridge" else turn_distance(name, approach) + 1.2 - edge - 3*tread
        widths = [tread]*3 + [top_width]
        heights = [1, 2, 3, 4]
        if name == "bridge":
            widths.extend([tread]*3)
            heights.extend([3, 2, 1])
        boxes = []
        for width, height in zip(widths, heights):
            boxes.append((edge + width/2, 0., width/2, .85, rise*height))
            edge += width
        return np.array(boxes)
    if name != "toys":
        raise ValueError(f"Unknown challenge {name}")

    # Same stratified 16x8 field and cuboid ranges as the toy task. Fixed
    # topology for Warp. Inactive entries have negative tops and live below ground.
    n = COUNTS[int(round(difficulty*10))]
    cells = rng.permutation(128)[:COUNTS[-1]]
    nx, ny = cells // 8, cells % 8
    jitter = rng.uniform(-1., 1., (5, len(cells)))
    x = start + (nx + .5 + .17*jitter[0]) * (2.6/16)
    y = -.55 + (ny + .5 + .16*jitter[1]) * (1.1/8)
    top = .046 + .021*jitter[4]
    top[n:] = -1.
    return np.stack((x, y, .035 + .012*jitter[2], .029 + .010*jitter[3], top), -1)


def contact_events(xp, cooldown, forces, substeps):
    # Each toy counts once until it has been clear for a full control period.
    active = forces > TOY_THRESHOLD
    events = (active & (cooldown == 0)).sum(axis=-1)
    return xp.where(active, substeps, xp.maximum(0, cooldown-1)), events


def toy_cost(xp, soles, boxes, events, peak):
    """Discourage low feet near toys, impacts, and pushing through an obstacle."""
    # Expand by sole footprint (rear wheels are narrow in Y). Only close
    # passes with the bottom of the foot near the toy's top incur a cost.
    rx = xp.asarray([.022, .022, .070, .070])
    ry = xp.asarray([.022, .022, .015, .015])
    dx = xp.abs(soles[..., 0, None] - boxes[..., None, :, 0]) - boxes[..., None, :, 2] - rx[:, None]
    dy = xp.abs(soles[..., 1, None] - boxes[..., None, :, 1]) - boxes[..., None, :, 3] - ry[:, None]
    dz = soles[..., 2, None] - rx[:, None] - boxes[..., None, :, 4]
    gap = xp.maximum(xp.maximum(dx, dy), dz)
    near = xp.clip(1. - gap.min(axis=-1)/.035, 0., 1.).sum(axis=-1)
    return .16*near + 2.*events + .5*(peak > TOY_THRESHOLD) + .6*xp.minimum(peak/60., 2.)


def dwell(xp, waited, waiting, required, world_v):
    # A pass through the end zone at cruising speed does not start the return.
    quiet = (world_v[..., :2]**2).sum(axis=-1) < .15**2
    return xp.where(waiting, xp.where(quiet, waited+1, xp.minimum(waited, max(0, required-10))), waited)
