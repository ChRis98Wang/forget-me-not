"""Static out-and-back courses. Values in metres, all boxes stand on z=0."""
import numpy as np

STAIRS = ("stairs", "bridge")
MAX_STAIR_LEVEL = 18
MAX_STAIR_DIFFICULTY = MAX_STAIR_LEVEL / 10.
TASKS = (*STAIRS, "toys")
COUNTS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96)
TOY_KEYS = ("toy_events", "toy_back_events", "toy_peak_n", "arrived", "gentle", "toy_first_hit")
TOY_THRESHOLD = .5
ROUTE_KEYS = ("gate_reward", "target_vx_abs", "measured_vx_abs")


def progress_reward(xp, ratio, hold, velocity):
    """Pay for closing the active goal, keeping the old +0.45 per-tick maximum."""
    progress = xp.clip(ratio, -1.5, 1.)
    slow = xp.clip(1. - progress/.4, 0., 1.)
    # Nominal travel is worth +.45. At zero progress subtract 1.25 from
    # the otherwise-positive balance and gait terms. Backtracking costs more.
    moving = .45*progress - .70*(1.-progress) - .55*slow
    quiet = (velocity[..., :2]**2).sum(axis=-1) < .15**2
    return xp.where(hold, xp.where(quiet, 0., -.75), moving)


def route_events(xp, stage, next_stage, hit, home, failed, timeout, vx, velocity, rotation):
    """A gate can pay once. A final arrival already receives the finish credit."""
    far = (stage == 0) & (next_stage != 0)
    released = (stage == 1) & (next_stage == 2)
    gate = xp.where(far, 8., xp.where(released, 6., xp.where(hit, 4., 0.)))
    gate = xp.where(timeout, -8., xp.where(failed | home, 0., gate))
    yaw = xp.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])
    measured = velocity[..., 0]*xp.cos(yaw) + velocity[..., 1]*xp.sin(yaw)
    return dict(gate_reward=gate, target_vx_abs=xp.abs(vx), measured_vx_abs=xp.abs(measured))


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


def toy_cost(xp, soles, boxes, events, peak, first_hit=False):
    """Discourage low feet near toys, impacts, and pushing through an obstacle."""
    # Expand by sole footprint (rear wheels are narrow in Y). Only close
    # passes with the bottom of the foot near the toy's top incur a cost.
    rx = xp.asarray([.022, .022, .070, .070])
    ry = xp.asarray([.022, .022, .015, .015])
    dx = xp.abs(soles[..., 0, None] - boxes[..., None, :, 0]) - boxes[..., None, :, 2] - rx[:, None]
    dy = xp.abs(soles[..., 1, None] - boxes[..., None, :, 1]) - boxes[..., None, :, 3] - ry[:, None]
    dz = soles[..., 2, None] - rx[:, None] - boxes[..., None, :, 4]
    # Warn earlier about low landings, but stop charging a foot that
    # already clears the toy top by 12 mm. Hidden boxes have negative tops.
    gap = xp.maximum(xp.maximum(dx, dy)/.045, dz/.012)
    gap = xp.where(boxes[..., None, :, 4] > 0., gap, 1.)
    near = xp.clip(1. - xp.min(gap, axis=-1), 0., 1.).sum(axis=-1)
    return (.16*near + 2.*events + 6.*first_hit + .5*(peak > TOY_THRESHOLD)
            + .6*xp.minimum(peak/60., 2.))


def dwell(xp, waited, waiting, required, world_v):
    # A pass through the end zone at cruising speed does not start the return.
    quiet = (world_v[..., :2]**2).sum(axis=-1) < .15**2
    return xp.where(waiting, xp.where(quiet, waited+1, xp.minimum(waited, max(0, required-10))), waited)
