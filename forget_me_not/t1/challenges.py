"""Static out-and-back courses. Values in metres, all boxes stand on z=0."""
import numpy as np

STAIRS = ("stairs", "bridge")
MAX_STAIR_LEVEL = 18
MAX_STAIR_DIFFICULTY = MAX_STAIR_LEVEL / 10.
TASKS = (*STAIRS, "toys")
COUNTS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96)
# Preserve the original level numbers, including the 4-toy evaluation at L0.
TOY_PREP = {-3: 1, -2: 2, -1: 3}
TOY_OBJECTIVE = "footprint_v1"
TOY_CORRIDOR_OBJECTIVE = "footprint_v3"
TOY_REWARD_KEYS = ("toy_near_cost", "toy_lookahead_cost", "toy_contact_cost", "toy_clean_gate")
TOY_KEYS = ("toy_events", "toy_back_events", "toy_peak_n", "arrived", "gentle", "toy_first_hit",
            *TOY_REWARD_KEYS)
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


def toy_count(level):
    if level in TOY_PREP:
        return TOY_PREP[level]
    if not 0 <= level < len(COUNTS):
        raise ValueError(f"Unknown toy level {level}")
    return COUNTS[level]


def toy_level(difficulty):
    if not np.isfinite(difficulty) or difficulty > 1.:
        raise ValueError("Expected toy difficulty in [0,1] or a preparation level")
    level = int(round(difficulty*10))
    if difficulty < 0 and (level not in TOY_PREP or abs(difficulty*10 - level) > 1.e-6):
        raise ValueError("Toy preparation difficulties are -0.3, -0.2 and -0.1")
    return level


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
    n = toy_count(toy_level(difficulty))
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


def toy_cost(xp, soles, boxes, events, peak, first_hit=False, *, heading=None, direction=None,
             toy_corridor=False):
    """Training-only per-world costs for the four low soles and actual impacts.

    Positions and axis-aligned toy half-sizes are in world metres. The projected
    body X axis sets the wheel orientation. The pre-step travel sign (+1, 0, -1)
    selects the preview side even if the robot has slowed or stopped.
    """
    # Approximate the soles by small rectangles in the body heading frame.
    # Use separating axes of both rectangles so a turning wheel retains its
    # 15 mm half-width instead of sweeping a 70 mm radius in all directions.
    rx = xp.asarray([.022, .022, .070, .070])[:, None]
    ry = xp.asarray([.022, .022, .015, .015])[:, None]
    if heading is None:
        c, s = xp.asarray(1.), xp.asarray(0.)
    else:
        heading = xp.asarray(heading, dtype=soles.dtype)
        norm = xp.maximum(xp.linalg.norm(heading, axis=-1), 1.e-6)
        c = (heading[..., 0] / norm)[..., None, None]
        s = (heading[..., 1] / norm)[..., None, None]
    cos_abs, sin_abs = xp.abs(c), xp.abs(s)
    dx = boxes[..., None, :, 0] - soles[..., 0, None]
    dy = boxes[..., None, :, 1] - soles[..., 1, None]
    hx, hy, top = (boxes[..., None, :, i] for i in (2, 3, 4))
    along, across = c*dx + s*dy, c*dy - s*dx
    length, width = rx + cos_abs*hx + sin_abs*hy, ry + sin_abs*hx + cos_abs*hy
    body_gap = xp.maximum(xp.abs(along) - length, xp.abs(across) - width)
    world_gap = xp.maximum(xp.abs(dx) - hx - (cos_abs*rx + sin_abs*ry),
                           xp.abs(dy) - hy - (sin_abs*rx + cos_abs*ry))
    # Fade to zero within 45 mm of lateral clearance or 12 mm above the top.
    # Once clear, further lifting earns nothing.
    dz = soles[..., 2, None] - rx - top
    gap = xp.maximum(xp.maximum(body_gap, world_gap)/.045, dz/.012)
    near = xp.clip(1. - xp.min(xp.where(top > 0., gap, 1.), axis=-1), 0., 1.)
    near_cost = .75 * near.sum(axis=-1)
    preview_cost = 0. * near_cost
    if heading is not None and direction is not None:
        # Extend each sole in the travel direction, fading from the same
        # 6 cm full-warning point. Keep the peak and dense-field cap fixed.
        ahead = xp.asarray(direction)[..., None, None] * along
        preview_m = .24 if toy_corridor else .12
        reach = xp.clip(ahead/length, 0., 1.) * xp.clip((length+preview_m-ahead)/(preview_m-.06), 0., 1.)
        lateral = xp.clip(1. - (across/(width+.045))**2, 0., 1.)
        warning = reach * lateral * xp.clip(1. - dz/.012, 0., 1.)
        preview = 1. - xp.min(xp.where(top > 0., 1. - warning, 1.), axis=-1)
        preview_cost = .375 * ((1. - near) * preview).sum(axis=-1)

    # Only the largest risk per foot contributes. Saturate the combined
    # shaping cost below 1.6/tick even with all four feet in a dense field.
    scale = 1. / (1. + .4*xp.maximum(near_cost + preview_cost - .75, 0.))
    peak = xp.asarray(peak)
    sustained = (peak > TOY_THRESHOLD) * (.75 + .75*xp.minimum(peak/60., 2.))
    return dict(toy_near_cost=near_cost*scale, toy_lookahead_cost=preview_cost*scale,
                toy_contact_cost=4.*events + 15.*first_hit + sustained)


def toy_segment(previous_hit, events, peak, gate):
    """Return contact through this tick, and the flag carried to the next tick.

    A paid gate closes the segment *after* scoring it. The peak also catches
    sustained contact across a gate while the event counter is on cooldown.
    """
    hit = previous_hit | (events > 0) | (peak > TOY_THRESHOLD)
    return hit, hit & (gate <= 0.)


def toy_reward(xp, soles, boxes, events, peak, first_hit, heading, stage, total, arrived, gate, *,
               toy_corridor=False, segment_hit=None):
    """Additional reward relative to the shared locomotion and route terms.

    The base finish credit compensates for ending a long positive-reward
    episode. Keep it even after a hit so the robot still learns to return.
    Corridor gates judge only the just-completed segment. The final bonus
    and legacy gates always require a clean episode up to the current tick.
    """
    costs = toy_cost(xp, soles, boxes, events, peak, first_hit,
                     heading=heading, direction=1-stage, toy_corridor=toy_corridor)
    clean = total == 0
    gate_clean = (segment_hit == 0) if toy_corridor and segment_hit is not None else clean
    premium = xp.where(gate_clean, .75*xp.maximum(gate, 0.), 0.)
    finish = 64.*arrived*clean
    return premium + finish - sum(costs.values()), dict(**costs, toy_clean_gate=premium)


def dwell(xp, waited, waiting, required, world_v):
    # A pass through the end zone at cruising speed does not start the return.
    quiet = (world_v[..., :2]**2).sum(axis=-1) < .15**2
    return xp.where(waiting, xp.where(quiet, waited+1, xp.minimum(waited, max(0, required-10))), waited)
