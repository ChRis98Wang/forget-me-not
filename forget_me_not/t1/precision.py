"""Smaller T1 stepping stones. Geometry in metres, shared NumPy/JAX scoring."""
import numpy as np

# Level 10 keeps the exact original geometry and reward. For levels 11..20
# increase density before asking for small contacts. Same 1.10 m crossing.
# Each row is (pairs, full longitudinal size in mm, full lateral size in mm).
SCHEDULE = (
    (6, 158, 184), (7, 134, 162), (8, 118, 142), (9, 106, 124),
    (9,  98, 110), (9,  90,  96), (9,  80,  84), (9,  70,  72),
    (9,  62,  62), (9,  54,  54),
)
MAX_LEVEL = 10 + len(SCHEDULE)
TILE_COUNT = 2 + 2 * max(row[0] for row in SCHEDULE)
KEYS = ("front_landings", "front_fits", "rear_landings", "rear_fits", "support_cost")


def layout(rng, pads, level):
    """Return visible boxes only, in the same order as the original generator."""
    pairs, length, width = SCHEDULE[level - 11]
    start, end = pads[0][0] + pads[0][2], pads[1][0] - pads[1][2]
    pitch = (end - start) / pairs
    # Draw XY and height separately for each side. Independent X offsets
    # leave positive gaps even for the widest stones of each row.
    boxes = list(pads)
    for j in range(pairs):
        for side in (-1, 1):
            x = start + (j + .5) * pitch + rng.uniform(-.004, .004)
            y = side * (.155 + rng.uniform(-.020, .020))
            boxes.append((x, y, length / 2000, width / 2000, rng.uniform(-.020, .020)))
    return np.asarray(boxes)


def padded(boxes):
    """Keep MJX topology fixed. Bury spare geoms wholly under the launch pad."""
    if len(boxes) == TILE_COUNT:
        return boxes
    spare = np.empty((TILE_COUNT - len(boxes), 5))
    spare[:] = (boxes[0, 0], 0., .01, .01, -.20)
    spare[:, 1] = np.linspace(-.4, .4, len(spare))
    return np.concatenate((boxes, spare))


def score(xp, boxes, soles, stance, contact, previous, level, stones):
    """Support cost and first loaded tick per foot. Supports leading batch axes.

    Fits are a geometric proxy, not a force or CoP measurement. Require the
    front sphere's XY projection, or a rear wheel's 30 mm tread width with
    5 mm longitudinal reserve at the axle projection, on a single top.
    The approach, far pad, and flat environments are excluded.
    """
    start = boxes[..., 0, 0] + boxes[..., 0, 2]
    end = boxes[..., 1, 0] - boxes[..., 1, 2]
    x = soles[..., 0]
    field = (x > start[..., None]) & (x < end[..., None]) & xp.asarray(stones)[..., None]
    tiles = boxes[..., None, 2:, :]
    delta = xp.abs(soles[..., :, None, :2] - tiles[..., :2])
    footprint = xp.asarray([[.022, .022], [.022, .022], [.005, .015], [.005, .015]])
    margin = (tiles[..., 2:4] - delta - footprint[:, None, :]).min(axis=-1)
    bottom = soles[..., 2] - xp.asarray([.022, .022, .07, .07])
    on_top = xp.abs(bottom[..., None] - tiles[..., 4]) <= .012
    fit = ((margin >= -1.e-6) & on_top).any(axis=-1)
    landing = field & contact & ~previous
    # Exclude free swing, but cover missed expected supports as well as
    # actual contacts. Ramp from zero so level 10 is reward compatible.
    miss = xp.clip(-margin.max(axis=-1) / .040, 0., 1.)
    scale = xp.clip((xp.asarray(level) - 10.) / 5., 0., 1.)
    cost = .20 * scale * (miss * (field & (stance | contact))).sum(axis=-1)
    return dict(front_landings=landing[..., :2].sum(axis=-1),
                front_fits=(landing & fit)[..., :2].sum(axis=-1),
                rear_landings=landing[..., 2:].sum(axis=-1),
                rear_fits=(landing & fit)[..., 2:].sum(axis=-1),
                support_cost=cost)
