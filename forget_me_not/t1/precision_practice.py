"""Forefoot practice at reset and on an unchanged continuous terrain."""
import math

import torch

from .precision_terrain import CELL, CELLS, PERIOD, PREPARATION


@torch.no_grad()
def select_path(task, s, level, eligible, pos, yaw, sampled):
    """Prefer a visible low obstacle on one of eight ordinary forward paths.

    Rotate a third of the batch at each tick so only some upcoming legs become
    exercises. Avoid synchronizing the device to find just-finished lanes.
    Both the physical map and the remembered terrain stay in place.
    """
    selected = torch.zeros_like(eligible)
    if level not in PREPARATION:
        return selected
    group = getattr(task, "practice_group", 0)
    task.practice_group = (group + 1) % 3
    if group >= len(pos):
        return selected
    ix = slice(group, None, 3)
    goal, angle, length, _, blind = sampled
    boxes = s["layout"][ix]
    orientation = yaw[ix]
    c, sn = orientation.cos()[:, None], orientation.sin()[:, None]
    dx, dy = (boxes[..., :2] - pos[ix, None]).unbind(-1)
    x, y = c*dx + sn*dy, c*dy - sn*dx
    visible = ((x >= .65) & (y.abs() < (x - .286)*1.30)
               & (boxes[..., 4] > 0.) & (boxes[..., 4] <= .045))

    # Keep the heading fixed and draw the same bearing range as the
    # preparation level, within the forward sensor's horizontal view.
    span = math.radians(min(PREPARATION[level][2], 56.))
    bearings = (2.*torch.rand((len(boxes), 8 if span else 1), device=pos.device,
                              generator=task.practice_rng) - 1.) * span
    headings = bearings + orientation[:, None]
    ux, uy = bearings.cos()[..., None, None], bearings.sin()[..., None, None]
    x = x[:, None, None] - .18
    y = y[:, None, None] - task.anchors[None, None, :2, 1, None]
    along, across = ux*x + uy*y, ux*y - uy*x
    near_path = (along > .30) & (along <= length[ix, None, None, None] - .16)
    # Use the inscribed disk to guarantee the nominal sole intersects a
    # prism. Demand a clear 6 cm side correction in this patch.
    radius = .022 + boxes[..., 2:4].amin(-1)
    threat = (near_path & visible[:, None, None] & (across.abs() < radius[:, None, None])).any(-1)
    width = (headings.sin().abs()[..., None]*boxes[:, None, :, 2]
             + headings.cos().abs()[..., None]*boxes[:, None, :, 3])
    occupied = near_path & (boxes[:, None, None, :, 4] > 0.)
    blocked_left = (occupied & ((across - .06).abs() < width[:, :, None] + .032)).any(-1)
    blocked_right = (occupied & ((across + .06).abs() < width[:, :, None] + .032)).any(-1)
    valid = (threat & ~(blocked_left & blocked_right)).any(-1)
    pick = valid.int().argmax(-1, keepdim=True)
    az = headings.gather(1, pick).squeeze(-1)
    use = eligible[ix] & valid.any(-1)
    target = pos[ix] + length[ix, None]*torch.stack((az.cos(), az.sin()), -1)
    goal[ix] = torch.where(use[:, None], target, goal[ix])
    angle[ix] = torch.where(use, orientation, angle[ix])
    blind[ix] = blind[ix] & ~use
    selected[ix] = use
    return selected


@torch.no_grad()
def arrange(field, ids, starts, goal, level, rng):
    """Return a per-reset-lane mask. Call between Field.reset and Field.refresh.

    All positions are world metres. Use a dedicated device generator so the
    original terrain, waypoint and UWB random streams remain independent.
    Skip lanes without an eligible donor or a safe visible placement.
    """
    n, device = len(ids), ids.device
    if level not in PREPARATION or n == 0:
        return torch.zeros(n, dtype=torch.bool, device=device)
    rows = torch.arange(n, device=device)
    start = starts[:, :2]
    yaw = 2.*torch.atan2(starts[:, 6], starts[:, 3])
    forward = torch.stack((yaw.cos(), yaw.sin()), -1)
    left = torch.stack((-yaw.sin(), yaw.cos()), -1)
    distance = (goal-start).norm(dim=-1, keepdim=True)
    travel = (goal-start)/distance.clamp_min(1.e-6)

    # In L0-L3 the generator assigns one or two toys per occupied cell.
    # Select a complete two-prism owner away from the start, including at
    # periodic seams. Exclude three-piece compounds and one-piece neighbours.
    boxes = field.maps[ids]
    owners = field.owners[ids]
    first = boxes[:, :, :2]
    group = (owners == owners[:, :, :1]) & (boxes[..., 4] > 0.)
    eligible = group[:, :, :2].all(-1) & ~group[:, :, 2:].any(-1)
    lo = (first[..., :2] - first[..., 2:4]).amin(2)
    hi = (first[..., :2] + first[..., 2:4]).amax(2)
    center, extent = .5*(lo+hi), .5*(hi-lo)
    sep = (center-start[:, None, :] + PERIOD/2).remainder(PERIOD) - PERIOD/2
    eligible &= ((sep.abs().amax(-1) > 1.35) & (first[..., 4].amax(-1) <= .045)
                 & (extent[..., 1] <= .037))
    score = torch.rand(eligible.shape, device=device, generator=rng)
    source = score.masked_fill(~eligible, -1.).argmax(1)
    donor = first[rows, source]
    size = extent[rows, source]

    # A nominal front sole follows the translated base + (18 cm, ±16.6 cm).
    # Check both sides at stratified path stations. Shift the toy slightly
    # inboard so a 6 cm outboard correction leaves at least 1 cm of clearance.
    samples = 8
    index = torch.arange(2*samples, device=device)
    sign = (index < samples).float()*2.-1.
    jitter, order, phase = torch.rand((3, n, 2*samples), device=device, generator=rng)
    fraction = ((index % samples) + phase)/samples
    ahead = .655 + fraction*((distance - .045).clamp_max(.85) - .655)
    origin = start[:, None, :] + (ahead-.18)[..., None]*travel[:, None, :]
    nominal = origin + .18*forward[:, None, :] + (.16615*sign)[:, None]*left[:, None, :]
    lateral = sign[:, None]*left[:, None, :]
    point = nominal - (.014+.008*jitter)[..., None]*lateral
    escape = nominal + .06*lateral
    delta = point-start[:, None, :]
    x = (delta*forward[:, None, :]).sum(-1)
    y = (delta*left[:, None, :]).sum(-1)
    along = (delta*travel[:, None, :]).sum(-1)
    # FOV includes a margin at the nominal front window. Never turn a blind
    # sideways goal into a hidden obstacle, or move a part across a cell seam.
    room = (point.remainder(CELL) - .5*CELL).abs() + size[:, None, :]
    valid = ((distance > .70) & (x >= .65) & (y.abs() < (x-.286)*1.30)
             & (along >= .65) & (along <= .85) & (along < distance-.025) & (room < .5*CELL-.001).all(-1)
             & ((escape-point).abs() - size[:, None, :]).amax(-1).gt(.032))

    # A 3x3 window around the middle of the two tracks covers every candidate
    # and its correction. Unwrap it near the proposed points before testing.
    mid = start + .38*travel + .18*forward
    base = (mid/CELL).floor().long()
    adjacent = torch.arange(9, device=device)
    cells = base[:, None, :] + torch.stack((adjacent//3, adjacent%3), -1) - 1
    wrap = cells.remainder(CELLS)
    keys = wrap[..., 0]*CELLS + wrap[..., 1]
    nearby = boxes[rows[:, None], keys]
    world = nearby[..., :2] + ((cells-wrap)*CELL)[:, :, None, :]
    world, nearby = world.flatten(1, 2), nearby.flatten(1, 2)

    def clear(query, margin):
        gap = (query[:, :, None, :] - world[:, None]).abs() - nearby[:, None, :, 2:4]
        return ~((gap.amax(-1) < margin) & (nearby[:, None, :, 4] > 0.)).any(-1)

    valid &= clear(point, .09) & clear(escape, .034)
    cell = (point/CELL).floor().long().remainder(CELLS)
    destination = cell[..., 0]*CELLS + cell[..., 1]
    # A reserved local owner and two inactive slots keep all other owners
    # intact. Recheck the slots rather than relying on the density schedule.
    available = ((boxes[:, :, -2:, 4] <= 0.).all(-1)
                 & ~((owners == 9) & (boxes[..., 4] > 0.)).any(-1))
    valid &= available[rows[:, None], destination]
    pick = order.masked_fill(~valid, -1.).argmax(-1)
    target = destination[rows, pick]
    feasible = eligible[rows, source] & valid[rows, pick]
    # Keep at least half the batch ordinary. For one-at-a-time resets use
    # an independent fair coin, so single-world runs also receive practice.
    priority = torch.rand(n, device=device, generator=rng)
    if n == 1:
        selected = feasible & (priority < .5)
    else:
        chosen = priority.masked_fill(~feasible, -1.).topk(n//2).indices
        selected = feasible & torch.zeros_like(feasible).scatter_(0, chosen, True)

    moved = donor.clone()
    moved[..., :2] += (point[rows, pick].remainder(PERIOD) - center[rows, source])[:, None, :]
    old = boxes[rows, target, -2:]
    field.maps[ids, target, -2:] = torch.where(selected[:, None, None], moved, old)
    field.owners[ids, target, -2:] = torch.where(selected[:, None], 9, owners[rows, target, -2:])
    field.maps[ids, source, :2, 4] = torch.where(selected[:, None], -1., donor[..., 4])
    return selected
