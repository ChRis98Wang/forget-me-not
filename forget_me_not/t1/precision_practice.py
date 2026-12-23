"""Move one intact, low toy onto an upcoming forefoot track at physical reset."""
import torch

from .precision_terrain import CELL, CELLS, PERIOD, PREPARATION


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
