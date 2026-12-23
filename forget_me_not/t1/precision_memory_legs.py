"""Occasional backwards goals over just-traversed ground in the V4 preparation stages."""
import torch


RETURN_PROBABILITY = {2: .25, 3: .40}


def choose(level, s, hit, pos, yaw, sampled, speed, rng):
    """Select the next world-space goal, leaving observation and UWB timing to the task.

    The caller commits the returned fields only on a waypoint switch. Sample
    the whole batch to avoid a device-to-host check for eligible rows.
    """
    if level not in RETURN_PROBABILITY:
        return (*sampled, torch.zeros_like(hit, dtype=torch.bool))

    goal, heading, length, seconds, blind = sampled
    origin = s["leg_origin"]
    travel = pos - origin
    # An originally visible target can finish with a turned body. Require
    # the way back to be behind the current heading, including after drift.
    forward = travel[:, 0] * yaw.cos() + travel[:, 1] * yaw.sin()
    eligible = hit & ~s["return_leg"] & ~s["initial_blind"] & (forward > 1.e-6)
    draw = torch.rand(hit.shape, device=pos.device, generator=rng)
    returning = eligible & (draw < RETURN_PROBABILITY[level])
    distance = travel.norm(dim=-1)
    return (torch.where(returning[:, None], origin, goal),
            torch.where(returning, yaw, heading),
            torch.where(returning, distance, length),
            torch.where(returning, 2. + distance / speed, seconds),
            blind | returning, returning)
