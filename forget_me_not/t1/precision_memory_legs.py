"""Backwards goals over ground just traversed within the same physical episode."""
import math

import torch


RETURN_PROBABILITY = {2: .25, 3: .40}

# Draw only after a clean, visible outbound leg. Keep some return practice
# mixed into the full-plane task, where arbitrary blind goals are also drawn.
V7_RETURN_PROBABILITY = {0: .20, 1: .30, 2: .40, 3: .50, **dict.fromkeys(range(4, 10), .20)}
V7_RETURN_SPACING_M = {0: .36, 1: .48, 2: .70}
_REVERSE_CONE_DEG = {0: 20., 1: 40., 2: 60.}


def choose_v7(level, s, clean_hit, pos, sampled, speed, rng):
    """Use delivered UWB fixes as waypoints, with a short retrace at first.

    The two most recent spaced fixes bound the initial return length to
    roughly one to two spacings on a straight path. From L3 on, use the fix
    at the start of the whole leg. Only scoring needs physical distance.
    """
    fix, heading = s["uwb_xy"], s["uwb_heading"]
    origin = s["leg_origin"]
    if level in V7_RETURN_SPACING_M:
        tip = s["trail_tip"]
        advance = (fix - tip).square().sum(-1, keepdim=True) >= V7_RETURN_SPACING_M[level]**2
        origin = torch.where(advance, tip, origin)
        s["leg_origin"] = origin
        s["trail_tip"] = torch.where(advance, fix, tip)

    travel = fix - origin
    distance = travel.norm(dim=-1)
    forward = travel[:, 0]*heading.cos() + travel[:, 1]*heading.sin()
    cosine = math.cos(math.radians(_REVERSE_CONE_DEG.get(level, 80.)))
    physical_length = (pos - origin).norm(dim=-1)
    eligible = (clean_hit & ~s["return_leg"] & ~s["initial_blind"]
                & (forward > cosine*distance) & (distance >= .30) & (physical_length >= .26))
    draw = torch.rand(clean_hit.shape, device=pos.device, generator=rng)
    returning = eligible & (draw < V7_RETURN_PROBABILITY[level])
    goal, angle, length, seconds, blind = sampled
    # Allow for the acceleration-limited reversal (+0.2 to -0.2 m/s takes
    # 0.4 s), keeping the continuous gait clock and the regular 2 s allowance.
    return (torch.where(returning[:, None], origin, goal),
            torch.where(returning, heading, angle),
            torch.where(returning, physical_length, length),
            torch.where(returning, 2.5 + distance / speed, seconds),
            blind | returning, returning)


def return_metrics(active, vx, command_x, hit, dirty, timeout, fall, outside):
    """Use the pre-switch mask, including the last control tick of each leg."""
    return dict(return_steps=active, return_vx_sum=vx.masked_fill(~active, 0.),
                return_target_vx_sum=command_x.masked_fill(~active, 0.),
                return_dirty_arrivals=active & hit & dirty, return_timeouts=active & timeout,
                return_falls=active & fall, return_outside=active & outside)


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
