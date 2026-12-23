"""V3 training rewards. No simulation state here is a policy input."""
import torch

from .gait import DT
from .precision_walk import NEAR_RANGE, NEAR_WIDTH, clearance

HORIZON = .12
ADJUST_TICKS = 10.  # 200 ms at 50 Hz


def preview(s, soles, foot_z, v, rx, ry, stance, contacts, touch, *, reference=None):
    """Actual footprint and a two-interval, 120 ms sweep of each sole.

    Follow the observed motion of each foot/wheel rather than translating all
    four with the base. Limit extrapolation to 15 cm per axis. Each half of the
    path is covered by its midpoint box expanded by half its travel. This is a
    conservative XY approximation at the current orientation, not an IK target.
    """
    moving = (s["steps"] > 0)[:, None, None]
    velocity = (soles - s["prev_soles"]) / DT
    s["prev_soles"] = soles.clone()
    base = v[:, None, :2]
    rate = torch.where(moving, .75 * velocity[..., :2] + .25 * base, base)
    quarter = (rate * HORIZON).clamp(-.15, .15) * .25
    xy = soles[..., :2]
    points = torch.cat((xy, xy + quarter, xy + 3. * quarter), 1)
    ax, ay = quarter.abs().unbind(-1)
    sx, sy = rx + ax, ry + ay

    # Count only height already achieved in free swing. A descending foot
    # uses the lower end of each interval so a low touchdown is still costly.
    z = foot_z.masked_fill(stance | contacts | touch, -1.)
    drop = torch.where(moving[..., 0], velocity[..., 2].clamp_max(0.), 0.) * (.5 * HORIZON)
    floor = torch.cat((z, z + drop, z + 2. * drop), 1)
    radii_x, radii_y = (rx, sx, sx), (ry, sy, sy)
    if reference is not None:
        # Reuse the same broadphase and one reduction. Nominal clearance
        # always uses the planar footprint, never swing height relief.
        points = torch.cat((points, reference), 1)
        radii_x, radii_y = (*radii_x, rx), (*radii_y, ry)
    now, early, late, *baseline = clearance(points, s["layout"], torch.cat(radii_x, 1),
                                            torch.cat(radii_y, 1), swing_z=floor).split(4, 1)
    return (now, torch.minimum(early, late), *baseline)


def shape(s, *, target, ratio, novel, tracking, foot_reward, sep, ahead, collision, first,
          unsafe, rear_hits):
    """Return terms for the common walk reward and a diagnostic clean-progress term.

    The latter is already included in movement. A dirty segment can immediately
    earn local rewards again by moving safely, while its +6 stays forfeited.
    """
    risk = ((NEAR_RANGE - ahead) / NEAR_WIDTH).clamp(0., 1.)
    look = .20 * risk.sum(-1)
    threat = ((NEAR_RANGE - torch.minimum(sep, ahead).amin(-1)) / NEAR_WIDTH).clamp(0., 1.)

    # A brief maneuver near a hazard may break the speed / progress target.
    # Replenish this allowance only by setting new distance records. Leaving
    # and reentering the same patch cannot generate a new allowance.
    intent = (novel / .30).clamp_max(1.)
    used = s["adjust_ticks"]
    grace = (ADJUST_TICKS - used).clamp(0., 1.) * threat * (target / .12).clamp_max(1.)
    spend = (threat > 0.) & (novel < .30) & (target > 0.)
    change = torch.where(spend, 1., -.5 * novel).masked_fill(collision, 0.)
    s["adjust_ticks"] = (used + change).clamp(0., ADJUST_TICKS)
    stall = (.85 - .50 * grace) * (1. - intent)
    tracking = tracking + .15 * threat * (1. - tracking)
    tracking = tracking * (intent + .25 * grace * (1. - intent))

    # Match V2's peak 1.50 movement credit on unobstructed ground. Allocate
    # 0.55 of that credit to safe new distance, with less for close shaves.
    clean = (.55 * novel * (1. - .5 * threat)).masked_fill(collision, 0.)
    movement = (.60 * novel + .35 * ratio.clamp(-1., 1.) - stall).masked_fill(collision, 0.) + clean
    tracking = tracking.masked_fill(collision, 0.)
    foot_reward = 1.5 * foot_reward.masked_fill(collision, 0.)

    # Even without a fresh event, a sustained contact costs more than the
    # maximum heading + support credit (0.80). Keep the full event counters.
    impact = (1.8 * s["events"] + 1.5 * first + 1.35 * collision
              + .55 * (s["peak"] / 100.).clamp(0., 2.) + .75 * unsafe.sum(-1) + .5 * rear_hits)
    return movement, tracking, foot_reward, look, impact, clean
