"""V4 local corrections on top of V3's safe movement and swept contacts.

The IK comparison is evaluated at the same body pose as the actual feet. It
is a baseline for reward shaping, not a teacher, body planner or actor input.
"""
import torch

RECOVERY_M = .06


def corrections(s, *, sep, ahead, nominal_gap, safe, landed, travel, contacts,
                novel, target, actual_speed, first, collision, dirty, progress,
                movement, tracking, clean):
    """Compare geometry at the current pose, including actual rear wheel support."""
    # A full 10 mm gap is required at a front landing. Only pay for improving
    # an endangered IK reference, never for lifting or repeating a short step.
    exposed = ((.01 - nominal_gap) / .04).clamp(0., 1.)
    gain = ((sep - nominal_gap) / .04).clamp(0., 1.) * exposed
    front = (.75 * gain[:, :2] * safe).sum(-1)
    # Wheels can roll through several control ticks without a touchdown event.
    # Credit only new distance, stable support, and actual planar clearance.
    clear = contacts[:, 2:] & (sep[:, 2:] >= .01) & (ahead[:, 2:] >= .01)
    rear = .15 * novel * (gain[:, 2:] * clear).sum(-1)
    correction = (front + rear).masked_fill(collision, 0.)

    # After contact, earn back the clean-progress credit over the next 6 cm
    # of record distance. Oscillating in place cannot end this recovery.
    fraction = ((s["clean_distance"] + progress) / RECOVERY_M).clamp_max(1.)
    retained = torch.where(dirty, fraction, 1.).masked_fill(collision, 0.)
    withheld = (1. - retained) * clean
    movement = movement - withheld
    tracking = tracking * (.65 + .35 * retained)
    clean = clean - withheld
    correction = correction * retained

    # Use actual planar speed, including lateral motion. No speed penalty on
    # open ground or while moving cautiously. Keep V3's adjustment allowance.
    threat = ((.04 - torch.minimum(sep, ahead).amin(-1)) / .06).clamp(0., 1.)
    excess = ((actual_speed - target - .03) / .12).clamp(0., 1.)
    rush = .55 * threat * excess.square()
    shuffle = .35 * (landed & (travel < .0125)).sum(-1) * (target > .12)
    # Pay the extra first-contact cost once even on simultaneous part hits.
    impact = 2.5 * first
    return movement, tracking, clean, correction, rush, shuffle, impact
