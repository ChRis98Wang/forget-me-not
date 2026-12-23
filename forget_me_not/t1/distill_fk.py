"""Training-only matching of the foot positions implied by two joint commands."""
from functools import lru_cache

import torch
from torch.nn import functional as F


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _base(device, dtype):
    from t1 import robot

    return (torch.zeros(3, device=device, dtype=dtype),
            torch.eye(3, device=device, dtype=dtype),
            torch.tensor(robot.ACTUATED_INDICES, device=device, dtype=torch.long))


def command_feet(q):
    """Nominal sole points in the base frame. Wheel spin does not move either hub."""
    from t1 import robot

    if q.shape[-1] != 12:
        raise ValueError("Expected twelve commanded angles in FL, FR, RL, RR order")
    p, rotation, actuated = _base(q.device, q.dtype)
    joints = q.new_zeros(*q.shape[:-1], len(robot.JOINT_NAMES))
    joints.index_copy_(-1, actuated, q)
    return robot.feet(p, rotation, joints)


def foot_loss(command, target, valid, swing, focus, *, precontact=None):
    """Sum swing-weighted XYZ losses in metres. Diagnostics count valid feet.

    Both commands share one nominal base pose. This compares kinematic targets,
    not the simulated touchdown after actuator lag, contact and body motion.
    """
    if (command.shape != (*valid.shape, 12) or target.shape != command.shape
            or swing.shape != (*valid.shape, 4) or focus.shape != valid.shape
            or valid.dtype != torch.bool or swing.dtype != torch.bool):
        raise ValueError("Expected commands and labels per tick, four swing flags and scalar focus")
    if precontact is not None and (precontact.shape != valid.shape or precontact.dtype != torch.bool):
        raise ValueError("Expected one boolean autonomous precontact flag per tick and lane")
    # Mask before trigonometry to also keep invalid rows out of the backward pass.
    commands = torch.stack((command, target.detach()))
    predicted, reference = command_feet(torch.where(valid[..., None], commands, 0.)).unbind(0)
    per_foot = F.smooth_l1_loss(predicted, reference, beta=.01, reduction="none").mean(-1)
    weights = 1. + swing.to(per_foot.dtype)
    tick = (per_foot * weights).sum(-1) / weights.sum(-1)
    loss = (tick * torch.where(valid, focus.detach(), 0.)).sum()
    with torch.no_grad():
        error = predicted - reference
        xy_cm = error[..., :2].norm(dim=-1) * 100.
        stats = dict(fk_xy_sum_cm=xy_cm.sum(), fk_z_sum_cm=error[..., 2].abs().sum() * 100.,
                     fk_count=valid.sum() * 4, fk_swing_xy_sum_cm=(xy_cm * swing).sum(),
                     fk_swing_count=(valid[..., None] & swing).sum())
        if precontact is not None:
            mask = valid & precontact
            stats.update(fk_pre_xy_sum_cm=(xy_cm * mask[..., None]).sum(), fk_pre_count=mask.sum() * 4)
    return loss, stats
