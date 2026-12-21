"""Supervised replay of the T1 direct-angle student on teacher-labelled rollouts."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .packed import integrated_steps, packed_replay


def _loss_sums(model, initial, batch, frames, cuts):
    out = packed_replay(model, initial, batch, frames=frames, cuts=cuts)
    valid = batch["valid"][..., None]
    # Regress *before* joint limits so an overshooting prediction still gets a
    # corrective gradient. Report the errors of the command sent to the robot.
    raw = model.decode(out["mean"], clamp=False)
    target = torch.where(valid, batch["teacher"], 0.)
    joint = F.smooth_l1_loss(torch.where(valid, raw, 0.), target, beta=.05, reduction="none")
    joint = joint.mean(-1).sum()
    with torch.no_grad():
        error = torch.where(valid, model.decode(out["mean"]), 0.) - target
        mae = error.abs().mean(-1).sum()
        mse = error.square().mean(-1).sum()

    # The actor detaches pose tags. Train its side GRU using the same local
    # increments and integrated SE(2) objective as train.odometer_loss. A
    # missing label must not propagate drift through the next valid segment.
    prediction = torch.where(valid, out["step"], 0.)
    motion = torch.where(valid, batch["motion"], 0.)
    ends = batch["done"] | ~batch["valid"]
    residual = integrated_steps(prediction, ends) - integrated_steps(motion, ends)
    odometer = ((prediction - motion) / .01).square() + 10 * residual.square()
    odometer = torch.where(valid, odometer, 0.).mean(-1).sum()
    return joint + odometer, torch.stack((joint.detach(), odometer.detach(), mae, mse))


def update_student(model, optimizer, initial, batch, batch_envs=16):
    """One update across all valid teacher ticks. Preserve each lane's full history.

    motion[t] describes the displacement *into* observation t in the previous
    yaw frame, zero at episode start. done[t] resets memory after action t.
    """
    if batch_envs < 1:
        raise ValueError("batch_envs must be positive")
    shape = batch["valid"].shape
    if (len(shape) != 2 or shape[1] != len(initial) or batch["valid"].dtype != torch.bool
            or batch["teacher"].shape != (*shape, 12) or batch["motion"].shape != (*shape, 3)):
        raise ValueError("Expected valid[T,N] bool, teacher[T,N,12] and motion[T,N,3]")
    optimizer.zero_grad(set_to_none=True)
    # One device-to-host copy for all recurrent boundaries and frame counts.
    fresh, done, valid = torch.stack((batch["fresh"], batch["done"], batch["valid"])).cpu().numpy()
    samples = int(valid.sum())
    if not samples:
        return dict(valid_samples=0, student_updates=0)
    arrivals = fresh.sum(0)
    stats = initial.new_zeros(4)
    for start in range(0, len(initial), batch_envs):
        rows = slice(start, start + batch_envs)
        if not valid[:, rows].any():
            continue
        frames = max(1, int(arrivals[rows].max()))
        cuts = (np.flatnonzero(done[:-1, rows].any(axis=1)) + 1).tolist()
        data = {key: value[:, rows].detach() for key, value in batch.items()}
        loss, metrics = _loss_sums(model, initial[rows], data, frames, cuts)
        (loss / samples).backward()
        stats += metrics

    # Separate optimizer groups keep supervised odometry from rescaling the
    # action gradient. Check all groups and metrics before advancing Adam.
    norms = []
    for group in optimizer.param_groups:
        params = [p for p in group["params"] if p.grad is not None]
        if params:
            norms.append(torch.nn.utils.clip_grad_norm_(params, 1.))
    values = torch.cat((stats / samples, torch.stack(norms).norm().view(1))).cpu().tolist()
    if not all(math.isfinite(x) for x in values):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite student loss, angle error or gradient")
    optimizer.step()
    joint, odometer, mae, mse, norm = values
    return dict(loss=joint + odometer, joint_loss=joint, odometer_loss=odometer,
                joint_mae_rad=mae, joint_rmse_rad=math.sqrt(mse), grad_norm=norm,
                valid_samples=samples, student_updates=1)
