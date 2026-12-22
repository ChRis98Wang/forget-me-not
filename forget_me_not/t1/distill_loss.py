"""Supervised replay of the T1 direct-angle student on teacher-labelled rollouts."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .packed import integrated_steps, packed_replay


def _loss_sums(model, initial, batch, frames, cuts, heads, frame_scale, swing_weight=1.):
    # Keep privileged tensors outside the actor, including during replay.
    inputs = {k: batch[k] for k in ("proprio", "command", "depth", "fresh", "done", "choice")}
    out = packed_replay(model, initial, inputs, frames=frames, cuts=cuts, return_memory=heads is not None)
    valid = batch["valid"][..., None]
    # Regress *before* joint limits so an overshooting prediction still gets a
    # corrective gradient. Report the errors of the command sent to the robot.
    raw = model.decode(out["mean"], clamp=False)
    target = torch.where(valid, batch["teacher"], 0.)
    joint = F.smooth_l1_loss(torch.where(valid, raw, 0.), target, beta=.05, reduction="none")
    if swing_weight != 1.:
        # Normalize per tick so a short swing cannot change the total weight
        # of that tick. Do not change the scale of the side losses.
        weights = 1. + (swing_weight - 1.) * batch["swing"].to(joint.dtype)
        joint = (joint.unflatten(-1, (4, 3)).mean(-1) * weights).sum(-1) / weights.sum(-1)
        joint = joint.sum()
    else:
        joint = joint.mean(-1).sum()
    with torch.no_grad():
        error = torch.where(valid, model.decode(out["mean"]), 0.) - target
        mae = error.abs().mean(-1).sum()
        mse = error.square().mean(-1).sum()
        diagnostics = {}
        if "swing" in batch:
            angles = error.abs().unflatten(-1, (4, 3)).mean(-1)
            swing = batch["swing"]
            for name, mask in (("swing", swing), ("stance", ~swing)):
                diagnostics[name + "_error"] = (angles * mask).sum()
                diagnostics[name + "_count"] = (mask & valid).sum()
            # A trivial last-action predictor is a useful reference on slow gait.
            last = model.decode(batch["proprio"][..., 30:42])
            diagnostics["copy_mae_rad"] = (torch.where(valid, last, 0.) - target).abs().mean(-1).sum()
        if "takeover" in batch:
            for name, mask in (("teacher", batch["takeover"]), ("student", ~batch["takeover"])):
                diagnostics[name + "_error"] = (error.abs().mean(-1) * mask).sum()
                diagnostics[name + "_count"] = (mask & batch["valid"]).sum()

    # The actor detaches pose tags. Train its side GRU using the same local
    # increments and integrated SE(2) objective as train.odometer_loss. A
    # missing label must not propagate drift through the next valid segment.
    prediction = torch.where(valid, out["step"], 0.)
    motion = torch.where(valid, batch["motion"], 0.)
    ends = batch["done"] | ~batch["valid"]
    residual = integrated_steps(prediction, ends) - integrated_steps(motion, ends)
    odometer = ((prediction - motion) / .01).square() + 10 * residual.square()
    odometer = torch.where(valid, odometer, 0.).mean(-1).sum()
    total = joint + odometer
    stats = dict(joint_loss=joint.detach(), odometer_loss=odometer.detach(), joint_mae_rad=mae, mse=mse, **diagnostics)
    if heads is not None:
        predictions = heads(out["memory"], inputs["proprio"] * model.scale)
        cost, metrics = heads.loss_sums(predictions, batch, frame_scale)
        total = total + cost
        stats.update(metrics)
    return total, dict(stats, loss=total.detach())


def update_student(model, optimizer, initial, batch, batch_envs=16, *, heads=None, swing_weight=1.):
    """One update across all valid teacher ticks. Preserve each lane's full history.

    motion[t] describes the displacement *into* observation t in the previous
    yaw frame, zero at episode start. done[t] resets memory after action t.
    """
    if batch_envs < 1:
        raise ValueError("batch_envs must be positive")
    shape = batch["valid"].shape
    if not math.isfinite(swing_weight) or swing_weight <= 0:
        raise ValueError("swing_weight must be positive and finite")
    if "swing" in batch or swing_weight != 1.:
        if ("swing" not in batch or batch["swing"].dtype != torch.bool
                or batch["swing"].shape != (*shape, 4)):
            raise ValueError("Expected a boolean swing mask per time, lane and leg")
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
    # Normalize both losses over the whole rollout, independently of splits
    # and of asynchronous camera arrival counts.
    frame_count = int((fresh & valid).sum())
    frame_scale = samples / max(frame_count, 1)
    stats = {}
    for start in range(0, len(initial), batch_envs):
        rows = slice(start, start + batch_envs)
        if not valid[:, rows].any():
            continue
        frames = max(1, int(arrivals[rows].max()))
        cuts = (np.flatnonzero(done[:-1, rows].any(axis=1)) + 1).tolist()
        data = {key: value[:, rows].detach() for key, value in batch.items()}
        loss, metrics = _loss_sums(model, initial[rows], data, frames, cuts, heads, frame_scale, swing_weight)
        (loss / samples).backward()
        for name, value in metrics.items():
            stats[name] = stats.get(name, 0.) + value

    # Separate optimizer groups keep supervised odometry from rescaling the
    # action gradient. Check all groups and metrics before advancing Adam.
    norms = []
    for group in optimizer.param_groups:
        params = [p for p in group["params"] if p.grad is not None]
        if params:
            norms.append(torch.nn.utils.clip_grad_norm_(params, 1.))
    stats["grad_norm"] = torch.stack(norms).norm()
    values = torch.stack(list(stats.values())).cpu().tolist()
    if not all(math.isfinite(x) for x in values):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite student loss, angle error or gradient")
    optimizer.step()
    result = dict(zip(stats, values))
    norm = result.pop("grad_norm")
    extra = {}
    for name in ("swing", "stance", "teacher", "student"):
        if name + "_count" in result:
            count = int(result.pop(name + "_count"))
            error = result.pop(name + "_error")
            if count:
                extra[name + "_mae_rad"] = error / count
    if "raised_cells" in result:
        cells = int(result.pop("raised_cells"))
        error = result.pop("raised_error_cm")
        extra.update(terrain_frames=frame_count, terrain_raised_cells=cells)
        if cells:
            extra["terrain_raised_mae_cm"] = error / cells
    result = {name: value / samples for name, value in result.items()}
    if "risk_bce" in result:
        result["risk_teacher_fraction"] = heads.teacher_fraction if "teacher_risk" in batch else 0.
    rmse = math.sqrt(result.pop("mse"))
    return dict(result, **extra, joint_rmse_rad=rmse, grad_norm=norm,
                valid_samples=samples, student_updates=1)
