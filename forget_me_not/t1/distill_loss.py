"""Teacher-labelled recurrent replay, optionally combined with on-policy PPO."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import distill_ppo
from .packed import integrated_steps, packed_replay


PRECONTACT_TICKS = 6  # 120 ms of 50 Hz supervision, local to this rollout


@torch.no_grad()
def _precision_batch(batch, samples):
    """Prioritize decisions that preceded a student's mistake, never actor inputs."""
    valid = batch["valid"]
    for key in ("toy_events", "toy_contact_s", "episode_peak_toy_force_n", "takeover"):
        if key not in batch or batch[key].shape != valid.shape:
            raise ValueError(f"Precision distillation requires {key}[T,N]")
    student = valid & ~batch["takeover"]
    link = student[:-1] & student[1:] & ~batch["done"][:-1]
    peak = batch["episode_peak_toy_force_n"]
    # This counter is cumulative. Only the first threshold crossing per
    # episode is a new hard hit. Never treat every later tick as another hit.
    event = (batch["toy_events"] > 0).float()
    hard = (peak[1:] > 60.) & (peak[:-1] <= 60.) & link
    event[1:] = torch.where(hard, 2., event[1:])
    upcoming = torch.zeros_like(event)
    for _ in range(min(PRECONTACT_TICKS, len(valid) - 1)):
        ahead = torch.maximum(event[1:], upcoming[1:])
        upcoming[:-1] = torch.where(link, ahead, 0.)
    # No bonus on the actual impact, persistent contact or teacher demos.
    # Overlaps take the highest severity. Normalize once before chunking.
    severity = torch.where(student & (batch["toy_contact_s"] == 0), upcoming, 0.)
    weight = (1. + severity) * valid
    focus = weight * (samples / weight.sum().clamp_min(1.))
    return dict(batch, precision_focus=focus, precontact=severity > 0., prehard=severity > 1.)


def _loss_sums(model, initial, batch, frames, cuts, heads, frame_scale, swing_weight=1.,
               *, delta_weight=0., delta_scale=1., ppo=None, ppo_scale=1.):
    # Keep privileged tensors outside the actor, including during replay.
    depth = "depth_frames" if "depth_frames" in batch else "depth"
    inputs = {k: batch[k] for k in ("proprio", "command", depth, "fresh", "done", "choice")}
    if getattr(model, "sync_read", False):
        inputs["depth_age_s"] = batch["depth_age_s"]
    out = packed_replay(model, initial, inputs, frames=frames, cuts=cuts, return_memory=heads is not None)
    valid = batch["valid"][..., None]
    # Regress *before* joint limits so an overshooting prediction still gets a
    # corrective gradient. Report the errors of the command sent to the robot.
    raw = model.decode(out["mean"], clamp=False)
    target = torch.where(valid, batch["teacher"], 0.)
    joint = F.smooth_l1_loss(torch.where(valid, raw, 0.), target, beta=.05, reduction="none")
    focus = batch.get("precision_focus")
    if focus is not None:
        joint = joint * focus[..., None]
    if swing_weight != 1.:
        # Normalize per tick so a short swing cannot change the total weight
        # of that tick. Do not change the scale of the side losses.
        weights = 1. + (swing_weight - 1.) * batch["swing"].to(joint.dtype)
        joint = (joint.unflatten(-1, (4, 3)).mean(-1) * weights).sum(-1) / weights.sum(-1)
        joint = joint.sum()
    else:
        joint = joint.mean(-1).sum()
    # Compare adjacent bounded commands. Each pair uses two predictions from
    # this replay, so both ends get gradients, including on demonstration lanes.
    mean = out["mean"] if delta_weight or focus is not None else out["mean"].detach()
    command = torch.where(valid, model.decode(mean), 0.)
    with torch.no_grad():
        error = command - target
        mae = error.abs().mean(-1).sum()
        mse = error.square().mean(-1).sum()
        diagnostics = {}
        if "plan_residual_rad" in out:
            correction = torch.where(valid, out["plan_residual_rad"], 0.)
            diagnostics["plan_residual_abs_rad"] = correction.abs().mean(-1).sum()
            # Compare actual clamped commands with and without the branch on
            # the same states. This measures immediate change, not task success.
            base = model.decode(out["mean"] - correction / model.joint_scale)
            base_error = (torch.where(valid, base, 0.) - target).abs().mean(-1)
            diagnostics["plan_joint_mae_gain_rad"] = base_error.sum() - mae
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
    if focus is not None:
        from .distill_fk import foot_loss

        before = batch["precontact"]
        feet, metrics = foot_loss(command, target, batch["valid"], batch["swing"], focus, precontact=before)
        total = total + feet
        stats.update(fk_loss=feet.detach(), precontact_count=before.sum(), prehard_count=batch["prehard"].sum(),
                     precontact_error=(error.abs().mean(-1) * before).sum(), **metrics)
    if delta_weight:
        diff = command.diff(dim=0) - target.diff(dim=0)
        diff = torch.where(batch["delta_pair"][..., None], diff, 0.)
        delta = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.05, reduction="none")
        delta = delta.mean(-1).sum() * delta_scale
        total = total + delta_weight * delta
        stats.update(delta_loss=delta.detach(), delta_mae_rad=diff.detach().abs().mean(-1).sum() * delta_scale)
    if heads is not None:
        predictions = heads(out["memory"], inputs["proprio"] * model.scale)
        cost, metrics = heads.loss_sums(predictions, batch, frame_scale)
        total = total + cost
        stats.update(metrics)
    if ppo is not None:
        cost, metrics = distill_ppo.loss_sums(model, out["mean"], batch, ppo)
        total = total + cost * ppo_scale
        stats.update({k: v * ppo_scale for k, v in metrics.items()})
    return total, dict(stats, loss=total.detach())


def update_student(model, optimizer, initial, batch, batch_envs=16, *, heads=None, swing_weight=1.,
                   delta_weight=0., ppo=None, precision_distill=False):
    """Preserve each lane's history. Accumulate one optimizer step per full epoch.

    motion[t] describes the displacement *into* observation t in the previous
    yaw frame, zero at episode start. done[t] resets memory after action t.
    PPO uses only autonomous samples. With none, keep one supervised update.
    """
    if batch_envs < 1:
        raise ValueError("batch_envs must be positive")
    shape = batch["valid"].shape
    if not math.isfinite(swing_weight) or swing_weight <= 0:
        raise ValueError("swing_weight must be positive and finite")
    if not math.isfinite(delta_weight) or delta_weight < 0:
        raise ValueError("delta_weight must be non-negative and finite")
    if precision_distill and ppo is not None:
        raise ValueError("Precision distillation is supervised only")
    if "swing" in batch or swing_weight != 1. or precision_distill:
        if ("swing" not in batch or batch["swing"].dtype != torch.bool
                or batch["swing"].shape != (*shape, 4)):
            raise ValueError("Expected a boolean swing mask per time, lane and leg")
    if (len(shape) != 2 or shape[1] != len(initial) or batch["valid"].dtype != torch.bool
            or batch["done"].shape != shape or batch["done"].dtype != torch.bool
            or batch["teacher"].shape != (*shape, 12) or batch["motion"].shape != (*shape, 3)):
        raise ValueError("Expected valid[T,N] bool, teacher[T,N,12] and motion[T,N,3]")
    if ppo is not None and not ppo.weight:
        ppo = None
    if "takeover" in batch or ppo is not None:
        if "takeover" not in batch or batch["takeover"].shape != shape or batch["takeover"].dtype != torch.bool:
            raise ValueError("Expected a boolean takeover mask per time and lane")
    optimizer.zero_grad(set_to_none=True)
    # One device-to-host copy for all recurrent boundaries and frame counts.
    flags = [batch["fresh"], batch["done"], batch["valid"]]
    if delta_weight:
        pair = batch["valid"][1:] & batch["valid"][:-1] & ~batch["done"][:-1]
        if "takeover" in batch:
            pair &= batch["takeover"][1:] == batch["takeover"][:-1]
        batch = dict(batch, delta_pair=pair)
        flags.append(F.pad(pair, (0, 0, 1, 0)))
    if ppo is not None:
        flags.append(batch["valid"] & ~batch["takeover"])
    fresh, done, valid, *counts = torch.stack(flags).cpu().numpy()
    samples = int(valid.sum())
    if not samples:
        return dict(valid_samples=0, student_updates=0)
    if precision_distill:
        batch = _precision_batch(batch, samples)
    pairs = int(counts[0].sum()) if delta_weight else 0
    autonomous = int(counts[-1].sum()) if ppo is not None else 0
    if autonomous:
        batch = dict(batch, **distill_ppo.prepare(model, batch, autonomous, ppo))
    # Only the final bootstrap is lane-major. It has already been consumed.
    data = {k: v.detach() for k, v in batch.items() if k != "bootstrap"}
    arrivals = fresh.sum(0)
    if "depth_frames" in batch and len(batch["depth_frames"]) < max(1, int(arrivals.max())):
        raise ValueError("ToF buffer does not contain every fresh frame")
    # Normalize each loss over the whole rollout, independently of splits
    # and of asynchronous camera arrival counts.
    frame_count = int((fresh & valid).sum())
    frame_scale = samples / max(frame_count, 1)
    chunks = []
    usable = valid.any(axis=0)
    for start in range(0, len(initial), batch_envs):
        rows = slice(start, start + batch_envs)
        if not usable[rows].any():
            continue
        # A quarantined lane may have corrupt sensor or memory tensors.
        # Drop it before the network: zero times NaN can poison a weight gradient.
        host = rows
        if not usable[rows].all():
            host = start + np.flatnonzero(usable[rows])
            rows = torch.as_tensor(host, device=initial.device)
        frames = max(1, int(arrivals[host].max()))
        cuts = (np.flatnonzero(done[:-1, host].any(axis=1)) + 1).tolist()
        chunks.append((rows, frames, cuts))

    applied = 0
    stopped = False
    for _ in range(ppo.epochs if autonomous else 1):
        optimizer.zero_grad(set_to_none=True)
        stats = {}
        for rows, frames, cuts in chunks:
            chunk = {key: value[:, rows] for key, value in data.items()}
            loss, metrics = _loss_sums(
                model, initial[rows], chunk, frames, cuts, heads, frame_scale, swing_weight,
                delta_weight=delta_weight, delta_scale=samples / max(pairs, 1),
                ppo=ppo if autonomous else None, ppo_scale=samples / max(autonomous, 1))
            (loss / samples).backward()
            for name, value in metrics.items():
                stats[name] = stats.get(name, 0.) + value
        result = _checked_gradients(optimizer, stats, ppo.max_grad_norm if autonomous else 1.)
        if autonomous and ppo.target_kl and result["ppo_approx_kl"] / samples > ppo.target_kl:
            optimizer.zero_grad(set_to_none=True)
            stopped = True
            break
        optimizer.step()
        applied += 1

    norm = result.pop("grad_norm")
    extra = {}
    if precision_distill:
        extra["precontact_steps"] = int(result.pop("precontact_count"))
        extra["prehard_steps"] = int(result.pop("prehard_count"))
        count = int(result.pop("fk_count"))
        extra["fk_xy_error_cm"] = result.pop("fk_xy_sum_cm") / count
        extra["fk_z_error_cm"] = result.pop("fk_z_sum_cm") / count
        for key, n, metric in (
            ("fk_swing_xy_sum_cm", result.pop("fk_swing_count"), "fk_swing_xy_error_cm"),
            ("fk_pre_xy_sum_cm", result.pop("fk_pre_count"), "fk_pre_xy_error_cm"),
            ("precontact_error", extra["precontact_steps"], "precontact_joint_mae_rad"),
        ):
            value = result.pop(key)
            if n:
                extra[metric] = value / n
    if delta_weight:
        extra["delta_pairs"] = pairs
    if ppo is not None:
        extra.update(ppo_samples=autonomous, ppo_epochs=applied if autonomous else 0, ppo_kl_stop=stopped)
    for name in ("swing", "stance", "teacher", "student"):
        if name + "_count" in result:
            count = int(result.pop(name + "_count"))
            error = result.pop(name + "_error")
            if count:
                extra[name + "_mae_rad"] = error / count
    if "foothold_count" in result:
        count = int(result.pop("foothold_count"))
        error = result.pop("foothold_error_cm")
        extra["foothold_labels"] = count
        if count:
            extra["foothold_plan_error_cm"] = error / count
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
                valid_samples=samples, student_updates=applied)


def _checked_gradients(optimizer, stats, max_norm):
    # Separate optimizer groups keep supervised odometry from rescaling the
    # action gradient. Check all groups and metrics before advancing Adam.
    norms = []
    for group in optimizer.param_groups:
        params = [p for p in group["params"] if p.grad is not None]
        if params:
            norms.append(torch.nn.utils.clip_grad_norm_(params, max_norm))
    stats["grad_norm"] = torch.stack(norms).norm()
    values = torch.stack(list(stats.values())).cpu().tolist()
    if not all(math.isfinite(x) for x in values):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite student loss, angle error or gradient")
    return dict(zip(stats, values))
