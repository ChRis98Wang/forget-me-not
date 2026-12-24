"""V6 probability diagnostics at camera rate, reduced on the rollout device.

Score hypothetical placements separately from actual per-limb contact windows.
"""
import torch

from .collision_risk import COLLISION_METADATA


def _channel(key, p, live, target, total):
    """Binary probabilities on a shared cohort. The dashboard pools raw counts."""
    p = torch.where(live, p.clamp_max(1.), 0.)
    event = live & target
    err = p - event.float()
    called = p >= .5
    positives, predicted, tp = event.sum(), called.sum(), (called & event).sum()
    denom = total.clamp_min(1)
    result = {key + "_brier": err.square().sum() / denom,
              key + "_mean_prob": p.sum() / denom,
              key + "_prevalence": positives / denom,
              key + "_tp": tp, key + "_predicted": predicted, key + "_positives": positives,
              key + "_precision": tp / predicted.clamp_min(1),
              key + "_recall": tp / positives.clamp_min(1)}
    if key == "collision":
        # ECE = sum_b |sum_{i in b}(p_i - y_i)| / N. Preserve the signed
        # residual sums to pool windows exactly, even across sign changes.
        # Scatter per frame to avoid one global hot bin on sparse terrain.
        index = (p.flatten(0, 1)*10).long().clamp_max_(9)
        sums = p.new_zeros((len(index), 10))
        bins = sums.scatter_add_(1, index, err.flatten(0, 1)).sum(0)
        result["collision_ece"] = bins.abs().sum() / denom
        result.update({f"collision_bin{i}": v for i, v in enumerate(bins.unbind())})
    return result


@torch.no_grad()
def diagnostics(prob, valid, labels):
    """Pool [environment, frame, candidate, 2] predictions over fresh frames.

    The channels are P(clearance <= 0) and P(clearance < 0.01 m). Padding
    and unusable candidates count toward neither the rates nor calibration.
    """
    if (labels.ndim != 3 or prob.shape != (*labels.shape, 2)
            or valid.shape != labels.shape[:2] or valid.dtype != torch.bool):
        raise ValueError("Expected aligned risk probabilities, frame mask and clearance labels")
    overlap, margin = prob.float().unbind(-1)
    # Allow FP32 roundoff when summing two softmax classes. Comparisons also
    # reject NaNs and ensure both channels share exactly the same candidates.
    live = (valid[..., None] & labels.isfinite() & (overlap >= 0.)
            & (overlap <= margin) & (margin <= 1. + 1.e-6))
    total = live.sum()
    result = dict(collision_candidates=total, collision_invalid=valid.sum()*labels.shape[-1]-total)
    result.update(_channel("collision", overlap, live, labels <= COLLISION_METADATA["collision_threshold_m"], total))
    result.update(_channel("margin", margin, live, labels < COLLISION_METADATA["margin_threshold_m"], total))
    return result


@torch.no_grad()
def contact_diagnostics(prob, valid, target):
    """Score one 200 ms toy-contact forecast per limb and complete observation.

    The caller masks truncated windows and resets. Repeated contacts within
    one window are a single binary target for that limb.
    """
    if (prob.ndim != 3 or prob.shape[-1] != 4 or target.shape != prob.shape or valid.shape != prob.shape[:2]
            or target.dtype != torch.bool or valid.dtype != torch.bool):
        raise ValueError("Expected four aligned contact probabilities, binary targets and a frame mask")
    p = prob.float()
    live = valid[..., None] & (p >= 0.) & (p <= 1.)
    total = live.sum()
    result = dict(contact200_candidates=total, contact200_invalid=valid.sum()*4-total)
    result.update(_channel("contact200", p, live, target, total))
    return result


@torch.no_grad()
def dynamic_diagnostics(batch, schedule, fixed):
    """Compare V7 and fixed query coverage on the same actual contacts.

    Query before action t, score the post-action sites at t+4..t+8
    (100..180 ms). Exclude goal switches, faults and reset boundaries.
    """
    idx = schedule.frame_t, schedule.rows
    gaps = batch["sweep_clearance"][idx]
    target = gaps < .01
    p = batch["sweep_frames"].transpose(0, 1)
    live = schedule.valid[..., None] & (p >= 0.) & (p <= 1.) & gaps.isfinite()
    total = live.sum()
    out = _channel("wheel_sweep", p, live, target, total)
    out.update(wheel_sweep_queries=total, wheel_sweep_candidates=total,
               wheel_sweep_invalid=schedule.valid.sum()*14-total)
    tracks = batch["track_frames"].transpose(0, 1)
    centres = tracks[..., :8].unflatten(-1, (4, 2))
    path = tracks[..., 8:28].unflatten(-1, (2, 5, 2))
    t = schedule.frame_t
    n = len(batch["done"])
    end = t[..., None] + torch.arange(4, 9, device=t.device)
    rows = schedule.rows[..., None]
    sample = end.clamp_max(n-1)
    boundary = batch["segment_done"] | batch["done"] | batch["numeric_reset"]
    before = boundary.long().cumsum(0) - boundary.long()
    # Forecast before action t, first contact during actions t+5..t+9.
    # Attribute the warning to the same limb and segment only. A sustained
    # touch cannot add any further positives within this leg.
    when = (end + 1).clamp_max(n-1)
    eligible = (schedule.valid[..., None] & (end+1 < n)
                & (before[when, rows] == before[idx][..., None]) & ~batch["numeric_reset"][when, rows])
    first = (batch["first_limb_touch"][when, rows] & eligible[..., None]).any(-2)
    warned = batch["contact_frames"].transpose(0, 1) >= .5
    out.update(first_warning_events=first.sum(), first_warning_hits=(warned & first).sum())
    valid = (schedule.valid[..., None] & (end < n)
             & (before[sample, rows] == before[idx][..., None]) & ~batch["numeric_reset"][sample, rows])
    support = batch["query_support"][sample, rows] & valid[..., None]
    pose = batch["pose"][idx]
    xy = batch["query_actual_xy"][sample, rows] - pose[..., None, None, :2]
    angle = pose[..., 3, None, None]
    c, s = angle.cos(), angle.sin()
    x, y = xy.unbind(-1)
    local = torch.stack((c*x+s*y, -s*x+c*y), -1)
    inside = (local - centres[..., None, :, :]).abs().amax(-1) <= .06
    baseline = (local - fixed).abs().amax(-1) <= .06
    returning = batch["query_return"][idx][..., None, None]
    for direction, mask in (("out", ~returning), ("back", returning)):
        for part, limbs in (("front", slice(0, 2)), ("rear", slice(2, 4))):
            prefix = "grid_" + direction + "_" + part
            cohort = support[..., limbs] & mask
            out[prefix+"_samples"] = cohort.sum()
            out[prefix+"_hits"] = (inside[..., limbs] & cohort).sum()
            out[prefix+"_fixed"] = (baseline[..., limbs] & cohort).sum()
    # Linear interpolation at 100,120,140,160,180 ms between forecast knots.
    time = torch.arange(5, device=t.device)*.4 + 2.
    knots = time.long()
    path = path.transpose(-3, -2)
    estimate = torch.lerp(path[..., knots, :, :], path[..., knots+1, :, :], (time-knots)[:, None, None])
    within = (local[..., 2:, :] - estimate).abs().amax(-1) <= .06
    out["grid_wheel_path_hits"] = (within & support[..., 2:]).sum()
    return out
