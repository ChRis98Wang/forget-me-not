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
