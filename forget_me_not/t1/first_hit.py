"""V8 supervised risk of a first toy impact anywhere on the robot.

At each fresh frame the four outputs correspond to the signs of the two
front hip-roll innovations of this tick's diagonal Gaussian. The random
assignment is already part of PPO; no perturbation is added to the robot.
Only the sampled branch has a factual label. This estimates an intent-to-
treat contrast under the current policy (including clipping and delays),
not the effect of setting an arbitrary Cartesian touchdown position.
"""
import torch
from torch.nn import functional as F

from .collision_risk import COLLISION_METADATA
from .risk_metrics import _channel


def assignment(raw, rollout_mean):
    # FL, FR are motors 0 and 3. Fix the assignment relative to the
    # collecting policy, never to a later PPO replay of that policy.
    positive = raw[..., :6:3] >= rollout_mean
    return 2 * positive[..., 0].long() + positive[..., 1]


@torch.no_grad()
def targets(clean, first, end, fault):
    """Predict a first hit by min(10 ticks, segment end), including this action.

    Use only starts with 10 recorded ticks even if a positive is already
    visible in a truncated tail. This keeps censoring independent of outcome.
    """
    horizon = COLLISION_METADATA["contact_horizon_ticks"]
    target, valid = torch.zeros_like(clean), torch.zeros_like(clean)
    if len(clean) >= horizon:
        n = len(clean) - horizon + 1
        # A first hit on the segment terminal step still counts.
        stop = end.unfold(0, horizon, 1)
        include = (stop.long().cumsum(-1) - stop.long()) == 0
        valid[:n] = clean[:n] & ~(include & fault.unfold(0, horizon, 1)).any(-1)
        target[:n] = valid[:n] & (include & first.unfold(0, horizon, 1)).any(-1)
    return target, valid


def _sampled(values, batch, idx):
    return values.gather(-1, batch["first_bin"][idx][..., None]).squeeze(-1)


def loss(logits, batch, schedule):
    idx = schedule.frame_t, schedule.rows
    valid = schedule.valid & batch["first_valid"][idx]
    scores = _sampled(logits, batch, idx).masked_fill(~valid, 0.)
    truth = batch["first_target"][idx]
    ce = F.binary_cross_entropy_with_logits(scores.float(), truth.float(), reduction="none")
    # A hit makes later frames ineligible. Normalizing each lane by the
    # remaining clean starts would overweight early hits. Use fixed nominal
    # ToF opportunities per lane (10 Hz camera at 50 Hz control) instead.
    starts = len(batch["first_valid"]) - COLLISION_METADATA["contact_horizon_ticks"] + 1
    return ce.masked_fill(~valid, 0.).sum(-1).mean() / max(1., starts / 5.)


@torch.no_grad()
def diagnostics(batch, schedule):
    idx = schedule.frame_t, schedule.rows
    prob = batch["first_frames"].transpose(0, 1).float()
    factual = _sampled(prob, batch, idx)
    truth = batch["first_target"][idx]
    valid = schedule.valid & batch["first_valid"][idx]
    live = valid & ((prob >= 0.) & (prob <= 1.)).all(-1)
    total = live.sum()
    result = _channel("first200", factual, live, truth, total)
    # Compare against the same network marginalizing over the four
    # equiprobable assignments. Negative gain means no evidence of value
    # from conditioning on this particular one-tick intervention.
    pooled = torch.where(live, (prob.mean(-1) - truth.float()).square(), 0.).sum()
    result.update(first200_candidates=total, first200_invalid=valid.sum()-total,
                  first200_pooled_brier=pooled/total.clamp_min(1),
                  first200_action_gain=pooled/total.clamp_min(1)-result["first200_brier"])
    for k in range(4):
        selected = live & (batch["first_bin"][idx] == k)
        result[f"first200_bin{k}_n"] = selected.sum()
        result[f"first200_bin{k}_hits"] = (selected & truth).sum()
    return result
