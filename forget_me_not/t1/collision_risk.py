"""V6. Probabilities of planar footprint overlap and sub-centimetre clearance.

Only the training loss reads the geometry label. Scores are predicted before
writing the new token. The network never trains on its own past probabilities.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .foothold_memory import POINTS, WORDS
from .challenges import TOY_THRESHOLD

COLLISION_METADATA = dict(collision_probability=True, collision_loss_weight=.2,
                          collision_threshold_m=0., margin_threshold_m=.01, risk_version=1,
                          contact_horizon_ticks=10, contact_threshold_n=TOY_THRESHOLD, contact_loss_weight=.1)
RISK_DIM = POINTS * 2
EMBED = 64
VIEWS = 4


class RiskHead(nn.Module):
    """Learn the local risk pattern and a scene-dependent prior at 10 Hz.

    Channels are shared across the four windows. The global term is
    leg-specific and can distinguish front feet from elongated rear wheels.
    """
    def __init__(self, visual_dim, *, dynamic=False, first_risk_dim=0):
        super().__init__()
        if dynamic:
            # 4 centres + 2 x 5 wheel centres, then the signed evidence
            # along seven alternative tracks per passive wheel.
            visual_dim += 28 + 70
            self.sweep = nn.Sequential(nn.Linear(visual_dim, 96), nn.ELU(), nn.Linear(96, 14))
            nn.init.constant_(self.sweep[-1].bias, -3.)
        self.context = nn.Sequential(nn.Linear(visual_dim, 96), nn.ELU(), nn.Linear(96, POINTS*3))
        self.local = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ELU(),
                                   nn.Conv2d(16, 16, 3, padding=1), nn.ELU(),
                                   nn.Conv2d(16, 3, 1))
        # Current proprioception includes gait phase and the previous action.
        # This event depends on motion, unlike hypothetical ground placements.
        # V8 also outputs all four conditional first-hit scores in parallel.
        # A sampled innovation bin is a loss selector only, never an input.
        self.motion = nn.Sequential(nn.Linear(visual_dim + 44 + 5 + RISK_DIM, 96), nn.ELU(),
                                    nn.Linear(96, 4 + first_risk_dim))
        # Sparse-class initialization only. Train all three bins with ordinary
        # categorical likelihood, without class weighting or focal re-scaling.
        with torch.no_grad():
            nn.init.normal_(self.context[-1].weight, std=.01)
            self.context[-1].bias.zero_()
            nn.init.normal_(self.motion[-1].weight, std=.01)
            self.motion[-1].bias.fill_(-3.)
            self.local[-1].bias.copy_(torch.tensor([-3., -4., 0.]))

    def forward(self, visual, feet):
        shape = (*visual.shape[:-1], POINTS, 3)
        z = feet.reshape(-1, 1, 7, 7)
        cues = torch.cat((z.clamp_min(0.), (-z).clamp_min(0.), (z.abs() > .05).float()), 1)
        local = self.local(cues).movedim(1, -1).reshape(shape)
        return self.context(visual).reshape(shape) + local


@torch.no_grad()
def contact_targets(touch, done, fault):
    """Forecast the next ten applied actions, starting with the current one.

    No implicit zero padding at a rollout cut. Exclude windows that cross
    a physical reset or contain a numerical fault. Done on the final tick
    contributes its real contact. An ordinary waypoint switch is not done.
    """
    horizon = COLLISION_METADATA["contact_horizon_ticks"]
    targets = torch.zeros_like(touch, dtype=torch.bool)
    complete = torch.zeros_like(done, dtype=torch.bool)
    if len(touch) >= horizon:
        n = len(touch) - horizon + 1
        complete[:n] = ~(done.unfold(0, horizon, 1)[..., :-1].any(-1)
                          | fault.unfold(0, horizon, 1).any(-1))
        targets[:n] = touch.unfold(0, horizon, 1).any(-1) & complete[:n, :, None]
    return targets, complete


def contact_loss(logits, valid, targets):
    """Unweighted Bernoulli log loss. Empty trajectories contribute zero."""
    x = torch.where(valid[..., None], logits, 0.).float()
    y = torch.where(valid[..., None], targets.float(), 0.)
    nll = F.binary_cross_entropy_with_logits(x, y, reduction="none").mean(-1)
    return ((nll*valid).sum(-1)/valid.sum(-1).clamp_min(1)).mean()


def probabilities(logits):
    """Nested probabilities. Bin 0 overlaps, bin 1 nearly touches, bin 2 clears."""
    p = logits.float().softmax(-1)
    return torch.stack((p[..., 0], (p[..., 0] + p[..., 1]).clamp_max(1.)), -1)


def loss(logits, valid, labels):
    """Per-environment mean log loss over fresh frames and all candidates."""
    gap = labels.detach()
    outcome = (gap > COLLISION_METADATA["collision_threshold_m"]).long()
    outcome += (gap >= COLLISION_METADATA["margin_threshold_m"]).long()
    # Never let padding (including non-finite placeholder rows) affect gradients.
    live = valid[..., None, None]
    logp = torch.where(live, logits, 0.).float().log_softmax(-1)
    nll = -logp.gather(-1, outcome[..., None]).squeeze(-1)
    nll = nll.masked_fill(valid[..., None] & ~gap.isfinite(), float("nan"))
    frame = nll.mean(-1) * valid
    return (frame.sum(-1) / valid.sum(-1).clamp_min(1)).mean()


@torch.no_grad()
def store(patch, prob, measured, contact, centres=None, sweep=None):
    """Append 196 probability pairs, preserving the final V5 quality field.

    One exact FP32 word per cell packs two bytes plus 1 (predicted only)
    or 2 (also supported by signed sensor evidence). Zero means unwritten.
    """
    quantized = (prob.clamp(0., 1.) * 255.).round().int()
    evidence = 1 + (measured.abs() > .05).int()
    words = quantized[..., 0] | (quantized[..., 1] << 8) | (evidence << 16)
    # A contact forecast belongs to the historical motion, never shift
    # it into a different footprint or use it as a stationary terrain label.
    # Save the coordinates used on this frame alongside the probability.
    # The 14 swept risks travel with their token too. Like the four
    # contact forecasts, they are motion-dependent and never reprojected.
    if (centres is None) != (sweep is None):
        raise ValueError("A V7 slot requires both its query centres and swept risks")
    extra = () if centres is None else (sweep.flatten(1), centres.flatten(1))
    return torch.cat((patch[:, :WORDS], words.float(), contact, *extra, patch[:, -1:]), -1)


@torch.no_grad()
def recall(bank, rows, poses, valid, age, geometry):
    """Align old probabilities with the current 4 x 7 x 7 candidates.

    Each foot keeps its own footprint. Prefer overlapping recent patches,
    downweight unsupported predictions and abstain beyond two half-lives.
    Fuse correlated estimates by a normalized mean, never multiply odds.
    """
    anchor, offsets, _ = geometry
    x, y, yaw = poses.unbind(1)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    dx = anchor[..., 0:1] - x[:, None]
    dy = anchor[..., 1:2] - y[:, None]
    if anchor.ndim == 3:
        saved = bank[..., -9:-1]
        if rows is not None:
            saved = saved.index_select(0, rows)
        previous = saved.unflatten(-1, (4, 2)).transpose(1, 2)
    else:
        previous = anchor[:, None, :]
    ax = dx*c + dy*s - previous[..., 0]
    ay = -dx*s + dy*c - previous[..., 1]
    distance = torch.maximum(ax.abs(), ay.abs())
    compatible = distance < .16
    compatible[:, 2:] &= s.abs() < .259
    fresh = valid & (age > 0.) & (age <= 320.)
    weight = fresh * torch.exp2(-age/160.)
    priority = weight[:, None] * compatible * (1.-distance/.16).clamp_min(0.)
    selected, slot = priority.topk(VIEWS, dim=2)

    def take(a):
        return a.expand_as(ax).gather(2, slot)[..., None]

    co, sn = take(c), take(s)
    u, v = offsets.unbind(-1)
    ix = ((take(ax) + co*u + sn*v)*50.).round().long()+3
    iy = ((take(ay) + co*v - sn*u)*50.).round().long()+3
    inside = (ix >= 0) & (ix < 7) & (iy >= 0) & (iy < 7)
    leg = torch.arange(4, device=bank.device)[None, :, None, None]
    address = slot[..., None]*bank.shape[-1] + WORDS + leg*49 + (ix*7+iy).clamp(0, 48)
    flat = bank.flatten(1)
    idx = address.flatten(1)
    words = flat.gather(1, idx) if rows is None else flat[rows[:, None], idx]
    words = words.reshape_as(address).int()
    flag = words >> 16
    w = selected[..., None] * inside * (flag > 0) * torch.where(flag == 2, 1., .25)
    p = torch.stack((words & 255, (words >> 8) & 255), -1).float() / 255.
    mass = w.sum(2)[..., None]
    result = (p*w[..., None]).sum(2) / mass.clamp_min(1.e-8)
    return torch.where(mass > 0., result, -1.).reshape(len(poses), POINTS, 2)
