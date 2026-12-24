"""ToF evidence that follows the actor's own FMN slots and estimated pose tags.

A slot holds two signed 12x24 footprint maps in the heading frame at capture.
V6 also attaches actor-predicted risks. No simulator or critic input enters here.
"""
import torch
import torch.nn.functional as F

from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import pose_advance_torch

ANCHORS = ((.18, .16615), (.18, -.16615), (-.18, .134065), (-.18, -.134365))
POINTS = 4 * 7 * 7
CELLS = 12 * 24
# Pack three signed bytes (two's complement) in an exactly representable
# FP32 integer. This keeps one finite, resettable state and zero means unknown.
WORDS = 2 * CELLS // 3
WIDTH = WORDS + 1  # final scalar is the capture quality
VIEWS = 8
LAG_TICKS = 8  # 160 ms at 50 Hz, covering the 150 ms default timestamp gate


@torch.no_grad()
def advance_history(previous, step):
    """Old base poses in the current heading frame, age 1..8 control ticks.

    Zero-initialized rows repeat the reset pose before a full history exists.
    Rebuild this tiny window on every tick from the same odometry as FMN.
    """
    history = previous.view(len(previous), 3, LAG_TICKS)
    return pose_advance_torch(F.pad(history[:, :, :-1], (1, 0)), step).flatten(1)


def exposure_pose(history, age, rows=None):
    """Return the estimated exposure pose from the frame timestamp, not a simulator pose."""
    if rows is not None:
        history, age = history.index_select(0, rows), age.index_select(0, rows)
    if age.shape != (len(history),):
        raise ValueError("Expected one ToF age in control ticks per robot")
    poses = F.pad(history.view(len(history), 3, LAG_TICKS), (1, 0))
    ix = age.long().clamp(0, LAG_TICKS)[:, None, None]
    pose = poses.gather(2, ix.expand(-1, 3, 1)).squeeze(-1)
    # Custom hardware gates may accept older frames. Suppress foothold
    # evidence outside the available history instead of guessing a pose.
    return pose.masked_fill(((age < 0) | (age > LAG_TICKS))[:, None], float("nan"))


def candidates(device):
    anchor = torch.tensor(ANCHORS, device=device)
    dx = torch.arange(-3, 4, device=device) * .02
    return anchor, torch.cartesian_prod(dx, dx), torch.tensor([0, 0, CELLS, CELLS], device=device)


def encode(scores):
    """Keep grounding evidence. Prefer views with both footholds and obstacles."""
    flat = scores.reshape(len(scores), 2*CELLS)
    q = ((flat.clamp(-1., 1.) * 127.).round().int() & 255).reshape(len(flat), WORDS, 3)
    packed = (q[..., 0] + (q[..., 1] << 8) + (q[..., 2] << 16)).float()
    floor = flat.clamp_min(0.).mean(-1)
    risk = (-flat).clamp_min(0.).mean(-1)
    # Uniform open floor matters, but should not fill the bank at the
    # expense of rare safe alternatives directly beside a toy.
    obstacle = (12.*risk).clamp_max(1.)
    quality = (4.*floor).clamp_max(1.) * (.20 + .70*obstacle) + .10*obstacle
    return torch.cat((packed, quality[:, None]), -1)


def read_words(bank, rows, indices):
    """Sparse lookup without expanding all 200 history patches on the GPU."""
    address = (indices // 3).flatten(1)
    flat = bank.flatten(1)
    words = flat.gather(1, address) if rows is None else flat[rows[:, None], address]
    byte = (words.reshape_as(indices).int() >> (8*(indices % 3))) & 255
    return ((byte ^ 128) - 128).float() / 127.


def read(bank, rows, poses, reliability, geometry, *, tracks=None):
    """Inverse-transform the four 7x7 candidate sets into up to eight views each.

    Positive and negative observations remain separate until reduction.
    A confident measured obstacle vetoes an older positive observation.
    """
    anchor, offsets, channel = geometry
    x, y, yaw = poses.unbind(1)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    if tracks is not None:
        anchor = anchor[:, 2:]
        offsets = (tracks.flatten(2, 3) - anchor[:, :, None])[:, :, None]
        channel = channel[2:]
    dx = anchor[..., 0:1] - x[:, None]
    dy = anchor[..., 1:2] - y[:, None]
    ax, ay = dx*c + dy*s, -dx*s + dy*c
    # Include views that see only the edge of a rotated candidate set.
    possible = (ax > .47) & (ax < 1.13) & (ay.abs() < .57)
    # A passive wheel is elongated along X. Reuse its footprint only near
    # the recorded orientation (including reversing with the same axis).
    if tracks is None:
        possible[:, 2:] &= s.abs() < .259
    else:
        # The start of a turning or reversing track can be far from its centre.
        possible = (ax > .16) & (ax < 1.44) & (ay.abs() < .88) & (s.abs() < .259)
    priority = reliability[:, None] * possible * (1. - (ax-.76).abs()).clamp_min(0.)
    selected, slot = priority.topk(VIEWS, dim=-1)

    def take(a):
        return a.expand_as(ax).gather(2, slot)[..., None]

    co, sn = take(c), take(s)
    u, v = offsets.unbind(-1)
    ix = ((take(ax) + co*u + sn*v - .56) * 25.).floor().long()
    iy = ((take(ay) + co*v - sn*u + .48) * 25.).floor().long()
    valid = (selected[..., None] > 0.) & (ix >= 0) & (ix < 12) & (iy >= 0) & (iy < 24)
    cell = channel[None, :, None, None] + (ix*24 + iy).clamp(0, CELLS-1)
    scores = read_words(bank, rows, slot[..., None]*(bank.shape[-1]*3) + cell)
    evidence = scores * take(reliability[:, None]) * valid
    support = evidence.amax(2).clamp_min(0.)
    risk = -evidence.amin(2).clamp_max(0.)
    return torch.where(risk >= .20, -risk, support - risk).flatten(1)


def retention(quality, poses, valid, age, long):
    """Rank the outgoing FIFO frame against the 160 old keys, never modify attention."""
    x, y, yaw = poses[..., :long+1].unbind(1)
    # Avoid spending multiple promotions on near-identical views when a
    # recent long-term entry already preserves comparable evidence.
    nearby = ((x[:, :-1]-x[:, -1:]).square() + (y[:, :-1]-y[:, -1:]).square() < .08**2)
    similar = nearby & ((yaw[:, :-1]-yaw[:, -1:]).cos() > .985) & valid[:, :long]
    quality = quality[:, :long+1] * torch.exp2(-age[:, :long+1]/200.)
    covered = (quality[:, :-1] * similar).amax(1)
    incoming = (quality[:, -1] - .85*covered).clamp_min(0.)
    return .45 * torch.cat((quality[:, :-1], incoming[:, None]), 1)


@torch.no_grad()
def lookup(actor, memory, bank, step, rows, geometry, *, risk=False, tracks=None):
    """Read prior slots only, advancing their pose exactly once for this query."""
    flags = memory[:, actor.cache_state_dim-actor.memory_length:actor.cache_state_dim]
    _, n, tau, _ = actor._split_selection(memory)
    pose = actor._split_pose(memory)
    quality = bank[..., -1]
    if rows is not None:
        flags, n, tau, pose, quality, step = (v.index_select(0, rows) for v in (flags, n, tau, pose, quality, step))
    poses = pose_advance_torch(pose, step)
    valid = flags > .5
    age = (n[:, None]+1.-tau).clamp_min(0.)
    reliability = (valid & (quality > 0.)) * torch.exp2(-age/160.)
    result = (read(bank, rows, poses, reliability, geometry),
              retention(quality, poses, valid, age, actor.long_term_length))
    if risk or tracks is not None:
        from .collision_risk import recall
        # V8 needs the measured wheel samples, but has no forecast fields in a slot.
        prior = recall(bank, rows, poses, valid, age, geometry) if risk else None
        if tracks is not None:
            return (*result, prior, read(bank, rows, poses, reliability, geometry, tracks=tracks))
        return (*result, prior)
    return result


@torch.no_grad()
def advance(bank, ids, long, chosen, captured):
    """Mirror the exact FMN promotion and FIFO shift, including rejected entries."""
    # No GPU -> CPU query or copy of all long-term entries. On rejection
    # use the outgoing FIFO slot as scratch before shifting it away.
    dest = torch.where(chosen, torch.arange(long, device=bank.device), long).amin(1)
    if isinstance(ids, slice):
        ids = torch.arange(len(bank), device=bank.device)[ids]
    recent = bank[ids, long:]
    bank[ids, dest] = recent[:, 0]
    bank[ids, long:-1] = recent[:, 1:]
    bank[ids, -1] = captured


def best(scores):
    """Choose the closest maximum to the anchor, resolving further ties by dx, dy."""
    peak = scores.amax(-1)
    i = torch.arange(49, device=scores.device)
    distance = (i//7-3).square() + (i%7-3).square()
    ix = torch.where(scores == peak[..., None], distance, 100).argmin(-1)
    return peak, ix


@torch.no_grad()
def diagnostics(scores, valid, labels):
    """Post-rollout only. Score memory against independently measured footprint clearance."""
    observed = valid[..., None]
    safe = labels >= .01
    suggested = (scores > .25) & observed
    known = (scores.abs() > .05) & observed
    # At most one recommendation per leg and frame. A limb may abstain.
    top, where = best(scores.unflatten(-1, (4, 49)))
    chosen = safe.unflatten(-1, (4, 49)).gather(-1, where[..., None]).squeeze(-1)
    recommend = (top > .25) & observed
    risk = ~safe & observed
    counts = dict(foothold_queries=valid.sum()*POINTS, foothold_known=known.sum(),
                  foothold_proposals=suggested.sum(), foothold_correct=(suggested & safe).sum(),
                  foothold_recommendations=recommend.sum(), foothold_hits=(recommend & chosen).sum(),
                  foothold_risks=risk.sum(), foothold_detected=(risk & (scores < -.20)).sum())
    for key, hits, total in RATIOS:
        counts[key] = counts[hits] / counts[total].clamp_min(1)
    return counts


RATIOS = (("foothold_known_rate", "foothold_known", "foothold_queries"),
          ("foothold_precision", "foothold_correct", "foothold_proposals"),
          ("foothold_top1", "foothold_hits", "foothold_recommendations"),
          ("foothold_risk_recall", "foothold_detected", "foothold_risks"))
