"""Optional on-policy objective for the Toy joint student.

The sampled action lives in normalized FMN coordinates, before the actuator
clamp. Teacher controls are demonstrations only, never policy samples.
"""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class PPOConfig:
    weight: float = .01
    std: float = .03
    epochs: int = 3
    clip: float = .2
    gamma: float = .99
    lam: float = .95
    value_weight: float = .5
    max_grad_norm: float = 1.
    target_kl: float = .02

    def __post_init__(self):
        for name in ("weight", "value_weight", "target_kl"):
            x = getattr(self, name)
            if not math.isfinite(x) or x < 0:
                raise ValueError(f"PPO {name} must be finite and non-negative")
        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("PPO epochs must be a positive integer")
        if not (0 < self.std < math.inf and 0 < self.max_grad_norm < math.inf):
            raise ValueError("PPO std and max_grad_norm must be positive and finite")
        if not (0 < self.clip < 1 and 0 <= self.gamma <= 1 and 0 <= self.lam <= 1):
            raise ValueError("Expected PPO clip in (0,1), gamma and lam in [0,1]")


def value(model, proprio, command):
    """Reuse FMN's critic layout while leaving all simulator-only channels empty."""
    blank = proprio.new_zeros(*proprio.shape[:-1], 84)
    return model.value(proprio, command, blank[..., :81], blank[..., 81:])


def _log_prob(mean, action, std):
    residual = (action - mean) / std
    return -.5 * residual.square().sum(-1) - mean.shape[-1] * (math.log(std) + .5 * math.log(2 * math.pi))


@torch.no_grad()
def sample_action(mean, std, generator=None):
    """Return the unsquashed draw and the matching joint log probability."""
    if not 0 < std < math.inf:
        raise ValueError("PPO std must be positive and finite")
    noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    action = mean + std * noise
    return action, _log_prob(mean, action, std)


@torch.no_grad()
def gae(reward, values, bootstrap, done, mask, gamma, lam):
    """Only a valid, nonterminal last tick can bootstrap across a collection cut.

    Treat invalid or teacher-controlled intervals as gaps. Mask before doing
    arithmetic so even NaN labels in a gap cannot affect a preceding return.
    """
    values = torch.where(mask, values, 0.)
    following = torch.cat((values[1:], bootstrap[None]))
    keep = mask & ~done
    delta = torch.where(mask, reward, 0.) + gamma * torch.where(keep, following, 0.) - values
    adv = torch.empty_like(delta)
    carry = torch.zeros_like(bootstrap)
    for t in reversed(range(len(delta))):
        carry = delta[t] + (gamma * lam) * torch.where(keep[t], carry, 0.)
        adv[t] = carry
    return adv, adv + values


@torch.no_grad()
def prepare(model, batch, count, config):
    """Compute old values, returns and masked normalization once, before Adam."""
    shape = batch["valid"].shape
    for name, expected in (("action", (*shape, 12)), ("logp", shape), ("reward", shape),
                           ("bootstrap", shape[1:])):
        if name not in batch or batch[name].shape != expected:
            raise ValueError(f"Expected PPO {name} with shape {tuple(expected)}")
    mask = batch["valid"] & ~batch["takeover"]
    old = value(model, batch["proprio"], batch["command"])
    adv, returns = gae(batch["reward"], old, batch["bootstrap"], batch["done"], mask,
                       config.gamma, config.lam)
    if count > 1:
        centered = torch.where(mask, adv - adv.sum() / count, 0.)
        std = (centered.square().sum() / count).sqrt().clamp_min(1e-6)
        adv = centered / std
    return dict(ppo_mask=mask, ppo_adv=adv, ppo_returns=returns)


def loss_sums(model, mean, batch, config):
    """Sum over this lane slice. The caller normalizes over all autonomous ticks."""
    mask = batch["ppo_mask"]
    action = torch.where(mask[..., None], batch["action"], 0.)
    new = _log_prob(torch.where(mask[..., None], mean, 0.), action, config.std)
    log_ratio = torch.where(mask, new - batch["logp"], 0.)
    ratio = log_ratio.exp()
    adv = batch["ppo_adv"]
    policy = -torch.minimum(ratio * adv, ratio.clamp(1 - config.clip, 1 + config.clip) * adv).sum()
    v = value(model, batch["proprio"], batch["command"])
    critic = .5 * torch.where(mask, v - batch["ppo_returns"], 0.).square().sum()
    with torch.no_grad():
        metrics = dict(ppo_policy_loss=policy.detach(), ppo_value_loss=critic.detach(),
                       ppo_approx_kl=(ratio - 1 - log_ratio).sum(),
                       ppo_clip_fraction=((ratio - 1).abs() > config.clip).float().sum(),
                       ppo_reward=torch.where(mask, batch["reward"], 0.).sum())
    return config.weight * policy + config.value_weight * critic, metrics
