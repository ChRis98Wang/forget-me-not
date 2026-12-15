"""Recurrent PPO on CPU MuJoCo with the upstream Forget-Me-Not Torch actor."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Normal

from .curriculum import EpisodeTracker
from .vector import VectorEnv


def stack_obs(rows, device):
    return {k: torch.as_tensor(np.stack([o[k] for o in rows]), device=device) for k in rows[0]}


def _value(model, obs):
    return model.value(obs["proprio"], obs["command"], obs["height"], obs["velocity"])


def _act(model, obs, state, choice=None, fresh_ids=None):
    return model.act(obs["proprio"], obs["command"], obs["depth"], obs["fresh"],
                     state, replay_choice=choice, fresh_ids=fresh_ids)


def _distribution(model, mean):
    return Normal(mean, model.log_std.clamp(-5., -.5).exp(), validate_args=False)


def _local_step(old, new):
    """SE(2) displacement from the previous measurement, in its yaw frame."""
    dx, dy, _, angle = (new - old).unbind(-1)
    c, s = old[..., 3].cos(), old[..., 3].sin()
    return torch.stack((c * dx + s * dy, c * dy - s * dx,
                        torch.atan2(angle.sin(), angle.cos())), -1)


def advantages(reward, value, bootstrap, done, gamma=.99, lam=.95):
    """Bootstrap a timeout once, then stop GAE across either kind of reset."""
    delta = reward + gamma * bootstrap - value
    gae = torch.zeros_like(reward)
    carry = 0.
    for i in reversed(range(len(delta))):
        carry = delta[i] + gamma * lam * (~done[i]) * carry
        gae[i] = carry
    return gae


def _device_obs(rows, device):
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in rows.items()}


@dataclass
class Stream:
    envs: VectorEnv
    obs: dict
    state: torch.Tensor
    prior_pose: torch.Tensor
    fresh_ids: list
    tracker: EpisodeTracker

    @classmethod
    def start(cls, model, count, env_cfg, seed, workers=0, course=None):
        envs = VectorEnv(count, dict(env_cfg), seed, workers)
        try:
            state = model.initial(count)
            obs = _device_obs(envs.reset(), state.device)
            return cls(envs, obs, state, obs["pose"], list(range(count)),
                       EpisodeTracker(count, env_cfg, course))
        except BaseException:
            envs.close()
            raise


@torch.no_grad()
def collect(model, stream, steps):
    initial = stream.state.detach()
    data, time_limits = [], []
    device = initial.device
    for tick in range(steps):
        obs = stream.obs
        mean, new_state, aux = _act(model, obs, stream.state, fresh_ids=stream.fresh_ids)
        dist = _distribution(model, mean)
        raw = dist.sample()
        # Keep the pre-clipping Gaussian variable for likelihood ratios.
        rows, rewards, terms, timeouts, infos = stream.envs.step(raw.clamp(-1, 1).cpu().numpy())
        done = terms | timeouts
        stream.tracker.step(rewards, done, infos)
        if timeouts.any():
            # The reset observation is not a valid bootstrap for the expired episode.
            terminal_rows = {k: rows[k][timeouts] for k in ("proprio", "command", "velocity", "height")}
            time_limits.append((tick, np.flatnonzero(timeouts), _value(model, _device_obs(terminal_rows, device))))
        if done.any():
            reset = stream.envs.reset_done(done, dict(stream.tracker.config))
            for key in rows:
                rows[key][done] = reset[key]
        mask = torch.from_numpy(done).to(device, non_blocking=True)
        data.append(dict(**obs, raw=raw, choice=aux["choice"], old_logp=dist.log_prob(raw).sum(-1),
                         done=mask, target_step=_local_step(stream.prior_pose, obs["pose"]),
                         reward=rewards, timeout=timeouts,
                         **{k: [info[k] for info in infos] for k in ("fall", "outside", "success", "gait_match")}))
        stream.obs = _device_obs(rows, device)
        stream.fresh_ids = np.flatnonzero(rows["fresh"]).tolist()
        if done.any():
            stream.state = new_state.masked_fill(mask[:, None], 0.)
            stream.prior_pose = torch.where(mask[:, None], stream.obs["pose"], obs["pose"])
        else:
            stream.state, stream.prior_pose = new_state, obs["pose"]
    batch = {}
    for key, first in data[0].items():
        values = [row[key] for row in data]
        batch[key] = (torch.stack(values) if isinstance(first, torch.Tensor)
                      else torch.from_numpy(np.asarray(values)).to(device, non_blocking=True))
    # The critic is feed-forward. Evaluate the entire sequence in one pass.
    batch["value"] = _value(model, batch)
    bootstrap = torch.cat((batch["value"][1:], _value(model, stream.obs)[None]))
    bootstrap.masked_fill_(batch["done"], 0.)
    for tick, ids, values in time_limits:
        bootstrap[tick, ids] = values
    batch["bootstrap"] = bootstrap
    gae = advantages(batch["reward"], batch["value"], bootstrap, batch["done"])
    batch["returns"] = gae + batch["value"]
    batch["adv"] = (gae - gae.mean()) / gae.std(unbiased=False).clamp_min(1e-6)
    return initial, batch


def replay(model, initial, batch):
    """Unroll each environment in order. Keep pre-rollout history as constant keys."""
    state = initial.detach()
    records = []
    arrivals, resets = torch.stack((batch["fresh"], batch["done"])).cpu().numpy()
    for i, done in enumerate(batch["done"]):
        obs = {key: batch[key][i] for key in ("proprio", "command", "depth", "fresh")}
        mean, state, aux = _act(model, obs, state, batch["choice"][i],
                                 np.flatnonzero(arrivals[i]).tolist())
        records.append(dict(mean=mean, **aux))
        if resets[i].any():
            state = state.masked_fill(done[:, None], 0.)
    return {k: torch.stack([r[k] for r in records]) for k in records[0]}


def _integrate(pose, step):
    c, s = pose[:, 2].cos(), pose[:, 2].sin()
    dx, dy, da = step.unbind(-1)
    return pose + torch.stack((dx*c - dy*s, dx*s + dy*c, da), -1)


def odometer_loss(prediction, target, done):
    # Re-anchor each replay segment. Pose integration uses each path's own heading.
    delta = ((prediction - target) / .01).square().mean()
    q = p = torch.zeros_like(target[0])
    errors = []
    for estimate, label, reset in zip(prediction, target, done):
        p, q = _integrate(p, estimate), _integrate(q, label)
        errors.append(p - q)
        p, q = p * ~reset[:, None], q * ~reset[:, None]
    return delta + 10 * torch.stack(errors).square().mean()


def _loss(model, initial, batch):
    out = replay(model, initial, batch)
    dist = _distribution(model, out["mean"])
    logratio = dist.log_prob(batch["raw"]).sum(-1) - batch["old_logp"]
    ratio = logratio.exp()
    adv = batch["adv"]
    policy = -torch.minimum(ratio * adv, ratio.clamp(.9, 1.1) * adv).mean()
    critic = .5 * F.mse_loss(_value(model, batch), batch["returns"])
    height = F.smooth_l1_loss(out["height"], batch["height"], beta=.05)
    velocity = F.mse_loss(out["velocity"], batch["velocity"][..., :2])
    still = (batch["velocity"][..., :2].norm(dim=-1) < .05).float()
    stationary = F.binary_cross_entropy_with_logits(out["stationary"], still)
    odo = odometer_loss(out["step"], batch["target_step"], batch["done"])
    entropy = dist.entropy().sum(-1).mean()
    loss = policy + critic + 2 * height + velocity + .1 * stationary + odo - .002 * entropy
    stats = dict(loss=loss, policy=policy, critic=critic, height_loss=height, velocity_loss=velocity,
                 odometer_loss=odo, standing_loss=stationary, approx_kl=(ratio-1-logratio).mean(),
                 clip_fraction=((ratio - 1).abs() > .1).float().mean(), entropy=entropy)
    return loss, {k: v.detach() for k, v in stats.items()}


def update(model, optimizer, initial, batch, epochs, batch_envs=None):
    """Accumulate across environment slices. Never split a recurrent time axis."""
    count = len(initial)
    width = batch_envs or count
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        stats = {}
        for lo in range(0, count, width):
            part = slice(lo, lo + width)
            weight = min(width, count - lo) / count
            loss, metrics = _loss(model, initial[part], {k: v[:, part] for k, v in batch.items()})
            (weight * loss).backward()
            for key, value in metrics.items():
                stats[key] = stats.get(key, 0.) + weight * value
        # Clip optimizer groups separately, keeping the supervised GRU independent.
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1., error_if_nonfinite=True)
        optimizer.step()
    stats.update(reward=batch["reward"].mean(), gait_match=batch["gait_match"].float().mean(),
                 episodes=batch["done"].sum(), successes=batch["success"].sum(), falls=batch["fall"].sum(),
                 outside=batch["outside"].sum(), timeouts=batch["timeout"].sum(),
                 camera_frames=batch["fresh"].sum())
    return dict(zip(stats, torch.stack([v.float() for v in stats.values()]).cpu().tolist()))


def make_optimizer(model, lr):
    groups = {"actor": [], "critic": [], "odo": []}
    for name, param in model.named_parameters():
        key = "critic" if name.startswith("critic.") else "odo" if name.startswith("actor.odo_") else "actor"
        groups[key].append(param)
    return torch.optim.Adam([{"params": params} for params in groups.values()], lr=lr)


if __name__ == "__main__":
    from .runner import main
    main()
