"""Recurrent PPO on CPU MuJoCo with the upstream Forget-Me-Not Torch actor."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Normal

from .env import T1Env
from .policy import T1Policy


def stack_obs(rows, device):
    return {k: torch.as_tensor(np.stack([o[k] for o in rows]), device=device) for k in rows[0]}


def _value(model, obs):
    return model.value(obs["proprio"], obs["command"], obs["height"], obs["velocity"])


def _act(model, obs, state, choice=None):
    return model.act(obs["proprio"], obs["command"], obs["depth"], obs["fresh"],
                     state, replay_choice=choice)


def _distribution(model, mean):
    return Normal(mean, model.log_std.clamp(-5., -.5).exp())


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


@dataclass
class Stream:
    envs: list
    obs: dict
    state: torch.Tensor
    prior_pose: torch.Tensor

    @classmethod
    def start(cls, model, count, env_cfg, seed):
        envs = [T1Env(**env_cfg, seed=seed + i) for i in range(count)]
        state = model.initial(count)
        obs = stack_obs([e.reset() for e in envs], state.device)
        return cls(envs, obs, state, obs["pose"])


@torch.no_grad()
def collect(model, stream, steps):
    initial = stream.state.detach()
    data = []
    device = initial.device
    for _ in range(steps):
        obs = stream.obs
        mean, new_state, aux = _act(model, obs, stream.state)
        dist = _distribution(model, mean)
        raw = dist.sample()
        # Store the pre-clipping Gaussian variable for likelihood ratios.
        result = [env.step(a) for env, a in zip(stream.envs, raw.clamp(-1, 1).cpu().numpy())]
        rows, rewards, terms, timeouts, infos = zip(*result)
        terminated = torch.tensor(terms, device=device)
        done = terminated | torch.tensor(timeouts, device=device)
        final = stack_obs(rows, device)
        bootstrap = _value(model, final).masked_fill(terminated, 0.)
        data.append(dict(**obs, raw=raw, choice=aux["choice"], old_logp=dist.log_prob(raw).sum(-1),
                         value=_value(model, obs), bootstrap=bootstrap, done=done,
                         target_step=_local_step(stream.prior_pose, obs["pose"]),
                         reward=torch.tensor(rewards, device=device, dtype=torch.float32),
                         **{k: torch.tensor([info[k] for info in infos], device=device)
                            for k in ("fall", "success", "gait_match")}))
        if any(terms) or any(timeouts):
            final = stack_obs([env.reset() if t or u else row for env, t, u, row in
                               zip(stream.envs, terms, timeouts, rows)], device)
        stream.state = new_state.masked_fill(done[:, None], 0.)
        stream.prior_pose = torch.where(done[:, None], final["pose"], obs["pose"])
        stream.obs = final
    batch = {k: torch.stack([row[k] for row in data]) for k in data[0]}
    gae = advantages(batch["reward"], batch["value"], batch["bootstrap"], batch["done"])
    batch["returns"] = gae + batch["value"]
    batch["adv"] = (gae - gae.mean()) / gae.std(unbiased=False).clamp_min(1e-6)
    return initial, batch


def replay(model, initial, batch):
    """Unroll each environment in order. Keep pre-rollout history as constant keys."""
    state = initial.detach()
    records = []
    for i, done in enumerate(batch["done"]):
        obs = {key: batch[key][i] for key in ("proprio", "command", "depth", "fresh")}
        mean, state, aux = _act(model, obs, state, batch["choice"][i])
        records.append(dict(mean=mean, **aux))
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


def update(model, optimizer, initial, batch, epochs):
    for epoch in range(epochs):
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
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Clip optimizer groups separately, keeping the supervised GRU independent.
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1., error_if_nonfinite=True)
        optimizer.step()
    return {k: float(x.detach()) for k, x in dict(
        loss=loss, policy=policy, critic=critic, height_loss=height, velocity_loss=velocity,
        odometer_loss=odo, standing_loss=stationary, approx_kl=(ratio-1-logratio).mean(),
        reward=batch["reward"].mean(), gait_match=batch["gait_match"].float().mean(),
        episodes=batch["done"].sum(), successes=batch["success"].sum(), falls=batch["fall"].sum(),
        camera_frames=batch["fresh"].sum()).items()}


def make_optimizer(model, lr):
    groups = {"actor": [], "critic": [], "odo": []}
    for name, param in model.named_parameters():
        key = "critic" if name.startswith("critic.") else "odo" if name.startswith("actor.odo_") else "actor"
        groups[key].append(param)
    return torch.optim.Adam([{"params": params} for params in groups.values()], lr=lr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=["small", "paper"])
    p.add_argument("--terrain", choices=["flat", "stones"])
    p.add_argument("--approach-m", type=float, help="Extra runway before stones, default 0.30 m")
    p.add_argument("--difficulty", type=float, help="Stone difficulty 0..1, default 1")
    p.add_argument("--wait-s", type=float)
    p.add_argument("--frequency", type=float)
    p.add_argument("--duty", type=float)
    p.add_argument("--speed", type=float)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--iterations", type=int, default=10, help="Additional PPO iterations")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", help="Network device only. MuJoCo runs on CPU.")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("runs/t1"))
    p.add_argument("--resume", type=Path, help="Continue weights/optimizer; start new episodes")
    p.add_argument("--save-every", type=int, default=10)
    args = p.parse_args()
    if min(args.num_envs, args.iterations, args.epochs, args.threads, args.save_every) < 1 or args.steps < 5:
        p.error("Use positive counts and at least 5 steps per rollout")
    if not 0 < args.lr < 1:
        p.error("Expected a learning rate between zero and one")
    torch.set_num_threads(args.threads)
    ckpt = torch.load(args.resume, weights_only=True, map_location="cpu") if args.resume else {}
    start = ckpt.get("iteration", 0)
    torch.manual_seed(args.seed + start)
    profile = args.profile or ckpt.get("profile", "small")
    env = dict(terrain="flat", wait_s=1., frequency=1.65, duty=.60, speed=.2, difficulty=1., approach_m=.30)
    env.update(ckpt.get("env", {}))
    env.update({k: getattr(args, k) for k in env if getattr(args, k) is not None})
    model = T1Policy(profile).to(args.device)
    optimizer = make_optimizer(model, args.lr)
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    stream = Stream.start(model, args.num_envs, env, args.seed + start * args.num_envs)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "latest.pt").exists() and (
        not args.resume or args.resume.resolve() != (args.out / "latest.pt").resolve()
    ):
        p.error("Output already contains latest.pt. Use --resume on it or a new --out directory")
    opts = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    opts.update(env, profile=profile, start=start)
    (args.out / f"config_{start}.json").write_text(json.dumps(opts, indent=2) + "\n")
    for iteration in range(start+1, start + args.iterations+1):
        initial, batch = collect(model, stream, args.steps)
        metrics = update(model, optimizer, initial, batch, args.epochs)
        line = json.dumps(dict(iteration=iteration, **metrics), allow_nan=False)
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a") as f:
            print(line, file=f)
        if iteration % args.save_every == 0 or iteration == start + args.iterations:
            tmp = args.out / "latest.pt.tmp"
            torch.save(dict(iteration=iteration, profile=profile, env=env,
                            model=model.state_dict(), optimizer=optimizer.state_dict()), tmp)
            tmp.replace(args.out / "latest.pt")


if __name__ == "__main__":
    main()
