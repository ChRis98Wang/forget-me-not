"""Time real packed toy PPO updates on seeded synthetic data, without a simulator.

    python tools/t1_fmn_bench.py --device cuda --batch-envs 8 16 32

Each width uses the same network, observations and shuffles. Zero learning rate
keeps weights fixed while exercising Adam. Compare the final clipped minibatch
gradient to the first successful width. Timings and PyTorch peak allocation
exclude collection, simulation, checkpointing and other GPU users.
"""
import argparse
import gc
import json
import math
from pathlib import Path
from statistics import median
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forget_me_not.t1 import challenges, route, train, waypoint  # noqa: E402
from forget_me_not.t1.policy import T1Policy  # noqa: E402


@torch.no_grad()
def fixture(model, args, device):
    t, n = args.steps, args.num_envs
    initial = model.initial(n)
    critic = model.critic.initial_state(n)
    initial[:, model.actor.state_dim - 1] = 1  # Odometer already running.
    for bank, state in ((model.actor, initial), (model.critic, critic[0])):
        own, count, tau, _ = bank._split_selection(state)
        cache, flags, held, _ = bank._unpack(own[None])
        cache.normal_(0., .1)
        flags.fill_(1.)
        held.normal_(0., .1)
        count.fill_(bank.memory_length)
        tau.copy_(torch.arange(1, bank.memory_length + 1, device=device))
        bank._split_pose(state).normal_(0., .25)

    # Stagger both episode resets and the 10 Hz camera across environments.
    period = args.reset_period
    offset = torch.arange(n, device=device) * period // n + period // 2
    phase = (torch.arange(t, device=device)[:, None] + offset) % period
    fresh = phase % 5 == 0
    frames = int(fresh.sum(0).max())

    def noise(dim, scale):
        return torch.randn(t, n, dim, device=device) * scale

    data = dict(fresh=fresh, done=phase == period - 1, critic_initial=critic,
                proprio=noise(44, .12), command=noise(5, .15), velocity=noise(3, .1),
                pose=noise(4, .02), height=noise(81, .02), target_step=noise(3, .002),
                depth_frames=torch.rand(frames, n, 42, 72, device=device) * 4.,
                adv=torch.randn(t, n, device=device), returns=torch.randn(t, n, device=device))
    data["pose"][..., 2] += .4
    for bank, key in ((model.actor, "choice"), (model.critic, "critic_choice")):
        choices = torch.zeros(t, n, bank.long_term_length, device=device, dtype=torch.bool)
        slot = torch.randint(bank.long_term_length, (t, n, 1), device=device)
        data[key] = choices.scatter_(2, slot, fresh[..., None])
    for key in (*route.KEYS, *challenges.ROUTE_KEYS, *challenges.TOY_KEYS, *waypoint.KEYS,
                *waypoint.TIMEOUT_KEYS, "numeric_reset", "reward", "gait_match",
                "success", "fall", "outside", "timeout"):
        data[key] = torch.zeros(t, n, device=device)

    # Compute on-policy log-probabilities once, outside the timed region.
    means = []
    for i in range(0, n, 8):
        rows = slice(i, i + 8)
        part = {k: v[:, rows] for k, v in data.items()}
        means.append(train.packed_replay(model, initial[rows], part)["mean"])
    dist = train._distribution(model, torch.cat(means, 1))
    data["raw"] = dist.sample()
    data["old_logp"] = dist.log_prob(data["raw"]).sum(-1)
    return initial, data


def measure(model, initial, batch, args, width):
    optimizer = train.make_optimizer(model, 0.)
    device = initial.device
    elapsed = []
    for run in range(args.warmup + args.repeats):
        torch.manual_seed(args.seed + run)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            if run == args.warmup:
                torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        stats = train.update(model, optimizer, initial, batch, args.epochs, width, packed=True,
                             minibatches=args.minibatches, target_kl=.015)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if run >= args.warmup:
            elapsed.append(time.perf_counter() - start)
        if stats["kl_stop"]:
            raise RuntimeError("Unexpected KL stop with fixed weights")
    steps = int(stats["ppo_steps"])
    size = args.num_envs // args.minibatches
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    grad = torch.cat([p.grad.detach().flatten().cpu() for p in model.parameters() if p.grad is not None])
    return grad, dict(batch_envs=width, ppo_steps=steps, microbatches=steps * math.ceil(size / width),
                      median_update_s=median(elapsed), update_s=elapsed, peak_cuda_mib=peak,
                      loss=stats["loss"], grad_norm=float(grad.norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--profile", choices=("paper", "small"), default="paper")
    parser.add_argument("--batch-envs", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--seed", type=int, default=42)
    for name, default in (("num-envs", 512), ("steps", 128), ("minibatches", 2), ("epochs", 4),
                          ("reset-period", 1536), ("warmup", 1), ("repeats", 3), ("threads", 1)):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.num_envs, args.epochs, args.minibatches, args.repeats, args.warmup, args.threads,
           args.reset_period, *args.batch_envs) < 1 or args.steps < 5:
        parser.error("Use positive counts and at least five steps")
    if args.num_envs % args.minibatches or max(args.batch_envs) > args.num_envs // args.minibatches:
        parser.error("Each equal-sized minibatch must accommodate the largest requested width")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        torch.cuda.set_device(device.index or 0)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    print(json.dumps(dict(synthetic=True, torch_version=torch.__version__, **vars(args))), flush=True)
    model = T1Policy(args.profile, "waypoint", "tof_v25")
    model.enable_fmn_toys()
    model.to(device)
    initial, batch = fixture(model, args, device)
    ref = None
    for width in args.batch_envs:
        try:
            grad, result = measure(model, initial, batch, args, width)
            if ref is None:
                ref, baseline = grad, width
            error = (grad - ref).norm() / ref.norm().clamp_min(1.e-12)
            result.update(reference_batch_envs=baseline, grad_rel_l2=float(error))
            print(json.dumps(result, allow_nan=False), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps(dict(batch_envs=width, error="OOM")), flush=True)
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if ref is None:
        raise SystemExit("All tested widths ran out of memory")


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("Synthetic setup ran out of memory. Reduce --num-envs or --steps.")
