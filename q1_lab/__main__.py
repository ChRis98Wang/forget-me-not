"""Train and play native Isaac Lab 3.1 Q1 policies."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from q1_core import Camera
from q1_core.registry import DEFAULT_TASK, INPUT_VERSION, TASKS

from . import IDS, make_cfg
from .family import FAMILY

SCHEMA = "q1-isaaclab-3.1-v1"
CURRICULUM_CONFIG = ("task", "seed", "level", "variants", "dr", "max_steps", "num_envs")
FOOT_METRICS = frozenset(("heel", "toe", "contact", "cycles", "load", "coverage"))
EPISODE_METRICS = frozenset(("collisions", "cycles"))


def _level(value):
    return -1 if value == "curriculum" else int(value)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list registered native Q1 tasks")
    for name in ("train", "eval", "play", "smoke"):
        command = commands.add_parser(name)
        command.add_argument("--model", type=Path, help="verified Q1 V3 XML (defaults to Q1_MODEL)")
        command.add_argument("--task", choices=tuple(IDS))
        command.add_argument("--num-envs", type=int)
        command.add_argument("--device", default="cpu")
        command.add_argument("--seed", type=int)
        command.add_argument("--level", type=_level, help="difficulty level, or curriculum")
        command.add_argument("--variants", type=int)
        command.add_argument("--camera", type=Path, help="rectified Camera calibration as a JSON object")
        command.add_argument("--width", type=int)
        command.add_argument("--height", type=int)
        command.add_argument("--max-steps", type=int, help="maximum control steps per episode")
        command.add_argument("--steps", "--rollout-steps", type=int, help="control steps per rollout or evaluation")
        command.add_argument("--threads", type=int, default=1)
        command.add_argument("--dr", action=argparse.BooleanOptionalAction, default=None)
        command.add_argument("--cache-dir", type=Path)
        viewer = command.add_mutually_exclusive_group()
        viewer.add_argument("--visualizer", choices=("none", "newton", "rerun", "viser"), default="none")
        viewer.add_argument("--headless", action="store_const", const="none", dest="visualizer")
        viewer.add_argument("--render", action="store_const", const="newton", dest="visualizer")
        if name in ("train", "smoke"):
            command.add_argument("--out", type=Path, required=name == "train")
            command.add_argument("--iterations", type=int, default=1)
            command.add_argument("--epochs", type=int)
            command.add_argument("--lr", type=float)
        if name == "train":
            command.add_argument("--resume", type=Path)
        if name in ("eval", "play"):
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--trace", type=Path, help="write batched actions and outcomes as JSON lines")
    return parser


def _checkpoint_path(path):
    return path / "latest.pt" if path.is_dir() else path


def _load_checkpoint(path, torch):
    payload = torch.load(_checkpoint_path(path), map_location="cpu", weights_only=True)
    if (payload.get("schema"), payload.get("family"), payload.get("actor_input_version")) != (
        SCHEMA, FAMILY, INPUT_VERSION,
    ):
        raise ValueError("checkpoint schema, policy family, or actor sensor version is incompatible")
    return payload


def _save_checkpoint(path, agent, camera, settings, iteration, course, torch):
    payload = {
        "schema": SCHEMA, "family": FAMILY, "actor_input_version": INPUT_VERSION,
        "camera": asdict(camera), "settings": settings, "iteration": iteration,
        "agent": agent.state_dict(), "torch_rng": torch.get_rng_state(),
        "curriculum": {"window": course.window.detach().cpu().clone(), "current": int(course.current),
                       "completed": int(course.completed)},
    }
    device = torch.device(settings["device"])
    if device.type == "cuda":
        payload["cuda_rng"] = torch.cuda.get_rng_state(device)
    with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _restore_curriculum(course, settings, checkpoint):
    if checkpoint is None or checkpoint.get("curriculum") is None or settings["level"] != -1:
        return False
    if any(settings[key] != checkpoint["settings"].get(key) for key in CURRICULUM_CONFIG):
        return False
    saved = checkpoint["curriculum"]
    window, current, completed = saved["window"], saved["current"], saved["completed"]
    if (window.shape != course.window.shape or not window.isfinite().all()
            or current not in TASKS[FAMILY][settings["task"]].levels or not 0 <= completed < len(window)):
        raise ValueError("invalid curriculum window, level or completion count in checkpoint")
    course.window.copy_(window.to(course.window))
    course.current.fill_(current)
    course.completed = completed
    return True


def _camera(args, checkpoint):
    if args.camera is not None:
        if args.width is not None or args.height is not None:
            raise ValueError("--camera defines resolution and calibration; omit --width and --height")
        with args.camera.open(encoding="utf-8") as stream:
            calibration = json.load(stream)
        if not isinstance(calibration, dict):
            raise ValueError("--camera requires a JSON object with Camera calibration fields")
        requested = Camera(**calibration)
    else:
        requested = None
    if checkpoint is None:
        return requested or Camera(width=args.width if args.width is not None else 288,
                                   height=args.height if args.height is not None else 190)
    camera = Camera(**checkpoint["camera"])
    if (args.width not in (None, camera.width) or args.height not in (None, camera.height)
            or requested not in (None, camera)):
        raise ValueError("requested calibration differs from the checkpoint camera")
    return camera


def _settings(args, checkpoint):
    training = args.command in ("train", "smoke")
    smoke = args.command == "smoke"
    saved = checkpoint["settings"] if checkpoint is not None else {}
    camera = _camera(args, checkpoint)
    task = args.task or saved.get("task") or ("flat" if smoke else DEFAULT_TASK[FAMILY])
    saved_env = saved if task == saved.get("task") else {}
    model_path = args.model or os.environ.get("Q1_MODEL")
    if not model_path or not Path(model_path).is_file():
        raise FileNotFoundError("set --model or Q1_MODEL to the verified external Q1 V3 XML")
    seed = args.seed if args.seed is not None else saved.get("seed", 19) if training else 43
    default_level = 0 if smoke else -1
    level = args.level if args.level is not None else saved_env.get("level", default_level)
    default_max_steps = 4 if smoke else 2400 if FAMILY == "fmn" else 1200 if task == "legacy" else 2000
    max_steps = args.max_steps if args.max_steps is not None else saved_env.get("max_steps", default_max_steps)
    variants = args.variants if args.variants is not None else saved_env.get("variants", 1)
    dr = args.dr if args.dr is not None else saved_env.get("dr", not smoke) if training else False
    default_num_envs = saved_env.get("num_envs", 2 if smoke else 4) if training else 1
    num_envs = args.num_envs if args.num_envs is not None else default_num_envs
    default_steps = saved_env.get("steps", 3 if smoke else 32) if training else max_steps
    steps = args.steps if args.steps is not None else default_steps
    epochs = getattr(args, "epochs", None)
    lr = getattr(args, "lr", None)
    epochs = epochs if epochs is not None else saved.get("epochs", 1 if smoke else 2)
    lr = lr if lr is not None else saved.get("lr", 3e-4)
    if seed < 0 or min(num_envs, steps, max_steps, variants, args.threads, epochs) < 1:
        raise ValueError("counts must be positive and seed must be nonnegative")
    if level != -1 and level not in TASKS[FAMILY][task].levels:
        raise ValueError(f"invalid level {level} for task {task}")
    if not math.isfinite(lr) or lr <= 0. or getattr(args, "iterations", 1) < 1:
        raise ValueError("learning rate and training iterations must be positive")
    if smoke and (num_envs < 2 or steps < 2 or max_steps < 3 or args.device != "cpu"):
        raise ValueError("smoke requires CPU, at least 2 environments and steps, and max-steps >= 3")
    return camera, Path(model_path).resolve(), {
        "task": task, "seed": seed, "level": level, "variants": variants, "dr": dr,
        "max_steps": max_steps, "num_envs": num_envs, "steps": steps, "device": args.device,
        "epochs": epochs, "lr": lr,
    }


class _Statistics:
    def __init__(self, device, torch):
        self.reward = torch.zeros(2, device=device)
        self.episodes = torch.zeros((), dtype=torch.long, device=device)
        self.successes = torch.zeros_like(self.episodes)
        self.falls = torch.zeros_like(self.episodes)
        self.sums = {}
        self.transitions = 0

    def step(self, rewards, reset, metrics):
        self.transitions += reset.numel()
        self.reward += rewards.sum(0)
        self.episodes += reset.sum()
        if "success" in metrics:
            self.successes += (metrics["success"].reshape_as(reset).bool() & reset).sum()
        if "fell" in metrics:
            self.falls += (metrics["fell"].reshape_as(reset).bool() & reset).sum()
        for key, value in metrics.items():
            per_episode = key in EPISODE_METRICS
            rows = value if per_episode else value.float()
            if value.numel() == reset.numel():
                rows = rows.reshape_as(reset)
            elif key not in FOOT_METRICS or value.shape != (reset.numel(), 2):
                continue
            if per_episode:
                mask = reset[:, None] if rows.ndim == 2 else reset
                rows = rows.masked_fill(~mask, 0)
            self.sums[key] = self.sums.get(key, 0) + rows.sum(0)

    def result(self):
        episodes, successes, falls = int(self.episodes), int(self.successes), int(self.falls)
        summary = dict(
            transitions=self.transitions, episodes=episodes, successes=successes, falls=falls,
            success_rate=successes / episodes if episodes else None,
            fall_rate=falls / episodes if episodes else None,
            mean_stability_reward=float(self.reward[0]) / self.transitions,
            mean_navigation_reward=float(self.reward[1]) / self.transitions,
        )
        for name, total in self.sums.items():
            per_episode = name in EPISODE_METRICS
            denominator = episodes if per_episode else self.transitions
            prefix = "mean_episode_" if per_episode else "mean_"
            if total.ndim == 1:
                for side, value in zip(("left", "right"), total.tolist()):
                    summary[f"{prefix}{name}_{side}"] = value / denominator if denominator else None
            else:
                summary[f"{prefix}{name}"] = float(total) / denominator if denominator else None
        if "collisions" in self.sums:
            summary["collisions"] = int(self.sums["collisions"])
        return summary


def _emit(row, stream=None):
    text = json.dumps(row, allow_nan=False, sort_keys=True)
    print(text, flush=True)
    if stream is not None:
        stream.write(text + "\n")
        stream.flush()


def _train(env, agent, model_path, path, camera, settings, args, checkpoint, torch):
    from .mdp import state

    path.parent.mkdir(parents=True, exist_ok=True)
    smoke = args.command == "smoke"
    course = state(env)
    curriculum_restored = _restore_curriculum(course, settings, checkpoint)
    obs, _ = env.reset(seed=settings["seed"])
    reset = torch.ones(settings["num_envs"], dtype=torch.bool, device=env.device)
    start = checkpoint["iteration"] if checkpoint is not None else 0
    if checkpoint is not None:
        # Isaac Lab reset also seeds Torch. Restore the checkpoint RNG after resetting the scenes.
        torch.set_rng_state(checkpoint["torch_rng"])
        if "cuda_rng" in checkpoint and torch.device(settings["device"]).type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], settings["device"])
    if smoke:
        env.episode_length_buf[0] = env.max_episode_length - 1
    with (path.parent / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        for iteration in range(start + 1, start + args.iterations + 1):
            statistics = _Statistics(env.device, torch)
            for tick in range(settings["steps"]):
                action = agent.act(obs, reset, training=True)
                next_obs, _, terminated, truncated, extras = env.step(action)
                rewards = extras["reward_channels"]
                final_obs = extras.pop("final_obs", None)
                reset = terminated | truncated
                if smoke:
                    if action.shape != (settings["num_envs"], 22) or not action.isfinite().all():
                        raise RuntimeError("smoke received invalid batched Q1 actions")
                    if rewards.shape != (settings["num_envs"], 2) or not rewards.isfinite().all():
                        raise RuntimeError("smoke received invalid dual-horizon rewards")
                    if iteration == start + 1 and tick == 0:
                        if (final_obs is None or not (truncated[0] & ~terminated[0]) or reset[1:].any()
                                or env.episode_length_buf[0] != 0 or not (env.episode_length_buf[1:] == 1).all()):
                            raise RuntimeError("smoke expected environment 0 alone to truncate and reset")
                agent.record(rewards, terminated, truncated, final_obs, next_obs)
                statistics.step(rewards, reset, extras["metrics"])
                obs = next_obs
            result = agent.update()
            if smoke and (not math.isfinite(result["loss"]) or not 0. < result["gradient_norm"] < math.inf):
                raise RuntimeError("smoke expected a finite PPO loss and a positive finite gradient norm")
            _save_checkpoint(path, agent, camera, settings, iteration, course, torch)
            _emit(dict(result, **statistics.result(), iteration=iteration, task=settings["task"],
                       curriculum_level=int(course.current), curriculum_restored=curriculum_restored), stream)
    if smoke:
        # Compare deterministic first actions after loading a separate agent from disk.
        restored = _agent(model_path, camera, settings)
        restored.load_state_dict(_load_checkpoint(path, torch)["agent"])
        agent.load_state_dict(agent.state_dict())
        reset = torch.ones_like(reset)
        obs, _ = env.reset(seed=settings["seed"])
        policy = {"policy": obs["policy"]}
        torch.testing.assert_close(agent.act(policy, reset, training=False), restored.act(policy, reset, training=False))
        _emit(dict(smoke="passed", partial_reset=True, checkpoint_reload=True, task=settings["task"]))


def _evaluate(env, agent, settings, trace_path, torch):
    obs, _ = env.reset(seed=settings["seed"])
    reset = torch.ones(settings["num_envs"], dtype=torch.bool, device=env.device)
    statistics = _Statistics(env.device, torch)
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        episode = torch.zeros_like(reset, dtype=torch.long)
        episode_step = torch.zeros_like(episode)
    with trace_path.open("x", encoding="utf-8") if trace_path is not None else nullcontext() as trace:
        for tick in range(settings["steps"]):
            policy = obs["policy"]
            action = agent.act({"policy": policy}, reset, training=False)
            if trace is not None:
                inputs = {key: policy[key].tolist() for key in ("imu", "q", "dq", "action", "command", "goal", "gait", "age", "valid")}
            obs, _, terminated, truncated, extras = env.step(action)
            extras.pop("final_obs", None)
            rewards, metrics = extras["reward_channels"], extras["metrics"]
            reset = terminated | truncated
            statistics.step(rewards, reset, metrics)
            if trace is not None:
                episode_step += 1
                row = {"step": tick + 1, "episode": episode.tolist(), "episode_step": episode_step.tolist(),
                       "inputs": inputs, "action": action.tolist(), "reward_channels": rewards.tolist(),
                       "terminated": terminated.tolist(), "truncated": truncated.tolist(),
                       "metrics": {key: value.tolist() for key, value in metrics.items()}}
                trace.write(json.dumps(row, allow_nan=False) + "\n")
                episode += reset
                episode_step.masked_fill_(reset, 0)
    _emit(dict(statistics.result(), task=settings["task"], split="evaluation"))


def _agent(model_path, camera, settings):
    if FAMILY == "long":
        from q1_long.lab31 import Agent
    else:
        from q1_fmn.lab31 import Agent
    return Agent(str(model_path), camera, settings["num_envs"], settings["device"],
                 lr=settings["lr"], epochs=settings["epochs"])


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "list":
        for key, task in TASKS[FAMILY].items():
            print(f"{key}\t{IDS[key]}\t{','.join(map(str, task.levels))}\t{task.title}")
        return

    import gymnasium as gym
    import torch

    training = args.command in ("train", "smoke")
    source = getattr(args, "resume", None) if training else args.checkpoint
    checkpoint = _load_checkpoint(source, torch) if source is not None else None
    camera, model_path, settings = _settings(args, checkpoint)
    torch.set_num_threads(args.threads)
    torch.manual_seed(settings["seed"])
    output = getattr(args, "out", None)
    temporary = TemporaryDirectory(prefix="q1-lab31-smoke-") if args.command == "smoke" and output is None else nullcontext()
    with temporary as directory:
        if directory is not None:
            output = Path(directory)
        path = output / "latest.pt" if output is not None else None
        if path is not None and path.exists() and (source is None or _checkpoint_path(source).resolve() != path.resolve()):
            raise FileExistsError(f"existing checkpoint {path}; choose a new --out or --resume that checkpoint")
        cache_dir = args.cache_dir or (output / "assets" if output is not None else Path.home() / ".cache" / "q1-lab")
        cfg = make_cfg(settings["task"], model_path=model_path, camera=camera, cache_dir=cache_dir,
                       split=0 if training else 1, **{name: settings[name] for name in (
                           "num_envs", "device", "seed", "level", "variants", "dr", "max_steps",
                       )})
        from isaaclab.app import launch_simulation

        launcher = {"device": cfg.sim.device, "device_explicit": True, "visualizer": args.visualizer}
        with launch_simulation(cfg=cfg, launcher_args=launcher):
            env = gym.make(IDS[settings["task"]], cfg=cfg).unwrapped
            try:
                agent = _agent(model_path, camera, settings)
                if checkpoint is not None:
                    agent.load_state_dict(checkpoint["agent"])
                    if training:
                        for group in agent.optimizer.param_groups:
                            group["lr"] = settings["lr"]
                if training:
                    _train(env, agent, model_path, path, camera, settings, args, checkpoint, torch)
                else:
                    _evaluate(env, agent, settings, args.trace, torch)
            finally:
                env.close()


if __name__ == "__main__":
    main()
