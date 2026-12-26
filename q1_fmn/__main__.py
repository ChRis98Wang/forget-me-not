"""Train, evaluate, and run read-only shadow inference for Q1 FMN."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from q1_core import Camera, action_target
from q1_core.registry import INPUT_VERSION, TASKS, task_spec

from .policy import ACTION_DIM, ACTOR_KEYS, ForgetMeNotPolicy, PolicyConfig
from .ppo import EnvironmentCursor, TrainingHeads, collect, load_checkpoint, save_checkpoint, update
from .task import LEGACY_TASK, Curriculum, episode_seed, task_metadata, task_status

if TYPE_CHECKING:
    from q1_core import Q1Env


DEFAULT_TRAIN_SEED = 42


def log(record: dict) -> None:
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def camera_for(args, saved: dict | None = None, *, smoke: bool = False) -> Camera:
    if args.camera is not None:
        with args.camera.open() as file:
            return Camera(**json.load(file))
    if saved is not None:
        return Camera(**saved)
    return Camera(width=40, height=28) if smoke else Camera()


def make_env(args, camera: Camera, *, task_id: str, level: int, seed: int | None = None) -> Q1Env:
    from q1_core import Q1Env

    return Q1Env(args.model, task="fmn", seed=args.seed if seed is None else seed,
                 task_id=task_id, level=level, dr=args.dr, max_steps=args.max_steps, camera=camera)


def list_tasks(_args) -> None:
    log({"default_task": LEGACY_TASK, "task_input_version": INPUT_VERSION, "tasks": [
        {"id": spec.id, "title": spec.title, "scene": spec.scene, "mode": spec.mode, "levels": spec.levels}
        for spec in TASKS["fmn"].values()
    ]})


def train(args) -> None:
    device = torch.device(args.device)
    if args.out.exists() and (args.resume is None or args.resume.resolve() != args.out.resolve()):
        raise FileExistsError(f"choose a new --out or resume the existing {args.out}")
    root_seed = DEFAULT_TRAIN_SEED if args.seed is None else args.seed
    if args.resume is None:
        torch.manual_seed(root_seed)
        policy = ForgetMeNotPolicy(PolicyConfig.profile(args.profile or "q1")).to(device)
        record = None
        curriculum = Curriculum(args.level, fixed=args.fixed_level, task_id=args.task)
    else:
        policy, record = load_checkpoint(args.resume, device)
        if args.seed is None:
            root_seed = record.get("root_seed", DEFAULT_TRAIN_SEED)
        torch.manual_seed(root_seed)
        if args.task is not None and args.task != record["task_id"]:
            raise ValueError(f"FMN resume requires checkpoint task {record['task_id']}, got {args.task}")
        curriculum = Curriculum.from_state_dict(record["curriculum"], task_id=record["task_id"])
        if args.level not in curriculum.spec.levels:
            raise ValueError(f"FMN task {curriculum.spec.id} supports levels {curriculum.spec.levels}, got {args.level}")
    camera = camera_for(args, None if record is None else record["camera"])
    if record is not None and asdict(camera) != record["camera"]:
        raise ValueError("FMN resume requires the checkpoint's camera calibration")
    heads = TrainingHeads(policy.config.readout_dim).to(device)
    optimizer = torch.optim.AdamW(list(policy.parameters()) + list(heads.parameters()), lr=args.learning_rate or 3e-4)
    completed_steps, completed_iterations, episode_offset = 0, 0, 0
    if record is not None:
        heads.load_state_dict(record["heads"])
        optimizer.load_state_dict(record["optimizer"])
        if args.learning_rate is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate
        torch.set_rng_state(record["torch_rng"])
        completed_steps, completed_iterations, episode_offset = record["steps"], record["iteration"], record["episodes"]
    spec = curriculum.spec
    env = make_env(args, camera, task_id=spec.id, level=curriculum.level, seed=root_seed)
    cursor = EnvironmentCursor(env, curriculum, seed_offset=episode_offset, root_seed=root_seed)
    for iteration in range(completed_iterations + 1, completed_iterations + args.updates + 1):
        rows, initial, episodes = collect(policy, heads, cursor, args.horizon)
        metrics = update(policy, heads, optimizer, rows, initial, args.epochs)
        completed_steps += len(rows)
        log({**task_metadata(spec.id), "mode": spec.mode, "seed": root_seed,
             "iteration": iteration, "steps": completed_steps, "course_level": curriculum.level,
             "rollout_reward": sum(row.reward for row in rows), "episodes": episodes, **metrics})
        save_checkpoint(args.out, policy, heads, optimizer, curriculum, asdict(camera), iteration=iteration,
                        steps=completed_steps, episodes=cursor.started_episodes, root_seed=root_seed)


@torch.no_grad()
def run_evaluation(policy: ForgetMeNotPolicy, env: Q1Env, *, level: int, seed: int,
                   episodes: int, stand: bool, trace=None, recording: list | None = None,
                   record_steps: int = 256) -> list[dict]:
    policy.eval()
    cursor = EnvironmentCursor(env, Curriculum(level, fixed=True, task_id=env.task_id))
    results = []
    for episode in range(episodes):
        cursor.reset(seed=episode_seed(seed, env.task_id, level, episode, stream="eval"), stand=stand)
        terminated = truncated = False
        while not (terminated or truncated):
            obs = cursor.observation
            returning = bool(cursor.info["returning"])
            stage = cursor.info["stage"]
            if recording is not None and len(recording) < record_steps:
                recording.append(({key: value.copy() for key, value in obs.items()}, cursor.state is None))
            result = policy(obs, cursor.state)
            action = result.mean.tanh().cpu().numpy()
            _, terminated, truncated = cursor.advance(action, result, policy.config.long)
            if trace is not None:
                bank = result.state.memory
                info = cursor.info
                trace.write(json.dumps({
                    **task_metadata(env.task_id), **task_status(info),
                    "episode": episode, "episode_seed": cursor.stats.episode_seed,
                    "step": cursor.stats.steps, "level": level,
                    "previous_stage": stage, "collision": bool(info["collision"]),
                    "task_reward": float(info["task_reward"]),
                    "platform_load_n": info["platform_load"].tolist(),
                    "brace_force_n": float(info["assist_force"]),
                    "obstacle_force_n": float(info["obstacle_force"]),
                    "task_metrics": {key: float(value) for key, value in info["task_metrics"].items()},
                    "phase_returning": returning, "next_phase_returning": bool(info["returning"]),
                    "outbound_reached": bool(info["outbound_reached"]),
                    "valid": bool(obs["valid"][0]), "sensor_age_s": float(obs["age"][0]),
                    "capture": result.decision.captured, "long_destination": result.decision.destination,
                    "recent_count": int(bank.valid[policy.config.long:].sum()),
                    "long_count": int(bank.valid[:policy.config.long].sum()),
                    "odometer_pose": result.state.odo_pose.cpu().tolist(),
                    "imu": obs["imu"].tolist(), "q": obs["q"].tolist(), "dq": obs["dq"].tolist(),
                    "goal": obs["goal"].tolist(), "command": obs["command"].tolist(), "gait": obs["gait"].tolist(),
                    "previous_action": obs["action"].tolist(), "action": action.tolist(),
                    "joint_target_rad": action_target(action, mode=env.spec.mode).tolist(),
                    "contact": info["contact"].tolist(), "heel": info["heel"].tolist(), "toe": info["toe"].tolist(),
                    "slip": info["slip"].tolist(), "touchdown": info["touchdown"].tolist(),
                    "double_support": bool(info["double_support"]), "success": bool(info["success"]),
                    "fell": bool(info["fell"]), "metrics": {key: float(value) for key, value in info["metrics"].items()},
                    "terminated": terminated, "truncated": truncated,
                }, allow_nan=False) + "\n")
        results.append(cursor.stats.summary(cursor.info, terminated, truncated))
    return results


def write_recording(path: Path, recording: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack([packet[key] for packet, _ in recording]) for key in ACTOR_KEYS}
    arrays["reset"] = np.asarray([reset for _, reset in recording], dtype=bool)
    with path.open("wb") as file:
        np.savez_compressed(file, **arrays)


def evaluate(args) -> None:
    policy, record = load_checkpoint(args.checkpoint, torch.device(args.device))
    spec = task_spec("fmn", args.task or record["task_id"])
    if args.level not in spec.levels:
        raise ValueError(f"FMN task {spec.id} supports levels {spec.levels}, got {args.level}")
    camera = camera_for(args, record["camera"])
    if (camera.height, camera.width) != (record["camera"]["height"], record["camera"]["width"]):
        raise ValueError("FMN eval and shadow must use the checkpoint camera dimensions")
    env = make_env(args, camera, task_id=spec.id, level=args.level)
    recording = [] if args.record is not None else None
    options = dict(level=args.level, seed=args.seed, episodes=args.episodes, stand=args.stand,
                   recording=recording, record_steps=args.record_steps)
    if args.trace is None:
        results = run_evaluation(policy, env, **options)
    else:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        with args.trace.open("w") as trace:
            results = run_evaluation(policy, env, trace=trace, **options)
    if recording is not None:
        write_recording(args.record, recording)
    log({**task_metadata(spec.id), "checkpoint_task_id": record["task_id"], "mode": spec.mode, "level": args.level,
         "episodes": results, "seed": args.seed, "dr": args.dr,
         "task_success_rate": None if args.stand else sum(r["task_success"] for r in results) / len(results),
         "stand_success_rate": (sum(r["stand_success"] for r in results) / len(results) if args.stand else None),
         "round_trip_success_rate": (sum(r["round_trip_success"] for r in results) / len(results)
                                     if not args.stand and spec.id == LEGACY_TASK else None)})


@torch.no_grad()
def read_shadow(policy: ForgetMeNotPolicy, target: Path, height: int, width: int, *,
                mode: str = "walk") -> dict[str, np.ndarray]:
    policy.eval()
    with np.load(target, allow_pickle=False) as archive:
        valid_names = set(ACTOR_KEYS) | {"reset"}
        if not set(ACTOR_KEYS) <= set(archive.files) <= valid_names:
            raise ValueError("FMN shadow NPZ requires the actor observation keys and optional reset markers")
        columns = {key: archive[key] for key in ACTOR_KEYS}
        if columns["depth"].ndim != 3 or columns["depth"].shape[1:] != (height, width):
            raise ValueError(f"FMN shadow depth must have shape [T, {height}, {width}]")
        count = len(columns["depth"])
        if count == 0 or any(value.ndim == 0 or len(value) != count for value in columns.values()):
            raise ValueError("FMN shadow actor arrays must have the same nonzero number of steps")
        resets = archive["reset"] if "reset" in archive else np.zeros(count, dtype=bool)
        if resets.shape != (count,) or not np.isin(resets, (0, 1)).all():
            raise ValueError("FMN shadow reset markers must be a [T] binary array")
    state = None
    actions, captures, recent, long = [], [], [], []
    for step, reset in enumerate(resets):
        if reset:
            state = None
        result = policy({key: value[step] for key, value in columns.items()}, state)
        state = result.state
        actions.append(result.mean.tanh().cpu().numpy())
        captures.append(result.decision.captured)
        recent.append(int(state.memory.valid[policy.config.long:].sum()))
        long.append(int(state.memory.valid[:policy.config.long].sum()))
    return {"action": np.stack(actions), "joint_target_rad": np.stack([action_target(a, mode=mode) for a in actions]),
            "captured": np.asarray(captures),
            "recent_entries": np.asarray(recent), "long_entries": np.asarray(long)}


def shadow(args) -> None:
    policy, record = load_checkpoint(args.checkpoint, torch.device(args.device))
    spec = task_spec("fmn", args.task or record["task_id"])
    config = record["camera"]
    output = read_shadow(policy, args.input, config["height"], config["width"], mode=spec.mode)
    if args.out is not None:
        if args.out.resolve() == args.input.resolve():
            raise ValueError("FMN shadow input and output paths must differ")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("wb") as file:
            np.savez_compressed(file, **output)
    log({**task_metadata(spec.id), "checkpoint_task_id": record["task_id"], "mode": spec.mode,
         "steps": len(output["action"]), "action_shape": list(output["action"].shape),
         "captured_frames": int(output["captured"].sum()), "long_memory_peak": int(output["long_entries"].max()),
         "max_absolute_action": float(np.abs(output["action"]).max())})


def smoke(args) -> None:
    policy = ForgetMeNotPolicy(PolicyConfig.profile("smoke"))
    camera = camera_for(args, smoke=True)
    curriculum = Curriculum(args.level, fixed=True, task_id=args.task)
    spec = curriculum.spec
    env = make_env(args, camera, task_id=spec.id, level=curriculum.level)
    heads = TrainingHeads(policy.config.readout_dim)
    optimizer = torch.optim.AdamW(list(policy.parameters()) + list(heads.parameters()), lr=3e-4)
    cursor = EnvironmentCursor(env, curriculum)
    cursor.reset(seed=episode_seed(args.seed, spec.id, curriculum.level, 0, stream="smoke"), stand=args.task is None)
    weights_before = policy.actor_head[-1].weight.detach().clone()
    rows, initial, episodes = collect(policy, heads, cursor, args.steps)
    scores = update(policy, heads, optimizer, rows, initial, epochs=2)
    if torch.equal(weights_before, policy.actor_head[-1].weight) or scores["gradient_norm"] <= 0.0:
        raise AssertionError("FMN smoke did not update actor parameters")
    if scores["rollout_replay_log_prob_error"] >= 1e-4:
        raise AssertionError("FMN PPO replay changed the behavior log probabilities before update")
    with tempfile.TemporaryDirectory(prefix="q1-fmn-smoke-") as temporary:
        checkpoint = Path(temporary) / "checkpoint.pt"
        save_checkpoint(checkpoint, policy, heads, optimizer, curriculum, asdict(camera),
                        iteration=1, steps=len(rows), episodes=cursor.started_episodes, root_seed=args.seed)
        restored, metadata = load_checkpoint(checkpoint, torch.device("cpu"))
        if metadata["task_id"] != spec.id or metadata["task_input_version"] != INPUT_VERSION:
            raise AssertionError("FMN restored checkpoint task metadata changed the active task")
        first_obs = rows[0].observation
        with torch.no_grad():
            first = policy(first_obs)
            repeated = restored(first_obs)
        if first.mean.shape != (ACTION_DIM,) or not torch.equal(first.mean, repeated.mean):
            raise AssertionError("FMN restored reset action does not match the original actor")
        try:
            restored({**first_obs, "critic": np.zeros(12, dtype=np.float32)})
        except (ValueError, KeyError):
            checked_privileged_input = True
        else:
            raise AssertionError("FMN actor accepted a privileged field")
        recording = [(row.observation, row.reset) for row in rows]
        archive = Path(temporary) / "actor_observations.npz"
        write_recording(archive, recording)
        replay = read_shadow(restored, archive, camera.height, camera.width, mode=spec.mode)
        if replay["action"].shape != (args.steps, ACTION_DIM) or not np.isfinite(replay["action"]).all():
            raise AssertionError("FMN shadow actions have invalid shape or values")
        log({**task_metadata(spec.id), **task_status(cursor.info), "smoke": "ok", "level": curriculum.level,
             "control_steps": args.steps, "actor_shape": list(replay["action"].shape), "episodes": episodes,
             "camera_shape": [camera.height, camera.width], "fresh_camera_frames": int(replay["captured"].sum()),
             "recent_memory_peak": int(replay["recent_entries"].max()),
             "long_memory_peak": int(replay["long_entries"].max()), "checkpoint_bytes": checkpoint.stat().st_size,
             "privileged_input_rejected": checked_privileged_input, **scores})


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def environment_flags(parser, *, dr: bool, max_steps: int = 2400, seed: int | None = 42) -> None:
    parser.add_argument("--model", required=True, type=Path, help="Q1 MuJoCo XML")
    parser.add_argument("--camera", type=Path, help="JSON keyword arguments for q1_core.Camera")
    task_flag(parser)
    parser.add_argument("--level", type=int, default=0, help="difficulty level for the selected task")
    parser.add_argument("--seed", type=int, default=seed, help="root seed for episode sampling")
    parser.add_argument("--max-steps", type=positive, default=max_steps)
    parser.add_argument("--dr", action=argparse.BooleanOptionalAction, default=dr)


def task_flag(parser) -> None:
    parser.add_argument("--task", choices=TASKS["fmn"],
                        help="task ID (defaults to the checkpoint's task or round_trip)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    listing = commands.add_parser("tasks", help="list FMN tasks, scenes, and difficulty levels")
    listing.set_defaults(run=list_tasks)
    training = commands.add_parser("train", help="collect and update recurrent PPO")
    environment_flags(training, dr=True, seed=None)
    training.add_argument("--device", default="cpu")
    training.add_argument("--profile", choices=("q1", "paper", "smoke"))
    training.add_argument("--fixed-level", action="store_true")
    training.add_argument("--horizon", type=positive, default=128)
    training.add_argument("--epochs", type=positive, default=4)
    training.add_argument("--updates", type=positive, default=1)
    training.add_argument("--learning-rate", type=float)
    training.add_argument("--out", required=True, type=Path)
    training.add_argument("--resume", type=Path)
    training.set_defaults(run=train)

    evaluation = commands.add_parser("eval", help="evaluate completed task or standing episodes")
    environment_flags(evaluation, dr=False, seed=314159)
    evaluation.add_argument("--device", default="cpu")
    evaluation.add_argument("--checkpoint", required=True, type=Path)
    evaluation.add_argument("--episodes", type=positive, default=1)
    evaluation.add_argument("--stand", action="store_true")
    evaluation.add_argument("--trace", type=Path)
    evaluation.add_argument("--record", type=Path, help="export actor observation NPZ for shadow replay")
    evaluation.add_argument("--record-steps", type=positive, default=256)
    evaluation.set_defaults(run=evaluate)

    shadows = commands.add_parser("shadow", help="run on recorded actor packets without a simulator or motor")
    task_flag(shadows)
    shadows.add_argument("--device", default="cpu")
    shadows.add_argument("--checkpoint", required=True, type=Path)
    shadows.add_argument("--input", required=True, type=Path)
    shadows.add_argument("--out", type=Path, help="optional NPZ containing proposed actions and memory counts")
    shadows.set_defaults(run=shadow)

    probe = commands.add_parser("smoke", help="CPU reset, rollout, PPO backward/update, checkpoint, and shadow")
    environment_flags(probe, dr=False, max_steps=64)
    probe.add_argument("--steps", type=positive, default=24)
    probe.set_defaults(run=smoke, device="cpu")

    args = parser.parse_args(argv)
    seed = getattr(args, "seed", None)
    if seed is not None and seed < 0:
        parser.error("--seed must be nonnegative")
    if getattr(args, "learning_rate", None) is not None and not 0.0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be finite and positive")
    if getattr(args, "device", None) == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(0 if seed is None else seed)
    args.run(args)


if __name__ == "__main__":
    main()
