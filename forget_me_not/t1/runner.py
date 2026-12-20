"""T1 recurrent PPO launcher. MuJoCo or batched MJX-Warp physics with a Torch learner."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import signal
import sys
import time

import torch

from . import depth
from .curriculum import Curriculum
from .doctor import resolve_device
from .env import T1Env
from .policy import T1Policy
from .precision import MAX_LEVEL
from .train import Stream, collect, make_optimizer, update


def parser(server):
    name = "server" if server else "train"
    p = argparse.ArgumentParser(prog=f"./t1.sh {name}", description=__doc__)
    p.add_argument("--engine", choices=("mujoco", "mjx-warp"),
                   help="Default on CUDA server: mjx-warp. Use mujoco for CPU workers")
    p.add_argument("--profile", choices=["small", "paper"])
    p.add_argument("--device", default="cuda" if server else "cpu", help="cuda, cuda:N, cpu or auto")
    p.add_argument("--replay", choices=("packed", "serial"),
                   help="Batched causal camera-frame replay or the original tick-by-tick update")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--workers", type=int, help="CPU physics processes, 0 for in-process")
    p.add_argument("--threads", type=int, default=1, help="Intra-op threads in learner")
    p.add_argument("--batch-envs", type=int, help="Split PPO by environments, preserving each full sequence")
    p.add_argument("--steps", type=int, help="Control ticks per rollout")
    count = p.add_mutually_exclusive_group()
    count.add_argument("--iterations", type=int, help="Additional updates (train default 10)")
    count.add_argument("--until", type=int, help="Server target update (default 10000, precision stones 20000)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--minibatches", type=int, help="Optimizer steps per epoch, must divide num-envs (default 1)")
    p.add_argument("--stable", action="store_true", help="Random starts, route feedback and stable curriculum")
    p.add_argument("--precision-stones", action="store_true",
                   help=f"Extend stable stones to level {MAX_LEVEL}. Resume into a new directory or set --start-level")
    p.add_argument("--fresh", action="store_true", help="Require an unused output directory and no checkpoint")
    p.add_argument("--target-kl", type=float, help="Reject minibatch above this approximate KL and stop PPO (0 disables)")
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--terrain", choices=["flat", "stones"], help="Fixed course, disables curriculum")
    p.add_argument("--difficulty", type=float, help="Fixed stone difficulty 0..1")
    p.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--start-level", type=int, help=f"New curriculum level 0..10 (0..{MAX_LEVEL} with --precision-stones)")
    p.add_argument("--window", type=int, help="Minimum completed episodes per curriculum decision")
    p.add_argument("--approach-m", type=float, help="Extra runway before stones")
    p.add_argument("--wait-s", type=float)
    p.add_argument("--frequency", type=float)
    p.add_argument("--duty", type=float)
    p.add_argument("--speed", type=float)
    depth.add_camera_args(p)
    p.add_argument("--out", type=Path, default=Path("runs/t1_server" if server else "runs/t1"))
    p.add_argument("--resume", type=Path, help="Continue weights and optimizer, starting new episodes")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--archive-every", type=int, default=250 if server else 0, help="0 disables numbered checkpoints")
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=server)
    return p


def configure(args, ckpt, server):
    """Resolve command-line overrides before checkpoint settings, then defaults."""
    start = ckpt.get("iteration", 0)
    stored = ckpt.get("training", {})
    saved = ckpt.get("curriculum")
    args.precision_stones = args.precision_stones or (saved or {}).get("precision_stones", False)
    if args.precision_stones:
        if args.curriculum is False or args.terrain is not None or args.difficulty is not None:
            raise ValueError("--precision-stones requires a curriculum, without fixed terrain or difficulty")
        if ckpt:
            # The challenges branch also writes a different curriculum schema
            # for its ordinary velocity runs (challenge=None).
            if (not saved or not saved.get("stable") or "challenge" in saved or
                    ckpt.get("env", {}).get("terrain") not in ("flat", "stones") or
                    ckpt["env"].get("command_mode", "velocity") != "velocity"):
                raise ValueError("--precision-stones requires a t1-stable stone curriculum checkpoint")
            if args.start_level is not None:
                raise ValueError("Resume uses the saved level. Omit --start-level")
        elif args.start_level is None:
            raise ValueError("No precision checkpoint. Use --resume or explicitly set --start-level for a new run")
        args.stable = args.curriculum = True
    if args.stable and ckpt and not ckpt["env"].get("stable"):
        raise ValueError("Start --stable with a new training run")
    args.stable = args.stable or ckpt.get("env", {}).get("stable", False)
    if args.target_kl is None:
        args.target_kl = stored.get("target_kl", .015 if args.stable else 0.)
    if not 0 <= args.target_kl < float("inf"):
        raise ValueError("Expected finite nonnegative target KL")
    for key, default in dict(num_envs=32 if server else 4, steps=64, epochs=3, minibatches=1, seed=42, lr=3e-5 if args.stable else 1e-4).items():
        if getattr(args, key) is None:
            setattr(args, key, stored.get(key, default))
    args.profile = args.profile or ckpt.get("profile", "small")
    if args.profile != ckpt.get("profile", args.profile):
        raise ValueError("The checkpoint profile cannot be changed when resuming")
    args.replay = args.replay or stored.get("replay", "packed" if server else "serial")
    if args.batch_envs is None:
        default = (16 if args.replay == "packed" else 4) if args.profile == "paper" else 32
        args.batch_envs = stored.get("batch_envs", default)
    args.device = str(resolve_device(args.device))
    args.engine = args.engine or ("mjx-warp" if server and args.device.startswith("cuda") else "mujoco")
    if args.engine == "mjx-warp":
        if args.workers:
            raise ValueError("MJX-Warp runs one batch. Remove --workers or use --workers 0")
        args.workers = 0
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.workers is None:
        cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        args.workers = min(max(cpu_count - 1, 0), 8, args.num_envs) if server else 0
    if args.iterations is None and args.until is None:
        args.until = (20000 if args.precision_stones else 10000) if server else start + 10
    end = start + args.iterations if args.iterations is not None else args.until
    if min(args.num_envs, args.epochs, args.threads, args.batch_envs, args.save_every, end) < 1 or args.steps < 5:
        raise ValueError("Use positive counts and at least 5 steps per rollout")
    if args.iterations is not None and args.iterations < 1:
        raise ValueError("--iterations must be positive")
    if min(args.seed, args.workers, args.archive_every) < 0 or not 0 < args.lr < 1:
        raise ValueError("Expected nonnegative seed, workers, archive interval, and 0 < lr < 1")
    if args.minibatches < 1 or args.num_envs % args.minibatches:
        raise ValueError("--minibatches must be a positive divisor of --num-envs")
    args.batch_envs = min(args.num_envs // args.minibatches, args.batch_envs)
    args.workers = min(args.num_envs, args.workers)

    env = dict(terrain="flat", wait_s=1., frequency=1.65, duty=.60, speed=.2, difficulty=1., approach_m=.30)
    fields = tuple(env)
    env.update(ckpt.get("env", {}))
    if args.stable:
        env["stable"] = True
    if not ckpt:
        env["camera"] = "tof_v25"
    previous = env.get("camera", "legacy")
    depth.apply_camera_args(env, args)
    if not ckpt or env["camera"] != previous:
        env["approach_m"] = .50 if env["camera"] in ("tof_main", "tof_v25") else .30
    env.update({key: getattr(args, key) for key in fields if getattr(args, key) is not None})
    fixed = args.terrain is not None or args.difficulty is not None
    if args.difficulty is not None:
        if args.terrain == "flat":
            raise ValueError("Use --difficulty with stones")
        env["terrain"] = "stones"
    if args.curriculum is None:
        args.curriculum = not fixed and (args.start_level is not None or saved is not None or (server and not ckpt))
    course = None
    if args.curriculum:
        if fixed:
            raise ValueError("Choose a curriculum or fixed terrain/difficulty")
        if saved is not None:
            course = Curriculum(**dict(saved, precision_stones=args.precision_stones))
            if args.window is not None and args.window != course.window:
                raise ValueError("Use a new run to change the saved episode window")
        else:
            course = Curriculum(level=args.start_level if args.start_level is not None else 0,
                                window=args.window if args.window is not None else (2048 if args.stable else 64),
                                stable=args.stable, precision_stones=args.precision_stones)
        course.apply(env)
    elif args.start_level is not None or args.window is not None:
        raise ValueError("--start-level and --window require a curriculum")
    T1Env(**env)  # Validate before spawning workers.
    return start, end, env, course


@contextmanager
def locked_run(folder):
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another trainer is writing {folder}") from None
        yield


@contextmanager
def stop_request():
    requested = []
    def stop(signum, frame):
        requested.append(signum)
    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield requested
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def save(path, payload):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def recover_log(path, start):
    """Keep orphaned rows from a hard stop separate from the resumed timeline."""
    if not path.exists():
        return
    with path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                return
            try:
                if line.endswith(b"\n") and json.loads(line)["iteration"] <= start:
                    continue
            except (ValueError, TypeError, KeyError):
                pass
            # Save the tail before replacing the active log, including partial lines.
            path.with_name(f"interrupted_{time.time_ns()}.jsonl").write_bytes(line + f.read())
            f.seek(0)
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_bytes(f.read(offset))
            tmp.replace(path)
            return


def run(args, server=False):
    if args.fresh:
        if args.resume:
            raise ValueError("--fresh cannot be combined with --resume")
        if any(p.name != ".training.lock" for p in args.out.iterdir()):
            raise ValueError("--fresh requires an empty output directory")
    latest = args.out / "latest.pt"
    if server and args.resume is None and latest.exists():
        args.resume = latest
    if latest.exists() and (not args.resume or args.resume.resolve() != latest.resolve()):
        raise ValueError(f"Use --resume {latest} or a new output directory")
    if args.resume and not args.resume.is_file():
        raise ValueError(f"Missing checkpoint {args.resume}")
    ckpt = torch.load(args.resume, weights_only=True, map_location="cpu") if args.resume else {}
    if (args.precision_stones and args.resume and not (ckpt.get("curriculum") or {}).get("precision_stones")
            and args.resume.resolve().parent == args.out.resolve()):
        raise ValueError("Preserve the baseline checkpoint. Use a new --out directory for precision stones")
    start, end, env, course = configure(args, ckpt, server)
    if start >= end:
        print(f"Already at update {start}, target {end}. Use --until or --iterations to extend.")
        return
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed + start)
    model = T1Policy(args.profile, camera=env["camera"]).to(args.device)
    optimizer = make_optimizer(model, args.lr)
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    samples = ckpt.get("total_samples", 0)
    del ckpt
    training = {k: getattr(args, k) for k in ("num_envs", "steps", "epochs", "minibatches", "seed", "lr", "batch_envs", "replay", "engine", "target_kl")}
    training["tof_sampling"] = depth.sampling_info(env["camera"])
    cfg = dict(vars(args), env=env, start=start, end=end, tof_sampling=training["tof_sampling"],
               torch=str(torch.__version__),
               course=course.state() if course else None)
    print(json.dumps(cfg, default=str), file=sys.stderr, flush=True)
    (args.out / f"config_{start}.json").write_text(json.dumps(cfg, default=str, indent=2) + "\n")
    with ExitStack() as stack:
        writer = None
        if args.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise ValueError("Install tensorboard or pass --no-tensorboard") from exc
            writer = stack.enter_context(SummaryWriter(str(args.out / "tb"), purge_step=start + 1, flush_secs=15))
        metrics_path = args.out / "metrics.jsonl"
        recover_log(metrics_path, start)
        log = stack.enter_context(metrics_path.open("a", buffering=1))
        stream = Stream.start(model, args.num_envs, env, args.seed + start * args.num_envs, args.workers, course, args.engine)
        stack.callback(stream.envs.close)
        if args.engine == "mjx-warp":
            stream.envs.fault_log = args.out / "numeric_faults.jsonl"
        stop = stack.enter_context(stop_request())
        for iteration in range(start + 1, end + 1):
            if args.engine == "mjx-warp":
                stream.envs.iteration = iteration
            begin = time.perf_counter()
            initial, batch = collect(model, stream, args.steps, compact=args.replay == "packed")
            if args.device.startswith("cuda"):
                # Keep pending rollout work out of the measured update time.
                torch.cuda.synchronize(args.device)
            collected = time.perf_counter()
            metrics = update(model, optimizer, initial, batch, args.epochs, args.batch_envs,
                             packed=args.replay == "packed", minibatches=args.minibatches, target_kl=args.target_kl)
            del initial, batch  # Free rollout storage before collecting the next one.
            finish = time.perf_counter()
            samples += args.num_envs * args.steps
            metrics.update(stream.tracker.metrics(), total_samples=samples, collect_s=collected-begin,
                           update_s=finish-collected, samples_per_s=args.num_envs * args.steps / (finish-begin))
            if args.device.startswith("cuda"):
                if args.engine == "mjx-warp":
                    free, total = torch.cuda.mem_get_info(args.device)
                    metrics["device_used_mib"] = (total - free) / 2**20
                metrics["peak_cuda_mib"] = torch.cuda.max_memory_allocated(args.device) / 2**20
            line = json.dumps(dict(iteration=iteration, **metrics), allow_nan=False)
            archive = args.archive_every and iteration % args.archive_every == 0
            stopping = bool(stop)
            if archive or iteration % args.save_every == 0 or iteration == end or stopping:
                state = dict(iteration=iteration, profile=model.profile, training=training, env=env,
                             total_samples=samples, curriculum=course.state() if course else None,
                             model=model.state_dict(), optimizer=optimizer.state_dict())
                save(latest, state)
                if archive:
                    save(args.out / f"update_{iteration:07d}.pt", state)
            print(line, file=log)
            print(line, flush=True)
            if writer:
                for key, value in metrics.items():
                    writer.add_scalar(key, value, iteration)
            if stopping:
                print(f"Stopped after update {iteration}. Saved {latest}", file=sys.stderr)
                break


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    server = argv[:1] == ["server"]
    if server or argv[:1] == ["train"]:
        argv.pop(0)
    p = parser(server)
    args = p.parse_args(argv)
    try:
        with locked_run(args.out):
            run(args, server)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
