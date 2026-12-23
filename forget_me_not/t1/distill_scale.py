"""Size Toy Trot distillation with isolated, real rollout + backward probes."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile


def _arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--toy-root", type=Path, required=True)
    p.add_argument("--from-run", type=Path, required=True, help="Source directory with latest.pt and frozen_teacher.pt")
    p.add_argument("--out", type=Path, required=True, help="New, non-existent student directory")
    p.add_argument("--robot-mesh-dir", type=Path)
    p.add_argument("--target-gib", type=float, default=20., help="Target footprint of training on a dedicated GPU")
    p.add_argument("--until", type=int, default=5000)
    p.add_argument("--probe-iters", type=int, default=4)
    p.add_argument("--batch-envs", type=int, default=64)
    p.add_argument("--max-envs", type=int, default=4096)
    p.add_argument("--no-teacher-graph", action="store_true")
    p.add_argument("--no-fused-tof", action="store_true")
    p.add_argument("--plateau-assist", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--precision-distill", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--tune-only", action="store_true", help="Prepare a clean fork and print its resume command")
    args = p.parse_args(argv)
    if not (math.isfinite(args.target_gib) and args.target_gib >= 1 and args.probe_iters >= 3
            and args.max_envs >= 256 and 1 <= args.batch_envs <= args.max_envs):
        p.error("Expected a positive GPU budget, at least 3 probe iterations and >=256 lanes")
    if args.out.exists():
        p.error("Use a new --out. The source run is read-only")
    return args


def _snapshot(source, frozen):
    """Read one atomic checkpoint, even if another trainer replaces latest.pt."""
    import torch
    from .distill import SYNC_PRESET, TASK, digest
    with (source / "latest.pt").open("rb") as f:
        checkpoint = torch.load(f, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if (cfg["task"] != TASK or cfg.get("preset") not in ("trot-precision", SYNC_PRESET)
            or "ppo" in cfg or "optimizer" not in checkpoint or "course" not in checkpoint):
        raise ValueError("Expected a resumable precision Trot student, including optimizer and course")
    shutil.copyfile(source / "frozen_teacher.pt", frozen)
    if digest(frozen) != cfg["teacher_sha256"]:
        raise ValueError("Source teacher does not match student")
    return checkpoint


def _check_budget(target_gib):
    # Do not keep a second CUDA context alive throughout the probes.
    text = subprocess.check_output([sys.executable, "-c",
        "import torch; print(*torch.cuda.mem_get_info(), torch.cuda.device_count())"], text=True)
    free, total, count = map(int, text.splitlines()[-1].split())
    if count != 1 or total < (target_gib + 1.5) * 2**30 or free < (target_gib + 1.) * 2**30:
        raise RuntimeError(f"Select one free GPU for a {target_gib:g} GiB target. "
                           f"Visible GPUs {count}, available {free/2**30:.2f} of {total/2**30:.2f} GiB")


def _fork(checkpoint, frozen, output, lanes):
    """Explicit data-parallel resize, keeping all labels, optimizer and course counters."""
    from .distill import save
    cfg = checkpoint["config"]
    start = checkpoint["iteration"]
    collected = checkpoint.get("steps_collected", start * cfg["num_envs"] * cfg["steps"])
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(frozen, output / "frozen_teacher.pt")
    save(output / "latest.pt", dict(checkpoint, config=dict(cfg, num_envs=lanes),
                                    steps_collected=collected,
                                    scale_origin=dict(iteration=start, num_envs=cfg["num_envs"], steps=collected)))


def _command(args, cfg, output, lanes, until, *, probe):
    opts = ["--toy-root", str(args.toy_root.resolve()), "--resume", str(output.resolve() / "latest.pt"),
            "--preset", cfg["preset"], "--fast-distill", "--num-envs", str(lanes),
            "--batch-envs", str(args.batch_envs), "--until", str(until),
            "--profile-every", "1" if probe else "25"]
    for key in ("seed", "steps", "layout_iters", "teacher_only_iters", "anneal_iters", "vision_dr"):
        opts.extend(("--" + key.replace("_", "-"), str(cfg[key])))
    if args.robot_mesh_dir:
        opts.extend(("--robot-mesh-dir", str(args.robot_mesh_dir.resolve())))
    if args.no_teacher_graph:
        opts.append("--no-teacher-graph")
    if args.no_fused_tof:
        opts.append("--no-fused-tof")
    for key in ("plateau_assist", "precision_distill"):
        value = getattr(args, key, None)
        if value is not None:
            opts.append(("--" if value else "--no-") + key.replace("_", "-"))
    if probe:
        opts.append("--no-tensorboard")
    return opts


def _summarize(rows, lanes):
    """Count the full first-iteration footprint but exclude capture from throughput."""
    if any(r["num_envs"] != lanes or r["student_updates"] <= 0 or r["physics_replays_this_iter"] <= 0
           or r["valid_samples"] != lanes * r["rollout"] or r["teacher_only"]["faults"]
           or r["student_only"]["faults"] for r in rows):
        raise RuntimeError("Invalid sample, reset fault, stopped optimizer or missing physics graph in size probe")
    if any(r["teacher_graph"] and not r["teacher_graph_replays_this_iter"] for r in rows):
        raise RuntimeError("Teacher graph did not replay")
    fields = ("device_sample_used_mib", "device_update_used_mib")
    used = max(r[k] for r in rows for k in fields)
    steady = {k: statistics.median(r[k] for r in rows[1:]) for k in
              ("steps_per_second", "sample_s", "update_s", "sample_camera_s", "sample_teacher_s",
               "sample_student_s", "sample_env_s", "sample_other_s")}
    return dict(lanes=lanes, used_mib=used, free_mib=round(rows[0]["device_total_mib"] - used, 1),
                torch_peak_mib=max(r["torch_peak_mib"] for r in rows), **steady)


def _probe(args, checkpoint, frozen, folder, lanes):
    """Never recover a failed CUDA capture or allocator in the same process."""
    _fork(checkpoint, frozen, folder, lanes)
    options = _command(args, checkpoint["config"], folder, lanes, checkpoint["iteration"] + args.probe_iters,
                       probe=True)
    log = folder / "probe.log"
    print(f"Probing {lanes} lanes × {checkpoint['config']['steps']} ticks, replay {args.batch_envs}", flush=True)
    with log.open("w") as stream:
        proc = subprocess.run([sys.executable, "-m", "forget_me_not.t1.distill", *options],
                              stdout=stream, stderr=subprocess.STDOUT)
    if proc.returncode:
        tail = log.read_text(errors="replace")[-6000:]
        if any(token in tail.lower() for token in ("cuda out of memory", "cuda_error_out_of_memory",
                                                   "failed to allocate", "cudaerrormemoryallocation")):
            return dict(lanes=lanes, failed="oom")
        if not args.no_teacher_graph and "Teacher capture failed" in tail:
            print(tail[-1200:], file=sys.stderr)
            print("Restarting isolated probes with --no-teacher-graph. Physics graph stays on.", flush=True)
            args.no_teacher_graph = True
            return dict(lanes=lanes, failed="teacher_capture")
        raise RuntimeError(f"Training probe exited {proc.returncode}\n{tail}")
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    if len(rows) != args.probe_iters:
        raise RuntimeError("Probe did not complete all training iterations")
    return _summarize(rows, lanes)


def _tune(args, probe):
    # Aim just below the budget. Keep room for later maps and transient Warp buffers.
    budget = args.target_gib * 1024
    trials = []
    for attempt in range(2):
        low, high = 2, args.max_envs // 128
        size = min(8, high)
        good, tested = [], set()
        while size not in tested and size >= 2:
            tested.add(size)
            result = probe(size * 128, len(trials))
            trials.append(result)
            print(json.dumps(result), flush=True)
            if result.get("failed") == "teacher_capture":
                if attempt:
                    raise RuntimeError("Repeated graph failure during sizing")
                break  # restart the comparison with one consistent execution mode
            if result.get("failed") or result["used_mib"] > budget or result["free_mib"] < 1536:
                high = size - 1
            else:
                good.append(result)
                low = size + 1
            if low <= high:
                size = min(2 * size, (low + high) // 2)
            elif good:
                # A rounded lane count can be faster than its larger neighbor.
                size = max(r["lanes"] for r in good) // 128 - 1
            else:
                size = 0
        else:
            break
    if not good:
        raise RuntimeError("No safe measured configuration. Use a free GPU or lower --batch-envs")
    near = [r for r in good if r["used_mib"] >= .95 * budget]
    # Prefer throughput in the target band. If resolution is insufficient
    # take the closest measured safe configuration, never an untested estimate.
    best = max(near, key=lambda r: r["steps_per_second"]) if near else max(good, key=lambda r: r["used_mib"])
    return best, trials


def main(argv=None):
    args = _arguments(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fmn-sizing-") as scratch:
        frozen = Path(scratch) / "teacher.pt"
        ck = _snapshot(args.from_run, frozen)
        if args.until <= ck["iteration"]:
            raise ValueError("--until must exceed the source checkpoint iteration")
        _check_budget(args.target_gib)
        def probe(lanes, _):
            with tempfile.TemporaryDirectory(dir=scratch) as root:
                return _probe(args, ck, frozen, Path(root) / "trial", lanes)
        best, trials = _tune(args, probe)
        _fork(ck, frozen, args.out, best["lanes"])
    options = _command(args, ck["config"], args.out, best["lanes"], args.until, probe=False)
    command = shlex.join(["./t1.sh", "lab", "toys-distill", *options])
    report = dict(source=str(args.from_run.resolve()), iteration=ck["iteration"], target_gib=args.target_gib,
                  batch_envs=args.batch_envs, trials=trials, chosen=best, resume=command)
    (args.out / "sizing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected {best['lanes']} lanes, {best['used_mib']/1024:.2f} GiB on device.\n{command}", flush=True)
    if not args.tune_only:
        _check_budget(args.target_gib)
        os.execv(sys.executable, [sys.executable, "-m", "forget_me_not.t1.distill", *options])


if __name__ == "__main__":
    main()
