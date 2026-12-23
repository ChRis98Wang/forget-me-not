"""Fork a Trot student with action conditioning on its own predicted foot placements."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile


def _arguments(argv):
    p = argparse.ArgumentParser(prog="./t1.sh lab toys-distill-plan", description=__doc__)
    p.add_argument("--toy-root", type=Path, required=True)
    p.add_argument("--from-run", type=Path, required=True, help="Read-only Trot run with latest.pt and frozen_teacher.pt")
    p.add_argument("--out", type=Path, required=True, help="New experiment B directory")
    p.add_argument("--control-out", type=Path, help="Also prepare A from exactly the same snapshot. Launch A separately")
    p.add_argument("--until", type=int, default=10000, help="Total iterations including the source checkpoint")
    p.add_argument("--robot-mesh-dir", type=Path, help="Original T1 link meshes if used in the source")
    p.add_argument("--batch-envs", type=int, help="Replay chunk size, inherited from sizing.json or 64")
    p.add_argument("--teacher-graph", action=argparse.BooleanOptionalAction)
    p.add_argument("--fused-tof", action=argparse.BooleanOptionalAction)
    p.add_argument("--plateau-assist", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--precision-distill", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prepare-only", action="store_true", help="Prepare checkpoints and print commands without training")
    args = p.parse_args(argv)
    args.from_run = args.from_run.resolve(strict=True)
    destinations = [args.out] + ([args.control_out] if args.control_out else [])
    used = [args.from_run]
    for path in destinations:
        resolved = path.resolve()
        if path.is_symlink() or path.exists() or any(
                resolved.is_relative_to(other) or other.is_relative_to(resolved) for other in used):
            p.error("Use new, separate output directories outside --from-run")
        used.append(resolved)
    return args


def _settings(args, cfg):
    """Recover performance switches and check the original robot and sensor geometry."""
    from .distill import _vision_geometry, digest
    if digest(args.toy_root / "assets/t1.xml") != cfg["robot_sha256"]:
        raise ValueError("Robot does not match source student")
    sizing = args.from_run / "sizing.json"
    meta = json.loads(sizing.read_text()) if sizing.is_file() else {}
    opts = shlex.split(meta.get("resume", ""))  # Never execute stored commands.
    if args.batch_envs is None:
        args.batch_envs = meta.get("batch_envs", 64)
    if type(args.batch_envs) is not int or args.batch_envs < 1:
        raise ValueError("Expected positive --batch-envs")
    args.no_teacher_graph = not args.teacher_graph if args.teacher_graph is not None else "--no-teacher-graph" in opts
    args.no_fused_tof = not args.fused_tof if args.fused_tof is not None else "--no-fused-tof" in opts
    if args.plateau_assist and round(cfg["num_envs"] * cfg.get("demo_fraction", 0)) < 1:
        raise ValueError("This source has no demonstration lanes. Use --no-plateau-assist")
    args.sync_read = cfg.get("sync_read", False)
    if args.robot_mesh_dir is None and "--robot-mesh-dir" in opts:
        args.robot_mesh_dir = Path(opts[opts.index("--robot-mesh-dir") + 1])
    _vision_geometry(args, cfg)


def main(argv=None):
    args = _arguments(argv)
    from .distill import digest, save, upgrade_plan_checkpoint
    from .distill_scale import _command, _snapshot

    with tempfile.TemporaryDirectory(prefix="fmn-plan-") as scratch, ExitStack() as rollback:
        # Pin the bytes once. Even a concurrent replacement of latest.pt cannot split the pair.
        root = Path(scratch)
        original = root / "latest.pt"
        frozen = root / "teacher.pt"
        shutil.copyfile(args.from_run / "latest.pt", original)
        (root / "frozen_teacher.pt").symlink_to(args.from_run / "frozen_teacher.pt")
        ck = _snapshot(root, frozen)
        if args.until <= ck["iteration"]:
            raise ValueError("--until must exceed the source checkpoint iteration")
        cfg = ck["config"]
        _settings(args, cfg)
        plan = upgrade_plan_checkpoint(ck)
        origin = dict(source=str(args.from_run), source_sha256=digest(original), iteration=ck["iteration"],
                      teacher_sha256=cfg["teacher_sha256"], batch_envs=args.batch_envs)
        jobs = []
        for directory, variant in ((args.control_out, "A"), (args.out, "B")):
            if directory is None:
                continue
            # Reserve exclusively, including against a concurrent launch with identical arguments.
            directory.mkdir(parents=True, exist_ok=False)
            rollback.callback(directory.rmdir)
            for name in ("frozen_teacher.pt", "latest.pt.tmp", "latest.pt", "plan_fork.json"):
                rollback.callback((directory / name).unlink, missing_ok=True)
            shutil.copyfile(frozen, directory / "frozen_teacher.pt")
            if variant == "B":
                save(directory / "latest.pt", plan)
            else:
                shutil.copyfile(original, directory / "latest.pt")
            options = _command(args, cfg, directory, cfg["num_envs"], args.until, probe=False)
            resume = shlex.join(["./t1.sh", "lab", "toys-distill", *options])
            record = dict(**origin, variant=variant, plan_action=variant == "B", resume=resume)
            (directory / "plan_fork.json").write_text(json.dumps(record, indent=2) + "\n")
            jobs.append((variant, resume))
        rollback.pop_all()
    for variant, command in jobs:
        print(f"Experiment {variant} from iteration {origin['iteration']}\n{command}", flush=True)
    if not args.prepare_only:
        # Only B starts here. A must be explicitly launched on its own GPU.
        os.execv(sys.executable, [sys.executable, "-m", "forget_me_not.t1.distill", *options])


if __name__ == "__main__":
    main()
