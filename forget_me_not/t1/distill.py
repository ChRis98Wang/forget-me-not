"""Register the single-traverse Toy teacher/student experiment on the T1 Lab CLI."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time


TASK = "toys-distill"
SYNC_PRESET = "trot-precision-sync"
DEFAULT_AUX = dict(terrain_weight=.02, risk_weight=.05, foothold_weight=0.)
VISION_SEED_MODES = ("legacy", "layout")
TOY_SHAPES = ("classic", "rich")
# Numeric event tags for readers that cannot recover strings from scalars.
TB_STATES = dict(task=(TASK,), curriculum=("fixed", "progressive"),
                 course_decision=("collect", "hold", "pass", "promote", "complete"),
                 profile=("small", "paper"), vision_dr=("off", "v25"), vision_seed_mode=VISION_SEED_MODES,
                 toy_shapes=TOY_SHAPES, gait=("cat-smooth", "trot-precision"),
                 contact_cone=("pyramidal", "elliptic"))


def _student_cone(sync_read):
    return "elliptic" if sync_read else "pyramidal"


def _schedule(parser, args):
    """Preserve the old CLI outside the opt-in long Trot rollout."""
    if args.preset:
        if args.init_student or args.ppo_from or args.eval_student or args.eval_teacher or args.select_teacher:
            parser.error(f"--preset {args.preset} is for a new student or its own --resume")
        if args.toys is not None or args.course_max_toys not in (None, 80):
            parser.error(f"--preset {args.preset} requires the 4 to 80 toy curriculum")
        if args.steps is None:
            args.steps = 128
        if args.steps not in (32, 64, 128):
            parser.error("Use 32, 64 or 128 control steps for the precision Trot preset")
        args.course_max_toys = 80
        args.progressive_dr = True
        args.adaptive_course = not args.smoke
        if args.delta_weight is None and not args.resume:
            args.delta_weight = .3
        if args.foothold_weight is None and not args.resume:
            args.foothold_weight = .01
        # Keep map duration and the end of the hand-off fixed in 50 Hz
        # ticks. A control-authority change takes effect on the next reset.
        scale = args.steps // 32
    else:
        scale = 1
        if args.steps is None:
            args.steps = 32
    if args.layout_iters is None:
        args.layout_iters = 100 // scale
    if args.batch_envs is None:
        args.batch_envs = 64 if args.fast_distill else 32 // scale
    if args.teacher_only_iters is None:
        args.teacher_only_iters = math.ceil(250 / scale)
    if args.anneal_iters is None:
        args.anneal_iters = 1250 // scale
    if args.save_every is None:
        args.save_every = 100 // scale
    if args.until is None:
        args.until = 20000 // scale if args.preset else 5000


def options(argv=None):
    parser = argparse.ArgumentParser(prog="./t1.sh lab toys-distill", description=__doc__)
    parser.add_argument("--toy-root", required=True, type=Path, help="Toy C-DR Lab checkout with assets/t1.xml")
    parser.add_argument("--preset", choices=("trot-precision", SYNC_PRESET),
                        help="Trot students with adaptive gates and staged DR, 4 to 80 toys. "
                             "The sync variant uses exposure timing, 50 Hz memory reads and elliptic contacts.")
    parser.add_argument("--teacher", action="append", type=Path, default=[],
                        help="Frozen Waypoint Cat or precision Trot. Repeat with --eval-teacher or --select-teacher.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Resume a student latest.pt in its own directory")
    mode.add_argument("--init-student", type=Path, help="Reuse a distilled policy in a new run with a fresh course")
    mode.add_argument("--ppo-from", type=Path, help="Start autonomous PPO + imitation from a distilled student")
    parser.add_argument("--ppo-weight", type=float, default=None)
    parser.add_argument("--ppo-std", type=float, default=None, help="Exploration in normalized command units")
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--delta-weight", type=float, help="Match adjacent teacher joint-command increments")
    parser.add_argument("--progressive-dr", action="store_true", help="Increase physics and V25 heavy shares by level")
    parser.add_argument("--progressive-timeout", action=argparse.BooleanOptionalAction,
                        help="22 s through 12 toys, 20 s through 32, then 18 s (default for new courses only)")
    parser.add_argument("--finish-lead-m", type=float, choices=(0., .15),
                        help="Lead of the last waypoint beyond the unchanged finish line (default 0.15 m)")
    parser.add_argument("--fan-fov-deg", type=int, choices=(60, 112), help="Full fan angle in degrees (default 112)")
    parser.add_argument("--toy-shapes", choices=TOY_SHAPES,
                        help="Geometry preset. Defaults to the checkpoint's preset, classic for old checkpoints")
    parser.add_argument("--adaptive-course", action="store_true",
                        help="Calibrate from four toys and bound teacher-relative gates by level")
    mode.add_argument("--eval-student", type=Path, help="Evaluate a student without the teacher")
    parser.add_argument("--ablate-plan", action="store_true",
                        help="Evaluate a plan student with only its swing correction removed")
    parser.add_argument("--eval-full-dr", action="store_true",
                        help="Stress-test --eval-student using full deploy physics and heavy V25 on every lane")
    mode.add_argument("--eval-teacher", action="store_true", help="Score teachers on equal first-episode budgets")
    mode.add_argument("--smoke", action="store_true", help="Two short updates in an isolated directory")
    mode.add_argument("--select-teacher", action="store_true",
                      help="Freeze and compare two or more teachers on matched 4/16/64/80-toy layouts")
    parser.add_argument("--teacher-selection", type=Path, help="Use the verified winner in selection.json")
    parser.add_argument("--teacher-toys", type=int,
                        help="Require this training toy count in the frozen teacher. Does not set scene difficulty.")
    parser.add_argument("--demo-fraction", type=float,
                        help="Fraction of lanes reserved for whole teacher episodes per map (new runs: 0.125)")
    parser.add_argument("--plateau-assist", action=argparse.BooleanOptionalAction, default=None,
                        help="Temporarily increase whole-episode demonstrations after repeated gentle-gate misses. "
                             "Off by default, inherited on resume. Only autonomous student episodes can promote.")
    parser.add_argument("--precision-distill", action=argparse.BooleanOptionalAction, default=None,
                        help="Match command-space feet and emphasize the six decisions before student contact. "
                             "Off by default, inherited on resume. Training only.")
    parser.add_argument("--swing-weight", type=float,
                        help="Relative swing/stance joint imitation weight, normalized per step (new runs: 2)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=("small", "paper"), default="paper")
    parser.add_argument("--vision-dr", choices=("v25", "off"), default="v25")
    parser.add_argument("--vision-seed-mode", choices=VISION_SEED_MODES,
                        help="ToF seeds per layout (new runs) or legacy shifted lanes. Student eval defaults to the checkpoint.")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fast-distill", action="store_true",
                        help="Batch frozen plans, update live memories in place and replay larger student chunks")
    parser.add_argument("--teacher-graph", action=argparse.BooleanOptionalAction, default=None,
                        help="Capture deterministic teacher plans and supervision on CUDA (default with --fast-distill)")
    parser.add_argument("--fused-tof", action=argparse.BooleanOptionalAction, default=None,
                        help="Fuse V25 camera processing on CUDA (default with --fast-distill)")
    parser.add_argument("--profile-every", type=int, default=0,
                        help="Time sampling stages in the first and every Nth training iteration (0 disables)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--toys", type=int, help="Fixed toy count. Omit for a course from 4 or evaluation at 64.")
    parser.add_argument("--course-max-toys", type=int, choices=(80, 96),
                        help="Last student level. Defaults to 80 for an 80-toy teacher, otherwise 96.")
    parser.add_argument("--teacher-reference", type=Path, action="append", default=[],
                        help="Optional --eval-teacher evaluation.json to cap thresholds at 24+ toys. Repeat per level.")
    parser.add_argument("--calibrate-course", action="store_true",
                        help="On first reaching each 24+ level, evaluate this frozen teacher on separate deploy layouts")
    parser.add_argument("--layouts", type=int, default=3, help="Holdout layouts per evaluation")
    parser.add_argument("--robot-mesh-dir", type=Path,
                        help="T1-V2 link STLs for exposure-aligned self-occlusion in the sync student camera")
    parser.add_argument("--layout-iters", type=int, help="Training updates per map")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--until", type=int, help="Total student iterations")
    parser.add_argument("--steps", type=int, help="Rollout length (32 normally, 128 for the Trot preset)")
    parser.add_argument("--batch-envs", type=int, help="Replay lanes per chunk (32 normally, 8 at Trot 128, 64 with --fast-distill)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--terrain-weight", type=float, help="Training-only foot height loss (new runs: 0.02)")
    parser.add_argument("--foothold-weight", type=float,
                        help="Swing-plan offset supervision (0.01 in the precision preset, otherwise off)")
    parser.add_argument("--risk-weight", type=float, help="Training-only contact BCE (new runs: 0.05)")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--teacher-only-iters", type=int)
    parser.add_argument("--anneal-iters", type=int)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    args.default_foothold = args.foothold_weight is None
    if args.ablate_plan and not args.eval_student:
        parser.error("--ablate-plan is only for --eval-student")
    _schedule(parser, args)
    args.contact_cone = _student_cone(args.preset == SYNC_PRESET)
    if args.lr is None:
        args.lr = 1e-5 if args.ppo_from else 1e-4
        args.default_lr = True
    else:
        args.default_lr = False
    if args.ppo_from and args.demo_fraction:
        parser.error("PPO forbids teacher demonstrations")
    if not args.ppo_from and any(x is not None for x in (args.ppo_std, args.ppo_epochs, args.ppo_weight)):
        parser.error("Set PPO hyperparameters only at the start of --ppo-from")
    if args.delta_weight is not None and (args.delta_weight < 0 or not math.isfinite(args.delta_weight)):
        parser.error("Invalid action delta weight")
    if args.select_teacher:
        if args.toys is not None or args.layouts < 2 or len(args.teacher) < 2:
            parser.error("--select-teacher requires multiple --teacher files, >=2 layouts and no --toys")
        args.eval_teacher = True
    args.eval = args.eval_teacher or args.eval_student is not None
    if args.precision_distill and (args.eval or args.ppo_from):
        parser.error("--precision-distill is for supervised distillation only")
    if args.profile_every < 0:
        parser.error("--profile-every must be nonnegative")
    if args.eval and (args.fast_distill or args.teacher_graph or args.fused_tof or args.profile_every):
        parser.error("Distillation optimizations are for training only. Evaluation uses the reference path")
    fast_gpu = args.fast_distill and args.device.startswith("cuda")
    if args.teacher_graph is None:
        args.teacher_graph = fast_gpu
    if args.teacher_graph and not fast_gpu:
        parser.error("--teacher-graph requires --fast-distill on CUDA")
    if args.fused_tof is None:
        args.fused_tof = fast_gpu and args.vision_dr == "v25"
    if args.fused_tof and (args.vision_dr != "v25" or not args.device.startswith("cuda")):
        parser.error("--fused-tof requires V25 on CUDA")
    if args.robot_mesh_dir is not None and (args.eval_teacher or not (
            args.preset == SYNC_PRESET or args.eval_student or args.ppo_from or args.init_student or args.resume)):
        parser.error("--robot-mesh-dir requires a sync student")
    if args.eval_full_dr:
        if not args.eval_student or args.vision_dr != "v25":
            parser.error("--eval-full-dr requires --eval-student and V25 vision")
        args.full_share = 1.
    if args.eval_teacher and args.vision_seed_mode is not None:
        parser.error("--vision-seed-mode only applies to students")
    args.expected_sha = None
    if args.teacher_selection:
        if args.teacher or args.eval:
            parser.error("--teacher-selection supplies the teacher for training. Do not mix with --teacher or eval")
        choice = json.loads(args.teacher_selection.read_text())
        winner = choice.get("winner")
        if (choice.get("task") != TASK or not winner or not winner.get("eligible")
                or not winner.get("sha256") or not winner.get("checkpoint")):
            parser.error("No qualified frozen teacher in selection report")
        args.teacher = [Path(winner["checkpoint"])]
        args.expected_sha = winner["sha256"]
        chosen = choice.get("toy_shapes", "classic")
        if chosen not in TOY_SHAPES or args.toy_shapes not in (None, chosen):
            parser.error("Use the same toy shapes as the teacher selection")
        args.toy_shapes = chosen
    if args.demo_fraction is not None and not 0 <= args.demo_fraction < 1:
        parser.error("--demo-fraction must be in [0,1)")
    if args.swing_weight is not None and (not math.isfinite(args.swing_weight) or args.swing_weight <= 0):
        parser.error("--swing-weight must be finite and positive")
    for key, default in DEFAULT_AUX.items():
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("Auxiliary weights must be finite and non-negative")
        if args.eval:
            setattr(args, key, 0.)
        elif value is None and not args.resume:
            setattr(args, key, default)
    args.curriculum = args.toys is None and not args.eval
    if args.plateau_assist and (not args.curriculum or args.ppo_from):
        parser.error("--plateau-assist requires distillation with a student curriculum")
    if not args.resume:
        if args.progressive_timeout is None:
            args.progressive_timeout = args.curriculum
        if args.finish_lead_m is None and not args.preset:
            args.finish_lead_m = .15
        if args.fan_fov_deg is None and not args.preset:
            args.fan_fov_deg = 112
    if args.select_teacher and args.progressive_timeout:
        parser.error("--select-teacher requires the standard 18 s timeout")
    if args.adaptive_course:
        args.calibrate_course = True
    if args.progressive_dr and (not args.curriculum or args.vision_dr != "v25"):
        parser.error("--progressive-dr requires a student course with V25 vision")
    if args.course_max_toys is not None and not args.curriculum:
        parser.error("--course-max-toys requires progressive training without --toys")
    if args.calibrate_course and (not args.curriculum or args.layouts < 2):
        parser.error("--calibrate-course requires progressive training and >=2 layouts")
    if args.teacher_toys is not None and (args.eval_student or not 1 <= args.teacher_toys <= 128):
        parser.error("--teacher-toys requires a teacher and a count between 1 and 128")
    parent = args.resume or args.ppo_from or args.init_student
    if parent and not args.teacher:
        frozen = parent.parent / "frozen_teacher.pt"
        if frozen.is_file():
            args.teacher = [frozen]
    if args.teacher_reference and not args.curriculum:
        parser.error("--teacher-reference requires curriculum training without --toys")
    if args.toys is None:
        args.toys = 4 if args.curriculum else 64
    if args.eval_student:
        if args.teacher:
            parser.error("--eval-student takes no --teacher")
    elif not args.teacher or (not args.eval_teacher and len(args.teacher) != 1):
        parser.error("provide exactly one --teacher for distillation or one or more for --eval-teacher")
    if args.seed is None:
        args.seed = 890001 if args.eval else 31517
    if args.num_envs is None:
        args.num_envs = 4 if args.smoke else 256
    if args.smoke:
        args.until, args.layout_iters, args.steps, args.batch_envs = 2, 1, 12, 4
        args.teacher_only_iters, args.anneal_iters, args.tensorboard = 1, 1, False
        args.out = Path(tempfile.mkdtemp(prefix="t1-toys-distill-"))
    if args.device == "cpu":
        args.lab_graph = False
    if (not 1 <= args.toys <= 128 or args.seed < 0 or args.teacher_only_iters < 0 or
            min(args.num_envs, args.steps, args.batch_envs, args.until, args.save_every,
                args.anneal_iters, args.layout_iters, args.layouts) < 1 or not math.isfinite(args.lr)
            or args.lr <= 0 or (args.steps < 2 and args.lab_graph)):
        parser.error("Invalid size, schedule, seed, learning rate or toy count")
    if not args.eval and not args.curriculum:
        print("Fixed difficulty (--toys). Omit --toys on a new run for the student curriculum.", flush=True)
    if args.resume:
        args.resume = args.resume.resolve(strict=True)
        if args.resume.name != "latest.pt" or (args.out and args.out.resolve() != args.resume.parent):
            parser.error("Resume from the original training directory's latest.pt")
        args.out = args.resume.parent
    if args.out is None and args.preset == SYNC_PRESET:
        args.out = Path("runs/t1_lab31_toys_distill_sync")
    if args.out is None:
        args.out = Path("runs") / ("t1_lab31_toys_eval_" + time.strftime("%Y%m%d_%H%M%S") if args.eval
                                   else "t1_lab31_toys_distill")
    return args


def resolve_toy(root):
    root = root.expanduser().resolve(strict=True)
    for path in ("t1/learner.py", "qyro_t1/lab_env.py", "assets/t1.xml"):
        if not (root / path).is_file():
            raise FileNotFoundError(f"Missing {root / path}. Use Toy experiment/isaaclab-3.1-cat-c-dr")
    sys.path.insert(0, str(root))
    for name in ("t1", "qyro_t1"):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve().parent != root / name:
            raise ImportError(f"Different checkout already owns {name}")
    return root


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _vision_geometry(args, parent=None):
    """Bind simulated mesh assets to a run, without storing machine-local paths."""
    path = getattr(args, "robot_mesh_dir", None)
    if not args.sync_read and path is not None:
        raise ValueError("Only sync students support T1 link meshes")
    geometry = dict(renderer="warp_toy_mesh" if args.sync_read else "warp_toy_bvh")
    if path is not None:
        filenames = [f"{leg}_{link}_Link.STL" for leg in ("FL", "FR", "RL", "RR")
                     for link in ("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT")]
        signature = hashlib.sha256()
        for name in filenames:
            signature.update(name.encode() + b"\0" + digest(path / name).encode())
        geometry.update(robot_mesh_sha256=signature.hexdigest())
    if parent is not None and geometry != parent.get("vision_geometry", {"renderer": "warp_toy_bvh"}):
        raise ValueError("Camera geometry changed. Supply the original --robot-mesh-dir for this student")
    args.vision_geometry = geometry
    return geometry


def _check_teacher(args, teacher):
    if args.expected_sha is not None and teacher.sha256 != args.expected_sha:
        raise ValueError("Selected teacher file changed after evaluation")
    if args.teacher_toys is not None and args.teacher_toys != teacher.toys:
        raise ValueError(f"Expected {args.teacher_toys}-toy teacher, checkpoint reports {teacher.toys}")
    if args.preset:
        if teacher.settings["gait"] != "trot-precision":
            raise ValueError("The precision Trot preset requires a trot-precision teacher")
        for key in ("fan_fov_deg", "finish_lead_m", "toy_shapes"):
            field = getattr(teacher, key)
            if getattr(args, key) not in (None, field):
                raise ValueError(f"{key} must match the frozen Trot teacher")
            setattr(args, key, field)


def _training_teacher(args):
    """Pin one opened snapshot even if a live trainer replaces latest.pt."""
    from .distill_teacher import load_teacher

    source = args.teacher[0]
    if args.resume:
        teacher = load_teacher(source, risk=args.risk_weight > 0)
        _check_teacher(args, teacher)
        return teacher
    # Exclusive create also works on shared filesystems without hard links.
    snapshot = args.out / "frozen_teacher.pt"
    with source.open("rb") as src:
        dst = snapshot.open("xb")
        try:
            with dst:
                shutil.copyfileobj(src, dst)
            teacher = load_teacher(snapshot, risk=args.risk_weight > 0)
            _check_teacher(args, teacher)
            return teacher
        except BaseException:
            snapshot.unlink(missing_ok=True)
            raise


def _course(args, teacher_toys, checkpoint):
    from .distill_course import Course, LEGACY_LEVELS

    saved = checkpoint.get("config", {})
    if args.resume:
        if "curriculum" not in saved:
            if args.course_max_toys is not None:
                raise ValueError("A fixed checkpoint cannot resume as a curriculum")
            if args.curriculum:
                args.toys = saved["toys"]
            return None
        if not args.curriculum:
            raise ValueError("Resume a curriculum without --toys")
        course = Course(**checkpoint["course"])
        if course.contact_cone != args.contact_cone:
            raise ValueError("Saved course and student contact cones disagree")
        if saved["curriculum"] == "student_v1":
            if course.levels != LEGACY_LEVELS:
                raise ValueError("Legacy student course has inconsistent levels")
        elif saved["curriculum"] != "student_v2" or course.levels != Course.start(saved["course_max_toys"]).levels:
            raise ValueError("Saved course levels do not match its training configuration")
        if args.course_max_toys is not None and args.course_max_toys != course.levels[-1]:
            raise ValueError("Cannot change the course ceiling on resume")
        return course
    if args.curriculum:
        return Course.start(args.course_max_toys or (80 if teacher_toys == 80 else 96),
                            adaptive=args.adaptive_course, progressive_dr=args.progressive_dr,
                            progressive_timeout=args.progressive_timeout, finish_lead_m=args.finish_lead_m,
                            fan_fov_deg=args.fan_fov_deg, toy_shapes=args.toy_shapes or "classic",
                            contact_cone=args.contact_cone)
    return None


def _calibrate(args, course, teacher, layouts):
    """Run once between scenes. Never replace a manual reference or use student samples."""
    if (not layouts or course.toys < course.first_reference or course.toys in course.references
            or course.toys in course.rejected_references):
        return
    if course.episodes or course.streak:
        raise ValueError("Cannot calibrate a partially collected level")
    pinned = args.out / "frozen_teacher.pt"
    if digest(pinned) != teacher.sha256:
        raise ValueError("Frozen teacher changed before course calibration")
    trial = argparse.Namespace(**vars(args))
    trial.teacher, trial.expected_sha = [pinned], teacher.sha256
    trial.eval, trial.eval_teacher = True, True
    trial.progressive_dr = course.progressive_dr
    trial.progressive_timeout = course.progressive_timeout
    trial.finish_lead_m = course.finish_lead_m
    trial.fan_fov_deg = course.fan_fov_deg
    trial.toy_shapes = course.toy_shapes
    trial.contact_cone = course.contact_cone
    trial.toys, trial.layouts, trial.seed = course.toys, layouts, args.seed + 1_000_000
    trial.num_envs = min(256, args.num_envs)
    trial.out = args.out / "calibration" / f"toys-{trial.toys}"
    trial.out.mkdir(parents=True, exist_ok=True)
    path = trial.out / "evaluation.json"
    # A restart between evaluation and the next student save reuses the report.
    if not path.exists():
        print(f"Calibrating {trial.toys} toys with {trial.layouts} deploy layouts", flush=True)
        evaluate(trial)
    data = json.loads(path.read_text())
    entry = data["results"][0]
    rows = entry["layouts"]
    if (len(data["results"]) != 1 or data["toys"] != trial.toys or data["num_envs"] != trial.num_envs
            or data["task"] != TASK or data["mode"] != "teacher" or data["dr"] != "deploy"
            or entry["sha256"] != teacher.sha256
            or [r["seed"] for r in rows] != list(range(trial.seed, trial.seed + trial.layouts))
            or any(r["episodes"] != trial.num_envs for r in rows)
            or any(entry["summary"][k] != sum(r[k] for r in rows)
                   for k in ("episodes", "goals", "gentle_goals", "faults"))):
        raise ValueError("Mismatched teacher calibration layout or sample budget")
    course.check_protocol(data)
    if entry["summary"]["faults"] or entry["summary"]["gentle_goals"] == 0:
        reason = "faults" if entry["summary"]["faults"] else "zero_gentle_goals"
        course.rejected_references[trial.toys] = reason
        print(json.dumps(dict(rejected_reference=str(path), reason=reason, thresholds=course.thresholds())), flush=True)
        return
    course.add_reference(path, teacher.sha256)
    print(json.dumps(dict(teacher_reference=str(path), thresholds=course.thresholds())), flush=True)


def save(path, payload):
    import torch
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def read_student(path):
    import torch
    from t1.gait import gait_settings
    from .distill_course import gait_name
    from .distill_policy import FORMAT, JointStudent

    with path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        ck = torch.load(source, map_location="cpu", weights_only=True)
    ck["sha256"] = fingerprint
    config = ck.get("config", {})
    speed = config.get("teacher_speed", .2)
    if config.get("toy_shapes", "classic") not in TOY_SHAPES:
        raise ValueError("Unknown student toy shapes")
    if type(config.get("adaptive_speed", False)) is not bool:
        raise ValueError("Invalid student adaptive speed metadata")
    gait = gait_name(speed, config.get("gait"))
    if (ck.get("format") != FORMAT or config.get("gait", gait) != gait
            or ck["frequency"] != gait_settings(gait, teacher_speed=speed)["frequency"]):
        raise ValueError("Expected matching gait and clock in the joint student checkpoint")
    sync_read = config.get("sync_read", False)
    if config.get("preset") and sync_read != (config["preset"] == SYNC_PRESET):
        raise ValueError("Student preset and sync_read metadata disagree")
    if config.get("contact_cone", "pyramidal") != _student_cone(sync_read):
        raise ValueError("Student contact cone and sync_read metadata disagree")
    model = JointStudent.from_payload(ck)
    del ck["student"]
    return model, ck


def probability(args, iteration):
    return max(0., 1. - max(iteration - args.teacher_only_iters, 0) / args.anneal_iters)


def _vision_seed_mode(args, saved):
    # Unmarked checkpoints predate the per-layout streams. Allow an explicit
    # override for matched evaluation, never partway through a training run.
    original = saved.get("vision_seed_mode", "legacy")
    if original not in VISION_SEED_MODES:
        raise ValueError("Unknown saved ToF seed mode")
    if args.resume and args.vision_seed_mode not in (None, original):
        raise ValueError("Cannot change the ToF seed mode on resume")
    return args.vision_seed_mode or (original if args.resume or args.eval_student else "layout")


def _model_limits(model, legs):
    import torch
    if not torch.equal(model.lo, legs.lo) or not torch.equal(model.hi, legs.hi):
        raise ValueError("Joint limits differ from the student's saved actuator contract")


def _close(env):
    from qyro_t1.lab_env import _release_cuda_pools
    env.close()
    gc.collect()
    if env.device.startswith("cuda"):
        _release_cuda_pools(env.device)


def _verify_graph(env, enabled, *, smoke_steps=None):
    if not enabled:
        return
    sim = env.sim
    if sim.replays != max(0, sim.ticks - sim.graph_warmup_ticks):
        raise RuntimeError("Unexpected Toy physics CUDA graph replay count")
    # Each smoke iteration starts a fresh layout, including a new camera.
    # A zero-length or uncaptured run must not produce a misleading PASS.
    if smoke_steps is not None and (sim.ticks != smoke_steps * env.cfg.decimation or not sim.replays):
        raise RuntimeError(f"Toy smoke did not exercise the full physics graph: {sim.ticks} ticks, {sim.replays} replays")


def _evaluate_full_dr(stream, env, count):
    """Validate each first traversal's live DR tensors before reporting a stress test."""
    strength = env.legs.dynamics.intensity
    if strength.shape != (count,) or not strength.eq(1.).all():
        raise RuntimeError("Expected full deploy physics in every lane before the first tick")

    def check_camera(camera):
        # ActiveToF samples its episode parameters only at the first exposure.
        visual = camera.visual
        strength = visual.params.get("strength") if visual is not None else None
        if (strength is None or strength.shape != (count,) or not visual.enhanced or
                not (strength.eq(1.) & visual.steps.gt(0)).all()):
            raise RuntimeError("Expected full-strength enhanced V25 on every lane at first exposure")

    return stream.evaluate(check_camera=check_camera)


def evaluate(args):
    import torch
    from .distill_env import scene
    from .distill_teacher import load_teacher
    from .distill_rollout import Stream, report
    from .distill_course import domain_mix, episode_seconds, gait_name

    results = []
    vision_seed_mode = None
    requested_shapes = args.toy_shapes
    args = argparse.Namespace(**vars(args))
    full, heavy = domain_mix(args.toys, getattr(args, "progressive_dr", False))
    if args.eval_full_dr:
        full = heavy = 1.
    for path in args.teacher or [args.eval_student]:
        model, teacher = None, None
        if args.eval_teacher:
            teacher = load_teacher(path)
            _check_teacher(args, teacher)
            iteration, sha = teacher.iteration, teacher.sha256
            trained_shapes = teacher.toy_shapes
        else:
            model, ck = read_student(path)
            if args.ablate_plan:
                if model.plan_action is None:
                    raise ValueError("--ablate-plan requires a plan-conditioned checkpoint")
                model.plan_action = None
            args.sync_read = ck["config"].get("sync_read", False)
            _vision_geometry(args, ck["config"])
            args.contact_cone = _student_cone(args.sync_read)
            args.teacher_speed = ck["config"].get("teacher_speed", .2)
            args.student_gait = gait_name(args.teacher_speed, ck["config"].get("gait"))
            args.adaptive_speed = ck["config"].get("adaptive_speed", False)
            trained_shapes = ck["config"].get("toy_shapes", "classic")
            vision_seed_mode = _vision_seed_mode(args, ck["config"])
            iteration, sha = ck["iteration"], ck["sha256"]
            model.to(args.device).eval()
        if results and requested_shapes is None and args.toy_shapes != trained_shapes:
            raise ValueError("Mixed checkpoint toy shapes. Set --toy-shapes for one shared evaluation layout")
        args.toy_shapes = requested_shapes or trained_shapes
        rows, total = [], None
        for i in range(args.layouts):
            seed = args.seed + i
            torch.manual_seed(seed)
            env = scene(args, seed, args.toys, teacher)
            try:
                env.begin_rollout(i + 1)
                if model is not None:
                    _model_limits(model, env.legs)
                stream = Stream(env, teacher, model, seed, args.vision_dr, vision_seed_mode=vision_seed_mode,
                                heavy_probability=heavy if model is not None else None)
                totals = (_evaluate_full_dr(stream, env, args.num_envs) if args.eval_full_dr
                          else stream.evaluate()).cpu()
                _verify_graph(env, args.lab_graph)
                total = totals if total is None else total + totals
                row = dict(seed=seed, **report(totals), **env.fault_stats())
                rows.append(row)
                print(json.dumps(dict(iteration=iteration, **row)), flush=True)
            finally:
                stream = None
                _close(env)
        results.append(dict(checkpoint=str(path), sha256=sha, iteration=iteration,
                            trained_toy_shapes=trained_shapes,
                            gait=teacher.settings["gait"] if teacher else args.student_gait,
                            adaptive_speed=teacher.adaptive_speed if teacher else args.adaptive_speed,
                            teacher_speed=teacher.settings["speed"] if teacher else args.teacher_speed,
                            frequency=teacher.frequency if teacher else ck["frequency"],
                            teacher_toys=teacher.toys if teacher else ck["config"].get("teacher_toys"),
                            summary=report(total), layouts=rows))
    # Never promote a run with invalid physics ahead of a fault-free run.
    def rank(entry):
        s = entry["summary"]
        return (s["faults"], -s["clean_goals"], -s["gentle_goals"], -s["goals"],
                s["events_per_episode"], s["mean_peak_n"])
    results.sort(key=rank)
    summary = dict(task=TASK, mode="teacher" if args.eval_teacher else "student",
                   toys=args.toys, toy_shapes=args.toy_shapes, num_envs=args.num_envs, dr="deploy", vision_dr=args.vision_dr,
                   episode_seconds=episode_seconds(args.toys, args.progressive_timeout),
                   finish_lead_m=args.finish_lead_m, fan_fov_deg=args.fan_fov_deg,
                   physics_full_probability=full, contact_cone=args.contact_cone,
                   results=results)
    if not args.eval_teacher:
        summary["eval_full_dr"] = args.eval_full_dr
        summary["plan_action"] = model.plan_action is not None
        summary["ablate_plan"] = args.ablate_plan
        summary["vision_heavy_probability"] = heavy if args.vision_dr == "v25" else 0.
        summary["vision_seed_mode"] = vision_seed_mode
        summary["sync_read"] = args.sync_read
        summary["vision_geometry"] = args.vision_geometry
        if args.sync_read:
            from .distill_navigation import describe
            summary["student_navigation_dr"] = describe()
        summary["preset"] = ck["config"].get("preset")
    tmp = args.out / "evaluation.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(args.out / "evaluation.json")
    for item in results:
        print(item["checkpoint"], json.dumps(item["summary"]), flush=True)
    return summary


def select(args):
    """Snapshot each input once, including a latest.pt updated by atomic rename."""
    from .distill_select import select_teacher

    copies = []
    seen = set()
    for index, source in enumerate(args.teacher):
        path = args.out.resolve() / f"candidate_{index}.pt"
        with source.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        sha = digest(path)
        if sha in seen:
            raise ValueError("Repeated teacher checkpoint. Supply distinct snapshots")
        seen.add(sha)
        copies.append(path)
    reports = []
    for toys in (4, 16, 64, 80):
        level = argparse.Namespace(**vars(args))
        level.toys, level.teacher = toys, copies
        level.out = args.out / f"toys-{toys}"
        level.out.mkdir()
        reports.append(evaluate(level))
    result = dict(task=TASK, toy_shapes=reports[0].get("toy_shapes", "classic"), **select_teacher(reports))
    (args.out / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result["winner"]:
        raise RuntimeError(result["reason"])


def _imitation_config(args, saved):
    # A legacy resume must reproduce its objective and controller schedule.
    for name, baseline, new in (("demo_fraction", 0., .125), ("swing_weight", 1., 2.)):
        if getattr(args, name) is None:
            setattr(args, name, saved.get(name, baseline) if args.resume else new)
    if args.smoke:
        # The assisted smoke case needs one demonstration lane alongside the students.
        args.demo_fraction = 1 / args.num_envs if args.plateau_assist else 0.
    return {k: getattr(args, k) for k, old in (("demo_fraction", 0.), ("swing_weight", 1.))
            if getattr(args, k) != old}


def _progress(out, start, through, status, error=None):
    data = dict(status=status, start=start, through=through)
    if error:
        data["error"] = type(error).__name__
    path = out / "progress.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def _aux_config(args, saved):
    # Keep legacy optimizer groups and objective on an unmodified resume.
    for key in DEFAULT_AUX:
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key, 0.))
    if not (args.terrain_weight or args.risk_weight or args.foothold_weight):
        return {}
    config = dict(terrain_weight=args.terrain_weight, risk_weight=args.risk_weight,
                  supervision="foot9_contact_v1")
    if args.foothold_weight:
        config.update(foothold_weight=args.foothold_weight, supervision="foot9_contact_plan_v2")
    return config


def _training_modules(model, args, teacher, checkpoint=None):
    import torch
    from .distill_aux import MemoryHeads
    from .train import make_optimizer

    # Preserve the original Adam order. The supervised XY predictor belongs
    # to the existing auxiliary group, even when the policy also reads it.
    plan = model.plan_action
    if plan is not None and not args.foothold_weight:
        raise ValueError("Plan-conditioned training requires foothold supervision")
    optimizer = make_optimizer(model, args.lr, exclude=plan.parameters() if plan is not None else ())
    heads = None
    if args.terrain_weight or args.risk_weight or args.foothold_weight:
        # Keep rollout randomness identical when adding / removing supervision.
        with torch.random.fork_rng(devices=[]):
            heads = MemoryHeads(model.actor.memory_dim, args.terrain_weight, args.risk_weight,
                                .25 * teacher.risk_mix, foothold_weight=args.foothold_weight).to(args.device)
        if plan is not None:
            heads.foothold = plan.predictor
        optimizer.add_param_group(dict(params=heads.parameters()))
        if checkpoint is not None:
            heads.load_state_dict(checkpoint.pop("auxiliary"), strict=True)
    if plan is not None:
        optimizer.add_param_group(dict(params=plan.mapper.parameters()))
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint.pop("optimizer"))
    return optimizer, heads


def upgrade_plan_checkpoint(ck):
    """Fork one trained Trot snapshot with unchanged outputs and Adam moments."""
    from types import SimpleNamespace
    import torch
    from .distill_policy import JointStudent

    cfg = ck["config"]
    if (cfg.get("preset") not in ("trot-precision", SYNC_PRESET)
            or cfg.get("gait") != "trot-precision" or cfg.get("plan_action")
            or "ppo" in cfg or not cfg.get("foothold_weight", 0.) > 0.
            or not all(key in ck for key in ("optimizer", "auxiliary", "course"))):
        raise ValueError("Expected a baseline precision Trot run with a trained foothold head")
    # Instantiate the old groups rather than editing serialized parameter IDs.
    # The risk label mixing ratio is stateless and only used during training.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        model = JointStudent.from_payload(ck)
        args = SimpleNamespace(device="cpu", lr=cfg["lr"], **{k: cfg[k] for k in DEFAULT_AUX})
        opt, heads = _training_modules(model, args, SimpleNamespace(risk_mix=1.), dict(ck))
        model.enable_plan_action(ck["frequency"])
        model.plan_action.predictor = heads.foothold
        opt.add_param_group(dict(params=model.plan_action.mapper.parameters()))
    return dict(ck, config=dict(cfg, plan_action=True), student=model.state_dict(),
                auxiliary=heads.state_dict(), optimizer=opt.state_dict())


def _objectives(args, saved):
    """Do not silently change an old optimizer or mix off-policy control into PPO."""
    from .distill_ppo import PPOConfig

    config = {}
    if args.resume and saved.get("preset") != args.preset:
        raise ValueError("Resume with the original --preset setting")
    if args.preset:
        config["preset"] = args.preset
    # Keep the same time, route and geometry in a partially collected window.
    for key, legacy in (("progressive_timeout", False), ("finish_lead_m", 0.), ("fan_fov_deg", 60),
                        ("toy_shapes", "classic")):
        if args.resume:
            original = saved.get(key, legacy)
            if getattr(args, key) not in (None, original):
                raise ValueError(f"Cannot change {key} on resume. Use --init-student")
            setattr(args, key, original)
        if (not args.resume or key in saved) and getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.resume:
        for key in ("adaptive_course", "progressive_dr"):
            if getattr(args, key) and not saved.get(key):
                raise ValueError("Use --init-student to change the curriculum")
            setattr(args, key, saved.get(key, False))
        if args.default_lr:
            args.lr = saved["lr"]
    for key in ("adaptive_course", "progressive_dr"):
        if getattr(args, key):
            config[key] = True
    if args.delta_weight is None:
        args.delta_weight = saved.get("delta_weight", 0.)
    if args.delta_weight:
        if args.steps < 2:
            raise ValueError("Action differences require at least two control steps")
        config["delta_weight"] = args.delta_weight
    ppo = None
    if args.ppo_from or "ppo" in saved:
        settings = {k: getattr(args, "ppo_" + k) for k in ("std", "weight", "epochs")
                    if getattr(args, "ppo_" + k) is not None}
        ppo = PPOConfig(**saved.get("ppo", settings))
        if not ppo.weight or args.demo_fraction:
            raise ValueError("PPO requires positive actor weight and no teacher controls")
        args.demo_fraction = 0.
        args.teacher_only_iters = 0
        config.update(ppo=asdict(ppo), ppo_reward="traversal_v1")
    if "initial_student" in saved:
        config["initial_student"] = saved["initial_student"]
    return config, ppo


def train(args, root):
    import torch
    from . import distill_assist
    from .distill_env import scene
    from .distill_course import STREAK, WINDOW, domain_mix, episode_seconds
    from .distill_loss import update_student
    from .distill_policy import FORMAT, JointStudent
    from .distill_rollout import Stream

    parent = args.init_student or args.ppo_from
    model, ck = read_student(args.resume or parent) if args.resume or parent else (None, {})
    # PPO and --init-student inherit the architecture but start an independent schedule.
    sync_read = model.sync_read if model is not None else args.preset == SYNC_PRESET
    args.sync_read = sync_read
    _vision_geometry(args, ck.get("config"))
    args.contact_cone = _student_cone(sync_read)
    saved = ck.get("config", {}) if args.resume else {}
    objective, ppo = _objectives(args, saved)
    if args.precision_distill is None:
        args.precision_distill = bool(args.resume and ck.get("precision_distill", False))
    if args.precision_distill and ppo is not None:
        raise ValueError("--precision-distill cannot resume a PPO run")
    if model is not None:
        args.profile = ck["profile"]
        model.critic.requires_grad_(ppo is not None)
        if model.plan_action is not None:
            objective["plan_action"] = True
            if args.default_foothold:
                args.foothold_weight = ck["config"]["foothold_weight"]
    vision_seed_mode = _vision_seed_mode(args, saved)
    auxiliary = _aux_config(args, saved)
    imitation = _imitation_config(args, saved)
    teacher = _training_teacher(args)
    if args.preset:
        objective.update(toy_shapes=args.toy_shapes, finish_lead_m=args.finish_lead_m, fan_fov_deg=args.fan_fov_deg)
    if args.toy_shapes is None:
        args.toy_shapes = teacher.toy_shapes
        objective["toy_shapes"] = args.toy_shapes
    if model is not None and (ck["frequency"] != teacher.frequency
                              or ck["config"].get("gait", teacher.settings["gait"]) != teacher.settings["gait"]):
        raise ValueError("Teacher and student gait or timing differ")
    if parent:
        source = ck["config"]
        if (source.get("teacher_sha256") != teacher.sha256
                or source.get("robot_sha256") != digest(root / "assets/t1.xml")):
            raise ValueError("Student transfer requires the same frozen teacher and robot")
        objective["initial_student"] = dict(sha256=ck["sha256"], iteration=ck["iteration"])
    course = _course(args, teacher.toys, ck)
    assist = distill_assist.configure(args, course, ck, ppo)
    config = {k: getattr(args, k) for k in ("profile", "num_envs", "steps", "seed", "toys", "layout_iters",
                                            "lr", "teacher_only_iters", "anneal_iters", "vision_dr")}
    config.update(auxiliary, **imitation, **objective, task=TASK, dr_profile="deploy", teacher_sha256=teacher.sha256,
                  teacher_iteration=teacher.iteration, robot_sha256=digest(root / "assets/t1.xml"))
    if sync_read:
        from .distill_navigation import describe
        config.update(sync_read=True, student_navigation_dr=describe(), vision_geometry=args.vision_geometry)
    if not args.resume or "contact_cone" in saved:
        config["contact_cone"] = args.contact_cone
    if not args.resume or "vision_seed_mode" in saved:
        config["vision_seed_mode"] = vision_seed_mode
    optimizer = heads = writer = env = stream = None
    start = 0
    previously_collected = 0
    scale_origin = None
    if not args.resume or "teacher_toys" in saved:
        config["teacher_toys"] = teacher.toys
    if not args.resume or "teacher_speed" in saved:
        config["teacher_speed"] = teacher.settings["speed"]
    if not args.resume or "gait" in saved:
        config["gait"] = teacher.settings["gait"]
    if not args.resume or "adaptive_speed" in saved:
        config["adaptive_speed"] = teacher.adaptive_speed
    calibrate = saved.get("calibration_layouts", 0) if args.resume else (args.layouts if args.calibrate_course else 0)
    if args.calibrate_course and not calibrate:
        raise ValueError("Cannot enable course calibration partway through an existing run")
    if calibrate:
        if not course or calibrate < 2:
            raise ValueError("Calibrating a student course needs at least two layouts")
        config["calibration_layouts"] = calibrate
    if course:
        if (course.progressive_dr != args.progressive_dr or course.adaptive != args.adaptive_course
                or course.progressive_timeout != args.progressive_timeout or course.finish_lead_m != args.finish_lead_m
                or course.fan_fov_deg != args.fan_fov_deg or course.toy_shapes != args.toy_shapes):
            raise ValueError("Saved curriculum differs from its configuration")
        config["curriculum"] = saved.get("curriculum", "student_v2")
        config["toys"] = course.levels[0]
        if config["curriculum"] == "student_v2":
            config["course_max_toys"] = course.levels[-1]
    if args.resume:
        if config != saved:
            raise ValueError("Teacher, robot, schedule or training configuration changed. Use a new directory")
        start = ck["iteration"]
        previously_collected = ck.get("steps_collected", start * args.num_envs * args.steps)
        scale_origin = ck.get("scale_origin")
        if course:
            if course.layout_steps >= args.layout_iters or course.promoted_at > start:
                raise ValueError("Invalid saved course timing")
        if start >= args.until:
            raise ValueError("Set --until above the saved iteration")
        model.to(args.device)
        optimizer, heads = _training_modules(model, args, teacher, ck)
    elif parent:
        model.to(args.device)
        optimizer, heads = _training_modules(model, args, teacher)
        if heads is not None and "auxiliary" in ck and (
                ck["config"].get("terrain_weight"), ck["config"].get("risk_weight"),
                ck["config"].get("foothold_weight", 0.)) == (
                    args.terrain_weight, args.risk_weight, args.foothold_weight):
            heads.load_state_dict(ck["auxiliary"])
        del ck
    if args.teacher_reference and not course:
        raise ValueError("Teacher references require a curriculum checkpoint")
    for path in args.teacher_reference:
        course.add_reference(path, teacher.sha256)
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.out), purge_step=start + 1 if start else None)
    print(json.dumps(dict(out=str(args.out), **config, course=asdict(course) if course else None)), flush=True)
    through = start or None
    try:
        _progress(args.out, start, through, "starting")
        for iteration in range(start + 1, args.until + 1):
            layout = course.layout if course else (iteration - 1) // args.layout_iters
            toys = course.toys if course else args.toys
            full, heavy = domain_mix(toys, args.progressive_dr)
            seed = args.seed + layout
            new_map = course.layout_steps == 0 if course else (iteration - 1) % args.layout_iters == 0
            if stream is None or new_map:
                if env is not None:
                    stream = None
                    _close(env)
                    env = None
                if course:
                    _calibrate(args, course, teacher, calibrate)
                torch.manual_seed(seed)
                env = scene(args, seed, toys, teacher)
                if model is None:
                    model = JointStudent(args.profile, env.legs.lo, env.legs.hi, sync_read=sync_read).to(args.device)
                    optimizer, heads = _training_modules(model, args, teacher)
                _model_limits(model, env.legs)
                stream = Stream(env, teacher, model, seed, args.vision_dr,
                                demo_fraction=args.demo_fraction, vision_seed_mode=vision_seed_mode,
                                heavy_probability=heavy if args.progressive_dr else None, ppo=ppo,
                                fast_distill=args.fast_distill, teacher_graph=args.teacher_graph,
                                fused_tof=args.fused_tof, precision_distill=args.precision_distill)

            env.begin_rollout(iteration)
            beta = probability(args, iteration) if ppo is None else 0.
            if course and ppo is None:
                beta = max(beta, course.teacher_floor(iteration, args.steps if args.preset else 32))
            base_beta = beta
            if assist is not None:
                beta = max(base_beta, assist.probability)
            model.eval()
            before = env.sim.replays
            prior_graphs = stream.graph_replays() if args.teacher_graph else {}
            profile = args.profile_every > 0 and (iteration == start + 1 or iteration % args.profile_every == 0)
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            control_steps = (iteration - 1) * args.steps
            if ppo is not None:
                from .vision_dr import V25_RAMP_STEPS
                control_steps += V25_RAMP_STEPS
            initial, batch, scores = stream.collect(args.steps, control_steps, beta, profile)
            _verify_graph(env, args.lab_graph, smoke_steps=args.steps if args.smoke else None)
            if args.device.startswith("cuda"):
                free_after_sample, total_bytes = torch.cuda.mem_get_info()
            t1 = time.perf_counter()
            model.train()
            metrics = update_student(model, optimizer, initial, batch, args.batch_envs,
                                     heads=heads, swing_weight=args.swing_weight,
                                     delta_weight=args.delta_weight, ppo=ppo,
                                     precision_distill=args.precision_distill)
            del batch, initial
            if not metrics["student_updates"]:
                raise RuntimeError("PPO replay KL exceeded before update" if metrics.get("ppo_kl_stop")
                                   else "No valid teacher samples in rollout")
            if args.device.startswith("cuda"):
                torch.cuda.current_stream().synchronize()
            t2 = time.perf_counter()
            speed = stream.clock.seconds() if profile else {}
            if args.teacher_graph:
                for key, count in stream.graph_replays().items():
                    speed[key] = count - prior_graphs[key]
            if args.device.startswith("cuda"):
                free_after_update, _ = torch.cuda.mem_get_info()
                speed.update(device_total_mib=round(total_bytes / 2**20, 1),
                             device_sample_used_mib=round((total_bytes-free_after_sample) / 2**20, 1),
                             device_update_used_mib=round((total_bytes-free_after_update) / 2**20, 1),
                             torch_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                             torch_reserved_peak_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))
            collected = previously_collected + (iteration - start) * args.num_envs * args.steps
            fraction = scores.pop("teacher_fraction")
            demos = scores.pop("teacher_only")
            domains = scores.pop("domain")
            window = course.advance(scores, iteration, args.layout_iters) if course else {}
            if assist is not None:
                window.update(plateau_assist=True, base_teacher_probability=base_beta,
                              **assist.advance(window, demos, args.steps, base_beta))
            if course:
                window.update(course_window=WINDOW, course_required_streak=STREAK, course_max_toys=course.levels[-1])
                if calibrate or toys in course.references:
                    window.update(course_reference_applied=toys in course.references,
                                  course_reference_rejected=course.rejected_references.get(toys))
                if toys in course.references:
                    n, g, q = course.references[toys]
                    window.update(reference_episodes=n, reference_goal_rate=g/n, reference_gentle_rate=q/n)
            record = dict(iteration=iteration, seed=seed, toys=toys, teacher_probability=beta,
                          teacher_toys=teacher.toys, **domains,
                          teacher_speed=teacher.settings["speed"], gait=teacher.settings["gait"], gait_hz=teacher.frequency,
                          adaptive_speed=teacher.adaptive_speed, stance_duty=teacher.settings["duty"],
                          progressive_timeout=args.progressive_timeout, finish_lead_m=args.finish_lead_m,
                          fan_fov_deg=args.fan_fov_deg, toy_shapes=args.toy_shapes,
                          episode_seconds=env.max_episode_length * env.step_dt,
                          max_episode_length=env.max_episode_length,
                          next_episode_seconds=episode_seconds(course.toys if course else toys, args.progressive_timeout),
                          task=TASK, curriculum="progressive" if course else "fixed", **window,
                          student_phase="ppo" if ppo is not None else "distill",
                          delta_weight=args.delta_weight, adaptive_course=args.adaptive_course,
                          precision_distill=args.precision_distill, plan_action=model.plan_action is not None,
                          progressive_dr=args.progressive_dr, dr_physics_full_target=full,
                          dr_vision_heavy_target=heavy if args.vision_dr == "v25" else 0.,
                          teacher_iteration=teacher.iteration, teacher_only_iters=args.teacher_only_iters,
                          anneal_iters=args.anneal_iters, teacher_demo_lanes=stream.demo_count,
                          demo_fraction=args.demo_fraction, swing_weight=args.swing_weight, teacher_only=demos,
                          profile=args.profile, vision_dr=args.vision_dr, vision_seed_mode=vision_seed_mode,
                          dr_profile="deploy", preset=args.preset, sync_read=sync_read, contact_cone=args.contact_cone,
                          depth_renderer=args.vision_geometry["renderer"],
                          robot_occlusion="robot_mesh_sha256" in args.vision_geometry,
                          terrain_weight=args.terrain_weight, risk_weight=args.risk_weight,
                          foothold_weight=args.foothold_weight,
                          num_envs=args.num_envs, rollout=args.steps, elapsed_s=round(t2 - t0, 5),
                          student_only=scores, teacher_fraction=fraction,
                          physics_graph_replays=env.sim.replays, physics_replays_this_iter=env.sim.replays - before,
                          fast_distill=args.fast_distill, fused_tof=args.fused_tof, teacher_graph=args.teacher_graph,
                          batch_envs=args.batch_envs, planned_chunks=math.ceil(args.num_envs / args.batch_envs),
                          **speed,
                          sample_s=round(t1 - t0, 5), update_s=round(t2 - t1, 5),
                          steps_per_second=round(args.num_envs * args.steps / (t2 - t0)),
                          steps=collected,
                          **env.fault_stats(), **metrics)
            line = json.dumps(record, allow_nan=False)
            with (args.out / "metrics.jsonl").open("a") as f:
                print(line, file=f)
            print(line, flush=True)
            if writer:
                for group, entries in (("train", record), ("student_only", scores), ("teacher_only", demos)):
                    for name, value in entries.items():
                        if isinstance(value, (int, float)):
                            writer.add_scalar(f"{group}/{name}", value, iteration)
                        elif group == "train" and name in TB_STATES:
                            writer.add_scalar(f"ToyState/{name}", TB_STATES[name].index(value), iteration)
            decided = course and window["course_decision"] != "collect"
            if decided or iteration == args.until or iteration % args.save_every == 0 or iteration == 1:
                payload = dict(format=FORMAT, profile=args.profile, frequency=teacher.frequency, iteration=iteration,
                               config=config, student=model.state_dict())
                resume = dict(**payload, optimizer=optimizer.state_dict())
                resume["steps_collected"] = collected
                if scale_origin is not None:
                    resume["scale_origin"] = scale_origin
                if heads is not None:
                    resume["auxiliary"] = heads.state_dict()
                if course:
                    resume["course"] = asdict(course)
                if assist is not None:
                    resume["plateau_assist"] = asdict(assist)
                if args.precision_distill:
                    resume["precision_distill"] = True
                save(args.out / "latest.pt", resume)
                save(args.out / "student.pt", payload)
                through = iteration
                _progress(args.out, start, through, "running")
        if args.smoke:
            from .distill_policy import JointController
            JointController.from_checkpoint(args.out / "student.pt")
            print(f"PASS T1 Lab toys-distill | {args.device} | {args.out}", flush=True)
        _progress(args.out, start, through, "finished")
    except Exception as error:
        _progress(args.out, start, through, "error", error)
        raise
    finally:
        if writer:
            writer.close()
        if env is not None:
            stream = None
            _close(env)


def main(argv=None):
    args = options(argv)
    root = resolve_toy(args.toy_root)
    import torch
    import warp as wp

    if args.device.startswith("cuda") and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expose one assigned CUDA GPU before running the Lab task")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(args.out.iterdir()):
        raise FileExistsError("Choose an empty output directory, or --resume its latest.pt")
    print(f"{TASK} | {args.out}", flush=True)
    wp.init()

    def run():
        if args.select_teacher:
            select(args)
        elif args.eval:
            evaluate(args)
        else:
            train(args, root)

    if args.device.startswith("cuda"):
        with torch.cuda.device(args.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
                run()
                stream.synchronize()
    else:
        run()


if __name__ == "__main__":
    main()
