"""T1 recurrent PPO launcher. MuJoCo, MJX-Warp or Isaac Lab 3.1 physics with a Torch learner."""
import argparse
from contextlib import contextmanager, ExitStack
import json
from math import gcd
import os
from pathlib import Path
import signal
from statistics import median
import sys
import time

import torch

from . import depth, domain, vision_dr
from .challenges import COUNTS, MAX_STAIR_DIFFICULTY, MAX_STAIR_LEVEL, TOY_CORRIDOR_OBJECTIVE, TOY_OBJECTIVE
from .curriculum import Curriculum
from .doctor import resolve_device
from .env import T1Env
from .monitor_device import launch_metadata
from .policy import T1Policy
from .train import SPATIAL_HEAD_LR, Stream, adapt_actor_lr, collect, make_optimizer, update
from .budget import BudgetTuner, CudaBudget
from .timing import PhaseTimer


# Keep legacy stairs layouts and checkpoints available for evaluation and transfer.
TRAIN_CHALLENGES = ("bridge", "toys")
DIRECT_SHORTCUTS = {"stairs-velocity": "bridge", "toys-velocity": "toys"}


def stairs_migration(source=None, direct=False):
    task = "stairs-velocity" if direct else "bridge"
    return (f"Standalone stairs training has been retired. Transfer to bridge with "
            f"./t1.sh {task} --init-from {source or '<old-checkpoint>'} --out <new-directory>")


def training_terrain(name):
    if name == "stairs":
        raise argparse.ArgumentTypeError(stairs_migration())
    return name


def parser(server):
    name = "server" if server else "train"
    p = argparse.ArgumentParser(prog=f"./t1.sh {name}", description=__doc__)
    p.add_argument("--engine", choices=("mujoco", "mjx-warp", "isaaclab"),
                   help="Default on CUDA server: mjx-warp. Use mujoco for CPU workers")
    p.add_argument("--lab-tof", choices=("v25", "enhanced"),
                   help="Isaac Lab only. Both reduce full 288x190 frames. Enhanced adds sensor artifacts")
    p.add_argument("--lab-fused-tof", action=argparse.BooleanOptionalAction, default=None,
                   help="Use the fused Warp tile reduction after full-resolution V25 exposure")
    p.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=None,
                   help="Capture the Newton physics substeps in a CUDA graph (default on CUDA)")
    p.add_argument("--profile", choices=["small", "paper"])
    p.add_argument("--precision-walk", action="store_true",
                   help="Isaac Lab-only omnidirectional FMN toy field with continuous 5D waypoints")
    p.add_argument("--precision-walk-v2", action="store_true",
                   help="Precision walk with V2 rewards and a whole-device CUDA budget of at most 20 GiB")
    p.add_argument("--precision-walk-v3", action="store_true",
                   help="UWB waypoint training with V3 safe progress, preparation L0..3 and full L4..9")
    p.add_argument("--precision-walk-v4", dest="spatial_toys", action="store_true",
                   help="V4 safe landing reward, targeted practice, reverse goals, UWB and 3x9 ToF relief")
    p.add_argument("--precision-walk-v5", dest="foothold_memory", action="store_true",
                   help="V4 rewards and curriculum with explicit ToF foothold scores in FMN memory")
    p.add_argument("--precision-walk-v6", dest="collision_probability", action="store_true",
                   help="V5 memory with candidate collision probabilities. Start from scratch or resume V6")
    p.add_argument("--precision-walk-v7", dest="dynamic_footholds", action="store_true",
                   help="V7 dynamic landing grids, rear-wheel path risk and progressive reverse goals")
    p.add_argument("--precision-walk-v8", dest="risk_warmup", action="store_true",
                   help="V8 action-conditioned first-hit risk with delayed, residual-only feedback")
    p.add_argument("--precision-walk-v7-risk", dest="risk_field_v7", action="store_true",
                   help="V7 pruned + GPU-native proprio/ToF 2D continuous risk field and zero-init 12D foothold residual")
    p.add_argument("--fmn-toys", action="store_true",
                   help="Toy waypoint training with a single FMN actor, supervised readout and independent memory critic")
    p.add_argument("--toy-corridor", action=argparse.BooleanOptionalAction, default=None,
                   help="Use longitudinal progress and earlier sole preview on toy waypoints (default for new FMN runs)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--command-mode", choices=("velocity", "waypoint"),
                      help="Policy input. Inherits the checkpoint mode, otherwise velocity")
    mode.add_argument("--waypoint", dest="command_mode", action="store_const", const="waypoint",
                      help="Use five-point route commands and stable training")
    p.add_argument("--direct-velocity", "--stair-velocity", dest="stair_velocity", action="store_true",
                   help="Direct velocity commands on --challenge bridge or toys (no waypoints)")
    p.add_argument("--device", default="cuda" if server else "cpu", help="cuda, cuda:N, cpu or auto")
    p.add_argument("--replay", choices=("packed", "serial"),
                   help="Batched causal camera-frame replay or the original tick-by-tick update")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--workers", type=int, help="CPU physics processes, 0 for in-process")
    p.add_argument("--threads", type=int, default=1, help="Intra-op threads in learner")
    p.add_argument("--batch-envs", type=lambda v: v if v == "auto" else int(v), metavar="N|auto",
                   help="Full sequences per PPO microbatch. FMN toys: auto compares actual PPO times "
                        "and halves the width on CUDA memory pressure")
    p.add_argument("--steps", type=int, help="Control ticks per rollout")
    count = p.add_mutually_exclusive_group()
    count.add_argument("--iterations", type=int, help="Additional updates (train default 10)")
    count.add_argument("--until", type=int,
                       help="Total updates (server default 50000 for FMN toys, Isaac Lab or direct velocity, 10000 otherwise)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--minibatches", type=int, help="Optimizer steps per epoch, must divide num-envs (default 1)")
    p.add_argument("--stable", action="store_true", help="Random starts, route feedback and stable curriculum")
    p.add_argument("--fresh", action="store_true", help="Require an unused output directory and no resume")
    p.add_argument("--target-kl", type=float, help="Reject minibatch above this approximate KL and stop PPO (0 disables)")
    p.add_argument("--lr", type=float)
    p.add_argument("--adaptive-actor-lr", action=argparse.BooleanOptionalAction, default=None,
                   help="Adjust only the FMN actor rate between rollouts, preserving the target KL cutoff")
    p.add_argument("--actor-lr", type=float, help="Initial FMN actor rate, leaving critic and GRU at --lr")
    p.add_argument("--walk-reward-v2", action=argparse.BooleanOptionalAction, default=None,
                   help="Reward forward progress and allow safe swing clearance in precision walk (default on new runs)")
    p.add_argument("--cuda-budget-gib", type=float, help="FMN whole-device soft budget including physics (Lab default 20 GiB, 0 disables)")
    p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable CUDA TF32 matrix multiplication for FMN (FP32 weights, state and losses)")
    p.add_argument("--timing-every", type=int, default=None,
                   help="Sample rollout phase durations every N iterations (0 disables)")
    p.add_argument("--rollout-kv", action=argparse.BooleanOptionalAction, default=None,
                   help="Reuse projected keys and values during collection within the CUDA budget")
    p.add_argument("--route-guard", action=argparse.BooleanOptionalAction, default=None,
                   help="Bounded correction for worsening route errors in the FMN V3 toy corridor")
    p.add_argument("--level-floor", type=int, help="Lowest allowed FMN toy curriculum level")
    p.add_argument("--seed", type=int)
    course = p.add_mutually_exclusive_group()
    course.add_argument("--challenge", type=training_terrain, choices=TRAIN_CHALLENGES, help="Stable curriculum on one terrain")
    course.add_argument("--terrain", type=training_terrain, choices=("flat", "stones", *TRAIN_CHALLENGES), help="Fixed terrain, disables curriculum")
    p.add_argument("--difficulty", type=float,
                   help=f"Fixed terrain difficulty 0..{MAX_STAIR_DIFFICULTY} for bridge, 0..1 otherwise. Toys also support -0.3, -0.2, -0.1")
    p.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--start-level", type=int,
                   help=f"Initial curriculum level 0..{MAX_STAIR_LEVEL} for bridge, -3..10 for toys (FMN starts at 4), 0..10 otherwise")
    p.add_argument("--window", type=int, help="Minimum completed episodes per curriculum decision")
    p.add_argument("--approach-m", type=float, help="Extra runway before stones")
    p.add_argument("--wait-s", type=float)
    p.add_argument("--frequency", type=float)
    p.add_argument("--duty", type=float)
    p.add_argument("--speed", type=float,
                   help="Nominal forward speed in m/s (direct velocity 0.10..0.35, default 0.20)")
    p.add_argument("--adaptive-speed", action=argparse.BooleanOptionalAction, default=None,
                   help="Adapt the nominal speed for direct velocity or waypoint training on bridge and toys. "
                        "Enabled by default on these tasks unless disabled in the checkpoint")
    p.add_argument("--forward-cap", type=float,
                   help="FMN toy waypoint forward limit (up to 1.0 m/s), or direct velocity (up to 0.50)")
    p.add_argument("--reverse-cap", type=float,
                   help="Direct velocity reverse magnitude limit in m/s (0.10..0.50, default 0.30)")
    p.add_argument("--dr-preset", choices=domain.PRESETS,
                   help="Physics and feedback randomization. Defaults to the checkpoint preset or off")
    p.add_argument("--vision-dr", choices=vision_dr.PRESETS,
                   help="Depth randomization. A new run with --dr-preset deploy or wbc defaults to deploy")
    depth.add_camera_args(p)
    p.add_argument("--out", type=Path, default=Path("runs/t1_server" if server else "runs/t1"))
    source = p.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="Continue weights and optimizer, starting new episodes")
    source.add_argument("--init-from", type=Path, help="Copy model and environment settings into a new run")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--archive-every", type=int, default=250 if server else 0, help="0 disables numbered checkpoints")
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=server)
    return p


def configure(args, ckpt, server):
    """Resolve command-line overrides before checkpoint settings, then defaults."""
    training = ckpt.get("training", {})
    spatial_source = training.get("spatial_toys", False)
    foothold_source = training.get("foothold_memory", False)
    old_walk = args.precision_walk or args.precision_walk_v2 or args.precision_walk_v3 or args.spatial_toys
    collision_source = training.get("collision_probability", False)
    dynamic_source = training.get("dynamic_footholds", False)
    warm_source = training.get("risk_warmup", False)
    risk_field_source = training.get("risk_field_v7", False)
    if args.risk_warmup and (args.dynamic_footholds or args.risk_field_v7):
        raise ValueError("Choose a single precision walk version")
    args.dynamic_footholds |= args.risk_warmup
    args.dynamic_footholds |= args.risk_field_v7
    requested_risk = args.dynamic_footholds or args.collision_probability
    if requested_risk and (old_walk or args.foothold_memory
                           or (args.dynamic_footholds and args.collision_probability)):
        raise ValueError("Choose a single precision walk version")
    if args.init_from and (requested_risk or collision_source):
        raise ValueError("V6 and V7 (also V8) do not use --init-from. Use --fresh or resume the same version")
    if args.resume:
        if (requested_risk or old_walk or args.foothold_memory) and args.risk_warmup != warm_source:
            raise ValueError("Cannot switch between V8 and earlier risk models on resume. Use --fresh")
        if warm_source:
            from .risk_warmup import RiskGate
            if not dynamic_source:
                raise ValueError("Invalid V8 checkpoint without dynamic footholds")
            RiskGate.restore(ckpt)
        args.risk_warmup = warm_source
    if (ckpt.get("env", {}).get("walk_reward_v7", False) != dynamic_source
            or (dynamic_source and not collision_source)):
        raise ValueError("Invalid V7 checkpoint. Expected matching dynamic footholds, risk and reward")
    if collision_source:
        from .collision_risk import COLLISION_METADATA
        if not foothold_source or any(training.get(k) != v for k, v in COLLISION_METADATA.items()):
            version = "V7" if dynamic_source else "V6"
            raise ValueError(f"Invalid {version} checkpoint. Expected foothold memory and matching collision thresholds")
    if args.resume:
        if ((requested_risk and (not collision_source or args.dynamic_footholds != dynamic_source))
                or (collision_source and (old_walk or args.foothold_memory))):
            raise ValueError("Cannot switch V6 or V7 risk models on resume. Use --fresh in an empty directory")
        args.dynamic_footholds = dynamic_source
        args.risk_field_v7 = risk_field_source
        args.collision_probability = collision_source
    else:
        args.collision_probability = requested_risk
    if args.collision_probability:
        args.foothold_memory = True
    if args.foothold_memory and old_walk:
        raise ValueError("Choose a single precision walk version")
    if foothold_source and not (spatial_source and training.get("precision_walk") and training.get("fmn_toys")):
        raise ValueError("Invalid V5 checkpoint without spatial precision-walk FMN")
    if args.resume:
        # An unversioned server resume inherits the architecture. Never start
        # a different actor silently just because V4 and V5 share an objective.
        if (args.foothold_memory and not foothold_source) or (foothold_source and old_walk):
            raise ValueError("Changing foothold memory requires --init-from and a new --out")
        args.foothold_memory = foothold_source
    elif foothold_source and not args.foothold_memory:
        raise ValueError("Use --precision-walk-v5 to transfer a foothold memory checkpoint")
    if args.foothold_memory:
        if ckpt.get("deployment"):
            version = "V7" if args.dynamic_footholds else "V6" if args.collision_probability else "V5"
            raise ValueError(f"{version} needs a training checkpoint with the critic and decoders")
        args.spatial_toys = True
    if args.spatial_toys and (args.precision_walk_v3 or args.precision_walk_v2):
        raise ValueError("Choose a single precision walk version")
    if args.resume:
        if ((args.spatial_toys and not spatial_source)
                or (spatial_source and (args.precision_walk_v3 or args.precision_walk_v2))):
            raise ValueError("Changing the spatial input requires --init-from in a new directory")
        args.spatial_toys = spatial_source
    elif spatial_source and not args.spatial_toys:
        raise ValueError("Use --precision-walk-v4 or --precision-walk-v5 to transfer a spatial checkpoint")
    if args.spatial_toys:
        args.precision_walk_v3 = True
    if args.precision_walk_v3 and (args.precision_walk_v2 or args.walk_reward_v2 is not None):
        raise ValueError("Choose one precision walk reward version")
    if args.precision_walk_v3:
        args.precision_walk = True
    if args.precision_walk_v2:
        if args.walk_reward_v2 is False:
            raise ValueError("Use --precision-walk --no-walk-reward-v2 for a V1 comparison")
        args.precision_walk = args.walk_reward_v2 = True
        if args.cuda_budget_gib is None:
            args.cuda_budget_gib = 20.
        if not 1. < args.cuda_budget_gib <= 20.:
            raise ValueError("Precision walk V2 requires 1 < --cuda-budget-gib <= 20")
    explicit_lr = args.lr is not None
    saved_walk = ckpt.get("training", {}).get("precision_walk", False)
    if args.resume:
        if args.precision_walk and not saved_walk:
            raise ValueError("Use --init-from in a new directory to switch to precision walk")
        args.precision_walk = saved_walk
    if args.precision_walk:
        from .precision_terrain import LEGACY_OBJECTIVE, OBJECTIVE, V3_OBJECTIVE, V4_OBJECTIVE, V7_OBJECTIVE
        if args.resume:
            objective = ckpt["training"].get("toy_objective")
            if (objective == V7_OBJECTIVE) != args.dynamic_footholds:
                raise ValueError("Invalid V7 checkpoint. The training objective must match the dynamic grids")
            if objective not in (LEGACY_OBJECTIVE, OBJECTIVE, V3_OBJECTIVE, V4_OBJECTIVE, V7_OBJECTIVE):
                raise ValueError("Unknown precision walk objective. Use --init-from in a new directory")
            v2 = objective == OBJECTIVE
            v3 = objective in (V3_OBJECTIVE, V4_OBJECTIVE, V7_OBJECTIVE)
            if ((objective in (V4_OBJECTIVE, V7_OBJECTIVE)) != args.spatial_toys or
                    ckpt.get("env", {}).get("walk_reward_v4", False) != args.spatial_toys or
                    args.precision_walk_v3 and not v3 or v3 and args.walk_reward_v2 is not None or
                    ckpt.get("env", {}).get("walk_reward_v3", False) != v3 or
                    ckpt.get("env", {}).get("walk_reward_v2", v2) != v2 or
                    args.walk_reward_v2 not in (None, v2)):
                raise ValueError("Changing precision walk rewards requires --init-from and a new --out")
            args.precision_walk_v3 = v3
            args.walk_reward_v2 = v2
        elif args.precision_walk_v3:
            args.walk_reward_v2 = False
            if args.level_floor is None:
                args.level_floor = 0
        elif args.walk_reward_v2 is None:
            args.walk_reward_v2 = True
        if args.engine not in (None, "isaaclab") or args.toy_corridor or args.route_guard:
            raise ValueError("Precision walk requires Isaac Lab without corridor or route guard")
        args.engine, args.fmn_toys, args.toy_corridor = "isaaclab", True, False
        if args.adaptive_speed is False:
            raise ValueError("Precision walk requires adaptive waypoint speed")
        if not args.resume:
            args.lab_tof = args.lab_tof or "enhanced"
            if args.num_envs is None and server:
                args.num_envs = 256 if args.collision_probability else 512
    elif saved_walk:
        raise ValueError("Transfer precision walk weights only with --precision-walk")
    elif args.walk_reward_v2 is not None:
        raise ValueError("--walk-reward-v2 requires --precision-walk")
    previous_fmn = ckpt.get("training", {}).get("fmn_toys", False)
    if args.resume:
        if args.fmn_toys and not previous_fmn:
            raise ValueError("Use --init-from and a new --out for the FMN memory critic")
        args.fmn_toys = previous_fmn
    new_lab_fmn = args.fmn_toys and args.engine == "isaaclab" and not args.resume
    if args.fmn_toys:
        if ckpt.get("training", {}).get("toy_memory", False):
            raise ValueError("Choose the original waypoint model, without an external toy cache")
        if args.command_mode not in (None, "waypoint") or args.stair_velocity:
            raise ValueError("FMN toys uses 5D waypoint commands")
        if args.terrain or args.challenge not in (None, "toys"):
            raise ValueError("FMN toys requires --challenge toys")
        if args.replay not in (None, "packed"):
            raise ValueError("FMN toys needs packed replay")
        args.challenge, args.command_mode, args.replay = "toys", "waypoint", "packed"
        if not args.resume:
            args.profile = args.profile or ckpt.get("profile", "paper")
            args.camera = args.camera or "tof_v25"
            args.dr_preset = args.dr_preset or "deploy"
            args.vision_dr = args.vision_dr or "v25"
            if args.num_envs is None:
                args.num_envs = 1024 if server else 4
            defaults = dict(steps=512, epochs=4, minibatches=gcd(8, args.num_envs),
                            lr=2.e-5 if args.init_from else 3.e-5)
            if new_lab_fmn:
                # Same 65,536 samples and 8 planned steps as the 512x128 MJX run.
                # Shorter GRU/BPTT spans trade for fewer sequential solver calls.
                defaults.update(steps=64, minibatches=gcd(2, args.num_envs))
                args.lab_tof = args.lab_tof or "v25"
                if args.level_floor is None and (args.start_level is None or args.start_level >= 4):
                    args.level_floor = 4
            for key, default in defaults.items():
                if getattr(args, key) is None:
                    setattr(args, key, default)
    if args.init_from is not None:
        # Keep camera, gait and architecture, never the source course or optimizer settings.
        ckpt = dict(profile=ckpt["profile"], env=ckpt["env"])
    stored = ckpt.get("training", {})
    previous_lab = stored.get("engine") == "isaaclab"
    if previous_lab and args.engine is None:
        args.engine = "isaaclab"
    if args.resume and previous_lab != (args.engine == "isaaclab"):
        raise ValueError("Use --init-from and a new directory when switching to or from Isaac Lab")
    if args.engine == "isaaclab":
        if args.lab_fused_tof is None:
            args.lab_fused_tof = stored.get("lab_fused_tof", new_lab_fmn)
        previous_tof = stored.get("lab_tof", "enhanced")
        if args.resume and args.lab_tof and args.lab_tof != previous_tof:
            raise ValueError("Use --init-from and a new directory to change --lab-tof")
        args.lab_tof = args.lab_tof or previous_tof
        args.camera = args.camera or "tof_v25"
        if args.camera != "tof_v25" or args.vision_dr not in (None, "off", "v25"):
            raise ValueError("Isaac Lab requires --camera tof_v25 and --vision-dr v25 or off")
        if not ckpt or args.init_from:
            args.vision_dr = args.vision_dr or "v25"
    elif args.lab_tof is not None or args.lab_graph is not None or args.lab_fused_tof is not None:
        raise ValueError("Lab options require --engine isaaclab")
    saved = ckpt.get("curriculum")
    saved_env = ckpt.get("env", {})
    if ckpt and args.init_from is None:
        direct = saved_env.get("stair_velocity", False)
        if (saved or {}).get("challenge") == "stairs" or saved_env.get("terrain") == "stairs":
            raise ValueError(stairs_migration(args.resume, direct))
        if args.stair_velocity and not direct:
            raise ValueError("Use --init-from to transfer a velocity checkpoint into a new direct velocity run")
        args.stair_velocity = direct
    if args.stair_velocity:
        if args.command_mode == "waypoint" or saved_env.get("command_mode") == "waypoint":
            raise ValueError("Direct velocity requires a velocity policy, not a waypoint policy")
        args.command_mode = "velocity"
        if not ckpt or args.init_from is not None:
            args.dr_preset = args.dr_preset or "deploy"
            args.vision_dr = args.vision_dr or "v25"
    # Repeating a training command must never override the saved vision preset.
    if args.vision_dr is None and (not ckpt or args.init_from is not None) and args.dr_preset is not None:
        args.vision_dr = "off" if args.dr_preset == "off" else "deploy"
    for key, default in (("command_mode", "velocity"), ("dr_preset", "off"), ("vision_dr", "off")):
        previous = saved_env.get(key, default)
        requested = getattr(args, key)
        if requested is None:
            setattr(args, key, previous)
        elif key == "command_mode" and previous == "waypoint" and requested == "velocity":
            raise ValueError("--command-mode velocity requires a velocity checkpoint or a new run from scratch")
        elif ckpt and args.init_from is None and requested != previous:
            option = "--" + key.replace("_", "-")
            raise ValueError(f"{option} differs from checkpoint ({previous}). Use --init-from in a new directory")
    if args.command_mode == "waypoint":
        args.stable = True
    if ckpt and args.init_from is None:
        previous_challenge = (saved or {}).get("challenge")
        previous_terrain = ckpt.get("env", {}).get("terrain")
        if args.challenge and args.challenge != previous_challenge:
            raise ValueError("Challenge mismatch. Use --init-from with a new output directory")
        if previous_challenge:
            if args.terrain or args.difficulty is not None or args.curriculum is False:
                raise ValueError("Use --init-from to switch a challenge checkpoint to fixed terrain")
            args.challenge = previous_challenge
        elif args.terrain and args.terrain != previous_terrain and (
                args.terrain in TRAIN_CHALLENGES or previous_terrain in TRAIN_CHALLENGES):
            raise ValueError("Terrain mismatch. Use --init-from with a new output directory")
    if args.stair_velocity and args.challenge not in TRAIN_CHALLENGES:
        raise ValueError("--direct-velocity requires --challenge bridge or toys")
    if args.challenge:
        if args.curriculum is False or args.difficulty is not None:
            raise ValueError("Use --terrain for fixed difficulty, or --challenge for a curriculum")
        args.stable = args.curriculum = True
    start = ckpt.get("iteration", 0)
    if args.stable and ckpt and args.init_from is None and not ckpt["env"].get("stable"):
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
    args.device = str(resolve_device(args.device))
    args.auto_batch_envs = args.batch_tuned = False
    if not args.fmn_toys and any(x is not None for x in (
            args.actor_lr, args.adaptive_actor_lr, args.level_floor, args.route_guard, args.cuda_budget_gib,
            args.rollout_kv, args.tf32)):
        raise ValueError("Use FMN tuning options with --fmn-toys")
    cuda = args.device.startswith("cuda")
    if args.timing_every is None:
        args.timing_every = stored.get("timing_every", 20 if args.fmn_toys else 0)
    if args.timing_every < 0:
        raise ValueError("--timing-every must be nonnegative")
    if args.tf32 is None:
        args.tf32 = cuda and stored.get("tf32", new_lab_fmn)
    if args.tf32 and not cuda:
        raise ValueError("--tf32 requires CUDA")
    if args.adaptive_actor_lr is None:
        args.adaptive_actor_lr = stored.get("adaptive_actor_lr", new_lab_fmn)
    if args.adaptive_actor_lr and not args.target_kl:
        raise ValueError("--adaptive-actor-lr requires a positive --target-kl")
    if args.actor_lr is None:
        if args.adaptive_actor_lr:
            args.actor_lr = min(args.lr, stored.get("actor_lr", .1*args.lr)
                                if stored.get("adaptive_actor_lr") else .1*args.lr)
            args.actor_lr = max(.01*args.lr, args.actor_lr)
        elif not explicit_lr and not stored.get("adaptive_actor_lr"):
            args.actor_lr = stored.get("actor_lr", args.lr)
        else:
            args.actor_lr = args.lr
    if not 0 < args.actor_lr <= args.lr or (args.adaptive_actor_lr and args.actor_lr < .01*args.lr):
        raise ValueError("Expected 0 < actor rate <= --lr and at least 1% of --lr in adaptive mode")
    # Device availability and the memory budget are properties of this launch.
    if args.cuda_budget_gib is None:
        args.cuda_budget_gib = stored.get("cuda_budget_gib", 20. if new_lab_fmn else 0.) if cuda else 0.
    if args.precision_walk_v3 and cuda and not 1. < args.cuda_budget_gib <= 20.:
        raise ValueError("Precision walk V3/V4/V5/V6/V7 requires 1 < --cuda-budget-gib <= 20")
    if args.cuda_budget_gib and (not args.device.startswith("cuda") or not 1. < args.cuda_budget_gib < float("inf")):
        raise ValueError("--cuda-budget-gib requires CUDA and a finite budget above 1 GiB")
    if args.rollout_kv is None:
        args.rollout_kv = bool(args.cuda_budget_gib) and (not stored.get("cuda_budget_gib") or stored.get("rollout_kv", True))
    if args.rollout_kv and not args.cuda_budget_gib:
        raise ValueError("--rollout-kv requires a CUDA budget")
    if args.batch_envs is None:
        default = (16 if args.replay == "packed" else 4) if args.profile == "paper" else 32
        if args.fmn_toys:
            default = "auto" if args.device.startswith("cuda") else 8
            args.auto_batch_envs = stored.get("auto_batch_envs", False)
            args.batch_tuned = stored.get("batch_tuned", False)
        if args.cuda_budget_gib and args.cuda_budget_gib != stored.get("cuda_budget_gib"):
            args.batch_envs = "auto"
            args.batch_tuned = False
        elif args.auto_batch_envs and not args.batch_tuned and not args.cuda_budget_gib:
            args.batch_envs = stored.get("batch_limit", "auto")
        else:
            args.batch_envs = stored.get("batch_envs", default)
    if args.batch_envs == "auto":
        args.batch_tuned = False
        if not args.fmn_toys:
            raise ValueError("--batch-envs auto requires --fmn-toys")
        args.auto_batch_envs = True
        args.batch_envs = max(1, min(64, 4096 // max(1, args.steps)))
    args.engine = args.engine or ("mjx-warp" if server and args.device.startswith("cuda") else "mujoco")
    if args.engine == "isaaclab":
        if args.workers:
            raise ValueError("Isaac Lab uses a single batch. Remove --workers or use --workers 0")
        args.workers = 0
        if args.lab_graph is None:
            args.lab_graph = stored.get("lab_graph", True) and args.device.startswith("cuda")
        if args.lab_graph and not args.device.startswith("cuda"):
            raise ValueError("--lab-graph requires CUDA")
    if args.engine == "mjx-warp":
        if args.workers:
            raise ValueError("MJX-Warp runs one batch. Remove --workers or use --workers 0")
        args.workers = 0
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.workers is None:
        cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        args.workers = min(max(cpu_count - 1, 0), 8, args.num_envs) if server else 0
    if args.iterations is None and args.until is None:
        args.until = (50000 if args.fmn_toys or args.stair_velocity or args.engine == "isaaclab" else 10000) if server else start + 10
    end = start + args.iterations if args.iterations is not None else args.until
    if min(args.num_envs, args.epochs, args.threads, args.batch_envs, args.save_every, end) < 1 or args.steps < 5:
        raise ValueError("Use positive counts and at least 5 steps per rollout")
    if args.collision_probability:
        from .collision_risk import COLLISION_METADATA
        horizon = COLLISION_METADATA["contact_horizon_ticks"]
        if args.steps < horizon:
            raise ValueError(f"Collision prediction needs --steps >= {horizon} for a complete contact forecast window")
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
    env.update(saved_env)
    # Support the server patch that also stored the course floor outside the curriculum.
    floor = env.pop("level_floor", None)
    if args.fmn_toys and args.resume and args.level_floor is None:
        args.level_floor = (saved or {}).get("level_floor", stored.get("level_floor", ckpt.get("level_floor", floor)))
    if args.init_from is not None:
        # Transfer model weights, not a source task's control mode or stone geometry.
        env.pop("stair_velocity", None)
        env.pop("adaptive_speed", None)
        env.pop("precision_level", None)
        if env["difficulty"] < 0 and args.terrain and args.terrain != "toys":
            env["difficulty"] = 0.
    if args.stair_velocity:
        env["stair_velocity"] = True
    for key, default in (("forward_cap", .40), ("reverse_cap", .30)):
        requested = getattr(args, key)
        option = "--" + key.replace("_", "-")
        previous = env.pop(key, default)
        if not args.stair_velocity:
            if key == "forward_cap" and args.fmn_toys:
                continue
            if requested is not None:
                raise ValueError(f"{option} requires direct velocity")
            continue
        value = requested if requested is not None else (default if args.init_from else previous)
        if not .10 <= value <= .50:
            raise ValueError(f"{option} must be in [0.10, 0.50] m/s")
        env[key] = value
        setattr(args, key, value)
    # Count elapsed control ticks per robot, independent of PPO batch size,
    # curriculum resets and changes to --steps or --num-envs on resume.
    if args.vision_dr == "v25":
        env["vision_steps"] = 0 if args.init_from else saved_env.get("vision_steps", 0)
    else:
        env.pop("vision_steps", None)
    env.update(command_mode=args.command_mode, dr_preset=args.dr_preset, vision_dr=args.vision_dr)
    if args.stable:
        env["stable"] = True
    if not ckpt:
        env["camera"] = "tof_v25"
    previous = env.get("camera", "legacy")
    depth.apply_camera_args(env, args)
    if args.resume and previous != env["camera"] and "tof_v25" in (previous, env["camera"]):
        raise ValueError("Switch V25 intrinsics with --init-from in a new directory")
    if not ckpt or env["camera"] != previous:
        env["approach_m"] = .50 if env["camera"] in ("tof_main", "tof_v25") else .30
    env.update({key: getattr(args, key) for key in fields if getattr(args, key) is not None})
    fixed = args.terrain is not None or args.difficulty is not None
    if args.difficulty is not None:
        if args.terrain == "flat":
            raise ValueError("Flat terrain has no difficulty")
        if env["terrain"] == "flat":
            env["terrain"] = "stones"
    if args.curriculum is None:
        args.curriculum = not fixed and (args.start_level is not None or saved is not None or
                                         (server and (not ckpt or args.init_from is not None)))
    course = None
    if args.curriculum:
        if fixed:
            raise ValueError("Choose a curriculum or fixed terrain/difficulty")
        if saved is not None:
            restored = dict(saved)
            if args.level_floor is not None:
                restored["level_floor"] = args.level_floor
            course = Curriculum(**restored)
            if args.window is not None and args.window != course.window:
                raise ValueError("Use a new run to change the saved episode window")
        else:
            # Negative levels preserve all historical L0..L10 comparisons.
            first = COUNTS.index(16) if args.fmn_toys else 0
            if args.precision_walk_v3:
                first = args.level_floor
            course = Curriculum(level=args.start_level if args.start_level is not None else first,
                                window=args.window if args.window is not None else (2048 if args.stable else 64),
                                stable=args.stable, challenge=args.challenge, toy_warmup=args.fmn_toys,
                                level_floor=args.level_floor, precision_walk=args.precision_walk,
                                walk_reward_v3=args.precision_walk_v3)
        course.apply(env)
    elif args.start_level is not None or args.window is not None:
        raise ValueError("--start-level and --window require a curriculum")
    if env["terrain"] == "stairs":  # A fixed-terrain transfer must also select an active target.
        raise ValueError(stairs_migration(args.init_from, args.stair_velocity))
    # Resolve against the actual terrain, including fixed-terrain runs and restored courses.
    supports_adaptive = args.stair_velocity or (args.command_mode == "waypoint" and env["terrain"] in TRAIN_CHALLENGES)
    if args.adaptive_speed is None:
        args.adaptive_speed = supports_adaptive and env.get("adaptive_speed", True)
    if supports_adaptive:
        env["adaptive_speed"] = args.adaptive_speed
    elif args.adaptive_speed:
        raise ValueError("--adaptive-speed requires direct velocity or waypoint commands on bridge or toys")
    else:
        env.pop("adaptive_speed", None)
    previous_corridor = saved_env.get("toy_corridor", False)
    if args.toy_corridor is None:
        args.toy_corridor = previous_corridor if args.resume else args.fmn_toys
    elif args.resume and args.toy_corridor != previous_corridor:
        raise ValueError("Use --init-from and a new --out to change --toy-corridor")
    if args.toy_corridor:
        if env["terrain"] != "toys" or args.command_mode != "waypoint":
            raise ValueError("--toy-corridor requires toy waypoints")
        env["toy_corridor"] = True
    else:
        env.pop("toy_corridor", None)
    prior_guard = env.pop("route_guard", False)
    prior_cap = env.pop("waypoint_forward_cap", None)
    if args.fmn_toys:
        if args.route_guard is None:
            args.route_guard = prior_guard if args.resume else new_lab_fmn and args.toy_corridor
        if args.route_guard:
            if not args.toy_corridor:
                raise ValueError("--route-guard requires FMN corridor waypoints")
            env["route_guard"] = True
        if args.forward_cap is None and args.adaptive_speed:
            args.forward_cap = prior_cap if args.resume else 1.
        if args.forward_cap is not None:
            if not args.adaptive_speed:
                raise ValueError("FMN --forward-cap requires adaptive waypoints")
            env["waypoint_forward_cap"] = args.forward_cap
    env.pop("precision_walk", None)
    env.pop("walk_reward_v2", None)
    env.pop("walk_reward_v3", None)
    env.pop("walk_reward_v4", None)
    env.pop("walk_reward_v7", None)
    if args.precision_walk:
        if (not course or not course.precision_walk or not args.adaptive_speed
                or course.walk_reward_v3 != args.precision_walk_v3):
            raise ValueError("Use the matching precision walk curriculum and adaptive waypoints")
        if not .10 <= env["speed"] <= .35:
            raise ValueError("Nominal walk speed must be between 0.10 and 0.35 m/s")
        if args.precision_walk_v3:
            from .precision_terrain import V3_LEVELS
            if env["speed"] > V3_LEVELS[course.min_level][1]:
                raise ValueError("Nominal speed exceeds the lowest selected preparation level cap")
        env["wait_s"] = 0.
    T1Env(**env)  # Validate before spawning workers.
    if args.precision_walk:
        env["precision_walk"] = True
        env["walk_reward_v2"] = args.walk_reward_v2
        if args.precision_walk_v3:
            env["walk_reward_v3"] = True
        if args.spatial_toys:
            env["walk_reward_v4"] = True
        if args.dynamic_footholds:
            env["walk_reward_v7"] = True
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


class _BatchTuner:
    """Compare normal full PPO updates without any extra passes over the data."""

    def __init__(self, width, tuned=False):
        self._restart(width)
        self.finished = tuned or self.finished

    def _restart(self, width):
        self.limit = self.width = width
        self.finished = width <= 8
        self.samples = {}
        self.medians = {}

    def observe(self, metrics):
        if metrics["batch_retries"]:
            # No timing from a partial retry. Never revisit an unsafe width.
            self._restart(int(metrics["batch_envs_used"]))
        elif not self.finished and metrics.get("ppo_steps", not metrics.get("kl_stop")):
            times = self.samples.setdefault(self.width, [])
            attempts = metrics.get("ppo_steps", 1) + int(bool(metrics.get("kl_stop")))
            times.append(metrics["update_s"] / attempts)
            if len(times) == 4:
                self.medians[self.width] = median(times[1:])  # one warm-up per shape
                if self.width <= 8:
                    self.width = min(self.medians, key=self.medians.get)
                    self.finished = True
                else:
                    self.width = max(8, self.width // 2)
        return self.width


def run(args, server=False):
    # Reject transfers before opening any source. configure() also guards
    # against loading V6 or V7 through a different task's transfer flag.
    if (args.dynamic_footholds or args.collision_probability or args.risk_warmup) and args.init_from:
        raise ValueError("V6 and V7 (also V8) do not use --init-from. Use --fresh or resume the same version")
    if (args.stair_velocity or args.fmn_toys) and args.fresh and args.init_from is not None:
        raise ValueError("Use --fresh for a random start or --init-from for weight transfer")
    if args.fresh or args.init_from is not None:
        if args.resume:
            raise ValueError("--fresh or --init-from cannot be combined with --resume")
        if any(p.name != ".training.lock" for p in args.out.iterdir()):
            raise ValueError("--fresh or --init-from requires an empty output directory")
    latest = args.out / "latest.pt"
    if server and args.resume is None and latest.exists():
        args.resume = latest
    if args.risk_warmup and not args.resume and not args.fresh:
        raise ValueError("Start V8 with --fresh in an empty directory or resume a V8 checkpoint")
    if args.dynamic_footholds and not args.resume and not args.fresh:
        raise ValueError("Start V7 with --fresh in an empty directory or resume a V7 checkpoint")
    if latest.exists() and (not args.resume or args.resume.resolve() != latest.resolve()):
        raise ValueError(f"Use --resume {latest} or a new output directory")
    source = args.init_from or args.resume
    if source and not source.is_file():
        raise ValueError(f"Missing checkpoint {source}")
    ckpt = torch.load(source, weights_only=True, map_location="cpu") if source else {}
    start, end, env, course = configure(args, ckpt, server)
    toy_objective = TOY_CORRIDOR_OBJECTIVE if args.toy_corridor else TOY_OBJECTIVE
    if args.precision_walk:
        from .precision_terrain import (LEGACY_OBJECTIVE, OBJECTIVE, PERIOD, LEVELS, V3_LEVELS,
                                        V3_OBJECTIVE, V4_OBJECTIVE, V7_OBJECTIVE)
        toy_objective = (V7_OBJECTIVE if args.dynamic_footholds else V4_OBJECTIVE if args.spatial_toys
                         else V3_OBJECTIVE if args.precision_walk_v3
                         else OBJECTIVE if args.walk_reward_v2 else LEGACY_OBJECTIVE)
    if (args.resume and env["terrain"] == "toys"
            and ckpt.get("training", {}).get("toy_objective") != toy_objective):
        raise ValueError(f"Toy reward and map targets changed. Use --init-from {source} with a new --out directory")
    if start >= end:
        print(f"Already at update {start}, target {end}. Use --until or --iterations to extend.")
        return
    budget = CudaBudget(args.device, args.cuda_budget_gib) if args.cuda_budget_gib else None
    if budget is not None:
        budget.refresh()
    if args.fmn_toys and args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed + start)
    model = T1Policy(args.profile, command_mode=args.command_mode, camera=env["camera"])
    source_fmn = ckpt.get("training", {}).get("fmn_toys", False)
    if args.init_from and not source_fmn:
        # Verify the full legacy state strictly before replacing its value MLP.
        model.load_transfer(ckpt["model"], ckpt["env"].get("command_mode", "velocity"))
    if args.fmn_toys:
        model.enable_fmn_toys(precision_walk=args.precision_walk, walk_reward_v3=args.precision_walk_v3)
    spatial_source = ckpt.get("training", {}).get("spatial_toys", False)
    if args.spatial_toys and spatial_source:
        model.enable_spatial_toys(env.get("mount"))
    foothold_source = ckpt.get("training", {}).get("foothold_memory", False)
    if foothold_source:
        model.enable_foothold_memory()
    if args.init_from and source_fmn:
        if not args.fmn_toys:
            raise ValueError("Use toys-fmn to transfer an FMN toys checkpoint")
        weights = ckpt["model"]
        if args.precision_walk and not ckpt["training"].get("precision_walk"):
            # Only this new training-only decoder is absent in FMN V3.
            weights = {**weights, **{"toy_clearance."+k: v for k, v in model.toy_clearance.state_dict().items()}}
        if args.spatial_toys and not spatial_source:
            # Keep the locomotion policy and odometer. The old critic fits a
            # different return distribution, and its auxiliary classifiers
            # may already have converged to the class priors.
            reset = ("critic.", "toy_occ.", "toy_clearance.")
            weights = {k: v for k, v in weights.items() if not k.startswith(reset)}
            weights.update({k: v for k, v in model.state_dict().items() if k.startswith(reset)})
        model.load_state_dict(weights, strict=True)
    if args.spatial_toys and not spatial_source:
        model.enable_spatial_toys(env.get("mount"), preserve=bool(args.init_from))
    if args.foothold_memory and not foothold_source:
        # Restore all V4 weights strictly first, including critic and spatial
        # decoders. Widen only the actor inputs before creating the optimizer.
        model.enable_foothold_memory(preserve=bool(args.init_from))
    if args.collision_probability:
        model.enable_collision_probability(dynamic_footholds=args.dynamic_footholds, risk_warmup=args.risk_warmup)
    if args.risk_field_v7:
        model.enable_risk_field_v7()
    gate = None
    if args.risk_warmup:
        from .risk_warmup import RiskGate
        gate = RiskGate.restore(ckpt) if args.resume else RiskGate()
        model.risk_alpha = gate.alpha
    model = model.to(args.device)
    # Use CUDA fused Adam on new budgeted runs. Loading a checkpoint restores
    # its optimizer and its step-tensor placement, including on legacy resumes.
    optimizer = make_optimizer(model, args.lr, fused=True if budget is not None else None)
    if args.resume:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for group in optimizer.param_groups[:3]:
            group["lr"] = args.lr
        if args.spatial_toys:
            optimizer.param_groups[-1]["lr"] = SPATIAL_HEAD_LR
    if args.fmn_toys:
        optimizer.param_groups[0]["lr"] = args.actor_lr
    samples = ckpt.get("total_samples", 0) if args.resume else 0
    vision_steps = env.get("vision_steps", 0)
    del ckpt
    training = {k: getattr(args, k) for k in ("num_envs", "steps", "epochs", "minibatches", "seed", "lr", "batch_envs", "replay", "engine", "target_kl")}
    if gate is not None:
        from .risk_warmup import SETTINGS
        training.update(risk_warmup=True, first_risk_version=1, risk_alpha=gate.alpha, risk_schedule=SETTINGS)
    training["tof_sampling"] = depth.sampling_info(env["camera"])
    tuner = None
    if args.auto_batch_envs:
        if budget is not None:
            tuner = BudgetTuner(args.batch_envs, args.num_envs // args.minibatches, args.batch_tuned)
        else:
            tuner = _BatchTuner(args.batch_envs, args.batch_tuned)
    if args.fmn_toys:
        training.update(fmn_toys=True, auto_batch_envs=args.auto_batch_envs,
                        fused_adam=bool(optimizer.param_groups[0].get("fused")),
                        actor_lr=args.actor_lr, adaptive_actor_lr=args.adaptive_actor_lr,
                        cuda_budget_gib=args.cuda_budget_gib, rollout_kv=args.rollout_kv,
                        level_floor=args.level_floor, tf32=args.tf32, timing_every=args.timing_every,
                        critic_memory="copy_actor", critic_memory_tag="true_step",
                        gae_lambda=model.gae_lambda, max_grad_norm=3., toy_occ_weight=.2)
    randomization = dict(domain_randomization=domain.describe(args.dr_preset),
                         vision_randomization=vision_dr.describe(args.vision_dr))
    if args.precision_walk:
        training.update(precision_walk=True, clearance_weight=.1, period_m=PERIOD,
                        density_reference_area_m2=2.6*1.1, walk_schedule=LEVELS, segment="planar_goal")
        if args.precision_walk_v3:
            from . import uwb
            from .precision_terrain import PREPARATION
            training.update(walk_reward_v3=True, walk_schedule=V3_LEVELS, walk_preparation=PREPARATION,
                            uwb_profile=uwb.profile(), toy_occ_contrast_weight=.1)
            if args.spatial_toys:
                from .precision_memory_legs import RETURN_PROBABILITY
                from .precision_reward_v4 import RECOVERY_M
                training.update(walk_reward_v4=True, spatial_toys=True, spatial_grid=[3, 9], relief_scale_m=.04,
                                spatial_version=1, aux_head_lr=SPATIAL_HEAD_LR, recovery_m=RECOVERY_M,
                                return_probability=RETURN_PROBABILITY)
                if args.foothold_memory:
                    training.update(foothold_memory=True)
                if args.collision_probability:
                    from .collision_risk import COLLISION_METADATA
                    training.update(COLLISION_METADATA)
                if args.dynamic_footholds:
                    from .precision_memory_legs import V7_RETURN_PROBABILITY, V7_RETURN_SPACING_M
                    training.update(dynamic_footholds=True, return_probability=V7_RETURN_PROBABILITY,
                                    return_spacing_m=V7_RETURN_SPACING_M)
                if args.risk_field_v7:
                    training.update(risk_field_v7=True)
            waypoint_dr = uwb.profile()
        else:
            waypoint_dr = dict(xy_bias_m=.015, yaw_bias_rad=.015, pose_delay_ms=[0, 20, 40])
        randomization["waypoint_dr"] = waypoint_dr if args.dr_preset != "off" else {}
    options = {}
    if args.engine == "isaaclab":
        training.update(lab_tof=args.lab_tof, lab_graph=args.lab_graph, lab_fused_tof=args.lab_fused_tof)
        options.update(lab_tof_mode=args.lab_tof, lab_graph=args.lab_graph, lab_fused_tof=args.lab_fused_tof)
        from .lab_tof import describe
        randomization["vision_randomization"] = describe(
            args.vision_dr, "warp_terrain", enhanced=args.lab_tof == "enhanced")
    cfg = dict(vars(args), env=env, start=start, end=end, **training,
               torch=str(torch.__version__), **randomization,
               runtime=launch_metadata(args.device, torch.cuda),
               course=course.state() if course else None)
    if not args.risk_warmup:
        cfg.pop("risk_warmup")
    if not args.foothold_memory:
        cfg.pop("foothold_memory")
    if not args.collision_probability:
        cfg.pop("collision_probability")
    if not args.dynamic_footholds:
        cfg.pop("dynamic_footholds")
    if env["terrain"] == "toys":
        cfg["toy_objective"] = training["toy_objective"] = toy_objective
    if args.precision_walk:
        mode = f"resume={args.resume}" if args.resume else (
            f"init={args.init_from}" if args.init_from else "fresh")
        limit = f"{budget.effective_bytes / 2**30:.2f} GiB" if budget is not None else "off"
        features = ("V8 first-hit risk with gated action feedback | " if args.risk_warmup
                    else "V7 dynamic footholds and wheel path risk | " if args.dynamic_footholds
                    else "V6 ToF foothold collision probability | " if args.collision_probability
                    else "V5 ToF foothold memory | " if args.foothold_memory
                    else "V4 ToF 3x9 | " if args.spatial_toys else "")
        print(f"T1 precision-walk | {features}{toy_objective} | {mode} | out={args.out} | "
              f"{args.num_envs} x {args.steps} | PPO {args.epochs} x {args.minibatches} | "
              f"CUDA budget={limit}", file=sys.stderr, flush=True)
        if args.resume and toy_objective == LEGACY_OBJECTIVE:
            print("Resuming V1 rewards. For a separate V2 run use ./t1.sh lab precision-walk-v2 "
                  "--fresh or --init-from <V1 checkpoint>.", file=sys.stderr, flush=True)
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
        stream = Stream.start(model, args.num_envs, env, args.seed + start * args.num_envs, args.workers, course, args.engine, **options)
        stack.callback(stream.envs.close)
        if args.engine != "mujoco":
            stream.envs.fault_log = args.out / "numeric_faults.jsonl"
        stop = stack.enter_context(stop_request())

        def checkpoint(metadata):
            state = dict(metadata, model=model.state_dict(), optimizer=optimizer.state_dict())
            save(latest, state)
            return state

        pending = None
        for iteration in range(start + 1, end + 1):
            wall_begin = time.perf_counter()
            if args.engine != "mujoco":
                stream.envs.iteration = iteration
            # Freeze alpha through collection and all replay epochs, including OOM retries.
            if gate is not None:
                # A successful segment can keep its old field until a physical
                # reset. Track lanes at rollout start, before step_arrays mutates them.
                generation = course.generation
                current = stream.tracker.generation == generation
            planned_width = args.batch_envs
            stable_batch = iteration > start + 1 and (tuner is None or tuner.finished)
            try:
                if budget is not None:
                    budget.start_rollout()
                begin = time.perf_counter()
                sample = args.timing_every and (iteration == start + 1 or iteration % args.timing_every == 0)
                timer = PhaseTimer(args.device) if sample else None
                initial, batch = collect(model, stream, args.steps, compact=args.replay == "packed",
                                         kv_budget=budget if args.rollout_kv else None, timer=timer)
                if timer:
                    timer.mark("other")
                if args.device.startswith("cuda"):
                    # Keep pending rollout work out of the measured update time.
                    torch.cuda.synchronize(args.device)
                if budget is not None:
                    budget.start_ppo()
                    if tuner is not None:
                        args.batch_envs = tuner.fit_before_update(budget.ppo_base_mib, budget.torch_limit_mib)
            except (RuntimeError, FloatingPointError, ValueError):
                # Collection never updates the optimizer or model weights. The
                # course may already have advanced in the incomplete rollout.
                if pending is not None:
                    try:
                        checkpoint(pending)
                        print(f"Saved completed update {iteration - 1} to {latest}", file=sys.stderr)
                    except Exception as exc:
                        print(f"Emergency checkpoint failed: {exc}", file=sys.stderr)
                raise
            collected = time.perf_counter()
            metrics = update(model, optimizer, initial, batch, args.epochs, args.batch_envs,
                             packed=args.replay == "packed", minibatches=args.minibatches,
                             target_kl=args.target_kl, auto_batch_envs=args.auto_batch_envs)
            if budget is not None:
                # Adam has consumed the gradients. Do not carry them into the next
                # rollout or hide their size inside the next PPO baseline.
                optimizer.zero_grad(set_to_none=True)
            if gate is not None:
                same = generation == course.generation and current.any()
                subset = {}
                if same and not current.all() and course.level >= 1 and iteration > SETTINGS["warmup"]:
                    from .risk_warmup import current_cohort
                    subset = current_cohort(batch, current)
            del initial, batch  # Free rollout storage before collecting the next one.
            finish = time.perf_counter()
            samples += args.num_envs * args.steps
            metrics.update(stream.tracker.metrics(), total_samples=samples, collect_s=collected-begin,
                           update_s=finish-collected, samples_per_s=args.num_envs * args.steps / (finish-begin))
            if timer:
                metrics.update(timer.seconds())
            if args.fmn_toys:
                metrics.update(iteration_s=finish - begin, rollout_samples=args.num_envs * args.steps)
                metrics["ppo_updates_per_s"] = metrics["ppo_steps"] / (finish - begin)
                metrics["rollout_kv_mib"] = stream.kv_mib
                if args.adaptive_actor_lr:
                    next_lr = adapt_actor_lr(optimizer, metrics, args.target_kl, args.lr)
                    training["actor_lr"] = metrics["actor_lr_next"] = next_lr
                # If the unchanged policy fails its first check, do not
                # weaken KL protection. Revert to ordinary sampling next time.
                metrics["replay_fallbacks"] = int(stream.kv_mib > 0 and not metrics["ppo_steps"])
                if metrics["replay_fallbacks"]:
                    training["rollout_kv"] = args.rollout_kv = False
                if args.tf32 and not metrics["ppo_steps"]:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    training["tf32"] = args.tf32 = False
                    metrics["tf32_fallback"] = 1
            if budget is not None:
                metrics.update(budget.report(), budget_downshift=int(args.batch_envs < planned_width),
                               stable_batch=int(stable_batch))
                if args.precision_walk:
                    metrics["walk_standard_load"] = int(
                        (args.num_envs, args.steps, args.epochs, args.minibatches, args.profile) ==
                        (512, 64, 4, 2, "paper"))
            if tuner is not None:
                args.batch_envs = tuner.observe(metrics)
                training.update(batch_envs=args.batch_envs, batch_limit=tuner.limit, batch_tuned=tuner.finished)
                metrics.update(batch_envs_next=args.batch_envs, batch_tuned=int(tuner.finished))
            if budget is None and args.device.startswith("cuda"):
                if args.engine != "mujoco":
                    free, total = torch.cuda.mem_get_info(args.device)
                    metrics["device_used_mib"] = (total - free) / 2**20
                metrics["peak_cuda_mib"] = torch.cuda.max_memory_allocated(args.device) / 2**20
            if args.vision_dr == "v25":
                vision_steps += args.steps
                metrics.update(vision_control_steps=vision_steps, vision_ramp=vision_dr.v25_progress(vision_steps))
            if gate is not None:
                metrics["risk_gate_envs"] = int(current.sum()) if same else 0
                metrics.update(gate.update(iteration, course.level if same else None, {**metrics, **subset}))
                model.risk_alpha = training["risk_alpha"] = gate.alpha
            # Validate before touching a good checkpoint.
            line = json.dumps(dict(iteration=iteration, **metrics), allow_nan=False)
            archive = args.archive_every and iteration % args.archive_every == 0
            stopping = bool(stop)
            due = (archive or iteration % args.save_every == 0 or iteration == end or stopping
                   or ((args.engine == "isaaclab" or args.fmn_toys) and iteration == 1))
            if due or args.engine == "isaaclab" or args.fmn_toys:
                saved_env = dict(env)
                if args.vision_dr == "v25":
                    saved_env["vision_steps"] = vision_steps
                pending = dict(iteration=iteration, profile=model.profile, training=training, env=saved_env,
                               total_samples=samples, curriculum=course.state() if course else None,
                               **randomization)
                if gate is not None:
                    pending["risk_gate"] = gate.snapshot()
                if due:
                    state = checkpoint(pending)
                    pending = None
                    if archive:
                        save(args.out / f"update_{iteration:07d}.pt", state)
            if args.fmn_toys:
                # Includes checkpoint and archive writes. Excludes console/TensorBoard I/O.
                metrics["wall_iteration_s"] = time.perf_counter() - wall_begin
                line = json.dumps(dict(iteration=iteration, **metrics), allow_nan=False)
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
    if argv[:1] == ["stairs"]:
        parser(True).error(stairs_migration())
    shortcut = argv[0] if argv and argv[0] in (*TRAIN_CHALLENGES, *DIRECT_SHORTCUTS) else None
    direct = DIRECT_SHORTCUTS.get(shortcut)
    server = shortcut is not None or argv[:1] == ["server"]
    if server or argv[:1] == ["train"]:
        argv.pop(0)
    p = parser(server)
    if shortcut:
        p.set_defaults(out=None)
    if direct:
        p.prog = f"./t1.sh {shortcut}"
        p.description = (f"Direct velocity training on {direct}. Defaults to paper, 1024 environments, "
                         "deploy and V25, 50000 updates.")
    args = p.parse_args(argv)
    if (args.precision_walk or args.precision_walk_v2 or args.precision_walk_v3
            or args.spatial_toys or args.foothold_memory or args.collision_probability or args.dynamic_footholds or args.risk_warmup):
        args.fmn_toys = True
        if args.out == p.get_default("out"):
            suffix = ("-v8" if args.risk_warmup else "-v7" if args.dynamic_footholds else "-v6" if args.collision_probability
                      else "-v5" if args.foothold_memory
                      else "-v4" if args.spatial_toys
                      else "-v3" if args.precision_walk_v3
                      else "-v2" if args.precision_walk_v2 else "")
            args.out = Path("runs/t1_lab31_precision-walk" + suffix)
    if args.fmn_toys:
        if shortcut:
            p.error("Use ./t1.sh toys-fmn or server --fmn-toys")
        if args.out == p.get_default("out"):
            args.out = Path("runs/t1_lab31_toys-fmn" if args.engine == "isaaclab" else "runs/t1_toys_fmn_waypoint")
    if args.engine == "isaaclab":
        if shortcut:
            p.error("Use ./t1.sh lab <task> or server --engine isaaclab for isolated outputs")
        if args.out == p.get_default("out"):
            args.out = Path("runs/t1_lab31_server" if server else "runs/t1_lab31")
    if direct:
        if args.terrain or args.challenge not in (None, direct) or args.command_mode == "waypoint":
            p.error(f"Use {shortcut} only with --challenge {direct} and velocity commands")
        args.challenge = direct
        args.stair_velocity, args.command_mode = True, "velocity"
        args.out = args.out or Path(f"runs/t1_{direct}_velocity_1024")
    elif shortcut:
        if args.stair_velocity:
            p.error("Use stairs-velocity, toys-velocity or server --direct-velocity instead")
        if args.terrain or args.challenge or args.fresh:
            p.error("Use server for --fresh, --terrain or explicit --challenge")
        args.challenge = shortcut
        source = args.init_from or args.resume
        if args.out is None and args.command_mode is None and source and source.is_file():
            # Select the right directory before acquiring its training lock.
            saved = torch.load(source, map_location="meta", weights_only=True)
            args.command_mode = saved["env"].get("command_mode", "velocity")
        suffix = "_waypoint" if args.command_mode == "waypoint" else ""
        args.out = args.out or Path(f"runs/t1_{shortcut}{suffix}_1024")
    try:
        with locked_run(args.out):
            if shortcut and not args.resume and not (args.out/"latest.pt").exists():
                # Legacy shortcuts transfer from stones. Direct velocity starts from
                # scratch unless a checkpoint was requested explicitly.
                if not direct:
                    args.init_from = args.init_from or Path("runs/t1_stable_1024/latest.pt")
                else:
                    if not args.init_from:
                        args.profile = args.profile or "paper"
                    if args.minibatches is None and args.num_envs is not None:
                        args.minibatches = gcd(8, args.num_envs)
                for key, default in dict(num_envs=1024, steps=64, epochs=3, batch_envs=32,
                                         minibatches=8, replay="packed", lr=2.e-5 if args.init_from else 3.e-5).items():
                    if getattr(args, key) is None:
                        setattr(args, key, default)
            run(args, server)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
