"""Isolated Isaac Lab 3.1 setup for T1 on Linux x86_64. No system changes.

See https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/isaaclab/installation.html
and https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html
"""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-t1-lab31"
LAB_MIN = (595, 58, 3)
CUDA_MIN = (580, 65, 6)
# The published isaaclab wheel includes isaaclab_newton. No Isaac Sim, OptiX or JAX.
PACKAGES = (
    "isaaclab==3.1.0", "torch==2.11.0", "torchvision==0.26.0",
    "newton[sim]==1.9.0", "warp-lang==1.20.1", "mujoco==4.1.0", "mujoco-warp~=4.1.0",
    "PyYAML>=6,<7", "tensorboard", "einops",
)


def driver_mode(version):
    if not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", version):
        raise ValueError(f"Expected the complete driver version from nvidia-smi, got {version!r}")
    parts = tuple(int(p) for p in version.split("."))
    if parts < CUDA_MIN:
        raise ValueError(f"Driver {version} is below 580.65.06 for this CUDA 13.0 stack")
    return "official" if parts >= LAB_MIN else "experimental-580"


def inspect_host():
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("This T1 installer targets Linux x86_64 only")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True)
    versions = {s.strip() for s in output.splitlines() if s.strip()}
    if len(versions) != 1:
        raise ValueError("nvidia-smi did not return a single driver version")
    version = versions.pop()
    mode = driver_mode(version)
    print(f"NVIDIA {version} | {mode} | Isaac Lab 3.1.0, Newton MJWarp, Torch cu130, no OptiX",
          flush=True)
    if mode == "experimental-580":
        print("Below Isaac Lab's Linux x86_64 driver minimum 595.58.03. "
              "Use install --experimental-580 only for testing. Run probe and a small T1 rollout first.",
              flush=True)
    return mode


def clean_env():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT",
                "UV_TARGET", "UV_PREFIX", "UV_SYSTEM_PYTHON", "UV_CLEAR", "T1_PYTHON"):
        env.pop(key, None)
    env.setdefault("UV_HTTP_TIMEOUT", "300")
    return env


def install(mode, experimental):
    if mode != "official" and not experimental:
        raise ValueError("Experimental installation requires --experimental-580")
    uv = shutil.which("uv")
    if not uv:
        raise ValueError("Install uv with --torch-backend cu130 support first")
    python = VENV / "bin/python"
    marker = VENV / ".t1-lab31"
    env = clean_env()
    if VENV.is_symlink() or marker.is_symlink():
        raise ValueError(f"Refusing symlink at {VENV} or {marker}")
    if not VENV.exists():
        subprocess.run([uv, "venv", "--python", "3.12", str(VENV)], env=env, check=True)
        marker.write_text("installing")
    if not (marker.is_file() and python.is_file() and (VENV / "pyvenv.cfg").is_file()):
        raise ValueError(f"Existing directory is not a managed T1 Lab environment: {VENV}")
    marker.write_text("installing")
    subprocess.run([uv, "pip", "install", "--python", str(python), "--index", "https://pypi.nvidia.com",
                    "--torch-backend", "cu130", *PACKAGES], env=env, check=True)
    subprocess.run([uv, "pip", "check", "--python", str(python)], env=env, check=True)
    marker.write_text(mode)
    print(f"Installed {python}. Select a free GPU with CUDA_VISIBLE_DEVICES and run probe.")


def runtime_venv():
    """An isolated checkout can reuse another managed Lab installation for execution only."""
    return Path(os.environ.get("T1_LAB31_VENV") or VENV).absolute()


def probe(mode):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not mask or mask == "-1" or "," in mask:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one assigned GPU index or UUID before probe")
    runtime = runtime_venv()
    marker = runtime / ".t1-lab31"
    if runtime.is_symlink() or marker.is_symlink() or not marker.is_file() or not (runtime / "pyvenv.cfg").is_file():
        raise ValueError(f"Expected a managed Lab environment at {runtime}. Check T1_LAB31_VENV or run install")
    installed = marker.read_text().strip()
    if installed not in ("official", "experimental-580"):
        raise ValueError("Installation incomplete. Retry install")
    if mode != "official" and installed != "experimental-580":
        raise ValueError("Below the Lab driver minimum. Run install --experimental-580 to opt in")
    subprocess.run([str(runtime / "bin/python"), "-I", str(Path(__file__).resolve()), "_gpu"],
                   env=clean_env(), check=True)


def warp_check(wp, tensor):
    @wp.kernel
    def add_one(values: wp.array(dtype=wp.float32)):
        i = wp.tid()
        values[i] = values[i] + 1.0

    wp.launch(add_one, dim=tensor.numel(), inputs=[wp.from_torch(tensor)], device="cuda:0")
    wp.synchronize_device("cuda:0")


def gpu_probe():
    from importlib.metadata import version

    if Path(sys.prefix).resolve() != runtime_venv().resolve() or sys.version_info[:2] != (3, 12):
        raise ValueError("Expected the managed Python 3.12 environment")
    for requirement in PACKAGES:
        if "==" in requirement:
            name, expected = requirement.split("==")
            name = name.split("[")[0]
            if version(name).split("+")[0] != expected:
                raise ValueError(f"{name} {version(name)} installed, expected {expected}")
    if not version("mujoco-warp").startswith("4.1."):
        raise ValueError(f"Expected mujoco-warp 4.1.x, got {version('mujoco-warp')}")
    import isaaclab
    import mujoco_warp  # noqa: F401
    import newton
    import torch
    import warp as wp
    from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver  # noqa: F401
    from isaaclab_newton.physics.mjwarp_solver_cfg import MJWarpSolverCfg  # noqa: F401

    if torch.version.cuda != "13.0" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expected Torch cu130 and one CUDA device")
    if torch.cuda.get_device_capability(0) < (7, 5):
        raise ValueError("CUDA 13 requires compute capability 7.5+")
    wp.init()
    if not wp.is_cuda_available() or wp.get_cuda_device_count() != 1:
        raise ValueError("Warp did not detect the assigned GPU")
    # Exercise cuBLAS, backward, a JIT-compiled Warp kernel and shared CUDA memory.
    x = torch.ones((16, 16), device="cuda:0", requires_grad=True)
    (x @ x).sum().backward()
    torch.cuda.synchronize()
    warp_check(wp, x.grad.flatten())
    if not torch.all(x.grad == 33.).item():
        raise RuntimeError("Unexpected GPU result after Torch/Warp interoperability check")
    print(f"PASS GPU compute | {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
          f"Warp {wp.__version__} | Isaac Lab {isaaclab.__version__} | Newton {newton.__version__} | "
          f"MuJoCo Warp {version('mujoco-warp')}")


def check_smoke(task, out):
    """Validate the actual task and both updates before reporting a passing probe."""
    cfg = json.loads((out / "config_0.json").read_text())
    terrain = "bridge" if task in ("stairs-velocity", "bridge") else "toys"
    mode = "velocity" if task.endswith("-velocity") else "waypoint"
    env = cfg["env"]
    if (cfg["engine"], env["terrain"], env["command_mode"], env["camera"], env["vision_dr"]) != (
            "isaaclab", terrain, mode, "tof_v25", "v25"):
        raise ValueError(f"Unexpected environment for {task} in {out}")
    v8 = task == "precision-walk-v8"
    v7 = v8 or task == "precision-walk-v7"
    v6 = v7 or task == "precision-walk-v6"
    v5 = v6 or task == "precision-walk-v5"
    v4 = v5 or task == "precision-walk-v4"
    v3 = v4 or task == "precision-walk-v3"
    walk = v3 or task in ("precision-walk", "precision-walk-v2")
    if cfg.get("risk_warmup", False) != v8:
        raise ValueError(f"Unexpected risk warmup setting for {task} in {out}")
    if cfg.get("dynamic_footholds", False) != v7 or env.get("walk_reward_v7", False) != v7:
        raise ValueError(f"Unexpected dynamic foothold settings for {task} in {out}")
    if cfg.get("collision_probability", False) != v6:
        raise ValueError(f"Unexpected collision probability setting for {task} in {out}")
    if v6 and (not cfg.get("fresh") or cfg.get("init_from") or cfg.get("resume")
               or cfg.get("risk_version") != 1 or cfg.get("collision_threshold_m") != 0.
               or cfg.get("margin_threshold_m") != .01 or cfg.get("collision_loss_weight") != .2
               or cfg.get("contact_horizon_ticks") != 10 or cfg.get("contact_threshold_n") != .5
               or cfg.get("contact_loss_weight") != .1):
        raise ValueError(f"Expected a fresh {task} smoke run in {out}")
    if cfg.get("foothold_memory", False) != v5:
        raise ValueError(f"Unexpected foothold memory setting for {task} in {out}")
    if v4 and (not cfg.get("spatial_toys") or cfg.get("spatial_grid") != [3, 9]
               or not env.get("walk_reward_v4")):
        raise ValueError(f"Expected {task} with 3x9 measured ToF relief in {out}")
    if v3:
        if (not env.get("walk_reward_v3")
                or not 1 < cfg.get("cuda_budget_gib", 0) <= 20 or not cfg.get("waypoint_dr")):
            raise ValueError(f"Expected {task} with UWB and a CUDA budget in {out}")
    if task == "precision-walk-v2":
        if not env.get("walk_reward_v2"):
            raise ValueError(f"V2 smoke loaded an older reward in {out}")
        if not 1 < cfg.get("cuda_budget_gib", 0) <= 20:
            raise ValueError(f"Missing or invalid precision walk V2 CUDA budget in {out}")
    if walk and not (
            cfg.get("fmn_toys") and env.get("precision_walk") and cfg.get("replay") == "packed"
            and cfg.get("toy_objective") == ("omni_footprint_v7" if v7 else "omni_footprint_v4" if v4 else
                    "omni_footprint_v3" if v3 else
                    "omni_footprint_v2" if env.get("walk_reward_v2") else "omni_footprint_v1")
            and env.get("adaptive_speed")
            and cfg.get("critic_memory_tag") == "true_step" and not env.get("toy_corridor")):
        raise ValueError(f"Expected omni precision walk in {out}")
    if task == "toys-fmn" and not (
            cfg.get("fmn_toys") and cfg.get("critic_memory_tag") == "true_step"
            and cfg.get("toy_objective") == "footprint_v3" and cfg.get("replay") == "packed"
            and env.get("toy_corridor") and env.get("adaptive_speed")
            and env.get("waypoint_forward_cap") == 1.):
        raise ValueError(f"Expected FMN V3 five-dimensional waypoints in {out}")
    tof = cfg["tof_sampling"]
    if tof["raw_shape"] != [190, 288] or tof["policy_shape"] != [42, 72]:
        raise ValueError(f"Unexpected ToF dimensions in {out}")
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    checkpoint = out / "latest.pt"
    if len(rows) != 2 or not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError(f"Incomplete two-update smoke run in {out}")
    for i, row in enumerate(rows, 1):
        if v8:
            if row.get("risk_alpha") != 0. or row.get("risk_memory_known", 0) != 0:
                raise ValueError(f"Expected risk warmup without risk readback at update {i} in {out}")
            bins = [row.get(f"first200_bin{k}_n", -1) for k in range(4)]
            if (row.get("first200_invalid") != 0 or min(bins) < 0 or sum(bins) != row.get("first200_candidates")
                    or not 0 < sum(bins) <= row["camera_frames"]
                    or not 0. <= row.get("first200_brier", -1.) <= 1.
                    or not 0. <= row.get("first200_loss", -1.) < math.inf):
                raise ValueError(f"Expected factual first-hit predictions at update {i} in {out}")
        if v7:
            required = ("return_steps", "return_dirty_arrivals", "return_timeouts", "return_falls",
                        "return_outside", "wheel_sweep_loss")
            if (not all(0 <= row.get(k, -1) < math.inf for k in required)
                    or not 0 <= row.get("wheel_sweep_brier", -1.) <= 1.
                    or not 0 < row.get("wheel_sweep_queries", 0) < math.inf):
                raise ValueError(f"Failed {task} wheel risk or reverse metrics at update {i} in {out}")
        if walk and cfg.get("cuda_budget_gib"):
            effective = row.get("effective_budget_mib", 0.)
            if not (0 < row.get("device_sample_max_mib", 0.) <= row.get("device_peak_estimate_mib", 0.)
                    <= effective <= cfg["cuda_budget_gib"] * 1024):
                raise ValueError(f"Missing or over-budget precision walk memory readings at update {i} in {out}")
        if (row["iteration"] != i or row["total_samples"] != i * cfg["num_envs"] * cfg["steps"]
                or not math.isfinite(row["loss"]) or row["numeric_reset"] != 0
                or row["ppo_steps"] <= 0 or row["camera_frames"] <= 0
                or (mode == "waypoint" and "waypoint_hits" not in row)
                or (walk and (not math.isfinite(row.get("clearance_loss", math.inf))
                    or "segments" not in row or "goal_outside_fov_rate" not in row))
                or (v6 and (not 0. <= row.get("collision_brier", -1.) <= 1.
                            or not 0. <= row.get("margin_brier", -1.) <= 1.
                            or row.get("collision_candidates") != 196*row["camera_frames"]
                            or row.get("collision_invalid") != 0
                            or not 0. <= row.get("contact200_brier", -1.) <= 1.
                            or not 0 < row.get("contact200_candidates", 0) <= 4*row["camera_frames"]
                            or row["contact200_candidates"] % 4 or row.get("contact200_invalid") != 0
                            or not math.isfinite(row.get("contact200_loss", math.inf))))
                or (v5 and not 0. <= row.get("foothold_known_rate", -1.) <= 1.)
                or (v4 and (not math.isclose(row.get("aux_head_lr", 0.), cfg["aux_head_lr"], rel_tol=1.e-5)
                            or not 0. <= row.get("tof_relief_active_rate", -1.) <= 1.
                            or not all(math.isfinite(row.get(key, math.inf)) for key in
                                       ("toy_adjustment", "toy_rush_cost", "toy_shuffle_cost",
                                        "practice_segments", "return_segments"))))
                or (v3 and (not 0 < row.get("uwb_age_ms", 0) <= 181
                    or not all(math.isfinite(row.get(key, math.inf)) for key in
                               ("uwb_error_mm", "toy_clean_progress", "toy_occ_contrast"))))
                or ((walk or task == "toys-fmn") and (row.get("toy_count") != (2 if v3 else 16)
                    or row.get("ppo_steps") != row.get("ppo_planned_steps")
                    or not math.isfinite(row.get("first_minibatch_kl", math.inf))))
                or (terrain == "toys" and "toy_events" not in row)):
            raise ValueError(f"Failed {task} smoke metrics at update {i} in {out}")
    label = task if (walk or task == "toys-fmn") else terrain
    print(f"PASS T1 Lab | {label} | {mode} | 2 updates | {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="inspect host driver without creating a CUDA context")
    installer = commands.add_parser("install", help="create or update the isolated Lab environment")
    installer.add_argument("--experimental-580", action="store_true",
                           help="allow testing drivers 580.65.06 through versions below 595.58.03")
    commands.add_parser("probe", help="execute Torch and Warp on one selected GPU")
    check = commands.add_parser("check-smoke", help="validate an isolated T1 smoke run")
    check.add_argument("task", choices=("bridge", "toys", "toys-fmn", "precision-walk", "precision-walk-v2",
                                        "precision-walk-v3", "precision-walk-v4", "precision-walk-v5",
                                        "precision-walk-v6", "precision-walk-v7", "precision-walk-v8",
                                        "stairs-velocity", "toys-velocity"))
    check.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "check-smoke":
        check_smoke(args.task, args.out)
        return
    mode = inspect_host()
    if args.command == "install":
        if os.environ.get("T1_LAB31_VENV"):
            raise ValueError("T1_LAB31_VENV is for runtime reuse. Unset it to install in this checkout")
        install(mode, args.experimental_580)
    elif args.command == "probe":
        probe(mode)
    else:
        print(f"uv: {shutil.which('uv') or 'missing'} | Python: {runtime_venv() / 'bin/python'}")


if __name__ == "__main__":
    if sys.argv[1:] == ["_gpu"]:
        gpu_probe()
    else:
        try:
            main()
        except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
            sys.exit(f"T1 Lab 3.1: {exc}")
