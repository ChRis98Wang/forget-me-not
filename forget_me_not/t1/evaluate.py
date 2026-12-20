"""Evaluate T1 round trips from fixed layout seeds, without sampling actions.

    python -m forget_me_not.t1.evaluate --reference --terrain flat --episodes 1
    python -m forget_me_not.t1.evaluate --checkpoint runs/latest.pt --terrain stones --output eval.json
    python -m forget_me_not.t1.evaluate --checkpoint runs/latest.pt --precision-level 20 --episodes 32

Re-use the same seeds to compare a policy with and without return ablations.
The reference controller is the gait clock plus IK with zero residuals.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import depth, precision
from .env import T1Env
from .gait import DT


def _viewer(env):
    import mujoco.viewer

    viewer = mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.cam.distance = 2.2
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -22
    return viewer


def _landing_metrics(totals):
    """Keep missing landings distinct from landings that all missed."""
    result = {}
    for leg in ("front", "rear"):
        count = int(totals[f"{leg}_landings"])
        fits = int(totals[f"{leg}_fits"])
        result[f"{leg}_landings"] = count
        result[f"{leg}_fits"] = fits
        result[f"{leg}_fit_rate"] = fits / count if count else None
    return result


@torch.inference_mode()
def episode(env, model, *, blind_return=False, clear_return=False, occlude_return=False, viewer=False):
    obs = env.reset()
    state = model.initial(1) if model is not None else None
    first_reverse = None
    peak_x = float(obs["pose"][0])
    gait_match = error = 0.0
    totals = dict.fromkeys(precision.KEYS, 0.) if getattr(env, "precision_level", None) is not None else {}
    action = np.zeros(12, dtype=np.float32)
    with _viewer(env) if viewer else nullcontext() as window:
        start = time.monotonic()
        for step in range(env.max_steps):
            if window is not None and not window.is_running():
                raise SystemExit("Viewer closed before evaluation finished")
            command = obs["command"]
            if first_reverse is None and command[0] < 0:
                first_reverse = step
                if clear_return:
                    state = model.initial(1)
            if model is not None:
                # The actor gets no ground-truth velocity, pose, contacts or terrain heights.
                blind = blind_return and first_reverse is not None
                depth = np.zeros_like(obs["depth"]) if blind else obs["depth"]
                if occlude_return and first_reverse is not None:
                    # Keep the 10 Hz queries, but remove all new terrain evidence.
                    depth = np.full_like(obs["depth"], 6.)
                mean, state, _ = model.act(
                    torch.from_numpy(obs["proprio"])[None], torch.from_numpy(command)[None],
                    torch.from_numpy(depth)[None], torch.tensor([obs["fresh"] and not blind]), state,
                )
                action = mean[0].clamp(-1, 1).numpy()
            obs, _, terminated, truncated, info = env.step(action)
            for key in totals:
                totals[key] += float(info[key])
            peak_x = max(peak_x, float(obs["pose"][0]))
            gait_match += info["gait_match"]
            # Compare the measured post-action velocity to the command that drove this step.
            error += float(np.linalg.norm(obs["velocity"][:2] - command[:2]))
            if window is not None:
                with window.lock():
                    window.cam.lookat[:] = obs["pose"][:3]
                window.sync()
                time.sleep(max(0.0, start + (step + 1) * DT - time.monotonic()))
            if terminated or truncated:
                break
        else:
            raise RuntimeError("Environment did not terminate or truncate at its time limit")

    steps = step + 1
    result = {
        "success": bool(terminated and not truncated and info["success"]),
        "fall": bool(info["fall"]),
        "outside": bool(info["outside"]),
        "timeout": bool(truncated),
        "steps": steps,
        "first_reverse_step": first_reverse,
        "max_x_m": peak_x,
        "final_xyz_m": obs["pose"][:3].tolist(),
        "final_yaw_rad": float(obs["pose"][3]),
        "mean_gait_match": gait_match / steps,
        "mean_xy_velocity_error_m_s": error / steps,
    }
    if totals:
        result.update(_landing_metrics(totals), support_cost=totals["support_cost"])
    return result


def summarize(rows):
    counts = {k: sum(row[k] for row in rows) for k in ("success", "fall", "outside", "timeout")}
    reversed_count = sum(row["first_reverse_step"] is not None for row in rows)
    means = {key: float(np.mean([row[key] for row in rows]))
             for key in ("mean_gait_match", "mean_xy_velocity_error_m_s")}
    result = {
        "episodes": len(rows), **counts, "started_return": reversed_count,
        "success_rate": counts["success"] / len(rows),
        "fall_rate": counts["fall"] / len(rows),
        "mean_max_x_m": float(np.mean([row["max_x_m"] for row in rows])),
        "mean_final_xyz_m": np.mean([row["final_xyz_m"] for row in rows], axis=0).tolist(),
        **means,
    }
    if "front_landings" in rows[0]:
        # Episodes can end before the first stone. Pool events, not episode rates.
        totals = {key: sum(row[key] for row in rows) for key in precision.KEYS}
        result.update(_landing_metrics(totals))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--reference", action="store_true")
    parser.add_argument("--terrain", choices=("flat", "stones"), help="default: checkpoint setting or flat")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--approach-m", type=float, help="Extra runway before stones in metres")
    level = parser.add_mutually_exclusive_group()
    level.add_argument("--difficulty", type=float, help="Override original stone difficulty 0..1")
    level.add_argument("--precision-level", type=int, choices=range(10, precision.MAX_LEVEL + 1),
                       help="Evaluate a fixed precision stone level (10 = original full course)")
    parser.add_argument("--wait-s", type=float, help="default: checkpoint setting or 1 s")
    depth.add_camera_args(parser)
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--occlude-return", action="store_true", help="10 Hz constant far depth on return")
    camera.add_argument("--blind-return", action="store_true", help="stop receiving new camera frames at reversal")
    parser.add_argument("--clear-return", action="store_true", help="reset all actor state once at reversal")
    parser.add_argument("--viewer", action="store_true", help="open the local MuJoCo viewer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.seed < 0:
        parser.error("Use a positive episode count and nonnegative seed")
    if args.reference and (args.blind_return or args.clear_return or args.occlude_return):
        parser.error("Ablations require a checkpoint. The reference uses neither memory nor vision.")
    if args.output and args.checkpoint and args.output.resolve() == args.checkpoint.resolve():
        parser.error("Choose an output path different from the checkpoint")
    if args.terrain == "flat" and (args.precision_level is not None or args.difficulty is not None):
        parser.error("Use --precision-level or --difficulty with stones")

    model = None
    config = dict(terrain="flat", wait_s=1.0, frequency=1.65, duty=0.60, speed=0.2, difficulty=1.0, approach_m=.30)
    if args.checkpoint:
        from .policy import T1Policy

        torch.set_num_threads(1)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config.update(ckpt["env"])
        model = T1Policy(profile=ckpt["profile"], camera=config.get("camera", "legacy")).eval()
        model.load_state_dict(ckpt["model"])
    if args.terrain is not None:
        config["terrain"] = args.terrain
    if args.terrain == "flat" or args.difficulty is not None:
        config.pop("precision_level", None)
    if args.precision_level is not None:
        config.update(terrain="stones", difficulty=1., precision_level=args.precision_level)
    if args.difficulty is not None:
        config.update(terrain="stones", difficulty=args.difficulty)
    if args.wait_s is not None:
        config["wait_s"] = args.wait_s
    try:
        previous = config.get("camera", "legacy")
        depth.apply_camera_args(config, args)
        if config["camera"] != previous:
            config["approach_m"] = .50 if config["camera"] in ("tof_main", "tof_v25") else .30
        if args.approach_m is not None:
            config["approach_m"] = args.approach_m
        T1Env(**config)
    except ValueError as exc:
        parser.error(str(exc))

    options = dict(blind_return=args.blind_return, clear_return=args.clear_return,
                   occlude_return=args.occlude_return, viewer=args.viewer)
    rows = []
    for seed in range(args.seed, args.seed + args.episodes):
        result = episode(T1Env(seed=seed, **config), model, **options)
        rows.append({"seed": seed, **result})
    report = {
        "controller": str(args.checkpoint) if args.checkpoint else "reference",
        "tof_sampling": depth.sampling_info(config["camera"]),
        "env": config, **options, "summary": summarize(rows), "episodes": rows,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
