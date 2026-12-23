"""Evaluate T1 round trips from fixed layout seeds, without sampling actions.

    python -m forget_me_not.t1.evaluate --reference --terrain flat --episodes 1
    python -m forget_me_not.t1.evaluate --checkpoint runs/latest.pt --terrain stones --output eval.json
    python -m forget_me_not.t1.evaluate --checkpoint runs/latest.pt --terrain stairs --difficulty .5
    python -m forget_me_not.t1.evaluate --checkpoint runs/t1_bridge_velocity_1024/latest.pt --speed .20
    python -m forget_me_not.t1.evaluate --checkpoint runs/latest.pt --terrain toys --occlude-return
    python -m forget_me_not.t1.evaluate --reference --command-mode waypoint --terrain toys --viewer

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

from . import challenges, depth, domain, stair_speed, vision_dr
from .env import T1Env
from .gait import DT


_COMMAND = ("mean_abs_cmd_vx", "mean_abs_cmd_vy", "mean_abs_cmd_wz")


def _waypoint_markers(scene, env):
    """Decorate only viewer.user_scn. Neither contacts nor ToF can see these markers."""
    import mujoco

    if scene.maxgeom < len(env.path):
        raise ValueError("Not enough viewer space for waypoint markers")
    heights = np.maximum(0., env.height_at(env.path))  # Stay visible over gaps between stones.
    for i, ((x, y), z) in enumerate(zip(env.path, heights)):
        active = i == env.wp_index
        radius = .075 if active else .042
        color = (1., .64, .04) if active else ((.15, .88, .4) if i == 0 else (.15, .78, 1.))
        geom = scene.geoms[i]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                            np.array([x, y, z + .09]), np.eye(3).ravel(), np.array([*color, .95], np.float32))
        geom.label = "Home" if i == 0 else str(i)
    scene.ngeom = len(env.path)


def _viewer(env):
    import mujoco.viewer

    viewer = mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.cam.distance = 2.2
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -22
        if env.command_mode == "waypoint":
            # Keep all five targets and the home position in the initial view.
            viewer.cam.lookat[:2] = (env.path.min(axis=0) + env.path.max(axis=0)) / 2
            viewer.cam.lookat[2] = .2
            viewer.cam.distance = max(3., 1.3 * (np.ptp(env.path[:, 0]) + .8))
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -48
            _waypoint_markers(viewer.user_scn, env)
    return viewer


def _clear_long_term(actor, state):
    """Once at reversal remove only the old entries. Keep GRU, clock, FIFO and held readout."""
    cache, flags, _, _ = actor._unpack(state[None])
    _, _, timestamps, scores = actor._split_selection(state)
    width = actor.long_term_length
    removed = int((flags[:, :width] > .5).sum())
    cache[:, :, :width].zero_()
    flags[:, :width].zero_()
    timestamps[:, :width].zero_()
    scores[:, :width].zero_()
    actor._split_pose(state)[:, :, :width].zero_()
    return removed


@torch.inference_mode()
def episode(env, model, *, blind_return=False, clear_return=False, clear_long_return=False,
            occlude_return=False, viewer=False):
    obs = env.reset()
    state = model.initial(1) if model is not None else None
    first_reverse = None
    removed = 0
    waypoint = getattr(env, "command_mode", "velocity") == "waypoint"
    direct = getattr(env, "stair_velocity", False)
    if direct:
        abs_commands, abs_errors = np.zeros(3), np.zeros(3)
    events = []
    peak_x = float(obs["pose"][0])
    start_z = peak_z = float(obs["pose"][2])
    toy_events = toy_back_events = 0
    toy_peak_n = 0.
    tops = env.boxes[:, 4]
    gait_match = error = 0.0
    action = np.zeros(12, dtype=np.float32)
    with _viewer(env) if viewer else nullcontext() as window:
        start = time.monotonic()
        for step in range(env.max_steps):
            if window is not None and not window.is_running():
                raise SystemExit("Viewer closed before evaluation finished")
            command = obs["command"]
            if direct:
                abs_commands += np.abs(command)
            # During dwell the far waypoint can be behind the robot. Only the
            # actual stage transition starts a return ablation.
            if waypoint:
                stage, target = env.stage, int(env.wp_index)
                reversing = stage == "back"
                velocity_command = (env.vx, 0.)
            else:
                reversing = command[0] < 0
                velocity_command = command[:2]
            if first_reverse is None and reversing:
                first_reverse = step
                if clear_return:
                    state = model.initial(1)
                elif clear_long_return:
                    removed = _clear_long_term(model.actor, state)
            if model is not None:
                # Stable route feedback uses pose to generate the command only.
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
            if waypoint and (info["waypoint_hit"] or info["waypoint_switch"]):
                events.append(dict(step=step, stage=stage, target_index=target,
                                   hit=bool(info["waypoint_hit"]), switch=bool(info["waypoint_switch"]),
                                   error_m=float(info["waypoint_error_m"])))
            peak_x = max(peak_x, float(obs["pose"][0]))
            peak_z = max(peak_z, float(obs["pose"][2]))
            toy_events += int(info["toy_events"])
            toy_back_events += int(info["toy_back_events"])
            toy_peak_n = max(toy_peak_n, float(info["toy_peak_n"]))
            gait_match += info["gait_match"]
            if direct:
                # The environment compares the pre-action command with the
                # post-action velocity in the horizontal heading frame. The
                # body velocity in obs would include roll and pitch on stairs.
                abs_errors += [info[key] for key in stair_speed.KEYS]
                error += float(np.hypot(info["vx_mae"], info["vy_mae"]))
            else:
                # For waypoints this measures gait speed tracking, not distance to the goal.
                error += float(np.linalg.norm(obs["velocity"][:2] - velocity_command))
            if window is not None:
                with window.lock():
                    if waypoint:
                        if target != env.wp_index:
                            _waypoint_markers(window.user_scn, env)
                    else:
                        window.cam.lookat[:] = obs["pose"][:3]
                window.sync()
                time.sleep(max(0.0, start + (step + 1) * DT - time.monotonic()))
            if terminated or truncated:
                break
        else:
            raise RuntimeError("Environment did not terminate or truncate at its time limit")

    steps = step + 1
    arrived = bool(terminated and not truncated and info["arrived"])
    result = {
        "success": bool(terminated and not truncated and info["success"]),
        "arrived": arrived,
        "clean": arrived and toy_events == 0,
        "gentle": bool(terminated and not truncated and info["gentle"]),
        "toy_events": toy_events,
        "toy_out_wait_events": toy_events - toy_back_events,
        "toy_back_events": toy_back_events,
        "toy_peak_n": toy_peak_n,
        "obstacle_count": int(np.count_nonzero(tops > 0)),
        "max_top_m": float(np.max(tops, initial=0.)),
        "max_base_height_gain_m": peak_z - start_z,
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
    if clear_long_return:
        result["long_entries_removed"] = removed
    if waypoint:
        result.update(waypoint_path_xy_m=env.path.tolist(), waypoint_events=events, **_waypoint_metrics(events))
    if direct:
        result.update(zip(stair_speed.KEYS, (abs_errors / steps).tolist()))
        result.update(zip(_COMMAND, (abs_commands / steps).tolist()))
    return result


def _waypoint_metrics(events):
    errors = [event["error_m"] for event in events if event["hit"]]
    return dict(waypoint_hits=len(errors), waypoint_switches=sum(event["switch"] for event in events),
                mean_waypoint_hit_error_m=float(np.mean(errors)) if errors else None)


def summarize(rows):
    counts = {k: sum(row[k] for row in rows) for k in
              ("success", "arrived", "clean", "gentle", "fall", "outside", "timeout",
               "toy_events", "toy_out_wait_events", "toy_back_events")}
    reversed_count = sum(row["first_reverse_step"] is not None for row in rows)
    means = {key: float(np.mean([row[key] for row in rows]))
             for key in ("mean_gait_match", "mean_xy_velocity_error_m_s")}
    if "waypoint_events" in rows[0]:
        means.update(_waypoint_metrics([event for row in rows for event in row["waypoint_events"]]))
    if "vx_mae" in rows[0]:
        # A short fall and a complete crossing contribute their actual tick counts.
        steps = sum(row["steps"] for row in rows)
        for key in (*stair_speed.KEYS, *_COMMAND, "mean_xy_velocity_error_m_s"):
            means[key] = sum(row[key] * row["steps"] for row in rows) / steps
    return {
        "episodes": len(rows), **counts, "started_return": reversed_count,
        "success_rate": counts["success"] / len(rows),
        "arrival_rate": counts["arrived"] / len(rows),
        "clean_rate": counts["clean"] / len(rows),
        "gentle_rate": counts["gentle"] / len(rows),
        "mean_toy_events": counts["toy_events"] / len(rows),
        "toy_back_events_per_return": counts["toy_back_events"] / reversed_count if reversed_count else None,
        "toy_peak_n": max(row["toy_peak_n"] for row in rows),
        "mean_max_base_height_gain_m": float(np.mean([row["max_base_height_gain_m"] for row in rows])),
        "fall_rate": counts["fall"] / len(rows),
        "mean_max_x_m": float(np.mean([row["max_x_m"] for row in rows])),
        "mean_final_xyz_m": np.mean([row["final_xyz_m"] for row in rows], axis=0).tolist(),
        **means,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--reference", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--command-mode", choices=("velocity", "waypoint"),
                      help="Reference goal format. Checkpoints keep the command format used in training.")
    mode.add_argument("--waypoint", dest="command_mode", action="store_const", const="waypoint",
                      help="Shorthand for --command-mode waypoint")
    parser.add_argument("--terrain", choices=("flat", "stones", *challenges.TASKS),
                        help="stairs climbs and reverses down, bridge traverses both flights in each direction")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--approach-m", type=float, help="Extra runway before the course in metres")
    parser.add_argument("--difficulty", type=float,
                        help="Override difficulty, stairs/bridge 0..1.8 (2..20 cm), stones/toys 0..1, toy prep -0.3, -0.2, -0.1")
    parser.add_argument("--speed", type=float,
                        help="Direct velocity checkpoints only. Test straight +V/0/-V at 0.10..0.50 m/s")
    parser.add_argument("--wait-s", type=float, help="default: checkpoint setting or 1 s")
    parser.add_argument("--dr-preset", choices=domain.PRESETS,
                        help="Override checkpoint physics and feedback randomization (default off for reference)")
    parser.add_argument("--vision-dr", choices=vision_dr.PRESETS,
                        help="Override checkpoint depth randomization independently of --dr-preset")
    parser.add_argument("--vision-steps", type=int, help="V25 curriculum tick (default checkpoint or full ramp)")
    depth.add_camera_args(parser)
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--occlude-return", action="store_true", help="10 Hz constant far depth on return")
    camera.add_argument("--blind-return", action="store_true", help="stop receiving new camera frames at reversal")
    reset = parser.add_mutually_exclusive_group()
    reset.add_argument("--clear-return", action="store_true", help="reset all actor state once at reversal")
    reset.add_argument("--clear-long-return", action="store_true",
                       help="remove only the long-term slots once at reversal, keeping recent history")
    parser.add_argument("--viewer", action="store_true", help="open the local MuJoCo viewer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.seed < 0:
        parser.error("Use a positive episode count and nonnegative seed")
    if args.blind_return and args.clear_long_return:
        parser.error("Keep the 10 Hz queries for --clear-long-return. Use --occlude-return for constant depth")
    if args.reference and (args.blind_return or args.clear_return or args.occlude_return or args.clear_long_return):
        parser.error("Ablations require a checkpoint. The reference uses neither memory nor vision.")
    if args.output and args.checkpoint and args.output.resolve() == args.checkpoint.resolve():
        parser.error("Choose an output path different from the checkpoint")

    model = None
    enhanced_tof = False
    config = dict(terrain="flat", wait_s=1.0, frequency=1.65, duty=0.60, speed=0.2, difficulty=1.0, approach_m=.30)
    config["command_mode"] = args.command_mode or "velocity"
    if args.checkpoint:
        from .policy import T1Policy

        torch.set_num_threads(1)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if ckpt.get("env", {}).get("precision_walk"):
            raise ValueError("Use ./t1.sh lab eval-precision CHECKPOINT for omnidirectional toy fields")
        enhanced_tof = ckpt.get("training", {}).get("lab_tof") == "enhanced"
        config.update(ckpt["env"])
        saved_mode = ckpt["env"].get("command_mode", "velocity")
        if args.command_mode and args.command_mode != saved_mode:
            parser.error(f"--command-mode differs from checkpoint ({saved_mode})")
        model = T1Policy(profile=ckpt["profile"], command_mode=saved_mode,
                         camera=config.get("camera", "legacy")).eval()
        model.load_deployment(ckpt)
    elif args.command_mode == "waypoint":
        config["stable"] = True
    for key in ("dr_preset", "vision_dr"):
        config[key] = getattr(args, key) or config.get(key, "off")
    if config["vision_dr"] == "v25":
        if args.vision_steps is not None:
            config["vision_steps"] = args.vision_steps
        config.setdefault("vision_steps", vision_dr.V25_RAMP_STEPS)
    elif args.vision_steps is not None:
        parser.error("--vision-steps requires V25 vision randomization")
    else:
        config.pop("vision_steps", None)
    if args.terrain is not None:
        config["terrain"] = args.terrain
        if args.terrain != "toys" and config["difficulty"] < 0:
            config["difficulty"] = 0.
    if config.get("stair_velocity"):
        if config["terrain"] not in challenges.TASKS:
            parser.error("Direct velocity policies require bridge, toys or legacy stairs")
        if args.speed is not None:
            config.update(speed=args.speed, fixed_speed=True, adaptive_speed=False)
    elif args.speed is not None:
        parser.error("--speed requires a direct velocity checkpoint")
    if args.difficulty is not None:
        if args.terrain == "flat":
            parser.error("Use --difficulty with non-flat terrain")
        if config["terrain"] == "flat":
            config["terrain"] = "stones"
        config["difficulty"] = args.difficulty
    if args.wait_s is not None:
        config["wait_s"] = args.wait_s

    def make_env(seed):
        env = T1Env(seed=seed, **config)
        if enhanced_tof:
            env.use_enhanced_tof()
        return env

    try:
        previous = config.get("camera", "legacy")
        depth.apply_camera_args(config, args)
        if config["camera"] != previous:
            config["approach_m"] = .50 if config["camera"] in ("tof_main", "tof_v25") else .30
        if args.approach_m is not None:
            config["approach_m"] = args.approach_m
        make_env(args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    options = dict(blind_return=args.blind_return, clear_return=args.clear_return, clear_long_return=args.clear_long_return,
                   occlude_return=args.occlude_return, viewer=args.viewer)
    rows = []
    for seed in range(args.seed, args.seed + args.episodes):
        env = make_env(seed)
        result = episode(env, model, **options)
        # Keep the actual draws with each outcome for paired replay and diagnosis.
        if env.dr is not None:
            result["dr_sample"] = {k: v[0].tolist() for k, v in env.dr_state.items()}
        if env.visual is not None:
            result["vision_sample"] = {k: v[0].tolist() for k, v in env.visual_state.items()}
        rows.append({"seed": seed, **result})
    report = {
        "controller": str(args.checkpoint) if args.checkpoint else "reference",
        "tof_sampling": depth.sampling_info(config["camera"]),
        "env": config, "domain_randomization": domain.describe(config["dr_preset"]),
        "vision_randomization": vision_dr.describe(config["vision_dr"]),
        **options, "summary": summarize(rows), "episodes": rows,
    }
    if enhanced_tof:
        from .lab_tof import describe
        report["vision_randomization"] = describe(config["vision_dr"], "mujoco_terrain")
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
