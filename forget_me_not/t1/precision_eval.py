"""Offline paired-sector test for a precision-walk checkpoint, optionally out and back per reset.

Native MuJoCo CPU dynamics, Warp CPU periodic terrain rays, full-ramp V25.
The local command generator simulates external localization with training-style
bias and delay. No prior survey, warm memory, privileged actor inputs or robot I/O.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from . import challenges, depth, domain, gait, lab_tof, route, uwb, vision_dr, waypoint
from .env import T1Env, _CAMERA_STEPS, _scene
from .inference import T1Controller
from .precision_terrain import LEVELS, V3_LEVELS, PERIOD, sample_scene
from .precision_walk import RADIUS


def localization_mode(mode, config, preset):
    """Allow matched trials varying only localization, independent of physics."""
    if mode != "auto":
        return mode
    if preset == "off":
        return "ideal"
    return "uwb" if config.get("walk_reward_v3") else "legacy"


def _world(seed, level, preset):
    """One physical period centered at zero. Pieces of a toy share a cooldown."""
    grid, owner = sample_scene(np.random.default_rng([seed, 0xF00D]), level)
    live = grid[..., 4] > 0
    boxes = grid[live]
    boxes[:, :2] -= (boxes[:, :2] >= PERIOD/2) * PERIOD
    keys = owner + np.arange(len(grid))[:, None] * grid.shape[1]
    _, ids = np.unique(keys[live], return_inverse=True)
    env = T1Env(terrain="toys", seed=seed, dr_preset=preset)
    env.model = m = _scene(boxes, "toys", rolling=env.dr is not None)
    env.data = d = mujoco.MjData(m)
    env.substeps = round(gait.DT / m.opt.timestep)
    env._base = m.body("BASELINK").id
    env._foot = {m.geom(f"foot_{name}").id: i for i, name in enumerate(gait.LEGS)}
    env._toys = {m.geom(f"tile_{i}").id: int(k) for i, k in enumerate(ids)}
    # _physics sizes its force accumulator by geometry count. Unused trailing
    # slots stay at zero when several shapes map to the same compact owner.
    env.toy_cooldown = np.zeros(len(ids), np.int32)
    env.toy_count = env.steps = 0
    env.toy_peak = 0.
    if env.dr is None:
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    else:
        env.dr_state = env.dr.reset([True])
        domain.apply_native(m, d, env.dr_state)
        env._last_ctrl = gait.HOME.copy()
    d.qpos[1], yaw = route.spawn(np.random.default_rng(seed))
    d.qpos[3:7] = (math.cos(yaw/2), 0., 0., math.sin(yaw/2))
    mujoco.mj_forward(m, d)
    return env, torch.from_numpy(grid.reshape(1, -1, 5))


def _camera(seed, enhanced, layout, mount, pitch, observe=None):
    from . import lab_rays
    tof = lab_tof.ActiveToF(1, seed, "cpu", enhanced)
    p = tof.reset([True], vision_dr.V25_RAMP_STEPS)
    mount = np.asarray(mount) + p["mount"][0]
    optical = depth.rotation(np, p["roll"][0], pitch+p["pitch"][0], p["yaw"][0])
    poses = deque(maxlen=vision_dr.max_latency("v25")+1)

    def read(env, rotation):
        poses.appendleft((env.data.qpos[:3].copy(), rotation.copy()))
        if env.steps % _CAMERA_STEPS:
            return {}
        lag = int(tof.latency()[0])
        pos, r = poses[min(lag, len(poses)-1)]  # replicate reset pose for prehistory
        origin, cam = (torch.as_tensor(x[None], dtype=torch.float32)
                       for x in (pos+r@mount, r@optical))
        z, normal, rho = lab_rays.render(origin, cam, layout, torch.tensor([False]), tof.ids,
                                         "toys", depth_only=not enhanced, precision_walk=True)
        if not torch.isfinite(z).all():
            raise FloatingPointError("Invalid periodic terrain render")
        image = tof.capture(z, normals=normal, reflectance=rho, observe=observe,
                            speed=torch.tensor([math.hypot(*env.data.qvel[:2])]))
        return dict(depth_m=image[0].numpy(), depth_time_s=(env.steps-lag)*gait.DT)
    return read


def _contact_summary(forecasts, touches):
    """Score native substep events after a trial. Only complete windows count."""
    from .collision_risk import COLLISION_METADATA
    horizon = COLLISION_METADATA["contact_horizon_ticks"]
    active = [(i, prob) for i, prob in forecasts if i+horizon <= len(touches)]
    if not active:
        return dict(contact200_candidates=0, contact200_positives=0)
    truth = np.stack([np.any(touches[i:i+horizon], axis=0) for i, _ in active])
    prob = np.stack([p for _, p in active]).astype(np.float64)
    return dict(contact200_candidates=truth.size, contact200_positives=int(truth.sum()),
                contact200_mean_prob=float(prob.mean()), contact200_prevalence=float(truth.mean()),
                contact200_brier=float(np.square(prob-truth).mean()))


@torch.no_grad()
def trial(controller, seed, level, preset, direction, distance, mount=None, pitch=None, *,
          observer=None, localization="legacy", depth_mode="normal", round_trip=False, audit_footholds=False):
    minimum = .5 if round_trip else .2
    if not minimum <= distance <= 2.6 or not math.isfinite(direction):
        raise ValueError(f"Expected distance in [{minimum}, 2.6] m and finite azimuth degrees")
    env, layout = _world(seed, level, preset)
    d = env.data
    camera = _camera(seed, controller.enhanced_tof, layout, *depth.camera_pose("tof_v25", mount, pitch),
                     observe=observer.exposure if observer is not None else None)
    controller.reset()
    policy = getattr(controller, "policy", None)
    risk = getattr(policy, "collision_probability", False)
    audit = None
    if audit_footholds:
        from .foothold_probe_v7 import PolicyAudit
        audit = PolicyAudit(env, risk)
    if risk:
        env.limb_toy_touch = np.zeros(4, dtype=bool)
        forecasts, touches = [], []
        last_stamp = None
    rng = np.random.default_rng([seed, 0x5701])
    legacy = localization == "legacy" and env.dr is not None
    delay = int(rng.integers(3)) if legacy else 0
    bias = rng.uniform(-.015, .015, 3) if legacy else np.zeros(3)
    history = deque(maxlen=delay+1)
    previous = None
    start = d.qpos[:2].copy()
    locator = None
    if localization == "uwb":
        locator = uwb.SimUWB(1, "cpu", seed)
        locator.reset(torch.tensor([0]), torch.tensor(start[None], dtype=torch.float32))
    elif localization not in ("legacy", "ideal"):
        raise ValueError("Unknown localization mode")
    if depth_mode not in ("normal", "far") or (observer is not None and depth_mode != "normal"):
        raise ValueError("Depth ablations are only available in evaluation")
    ages, errors = [], []
    mat = d.xmat[env._base].reshape(3, 3)
    heading = math.atan2(mat[1, 0], mat[0, 0])
    bearing = heading + math.radians(direction)
    goal = start + distance*np.array([math.cos(bearing), math.sin(bearing)])
    deadline = 2. + distance/.20
    leg_ticks = math.ceil(deadline/gait.DT)
    returning, outbound_clean, first_collision = False, False, None
    turn_step = 0
    leg_length = best = distance
    progress = path = 0.
    result = "timeout"
    while env.steps - turn_step < leg_ticks:
        i = env.steps
        r = d.xmat[env._base].reshape(3, 3)
        xy = d.qpos[:2].copy()
        yaw = math.atan2(r[1, 0], r[0, 0])
        if locator is not None:
            fix, head = locator.observe(torch.as_tensor(xy[None], dtype=torch.float32),
                                        torch.tensor([yaw]), reset=(i == 0))
            pose = np.array([*fix[0].numpy(), head.item()])
            ages.append(locator.age_s.item())
            errors.append(float(np.linalg.norm(pose[:2] - xy)))
        else:
            history.append(np.array([*xy, yaw]))
            pose = history[0] + bias
        if round_trip and i == 0:
            # The return target comes from the first delivered fix. Scoring
            # always uses the true start, independent of localization drift.
            home = pose[:2].copy()
        cmd = waypoint.encode(np, pose[:2], pose[2], goal, heading, deadline-(i-turn_step)*gait.DT)
        sensor = gait.proprio(d.qvel[3:6], -r[2], d.qpos[domain.DOF+1], d.qvel[domain.DOF],
                              controller.prev, controller.state)
        if env.dr:
            noisy, previous = domain.feedback(np, env.dr_state, np.array([i]), sensor[None], previous)
            sensor = noisy[0]
        frame = camera(env, r)
        if frame and depth_mode == "far":
            # Preserve 10 Hz timestamps and policy updates, erase only the geometry.
            frame["depth_m"] = np.full_like(frame["depth_m"], depth.FAR)
        issued = controller.step(time_s=i*gait.DT, command=cmd, omega=sensor[:3], gravity=sensor[3:6],
                                 q=sensor[6:18]+gait.HOME, qd=sensor[18:30], **frame)
        if risk and controller.depth_time_s != last_stamp:
            last_stamp = controller.depth_time_s
            p = policy.held_contact_risk(controller.memory)[0].detach().cpu().numpy().copy()
            forecasts.append((i, p))
        if observer is not None:
            # All overlays and logs describe the state that produced this action.
            extra = {"uwb_fix": (pose, ages[-1], errors[-1])} if locator is not None else {}
            if round_trip:
                extra["returning"] = returning
            observer.tick(env, goal, heading, cmd, issued, controller.depth_time_s, **extra)
        if audit is not None:
            audit.issue(env, controller, yaw, sensor, returning)
        support = env._physics(issued)
        if risk:
            touches.append(env.limb_toy_touch.copy())
        env.steps += 1
        if audit is not None:
            audit.observe(env, support[0])
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("Non-finite native simulation")
        # Attribute contacts before switching legs, even on the arrival tick.
        if first_collision is None and (env.toy_count or env.toy_peak > challenges.TOY_THRESHOLD):
            first_collision = "return" if returning else "outbound"
        error = float(np.linalg.norm(d.qpos[:2] - (start if returning else goal)))
        path += float(np.linalg.norm(d.qpos[:2]-xy))
        best = min(best, error)
        if d.qpos[2] < .205 or d.xmat[env._base, 8] < .62:
            result = "fall"
            break
        # Stop well before any limb can leave the finite physics copy.
        if np.max(np.abs(d.qpos[:2])) > PERIOD/2-.8 or error > distance+1.25:
            result = "outside"
            break
        if error <= RADIUS:
            if round_trip and not returning:
                returning, outbound_clean = True, first_collision is None
                turn_step = env.steps
                progress = distance - best
                leg_length = best = float(np.linalg.norm(d.qpos[:2]-start))
                goal = home
                # Only switch the waypoint and refresh the per-leg budget.
                # Physics, pose history, ToF, UWB and policy all stay live.
                continue
            result = "arrived"
            break
    summary = dict(seed=seed, direction_deg=direction, result=result, steps=env.steps,
                   clean_success=result == "arrived" and first_collision is None,
                   distance_m=progress + (leg_length-best), path_m=path, final_error_m=error,
                   toy_events=env.toy_count, peak_n=env.toy_peak)
    if round_trip:
        summary.update(round_trip=True, outbound_reached=returning, outbound_clean=outbound_clean,
                       return_reached=result == "arrived", turn_step=turn_step or None,
                       first_collision_leg=first_collision)
    if risk:
        summary.update(_contact_summary(forecasts, touches))
    if getattr(policy, "foothold_memory", False):
        _, entries, _, _ = policy.actor._split_selection(controller.memory)
        summary["frames_after_fill"] = max(0, int(entries.item()) - policy.actor.memory_length)
    if audit is not None:
        summary["foothold_audit"] = audit.result()
    if ages:
        summary.update(uwb_age_ms=float(np.mean(ages)*1000), uwb_error_mm=float(np.mean(errors)*1000))
    return summary


def summarize(rows):
    def count(result):
        return sum(r["result"] == result for r in rows)
    n = len(rows)
    wins = sum(r["clean_success"] for r in rows)
    sector = dict(direction_deg=rows[0]["direction_deg"], trials=n, arrivals=count("arrived"),
                arrival_rate=count("arrived")/n, clean_successes=wins, success_rate=wins/n,
                falls=count("fall"), timeouts=count("timeout"), outside=count("outside"),
                mean_distance_m=sum(r["distance_m"] for r in rows)/n,
                mean_path_m=sum(r["path_m"] for r in rows)/n,
                peak_n=max(r["peak_n"] for r in rows))
    if "contact200_candidates" in rows[0]:
        count_risk = sector["contact200_candidates"] = sum(r["contact200_candidates"] for r in rows)
        positives = sector["contact200_positives"] = sum(r["contact200_positives"] for r in rows)
        if count_risk:
            rate = sector["contact200_prevalence"] = positives/count_risk
            for key in ("contact200_brier", "contact200_mean_prob"):
                sector[key] = sum(r[key]*r["contact200_candidates"] for r in rows
                                  if r["contact200_candidates"]) / count_risk
            if 0. < rate < 1.:
                sector["contact200_brier_skill"] = 1. - sector["contact200_brier"]/(rate*(1.-rate))
    if "frames_after_fill" in rows[0]:
        sector["trials_after_fill"] = sum(r["frames_after_fill"] > 0 for r in rows)
        sector["frames_after_fill"] = sum(r["frames_after_fill"] for r in rows)
    if rows[0].get("round_trip"):
        sector["round_trip"] = True
        for key in ("outbound_reached", "outbound_clean", "return_reached"):
            sector[key] = sum(r[key] for r in rows)
        for leg in ("outbound", "return"):
            sector["first_collision_" + leg] = sum(r["first_collision_leg"] == leg for r in rows)
    if "foothold_audit" in rows[0]:
        from .foothold_probe_v7 import pool_audits
        sector["foothold_audit"] = pool_audits(rows)
    return sector


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seeds", type=int, default=2, help="Number of paired seeds per sector")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--directions", nargs="+", type=float, default=[0, 90, 180, -90])
    p.add_argument("--distance", type=float, default=1.5)
    p.add_argument("--round-trip", action="store_true",
                   help="Return to the initial fix without resetting memory or heading. Score both legs together.")
    p.add_argument("--level", type=int, choices=V3_LEVELS)
    p.add_argument("--localization", choices=("auto", "uwb", "ideal"), default="auto")
    p.add_argument("--audit-footholds", action="store_true",
                   help="Pair fixed and V7/V8 grid coverage on the same trajectory without changing actions")
    p.add_argument("--foothold-mode", choices=("full", "attention", "off"), default="full",
                   help="V5-V8. attention removes the retention bonus, off also masks foothold and track scores")
    p.add_argument("--risk-mode", choices=("full", "current", "pooled", "off"), default="full",
                   help="V6-V8. current masks spatial readback, pooled averages V8 action groups, off masks the risk embedding")
    p.add_argument("--depth-mode", choices=("normal", "far"), default="normal",
                   help="far replaces every frame with no-return depth, preserving its timing")
    p.add_argument("--dr-preset", choices=domain.PRESETS, default="deploy", help="Physical and localization DR")
    args = p.parse_args(argv)
    if args.seeds <= 0 or args.seed < 0 or not all(map(math.isfinite, args.directions)):
        p.error("Expected positive seed count, nonnegative seed and finite directions")
    minimum = .5 if args.round_trip else .2
    if not minimum <= args.distance <= 2.6:
        p.error(f"Distance must be in [{minimum}, 2.6] metres")
    torch.set_num_threads(1)
    ckpt = torch.load(args.checkpoint, map_location="meta", weights_only=True)
    env = ckpt["env"]
    level = args.level if args.level is not None else (ckpt.get("curriculum") or {}).get("level")
    levels = V3_LEVELS if env.get("walk_reward_v3") else LEVELS
    if not env.get("precision_walk") or env.get("camera") != "tof_v25" or level not in levels:
        p.error("Expected V25 precision walk with L4..9 or V3-V8 with L0..9")
    mode = localization_mode(args.localization, env, args.dr_preset)
    controller = T1Controller.from_checkpoint(args.checkpoint)
    if args.foothold_mode != "full" and not controller.policy.foothold_memory:
        p.error("--foothold-mode ablations require a V5-V8 checkpoint")
    controller.policy.foothold_mode = args.foothold_mode
    if args.risk_mode != "full" and not controller.policy.collision_probability:
        p.error("--risk-mode ablations require a V6-V8 checkpoint")
    if args.risk_mode == "pooled" and not controller.policy.risk_warmup:
        p.error("--risk-mode pooled requires a V8 checkpoint")
    controller.policy.risk_mode = args.risk_mode
    import warp as wp
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True

    def emit(kind, row):
        print(json.dumps(dict(kind=kind, **row), allow_nan=False), flush=True)

    emit("config", dict(checkpoint=str(args.checkpoint), iteration=ckpt.get("iteration"),
                        level=level, dr_preset=args.dr_preset, distance_m=args.distance,
                        speed_mps=.2, radius_m=RADIUS, physics="native_mujoco_cpu",
                        camera="warp_cpu_v25_full_ramp", enhanced=controller.enhanced_tof,
                        risk_mode=args.risk_mode if controller.policy.collision_probability else None,
                        risk_alpha=controller.policy.risk_alpha if controller.policy.risk_warmup else None,
                        foothold_mode=args.foothold_mode if controller.policy.foothold_memory else None,
                        localization=mode, depth_mode=args.depth_mode, round_trip=args.round_trip,
                        audit_footholds=args.audit_footholds))
    for direction in args.directions:
        rows = []
        for seed in range(args.seed, args.seed+args.seeds):
            row = trial(controller, seed, level, args.dr_preset, direction, args.distance,
                        env.get("mount"), env.get("pitch_deg"), localization=mode, depth_mode=args.depth_mode,
                        round_trip=args.round_trip, audit_footholds=args.audit_footholds)
            rows.append(row)
            emit("trial", row)
        emit("sector", summarize(rows))


if __name__ == "__main__":
    main()
