"""Conservative interpretation of two Q1 V3 checks. Neither tests a learned ascent."""
import argparse
import json
import os

import mujoco as mj
import numpy as np

from q1_core.contract import Camera, action_target
from q1_core.env import Q1Env
from q1_core.prepare import FOOT_SPHERE_RADIUS


def reach_samples(env, fractions, mode):
    """Fixed neutral pelvis, opposite leg neutral. No dynamics or swept collision test."""
    model = env.model
    d = mj.MjData(model)
    d.qpos[:] = env.data.qpos
    body = env.feet.ids[0]
    points = model.geom_pos[env.feet.geoms[0]]
    lo, hi = (np.clip(action_target(np.full(22, sign), mode)[:6], *model.jnt_range[1:7].T)
              for sign in (-1., 1.))
    heights, gravity, balanced = [], [], []
    for sample in lo + fractions * (hi - lo):
        d.qpos[7:13] = sample
        mj.mj_kinematics(model, d)
        rotation = d.xmat[body].reshape(3, 3)
        if rotation[2, 2] < np.cos(np.pi / 6):
            continue
        spheres = d.xpos[body] + points @ rotation.T
        if spheres[:, 0].min() - FOOT_SPHERE_RADIUS < .06:
            continue
        height = float(spheres[:, 2].min() - FOOT_SPHERE_RADIUS)
        heights.append(height)
        # At zero velocity qfrc_bias on the unsupported leg gives the
        # gravity-only torques. This ignores acceleration and contact loads.
        mj.mj_forward(model, d)
        gravity.append(float(np.max(np.abs(d.qfrc_bias[6:12]) / env.dynamics.limits[:6])))
        # The neutral supporting foot has four flat contact spheres. Use
        # their rectangle, excluding the elevated toe tip.
        support = d.geom_xpos[env.feet.geoms[1, :4], :2]
        xy = d.subtree_com[1, :2]
        balanced.append(bool(np.all((xy >= support.min(0)) & (xy <= support.max(0)))))
    levels = np.arange(1, 6) * .10
    return {"candidates": len(heights), "max_sampled_clearance_m": max(heights, default=None),
            "max_free_leg_gravity_fraction": max(gravity, default=None),
            "clear_counts": [sum(h > float(z) for h in heights) for z in levels],
            "clear_and_com_over_support": [
                sum(ok and h > float(z) for ok, h in zip(balanced, heights)) for z in levels
            ]}


def run(model, seed=27, samples=20000):
    env = Q1Env(model, "fmn", seed, task_id="climb", dr=False, camera=Camera(width=64, height=42))
    env.reset(stand=False)
    fractions = np.random.default_rng(seed).uniform(size=(samples, 6))
    result = {"seed": seed, "samples": samples, "mass_kg": float(env.dynamics.mass),
              "neutral_pelvis_m": env.start_z,
              "scope": "fixed-base FK samples and pre-positioned static support only, no ascent",
              "fk": {mode: reach_samples(env, fractions, mode) for mode in ("walk", "climb")},
              "static": []}
    for level in env.spec.levels:
        env.reset(level=level, stand=False)
        h = env.monitor.platform_height
        # Fixture inside the deck. Do not step an actor or count it as an episode success.
        env.data.qpos[:2] = env.terrain.goal + np.array([-.12, .10])
        env.data.qpos[2] += h
        mj.mj_forward(env.model, env.data)
        peak = 0.
        for _ in range(100):
            _, _, terminated, truncated, info = env.step(np.zeros(22))
            peak = max(peak, float(np.max(np.abs(env.data.qfrc_applied[6:]) / env.dynamics.limits)))
            if terminated or truncated:
                break
        result["static"].append({
            "height_m": h, "potential_gain_J": float(env.dynamics.mass * 9.81 * h),
            "stand_ticks": info["top_hold"], "load_N": info["platform_load"].tolist(),
            "peak_at_control_boundary_tau_fraction": peak,
            "supported": bool(info["on_platform"] and info["top_hold"] >= 50 and not info["fell"]),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("Q1_MODEL"))
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--samples", type=int, default=20000)
    args = parser.parse_args()
    if not args.model or args.samples < 1:
        parser.error("supply --model or Q1_MODEL, and positive --samples")
    result = run(args.model, args.seed, args.samples)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(row["supported"] for row in result["static"]):
        raise SystemExit("static fixture failed")


if __name__ == "__main__":
    main()
