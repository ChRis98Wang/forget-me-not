"""Paired offline MuJoCo test of changing a front foot's lateral swing.

A nominal controller sees the usual V25 frames. At each eligible swing onset
three copies of the pre-action physics state replay its next 18 commands.
Only one hip roll changes, ramped over the swing and released after it.
The paired contrasts measure a sustained action intervention under open-loop
replay, not the V8 single-tick risk label or a closed-loop policy improvement.
"""
import argparse
from copy import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import challenges, domain, gait, precision_eval
from .inference import T1Controller
from .precision_terrain import V3_LEVELS


HORIZON = 18  # 360 ms at 50 Hz, covering a nominal 240 ms swing plus settling.
ARMS = ("nominal", "minus", "plus")
GROUPS = ("selected", "front", "rear", "other", "any")


class _Branch:
    def __init__(self, env):
        # MjData.__copy__ copies integration and solver state, sharing the
        # immutable MjModel. DR pushes are determined by reset params and step.
        self.env = branch = copy(env)
        branch.data = copy(env.data)
        branch.toy_cooldown = env.toy_cooldown.copy()
        if env.dr is not None:
            branch._last_ctrl = env._last_ctrl.copy()
        branch.limb_toy_touch = None
        branch.tick_toy_peaks = np.zeros(5)
        self.peaks = np.zeros(5)
        self.air = 0
        self.landing = None
        self.fall = False

    def step(self, issued, foot):
        env = self.env
        support, _ = env._physics(issued)
        env.steps += 1
        d = env.data
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("Non-finite state in paired physics")
        self.fall |= bool(d.qpos[2] < .205 or d.xmat[env._base, 8] < .62)
        self.peaks = np.maximum(self.peaks, env.tick_toy_peaks)
        # Same touchdown definition as the V7 audit: supported on floor after
        # at least two airborne ticks. Toy-only contact still counts as a hit.
        if not self.fall and self.landing is None and support[foot] and self.air >= 2:
            site = env.model.site("sole_" + gait.LEGS[foot]).id
            self.landing = d.site_xpos[site, :2].copy()
        self.air = 0 if support[foot] else self.air + 1

    def outcome(self, foot):
        p = self.peaks
        peaks = dict(zip(GROUPS, map(float, (p[foot], max(p[:2]), max(p[2:4]), p[4], max(p)))))
        return dict(peak_n=peaks, hit={k: v > challenges.TOY_THRESHOLD for k, v in peaks.items()},
                    fall=self.fall, floor_landed=self.landing is not None)


class _Window:
    def __init__(self, env, foot, returning):
        self.arms = [_Branch(env) for _ in ARMS]
        self.foot = foot
        self.start = env.steps
        self.returning = returning
        self.ramp = 0
        self.max_roll = 0.
        yaw = math.atan2(env.data.xmat[env._base, 3], env.data.xmat[env._base, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        self.rotation = np.array([[c, -s], [s, c]])

    def step(self, env, issued, stance, reference, roll_rad):
        # A mismatch invalidates the comparison. Detect it before using any
        # counterfactual outcomes, including when the delay is nonzero.
        nominal = self.arms[0].env.data
        if not (np.array_equal(nominal.qpos, env.data.qpos) and np.array_equal(nominal.qvel, env.data.qvel)):
            raise RuntimeError("Nominal branch drifted from the original MuJoCo trajectory")
        self.ramp = max(0, min(3, self.ramp + (-1 if stance[self.foot] else 1)))
        j = 3*self.foot
        lo = max(gait.LIMITS[j, 0], reference[j] - gait.SCALE[j])
        hi = min(gait.LIMITS[j, 1], reference[j] + gait.SCALE[j])
        # Match both amplitudes even at a saturated residual or joint limit.
        delta = max(0., min(roll_rad*self.ramp/3., issued[j]-lo, hi-issued[j]))
        self.max_roll = max(self.max_roll, delta)
        for arm, sign in zip(self.arms, (0, -1, 1)):
            target = issued.copy()
            target[j] += sign*delta
            arm.step(target, self.foot)

    def result(self):
        row = dict(start=self.start, foot=gait.LEGS[self.foot], returning=self.returning,
                   max_roll_change_rad=float(self.max_roll))
        baseline = self.arms[0].landing
        for name, arm in zip(ARMS, self.arms):
            row[name] = arm.outcome(self.foot)
            if baseline is not None and arm.landing is not None:
                offset = (arm.landing - baseline) @ self.rotation
                row[name]["landing_delta_xy_mm"] = (1000*offset).tolist()
        return row


class Intervention:
    """Observer for precision_eval.trial. Never modify the live policy or world."""

    exposure = None

    def __init__(self, controller, roll_rad=.055):
        if not 0. < roll_rad <= .1:
            raise ValueError("Expected roll change in (0, 0.1] rad")
        self.controller = controller
        self.roll_rad = roll_rad
        self.last_stance = None
        self.active = []
        self.rows = []
        self.truncated = self.saturated = self.ongoing = 0

    def tick(self, env, goal, heading, cmd, issued, stamp, *, returning=False, **kwargs):
        controller = self.controller
        state = controller.state  # gait clock for the command about to be applied
        stance = gait.clock(state, controller.duty)[0][:2]
        if self.last_stance is not None:
            for foot in np.flatnonzero(self.last_stance & ~stance):
                if env.tick_peak > challenges.TOY_THRESHOLD:
                    self.ongoing += 1  # exclude ongoing contact at assignment
                else:
                    self.active.append(_Window(env, int(foot), returning))
        self.last_stance = stance
        if not self.active:
            return
        ref = gait.walk_reference(state, state.twist, controller.frequency, controller.duty)
        for window in self.active.copy():
            if window.returning != returning:
                self.truncated += 1
                self.active.remove(window)
                continue
            window.step(env, issued, stance, ref, self.roll_rad)
            if env.steps + 1 - window.start == HORIZON:
                self.active.remove(window)
                if window.max_roll > 1.e-6:
                    self.rows.append(window.result())
                else:
                    self.saturated += 1


def summarize(rows):
    """All complete pairs, including misses. Landing deltas need two floor contacts."""
    n = len(rows)
    result = dict(windows=n, nominal_falls=sum(r["nominal"]["fall"] for r in rows))
    for arm in ARMS[1:]:
        delta = [r[arm]["landing_delta_xy_mm"] for r in rows if "landing_delta_xy_mm" in r[arm]]
        out = result[arm] = dict(paired_landings=len(delta), falls=sum(r[arm]["fall"] for r in rows),
                                 mean_lateral_delta_mm=float(np.mean(delta, axis=0)[1]) if delta else None)
        for group in GROUPS:
            pairs = [(r["nominal"]["hit"][group], r[arm]["hit"][group]) for r in rows]
            avoided = sum(a and not b for a, b in pairs)
            induced = sum(b and not a for a, b in pairs)
            out[group] = dict(avoided=avoided, induced=induced, both=sum(a and b for a, b in pairs),
                              neither=sum(not a and not b for a, b in pairs),
                              risk_difference=(induced-avoided)/n if n else None)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--level", type=int, choices=V3_LEVELS, default=1)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--direction", type=float, default=0.)
    p.add_argument("--distance", type=float, default=1.5)
    p.add_argument("--round-trip", action="store_true")
    p.add_argument("--roll-rad", type=float, default=.055)
    p.add_argument("--dr-preset", choices=domain.PRESETS, default="deploy")
    args = p.parse_args(argv)
    if (args.seeds < 1 or args.seed < 0 or not math.isfinite(args.direction) or not 0. < args.roll_rad <= .1
            or not (.5 if args.round_trip else .2) <= args.distance <= 2.6):
        p.error("Check seed, sample count, azimuth, distance and roll (0,0.1] rad")
    torch.set_num_threads(1)
    ckpt = torch.load(args.checkpoint, map_location="meta", weights_only=True)
    config = ckpt["env"]
    if not (config.get("precision_walk") and config.get("walk_reward_v3") and config.get("camera") == "tof_v25"):
        p.error("Expected V3 or later precision walk with V25 ToF")
    controller = T1Controller.from_checkpoint(args.checkpoint)
    localization = precision_eval.localization_mode("auto", config, args.dr_preset)
    import warp as wp
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True

    def emit(kind, **fields):
        print(json.dumps(dict(kind=kind, **fields), allow_nan=False), flush=True)

    emit("config", **dict(vars(args), checkpoint=str(args.checkpoint)), iteration=ckpt.get("iteration"),
         horizon_ms=round(1000*HORIZON*gait.DT), threshold_n=challenges.TOY_THRESHOLD,
         protocol="native_mujoco_sustained_open_loop", localization=localization)
    rows = []
    for seed in range(args.seed, args.seed + args.seeds):
        observer = Intervention(controller, args.roll_rad)
        nominal = precision_eval.trial(controller, seed, args.level, args.dr_preset, args.direction, args.distance,
                                       config.get("mount"), config.get("pitch_deg"), observer=observer,
                                       localization=localization, round_trip=args.round_trip)
        for row in observer.rows:
            emit("window", seed=seed, **row)
        emit("trial", seed=seed, windows=len(observer.rows), truncated=observer.truncated + len(observer.active),
             saturated=observer.saturated, ongoing=observer.ongoing, nominal_result=nominal["result"])
        rows.extend(observer.rows)
    for returning in range(1 + int(args.round_trip)):
        emit("paired", returning=bool(returning), **summarize([r for r in rows if r["returning"] == returning]))


if __name__ == "__main__":
    main()
