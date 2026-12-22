"""Paired T1 L0 toy memory check on a prescribed level out-and-back path.

This measures the geometric prior alone. No trained weights, contact physics,
estimated odometer, body control or success classifier are involved.
"""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forget_me_not.t1 import challenges, depth, gait, vision_dr  # noqa: E402
from forget_me_not.t1.env import _CAMERA_STEPS, _scene  # noqa: E402
from forget_me_not.t1.toy_map import toy_heights  # noqa: E402
from forget_me_not.t1.toy_memory import EVIDENCE, LAG, SIDE, STATE, ToyMemory  # noqa: E402


MODES = ("latest_frame", "memory_exact", "memory_biased")
SPEED, WAIT_S = .25, 1.
DISTANCE = challenges.turn_distance("toys", .5)
TRAVEL = round(DISTANCE/(SPEED*gait.DT))
WAIT = round(WAIT_S/gait.DT)


def pose(tick):
    """Camera starts primed with the reset pose. Keep the nose facing +X."""
    distance = max(0, min(tick, TRAVEL, 2*TRAVEL+WAIT-tick))*gait.DT*SPEED
    return np.array([distance, 0., .37])


def scene(boxes):
    m = _scene(boxes, "toys")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def capture(worlds, p, tick):
    """Render the actual delayed exposure per lane, before full-grid V25 DR."""
    mount, pitch = depth.camera_pose("tof_v25")
    raw = []
    for i, world in enumerate(worlds):
        at = tick-int(p["latency"][i])
        raw.append(depth.render(*world, camera="tof_v25", pose=(pose(at), np.eye(3)),
                                mount=mount+p["mount"][i], pitch_deg=pitch+p["pitch"][i],
                                roll_deg=p["roll"][i], yaw_deg=p["yaw"][i], raw=True))
    images = vision_dr.corrupt(np, p, np.full(len(worlds), tick), np.stack(raw), None)
    return torch.from_numpy(images)


def score(totals):
    def metrics(v):
        tp, found, actual = map(int, v)
        return dict(tp=tp, predicted=found, occupied=actual,
                    precision=tp/found if found else None, recall=tp/actual if actual else None)
    return {mode: {stage: {zone: metrics(counts) for zone, counts in zip(("near", "front"), per_stage)}
                   for stage, per_stage in zip(("out", "back"), per_mode)}
            for mode, per_mode in zip(MODES, totals)}


@torch.no_grad()
def audit(seeds=6, start=2027, bias=.02, drift=.10):
    layouts = np.stack([challenges.layout("toys", np.random.default_rng(i), 0., .50)
                        for i in range(start, start+seeds)])
    worlds = [scene(layout) for layout in layouts]
    params = vision_dr.Episodes(seeds, start, "v25").reset(np.ones(seeds, bool), vision_dr.V25_RAMP_STEPS)
    tracker = ToyMemory(command_dim=5, memory_dim=64)
    state = torch.zeros((len(MODES)*seeds, STATE))
    totals = np.zeros((len(MODES), 2, 2, 3), np.int64)
    for tick in range(2*TRAVEL+WAIT+1):
        xyz = pose(tick)
        # The synthetic odometer is the only motion input. Artificial bias
        # scales signed travel and adds a yaw-rate error, including dwell.
        step = torch.zeros((len(MODES)*seeds, 3))
        step[:, 0] = float(xyz[0]-pose(tick-1)[0])
        step[2*seeds:, 0] *= 1.+bias
        if tick:
            step[2*seeds:, 2] = float(np.deg2rad(drift)*gait.DT)
        image = None
        if tick % _CAMERA_STEPS == 0:
            image = capture(worlds, params, tick).repeat(len(MODES), 1, 1)
            # Baseline uses just the latest image, including the same delayed
            # alignment and the same inter-frame motion compensation.
            state[:seeds, :STATE-EVIDENCE-(LAG-1)*3] = 0.
        state, grid = tracker.observe(state, step, image, None, full=True)
        if tick == 0 or TRAVEL < tick <= TRAVEL+WAIT:
            continue
        stage = int(tick > TRAVEL+WAIT)
        # Ground truth enters only this scoring section. Use the prior's
        # zero-logit threshold and the same 9x9 labels as occupancy_loss.
        found = F.max_pool2d(grid.view(-1, 1, SIDE, SIDE), 2).view(len(MODES), seeds, 81).numpy() > .5
        labels = toy_heights(np, np.broadcast_to(xyz, (seeds, 3)), np.zeros(seeds), layouts) > .0125
        for zone, cells in enumerate((slice(0, 54), slice(54, 81))):
            pred, target = found[:, :, cells], labels[:, cells]
            totals[:, stage, zone, 0] += (pred & target).sum((1, 2))
            totals[:, stage, zone, 1] += pred.sum((1, 2))
            totals[:, stage, zone, 2] += target.sum()
    return dict(seeds=list(range(start, start+seeds)), level=0, toys=4, distance_m=DISTANCE,
                speed_m_s=SPEED, dwell_s=WAIT_S, height_m=.37, camera="tof_v25",
                hz=dict(control=1/gait.DT, camera=1/(_CAMERA_STEPS*gait.DT)),
                latency_ticks=params["latency"].tolist(), alignment_ticks=LAG,
                vision_control_steps=vision_dr.V25_RAMP_STEPS, heavy=params["heavy"].tolist(),
                biased_odometry=dict(signed_distance_scale=1.+bias, yaw_drift_deg_s=drift),
                near_x_m=[-.56, .4], front_x_m=[.4, 1.30], y_m=[-.54, .54],
                observations_per_leg=TRAVEL*seeds,
                interpretation="Pooled 50 Hz cell counts on scripted motion, excluding dwell. "
                               "Null precision means no predictions. Synthetic odometry only. "
                               "No learned correction, real sensor, physical contacts or policy tested.",
                results=score(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--start", type=int, default=2027)
    parser.add_argument("--bias", type=float, default=.02, help="Fractional bias on signed dx")
    parser.add_argument("--drift", type=float, default=.10, help="Yaw drift in degrees per second")
    args = parser.parse_args()
    if args.seeds < 1 or args.start < 0 or not np.isfinite([args.bias, args.drift]).all():
        parser.error("Use positive count, nonnegative start seed and finite biases")
    torch.set_num_threads(1)
    print(json.dumps(audit(args.seeds, args.start, args.bias, args.drift), indent=2, allow_nan=False))
