"""Paired single-toy/empty-floor V25 test using the runtime obstacle detector.

This tests the static measurement at capture, without robot motion or transport
delay. It cannot measure blind-zone memory, crossing success or real ToF accuracy.
"""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forget_me_not.t1 import depth, vision_dr  # noqa: E402
from forget_me_not.t1.env import _scene  # noqa: E402
from forget_me_not.t1.toy_depth import ToyDepth  # noqa: E402


def scene(boxes):
    model = _scene(boxes, "toys")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def pair(empty, rng, sensor, index):
    x, y = rng.uniform(.45, 1.40), rng.uniform(-.44, .44)
    top = rng.uniform(.025, .067)
    box = scene([[x, y, rng.uniform(.023, .047), rng.uniform(.019, .039), top]])
    pose = (np.array([0., 0., rng.uniform(.34, .40)]),
            depth.rotation(np, rng.uniform(-4., 4.), rng.uniform(-7., 7.), 0.))
    p = sensor.reset(np.array([True]), vision_dr.V25_RAMP_STEPS)
    mount, pitch = depth.camera_pose("tof_v25")

    def capture(world):
        raw = depth.render(*world, camera="tof_v25", pose=pose, mount=mount+p["mount"][0],
                           pitch_deg=pitch+p["pitch"][0], roll_deg=p["roll"][0],
                           yaw_deg=p["yaw"][0], raw=True)
        return vision_dr.corrupt(np, p, np.array([index]), raw[None], None)[0]

    # Both passes get identical calibration, noise counters and hole placement.
    return (x, y), capture(box), capture(empty)


@torch.no_grad()
def audit(samples=480, seed=8177, sensor_seed=77):
    sensor = vision_dr.Episodes(1, sensor_seed, "v25")
    rng = np.random.default_rng(seed)
    detector = ToyDepth()
    empty = scene([])
    truth, toy, flat = map(np.asarray, zip(*(pair(empty, rng, sensor, i) for i in range(samples))))
    visible = np.any(np.abs(toy - flat) > .02, axis=(1, 2))
    # No reference frame or ground-truth pose is passed to the detector.
    with_toy = detector(torch.from_numpy(toy)).numpy()
    without_toy = detector(torch.from_numpy(flat)).numpy()
    first = with_toy[:, 0]
    detected = first[:, 2] > 0.
    err = np.linalg.norm(first[:, :2] - truth, axis=1)

    def summarize(mask):
        selected = mask & detected
        return dict(pairs=int(mask.sum()), changed_over_20mm=int(visible[mask].sum()),
                    first_point_present=int(selected.sum()),
                    first_point_within_60mm=int((selected & (err < .06)).sum()),
                    median_xy_error_mm=float(1000*np.median(err[selected])) if selected.any() else None,
                    p95_xy_error_mm=float(1000*np.quantile(err[selected], .95)) if selected.any() else None)

    x = truth[:, 0]
    return dict(seed=seed, sensor_seed=sensor_seed, camera="tof_v25", dr_steps=vision_dr.V25_RAMP_STEPS,
                xy_m=[[.45, 1.40], [-.44, .44]], body_z_m=[.34, .40],
                body_roll_deg=[-4., 4.], body_pitch_deg=[-7., 7.],
                false_positive_empty_frames=int((without_toy[..., 2] > 0).any(axis=1).sum()),
                all_pairs=summarize(np.ones(samples, bool)), x_below_065m=summarize(x < .65),
                x_065_to_120m=summarize((x >= .65) & (x < 1.20)), x_from_120m=summarize(x >= 1.20),
                interpretation="One static toy per scene. XY errors use all present top detections. "
                               "No motion, latency, memory, policy or real sensor tested.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=480)
    parser.add_argument("--seed", type=int, default=8177)
    parser.add_argument("--sensor-seed", type=int, default=77)
    args = parser.parse_args()
    if args.samples < 1 or min(args.seed, args.sensor_seed) < 0:
        parser.error("Expected positive samples and nonnegative seeds")
    torch.set_num_threads(1)
    print(json.dumps(audit(args.samples, args.seed, args.sensor_seed), indent=2, allow_nan=False))
