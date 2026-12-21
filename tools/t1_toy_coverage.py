"""Paired CPU audit of T1 L0 toy labels. Run python tools/t1_toy_coverage.py.

One random pose per independent layout. Fractions describe training targets,
not camera visibility, learned predictions, foot contacts or policy success.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forget_me_not.t1 import challenges  # noqa: E402
from forget_me_not.t1.env import _GRID  # noqa: E402
from forget_me_not.t1.toy_map import toy_heights  # noqa: E402


def point_hits(xyz, yaw, boxes):
    """Original 9×9 height probes, before applying the common base Z offset."""
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.stack((c, s, -s, c), -1).reshape(-1, 2, 2)
    xy = _GRID @ rotation + xyz[:, None, :2]
    inside = (np.abs(xy[:, :, None] - boxes[:, None, :, :2]) <= boxes[:, None, :, 2:4]).all(-1)
    return (inside & (boxes[:, None, :, 4] > 0.)).any(-1)


def summarize(hits):
    poses = hits.any(axis=1)
    return dict(poses_with_toy=int(poses.sum()), any_toy_pct=round(100 * poses.mean(), 6),
                positive_cells=int(hits.sum()), cells=int(hits.size),
                positive_cells_pct=round(100 * hits.mean(), 6))


def audit(samples=20000, seed=17):
    rng = np.random.default_rng(seed)
    approach = .5
    turn = challenges.turn_distance("toys", approach)
    # Draw all layouts before the pose coordinates to make the seed replayable
    # independently of the chunk size. Keep the inactive slots for toy_heights.
    boxes = np.empty((samples, challenges.COUNTS[-1], 5))
    for row in boxes:
        row[:] = challenges.layout("toys", rng, 0., approach)
    xyz = np.empty((samples, 3))
    xyz[:, 0] = rng.uniform(0., turn, samples)
    xyz[:, 1] = rng.uniform(-.17, .17, samples)
    xyz[:, 2] = .4
    yaw = rng.uniform(-.3, .3, samples)

    old = np.empty((samples, 81), bool)
    new = np.empty_like(old)
    for start in range(0, samples, 128):
        sl = slice(start, start + 128)
        old[sl] = point_hits(xyz[sl], yaw[sl], boxes[sl, :challenges.COUNTS[0]])
        h = toy_heights(np, xyz[sl], yaw[sl], boxes[sl])
        if h.shape != old[sl].shape or not np.isfinite(h).all():
            raise ValueError(f"Invalid target at sample {start}")
        new[sl] = h > 0.

    return dict(seed=seed, level=0, layouts=samples, toys=challenges.COUNTS[0],
                approach_m=approach, uniform_x_m=[0., turn], uniform_y_m=[-.17, .17],
                base_z_m=.4, uniform_yaw_rad=[-.3, .3],
                old_points=summarize(old), new_target=summarize(new),
                new_underbody_rows_0_to_5=summarize(new[:, :6*9]),
                new_front_rows_6_to_8=summarize(new[:, 6*9:]),
                interpretation="Positive means ground height > 0 m. A pose may have positives in both regions.",
                limitations="Independent synthetic poses and layouts. No camera rendering, policy, "
                            "contacts or trajectory weighting. Coverage does not measure success.")


def camera_check():
    """Paired terrain-only renders. Count Z changes on the policy grid."""
    import mujoco
    from forget_me_not.t1 import depth
    from forget_me_not.t1.env import _scene

    def image(boxes):
        model = _scene(np.asarray(boxes), "toys")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        pose = (np.array([0., 0., .4]), np.eye(3))
        return depth.render(model, data, pose=pose, camera="tof_v25")

    flat = image([])
    ys = [-.30, -.15, 0., .15, .30]
    rows = []
    for x in (.45, .50, .60, .65, .80, 1., 1.20, 1.30):
        counts = []
        for y in ys:
            with_toy = image([[x, y, .035, .029, .046]])
            counts.append(int(np.count_nonzero(np.abs(with_toy - flat) > .02)))
        rows.append(dict(x_m=x, pixels=counts, mean_pixels=float(np.mean(counts))))
    return dict(camera="tof_v25", shape_hw=list(flat.shape), base_z_m=.40, body_rpy_deg=[0, 0, 0],
                toy_size_m=[.07, .058, .046], y_m=ys, z_change_above_m=.02, rows=rows,
                limits="Static nominal camera, no noise or delay. Changed pixels do not imply recognition.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--camera-check", action="store_true", help="Also render paired V25 scenes")
    args = parser.parse_args()
    if args.samples < 1 or args.seed < 0:
        parser.error("--samples must be positive and --seed nonnegative")
    report = audit(args.samples, args.seed)
    if args.camera_check:
        report["camera_check"] = camera_check()
    print(json.dumps(report, indent=2, allow_nan=False))
