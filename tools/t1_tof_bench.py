"""Paired CPU benchmark of 288x190 -> 72x42 optical-Z reduction for T1.

    python3 tools/t1_tof_bench.py --scenes 48 --seed 2027 --json tof.json

Analytic pinhole rays, static boxes and synthetic faults. These are observation
metrics, not task successes, sensor calibration or GPU throughput estimates.
Each candidate sees identical exposures. Do not select an algorithm solely by
detection: min pooling may preserve a toy while elevating an entire flat floor.

detect_pct measures scenes with a depth-matched elevated response on the target.
tiny targets cover <=18 raw pixels. area_recall_pct and edge_spill_pct measure
the predicted elevated fraction on all true foreground and the immediately
surrounding background, respectively. fg_mae_mm integrates absolute Z errors
on raw foreground with valid outputs. Floor MAE uses ideal output ray centres
at 0.5-2.5 m. Elevated means reconstructed height above 15 mm.

"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forget_me_not.t1 import depth, lab_tof  # noqa: E402

H, W = depth.V25_HEIGHT, depth.V25_WIDTH
OH, OW = depth.HEIGHT, depth.WIDTH
FAR, NEAR = depth.FAR, depth.NEAR
KINDS = ("floor", "stairs", "stone", "toy")
METHODS = ("center", "bilinear", "valid_mean", "min", "median", "enhanced")
ELEVATION = .015  # 15 mm above local ground, same for truth and reconstruction


def rays(h, w):
    u = ((np.arange(w) + .5) * (2 / w) - 1) * np.tan(np.deg2rad(depth.V25_HFOV / 2))
    v = ((np.arange(h) + .5) * (2 / h) - 1) * np.tan(np.deg2rad(depth.V25_VFOV / 2))
    return np.stack(np.broadcast_arrays(1., -u, -v[:, None])).astype(np.float32)


RAW_RAYS, CENTER_RAYS = rays(H, W), rays(OH, OW)


def boxes(kind, index, rng):
    # One target per object scene, with sub-pixel position and distance jitter.
    # Stone and toy distances cycle through the same three intervals.
    if kind == "floor":
        return []
    if kind == "stairs":
        edge = rng.uniform(.55, 1.25)
        width = rng.uniform(.27, .35)
        rise = rng.uniform(.02, .20)
        return [(edge + (i+.5)*width, 0., width, 1.7, rise*level)
                for i, level in enumerate((1, 2, 3, 4, 3, 2, 1))]
    x = rng.uniform(*((.6, 1.1), (1.1, 1.85), (1.85, 2.75))[index % 3])
    y = rng.uniform(-.47, .47)
    if kind == "stone":
        return [(x, y, rng.uniform(.07, .15), rng.uniform(.07, .15), rng.uniform(.22, .26))]
    return [(x, y, rng.uniform(.046, .094), rng.uniform(.038, .078), rng.uniform(.025, .067))]


def scene(kind, index, rng):
    height = rng.uniform(.32, .42) + (.24 if kind == "stone" else 0.)
    rotation = depth.rotation(np, *rng.uniform([-4, 4, -8], [4, 16, 8])).astype(np.float32)
    direction = (rotation @ RAW_RAYS.reshape(3, -1)).reshape(3, H, W)
    center_dz = (rotation[2] @ CENTER_RAYS.reshape(3, -1)).reshape(OH, OW)
    z = np.minimum(-height / np.minimum(direction[2], -1.e-8), FAR)
    # Intersect slabs in optical Z. No target labels or camera pose enter the reducers.
    inv = 1. / np.where(np.abs(direction) < 1.e-8, 1.e-8, direction)
    for x, y, sx, sy, top in boxes(kind, index, rng):
        lo = np.array((x-sx/2, y-sy/2, -height), np.float32)[:, None, None] * inv
        hi = np.array((x+sx/2, y+sy/2, top-height), np.float32)[:, None, None] * inv
        entry, leave = np.minimum(lo, hi).max(0), np.maximum(lo, hi).min(0)
        z = np.where((entry > 0) & (leave >= entry), np.minimum(z, entry), z)
    foreground = (z < FAR) & (height + z*direction[2] > ELEVATION)
    return z.clip(NEAR, FAR), foreground, center_dz, height


def corrupt(z, rng):
    """Fixed synthetic stress distribution independent of any candidate reducer."""
    valid = z < FAR
    # Mix returns at true depth discontinuities, in either direction.
    pad = np.pad(z, 1, mode="edge")
    low = np.minimum.reduce([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
    high = np.maximum.reduce([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
    delta = np.where(z-low > high-z, low-z, high-z)
    mixed = (np.abs(delta) > .08) & (rng.random(z.shape) < .20)
    out = z + np.where(mixed, delta * rng.uniform(.2, .8, z.shape), 0.)
    out *= 1. + rng.uniform(-.01, .01)
    out += rng.standard_normal(z.shape) * (.002 + .006*z)
    # Isolated falsely short returns, random loss and one contiguous dropout.
    out -= (rng.random(z.shape) < .002) * rng.uniform(.08, .45, z.shape)
    lost = rng.random(z.shape) < .025
    h, w = rng.integers(12, 40), rng.integers(15, 50)
    y, x = rng.integers(0, H-h+1), rng.integers(0, W-w+1)
    lost[y:y+h, x:x+w] = True
    return np.where(valid & ~lost, out.clip(NEAR, FAR), FAR).astype(np.float32)


# Assign each raw pixel centre to exactly one output footprint. 190 / 42 is
# fractional: cells have 4 or 5 rows. Never count a shared row twice.
_EDGES = np.rint(np.arange(OH+1) * H / OH).astype(int)
_ROWS = _EDGES[:-1, None] + np.arange(np.diff(_EDGES).max())
_PAD = _ROWS >= _EDGES[1:, None]


def cells(images, fill):
    values = images[:, _ROWS.clip(max=H-1)]
    values[:, _PAD] = fill
    blocks = values.reshape(len(images), OH, -1, OW, W//OW)
    return blocks.transpose(0, 1, 3, 2, 4).reshape(len(images), OH, OW, -1)


def reduce_all(images):
    # Bilinear at the true optical centre of each output pixel is a second
    # central-ray baseline. Renormalize to exclude missing returns.
    tensor = torch.from_numpy(images)
    mask = (tensor < FAR).float()
    weighted = torch.stack((tensor * mask, mask), 1)
    numer, denom = F.interpolate(weighted, (OH, OW), mode="bilinear", align_corners=False).unbind(1)
    bilinear = torch.where(denom > 0, numer / denom.clamp_min(1.e-8), FAR).clamp(NEAR, FAR)
    patches = cells(images, FAR)
    valid = patches < FAR
    count = valid.sum(-1)
    mean = np.where(valid, patches, 0.).sum(-1) / np.maximum(count, 1)
    ordered = np.sort(patches, axis=-1)
    mid = np.stack((np.maximum(count-1, 0)//2, count//2), -1)
    median = np.take_along_axis(ordered, mid, axis=-1).mean(-1)
    return dict(center=images[:, depth.V25_ROWS[:, None], depth.V25_COLS],
                bilinear=bilinear.numpy(), valid_mean=np.where(count, mean, FAR),
                min=ordered[..., 0], median=median,
                enhanced=lab_tof.reduce_depth(tensor, enhanced=True).numpy())


def percent(a, b):
    return round(float(100 * a / b), 3) if b else None


def measure(out, truth, kind):
    z, fg, dz, height = truth
    if out.shape != dz.shape or not np.isfinite(out).all() or out.min() < NEAR or out.max() > FAR:
        raise ValueError("Invalid reducer output")
    valid = out < FAR
    elevated = valid & (height + dz*out > ELEVATION)
    if kind == "floor":
        # Compare to the ideal central ray, independently of the sample
        # locations chosen by any method. Report missing predictions separately.
        target = -height / np.minimum(dz, -1.e-8)
        region = (target >= .5) & (target <= 2.5)
        seen = region & valid
        err = (out-target)[seen] * 1000
        return dict(valid_pct=percent(seen.sum(), region.sum()),
                    false_foreground_pct=percent((region & elevated).sum(), region.sum()),
                    z_mae_mm=round(float(abs(err).mean()), 3) if err.size else None,
                    z_bias_mm=round(float(err.mean()), 3) if err.size else None)
    n = cells(fg, False).sum(-1)
    size = np.diff(_EDGES)[None, :, None] * (W//OW)
    near_target = F.max_pool2d(torch.from_numpy((n > 0).astype(np.float32)), 3, 1, 1).numpy().astype(bool)
    # Backproject to visible raw foreground samples. A hit needs one measured
    # foreground pixel in the correct footprint within 3 cm + 1% of true Z.
    # Report surface error over all valid predictions there, not just hits.
    lane, y, x = np.nonzero(fg)
    owner = np.repeat(np.arange(OH), np.diff(_EDGES))
    target = z[lane, y, x]
    index = (lane, owner[y], x // (W//OW))
    err = abs(out[index] - target)
    matched = elevated[index] & (err <= .03 + .01*target)
    hits = np.bincount(lane[matched], minlength=len(z)) > 0
    observed = err[valid[index]]
    visible = n.sum((1, 2)) > 0
    tiny = visible & (n.sum((1, 2)) <= 18)
    # Project each low-resolution decision back onto its raw footprint.
    # Spill includes mixed pixels and one adjacent ring of empty cells.
    empty = size - n
    return dict(visible=int(visible.sum()), detected=int(hits.sum()), detect_pct=percent(hits.sum(), visible.sum()),
                tiny_visible=int(tiny.sum()), tiny_detect_pct=percent((hits & tiny).sum(), tiny.sum()),
                area_recall_pct=percent((elevated*n).sum(), n.sum()),
                edge_spill_pct=percent((elevated*near_target*empty).sum(), (near_target*empty).sum()),
                fg_valid_pct=percent(observed.size, target.size),
                fg_mae_mm=round(float(observed.mean()*1000), 3) if observed.size else None)


@torch.inference_mode()
def run(seed, scenes):
    rng = np.random.default_rng(seed)
    report = {"seed": seed, "scenes_per_kind": scenes, "results": {}}
    for kind in KINDS:
        z, fg, dz, height = (np.stack(a) for a in zip(*(scene(kind, i, rng) for i in range(scenes))))
        truth = z, fg, dz, height[:, None, None]
        for mode, images in (("clean", z), ("stress", np.stack([corrupt(frame, rng) for frame in z]))):
            block = {name: measure(out, truth, kind) for name, out in reduce_all(images).items()}
            report["results"].setdefault(mode, {})[kind] = block
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=int, default=48, help="Scenes per terrain (each paired clean/stress)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--json", type=Path, help="Save the numeric report in addition to stdout")
    args = ap.parse_args()
    if args.scenes < 1 or args.seed < 0:
        ap.error("Expected a positive scene count and nonnegative seed")
    torch.set_num_threads(1)
    report = run(args.seed, args.scenes)
    for mode, groups in report["results"].items():
        print(f"\n{mode}   seed={args.seed}   scenes/terrain={args.scenes}")
        for kind, block in groups.items():
            columns = block["center"]
            widths = [max(8, len(k)) for k in columns]
            print(f"{kind:<12}" + "".join(f" {key:>{w}}" for key, w in zip(columns, widths)))
            for name in METHODS:
                values = (str(v) if v is not None else "-" for v in block[name].values())
                print(f"{name:<12}" + "".join(f" {v:>{w}}" for v, w in zip(values, widths)))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
