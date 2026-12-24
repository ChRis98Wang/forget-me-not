"""CPU-only input ablation. Independent L4 scenes, no PPO or robot I/O.

Keep the CNN frozen, use identical zero proprioception/command features and
empty history. Fit the token encoder, FMN and occupancy head only. The
experiment measures single-frame learnability, never navigation success.
"""
import argparse
import json

import numpy as np
import torch

from . import depth, spatial_tof, train
from .policy import T1Policy
from .precision_audit import occupancy


def l4_frames(count, seed=20, *, with_scene=False):
    """Matched-pose L4 diagnostic. Full V25 exposure noise, no motion or transport lag."""
    from . import lab_rays, lab_tof, precision_heights, precision_terrain
    gen = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.rand(shape, generator=gen)*2.-1.

    field = precision_terrain.Field(count, "cpu", seed=seed+4)
    ids = torch.arange(count)
    field.reset(ids, 4)
    camera = lab_tof.ActiveToF(count, seed+22, "cpu", enhanced=True)
    p = camera.reset(np.ones(count, bool), control_steps=30_000)
    xyz = torch.cat((rnd(count, 2)*3.8, .37 + rnd(count, 1)*.025), dim=1)
    yaw = rnd(count)*180.
    body = torch.tensor(depth.rotation(np, rnd(count).numpy()*5, rnd(count).numpy()*6, yaw.numpy()),
                        dtype=torch.float32)
    labels = precision_heights.heights(xyz, torch.deg2rad(yaw), field.maps)
    mount = torch.tensor([.286, 0., -.014]) + torch.from_numpy(p["mount"])
    rotation = body @ torch.tensor(depth.rotation(np, p["roll"], 7.5+p["pitch"], p["yaw"]), dtype=torch.float32)
    origin = xyz + (body @ mount[:, :, None]).squeeze(-1)
    maps = field.maps.flatten(1, 2)
    result = []
    for ix in ids.split(16):
        z, normals, rho = lab_rays.render(origin[ix], rotation[ix], maps, torch.zeros(count, dtype=torch.bool),
                                          ix, "toys", precision_walk=True)
        image = camera.capture(z, ix, normals=normals, reflectance=rho, speed=torch.full((len(ix),), .2))
        result.append(image)
    if with_scene:
        return torch.cat(result), xyz, torch.deg2rad(yaw), field
    return torch.cat(result), labels


def empty_readout(a, x):
    """First camera frame only. Omit all masked old keys, retaining the current key."""
    n = len(x)
    cache = x.new_empty(n, len(a.layers), 0, a.d_model)
    valid = x.new_empty(n, 0, dtype=torch.bool)
    age = x.new_empty(n, 0, dtype=torch.long)
    pose = x.new_empty(n, 3, 0)
    readout, _, _ = a._selection_attend(a.memory_encoder(x), cache, valid, age, None, pose)
    return readout


def fit(images, heights, split, steps, variant, seed, profile):
    torch.manual_seed(seed)
    model = T1Policy(profile, "waypoint", "tof_v25")
    model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
    if variant == "v4":
        model.enable_spatial_toys()
    a = model.actor
    # The middle control changes only the independent decoder LR.
    rate = 3.e-6 if variant == "v3" else train.SPATIAL_HEAD_LR
    optim = torch.optim.Adam([dict(params=a.parameters(), lr=3.e-6),
                              dict(params=model.toy_occ.parameters(), lr=rate)])
    with torch.no_grad():
        latent = model.visual_features(images.flatten(1))
        encoded = torch.cat((latent.new_zeros(len(images), 49), latent), -1)

    def predict(rows):
        readout = empty_readout(a, encoded[rows])
        return model.toy_occ(a._memory_features(readout))

    gen = torch.Generator().manual_seed(seed+1)
    pose = torch.zeros(1, 32, 4)
    pose[..., 2] = .4  # Height labels here already have the base offset removed.
    fresh = torch.ones(1, 32, dtype=torch.bool)
    for _ in range(steps):
        rows = torch.randint(0, split, (32,), generator=gen)
        logits = predict(rows)
        loss, extras = train.occupancy_loss(logits[None], heights[rows][None], pose, fresh, contrast=True)
        optim.zero_grad(set_to_none=True)
        (.2*loss + .1*extras["toy_occ_contrast"]).backward()
        for group in optim.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 3., error_if_nonfinite=True)
        optim.step()
    with torch.no_grad():
        scores = torch.cat([predict(slice(i, i+32)) for i in range(split, len(images), 32)])
        return dict(variant=variant, head_lr=rate,
                    **occupancy(scores[:, 54:], heights[split:, 54:] > .0125))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile", choices=("small", "paper"), default="small")
    p.add_argument("--frames", type=int, default=256, help="Number of images per split")
    args = p.parse_args(argv)
    if args.steps < 1 or args.frames < 1 or args.seed < 0:
        p.error("Use positive steps and frames and a nonnegative seed")
    torch.set_num_threads(1)
    training, held_out = (l4_frames(args.frames, seed) for seed in (args.seed, args.seed+10000))
    images, heights = (torch.cat(pair) for pair in zip(training, held_out))
    relief = spatial_tof.relief_grid(held_out[0])
    geometry = occupancy(relief-.020, held_out[1][:, 54:] > .0125)
    geometry["precision"] = geometry.pop("precision_at_05")
    geometry["recall"] = geometry.pop("recall_at_05")
    print(json.dumps(dict(kind="single_frame_probe", **vars(args), geometry_20mm=geometry)), flush=True)
    for variant in ("v3", "decoder_lr_only", "v4"):
        result = fit(images, heights, args.frames, args.steps, variant, args.seed, args.profile)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
