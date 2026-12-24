"""Export a CPU-loadable T1 precision-walk policy for T1Controller, Play and evaluation.

    python -m forget_me_not.t1.precision_export runs/t1_lab31_precision-walk-v3/latest.pt --out actor.pt

Load the exported checkpoint for inference only. It omits the optimizer,
critic, episode state, occupancy and clearance heads, and simulation labels.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .depth import camera_pose
from .inference import T1Controller
from .precision_terrain import LEVELS, V3_LEVELS


def export(checkpoint, out):
    """Read a single training snapshot and publish a new file only after a strict reload."""
    checkpoint, out = Path(checkpoint), Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new output file: {out}")
    # Keep one open descriptor if the trainer atomically replaces latest.pt.
    with checkpoint.open("rb") as stream:
        ckpt = torch.load(stream, map_location="meta", weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
            raise ValueError("Expected a T1 checkpoint containing a model state dictionary")
        env, training = ckpt.get("env", {}), ckpt.get("training", {})
        level = (ckpt.get("curriculum") or {}).get("level")
        levels = V3_LEVELS if env.get("walk_reward_v3") else LEVELS
        if (not env.get("precision_walk") or not training.get("fmn_toys")
                or env.get("command_mode") != "waypoint" or env.get("camera") != "tof_v25"
                or type(level) is not int or level not in levels):
            raise ValueError("Expected a precision walk FMN checkpoint with V25 and a valid course level")
        mount, pitch = camera_pose("tof_v25", env.get("mount"), env.get("pitch_deg"))
        stream.seek(0)
        controller = T1Controller.from_checkpoint(stream)
    weights = controller.policy.state_dict()
    for key, tensor in weights.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite deployment weights: {key}")
    keep = ("precision_walk", "walk_reward_v2", "walk_reward_v3", "walk_reward_v4", "walk_reward_v7",
            "camera", "command_mode", "frequency", "duty", "speed", "adaptive_speed", "waypoint_forward_cap",
            "stable")
    config = {key: env[key] for key in keep if key in env}
    config.update(mount=mount, pitch_deg=pitch)
    spatial = controller.policy.spatial_toys
    payload = dict(deployment="t1_precision_spatial_v1" if spatial else "t1_precision_actor_v1",
                   model=weights, profile=controller.policy.profile,
                   env=config, curriculum=dict(level=level), iteration=ckpt.get("iteration"),
                   training=dict(fmn_toys=True, precision_walk=True, spatial_toys=spatial,
                                 lab_tof="enhanced" if controller.enhanced_tof else "v25"))
    if controller.policy.foothold_memory:
        payload["deployment"] = "t1_precision_foothold_v1"
        payload["training"]["foothold_memory"] = True
    if controller.policy.collision_probability:
        from .collision_risk import COLLISION_METADATA
        payload["deployment"] = "t1_precision_collision_v1"
        payload["training"].update(COLLISION_METADATA)
    if training.get("dynamic_footholds"):
        payload["deployment"] = "t1_precision_dynamic_v1"
        payload["training"]["dynamic_footholds"] = True
    if controller.policy.risk_warmup:
        payload["deployment"] = "t1_precision_warmup_v1"
        payload["training"].update(risk_warmup=True, risk_alpha=controller.policy.risk_alpha, first_risk_version=1)
    if "toy_objective" in training:
        payload["training"]["toy_objective"] = training["toy_objective"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent) as tmp:
        torch.save(payload, tmp)
        tmp.seek(0)
        T1Controller.from_checkpoint(tmp)
        os.link(tmp.name, out)  # Atomic publication, including no-clobber on a concurrent export.
    return dict(output=str(out), level=level, iteration=payload["iteration"], bytes=out.stat().st_size)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New actor checkpoint path")
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    try:
        result = export(args.checkpoint, args.out)
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
