"""CPU-only paired ToF diagnostic on the normal actor's simulated trajectory.

The shadow controller sees the same command and measured proprioception,
including the executed previous residual. It has independent recurrent state
and receives only no-return depth. Its targets never drive the simulation.
The occupancy probe scores current-pose labels, matching training at delivery.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import precision_eval as ev
from .toy_map import toy_heights


def occupancy(logits, target):
    """Micro-average 27 front cells. Integrate PR at distinct scores to respect ties."""
    score = np.asarray(logits).ravel()
    truth = np.asarray(target, dtype=bool).ravel()
    if not np.isfinite(score).all():
        raise FloatingPointError("Non-finite occupancy logits")
    pred = score > 0.  # Same strict probability > 0.5 as training.
    tp = int((pred & truth).sum())
    positives = int(truth.sum())
    ap = None
    if positives:
        order = np.argsort(-score)
        ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
        hits = truth[order].cumsum()[ends]
        ap = float(np.dot(np.diff(np.r_[0, hits]), hits / (ends + 1)) / positives)
    return dict(cells=len(score), positive_rate=float(truth.mean()), pred_rate=float(pred.mean()),
                precision_at_05=tp/int(pred.sum()) if pred.any() else None,
                recall_at_05=tp/positives if positives else None, average_precision=ap)


def front_labels(boxes, xyz, yaw):
    """Unwrap each box into the nearest copy of the periodic camera field."""
    local = boxes.copy()
    local[:, :2] += ev.PERIOD * np.rint((xyz[:2]-local[:, :2])/ev.PERIOD)
    # toy_heights gives surface Z directly. The +.4-base_z applied by
    # lab_task.observe cancels the same term subtracted in occupancy_loss.
    surface = toy_heights(np, xyz[None], np.asarray([yaw]), local[None])
    return surface[0, 54:] > .0125


class _EnoughSteps(Exception):
    pass


class Pair:
    def __init__(self, normal, shadow, head, steps):
        self.normal, self.shadow, self.head, self.steps = normal, shadow, head, steps
        self.deltas, self.logits, self.labels = [], [], []
        self.frames = 0

    def __getattr__(self, name):
        return getattr(self.normal, name)

    def reset(self):
        self.normal.reset()
        self.shadow.reset()
        self.boxes = None

    def step(self, **inputs):
        # Only one trajectory exists. Both actors observe its real last action.
        self.shadow.prev = self.normal.prev.copy()
        last = self.normal.depth_time_s
        issued = self.normal.step(**inputs)
        self.fresh = self.normal.depth_time_s != last
        if "depth_m" in inputs:
            inputs["depth_m"] = np.full_like(inputs["depth_m"], ev.depth.FAR)
        alt = self.shadow.step(**inputs)
        self.deltas.append(issued - alt)
        return issued

    def exposure(self, raw, reduced, held):
        pass  # Score only when a new timestamp was accepted by the controller.

    def tick(self, env, *args, **kwargs):
        if self.fresh:
            self.frames += 1
            if self.head is not None:
                if self.boxes is None:
                    ids = list(env._toys)
                    pos, half = env.model.geom_pos[ids], env.model.geom_size[ids]
                    self.boxes = np.column_stack((pos[:, :2], half[:, :2], pos[:, 2]+half[:, 2]))
                r = env.data.xmat[env._base].reshape(3, 3)
                yaw = math.atan2(r[1, 0], r[0, 0])
                self.labels.append(front_labels(self.boxes, env.data.qpos[:3], yaw))
                a = self.normal.policy.actor
                readout = self.normal.memory[:, a.cache_state_dim:a.cache_state_dim+a.memory_dim]
                logits = torch.nn.functional.linear(a._memory_features(readout), *self.head)
                self.logits.append(logits[0, 54:].numpy())
        if env.steps + 1 >= self.steps:
            raise _EnoughSteps

    def summary(self):
        delta = np.asarray(self.deltas)
        return dict(steps=len(delta), fresh_frames=self.frames,
                    target_rms_delta_rad=float(np.sqrt(np.mean(delta**2))),
                    target_max_delta_rad=float(np.abs(delta).max()),
                    front=occupancy(self.logits, self.labels) if self.logits else None)


def load(path, level, steps):
    # Pin one inode even when the trainer is atomically replacing latest.pt.
    with path.open("rb") as stream:
        ck = torch.load(stream, map_location="cpu", weights_only=True)
        env, training = ck["env"], ck.get("training", {})
        saved = (ck.get("curriculum") or {}).get("level")
        level = saved if level is None else level
        levels = ev.V3_LEVELS if env.get("walk_reward_v3") else ev.LEVELS
        if (not env.get("precision_walk") or env.get("camera") != "tof_v25" or level not in levels
                or env.get("command_mode") != "waypoint" or not training.get("fmn_toys")):
            raise ValueError("Expected a V25 precision-walk checkpoint and a valid level")
        exported = bool(ck.get("deployment"))
        head = None if exported else (ck["model"]["toy_occ.weight"], ck["model"]["toy_occ.bias"])
        info = dict(iteration=ck.get("iteration"), objective=training.get("toy_objective"),
                    saved_level=saved, level=level, exported=exported, has_occupancy_head=head is not None,
                    walk_reward_v2=env.get("walk_reward_v2"), walk_reward_v3=bool(env.get("walk_reward_v3")),
                    walk_reward_v4=bool(env.get("walk_reward_v4")),
                    foothold_memory=bool(training.get("foothold_memory")),
                    spatial_toys=bool(training.get("spatial_toys", env.get("spatial_toys", False))),
                    uwb_profile=training.get("uwb_profile"), training_dr=env.get("dr_preset"))
        if training.get("collision_probability"):
            from .collision_risk import COLLISION_METADATA
            info.update({key: training.get(key) for key in COLLISION_METADATA})
        if training.get("dynamic_footholds"):
            info.update(dynamic_footholds=True, walk_reward_v7=env["walk_reward_v7"])
        del ck
        stream.seek(0)
        normal = ev.T1Controller.from_checkpoint(stream)
        stream.seek(0)
        shadow = ev.T1Controller.from_checkpoint(stream)
    return Pair(normal, shadow, head, steps), info, env


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--steps", type=int, default=150, help="Control ticks per seed, capped at trial end")
    p.add_argument("--level", type=int, choices=ev.V3_LEVELS)
    p.add_argument("--direction", type=float, default=0., help="Goal bearing in degrees")
    p.add_argument("--dr-preset", choices=ev.domain.PRESETS, default="deploy")
    args = p.parse_args(argv)
    if args.seed < 0 or min(args.seeds, args.steps) < 1 or not math.isfinite(args.direction):
        p.error("Expected nonnegative seed, positive counts and a finite bearing")
    torch.set_num_threads(1)
    try:
        pair, info, env = load(args.checkpoint, args.level, args.steps)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        p.error(f"Cannot audit checkpoint: {exc}")
    mode = ev.localization_mode("auto", env, args.dr_preset)
    info.update(localization=mode, dr_preset=args.dr_preset, speed_cap_mps=pair.waypoint_forward_cap,
                seed=args.seed, seeds=args.seeds, steps_per_seed=args.steps, direction_deg=args.direction)
    print(json.dumps(dict(kind="config", **info), allow_nan=False), flush=True)
    import warp as wp
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    for seed in range(args.seed, args.seed+args.seeds):
        try:
            ev.trial(pair, seed, info["level"], args.dr_preset, args.direction, 1.5,
                     env.get("mount"), env.get("pitch_deg"), observer=pair, localization=mode)
        except _EnoughSteps:
            pass
    print(json.dumps(dict(kind="paired_audit", **pair.summary()), allow_nan=False))


if __name__ == "__main__":
    main()
