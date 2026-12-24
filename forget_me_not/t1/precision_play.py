"""Replay a precision-walk checkpoint with synchronized waypoint and ToF diagnostics.

Each direction is an independent, paired trial of precision_eval.trial. No robot
I/O. With a display, default to a live window. Pass --video for headless MP4 or
--data alone for the original metric arrays without creating an OpenGL context.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from . import gait, precision_eval as ev


TRACK_FIELDS = ("query_centres_xy_m", "wheel_path_xy_m", "wheel_track_scores", "wheel_sweep_probability")


def _track_metadata(metadata, offsets):
    frame = "base heading at query_time_s, +X forward and +Y left"
    for key in ("foothold_scores", "risk_probability", "risk_memory"):
        if key not in metadata:
            continue
        spec = metadata[key]
        spec["nominal_anchors_xy_m"] = spec.pop("anchors_xy_m")
        spec.update(centres_key="query_centres_xy_m", frame=frame)
    metadata["query_time_s"] = dict(axes=["frame_index"], source="first control tick using this frame")
    metadata["query_base_xy_m"] = dict(axes=["frame_index", "xy"], source="pre-action simulator pose for display")
    metadata["query_base_yaw_rad"] = dict(axes=["frame_index"], source="pre-action simulator yaw for display")
    metadata["query_centres_xy_m"] = dict(axes=["frame_index", "leg", "xy"], frame=frame, legs=gait.LEGS,
                                           source="held_actor_query", rear_time_ms=150)
    path = dict(legs=gait.LEGS[2:], time_ms=[0, 50, 100, 150, 200], frame=frame)
    metadata["wheel_path_xy_m"] = dict(path, axes=["frame_index", "leg", "time", "xy"],
                                       source="predicted passive wheel centres")
    shifts = dict(final_dy_m=offsets, interpolation="linear from zero at t=0 to final_dy_m at 200 ms")
    metadata["wheel_track_scores"] = dict(path, **shifts, axes=["frame_index", "leg", "dy", "time"],
                                          source="held_actor_memory", range=[-1., 1.], zero="unknown",
                                          negative="risk", positive="observed support")
    metadata["wheel_sweep_probability"] = dict(
        **shifts, axes=["frame_index", "leg", "dy"], frame=frame, legs=gait.LEGS[2:],
        horizon_s=.2, target="P(minimum swept planar wheel clearance < 0.01 m)",
        source="held_actor_prediction", range=[0., 1.], calibrated=False)


@contextmanager
def pipe(executable, args, fps, *, risk_panel=False, track_panel=False):
    """Stream packed RGB frames without buffering the entire rollout."""
    from .precision_view import frame_size
    width, height = frame_size(risk_panel, track_panel)
    cmd = [executable, "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0", *args]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def send(rgb):
            try:
                proc.stdin.write(rgb)
            except BrokenPipeError:
                if executable == "ffplay" and proc.wait() == 0:
                    return False  # User closed the window. Keep other outputs going.
                raise RuntimeError(f"{executable} stopped while receiving frames.") from None
            return True

        yield send
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"{executable} failed. Check the display, codec and output path.")


class WindowClosed(Exception):
    """Stop a live-only trial as soon as its viewer closes."""


class Recorder:
    """Join sparse camera exposures to the control clock by integer index."""

    def __init__(self, args, sinks):
        self.args, self.sinks = args, sinks
        self.rows = defaultdict(list)
        self.canvas = None
        self.index = -1
        self.pending = None
        self.relief = self.footholds = self.risk = self.risk_memory = self.contact = None
        self.tracks = None

    def exposure(self, raw, reduced, held):
        # Stage the exposure. A rejected timestamp must not advance any of
        # the depth, foothold or risk arrays past the controller's last frame.
        frozen = held is not None and bool(held.item())
        previous = getattr(self.controller, "depth_time_s", None)
        self.pending = (None if frozen else raw[0].numpy().copy(), reduced[0].numpy().copy(), previous)

    def tick(self, env, goal, heading, cmd, issued, stamp, *, uwb_fix=None, returning=None):
        now = env.steps * gait.DT
        d = env.data
        base = d.qpos[:2].copy()
        rotation = d.xmat[env._base].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        fresh = self.pending is not None and stamp != self.pending[2]
        if fresh:
            raw, self.depth, _ = self.pending
            self.frozen = raw is None
            if not self.frozen:
                self.raw = raw
                self.source_time = stamp
            self.index += 1
            if self.controller.policy.spatial_toys:
                # Read exactly what was held for this action, not a second
                # reconstruction or the simulator's ground-truth heights.
                self.relief = self.controller.memory[0, -27:].cpu().numpy().reshape(3, 9) * .04
                if self.args.data:
                    self.rows["front_relief_m"].append(self.relief)
            if self.controller.policy.foothold_memory:
                held = self.controller.policy.held_footholds(self.controller.memory)
                self.footholds = held[0].detach().cpu().numpy().copy()
                if self.args.data:
                    self.rows["foothold_scores"].append(self.footholds)
            if getattr(self.controller.policy, "collision_probability", False):
                # Read the actor's cached forecasts at this
                # decision, before any new environment step or slot change.
                policy, state = self.controller.policy, self.controller.memory
                self.risk = policy.held_risk(state)[0].detach().cpu().numpy().copy()
                if not getattr(policy, "risk_warmup", False):
                    self.risk_memory = policy.held_risk_memory(state)[0].detach().cpu().numpy().copy()
                self.contact = policy.held_contact_risk(state)[0].detach().cpu().numpy().copy()
                if self.args.data:
                    self.rows["risk_probability"].append(self.risk)
                    if getattr(policy, "risk_warmup", False):
                        first = policy.held_first_risk(state)[0].detach().cpu().numpy().copy()
                        self.rows["first_risk_probability"].append(first)
                    if self.risk_memory is not None:
                        self.rows["risk_memory"].append(self.risk_memory)
                    self.rows["contact_probability"].append(self.contact)
                if getattr(policy, "dynamic_footholds", False):
                    # Save the decision pose once. Held frames keep their original world locations.
                    self.tracks = dict(query_time_s=now, query_base_xy_m=base, query_base_yaw_rad=yaw)
                    for name, value in zip(TRACK_FIELDS, policy.held_tracks(state), strict=True):
                        self.tracks[name] = value[0].detach().cpu().numpy().copy()
                    if self.args.data:
                        for name, value in self.tracks.items():
                            self.rows[name].append(value)
            if self.args.data:
                for name, value in dict(raw_m=self.raw, depth_m=self.depth, depth_time_s=stamp,
                                        source_time_s=self.source_time, frozen=self.frozen).items():
                    self.rows[name].append(value)
        self.pending = None
        if self.args.data:
            sample = dict(trial=self.trial, time_s=now, waypoint=cmd.copy(), frame_index=self.index,
                          base_xy=base, base_yaw=yaw,
                          goal_xy=goal.copy(), goal_yaw=heading, target_rad=issued.copy(),
                          toy_events=env.toy_count, peak_n=env.toy_peak)
            if returning is not None:
                sample["returning"] = returning
            if uwb_fix is not None:
                pose, age, error = uwb_fix
                sample.update(uwb_xy=pose[:2].copy(), heading_estimate=pose[2], uwb_time_s=round((now-age)/gait.DT)*gait.DT,
                              uwb_age_ms=age*1000, uwb_error_mm=error*1000)
            for name, value in sample.items():
                self.rows[name].append(value)
        if self.sinks and env.steps % (50 // self.args.fps) == 0:
            if self.canvas is None:
                from .precision_view import Canvas
                self.canvas = Canvas(env.model, foothold_panel=self.footholds is not None)
            rgb = self.canvas.draw(env, self.args, self.trial, goal, heading, cmd, self.raw, self.depth,
                                   now, stamp, self.source_time, fresh, self.frozen, uwb_fix, self.relief,
                                   returning, self.footholds, self.risk, self.risk_memory, self.contact, self.tracks)
            self.sinks = [send for send in self.sinks if send(rgb)]
            if not self.sinks and not self.args.data:
                raise WindowClosed

    def run(self, controller, config):
        self.controller = controller
        args = self.args
        results = []
        for self.trial, direction in enumerate(args.directions):
            try:
                row = ev.trial(controller, args.seed, args.level, args.dr_preset, direction,
                               args.distance, config.get("mount"), config.get("pitch_deg"), observer=self,
                               localization=args.localization, round_trip=args.round_trip)
                results.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
            except WindowClosed:
                return
            finally:
                if self.canvas is not None:
                    self.canvas.close()
                    self.canvas = None
        if args.data:
            metadata = dict(level=args.level, seed=args.seed, dr_preset=args.dr_preset,
                            checkpoint=args.checkpoint.name, iteration=args.iteration, trials=results,
                            enhanced=controller.enhanced_tof, step_s=gait.DT, localization=args.localization,
                            round_trip=args.round_trip)
            if controller.policy.spatial_toys:
                metadata["front_relief_m"] = dict(x_edges=[.4, .7, 1., 1.3], y_min=-.54, y_step=.12,
                                                 source="held_tof", unavailable=0.)
            if controller.policy.foothold_memory:
                from .foothold_memory import ANCHORS
                offsets = [i * .02 for i in range(-3, 4)]
                metadata["foothold_scores"] = dict(
                    source="held_actor_memory", axes=["frame_index", "leg", "dx", "dy"],
                    legs=gait.LEGS, anchors_xy_m=ANCHORS, dx_m=offsets, dy_m=offsets,
                    frame="body heading, +X forward and +Y left", range=[-1., 1.],
                    negative="risk", zero="unknown", positive="observed support")
                if getattr(controller.policy, "collision_probability", False):
                    from .collision_risk import COLLISION_METADATA
                    grid = dict(axes=["frame_index", "leg", "dx", "dy", "channel"],
                                legs=gait.LEGS, anchors_xy_m=ANCHORS, dx_m=offsets, dy_m=offsets,
                                frame="body heading, +X forward and +Y left", range=[0., 1.],
                                channels=["P(planar clearance <= 0 m)", "P(planar clearance < 0.01 m)"],
                                target="candidate footprint vs toy geometry", display_channel=0)
                    metadata["risk_probability"] = dict(grid, source="held_actor_prediction")
                    if getattr(controller.policy, "risk_warmup", False):
                        metadata.update(risk_warmup=True, risk_alpha=controller.policy.risk_alpha)
                        metadata["risk_probability"]["display_channel"] = [0, 1]
                        metadata["first_risk_probability"] = dict(
                            axes=["frame_index", "bin"], source="held_actor_prediction", range=[0., 1.],
                            bins=["--", "-+", "+-", "++"], signs="FL, FR hip roll PPO innovations before clipping",
                            target="first whole-robot toy hit by min(horizon, segment end)", calibrated=False,
                            validity="only at segment starts or on still collision-free segments",
                            assignment="training-only stochastic policy; deterministic play selects no bin",
                            horizon_ticks=COLLISION_METADATA["contact_horizon_ticks"])
                    else:
                        metadata["risk_memory"] = dict(grid, source="aligned_prior_slots", unknown=-1.)
                    metadata["contact_probability"] = dict(
                        axes=["frame_index", "leg"], legs=gait.LEGS, range=[0., 1.],
                        source="held_actor_prediction", target="any sole or wheel contact with a toy",
                        horizon_ticks=COLLISION_METADATA["contact_horizon_ticks"],
                        horizon_s=COLLISION_METADATA["contact_horizon_ticks"] * gait.DT,
                        forecast_origin="first control tick using this frame",
                        force_test=">", threshold_n=COLLISION_METADATA["contact_threshold_n"],
                        calibrated=False)
                    if getattr(controller.policy, "dynamic_footholds", False):
                        _track_metadata(metadata, offsets)
            if args.localization == "uwb":
                metadata["uwb"] = ev.uwb.profile()
            with args.data.open("xb") as stream:
                np.savez_compressed(stream, **self.rows, metadata=json.dumps(metadata, allow_nan=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, nargs="?",
                   default=Path("runs/t1_lab31_precision-walk-v2/latest.pt"))
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--level", type=int, choices=ev.V3_LEVELS)
    p.add_argument("--localization", choices=("auto", "uwb", "ideal"), default="auto",
                   help="Default to checkpoint localization, with ideal pose for --dr-preset off")
    p.add_argument("--directions", type=float, nargs="+", default=[0.],
                   help="Independent bearings in degrees, positive left. Example: 0 90 180 -90")
    p.add_argument("--round-trip", action="store_true",
                   help="Return to the start in one continuous trial, minimum distance 0.5 m")
    p.add_argument("--distance", type=float, default=1.5, help="Goal distance in metres [0.2, 2.6]")
    p.add_argument("--dr-preset", choices=ev.domain.PRESETS, default="deploy",
                   help="Physics and localization DR. V25 camera DR remains active.")
    p.add_argument("--fps", type=int, choices=(10, 25, 50), default=25, help="Display and recording rate only")
    p.add_argument("--live", action="store_true", help="Show an ffplay window even when exporting")
    p.add_argument("--video", type=Path, help="Write a new H.264 MP4 with the same overlays")
    p.add_argument("--data", type=Path, help="Write synchronized numeric data to a new NPZ")
    args = p.parse_args(argv)
    if args.seed < 0 or not all(map(math.isfinite, args.directions)) or not .2 <= args.distance <= 2.6:
        p.error("Expected a nonnegative seed, finite directions and distance in [0.2, 2.6] m")
    if args.round_trip and args.distance < .5:
        p.error("Round-trip distance must be at least 0.5 m")
    if not (args.live or args.video or args.data):
        if os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
            args.live = True
        else:
            args.video = Path("play.mp4")
            print("No display. Writing play.mp4")
    for path, suffix in ((args.video, ".mp4"), (args.data, ".npz")):
        if path and (path.suffix.lower() != suffix or path.exists()):
            p.error(f"Choose a new {suffix} file: {path}")
    if not args.checkpoint.is_file():
        p.error(f"Missing precision-walk checkpoint: {args.checkpoint}")
    for needed, tool in ((args.live, "ffplay"), (args.video, "ffmpeg")):
        if needed and not shutil.which(tool):
            p.error(f"{tool} is required for this output. --data alone needs neither ffmpeg nor ffplay.")
    torch.set_num_threads(1)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="meta")
    config = ckpt["env"]
    args.iteration = ckpt.get("iteration")
    if args.level is None:
        args.level = (ckpt.get("curriculum") or {}).get("level")
    levels = ev.V3_LEVELS if config.get("walk_reward_v3") else ev.LEVELS
    if not config.get("precision_walk") or config.get("camera") != "tof_v25" or args.level not in levels:
        p.error("Expected V25 precision walk with L4..9 or V3-V8 with L0..9")
    args.localization = ev.localization_mode(args.localization, config, args.dr_preset)
    controller = ev.T1Controller.from_checkpoint(args.checkpoint)
    if controller.policy.risk_warmup:
        args.risk_alpha = controller.policy.risk_alpha
    for path in (args.video, args.data):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        sinks = []
        panels = dict(risk_panel=getattr(controller.policy, "collision_probability", False),
                      track_panel=getattr(controller.policy, "dynamic_footholds", False))
        if args.video:
            options = ["-n", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.video.resolve())]
            sinks.append(stack.enter_context(pipe("ffmpeg", options, args.fps, **panels)))
        if args.live:
            options = ["-autoexit", "-window_title", "T1 | Waypoint + ToF"]
            sinks.append(stack.enter_context(pipe("ffplay", options, args.fps, **panels)))
        Recorder(args, sinks).run(controller, config)


if __name__ == "__main__":
    main()
