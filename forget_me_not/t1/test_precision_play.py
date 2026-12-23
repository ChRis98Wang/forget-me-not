"""Check the headless replay archive against the standalone CPU evaluation path."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import precision_eval as ev, precision_play as play
from .policy import T1Policy


class PrecisionPlayTest(unittest.TestCase):
    def test_invalid_options_do_not_start_a_trial(self):
        with TemporaryDirectory() as directory, redirect_stderr(StringIO()):
            path = Path(directory) / "output.npz"
            for key, value in (("--seed", "-1"), ("--directions", "nan"),
                               ("--distance", ".19"), ("--distance", "2.61"), ("--level", "3")):
                with self.subTest(key=key, value=value), self.assertRaises(SystemExit) as err:
                    play.main(["missing.pt", "--data", str(path), key, value])
                self.assertEqual(err.exception.code, 2)
                self.assertFalse(path.exists())

    def checkpoint(self):
        import warp as wp
        key = "log_level" if hasattr(wp, "LOG_WARNING") else "quiet"
        self.addCleanup(setattr, wp.config, key, getattr(wp.config, key))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "policy.pt"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = T1Policy("small", "waypoint", "tof_v25")
            model.enable_fmn_toys(precision_walk=True)
        env = dict(terrain="toys", precision_walk=True, camera="tof_v25", command_mode="waypoint",
                   frequency=1.65, duty=.60, adaptive_speed=True, waypoint_forward_cap=1.)
        torch.save(dict(env=env, profile="small", training=dict(fmn_toys=True, lab_tof="enhanced"),
                        model=model.state_dict(), curriculum=dict(level=4)), path)
        return path

    def record(self, path, seed, *directions):
        out = path.with_suffix(".npz")
        with redirect_stdout(StringIO()), patch.object(ev.mujoco, "Renderer",
                                                      side_effect=AssertionError("Data mode requires no GL")):
            play.main([str(path), "--data", str(out), "--directions", *map(str, directions),
                       "--distance", ".2", "--dr-preset", "off", "--seed", str(seed)])
        return np.load(out, allow_pickle=False)

    @unittest.skipUnless(find_spec("warp"), "Requires optional Warp CPU")
    def test_paired_trajectories_and_camera_match_evaluator(self):
        path = self.checkpoint()
        commands, positions, goals, frames, stamps, targets = [], [], [], [], [], []
        step, encode = ev.T1Controller.step, ev.waypoint.encode

        def observe(controller, **inputs):
            commands.append(inputs["command"].copy())
            if "depth_m" in inputs:
                frames.append(inputs["depth_m"].copy())
                stamps.append(inputs["depth_time_s"])
            issued = step(controller, **inputs)
            targets.append(issued.copy())
            return issued

        def locate(xp, xy, yaw, goal, *args):
            # With physical DR off, this is the undelayed pose used to form the command.
            positions.append(xy.copy())
            goals.append(goal.copy())
            return encode(xp, xy, yaw, goal, *args)

        with self.record(path, 42, 0, 90) as data:
            controller = ev.T1Controller.from_checkpoint(path)
            with patch.object(ev.T1Controller, "step", observe), patch.object(ev.waypoint, "encode", locate):
                lengths = [ev.trial(controller, 42, 4, "off", direction, .2)["steps"]
                           for direction in (0, 90)]
            ticks = np.concatenate([np.arange(n) for n in lengths])
            fresh = ticks % 5 == 0
            index = np.cumsum(fresh) - 1
            np.testing.assert_array_equal(data["trial"], np.repeat([0, 1], lengths))
            np.testing.assert_allclose(data["time_s"], ticks * .02, atol=1.e-7)
            np.testing.assert_allclose(data["waypoint"], commands, atol=1.e-6)
            np.testing.assert_array_equal(data["target_rad"], targets)
            np.testing.assert_allclose(data["goal_xy"], goals, atol=1.e-6)
            np.testing.assert_allclose(data["base_xy"], positions, atol=1.e-6)
            np.testing.assert_array_equal(data["frame_index"], index)
            np.testing.assert_allclose(data["depth_time_s"], stamps, atol=1.e-7)
            np.testing.assert_array_equal(data["depth_m"], frames)
            raw = data["raw_m"]
            self.assertEqual(raw.shape, (len(frames), 190, 288))
            self.assertEqual(data["depth_m"].shape, (len(frames), 42, 72))
            self.assertTrue(((raw >= .25) & (raw <= 6.)).all())
            # Same spawn and sensor draw in both sectors, with a distinct first frame per trial.
            np.testing.assert_array_equal(raw[0], raw[index[lengths[0]]])
            reduced = ev.lab_tof.reduce_depth(torch.from_numpy(raw))
            torch.testing.assert_close(reduced, torch.from_numpy(data["depth_m"]), rtol=0, atol=1.e-6)

    @unittest.skipUnless(find_spec("warp"), "Requires optional Warp CPU")
    def test_frozen_exposure_holds_raw_and_policy_images_together(self):
        # V25 seed 32 freezes its second exposure at full visual randomization.
        with self.record(self.checkpoint(), 32, 0) as data:
            frozen = data["frozen"]
            self.assertEqual(frozen.dtype, np.dtype(bool))
            self.assertEqual(frozen.shape, (len(data["depth_m"]),))
            np.testing.assert_array_equal(frozen[:2], [False, True])
            for key in ("raw_m", "depth_m"):
                images = data[key]
                np.testing.assert_array_equal(images[1:][frozen[1:]], images[:-1][frozen[1:]])
