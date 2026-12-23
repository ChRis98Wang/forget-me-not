"""Native physics, delayed V25 and sector metrics for offline evaluation."""
from contextlib import redirect_stdout, redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import precision_eval as ev
from .policy import T1Policy


class PrecisionEvalTest(unittest.TestCase):
    def test_period_owners_and_seed(self):
        env, grid = ev._world(2027, 9, "deploy")
        again, same = ev._world(2027, 9, "deploy")
        torch.testing.assert_close(same, grid)
        np.testing.assert_array_equal(env.data.qpos, again.data.qpos)
        self.assertEqual(len(env._toys), int((grid[..., 4] > 0).sum()))
        self.assertLess(len(set(env._toys.values())), len(env._toys))
        self.assertGreater(len(set(env._toys.values())), 1200)
        xy = env.model.geom_pos[list(env._toys), :2]
        self.assertTrue(((xy >= -ev.PERIOD/2) & (xy < ev.PERIOD/2)).all())
        parts = grid[0].numpy()
        np.testing.assert_allclose(xy % ev.PERIOD, parts[parts[:, 4] > 0, :2], atol=1.e-6)
        self.assertTrue(4 <= int(env.dr_state["delay"][0]) <= 10)
        with self.assertRaises(ValueError):
            ev.trial(None, 0, 4, "off", 0, 2.61)

    def test_strict_counts(self):
        rows = [dict(direction_deg=90, result=result, clean_success=idx == 0,
                     path_m=idx, distance_m=idx*.1, peak_n=idx*25.)
                for idx, result in enumerate(("arrived", "arrived", "timeout", "fall", "outside"))]
        out = ev.summarize(rows)
        self.assertEqual((out["arrival_rate"], out["success_rate"]), (.4, .2))
        self.assertEqual((out["falls"], out["timeouts"], out["outside"], out["peak_n"]), (1, 1, 1, 100.))

    @unittest.skipUnless(find_spec("warp"), "Requires optional Warp CPU")
    def test_cli_uses_only_controller_inputs_paired_seeds_and_delayed_frames(self):
        import warp as wp
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        key = "log_level" if hasattr(wp, "LOG_WARNING") else "quiet"
        self.addCleanup(setattr, wp.config, key, getattr(wp.config, key))
        model = T1Policy("small", "waypoint", "tof_v25")
        model.enable_fmn_toys(precision_walk=True)
        cfg = dict(terrain="toys", precision_walk=True, camera="tof_v25", command_mode="waypoint",
                   frequency=1.65, duty=.60, adaptive_speed=True, waypoint_forward_cap=1.)
        ckpt = dict(env=cfg, profile="small", training=dict(fmn_toys=True, lab_tof="enhanced"),
                    model=model.state_dict(), curriculum=dict(level=4))
        starts = []
        original = ev.T1Controller.step

        def checked(controller, **kw):
            self.assertFalse(set(kw)-{"time_s", "command", "omega", "gravity", "q", "qd", "depth_m", "depth_time_s"})
            if kw["time_s"] == 0.:
                starts.append(kw)
            if "depth_m" in kw:
                self.assertEqual(kw["depth_m"].shape, (42, 72))
                self.assertLessEqual(.0399, kw["time_s"]-kw["depth_time_s"])
                self.assertLessEqual(kw["time_s"]-kw["depth_time_s"], .1201)
            return original(controller, **kw)

        log = StringIO()
        with TemporaryDirectory() as d, patch.object(ev.T1Controller, "step", checked), redirect_stdout(log):
            path = Path(d) / "toy.pt"
            torch.save(ckpt, path)
            ev.main([str(path), "--seeds", "1", "--directions", "90", "180", "--distance", ".2"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                ev.main([str(path), "--distance", "3"])
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([r["kind"] for r in rows], ["config", "trial", "sector", "trial", "sector"])
        self.assertEqual(rows[1]["seed"], rows[3]["seed"])
        self.assertEqual(len(starts), 2)
        for name in ("omega", "gravity", "q", "qd", "depth_m"):
            np.testing.assert_array_equal(starts[0][name], starts[1][name])
        for frame, xy in zip(starts, ((0., .2), (-.2, 0.))):
            np.testing.assert_allclose(frame["command"], [*xy, 0., 1., 3.], atol=.02)
