"""Paired same-state diagnostics and occupancy evaluation."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import precision_audit as audit, precision_export
from .policy import T1Policy


class PrecisionAudit(unittest.TestCase):
    def test_average_precision_handles_ties_and_threshold_collapse(self):
        y = [1, 0, 1, 0]
        tied = audit.occupancy([-1.]*4, y)
        self.assertEqual(tied["average_precision"], tied["positive_rate"])
        self.assertIsNone(tied["precision_at_05"])
        self.assertEqual(tied["recall_at_05"], 0.)
        ranked = audit.occupancy([-.1, -2., -.3, -.7], y)
        self.assertEqual((ranked["average_precision"], ranked["pred_rate"]), (1., 0.))
        mixed = audit.occupancy([2., 1., -1., -2.], y)
        self.assertAlmostEqual(mixed["average_precision"], (1.+2./3.)/2.)
        self.assertEqual(mixed["precision_at_05"], .5)
        self.assertIsNone(audit.occupancy([0.], [False])["average_precision"])

    def test_current_pose_periodic_front_labels(self):
        # A toy 55 cm ahead, across the seam, centered in the first front row.
        boxes = np.array([[-3.6, .0, .015, .02, .03]])
        for z in (.31, .45):
            y = audit.front_labels(boxes, np.array([3.65, .0, z]), 0.)
            self.assertEqual(np.flatnonzero(y).tolist(), [4])
        self.assertFalse(audit.front_labels(boxes, np.array([3.65, .0, .37]), np.pi).any())

    @unittest.skipUnless(find_spec("warp"), "Requires Warp CPU")
    def test_same_observations_independent_memory_and_export(self):
        import warp as wp
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        key = "log_level" if hasattr(wp, "LOG_WARNING") else "quiet"
        self.addCleanup(setattr, wp.config, key, getattr(wp.config, key))
        with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = T1Policy("small", "waypoint", "tof_v25")
            model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
            env = dict(precision_walk=True, camera="tof_v25", command_mode="waypoint",
                       frequency=1.65, duty=.60, adaptive_speed=True, waypoint_forward_cap=1.,
                       walk_reward_v3=True, dr_preset="deploy")
            train = dict(fmn_toys=True, lab_tof="enhanced", toy_objective="omni_footprint_v3")
            path = Path(folder)/"latest.pt"
            out = path.with_name("actor.pt")
            torch.save(dict(env=env, profile="small", training=train, model=model.state_dict(),
                            curriculum=dict(level=0), iteration=42), path)
            precision_export.export(path, out)
            calls, act = [], T1Policy.act

            def observed(policy, p, cmd, depth, fresh, memory, **kw):
                calls.append((p, cmd, depth, fresh.item(), memory.count_nonzero().item()))
                return act(policy, p, cmd, depth, fresh, memory, **kw)

            def run(src):
                log = StringIO()
                with redirect_stdout(log):
                    audit.main([str(src), "--seeds", "2", "--steps", "7", "--level", "4"])
                return [json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")]

            with patch.object(T1Policy, "act", observed):
                cfg, row = run(path)
            self.assertEqual((cfg["iteration"], cfg["saved_level"], cfg["level"], cfg["localization"]),
                             (42, 0, 4, "uwb"))
            self.assertEqual((row["steps"], row["fresh_frames"], row["front"]["cells"]), (14, 4, 108))
            self.assertEqual(len(calls), 28)
            for i, (real, shadow) in enumerate(zip(calls[::2], calls[1::2])):
                for j in (0, 1):
                    torch.testing.assert_close(real[j], shadow[j], atol=0., rtol=0.)
                self.assertTrue((shadow[2] == audit.ev.depth.FAR).all())
                self.assertEqual(real[3], shadow[3])
                self.assertEqual(real[4] == 0, i % 7 == 0)
                self.assertEqual(shadow[4] == 0, i % 7 == 0)
            self.assertGreater(row["target_rms_delta_rad"], 0.)
            cfg, exported = run(out)
            self.assertTrue(cfg["exported"])
            self.assertIsNone(exported["front"])
            self.assertEqual(exported["target_rms_delta_rad"], row["target_rms_delta_rad"])

            # A widened sensor hold must not shift the TXL readout offset.
            model.enable_spatial_toys(preserve=True)
            train["spatial_toys"] = True
            torch.save(dict(env=env, profile="small", training=train, model=model.state_dict(),
                            curriculum=dict(level=0), iteration=43), path)
            cfg, spatial = run(path)
            self.assertTrue(cfg["spatial_toys"])
            self.assertEqual(row["front"]["cells"], spatial["front"]["cells"])
            self.assertAlmostEqual(row["target_rms_delta_rad"], spatial["target_rms_delta_rad"], places=5)
