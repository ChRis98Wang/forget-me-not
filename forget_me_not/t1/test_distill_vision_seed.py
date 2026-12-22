"""ToF randomization across Toy layouts and old student checkpoints."""
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import distill


class VisionSeedTest(unittest.TestCase):
    def test_new_and_resumed_configs(self):
        args = distill.options(["--toy-root", ".", "--teacher", "teacher.pt"])
        self.assertEqual(distill._vision_seed_mode(args, {}), "layout")
        args.resume = Path("latest.pt")
        self.assertEqual(distill._vision_seed_mode(args, {}), "legacy")
        for mode in ("layout", "legacy"):
            self.assertEqual(distill._vision_seed_mode(args, {"vision_seed_mode": mode}), mode)
        args.vision_seed_mode = "layout"
        with self.assertRaisesRegex(ValueError, "on resume"):
            distill._vision_seed_mode(args, {})

    @unittest.skipUnless(importlib.util.find_spec("warp"), "optional Warp runtime missing")
    def test_adjacent_layouts_and_prefix(self):
        from .distill_rollout import Stream
        from .vision_dr import V25_RAMP_STEPS

        def first(seed, n=256, mode="layout"):
            legs = SimpleNamespace(task=SimpleNamespace(toys=[]))
            env = SimpleNamespace(legs=legs, num_envs=n, device="cpu")
            model = SimpleNamespace(initial=lambda count: None, home=torch.zeros(12))
            stream = Stream(env, None, model, seed, "v25", demo_fraction=.125, vision_seed_mode=mode)
            params = stream.camera.visual.reset(np.ones(n, bool), V25_RAMP_STEPS)
            return params, stream.demo

        a, demos = first(31517)
        b, _ = first(31518)
        prefix, _ = first(31517, n=8)
        self.assertFalse(set(a["key"]) & set(b["key"]))
        old, old_demos = first(31517, mode="legacy")
        following, _ = first(31518, mode="legacy")
        torch.testing.assert_close(demos, old_demos)
        for name in a:
            np.testing.assert_array_equal(prefix[name], a[name][:8])
            # Reproduce the old off-by-one overlap across all calibration fields.
            np.testing.assert_array_equal(old[name][1:], following[name][:-1])

    def test_student_evaluation_uses_saved_mode_or_explicit_override(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            env = Mock()
            env.fault_stats.return_value = {}
            scene = Mock(return_value=env)
            stream = Mock()
            stream.return_value.evaluate.return_value = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
            modules = {"forget_me_not.t1.distill_env": SimpleNamespace(scene=scene),
                       "forget_me_not.t1.distill_rollout": SimpleNamespace(Stream=stream, report=lambda x: dict(
                           faults=0, clean_goals=1, gentle_goals=1, goals=1, events_per_episode=0, mean_peak_n=0))}
            for saved, flags, expected, shapes in (
                    ({}, [], "legacy", "classic"),
                    ({"vision_seed_mode": "layout", "toy_shapes": "rich"}, [], "layout", "rich"),
                    ({}, ["--vision-seed-mode", "layout", "--toy-shapes", "rich"], "layout", "rich")):
                args = distill.options(["--toy-root", ".", "--eval-student", "demo.pt", "--device", "cpu",
                                        "--layouts", "1", "--out", tmp, *flags])
                ck = dict(iteration=1, sha256="test", config=saved, frequency=.86)
                with patch.dict(sys.modules, modules), patch.object(distill, "_model_limits"), \
                        patch.object(distill, "_close"), patch.object(distill, "read_student", return_value=(Mock(), ck)):
                    distill.evaluate(args)
                self.assertEqual(scene.call_args.args[1], args.seed)
                self.assertEqual(scene.call_args.args[0].toy_shapes, shapes)
                self.assertEqual(stream.call_args.kwargs["vision_seed_mode"], expected)
                report = json.loads((args.out / "evaluation.json").read_text())
                self.assertEqual(report["vision_seed_mode"], expected)
                self.assertEqual(report["toy_shapes"], shapes)
