"""Per-contact aggregation and fixed-level evaluation of T1 precision stones."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import evaluate
from .policy import T1Policy


def _report(*args):
    output = StringIO()
    with redirect_stdout(output):
        evaluate.main([*args, "--episodes", "1"])
    return json.loads(output.getvalue())


class PrecisionEvalTests(unittest.TestCase):
    def test_reference_full_episode(self):
        report = _report("--reference", "--precision-level", "20")
        self.assertEqual(report["env"]["terrain"], "stones")
        self.assertEqual(report["env"]["precision_level"], 20)
        self.assertEqual(report["env"]["difficulty"], 1.)
        row = report["episodes"][0]
        self.assertGreaterEqual(row["support_cost"], 0.)
        for foot in ("front", "rear"):
            self.assertLessEqual(row[f"{foot}_fits"], row[f"{foot}_landings"])
            for field in ("fits", "landings", "fit_rate"):
                key = f"{foot}_{field}"
                self.assertEqual(row[key], report["summary"][key])

    def test_pool_landings_including_terminal_tick(self):
        class TwoTicks:
            max_steps = 2
            precision_level = 20

            def reset(self):
                self.steps = 0
                self.obs = dict(command=np.zeros(3), velocity=np.zeros(3), pose=np.zeros(4))
                return self.obs

            def step(self, action):
                self.steps += 1
                info = dict(gait_match=1., fall=False, success=True, outside=False,
                            front_landings=1, front_fits=int(self.steps == 2),
                            rear_landings=0, rear_fits=0, support_cost=.125)
                return self.obs, 0., self.steps == 2, False, info

        row = evaluate.episode(TwoTicks(), None)
        self.assertEqual(row["front_fit_rate"], .5)
        self.assertEqual(row["support_cost"], .25)
        self.assertIsNone(row["rear_fit_rate"])
        other = dict(row, front_landings=1, front_fits=1, front_fit_rate=1.)
        summary = evaluate.summarize([row, other])
        self.assertEqual(summary["front_landings"], 3)
        self.assertEqual(summary["front_fits"], 2)
        self.assertAlmostEqual(summary["front_fit_rate"], 2 / 3)
        self.assertIsNone(summary["rear_fit_rate"])

    def test_checkpoint_overrides(self):
        # Exercise checkpoint loading and real MuJoCo steps without full policy rollouts.
        step = evaluate.T1Env.step

        def truncate(env, action):
            env.max_steps = 1
            return step(env, action)

        with tempfile.TemporaryDirectory() as folder, patch.object(evaluate.T1Env, "step", truncate):
            path = Path(folder) / "test.pt"
            cfg = dict(terrain="stones", precision_level=16, difficulty=1., stable=True)
            torch.save(dict(env=cfg, profile="small", model=T1Policy().state_dict()), path)
            args = ("--checkpoint", str(path))
            self.assertEqual(_report(*args)["env"]["precision_level"], 16)
            self.assertEqual(_report(*args, "--precision-level", "10")["env"]["precision_level"], 10)
            for override, terrain in [(("--terrain", "flat"), "flat"), (("--difficulty", "0"), "stones")]:
                report = _report(*args, *override)
                self.assertEqual(report["env"]["terrain"], terrain)
                self.assertNotIn("precision_level", report["env"])
                self.assertNotIn("front_fit_rate", report["summary"])
                self.assertNotIn("rear_landings", report["episodes"][0])

    def test_invalid_overrides(self):
        for args in (["9"], ["21"], ["10", "--terrain", "flat"], ["20", "--difficulty", "1"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                evaluate.main(["--reference", "--precision-level", *args])
            self.assertEqual(error.exception.code, 2)
