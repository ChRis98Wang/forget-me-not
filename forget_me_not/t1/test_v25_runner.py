"""V25 clocks, exposure history and continuation through PPO checkpoint boundaries."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import depth, evaluate, runner, vision_dr
from .env import T1Env
from .vector import VectorEnv


class V25ClockTests(unittest.TestCase):
    def test_six_tick_capture_and_reset(self):
        env = T1Env(terrain="stairs", command_mode="waypoint", vision_dr="v25", vision_steps=30_000)
        initial = env.reset()
        self.assertEqual(env.camera, "tof_v25")
        p = env.visual_state
        p["latency"][0] = 6
        poses = []
        for tick in range(11):
            if tick:
                obs = env.step(np.zeros(12))[0]
                self.assertEqual(obs["fresh"], tick % 5 == 0)
                if tick % 5 == 0:
                    # The first delayed exposure reaches into reset padding.
                    z = depth.render(env.model, env.data, camera=env.camera,
                                     pose=poses[max(0, tick-6)], mount=env.mount+p["mount"][0],
                                     pitch_deg=env.pitch_deg+p["pitch"][0],
                                     roll_deg=p["roll"][0], yaw_deg=p["yaw"][0], raw=True)
                    expected = vision_dr.corrupt(np, p, np.array([tick]), z[None], None)
                    np.testing.assert_array_equal(obs["depth"], expected[0])
                else:
                    np.testing.assert_array_equal(obs["depth"], initial["depth"])
                initial = obs
            poses.append((env.data.xpos[env._base].copy(), env.data.xmat[env._base].reshape(3, 3).copy()))
        env.reset()
        self.assertEqual(env.vision_steps, 30_010)
        for xyz, r in env._poses:
            np.testing.assert_array_equal(xyz, env.data.xpos[env._base])
            np.testing.assert_array_equal(r, env.data.xmat[env._base].reshape(3, 3))

    def test_native_curriculum_reset_preserves_elapsed_ticks(self):
        cfg = dict(terrain="stairs", command_mode="waypoint", vision_dr="v25", vision_steps=29_999)
        with VectorEnv(2, cfg, 42) as batch:
            batch.reset()
            batch.step(np.zeros((2, 12)))
            batch.reset_done(np.array([True, False]), dict(cfg, difficulty=.2))
            self.assertEqual([batch[i].vision_steps for i in range(2)], [30_000, 30_000])
            self.assertEqual([batch[i].steps for i in range(2)], [0, 1])

    def test_resume_preserves_elapsed_ticks_and_eval_can_override_ramp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as root, redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            out = Path(root) / "run"
            base = ["server", "--device", "cpu", "--workers", "0", "--no-tensorboard", "--iterations", "1",
                    "--epochs", "1", "--num-envs", "2", "--out", str(out)]
            runner.main([*base, "--steps", "6", "--profile", "small", "--challenge", "bridge",
                         "--waypoint", "--vision-dr", "v25"])
            runner.main([*base, "--steps", "9"])
            path = out / "latest.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["env"]["camera"], "tof_v25")
            self.assertEqual(saved["env"]["vision_steps"], 15)
            self.assertEqual(saved["total_samples"], 30)
            record = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(record["vision_control_steps"], 15)
            self.assertAlmostEqual(record["vision_ramp"], 15/30_000)
            with self.assertRaises(SystemExit):
                runner.main([*base, "--camera", "legacy"])

            def report(*flags):
                with patch.object(evaluate, "episode", side_effect=lambda env, *a, **k: (env.reset(), {})[1]), \
                     patch.object(evaluate, "summarize", return_value={}), redirect_stdout(StringIO()) as log:
                    evaluate.main(["--checkpoint", str(path), "--episodes", "1", *flags])
                return json.loads(log.getvalue())

            self.assertEqual(report()["env"]["vision_steps"], 15)
            full = report("--vision-steps", "30000")
            self.assertEqual(full["env"]["vision_steps"], 30000)
            self.assertEqual(full["vision_randomization"]["fixed_fov_deg"], [112., 82.])
            self.assertEqual(report("--vision-dr", "off")["env"]["camera"], "tof_v25")
