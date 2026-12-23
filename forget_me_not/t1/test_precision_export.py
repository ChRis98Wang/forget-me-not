"""Deployable precision policy packaging, including V3 level zero."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import gait, precision_export
from .inference import T1Controller
from .policy import T1Policy
from .uwb import UWBController, UWBWaypoint


class PrecisionExportTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = T1Policy("small", "waypoint", "tof_v25")
            model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "latest.pt"
        self.out = Path(folder.name) / "deploy" / "actor.pt"
        env = dict(terrain="toys", precision_walk=True, camera="tof_v25", command_mode="waypoint",
                   frequency=1.65, duty=.60, speed=.2, adaptive_speed=True, waypoint_forward_cap=1.,
                   mount=[.28, .01, -.02], pitch_deg=7., walk_reward_v3=True, vision_steps=1234)
        self.ckpt = dict(iteration=123, env=env, profile="small", model=model.state_dict(),
                         training=dict(fmn_toys=True, lab_tof="enhanced", seed=42),
                         optimizer=dict(state=torch.ones(512)), curriculum=dict(level=0, wins=128))

    def test_multiple_uwb_packets_and_tof_frames_match_original(self):
        torch.save(self.ckpt, self.source)
        with redirect_stdout(StringIO()):
            precision_export.main([str(self.source), "--out", str(self.out)])
        saved = torch.load(self.out, map_location="cpu", weights_only=True)
        self.assertFalse(any(k.startswith(("critic.", "toy_occ.", "toy_clearance."))
                             for k in saved["model"]))
        self.assertNotIn("optimizer", saved)
        self.assertNotIn("vision_steps", saved["env"])
        self.assertNotIn("seed", saved["training"])
        self.assertEqual(saved["curriculum"], {"level": 0})
        self.assertTrue(saved["env"]["walk_reward_v3"])
        self.assertEqual(saved["iteration"], 123)
        self.assertLess(self.out.stat().st_size, self.source.stat().st_size)
        original, deployed = map(T1Controller.from_checkpoint, (self.source, self.out))
        self.assertIsNone(deployed.policy.critic)
        self.assertEqual(deployed.waypoint_forward_cap, .20)
        self.assertTrue(deployed.enhanced_tof)
        nav = UWBWaypoint()
        live = UWBController(self.out)
        rng = np.random.default_rng(42)
        for i in range(16):
            now = i * gait.DT
            sensors = {}
            packet = {}
            if i % 5 == 0:
                nav.update(now-.08, [.004*i, -.001*i], received_s=now)
                packet = dict(uwb_time_s=now-.08, uwb_xy=[.004*i, -.001*i])
                sensors = dict(depth_m=rng.uniform(.25, 6., (190, 288)).astype(np.float32),
                               depth_time_s=now-.06)
            command = nav.command(now, .003*i, [1., .1], .05, 7.-now)
            inputs = dict(time_s=now, command=command, q=gait.HOME, qd=np.zeros(12),
                          omega=[0., 0., .15], gravity=[0., 0., -1.], **sensors)
            expected = original.step(**inputs)
            np.testing.assert_array_equal(expected, deployed.step(**inputs))
            inputs.pop("command")
            actual = live.step(yaw=.003*i, goal_xy=[1., .1], goal_yaw=.05, remaining_s=7.-now,
                               **inputs, **packet)
            np.testing.assert_array_equal(expected, actual)
            torch.testing.assert_close(original.memory, deployed.memory, rtol=0., atol=0.)
            torch.testing.assert_close(original.memory, live.controller.memory, rtol=0., atol=0.)

    def test_fault_latched_no_targets_until_reset(self):
        torch.save(self.ckpt, self.source)
        live = UWBController(self.source)
        state = dict(yaw=0., goal_xy=[1., 0.], goal_yaw=0., remaining_s=7., q=gait.HOME,
                     qd=np.zeros(12), omega=np.zeros(3), gravity=[0., 0., -1.])
        frames = dict(uwb_xy=[0., 0.], uwb_time_s=.9, depth_m=np.ones((190, 288)), depth_time_s=.96)
        live.step(time_s=1., **state, **frames)
        for i in range(1, 8):
            live.step(time_s=1.+i*gait.DT, **state)
        with self.assertRaisesRegex(TimeoutError, "UWB"):
            live.step(time_s=1.16, **state)
        with self.assertRaisesRegex(RuntimeError, "latched"):
            live.step(time_s=1.16, uwb_time_s=1.1, uwb_xy=[0., 0.], **state)
        live.reset()
        self.assertEqual(live.step(time_s=1., **state, **frames).shape, (12,))
        with self.assertRaisesRegex(ValueError, "together"):
            live.step(time_s=1.02, uwb_xy=[0., 0.], **state)
        self.assertTrue(live.faulted)

    def test_v2_and_no_overwrite(self):
        self.ckpt["env"].pop("walk_reward_v3")
        self.ckpt["curriculum"]["level"] = 4
        torch.save(self.ckpt, self.source)
        precision_export.export(self.source, self.out)
        self.assertEqual(T1Controller.from_checkpoint(self.out).waypoint_forward_cap, .35)
        before = self.out.read_bytes()
        with self.assertRaises(FileExistsError):
            precision_export.export(self.source, self.out)
        self.assertEqual(self.out.read_bytes(), before)

    def test_reject_wrong_task_and_invalid_actor_before_writing(self):
        self.ckpt["env"]["precision_walk"] = False
        torch.save(self.ckpt, self.source)
        with self.assertRaisesRegex(ValueError, "precision walk"):
            precision_export.export(self.source, self.out)
        self.assertFalse(self.out.exists())
        self.ckpt["env"]["precision_walk"] = True
        self.ckpt["model"]["actor.memory_encoder.0.weight"][0, 0] = torch.nan
        torch.save(self.ckpt, self.source)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            precision_export.export(self.source, self.out)
        self.assertFalse(self.out.exists())
