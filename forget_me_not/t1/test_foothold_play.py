"""Play displays the candidate scores actually held by the actor."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import gait, precision_play as play
from .policy import T1Policy


class FootholdPlay(unittest.TestCase):
    @unittest.skipUnless(find_spec("PIL"), "Video overlays require Pillow")
    def test_four_grids_forward_up_left_left_and_unknown(self):
        from PIL import Image, ImageDraw
        from .precision_view import _footholds, INK

        image = Image.new("RGB", (240, 730))
        scores = np.zeros((4, 7, 7), np.float32)
        scores[0, 6, 6], scores[1, 0, 0] = 1., -1.
        scores[2] = .5
        _footholds(ImageDraw.Draw(image), scores)
        rgb = np.asarray(image)
        # FL forward-left is upper-left. FR backward-right is lower-right.
        self.assertEqual(tuple(rgb[505, 36]), (87, 231, 206))
        self.assertEqual(tuple(rgb[571, 193]), (255, 125, 81))
        white = tuple(bytes.fromhex(INK[1:]))
        self.assertEqual(tuple(rgb[500, 31]), white)
        self.assertEqual(tuple(rgb[631, 64]), white)  # RL ties prefer center.
        self.assertFalse((rgb[598:676, 122:200] == white).all(-1).any())
        self.assertEqual(tuple(rgb[603, 127]), (44, 66, 82))  # RR unknown.

    def test_log_snapshot_before_live_memory_changes(self):
        recorder = play.Recorder(SimpleNamespace(data=True), [])
        state = torch.zeros((1, 4, 7, 7))
        getter = Mock(return_value=state)
        policy = SimpleNamespace(spatial_toys=False, foothold_memory=True, held_footholds=getter)
        recorder.controller = SimpleNamespace(policy=policy, memory=state)
        recorder.trial = 0
        env = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(7), xmat=np.eye(3)[None]),
                              _base=0, toy_count=0, toy_peak=0.)
        for i in range(6):
            env.steps = i
            if i % 5 == 0:
                recorder.exposure(torch.zeros(1, 2, 2), torch.zeros(1, 2, 2), None)
            state.fill_(i/5.)
            recorder.tick(env, np.zeros(2), 0., np.zeros(5), np.zeros(12), 0.)
        self.assertEqual(getter.call_count, 2)
        self.assertEqual(recorder.rows["frame_index"], [0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(recorder.rows["foothold_scores"][0], 0.)
        np.testing.assert_array_equal(recorder.rows["foothold_scores"][1], 1.)

    @unittest.skipUnless(find_spec("warp"), "Requires optional Warp CPU")
    def test_archive_matches_actor_memory_on_held_and_fresh_ticks(self):
        from .foothold_memory import ANCHORS

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            model = T1Policy("small", "waypoint", "tof_v25")
            model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
            model.enable_spatial_toys()
            model.enable_foothold_memory()
            # A random GRU often estimates no travel. Force constant forward
            # estimates to exercise retrieval without injecting simulator poses.
            with torch.no_grad():
                model.actor.odo_head.weight.zero_()
                model.actor.odo_head.bias.zero_()
                model.actor.odo_head.bias[0] = 1.
            env = dict(terrain="toys", precision_walk=True, camera="tof_v25", command_mode="waypoint",
                       frequency=1.65, duty=.60, adaptive_speed=True, waypoint_forward_cap=1.,
                       walk_reward_v3=True, walk_reward_v4=True)
            training = dict(fmn_toys=True, lab_tof="enhanced", spatial_toys=True, foothold_memory=True)
            path, archive = Path(folder) / "model.pt", Path(folder) / "play.npz"
            torch.save(dict(env=env, profile="small", training=training, model=model.state_dict(),
                            curriculum=dict(level=4)), path)
            step = play.ev.T1Controller.step
            held = []

            def observe(controller, **kwargs):
                action = step(controller, **kwargs)
                held.append(controller.policy.held_footholds(controller.memory)[0].cpu().numpy().copy())
                return action

            with redirect_stdout(StringIO()), patch.object(play.ev.T1Controller, "step", observe):
                play.main([str(path), "--data", str(archive), "--distance", ".5", "--directions", "0", "90"])
            with np.load(archive, allow_pickle=False) as data:
                score = data["foothold_scores"]
                self.assertEqual(score.shape, (len(data["depth_m"]), 4, 7, 7))
                self.assertTrue(((score >= -1.) & (score <= 1.)).all())
                self.assertTrue(np.any(score > 0.) and np.any(score < 0.))
                np.testing.assert_array_equal(score[data["frame_index"]], held)
                np.testing.assert_array_equal(score[data["frame_index"][data["time_s"] == 0.]], 0.)
                self.assertEqual(data["front_relief_m"].shape, (len(score), 3, 9))
                self.assertEqual(data["waypoint"].shape, (len(held), 5))
                self.assertEqual(len(data["uwb_age_ms"]), len(held))
                spec = json.loads(str(data["metadata"]))["foothold_scores"]
                self.assertEqual(spec["legs"], list(gait.LEGS))
                np.testing.assert_allclose(spec["anchors_xy_m"], ANCHORS)
                self.assertEqual(spec["axes"], ["frame_index", "leg", "dx", "dy"])
                np.testing.assert_allclose(spec["dx_m"], np.arange(-3, 4)*.02)
                self.assertEqual(spec["dx_m"], spec["dy_m"])
                self.assertEqual(spec["zero"], "unknown")
