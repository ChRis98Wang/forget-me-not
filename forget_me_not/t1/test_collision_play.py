"""V6 records both probability maps and the four contact forecasts from the actor."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import gait, precision_play as play
from .collision_risk import COLLISION_METADATA
from .policy import T1Policy


class CollisionPlay(unittest.TestCase):
    @unittest.skipUnless(find_spec("PIL"), "Video overlays require Pillow")
    def test_shared_scale_unknown_orientation_and_channel(self):
        from PIL import Image, ImageDraw
        from .precision_view import _risk_panel, frame_size, INK

        self.assertEqual(frame_size(False), (1280, 800))
        self.assertEqual(frame_size(True), (1536, 800))
        image = Image.new("RGB", frame_size(True))
        prediction = np.zeros((4, 7, 7, 2), np.float32)
        prediction[..., 1] = 1.  # Channel one is stored, channel zero is displayed.
        prediction[0, 6, 6, 0] = 1.  # FL forward-left
        history = np.full_like(prediction, -1.)
        history[3, 0, 0] = 1.  # RR backward-right
        contact = np.array([.05, .2, .5, 1.])
        draw = ImageDraw.Draw(image)
        with patch.object(draw, "text", wraps=draw.text) as labels:
            _risk_panel(draw, prediction, history, contact)
        self.assertEqual([c.args[1] for c in labels.call_args_list if c.args[0][1] == 775],
                         ["5.0%", "20.0%", "50.0%", "100.0%"])
        rgb = np.asarray(image)
        self.assertFalse(rgb[:, :1280].any())
        self.assertEqual(tuple(rgb[172, 1315]), (252, 74, 72))
        self.assertEqual(tuple(rgb[172, 1327]), (31, 124, 164))
        self.assertEqual(tuple(rgb[457, 1315]), (56, 73, 86))
        self.assertEqual(tuple(rgb[646, 1498]), (252, 74, 72))
        self.assertEqual(tuple(rgb[202, 1345]), tuple(bytes.fromhex(INK[1:])))

    def test_rejected_timestamp_and_held_ticks_do_not_replace_maps(self):
        recorder = play.Recorder(SimpleNamespace(data=True), [])
        state = torch.zeros(1, 2, 4, 7, 7, 2)
        policy = SimpleNamespace(spatial_toys=False, foothold_memory=False, collision_probability=True,
                                 held_risk=lambda s: s[:, 0], held_risk_memory=lambda s: s[:, 1],
                                 held_contact_risk=lambda s: s[:, 0, :, 0, 0, 0])
        recorder.controller = SimpleNamespace(policy=policy, memory=state, depth_time_s=None)
        recorder.trial = 0
        env = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(7), xmat=np.eye(3)[None]), _base=0,
                              toy_count=0, toy_peak=0.)
        for i in range(11):
            env.steps = i
            if i % 5 == 0:
                z = torch.full((1, 2, 2), float(i))
                recorder.exposure(z, z, None)
            # Reject the middle frame by retaining the same exposure timestamp.
            stamp = .1 if i == 10 else 0.
            recorder.controller.depth_time_s = stamp
            state[:, 0].fill_(i/10.)
            state[:, 1].fill_(-1. if i == 0 else .5)
            recorder.tick(env, np.zeros(2), 0., np.zeros(5), np.zeros(12), stamp)
        self.assertEqual(recorder.rows["frame_index"], [0]*10 + [1])
        np.testing.assert_array_equal(np.array(recorder.rows["risk_probability"])[:, 0, 0, 0, 0], [0., 1.])
        np.testing.assert_array_equal(np.array(recorder.rows["risk_memory"])[:, 0, 0, 0, 0], [-1., .5])
        np.testing.assert_array_equal(np.array(recorder.rows["contact_probability"])[:, 0], [0., 1.])
        np.testing.assert_array_equal(np.array(recorder.rows["depth_m"])[:, 0, 0], [0., 10.])

    @unittest.skipUnless(find_spec("warp"), "Requires optional Warp CPU")
    def test_archive_tracks_live_actor_and_resets_history(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(89)
            model = T1Policy("small", "waypoint", "tof_v25")
            model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
            model.enable_spatial_toys()
            model.enable_foothold_memory()
            model.enable_collision_probability()
            env = dict(terrain="toys", precision_walk=True, camera="tof_v25", command_mode="waypoint",
                       frequency=1.65, duty=.60, adaptive_speed=True, waypoint_forward_cap=1.,
                       walk_reward_v3=True, walk_reward_v4=True)
            training = dict(fmn_toys=True, lab_tof="enhanced", spatial_toys=True, foothold_memory=True,
                            precision_walk=True, **COLLISION_METADATA)
            path, archive = Path(folder) / "model.pt", Path(folder) / "play.npz"
            torch.save(dict(env=env, profile="small", training=training, model=model.state_dict(),
                            curriculum=dict(level=0)), path)
            step = play.ev.T1Controller.step
            held = {"risk_probability": [], "risk_memory": []}
            contact = []

            def observe(controller, **kwargs):
                action = step(controller, **kwargs)
                for name, getter in (("risk_probability", controller.policy.held_risk),
                                     ("risk_memory", controller.policy.held_risk_memory)):
                    held[name].append(getter(controller.memory)[0].cpu().numpy().copy())
                contact.append(controller.policy.held_contact_risk(controller.memory)[0].cpu().numpy().copy())
                return action

            with redirect_stdout(StringIO()), patch.object(play.ev.T1Controller, "step", observe):
                play.main([str(path), "--data", str(archive), "--distance", ".2", "--directions", "0", "90"])
            with np.load(archive, allow_pickle=False) as data:
                meta = json.loads(str(data["metadata"]))
                for key, values in held.items():
                    self.assertEqual(data[key].shape, (len(data["depth_m"]), 4, 7, 7, 2))
                    np.testing.assert_array_equal(data[key][data["frame_index"]], values)
                    self.assertTrue((data[key][..., 0] <= data[key][..., 1]).all())
                    self.assertEqual(meta[key]["axes"], ["frame_index", "leg", "dx", "dy", "channel"])
                    self.assertEqual(meta[key]["legs"], list(gait.LEGS))
                    self.assertEqual(meta[key]["channels"], ["P(planar clearance <= 0 m)",
                                                              "P(planar clearance < 0.01 m)"])
                forecast = data["contact_probability"]
                self.assertEqual(forecast.shape, (len(data["depth_m"]), 4))
                np.testing.assert_array_equal(forecast[data["frame_index"]], contact)
                self.assertTrue(((forecast >= 0.) & (forecast <= 1.)).all())
                spec = meta["contact_probability"]
                self.assertEqual(spec["axes"], ["frame_index", "leg"])
                self.assertEqual(spec["legs"], list(gait.LEGS))
                self.assertEqual((spec["horizon_ticks"], spec["horizon_s"], spec["threshold_n"]), (10, .2, .5))
                self.assertFalse(spec["calibrated"])
                self.assertEqual(meta["risk_memory"]["unknown"], -1.)
                self.assertTrue(((data["risk_probability"] >= 0.) & (data["risk_probability"] <= 1.)).all())
                starts = data["frame_index"][data["time_s"] == 0.]
                self.assertEqual(len(starts), 2)
                np.testing.assert_array_equal(data["risk_memory"][starts], -1.)
                self.assertTrue((data["risk_memory"] >= 0.).any())
