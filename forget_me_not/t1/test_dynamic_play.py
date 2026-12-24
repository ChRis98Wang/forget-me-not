"""V7 playback uses the actor's accepted frame and its original decision pose."""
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

from . import gait, precision_play as play
from .collision_risk import COLLISION_METADATA
from .foothold_memory import ANCHORS
from .policy import T1Policy


def _checkpoint(path):
    model = T1Policy("small", "waypoint", "tof_v25")
    model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
    model.enable_spatial_toys()
    model.enable_foothold_memory()
    model.enable_collision_probability(dynamic_footholds=True)
    env = dict(terrain="toys", precision_walk=True, camera="tof_v25", command_mode="waypoint",
               frequency=1.65, duty=.60, adaptive_speed=True, waypoint_forward_cap=1.,
               walk_reward_v3=True, walk_reward_v4=True, walk_reward_v7=True)
    training = dict(fmn_toys=True, lab_tof="enhanced", spatial_toys=True, foothold_memory=True,
                    precision_walk=True, dynamic_footholds=True, **COLLISION_METADATA)
    torch.save(dict(env=env, profile="small", training=training, model=model.state_dict(),
                    curriculum=dict(level=0)), path)


class DynamicPlay(unittest.TestCase):
    @unittest.skipUnless(find_spec("PIL"), "Video overlays require Pillow")
    def test_world_locked_geometry_and_positive_lateral_bins_on_left(self):
        import mujoco as mj
        from PIL import Image, ImageDraw
        from .precision_view import _markers, _track_panel, frame_size

        scene = mj.MjvScene(mj.MjModel.from_xml_string("<mujoco/>"), maxgeom=128)
        origin = np.array([.7, .6])
        centres = np.array(ANCHORS)
        path = centres[2:, None] + np.arange(5)[:, None] * [.01, 0.]
        tracks = dict(query_time_s=.10, query_base_xy_m=origin, query_base_yaw_rad=np.pi/2,
                      query_centres_xy_m=centres, wheel_path_xy_m=path,
                      wheel_sweep_probability=np.zeros((2, 7)), wheel_track_scores=np.zeros((2, 7, 5)))
        tracks["wheel_sweep_probability"][0, 6] = 1.
        tracks["wheel_track_scores"][0, 6, 0] = -1.
        for base in (origin, origin+.09):
            scene.ngeom = 0
            _markers(scene, base, np.array([1., 0.]), 0., tracks)
            # Four grids of four edges followed by two four-segment paths.
            front = scene.geoms[scene.ngeom-24].pos[:2]
            rear = scene.geoms[scene.ngeom-8].pos[:2]
            np.testing.assert_allclose(front, origin + [-centres[0, 1], centres[0, 0]+.06], atol=1.e-6)
            np.testing.assert_allclose(rear, origin + [-centres[2, 1], centres[2, 0]+.005], atol=1.e-6)
        self.assertEqual(frame_size(True, True), (1920, 800))
        image = Image.new("RGB", frame_size(True, True))
        _track_panel(ImageDraw.Draw(image), tracks, .18)
        rgb = np.asarray(image)
        self.assertFalse(rgb[:, :1536].any())
        self.assertEqual(tuple(rgb[493, 1592]), (252, 74, 72))
        self.assertEqual(tuple(rgb[493, 1862]), (31, 124, 164))
        self.assertEqual(tuple(rgb[647, 1591]), (255, 125, 81))
        self.assertEqual(tuple(rgb[647, 1862]), (56, 73, 86))

    @unittest.skipUnless(find_spec("warp"), "Requires optional Warp CPU")
    def test_archive_matches_held_actor_and_pre_action_pose_across_trials(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(89)
            path, archive = Path(folder) / "model.pt", Path(folder) / "play.npz"
            _checkpoint(path)
            shapes = dict(query_centres_xy_m=(4, 2), wheel_path_xy_m=(2, 5, 2),
                          wheel_track_scores=(2, 7, 5), wheel_sweep_probability=(2, 7))
            held = {key: [] for key in shapes}
            step = play.ev.T1Controller.step

            def observe(controller, **kwargs):
                action = step(controller, **kwargs)
                for key, value in zip(held, controller.policy.held_tracks(controller.memory), strict=True):
                    held[key].append(value[0].cpu().numpy().copy())
                return action

            with redirect_stdout(StringIO()), patch.object(play.ev.T1Controller, "step", observe):
                play.main([str(path), "--data", str(archive), "--distance", ".2", "--directions", "0", "90"])
            with np.load(archive, allow_pickle=False) as data:
                meta = json.loads(str(data["metadata"]))
                index = data["frame_index"]
                fresh = np.r_[True, np.diff(index) != 0]
                self.assertGreater(len(index), fresh.sum())
                self.assertEqual(np.count_nonzero(data["query_time_s"] == 0.), 2)
                for key, value in held.items():
                    self.assertEqual(data[key].shape, (len(data["depth_m"]), *shapes[key]))
                    np.testing.assert_array_equal(data[key][index], value)
                    self.assertEqual(meta[key]["axes"][0], "frame_index")
                for query, tick in (("query_time_s", "time_s"), ("query_base_xy_m", "base_xy"),
                                    ("query_base_yaw_rad", "base_yaw")):
                    np.testing.assert_array_equal(data[query], data[tick][fresh])
                for key in ("foothold_scores", "risk_probability", "risk_memory"):
                    self.assertNotIn("anchors_xy_m", meta[key])
                    self.assertEqual(meta[key]["centres_key"], "query_centres_xy_m")
                    np.testing.assert_allclose(meta[key]["nominal_anchors_xy_m"], ANCHORS)
                np.testing.assert_array_equal(data["query_centres_xy_m"][:, 2:], data["wheel_path_xy_m"][:, :, 3])
                self.assertEqual(meta["wheel_path_xy_m"]["time_ms"], [0, 50, 100, 150, 200])
                for key in ("wheel_sweep_probability", "wheel_track_scores"):
                    np.testing.assert_allclose(meta[key]["final_dy_m"], np.arange(-3, 4)*.02)
                    self.assertEqual(meta[key]["legs"], list(gait.LEGS[2:]))
