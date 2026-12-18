"""Course geometry, ordered arrivals and direction of the five-dimensional command."""
import importlib.util
import unittest

import numpy as np

from . import challenges, gait, waypoint as wp
from .env import T1Env


class RouteTests(unittest.TestCase):
    def test_toy_frame_distance_time_and_reverse(self):
        cmd = wp.encode(np, np.array([.12, 1.]), np.pi/2, np.array([3.12, 0.]), 0., 1.26)
        np.testing.assert_allclose(cmd, [-1., -3., -1., 0., 1.26], atol=1.e-6)
        self.assertAlmostEqual(float(wp.gait_speed(np, cmd, .2)), .2)
        far = wp.encode(np, np.zeros(2), 0., np.array([-6., 8.]), 0., -1.)
        np.testing.assert_allclose(far, [-3., 4., 0., 1., 0.])
        self.assertEqual(wp.gait_speed(np, far, .2), 0.)
        for terrain in challenges.TASKS:
            env = T1Env(terrain=terrain, seed=77, command_mode="waypoint")
            observation = env.reset()
            self.assertEqual(observation["command"].shape, (5,))
            self.assertAlmostEqual(observation["command"][4], env.max_steps*gait.DT, places=4)
            for i in range(5):
                out = wp.command(np, env.path, i+1, 0, env.path[i], 0., 20.)
                back = wp.command(np, env.path, i, 2, env.path[i+1], 0., 10.)
                np.testing.assert_allclose(out[:2], -back[:2])
                np.testing.assert_allclose(out[2:4], back[2:4])
                self.assertGreater(out[3], .86)
                self.assertLess(wp.gait_speed(np, back, .2), 0.)

    def test_geometry_tracks_sampled_stairs_and_independent_toy_fan(self):
        for terrain in challenges.TASKS:
            for difficulty in (0., .5, 1.):
                for seed in range(10):
                    boxes = challenges.layout(terrain, np.random.default_rng(seed), difficulty, .50)
                    turn = challenges.turn_distance(terrain, .50)
                    path = wp.make_path(terrain, turn, boxes, wp.generator(seed))
                    self.assertEqual(path.shape, (6, 2))
                    self.assertTrue((np.diff(path[:, 0]) > 2*wp.RADIUS).all())
                    self.assertAlmostEqual(path[5, 0], turn, places=5)
                    if terrain == "toys":
                        self.assertGreater(np.ptp(path[:, 1]), 0.)
                        self.assertLessEqual(np.abs(path[:, 1]).max(), .20)
                        continue
                    left, right = boxes[:, 0] - boxes[:, 2], boxes[:, 0] + boxes[:, 2]
                    np.testing.assert_array_equal(path[:, 1], 0.)
                    self.assertLess(path[1, 0], left[0])
                    if terrain == "stairs":
                        np.testing.assert_allclose(path[2:4, 0], boxes[[0, 2], 0])
                        self.assertLess(left[3], path[4, 0])
                        self.assertGreater(right[3], path[5, 0])
                    else:
                        self.assertLess(left[3], path[2, 0])
                        self.assertGreater(right[3], path[3, 0])
                        self.assertLess(right[-1], path[4, 0])
        cfg = dict(seed=127, terrain="toys", stable=True)
        legacy, new = T1Env(**cfg), T1Env(**cfg, command_mode="waypoint")
        for _ in range(3):
            np.testing.assert_array_equal(legacy.reset()["pose"], new.reset()["pose"])
            np.testing.assert_array_equal(legacy.boxes, new.boxes)

    def test_no_skip_no_double_count_and_no_early_home(self):
        for terrain in challenges.TASKS:
            env = T1Env(terrain=terrain, command_mode="waypoint")
            env.reset()
            for delay in (0, 2):
                stage, index, waited = 0, 1, 0
                for i in [1, 2, 3, 4, 5, 4, 3, 2, 1, 0]:
                    self.assertEqual(index, i)
                    previous = env.path[0 if stage == 0 else 5]
                    same = wp.advance(np, env.path, index, stage, waited, delay, previous, np.zeros(6), 1.)
                    self.assertEqual(same[:5], (stage, index, waited, False, False))
                    stage, index, waited, home, hit, error = wp.advance(
                        np, env.path, index, stage, waited, delay, env.path[i], np.zeros(6), 1.)
                    self.assertTrue(hit)
                    self.assertEqual(home, i == 0)
                    self.assertEqual(error, 0.)
                    if i == 5 and delay:
                        self.assertEqual((stage, index), (1, 5))
                        for v in (.3, 0., 0.):
                            stage, index, waited, home, hit, _ = wp.advance(
                                np, env.path, index, stage, waited, delay, env.path[i], np.array([v, 0.]), 1.)
                            self.assertFalse(hit or home)
                        self.assertEqual((stage, index), (2, 4))

    def test_shaping_respects_direction_and_dwell(self):
        path = wp.make_path("flat", 2., None, None)
        for stage, index, sign in ((0, 1, 1), (1, 5, 0), (2, 0, -1)):
            start = path[index] - np.array([.14*sign, 0.])
            v = np.array([.2*sign, 0.])
            motion, cross, cos, shaping = wp.tracking(
                np, path, index, stage, start, start+gait.DT*v, np.eye(3), v, .2)
            np.testing.assert_allclose([motion, cross, cos, shaping], [1., 0., 1., abs(sign)*.45], atol=1e-6)


@unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"), "needs MJX")
class WarpRouteTests(unittest.TestCase):
    def test_native_and_warp_route_sensor_and_partial_reset(self):
        import torch
        from .train import Stream
        from .policy import T1Policy

        cfg = dict(terrain="toys", camera="tof_v25", approach_m=.5, difficulty=.3, vision_dr="v25",
                   command_mode="waypoint", vision_steps=29999)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        policy = T1Policy(command_mode="waypoint", camera="tof_v25").to(device)
        stream = Stream.start(policy, 2, cfg, 42, engine="mjx-warp")
        batch = stream.envs
        self.addCleanup(batch.close)
        for i in range(2):
            env = T1Env(seed=42+i, **cfg)
            ref = env.reset()
            np.testing.assert_allclose(batch.paths[i], env.path)
            for k in ("pose", "command", "depth"):
                np.testing.assert_allclose(stream.obs[k][i].cpu().numpy(), ref[k], atol=5e-5, err_msg=k)
        self.assertEqual(batch.state["camera_poses"].shape[1], 7)
        # Move just one robot into the first goal, then reset the other lane.
        batch.data = batch.data.replace(qpos=batch.data.qpos.at[1, :2].set(batch.paths[1, 1]))
        rows, info, done, *_ = batch.step_torch(torch.zeros((2, 12), device=device), stream.tracker)
        self.assertFalse(done.any())
        self.assertEqual(info["waypoint_hit"].tolist(), [False, True])
        self.assertEqual(batch.vision_steps, 30000)
        self.assertTrue(torch.isfinite(info["reward"]).all())
        old = batch.paths.copy()
        old_key = batch.visual.params["key"].copy()
        reset = batch.reset_done(np.array([True, False]), dict(cfg, difficulty=.8))
        self.assertEqual(batch.state["wp_index"].tolist(), [1, 2])
        np.testing.assert_array_equal(batch.paths[1], old[1])
        self.assertFalse(np.array_equal(batch.paths[0], old[0]))
        self.assertEqual(old_key[1], batch.visual.params["key"][1])
        for k in ("depth", "command"):
            torch.testing.assert_close(reset[k][1], rows[k][1])
