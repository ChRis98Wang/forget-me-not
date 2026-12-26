"""Regression checks for FMN selection, timestamps, and deployment boundaries."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from q1_core import Camera, NOMINAL, Q1Env
from q1_core.course import Terrain

from .__main__ import read_shadow, write_recording
from .policy import ForgetMeNotPolicy, PolicyConfig, relative_pose_features
from .task import Curriculum, supported_landing


def packet(*, age: float = 0.0, visible: bool = True, depth_m: float = 1.0) -> dict[str, np.ndarray]:
    zeros = np.zeros(22, dtype=np.float32)
    return {"imu": np.array([0, 0, 0, 0, 0, -1], dtype=np.float32), "q": NOMINAL.copy(), "dq": zeros.copy(),
            "action": zeros.copy(), "command": np.array([0.2, 0, 0], dtype=np.float32),
            "goal": np.array([2, 0], dtype=np.float32), "gait": np.array([0, 1, 0.6], dtype=np.float32),
            "depth": np.full((28, 40), depth_m if visible else 0.0, dtype=np.float32),
            "valid": np.array([visible], dtype=np.float32), "age": np.array([age], dtype=np.float32)}


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)
        self.policy = ForgetMeNotPolicy(PolicyConfig.profile("smoke"))

    @torch.no_grad()
    def test_delayed_frame_writes_once_at_capture_time(self):
        result = self.policy(packet())
        self.assertTrue(result.decision.captured)
        self.assertEqual(1, int(result.state.memory.valid.sum()))
        for step in range(1, 7):
            result = self.policy(packet(age=step * 0.02), result.state)
            self.assertFalse(result.decision.captured)
        result = self.policy(packet(age=0.04, depth_m=2.0), result.state)
        self.assertTrue(result.decision.captured)
        self.assertEqual(2, int(result.state.memory.valid.sum()))
        self.assertAlmostEqual(0.10, float(result.state.memory.stamp[-1]), places=6)
        self.assertAlmostEqual(0.04, 0.14 - float(result.state.memory.stamp[-1]), places=6)
        result = self.policy(packet(age=0.06, depth_m=2.0), result.state)
        self.assertFalse(result.decision.captured)
        self.assertEqual(2, int(result.state.memory.valid.sum()))

    @torch.no_grad()
    def test_return_blanks_retain_promoted_entries_and_query_memory(self):
        state = None
        for step in range(15):
            age = (step % 5) * 0.02
            result = self.policy(packet(age=age), state)
            state = result.state
        long = self.policy.config.long
        self.assertTrue(bool(state.memory.valid[:long].any()))
        stored = state.memory.stamp.clone()
        queried = False
        for step in range(15, 41):
            result = self.policy(packet(age=(step - 10) * 0.02, visible=False), state)
            state = result.state
            self.assertFalse(result.decision.captured)
            queried |= result.decision.queried
        self.assertTrue(queried)
        torch.testing.assert_close(state.memory.stamp, stored, rtol=0, atol=0)
        self.assertTrue(bool(state.memory.attention[:, :long].sum() > 0.0))
        reset = self.policy(packet(age=0.03))
        self.assertFalse(reset.decision.captured)
        self.assertFalse(bool(reset.state.memory.valid.any()))
        torch.testing.assert_close(reset.state.odo_pose, torch.zeros(3))

    def test_blind_action_backpropagates_to_prior_visual_entry(self):
        state = self.policy(packet()).state
        for step in range(1, 6):
            result = self.policy(packet(age=step * 0.02, visible=False), state)
            state = result.state
        result.mean.square().sum().backward()
        self.assertTrue(result.decision.queried)
        self.assertGreater(float(self.policy.depth_encoder[0].weight.grad.abs().sum()), 0.0)
        layer = self.policy.memory.blocks[0]
        self.assertGreater(float(layer.pose_map.grad.abs().sum()), 0.0)
        self.assertGreater(float(layer.pose_read.grad.abs().sum()), 0.0)

    def test_attention_selection_preserves_the_only_old_slot(self):
        state = self.policy.memory.zero_state()
        state = replace(state, valid=torch.ones(6, dtype=torch.bool), stamp=torch.tensor([0., 4., 6., 8., 9., 10.]))
        age = 10.0 - state.stamp
        score = torch.tensor([0.1, 0.9, 0.2, 0.3, 0.4, 0.5])
        self.policy.memory.age_floor = 7.0
        self.assertEqual(2, self.policy.memory._destination(state, score, age))
        score[4] = 0.05
        self.assertEqual(-1, self.policy.memory._destination(state, score, age))

    @torch.no_grad()
    def test_odom_step_is_independent_of_depth_and_goal(self):
        start = self.policy(packet()).state
        baseline = self.policy(packet(age=0.02), start)
        changed = packet(age=0.0, depth_m=4.0)
        changed["goal"][:] = 5.0
        output = self.policy(changed, start)
        torch.testing.assert_close(baseline.odometer_increment, output.odometer_increment, rtol=0, atol=0)
        self.assertFalse(torch.equal(baseline.mean, output.mean))

    @torch.no_grad()
    def test_pose_features_and_age_coordinates_are_distinct(self):
        features = relative_pose_features(torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 0., 1.]]))
        self.assertEqual((3, 24), tuple(features.shape))
        self.assertFalse(torch.equal(features[0], features[1]))
        self.assertFalse(torch.equal(features[1], features[2]))
        ages = torch.tensor([0.0, 0.1, 0.8, 1.6])
        near, far = self.policy.memory._encoding(ages, torch.zeros((4, self.policy.config.width)))
        self.assertGreater(float(near[:2].norm()), 0.0)
        self.assertEqual(0.0, float(near[2:].norm()))
        self.assertEqual(0.0, float(far[:2].norm()))
        self.assertFalse(torch.equal(far[2], far[3]))

    def test_shadow_accepts_actor_only_and_applies_episode_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "recording.npz"
            sample = packet()
            write_recording(path, [(sample, True), (sample, True)])
            output = read_shadow(self.policy, path, 28, 40)
            np.testing.assert_array_equal(output["action"][0], output["action"][1])
            self.assertEqual((2, 22), output["joint_target_rad"].shape)
            self.assertTrue(output["captured"].all())
            arrays = {key: value[None] for key, value in sample.items()}
            np.savez(path, **arrays, critic=np.zeros((1, 12)))
            with self.assertRaises(ValueError):
                read_shadow(self.policy, path, 28, 40)


class CurriculumTests(unittest.TestCase):
    def test_octagon_support_detects_an_internal_gap(self):
        terrain = Terrain.sample(np.random.default_rng(0), 1)
        env = SimpleNamespace(terrain=terrain)
        info = {"touchdown": np.array([True, True]),
                "landing_world": np.array([[0.340, 0.100, 0.0], [0.200, 0.100, 0.0]]),
                "landing_rotation": np.repeat(np.eye(3)[None], 2, axis=0)}
        self.assertEqual((2, 1), supported_landing(env, info))

    def test_advances_on_successful_round_trips_and_excludes_stand(self):
        curriculum = Curriculum(window=4)
        for _ in range(10):
            curriculum.observe({"level": 0, "stand": True, "round_trip_success": True})
        self.assertEqual(0, curriculum.level)
        for success in (True, True, False, True):
            curriculum.observe({"level": 0, "stand": False, "round_trip_success": success})
        self.assertEqual(1, curriculum.level)
        restored = Curriculum.from_state_dict(curriculum.state_dict())
        for _ in range(4):
            restored.observe({"level": 1, "stand": False, "round_trip_success": False})
        self.assertEqual(0, restored.level)


@unittest.skipUnless(os.environ.get("Q1_FMN_TEST_MODEL"), "requires Q1_FMN_TEST_MODEL")
class EnvironmentTests(unittest.TestCase):
    def test_onboard_return_switch_masks_camera_without_certifying_arrival(self):
        env = Q1Env(Path(os.environ["Q1_FMN_TEST_MODEL"]), task="fmn", seed=42, max_steps=48,
                    dr=False, camera=Camera(width=40, height=28))
        obs, _ = env.reset(stand=False)
        self.assertGreater(float(obs["command"][0]), 0.0)
        self.assertTrue(bool(obs["valid"][0]))
        for _ in range(11):
            # Emulate a navigation estimate at the goal while physics stays near home.
            if not env.nav.returning:
                env.nav.xy[:] = env.terrain.goal
            obs, _, terminated, truncated, info = env.step(np.zeros(22, dtype=np.float32))
            self.assertFalse(terminated or truncated)
        self.assertTrue(info["returning"])
        self.assertFalse(info["outbound_reached"])
        self.assertFalse(info["success"])
        self.assertLess(float(obs["command"][0]), 0.0)
        self.assertFalse(bool(obs["valid"][0]))
        self.assertFalse(bool(obs["depth"].any()))
        self.assertGreater(float(obs["age"][0]), 0.0)


if __name__ == "__main__":
    unittest.main()
