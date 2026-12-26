"""Regression checks for FMN selection, timestamps, and deployment boundaries."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from q1_core import Camera, NOMINAL, Q1Env, action_target
from q1_core.course import Terrain
from q1_core.registry import DEFAULT_TASK, INPUT_VERSION, TASKS

from .__main__ import main, read_shadow, write_recording
from .policy import ForgetMeNotPolicy, PolicyConfig, relative_pose_features
from .task import Curriculum, EpisodeStats, episode_seed, landing_support


def packet(*, age: float = 0.0, visible: bool = True, depth_m: float = 1.0) -> dict[str, np.ndarray]:
    zeros = np.zeros(22, dtype=np.float32)
    return {"imu": np.array([0, 0, 0, 0, 0, -1], dtype=np.float32), "q": NOMINAL.copy(), "dq": zeros.copy(),
            "action": zeros.copy(), "command": np.array([0.2, 0, 0], dtype=np.float32),
            "goal": np.array([2, 0], dtype=np.float32), "gait": np.array([0, 1, 0.6], dtype=np.float32),
            "depth": np.full((28, 40), depth_m if visible else 0.0, dtype=np.float32),
            "valid": np.array([visible], dtype=np.float32), "age": np.array([age], dtype=np.float32)}


def run_cli(*args: str) -> list[dict]:
    sink = io.StringIO()
    with redirect_stdout(sink):
        main(list(args))
    return [json.loads(line) for line in sink.getvalue().splitlines()]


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
                "landing_rotation": np.repeat(np.eye(3)[None], 2, axis=0),
                "landing_surface": np.zeros(2)}
        partial, full = landing_support(env, info)
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, 1.0)
        self.assertAlmostEqual(full, 1.0)
        info.update(returning=False, outbound_reached=False, double_support=True,
                    delta=np.zeros(3), metrics={}, task_metrics={}, task_reward=0.0)
        stats = EpisodeStats(1, False, DEFAULT_TASK["fmn"])
        output = SimpleNamespace(decision=SimpleNamespace(captured=False))
        self.assertEqual(3.0, stats.step(env, packet(), packet(), 3.0, info, output))
        self.assertEqual(1, stats.supported_touchdowns)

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

    def test_climb_curriculum_uses_task_outcomes_and_extra_level(self):
        curriculum = Curriculum(3, window=4, task_id="climb")
        outcome = {"task_id": "climb", "level": 3, "stand": False, "task_success": True,
                   "round_trip_success": False}
        for _ in range(4):
            curriculum.observe({**outcome, "task_id": "climb_down"})
        self.assertEqual(3, curriculum.level)
        for _ in range(4):
            curriculum.observe(outcome)
        self.assertEqual(4, curriculum.level)
        restored = Curriculum.from_state_dict(curriculum.state_dict())
        self.assertEqual(4, restored.level)
        self.assertEqual("climb", restored.spec.id)
        with self.assertRaisesRegex(ValueError, "curriculum task climb"):
            Curriculum.from_state_dict(curriculum.state_dict(), task_id="climb_down")
        with self.assertRaisesRegex(ValueError, "supports levels"):
            Curriculum(4, task_id="stairs_up")

    def test_task_list_exposes_registry_in_order(self):
        result, = run_cli("tasks")
        self.assertEqual(DEFAULT_TASK["fmn"], result["default_task"])
        self.assertEqual(INPUT_VERSION, result["task_input_version"])
        declared = [task["id"] for task in result["tasks"]]
        self.assertEqual(list(TASKS["fmn"]), declared)
        self.assertEqual([
            "round_trip", "flat", "start_stop", "velocity", "threshold", "hurdles", "corridor", "furniture",
            "ramp", "cross_slope", "rough", "rubble", "stairs_up", "stairs_down", "climb", "climb_down",
        ], declared)

    def test_episode_seed_namespaces_separate_tasks_levels_streams_and_indices(self):
        legacy = DEFAULT_TASK["fmn"]
        keys = [(root_seed, spec.id, level, index, stream)
                for root_seed in (0, 42) for spec in TASKS["fmn"].values() if spec.id != legacy
                for level in spec.levels for index in (0, 1) for stream in ("train", "eval")]
        seeds = [episode_seed(root, task, level, index, stream=stream) for root, task, level, index, stream in keys]
        self.assertEqual(len(keys), len(set(seeds)))
        self.assertEqual(seeds, [episode_seed(root, task, level, index, stream=stream)
                                 for root, task, level, index, stream in keys])
        self.assertEqual([42, 43], [episode_seed(42, legacy, 2, index, stream="eval") for index in (0, 1)])
        self.assertNotIn(episode_seed(42, legacy, 2, 0, stream="train"), (42, 43))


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

    def test_registered_tasks_train_evaluate_and_smoke(self):
        with tempfile.TemporaryDirectory(prefix="q1-fmn-tasks-test-") as temporary:
            directory = Path(temporary)
            camera = directory / "camera.json"
            camera.write_text(json.dumps({"width": 40, "height": 28}))
            common = ("--model", os.environ["Q1_FMN_TEST_MODEL"], "--max-steps", "2", "--seed", "42")
            for spec in TASKS["fmn"].values():
                with self.subTest(task=spec.id):
                    level = 1 if spec.id == DEFAULT_TASK["fmn"] else spec.max_level
                    task = ("--task", spec.id, "--level", str(level))
                    checkpoint = str(directory / f"{spec.id}.pt")
                    trace = directory / f"{spec.id}.jsonl"
                    recording = str(directory / f"{spec.id}.npz")
                    trained, = run_cli("train", *common, *task, "--camera", str(camera), "--no-dr", "--fixed-level",
                                       "--profile", "smoke", "--horizon", "2", "--epochs", "1", "--out", checkpoint)
                    self.assertEqual(spec.id, trained["task_id"])
                    self.assertEqual(INPUT_VERSION, trained["task_input_version"])
                    self.assertEqual(level, trained["course_level"])
                    self.assertEqual(2, trained["steps"])
                    self.assertEqual(1, len(trained["episodes"]))
                    self.assertGreater(trained["gradient_norm"], 0.0)
                    self.assertLess(trained["rollout_replay_log_prob_error"], 1e-4)

                    evaluated, = run_cli("eval", *common, *task, "--checkpoint", checkpoint,
                                         "--trace", str(trace), "--record", recording)
                    result, = evaluated["episodes"]
                    self.assertEqual(spec.id, evaluated["checkpoint_task_id"])
                    self.assertEqual(spec.id, result["task_id"])
                    self.assertEqual(spec.mode, result["mode"])
                    self.assertEqual(episode_seed(42, spec.id, level, 0, stream="eval"), result["episode_seed"])
                    self.assertNotEqual(trained["episodes"][0]["episode_seed"], result["episode_seed"])
                    self.assertEqual(2, result["steps"])
                    self.assertTrue(result["terminated"] or result["truncated"])
                    self.assertNotEqual("running", result["termination"])
                    self.assertIsInstance(result["task_success"], bool)
                    self.assertGreater(len(result["mean_gait_metrics"]), 0)
                    rows = [json.loads(line) for line in trace.read_text().splitlines()]
                    self.assertEqual(result["steps"], len(rows))
                    self.assertEqual(result["episode_seed"], rows[-1]["episode_seed"])
                    self.assertEqual(result["stage"], rows[-1]["stage"])
                    self.assertEqual(result["termination"], rows[-1]["termination"])
                    self.assertEqual(result["collisions"], rows[-1]["collisions"])
                    self.assertEqual(result["platform_reached"], rows[-1]["platform_reached"])

                    smoked, = run_cli("smoke", *common, *task, "--steps", "2")
                    self.assertEqual(spec.id, smoked["task_id"])
                    self.assertEqual("ok", smoked["smoke"])
                    self.assertEqual([2, 22], smoked["actor_shape"])
                    if spec.mode in ("climb", "traverse"):
                        shadow_output = directory / f"{spec.id}-actions.npz"
                        shadowed, = run_cli("shadow", "--checkpoint", checkpoint, "--input", recording,
                                            "--out", str(shadow_output))
                        self.assertEqual(spec.mode, shadowed["mode"])
                        with np.load(shadow_output, allow_pickle=False) as archive:
                            for index, row in enumerate(rows):
                                action = np.asarray(row["action"], dtype=np.float32)
                                target = action_target(action, mode=spec.mode)
                                np.testing.assert_allclose(archive["action"][index], action, atol=1e-7, rtol=0)
                                np.testing.assert_allclose(archive["joint_target_rad"][index], target, atol=1e-7, rtol=0)
                                np.testing.assert_array_equal(row["joint_target_rad"], target)
                                self.assertFalse(np.array_equal(target, action_target(action, mode="walk")))

    def test_resume_task_and_cross_task_replay(self):
        with tempfile.TemporaryDirectory(prefix="q1-fmn-resume-test-") as temporary:
            directory = Path(temporary)
            camera = directory / "camera.json"
            camera.write_text(json.dumps({"width": 40, "height": 28}))
            checkpoint = str(directory / "checkpoint.pt")
            recording = str(directory / "actor_inputs.npz")
            trace = directory / "trace.jsonl"
            shadow_output = directory / "shadow.npz"
            common = ("--model", os.environ["Q1_FMN_TEST_MODEL"], "--max-steps", "2")
            train = ("train", *common, "--no-dr", "--horizon", "2", "--epochs", "1", "--out", checkpoint)
            trained, = run_cli(*train, "--task", "climb", "--level", "4", "--fixed-level", "--profile", "smoke",
                               "--camera", str(camera), "--seed", "26006")
            resumed, = run_cli(*train, "--resume", checkpoint)
            self.assertEqual("climb", resumed["task_id"])
            self.assertEqual(4, resumed["course_level"])
            self.assertEqual((2, 4), (resumed["iteration"], resumed["steps"]))
            self.assertEqual(26006, resumed["seed"])
            first, = trained["episodes"]
            second, = resumed["episodes"]
            self.assertEqual((0, 1), (first["episode_index"], second["episode_index"]))
            self.assertEqual(episode_seed(26006, "climb", 4, 1, stream="train"), second["episode_seed"])
            self.assertNotEqual(first["episode_seed"], second["episode_seed"])
            with self.assertRaisesRegex(ValueError, "checkpoint task climb"):
                run_cli(*train, "--resume", checkpoint, "--task", "flat")

            evaluate = ("eval", *common, "--checkpoint", checkpoint)
            default, = run_cli(*evaluate, "--level", "4")
            self.assertEqual("climb", default["task_id"])
            changed, = run_cli(*evaluate, "--task", "velocity", "--record", recording, "--trace", str(trace))
            self.assertEqual("climb", changed["checkpoint_task_id"])
            self.assertEqual("velocity", changed["task_id"])
            shadowed, = run_cli("shadow", "--task", "velocity", "--input", recording, "--checkpoint", checkpoint,
                                "--out", str(shadow_output))
            self.assertEqual("velocity", shadowed["task_id"])
            with np.load(shadow_output, allow_pickle=False) as archive:
                expected = [json.loads(line)["joint_target_rad"] for line in trace.read_text().splitlines()]
                np.testing.assert_allclose(archive["joint_target_rad"], expected, atol=1e-7, rtol=0)

    def test_cross_task_eval_pairs_reset_observations_across_checkpoints(self):
        with tempfile.TemporaryDirectory(prefix="q1-fmn-seed-pairing-test-") as temporary:
            directory = Path(temporary)
            camera = directory / "camera.json"
            camera.write_text(json.dumps({"width": 40, "height": 28}))
            common = ("--model", os.environ["Q1_FMN_TEST_MODEL"], "--max-steps", "2", "--seed", "2026")
            results, recordings = [], []
            for source in ("flat", "velocity"):
                checkpoint = str(directory / f"{source}.pt")
                recording = directory / f"{source}.npz"
                run_cli("train", *common, "--task", source, "--no-dr", "--fixed-level", "--profile", "smoke",
                        "--camera", str(camera), "--horizon", "2", "--epochs", "1", "--out", checkpoint)
                evaluated, = run_cli("eval", *common, "--task", "climb", "--level", "4", "--episodes", "2", "--dr",
                                     "--record", str(recording), "--checkpoint", checkpoint)
                self.assertEqual(source, evaluated["checkpoint_task_id"])
                results.append([episode["episode_seed"] for episode in evaluated["episodes"]])
                recordings.append(recording)
            self.assertEqual(results[0], results[1])
            self.assertEqual(2, len(set(results[0])))
            with np.load(recordings[0], allow_pickle=False) as first, np.load(recordings[1], allow_pickle=False) as second:
                self.assertEqual(first["reset"].sum(), 2)
                self.assertEqual(second["reset"].sum(), 2)
                for field in first.files:
                    np.testing.assert_array_equal(first[field][first["reset"]], second[field][second["reset"]],
                                                  err_msg=field)


if __name__ == "__main__":
    unittest.main()
