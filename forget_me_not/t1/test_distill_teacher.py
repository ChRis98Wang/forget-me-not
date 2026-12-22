"""CPU teacher parity tests. Put the Toy Lab checkout with its XML on PYTHONPATH."""

from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from .distill_teacher import encode_command, load_teacher


class CommandTest(unittest.TestCase):
    def test_history_is_unclipped_and_uses_next_phase(self):
        task = SimpleNamespace(advance=lambda phase: phase + .01, scale=.25,
                               gait=SimpleNamespace(reference=lambda phase: phase[:, None]))
        legs = SimpleNamespace(task=task, prev=torch.zeros(2, 12), phase=torch.tensor([.2, .6]))
        command = torch.ones(2, 12, requires_grad=True)
        encoded = encode_command(legs, command)
        torch.testing.assert_close(encoded, torch.tensor([[3.16], [1.56]]).expand_as(command))
        self.assertFalse(encoded.requires_grad)
        self.assertFalse(legs.prev.any())
        with self.assertRaises(ValueError):
            encode_command(legs, torch.ones(2, 14))


@unittest.skipUnless(find_spec("t1") and find_spec("qyro_t1"), "Requires the Toy Lab checkout")
class TeacherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from t1.domain import checkpoint_config
        from t1.gait import gait_settings
        from t1.learner import Learner
        from t1.task import Task
        from t1.warmup import Warmup

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.path = Path(temp.name) / "teacher.pt"
        cls.settings = dict(seed=2112, toys=8, **gait_settings("cat-smooth"))
        cls.task = Task("cpu", **cls.settings, dr_profile="deploy", waypoint_mode="fan")
        cls.ref = Learner(cls.task, "cpu", hidden=32)
        state = cls.ref.state_dict()
        cls.ck = dict(format="qyro_t1_tgi_v1", domain=checkpoint_config("deploy"),
                      iteration=2000, warmup=asdict(Warmup()), task=cls.settings,
                      learner={k: state[k] for k in ("policy", "fpm", "fpm_active", "action_contract")},
                      wheel_kd=.5, toy_limit_n=.5, waypoint_mode="fan", continue_on_contact=True)

    def test_invalid_teachers(self):
        state = self.ck["learner"]
        for bad in (dict(domain={"profile": "deploy", "version": -1}),
                    dict(record={"toys": 80}),
                    dict(record={"toy_shapes": "unknown"}),
                    dict(record={"adaptive_speed": "false"}),
                    dict(task=dict(self.settings, gait="trot")),
                    dict(task=dict(self.settings, speed=.5)),
                    dict(learner=dict(state, action_contract="direct_joint_v1")),
                    dict(learner=dict(state, fpm_active=False)), dict(iteration=1500),
                    dict(learner=dict(state, policy={**state["policy"], "net.0.weight": torch.zeros(2, 2)})),
                    dict(learner=dict(state, fpm={**state["fpm"], "norm.mean": torch.full((56,), torch.nan)}))):
            torch.save({**self.ck, **bad}, self.path)
            with self.assertRaises(ValueError):
                load_teacher(self.path)

    def test_toy_shapes_follow_frozen_teacher(self):
        for record, expected in (({}, "classic"), ({"toy_shapes": "rich", "adaptive_speed": True}, "rich")):
            torch.save(dict(self.ck, record=record), self.path)
            teacher = load_teacher(self.path)
            self.assertEqual(teacher.toy_shapes, expected)
            self.assertEqual(teacher.adaptive_speed, record.get("adaptive_speed", False))

    def test_teacher_and_student_share_checkpoint_cadence(self):
        from t1.gait import gait_settings
        from .distill import read_student
        from .distill_policy import FORMAT, JointController, JointStudent

        model = JointStudent("small")
        student = dict(format=FORMAT, student=model.state_dict(), profile="small")
        for speed in (.2, .3, .4, .5, .6, .8, 1.):
            gait = "cat-smooth" if speed <= .5 else "trot-precision"
            preset = gait_settings(gait, teacher_speed=speed)
            torch.save(dict(self.ck, task=dict(self.settings, **preset)), self.path)
            teacher = load_teacher(self.path)
            cfg = {} if speed == .2 else dict(teacher_speed=speed, gait=gait)
            torch.save(dict(student, config=cfg, frequency=teacher.frequency), self.path)
            self.assertEqual(read_student(self.path)[1]["frequency"], preset["frequency"])
            self.assertEqual(JointController.from_checkpoint(self.path).frequency, teacher.frequency)
        torch.save(dict(student, config=dict(teacher_speed=1., gait="cat-smooth"), frequency=3.2), self.path)
        with self.assertRaises(ValueError):
            read_student(self.path)
        torch.save(dict(student, config=dict(teacher_speed=.5), frequency=.86), self.path)
        with self.assertRaises(ValueError):
            read_student(self.path)

    def test_labels_match_toy_before_command_delay(self):
        from qyro_t1.leg_control import LegControl
        from t1 import leg_ik, robot, waypoints

        torch.save(self.ck, self.path)
        rng = torch.get_rng_state()
        teacher = load_teacher(self.path)
        self.assertEqual(teacher.toys, 8)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for model in (teacher.fpm, teacher.policy):
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
        legs = LegControl()
        legs.task, legs.settings, legs.device = self.task, self.settings, "cpu"
        legs.qpos, legs.qvel = torch.tensor(robot.QPOS0).repeat(3, 1), torch.zeros(3, 20)
        legs.phase = torch.tensor([.01, .46, .79])
        legs.prev, legs.held = torch.full((3, 12), .25), torch.zeros(3, 4, 7)
        legs._env = SimpleNamespace(max_episode_length=900, episode_length_buf=torch.arange(3))
        legs.external_block = torch.tensor([False, False, True])
        legs.actuated = torch.tensor(robot.ACTUATED_INDICES)
        legs.lo, legs.hi = [x.flatten() for x in leg_ik.limits(legs.prev)]
        legs.episodes = legs.feedback = None
        legs.wheel_labels = SimpleNamespace(begin_step=lambda: None)
        legs.cfg = SimpleNamespace(limit_n=None)
        measured = legs.state()
        measured[4][:, 0] += .1  # cached sensor reading can differ from true state
        legs.route = waypoints.FanSampler(3, False, "cpu").initial(measured)
        teacher.bind(legs)
        got = teacher.angles(legs, measured)
        self.assertFalse(got.requires_grad)
        expected_action = self.ref.act(measured, legs.prev, legs.phase, legs.held,
                                       route=legs.route, remaining=legs.remaining)
        legs.process_actions(expected_action)
        torch.testing.assert_close(got, legs.target)
        torch.testing.assert_close(encode_command(legs, got)[:2], legs.action[:2])


if __name__ == "__main__":
    unittest.main()
