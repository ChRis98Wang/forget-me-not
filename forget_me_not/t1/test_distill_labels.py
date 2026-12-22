"""CPU checks for training-only Toy labels without a running Lab scene."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import torch

from .distill_teacher import load_teacher, supervision_targets


class LabelTest(unittest.TestCase):
    def test_disabled_and_real_only_skip_geometry(self):
        # The second lane is still touching a toy from the preceding tick.
        episode = dict(toy_events=torch.tensor([0, 0, 1]), toy_contact_s=torch.tensor([0., .004, .020]))
        disabled = supervision_targets(None, None, None, episode, terrain=False, contact=False, risk=object())
        self.assertEqual(disabled, {})
        real = supervision_targets(None, None, None, episode, terrain=False, contact=True, risk=None)
        self.assertEqual(set(real), {"contact_target"})
        torch.testing.assert_close(real["contact_target"], torch.tensor([0., 1., 1.]))

    @unittest.skipUnless(find_spec("t1"), "Requires the Toy Lab checkout")
    def test_pre_step_height_and_executed_sweep(self):
        from t1 import robot
        from t1.contact_geometry import grouped_gaps, sweep
        from t1.contact_risk import ContactRisk
        from t1.task import Task

        task = Task("cpu", toys=4, dr_profile="deploy", waypoint_mode="fan", gait="cat-smooth")
        p = torch.tensor(robot.QPOS0[:3]).repeat(2, 1)
        R = torch.eye(3).repeat(2, 1, 1)
        R[0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
        before = (p, R, None, None, task.home.repeat(2, 1), None)
        # Align one front foot with a toy, then move it away to distinguish
        # pre-step targets from successor samples.
        toy = task.toys[0]
        p[0, :2] += p.new_tensor([toy.x, toy.y]) - task.feet(before)[0, 0, :2]
        after = (p + p.new_tensor([.2, 0., 0.]), *before[1:])
        risk = ContactRisk()
        targets = supervision_targets(task, before, after, dict(toy_contact_s=torch.zeros(2)),
                                      terrain=True, contact=True, risk=risk)
        self.assertEqual(targets["terrain_target"].shape, (2, 324))
        self.assertGreater(targets["terrain_target"][0, 40].item(), .01)
        expected = p[:, 2:3] - .4 - task.scan(before, torch.zeros(2, 4, 2))
        torch.testing.assert_close(targets["terrain_target"], expected)
        prob = risk(grouped_gaps(sweep(task, before, after)[2])).sigmoid()
        torch.testing.assert_close(targets["teacher_risk"], prob)
        self.assertFalse(targets["teacher_risk"].requires_grad)

    @unittest.skipUnless(find_spec("t1"), "Requires the Toy Lab checkout")
    def test_risk_loading_is_optional_and_uses_toy_confidence(self):
        from t1.contact_risk import ContactRisk
        from t1.domain import checkpoint_config
        from t1.eth.foothold import FootholdPredictor
        from t1.eth.networks import Policy
        from t1.gait import gait_settings

        learner = dict(action_contract="world_ik_v1", fpm_active=True,
                       policy=Policy(56, 340, (512, 256, 128)).state_dict(),
                       fpm=FootholdPredictor(56, (128, 128)).state_dict())
        ck = dict(format="qyro_t1_tgi_v1", domain=checkpoint_config("deploy"),
                  iteration=2000, warmup=dict(wm_only_iters=300, fpm_bootstrap=1500),
                  task=gait_settings("cat-smooth"), learner=learner, wheel_kd=.5,
                  toy_limit_n=.5, waypoint_mode="fan", continue_on_contact=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.pt"
            torch.save(ck, path)
            self.assertIsNone(load_teacher(path, risk=True).risk)
            head = ContactRisk()
            learner["contact_risk"] = head.state_dict()
            torch.save(ck, path)
            self.assertIsNone(load_teacher(path, risk=True).risk)
            head.positives.fill_(40)
            head.negatives.fill_(100)
            torch.save(ck, path)
            self.assertIsNone(load_teacher(path).risk)
            teacher = load_teacher(path, risk=True)
            self.assertEqual(teacher.risk_mix, .5)
            self.assertFalse(teacher.risk.training)
            self.assertFalse(any(p.requires_grad for p in teacher.risk.parameters()))
