"""Self-predicted footholds must condition the same actions in all three paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import gait, train
from .distill_policy import FORMAT, JointController, JointStudent, student_observation
from .packed import packed_replay


class PlanParityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(311)
        self.model = JointStudent(sync_read=True, plan_frequency=3.2).eval()

    def test_same_initial_actions_then_mapper_learns_without_labels_as_inputs(self):
        model = self.model
        control = JointStudent(sync_read=True).eval()
        control.load_state_dict({k: v for k, v in model.state_dict().items()
                                 if not k.startswith("plan_action.")}, strict=True)
        fresh = torch.zeros(10, 2, dtype=torch.bool)
        fresh[[0, 5], 0] = True
        fresh[[1, 3, 8], 1] = True
        done = torch.zeros_like(fresh)
        done[2, 1] = True
        batch = dict(proprio=torch.randn(10, 2, 44), command=torch.randn(10, 2, 5),
                     depth=.3 + torch.rand(10, 2, 42, 72), fresh=fresh, done=done,
                     depth_age_s=torch.rand(10, 2) * .1,
                     choice=torch.zeros(10, 2, model.actor.long_term_length, dtype=torch.bool))
        initial = model.initial(2)
        with torch.no_grad():
            reference = packed_replay(control, initial, batch)["mean"]
            torch.testing.assert_close(packed_replay(model, initial, batch)["mean"], reference,
                                       rtol=0, atol=0)
            model.plan_action.mapper[-1].weight.normal_(0., .12)

        # Store privileged labels as NaNs. No action or action gradient may depend on them.
        batch.update(foothold_delta=torch.full((10, 2, 4, 2), float("nan"), requires_grad=True),
                     terrain_target=torch.full((10, 2, 324), float("nan"), requires_grad=True),
                     swing=torch.zeros(10, 2, 4, dtype=torch.bool),
                     foothold_valid=torch.zeros(10, 2, 4, dtype=torch.bool))
        weight = model.plan_action.mapper[-1].weight
        predicted = packed_replay(model, initial, batch)["mean"]
        online = train.replay(model, initial, batch)["mean"]
        self.assertGreater((reference - predicted).abs().max().item(), 1.e-5)
        torch.testing.assert_close(predicted, online, atol=5.e-6, rtol=1.e-4)
        grads = torch.autograd.grad(predicted.sum(), [weight, batch["foothold_delta"],
                                                      batch["terrain_target"]], allow_unused=True)
        self.assertIsNone(grads[1])
        self.assertIsNone(grads[2])
        self.assertGreater(grads[0].abs().max().item(), 0.)
        torch.testing.assert_close(grads[0], torch.autograd.grad(online.sum(), weight)[0],
                                   atol=2.e-5, rtol=2.e-4)

    @torch.no_grad()
    def test_robot_checkpoint_and_inplace_sample_match_after_reset_and_stale_frames(self):
        model = self.model
        model.plan_action.mapper[-1].bias.fill_(.5)
        config = dict(plan_action=True, sync_read=True, preset="trot-precision-sync",
                      gait="trot-precision", teacher_speed=1., contact_cone="elliptic", foothold_weight=.01)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "student.pt"
            torch.save(dict(format=FORMAT, student=model.state_dict(), profile="small",
                            frequency=3.2, config=config), path)
            ctrl = JointController.from_checkpoint(path)
        omega = torch.tensor([[.1, .2, 0.]])
        gravity = torch.tensor([[0., 0., -1.]])
        q, qd = model.home[None], torch.zeros(1, 12)
        command = torch.tensor([[1., 0., .6, .8, 12.]])
        for start in (0., .5):
            ctrl.reset(start)
            state, prev, phase = model.initial(1), q, torch.tensor([start])
            for tick in range(10):
                now = tick * gait.DT
                fresh = tick in (0, 4, 9)
                if fresh:
                    depth = .4 + torch.rand(1, 42, 72)
                    stamp = now - (.03 if tick == 0 else .06)
                angles = ctrl.step(time_s=now, omega=omega[0], gravity=gravity[0], q=q[0], qd=qd[0],
                                   command=command[0], depth_m=depth[0] if fresh else None,
                                   depth_time_s=stamp if fresh else None)
                obs = dict(proprio=student_observation(omega, gravity, q, qd, prev, phase),
                           command=command, depth=depth, fresh=torch.tensor([fresh]),
                           depth_age_s=torch.tensor([now - stamp]))
                mean, state, _ = model.sample_inplace(obs, state, [0] if fresh else [])
                phase = (phase + gait.DT * 3.2) % 1.
                prev = model.decode(mean)
                torch.testing.assert_close(ctrl.memory, state, rtol=1.e-4, atol=5.e-6)
                torch.testing.assert_close(torch.as_tensor(angles), prev[0], rtol=1.e-4, atol=5.e-6)
