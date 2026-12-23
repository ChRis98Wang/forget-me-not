"""CPU parity checks for paired teacher planning and executed-transition labels."""
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import torch

from .distill_teacher import Teacher, _swept_probes, supervision_targets


@unittest.skipUnless(find_spec("t1") and find_spec("qyro_t1"), "Requires the Toy Lab checkout")
class FastTeacherTest(unittest.TestCase):
    @staticmethod
    def _scene(adaptive=True, n=17):
        from qyro_t1.leg_control import LegControl
        from t1 import leg_ik, robot, waypoints
        from t1.eth.foothold import FootholdPredictor
        from t1.eth.networks import Policy
        from t1.gait import gait_settings
        from t1.task import Task

        gait = gait_settings("trot-precision", teacher_speed=1.) if adaptive else gait_settings("cat-smooth")
        settings = dict(seed=2112, toys=64 if adaptive else 4, **gait)
        record = dict(adaptive_speed=adaptive, toy_shapes="rich" if adaptive else "classic")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27)
            state = dict(policy=Policy(56, 340, (512, 256, 128)).state_dict(),
                         fpm=FootholdPredictor(56, (128, 128)).state_dict())
            teacher = Teacher(2000, settings, state, record, "test")
        legs = LegControl()
        legs.task = Task("cpu", **settings, **record, dr_profile="deploy", waypoint_mode="fan")
        legs.n, legs.device, legs.settings = n, "cpu", settings
        legs.qpos, legs.qvel = torch.tensor(robot.QPOS0).repeat(n, 1), torch.zeros(n, 20)
        legs.qpos[:, 0] = torch.linspace(.05, 2.95, n)
        legs.phase = torch.arange(n).float() / n
        legs.prev, legs.held = torch.full((n, 12), .25), torch.zeros(n, 4, 7)
        legs._env = SimpleNamespace(max_episode_length=900, episode_length_buf=torch.arange(n))
        legs.external_block = torch.arange(n) % 5 == 2
        legs.actuated = torch.tensor(robot.ACTUATED_INDICES)
        legs.lo, legs.hi = [x.flatten() for x in leg_ik.limits(legs.prev)]
        legs.route = waypoints.FanSampler(3, False, "cpu").initial(legs.state())
        teacher.bind(legs)
        return teacher, legs

    def test_delayed_action_true_lock_and_hold(self):
        from t1 import world_reference

        for adaptive in (False, True):
            teacher, legs = self._scene(adaptive)
            before, measured = legs.state(), legs.state()
            measured[0][:, 1] += .022
            measured[4][:, 0] += .13
            legs.held[::2] = world_reference.prepare(legs.task, before, legs.phase,
                                                     legs.held, route=legs.route)[::2]
            expected = teacher.angles(legs, measured)
            locked = world_reference.prepare(legs.task, before, legs.phase, legs.held, route=legs.route)
            swing = ~legs.task.gait.clock(legs.task.advance(legs.phase))[0]
            inputs = (measured, before, legs.prev, legs.phase, legs.held, legs.route,
                      legs.remaining, legs.external_block)
            # No dynamic state may escape into graph capture via legs.
            legs.prev = legs.phase = legs.held = legs.route = legs.qpos = legs._env = legs.external_block = None
            with patch.object(world_reference, "prepare", wraps=world_reference.prepare) as prepare:
                actual = teacher.plan_step(legs, *inputs)
            self.assertEqual(prepare.call_count, 1)
            torch.testing.assert_close(actual, (expected, locked, swing), atol=0, rtol=0)

    def test_risk_sweep_and_terrain_labels(self):
        from t1 import robot
        from t1.contact_risk import ContactRisk

        _, legs = self._scene()
        task, before, after = legs.task, legs.state(), legs.state()
        toy = task.toys[0]
        before[0][0, :2] += torch.tensor([toy.x, toy.y]) - task.feet(before)[0, 0, :2]
        after[0][:, 0] += .08
        after[4][:, 2] -= .07
        kwargs = dict(terrain=True, contact=True, risk=ContactRisk())
        episode = dict(toy_contact_s=legs.phase)
        native = task.path_clearance(before, after, sweep=True)[2]
        torch.testing.assert_close(_swept_probes(task, before, after), native, atol=0, rtol=0)
        expected = supervision_targets(task, before, after, episode, **kwargs)
        with patch.object(robot, "toy_probes", wraps=robot.toy_probes) as fk, \
                patch.object(task.toy_field, "query", wraps=task.toy_field.query) as query:
            actual = supervision_targets(task, before, after, episode, fast=True, **kwargs)
        self.assertEqual((fk.call_count, query.call_count), (1, 1))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @staticmethod
    def _control(wired, **kwargs):
        import runpy
        import sys

        # Exercise the real JointControl without importing the Isaac Lab runtime.
        with patch.dict(sys.modules, {"qyro_t1.lab_env": SimpleNamespace(LabEnv=object)}):
            control = runpy.run_module(f"{__package__}.distill_env")["JointControl"]
        return control(wired, True, **kwargs)

    def test_pending_plan_is_single_use_and_reset_discards_it(self):
        from qyro_t1.leg_control import LegControl
        from t1 import world_reference

        teacher, wired = self._scene()
        legs = self._control(wired)
        legs.feedback = legs.episodes = legs.wheel_labels = Mock()
        legs.feedback.observe.return_value = legs.state()
        legs._observed = None
        legs.state = Mock(wraps=legs.state)
        measured, before = legs.plan_inputs()
        angles, plan, _ = teacher.plan_step(legs, measured, before, legs.prev, legs.phase,
                                            legs.held, legs.route, legs.remaining, legs.external_block)
        legs.pending_plan = before, plan
        with patch.object(world_reference, "prepare", wraps=world_reference.prepare) as prepare:
            legs.process_actions(angles)
            legs.state.assert_called_once()
            legs.feedback.observe.assert_called_once_with(before)
            self.assertIs(legs.before, before)
            self.assertIs(legs.held, plan)
            self.assertIsNone(legs.pending_plan)
            prepare.assert_not_called()
            # Lab samples the new sensor values during partial reset.
            legs._observed = measured
            self.assertIs(legs.plan_inputs()[0], measured)
            legs.feedback.observe.assert_called_once()
            legs.process_actions(angles)
            prepare.assert_called_once()
        legs.pending_plan = before, plan
        with patch.object(LegControl, "reset"):
            legs.reset(torch.tensor([2, 3]))
            self.assertIsNone(legs.pending_plan)
            torch.testing.assert_close(legs.last_reset_ids, torch.tensor([2, 3]))
            legs.reset()
            torch.testing.assert_close(legs.last_reset_ids, torch.arange(legs.n))

    def test_label_graph_inputs_and_optional_heads(self):
        from t1.contact_risk import ContactRisk
        from t1 import world_reference
        from .distill_speed import _clone

        _, wired = self._scene()
        for terrain, contact, foothold in ((True, True, True), (False, True, False),
                                          (False, False, True), (False, False, False)):
            legs = self._control(wired, terrain=terrain, contact=contact, foothold=foothold)
            legs.before = legs.state()
            legs.before[0][:, 0] -= .06
            legs.held = world_reference.prepare(legs.task, legs.before, legs.phase,
                                                 legs.held, route=legs.route)
            legs.risk = ContactRisk() if terrain else None
            contact_s = torch.linspace(0., .02, legs.n)
            expected = legs._label_step(legs.before, legs.state(), legs.held, contact_s)
            legs.fast_distill = True
            legs.label_graph = Mock()
            legs.label_graph.run.side_effect = lambda fn, *args: _clone(fn(*_clone(args)))
            legs.episodes = Mock()
            legs.episodes.finish_step.return_value = {"toy_contact_s": contact_s}
            legs.sample_forces = Mock(return_value=torch.zeros(legs.n, 13, 4))
            legs.accum = 0.
            legs.finish_step()
            self.assertEqual(legs.label_graph.run.call_count, int(bool(expected)))
            torch.testing.assert_close({k: legs.info[k] for k in expected}, expected, atol=0, rtol=0)
