"""Check batched Newton staging against the previous 2 ms loop on CPU."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import challenges, domain

if importlib.util.find_spec("warp"):
    import warp as wp
    from . import lab_substeps as ops
else:
    ops = None


@unittest.skipIf(ops is None, "optional Warp runtime missing")
class Substeps(unittest.TestCase):
    def setUp(self):
        self.clock = torch.arange(10, dtype=torch.int32)
        self.rng = torch.Generator().manual_seed(42)

    def test_controls(self):
        n = 36
        params = dict(delay=torch.tensor([4, 5, 6, 7, 8, 10], dtype=torch.int32).repeat(6),
                      push_tick=torch.tensor([500, 506, 508, 510, 512, 519], dtype=torch.int32).repeat(6),
                      wrench=torch.randn(n, 6, generator=self.rng))
        steps = torch.tensor([49, 51, 55, 201, 205, 351], dtype=torch.int32).repeat_interleave(6)
        prev, command = torch.randn(2, n, 12, generator=self.rng)
        commands, forces = ops.controls(self.clock, params, steps, prev, command)
        for i in range(10):
            issued = torch.where((i < params["delay"])[:, None], prev, command)
            t = steps * 10 + i - params["push_tick"]
            active = (t >= 0) & (t % domain.PUSH_PERIOD < domain.PUSH_DURATION)
            sign = torch.where((t // domain.PUSH_PERIOD) % 2 == 0, 1., -1.)
            force = params["wrench"] * (sign * active)[:, None]
            force[:, 2].abs_()
            torch.testing.assert_close(commands[i], issued, atol=0., rtol=0.)
            torch.testing.assert_close(forces[i], force, atol=0., rtol=0.)

    def test_toy_refractory_period(self):
        cooldown = torch.arange(11, dtype=torch.int32).repeat(128, 1)
        for _ in range(5):
            history = torch.rand(10, *cooldown.shape, generator=self.rng)
            history[:, :3] = challenges.TOY_THRESHOLD
            history[[0, 1, 9], 0] = 5.
            history[9, 1] = 3.
            history[0, 3, 0] = float("nan")
            actual = ops.toy_contacts(self.clock, history, cooldown)
            events = torch.zeros(len(cooldown), dtype=torch.int32)
            peak = torch.zeros(len(cooldown))
            for forces in history:
                active = forces > challenges.TOY_THRESHOLD
                events += (active & (cooldown == 0)).sum(-1)
                cooldown = torch.where(active, 10, (cooldown - 1).clamp_min(0))
                peak = torch.maximum(peak, forces.amax(-1))
            torch.testing.assert_close(actual, (cooldown, events, peak), equal_nan=True, atol=0., rtol=0.)

    def test_transient_faults_and_recovery(self):
        qpos, q = torch.randn(2, 8, 21, generator=self.rng)
        qvel, qacc, qd, warm = torch.randn(4, 8, 20, generator=self.rng)
        rest = q[-1].clone()
        history = torch.zeros(10, len(q), dtype=torch.int32)
        history[2, 0] = 256
        history[2, 1] = 512
        failed = torch.zeros(len(q), dtype=torch.bool)
        with wp.ScopedDevice("cpu"):
            guard = ops.Guard(qpos, qvel, qacc, rest, q, qd, warm)
            guard.tick(history, failed)
            for i in range(10):
                if i == 3:
                    qpos[2, -1] = qvel[3, 0] = float("nan")
                    qacc[4, -1] = float("inf")
                    qvel[5, -1], qvel[6, -1] = -1001., 1000.
                else:
                    qpos.zero_()
                    qvel.zero_()
                    qacc.zero_()
                q.fill_(3.)
                qd.fill_(1.)
                warm.fill_(2.)
                guard.check(i, 256)
                self.assertEqual(failed.tolist(), [i >= 2, False] + [i >= 3]*4 + [False]*2)
                torch.testing.assert_close(q[failed], rest.expand(int(failed.sum()), -1))
                self.assertTrue((q[~failed] == 3.).all())
                self.assertFalse(qd[failed].any() or warm[failed].any())
                self.assertTrue((qd[~failed] == 1.).all() and (warm[~failed] == 2.).all())

    def test_upload_shapes_and_strides(self):
        for n in (0, 1, 64):
            x = np.arange(n * 21., dtype=np.float64).reshape(n, 21)
            fields = dict(q=x, partial=x[:, 2::2], joint=x[:, 6], scalar=np.ones(n, dtype=np.float32))
            staged = ops.upload_fields(fields, "cpu")
            for key, v in fields.items():
                torch.testing.assert_close(staged[key], torch.as_tensor(v, dtype=torch.float32))

    def test_fault_only_mask_keeps_host_and_replay_in_sync(self):
        # Load LabEnv against a stand-in solver without requiring an Isaac Lab install.
        spec = importlib.util.spec_from_file_location(__package__ + "._test_lab", Path(__file__).with_name("lab_env.py"))
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {__package__ + ".lab_physics": SimpleNamespace(Physics=object)}):
            spec.loader.exec_module(module)
        env = module.LabEnv.__new__(module.LabEnv)
        env.device, env.count, env.toys = torch.device("cpu"), 3, True
        env.faults = env.vision_steps = env.iteration = env.tick = 0
        env.ticks = np.array([0, 4, 0])
        env.params = env.fault_log = None
        env.state = dict(stage=torch.tensor([0, 2, 2]))
        env.task, env.physics, env.phase_timer, tracker = Mock(), Mock(), Mock(), Mock()
        env.task.targets.return_value = (None,)*5
        terminal = torch.tensor([False, True, True])
        metrics = dict(reward=torch.tensor([2., 4., float("nan")]), done=terminal, success=terminal,
                       timeout=torch.tensor([False, False, True]), arrived=terminal, gentle=terminal,
                       toy_events=torch.arange(3, dtype=torch.int32))
        env.task.finish.return_value = (env.state, metrics, torch.tensor([.25, 1., 1.]))
        fault = torch.tensor([False, False, True])
        env.physics.qpos = torch.zeros(3, 21)
        env.physics.advance.return_value = (None, None, None, fault.clone(), None)
        env.physics.overflow.masks.return_value = (fault, torch.zeros_like(fault))
        env._observe = lambda *_: {key: torch.ones(3, 1) for key in
                                   ("proprio", "command", "height", "velocity", "pose", "depth")}
        obs, info, done, timeout, fresh = env.step_torch(torch.zeros(3, 12), tracker)
        self.assertEqual([x.args[0] for x in env.phase_timer.mark.call_args_list], ["physics", "task", "observe"])
        self.assertEqual(done.tolist(), [False, True, True])
        self.assertFalse(timeout.any())
        self.assertEqual(fresh.tolist(), [1, 2])
        self.assertEqual(info["numeric_reset"].tolist(), [False, False, True])
        self.assertEqual(info["toy_events"].tolist(), [0, 1, 0])
        self.assertEqual(obs["depth"].flatten().tolist(), [1., 1., 0.])
        reward, end, reverse, progress, wins, arrived, gentle = tracker.step_arrays.call_args.args
        self.assertEqual(reward.tolist(), [2., 4., -8.])
        self.assertEqual(progress.tolist(), [.25, 1., 0.])
        for host, name in ((reward, "reward"), (end, "done"), (wins, "success"),
                           (arrived, "arrived"), (gentle, "gentle")):
            np.testing.assert_array_equal(host, info[name].numpy())
        for value in (reverse, wins, arrived, gentle):
            self.assertEqual(value.tolist(), [False, True, False])
