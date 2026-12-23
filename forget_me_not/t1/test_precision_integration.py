"""Exercise the Lab task and PPO without making Newton a CI dependency.

When the pinned runtime is present, use the real Lab backend. Otherwise replace
only the solver in a private test import with native MuJoCo for these short
spawn-patch trajectories. There is no production solver fallback.
"""
from contextlib import contextmanager
from importlib import metadata, util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from . import domain, gait, precision_terrain, runner
from .curriculum import EpisodeTracker
from .env import T1Env, _scene


class _NativePhysics:
    """Test harness for the clear start area. Contact attribution has its own Warp test."""

    def __init__(self, m, count, device, challenge, dr, graph, *, precision_walk=False):
        assert precision_walk and challenge == "toys" and device.type == "cpu" and not graph
        self.rows = [None]*count
        self.dr = dr
        self.overflow = SimpleNamespace(masks=lambda flags: (flags.any(0), flags.any(0)))

    def _read(self):
        def field(key):
            return torch.tensor(np.stack([getattr(row.data, key) for row in self.rows]), dtype=torch.float32)
        self.qpos = field("qpos")
        return SimpleNamespace(qpos=self.qpos, qvel=field("qvel"), xmat=field("xmat"),
                               site_xpos=field("site_xpos"))

    def update_layout(self, ids, state):
        for i in ids.tolist():
            old = self.rows[i]
            m = _scene(state["layout"][i].numpy(), "toys", rolling=self.dr is not None)
            d = mujoco.MjData(m)
            mapping = {m.geom(f"tile_{k}").id: owner for k, owner in enumerate(state["toy_object"][i].tolist())}
            row = SimpleNamespace(model=m, data=d, terrain="toys", substeps=10, _toys=mapping, dr=self.dr,
                                  _base=m.body("BASELINK").id, _last_ctrl=gait.HOME.copy(),
                                  _foot={m.geom("foot_"+leg).id: j for j, leg in enumerate(gait.LEGS)},
                                  toy_count=0, toy_peak=0., steps=0)
            if old is not None:
                if self.dr is not None:
                    row.dr_state = old.dr_state
                    domain.apply_native(m, d, row.dr_state)
                row.steps, row._last_ctrl = old.steps, old._last_ctrl
                d.qpos[:], d.qvel[:], d.time = old.data.qpos, old.data.qvel, old.data.time
                mujoco.mj_forward(m, d)
            self.rows[i] = row

    def reset(self, done, ids, state, starts, velocity, params):
        for i in ids.tolist():
            self.rows[i] = None
        self.update_layout(ids, state)
        for j, i in enumerate(ids.tolist()):
            row = self.rows[i]
            if self.dr is not None:
                row.dr_state = {k: v[i:i+1] for k, v in params.items()}
                domain.apply_native(row.model, row.data, row.dr_state)
            row.data.qpos[:], row.data.qvel[:] = starts[j], velocity[j]
            mujoco.mj_forward(row.model, row.data)
        return self._read()

    def advance(self, command, state, params):
        n = len(self.rows)
        contact = torch.zeros(n, 4, dtype=torch.bool)
        for i, row in enumerate(self.rows):
            row.toy_cooldown = state["cooldown"][i].numpy()
            support, _ = T1Env._physics(row, command[i].numpy())
            # The first 200 ms must stay in the safe spawn patch. These tests
            # cannot silently treat a toy collision as a clean footfall.
            assert row.tick_peak == 0.
            contact[i] = torch.as_tensor(support)
            state["cooldown"][i] = torch.as_tensor(row.toy_cooldown)
            row.steps += 1
        state.update(toy_touch=torch.zeros_like(contact), toy_body_touch=torch.zeros(n, dtype=torch.bool),
                     last_ctrl=command)
        flags = torch.zeros(n, dtype=torch.bool)
        return self._read(), contact, flags, flags.clone(), torch.zeros(10, n, dtype=torch.bool)


@contextmanager
def _module(name, module):
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous


@contextmanager
def _solver():
    try:
        pinned = metadata.version("isaaclab") == "3.1.0" and metadata.version("newton") == "1.9.0"
    except metadata.PackageNotFoundError:
        pinned = False
    if pinned:
        from .lab_env import LabEnv
        yield LabEnv
        return
    spec = util.spec_from_file_location(__package__ + "._lab_test", Path(__file__).with_name("lab_env.py"))
    module = util.module_from_spec(spec)
    with _module(__package__ + ".lab_physics", SimpleNamespace(Physics=_NativePhysics)):
        spec.loader.exec_module(module)
    with _module(__package__ + ".lab_env", module):
        yield module.LabEnv


@unittest.skipUnless(util.find_spec("warp"), "optional Warp runtime missing")
class PrecisionIntegration(unittest.TestCase):
    flags = ["--engine", "isaaclab", "--precision-walk", "--fmn-toys", "--device", "cpu",
             "--num-envs", "2", "--steps", "10", "--profile", "small", "--epochs", "1",
             "--minibatches", "1", "--iterations", "1", "--no-tensorboard", "--threads", "1"]

    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_goal_transition_and_partial_reset(self):
        args = runner.parser(True).parse_args([*self.flags, "--fresh"])
        _, _, cfg, course = runner.configure(args, {}, True)
        tracker = EpisodeTracker(2, cfg, course)
        with _solver() as lab:
            env = lab(2, cfg, 42, torch.device("cpu"), graph=False)
            self.addCleanup(env.close)
            obs = env.reset()
            self.assertEqual(obs["command"].shape, (2, 5))
            self.assertEqual(obs["clearance"].shape, (2, 196))
            self.assertEqual(env.state["layout"].shape, (2, precision_terrain.SLOTS, 5))
            self.assertTrue(torch.isfinite(obs["clearance"]).all())
            initial = obs["command"].clone()
            start = env.physics.qpos[0, :2].clone()
            env.state["goal"][0] = start
            obs2, metrics, done, _, _ = env.step_torch(torch.zeros(2, 12), tracker)
            self.assertFalse(done.any())
            self.assertTrue(metrics["waypoint_hit"][0])
            self.assertGreater((env.state["goal"][0] - start).norm(), .16)
            self.assertTrue(torch.isfinite(metrics["reward"]).all())
            self.assertEqual(env.state["steps"].tolist(), [1, 1])
            self.assertEqual(obs2["command"].shape, (2, 5))
            torch.testing.assert_close(obs["command"], initial)
            self.assertEqual(metrics["segment_done"].tolist(), [True, False])
            self.assertTrue(metrics["success"][0])
            self.assertGreater(env.state["remaining"][0], 0.)
            for _ in range(3):
                env.step_torch(torch.zeros(2, 12), tracker)
            # End lane zero on the same tick that lane one receives a new
            # frame. Replacing the observation must preserve both labels.
            env.state["remaining"][0] = .01
            obs2, metrics, done, timeout, _ = env.step_torch(torch.zeros(2, 12), tracker)
            self.assertEqual(done.tolist(), [True, False])
            self.assertEqual(timeout.tolist(), [True, False])
            self.assertEqual(metrics["segment_done"].tolist(), [True, False])
            before = {k: env.state[k][1].clone() for k in ("layout", "goal", "remaining", "phase")}
            labels = obs2["clearance"][1].clone()
            self.assertGreater(labels.abs().sum(), 0.)
            obs3 = env.reset_done(done, cfg)
            self.assertEqual(env.state["steps"].tolist(), [0, 5])
            self.assertEqual(obs3["fresh"].tolist(), [True, True])
            torch.testing.assert_close(obs3["clearance"][1], labels)
            for key, value in before.items():
                torch.testing.assert_close(env.state[key][1], value)
            torch.testing.assert_close(obs3["pose"][1], obs2["pose"][1])

    def test_packed_ppo_checkpoint_and_resume(self):
        with TemporaryDirectory() as path, _solver():
            flags = ["server", *self.flags, "--out", path]
            runner.main([*flags, "--fresh"])
            runner.main(flags)
            ckpt = torch.load(Path(path)/"latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["iteration"], 2)
            self.assertEqual(ckpt["total_samples"], 40)
            self.assertTrue(ckpt["env"]["precision_walk"])
            self.assertEqual(ckpt["training"]["replay"], "packed")
            self.assertEqual(ckpt["training"]["toy_objective"], precision_terrain.OBJECTIVE)
            rows = list(map(json.loads, (Path(path)/"metrics.jsonl").read_text().splitlines()))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual((row["level"], row["numeric_reset"], row["ppo_steps"]), (4, 0, 1))
                self.assertTrue(np.isfinite(row["clearance_mae_mm"]))
                self.assertTrue(np.isfinite(row["loss"]))
                self.assertLess(row["first_minibatch_kl"], 1.e-4)
