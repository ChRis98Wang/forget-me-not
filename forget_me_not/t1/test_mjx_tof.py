"""Full-grid capture and async frame scheduling, independent of Warp hardware."""
import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np

from . import depth
from .env import T1Env


@unittest.skipUnless(importlib.util.find_spec("jax"), "Install the optional MJX dependencies")
class MJXDepthTests(unittest.TestCase):
    def test_sparse_capture_keeps_world_order_and_tail(self):
        import jax
        from .mjx_task import _capture_due

        @jax.jit
        def capture(mask, old):
            return _capture_due(mask, old, lambda ids: ids[:, None].astype(old.dtype))

        worlds = np.arange(103)
        cached = np.full((len(worlds), 1), -1., np.float32)
        for mask in (worlds < 0, worlds >= 0, worlds % 3 == 0, worlds == 102):
            result = capture(mask, cached)
            np.testing.assert_array_equal(result[:, 0], np.where(mask, worlds, -1.))

    def test_full_grid_observation_and_partial_reset(self):
        import jax
        import jax.numpy as jnp
        from .mjx_task import Task

        cfg = dict(terrain="stones", approach_m=.50, camera="tof_v25")
        env = T1Env(**cfg, seed=42)
        env.reset()
        task = Task(env.model, cfg)
        self.assertEqual(task.rays.shape, (190 * 288, 3))
        raw = depth.render(env.model, env.data, camera=env.camera, raw=True)
        expected = depth.preprocess_tof(raw, camera=env.camera)

        def batch(x):
            return jnp.repeat(jnp.asarray(x, jnp.float32)[None], 3, axis=0)

        data = dict(qpos=batch(env.data.qpos), qvel=batch(env.data.qvel), xmat=batch(env.data.xmat))
        state = dict(layout=batch(env.boxes), stones=jnp.ones(3, bool), phase=jnp.zeros(3),
                     prev=jnp.zeros((3, 12)), steps=jnp.array([5, 0, 2]), stage=jnp.zeros(3, jnp.int32),
                     image=jnp.full((3, 42, 72), 4., jnp.float32))

        @jax.jit
        def observe(data, state, mask):
            return task.observe(SimpleNamespace(**data), state, reset_mask=mask)

        # World 0 already captured at step 5 when world 1 requested reset.
        result = observe(data, state, jnp.array([False, True, False]))
        np.testing.assert_array_equal(result["fresh"], [True, True, False])
        np.testing.assert_array_equal(np.asarray(result["depth"])[[0, 2]], 4.)
        np.testing.assert_allclose(result["depth"][1], expected, atol=2e-5)
