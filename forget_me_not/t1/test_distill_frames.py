"""Compact ToF rollouts preserve online frame order and the student update."""
import unittest

import torch

from . import distill_ppo, train
from .distill_aux import MemoryHeads
from .distill_frames import DepthFrames
from .distill_loss import update_student
from .distill_policy import JointStudent
from .packed import packed_replay


class DepthFramesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_order_held_mutation_and_no_arrivals(self):
        buffer = DepthFrames()
        image = torch.zeros(3, 2, 4)
        for i, ids in enumerate(([2, 0], [], [0], [2], [2, 0, 1]), 1):
            image.fill_(i)
            buffer.append(image, torch.tensor(ids, dtype=torch.long), ids)
        image.fill_(torch.nan)
        frames = buffer.pack()
        expected = torch.tensor([[1., 5., 1.], [3., 0., 4.], [5., 0., 5.]])
        torch.testing.assert_close(frames, expected[..., None, None].expand(3, 3, 2, 4))
        buffer.append(image, torch.empty(0, dtype=torch.long), [])
        torch.testing.assert_close(buffer.pack(), torch.zeros(1, 3, 2, 4))

    def test_compact_replay_and_gradients(self):
        for sync, ppo in ((False, None), (True, distill_ppo.PPOConfig(epochs=1, target_kl=0.))):
            with self.subTest(sync=sync):
                self.compare(sync, ppo)

    def compare(self, sync, ppo):
        torch.manual_seed(123)
        model = JointStudent(sync_read=sync)
        model.critic.requires_grad_(ppo is not None)
        heads = MemoryHeads(model.actor.memory_dim, .02, .05, .25, foothold_weight=.01)
        optimizer = train.make_optimizer(model, 0.)
        optimizer.add_param_group(dict(params=heads.parameters()))
        initial = model.initial(4)
        frames = DepthFrames()
        steps = 9
        def rand(*shape):
            return torch.rand(steps, 4, *shape)
        batch = dict(proprio=rand(44), command=rand(5), depth=.3 + rand(42, 72),
                     fresh=rand() < 0, done=rand() < 0, depth_age_s=rand() * .12,
                     choice=rand(model.actor.long_term_length) < 0, valid=rand() > 0,
                     teacher=model.home + .1 * rand(12), motion=rand(3) * .001, swing=rand(4) > .5,
                     takeover=rand() < 0, terrain_target=rand(324), contact_target=rand(),
                     teacher_risk=rand(), foothold_delta=rand(4, 2), foothold_valid=rand(4) > .2)
        # A reset adds an early frame, another lane has no arrivals, and
        # quarantine forces noncontiguous indexing in the first replay chunk.
        batch["fresh"][[0, 3, 8], 0] = True
        batch["fresh"][[2, 7], 2] = True
        batch["done"][2, 0] = True
        batch["valid"][:, 1] = False
        for image, fresh in zip(batch["depth"], batch["fresh"]):
            ids = fresh.nonzero().flatten()
            frames.append(image, ids, ids.tolist())
        if ppo is not None:
            with torch.no_grad():
                means = packed_replay(model, initial, batch)["mean"]
                batch["action"], batch["logp"] = distill_ppo.sample_action(means, ppo.std)
            batch.update(reward=rand(), bootstrap=torch.rand(4))
        else:
            batch["takeover"][:, 2] = True
        compact = dict(batch, depth_frames=frames.pack())
        del compact["depth"]

        def update(data):
            stats = update_student(model, optimizer, initial, data, 3, heads=heads,
                                   swing_weight=2., delta_weight=.3, ppo=ppo)
            grads = [p.grad.clone() for module in (model, heads)
                     for p in module.parameters() if p.grad is not None]
            return stats, grads

        stats, grads = update(batch)
        actual, compact_grads = update(compact)
        self.assertEqual(stats.keys(), actual.keys())
        for key in stats:
            self.assertAlmostEqual(stats[key], actual[key], delta=1.e-5, msg=key)
        self.assertGreater(len(grads), 0)
        torch.testing.assert_close(grads, compact_grads, rtol=1.e-4, atol=5.e-6)
        compact["depth_frames"] = compact["depth_frames"][:-1]
        with self.assertRaisesRegex(ValueError, "every fresh frame"):
            update(compact)
