"""V5 slot alignment, candidate coordinates, causal scoring and PPO parity."""
import math
import unittest
from unittest.mock import patch

import torch

from . import foothold_memory as fm, spatial_tof, train
from .policy import T1Policy
from .packed import packed_replay
from .rollout_kv import RolloutKV
from .test_spatial_tof import _scene


def policy(profile="small"):
    torch.manual_seed(245)
    model = T1Policy(profile, "waypoint", "tof_v25")
    model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
    model.enable_spatial_toys()
    model.enable_foothold_memory()
    return model


def fill(model, state, *, score=.75):
    a = model.actor
    _, n, tau, accumulated = a._split_selection(state)
    _, flags, _, _ = a._unpack(state[None])
    flags.fill_(1.)
    n.fill_(a.memory_length)
    tau.copy_(torch.arange(1, a.memory_length+1))
    accumulated.fill_(.5)
    patches = model.patch_bank(state)
    patches.copy_(fm.encode(state.new_full((1, 2, 12, 24), score)))
    a._split_pose(state)[:, 0] = -.59
    return patches


class FootholdMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_timestamp_shift_rotation_and_missing_history(self):
        history = torch.zeros(4, 3*fm.LAG_TICKS)
        history = fm.advance_history(history, torch.tensor([[.04, 0., 0.]]).expand(4, 3))
        history = fm.advance_history(history, torch.tensor([[0., 0., math.pi/2]]).expand(4, 3))
        ages = torch.tensor([0, 1, 2, 9])
        pose = fm.exposure_pose(history, ages)
        torch.testing.assert_close(pose[:3], torch.tensor(
            [[0., 0., 0.], [0., 0., -math.pi/2], [0., .04, -math.pi/2]]))
        self.assertTrue(pose[3].isnan().all())
        rows = torch.tensor([2, 0])
        torch.testing.assert_close(fm.exposure_pose(history, ages, rows), pose[rows])
        image = _scene(7.5, 0., box=(.82, .14, .05)).expand(4, -1, -1)
        pose[1] = torch.tensor([-.04, 0., 0.])
        relief, feet = spatial_tof.foothold_grids(image, exposure_pose=pose)
        torch.testing.assert_close(relief, spatial_tof.relief_grid(image), rtol=0., atol=0.)
        torch.testing.assert_close(feet[1, :, :-1], feet[0, :, 1:], rtol=0., atol=1.e-5)
        self.assertFalse(feet[3].any())

    @torch.no_grad()
    def test_hidden_footholds_after_full_bank_competition(self):
        # Identical attention scores in both runs. Only one recorded view
        # contains a useful patch. The new FIFO images are all unknown.
        model = policy()
        actor = model.actor
        actor.odo_head.weight.zero_()
        actor.odo_head.bias.zero_()
        state = model.initial(1)
        bank = fill(model, state, score=0.)
        view = _scene(7.5, 0., box=(.76, .16, .05))
        bank[0, actor.long_term_length] = fm.encode(spatial_tof.foothold_grids(view[None])[1])[0]
        actor._split_selection(state)[3][:, actor.long_term_length] = .35
        args = torch.zeros(1, 44), torch.zeros(1, 5), view[None].fill_(6.), torch.tensor([True])
        scores = {}
        for mode in ("full", "attention"):
            model.foothold_mode = mode
            live = state.clone()
            for _ in range(45):
                model.sample_inplace(*args, live)
            scores[mode] = model.held_footholds(live)
        self.assertLess(scores["full"][0, 0, 3, 3], -.25)
        self.assertGreater(scores["full"][0, 1, 3, 3], .25)
        self.assertFalse(scores["attention"].any())

    def test_quantized_random_gather_is_finite_and_lane_local(self):
        torch.manual_seed(245)
        scores = torch.rand(4, 200, 2*fm.CELLS)*2.-1.
        scores[:, -1, :3] = torch.tensor([1., 0., -1.])
        bank = fm.encode(scores.flatten(0, 1)).view(4, 200, fm.WIDTH)
        self.assertTrue(torch.isfinite(bank).all())
        self.assertLess(bank.max(), 2**24)
        keys = torch.arange(2*fm.CELLS)[None, None] + torch.arange(200)[None, :, None]*(3*fm.WIDTH)
        ids = torch.tensor([3, 0])
        decoded = fm.read_words(bank, ids, keys.expand(2, -1, -1))
        torch.testing.assert_close(decoded, scores[ids], rtol=0., atol=.5/127.+1.e-6)
        torch.testing.assert_close(fm.read_words(bank, None, keys.expand(4, -1, -1)), scores,
                                   rtol=0., atol=.5/127.+1.e-6)

    def test_two_axes_and_wheel_yaw_gate(self):
        bank = torch.zeros(3, 200, fm.WIDTH)
        score = torch.zeros(3, 2, 12, 24)
        score[:, 0, 5, 16] = 1.
        score[:, 1, 5, 15] = .75
        bank[:, 0] = fm.encode(score)
        tags = torch.zeros(3, 3, 200)
        # Put the FL and RL anchors at x=.78 in their own recorded view.
        tags[0, 0, 0] = -.60
        tags[1, 0, 0] = -.96
        # A 90-degree view sees the same rear point, but cannot verify a
        # transverse wheel footprint at the new heading.
        tags[2, :, 0] = torch.tensor([-.18+.14, .134065-.78, math.pi/2])
        q = torch.zeros(3, 200)
        q[:, 0] = 1.
        feet = fm.read(bank, None, tags, q, fm.candidates("cpu")).view(3, 4, 7, 7)
        self.assertGreater(feet[0, 0, 3, 3], .95)
        self.assertFalse(feet[0, 1:].any())
        self.assertGreater(feet[1, 2, 3, 3], .7)
        self.assertFalse(feet[2, 2:].any())

    @torch.no_grad()
    def test_writes_eviction_and_empty_views(self):
        model = policy()
        a = model.actor
        state = model.initial(2)
        bank = fill(model, state)
        long = a.long_term_length
        # Departing patch contains actual safe options and obstacle evidence.
        # Matching attention, but the other lane offers no useful observation.
        mixed = torch.ones(1, 2, 12, 24)
        mixed[..., :6] = -1.
        bank[0, long] = fm.encode(mixed)[0]
        bank[1, long] = 0.
        _, _, _, score = a._split_selection(state)
        score[:, long] = .35
        departing = bank[:, long].clone()
        x = [torch.zeros(2, 44), torch.zeros(2, 5), torch.full((2,42,72), 6.), torch.ones(2, dtype=torch.bool)]
        _, now, aux = model.act(*x, state)
        chosen = aux["choice"]
        self.assertEqual(chosen.sum(1).tolist(), [1, 0])
        torch.testing.assert_close(model.patch_bank(now)[0, :long][chosen[0]][0], departing[0])
        torch.testing.assert_close(model.patch_bank(now)[:, long:-1], bank[:, long+1:])
        self.assertFalse(model.patch_bank(now)[:, -1].any())
        torch.testing.assert_close(bank[:, long], departing)
        replay = model.act(*x, state, replay_choice=torch.zeros_like(chosen))[1]
        torch.testing.assert_close(model.patch_bank(replay)[:, :long], bank[:, :long])
        # Offline ablations isolate eviction from exposing the scores.
        model.foothold_mode = "attention"
        _, plain, aux = model.act(*x, state)
        self.assertFalse(aux["choice"].any())
        torch.testing.assert_close(model.held_footholds(plain), model.held_footholds(now))
        self.assertGreater(model.held_footholds(plain).max(), .25)
        model.foothold_mode = "off"
        _, blind, aux = model.act(*x, state)
        self.assertFalse(aux["choice"].any())
        self.assertFalse(model.held_footholds(blind).any())
        torch.testing.assert_close(plain[:, -27:], blind[:, -27:])
        # Matching attention and a duplicate view give less credit than
        # new terrain. The original attention scores remain unchanged.
        quality = torch.ones(2, 200)
        pose = torch.zeros(2, 3, 200)
        pose[0, 0, long] = .2
        bonus = fm.retention(quality, pose, quality.bool(), quality, long)
        self.assertGreater(bonus[0, -1], bonus[1, -1])
        self.assertAlmostEqual(float(score[0, long]), .35, places=5)

    @torch.no_grad()
    def test_visible_to_hidden_over_fifo_and_reset(self):
        model = policy()
        a = model.actor
        state = model.initial(2)
        zeros = torch.zeros(2, 44), torch.zeros(2, 5)
        fresh = torch.ones(2, dtype=torch.bool)
        depth = torch.stack([_scene(7.5, 0., box=(.76, .16, .05)), _scene(7.5, 0.)])
        _, state, _ = model.sample_inplace(*zeros, depth, fresh, state)
        self.assertFalse(model.held_footholds(state).any())
        old = model.patch_bank(state)[:, -1].clone()
        # New images cannot see the original ground. The old patch must
        # survive promotion into long-term memory and an odometry update.
        for _ in range(44):
            _, state, _ = model.sample_inplace(*zeros, depth.new_full(depth.shape, 6.), fresh, state)
        torch.testing.assert_close(model.patch_bank(state)[:, 0], old)
        a._split_pose(state)[:, :, 0] = torch.tensor([-.58, 0., 0.])
        query, _ = fm.lookup(a, state, model.patch_bank(state), torch.zeros(2,3), None, fm.candidates("cpu"))
        feet = query.reshape(2,4,7,7)
        self.assertLess(feet[0,0,3,3], -.25)
        self.assertGreater(feet[1,0,3,3], .25)
        self.assertGreater(feet[0,1,3,3], .25)
        state[0] = 0.
        query2, _ = fm.lookup(a, state, model.patch_bank(state), torch.zeros(2,3), None, fm.candidates("cpu"))
        self.assertFalse(query2[0].any())
        torch.testing.assert_close(query2[1], query[1])

    @torch.no_grad()
    def test_fresh_partial_reset_and_kv_match_deployment(self):
        for profile in ("small", "paper"):
            with self.subTest(profile=profile):
                self.check_cache(profile)

    def check_cache(self, profile):
        model = policy(profile)
        a = model.actor
        state = model.initial(5)
        fill(model, state)
        live = state.clone()
        kv = RolloutKV(a, live)
        kv.chunk = 2
        depth = _scene(7.5, 0., box=(.75,.12,.05)).expand(5,-1,-1)
        for t, active in enumerate(([0,1,2,3,4], [], [1,4], [1,2,3,4], [0,1,2,3,4])):
            if t == 2:
                state[1] = live[1] = 0.
                kv.reset(torch.tensor([1]))
            ids = torch.tensor(active, dtype=torch.long)
            fresh = torch.zeros(5, dtype=torch.bool)
            fresh[ids] = True
            before = model.held_footholds(state).clone()
            args = torch.randn(5,44), torch.randn(5,5), depth, fresh
            age = torch.tensor([0, 4, 2, 5, 6])
            expected, state, aux = model.act(*args, state, depth_age=age)
            actual, live, choice = model.sample_inplace(*args, live, ids, kv=kv, depth_age=age)
            torch.testing.assert_close(expected, actual, atol=3.e-5, rtol=2.e-4)
            torch.testing.assert_close(live, state, atol=3.e-5, rtol=2.e-4)
            torch.testing.assert_close(choice, aux["choice"])
            torch.testing.assert_close(model.held_footholds(live)[~fresh], before[~fresh])

    def test_collection_uses_exact_cached_observations_bootstrap_and_gradients(self):
        model = policy()
        cfg = dict(terrain="toys", camera="tof_v25", stable=True, difficulty=.4, command_mode="waypoint")
        stream = train.Stream.start(model, 3, cfg, 42)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 2
        fill(model, stream.state)
        initial, batch = train.collect(model, stream, 12, compact=True)
        self.assertEqual(initial.shape[-1], model.actor.state_dim + model.depth_dim)
        self.assertGreater(batch["foothold_frames"][0].abs().max(), .25)
        self.assertFalse(batch["foothold_frames"][1:, 1].any())
        with patch.object(spatial_tof, "foothold_grids", side_effect=AssertionError("recompute")):
            out = packed_replay(model, initial, batch)
            logp = train._distribution(model, out["mean"]).log_prob(batch["raw"]).sum(-1)
            torch.testing.assert_close(logp, batch["old_logp"], rtol=1.e-5, atol=1.e-5)
            out["mean"].square().sum().backward()
            for enc in (model.actor.memory_encoder, model.actor.residual_encoder):
                self.assertGreater(enc[0].weight.grad[:, -223:-27].abs().sum(), 0.)
            for key in ("height", "velocity", "pose", "target_step"):
                batch[key].fill_(torch.nan)
            batch["clearance"] = torch.full((12, 3, 196), torch.nan)
            torch.testing.assert_close(packed_replay(model, initial, batch)["mean"], out["mean"])
            del batch["foothold_frames"]
            with self.assertRaisesRegex(ValueError, "recorded"):
                packed_replay(model, initial, batch)
