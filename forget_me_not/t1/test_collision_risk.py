"""V6 causal targets, matched FMN slots and replay on asynchronously resetting lanes."""
import math
import unittest
from unittest.mock import patch
from importlib.util import find_spec

import numpy as np

import torch

from . import collision_risk as risk, foothold_memory as fm, train
from .packed import _frame_schedule, packed_replay
from .rollout_kv import RolloutKV
from .test_foothold_memory import policy
from .test_spatial_tof import _scene


def model(profile="small"):
    m = policy(profile)
    m.enable_collision_probability()
    return m


class RiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_nested_boundary_bins_and_padded_gradients(self):
        x = torch.zeros(1, 2, 4, 3)
        x[0, 1] = float("nan")
        x.requires_grad_()
        gap = torch.tensor([[[-.01, 0., .0099, .01], [float("nan")]*4]])
        valid = torch.tensor([[True, False]])
        loss = risk.loss(x, valid, gap)
        self.assertAlmostEqual(loss.item(), math.log(3.), places=6)
        loss.backward()
        self.assertEqual(x.grad[0, 0].argmin(-1).tolist(), [0, 0, 1, 2])
        self.assertFalse(x.grad[0, 1].any())
        p = risk.probabilities(torch.randn(16, 196, 3)*15.)
        self.assertTrue(((p >= 0.) & (p <= 1.)).all())
        self.assertTrue((p[..., 1] >= p[..., 0]).all())

    def test_horizon_does_not_leak_across_reset_fault_or_cut(self):
        done = torch.zeros(20, 3, dtype=torch.bool)
        touch = torch.zeros(20, 3, 4, dtype=torch.bool)
        touch[0, :, 0] = touch[9, :, 1] = touch[10, :, 2] = touch[19, :, 3] = True
        done[9, 1:] = True
        fault = torch.zeros_like(done)
        fault[9, 2] = True
        y, valid = risk.contact_targets(touch, done, fault)
        self.assertEqual(valid.sum(0).tolist(), [11, 2, 1])
        self.assertEqual(y[0, 0].tolist(), [True, True, False, False])
        self.assertEqual(y[1, 0].tolist(), [False, True, True, False])
        self.assertEqual(y[10, 1].tolist(), [False, False, True, True])
        self.assertTrue(valid[0, 1] and not valid[0, 2])
        self.assertFalse(y[~valid].any())
        self.assertFalse(risk.contact_targets(touch[:9], done[:9], fault[:9])[1].any())
        logits = torch.zeros_like(y, dtype=torch.float32, requires_grad=True)
        loss = risk.contact_loss(logits.transpose(0, 1), valid.T, y.transpose(0, 1))
        loss.backward()
        self.assertLess(logits.grad[0, 0, 1], 0.)
        self.assertGreater(logits.grad[0, 0, 2], 0.)
        self.assertFalse(logits.grad[~valid].any())
        self.assertEqual(risk.contact_loss(logits, valid & False, y).item(), 0.)

    def test_native_200ms_window_uses_issue_time_and_pools_by_limb(self):
        from . import precision_eval as ev
        flags = np.zeros((14, 4), dtype=bool)
        flags[0, 2], flags[9, 2], flags[10, 0] = True, True, True
        scores = [(0, np.array([0., 0., 1., 0.])), (5, np.ones(4))]
        # The second forecast is censored. Two contacts of the same wheel
        # inside the first horizon count only once.
        measured = ev._contact_summary(scores, flags)
        self.assertEqual(measured["contact200_candidates"], 4)
        self.assertEqual(measured["contact200_positives"], 1)
        self.assertEqual(measured["contact200_brier"], 0.)
        row = dict(result="timeout", clean_success=False, distance_m=0., path_m=0., peak_n=1., direction_deg=0.)
        pooled = ev.summarize([dict(row, **measured), dict(row, **ev._contact_summary(scores, flags[:9]))])
        self.assertEqual(pooled["contact200_prevalence"], .25)
        self.assertEqual(pooled["contact200_brier_skill"], 1.)

    @unittest.skipUnless(find_spec("warp"), "optional Warp CPU renderer unavailable")
    def test_static_probe_independent_labels(self):
        from .probe_collision import sample
        feet, gap = sample(12, 42, 2.)
        self.assertEqual(tuple(feet.shape), (12, 196))
        self.assertTrue(torch.isfinite(gap).all())
        self.assertTrue((gap <= 0).any() and (gap >= .01).any())
        # Sensor values change under a pose-tag perturbation, labels must not.
        shifted, target = sample(12, 42, 5.)
        torch.testing.assert_close(target, gap)
        self.assertFalse(torch.equal(shifted, feet))

    def test_synchronized_storage_and_spatial_retrieval(self):
        m = model()
        bank = m.patch_bank(m.initial(3))
        self.assertEqual(bank.shape, (3, 200, fm.WIDTH+196+4))
        scores = torch.rand(2, 2, 12, 24)
        prob = torch.rand(2, 196, 2).sort(-1).values
        contact = torch.rand(2, 4)
        packed = risk.store(fm.encode(scores), prob, torch.ones(2, 196), contact)
        ids = torch.tensor([2, 0])
        choice = torch.zeros(2, 160, dtype=torch.bool)
        choice[0, 81] = True
        bank[ids, 160] = packed
        fm.advance(bank, ids, 160, choice, torch.zeros_like(packed))
        torch.testing.assert_close(bank[2, 81], packed[0])
        self.assertFalse(bank[:2].any())
        torch.testing.assert_close(bank[2, 81, -5:-1], contact[0])
        # Verify that adding extra probability words preserved the signed
        # V5 geometry and the exact slot stride, even for a nonzero slot.
        indices = 81*bank.shape[-1]*3 + torch.arange(fm.CELLS*2)[None]
        decoded = fm.read_words(bank, ids[:1], indices)
        torch.testing.assert_close(decoded, scores[:1].flatten(1), rtol=0., atol=.5/127.+1.e-6)
        poses = torch.zeros(2, 3, 200)
        mask = torch.zeros(2, 200, dtype=torch.bool)
        mask[:, 81] = True
        age = torch.ones_like(mask, dtype=torch.float32)*54.
        def read():
            return risk.recall(bank, ids, poses, mask, age, fm.candidates("cpu")).view(2, 4, 7, 7, 2)
        before = read()
        self.assertTrue((before[1] == -1.).all())
        torch.testing.assert_close(before[0].reshape(196, 2), prob[0], rtol=0., atol=.5/255.+1.e-6)
        poses[0, 0, 81] = -.02
        moved = read()
        torch.testing.assert_close(moved[0, :, :-1], before[0, :, 1:])
        self.assertTrue((moved[0, :, -1] == -1.).all())
        age[0, 81] = 321
        self.assertTrue((read() == -1.).all())

    @torch.no_grad()
    def test_history_reaches_policy_not_the_forecaster(self):
        m = model()
        m.actor.odo_head.weight.zero_()
        m.actor.odo_head.bias.zero_()
        s = m.initial(1)
        args = torch.zeros(1, 44), torch.zeros(1, 5), _scene(7.5, 0.)[None], torch.tensor([True])
        _, s, _ = m.act(*args, s)
        self.assertTrue((m.held_risk_memory(s) == -1.).all())
        # The same retrieved forecast must affect the token AND action path.
        token = []
        hook = m.actor.memory_encoder.register_forward_pre_hook(lambda mod, x: token.append(x[0].clone()))
        self.addCleanup(hook.remove)
        full, updated, _ = m.act(*args, s)
        torch.testing.assert_close(m.held_risk_memory(updated), m.held_risk(s), rtol=0., atol=.5/255.+1.e-6)
        m.risk_mode = "current"
        current, plain, _ = m.act(*args, s)
        self.assertFalse(torch.equal(full, current))
        self.assertFalse(torch.equal(token[0], token[1]))
        self.assertTrue((m.held_risk_memory(plain) == -1.).all())
        torch.testing.assert_close(m.held_risk(updated), m.held_risk(plain))
        torch.testing.assert_close(m.held_contact_risk(updated), m.held_contact_risk(plain))
        m.risk_mode = "off"
        blind, _, _ = m.act(*args, s)
        self.assertFalse(torch.equal(blind, current))

    @torch.no_grad()
    def test_paper_kv_rollout_matches_deployment_with_partial_reset(self):
        m = model("paper")
        state = m.initial(3)
        live = state.clone()
        kv = RolloutKV(m.actor, live)
        kv.chunk = 2
        age = torch.tensor([2, 6, 5])
        z = _scene(7.5, 0., box=(.82, .14, .05)).expand(3, -1, -1)
        for t, seq in enumerate(([0, 1, 2], [], [1, 2], [0, 1, 2], [1, 2])):
            if t == 3:
                state[2] = live[2] = 0.
                kv.reset(torch.tensor([2]))
            ids = torch.tensor(seq, dtype=torch.long)
            fresh = torch.zeros(3, dtype=torch.bool)
            fresh[ids] = True
            args = torch.randn(3, 44), torch.randn(3, 5), z, fresh
            before = m.held_risk(state).clone()
            y, state, aux = m.act(*args, state, depth_age=age)
            actual, live, _ = m.sample_inplace(*args, live, ids, kv=kv, depth_age=age)
            torch.testing.assert_close(y, actual, rtol=2.e-4, atol=3.e-5)
            torch.testing.assert_close(live, state, rtol=2.e-4, atol=3.e-5)
            torch.testing.assert_close(m.held_risk(live)[~fresh], before[~fresh])
            if t == 3:
                self.assertTrue((m.held_risk_memory(live)[2] == -1.).all())
                self.assertTrue((m.held_risk_memory(live)[0] >= 0.).any())

    def test_packed_prediction_replay_and_gradient_separation(self):
        m = model()
        cfg = dict(terrain="toys", camera="tof_v25", stable=True, difficulty=.4, command_mode="waypoint")
        stream = train.Stream.start(m, 3, cfg, 42)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 3
        train.collect(m, stream, 3, compact=True)
        initial, batch = train.collect(m, stream, 14, compact=True)
        sched = _frame_schedule(batch, len(batch["risk_frames"]))
        valid = sched.valid
        self.assertTrue((~valid).any())
        self.assertTrue((batch["risk_memory_frames"][:, 0] >= 0.).any())
        # Poison all labels. Replay action and risk must use only stored
        # observations, prior predictions and the current policy parameters.
        batch["clearance"] = torch.full((14, 3, 196), torch.nan)
        batch["contact_target"] = torch.ones(14, 3, 4, dtype=torch.bool)
        for key in ("height", "velocity", "pose", "target_step", "risk_frames", "contact_frames"):
            batch[key] = batch[key].clone()
        recorded = batch["risk_frames"].transpose(0, 1)[valid]
        motion = batch["contact_frames"].transpose(0, 1)[valid]
        for key in ("height", "velocity", "pose", "target_step", "risk_frames", "contact_frames"):
            batch[key].fill_(torch.nan)
        with patch.object(risk, "recall", side_effect=AssertionError("unexpected memory reconstruction")):
            out = packed_replay(m, initial, batch)
        torch.testing.assert_close(risk.probabilities(out["risk_logits"])[valid], recorded, rtol=1.e-5, atol=1.e-6)
        torch.testing.assert_close(out["motion_logits"].sigmoid()[valid], motion, rtol=1.e-5, atol=1.e-6)
        logp = train._distribution(m, out["mean"]).log_prob(batch["raw"]).sum(-1)
        torch.testing.assert_close(logp, batch["old_logp"], rtol=1.e-5, atol=1.e-5)
        out["mean"].square().sum().backward(retain_graph=True)
        self.assertGreater(m.risk_embedding[0].weight.grad.abs().sum(), 0.)
        self.assertTrue(all(p.grad is None for p in m.risk_head.parameters()))
        m.zero_grad(set_to_none=True)
        labels = torch.zeros_like(out["risk_logits"][..., 0])
        touch = torch.ones_like(out["motion_logits"], dtype=torch.bool)
        (risk.loss(out["risk_logits"], valid, labels) +
         risk.contact_loss(out["motion_logits"], valid, touch)).backward()
        for module in (m.risk_head.context, m.risk_head.local, m.risk_head.motion):
            self.assertGreater(module[-1].weight.grad.abs().sum(), 0.)
        del batch["risk_memory_frames"]
        with self.assertRaisesRegex(ValueError, "risk memory"):
            packed_replay(m, initial, batch)
