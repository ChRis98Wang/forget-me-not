"""V8 forecast isolation, action gating and on-device replay parity."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import collision_risk as risk, foothold_memory as fm, precision_export, precision_play
from .dynamic_footholds import query_geometry
from .inference import T1Controller
from .packed import packed_replay, _frame_schedule
from .rollout_kv import RolloutKV
from .test_foothold_memory import policy
from .test_spatial_tof import _scene


def actor():
    m = policy()
    m.enable_collision_probability(dynamic_footholds=True, risk_warmup=True)
    return m


def inputs(n):
    p = torch.randn(n, 44)*.05
    p[:, 5] = -1.
    centres, path = query_geometry(p, torch.tensor([[.2, -.02, .1]]).expand(n, -1))
    geom = torch.cat((centres.flatten(1), path.flatten(1)), -1)
    return p, torch.randn(n, 5), _scene(7.5, 0., box=(.82, .14, .05)).expand(n, -1, -1), geom


class WarmupActor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_gate_never_changes_memory_for_same_sensors(self):
        m = actor()
        self.assertEqual(m.risk_alpha, 0.)
        s = m.initial(2)
        self.assertEqual(m.patch_bank(s).shape, (2, 200, fm.WIDTH))
        p, c, d, geom = inputs(2)
        fresh = torch.ones(2, dtype=torch.bool)
        with patch.object(risk, "recall", side_effect=AssertionError), patch.object(risk, "store", side_effect=AssertionError):
            blind, first, _ = m.act(p, c, d, fresh, s, query_geometry=geom)
            m.risk_head.motion[-1].bias[-4:].add_(8.)
            same, second, _ = m.act(p, c, d, fresh, s, query_geometry=geom)
            torch.testing.assert_close(blind, same, rtol=0., atol=0.)
            self.assertTrue((m.held_first_risk(second) > m.held_first_risk(first)).all())
            torch.testing.assert_close(m.held_contact_risk(second), m.held_contact_risk(first))
            m.risk_alpha = 1.
            enabled, third, _ = m.act(p, c, d, fresh, s, query_geometry=geom)
            self.assertFalse(torch.equal(same, enabled))
            # All persisted attention, odometry, geometry, and pose history are identical.
            torch.testing.assert_close(first[:, :-m.depth_dim], third[:, :-m.depth_dim], rtol=0., atol=0.)
            m.risk_mode = "current"
            current, _, _ = m.act(p, c, d, fresh, s, query_geometry=geom)
            torch.testing.assert_close(enabled, current, rtol=0., atol=0.)
            m.risk_mode = "off"
            disabled, _, _ = m.act(p, c, d, fresh, s, query_geometry=geom)
            torch.testing.assert_close(blind, disabled, rtol=0., atol=0.)
            with self.assertRaisesRegex(ValueError, "V8"):
                m.held_risk_memory(first)

    @torch.no_grad()
    def test_pooled_ablation_changes_only_the_contrast_seen_by_the_residual(self):
        m = actor()
        m.risk_alpha = 1.
        p, c, d, geom = inputs(1)
        m.risk_head.motion[-1].bias[-4:].copy_(torch.tensor([-4., -2., 0., 2.]))
        captured = []
        def save_input(module, args):
            captured.append(args[0].clone())
        with m.risk_embedding.register_forward_pre_hook(save_input):
            for mode in ("full", "pooled"):
                m.risk_mode = mode
                _, state, _ = m.act(p, c, d, torch.ones(1, dtype=torch.bool), m.initial(1), query_geometry=geom)
        raw, pooled = captured
        start = m.risk_dim + m.contact_dim
        first = raw[:, start:start+4]
        torch.testing.assert_close(m.held_first_risk(state), first)
        self.assertGreater(first.std(), .1)
        raw[:, start:start+4] = first.mean(-1, keepdim=True)
        torch.testing.assert_close(raw, pooled)

    def test_packed_replay_held_frames_and_separate_gradients(self):
        m = actor()
        p, c, d, geom = inputs(2)
        with torch.no_grad():
            # Continue from the previous rollout's held image after a gate change.
            _, initial, _ = m.act(p, c, d, torch.ones(2, dtype=torch.bool), m.initial(2), query_geometry=geom)
            m.risk_alpha = .47
            live = initial.clone()
            kv = RolloutKV(m.actor, live)
            fresh = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 0]], dtype=torch.bool)
            states, choices, means = [], [], []
            for arrivals in fresh:
                action, live, choice = m.sample_inplace(
                    p, c, d, arrivals, live, arrivals.nonzero().flatten(), kv=kv, query_geometry=geom)
                means.append(action)
                choices.append(choice)
                states.append(live.clone())
            states = torch.stack(states)
            b = dict(fresh=fresh, done=torch.zeros_like(fresh), choice=torch.stack(choices),
                     proprio=p.expand(len(fresh), -1, -1), command=c.expand(len(fresh), -1, -1),
                     depth=d.expand(len(fresh), -1, -1, -1))
            schedule = _frame_schedule(b, 2)
            accepted = states[schedule.frame_t, schedule.rows].flatten(0, 1)
            centres, path, scores, sweep = m.held_tracks(accepted)
            b["track_frames"] = torch.cat([t.flatten(1) for t in (centres, path, scores)], -1).view(2, 2, 98).transpose(0, 1)
            b["relief_frames"] = accepted[:, -27:].view(2, 2, 27).transpose(0, 1)
            b["foothold_frames"] = m.held_footholds(accepted).reshape(2, 2, 196).transpose(0, 1)
            target = torch.cat((m.held_contact_risk(accepted), m.held_first_risk(accepted), sweep.flatten(1)), -1)
        out = packed_replay(m, initial, b, schedule=schedule)
        torch.testing.assert_close(out["mean"], torch.stack(means), atol=3.e-5, rtol=2.e-4)
        torch.testing.assert_close(out["motion_logits"].sigmoid()[schedule.valid],
                                   target.view(2, 2, 22)[schedule.valid])
        out["mean"].square().sum().backward(retain_graph=True)
        self.assertTrue(all(x.grad is None for x in m.risk_head.parameters()))
        self.assertGreater(m.risk_embedding[0].weight.grad.abs().sum(), 0.)
        m.zero_grad(set_to_none=True)
        (out["motion_logits"].sum() + out["risk_logits"].sum()).backward()
        self.assertGreater(m.risk_head.motion[-1].weight.grad[4:].abs().sum(), 0.)
        self.assertTrue(all(x.grad is None or not x.grad.any() for x in m.actor.parameters()))

    @unittest.skipUnless(find_spec("PIL"), "Video overlays require Pillow")
    def test_risk_panel_uses_second_channel_instead_of_history(self):
        from PIL import Image, ImageDraw
        from .precision_view import _risk_panel, frame_size, RISK_RGB
        image = Image.new("RGB", frame_size(True))
        current = np.zeros((4, 7, 7, 2))
        current[..., 1] = 1.
        _risk_panel(ImageDraw.Draw(image), current, None, np.zeros(4), .375)
        pixels = np.asarray(image)
        np.testing.assert_array_equal(pixels[172, 1315], RISK_RGB[0])
        np.testing.assert_array_equal(pixels[457, 1315], RISK_RGB[100])

    def test_export_gate_and_playback(self):
        m = actor()
        env = dict(terrain="toys", precision_walk=True, camera="tof_v25", command_mode="waypoint",
                   frequency=1.65, duty=.60, adaptive_speed=True, waypoint_forward_cap=1.,
                   walk_reward_v3=True, walk_reward_v4=True, walk_reward_v7=True)
        training = dict(fmn_toys=True, lab_tof="enhanced", spatial_toys=True, foothold_memory=True,
                        precision_walk=True, dynamic_footholds=True, risk_warmup=True, risk_alpha=.37, first_risk_version=1,
                        **risk.COLLISION_METADATA)
        with TemporaryDirectory() as folder:
            src, dst, data = (Path(folder) / name for name in ("latest.pt", "actor.pt", "play.npz"))
            torch.save(dict(env=env, training=training, model=m.state_dict(), curriculum=dict(level=1),
                            profile="small", iteration=15), src)
            precision_export.export(src, dst)
            deployed = T1Controller.from_checkpoint(dst).policy
            self.assertEqual(deployed.risk_alpha, .37)
            self.assertTrue(deployed.risk_warmup)
            payload = torch.load(dst, weights_only=True, map_location="cpu")
            self.assertEqual(payload["deployment"], "t1_precision_warmup_v1")
            payload["training"]["risk_alpha"] = float("nan")
            with self.assertRaisesRegex(ValueError, "risk_alpha"):
                deployed.load_deployment(payload)
            if find_spec("warp"):
                with redirect_stdout(StringIO()):
                    precision_play.main([str(dst), "--data", str(data), "--distance", ".2"])
                with np.load(data, allow_pickle=False) as rows:
                    meta = json.loads(str(rows["metadata"]))
                    self.assertEqual(meta["risk_alpha"], .37)
                    self.assertNotIn("risk_memory", rows)
                    self.assertNotIn("risk_memory", meta)
                    self.assertEqual(rows["first_risk_probability"].shape, (len(rows["depth_m"]), 4))
