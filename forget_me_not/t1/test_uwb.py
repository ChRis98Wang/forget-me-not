"""Measurement timing, reset isolation and real 5D command parity."""
import math
import unittest

import numpy as np
import torch

from . import uwb, waypoint


class UWBTests(unittest.TestCase):
    def test_delay_hold_current_yaw_and_real_adapter_parity(self):
        # A 0.2 m change per tick separates stale packets from current poses.
        n = 32
        xy = torch.zeros(n, 2)
        yaw = torch.zeros(n)
        sim = uwb.SimUWB(n, "cpu", seed=42)
        sim.reset(torch.arange(n), xy)
        adapter = uwb.UWBWaypoint()
        previous, last, heading_bias = None, None, None
        observed_lags = set()
        for i in range(76):
            xy[:, 0] = .2 * i
            yaw.fill_(.01 * i)
            fix, angle = sim.observe(xy, yaw, reset=i == 0)
            age = (sim.age_s / .02).round().long()
            stamp = i - age
            self.assertTrue((stamp % 5 == 0).all())
            self.assertTrue(((age >= 2) & (age <= 9)).all())
            error = fix[:, 0] - .2 * stamp.clamp_min(0)
            self.assertLessEqual(error.abs().max().item(), .06501)
            if i == 0:
                heading_bias = angle - yaw
                self.assertTrue((heading_bias.abs() <= .015).all())
                self.assertTrue((stamp == -5).all())
                self.assertGreater(fix.std().item(), .005)
                fresh = torch.ones(n, dtype=torch.bool)
            else:
                fresh = stamp != last
                self.assertTrue((stamp[fresh] == last[fresh] + 5).all())
                observed_lags.update(age[fresh].tolist())
                torch.testing.assert_close(fix[~fresh], previous[~fresh], rtol=0, atol=0)
                torch.testing.assert_close(angle-yaw, heading_bias, rtol=0, atol=1.e-6)
            previous, last = fix.clone(), stamp
            # Simulate real packet delivery from the first lane. Change the goal
            # independently of packet arrivals to catch caching a stale waypoint.
            now = i*.02
            if fresh[0]:
                adapter.update(stamp[0].item()*.02, fix[0].numpy(), received_s=now)
            goal = np.array([.2*i + 1., 1. if i % 2 else -1.])
            cmd = adapter.command(now, angle[0].item(), goal, .2, 10.-now)
            expected = waypoint.encode(np, fix[0].numpy(), angle[0].item(), goal, .2, 10.-now)
            np.testing.assert_allclose(cmd, expected, rtol=1.e-6, atol=1.e-6)
        self.assertEqual(observed_lags, {2, 3, 4, 5})

    def test_partial_reset_does_not_step_or_change_other_lanes(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            xy = torch.zeros(4, 2, device=device)
            yaw = torch.zeros(4, device=device)
            a, b = (uwb.SimUWB(4, device, seed=77) for _ in range(2))
            for sim in (a, b):
                sim.reset(torch.arange(4, device=device), xy)
            ids = torch.tensor([1, 2], device=device)
            for i in range(22):
                xy.add_(.002)
                for sim in (a, b):
                    sim.observe(xy, yaw)
                if i == 2:
                    a.reset(ids, xy[ids] + 20.)
                x, y = a.observe(xy, yaw, reset=True)
                ref, ref_y = b.observe(xy, yaw, reset=True)
                for left, right in [(x, ref), (y, ref_y), (a.age_s, b.age_s)]:
                    torch.testing.assert_close(left[::3], right[::3], rtol=0., atol=0.)
                if i == 2:
                    self.assertTrue((x[ids] > 19.9).all())
                    torch.testing.assert_close(a.age_s[ids], torch.full_like(a.age_s[ids], .1))
                    xy[ids] += 20.
                if i >= 2:
                    self.assertTrue((x[ids] > 19.9).all())

    def test_dr_off_has_neither_bias_nor_hold(self):
        sim = uwb.SimUWB(2, "cpu", seed=1, randomized=False)
        sim.reset(torch.arange(2), torch.zeros(2, 2))
        for _ in range(12):
            x, y = torch.rand(2, 2), torch.rand(2)
            torch.testing.assert_close(sim.observe(x, y), (x, y), rtol=0, atol=0)
            self.assertFalse(sim.age_s.any())

    def test_hardware_metadata_and_packet_validation(self):
        nav = uwb.UWBWaypoint()
        with self.assertRaises(ValueError):
            nav.command(1., 0., [2., 0.], 0., 3.)
        xy = np.array([2., 1.])
        nav.update(1., xy, received_s=1.1)
        xy += 5.
        with self.assertRaises(ValueError):
            nav.command(1.05, 0., [12., 1.], 0., 42.)
        # A missed packet does not stall heading updates or reset the deadline.
        np.testing.assert_allclose(nav.command(1.1, 0., [12., 1.], 0., 42.),
                                   [10., 0., 0., 1., 42.])
        np.testing.assert_allclose(nav.command(1.2, math.pi/2, [12., 1.], 0., 41.9),
                                   [0., -10., -1., 0., 41.9], atol=1.e-7)
        for stamp in (.98, 1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                nav.update(stamp, [2., 1.])
        for packet in ([1., np.nan], [1., np.inf], [1.], [[1., 0.]]):
            with self.assertRaises(ValueError):
                nav.update(1.21, packet)
        with self.assertRaises(ValueError):
            nav.update(1.5, [2., 1.], received_s=1.22)
        with self.assertRaises(ValueError):
            nav.command(1.1, 0., [0., 1.], .5, 3.)
        with self.assertRaises(TimeoutError):
            nav.command(1.26, 0., [2., 1.], .5, 3.)
        with self.assertRaises(TimeoutError):
            nav.update(1.1, [2., 1.], received_s=1.4)
        nav.update(1.5, [2., 1.])
        with self.assertRaises(ValueError):
            nav.command(1.4, 0., [2., 1.], .5, 3.)
        for yaw, goal, seconds in [(np.inf, 1., 2.), (0., np.nan, 2.), (0., 1., -1.)]:
            with self.assertRaises(ValueError):
                nav.command(1.6, yaw, [0., 0.], goal, seconds)
        nav.reset()
        with self.assertRaises(ValueError):
            nav.command(1.6, 0., [0., 0.], 0., 3.)

    def test_real_packet_controller_projects_and_scales_deadline_once(self):
        from unittest.mock import patch
        from . import gait
        from .inference import T1Controller
        from .policy import T1Policy

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            model = T1Policy("small", "waypoint", "tof_v25")
        controller = T1Controller(model, precision_walk=True, waypoint_forward_cap=1.,
                                  adaptive_speed=True)
        nav = uwb.UWBWaypoint()
        nav.update(.94, [10., -1.], received_s=.99)
        command = nav.command(1., math.pi/2, [10., 9.], math.pi/2, 42.)
        with patch.object(model, "act", wraps=model.act) as act:
            targets = controller.step(time_s=1., command=command, omega=[0.]*3,
                                      gravity=[0., 0., -1.], q=gait.HOME, qd=np.zeros(12),
                                      depth_m=np.ones((42, 72)), depth_time_s=.94)
        self.assertEqual(targets.shape, (12,))
        np.testing.assert_allclose(act.call_args.args[1].numpy(), [[5., 0., 0., 1., 22.]], atol=1.e-6)
