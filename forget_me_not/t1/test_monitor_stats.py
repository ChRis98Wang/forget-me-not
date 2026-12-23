"""Episode weighting and compatibility of the T1 dashboard curve samples."""
import unittest

from .monitor_stats import summarize


class FeedbackTests(unittest.TestCase):
    def test_selected_update_is_separate_from_window_and_missing_values_stay_missing(self):
        rows = {1: dict(episodes=5, successes=3, timeouts=2, level=2),
                21: dict(episodes=6, successes=2, timeouts=4, reward=4.),
                22: dict(episodes=2, successes=2, reward=1., level=3, comment="no export")}
        view = summarize(rows, {})
        self.assertEqual(view["cutoff"], dict(episodes=2, successes=2, reward=1., level=3, success_rate=1.))
        self.assertEqual(view["windows"]["20"]["success_rate"], .5)
        self.assertEqual(view["windows"]["20"]["previous_timeout_rate"], .4)
        rows[23] = dict(episodes=0, successes=0, reward=2.)
        self.assertEqual(summarize(rows, {})["cutoff"], dict(episodes=0, reward=2.))
        self.assertEqual(summarize({}, {})["cutoff"], {})

    def test_toy_diagnostics_average_available_updates_and_keep_exact_cutoff(self):
        current = dict(toy_first_out_wait_hits=2, toy_first_back_hits=1,
                       toy_near_cost=.04, toy_lookahead_cost=.008, toy_contact_cost=.03,
                       toy_clean_gate=.005, toy_map_loss=.0009, toy_map_precision=.6,
                       toy_map_recall=.4, toy_map_positive_rate=.08)
        rows = {1: dict(episodes=5, toy_events=7),
                2: dict(episodes=1, toy_events=1, toy_map_recall=0., toy_contact_cost=.01),
                3: dict(episodes=0, **current)}
        legacy = summarize({1: rows[1]}, {"challenge": "toys"})
        self.assertFalse(current.keys() & legacy["windows"]["20"].keys())
        self.assertFalse(current.keys() & legacy["cutoff"].keys())
        view = summarize(rows, {"challenge": "toys"})
        self.assertEqual(view["cutoff"], dict(episodes=0, **current))
        for window in view["windows"].values():
            for key, expected in dict(current, toy_map_recall=.2, toy_contact_cost=.02).items():
                self.assertAlmostEqual(window[key], expected)
        rows[4] = dict(episodes=0, toy_clean_gate=0.)
        self.assertEqual(summarize(rows, {})["cutoff"], rows[4])

    def test_fmn_occupancy_is_separate_from_height_and_uses_observed_updates(self):
        metrics = dict(toy_occ_front_precision=.8, toy_occ_front_recall=.6,
                       toy_occ_near_precision=.4, toy_occ_near_recall=.3, toy_occ_loss=.144)
        rows = {1: dict(episodes=60, toy_map_precision=.1, toy_map_recall=.3)}
        legacy = summarize(rows, {"challenge": "toys"})
        self.assertFalse(metrics.keys() & legacy["windows"]["100"].keys())
        self.assertFalse(metrics.keys() & legacy["cutoff"].keys())
        rows[2] = dict(episodes=40, **dict.fromkeys(metrics, 0.))
        rows[3] = dict(episodes=0, **metrics)
        view = summarize(rows, {"challenge": "toys", "fmn_toys": True})
        self.assertTrue(view["setup"]["fmn_toys"])
        self.assertEqual(view["cutoff"], rows[3])
        for window in view["windows"].values():
            for key, value in metrics.items():
                self.assertAlmostEqual(window[key], value / 2.)
            self.assertEqual(window["toy_map_precision"], .1)
            self.assertEqual(window["toy_map_recall"], .3)
        rows[4] = dict(episodes=0, toy_occ_loss=0.)
        self.assertEqual(summarize(rows, {})["cutoff"], rows[4])

    def test_replay_performance_counts_updates_and_preserves_final_width(self):
        rows = {1: dict(episodes=3, samples_per_s=1000)}
        current = dict(ppo_microbatches=128, batch_envs_used=16, batch_retries=0)
        legacy = summarize(rows, {})
        self.assertFalse(current.keys() & legacy["windows"]["20"].keys())
        self.assertFalse(current.keys() & legacy["cutoff"].keys())
        rows[2] = dict(episodes=100, ppo_microbatches=64, batch_envs_used=32, batch_retries=1)
        rows[3] = dict(episodes=0, **current)
        view = summarize(rows, {})
        self.assertEqual(view["cutoff"], rows[3])
        for window in view["windows"].values():
            self.assertEqual(window["ppo_microbatches"], 96)
            self.assertEqual(window["batch_envs_used"], 16)
            self.assertEqual(window["batch_retries"], 1)
        rows[4] = dict(episodes=0)
        # Never assign a previous update's effective width to a selected point.
        self.assertNotIn("batch_envs_used", summarize(rows, {})["windows"]["20"])
        self.assertEqual(summarize({3: rows[3]}, {})["windows"]["20"]["batch_retries"], 0)

    def test_early_stop_keeps_actual_updates_and_exact_cutoff(self):
        first = dict(ppo_steps=1, kl_stop=1, first_minibatch_kl=.002, last_minibatch_kl=.11,
                     ppo_planned_steps=8, actor_lr=1.e-5, collect_s=8., update_s=2.,
                     ppo_updates_per_s=.1, replay_fallbacks=1, peak_cuda_mib=7500, device_used_mib=12000,
                     cuda_budget_mib=20480)
        last = dict(first, ppo_steps=0, first_minibatch_kl=.07, last_minibatch_kl=.07,
                    actor_lr=3.e-6, collect_s=5., update_s=0., ppo_updates_per_s=0.,
                    replay_fallbacks=2, peak_cuda_mib=7400, device_used_mib=12500)
        summary = summarize({1: first, 2: last, 3: dict(episodes=0)}, {})
        self.assertEqual(summary["cutoff"], dict(episodes=0))
        for a in summary["windows"].values():
            self.assertEqual((a["ppo_steps"], a["ppo_planned_steps"], a["kl_stop"]), (.5, 8., 1.))
            self.assertEqual((a["ppo_zero_rows"], a["ppo_step_rows"], a["replay_fallbacks"]), (1, 2, 3))
            self.assertEqual((a["peak_cuda_mib"], a["device_used_mib"]), (7500, 12500))
            self.assertAlmostEqual(a["first_minibatch_kl"], .036)
            self.assertAlmostEqual(a["actor_lr"], 6.5e-6)
            self.assertAlmostEqual(a["ppo_updates_per_s"], 1/15)
            self.assertNotIn("cuda_budget_mib", a)
        current = summarize({1: first, 2: last}, {})
        self.assertEqual(current["windows"]["20"]["cuda_budget_mib"], 20480)
        self.assertEqual(current["cutoff"], {k: v for k, v in last.items() if k not in ("collect_s", "update_s")})

    def test_legacy_ppo_counts_unknown_plans_and_resume_boundaries(self):
        rows = {10: dict(ppo_steps=1, kl_stop=1), 11: dict(ppo_steps=2, kl_stop=1),
                12: dict(kl_stop=1)}
        cfg = dict(epochs=4, minibatches=2, start=9)
        a = summarize(rows, cfg)["windows"]["20"]
        self.assertEqual((a["ppo_zero_rows"], a["ppo_step_rows"], a["ppo_steps"]), (0, 2, 1.5))
        self.assertEqual(a["ppo_config_steps"], 8)
        self.assertNotIn("ppo_planned_steps", a)
        self.assertNotIn("ppo_config_steps", summarize(rows, dict(cfg, start=10))["windows"]["20"])
        self.assertNotIn("ppo_config_steps", summarize(rows, {})["windows"]["20"])
        rows[11]["ppo_planned_steps"] = 8
        mixed = summarize(rows, cfg)["windows"]["20"]
        self.assertNotIn("ppo_config_steps", mixed)
        self.assertNotIn("ppo_planned_steps", mixed)
        missing = summarize({1: dict(kl_stop=1, ppo_updates_per_s=.11)}, cfg)["windows"]["20"]
        self.assertNotIn("ppo_zero_rows", missing)
        self.assertEqual(missing["ppo_updates_per_s"], .11)

    def test_benchmark_excludes_smoke_kl_stops_and_partial_records(self):
        row = dict(ppo_steps=8, ppo_planned_steps=8, kl_stop=0, iteration_s=1.5, wall_iteration_s=2.,
                   rollout_samples=65536, rollout_kv_mib=128)
        rows = {1: dict(row, stage_policy_s=.2, stage_task_s=.1, stage_reset_s=.03),
                2: dict(row, iteration_s=1., wall_iteration_s=2.4, stage_policy_s=.4, stage_task_s=.2),
                3: dict(row, ppo_steps=8, kl_stop=1, wall_iteration_s=1.),
                4: dict(row, ppo_steps=1, wall_iteration_s=1.),
                5: dict(row, rollout_samples=2048), 6: dict(row, rollout_kv_mib=0)}
        del rows[6]["kl_stop"]
        view = summarize(rows, {})
        a = view["windows"]["20"]
        self.assertEqual((a["benchmark_rows"], a["benchmark_full_rows"], a["benchmark_met_rows"]), (4, 2, 1))
        self.assertAlmostEqual(a["benchmark_full_s"], 2.2)
        self.assertAlmostEqual(a["iteration_s"], 8.5/6)
        self.assertAlmostEqual(a["wall_iteration_s"], 10.4/6)
        self.assertAlmostEqual(view["seconds_per_step"], a["wall_iteration_s"])
        self.assertEqual((a["stage_rows"], a["rollout_kv_mib"]), (2, 0))
        self.assertAlmostEqual(a["stage_policy_s"], .3)
        self.assertAlmostEqual(a["stage_reset_s"], .03)
        self.assertEqual(view["cutoff"], rows[6])
        self.assertNotIn("benchmark_rows", summarize({5: rows[5]}, {})["cutoff"])
        light = dict(row, ppo_steps=2, ppo_planned_steps=2)
        self.assertNotIn("benchmark_rows", summarize({1: light}, {})["cutoff"])
        self.assertEqual(summarize({3: rows[3]}, {})["cutoff"]["benchmark_met_rows"], 0)

    def test_high_speed_is_weighted_by_command_steps_and_zero_has_no_speed(self):
        cfg = dict(level_floor=4, tf32=False, env=dict(waypoint_forward_cap=1., route_guard=True))
        rows = {1: dict(fast_cmd_fraction=.1, fast_cmd_steps=10, fast_target_abs_vx=.6, fast_measured_abs_vx=.4),
                2: dict(fast_cmd_fraction=.3, fast_cmd_steps=30, fast_target_abs_vx=1., fast_measured_abs_vx=.8),
                3: dict(fast_cmd_fraction=0., fast_cmd_steps=0, fast_target_abs_vx=0., fast_measured_abs_vx=0.)}
        view = summarize(rows, cfg)
        self.assertEqual(view["setup"], dict(level_floor=4, tf32=False, waypoint_forward_cap=1., route_guard=True))
        a = view["windows"]["20"]
        self.assertAlmostEqual(a["fast_cmd_fraction"], .4/3)
        self.assertEqual(a["fast_cmd_steps"], 40)
        self.assertAlmostEqual(a["fast_target_abs_vx"], .9)
        self.assertAlmostEqual(a["fast_measured_abs_vx"], .7)
        self.assertEqual(view["cutoff"], dict(fast_cmd_steps=0, fast_cmd_fraction=0.))
        self.assertEqual(summarize({1: rows[1]}, cfg)["cutoff"], rows[1])

    def test_setup_only_exposes_supported_scalar_options(self):
        config = dict(engine="mjx-warp", profile="paper", steps=64, epochs=3, minibatches=8,
                      lr=3e-5, target_kl=.015, seed=0, adaptive_speed=False, speed=None,
                      out="/private/path", command="private command",
                      env=dict(speed=.2, adaptive_speed=True, dr_preset="deploy", vision_dr="v25",
                               command="secret", checkpoint="/private/checkpoint"))
        setup = summarize({}, config)["setup"]
        self.assertEqual(setup, dict(engine="mjx-warp", profile="paper", steps=64, epochs=3, minibatches=8,
                                     lr=3e-5, target_kl=.015, seed=0, adaptive_speed=False, speed=.2,
                                     dr_preset="deploy", vision_dr="v25"))
        bad = dict(profile="/private/profile", engine="run this", speed={"cmd": "private"},
                   steps="64;run", lr=float("inf"), adaptive_speed="yes", fmn_toys="yes", env={"vision_dr": ["secret"]})
        self.assertEqual(summarize({}, bad)["setup"], {})

    def test_current_and_previous_windows_preserve_observed_course_ranges(self):
        rows = {
            10: dict(level=1, episodes=10, successes=10),  # outside both 20-step windows
            11: dict(level=2, episodes=10, successes=7, reward=1.),
            30: dict(level=2, episodes=30, successes=28, reward=3.),
            31: dict(level=2, episodes=5, successes=4, reward=2.),
            43: dict(level=3, episodes=8, successes=1),
            48: dict(level=2, episodes=9, successes=3),
            50: dict(reward=1.),
        }
        stats = summarize(rows, {})["windows"]["20"]
        self.assertEqual((stats["first_step"], stats["last_step"], stats["iterations"]), (31, 50, 4))
        self.assertEqual((stats["first_level"], stats["last_level"], stats["level_samples"]), (2, 2, 3))
        self.assertEqual((stats["level_min"], stats["level_max"]), (2, 3))
        self.assertEqual((stats["previous_first_step"], stats["previous_last_step"]), (11, 30))
        self.assertEqual((stats["previous_level_min"], stats["previous_level_max"]), (2, 2))
        self.assertEqual((stats["previous_episodes"], stats["previous_successes"]), (40, 35))
        self.assertEqual(stats["previous_reward"], 2.)
        self.assertAlmostEqual(stats["delta"], 8/22 - 35/40)
        empty = summarize({}, {})["windows"]["20"]
        for key in ("first_step", "last_step", "first_level", "last_level", "level_min", "level_max",
                    "previous_reward", "progress", "kl_stop", "mean_waypoint_hit_error_m"):
            self.assertIsNone(empty[key])

    def test_different_weights_for_episodes_hits_and_updates(self):
        rows = {
            1: dict(episodes=2, successes=1, episode_steps=500, episode_return=850., progress=.9,
                    waypoint_hits=9, mean_waypoint_hit_error_m=.1, kl_stop=0, exit_heading=1,
                    exit_back=1, exit_lat_back=0, ppo_steps=24, velocity_loss=.002),
            2: dict(episodes=8, successes=4, episode_steps=1000, episode_return=1100., progress=.5,
                    waypoint_hits=1, mean_waypoint_hit_error_m=.2, kl_stop=1, exit_heading=1,
                    exit_out=1, exit_lat_back=3, exit_back=3, ppo_steps=18, velocity_loss=.004),
            3: dict(episodes=0, successes=0, episode_steps=0, waypoint_hits=0, mean_waypoint_hit_error_m=0.),
            4: dict(episodes=11, successes=10, waypoint_hits=5, exit_wait=1, exit_pad=1),
        }
        stats = summarize(rows, {})["windows"]["100"]
        self.assertEqual(stats["episode_steps"], 900)
        self.assertEqual(stats["episode_return"], 1050)
        self.assertAlmostEqual(stats["progress"], .58)
        self.assertEqual(stats["waypoint_hits"], 15)
        self.assertAlmostEqual(stats["mean_waypoint_hit_error_m"], .11)
        self.assertEqual((stats["kl_stop"], stats["ppo_steps"], stats["velocity_loss"]), (.5, 21, .003))
        self.assertEqual((stats["exit_out"], stats["exit_wait"], stats["exit_back"]), (1, 1, 4))
        self.assertEqual((stats["exit_heading"], stats["exit_lat_back"], stats["exit_pad"]), (2, 3, 1))


class CurveTests(unittest.TestCase):
    def test_failure_rates_use_per_metric_episode_denominators(self):
        rows = {
            1: dict(episodes=3, successes=2, timeouts=1, falls=0),
            2: dict(episodes=1, successes=0, timeouts=0, falls=1),
            21: dict(episodes=9, successes=4, timeouts=3, outside=2),
            22: dict(episodes=0, successes=0, timeouts=0, falls=0, outside=0),
            23: dict(episodes=15, successes=3, falls=2, outside=0),
            24: dict(episodes=30, success_rate=.5, reward=1.7, level=8, samples_per_s=5300),
        }
        summary = summarize(rows, {})
        point = summary["history"][-1]
        self.assertEqual(point[:7], [24, 22/54, 24/58, 24/58, 1.7, 8, 5300])
        self.assertEqual(point[7:10], [3/9, 4/13, 4/13])
        self.assertEqual(point[10:13], [2/15, 3/19, 3/19])
        self.assertEqual(point[13:16], [2/24]*3)
        self.assertEqual(point[16:], [None, None])
        for i, width in enumerate(("20", "100", "500")):
            window = summary["windows"][width]
            for offset, key in ((7, "timeout_rate"), (10, "fall_rate"), (13, "outside_rate")):
                self.assertEqual(point[offset+i], window[key])

    def test_valid_zero_differs_from_missing_or_impossible_counts(self):
        rows = {1: dict(episodes=6, successes=5, timeouts=0, outside=None, falls=7),
                21: dict(episodes=0, timeouts=0, outside=0, falls=0)}
        first, last = summarize(rows, {})["history"]
        self.assertEqual(first[7:10], [0, 0, 0])
        self.assertEqual(last[7:10], [None, 0, 0])
        self.assertEqual(last[10:], [None]*8)
        self.assertEqual(summarize({}, {})["history"], [])

    def test_downsampling_preserves_all_events_and_interval_means(self):
        # Many more iterations than the widest window, with gaps in step numbers.
        rows = {i: dict(episodes=9, timeouts=i % 5, abs_y=.001*i, approx_kl=.0001*i)
                for i in range(1, 1501) if i % 3}
        del rows[4]["abs_y"]
        history = summarize(rows, {})["history"]
        self.assertLess(len(history), 210)
        self.assertEqual(history[1][0], 7)  # stride 5, steps 1, 2, 4, 5 and 7
        self.assertAlmostEqual(history[1][16], .001*(1+2+5+7)/4)
        self.assertAlmostEqual(history[1][17], .0001*(1+2+4+5+7)/5)
        for point in history:
            for index, width in enumerate((20, 100, 500), 7):
                hits = [r["timeouts"] for step, r in rows.items() if point[0]-width < step <= point[0]]
                self.assertEqual(point[index], sum(hits)/(9*len(hits)))
