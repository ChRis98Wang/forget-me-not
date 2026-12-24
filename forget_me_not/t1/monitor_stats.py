"""Reporting for T1 rollouts. Curriculum windows and display windows are distinct."""
from bisect import bisect_right
from collections import deque
from math import ceil, isfinite
from statistics import fmean

WINDOWS = (20, 100, 500)
FAILURE_RATES = (("timeouts", "timeout_rate"), ("falls", "fall_rate"), ("outside", "outside_rate"))
COUNTS = ("falls", "outside", "timeouts", "numeric_reset", "epa_reset", "toy_events", "toy_back_events",
          "toy_first_hits", "toy_first_back_hits", "toy_first_out_wait_hits",
          "timeout_out", "timeout_wait", "timeout_back", "timeout_home",
          "timeout_cross", "exit_lateral", "exit_longitudinal", "exit_heading", "exit_pad",
          "exit_lat_back", "exit_out", "exit_wait", "exit_back", "toy_out_wait_events",
          "waypoint_hits", "waypoint_switches", "gates_paid")
MEANS = ("reward", "gait_match", "samples_per_s", "collect_s", "update_s", "approx_kl", "entropy",
         "mean_abs_target_vx", "mean_abs_measured_vx", "vx_mae", "vy_mae", "wz_mae",
         "critic", "policy", "loss", "abs_y", "clip_fraction", "kl_stop", "ppo_steps",
         "last_minibatch_kl", "mean_abs_cmd_vx", "mean_abs_cmd_vy", "mean_abs_cmd_wz",
         "height_loss", "velocity_loss", "standing_loss", "odometer_loss")
# Per-update means, independent of how many episodes happened to end.
# Precision/recall are reported per update, not pooled confusion counts.
TOY_MEANS = ("toy_near_cost", "toy_lookahead_cost", "toy_contact_cost", "toy_clean_gate",
             "toy_map_loss", "toy_map_precision", "toy_map_recall", "toy_map_positive_rate",
             "toy_occ_front_precision", "toy_occ_front_recall", "toy_occ_near_precision",
             "toy_occ_near_recall", "toy_occ_loss")
BUDGET_MAXIMA = ("device_peak_estimate_mib", "device_sample_max_mib", "torch_reserved_peak_mib")
BUDGET_COUNTS = ("budget_exceeded", "budget_risk", "budget_downshift")
REPLAY_METRICS = (*BUDGET_MAXIMA, *BUDGET_COUNTS, "effective_budget_mib",
                  "ppo_microbatches", "batch_envs_used", "batch_retries", "replay_fallbacks",
                  "ppo_steps", "ppo_planned_steps", "kl_stop", "first_minibatch_kl", "last_minibatch_kl",
                  "actor_lr", "aux_head_lr", "ppo_updates_per_s", "cuda_budget_mib", "peak_cuda_mib", "device_used_mib",
                  "rollout_kv_mib", "rollout_samples", "iteration_s", "wall_iteration_s")
STAGES = tuple(f"stage_{key}_s" for key in ("policy", "env", "physics", "task", "observe", "reset", "other"))
FAST_SPEEDS = ("fast_target_abs_vx", "fast_measured_abs_vx")
COURSE = ("level", "promotion_threshold", "promotion_streak", "last_window_rate",
          "last_window_level", "window_episodes", "window_wins", "stair_height_cm",
          "toy_count", "window_size")
LATEST = ("total_samples", "peak_cuda_mib", "device_used_mib", "vision_ramp")
RISK_GATE = ("risk_alpha", "risk_alpha_next", "risk_gate_streak", "risk_gate_ready",
             "risk_gate_windows", "risk_gate_progress", "risk_gate_level", "risk_gate_block", "risk_gate_envs")
WALK_OBJECTIVES = ("omni_footprint_v1", "omni_footprint_v2", "omni_footprint_v3", "omni_footprint_v4",
                   "omni_footprint_v7")
SETUP_CHOICES = {"engine": ("mujoco", "mjx-warp", "isaaclab"), "lab_tof": ("v25", "enhanced"),
                 "profile": ("paper", "small"), "toy_objective": ("footprint_v1", "footprint_v2", "footprint_v3",
                                                                      *WALK_OBJECTIVES),
                 "dr_preset": ("off", "deploy", "wbc"), "vision_dr": ("off", "deploy", "strong", "v25")}


def number(v):
    return isinstance(v, (float, int)) and isfinite(v)


def ratio(a, b):
    return a / b if a is not None and b else None


def _event(row, count, rate=None):
    # A zero-episode update is normal. A missing metric is not a failure.
    n = row.get("episodes")
    if not n or n < 0:
        return None
    value = row.get(count)
    if value is None and rate and row.get(rate) is not None:
        value = round(row[rate] * n)
    if value is None or not 0 <= value <= n:
        return None
    return int(value), int(n)


def _pair(rows, count="successes", rate="success_rate"):
    a = b = 0
    for r in rows:
        result = _event(r, count, rate)
        if result is not None:
            a += result[0]
            b += result[1]
    return a, b


def _mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return fmean(vals) if vals else None


def _weighted_mean(rows, key, weight):
    total = count = 0
    for row in rows:
        value, n = row.get(key), row.get(weight)
        if value is not None and n and n > 0:
            total += value * n
            count += n
    return ratio(total, count)


def _levels(rows):
    # These are end-of-update levels. A promotion may occur partway through a rollout.
    levels = [r["level"] for r in rows if r.get("level") is not None]
    return dict(first_level=levels[0] if levels else None, last_level=levels[-1] if levels else None,
                level_min=min(levels, default=None), level_max=max(levels, default=None),
                level_samples=len(levels))


def _toy_trips(rows):
    """Only compare complete, matching cohorts. Do not infer from contact events."""
    keys = ("reversals", "toy_clean_reversals", "toy_ended_first_out_wait", "toy_ended_first_back")
    if not any("episodes" in r and all(k in r for k in keys) for r in rows):
        return {}
    # An old or partially flushed row must not inflate the conditional success rate.
    finished = [r for r in rows if r.get("episodes")]
    for row in finished:
        wins = _event(row, "successes", "success_rate")
        if not wins or not all(_event(row, key) for key in keys):
            return {}
        if not wins[0] <= row["toy_clean_reversals"] <= row["reversals"]:
            return {}
    result = {key: int(sum(r[key] for r in finished)) for key in keys}
    wins, episodes = _pair(finished)
    clean = result["toy_clean_reversals"]
    result.update(toy_clean_entry_rate=ratio(clean, episodes),
                  toy_clean_share=ratio(clean, result["reversals"]),
                  toy_clean_return_rate=ratio(wins, clean))
    return result


def _risk_metrics(rows, *, readback=True):
    """Pool candidate probabilities, never averaging per-update ECE values."""
    # Keep the readback cohort independent. A new frame can make a
    # prediction without a single matching historical placement.
    out = {}
    recalled = [r for r in rows if readback and all(number(r.get(k)) for k in
                ("risk_memory_known", "collision_candidates", "risk_memory_error_sum"))
                and 0 <= r["risk_memory_error_sum"] <= r["risk_memory_known"] <= r["collision_candidates"]]
    if recalled:
        known = int(sum(r["risk_memory_known"] for r in recalled))
        out.update(risk_memory_known=known,
                   risk_memory_coverage=ratio(known, sum(r["collision_candidates"] for r in recalled)),
                   risk_memory_brier=ratio(sum(r["risk_memory_error_sum"] for r in recalled), known))

    # Contact forecasts have a different denominator. A valid geometry
    # label need not have ten future control ticks in the rollout.
    out.update(_forecast_metrics(rows, ("collision", "margin"), bins=10))
    out.update(_forecast_metrics(rows, ("contact200",)))
    # Whole-robot first contacts count once per eligible new frame, regardless
    # of how many limbs touched or how soon the segment ended.
    out.update(_forecast_metrics(rows, ("first200",)))
    out.update(_forecast_metrics(rows, ("wheel_sweep",)))
    return out


def _forecast_metrics(rows, channels, bins=0):
    """Use complete, matching counters even during a partial TensorBoard flush."""
    base = channels[0]
    count, invalid = base + "_candidates", base + "_invalid"
    bin_keys = tuple(f"{base}_bin{i}" for i in range(bins))
    counts = ("tp", "predicted", "positives")
    means = ("brier", "mean_prob")

    def complete(row):
        n = row.get(count)
        if not (number(n) and n >= 0 and number(row.get(invalid))
                and row[invalid] >= 0 and all(number(row.get(k)) for k in bin_keys)):
            return False
        for prefix in channels:
            tp, predicted, positives = (row.get(f"{prefix}_{k}") for k in counts)
            if not (all(number(x) for x in (tp, predicted, positives))
                    and 0 <= tp <= min(predicted, positives) and max(predicted, positives) <= n
                    and all(number(row.get(f"{prefix}_{k}")) for k in means)):
                return False
        return True

    paired = [row for row in rows if complete(row)]
    if not paired:
        return {}
    n = int(sum(r[count] for r in paired))
    out = {count: n, invalid: int(sum(r[invalid] for r in paired))}
    if n:
        if bins:
            out[base + "_ece"] = sum(abs(sum(r[k] for r in paired)) for k in bin_keys) / n
        for name in channels:
            for field in means:
                key = f"{name}_{field}"
                out[key] = _weighted_mean(paired, key, count)
            # Only report the action contrast on the very same eligible
            # cohort. A partial TensorBoard flush must not change the baseline.
            if name == "first200" and all(number(r.get("first200_pooled_brier")) for r in paired if r[count]):
                pooled = _weighted_mean(paired, "first200_pooled_brier", count)
                out.update(first200_pooled_brier=pooled, first200_action_gain=pooled-out["first200_brier"])
            tp, predicted, positives = (int(sum(r[f"{name}_{k}"] for r in paired)) for k in counts)
            out[name + "_tp"] = tp
            out[name + "_predicted"] = predicted
            out[name + "_positives"] = positives
            rate = out[name + "_prevalence"] = positives / n
            # On sparse terrain a model predicting only the base rate may
            # have a low absolute Brier score. Compare with that same window.
            if 0. < rate < 1.:
                out[name + "_brier_skill"] = 1. - out[name + "_brier"] / (rate * (1. - rate))
            out[name + "_precision"] = ratio(tp, predicted)
            out[name + "_recall"] = ratio(tp, positives)
    return out


def _dynamic_metrics(rows):
    """Compare V7 grids on identical samples, including unfinished segments."""
    out = {}
    for prefix in ("grid_out_front", "grid_out_rear", "grid_back_front", "grid_back_rear"):
        n, hits, fixed = (prefix + suffix for suffix in ("_samples", "_hits", "_fixed"))
        paired = [r for r in rows if all(number(r.get(k)) for k in (n, hits, fixed))
                  and 0 <= r[hits] <= r[n] and 0 <= r[fixed] <= r[n]]
        if paired:
            out[n] = int(sum(r[n] for r in paired))
            out[prefix + "_coverage"] = ratio(sum(r[hits] for r in paired), out[n])
            out[prefix + "_fixed_coverage"] = ratio(sum(r[fixed] for r in paired), out[n])

    # The interpolated wheel path has one hit counter across both directions.
    # Only use rear supports from updates where that counter is also present.
    hits, outward, back = "grid_wheel_path_hits", "grid_out_rear_samples", "grid_back_rear_samples"
    paired = [r for r in rows if all(number(r.get(k)) and r[k] >= 0 for k in (hits, outward, back))
              and r[hits] <= r[outward] + r[back]]
    if paired:
        n = int(sum(r[outward] + r[back] for r in paired))
        out["grid_wheel_path_samples"] = n
        out["grid_wheel_path_coverage"] = ratio(sum(r[hits] for r in paired), n)

    velocities = ("return_steps", "return_vx_sum", "return_target_vx_sum")
    moving = [r for r in rows if all(number(r.get(k)) for k in velocities) and r["return_steps"] >= 0]
    if moving:
        n = int(sum(r["return_steps"] for r in moving))
        out["return_steps"] = n
        for key in ("return_vx", "return_target_vx"):
            out[key] = ratio(sum(r[key + "_sum"] for r in moving if r["return_steps"]), n)
    reasons = ("return_dirty_arrivals", "return_timeouts", "return_falls", "return_outside")
    ended = [r for r in rows if all(number(r.get(k)) and r[k] >= 0 for k in reasons)]
    if ended:
        out.update({k: int(sum(r[k] for r in ended)) for k in reasons})
    return out


def _precision_metrics(rows, *, warmup=False):
    """Pool contact exposures, including rollouts with no finished segment."""
    result = _risk_metrics(rows, readback=not warmup)
    # The V8 gate is an end-of-rollout decision, separate from the curriculum.
    # Never average it or borrow a stale tag from a previous TensorBoard step.
    if warmup and rows:
        result.update({k: rows[-1][k] for k in RISK_GATE if number(rows[-1].get(k))})
    result.update(_dynamic_metrics(rows))
    # No fabricated zero precision if all legs abstain.
    for rate, hits, total in (
            ("first_warning_recall", "first_warning_hits", "first_warning_events"),
            ("foothold_known_rate", "foothold_known", "foothold_queries"),
            ("foothold_precision", "foothold_correct", "foothold_proposals"),
            ("foothold_top1", "foothold_hits", "foothold_recommendations"),
            ("foothold_risk_recall", "foothold_detected", "foothold_risks")):
        paired = [r for r in rows if number(r.get(hits)) and number(r.get(total)) and 0 <= r[hits] <= r[total]]
        if paired:
            result[hits] = int(sum(r[hits] for r in paired))
            result[total] = int(sum(r[total] for r in paired))
            result[rate] = ratio(result[hits], result[total])
    # First contact is assigned on the actual tick, not at segment completion.
    # More than one body group can be involved in that same tick.
    for key in ("first_front", "first_rear", "first_body"):
        hits = [r[key] for r in rows if r.get(key) is not None]
        if hits:
            result[key] = int(sum(hits))
    # UWB and the reward terms are control-step means. Preserve sample weighting
    # if the batch size changes on resume, with a fallback for older logs.
    for key in ("uwb_age_ms", "uwb_error_mm", "toy_clean_progress",
                "toy_adjustment", "toy_rush_cost", "toy_shuffle_cost", "toy_wheel_sweep_bonus"):
        measured = [r for r in rows if r.get(key) is not None]
        if measured:
            result[key] = (_weighted_mean(measured, key, "rollout_samples")
                           if all((r.get("rollout_samples") or 0) > 0 for r in measured)
                           else _mean(measured, key))
    # Score only the default 512 x 64 workload with the full 20 GiB budget.
    # Charge failed rounds and KL rejections to wall time without crediting
    # them as completed 8-step PPO updates. Never compare them to 65k runs.
    measured = [r for r in rows if r.get("stable_batch") == 1 and r.get("walk_standard_load") == 1
                and r.get("rollout_samples") == 32768
                and r.get("ppo_planned_steps") == 8 and r.get("effective_budget_mib") == 20480
                and r.get("cuda_budget_mib") == 20480 and r.get("wall_iteration_s", 0) > 0
                and all(number(r.get(k)) for k in ("ppo_steps", "kl_stop", "budget_risk", "budget_exceeded",
                                                   "numeric_reset", "epa_reset"))]
    if measured:
        complete = sum(r["ppo_steps"] == 8 and not any(r[k] for k in (
            "kl_stop", "budget_risk", "budget_exceeded", "numeric_reset", "epa_reset")) for r in measured)
        result.update(walk_measured_rows=len(measured), walk_full_rows=complete,
                      walk_full_samples_per_s=32768 * complete / sum(r["wall_iteration_s"] for r in measured))
    for hits, exposure, scale, metric in (
        ("front_unsafe", "front_landings", 100, "front_unsafe_per_100"),
        ("rear_hits", "distance_m", 10, "rear_hits_per_10m"),
    ):
        # A partial TensorBoard flush must not add distance without contacts
        # (or vice versa). Include hits on stationary ticks in a moving window.
        paired = [r for r in rows if r.get(hits) is not None and r.get(exposure) is not None]
        if paired:
            result[hits] = int(sum(r[hits] for r in paired))
            result[exposure] = sum(r[exposure] for r in paired)
            result[metric] = ratio(scale * result[hits], result[exposure])
    for key in ("clean_distance_m", "clearance_loss", "clearance_mae_mm", "wheel_sweep_loss",
                "mean_target_speed_mps", "mean_measured_speed_mps", "goal_outside_fov_rate",
                "tof_relief_active_rate", "tof_relief_precision", "tof_relief_recall",
                "toy_occ_front_positive_rate", "toy_occ_front_pred_rate",
                "toy_occ_near_positive_rate", "toy_occ_near_pred_rate",
                "clearance_risk_precision", "clearance_risk_recall"):
        value = _mean(rows, key)
        if value is not None:
            result[key] = value
    # Only sum paired counters from the same updates. Legacy return_rate
    # measures reaching a reversal, not completing a memory leg without contact.
    for sector in ("in_fov", "out_of_fov", "practice", "return"):
        wins, ended = sector + "_wins", sector + "_segments"
        paired = [r for r in rows if number(r.get(wins)) and number(r.get(ended))
                  and 0 <= r[wins] <= r[ended]]
        if paired:
            result[wins] = int(sum(r[wins] for r in paired))
            result[ended] = int(sum(r[ended] for r in paired))
            key = "return_segment_rate" if sector == "return" else sector + "_rate"
            result[key] = ratio(result[wins], result[ended])
    resets = [r["walk_resets"] for r in rows if r.get("walk_resets") is not None]
    if resets:
        result["walk_resets"] = int(sum(resets))
    if rows and rows[-1].get("speed_cap_mps") is not None:
        result["speed_cap_mps"] = rows[-1]["speed_cap_mps"]
    return result


def _benchmark(rows):
    """Only comparable, fully recorded rollouts can qualify for the two-second goal."""
    timed = [r for r in rows if r.get("rollout_samples") == 65536 and r.get("wall_iteration_s", 0) > 0
             and r.get("ppo_planned_steps") == 8 and r.get("ppo_steps") is not None
             and r.get("kl_stop") is not None]
    if not timed:
        return {}
    full = [r for r in timed if not r["kl_stop"] and r["ppo_steps"] == r["ppo_planned_steps"]]
    return dict(benchmark_rows=len(timed), benchmark_full_rows=len(full),
                benchmark_met_rows=sum(r["wall_iteration_s"] <= 2. for r in full),
                benchmark_full_s=_mean(full, "wall_iteration_s"))


def _ppo_health(rows, config, first_step):
    """An early stop can still have committed one or more optimizer steps."""
    stats = _benchmark(rows)
    measured = [r for r in rows if r.get("ppo_steps") is not None]
    if measured:
        stats.update(ppo_step_rows=len(measured), ppo_zero_rows=sum(r["ppo_steps"] == 0 for r in measured))
        if all(r.get("ppo_planned_steps") is not None for r in measured):
            stats["ppo_planned_steps"] = _mean(measured, "ppo_planned_steps")
        elif not any("ppo_planned_steps" in r for r in measured):
            # Never apply the most recent config across an earlier resume boundary.
            start = config.get("start", 0)
            epochs, batches = config.get("epochs"), config.get("minibatches")
            if (number(start) and first_step > start
                    and all(type(x) is int and x > 0 for x in (epochs, batches))):
                stats["ppo_config_steps"] = epochs * batches
        # Weight by elapsed time. Averaging per-round rates overweights
        # cheap rounds where early stopping can prevent an update entirely.
        timed = [r for r in measured if r.get("collect_s") is not None and r.get("update_s") is not None
                 and r["collect_s"] + r["update_s"] > 0]
        if timed:
            stats["ppo_updates_per_s"] = (sum(r["ppo_steps"] for r in timed) /
                                          sum(r["collect_s"] + r["update_s"] for r in timed))
    if "ppo_updates_per_s" not in stats:
        rate = _mean(rows, "ppo_updates_per_s")
        if rate is not None:
            stats["ppo_updates_per_s"] = rate
    for key in ("ppo_microbatches", "first_minibatch_kl", "actor_lr", "aux_head_lr", "iteration_s", "wall_iteration_s",
                "fast_cmd_fraction", *STAGES):
        value = _mean(rows, key)
        if value is not None:
            stats[key] = value
    if any(key in stats for key in STAGES):
        stats["stage_rows"] = sum(any(r.get(k) is not None for k in STAGES) for r in rows)
    for key in FAST_SPEEDS:
        value = _weighted_mean(rows, key, "fast_cmd_steps")
        if value is not None:
            stats[key] = value
    for key in ("batch_retries", "replay_fallbacks", "fast_cmd_steps", *BUDGET_COUNTS):
        counts = [r[key] for r in rows if r.get(key) is not None]
        if counts:
            stats[key] = int(sum(counts))
    for key in ("batch_envs_used", "cuda_budget_mib", "rollout_samples", "rollout_kv_mib", "effective_budget_mib"):
        if rows and rows[-1].get(key) is not None:
            stats[key] = rows[-1][key]
    for key in ("peak_cuda_mib", "device_used_mib", *BUDGET_MAXIMA):
        recorded = [r[key] for r in rows if r.get(key) is not None]
        if recorded:
            stats[key] = max(recorded)
    return stats


def _window(rows, previous):
    wins, n = _pair(rows)
    old_wins, old_n = _pair(previous)
    rate, old = ratio(wins, n), ratio(old_wins, old_n)
    stats = dict(episodes=n, successes=wins, success_rate=rate, previous=old,
                 delta=rate-old if rate is not None and old is not None else None,
                 iterations=len(rows), previous_iterations=len(previous),
                 previous_episodes=old_n, previous_successes=old_wins,
                 previous_reward=_mean(previous, "reward"))
    stats.update(_levels(rows))
    stats.update(_toy_trips(rows))
    stats.update({"previous_" + k: v for k, v in _levels(previous).items()})
    for count, name in FAILURE_RATES:
        stats[name] = ratio(*_pair(rows, count, None))
        stats["previous_" + name] = ratio(*_pair(previous, count, None))
    for name, count in (("arrival_rate", "arrivals"), ("gentle_rate", "gentle_arrivals"),
                        ("return_rate", "reversals")):
        a, b = _pair(rows, count, name)
        stats[name] = ratio(a, b)
        if name == "arrival_rate" and b == n and n:
            stats["dirty_arrivals"] = max(0, a-wins)
    # Do not count a partially flushed result twice when the final row
    # contains episodes but no success counter yet.
    complete = [r for r in rows if not r.get("episodes") or _event(r, "successes", "success_rate")]
    for key in COUNTS:
        observed = [r[key] for r in complete if r.get(key) is not None]
        if observed:
            stats[key] = int(sum(observed))
    stats.update({k: _mean(rows, k) for k in MEANS})
    for key in TOY_MEANS:
        value = _mean(rows, key)
        if value is not None:
            stats[key] = value
    for key in ("episode_steps", "episode_return", "progress"):
        stats[key] = _weighted_mean(rows, key, "episodes")
    stats["mean_waypoint_hit_error_m"] = _weighted_mean(rows, "mean_waypoint_hit_error_m", "waypoint_hits")
    stats["toy_peak_n"] = max((r["toy_peak_n"] for r in rows if "toy_peak_n" in r), default=None)
    stats["peak_target_vx"] = max((r["peak_target_vx"] for r in rows if "peak_target_vx" in r), default=None)
    return stats


def _curves(steps, rows):
    """Sample ~200 points. Each event has its own count of observed episodes.

    Keep step, three success rates, reward, level and throughput at indices 0–6.
    Append timeout, fall and outside rates (three windows each), abs_y and KL.
    """
    if not steps:
        return []
    stride = max(1, ceil(len(steps)/200))
    points = []
    events = [("successes", "success_rate"), *((key, None) for key, _ in FAILURE_RATES)]
    # One row per integer iteration. Only the last 500 rows plus their starting
    # prefix can contribute, even when some iteration numbers are missing.
    totals = [deque([(0, 0)], maxlen=max(WINDOWS)+1) for _ in events]
    for i, step in enumerate(steps, 1):
        row = rows[step]
        for prefix, (key, fallback) in zip(totals, events):
            a, b = _event(row, key, fallback) or (0, 0)
            hits, episodes = prefix[-1]
            prefix.append((hits+a, episodes+b))
        if i != 1 and i != len(steps) and i % stride:
            continue
        offsets = [bisect_right(steps, step-width, 0, i)-i-1 for width in WINDOWS]
        rates = []
        for prefix in totals:
            hits, episodes = prefix[-1]
            for offset in offsets:
                before_hits, before_episodes = prefix[offset]
                rates.append(ratio(hits-before_hits, episodes-before_episodes))
        group = [rows[s] for s in steps[max(0, i-stride):i]]
        points.append([step, *rates[:3], _mean(group, "reward"), row.get("level"),
                       _mean(group, "samples_per_s"), *rates[3:], _mean(group, "abs_y"),
                       _mean(group, "approx_kl")])
    return points


def _task(config):
    env = config.get("env") or {}
    course = config.get("course") or {}
    terrain = config.get("challenge") or course.get("challenge") or env.get("terrain") or config.get("terrain")
    if (config.get("stair_velocity") or env.get("stair_velocity")):
        mode = "direct"
    elif (config.get("command_mode") or env.get("command_mode")) == "waypoint":
        mode = "waypoint"
    else:
        mode = "route" if terrain else None
    if course and not course.get("challenge") and terrain in ("flat", "stones"):
        terrain = "stones"
    return terrain, mode


def _setup(config):
    """Export only known scalar training options. Never pass through paths or arbitrary env keys."""
    env = config.get("env") or {}
    result = {}
    flags = ("adaptive_speed", "fmn_toys", "toy_corridor", "tf32", "route_guard",
             "precision_walk", "spatial_toys", "foothold_memory", "collision_probability", "dynamic_footholds",
             "risk_warmup")
    for key in (*SETUP_CHOICES, "steps", "epochs", "minibatches", "seed", "target_kl",
                "speed", "lr", "level_floor", "waypoint_forward_cap", *flags):
        value = config.get(key)
        if value is None or key in ("waypoint_forward_cap", "route_guard"):
            value = env.get(key)
        if key in SETUP_CHOICES:
            valid = value in SETUP_CHOICES[key]
        elif key in flags:
            valid = isinstance(value, bool)
        else:
            valid = type(value) in (int, float) and isfinite(value)
        if valid:
            result[key] = value
    if env.get("walk_reward_v7") is True or result.get("toy_objective") == "omni_footprint_v7":
        result["dynamic_footholds"] = True
    return result


def _course_snapshot(rows, steps, size):
    """Never combine a new level with the previous window's counts or target."""
    latest = {}
    for step in reversed(steps[-10:]):
        row = rows[step]
        if ("window_episodes" in row) != ("window_wins" in row):
            continue  # TensorBoard is partway through writing the counters
        if "level" in row:
            latest = {key: row.get(key) for key in COURSE}
            latest["course_step"] = step
            break
    size = latest.get("window_size") or size
    n, wins, threshold = (latest.get(k) for k in ("window_episodes", "window_wins", "promotion_threshold"))
    if (all(number(x) and int(x) == x for x in (size, n, wins)) and 0 <= wins <= n < size
            and number(threshold) and 0 < threshold <= 1):
        # TensorBoard scalars may represent 0.8 as 0.8000000119. Simultaneous
        # completions can increase both the final denominator and wins needed.
        target = ceil(round(threshold, 7) * size - 1.e-9)
        needed, remaining = max(0, target - wins), size - n
        latest.update(window_target_wins=target, window_needed_wins=needed,
                      window_remaining=remaining, window_possible=needed <= remaining)
    return latest, size


def summarize(rows, config, fallback_target=None):
    steps = sorted(rows)
    step = steps[-1] if steps else int(config.get("start") or 0)
    target = config.get("end") or config.get("until")
    if not target and config.get("iterations"):
        target = config.get("start", 0) + config["iterations"]
    terrain, mode = _task(config)
    course = config.get("course") or {}
    setup = _setup(config)
    if "risk_warmup" not in setup and any(
            "risk_alpha" in rows[k] and "risk_gate_windows" in rows[k] for k in steps[-10:]):
        setup["risk_warmup"] = True
    warmup = setup.get("risk_warmup", False)
    if warmup:
        setup["dynamic_footholds"] = True
    # Some old or copied logs only carry the objective, course or walk counters.
    # Generic toy waypoints and the unrelated footprint_v3 remain round trips.
    if (setup.get("precision_walk") or setup.get("dynamic_footholds") or setup.get("collision_probability")
            or setup.get("foothold_memory")
            or setup.get("spatial_toys") or setup.get("toy_objective") in WALK_OBJECTIVES
            or course.get("precision_walk") is True
            or any("walk_resets" in rows[k] for k in steps[-10:])):
        setup["precision_walk"] = True
        terrain, mode = "toys", "waypoint"
    windows = {}
    for w in WINDOWS:
        lo = bisect_right(steps, step-w)
        earlier = bisect_right(steps, step-2*w)
        current_steps, previous_steps = steps[lo:], steps[earlier:lo]
        current = [rows[k] for k in current_steps]
        stats = _window(current, [rows[k] for k in previous_steps])
        if setup.get("precision_walk"):
            stats.update(_precision_metrics(current, warmup=warmup))
        if current:
            stats.update(_ppo_health(current, config, current_steps[0]))
        stats.update(first_step=current_steps[0] if current_steps else None,
                     last_step=current_steps[-1] if current_steps else None,
                     previous_first_step=previous_steps[0] if previous_steps else None,
                     previous_last_step=previous_steps[-1] if previous_steps else None)
        windows[str(w)] = stats
    # A write can end between two tags. Keep counters and level from one tick.
    recent = [rows[k] for k in reversed(steps[-10:])]
    latest = {key: next((r[key] for r in recent if key in r), None) for key in LATEST}
    snapshot, size = _course_snapshot(rows, steps, course.get("window") or config.get("window"))
    latest.update(snapshot)
    target = target if number(target) and target > 0 else fallback_target
    times = [r["wall_iteration_s"] if r.get("wall_iteration_s", 0) > 0 else r["collect_s"] + r["update_s"]
             for r in (rows[k] for k in steps[-50:]) if r.get("wall_iteration_s", 0) > 0
             or (r.get("collect_s", 0) > 0 and r.get("update_s", 0) > 0)]
    # Unlike "latest" (which tolerates a partial TensorBoard flush), the
    # selected iteration must never substitute an older rollout's counters.
    row = rows.get(step, {})
    cutoff = {k: row[k] for k in ("episodes", "reward", "timeouts", "falls", "outside",
                                  "level", "toy_events", "approx_kl", "toy_first_back_hits",
                                  "toy_first_out_wait_hits", *TOY_MEANS, *REPLAY_METRICS, *STAGES,
                                  "fast_cmd_fraction", "fast_cmd_steps") if k in row}
    if row.get("fast_cmd_steps", 0) > 0:
        cutoff.update({k: row[k] for k in FAST_SPEEDS if k in row})
    cutoff.update(_benchmark([row]))
    if setup.get("precision_walk"):
        cutoff.update(_precision_metrics([row], warmup=warmup))
        if "toy_first_hits" in row:
            cutoff["toy_first_hits"] = row["toy_first_hits"]
    cutoff.update(_toy_trips([row]))
    event = _event(row, "successes", "success_rate")
    if event:
        cutoff.update(successes=event[0], success_rate=ratio(*event))
    return dict(step=step, target=target, terrain=terrain, mode=mode, windows=windows, setup=setup,
                latest=latest, cutoff=cutoff, history=_curves(steps, rows), seconds_per_step=fmean(times) if times else None,
                course_size=size,
                num_envs=config.get("num_envs"), profile=setup.get("profile"), speed=setup.get("speed"))
