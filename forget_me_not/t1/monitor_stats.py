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
REPLAY_METRICS = ("ppo_microbatches", "batch_envs_used", "batch_retries")
COURSE = ("level", "promotion_threshold", "promotion_streak", "last_window_rate",
          "last_window_level", "window_episodes", "window_wins", "stair_height_cm",
          "toy_count", "window_size")
LATEST = ("total_samples", "peak_cuda_mib", "device_used_mib", "vision_ramp")
SETUP_CHOICES = {"engine": ("mujoco", "mjx-warp", "isaaclab"), "lab_tof": ("v25", "enhanced"),
                 "profile": ("paper", "small"), "toy_objective": ("footprint_v1", "footprint_v2", "footprint_v3"),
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
    # F/B passes are a per-update mean, retries a window total. Report the
    # actual final width after any OOM fallback, never a fractional average.
    passes = _mean(rows, "ppo_microbatches")
    if passes is not None:
        stats["ppo_microbatches"] = passes
    retries = [r["batch_retries"] for r in rows if r.get("batch_retries") is not None]
    if retries:
        stats["batch_retries"] = int(sum(retries))
    if rows and rows[-1].get("batch_envs_used") is not None:
        stats["batch_envs_used"] = rows[-1]["batch_envs_used"]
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
    for key in (*SETUP_CHOICES, "steps", "epochs", "minibatches", "seed", "target_kl",
                "speed", "lr", "adaptive_speed", "fmn_toys", "toy_corridor"):
        value = config.get(key)
        if value is None:
            value = env.get(key)
        if key in SETUP_CHOICES:
            valid = value in SETUP_CHOICES[key]
        elif key in ("adaptive_speed", "fmn_toys", "toy_corridor"):
            valid = isinstance(value, bool)
        else:
            valid = type(value) in (int, float) and isfinite(value)
        if valid:
            result[key] = value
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
    windows = {}
    for w in WINDOWS:
        lo = bisect_right(steps, step-w)
        earlier = bisect_right(steps, step-2*w)
        current_steps, previous_steps = steps[lo:], steps[earlier:lo]
        stats = _window([rows[k] for k in current_steps], [rows[k] for k in previous_steps])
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
    times = [r["collect_s"] + r["update_s"] for r in (rows[k] for k in steps[-50:])
             if r.get("collect_s", 0) > 0 and r.get("update_s", 0) > 0]
    setup = _setup(config)
    # Unlike "latest" (which tolerates a partial TensorBoard flush), the
    # selected iteration must never substitute an older rollout's counters.
    row = rows.get(step, {})
    cutoff = {k: row[k] for k in ("episodes", "reward", "timeouts", "falls", "outside",
                                  "level", "toy_events", "approx_kl", "toy_first_back_hits",
                                  "toy_first_out_wait_hits", *TOY_MEANS, *REPLAY_METRICS) if k in row}
    cutoff.update(_toy_trips([row]))
    event = _event(row, "successes", "success_rate")
    if event:
        cutoff.update(successes=event[0], success_rate=ratio(*event))
    return dict(step=step, target=target, terrain=terrain, mode=mode, windows=windows, setup=setup,
                latest=latest, cutoff=cutoff, history=_curves(steps, rows), seconds_per_step=fmean(times) if times else None,
                course_size=size,
                num_envs=config.get("num_envs"), profile=setup.get("profile"), speed=setup.get("speed"))
