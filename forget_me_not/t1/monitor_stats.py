"""Reporting for T1 rollouts. Curriculum windows and display windows are distinct."""
from bisect import bisect_right
from math import ceil, isfinite
from statistics import fmean

WINDOWS = (20, 100, 500)
COUNTS = ("falls", "outside", "timeouts", "numeric_reset", "toy_events", "toy_back_events",
          "toy_first_hits", "timeout_out", "timeout_wait", "timeout_back", "timeout_home",
          "timeout_cross", "exit_lateral", "exit_longitudinal", "waypoint_hits", "gates_paid")
MEANS = ("reward", "gait_match", "samples_per_s", "collect_s", "update_s", "approx_kl", "entropy",
         "mean_abs_target_vx", "mean_abs_measured_vx", "vx_mae", "vy_mae", "wz_mae",
         "critic", "policy", "loss", "abs_y", "clip_fraction")
LATEST = ("level", "promotion_threshold", "promotion_streak", "last_window_rate",
          "window_episodes", "window_wins", "stair_height_cm", "total_samples",
          "peak_cuda_mib", "device_used_mib", "vision_ramp")


def number(v):
    return isinstance(v, (float, int)) and isfinite(v)


def ratio(a, b):
    return a / b if a is not None and b else None


def _event(row, count, rate):
    # A zero-episode update is normal. A missing metric is not a failure.
    n = row.get("episodes")
    if not n or n < 0:
        return None
    value = row.get(count)
    if value is None and row.get(rate) is not None:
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
    vals = [r[key] for r in rows if key in r]
    return fmean(vals) if vals else None


def _window(rows, previous):
    wins, n = _pair(rows)
    rate, old = ratio(wins, n), ratio(*_pair(previous))
    stats = dict(episodes=n, successes=wins, success_rate=rate, previous=old,
                 delta=rate-old if rate is not None and old is not None else None,
                 iterations=len(rows))
    for name, count in (("arrival_rate", "arrivals"), ("gentle_rate", "gentle_arrivals"),
                        ("return_rate", "reversals")):
        a, b = _pair(rows, count, name)
        stats[name] = ratio(a, b)
        if name == "arrival_rate" and b == n and n:
            stats["dirty_arrivals"] = max(0, a-wins)
    # Do not count a partially flushed result twice when the final row
    # contains episodes but no success counter yet.
    complete = [r for r in rows if not r.get("episodes") or _event(r, "successes", "success_rate")]
    stats.update({k: int(sum(r.get(k, 0) for r in complete)) for k in COUNTS if any(k in r for r in complete)})
    stats.update({k: _mean(rows, k) for k in MEANS})
    stats["toy_peak_n"] = max((r["toy_peak_n"] for r in rows if "toy_peak_n" in r), default=None)
    stats["peak_target_vx"] = max((r["peak_target_vx"] for r in rows if "peak_target_vx" in r), default=None)
    return stats


def _curves(steps, rows):
    """Sample at most ~200 x positions. Each rate uses all episodes in its window."""
    if not steps:
        return []
    stride = max(1, ceil(len(steps)/200))
    points, wins, count = [], [0], [0]
    for i, step in enumerate(steps, 1):
        a, b = _event(rows[step], "successes", "success_rate") or (0, 0)
        wins.append(wins[-1]+a)
        count.append(count[-1]+b)
        if i != 1 and i != len(steps) and i % stride:
            continue
        rates = []
        for width in WINDOWS:
            k = bisect_right(steps, step-width, 0, i)
            rates.append(ratio(wins[i]-wins[k], count[i]-count[k]))
        group = [rows[s] for s in steps[max(0, i-stride):i]]
        points.append([step, *rates, _mean(group, "reward"), rows[step].get("level"),
                       _mean(group, "samples_per_s")])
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
        windows[str(w)] = _window([rows[k] for k in steps[lo:]], [rows[k] for k in steps[earlier:lo]])
    # A write can end between two tags. Keep counters and level from one tick.
    recent = [rows[k] for k in reversed(steps[-10:])]
    latest = {key: next((r[key] for r in recent if key in r), None) for key in LATEST}
    current = next((r for r in recent if "window_wins" in r and "window_episodes" in r), None)
    if current:
        for key in ("window_wins", "window_episodes", "level", "promotion_streak", "stair_height_cm"):
            latest[key] = current.get(key)
    target = target if number(target) and target > 0 else fallback_target
    times = [r["collect_s"] + r["update_s"] for r in (rows[k] for k in steps[-50:])
             if r.get("collect_s", 0) > 0 and r.get("update_s", 0) > 0]
    return dict(step=step, target=target, terrain=terrain, mode=mode, windows=windows,
                latest=latest, history=_curves(steps, rows), seconds_per_step=fmean(times) if times else None,
                course_size=course.get("window") or config.get("window"),
                num_envs=config.get("num_envs"), profile=config.get("profile"),
                speed=config.get("speed") or (config.get("env") or {}).get("speed"))
