"""Select a frozen teacher from matched, first-episode Toy evaluations."""
from statistics import fmean

from .distill_course import GENTLE_PERCENT, GOAL_PERCENT


_COUNTS = ("episodes", "goals", "clean_goals", "gentle_goals", "faults")
_RATES = ("gentle_goal_rate", "clean_goal_rate", "goal_rate")


def _level(entry, toys, num_envs):
    layouts = entry.get("layouts")
    if not isinstance(layouts, list) or len(layouts) < 2:
        raise ValueError(f"{toys} toys: need at least two held-out layouts per teacher")
    seeds = set()
    counts = dict.fromkeys(_COUNTS, 0)
    for row in layouts:
        if not isinstance(row, dict) or type(row.get("seed")) is not int or row["seed"] < 0:
            raise ValueError(f"{toys} toys: invalid layout seed")
        seed = row["seed"]
        if seed in seeds:
            raise ValueError(f"{toys} toys: duplicate layout seed {seed}")
        seeds.add(seed)
        if any(type(row.get(k)) is not int or not 0 <= row[k] <= num_envs for k in counts):
            raise ValueError(f"{toys} toys, seed {seed}: missing or invalid episode counts")
        if row["episodes"] != num_envs or not row["clean_goals"] <= row["gentle_goals"] <= row["goals"]:
            raise ValueError(f"{toys} toys, seed {seed}: inconsistent first-episode budget or goals")
        for key in counts:
            counts[key] += row[key]

    summary = entry.get("summary")
    if not isinstance(summary, dict) or any(summary.get(k) != n for k, n in counts.items()):
        raise ValueError(f"{toys} toys: summary differs from the per-layout counts")
    # Never rank by rounded percentages or by the candidate's position in results.
    n = counts["episodes"]
    return dict(toys=toys, seeds=sorted(seeds), **counts,
                goal_rate=counts["goals"] / n, gentle_goal_rate=counts["gentle_goals"] / n,
                clean_goal_rate=counts["clean_goals"] / n)


def _matched(reports):
    if not isinstance(reports, list) or len(reports) < 2:
        raise ValueError("Need at least two toy levels including 4 toys")
    levels = {}
    candidates = {}
    for report in reports:
        if (not isinstance(report, dict) or report.get("task") != "toys-distill"
                or report.get("mode") != "teacher" or report.get("dr") != "deploy"):
            raise ValueError("Expected deploy teacher evaluations for toys-distill")
        toys, num_envs, results = report.get("toys"), report.get("num_envs"), report.get("results")
        if type(toys) is not int or not 1 <= toys <= 128 or toys in levels:
            raise ValueError("Duplicate or invalid toy level")
        if type(num_envs) is not int or num_envs < 1 or not isinstance(results, list) or len(results) < 2:
            raise ValueError(f"{toys} toys: need at least two teachers and a positive first-episode budget")
        level = {}
        seeds = None
        for entry in results:
            if not isinstance(entry, dict):
                raise ValueError("Invalid teacher evaluation entry")
            sha, path, step = entry.get("sha256"), entry.get("checkpoint"), entry.get("iteration")
            if not isinstance(sha, str) or not sha or sha in level:
                raise ValueError(f"{toys} toys: duplicate or missing teacher SHA-256")
            if not isinstance(path, str) or not path or type(step) is not int or step < 1:
                raise ValueError(f"{toys} toys: missing teacher checkpoint or iteration")
            identity = dict(sha256=sha, checkpoint=path, iteration=step)
            if candidates.setdefault(sha, identity) != identity:
                raise ValueError("Teacher identity changed between levels")
            score = _level(entry, toys, num_envs)
            if seeds is not None and score["seeds"] != seeds:
                raise ValueError(f"{toys} toys: teachers must share the same layout seeds")
            seeds = score["seeds"]
            level[sha] = score
        levels[toys] = level
    if 4 not in levels or any(level.keys() != candidates.keys() for level in levels.values()):
        raise ValueError("Need identical teacher SHA-256 sets at all levels including 4 toys")
    return candidates, levels


def select_teacher(reports):
    """Qualify at L0, then compare gentle, clean and overall arrivals across levels."""
    try:
        candidates, levels = _matched(reports)
    except ValueError as exc:
        return dict(winner=None, ranking=[], reason=str(exc))
    ranking = []
    for sha, identity in candidates.items():
        scores = [levels[k][sha] for k in sorted(levels)]
        faults = sum(s["faults"] for s in scores)
        start = levels[4][sha]
        reasons = []
        if faults:
            reasons.append(f"{faults} numerical faults")
        if 100 * start["goals"] < GOAL_PERCENT * start["episodes"]:
            reasons.append(f"L0 goal rate below {GOAL_PERCENT}%")
        if 100 * start["gentle_goals"] < GENTLE_PERCENT * start["episodes"]:
            reasons.append(f"L0 gentle goal rate below {GENTLE_PERCENT}%")
        macro = {"macro_" + k: fmean(s[k] for s in scores) for k in _RATES}
        ranking.append(dict(**identity, **macro, eligible=not reasons, reason=", ".join(reasons),
                            faults=faults, levels=scores))
    ranking.sort(key=lambda r: (not r["eligible"], *(-r["macro_" + k] for k in _RATES), r["sha256"]))
    if not ranking[0]["eligible"]:
        return dict(winner=None, ranking=ranking, reason="No fault-free teacher meets both L0 thresholds")
    return dict(winner=ranking[0], ranking=ranking,
                reason="Passed L0 without numerical faults across levels, ranked by macro gentle, clean and goal rates")
