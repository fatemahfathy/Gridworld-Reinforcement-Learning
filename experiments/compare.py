"""Combine training logs and the robustness evaluation into report tables and figures.

Run after ``python evaluate.py``::

    python -m experiments.compare                  # tables + figures from saved files
    python -m experiments.compare --time-training  # also re-time every trainer on this machine

Inputs (written by the other scripts, never modified here):

* ``results/robustness/episodes.csv``, ``failures.jsonl`` and ``protocol.json`` from ``evaluate.py``
* ``training_logs/<algorithm>/seed_<n>.csv`` from each agent's trainer
* ``results/value_iteration/summary.csv`` from ``python -m agents.value_iteration``

Outputs go to ``results/comparison/``:

* ``robustness_table.csv``: per algorithm and condition, the mean over the training seeds of
  each seed's 100-episode average, with the SD across seeds, a 95% t-interval, and the paired
  change from the original condition
* ``rankings.csv``: rank of each method per condition (by mean return, then success)
* ``method_differences.csv``: paired difference in mean return between every two methods per
  condition, with a 95% t-interval across seeds (tells a real rank change from a tie)
* ``training_table.csv``: training budget, logged and re-measured time, final training return
  and a convergence point, per algorithm
* ``failure_summary.csv`` and ``failure_examples.json``: what the failed episodes did
* ``training_time.csv`` (only with ``--time-training``): one fresh in-memory training run per
  seed, timed on this machine, and whether it reproduced the committed policy
* ``exact_per_seed.csv`` and ``exact_table.csv``: each frozen policy's expected return and success
  probability computed exactly from the model (no sampling), as a cross-check of the episodes
* ``tables.md``: the same tables in Markdown, ready for ``docs/report.md``
* ``convergence.png`` and ``robustness.png``
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Optional, Sequence
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ("value_iteration", "q_learning", "reinforce")
CONDITIONS = ("original", "starting_states", "transition_change", "reward_change")
NAMES = {"value_iteration": "Value Iteration", "q_learning": "Q-Learning", "reinforce": "REINFORCE"}
CONDITION_NAMES = {"original": "Original", "starting_states": "Different starts",
                   "transition_change": "Movement dynamics", "reward_change": "Reward schedule"}
# Categorical slots 1-3 of the validated palette (blue, orange, aqua), in fixed order.
COLORS = {"value_iteration": "#257de0", "q_learning": "#f47230", "reinforce": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WINDOW = 50  # Q-Learning logs the mean return of each block of 50 episodes; REINFORCE is binned to match.
TOTAL_CORES = 3

# Two-sided 95% critical values of Student's t (df 1-30); the normal value beyond that.
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t95(df: int) -> float:
    return _T95[df - 1] if 1 <= df <= len(_T95) else 1.96


def describe(values: Sequence[float]) -> dict:
    """Mean, SD and 95% t-interval of per-seed values (seeds are the independent units)."""
    values = [float(v) for v in values]
    centre = mean(values)
    spread = stdev(values) if len(values) > 1 else 0.0
    half = t95(len(values) - 1) * spread / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {"mean": centre, "sd": spread, "low": centre - half, "high": centre + half}


# ----------------------------------------------------------------------------- loading
def read_csv(path: Path) -> list:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_episodes(path: Path) -> dict:
    """Group evaluation episodes by (algorithm, condition, training seed)."""
    grouped = defaultdict(list)
    for row in read_csv(path):
        grouped[(row["algorithm"], row["variant"], int(row["training_seed"]))].append({
            "return": float(row["return"]), "success": row["success"] == "True",
            "steps": int(row["steps"]),
            "cores": TOTAL_CORES - int(row["remaining_collectibles"])})
    return grouped


def load_log(algorithm: str, seed: int, root: Path = ROOT) -> dict:
    """Return {metric_name: [(iteration, value, elapsed_seconds), ...]} for one training log."""
    series = defaultdict(list)
    for row in read_csv(root / "training_logs" / algorithm / f"seed_{seed}.csv"):
        series[row["metric_name"]].append(
            (int(row["iteration"]), float(row["metric"]), float(row["elapsed_seconds"])))
    return series


def learning_curve(algorithm: str, seed: int, root: Path = ROOT) -> tuple:
    """Mean training return per block of WINDOW episodes, as (block end episodes, means)."""
    points = load_log(algorithm, seed, root)["episode_return"]
    if algorithm == "q_learning":  # already one point per block of WINDOW episodes
        return np.array([p[0] for p in points]), np.array([p[1] for p in points])
    returns = np.array([p[1] for p in points])
    blocks = len(returns) // WINDOW
    means = returns[:blocks * WINDOW].reshape(blocks, WINDOW).mean(axis=1)
    return np.arange(1, blocks + 1) * WINDOW, means


# ----------------------------------------------------------------------------- tables
def robustness_rows(episodes: dict, seeds: Sequence[int]) -> list:
    per_seed = {key: {"return": mean(e["return"] for e in rows),
                      "success": mean(e["success"] for e in rows),
                      "steps": mean(e["steps"] for e in rows),
                      "cores": mean(e["cores"] for e in rows), "n": len(rows)}
                for key, rows in episodes.items()}
    table = []
    for algorithm in ALGORITHMS:
        for condition in CONDITIONS:
            seed_stats = [per_seed[(algorithm, condition, s)] for s in seeds]
            baseline = [per_seed[(algorithm, "original", s)] for s in seeds]
            ret = describe([s["return"] for s in seed_stats])
            success = describe([s["success"] for s in seed_stats])
            # Paired change: the same training seed and the same evaluation episode seeds.
            d_ret = describe([s["return"] - b["return"] for s, b in zip(seed_stats, baseline)])
            d_success = describe([s["success"] - b["success"] for s, b in zip(seed_stats, baseline)])
            table.append({
                "algorithm": algorithm, "condition": condition, "seeds": len(seeds),
                "episodes": sum(s["n"] for s in seed_stats),
                "mean_return": ret["mean"], "return_sd": ret["sd"],
                "return_ci95_low": ret["low"], "return_ci95_high": ret["high"],
                "success_rate": success["mean"], "success_sd": success["sd"],
                "success_ci95_low": success["low"], "success_ci95_high": success["high"],
                "mean_steps": mean(s["steps"] for s in seed_stats),
                "mean_cores_collected": mean(s["cores"] for s in seed_stats),
                "return_change": d_ret["mean"], "return_change_ci95_low": d_ret["low"],
                "return_change_ci95_high": d_ret["high"],
                "success_change": d_success["mean"]})
    return table


def ranking_rows(table: list) -> list:
    """Rank methods within each condition: higher mean return first, success rate breaks ties.

    Values equal to 2 decimals share a rank (Value Iteration and Q-Learning follow the same
    route in several conditions and score identically).
    """
    rows = []
    for condition in CONDITIONS:
        entries = [r for r in table if r["condition"] == condition]
        key = {r["algorithm"]: (round(r["mean_return"], 2), round(r["success_rate"], 3)) for r in entries}
        for r in entries:
            better = sum(1 for other in key.values() if other > key[r["algorithm"]])
            rows.append({"condition": condition, "algorithm": r["algorithm"], "rank": better + 1,
                         "mean_return": r["mean_return"], "success_rate": r["success_rate"]})
    return rows


def pairwise_rows(episodes: dict, seeds: Sequence[int]) -> list:
    """Paired difference in mean return between two methods, per condition.

    The methods share training seeds and evaluation episodes, so the per-seed differences are
    paired. A 95% interval that excludes 0 means the rank order between the two is not a tie.
    """
    per_seed = {key: mean(e["return"] for e in rows) for key, rows in episodes.items()}
    rows = []
    for condition in CONDITIONS:
        for index, first in enumerate(ALGORITHMS):
            for second in ALGORITHMS[index + 1:]:
                diff = describe([per_seed[(first, condition, s)] - per_seed[(second, condition, s)]
                                 for s in seeds])
                rows.append({"condition": condition, "method": first, "minus": second,
                             "return_difference": diff["mean"], "ci95_low": diff["low"],
                             "ci95_high": diff["high"],
                             "interval_excludes_zero": not diff["low"] <= 0 <= diff["high"]})
    return rows


def first_block_reaching(episodes: np.ndarray, means: np.ndarray, level: float) -> Optional[int]:
    hits = np.flatnonzero(means >= level)
    return int(episodes[hits[0]]) if hits.size else None


def training_rows(seeds: Sequence[int], vi_summary: list, timing: Optional[list], root: Path = ROOT) -> list:
    rows = []
    vi = [r for r in vi_summary if int(r["seed"]) in seeds]
    vi_time = describe([float(r["total_seconds"]) for r in vi])
    rows.append({
        "algorithm": "value_iteration", "budget": f"{int(vi[0]['iterations'])} sweeps (to theta 1e-6)",
        "env_interactions": 0, "logged_seconds_mean": vi_time["mean"], "logged_seconds_sd": vi_time["sd"],
        "final_training_return_mean": float(vi[0]["expected_return_from_starts"]),
        "final_training_return_sd": stdev(float(r["expected_return_from_starts"]) for r in vi),
        "first_positive_block_mean": None, "first_block_at_10_mean": None,
        "first_block_at_10_range": None})
    for algorithm in ("q_learning", "reinforce"):
        logged, final, positive, at10, interactions = [], [], [], [], 0
        for seed in seeds:
            log = load_log(algorithm, seed, root)
            logged.append(log["episode_return"][-1][2])
            episodes, means = learning_curve(algorithm, seed, root)
            final.append(means[-1])
            positive.append(first_block_reaching(episodes, means, 0.0))
            at10.append(first_block_reaching(episodes, means, 10.0))
            interactions = max(interactions, int(episodes[-1]))
        rows.append({
            "algorithm": algorithm, "budget": f"{interactions:,} episodes",
            "env_interactions": interactions,
            "logged_seconds_mean": mean(logged), "logged_seconds_sd": stdev(logged),
            "final_training_return_mean": mean(final), "final_training_return_sd": stdev(final),
            "first_positive_block_mean": mean(p for p in positive if p is not None),
            "first_block_at_10_mean": mean(p for p in at10 if p is not None),
            "first_block_at_10_range": f"{min(at10)}-{max(at10)}" if None not in at10 else "not reached"})
    if timing:
        for row in rows:
            seconds = [t["seconds"] for t in timing if t["algorithm"] == row["algorithm"]]
            row["measured_seconds_mean"], row["measured_seconds_sd"] = mean(seconds), stdev(seconds)
    return rows


# ----------------------------------------------------------------------------- failures
def failure_pattern(trajectory: list) -> str:
    """Label what a failed episode was doing during its last 20 steps."""
    tail = trajectory[-20:]
    visited = {tuple(step[0]) for step in tail} | {tuple(tail[-1][4])}
    bumps = sum(1 for step in tail if step[0] == step[4])
    if len(visited) == 1:
        return "stuck against a wall"
    if len(visited) == 2 and bumps == 0:
        return "oscillating between two cells"
    return "wandering"


def failure_tables(path: Path) -> tuple:
    by_case = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            by_case[(record["algorithm"], record["variant"])].append(record)
    summary, examples = [], []
    for (algorithm, condition), records in sorted(by_case.items(), key=lambda kv: (
            ALGORITHMS.index(kv[0][0]), CONDITIONS.index(kv[0][1]))):
        patterns = Counter(failure_pattern(r["trajectory"]) for r in records)
        starts = Counter(tuple(r["trajectory"][0][0][:2]) for r in records)
        seeds = Counter(r["training_seed"] for r in records)
        summary.append({
            "algorithm": algorithm, "condition": condition, "failures": len(records),
            "timed_out": sum(r["truncated"] for r in records),
            "mean_return": mean(r["return"] for r in records),
            "patterns": "; ".join(f"{name}: {count}" for name, count in patterns.most_common()),
            "top_start_cells": "; ".join(f"{cell}: {count}" for cell, count in starts.most_common(6)),
            "failures_per_seed": "; ".join(f"{seed}: {seeds[seed]}" for seed in sorted(seeds))})
        # One representative per pattern: the earliest such episode of the lowest seed.
        for name in patterns:
            record = min((r for r in records if failure_pattern(r["trajectory"]) == name),
                         key=lambda r: (r["training_seed"], r["episode"]))
            arrows = "".join("UDLR"[step[1]] for step in record["trajectory"][:16])
            examples.append({
                "algorithm": algorithm, "condition": condition, "pattern": name,
                "training_seed": record["training_seed"], "episode": record["episode"],
                "start": record["trajectory"][0][0], "return": record["return"],
                "steps": record["steps"], "cores_left": record["remaining_collectibles"],
                "slips": sum(1 for step in record["trajectory"] if step[1] != step[2]),
                "first_actions": arrows})
    return summary, examples


# ----------------------------------------------------------------------------- exact check
def exact_rows(seeds: Sequence[int]) -> list:
    """Expected return and success probability of every frozen policy, computed from the model.

    Finite-horizon policy evaluation (100 steps, undiscounted, the evaluator's scoring) on each
    condition's transition model, averaged uniformly over that condition's start cells. This
    removes the sampling noise of the 100 evaluation episodes, so the spread that is left comes
    only from the training seeds. Works for deterministic and stochastic policy tables.
    """
    from gridworld import Gridworld
    from gridworld.policies import Policy, policy_path

    rows = []
    for condition in CONDITIONS:
        env = Gridworld(condition)
        states, actions = env.get_states(), env.get_actions()
        outcomes = [[[(p, env.get_state_id(nxt), r, done) for p, nxt, r, done in env.get_transitions(s, a)]
                     for a in actions] for s in states]
        starts = [env.get_state_id((*cell, env.full_mask)) for cell in env.config.start_cells()]
        for algorithm in ALGORITHMS:
            for seed in seeds:
                table = np.asarray(Policy.load(env, policy_path(algorithm, seed))._table, dtype=float)
                probs = np.eye(len(actions))[table.astype(int)] if table.ndim == 1 else table
                ret, win = np.zeros(len(states)), np.zeros(len(states))
                for _ in range(env.config.max_steps):
                    new_ret, new_win = np.zeros(len(states)), np.zeros(len(states))
                    for s in range(len(states)):
                        for a in range(len(actions)):
                            if probs[s, a] == 0:
                                continue
                            for p, nxt, r, done in outcomes[s][a]:
                                weight = probs[s, a] * p
                                new_ret[s] += weight * (r + (0.0 if done else ret[nxt]))
                                new_win[s] += weight * (1.0 if done else win[nxt])
                    ret, win = new_ret, new_win
                rows.append({"algorithm": algorithm, "condition": condition, "seed": seed,
                             "expected_return": float(ret[starts].mean()),
                             "success_probability": float(win[starts].mean())})
        env.close()
    return rows


def exact_summary(rows: list) -> list:
    summary = []
    for algorithm in ALGORITHMS:
        for condition in CONDITIONS:
            picked = [r for r in rows if r["algorithm"] == algorithm and r["condition"] == condition]
            ret = describe([r["expected_return"] for r in picked])
            win = describe([r["success_probability"] for r in picked])
            summary.append({"algorithm": algorithm, "condition": condition, "seeds": len(picked),
                            "expected_return": ret["mean"], "expected_return_sd": ret["sd"],
                            "expected_return_ci95_low": ret["low"], "expected_return_ci95_high": ret["high"],
                            "success_probability": win["mean"], "success_probability_sd": win["sd"]})
    return summary


# ----------------------------------------------------------------------------- re-timing
def time_training(seeds: Sequence[int]) -> list:
    """Retrain every method in memory on this machine; never touches committed files."""
    from agents import q_learning
    from agents.reinforce import train as reinforce
    from agents.value_iteration import ValueIterationAgent
    from gridworld import Gridworld
    from gridworld.policies import Policy, policy_path

    rows = []
    for seed in seeds:
        env = Gridworld("original")
        committed = np.array(Policy.load(env, policy_path("value_iteration", seed))._table)
        clock = perf_counter()
        agent = ValueIterationAgent(env, seed=seed)
        agent.train()
        seconds = perf_counter() - clock
        rows.append({"algorithm": "value_iteration", "seed": seed, "seconds": seconds,
                     "matches_committed": bool(np.array_equal(agent.policy, committed)),
                     "max_abs_difference": float(np.abs(agent.policy - committed).max())})

        committed = np.array(Policy.load(env, policy_path("q_learning", seed))._table)
        with patch.object(q_learning, "record_progress"):
            clock = perf_counter()
            q_table, _ = q_learning.train(Gridworld("original"), seed=seed)
            seconds = perf_counter() - clock
        greedy = np.argmax(q_table, axis=1)
        rows.append({"algorithm": "q_learning", "seed": seed, "seconds": seconds,
                     "matches_committed": bool(np.array_equal(greedy, committed)),
                     "max_abs_difference": float(np.abs(greedy - committed).max())})

        committed = np.array(Policy.load(env, policy_path("reinforce", seed))._table)
        with patch.object(Policy, "save"):
            clock = perf_counter()
            probabilities, _ = reinforce.train(seed, log=False)
            seconds = perf_counter() - clock
        difference = float(np.abs(probabilities - committed).max())
        rows.append({"algorithm": "reinforce", "seed": seed, "seconds": seconds,
                     "matches_committed": difference < 1e-9,
                     "max_abs_difference": difference,
                     "greedy_actions_agree": int((probabilities.argmax(1) == committed.argmax(1)).sum()),
                     "states": len(committed)})
        env.close()
    for row in rows:  # one column set for the CSV
        row.setdefault("greedy_actions_agree", "")
        row.setdefault("states", "")
    return rows


# ----------------------------------------------------------------------------- figures
def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_convergence(seeds: Sequence[int], vi_curves: list, optimum: float, path: Path,
                     root: Path = ROOT) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (learn, plan) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True,
                                      gridspec_kw={"width_ratios": [3, 1.1], "wspace": 0.08})
    # Zoom on the converged part, placed in the empty space under the curves.
    zoom = learn.inset_axes([0.42, 0.08, 0.55, 0.5])
    for ax in (learn, plan, zoom):
        _style(ax)
    learn.hlines(optimum, 0, 10_000, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    zoom.axhline(optimum, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    for algorithm in ("q_learning", "reinforce"):
        curves = [learning_curve(algorithm, seed, root) for seed in seeds]
        episodes = curves[0][0]
        stacked = np.vstack([c[1] for c in curves])
        centre = stacked.mean(axis=0)
        for ax in (learn, zoom):
            ax.fill_between(episodes, stacked.min(axis=0), stacked.max(axis=0),
                            color=COLORS[algorithm], alpha=0.16, linewidth=0)
            ax.plot(episodes, centre, color=COLORS[algorithm], linewidth=2 if ax is learn else 1.5,
                    label=NAMES[algorithm])
        learn.annotate(f"{NAMES[algorithm]}  {centre[-1]:.1f}", (episodes[-1], centre[-1]),
                       xytext=(6, -9 if algorithm == "reinforce" else 4), textcoords="offset points",
                       color=TEXT, fontsize=9, va="center")
    learn.text(150, optimum + 7, f"Value Iteration optimum: expected return {optimum:.1f}",
               color=MUTED, fontsize=9)
    learn.set_xlim(0, 12_200)
    learn.set_xticks(range(0, 10_001, 2_000))
    learn.set_ylim(-330, 40)
    learn.set_xlabel("Training episode", color=TEXT)
    learn.set_ylabel("Return (mean of each 50-episode block)", color=TEXT)
    learn.set_title("Q-Learning and REINFORCE: training return (line: mean of 5 seeds, band: min to max)",
                    loc="left", fontsize=10, color=TEXT)
    learn.legend(loc="lower left", bbox_to_anchor=(0.06, 0.06), frameon=False, fontsize=9, labelcolor=TEXT)
    zoom.set_xlim(5_000, 10_000)
    zoom.set_ylim(0, 17)
    zoom.set_title("Zoom: episodes 5,000 to 10,000", loc="left", fontsize=8.5, color=MUTED)
    zoom.tick_params(labelsize=8)

    # One line per seed: the seed only breaks ties, so the curves differ in the early sweeps.
    sweeps = np.arange(1, len(vi_curves[0]) + 1)
    settled = []
    for index, curve in enumerate(vi_curves):
        plan.plot(sweeps, curve, color=COLORS["value_iteration"], linewidth=1.3, alpha=0.75, marker="o",
                  markersize=3.5, label="One line per seed" if index == 0 else None)
        off = np.flatnonzero(~np.isclose(curve, optimum))
        settled.append(int(off[-1]) + 2 if off.size else 1)  # first sweep from which it stays optimal
    span = f"{min(settled)}" if min(settled) == max(settled) else f"{min(settled)}\u2013{max(settled)}"
    plan.annotate(f"{optimum:.1f} from sweep {span}", (max(settled), optimum), xytext=(-6, -16),
                  textcoords="offset points", color=TEXT, fontsize=9)
    plan.set_xticks(sweeps[::2])
    plan.set_xlim(0.5, len(sweeps) + 0.5)
    plan.set_xlabel("Value Iteration sweep", color=TEXT)
    plan.set_title("Value Iteration: greedy policy's expected return", loc="left", fontsize=10, color=TEXT)
    plan.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.text(0.01, -0.06, "Q-Learning curves include epsilon-greedy exploration (epsilon decays to 0.05); "
             "REINFORCE curves sample its stochastic policy. 5 seeds per method.\nValue Iteration needs no "
             "episodes: each sweep updates all 224 states from the model. The seed only breaks ties, so early sweeps differ by seed.",
             fontsize=8, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_robustness(table: list, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (success_ax, return_ax) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.22})
    width, x = 0.26, np.arange(len(CONDITIONS))
    for ax, key, scale in ((success_ax, "success", 100), (return_ax, "return", 1)):
        _style(ax)
        for offset, algorithm in enumerate(ALGORITHMS):
            rows = [next(r for r in table if r["algorithm"] == algorithm and r["condition"] == c)
                    for c in CONDITIONS]
            centre = np.array([r[f"{key}_rate" if key == "success" else "mean_return"] for r in rows]) * scale
            low = np.array([r[f"{key}_ci95_low"] for r in rows]) * scale
            high = np.array([r[f"{key}_ci95_high"] for r in rows]) * scale
            if key == "success":
                low, high = np.clip(low, None, 100), np.clip(high, None, 100)
            positions = x + (offset - 1) * width
            ax.bar(positions, centre, width, color=COLORS[algorithm], edgecolor="white",
                   linewidth=2, label=NAMES[algorithm])
            ax.errorbar(positions, centre, yerr=[centre - low, high - centre], fmt="none",
                        ecolor=TEXT, elinewidth=1, capsize=2.5)
            for position, value, top, bottom in zip(positions, centre, high, low):
                # Label only the bars that moved away from the best result.
                if (key == "success" and value < 99.95) or (key == "return" and value < -20):
                    # Inside the bar: below the lower whisker for success, near zero for return.
                    # Return labels are staggered so neighbouring bars' labels do not touch.
                    y, text = ((bottom - 2, f"{value:.1f}") if key == "success"
                               else (-9 - 14 * max(offset - 1, 0), f"{value:.1f}".replace("-", "\u2212")))
                    ax.text(position, y, text, ha="center", va="top", fontsize=8, color=TEXT)
        ax.set_xticks(x, [CONDITION_NAMES[c].replace(" ", "\n", 1) for c in CONDITIONS], color=TEXT)
        ax.axhline(0, color=MUTED, linewidth=0.8)
    success_ax.set_ylim(0, 108)
    success_ax.set_ylabel("Success rate (%)", color=TEXT)
    success_ax.set_title("Success rate", loc="left", fontsize=10, color=TEXT)
    return_ax.set_ylim(-175, 30)
    return_ax.set_ylabel("Mean episode return", color=TEXT)
    return_ax.set_title("Mean return", loc="left", fontsize=10, color=TEXT)
    handles, labels = success_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9.5,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.01, -0.03, "Frozen policies trained on the original map only. Bars: mean of 5 training "
             "seeds, each scored on 100 episodes per condition. Whiskers: 95% t-interval across seeds.",
             fontsize=8, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- markdown
def _pm(centre: float, spread: float, digits: int = 2) -> str:
    return f"{centre:.{digits}f} ± {spread:.{digits}f}"


def markdown_tables(table: list, ranking: list, training: list, failures: list, exact: list,
                    differences: Optional[list] = None) -> str:
    lines = ["<!-- Generated by `python -m experiments.compare`; do not edit by hand. -->", "",
             "### Robustness (mean ± SD across 5 training seeds; 95% CI in brackets)", "",
             "| Method | Condition | Mean return | 95% CI | Success rate | Mean steps | Cores | "
             "Δ return vs original [95% CI] | Δ success |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(
            f"| {NAMES[r['algorithm']]} | {CONDITION_NAMES[r['condition']]} | "
            f"{_pm(r['mean_return'], r['return_sd'])} | [{r['return_ci95_low']:.2f}, {r['return_ci95_high']:.2f}] | "
            f"{100 * r['success_rate']:.1f}% ± {100 * r['success_sd']:.1f} | {r['mean_steps']:.1f} | "
            f"{r['mean_cores_collected']:.2f} | "
            + ("— | — |" if r["condition"] == "original" else
               f"{r['return_change']:+.2f} [{r['return_change_ci95_low']:+.2f}, "
               f"{r['return_change_ci95_high']:+.2f}] | {100 * r['success_change']:+.1f} pp |"))
    lines += ["", "### Ranking per condition (1 = best; mean return, then success rate)", "",
              "| Condition | " + " | ".join(NAMES[a] for a in ALGORITHMS) + " |",
              "|---|---|---|---|"]
    for condition in CONDITIONS:
        ranks = {r["algorithm"]: r["rank"] for r in ranking if r["condition"] == condition}
        lines.append(f"| {CONDITION_NAMES[condition]} | " + " | ".join(str(ranks[a]) for a in ALGORITHMS) + " |")
    if differences:
        lines += ["", "### Paired difference in mean return between methods (95% CI across seeds)", "",
                  "| Condition | Difference | Mean [95% CI] | Interval excludes 0 |", "|---|---|---|---|"]
        for r in differences:
            lines.append(f"| {CONDITION_NAMES[r['condition']]} | {NAMES[r['method']]} − {NAMES[r['minus']]} | "
                         f"{r['return_difference']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | "
                         f"{'yes' if r['interval_excludes_zero'] else 'no'} |")
    lines += ["", "### Training cost and convergence (original map, 5 seeds)", "",
              "| Method | Budget | Time per seed, re-measured here (s) | Time per seed, as logged (s) | "
              "Final training return | First 50-episode block ≥ 0 | First block ≥ 10 (range) |",
              "|---|---|---|---|---|---|---|"]
    for r in training:
        measured = (_pm(r["measured_seconds_mean"], r["measured_seconds_sd"], 3)
                    if "measured_seconds_mean" in r else "—")
        lines.append(
            f"| {NAMES[r['algorithm']]} | {r['budget']} | {measured} | "
            f"{_pm(r['logged_seconds_mean'], r['logged_seconds_sd'], 3)} | "
            f"{_pm(r['final_training_return_mean'], r['final_training_return_sd'])} | "
            + ("—" if r["first_positive_block_mean"] is None else f"episode {r['first_positive_block_mean']:,.0f}")
            + " | "
            + ("—" if r["first_block_at_10_mean"] is None else
               f"episode {r['first_block_at_10_mean']:,.0f} ({r['first_block_at_10_range']})")
            + " |")
    lines += ["", "### Cross-check: exact expected values from the model (mean ± SD across 5 seeds)", "",
              "| Method | Condition | Expected return | 95% CI | Success probability | "
              "Sampled mean return (above) |", "|---|---|---|---|---|---|"]
    sampled = {(r["algorithm"], r["condition"]): r["mean_return"] for r in table}
    for r in exact:
        lines.append(
            f"| {NAMES[r['algorithm']]} | {CONDITION_NAMES[r['condition']]} | "
            f"{_pm(r['expected_return'], r['expected_return_sd'])} | "
            f"[{r['expected_return_ci95_low']:.2f}, {r['expected_return_ci95_high']:.2f}] | "
            f"{100 * r['success_probability']:.1f}% ± {100 * r['success_probability_sd']:.1f} | "
            f"{sampled[(r['algorithm'], r['condition'])]:.2f} |")
    lines += ["", "### Failed evaluation episodes", "",
              "| Method | Condition | Failures | Timed out | Mean return | What the agent was doing | "
              "Most common start cells |", "|---|---|---|---|---|---|---|"]
    for r in failures:
        lines.append(f"| {NAMES[r['algorithm']]} | {CONDITION_NAMES[r['condition']]} | {r['failures']} / 500 | "
                     f"{r['timed_out']} | {r['mean_return']:.1f} | {r['patterns']} | {r['top_start_cells']} |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- entry point
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--robustness", type=Path, default=ROOT / "results" / "robustness")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "comparison")
    parser.add_argument("--time-training", action="store_true",
                        help="retrain each method in memory on this machine to time it fairly")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    protocol = json.loads((args.robustness / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("random_demo"):
        parser.error("results/robustness was produced with --demo-random; run `python evaluate.py` first.")
    seeds = protocol["training_seeds"]

    episodes = load_episodes(args.robustness / "episodes.csv")
    table = robustness_rows(episodes, seeds)
    ranking = ranking_rows(table)
    differences = pairwise_rows(episodes, seeds)
    failures, examples = failure_tables(args.robustness / "failures.jsonl")

    timing = None
    timing_path = args.out / "training_time.csv"
    if args.time_training:
        timing = time_training(seeds)
        write_csv(timing_path, timing)
    elif timing_path.exists():
        timing = [{**row, "seconds": float(row["seconds"])} for row in read_csv(timing_path)]
    vi_summary = read_csv(ROOT / "results" / "value_iteration" / "summary.csv")
    training = training_rows(seeds, vi_summary, timing)

    exact_per_seed = exact_rows(seeds)
    exact = exact_summary(exact_per_seed)
    write_csv(args.out / "exact_per_seed.csv", exact_per_seed)
    write_csv(args.out / "exact_table.csv", exact)
    write_csv(args.out / "robustness_table.csv", table)
    write_csv(args.out / "rankings.csv", ranking)
    write_csv(args.out / "method_differences.csv", differences)
    write_csv(args.out / "training_table.csv", training)
    write_csv(args.out / "failure_summary.csv", failures)
    (args.out / "failure_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    (args.out / "tables.md").write_text(markdown_tables(table, ranking, training, failures, exact, differences),
                                         encoding="utf-8")

    # The Value Iteration curve is recomputed (milliseconds): its log stores residuals only.
    from agents.value_iteration import ValueIterationAgent
    from gridworld import Gridworld
    env = Gridworld("original")
    starts = [(*cell, env.full_mask) for cell in env.config.start_cells()]
    vi_curves = [ValueIterationAgent(env, seed=seed).train(track_starts=starts, horizon=env.config.max_steps)
                 .greedy_returns for seed in seeds]
    env.close()
    plot_convergence(seeds, vi_curves, vi_curves[0][-1], args.out / "convergence.png")
    plot_robustness(table, args.out / "robustness.png")

    for r in table:
        print(f"{NAMES[r['algorithm']]:<16} {CONDITION_NAMES[r['condition']]:<16} "
              f"return {_pm(r['mean_return'], r['return_sd']):>16}  success {100 * r['success_rate']:5.1f}%")
    print(f"Wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
