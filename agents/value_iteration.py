"""Value Iteration (Dynamic Programming) for the shared Gridworld environment.

Issue #6. The planner reads only the environment's model interface:

    get_states(), get_actions(), get_state_id(state), get_transitions(state, action)

It never calls reset() or step() while planning. Value Iteration computes the
optimal values directly from the transition model instead of learning from
sampled episodes.

Bellman optimality update, applied to every state in each sweep:

    V_{k+1}(s) = max_a  sum_{s'} p(s'|s,a) * [ r(s,a,s') + gamma * V_k(s') * (1 - done) ]

Here ``done`` is the ``terminated`` flag of the transition, so a true terminal
(the goal) contributes no downstream value. The 100-step limit is an external
truncation, so it is not part of the model. Planning stops when the largest
change in one sweep (the Bellman residual) drops below ``theta``. The greedy
policy is then

    pi(s) = argmax_a  sum_{s'} p(s'|s,a) * [ r(s,a,s') + gamma * V(s') * (1 - done) ]

Seeds: the values do not depend on the seed. The seed only breaks ties
between actions whose values are equal, for example two equally short routes.
The five seeds can therefore give different, equally optimal policies.

Run from the project root to plan, export and check the five policies:

    python -m agents.value_iteration
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from time import perf_counter
from typing import Callable, Optional, Sequence

import numpy as np

ALGORITHM = "value_iteration"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / ALGORITHM
TIE_TOLERANCE = 1e-9
PROBABILITY_TOLERANCE = 1e-9

# progress(iteration, bellman_residual, elapsed_seconds)
ProgressCallback = Callable[[int, float, float], None]


@dataclass
class PlanningResult:
    """What one planning run produced: convergence and timing, for the report."""

    seed: int
    gamma: float
    theta: float
    iterations: int
    converged: bool
    final_residual: float
    model_seconds: float
    planning_seconds: float
    residuals: list = field(default_factory=list, repr=False)
    # Expected (undiscounted, step-capped) return of the greedy policy after each sweep.
    # Empty unless train() was given start states to track.
    greedy_returns: list = field(default_factory=list, repr=False)

    @property
    def total_seconds(self) -> float:
        return self.model_seconds + self.planning_seconds


class ValueIterationAgent:
    """Tabular Value Iteration with greedy policy extraction.

    Typical use::

        env = Gridworld("original")
        agent = ValueIterationAgent(env, gamma=0.95, theta=1e-6, seed=0)
        result = agent.train()
        action = agent.select_action(env.reset(seed=0))
        agent.save_policy()  # policies/value_iteration/seed_0.json
    """

    def __init__(self, env, gamma: float = 0.95, theta: float = 1e-6,
                 max_iterations: int = 10_000, seed: int = 0, tie_break: str = "random"):
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must be in [0, 1) so that Value Iteration converges.")
        if theta <= 0:
            raise ValueError("theta must be positive.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if tie_break not in ("random", "first"):
            raise ValueError("tie_break must be 'random' or 'first'.")
        self.env = env
        self.gamma = float(gamma)
        self.theta = float(theta)
        self.max_iterations = int(max_iterations)
        self.seed = int(seed)
        self.tie_break = tie_break
        self.states = tuple(env.get_states())
        self.actions = tuple(env.get_actions())
        self.values = np.zeros(len(self.states))
        self.q_values = np.zeros((len(self.states), len(self.actions)))
        self.policy: Optional[np.ndarray] = None
        self.result: Optional[PlanningResult] = None
        self._model = None

    # ------------------------------------------------------------------ model
    def _build_model(self) -> list:
        """Cache the transition model by state ID.

        ``model[s][a]`` is a list of ``(probability, next_state_id, reward, terminated)``.
        Building it once avoids calling get_transitions() again in every sweep.
        """
        get_id = self.env.get_state_id
        model = []
        for state in self.states:
            rows = []
            for action in self.actions:
                outcomes = [(float(p), get_id(next_state), float(reward), bool(terminated))
                            for p, next_state, reward, terminated in self.env.get_transitions(state, action)]
                total = sum(p for p, *_ in outcomes)
                if abs(total - 1.0) > PROBABILITY_TOLERANCE:
                    raise ValueError(f"Transition probabilities for {state}, action {action} sum to {total}.")
                rows.append(outcomes)
            model.append(rows)
        return model

    def _action_values(self, state_id: int, values: Sequence[float]) -> list:
        """One-step look-ahead: the expected value of each action in one state."""
        return [sum(p * (reward + (0.0 if terminated else self.gamma * values[next_id]))
                    for p, next_id, reward, terminated in outcomes)
                for outcomes in self._model[state_id]]

    # --------------------------------------------------------------- planning
    def train(self, progress: Optional[ProgressCallback] = None,
              track_starts: Optional[Sequence] = None, horizon: int = 100) -> PlanningResult:
        """Run Value Iteration until the Bellman residual is below theta.

        Each iteration is one synchronous sweep over every state: all new values
        are computed from the previous sweep's values.

        If ``track_starts`` is given, the expected return of the greedy policy
        from those start states is also recorded after every sweep (a
        "return versus iteration" curve comparable with the learning agents'
        "return versus episode" curves). That bookkeeping is not counted in
        ``planning_seconds``.
        """
        clock = perf_counter()
        self._model = self._build_model()
        model_seconds = perf_counter() - clock

        start_ids = [self.env.get_state_id(s) for s in track_starts] if track_starts else []
        values = [0.0] * len(self.states)
        residuals, greedy_returns = [], []
        converged = False
        planning_seconds = 0.0
        for iteration in range(1, self.max_iterations + 1):
            clock = perf_counter()
            # Bellman optimality backup for every state, using only the previous sweep's values.
            new_values = [max(self._action_values(s, values)) for s in range(len(self.states))]
            residual = max(abs(new - old) for new, old in zip(new_values, values))
            values = new_values
            planning_seconds += perf_counter() - clock
            residuals.append(residual)
            if start_ids:
                q_values = np.array([self._action_values(s, values) for s in range(len(self.states))])
                greedy_returns.append(self.policy_return(self._greedy_policy(q_values), start_ids, horizon))
            if progress is not None:
                progress(iteration, residual, planning_seconds)
            if residual < self.theta:
                converged = True
                break

        # Policy extraction: act greedily with respect to the converged values.
        self.values = np.array(values)
        self.q_values = np.array([self._action_values(s, values) for s in range(len(self.states))])
        self.policy = self._greedy_policy(self.q_values)
        self.result = PlanningResult(
            seed=self.seed, gamma=self.gamma, theta=self.theta, iterations=len(residuals),
            converged=converged, final_residual=residuals[-1], model_seconds=model_seconds,
            planning_seconds=planning_seconds, residuals=residuals, greedy_returns=greedy_returns)
        if not converged:
            print(f"Warning: Value Iteration stopped after {self.max_iterations} iterations "
                  f"with residual {residuals[-1]:.3g} > theta {self.theta:g}.", file=sys.stderr)
        return self.result

    def policy_return(self, policy: Sequence[int], start_ids: Sequence[int], horizon: int) -> float:
        """Exact expected undiscounted return of a fixed policy, capped at ``horizon`` steps.

        This is finite-horizon policy evaluation on the model,
        J_h(s) = sum_{s'} p(s'|s,pi(s)) * [ r + J_{h-1}(s') * (1 - done) ],  J_0 = 0,
        averaged uniformly over the start states. It measures the same quantity as
        the episode return in evaluation (sum of rewards, truncated at the step limit),
        but without sampling noise.
        """
        index = {action: i for i, action in enumerate(self.actions)}
        returns = [0.0] * len(self.states)
        for _ in range(horizon):
            returns = [sum(p * (reward + (0.0 if terminated else returns[next_id]))
                           for p, next_id, reward, terminated in self._model[s][index[int(policy[s])]])
                       for s in range(len(self.states))]
        return mean(returns[s] for s in start_ids)

    def _greedy_policy(self, q_values: np.ndarray) -> np.ndarray:
        """Pick the best action in every state. The seed breaks exact ties."""
        rng = Random(self.seed)
        policy = np.empty(len(self.states), dtype=np.int64)
        for s, row in enumerate(q_values):
            best = row.max()
            tied = [self.actions[i] for i, q in enumerate(row) if q >= best - TIE_TOLERANCE]
            policy[s] = tied[0] if self.tie_break == "first" or len(tied) == 1 else rng.choice(tied)
        return policy

    # ----------------------------------------------------------------- acting
    def select_action(self, state) -> int:
        """Return the greedy action for a state tuple."""
        if self.policy is None:
            raise RuntimeError("Call train() or load_policy() first.")
        return int(self.policy[self.env.get_state_id(state)])

    def tied_actions(self, state) -> tuple:
        """All actions whose value equals the best value in this state."""
        if self.result is None:
            raise RuntimeError("Call train() first.")
        row = self.q_values[self.env.get_state_id(state)]
        return tuple(self.actions[i] for i, q in enumerate(row) if q >= row.max() - TIE_TOLERANCE)

    def is_absorbing(self, state_id: int) -> bool:
        """True for a terminal state: every action loops back to it with zero reward."""
        if self._model is None:
            raise RuntimeError("Call train() first.")
        return all(outcomes == [(1.0, state_id, 0.0, True)] for outcomes in self._model[state_id])

    def value(self, state) -> float:
        """Return V(s) for a state tuple."""
        return float(self.values[self.env.get_state_id(state)])

    # ------------------------------------------------------------- policy IO
    def save_policy(self, path: Optional[Path] = None) -> Path:
        """Export the greedy policy in the team format (an action ID per state ID)."""
        from gridworld.policies import Policy, policy_path

        if self.policy is None:
            raise RuntimeError("Call train() before save_policy().")
        path = Path(path) if path is not None else policy_path(ALGORITHM, self.seed)
        Policy(self.env, self.policy).save(path)
        return path

    def load_policy(self, path: Optional[Path] = None) -> None:
        """Load a frozen policy. The team loader checks that the state order matches."""
        from gridworld.policies import Policy, policy_path

        path = Path(path) if path is not None else policy_path(ALGORITHM, self.seed)
        Policy.load(self.env, path)
        table = np.asarray(json.loads(path.read_text(encoding="utf-8"))["policy"])
        if table.ndim != 1:
            raise ValueError("A Value Iteration policy must be deterministic (one action per state).")
        self.policy = table.astype(np.int64)


# ---------------------------------------------------------------- evaluation
def run_episodes(env, agent: ValueIterationAgent, episodes: int, evaluation_seed: int) -> list:
    """Play the frozen greedy policy. This is a quick check on one environment.

    The official robustness comparison is ``evaluate.py``.
    """
    rng = Random(evaluation_seed)
    rows = []
    for _ in range(episodes):
        state = env.reset(rng.getrandbits(64))
        start = state
        done = False
        while not done:
            state, _, terminated, truncated, _ = env.step(agent.select_action(state))
            done = terminated or truncated
        rows.append({"start": start, **env.get_episode_statistics()})
    return rows


def summarize_episodes(rows: list, total_items: Optional[int] = None) -> dict:
    returns = [row["return"] for row in rows]
    summary = {"episodes": len(rows), "mean_return": mean(returns), "return_sd": pstdev(returns),
               "success_rate": mean(float(row["success"]) for row in rows),
               "mean_steps": mean(row["steps"] for row in rows)}
    if total_items is not None and rows and "remaining_collectibles" in rows[0]:
        summary["mean_items_collected"] = mean(total_items - row["remaining_collectibles"] for row in rows)
    return summary


def gamma_sensitivity(gammas: Sequence[float], theta: float, episodes: int, evaluation_seed: int,
                      tie_break: str = "random") -> list:
    """Plan once per discount factor (seed 0) and record how the policy changes.

    This supports the report's hyperparameter discussion. It plans on the original
    environment only and is never used to choose the exported policies' settings
    based on a test variant.
    """
    from gridworld import Gridworld

    rows = []
    for gamma in gammas:
        env = Gridworld("original")
        agent = ValueIterationAgent(env, gamma=gamma, theta=theta, seed=0, tie_break=tie_break)
        result = agent.train()
        check = summarize_episodes(run_episodes(env, agent, episodes, evaluation_seed),
                                   total_items=env.full_mask.bit_count())
        rows.append({"gamma": gamma, "iterations": result.iterations, "converged": result.converged,
                     "planning_ms": 1000 * result.planning_seconds, **check})
    return rows


# --------------------------------------------------------------------- plots
def plot_convergence(results: Sequence[PlanningResult], path: Path) -> None:
    """Left: Bellman residual per sweep (symlog, so a residual of 0 still shows).
    Right: expected return of the greedy policy after each sweep."""
    from matplotlib import use
    use("Agg")
    from matplotlib import pyplot as plt

    has_returns = all(r.greedy_returns for r in results)
    figure, axes = plt.subplots(1, 2 if has_returns else 1, figsize=(12 if has_returns else 7, 4),
                                layout="constrained", squeeze=False)
    residual_axis = axes[0][0]
    for result in results:
        residual_axis.plot(range(1, result.iterations + 1), result.residuals, marker=".",
                           label=f"seed {result.seed}")
    theta = results[0].theta
    residual_axis.axhline(theta, color="black", linestyle="--", linewidth=1, label=f"theta = {theta:g}")
    residual_axis.set_yscale("symlog", linthresh=theta)
    residual_axis.set_ylim(bottom=0)
    residual_axis.set_xlabel("Iteration (one sweep over all states)")
    residual_axis.set_ylabel("Bellman residual  max |V_k+1 - V_k|")
    residual_axis.set_title("Value Iteration convergence")
    residual_axis.grid(alpha=0.25)
    residual_axis.legend()
    if has_returns:
        return_axis = axes[0][1]
        for result in results:
            return_axis.plot(range(1, result.iterations + 1), result.greedy_returns, marker=".",
                             label=f"seed {result.seed}")
        return_axis.set_xlabel("Iteration (one sweep over all states)")
        return_axis.set_ylabel("Expected episode return of greedy policy")
        return_axis.set_title("Greedy policy return during planning")
        return_axis.grid(alpha=0.25)
        return_axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_value_function(agent: ValueIterationAgent, path: Path) -> None:
    """Heatmap of V(s) with greedy arrows while every collectible remains.

    On a collectible's own cell the agent has just picked it up, so that cell
    shows the state with that collectible's bit cleared.
    """
    from matplotlib import use
    use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    states = set(agent.states)
    rows = 1 + max(s[0] for s in states)
    cols = 1 + max(s[1] for s in states)
    full_mask = max(s[2] for s in states)
    config = getattr(agent.env, "config", None)
    goal = tuple(getattr(config, "goal", ())) or None
    # Bit i of the mask belongs to the i-th collectible in the configuration.
    item_bits = {tuple(cell): 1 << i for i, cell in enumerate(getattr(config, "collectibles", ()))}

    grid = np.full((rows, cols), np.nan)
    arrows = {}
    for r in range(rows):
        for c in range(cols):
            state = (r, c, full_mask & ~item_bits.get((r, c), 0))
            if state in states and (r, c) != goal:
                grid[r, c] = agent.value(state)
                arrows[r, c] = agent.select_action(state)

    figure, axis = plt.subplots(figsize=(1.1 * cols + 2, 1.1 * rows + 1), layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#444444")  # walls
    image = axis.imshow(grid, cmap=cmap)
    figure.colorbar(image, ax=axis, label="V(s)")
    if goal is not None:
        axis.add_patch(Rectangle((goal[1] - 0.5, goal[0] - 0.5), 1, 1, color="#d4a017"))
        axis.text(goal[1], goal[0], "GOAL\nV = 0\n(terminal)", ha="center", va="center", fontsize=8,
                  weight="bold")
    deltas = ((0, -0.3), (0, 0.3), (-0.3, 0), (0.3, 0))  # (dx, dy) for up, down, left, right
    for (r, c), action in arrows.items():
        label = f"{grid[r, c]:.1f}" + ("\n(item taken)" if (r, c) in item_bits else "")
        dx, dy = deltas[action]
        axis.arrow(c - dx / 2, r - dy / 2, dx, dy, head_width=0.15, color="white", length_includes_head=True)
        axis.text(c, r + 0.33, label, ha="center", va="center", color="white", fontsize=7)
    axis.set_xticks(range(cols))
    axis.set_yticks(range(rows))
    axis.set_xlabel("column")
    axis.set_ylabel("row")
    axis.set_title(f"V(s) and greedy action, all collectibles remaining (gamma = {agent.gamma:g}, seed {agent.seed})")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


# ----------------------------------------------------------------------- CLI
def _policy_digest(policy: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(policy, dtype=np.int64).tobytes()).hexdigest()[:12]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan, export and check Value Iteration policies.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--tie-break", choices=("random", "first"), default="random")
    parser.add_argument("--eval-episodes", type=int, default=100,
                        help="Episodes per seed for the sanity check on the original environment.")
    parser.add_argument("--evaluation-seed", type=int, default=2024)
    parser.add_argument("--sensitivity-gammas", nargs="*", type=float, default=[0.0, 0.1, 0.5, 0.9, 0.95, 0.99],
                        help="Discount factors for the sensitivity table (pass none to skip it).")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-save", action="store_true", help="Do not write policies or training logs.")
    parser.add_argument("--no-plot", action="store_true", help="Skip the Matplotlib figures.")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")
    args.out = args.out.resolve()

    from gridworld import Gridworld
    from gridworld.policies import record_progress

    results, agents, records = [], [], []
    for seed in args.seeds:
        env = Gridworld("original")  # plan on the original environment only (bonus rule)
        agent = ValueIterationAgent(env, args.gamma, args.theta, args.max_iterations, seed, args.tie_break)
        starts = [(*cell, env.full_mask) for cell in env.config.start_cells()]
        progress = None
        if not args.no_save:
            log = ROOT / "training_logs" / ALGORITHM / f"seed_{seed}.csv"
            log.unlink(missing_ok=True)  # one fresh log per run

            def progress(iteration, residual, elapsed, seed=seed):
                record_progress(ALGORITHM, seed, iteration, residual, elapsed, "bellman_residual")
        result = agent.train(progress, track_starts=starts, horizon=env.config.max_steps)
        policy_file = None if args.no_save else agent.save_policy()
        check = summarize_episodes(run_episodes(env, agent, args.eval_episodes, args.evaluation_seed),
                                   total_items=env.full_mask.bit_count())
        record = {"algorithm": ALGORITHM, "seed": seed, "environment": "original",
                  "gamma": result.gamma, "theta": result.theta, "tie_break": args.tie_break,
                  "iterations": result.iterations, "converged": result.converged,
                  "final_residual": result.final_residual, "model_seconds": result.model_seconds,
                  "planning_seconds": result.planning_seconds, "total_seconds": result.total_seconds,
                  "expected_return_from_starts": result.greedy_returns[-1],
                  "policy_sha256_12": _policy_digest(agent.policy),
                  "policy_file": None if policy_file is None else policy_file.relative_to(ROOT).as_posix(),
                  "start_state_values": {str(s): agent.value(s) for s in starts},
                  "sanity_check": {"note": "Not the report's evaluation; use evaluate.py for that.",
                                   "evaluation_seed": args.evaluation_seed, **check},
                  "residuals": result.residuals, "greedy_returns": result.greedy_returns}
        results.append(result)
        agents.append(agent)
        records.append(record)

    args.out.mkdir(parents=True, exist_ok=True)
    for record in records:
        (args.out / f"seed_{record['seed']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    columns = ["seed", "gamma", "theta", "iterations", "converged", "final_residual", "model_seconds",
               "planning_seconds", "total_seconds", "expected_return_from_starts", "mean_return",
               "return_sd", "success_rate", "mean_steps", "mean_items_collected", "policy_sha256_12"]
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record[key] if key in record else record["sanity_check"].get(key)
                             for key in columns})

    sensitivity = []
    if args.sensitivity_gammas:
        sensitivity = gamma_sensitivity(args.sensitivity_gammas, args.theta, args.eval_episodes,
                                        args.evaluation_seed, args.tie_break)
        with (args.out / "gamma_sensitivity.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sensitivity[0]))
            writer.writeheader()
            writer.writerows(sensitivity)

    reference = agents[0]
    decision_states = [i for i in range(len(reference.states)) if not reference.is_absorbing(i)]
    differing = [int(np.sum(a.policy[decision_states] != reference.policy[decision_states])) for a in agents]
    same_values = all(np.array_equal(a.values, reference.values) for a in agents)
    if not args.no_plot:
        try:
            plot_convergence(results, args.out / "convergence.png")
            plot_value_function(reference, args.out / "value_function.png")
        except ImportError:
            print("Matplotlib is not installed, so the figures were skipped.", file=sys.stderr)

    print(f"Value Iteration on 'original' (gamma={args.gamma:g}, theta={args.theta:g}, "
          f"{len(reference.states)} states, {len(decision_states)} non-terminal)")
    print(f"{'seed':>4} {'iters':>5} {'conv':>5} {'residual':>9} {'time_ms':>8} {'E[return]':>9} "
          f"{'return':>7} {'success':>7} {'steps':>6} {'items':>5} {'differ_vs_first':>15}")
    for record, diff in zip(records, differing):
        q = record["sanity_check"]
        print(f"{record['seed']:>4} {record['iterations']:>5} {str(record['converged']):>5} "
              f"{record['final_residual']:>9.2g} {1000 * record['total_seconds']:>8.1f} "
              f"{record['expected_return_from_starts']:>9.2f} {q['mean_return']:>7.2f} "
              f"{q['success_rate']:>7.0%} {q['mean_steps']:>6.1f} {q.get('mean_items_collected', 0):>5.2f} "
              f"{diff:>15}")
    print("Values identical across seeds:", same_values)
    if sensitivity:
        print("\nGamma sensitivity (seed 0):")
        print(f"{'gamma':>6} {'iters':>5} {'return':>7} {'success':>7} {'steps':>6} {'items':>5}")
        for row in sensitivity:
            print(f"{row['gamma']:>6g} {row['iterations']:>5} {row['mean_return']:>7.2f} "
                  f"{row['success_rate']:>7.0%} {row['mean_steps']:>6.1f} {row.get('mean_items_collected', 0):>5.2f}")
    shown = args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out
    print(f"\nResults: {shown}")
    if not args.no_save:
        print(f"Policies: policies/{ALGORITHM}/seed_<n>.json   Logs: training_logs/{ALGORITHM}/seed_<n>.csv")
    return 0 if all(r.converged for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
