"""Tabular Q-Learning trainer for the shared Gridworld environment.

Training uses the original environment only. A true terminal state has no
bootstrap value; an external time-limit truncation still bootstraps because
the 100-step cap is not part of the underlying MDP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from gridworld import Gridworld
from gridworld.policies import ROOT, Policy, policy_path, record_progress


def _epsilon_greedy(q_table: np.ndarray, state_id: int, epsilon: float,
                    rng: Random) -> int:
    """Choose an exploratory action or a random greedy tie-break."""
    if rng.random() < epsilon:
        return rng.randrange(q_table.shape[1])

    row = q_table[state_id]
    best = np.flatnonzero(np.isclose(row, row.max()))
    return int(rng.choice(best.tolist()))


def train(
    env: Gridworld,
    episodes: int = 10_000,
    seed: int = 0,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.9993,
    log_every: int = 50,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Train a Q-table and return it with episode-level training metrics."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if not 0 <= epsilon_min <= epsilon_start <= 1:
        raise ValueError("epsilon values must satisfy 0 <= min <= start <= 1")
    if not 0 < epsilon_decay <= 1:
        raise ValueError("epsilon_decay must be in (0, 1]")

    rng = Random(seed)
    q_table = np.zeros((len(env.get_states()), len(env.get_actions())), dtype=np.float64)
    history: list[dict[str, float]] = []
    started = perf_counter()
    recent_returns: list[float] = []
    recent_successes: list[float] = []
    epsilon = epsilon_start

    for episode in range(1, episodes + 1):
        # Each training episode gets its own start from the training RNG (never the evaluation seed).
        state = env.reset(seed=rng.getrandbits(32))
        episode_return = 0.0

        while True:
            state_id = env.get_state_id(state)
            action = _epsilon_greedy(q_table, state_id, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_id = env.get_state_id(next_state)

            # Termination is part of the MDP; truncation is only an external
            # time limit, so bootstrap through truncation.
            bootstrap = 0.0 if terminated else gamma * float(q_table[next_id].max())
            # Q-Learning update: Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)).
            target = reward + bootstrap
            q_table[state_id, action] += alpha * (target - q_table[state_id, action])

            episode_return += reward
            state = next_state
            if terminated or truncated:
                break

        stats = env.get_episode_statistics()
        recent_returns.append(episode_return)
        recent_successes.append(float(stats["success"]))
        # Explore less after every episode, but never below epsilon_min.
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if episode % log_every == 0 or episode == episodes:
            elapsed = perf_counter() - started
            window_returns = recent_returns[-log_every:]
            window_successes = recent_successes[-log_every:]
            metric = float(np.mean(window_returns))
            success_rate = float(np.mean(window_successes))
            point = {
                "episode": float(episode),
                "mean_return": metric,
                "success_rate": success_rate,
                "epsilon": float(epsilon),
                "elapsed_seconds": float(elapsed),
            }
            history.append(point)
            record_progress(
                "q_learning", seed, episode, metric, elapsed,
                metric_name="episode_return",
            )

    return q_table, history


def train_and_save(
    seed: int,
    episodes: int = 10_000,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.9993,
) -> dict:
    """Train one seed and export its frozen greedy policy."""
    # record_progress appends, so start each run with a fresh log; otherwise a re-run doubles the file.
    (ROOT / "training_logs" / "q_learning" / f"seed_{seed}.csv").unlink(missing_ok=True)
    env = Gridworld("original")
    q_table, history = train(
        env, episodes=episodes, seed=seed, alpha=alpha, gamma=gamma,
        epsilon_start=epsilon_start, epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
    )
    # The evaluator consumes one deterministic action per catalog state.
    greedy_actions = np.argmax(q_table, axis=1).astype(np.int64)
    policy = Policy(env, greedy_actions)
    destination = policy_path("q_learning", seed)
    policy.save(destination)

    summary = {
        "algorithm": "q_learning",
        "seed": seed,
        "episodes": episodes,
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_start": epsilon_start,
        "epsilon_min": epsilon_min,
        "epsilon_decay": epsilon_decay,
        "policy_path": destination.relative_to(ROOT).as_posix(),
        "last_training_window": history[-1] if history else None,
    }
    summary_path = destination.with_name(f"seed_{seed}_training.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    env.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.9993)
    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")
    for seed in args.seeds:
        result = train_and_save(
            seed=seed, episodes=args.episodes, alpha=args.alpha,
            gamma=args.gamma, epsilon_start=args.epsilon_start,
            epsilon_min=args.epsilon_min, epsilon_decay=args.epsilon_decay,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
