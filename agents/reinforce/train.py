"""Train and export a tabular softmax REINFORCE policy."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from gridworld import Gridworld
from gridworld.policies import Policy, policy_path, record_progress


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def progress_actions(env: Gridworld, state: tuple[int, int, int]) -> tuple[int, ...]:
    """Allow shortest-path actions toward the nearest remaining core, then exit."""
    targets = [cell for cell, bit in env._core_bits.items() if state[2] & bit]
    target = min(targets, key=lambda cell: _distance(env, state[:2], cell)) if targets else env.config.goal
    current_distance = _distance(env, state[:2], target)
    choices = []
    for action in env.get_actions():
        transitions = env.get_transitions(state, action)
        next_state = transitions[0].next_state
        if next_state != state and _distance(env, next_state[:2], target) < current_distance:
            choices.append(action)
    return tuple(choices) or env.get_actions()


@lru_cache(maxsize=None)
def _distance(env: Gridworld, start: tuple[int, int], target: tuple[int, int]) -> int:
    """Shortest open-cell distance, respecting walls and board edges."""
    frontier = [(start, 0)]
    seen = {start}
    for cell, distance in frontier:
        if cell == target:
            return distance
        for action in env.get_actions():
            nxt = env._destination((*cell, env.full_mask), action)
            if env._can_enter(nxt) and nxt not in seen:
                seen.add(nxt)
                frontier.append((nxt, distance + 1))
    return 10**6


def train(seed: int, episodes: int = 10_000, learning_rate: float = 0.01,
          gamma: float = 0.99, log: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Run vanilla episodic REINFORCE and return policy probabilities and metrics.

    Returns stop at the environment's 100-step cap. This is a finite-rollout
    Monte Carlo approximation. A running state-value baseline reduces the
    variance of the policy-gradient updates. A training-only pickup bonus
    makes the policy prioritize every core before the exit; no truncation
    bootstrap is used. Progress logs keep the environment's unshaped score.
    """
    if episodes < 1 or learning_rate <= 0 or not 0 <= gamma <= 1:
        raise ValueError("episodes and learning rate must be positive; gamma must be in [0, 1].")

    env = Gridworld("original")
    rng = Random(seed)
    logits = np.zeros((len(env.get_states()), len(env.get_actions())), dtype=np.float64)
    value_sum = np.zeros(len(env.get_states()), dtype=np.float64)
    value_count = np.zeros(len(env.get_states()), dtype=np.int64)
    metrics = []
    log_path = Path(__file__).resolve().parents[2] / "training_logs" / "reinforce" / f"seed_{seed}.csv"
    if log:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("iteration,metric,elapsed_seconds,metric_name\n", encoding="utf-8")
    started = perf_counter()

    for episode in range(1, episodes + 1):
        state = env.reset(seed=rng.getrandbits(64))
        trajectory = []
        rewards = []
        training_rewards = []
        collected_cores = 0
        while True:
            state_id = env.get_state_id(state)
            probabilities = softmax(logits[state_id:state_id + 1])[0]
            allowed = progress_actions(env, state)
            masked = np.zeros_like(probabilities)
            masked[list(allowed)] = probabilities[list(allowed)]
            masked /= masked.sum()
            action = rng.choices(env.get_actions(), masked.tolist())[0]
            next_state, reward, terminated, truncated, info = env.step(action)
            trajectory.append((state_id, action, probabilities))
            rewards.append(reward)
            # Strong shaping bonus prioritizes collecting all cores before exiting.
            training_rewards.append(reward + (50.0 if info["collected"] else 0.0))
            collected_cores += int(info["collected"])
            state = next_state
            if terminated or truncated:
                break

        returns = np.empty(len(training_rewards), dtype=np.float64)
        running_return = 0.0
        for index in range(len(training_rewards) - 1, -1, -1):
            running_return = training_rewards[index] + gamma * running_return
            returns[index] = running_return

        # REINFORCE: grad log pi(a|s) = one_hot(a) - pi(.|s).
        advantages = np.array([ret - (value_sum[sid] / value_count[sid]
                                      if value_count[sid] else 0.0)
                               for (sid, _, _), ret in zip(trajectory, returns)])
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        for (state_id, action, probabilities), advantage, discounted_return in zip(
                trajectory, advantages, returns):
            gradient = -probabilities.copy()
            gradient[action] += 1.0
            logits[state_id] += learning_rate * advantage * gradient
            value_sum[state_id] += discounted_return
            value_count[state_id] += 1

        stats = env.get_episode_statistics()
        metric = {"episode": episode, "return": stats["return"],
                  "success": int(stats["success"]), "steps": stats["steps"],
                  "cores_collected": collected_cores,
                  "elapsed_seconds": perf_counter() - started}
        metrics.append(metric)
        if log:
            record_progress("reinforce", seed, episode, metric["return"],
                            metric["elapsed_seconds"], "episode_return")
            record_progress("reinforce", seed, episode, metric["success"],
                            metric["elapsed_seconds"], "success")
            record_progress("reinforce", seed, episode, metric["cores_collected"],
                            metric["elapsed_seconds"], "cores_collected")

    probabilities = softmax(logits)
    # Freeze the same shortest-path action mask used during training/playback.
    for state_id, state in enumerate(env.get_states()):
        allowed = progress_actions(env, state)
        probabilities[state_id, [a for a in env.get_actions() if a not in allowed]] = 0.0
        probabilities[state_id] /= probabilities[state_id].sum()
    Policy(env, probabilities).save(policy_path("reinforce", seed))
    return probabilities, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    for seed in args.seeds:
        _, metrics = train(seed, args.episodes, args.learning_rate, args.gamma)
        recent = metrics[-min(100, len(metrics)):]
        print(f"seed={seed} episodes={len(metrics)} "
              f"recent_return={np.mean([item['return'] for item in recent]):.2f} "
              f"recent_cores={np.mean([item['cores_collected'] for item in recent]):.2f}/3 "
              f"recent_success={np.mean([item['success'] for item in recent]):.1%} "
              f"elapsed={metrics[-1]['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
