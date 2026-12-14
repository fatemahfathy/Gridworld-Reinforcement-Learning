"""Train and export a tabular softmax REINFORCE policy."""
import argparse
import csv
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


def train(seed: int, episodes: int = 10_000, learning_rate: float = 0.01,
          gamma: float = 0.99, log: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Run vanilla episodic REINFORCE and return policy probabilities and metrics.

    Returns stop at the environment's 100-step cap. This is a finite-rollout
    Monte Carlo approximation. A running state-value baseline reduces the
    variance of the policy-gradient updates. Updates use only environment
    rewards, with no path restriction or added pickup bonus. No truncation
    bootstrap is used. Progress logs record the environment's actual score.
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
        collected_cores = 0
        # Play one full episode with the current softmax policy before any update (Monte Carlo).
        while True:
            state_id = env.get_state_id(state)
            probabilities = softmax(logits[state_id:state_id + 1])[0]
            action = rng.choices(env.get_actions(), probabilities.tolist())[0]
            next_state, reward, terminated, truncated, info = env.step(action)
            trajectory.append((state_id, action, probabilities))
            rewards.append(reward)
            collected_cores += int(info["collected"])
            state = next_state
            if terminated or truncated:
                break

        # Discounted return G_t of every step, computed backwards from the end of the episode.
        returns = np.empty(len(rewards), dtype=np.float64)
        running_return = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running_return = rewards[index] + gamma * running_return
            returns[index] = running_return

        # REINFORCE: grad log pi(a|s) = one_hot(a) - pi(.|s).
        # Advantage = G_t minus the running average return seen in that state (the baseline),
        # then normalised within the episode to keep the step size stable.
        advantages = np.array([ret - (value_sum[sid] / value_count[sid]
                                      if value_count[sid] else 0.0)
                               for (sid, _, _), ret in zip(trajectory, returns)])
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        for (state_id, action, probabilities), advantage, discounted_return in zip(
                trajectory, advantages, returns):
            gradient = -probabilities.copy()
            gradient[action] += 1.0
            # Gradient ascent on the logits of the visited state, then update its baseline.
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

    # train() never writes the policy file: main() saves it, so a call from code cannot
    # overwrite a committed policy by accident.
    return softmax(logits), metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    for seed in args.seeds:
        probabilities, metrics = train(seed, args.episodes, args.learning_rate, args.gamma)
        Policy(Gridworld("original"), probabilities).save(policy_path("reinforce", seed))
        recent = metrics[-min(100, len(metrics)):]
        print(f"seed={seed} episodes={len(metrics)} "
              f"recent_return={np.mean([item['return'] for item in recent]):.2f} "
              f"recent_cores={np.mean([item['cores_collected'] for item in recent]):.2f}/3 "
              f"recent_success={np.mean([item['success'] for item in recent]):.1%} "
              f"elapsed={metrics[-1]['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
