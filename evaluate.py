"""Evaluate frozen policies using paired episode seeds on four conditions."""
import argparse
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from gridworld import Gridworld
from gridworld.configuration import VARIANTS
from gridworld.policies import ALGORITHMS, Policy, policy_path


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(seeds, episodes, evaluation_seed, destination, demo_random=False, make_plot=True):
    """Play every frozen policy on every condition and write the results to destination."""
    # Load the 15 frozen policies (3 methods x 5 training seeds). Nothing is retrained here.
    validation = Gridworld()
    policies = {}
    for algorithm in ALGORITHMS:
        for seed in seeds:
            if not demo_random:
                path = policy_path(algorithm, seed)
                if not path.is_file():
                    raise FileNotFoundError(f"Missing trained policy: {path}")
                policies[algorithm, seed] = Policy.load(validation, path)
    # Paired episodes: for each training seed, draw one list of (environment seed, action seed) pairs.
    # Every method and every condition replays the same list, so they face the same start cells and
    # the same random numbers. These seeds come from evaluation_seed, never from training.
    rng = Random(evaluation_seed)
    paired_seeds = {seed: [(rng.getrandbits(64), rng.getrandbits(64))
                           for _ in range(episodes)] for seed in seeds}
    methods = ("random_test_baseline",) if demo_random else ALGORITHMS
    summary, raw, failures = [], [], []
    for method in methods:
        baseline = None
        for variant in VARIANTS:
            clock = perf_counter()
            env = Gridworld(variant)
            seed_results = []
            for seed in seeds:
                rows = []
                for episode, (env_seed, action_seed) in enumerate(paired_seeds[seed], 1):
                    state = env.reset(env_seed)
                    action_rng = Random(action_seed)
                    policy = policies.get((method, seed))
                    trajectory = []
                    # Run one episode until the exit or the 100-step limit, recording each transition.
                    while not (env.terminated or env.truncated):
                        action = policy.action(state, action_rng) if policy else action_rng.randrange(4)
                        next_state, reward, _, _, info = env.step(action)
                        trajectory.append([state, action, info["executed_action"], reward, next_state])
                        state = next_state
                    row = {"algorithm": method, "variant": variant, "training_seed": seed,
                           "episode": episode, "env_seed": env_seed, "action_seed": action_seed,
                           **env.get_episode_statistics()}
                    rows.append(row)
                    if not row["success"]:  # keep the full trajectory of every failed episode
                        failures.append({**row, "trajectory": trajectory})
                raw.extend(rows)
                # Each training seed's 100 episodes are averaged first: the seed is the unit of variability.
                seed_results.append((mean(r["return"] for r in rows), mean(r["success"] for r in rows),
                                     mean(r["steps"] for r in rows)))
            returns, successes, lengths = zip(*seed_results)
            result = {"algorithm": method, "variant": variant,
                      "mean_return": mean(returns), "return_sd_across_seeds": stdev(returns) if len(seeds) > 1 else None,
                      "success_rate": mean(successes),
                      "success_sd_across_seeds": stdev(successes) if len(seeds) > 1 else None,
                      "mean_steps": mean(lengths), "evaluation_seconds": perf_counter() - clock}
            # The original condition comes first and is the baseline for the change columns.
            if baseline is None:
                baseline = result
            result.update(return_change=result["mean_return"] - baseline["mean_return"],
                          success_change=result["success_rate"] - baseline["success_rate"])
            summary.append(result)
    # Rank the methods within each condition (1 = best).
    for variant in VARIANTS:
        rows = [row for row in summary if row["variant"] == variant]
        for row in rows:
            row["return_rank"] = 1 + sum(other["mean_return"] > row["mean_return"] for other in rows)
            row["success_rank"] = 1 + sum(other["success_rate"] > row["success_rate"] for other in rows)

    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "summary.csv", summary)
    write_csv(destination / "episodes.csv", raw)
    with (destination / "failures.jsonl").open("w", encoding="utf-8") as stream:
        for failure in failures:
            stream.write(json.dumps(failure) + "\n")
    (destination / "protocol.json").write_text(json.dumps(
        {"random_demo": demo_random, "training_seeds": seeds, "evaluation_seed": evaluation_seed,
         "episodes_per_seed_per_condition": episodes, "conditions": VARIANTS,
         "episode_count": len(raw)}, indent=2), encoding="utf-8")

    if make_plot:
        write_plot(destination, summary, methods)
    return len(raw)


def write_plot(destination, summary, methods):
    from matplotlib import use
    use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for method in methods:
        rows = [row for row in summary if row["algorithm"] == method]
        for axis, metric, label in zip(axes, ("mean_return", "success_rate"), ("Mean episode return", "Success rate")):
            axis.plot(["Original", "Starts", "Dynamics", "Reward"],
                      [row[metric] for row in rows], marker="o", label=method.replace("_", " "))
            axis.set_ylabel(label)
            axis.grid(alpha=.25)
            axis.legend()
    axes[1].set_ylim(-.03, 1.03)
    figure.savefig(destination / "comparison.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--evaluation-seed", type=int, default=123789)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--demo-random", action="store_true", help="Run a labeled random integration test.")
    parser.add_argument("--no-plot", action="store_true", help="Export evaluation data without rendering the PNG.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.episodes < 1:
        parser.error("Seeds must be unique and episode count must be positive.")
    if not args.demo_random and (len(args.seeds) < 5 or args.episodes < 100):
        parser.error("The bonus protocol requires at least 5 seeds and 100 episodes.")
    try:
        # Default output sits next to this script, so compare.py finds it from any working directory.
        output = args.out or (Path(__file__).resolve().parent / "results"
                              / ("random_demo" if args.demo_random else "robustness"))
        count = run(args.seeds, args.episodes, args.evaluation_seed, output,
                    args.demo_random, make_plot=not args.no_plot)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Saved {count} evaluation episodes to {output}")


if __name__ == "__main__":
    main()
