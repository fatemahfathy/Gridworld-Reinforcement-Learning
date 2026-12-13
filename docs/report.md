# Gridworld Reinforcement Learning — Project Report

## 1. Introduction

This project studies three tabular reinforcement-learning approaches in a
shared Gridworld task: Value Iteration, Q-Learning and REINFORCE. The goal is
to compare how the methods learn a route to the exit while optionally
collecting energy cores, and how their frozen policies behave when the
environment changes.

## 2. Environment and problem formulation

The environment is a 6×6 grid. A state is `(row, column, remaining_mask)`,
where the bitmask records which of the three energy cores remain available.
The action set contains four directions. The original environment has
deterministic movement, three predefined starting positions, eight walls,
three collectibles and one goal.

The original reward schedule is:
- Step cost: -1
- Collision penalty: -5 in addition to the step cost
- Collectible reward: +5 in addition to the step cost
- Goal reward: +20 in addition to the step cost

Episodes terminate when the agent reaches the goal. They are externally
truncated after 100 steps. The environment API and map are documented in
`GRIDWORLD.md`.

## 3. Algorithms

### 3.1 Value Iteration

Value Iteration uses the model-based transition probabilities returned by
`get_transitions(state, action)`. It repeatedly applies the Bellman optimality
backup until the maximum value residual meets its stopping tolerance, then
extracts a greedy policy.

### 3.2 Q-Learning

Q-Learning maintains one value per state-action pair and updates the selected
entry using

`Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]`.

An epsilon-greedy behavior policy balances exploration and exploitation.
A true terminal transition uses a zero bootstrap value. The environment's
100-step truncation is an external limit rather than a terminal MDP state,
so the update bootstraps at truncation. Five independent training seeds are
used; each frozen greedy policy is exported for evaluation.

Default Q-Learning configuration:
- Learning rate α = 0.1
- Discount factor γ = 0.99
- Initial epsilon = 1.0
- Minimum epsilon = 0.05
- Epsilon decay per episode = 0.9993
- Training budget = 10,000 episodes per seed

### 3.3 REINFORCE

REINFORCE learns a stochastic policy from episode returns. Its implementation
and chosen return/baseline treatment should be documented by the algorithm
owner before the final comparison.

## 4. Experimental protocol

All algorithms train on the original environment only. Frozen policies are
evaluated without retraining on:
1. Original environment.
2. Different starting positions.
3. Modified movement dynamics.
4. Modified reward schedule.

The shared evaluator uses training seeds 0–4, 100 episodes per seed and
condition, and paired environment/action random seeds between methods.
It records mean return, success rate, average episode length, standard
deviation across training seeds, evaluation time and failed trajectories.

## 5. Results

**Pending execution of the complete trained-policy evaluation.**

The comparison cannot be reported honestly until Value Iteration, Q-Learning
and REINFORCE have each exported policies for all five training seeds.
After the policies exist, run `python evaluate.py` and insert the measured
values from `results/robustness/summary.csv`.

| Metric | Value Iteration | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| Original mean return | Pending | Pending | Pending |
| Original success rate | Pending | Pending | Pending |
| Starting-state variant success rate | Pending | Pending | Pending |
| Transition variant success rate | Pending | Pending | Pending |
| Reward variant mean return | Pending | Pending | Pending |
| Training time | Pending | Pending | Pending |

Insert `results/robustness/comparison.png` here after evaluation. Discuss
convergence using the algorithm-specific training logs; do not compare raw
iteration counts without explaining that Value Iteration sweeps and sampled
episodes have different meanings.

## 6. Discussion

Complete this section from the generated results. Explain which method
achieved the strongest original-environment performance, whether that
ranking changed under each held-out variant, and the trade-off between
training cost and policy quality. Discuss any failure trajectories and
whether the learned behavior relies on a particular starting position,
movement model or reward schedule.

## 7. Limitations

The state representation is tabular and assumes the supplied finite state
catalog. The 100-step episode cap is an external truncation. Results are
sensitive to training budgets and hyperparameters, which must be reported
alongside the final comparison. A random-agent smoke test checks the
evaluation pipeline but is not evidence of trained-agent performance.

## 8. Reproducibility and artifacts

Record the Python version, dependency versions, training seeds, hyperparameters
and evaluation seed. Keep the generated policy JSON files, training CSV logs,
evaluation CSV files, protocol JSON and comparison plot with the submitted
project.
