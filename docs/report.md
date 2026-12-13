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

REINFORCE is a Monte Carlo policy-gradient method. It learns one set of four
action preferences (logits) per state and turns them into probabilities with a
softmax. After each episode it computes the discounted return from every step
and updates the preferences towards actions that did better than expected:

`θ(s,·) ← θ(s,·) + α δ [onehot(a) − π(·|s)]`

Here `δ` is the advantage: the return minus a running average return for that
state (the baseline). The advantages are also normalized (zero mean, unit
variance) within each episode. Both steps reduce the variance of the updates.
Normalization goes beyond the plain textbook algorithm.

Configuration:
- Learning rate α = 0.01
- Discount factor γ = 0.99
- Training budget = 10,000 episodes per seed

The agent samples from all four actions and learns only from the environment's
rewards. Returns stop at the 100-step cap without bootstrapping. The exported
policy is stochastic: it keeps sampling from its probabilities during evaluation.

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

Each value is the mean over 5 training seeds with 100 evaluation episodes each.
± is the standard deviation of the per-seed means.

### 5.1 Mean episode return

| Condition | Value Iteration | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| Original | 13.99 ± 0.07 | 13.99 ± 0.07 | 10.73 ± 1.38 |
| Different starting positions | 17.01 ± 0.18 | −103.98 ± 38.23 | −56.86 ± 5.53 |
| Modified movement dynamics | −1.44 ± 0.86 | −1.77 ± 0.90 | −13.05 ± 3.00 |
| Modified reward schedule | 11.49 ± 0.07 | 11.49 ± 0.07 | 8.23 ± 1.38 |

### 5.2 Success rate

| Condition | Value Iteration | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| Original | 100% | 100% | 100% |
| Different starting positions | 100% | 74.8% | 84.2% |
| Modified movement dynamics | 100% | 100% | 99.0% |
| Modified reward schedule | 100% | 100% | 100% |

### 5.3 Average episode length (steps)

| Condition | Value Iteration | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| Original | 11.0 | 11.0 | 13.0 |
| Different starting positions | 7.6 | 30.7 | 31.0 |
| Modified movement dynamics | 17.2 | 17.5 | 21.7 |
| Modified reward schedule | 11.0 | 11.0 | 13.0 |

![Return and success rate across conditions](../results/robustness/comparison.png)

### 5.4 Training cost and convergence

| | Value Iteration | Q-Learning | REINFORCE |
| --- | --- | --- | --- |
| Training budget | 13 sweeps | 10,000 episodes | 10,000 episodes |
| Training time per seed | about 0.01 s | about 2 s | about 3.5 s |
| Converged by | sweep 13 (residual 0) | episodes 2,700–3,000 | episodes 4,900–7,600 |

All times were measured on the same Linux machine with Python 3.13. They
include progress logging and will differ on other computers. "Converged by" for
the two learners is the first point where the average training return reaches
10 (over 50 episodes). One Value Iteration sweep covers every state, so sweeps
and sampled episodes are not comparable units.

## 6. Discussion

**Original environment.** Value Iteration and Q-Learning tie for best, with a
mean return of 13.99 and 100% success. REINFORCE also always reaches the exit
but scores about 3 points lower. Its policy stays stochastic, so it sometimes
takes extra steps, and it varies more between seeds.

**Energy cores.** On the original map the best policies collect one core, not
all three. Cores are optional, and the detour for all of them costs more steps
than it earns (see `design.md`).

**Different starting positions.** This is the hardest change for the learning
methods. Value Iteration plans over every state from the model, so it still
succeeds every time. Q-Learning learns only from states it visits. In a check
over all 24 start cells it failed from 5 or 6 of them per seed, and the typical
failing start state had been visited only 0–4 times in training, compared with
about 290–450 for successful ones. REINFORCE also learns from experience from
only three starts, which likely explains its drop. Its sampling can escape some
loops, which may be why it succeeds more often than the deterministic
Q-Learning policy. Value Iteration's return rises here because some new starts
are closer to the exit.

**Modified movement dynamics.** All methods lose return because slips cause
extra steps and collisions. Value Iteration and Q-Learning stay close
(−1.44 and −1.77). REINFORCE drops further (−13.05).

**Modified reward schedule.** Success rates and path lengths do not change,
because the policies are frozen. Each return falls by exactly 2.5, the
reduction in the reward for the one core collected.

**Ranking.** Value Iteration ranks first or tied first in every condition.
Q-Learning matches it on the original and reward conditions and is close under
slippery movement, but ranks last with different starts.

**Trade-off.** Value Iteration is the cheapest and strongest here, but it needs
the full transition model. Q-Learning and REINFORCE need only sampled
experience, at the cost of more training and weaker behaviour in states they
rarely saw.

**Failure trajectories.** Of 500 episodes per method and condition, Q-Learning
failed 126 with different starts. REINFORCE failed 79 with different starts and
5 under slippery movement. Value Iteration had no failures. Full trajectories
are in `results/robustness/failures.jsonl`.

## 7. Limitations

The state representation is tabular and assumes the supplied finite state
catalog. The 100-step episode cap is an external truncation. The learners train
from only three start cells. Results depend on training budgets and
hyperparameters, which were not tuned exhaustively. REINFORCE ignores what would
happen after the step cap.

## 8. Reproducibility and artifacts

- Python 3.13; NumPy 2.5.3, pygame-ce 2.5.8, Matplotlib 3.11.2
- Training seeds 0–4; evaluation seed 123789; 100 episodes per seed and condition
- Hyperparameters: section 3 and `value_iteration.md`

```bash
python -m agents.value_iteration
python -m agents.q_learning
python -m agents.reinforce.train --seeds 0 1 2 3 4 --episodes 10000
python evaluate.py
```

Run these on a clean copy of the logs, because Q-Learning appends to existing
log files. Retraining REINFORCE on another machine can give slightly different
policies than the committed ones.

Policies are in `policies/`, training logs in `training_logs/`, and evaluation
outputs in `results/robustness/`.
