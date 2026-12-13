# Gridworld Reinforcement Learning

A Python tabular reinforcement-learning project comparing Value Iteration,
Q-Learning and REINFORCE in a shared 6×6 Treasure Hunt Gridworld.

## Environment

The environment is a 6×6 board with walls, three optional energy cores and
a goal. The agent chooses up, down, left or right. A state is represented as
`(row, column, remaining_collectibles_bitmask)`.

The original scenario uses deterministic movement and three predefined
starting cells. Each move costs `-1`; colliding with a wall or boundary adds
a `-5` penalty; collecting a previously uncollected core adds `+5`; reaching
the goal adds `+20`. Episodes end on goal or are truncated after 100 steps.
See [GRIDWORLD.md](GRIDWORLD.md) for the complete environment specification.

## Algorithms

| Algorithm | Method | Main output |
| --- | --- | --- |
| Value Iteration | Dynamic programming over `get_transitions()` | Greedy value-based policy |
| Q-Learning | Off-policy temporal-difference learning with an epsilon-greedy behavior policy | Q-table and frozen greedy policy |
| REINFORCE | Monte Carlo policy-gradient learning | Stochastic policy |

All algorithms train on the original environment. The frozen policies are
then evaluated on the original scenario and three held-out variants.

## Installation

Use Python 3.10 or later:

```bash
git clone https://github.com/fatemahfathy/Gridworld-Reinforcement-Learning.git
cd Gridworld-Reinforcement-Learning
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS/Linux:
# .venv/bin/python -m pip install -r requirements.txt
```

## Run the application and tests

```bash
python main.py
python -m unittest discover -s tests -v
python -m examples.check_integration
```

## Train Q-Learning

The Q-Learning implementation is in `agents/q_learning.py`. It trains five
independent runs by default, exports one deterministic policy per seed, and
writes training progress logs for the progress viewer.

```bash
python -m agents.q_learning
```

Customize the training budget or hyperparameters:

```bash
python -m agents.q_learning --episodes 10000 --seeds 0 1 2 3 4 \
  --alpha 0.1 --gamma 0.99 --epsilon-start 1.0 \
  --epsilon-min 0.05 --epsilon-decay 0.9993
```

Policies are saved under `policies/q_learning/`; progress logs are saved under
`training_logs/q_learning/`. Training uses the shared 224-state catalog and
four integer action IDs. True terminal states do not bootstrap; external
100-step truncations do bootstrap.

## REINFORCE training

Run the app from the repository root with `python main.py`. Train the
REINFORCE policies and write progress logs for seeds 0–4 with:

```bash
python -m agents.reinforce.train --seeds 0 1 2 3 4 --episodes 10000
```

The trainer uses discounted Monte Carlo returns (`gamma=0.99`) and a running
state-value baseline. It samples from all four actions and learns from the
environment's rewards without path-based restrictions or extra reward
bonuses. Returns stop at the 100-step cap, with no truncation bootstrap.
Policy tables and progress logs are saved under `policies/reinforce/` and
`training_logs/reinforce/`.

## Evaluation and results

After all three algorithms have exported policies for seeds 0–4, run:

```bash
python evaluate.py
```

The evaluator uses paired episode seeds across the four environment
conditions and writes summary CSV, episode-level CSV, failure trajectories,
protocol metadata and a comparison plot to `results/robustness/`.

A random-policy smoke test can verify the evaluation pipeline before trained
policies are available:

```bash
python evaluate.py --demo-random --seeds 0 1 --episodes 3
```

Do not interpret the random smoke test as an algorithm comparison. Final
performance numbers and plots belong in the report only after all trained
policies have been generated.

## Team responsibilities

| Team member | Responsibility |
| --- | --- |
| Mostafa Waleed | Environment, visualization, interface and robustness variants |
| Wessam Elhaddad | Value Iteration |
| Fatemah Fathy | Q-Learning, README and project report |
| Nourhan Mostafa | REINFORCE |

## Project structure

```text
Gridworld-Reinforcement-Learning/
gridworld/
agents/
experiments/
configs/
docs/
tests/
policies/          # generated frozen policy files
training_logs/    # generated training curves
results/           # generated evaluation outputs
requirements.txt
README.md
GRIDWORLD.md
```

## Workflow

1. Work on an issue-assigned feature branch.
2. Add or update tests with the implementation.
3. Open a pull request against `main` and reference the issue using
   `Closes #<issue-number>`.
4. Have a teammate review the pull request before merging.

## Report

The report outline and the sections requiring measured results are in
[docs/report.md](docs/report.md). Final numerical comparisons are intentionally
left pending until all team policies exist; no benchmark results are fabricated.
