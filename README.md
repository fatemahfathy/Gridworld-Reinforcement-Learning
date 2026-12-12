# Gridworld Reinforcement Learning

A 2D Gridworld game in Python where an agent learns to avoid obstacles, collect rewards and reach a goal. We implement three Reinforcement Learning algorithms from scratch and compare them in the same environment.

> **Status:** In progress. Settings marked "proposed" may change.

## Algorithms (proposed)

| Algorithm | Type |
|---|---|
| Value Iteration | Dynamic Programming |
| Q-Learning | Temporal Difference Learning |
| REINFORCE | Policy Gradient |

## Environment (proposed)

- **Theme:** Treasure hunt
- **Grid:** 8×8 with fixed walls and a few traps
- **Actions:** up, down, left, right
- **Episode ends:** at the goal, at a trap or after 100 steps

| Event | Reward |
|---|---|
| Reach the goal | +10 |
| Collect an item | +1 |
| Fall into a trap | -10 |
| Each step | -0.1 |

## Environment interface

| Method | Purpose |
|---|---|
| `reset()` | Start a new episode |
| `step(action)` | Return the next state, reward and done |
| `get_transitions(state, action)` | Return probabilities, next states, rewards and done |
| `render()` | Draw the grid |

## Evaluation

The agents are compared on average reward, success rate, convergence and computational efficiency.

## Bonus: unseen variants

The trained agents are tested without retraining on:

1. Different starting positions
2. Modified movement dynamics
3. Modified reward schedules

## Project structure

```
Gridworld-Reinforcement-Learning/
├── gridworld/     # environment and visualization
├── agents/        # one file per algorithm
├── experiments/   # comparison and plots
├── tests/
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/fatemahfathy/Gridworld-Reinforcement-Learning.git
cd Gridworld-Reinforcement-Learning
pip install -r requirements.txt
```

Run instructions will be added once the code is ready.

## Team

| Member | Responsibility |
|---|---|
| Mostafa Waleed | Environment, visualization, interface, bonus variants |
| Wessam Elhaddad | Value Iteration |
| Fatemah Fathy | Q-Learning |
| Nourhan Mostafa | REINFORCE |

## Workflow

1. Pick an issue assigned to you.
2. Create a branch for it.
3. Open a pull request with `Closes #<issue number>` in the description.
4. A teammate reviews it before merging.

## Results

To be added after training.
