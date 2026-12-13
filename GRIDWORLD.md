# Gridworld Lab

AIE322 Advanced Machine Learning environment for comparing Value Iteration,
Q-Learning and REINFORCE. A robot searches a laboratory for optional energy
cores and exits through a portal. The Pygame demo and headless experiments use
the same environment. The three learning algorithms and the trained policies
are supplied by the respective teammates.

## Run on Windows

From the extracted project folder in PowerShell, use Python 3.10 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m examples.check_integration
```

Use the main menu to open Manual Play, Agent Playback, Agent Comparison or
Training Progress. The arrow keys and WASD move the robot. Space toggles
pause, R restarts, and Esc returns to the menu. The toolbar selects a variant,
seed and playback speed. Manual restart samples a new episode from the chosen
starting distribution. Agent restart replays the same seed for comparison.

## Game and MDP

The board is a 6 by 6 NumPy array with 8 walls, 3 cores, and 1 goal.
Coordinates are zero-based. Original episodes sample uniformly from the three
predefined starts. Each step starts at -1. A collision adds -5 and keeps the
same state. Entering an uncollected core adds +5 and clears its bit. Entering
the goal adds +20 and ends the episode. Therefore typical move, collision,
core and goal rewards are -1, -6, +4 and +19. Collecting all cores is optional.
Reaching the portal on step 100 counts as success. Other episodes stop after
100 steps with external truncation.

States are `(row, column, remaining_collectibles_bitmask)`. Bits 0, 1 and 2
belong to the cores at (0,4), (1,2), and (5,0). A mask of 7 means all cores
remain. The catalog has 224 entries ordered by row, column, then mask. Wall
positions are excluded. The catalog includes unreachable combinations for a
stable rectangular lookup. Actions 0, 1, 2, 3 correspond to up, down, left,
right. Collision actions remain part of the MDP.

| Config | Difference from original |
| --- | --- |
| `original` | Three starts, deterministic movement, +5 per core |
| `starting_states` | Uniform among 24 cells excluding walls, cores and goal |
| `transition_change` | Intended action has probability 0.75. Each other direction has probability 1/12. |
| `reward_change` | Each core adds +2.5, giving a net +1.5 on pickup |

## Environment API

| Method | Interface |
| --- | --- |
| `reset(seed=None)` | Starts an episode and returns the state tuple |
| `step(action)` | Returns state, reward, terminated, truncated and info |
| `get_states()` | Returns the ordered catalog |
| `get_actions()` | Returns all four action IDs |
| `get_state_id(state)` | Returns the stable policy/table row |
| `get_valid_actions(state)` | Directions that would move if executed. A slipped intended direction can still hit a wall. |
| `get_transitions(state, action)` | Returns tuples of probability, next state, reward and termination |
| `load_config(config)` | Accepts a variant name, JSON path or Config object and resets |
| `get_episode_statistics()` | Returns the score, steps, remaining cores and outcome |
| `render()` / `close()` | Opens or closes an optional Pygame window |

The `gridworld` package holds the environment, policy IO, and rendering.
`configs` contains the four scenarios. Teammates implement algorithms under
`agents` and export reusable tables to `policies`. Training logs feed the menu
from `training_logs`. `evaluate.py` writes plots, CSV data, reproducibility
metadata and failure trajectories to `results`.

## Evaluation

Run a labeled random-agent smoke test before any trained policies arrive.

```powershell
.\.venv\Scripts\python.exe evaluate.py --demo-random --seeds 0 1 --episodes 3
```

Pass `--no-plot` for data-only evaluation where Matplotlib is unavailable.

After all 15 trained policies are exported from original-environment training,
run the full frozen-policy protocol.

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

The default runs 6,000 episodes using seeds 0–4, 100 episodes per seed per
condition, and matched environment and action RNG seeds for each condition.
Each algorithm is ranked by mean return and success rate separately. Standard
deviations are computed across per-training-seed means. Comparison plots,
baseline deltas, evaluation runtime and individual trajectories for failures
support analysis. Use the training logs for convergence, training time and
the method-specific reporting discussion.

See [Design](docs/design.md), [Teammate integration](docs/integration.md)
and the [test report](docs/test-report.md).

If imports fail, install requirements with the same Python executable used to
start the project. If a policy panel waits for a file, verify the algorithm
folder and seed, then click Restart to reload. Sound is optional when the
audio device is unavailable.
