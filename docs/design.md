# Environment design

## Map

| Row / Column | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Start | Wall | Open | Open | Core 0 | Open |
| 1 | Start | Wall | Core 1 | Open | Open | Open |
| 2 | Start | Open | Wall | Wall | Wall | Open |
| 3 | Open | Open | Wall | Open | Wall | Open |
| 4 | Open | Open | Open | Open | Open | Open |
| 5 | Core 2 | Open | Open | Wall | Open | Exit |

| Start | Direct with no cores | Full collection | Quickest route with one core |
| --- | --- | --- | --- |
| (0,0) | 10 moves, score 10 | 26 moves, score 9 | 12 moves, score 13 |
| (1,0) | 9 moves, score 11 | 25 moves, score 10 | 11 moves, score 14 |
| (2,0) | 8 moves, score 12 | 24 moves, score 11 | 10 moves, score 15 |

These scores assume deterministic moves, no collisions and undiscounted
episode return. A discounted policy may favor the quicker exit more strongly.

## Architecture

```mermaid
flowchart TD
    Config["JSON scenario"] --> Env["Headless Gridworld"]
    Env --> Planner["Transition model"]
    Env --> Play["Pygame play and playback"]
    Env --> Eval["Frozen-policy evaluation"]
    Policy["Exported policy tables"] --> Play
    Policy --> Eval
    Logs["Training CSV logs"] --> Play
```

## Transition flow

```mermaid
flowchart TD
    Move["Intended direction"] --> Sample["Sample executed direction"]
    Sample --> Block{"Destination blocked?"}
    Block -->|Yes| Collision["Stay in place and add collision penalty"]
    Block -->|No| Enter["Move and clear any collected core bit"]
    Enter --> Goal{"At exit?"}
    Goal -->|Yes| Win["Add goal reward and terminate"]
    Goal -->|No| Limit{"At step limit?"}
    Collision --> Limit
    Limit -->|Yes| Truncate["Truncate"]
    Limit -->|No| Continue["Continue episode"]
```

The step cost applies in every branch and the core reward applies when its bit
is cleared. The planning model enumerates each executed direction and merges
identical outcomes. Goal-state model queries are absorbing with zero reward.
The step counter is excluded from the observation because the API treats the
time limit as external. See the integration guide for target computation.
