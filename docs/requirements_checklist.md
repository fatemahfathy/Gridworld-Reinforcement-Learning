# Requirements checklist

Each item of the AIE322 project brief, with where the project meets it. "Report" means
[docs/report.md](report.md) (also printed as [docs/report.pdf](report.pdf)). Two items need the team, not code;
they are listed under **Open items** at the end.

## 1. Design the game environment (3 points)

| Brief item | Status | Evidence |
| --- | --- | --- |
| 1.1 A simple 2D game in Python (Pygame or custom) | Met | 6×6 Gridworld in `gridworld/environment.py`; Pygame app in `gridworld/renderer.py`, started with `python main.py` |
| 1.2 States, actions, transitions, rewards, termination and assumptions | Met | Report 2.2, including the **Assumptions** list; `docs/design.md` |
| 1.3a Obstacles | Met | 8 fixed walls plus the border (Report Table 1, `configs/original.json`) |
| 1.3b Collectibles with positive reward | Met | 3 energy cores, +5 each, collected once (Report 2.2) |
| 1.3c A goal with a high reward | Met | Exit at (5,5), +20, ends the episode |
| 1.4 Map or diagram, plus pseudocode or a flowchart | Met | Map: Report Table 1. Step-logic flowchart: Report Figure 1. Pseudocode: Report Figure 2 and `docs/design.md` |

## 2. Implement the environment and agents (3 points)

| Brief item | Status | Evidence |
| --- | --- | --- |
| 2.1 Interface to reset, act, return next state and reward, detect termination | Met | `Gridworld.reset()` and `Gridworld.step()` return `(next_state, reward, terminated, truncated, info)`; Report 4.1; `docs/integration.md` |
| 2.2a Dynamic Programming | Met | Value Iteration, `agents/value_iteration.py` |
| 2.2b Temporal-Difference | Met | Q-Learning, `agents/q_learning.py` |
| 2.2c Policy gradient | Met | REINFORCE with a baseline, `agents/reinforce/train.py` |
| 2.2 "From scratch" | Met | Only NumPy, Pygame, Matplotlib and the standard library are used; no RL library |
| 2.3 Same game, rewards and comparable conditions; differences stated | Met | All train on `original` with seeds 0–4 and γ = 0.99. Differences are in Report 3.4 (Table 4) |
| 2.4 Readable modules | Met | `gridworld/` (game), `agents/` (methods), `evaluate.py` and `experiments/` (evaluation), `tests/` |
| 2.4 Comments on the environment, algorithm updates and training/evaluation | Met | Comments and docstrings in `gridworld/environment.py`, `gridworld/configuration.py`, the update steps of all three agents, `evaluate.py` and `experiments/compare.py` |
| 2.5 Visualization of the game or learned behaviour | Met | `python main.py`: manual play, playback of any trained policy on any condition, all three policies side by side, and live training charts. Recording: `docs/demo.gif`. Plots: Report Figures 3 and 4 |

## 3. Evaluate the agents (2 points)

| Brief item | Status | Evidence |
| --- | --- | --- |
| 3.1 Evaluation episodes not used to select the result; same setup for all methods | Met | Report 5.1: evaluation seeds come from 123789 only, policies were frozen at the end of training, and all methods share paired episodes |
| 3.2 Average reward per episode | Met | Report Table 6 |
| 3.2 Success rate | Met | Report Table 7 |
| 3.2 Training convergence | Met | Report Figure 4 and 5.4 |
| 3.2 Training time or another efficiency measure | Met | Report Table 11 (all re-timed on one machine) |
| 3.3 Stated number of runs and episodes, with variability | Met | 5 training seeds × 100 episodes per condition; mean ± SD (Tables 6–8) and 95% intervals (Table 9) |
| 3.4 Tables and plots; which method is best, supported by results | Met | Tables 6–13, Figures 3–4; Report 6.1 and 6.5 |
| 3.5 Limitations and challenges | Met | Report 6.2 and 6.3 |
| 3.5 Effect of reward design, state representation and hyperparameters | Met | Report 5.7 (hyperparameters) and 5.8 (reward design and state representation, Table 14) |

## 4. Written report (2 points)

| Required section | Where |
| --- | --- |
| 1. Objective and game description | Report 1 and 2.1 |
| 2. State, action, transition, reward and termination design | Report 2.2 and 2.3 |
| 3. Algorithms and key update equations | Report 3.1–3.4 |
| 4. Implementation structure, training setup and hyperparameters | Report 4.1–4.3 |
| 5. Evaluation protocol, results and comparison | Report 5.1–5.8 |
| 6. Challenges, limitations, conclusion and references | Report 6.2, 6.3, 6.5 and 6.6 |
| 7. Team contribution table | Report 7 (Table 15) |
| Labelled figures and tables | Every table (1–15) and figure (1–4) is numbered and captioned |

## 5. Team contribution (2 points)

| Brief item | Status | Evidence |
| --- | --- | --- |
| 5.1 A team of five with agreed responsibilities | **Open** | The team has four members (see Open items). Responsibilities are in the README and GitHub issues #1–#11 |
| 5.2 Contribution log with each member's tasks and evidence | Met | [docs/contribution_log.md](contribution_log.md): issues, pull requests and commits per member |
| 5.3 Every member can explain the project and their own part | Prepared; **team action** | `docs/presentation.pptx` gives every member slides with speaker notes; `docs/discussion_guide.md` has each member's points and likely questions. Each member still has to rehearse |

## 6. Bonus: robustness under unseen changes (up to 5 points)

| Brief item | Status | Evidence |
| --- | --- | --- |
| a. Train on the original game, at least 5 seeds per method | Met | Seeds 0–4 for all three methods; `policies/<method>/seed_<n>.json` |
| b(i) Change the start distribution | Met | `configs/starting_states.json`: uniform over 24 free cells |
| b(ii) Change the transition dynamics | Met | `configs/transition_change.json`: intended move 75%, each other direction 1/12 |
| b(iii) Change the reward schedule | Met | `configs/reward_change.json`: core reward +5 → +2.5 |
| b. One factor at a time; compatible interfaces; not used for training or tuning | Met | Each variant file changes one setting of `original.json`; same 224 states and 4 actions; Report 5.1 |
| c. Frozen policies, no retraining, fine-tuning or re-planning | Met | `evaluate.py` only loads the saved policies; Value Iteration plans on `original` only |
| c. At least 100 episodes per seed per condition; same episode limit and success rule | Met | 100 episodes × 5 seeds × 4 conditions × 3 methods = 6,000 episodes; 100-step cap and "reach the exit" everywhere (`results/robustness/protocol.json`) |
| d. Mean return and success rate with SD or 95% CI, per method and condition | Met | Report Tables 6, 7 and 9; Figure 3 |
| d. Change from the original baseline | Met | Report Table 9 (paired change with 95% CI) |
| e. Most robust method; whether the ranking changes | Met | Report 5.3 (Table 10) and 6.1: Value Iteration is most robust; the ranking changes only with different starts |
| e. At least two concrete failure cases | Met | Report 5.6: four cases with their causes; all failures in `results/robustness/failures.jsonl` |
| e. Runnable code, configurations, seeds and data | Met | `evaluate.py`, `experiments/compare.py`, `configs/`, `results/robustness/protocol.json`, `results/robustness/episodes.csv` |

## Deliverables

| Deliverable | Where |
| --- | --- |
| 1. Source code and instructions to run it | This repository; README sections "Installation" to "Evaluation and results" |
| 2. Game visualization or demonstration | `python main.py`; recording in `docs/demo.gif` |
| 3. Final report with results | `docs/report.md` and `docs/report.pdf` |
| 4. Team contribution log | `docs/contribution_log.md` |
| Presentation (team composition: "final presentation") | `docs/presentation.pptx` |

## Open items

1. **Team size.** The brief asks for five members and the team has four. Ask the instructor whether four is
   accepted, and say so in the submission if it was agreed.
2. **Presentation.** Every member must be able to explain the whole project and their own part. Rehearse with
   `docs/presentation.pptx` and `docs/discussion_guide.md`. Each member should also add how they used AI tools,
   if at all, to the contribution log.

## How this was checked

- All 38 unit tests pass: `python -m unittest discover -s tests`.
- Retraining reproduces the committed Value Iteration and Q-Learning policies exactly
  (`python -m experiments.compare --time-training`).
- Every number in the report comes from the committed files in `results/`.
