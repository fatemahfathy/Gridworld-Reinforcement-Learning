# Value Iteration (Dynamic Programming)

Issue #6. Owner: Wessam Elhaddad.

| File | Contents |
| --- | --- |
| `agents/value_iteration.py` | Planner, policy export, plots and the command-line runner |
| `tests/test_value_iteration.py` | 12 tests (convergence, hand-computed values, ties, model-only planning, export) |
| `policies/value_iteration/seed_0.json` … `seed_4.json` | The five frozen policies, in the team format |
| `training_logs/value_iteration/seed_<n>.csv` | Bellman residual per sweep, read by the Training Progress screen |
| `results/value_iteration/` | `summary.csv`, `gamma_sensitivity.csv`, `seed_<n>.json`, `convergence.png`, `value_function.png` |

## How to run

From the project root:

```powershell
python -m agents.value_iteration
python -m unittest tests.test_value_iteration -v
```

The first command plans on the original environment with seeds 0–4. It exports the five policies,
writes the training logs, and saves the tables and figures in `results/value_iteration/`. Use `--help` for options
(`--gamma`, `--theta`, `--seeds`, `--no-save`, `--no-plot`, …).

## Algorithm

Value Iteration computes the optimal state values directly from the environment's transition model.
It applies the Bellman optimality update to every state in each sweep:

$$V_{k+1}(s) = \max_a \sum_{s'} p(s' \mid s, a)\,\big[r(s,a,s') + \gamma\,V_k(s')\,(1 - d)\big]$$

Here $d$ is the transition's `terminated` flag, so the goal contributes no value after it is reached.
Planning stops when the Bellman residual $\max_s |V_{k+1}(s) - V_k(s)|$ falls below $\theta$.
The policy is then greedy with respect to the converged values:

$$\pi(s) = \arg\max_a \sum_{s'} p(s' \mid s, a)\,\big[r(s,a,s') + \gamma\,V(s')\,(1 - d)\big]$$

```text
model[s][a] <- env.get_transitions(s, a) for every state and action   # built once
V(s) <- 0 for all s
repeat
    for each state s:                       # synchronous sweep: uses only the old V
        V_new(s) <- max_a  sum p * (r + gamma * V(s') * (1 - done))
    residual <- max_s |V_new(s) - V(s)|
    V <- V_new
until residual < theta
pi(s) <- argmax_a  sum p * (r + gamma * V(s') * (1 - done))   # ties broken by the seed
```

## Implementation notes

- **Model only.** The planner uses `get_states()`, `get_actions()`, `get_state_id()` and `get_transitions()`.
  It never calls `reset()` or `step()` while planning. A test enforces this.
- **Model check.** The model is cached once per run. The planner raises an error if the probabilities for any
  state and action do not sum to 1.
- **Terminal states.** The goal is absorbing with zero reward, so $V(\text{goal}) = 0$.
- **Time limit.** The 100-step limit is an external truncation. It is not part of the state or the model, so
  Value Iteration solves the discounted, time-limit-free problem. The limit is applied only during evaluation.
- **State catalog.** All 224 catalog states are planned, including unreachable ones such as standing on an
  item that has not been collected. That keeps the exported table rectangular, which the team format needs.
- **Seeds.** The values do not depend on the seed. The seed only breaks ties between actions with equal value,
  such as two equally short routes. The five policies are therefore different but equally optimal.

## Hyperparameters

| Parameter | Value | Note |
| --- | --- | --- |
| Discount factor $\gamma$ | 0.99 | Same as Q-Learning and REINFORCE |
| Convergence threshold $\theta$ | $10^{-6}$ | Bellman residual |
| Maximum sweeps | 10,000 | Never reached |
| Tie-breaking | Random among equal actions, seeded | `--tie-break first` gives one policy for every seed |
| Seeds | 0, 1, 2, 3, 4 | The defaults read by `evaluate.py` and the GUI |
| Planning environment | `original` only | Bonus rule: no re-planning on test variants |

## Differences from the other methods (PDF 2.3)

- **Model-based.** Value Iteration reads the known model. Q-Learning and REINFORCE learn from sampled episodes.
- **Training budget.** The budget is measured in sweeps over all 224 states, not in episodes. There is no
  exploration and no learning rate.
- **Convergence measure.** Convergence is the Bellman residual per sweep. For comparison with the learners'
  return-versus-episode curves, the runner also records the exact expected episode return of the greedy policy
  after every sweep. It computes this by finite-horizon policy evaluation on the model, using the same 100-step
  cap and the same undiscounted return as evaluation.
- **Training time.** The time counts building the model plus the sweeps, not the curve bookkeeping.

## Results on the original environment

Five planning runs, one per seed:

| Metric | Result |
| --- | --- |
| Sweeps to converge | 13 for every seed (final residual exactly 0) |
| Planning time | 7–9 ms per seed: 3–5 ms to build the model and about 4 ms for the sweeps, on the test machine |
| Expected episode return from the start distribution | 14.00 |
| Sanity check, 100 sampled episodes per seed | Return 14.15 (SD 0.79), success 100%, 10.85 moves, 1 item collected |
| Values across seeds | Identical |
| Policies across seeds | Differ in 32–34 of the 216 non-terminal states, always between equally good actions |

The sanity check is not the report's evaluation. It samples the three starts unevenly over 100 episodes,
which is why its return differs from the exact 14.00. Use `evaluate.py` for the comparison across methods.

The planned routes (seed 0) reproduce the hand-computed "quickest route with one core" in `docs/design.md`:

| Start | Route | Moves | Return | $V(s)$, discounted |
| --- | --- | --- | --- | --- |
| (0,0) | D D D D D R U R R R R D | 12 | 13 | 11.35 |
| (1,0) | D D D D R U R R R R D | 11 | 14 | 12.47 |
| (2,0) | D D D R U R R R R D | 10 | 15 | 13.61 |

Each route goes down to the item at (5,0), climbs back to row 4, runs along it, and drops into the goal.
Other seeds pick different but equally short orderings of the same moves.

![Bellman residual and greedy return per sweep](../results/value_iteration/convergence.png)

![Values and greedy actions with every item remaining](../results/value_iteration/value_function.png)

**Why exactly 13 sweeps.** Movement is deterministic in the original game and every state can reach the goal.
After $k$ sweeps, $V_k$ is the best $k$-step value. Once $k$ covers the longest optimal route, the values stop
changing and the residual becomes exactly 0. The greedy return settles at its final 14.00 at sweep 8
or 9, depending on the seed, before the values finish converging. It is not monotonic: an intermediate
greedy policy can briefly take a worse route (return 11) before the values settle.

### Discount factor sensitivity (seed 0, original environment)

| $\gamma$ | Sweeps | Return | Success | Moves | Items |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 2 | −95.00 | 0% | 100 | 1 |
| 0.1 | 9 | 14.15 | 100% | 10.85 | 1 |
| 0.5 | 13 | 14.15 | 100% | 10.85 | 1 |
| 0.9 | 13 | 14.15 | 100% | 10.85 | 1 |
| 0.95 | 13 | 14.15 | 100% | 10.85 | 1 |
| 0.99 | 13 | 14.15 | 100% | 10.85 | 1 |

Only a fully short-sighted planner ($\gamma = 0$) fails. It sees only the next reward, so it never heads for the
distant goal and times out after 100 steps. For every $\gamma \ge 0.1$ the policy is the same. The −1 step cost
makes wandering expensive, so ending the episode at the +20 goal wins, and one nearby item is worth its 2-move
detour. A small $\gamma$ also needs fewer sweeps, because distant value changes shrink below $\theta$ sooner.

## Discussion points

- **Strengths.** Value Iteration returns the exact optimal policy for the model it is given. It is fast here
  (milliseconds) and needs only $\gamma$ and $\theta$. It needs no exploration schedule, learning rate or
  training episodes.
- **Needs a model.** It requires complete and correct transition probabilities and rewards
  (`get_transitions()`). The two learning agents do not.
- **Scaling.** Each sweep touches every state, action and outcome. The item bitmask multiplies the 28 open
  positions by 8 masks, giving 224 states. Larger maps or more items grow the table quickly, and a game like
  Snake would be impractical in tabular form.
- **Robustness (bonus).** The policy is optimal only for the original dynamics and rewards. Under a held-out
  variant it is frozen and not re-planned, so any loss there shows how far the original optimum carries over.
  Seeds matter in that experiment: the equally optimal tie choices can behave differently once moves slip or
  the start positions change.
