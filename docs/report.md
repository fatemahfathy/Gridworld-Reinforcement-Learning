# Gridworld Reinforcement Learning — Project Report

AIE322 Advanced Machine Learning, Fall 2026, Alamein International University.
Team: Mostafa Waleed, Wessam Elhaddad, Fatemah Fathy, Nourhan Mostafa.

Every number in this report comes from files in the repository: `results/robustness/` (written by
`python evaluate.py`) and `results/comparison/` (written by `python -m experiments.compare`). Section 8 lists
the commands that regenerate them.

## 1. Introduction and objective

This project studies three tabular reinforcement-learning approaches in a
shared Gridworld task: Value Iteration, Q-Learning and REINFORCE. The goal is
to compare how the methods learn a route to the exit while optionally
collecting energy cores, and how their frozen policies behave when the
environment changes.

The agent starts in the left column of a 6×6 maze and must reach the exit in the bottom-right corner. On the
way it may pick up any of three energy cores.

- Every move costs a point, and walking into a wall costs extra.
- Each core earns points.
- The exit earns a large reward and ends the game.

A good policy is therefore a short route that takes a core only when the detour pays for itself. The game is
small enough for every method to be tabular, so the three methods can be compared on exactly the same states and
actions.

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

### 2.1 Map

**Table 1.** The 6×6 map (from `docs/design.md`).

| Row / Column | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Start | Wall | Open | Open | Core 0 | Open |
| 1 | Start | Wall | Core 1 | Open | Open | Open |
| 2 | Start | Open | Wall | Wall | Wall | Open |
| 3 | Open | Open | Wall | Open | Wall | Open |
| 4 | Open | Open | Open | Open | Open | Open |
| 5 | Core 2 | Open | Open | Wall | Open | Exit |

**Table 2.** Reference routes with deterministic moves, and their undiscounted scores.

| Start | Direct, no cores | All three cores | Quickest route with one core |
| --- | --- | --- | --- |
| (0,0) | 10 moves, score 10 | 26 moves, score 9 | 12 moves, score 13 |
| (1,0) | 9 moves, score 11 | 25 moves, score 10 | 11 moves, score 14 |
| (2,0) | 8 moves, score 12 | 24 moves, score 11 | 10 moves, score 15 |

The best undiscounted policy takes the core at (5,0), a 2-move detour worth +5, and then heads for the exit.
Its expected score over the three equally likely starts is (13 + 14 + 15) / 3 = **14.0**.

### 2.2 States, actions, transitions and termination

- **States.** Bits 0, 1 and 2 of the mask belong to the cores at (0,4), (1,2) and (5,0); a mask of 7 means all
  three remain. The catalog has 28 open cells × 8 masks = **224 states**, ordered by row, column, then mask. It
  includes unreachable combinations, such as standing on a core whose bit is still set, so that every method
  uses the same rectangular table.
- **Actions.** 0 up, 1 down, 2 left, 3 right. Moving into a wall or the border is allowed: the agent stays in
  place and receives the collision penalty.
- **Transitions.** The planning model `get_transitions(state, action)` returns
  `(probability, next_state, reward, terminated)` tuples. The exit is absorbing with zero reward.
- **Rewards.** The rewards per step are −1 (move), −6 (collision), +4 (core) and +19 (exit).
- **Termination.** The step counter is not part of the state. An episode is a success if the agent reaches the
  exit within the 100 steps.

**Assumptions.**

- **Fully observable and Markov.** The agent observes its exact state `(row, col, remaining_mask)`. The next state
  and reward depend only on the current state and action. The mask is what makes this true (Section 5.8).
- **Tabular.** Every method keeps one row per state of the fixed 224-state catalog. There is no function
  approximation, so nothing learned in one state carries over to another.
- **External time limit.** The 100-step cap is a truncation, not a terminal state of the MDP, and the step count is
  not observed. Q-Learning therefore bootstraps through truncation, while REINFORCE's returns are simply cut at the
  cap.
- **Model access.** Only Value Iteration reads the model (`get_transitions`). Q-Learning and REINFORCE learn only
  from sampled `step()` calls.
- **Starts.** Each episode starts at one of the three start cells, chosen uniformly at random, with all three
  cores uncollected.
- **Cores.** Cores are passable cells, each pays once, and collecting them is optional.
- **Walls.** Moving into a wall or the border is a legal action that wastes the step.
- **Discounting.** All methods plan or learn with γ = 0.99, but the reported return is the undiscounted sum of
  rewards.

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

**Figure 1.** Environment step logic (from `docs/design.md`).

### 2.3 Held-out test conditions (bonus)

The agents train on `original` only. The other configurations in `configs/` are used only for testing:

**Table 3.** The three held-out test conditions. Each changes one factor of the original game.

| Condition | Change from the original |
| --- | --- |
| Different starting positions (`starting_states`) | The start is uniform over the 24 cells that are not walls, cores or the exit |
| Modified movement dynamics (`transition_change`) | The intended direction happens with probability 0.75; each of the other three with 1/12 |
| Modified reward schedule (`reward_change`) | Each core adds +2.5 instead of +5 |

Where space is short, tables and figures use the short names *Different starts*, *Movement dynamics* and
*Reward schedule*.

## 3. Algorithms

All three methods use the discount factor γ = 0.99 and the same 224-state table.

### 3.1 Value Iteration

Value Iteration uses the model-based transition probabilities returned by
`get_transitions(state, action)`. It repeatedly applies the Bellman optimality
backup until the maximum value residual meets its stopping tolerance, then
extracts a greedy policy.

Each sweep updates every state from the previous sweep's values:

$$V_{k+1}(s) = \max_a \sum_{s'} p(s' \mid s, a)\,\big[r(s,a,s') + \gamma\,V_k(s')\,(1 - d)\big]$$

Here $d$ is the transition's `terminated` flag. Planning stops when the residual
$\max_s |V_{k+1}(s) - V_k(s)|$ is below θ = 10⁻⁶. The policy is then greedy with respect to the converged values:

$$\pi(s) = \arg\max_a \sum_{s'} p(s' \mid s, a)\,\big[r(s,a,s') + \gamma\,V(s')\,(1 - d)\big]$$

The values are identical for every seed. The seed only breaks ties between equally good actions. More detail is
in `docs/value_iteration.md`.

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

Q-Learning is off-policy: it learns the greedy policy while behaving ε-greedily. Written with the termination
flag $d$, the same update is:

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[r + \gamma\,(1-d)\,\max_{a'} Q(s',a') - Q(s,a)\big]$$

During training, ties are broken at random. The exported policy uses `np.argmax`, which takes the first action
(Up) when several are tied. This matters for states that training never reached (Section 5.6).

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

In equations, with policy $\pi_\theta(a \mid s) = e^{\theta_{s,a}} / \sum_b e^{\theta_{s,b}}$, return
$G_t = \sum_{k=t}^{T-1} \gamma^{\,k-t} r_{k+1}$ and baseline $b(s)$ (the running average of earlier returns
from $s$), the normalised advantage and the update are:

$$A_t = \frac{\big(G_t - b(s_t)\big) - \mu_A}{\sigma_A + 10^{-8}}, \qquad
\theta_{s_t} \leftarrow \theta_{s_t} + \alpha\,A_t\,\big(\mathbf{1}_{a_t} - \pi_\theta(\cdot \mid s_t)\big)$$

Here $\mathbf{1}_{a_t} - \pi_\theta(\cdot \mid s_t)$ is the gradient of $\log \pi_\theta(a_t \mid s_t)$ for a
tabular softmax. As in most practical implementations, the $\gamma^t$ factor of the exact policy-gradient
theorem is omitted.

An earlier version restricted actions to shortest paths and added a +50 core bonus. PR #16 removed both, so
that all three methods optimise the same objective.

### 3.4 How the methods differ

**Table 4.** How the three methods differ.

| | Value Iteration | Q-Learning | REINFORCE |
| --- | --- | --- | --- |
| Family | Dynamic programming | Temporal difference | Policy gradient (Monte Carlo) |
| Needs the model `get_transitions` | Yes | No | No |
| Learns | State values $V$ | Action values $Q$ | Policy logits $\theta$ |
| Updates | Every state, every sweep | One entry per step | Visited entries, once per episode |
| Exploration | None needed | ε-greedy | Sampling from its own policy |
| Exported policy | Deterministic action per state | Deterministic action per state | Probability per action |
| Training budget | Sweeps until the residual < θ | 10,000 episodes | 10,000 episodes |
| States it never visits | Planned like all others | Q stays 0 | Policy stays uniform |

The last row explains most of the robustness results in Section 5.

## 4. Implementation and hyperparameters

### 4.1 Shared interface

Every agent is written from scratch with NumPy and the standard library. All agents follow the contract in
`docs/integration.md`:

- Read states and actions from the environment's catalog.
- Save each frozen policy with `gridworld.policies.Policy(env, table).save(policy_path(algorithm, seed))`. This
  writes `policies/<algorithm>/seed_<n>.json`, either a `(224,)` action table or a `(224, 4)` probability table.
- Log progress with `record_progress`, which writes `training_logs/<algorithm>/seed_<n>.csv`.

The evaluator and the Pygame interface read only these files, never the agents' code.

### 4.2 Hyperparameters

**Table 5.** Hyperparameters and training setup.

| Parameter | Value Iteration | Q-Learning | REINFORCE |
| --- | --- | --- | --- |
| Discount γ | 0.99 | 0.99 | 0.99 |
| Step size | — | α = 0.1 | α = 0.01 |
| Exploration | — | ε from 1.0 to 0.05, × 0.9993 per episode (at 0.05 from episode ≈ 4,280) | Softmax sampling |
| Initial table | V = 0 | Q = 0 | θ = 0 (uniform policy) |
| Stopping rule | Residual < 10⁻⁶ (cap 10,000 sweeps, never reached) | 10,000 episodes | 10,000 episodes |
| Variance reduction | — | — | Per-state running-average baseline, per-episode advantage normalisation |
| Tie-breaking | Seeded random among equal actions | Random in training; first action at export | — |
| Training seeds | 0–4 | 0–4 | 0–4 |
| Code | `agents/value_iteration.py` | `agents/q_learning.py` | `agents/reinforce/train.py` |

### 4.3 Pseudocode

```text
Value Iteration                              Q-Learning
--------------------------------------       --------------------------------------------
model[s][a] <- get_transitions(s, a)         Q(s,a) <- 0;  eps <- 1.0
V(s) <- 0                                    for episode = 1..10,000:
repeat                                           s <- reset()
  for each s: V'(s) <- max_a sum p *             repeat
              (r + g * V(s') * (1 - d))              a <- random w.p. eps, else argmax Q(s,.)
  residual <- max |V' - V|;  V <- V'                 s', r, term, trunc <- step(a)
until residual < theta                               y <- r if term else r + g * max Q(s',.)
pi(s) <- argmax_a sum p * (r + g V(s')(1-d))         Q(s,a) <- Q(s,a) + alpha * (y - Q(s,a))
                                                     s <- s'
REINFORCE                                        until term or trunc
--------------------------------------           eps <- max(0.05, eps * 0.9993)
theta(s,a) <- 0                              export argmax_a Q(s,a)
for episode = 1..10,000:
    run one episode with a ~ softmax(theta(s,.))
    G_t <- r_{t+1} + g * G_{t+1}  (backwards)
    A_t <- normalise(G_t - b(s_t))
    for each t: theta(s_t) += alpha * A_t * (onehot(a_t) - pi(.|s_t))
                update b(s_t) with G_t
export softmax(theta)
```

**Figure 2.** Pseudocode of the three training procedures.

## 5. Experimental protocol and results

### 5.1 Protocol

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

The full run is 3 methods × 5 seeds × 4 conditions × 100 episodes = **6,000 episodes**, with evaluation seed
123789 (`results/robustness/protocol.json`). For a given training seed and condition, all three methods see the
same start cells and the same random numbers.

The evaluation episodes are separate from training. Their random seeds all come from the evaluation seed 123789,
while training uses the training seeds 0–4. No evaluation episode was used to train a policy, to choose a
hyperparameter or to pick which policy to report: each method's policies were exported at the end of training and
then frozen.

- **Variability.** The seed is the independent unit, so each seed's 100 episodes are averaged first. Results are
  reported as mean ± SD across the 5 seeds, and Section 5.3 adds 95% t-intervals (t₄ = 2.776).
- **Change from the original.** This is a paired difference per seed.
- **Two further checks.** All trainers were re-timed on one machine (Section 5.4). Every frozen policy was also
  evaluated exactly on each condition's model (Section 5.5).

### 5.2 Results across conditions

Each value is the mean over 5 training seeds with 100 evaluation episodes each.
± is the standard deviation of the per-seed means.

**Table 6.** Mean episode return (mean ± SD across 5 training seeds).

| Condition | Value Iteration | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| Original | 13.99 ± 0.07 | 13.99 ± 0.07 | 10.73 ± 1.38 |
| Different starting positions | 17.01 ± 0.18 | −103.98 ± 38.23 | −56.86 ± 5.53 |
| Modified movement dynamics | −1.44 ± 0.86 | −1.77 ± 0.90 | −13.05 ± 3.00 |
| Modified reward schedule | 11.49 ± 0.07 | 11.49 ± 0.07 | 8.23 ± 1.38 |

**Table 7.** Success rate: the share of episodes that reach the exit within 100 steps (mean ± SD across 5 training seeds, in percentage points).

| Condition | Value Iteration | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| Original | 100% ± 0.0 | 100% ± 0.0 | 100% ± 0.0 |
| Different starting positions | 100% ± 0.0 | 74.8% ± 2.7 | 84.2% ± 1.9 |
| Modified movement dynamics | 100% ± 0.0 | 100% ± 0.0 | 99.0% ± 0.7 |
| Modified reward schedule | 100% ± 0.0 | 100% ± 0.0 | 100% ± 0.0 |

The 95% t-intervals across seeds (`results/comparison/robustness_table.csv`) are [71.5%, 78.1%] for Q-Learning
with different starts, [81.8%, 86.6%] for REINFORCE with different starts, and [98.1%, 99.9%] for REINFORCE under
modified dynamics. Where every seed scores 100%, the across-seed interval has zero width. Pooling the 500
episodes instead, 0 failures in 500 bounds the failure rate below $1 - 0.025^{1/500} \approx 0.74\%$ (95%
Clopper–Pearson).

**Table 8.** Average episode length in steps.

| Condition | Value Iteration | Q-Learning | REINFORCE |
| --- | ---: | ---: | ---: |
| Original | 11.0 | 11.0 | 13.0 |
| Different starting positions | 7.6 | 30.7 | 31.0 |
| Modified movement dynamics | 17.2 | 17.5 | 21.7 |
| Modified reward schedule | 11.0 | 11.0 | 13.0 |

![Success rate and mean return with 95% confidence intervals](../results/comparison/robustness.png)

**Figure 3.** Success rate and mean return of the frozen policies in each condition. Bars are the mean of 5 training seeds; whiskers are 95% confidence intervals across seeds.

The evaluator's own plot of the same data is `results/robustness/comparison.png`.

### 5.3 Change from the original, confidence intervals and ranking

These numbers are from `results/comparison/tables.md`. The 95% CIs are across training seeds, and Δ is the paired
change from the original condition.

**Table 9.** 95% confidence intervals across seeds, and the paired change from the original condition.

| Method | Condition | Return, 95% CI | Δ return [95% CI] | Δ success |
| --- | --- | --- | --- | --- |
| Value Iteration | Original | [13.91, 14.08] | — | — |
| Value Iteration | Different starts | [16.79, 17.23] | +3.02 [+2.84, +3.20] | 0 |
| Value Iteration | Movement dynamics | [−2.51, −0.38] | −15.44 [−16.55, −14.32] | 0 |
| Value Iteration | Reward schedule | [11.41, 11.58] | −2.50 | 0 |
| Q-Learning | Original | [13.91, 14.08] | — | — |
| Q-Learning | Different starts | [−151.44, −56.51] | −117.97 [−165.46, −70.48] | −25.2 pp |
| Q-Learning | Movement dynamics | [−2.89, −0.65] | −15.76 [−16.91, −14.61] | 0 |
| Q-Learning | Reward schedule | [11.41, 11.58] | −2.50 | 0 |
| REINFORCE | Original | [9.02, 12.45] | — | — |
| REINFORCE | Different starts | [−63.72, −49.99] | −67.59 [−74.23, −60.95] | −15.8 pp |
| REINFORCE | Movement dynamics | [−16.78, −9.32] | −23.78 [−26.94, −20.62] | −1.0 pp |
| REINFORCE | Reward schedule | [6.52, 9.95] | −2.50 | 0 |

Ranking per condition (1 = best by mean return, then success rate; equal scores share a rank):

**Table 10.** Ranking of the methods in each condition.

| Condition | Value Iteration | Q-Learning | REINFORCE |
| --- | --- | --- | --- |
| Original | 1 | 1 | 3 |
| Different starting positions | 1 | 3 | 2 |
| Modified movement dynamics | 1 | 2 | 3 |
| Modified reward schedule | 1 | 1 | 3 |

**Value Iteration is the most robust method.** It is the only one with 100% success in every condition, and it
ranks first in each.

**The ranking changes in two of the three conditions.** The paired differences between every two methods are in
`results/comparison/method_differences.csv`.

- **Different starting positions: a large change.** Q-Learning falls from tied first to last, and REINFORCE moves
  up to second. Both gaps are clear: REINFORCE is ahead of Q-Learning by 47.1 points (95% CI [4.3, 90.0]), and
  Value Iteration is ahead of both.
- **Modified movement dynamics: a small change.** Q-Learning drops from tied first to second. Value Iteration
  minus Q-Learning is +0.32 (95% CI [−0.21, +0.86]), so the sampled episodes alone cannot separate the two. The
  exact values (Section 5.5) can: Value Iteration is ahead for every seed, by 0.17–0.86.
- **Modified reward schedule: no change.**

The reward change lowers every method by exactly 2.50, which is half a core's reward. Every episode collects
exactly one core, so the frozen policies behave exactly as before. A reward change cannot change a frozen
policy's behaviour: it only re-scores it.

### 5.4 Training cost and convergence

**Table 11.** Training cost and convergence on the original game (5 seeds).

| | Value Iteration | Q-Learning | REINFORCE |
| --- | --- | --- | --- |
| Training budget | 13 sweeps | 10,000 episodes | 10,000 episodes |
| Training time per seed | 0.009 ± 0.001 s | 2.50 ± 0.05 s | 2.87 ± 0.10 s |
| Reaches a training return of 10 | optimal (14.0) from sweep 8–9; residual 0 at sweep 13 | episodes 2,700–3,000 | episodes 5,400–7,800 |
| Final training return | 14.00 (greedy policy's expected return) | 12.44 ± 0.67 (last 50 episodes) | 11.28 ± 0.72 (last 50 episodes) |

**Training time.** The times above come from `python -m experiments.compare --time-training`. It retrains every
method on one machine, in memory and without progress logging (`results/comparison/training_time.csv`).

- The committed Q-Learning logs record about 2.0 s per seed, with progress logging.
- The committed REINFORCE logs record 31.9 ± 2.8 s on the computer where those policies were trained. That figure
  includes three CSV writes per episode, so it is not comparable with the others.

**"Reaches a training return of 10".** For the two learners, this is the first block of 50 episodes whose mean
training return reaches 10. It marks when a learner first plays well, not when it stops improving: REINFORCE is
still improving at 10,000 episodes. The blocks do not overlap, which is how Q-Learning logs its progress. One Value Iteration sweep
covers every state, so sweeps and sampled episodes are not comparable units.

![Training curves](../results/comparison/convergence.png)

**Figure 4.** Training convergence. Left: Q-Learning and REINFORCE training return per 50-episode block (line: mean of 5 seeds; band: min to max). Right: expected return of Value Iteration's greedy policy after each sweep. The dashed line is the optimum, 14.0.

What each curve shows:

- **Value Iteration**'s greedy policy settles at the optimal expected return of 14.0 from sweep 8 (sweep 9 for
  seed 1). Seeds 1–4 touch 14.0 briefly at sweep 4 and fall back to 11 in sweeps 5–7, while the values are still
  incomplete; the seed only changes how ties are broken.
  Its residual reaches exactly 0 at sweep 13, because moves are deterministic: after k sweeps, the values are
  exact for every route of k moves or fewer.
- **Q-Learning** levels off at 12.4. The gap to 14.0 is the cost of the remaining ε = 0.05 exploration, not of a
  worse policy: its greedy policy scores 14.0 in evaluation.
- **REINFORCE** is slower and noisier, and it is still improving at 10,000 episodes. Monte Carlo returns over
  whole episodes have high variance, and a learning rate of 0.01 with normalised advantages moves the logits
  slowly.

### 5.5 Cross-check: exact expected values

Each frozen policy was also evaluated exactly on each condition's model. This is finite-horizon policy
evaluation over 100 steps, averaged over the condition's start cells, and it handles stochastic policies too
(`results/comparison/exact_table.csv`). It removes the sampling noise of the 100 episodes, so the spread that
remains comes only from the training seeds.

**Table 12.** Exact expected return of the frozen policies, computed from each condition's model (mean ± SD across seeds).

| Method | Original | Different starts | Movement dynamics | Reward schedule |
| --- | --- | --- | --- | --- |
| Value Iteration | 14.00 ± 0.00 | 17.00 ± 0.00 | −0.59 ± 0.34 | 11.50 ± 0.00 |
| Q-Learning | 14.00 ± 0.00 | −106.02 ± 32.98 (success 75.8%) | −1.02 ± 0.08 | 11.50 ± 0.00 |
| REINFORCE | 10.80 ± 1.01 | −58.05 ± 2.58 (success 83.0%) | −10.09 ± 2.07 (success 99.8%) | 8.30 ± 1.01 |

The exact values agree with the sampled means to within a few points, and they give the same ranking in every
condition.

The largest gap is under modified dynamics, where all three sampled means are 0.8–3.0 points below the exact
values. This is sampling noise, not bias. Within a training seed, the three methods replay the same 100 episodes
with the same slip random numbers, so their sampling errors are correlated: an unlucky run of slips lowers all
three together. Each training seed has its own list of episodes, so the across-seed CI in Section 5.3 does include
this noise. The exact values confirm that it changes no conclusion.

### 5.6 Failure cases

`results/robustness/failures.jsonl` holds the full trajectory of every failed episode.
`results/comparison/failure_summary.csv` groups them:

**Table 13.** Failed evaluation episodes, grouped by method and condition.

| Method | Condition | Failed | What the agent did in its last 20 steps | Start cells |
| --- | --- | --- | --- | --- |
| Value Iteration | any | 0 / 2,000 | — | — |
| Q-Learning | Different starts | 126 / 500 | Pushed into a wall: 93; oscillated between two cells: 33 | Only (0,2), (0,3), (0,5), (1,3), (1,4), (1,5) |
| REINFORCE | Different starts | 79 / 500 | Wandered | 69 in the same six cells |
| REINFORCE | Movement dynamics | 5 / 500 | Wandered | (0,0), (1,0), (2,0) |

All failures are time-outs. The six cells form the top-right pocket above the wall row (2,2)–(2,4), which the
original starts never lead into. Resetting the environment with each logged episode seed shows that 128 of the
500 different-start episodes began there:

- **Q-Learning** failed 126 of those 128, and none of the other 372.
- **REINFORCE** failed 69 of the 128, and 10 of the 372.
- **Value Iteration** failed none.

**Case 1: Q-Learning walks into the top wall forever.**

- Episode: different starts, training seed 0, episode 17, starting at (0,5) with all cores remaining.
- The policy plays Up 100 times, with a −6 collision each step, for a return of **−600**.
- Cause: state (0,5,7) was never visited in training, so its Q-values are still `[0, 0, 0, 0]`. `np.argmax`
  breaks the tie by taking Up, which is the border.
- Retraining seed 0 reproduces the committed policy exactly. In that run, 130 of the 224 rows were never updated.
- Partly visited states fail the same way, because zero-initialised values make an untried action look best when
  every tried action cost something. At (1,5,7), Q = `[0, −0.11, −0.15, −0.60]`, so the greedy action is Up into
  (0,5), and then the loop above.

**Case 2: Q-Learning oscillates between two cells.**

- Episode: different starts, seed 0, episode 16, starting at (1,4).
- At (1,4), Up is the only action with a positive value (Q = `[0.76, −1.06, 0, 0]`; Left and Right were never
  tried), so the agent steps up and collects the core at (0,4) (+4).
- With that core gone, the greedy action at (0,4) is Down, and back at (1,4) it is Up again. The agent repeats
  `U D U D …` until the step limit: return **−95**.

**Case 3: REINFORCE wanders where it never learned.**

- Episode: the same episode 17 from (0,5) with the same seed. Because episodes are paired, the start cell is the
  same as in Case 1.
- REINFORCE's untrained rows are still uniform: 163–167 of the 224 rows per seed are within 0.01 of 0.25.
- So it random-walks (`R D L U D R R U …`), collides often and times out at **−265**.
- A random walk sometimes stumbles into the trained corridor, while a deterministic Up never does. That is why
  REINFORCE fails less often than Q-Learning here (15.8% vs 25.2%).

**Case 4: slips push REINFORCE into the same pocket.**

- Episode: modified dynamics, seed 0, episode 87, starting at (0,0).
- 31 of the 100 moves slipped. By step 42 the agent had drifted off its corridor and collected all three cores.
- It spent 51 of the remaining 58 steps in the top-right pocket with no cores left (the other 7 at (2,5), just
  below it), where its largest action probability is only 0.26–0.28. It timed out at **−300**.
- Value Iteration and Q-Learning never failed under slips. Their exact failure probabilities are below 10⁻¹¹ and
  below 3 × 10⁻⁵, against 0.2–0.4% for REINFORCE.

### 5.7 Hyperparameters

- **Discount factor (Value Iteration, measured).** `results/value_iteration/gamma_sensitivity.csv` shows:
  - γ = 0 fails completely: return −95 and 0% success. The planner sees only the next reward, so it never heads
    for the distant exit.
  - Each of the other five values tested (0.1, 0.5, 0.9, 0.95 and 0.99) gives the same result on 100 sampled
    episodes: return 14.15 and 100% success.
  - All methods use γ = 0.99, so this choice favours none of them.
- **Value Iteration's θ.** θ only decides when planning stops. The residual reaches exactly 0 at sweep 13, so
  every θ gives the same policy.
- **Q-Learning's exploration and initial values (observed, not swept).** ε reaches 0.05 after about 4,280
  episodes, and the policy is optimal from the original starts. But ε-greedy exploration from three fixed starts
  never reaches the top-right pocket, and zero initial values with all-negative step rewards make unvisited
  actions look best (Cases 1–2).
  - Optimistic initial values, random tie-breaking at export, or exploring starts would probably help. These are
    untested suggestions: the bonus rules forbid training on the test conditions.
- **REINFORCE's learning rate (observed, not swept).** With α = 0.01 the training return is still rising at
  10,000 episodes. A larger α or a longer budget would probably close more of the gap to 14.0, at the cost of
  noisier updates.

Only γ was swept systematically. Sweeps of the other hyperparameters are left as future work.

### 5.8 Reward design and state representation

**Reward design.** The rewards decide which route is best. Table 2 gives the route lengths and scores under the
original rewards; Table 14 re-scores the same routes under the reward-schedule test.

**Table 14.** Scores of the Table 2 routes when a core is worth +2.5 instead of +5 (deterministic moves).

| Start | Direct, no cores | All three cores | Quickest route with one core |
| --- | --- | --- | --- |
| (0,0) | 10 | 1.5 | **10.5** |
| (1,0) | 11 | 2.5 | **11.5** |
| (2,0) | 12 | 3.5 | **12.5** |

- **The −1 step cost** turns the score into "20 plus cores minus steps", so every method is pushed towards short
  routes. Value Iteration and Q-Learning take the 10–12-step routes (11.0 steps on average). REINFORCE's
  stochastic policy takes 13.0 steps on average and walks into a wall about once in four episodes. Together these
  explain its whole 3.3-point gap on the original map (2.0 extra steps plus 0.26 × 5 for collisions).
- **The +5 core** pays for the 2-move detour to the core at (5,0), with 3 points to spare. Collecting all three
  needs 14 more steps and scores 9–11, which is why every policy collects exactly one core. The design makes cores
  a real decision, not a free bonus.
- **The +2.5 core** still pays for that detour, with 0.5 points to spare (Table 14). The frozen route therefore
  stays the best one under the reward-schedule test, and every return falls by exactly 2.5. The exact value of
  Value Iteration's frozen policy there, 11.50, is the mean of the three bold entries in Table 14.
- **The −5 collision penalty** costs Value Iteration and Q-Learning nothing under deterministic moves, because
  they never walk into a wall. Under modified dynamics, slips push the agent into walls: in successful episodes
  Value Iteration and Q-Learning collide about 1.8 times per episode and REINFORCE about 2.9 times. At −5 each,
  collisions account for about 9 of Value Iteration's 15.4-point drop there. These counts are implied by each
  episode's return, length and cores collected.
- **All-negative step rewards with zero initial Q-values.** Early in training, before the exit reward has spread
  back, every tried action's value drops below 0, so an untried action (still 0) looks best. That briefly acts
  like optimistic initialisation and helps exploration along the visited route. It is not optimistic in the usual
  sense: the optimal discounted values at the three starts are 11.4–13.6, well above 0. Rows that are never
  visited stay at 0 and export as "up", which causes Q-Learning's wall-hugging failures (Cases 1–2).
- **An earlier +50 core bonus** in the first REINFORCE version changed which route was best. It was removed so
  that all three methods solve the same problem (Section 6.2).

**State representation.** The state is `(row, col, remaining_mask)`.

- **Why the mask is needed.** A core pays only the first time. Without the mask, entering a core cell would pay +5
  or 0 depending on the past, so the problem would not be Markov: the value of a cell, and the best action in it,
  would depend on which cores were already taken.
- **What it costs.** The mask multiplies the 28 open cells by 8, giving 224 states, of which 212 are reachable (the
  other 12 stand on a core whose bit is still set). Value Iteration sweeps all 224 from the model, so the size does
  not matter to it. The sampling methods must visit a state to learn anything about it. Training from three fixed
  starts left 112–149 of Q-Learning's rows never updated, and 163–167 of REINFORCE's rows still near-uniform. These
  include many of the states the different-starts test begins in or passes through (Section 5.6), which is why
  both learners drop there and Value Iteration does not.
- **No step counter in the state.** The policies are stationary and cannot hurry as the 100-step cap approaches.
  This keeps the table small and matches the assumption that the cap is an external time limit.
- **Tabular, with no shared features.** Nothing learned in one cell helps a neighbouring cell. A representation
  with shared features, such as position coordinates and the distance to the exit, could generalise to unseen
  starts. That is left as future work (Section 6.4).


## 6. Discussion, challenges and conclusion

### 6.1 Discussion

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
Q-Learning matches it on the original and reward conditions. Under modified
movement dynamics it drops to a close second: 0.32 points behind, within the
sampling noise, but behind for every seed in the exact values. With different
starts it ranks last and REINFORCE moves up to second, the largest ranking change.

**Trade-off.** Value Iteration is the cheapest and strongest here, but it needs
the full transition model. Q-Learning and REINFORCE need only sampled
experience, at the cost of more training and weaker behaviour in states they
rarely saw.

**Failure trajectories.** Of 500 episodes per method and condition, Q-Learning
failed 126 with different starts. REINFORCE failed 79 with different starts and
5 under slippery movement. Value Iteration had no failures. Full trajectories
are in `results/robustness/failures.jsonl`, and Section 5.6 walks through four of them.

### 6.2 Challenges

- **One interface first.** The environment, the policy file format and the log format were fixed before any
  agent was written (PR #12). That let three people build agents in parallel, and let the evaluator and the GUI
  load any agent unchanged.
- **A fair comparison.** The first REINFORCE version used a shortest-path action restriction and a +50 core
  bonus, which changed the problem it solved. Both were removed (PR #16). Value Iteration first used γ = 0.95 and
  was switched to the team's γ = 0.99; its behaviour did not change.
- **Sweeps versus episodes.** Value Iteration's iterations are not episodes. Its convergence is therefore
  reported on its own axis, and the methods are compared on what they share: return, success and wall-clock time.
- **Timing across machines.** The logged REINFORCE time came from a different computer and includes logging I/O,
  so every trainer was re-timed in one place.
- **A test that depended on local files.** A GUI test assumed that no policy files existed. It failed once
  policies were committed and now uses a temporary directory (PR #13).


### 6.3 Limitations

The state representation is tabular and assumes the supplied finite state
catalog. The 100-step episode cap is an external truncation. The learners train
from only three start cells. Results depend on training budgets and
hyperparameters, which were not tuned exhaustively. REINFORCE ignores what would
happen after the step cap.


Further limitations:

- **Seeds.** Five training seeds give wide intervals in the noisiest case. Q-Learning with different starts has
  the interval [−151, −57].
- **Evaluation noise.** Within a training seed, all methods and conditions replay the same 100 episodes, so the
  comparisons are paired. Their sampling errors are therefore correlated, and 100 episodes per seed leave some
  noise in the means. Section 5.5 removes it with exact values.
- **Stochastic evaluation.** REINFORCE is evaluated with its stochastic policy, as exported.
- **Reward change.** This condition can only re-score a frozen policy. It does not test adaptation.
- **Hyperparameters.** Only γ was swept.

### 6.4 Future work

- Sweep α, ε and its decay, and the episode budgets, with more seeds.
- Try optimistic initial values or random tie-breaking at export for Q-Learning.
- Add a separately reported "train with random starts" arm.
- Replace the table with shared state features so that learning generalises to unseen cells.

### 6.5 Conclusion

All three agents solve the original Gridworld. Value Iteration and Q-Learning reach the optimal expected score of
14.0. REINFORCE reaches 10.7, also with 100% success.

Value Iteration is the clear winner. It is optimal, about 300 times cheaper to train here, and 100% successful
under every held-out change.

The main ranking change is under new start positions. There, Q-Learning fails almost every episode that begins
in the unexplored top-right pocket. REINFORCE fails less often because its policy stays random where it never
learned.

The lesson: a sample-based learner is only reliable in the states its training actually visited. A model-based
planner covers every state, but only because it is given the model.

### 6.6 References

1. R. Bellman. *Dynamic Programming*. Princeton University Press, 1957.
2. C. J. C. H. Watkins and P. Dayan. Q-learning. *Machine Learning*, 8(3–4):279–292, 1992.
3. R. J. Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning.
   *Machine Learning*, 8(3–4):229–256, 1992.
4. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd edition. MIT Press, 2018.
   Chapters 4, 6 and 13.

## 7. Team contribution

**Table 15.** Team contribution.

| Member | GitHub | Responsibility | Evidence |
| --- | --- | --- | --- |
| Mostafa Waleed | kassabbb1 | Environment, transition model, Pygame interface, robustness variants, evaluator (issues #1, #3, #4, #5, #9) | PR #12: `gridworld/`, `configs/`, `evaluate.py`, `main.py`, `GRIDWORLD.md`, `docs/design.md`, `docs/integration.md`, environment, evaluation and GUI tests; reviewed PR #15; merged PR #18 |
| Wessam Elhaddad | WessamElhaddad | Value Iteration (#6); cross-method comparison (#10) | PR #13: `agents/value_iteration.py`, its tests, `docs/value_iteration.md`. PR #18: `experiments/compare.py`, `tests/test_compare.py`, `results/comparison/`, report Sections 2.1–2.3, 3.4, 4, 5.3–5.8, 6.2, 6.4–6.6 and 7, and additions to 3.1, 5.1, 6.3 and 8 |
| Fatemah Fathy | fatemahfathy | Repository setup (#2), Q-Learning (#7), README and report (#11); merged PRs #12, #13, #15, #16, #17 | PR #15: `agents/q_learning.py`, `tests/test_q_learning.py`. PR #17: Q-Learning policies, evaluation run, the first draft of the report and the PR #17 version of Sections 1–5.2, 6.1, 6.3 (first paragraph) and 8. Also `README.md` |
| Nourhan Mostafa | NorhannMostafaa1 | REINFORCE (#8) and its training-progress chart | PRs #14 and #16: `agents/reinforce/train.py`, `tests/test_reinforce.py`, REINFORCE policies and logs |

Where a section is listed for both Fatemah and Wessam, Fatemah wrote the first version and Wessam rewrote or
extended it in PR #18.

The team has four members; the brief asks for five, and the instructor knows the team is four. The comparison
(#10) was assigned to all four members. The commit-level log, with evidence, is in
[`docs/contribution_log.md`](contribution_log.md).

## 8. Reproducibility and artifacts

- Requirements (`requirements.txt`): NumPy, pygame-ce, Matplotlib and Pillow. A fresh install with Python 3.13,
  NumPy 2.5.5, pygame-ce 2.5.8, Matplotlib 3.11.2 and Pillow 13.0.0 passes every test.
- Training seeds 0–4; evaluation seed 123789; 100 episodes per seed and condition
- Hyperparameters: Section 4.2 (Table 5) and `docs/value_iteration.md`

```bash
python -m agents.value_iteration
python -m agents.q_learning
python -m agents.reinforce.train --seeds 0 1 2 3 4 --episodes 10000
python evaluate.py
python -m experiments.compare --time-training
python -m unittest discover -s tests
```

Each trainer starts fresh training logs and overwrites its committed policies.
Retraining REINFORCE on another machine can give slightly different policies
than the committed ones, which are the ones evaluated.

Policies are in `policies/`, training logs in `training_logs/`, and evaluation
outputs in `results/robustness/`. The comparison tables and figures are in `results/comparison/`. They were
produced with Python 3.13.18, NumPy 2.5.3, Matplotlib 3.11.2 and pygame 2.6.1. Only the interface uses
pygame, so pygame and pygame-ce give the same results.

A short recording of the app, `docs/demo.gif`, shows the three frozen policies on the original game and on a
held-out start in the top-right pocket. The live demonstration is `python main.py`.

Reproducibility check (`results/comparison/training_time.csv`):

- **Value Iteration and Q-Learning.** Retraining reproduces all ten committed policies exactly.
- **REINFORCE.** Retraining gives a maximum probability difference of 0.03–0.10 from the committed policies, and
  221–224 of 224 greedy actions agree. The committed policies are the ones evaluated. The retrained runs match the
  committed training logs return for return until they first differ, at episode 4,659–6,662 depending on the
  seed, and only then drift apart. That points to floating-point differences between the two machines, where a tiny difference
  in one probability eventually changes a sampled action, not to a difference in the code.
- **Tests.** The suite has 39 tests, and all pass.
