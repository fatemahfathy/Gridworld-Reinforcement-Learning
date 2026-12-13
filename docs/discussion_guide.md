# Discussion guide

The brief says every member must explain the whole project and their own part. This guide is for that.

- **Everyone:** learn Parts 1, 2 and 4.
- **Each member:** also learn your own section in Part 3.

Every number here is taken from [report.md](report.md). The slides are
[presentation.pptx](presentation.pptx): each slide names its presenter, and its speaker notes say what to cover.

## Part 1. The project in one minute

> We built a 6×6 Gridworld in Python with Pygame. A robot starts in the left column and must reach the exit in
> the bottom-right corner. On the way there are 8 walls and 3 optional energy cores. Every move costs 1 point and
> walking into a wall costs 5 more. A core is worth +5 and the exit +20.
>
> The state is the robot's cell plus a 3-bit mask of the cores still on the board: 28 cells × 8 masks = 224
> states. There are 4 actions: up, down, left and right.
>
> We trained three agents on exactly this game, each with 5 seeds:
>
> - Value Iteration (dynamic programming)
> - Q-Learning (temporal difference)
> - REINFORCE (policy gradient)
>
> We evaluated the frozen policies for 100 episodes per seed on the original game and on three changed versions:
> new start positions, slippery moves and a smaller core reward. That is 6,000 evaluation episodes in total.
>
> Value Iteration was best and most robust: it was optimal and never failed. Q-Learning was also optimal on the
> original game, but it failed a quarter of the episodes with new starts, because it never visited those states
> in training. REINFORCE always reached the exit but scored about 3 points lower, because its policy stays random.

## Part 2. Numbers to remember

| What | Value |
| --- | --- |
| Map | 6×6, 8 walls, cores at (0,4), (1,2), (5,0), starts (0,0), (1,0), (2,0), exit (5,5) |
| Rewards | step −1, collision −5 extra, core +5 extra, exit +20 extra; 100-step limit |
| States, actions | 224 states (28 cells × 8 core masks), 212 of them reachable; 4 actions |
| Best possible score | 14.0 on average: 13, 14 or 15 depending on the start, taking the core at (5,0) |
| Shared settings | γ = 0.99 for all methods, training seeds 0–4, trained on the original game only |
| Evaluation | 3 methods × 5 seeds × 4 conditions × 100 episodes = 6,000 episodes, evaluation seed 123789 |
| Original game | VI 13.99, QL 13.99, REINFORCE 10.73; all 100% success |
| New starts | VI 17.01 (100%), QL −103.98 (74.8%), REINFORCE −56.86 (84.2%) |
| Slippery moves | VI −1.44 (100%), QL −1.77 (100%), REINFORCE −13.05 (99.0%) |
| Smaller core reward | every method exactly 2.5 lower; success unchanged |
| Training time per seed | VI 0.009 s, QL 2.50 s, REINFORCE 2.87 s (same machine) |
| Converged by | VI sweep 13 (optimal from sweep 8), QL episodes 2,700–3,000, REINFORCE 5,400–7,800 |

## Part 3. Each member's part

### Mostafa Waleed: environment, interface, test conditions, evaluator, app

**Explain:**

- **The interface.** `reset()` starts an episode. `step(action)` returns
  `(next_state, reward, terminated, truncated, info)`. `get_transitions(state, action)` gives the exact model,
  which only Value Iteration uses.
- **Walls and cores.** A move into a wall keeps the agent in place and costs −6 in total. Entering an uncollected
  core clears its bit and pays +4 net.
- **The test conditions.** Each variant file in `configs/` changes one setting of `original.json`:
  - `starting_states`: the start is uniform over 24 cells.
  - `transition_change`: the intended move happens with probability 0.75, and each other direction with 1/12.
  - `reward_change`: a core is worth +2.5.
- **The evaluator.** `evaluate.py` loads the 15 frozen policies and never retrains. It uses paired seeds, so
  every method sees the same start cells and the same random numbers. It averages each seed's 100 episodes
  first, then reports mean ± SD across seeds.
- **The app.** `python main.py` offers manual play, playback of one policy, all three side by side, and live
  training charts.

**Likely questions:**

- *Why is the step limit not part of the state?* It keeps the state small. The limit is treated as an outside
  time-out (truncation), not as part of the game. The policies therefore do not change as time runs out.
- *Why keep unreachable states in the table?* So that every method uses the same 224-row table and every policy
  file has the same shape. 12 states are unreachable: standing on a core whose bit is still set.
- *Why paired seeds?* The comparison is fairer, because differences between methods are not caused by different
  luck. The cost is that the noise is shared, which the exact model-based check removes (report 5.5).
- *How is success defined?* Reaching the exit within 100 steps. It is the same in all four conditions.

### Wessam Elhaddad: Value Iteration and the cross-method comparison

**Explain:**

- **The update.** Value Iteration sweeps every state with the Bellman optimality update:
  `V(s) ← max_a Σ p(s'|s,a) [r + γ V(s')]`. The value after the exit is 0.
- **Stopping and the policy.** Planning stops when the largest change is below θ = 10⁻⁶, then the policy picks
  the best action in every state.
- **Convergence.** The policy is optimal from sweep 8, and the change reaches exactly 0 at sweep 13. Moves are
  deterministic, so after k sweeps the values are exact for every route of k moves or fewer.
- **The seed only breaks ties.** All 5 seeds have the same values and the same score.
- **The comparison script.** `experiments/compare.py` computes:
  - 95% confidence intervals, the paired change from the original, and the ranking
  - the convergence and robustness plots
  - the failure groups
  - an exact check that evaluates each policy on each condition's model

**Likely questions:**

- *Why is Value Iteration the most robust?* It plans every state from the model, including states an agent
  never visits from the three training starts. Its policy is therefore good from any start cell.
- *Isn't that unfair?* It needs the full transition model, which the other two do not get. That is the
  trade-off: it is cheaper and stronger, but only because it is given the model.
- *Why does its score go up with new starts?* Some new start cells are closer to the exit (17.01 against 13.99).
- *Did you re-plan on the test conditions?* No. The bonus rules forbid it. Value Iteration plans on the original
  game only, and the frozen policy is evaluated everywhere else.
- *How was γ chosen?* The team fixed γ = 0.99 for all methods. A sweep showed every γ from 0.1 to 0.99 gives the
  same optimal policy. Only γ = 0 fails, because the planner then sees only the next reward.
- *Why the drop under slippery moves (−15.4)?* The game itself is harder: slips add steps and wall collisions,
  about 1.8 collisions per episode at −5 each.

### Fatemah Fathy: Q-Learning, README and report

**Explain:**

- **The update.** `Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]`, with α = 0.1. It is off-policy: it
  learns the greedy policy while exploring ε-greedily.
- **Exploration.** ε falls from 1.0 to 0.05, multiplied by 0.9993 per episode, and reaches 0.05 at about
  episode 4,280. Training runs 10,000 episodes per seed.
- **Terminal versus truncation.** At the exit the target has no future value. At the 100-step limit it still
  bootstraps, because the time-out is not part of the game.
- **Results.** It is optimal on the original game (13.99) and close to Value Iteration with slippery moves.

**Likely questions:**

- *Why does Q-Learning fail with new starts?* Training from three fixed starts never reaches the top-right
  pocket. 112–149 of its 224 rows were never updated and are still all 0. At export, `np.argmax` picks the first
  action, Up, so a robot starting at (0,5) walks into the top wall for 100 steps (return −600).
- *Why does its training curve stop at 12.4 instead of 14?* It still explores 5% of the time during training.
  Its greedy policy scores 14.0 in evaluation.
- *How would you fix the new-starts failure?* Optimistic initial values, random tie-breaking at export, or
  training from random starts. We did not try them, because training on a test condition breaks the bonus rules.
- *Q-Learning or SARSA, why Q-Learning?* It learns the greedy policy directly, which is what we export. SARSA
  would learn the value of the exploring policy instead.

### Nourhan Mostafa: REINFORCE

**Explain:**

- **The policy.** Each state has 4 action preferences, turned into probabilities with a softmax.
- **The update.** After each episode, compute the discounted return G from every step. Push the preferences of
  the taken action up when G beats a baseline: `θ(s,·) ← θ(s,·) + α A [onehot(a) − π(·|s)]`, with α = 0.01.
- **Variance reduction.** The baseline is the running average return seen in that state, and the advantages are
  normalised within each episode. Both reduce the variance of the updates.
- **The exported policy is stochastic.** It keeps sampling during evaluation.

**Likely questions:**

- *Why is REINFORCE about 3 points worse on the original game?* Its policy is still random in places. It takes
  13.0 steps on average instead of 11.0 and hits a wall about once in four episodes.
- *Has it converged?* Not fully. The training return still rises at 10,000 episodes. A larger learning rate or
  more episodes would probably help.
- *Why does it do better than Q-Learning with new starts?* In states it never learned, its policy is still
  uniform. A random walk sometimes finds the trained corridor, while Q-Learning's fixed Up never does (15.8%
  against 25.2% failures).
- *What changed in PR #16?* The first version restricted actions to shortest paths and added a +50 core bonus.
  Both were removed so that all three methods solve the same problem.
- *Why do the retrained policies differ slightly from the committed ones?* The retrained runs match the committed
  logs exactly for the first 4,659–6,662 episodes, then drift apart because of tiny floating-point differences
  between computers. The committed policies are the ones we evaluated.

## Part 4. Questions anyone can get

- **What is the MDP?** States are (row, col, core mask). There are 4 actions. Transitions are deterministic in
  the original game and 75% intended under slips. Rewards are as in Part 2. The episode ends at the exit, or is
  cut off at 100 steps.
- **Why is the core mask in the state?** A core pays only once. Without the mask, the reward for entering a core
  cell would depend on the past, so the problem would not be Markov.
- **Why does every agent collect exactly one core?** The core at (5,0) costs a 2-move detour and pays +5, a net
  gain of +3. Collecting all three needs 14 more moves and scores 9–11 instead of 13–15.
- **Why does the smaller core reward lower every score by exactly 2.5?** The policies are frozen, so they still
  collect exactly one core. Each core is now worth 2.5 less. The detour still pays (+0.5), so the route stays the
  best one.
- **Were the evaluation episodes used for training or tuning?** No. They come from evaluation seed 123789 only,
  and the policies were frozen at the end of training.
- **How do you show variability?** Mean ± SD across the 5 seeds, plus 95% t-intervals (t₄ = 2.776) and paired
  changes from the original (report Tables 6–9).
- **Which method is best?** Value Iteration: it is optimal, takes 0.009 s to train and never failed in 2,000
  episodes. Among the methods that do not need a model, Q-Learning is best on the original game, and REINFORCE is
  safer with new starts.
- **Does the ranking change?** Only with new starts: Q-Learning falls from tied first to last, and REINFORCE moves
  to second.
- **Two failure cases?**
  - Q-Learning at (0,5) pushes Up into the wall 100 times (−600).
  - Q-Learning at (1,4) oscillates up and down between two cells (−95).

  The report also explains two REINFORCE cases (5.6).
- **How did hyperparameters matter?** γ = 0 fails completely, and every γ from 0.1 to 0.99 gives the same
  policy. Q-Learning's zero starting values make untried actions look best. REINFORCE's small learning rate is
  why it is still improving at 10,000 episodes.
- **What would you do next?** Sweep α, ε and the training budgets with more seeds. Try optimistic starting values
  for Q-Learning. Use features shared between cells so learning carries over to unseen starts.

## Part 5. Weak points to be honest about

- **Team size.** The brief asks for five members and the team has four. Mention this if asked, and what the
  instructor agreed.
- **Only γ was swept.** The other hyperparameters were set once and not tuned.
- **REINFORCE is not fully converged at 10,000 episodes.**
- **The reward change only re-scores a frozen policy.** It cannot test adaptation.
- **AI tools.** Say honestly how you used them. The contribution log has a section for this.

## Part 6. Live demo plan (about 2 minutes)

1. Run `python main.py`. Under **Manual Play**, show the map, a wall bump and a core pickup.
2. Under **Agent Comparison**, original condition: all three agents reach the exit, and REINFORCE takes a longer
   route.
3. Switch the condition to **different starts** and click **Seed** until it shows 3. All three start at (1,5), in
   the top-right pocket. Value Iteration exits (score 18), Q-Learning keeps walking into a wall (−580), and
   REINFORCE wanders until time runs out (−245). Seeds 2 and 4 show the same thing.
4. Under **Training Progress**, show the learning curves.
5. As a backup, play `docs/demo.gif`, which records steps 2 and 3, and show report Figures 3 and 4.
