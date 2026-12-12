# Teammate integration

Use this import from the project directory. All training, hyperparameter
selection and policy export use the original configuration.

```python
from gridworld import Gridworld
from gridworld.policies import Policy, policy_path, record_progress

env = Gridworld("original")
states = env.get_states()
actions = env.get_actions()
state = env.reset(seed=0)
index = env.get_state_id(state)
next_state, reward, terminated, truncated, info = env.step(1)
```

## Value Iteration

Place the implementation under `agents/value_iteration`. Iterate over
`states`, inspect `env.get_transitions(state, action)`, and compute each
Bellman target by summing probability times reward plus discounted downstream
value. Use zero downstream value for a true terminal. Skip goal updates or
keep their values zero. Use a max Bellman residual as the convergence
quantity, and document that model sweeps have a different unit from sampled
episodes. Log the residual with `metric_name="bellman_residual"`, or log
periodic rollouts from the current policy with `metric_name="episode_return"`.

A deterministic implementation can repeat the same training result across
five runs. Record the five runs and the role of seeds in any tie-breaking,
initialization or rollout measurement. Report identical policies if they
occur.

## Q-Learning

Place training under `agents/q_learning`. Use `get_state_id` to index Q
rows and the four integer actions to index columns. Start a new episode after
either episode flag. For the underlying time-limit-free MDP target, bootstrap
on an external truncation and use zero bootstrap on true termination. Export
your frozen greedy actions as an integer vector indexed by state ID.

## REINFORCE

The implementation is in `agents/reinforce/train.py`. It samples from a
tabular softmax policy, computes discounted Monte Carlo returns through the
episode cap, and updates policy logits with a running state-value baseline.
It uses a training-only core pickup bonus and a shortest-path action mask to
prioritize collecting all cores before the exit; exported probabilities are
masked the same way. Logs record the environment score, success, cores
collected and elapsed time. The finite cap has no bootstrap, so this remains
a finite-rollout approximation. Train seeds 0–4 with:

```powershell
python -m agents.reinforce.train --seeds 0 1 2 3 4 --episodes 10000
```

The frozen probability tables are saved under `policies/reinforce` and can be
loaded by Agent Playback and evaluation.

## Export and verify

After your trainer produces `table`, use the algorithm name assigned above.
For reproducibility, record training seeds and any method-specific RNG seeds.

```python
seed = 0
algorithm = "q_learning"
# table is the output of your trainer, shaped (224,) or (224, 4).
Policy(env, table).save(policy_path(algorithm, seed))
frozen_policy = Policy.load(env, policy_path(algorithm, seed))
```

Save one file per seed. Use seeds 0–4 for the default GUI and evaluator.
Every stochastic row must sum to 1. The file records exact state and action
ordering, including rows for terminal and unreachable catalog entries.

During training, append a progress point with the running elapsed time.
Use a fresh log per experiment and a consistent metric within each log.

```python
record_progress(algorithm, seed, iteration, metric, elapsed_seconds)
```

Training Progress refreshes current log files once per second. Agent Playback
and Agent Comparison load frozen tables from the workspace paths, and
Restart reloads them. Run `python evaluate.py` once all policies arrive. For
the written report, use held-out episodes and record differences in training
budgets, discount factors, convergence criteria and the meaning of seeds.
