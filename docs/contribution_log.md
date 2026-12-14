# Contribution log

This log is the evidence for Section 7 of the report. Every entry can be checked on GitHub (issues and pull
requests) or in the repository's history with `git show <commit>`. The git author name does not always match the
member: Wessam's commits are authored "Claude" and commit `87536d5` is authored "unknown". The notes under each
member explain this, and the pull request that carries each commit shows who opened it.

The team has four members. The brief asks for five; the instructor knows the team is four.

## Summary

| Member | GitHub | Issues owned | Pull requests | Main files |
| --- | --- | --- | --- | --- |
| Mostafa Waleed | kassabbb1 | #1, #3, #4, #5, #9; shares #10 | #12 (merged); approved #15; merged #18 | `gridworld/`, `configs/`, `evaluate.py`, `main.py`, `examples/check_integration.py`, `GRIDWORLD.md`, `docs/design.md`, `docs/integration.md`, `docs/test-report.md`, `tests/test_gridworld.py`, `tests/test_evaluation.py`, `tests/test_app.py` |
| Wessam Elhaddad | WessamElhaddad | #6; shares #10 | #13 and #18 (merged); #19 (open) | `agents/value_iteration.py`, `tests/test_value_iteration.py`, `docs/value_iteration.md`, `results/value_iteration/`, `experiments/compare.py`, `tests/test_compare.py`, `results/comparison/`, this log, the report sections listed below |
| Fatemah Fathy | fatemahfathy | #2, #7, #11; shares #10 | #15 and #17 (merged); merged #12, #13, #15, #16, #17 | Repository setup, `requirements.txt`, package `__init__.py` files, `agents/q_learning.py`, `tests/test_q_learning.py`, `README.md`, `docs/report.md`, Q-Learning policies and logs, `results/robustness/` |
| Nourhan Mostafa | NorhannMostafaa1 | #8; shares #10 | #14 and #16 (merged) | `agents/reinforce/`, `tests/test_reinforce.py`, REINFORCE policies and logs, the REINFORCE training chart in `gridworld/renderer.py` |

## Pull requests

| PR | Title | Author | Merged by | Merged |
| --- | --- | --- | --- | --- |
| #12 | Implement the Gridworld environment and robustness variants | kassabbb1 | fatemahfathy | 2026-12-13 |
| #13 | Implement Value Iteration and export the five frozen policies | WessamElhaddad | fatemahfathy | 2026-12-13 |
| #14 | Implement REINFORCE training and progress logs | NorhannMostafaa1 | NorhannMostafaa1 | 2026-12-13 |
| #15 | Implement Q-Learning Agent (approved by kassabbb1) | fatemahfathy | fatemahfathy | 2026-12-13 |
| #16 | Fix REINFORCE training fairness and progress chart | NorhannMostafaa1 | fatemahfathy | 2026-12-13 |
| #17 | Add Q-Learning outputs, evaluation results and report | fatemahfathy | fatemahfathy | 2026-12-13 |
| #18 | Complete the agent comparison and the report | WessamElhaddad | kassabbb1 | 2026-12-14 |
| #19 | Fix every issue from the final audit against the brief | WessamElhaddad | (open) | — |

## Commits by member

Merge commits are not listed. The dates are commit dates.

### Mostafa Waleed (kassabbb1): environment, interface, variants, evaluator

| Commit | Date | Message |
| --- | --- | --- |
| `11c04af` | 2026-12-12 | Add Gridworld launch and evaluation entry points |
| `7b5cd8b` | 2026-12-12 | Add Gridworld package entry point |
| `9df08f5` | 2026-12-12 | Add Gridworld dynamics, policy IO, and Pygame visualization |
| `efd5f15` | 2026-12-12 | Add the original 6-by-6 Gridworld scenario |
| `65b8879` | 2026-12-12 | Add all three held-out robustness variants |
| `2b87fd8` | 2026-12-12 | Add the teammate integration smoke example |
| `7e902be` | 2026-12-12 | Add frozen-policy evaluation tests |
| `34ab6c0` | 2026-12-12 | Add environment and Pygame integration tests |
| `bb017c4` | 2026-12-12 | Record the Windows environment and evaluation test results |
| `50db50f` | 2026-12-12 | Add the approved design and teammate integration guides |

### Wessam Elhaddad (WessamElhaddad): Value Iteration, comparison

The git author on these commits is "Claude" (see *Use of AI tools* below). They were pushed from Wessam's
branches, `wessam/value-iteration` and `wessam/comparison-and-report`.

| Commit | Date | Message |
| --- | --- | --- |
| `b0b7f00` | 2026-12-12 | Add Value Iteration planner with policy export (#6) |
| `e6a7301` | 2026-12-12 | Add Value Iteration tests |
| `aee452f` | 2026-12-12 | Add Value Iteration results, training logs and report notes |
| `5d7f738` | 2026-12-12 | Isolate the GUI missing-policy test from the workspace |
| `52ac8ab` | 2026-12-12 | Export the five frozen Value Iteration policies (seeds 0-4) |
| `73f60d7` | 2026-12-12 | Plan Value Iteration with gamma 0.99 to match Q-Learning and REINFORCE |
| `6017ae2` | 2026-12-13 | Add the cross-method comparison tables, figures and failure analysis |
| `e5f41a1` | 2026-12-13 | Cross-check the sampled evaluation with exact model-based values |
| `8ed3837` | 2026-12-13 | Regenerate the comparison tables from the training logs in #17 |
| `3996a76` | 2026-12-13 | Complete the report and add the team contribution log |
| `737e3a5` | 2026-12-13 | Record PR #17 as merged in the contribution log |
| `5bfdfda` | 2026-12-13 | Number and caption every figure and table in the report |
| `2351602` | 2026-12-13 | Check the project against every item of the brief and close the gaps |
| `c54ec5e` | 2026-12-13 | Add a discussion guide so every member can explain the project |
| `9ed2fd6` | 2026-12-13 | Add a recorded demo of the three agents playing |
| `c4e020f` | 2026-12-13 | Add the team presentation |
| `eda8318` | 2026-12-13 | Remove the discussion guide from the repository |
| `d389c41` | 2026-12-13 | Record the presentation commit in the contribution log |
| `59751c6` | 2026-12-14 | Record the PR #18 merge and the team-size answer |
| `13e2850` | 2026-12-14 | Fix every issue found in the final audit against the brief (PR #19) |

The last commit, which adds this row, is not listed: a commit cannot record its own hash.

Report sections from this work:

- 2.1–2.3: map, MDP details and assumptions, test conditions
- 3.1 equations, 3.4, and section 4
- 5.1 additions, 5.3–5.8
- 6.2 and 6.4–6.6, the extra limitations in 6.3, section 7
- additions to section 8

Where a section is listed for both Fatemah and Wessam, Fatemah wrote the first version and Wessam rewrote or
extended it in PR #18.

Comments added to teammates' files, with no change to behaviour (brief item 2.4 asks for comments on the
environment, the algorithm updates and the training and evaluation process). The owners should check them:

- `gridworld/environment.py`, `gridworld/configuration.py` and `gridworld/policies.py` (Mostafa Waleed)
- `evaluate.py` (Mostafa Waleed)
- `agents/q_learning.py` (Fatemah Fathy)
- `agents/reinforce/train.py` (Nourhan Mostafa)

Small fixes to teammates' files after the final audit, in PR #19. They change no
result. The owners should check them:

- `agents/q_learning.py` (Fatemah Fathy): each run now starts a fresh training log. Before, a re-run appended to
  the old log, which doubled it and broke `python -m experiments.compare`. The saved training summary now stores
  a relative policy path, like the committed files.
- `agents/reinforce/train.py` (Nourhan Mostafa): `train()` no longer writes the policy file; `main()` saves it.
  A call from code can therefore no longer overwrite a committed policy.
- `evaluate.py` (Mostafa Waleed): the default output folder is now found from the script's location, so the
  comparison script finds it from any working directory.
- `gridworld/renderer.py` (Mostafa Waleed): the app's condition button uses the report's names (Different starts,
  Movement dynamics, Reward schedule).

### Fatemah Fathy (fatemahfathy): setup, Q-Learning, README, report

| Commit | Date | Message |
| --- | --- | --- |
| `14ddb96` | 2026-12-12 | Initial commit |
| `00384f8` | 2026-12-12 | Add files via upload (README) |
| `0e73f71`, `45439cb`, `b97ad60`, `b33f43f` | 2026-12-12 | Create `__init__.py` (package skeleton) |
| `f025bb7` | 2026-12-12 | Add initial dependencies to requirements.txt |
| `8d3476c` | 2026-12-12 | Revise project structure and team details in README |
| `85f4fce` | 2026-12-12 | Add files via upload (`agents/q_learning.py`) |
| `81dbc34` | 2026-12-13 | Add files via upload (README) |
| `12c8da2` | 2026-12-13 | Add files via upload (`tests/test_q_learning.py`) |
| `f838712` | 2026-12-13 | Add files via upload (`docs/report.md`, first draft) |
| `0cbd78e` | 2026-12-13 | Add setup method to QLearningTests |
| `930b898` | 2026-12-13 | Delete APPLYING.md |
| `87536d5` | 2026-12-13 | Add Q-Learning outputs, evaluation results and report (PR #17) |

The git author on `87536d5` is "unknown", a placeholder name in that computer's git settings. The commit came in
through Fatemah's PR #17.

Report sections: the first draft and the PR #17 version of sections 1–5.2, 6.1, 6.3 (first paragraph) and 8.

### Nourhan Mostafa (NorhannMostafaa1): REINFORCE

| Commit | Date | Message |
| --- | --- | --- |
| `1268bb0` | 2026-12-12 | Implement REINFORCE training and progress logs |
| `2482b2d` | 2026-12-13 | Fix REINFORCE training fairness and progress chart |

## Shared work: comparison (#10)

Issue #10 is assigned to all four members. The evaluator (`evaluate.py`) is Mostafa's, and the evaluation run in
PR #17 is Fatemah's. The comparison script, the confidence intervals, the exact cross-check and the failure
analysis are Wessam's. Each method owner supplied the five frozen policies that the comparison uses.

## Use of AI tools

- **Wessam.** The Value Iteration code, its tests and documentation, the comparison script and the added report
  sections were written with the AI coding assistant Claude Code, under Wessam's direction and review. This is why
  those commits are authored "Claude".
