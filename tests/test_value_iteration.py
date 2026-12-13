"""Tests for the Value Iteration planner (issue #6)."""
import contextlib
import csv
import io
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from agents.value_iteration import ValueIterationAgent, main
from gridworld import Gridworld
from gridworld.configuration import read_config
from gridworld.policies import Policy

GAMMA = 0.95


def bellman_target(agent, env, state):
    """max_a sum p * (r + gamma * V(s') * (1 - done)), computed straight from get_transitions()."""
    return max(sum(p * (r + (0.0 if done else agent.gamma * agent.value(nxt)))
                   for p, nxt, r, done in env.get_transitions(state, action))
               for action in env.get_actions())


def start_states(env):
    return [(*cell, env.full_mask) for cell in env.config.start_cells()]


class ValueIterationTests(unittest.TestCase):
    def test_converges_to_the_bellman_optimality_fixed_point(self):
        env = Gridworld("original")
        agent = ValueIterationAgent(env, gamma=GAMMA, theta=1e-6)
        result = agent.train()
        self.assertTrue(result.converged)
        self.assertLess(result.final_residual, 1e-6)
        self.assertEqual(result.iterations, len(result.residuals))
        for state in env.get_states():
            self.assertAlmostEqual(agent.value(state), bellman_target(agent, env, state), places=6)
            if state[:2] == env.config.goal:
                self.assertEqual(agent.value(state), 0.0)

    def test_values_match_a_hand_computed_corridor(self):
        # 3x3 room, no walls or items, goal in the far corner: the best route takes 4 moves.
        tiny = replace(read_config("original"), size=3, walls=(), collectibles=(), starts=((0, 0),),
                       goal=(2, 2), start_distribution="predefined")
        env = Gridworld(tiny)
        agent = ValueIterationAgent(env, gamma=GAMMA)
        agent.train()
        step, goal = tiny.step_penalty, tiny.goal_reward
        self.assertAlmostEqual(agent.value((2, 1, 0)), step + goal)
        self.assertAlmostEqual(agent.value((1, 1, 0)), step + GAMMA * (step + goal))
        self.assertAlmostEqual(agent.value((0, 0, 0)), step * (1 + GAMMA + GAMMA ** 2) + GAMMA ** 3 * (step + goal))
        self.assertEqual(set(agent.tied_actions((0, 0, 0))), {1, 3})  # down and right are equally good

    def test_greedy_policy_reaches_the_goal_from_every_start(self):
        env = Gridworld("original")
        agent = ValueIterationAgent(env, gamma=GAMMA)
        agent.train()
        start_ids = [env.get_state_id(s) for s in start_states(env)]
        for start, start_id in zip(start_states(env), start_ids):
            env.reset(0)
            env.state = state = start
            done = False
            while not done:
                state, _, terminated, truncated, _ = env.step(agent.select_action(state))
                done = terminated or truncated
            stats = env.get_episode_statistics()
            self.assertTrue(stats["success"])
            # The exact model-based return agrees with the simulated episode.
            self.assertAlmostEqual(agent.policy_return(agent.policy, [start_id], env.config.max_steps),
                                   stats["return"])

    def test_seed_only_breaks_ties_between_equally_good_actions(self):
        env = Gridworld("original")
        agents = [ValueIterationAgent(env, gamma=GAMMA, seed=seed) for seed in range(5)]
        for agent in agents:
            agent.train()
        for agent in agents[1:]:
            np.testing.assert_array_equal(agent.values, agents[0].values)
        for state in env.get_states():
            tied = agents[0].tied_actions(state)
            for agent in agents:
                self.assertIn(agent.select_action(state), tied)

    def test_first_tie_break_ignores_the_seed(self):
        env = Gridworld("original")
        a = ValueIterationAgent(env, tie_break="first", seed=0)
        b = ValueIterationAgent(env, tie_break="first", seed=99)
        a.train()
        b.train()
        np.testing.assert_array_equal(a.policy, b.policy)

    def test_handles_stochastic_transitions(self):
        # The planner is general; this variant is a test fixture here, never a planning target in the bonus.
        env = Gridworld("transition_change")
        agent = ValueIterationAgent(env, gamma=GAMMA, theta=1e-8)
        result = agent.train()
        self.assertTrue(result.converged)
        self.assertGreater(result.iterations, 20)
        for state in env.get_states():
            self.assertAlmostEqual(agent.value(state), bellman_target(agent, env, state), places=6)

    def test_planning_uses_only_the_model(self):
        env = Gridworld("original")
        agent = ValueIterationAgent(env)
        with patch.object(env, "step", side_effect=AssertionError("step() called")), \
                patch.object(env, "reset", side_effect=AssertionError("reset() called")):
            agent.train()

    def test_progress_callback_and_return_curve(self):
        env = Gridworld("original")
        agent = ValueIterationAgent(env, gamma=GAMMA)
        calls = []
        result = agent.train(lambda *args: calls.append(args), track_starts=start_states(env),
                             horizon=env.config.max_steps)
        self.assertEqual([c[0] for c in calls], list(range(1, result.iterations + 1)))
        self.assertEqual([c[1] for c in calls], result.residuals)
        self.assertEqual(len(result.greedy_returns), result.iterations)
        start_ids = [env.get_state_id(s) for s in start_states(env)]
        self.assertAlmostEqual(result.greedy_returns[-1],
                               agent.policy_return(agent.policy, start_ids, env.config.max_steps))

    def test_iteration_cap_reports_non_convergence(self):
        env = Gridworld("original")
        agent = ValueIterationAgent(env, max_iterations=2)
        with contextlib.redirect_stderr(io.StringIO()) as warning:
            result = agent.train()
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 2)
        self.assertIn("stopped after 2 iterations", warning.getvalue())

    def test_policy_export_round_trip(self):
        env = Gridworld("original")
        agent = ValueIterationAgent(env, seed=3)
        agent.train()
        with TemporaryDirectory() as directory:
            path = agent.save_policy(Path(directory) / "seed_3.json")
            Policy.load(env, path)  # the team loader accepts it
            frozen = ValueIterationAgent(Gridworld("starting_states"), seed=3)
            frozen.load_policy(path)  # same state catalog in every variant
            np.testing.assert_array_equal(frozen.policy, agent.policy)
            stochastic = Path(directory) / "stochastic.json"
            Policy(env, np.full((len(env.get_states()), 4), 0.25)).save(stochastic)
            with self.assertRaises(ValueError):
                frozen.load_policy(stochastic)

    def test_rejects_invalid_settings(self):
        env = Gridworld("original")
        for kwargs in ({"gamma": 1.0}, {"gamma": -0.1}, {"theta": 0}, {"max_iterations": 0},
                       {"tie_break": "last"}):
            with self.assertRaises(ValueError):
                ValueIterationAgent(env, **kwargs)
        with self.assertRaises(RuntimeError):
            ValueIterationAgent(env).select_action(env.reset(0))

    def test_command_line_run(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["--no-save", "--no-plot", "--seeds", "0", "1", "--eval-episodes", "5",
                             "--sensitivity-gammas", "0.9", "--out", str(out)])
            self.assertEqual(code, 0)
            with (out / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["seed"] for row in rows], ["0", "1"])
            self.assertTrue(all(row["converged"] == "True" for row in rows))
            record = json.loads((out / "seed_0.json").read_text())
            self.assertEqual(record["environment"], "original")
            self.assertEqual(len(record["residuals"]), record["iterations"])
            self.assertTrue((out / "gamma_sensitivity.csv").is_file())


if __name__ == "__main__":
    unittest.main()
