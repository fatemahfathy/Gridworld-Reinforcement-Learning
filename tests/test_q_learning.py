"""Tests for the Q-Learning implementation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from agents.q_learning import train
from gridworld import Gridworld
from gridworld.policies import Policy


class QLearningTests(unittest.TestCase):
    def setUp(self):
        # Keep test runs out of the real training logs.
        patcher = patch("agents.q_learning.record_progress")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_training_returns_finite_q_table_and_metrics(self):
        env = Gridworld("original")
        q_table, history = train(env, episodes=20, seed=7, log_every=10)
        self.assertEqual(q_table.shape, (len(env.get_states()), len(env.get_actions())))
        self.assertTrue(np.isfinite(q_table).all())
        self.assertEqual(len(history), 2)
        self.assertGreaterEqual(history[-1]["success_rate"], 0.0)
        self.assertLessEqual(history[-1]["success_rate"], 1.0)

    def test_greedy_policy_can_be_saved_and_loaded(self):
        env = Gridworld("original")
        q_table, _ = train(env, episodes=5, seed=3, log_every=5)
        policy = Policy(env, np.argmax(q_table, axis=1).astype(np.int64))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            policy.save(path)
            loaded = Policy.load(env, path)
            state = env.reset(seed=11)
            from random import Random
            self.assertIn(loaded.action(state, Random(1)), env.get_actions())

    def test_invalid_hyperparameters_are_rejected(self):
        env = Gridworld("original")
        with self.assertRaises(ValueError):
            train(env, episodes=0)
        with self.assertRaises(ValueError):
            train(env, alpha=0)


if __name__ == "__main__":
    unittest.main()
