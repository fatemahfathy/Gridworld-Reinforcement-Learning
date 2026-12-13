"""Tests for REINFORCE action sampling and reward handling."""
import unittest
from unittest.mock import patch

import numpy as np

from agents.reinforce.train import train


class OneStepGridworld:
    """Tiny environment that finishes after one collected-reward transition."""

    state = (0, 0, 0)

    def __init__(self, _variant):
        pass

    def get_states(self):
        return (self.state,)

    def get_actions(self):
        return (0, 1, 2, 3)

    def reset(self, seed=None):
        return self.state

    def get_state_id(self, _state):
        return 0

    def step(self, action):
        self.action = action
        return self.state, 1.0, True, False, {"collected": True}

    def get_episode_statistics(self):
        return {"return": 1.0, "success": True, "steps": 1}


class FixedRandom:
    def __init__(self, _seed):
        self.weights = None

    def getrandbits(self, _bits):
        return 0

    def choices(self, actions, weights):
        self.weights = tuple(weights)
        return [actions[0]]


class ReinforceTests(unittest.TestCase):
    def setUp(self):
        self.rng = FixedRandom(0)
        patchers = (
            patch("agents.reinforce.train.Gridworld", OneStepGridworld),
            patch("agents.reinforce.train.Random", return_value=self.rng),
            patch("agents.reinforce.train.record_progress"),
            patch("agents.reinforce.train.Policy.save"),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_samples_from_the_full_policy_distribution(self):
        probabilities, _ = train(seed=0, episodes=1, log=False)

        self.assertEqual(self.rng.weights, (0.25, 0.25, 0.25, 0.25))
        self.assertEqual(probabilities.shape, (1, 4))
        self.assertTrue((probabilities > 0).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_policy_update_uses_only_environment_reward(self):
        learning_rate = 0.1
        probabilities, _ = train(seed=0, episodes=1, learning_rate=learning_rate,
                                  gamma=0.99, log=False)
        expected_logits = np.full(4, -learning_rate / 4)
        expected_logits[0] += learning_rate
        expected = np.exp(expected_logits - expected_logits.max())
        expected /= expected.sum()

        np.testing.assert_allclose(probabilities[0], expected)


if __name__ == "__main__":
    unittest.main()
