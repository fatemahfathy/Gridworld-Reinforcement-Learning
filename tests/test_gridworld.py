from collections import Counter, deque
from dataclasses import fields
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from gridworld import Gridworld
from gridworld.configuration import VARIANTS, read_config
from gridworld.policies import Policy


class EnvironmentTests(unittest.TestCase):
    def test_wall_boundary_and_valid_move(self):
        env = Gridworld()
        env.state = (0, 0, 7)
        self.assertEqual(env.get_valid_actions(env.state), (1,))
        self.assertEqual(env.step(0)[:2], ((0, 0, 7), -6))
        self.assertTrue(env.step(3)[4]["collision"])
        self.assertEqual(env.step(1)[:2], ((1, 0, 7), -1))
        before = env.get_episode_statistics()
        for action in (-1, 4, True, 1.0):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.get_episode_statistics(), before)

    def test_core_and_goal_rewards(self):
        env = Gridworld()
        env.state = (0, 3, 7)
        self.assertEqual(env.step(3)[:2], ((0, 4, 6), 4))
        env.step(2)
        self.assertEqual(env.step(3)[:2], ((0, 4, 6), -1))
        env.state = (5, 4, 6)
        self.assertEqual(env.step(3)[:4], ((5, 5, 6), 19, True, False))
        with self.assertRaises(RuntimeError):
            env.step(0)
        self.assertEqual(env.get_transitions(env.state, 0), ((1, env.state, 0, True),))

    def test_truncation_and_final_step_goal(self):
        env = Gridworld()
        env.state = (0, 0, 7)
        for _ in range(99):
            self.assertFalse(env.step(0)[3])
        self.assertEqual(env.step(0)[2:4], (False, True))
        env.reset(0)
        env.state = (5, 4, 7)
        env.steps = 99
        self.assertEqual(env.step(3)[2:4], (True, False))

    def test_catalog_and_variant_isolation(self):
        original = read_config()
        env = Gridworld()
        states = env.get_states()
        self.assertEqual(len(states), 224)
        self.assertEqual(tuple(map(env.get_state_id, states)), tuple(range(224)))
        self.assertEqual(env.grid.shape, (6, 6))
        for variant, expected in zip(VARIANTS[1:], ("start_distribution", "intended_probability", "collectible_reward")):
            changes = {f.name for f in fields(original)
                       if getattr(original, f.name) != getattr(read_config(variant), f.name)}
            self.assertEqual(changes, {expected})
            self.assertEqual(Gridworld(variant).get_states(), states)
        uniform = Gridworld("starting_states")
        starts = {uniform.reset(seed)[:2] for seed in range(500)}
        valid = set(original.start_cells()) | {s[:2] for s in states} - {
            *original.collectibles, original.goal}
        self.assertEqual(starts, valid)
        self.assertEqual(len(starts), 24)
        self.assertEqual({env.reset(seed)[:2] for seed in range(50)}, set(original.starts))

    def test_deterministic_transition_agrees_with_simulation(self):
        env = Gridworld()
        for state in env.get_states():
            if state[:2] == env.config.goal:
                continue
            for action in env.get_actions():
                env.reset(123)
                env.state = state
                next_state, reward, terminated, _, _ = env.step(action)
                self.assertEqual(env.get_transitions(state, action), ((1, next_state, reward, terminated),))

    def test_slip_probabilities_and_sampling(self):
        env = Gridworld("transition_change")
        state = (4, 1, 7)
        model = {(t.next_state, t.reward, t.terminated): t.probability
                 for t in env.get_transitions(state, 0)}
        self.assertAlmostEqual(sum(model.values()), 1)
        self.assertEqual(model[(3, 1, 7), -1, False], .75)
        env.reset(349)
        observed = Counter()
        for _ in range(5000):
            env.state = state
            env.steps = 0
            env.total_reward = 0
            observed[env.step(0)[:3]] += 1
        self.assertEqual(set(observed), set(model))
        for outcome, count in observed.items():
            self.assertAlmostEqual(count / 5000, model[outcome], delta=.025)
        self.assertEqual(len(env.get_transitions((0, 0, 7), 1)), 2)

    def test_reproducibility(self):
        def rollout(seed):
            env = Gridworld("transition_change")
            sequence = [env.reset(seed)]
            for action in [0, 1, 2, 3] * 4:
                sequence.append(env.step(action))
                if env.terminated:
                    break
            return sequence
        self.assertEqual(rollout(18), rollout(18))

    def test_route_tradeoff(self):
        env = Gridworld()
        for start, expected in zip(env.config.starts, (10, 9, 8)):
            queue = deque([((*start, 7), 0)])
            visited = set()
            goal_distances = {}
            while queue:
                state, distance = queue.popleft()
                if state in visited:
                    continue
                visited.add(state)
                if state[:2] == env.config.goal:
                    goal_distances[state[2]] = distance
                    continue
                queue.extend((env.get_transitions(state, action)[0].next_state, distance+1)
                             for action in env.get_valid_actions(state))
            self.assertEqual(goal_distances[7], expected)
            self.assertEqual(goal_distances[0], expected + 16)


class PolicyTests(unittest.TestCase):
    def test_round_trip_and_probabilities(self):
        env = Gridworld()
        variants = [Gridworld(variant) for variant in VARIANTS]
        count = len(env.get_states())
        rng = Random(7)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            for table, action in ((np.full(count, 2), 2), (np.tile([0, 0, 0, 1], (count, 1)), 3)):
                Policy(env, table).save(path)
                for variant in variants:
                    loaded = Policy.load(variant, path)
                    self.assertEqual(loaded.action(variant.state, rng), action)
        with self.assertRaises(ValueError):
            Policy(env, np.zeros((count, 4)))


if __name__ == "__main__":
    unittest.main()
