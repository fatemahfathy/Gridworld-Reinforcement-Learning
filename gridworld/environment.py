"""Tabular Gridworld dynamics shared by the simulator and planning model."""
from collections import defaultdict
from pathlib import Path
from random import Random
from typing import NamedTuple

import numpy as np

from .configuration import Config, read_config

# Actions 0-3 are up, down, left, right; DELTAS gives the (row, column) change of each.
ACTIONS = (0, 1, 2, 3)
DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
# A state is (row, column, remaining_mask): bit i of the mask is set while core i is uncollected.
State = tuple[int, int, int]


class Transition(NamedTuple):
    """One possible outcome of an action, as returned by the planning model."""
    probability: float
    next_state: State
    reward: float
    terminated: bool


class Gridworld:
    """The game: reset()/step() for sampled episodes, get_transitions() for the exact model."""

    def __init__(self, config: str | Path | Config = "original"):
        self._renderer = None
        self._rng = Random()
        self.load_config(config)

    def load_config(self, config: str | Path | Config) -> None:
        """Load a scenario (original or a test variant), validate it and rebuild the state catalog."""
        settings = read_config(config)
        if settings.size < 2 or settings.max_steps < 1:
            raise ValueError("Grid size and episode limit must be positive.")
        if settings.start_distribution not in ("predefined", "uniform"):
            raise ValueError("Unknown start distribution.")
        if not 0 <= settings.intended_probability <= 1:
            raise ValueError("The intended action probability must be between 0 and 1.")
        marked = (*settings.walls, *settings.collectibles, *settings.starts, settings.goal)
        if len(set(marked)) != len(marked) or any(
            not all(0 <= value < settings.size for value in cell) for cell in marked
        ):
            raise ValueError("Map markers must occupy distinct in-bounds cells.")
        if not settings.start_cells():
            raise ValueError("The configuration requires at least one start.")
        self.config = settings
        self._walls = frozenset(settings.walls)
        # Core i owns bit i of the mask; full_mask (7 for three cores) means none collected yet.
        self._core_bits = {cell: 1 << index for index, cell in enumerate(settings.collectibles)}
        self.full_mask = (1 << len(self._core_bits)) - 1
        self.grid = np.zeros((settings.size, settings.size), dtype=np.uint8)
        for cell, tile in [(p, 1) for p in settings.walls] + [(p, 2) for p in settings.collectibles] + [(settings.goal, 3)]:
            self.grid[cell] = tile
        self.grid.setflags(write=False)
        # The state catalog: every open cell combined with every mask, ordered by row, column, mask.
        # Some combinations are unreachable, but keeping them gives every agent the same table rows.
        self._states = tuple((r, c, mask)
                             for r in range(settings.size) for c in range(settings.size)
                             if (r, c) not in self._walls
                             for mask in range(self.full_mask + 1))
        self._state_ids = {state: index for index, state in enumerate(self._states)}
        self.reset()

    def reset(self, seed: int | None = None) -> State:
        """Start an episode at a start cell (seeded for reproducibility) with every core uncollected."""
        if seed is not None:
            self._rng.seed(seed)
        r, c = self._rng.choice(self.config.start_cells())
        self.state = (r, c, self.full_mask)
        self.steps = 0
        self.total_reward = 0.0
        self.terminated = False
        self.truncated = False
        return self.state

    def get_states(self) -> tuple[State, ...]:
        return self._states

    def get_state_id(self, state: State) -> int:
        return self._state_ids[state]

    def get_actions(self) -> tuple[int, ...]:
        return ACTIONS

    def _destination(self, state: State, action: int) -> tuple[int, int]:
        dr, dc = DELTAS[action]
        return state[0] + dr, state[1] + dc

    def _can_enter(self, cell: tuple[int, int]) -> bool:
        return all(0 <= x < self.config.size for x in cell) and cell not in self._walls

    def get_valid_actions(self, state: State) -> tuple[int, ...]:
        self.get_state_id(state)
        if state[:2] == self.config.goal:
            return ()
        return tuple(a for a in ACTIONS if self._can_enter(self._destination(state, a)))

    def _outcome(self, state: State, executed: int) -> tuple[State, float, bool, bool]:
        """Apply one executed move: return next state, reward, terminated and collision."""
        reward = self.config.step_penalty  # every step costs the step penalty
        destination = self._destination(state, executed)
        if not self._can_enter(destination):
            # Wall or border: stay in place and add the collision penalty.
            return state, reward + self.config.collision_penalty, False, True
        mask = state[2]
        bit = self._core_bits.get(destination, 0)
        if mask & bit:
            # First visit to an uncollected core: clear its bit and add the core reward.
            mask ^= bit
            reward += self.config.collectible_reward
        terminated = destination == self.config.goal  # reaching the exit ends the episode
        if terminated:
            reward += self.config.goal_reward
        return (*destination, mask), reward, terminated, False

    def _action_weights(self, action: int) -> tuple[float, ...]:
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or action not in ACTIONS:
            raise ValueError("Action must be an integer from 0 to 3.")
        # The intended direction happens with intended_probability (1.0 in the original game);
        # the remaining probability is split evenly over the other three directions (slips).
        intended = self.config.intended_probability
        return tuple(intended if a == action else (1 - intended) / 3 for a in ACTIONS)

    def get_transitions(self, state: State, action: int) -> tuple[Transition, ...]:
        """The exact model p(s', r | s, a) used by Value Iteration."""
        self.get_state_id(state)
        weights = self._action_weights(action)
        if state[:2] == self.config.goal:
            # The exit is absorbing: no further reward, and the episode is over.
            return (Transition(1.0, state, 0.0, True),)
        # Enumerate every executed direction and merge directions that lead to the same outcome.
        outcomes = defaultdict(float)
        for executed, probability in zip(ACTIONS, weights):
            if probability:
                next_state, reward, terminated, _ = self._outcome(state, executed)
                outcomes[next_state, reward, terminated] += probability
        return tuple(Transition(prob, next_state, reward, terminal)
                     for (next_state, reward, terminal), prob in outcomes.items())

    def step(self, action: int) -> tuple[State, float, bool, bool, dict]:
        """Take one action; return (next_state, reward, terminated, truncated, info)."""
        if self.terminated or self.truncated:
            raise RuntimeError("Call reset() before starting another episode.")
        weights = self._action_weights(action)
        # Sample the executed direction (deterministic when the intended probability is 1).
        executed = int(action) if weights[action] == 1 else self._rng.choices(ACTIONS, weights)[0]
        previous_mask = self.state[2]
        self.state, reward, self.terminated, collision = self._outcome(self.state, executed)
        self.steps += 1
        self.total_reward += reward
        # The step limit is an external truncation, not a terminal state of the MDP.
        self.truncated = self.steps >= self.config.max_steps and not self.terminated
        info = {"intended_action": int(action), "executed_action": executed,
                "collision": collision, "collected": previous_mask != self.state[2]}
        return self.state, reward, self.terminated, self.truncated, info

    def get_episode_statistics(self) -> dict:
        return {"steps": self.steps, "return": self.total_reward,
                "remaining_collectibles": self.state[2].bit_count(),
                "success": self.terminated, "truncated": self.truncated}

    def render(self):
        if self._renderer is None:
            from .renderer import StandaloneRenderer
            self._renderer = StandaloneRenderer()
        return self._renderer.draw(self)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
