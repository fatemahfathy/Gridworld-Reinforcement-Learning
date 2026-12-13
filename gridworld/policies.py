"""Portable policy tables and training logs for teammate integrations."""
import csv
import json
from pathlib import Path
from random import Random

import numpy as np

ALGORITHMS = ("value_iteration", "q_learning", "reinforce")
ROOT = Path(__file__).resolve().parents[1]


def policy_path(algorithm: str, seed: int) -> Path:
    """Where a method's frozen policy for one training seed is stored: policies/<method>/seed_<n>.json."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return ROOT / "policies" / algorithm / f"seed_{seed}.json"


class Policy:
    """A frozen policy: one action per state (deterministic) or four probabilities per state (stochastic)."""

    def __init__(self, env, table):
        array = np.asarray(table)
        count = len(env.get_states())
        if array.shape == (count,):
            if array.dtype.kind not in "iu" or not np.isin(array, env.get_actions()).all():
                raise ValueError("A deterministic row must contain an action ID from 0 to 3.")
        elif array.shape == (count, len(env.get_actions())):
            array = array.astype(float)
            if not np.isfinite(array).all() or (array < 0).any() or not np.allclose(array.sum(axis=1), 1):
                raise ValueError("A stochastic row must contain four probabilities summing to 1.")
        else:
            raise ValueError("Policy shape must be (number of states,) or (number of states, 4).")
        self._env = env
        self._table = array.copy()
        self._table.setflags(write=False)

    def action(self, state, rng: Random) -> int:
        """Look up the state's row; a stochastic policy samples its action with the given RNG."""
        row = self._table[self._env.get_state_id(state)]
        return int(row) if self._table.ndim == 1 else rng.choices(self._env.get_actions(), row)[0]

    def save(self, path):
        """Write the table with the state and action order, so a loader can check it matches."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {"schema": 1, "states": self._env.get_states(),
                    "actions": self._env.get_actions(), "policy": self._table.tolist()}
        path.write_text(json.dumps(document, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, env, path):
        """Read a saved policy and refuse it if its state or action order differs from env."""
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if (document.get("schema") != 1 or tuple(map(tuple, document["states"])) != env.get_states()
                or tuple(document["actions"]) != env.get_actions()):
            raise ValueError("The policy state/action ordering differs from this environment.")
        return cls(env, document["policy"])


def record_progress(algorithm: str, seed: int, iteration: int, metric: float,
                    elapsed_seconds: float, metric_name: str = "episode_return"):
    """Append one progress row to training_logs/<method>/seed_<n>.csv (read by the Training Progress screen)."""
    path = ROOT / "training_logs" / algorithm / f"seed_{seed}.csv"
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if write_header:
            writer.writerow(("iteration", "metric", "elapsed_seconds", "metric_name"))
        writer.writerow((iteration, metric, elapsed_seconds, metric_name))
