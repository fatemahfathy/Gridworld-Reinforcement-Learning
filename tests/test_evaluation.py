import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluate import run
from gridworld import Gridworld
from gridworld.policies import Policy


class EvaluationTests(unittest.TestCase):
    def test_default_scale_with_test_fixture(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / "always_up_test_fixture.json"
            env = Gridworld()
            Policy(env, [0] * len(env.get_states())).save(fixture)
            output = root / "data"
            with patch("evaluate.policy_path", return_value=fixture):
                self.assertEqual(run(list(range(5)), 100, 123789, output, make_plot=False), 6000)
            protocol = json.loads((output / "protocol.json").read_text())
            self.assertEqual(protocol["episode_count"], 6000)
            with (output / "summary.csv").open(newline="") as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(summary), 12)
            self.assertTrue(all(float(row["return_change"]) == 0
                                for row in summary if row["variant"] == "original"))
            with (output / "failures.jsonl").open() as stream:
                self.assertEqual(len(json.loads(next(stream))["trajectory"]), 100)

    def test_random_baseline_and_missing_policy(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "demo"
            self.assertEqual(run([3, 4], 2, 14, target, demo_random=True, make_plot=False), 16)
            with (target / "episodes.csv").open(newline="") as stream:
                episodes = list(csv.DictReader(stream))
            self.assertEqual(len(episodes), 16)
            self.assertEqual({row["algorithm"] for row in episodes}, {"random_test_baseline"})
            with patch("evaluate.policy_path", return_value=Path(directory) / "missing.json"):
                with self.assertRaises(FileNotFoundError):
                    run([0], 1, 14, target)


if __name__ == "__main__":
    unittest.main()
