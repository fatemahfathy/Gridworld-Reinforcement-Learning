"""Tests for the cross-method comparison script (experiments/compare.py)."""
import csv
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments import compare

ROBUSTNESS = compare.ROOT / "results" / "robustness"


def step(state, action, next_state, reward=-1):
    return [list(state), action, action, reward, list(next_state)]


class StatisticsTests(unittest.TestCase):
    def test_describe_uses_the_t_interval_across_seeds(self):
        stats = compare.describe([1, 2, 3, 4, 5])
        self.assertAlmostEqual(stats["mean"], 3.0)
        self.assertAlmostEqual(stats["sd"], 1.5811388, places=6)
        half = 2.776 * 1.5811388 / 5 ** 0.5
        self.assertAlmostEqual(stats["low"], 3 - half, places=5)
        self.assertAlmostEqual(stats["high"], 3 + half, places=5)

    def test_describe_of_identical_values_has_zero_width(self):
        stats = compare.describe([14.0] * 5)
        self.assertEqual((stats["sd"], stats["low"], stats["high"]), (0.0, 14.0, 14.0))

    def test_ranking_shares_a_rank_on_equal_scores(self):
        table = []
        for algorithm, ret in zip(compare.ALGORITHMS, (14.0, 14.0, 10.0)):
            for condition in compare.CONDITIONS:
                table.append({"algorithm": algorithm, "condition": condition,
                              "mean_return": ret, "success_rate": 1.0})
        ranks = {(r["condition"], r["algorithm"]): r["rank"] for r in compare.ranking_rows(table)}
        self.assertEqual(ranks[("original", "value_iteration")], 1)
        self.assertEqual(ranks[("original", "q_learning")], 1)
        self.assertEqual(ranks[("original", "reinforce")], 3)


    def test_pairwise_differences_are_paired_by_seed(self):
        returns = {"value_iteration": [14, 14, 14, 14, 14], "q_learning": [13, 12, 13, 12, 13],
                   "reinforce": [14, 14, 14, 14, 14]}
        episodes = {(a, c, s): [{"return": returns[a][s]}]
                    for a in compare.ALGORITHMS for c in compare.CONDITIONS for s in range(5)}
        rows = {(r["condition"], r["method"], r["minus"]): r for r in compare.pairwise_rows(episodes, range(5))}
        ahead = rows[("original", "value_iteration", "q_learning")]
        self.assertAlmostEqual(ahead["return_difference"], 1.4)
        self.assertTrue(ahead["interval_excludes_zero"])
        tie = rows[("original", "value_iteration", "reinforce")]
        self.assertEqual((tie["return_difference"], tie["interval_excludes_zero"]), (0.0, False))


class FailurePatternTests(unittest.TestCase):
    def test_pushing_into_a_wall(self):
        trajectory = [step((0, 3, 7), 0, (0, 3, 7), -6)] * 25
        self.assertEqual(compare.failure_pattern(trajectory), "stuck against a wall")

    def test_bouncing_between_two_cells(self):
        trajectory = [step((1, 4, 6), 0, (0, 4, 6)), step((0, 4, 6), 1, (1, 4, 6))] * 12
        self.assertEqual(compare.failure_pattern(trajectory), "oscillating between two cells")

    def test_anything_else_is_wandering(self):
        cells = [(0, 0), (1, 0), (2, 0), (2, 1), (3, 1), (3, 0)]
        trajectory = [step((*cells[i % 6], 7), 1, (*cells[(i + 1) % 6], 7)) for i in range(30)]
        self.assertEqual(compare.failure_pattern(trajectory), "wandering")


@unittest.skipUnless((ROBUSTNESS / "episodes.csv").exists(), "run `python evaluate.py` first")
class EndToEndTests(unittest.TestCase):
    def test_tables_match_the_evaluator_summary(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            out = Path(directory)
            self.assertEqual(compare.main(["--out", str(out)]), 0)
            produced = {p.name for p in out.iterdir()}
            for name in ("robustness_table.csv", "rankings.csv", "training_table.csv", "failure_summary.csv",
                         "failure_examples.json", "tables.md", "exact_table.csv", "convergence.png", "robustness.png"):
                self.assertIn(name, produced)
            with (out / "robustness_table.csv").open(newline="") as stream:
                ours = {(r["algorithm"], r["condition"]): r for r in csv.DictReader(stream)}
            with (ROBUSTNESS / "summary.csv").open(newline="") as stream:
                theirs = list(csv.DictReader(stream))
            self.assertEqual(len(ours), len(theirs))
            for row in theirs:
                mine = ours[(row["algorithm"], row["variant"])]
                self.assertAlmostEqual(float(mine["mean_return"]), float(row["mean_return"]), places=9)
                self.assertAlmostEqual(float(mine["return_sd"]), float(row["return_sd_across_seeds"]), places=9)
                self.assertAlmostEqual(float(mine["success_rate"]), float(row["success_rate"]), places=9)
            with (out / "exact_table.csv").open(newline="") as stream:
                exact = {(r["algorithm"], r["condition"]): r for r in csv.DictReader(stream)}
            # The optimal planner's exact value from the three original starts is (13 + 14 + 15) / 3.
            self.assertAlmostEqual(float(exact[("value_iteration", "original")]["expected_return"]), 14.0)
            self.assertAlmostEqual(float(exact[("value_iteration", "original")]["success_probability"]), 1.0)
            # Exact and sampled values agree to within a few points everywhere.
            for key, row in exact.items():
                self.assertLess(abs(float(row["expected_return"]) - float(ours[key]["mean_return"])), 5.0, key)
            examples = json.loads((out / "failure_examples.json").read_text())
            with (ROBUSTNESS / "failures.jsonl").open() as stream:
                failed = {(json.loads(line)["algorithm"], json.loads(line)["variant"]) for line in stream}
            self.assertEqual({(e["algorithm"], e["condition"]) for e in examples}, failed)


if __name__ == "__main__":
    unittest.main()
