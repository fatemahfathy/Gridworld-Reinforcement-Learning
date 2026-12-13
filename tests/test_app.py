import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame as pg

from evaluate import run
from gridworld import Gridworld
from gridworld.policies import ALGORITHMS, Policy
from gridworld.renderer import LabApp


class ApplicationTests(unittest.TestCase):
    def test_menu_manual_keys_pause_and_missing_policies(self):
        app = LabApp()
        try:
            app.preview = Gridworld()
            app.draw_menu()
            pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(50, 172)))
            self.assertTrue(app.events())
            self.assertEqual(app.screen, "manual")
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_DOWN))
            app.events()
            self.assertEqual(app.runs["manual"].env.steps, 1)
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_SPACE))
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_DOWN))
            app.events()
            self.assertEqual(app.runs["manual"].env.steps, 1)
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_r))
            app.events()
            self.assertEqual(app.runs["manual"].env.steps, 0)
            with TemporaryDirectory() as directory, \
                    patch("gridworld.renderer.policy_path", return_value=Path(directory) / "missing.json"):
                app.open_screen("compare")
            self.assertEqual(set(app.runs), set(ALGORITHMS))
            self.assertEqual(set(app.errors), set(ALGORITHMS))
            app.draw_game()
            app.open_screen("training")
            app.draw_training()
        finally:
            pg.quit()

    def test_comparison_advances_loaded_policies(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo_fixture.json"
            env = Gridworld()
            Policy(env, [1] * len(env.get_states())).save(path)
            app = LabApp()
            try:
                with patch("gridworld.renderer.policy_path", return_value=path):
                    app.open_screen("compare")
                for simulation in app.runs.values():
                    simulation.tick()
                    self.assertEqual(simulation.env.steps, 1)
                app.draw_game()
            finally:
                pg.quit()

    def test_evaluation_smoke_and_missing_policy(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "demo"
            self.assertEqual(run([3, 4], 2, 14, target, demo_random=True), 16)
            with (target / "episodes.csv").open(newline="") as stream:
                episodes = list(csv.DictReader(stream))
            self.assertEqual(len(episodes), 16)
            self.assertEqual({row["algorithm"] for row in episodes}, {"random_test_baseline"})
            self.assertTrue((target / "comparison.png").is_file())
            with patch("evaluate.policy_path", return_value=Path(directory) / "missing.json"):
                with self.assertRaises(FileNotFoundError):
                    run([0], 1, 14, target)


if __name__ == "__main__":
    unittest.main()
