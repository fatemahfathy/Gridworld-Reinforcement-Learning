"""Pygame views for manual play, policy playback, and live training logs."""
from array import array
import csv
from functools import lru_cache
from math import pi, sin
from random import Random

import pygame as pg

from .configuration import VARIANTS
from .environment import Gridworld
from .policies import ALGORITHMS, ROOT, Policy, policy_path

BG = "#08121e"
PANEL = "#122338"
LINE = "#29465e"
TEXT = "#e9f5ff"
MUTED = "#97b2c9"
CYAN = "#66e7e3"
GOLD = "#facb69"
NAMES = {"value_iteration": "Value Iteration", "q_learning": "Q-Learning",
         "reinforce": "REINFORCE"}
LABELS = ("Original", "Different starts", "Movement dynamics", "Reward schedule")  # same names as the report
KEYS = {pg.K_UP: 0, pg.K_DOWN: 1, pg.K_LEFT: 2, pg.K_RIGHT: 3,
        pg.K_w: 0, pg.K_s: 1, pg.K_a: 2, pg.K_d: 3}


@lru_cache(maxsize=24)
def label_font(size, bold):
    return pg.font.SysFont("Segoe UI", size, bold=bold)


def label(surface, content, pos, size=22, color=TEXT, bold=False):
    surface.blit(label_font(size, bold).render(str(content), True, color), pos)


def panel(surface, rect, fill=PANEL):
    pg.draw.rect(surface, fill, rect, border_radius=14)
    pg.draw.rect(surface, LINE, rect, width=1, border_radius=14)


def draw_board(surface, env, x, y, cell, previous=None, progress=1):
    for row in range(env.config.size):
        for col in range(env.config.size):
            box = pg.Rect(x + col * cell + 3, y + row * cell + 3, cell - 6, cell - 6)
            tile = env.grid[row, col]
            color = "#25445e" if tile == 1 else "#102a41"
            pg.draw.rect(surface, color, box, border_radius=8)
            pg.draw.rect(surface, LINE, box, width=1, border_radius=8)
            cx, cy = box.center
            if tile == 1:
                for offset in (-7, 0, 7):
                    pg.draw.line(surface, "#43627a", (cx - 12, cy + offset),
                                 (cx + 12, cy + offset), 2)
            elif tile == 3:
                pg.draw.ellipse(surface, "#735ce0", box.inflate(-cell // 3, -cell // 5), 4)
                pg.draw.ellipse(surface, "#c2acff", box.inflate(-cell // 2, -cell // 3), 2)
            elif tile == 2 and env.state[2] & (1 << env.config.collectibles.index((row, col))):
                radius = max(8, cell // 5)
                pg.draw.polygon(surface, GOLD, ((cx, cy-radius), (cx+radius, cy),
                                                (cx, cy+radius), (cx-radius, cy)))
                pg.draw.circle(surface, "#fff0b4", (cx, cy), 3)
    row, col = env.state[:2]
    if previous is not None:
        row = previous[0] + (row - previous[0]) * progress
        col = previous[1] + (col - previous[1]) * progress
    cx, cy = int(x + (col + .5)*cell), int(y + (row + .5)*cell)
    width = max(24, cell // 2)
    body = pg.Rect(0, 0, width, int(width*.65))
    body.center = (cx, cy)
    pg.draw.line(surface, CYAN, (cx, body.top), (cx, body.top-5), 2)
    pg.draw.circle(surface, GOLD, (cx, body.top-6), 2)
    pg.draw.rect(surface, CYAN, body, border_radius=6)
    for offset in (-1, 1):
        pg.draw.circle(surface, BG, (cx + offset * (width // 5), cy), 3)


def draw_stats(surface, env, x, y, size=17):
    stats = env.get_episode_statistics()
    status = "Exit reached" if stats["success"] else ("Step limit" if stats["truncated"] else "In progress")
    label(surface, f"Score {stats['return']:g}   Steps {stats['steps']}/{env.config.max_steps}", (x, y), size)
    label(surface, f"Cores left {stats['remaining_collectibles']}   {status}", (x, y+24), size, MUTED)


class StandaloneRenderer:
    def __init__(self):
        pg.init()
        self.surface = pg.display.set_mode((510, 580))
        pg.display.set_caption("Gridworld Lab")

    def draw(self, env):
        pg.event.pump()
        self.surface.fill(BG)
        draw_board(self.surface, env, 27, 18, 76)
        draw_stats(self.surface, env, 32, 492)
        pg.display.flip()
        return self.surface

    def close(self):
        label_font.cache_clear()
        pg.quit()


class Run:
    def __init__(self, variant, seed, policy=None):
        self.env = Gridworld(variant)
        self.env.reset(seed)
        self.policy = policy
        self.rng = Random(seed+1)
        self.previous = self.env.state[:2]
        self.started = -1000

    def move(self, action):
        if self.env.terminated or self.env.truncated:
            return None
        self.previous = self.env.state[:2]
        self.started = pg.time.get_ticks()
        return self.env.step(action)

    def tick(self):
        if self.policy and not (self.env.terminated or self.env.truncated):
            self.move(self.policy.action(self.env.state, self.rng))


class LabApp:
    def __init__(self):
        label_font.cache_clear()
        pg.mixer.pre_init(22050, -16, 1, 512)
        pg.init()
        self.surface = pg.display.set_mode((1120, 720))
        pg.display.set_caption("Gridworld Lab")
        self.clock = pg.time.Clock()
        self.screen = "menu"
        self.variant = 0
        self.speed = 1
        self.seed = 0
        self.manual_seed = 0
        self.paused = False
        self.paused_at = 0
        self.sound_enabled = True
        self.algorithm = 0
        self.buttons = []
        self.runs = {}
        self.errors = {}
        self.last_tick = 0
        self.log_read_at = -1000
        self.logs = {}
        self.audio = {key: self.make_sound(frequency)
                      for key, frequency in (("core", 740), ("goal", 990), ("bump", 165))}

    @staticmethod
    def make_sound(frequency):
        if not pg.mixer.get_init():
            return None
        sample_rate, _, channels = pg.mixer.get_init()
        samples = array("h")
        count = sample_rate // 10
        for i in range(count):
            sample = int(6500 * (1 - i/count) * sin(2*pi*frequency*i/sample_rate))
            samples.extend([sample] * channels)
        try:
            return pg.mixer.Sound(buffer=samples)
        except pg.error:
            return None

    def button(self, name, box, callback):
        rect = pg.Rect(box)
        hover = rect.collidepoint(pg.mouse.get_pos())
        panel(self.surface, rect, "#235369" if hover else PANEL)
        label(self.surface, name, (rect.x+14, rect.y+9), 19, CYAN if hover else TEXT)
        self.buttons.append((rect, callback))

    def open_screen(self, screen):
        self.screen = screen
        if screen in ("manual", "agent", "compare"):
            self.reset_runs()

    def reset_runs(self):
        self.paused = False
        self.last_tick = pg.time.get_ticks()
        variant = VARIANTS[self.variant]
        self.errors.clear()
        self.runs.clear()
        if self.screen == "manual":
            self.runs["manual"] = Run(variant, self.manual_seed)
            return
        methods = (ALGORITHMS[self.algorithm],) if self.screen == "agent" else ALGORITHMS
        for method in methods:
            try:
                env = Gridworld(variant)
                path = policy_path(method, self.seed)
                policy = Policy.load(env, path)
            except FileNotFoundError:
                policy = None
                self.errors[method] = f"Waiting for seed_{self.seed}.json"
            except (OSError, TypeError, KeyError, ValueError):
                policy = None
                self.errors[method] = "Policy file could not be loaded."
            self.runs[method] = Run(variant, self.seed, policy)

    def cycle(self, setting, modulo):
        setattr(self, setting, (getattr(self, setting) + 1) % modulo)
        if self.screen in ("manual", "agent", "compare"):
            self.reset_runs()

    def toggle_pause(self):
        now = pg.time.get_ticks()
        if self.paused:
            for run in self.runs.values():
                run.started += now - self.paused_at
        else:
            self.paused_at = now
        self.paused = not self.paused
        self.last_tick = now

    def toggle_sound(self):
        self.sound_enabled = not self.sound_enabled

    def cycle_speed(self):
        self.speed = {1: 2, 2: 4, 4: 1}[self.speed]

    def restart(self):
        if self.screen == "manual":
            self.manual_seed += 1
        self.reset_runs()

    def events(self):
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return False
            if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                for rect, callback in self.buttons:
                    if rect.collidepoint(event.pos):
                        callback()
                        break
            if event.type == pg.KEYDOWN:
                if event.key == pg.K_ESCAPE:
                    if self.screen == "menu":
                        return False
                    self.open_screen("menu")
                if self.screen in ("manual", "agent", "compare"):
                    if event.key == pg.K_SPACE:
                        self.toggle_pause()
                    elif event.key == pg.K_r:
                        self.restart()
                    elif self.screen == "manual" and not self.paused and event.key in KEYS:
                        result = self.runs["manual"].move(KEYS[event.key])
                        if result and self.sound_enabled:
                            sound = self.audio.get("goal" if result[2] else
                                                   "core" if result[4]["collected"] else
                                                   "bump" if result[4]["collision"] else "")
                            if sound:
                                sound.play()
        return True

    def top(self, title):
        label(self.surface, title, (36, 22), 40, CYAN, True)
        if self.screen != "menu":
            self.button("Main menu", (949, 26, 135, 43), lambda: self.open_screen("menu"))

    def draw_menu(self):
        self.top("Gridworld Lab")
        label(self.surface, "Guide your robot to the exit portal. Energy cores are optional.",
              (38, 87), 22, MUTED)
        options = (("Manual Play", "Use arrow keys or WASD.", "manual"),
                   ("Agent Playback", "Watch one saved policy.", "agent"),
                   ("Agent Comparison", "Watch all three policies on the same condition.", "compare"),
                   ("Training Progress", "View convergence logs as they are written.", "training"))
        for index, (title, subtitle, screen) in enumerate(options):
            y = 160 + index * 116
            self.button(title, (38, y, 450, 46), lambda target=screen: self.open_screen(target))
            label(self.surface, subtitle, (53, y+54), 18, MUTED)
        draw_board(self.surface, self.preview, 570, 151, 72)
        label(self.surface, "Energy core", (586, 602), 20, GOLD)
        label(self.surface, "Exit portal", (825, 602), 20, "#c2acff")

    def toolbar(self):
        self.button(LABELS[self.variant], (36, 89, 220, 43), lambda: self.cycle("variant", 4))
        self.button("Restart", (268, 89, 104, 43), self.restart)
        self.button("Resume" if self.paused else "Pause", (384, 89, 108, 43), self.toggle_pause)
        self.button(f"Speed {self.speed}x", (504, 89, 112, 43), self.cycle_speed)
        if self.screen == "manual":
            self.button("Sound on" if self.sound_enabled else "Sound off",
                        (628, 89, 132, 43), self.toggle_sound)
        else:
            self.button(f"Seed {self.seed}", (628, 89, 105, 43), lambda: self.cycle("seed", 5))
            if self.screen == "agent":
                self.button(NAMES[ALGORITHMS[self.algorithm]], (745, 89, 190, 43),
                            lambda: self.cycle("algorithm", 3))

    def run_board(self, name, run, x, y, cell):
        elapsed = (self.paused_at if self.paused else pg.time.get_ticks()) - run.started
        progress = min(1, elapsed * self.speed / 155)
        draw_board(self.surface, run.env, x, y, cell, run.previous, progress)
        bottom = y + run.env.config.size * cell + 10
        draw_stats(self.surface, run.env, x, bottom)
        if name in self.errors:
            label(self.surface, self.errors[name], (x, bottom+52), 16, GOLD)
            label(self.surface, f"policies/{name}/", (x, bottom+74), 15, MUTED)

    def draw_game(self):
        self.top({"manual": "Manual Play", "agent": "Agent Playback",
                  "compare": "Agent Comparison"}[self.screen])
        self.toolbar()
        if self.screen == "compare":
            for index, (name, run) in enumerate(self.runs.items()):
                x = 36 + index*358
                panel(self.surface, (x, 157, 338, 504))
                label(self.surface, NAMES[name], (x+13, 172), 25, CYAN, True)
                self.run_board(name, run, x+13, 217, 52)
        else:
            name, run = next(iter(self.runs.items()))
            self.run_board(name, run, 38, 149, 75)
            panel(self.surface, (519, 152, 545, 211))
            detail = "Arrow keys or WASD to move" if name == "manual" else NAMES[name]
            label(self.surface, detail, (543, 173), 25, CYAN, True)
            label(self.surface, "Space pauses   R restarts   Esc returns to menu", (543, 232), 19, MUTED)
            label(self.surface, f"Core +{run.env.config.collectible_reward:g}   Exit +20   Move -1   Collision -5 extra",
                  (543, 276), 18, GOLD)
        if self.paused:
            label(self.surface, "Paused", (976, 96), 22, GOLD, True)

    def read_logs(self):
        if pg.time.get_ticks() - self.log_read_at < 1000:
            return
        self.log_read_at = pg.time.get_ticks()
        self.logs.clear()
        for method in ALGORITHMS:
            path = ROOT / "training_logs" / method / f"seed_{self.seed}.csv"
            try:
                with path.open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.logs[method] = [(int(row["iteration"]), float(row["metric"]),
                                      float(row["elapsed_seconds"]), row["metric_name"])
                                     for row in rows if None not in row.values()]
            except (OSError, ValueError, KeyError):
                self.logs[method] = []

    def change_log_seed(self):
        self.seed = (self.seed + 1) % 5
        self.log_read_at = -1000

    def draw_training(self):
        self.top("Training Progress")
        self.button(f"Seed {self.seed}", (36, 89, 105, 43), self.change_log_seed)
        self.read_logs()
        for index, method in enumerate(ALGORITHMS):
            x = 36 + index*358
            panel(self.surface, (x, 157, 338, 477))
            label(self.surface, NAMES[method], (x+14, 172), 25, CYAN, True)
            points = self.logs.get(method, [])
            if not points:
                label(self.surface, "Waiting for a training log", (x+14, 228), 19, MUTED)
                continue
            metric_name = "episode_return" if method == "reinforce" else points[-1][3]
            selected = [point for point in points if point[3] == metric_name]
            if not selected:
                label(self.surface, "Waiting for a training log", (x+14, 228), 19, MUTED)
                continue
            window = 20 if method == "reinforce" else 1
            plotted = []
            for i, point in enumerate(selected):
                recent = selected[max(0, i-window+1):i+1]
                plotted.append((point[0], sum(p[1] for p in recent)/len(recent), point[2]))
            x_min, x_max = plotted[0][0], plotted[-1][0]
            low, high = min(p[1] for p in plotted), max(p[1] for p in plotted)
            last = plotted[-1]
            average_label = " (20-episode average)" if method == "reinforce" else ""
            label(self.surface, f"{metric_name.replace('_', ' ').capitalize()}{average_label}",
                  (x+14, 220), 16, MUTED)
            xy = [(x+42 + round(270*(episode-x_min)/max(1, x_max-x_min)),
                   509-round(240*(value-low)/(high-low or 1)))
                  for episode, value, _ in plotted]
            pg.draw.rect(self.surface, LINE, (x+42, 269, 270, 240), 1)
            if len(xy) > 1:
                pg.draw.lines(self.surface, CYAN, False, xy, 2)
            pg.draw.circle(self.surface, GOLD, xy[-1], 4)
            if method == "reinforce":
                successes = [p[1] for p in points if p[3] == "success"][-window:]
                cores = [p[1] for p in points if p[3] == "cores_collected"][-window:]
                success_rate = sum(successes)/len(successes) if successes else 0.0
                core_average = sum(cores)/len(cores) if cores else 0.0
                label(self.surface, f"Score {last[1]:.1f} | Cores {core_average:.1f}/3 | Win {success_rate:.0%}",
                      (x+14, 547), 14)
            else:
                label(self.surface, f"{last[1]:.3g} at episode {last[0]}", (x+14, 547), 16)
            label(self.surface, f"Seed {self.seed}  |  Episode {last[0]}  |  {last[2]:.1f}s",
                  (x+14, 578), 15, MUTED)

    def run(self, frame_limit=None):
        self.preview = Gridworld()
        frames = 0
        try:
            while (frame_limit is None or frames < frame_limit) and self.events():
                now = pg.time.get_ticks()
                if self.screen in ("agent", "compare") and not self.paused and now-self.last_tick >= 420/self.speed:
                    self.last_tick = now
                    for run in self.runs.values():
                        run.tick()
                self.surface.fill(BG)
                self.buttons.clear()
                if self.screen == "menu":
                    self.draw_menu()
                elif self.screen == "training":
                    self.draw_training()
                else:
                    self.draw_game()
                pg.display.flip()
                self.clock.tick(60)
                frames += 1
        finally:
            label_font.cache_clear()
            pg.quit()
