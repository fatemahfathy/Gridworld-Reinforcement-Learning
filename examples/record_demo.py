"""Record docs/demo.gif with the app's own drawing code, without opening a window.

Run from the repository root: python -m examples.record_demo
It replays the committed frozen policies exactly as the Agent Comparison screen does
(same environment seed and action RNG), first on the original game (seed 0) and then
on the different-starts test (seed 3, a start in the top-right pocket).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
out = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "docs" / "demo.gif")

from random import Random
import pygame as pg
from PIL import Image
from gridworld import Gridworld
from gridworld.policies import ALGORITHMS, Policy, policy_path
from gridworld.renderer import BG, TEXT, MUTED, NAMES, draw_board, draw_stats, label, panel

pg.init()
CELL, PAD, TOP = 50, 24, 92
BOARD = CELL * 6
W = PAD + 3 * (BOARD + PAD)
H = TOP + BOARD + 92
surface = pg.Surface((W, H))

def frame(title, subtitle, runs):
    surface.fill(BG)
    label(surface, title, (PAD, 14), 26, TEXT, True)
    label(surface, subtitle, (PAD, 50), 18, MUTED)
    for i, (method, env, _, _) in enumerate(runs):
        x = PAD + i * (BOARD + PAD)
        panel(surface, (x - 8, TOP - 8, BOARD + 16, BOARD + 84))
        draw_board(surface, env, x, TOP, CELL)
        label(surface, NAMES[method], (x + 4, TOP + BOARD + 6), 18, TEXT, True)
        draw_stats(surface, env, x + 4, TOP + BOARD + 30, 15)
    data = pg.image.tostring(surface, "RGB")
    return Image.frombytes("RGB", (W, H), data)

def scene(variant, seed, title, subtitle, step_ms):
    runs = []
    for method in ALGORITHMS:
        env = Gridworld(variant); env.reset(seed)
        runs.append((method, env, Policy.load(env, policy_path(method, seed)), Random(seed + 1)))
    frames = [(frame(title, subtitle, runs), 900)]
    while not all(e.terminated or e.truncated for _, e, _, _ in runs):
        for _, env, policy, rng in runs:
            if not (env.terminated or env.truncated):
                env.step(policy.action(env.state, rng))
        frames.append((frame(title, subtitle, runs), step_ms))
    frames[-1] = (frames[-1][0], 2600)
    return frames, [(m, e.get_episode_statistics()) for m, e, _, _ in runs]

# Each frame is (image, duration in ms); the last frame of a scene is held longer.
all_frames = []
f, res = scene("original", 0, "Original game (training seed 0)",
               "All three frozen policies start from the same cell. Here all three take the optimal 11-step route via one core.", 260)
all_frames += f; print(res)
f, res = scene("starting_states", 3, "Held-out test: different starting positions (seed 3)",
               "Start (1,5) is in the top-right pocket that training barely explored. Only Value Iteration escapes.", 70)
all_frames += f; print(res)
images = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im, _ in all_frames]
images[0].save(out, save_all=True, append_images=images[1:], duration=[d for _, d in all_frames], loop=0, optimize=True)
print(len(images), "frames", os.path.getsize(out) // 1024, "KB")
