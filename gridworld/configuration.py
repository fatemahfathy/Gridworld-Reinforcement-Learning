"""Load the original Gridworld and isolated evaluation variants."""
import json
from dataclasses import dataclass, replace
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
# The training map comes first; the other three are the held-out test conditions.
VARIANTS = ("original", "starting_states", "transition_change", "reward_change")
Cell = tuple[int, int]


@dataclass(frozen=True)
class Config:
    """Every setting of one scenario: map layout, start rule, slip probability, rewards, step limit."""
    size: int
    walls: tuple[Cell, ...]
    collectibles: tuple[Cell, ...]
    starts: tuple[Cell, ...]
    goal: Cell
    start_distribution: str
    intended_probability: float
    collectible_reward: float
    goal_reward: float
    step_penalty: float
    collision_penalty: float
    max_steps: int

    def start_cells(self) -> tuple[Cell, ...]:
        """The three fixed starts, or every free cell when starts are uniform (starting_states)."""
        if self.start_distribution == "predefined":
            return self.starts
        blocked = {*self.walls, *self.collectibles, self.goal}
        return tuple((r, c) for r in range(self.size) for c in range(self.size)
                     if (r, c) not in blocked)


def read_config(config: str | Path | Config = "original") -> Config:
    if isinstance(config, Config):
        return config
    path = CONFIG_DIR / f"{config}.json" if config in VARIANTS else Path(config)
    data = json.loads(path.read_text(encoding="utf-8"))
    # A variant file lists only the settings it changes and inherits the rest from original.json.
    if "base" in data:
        base_name = data.pop("base")
        if base_name != "original":
            raise ValueError("Variant configurations must extend original.")
        return replace(read_config("original"), **data)
    for key in ("walls", "collectibles", "starts"):
        data[key] = tuple(tuple(cell) for cell in data[key])
    data["goal"] = tuple(data["goal"])
    return Config(**data)
