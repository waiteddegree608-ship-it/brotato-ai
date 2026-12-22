"""No Windows, OCR or game dependencies. Factories own one run's state."""
from dataclasses import dataclass
from typing import Any, Callable, Protocol

Point = tuple[int, int]


class Vision(Protocol):
    def is_combat_frame(self, frame: Any) -> bool: ...
    def analyze_640(self, frame: Any, now: float) -> dict: ...
    def set_last_command(self, dx: float, dy: float) -> None: ...


class Planner(Protocol):
    def set_combat_context(self, wave: int, stats: dict, weapons_owned: int) -> None: ...
    def compute(self, percept: dict) -> tuple[float, float, str]: ...


class Shop(Protocol):
    last_stats: dict
    weapons_owned: int

    def reset_run(self) -> None: ...
    def scan(self, frame: Any) -> list: ...
    def classify_screen(self, items: list) -> str: ...
    def find_button(self, items, keywords, **kwargs): ...
    def pick_best_upgrade(self, items, *, wave, bgr_1280) -> tuple[int, int, str]: ...
    def decide_shop_click(self, items, purchases, skipped, *, bgr_1280, wave,
                          rerolls_done) -> tuple[int, int, str, str, str]: ...


@dataclass(frozen=True)
class Strategy:
    name: str
    character: Point
    starting_weapons: tuple[Point, ...]
    vision: Callable[[], Vision]
    planner: Callable[[], Planner]
    shop: Callable[[], Shop]
    difficulty: Point = (855, 578)

    def __post_init__(self):
        for x, y in (self.character, *self.starting_weapons, self.difficulty):
            if not (0 <= x < 1280 and 0 <= y < 800):
                raise ValueError("Selection outside 1280 × 800 client area")

    def selections(self):
        yield self.character, .85
        for i, weapon in enumerate(self.starting_weapons):
            yield weapon, .85 if i == len(self.starting_weapons) - 1 else .75


def ranger() -> Strategy:
    from cv_bot.carbon_vision import CarbonVision
    from cv_bot.carbon_planner import CarbonPlanner
    from cv_bot.carbon_shop import CarbonShopBrain
    return Strategy("游侠 · 弹弓", (356, 554), ((924, 578), (924, 578)),
                    CarbonVision, CarbonPlanner, CarbonShopBrain)


# Add only profiles with a verified menu path. Factories are lazy.
PROFILES = {"ranger": ranger}
