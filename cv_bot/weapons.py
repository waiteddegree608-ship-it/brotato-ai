"""Pure six-slot merge decisions. Prices and tiers are supplied by the caller."""
from dataclasses import dataclass
from typing import Callable, Mapping


@dataclass(frozen=True)
class Merge:
    action: str
    tier: int = 0
    gain: float = 0.


def slingshot_value(tier: int, ranged: float) -> float:
    # Expected hits, flat damage and cooldown are heuristics from Carbon.
    hits, base, delay = {1: (2, 10, 1.22), 2: (3, 13, 1.17),
                         3: (4, 16, 1.13), 4: (5, 20, 1.10)}[tier]
    return (.68 * hits + .32) * (base + .8 * ranged) / delay


def choose_merge(counts: Mapping[int, int], offer: int, value: Callable[[int], float],
                 *, gold: int | None, price: int | None, blocked=(),
                 allow_blue_refill=False) -> Merge:
    """Compare a direct combine with equipped pairs. Never sell an occupied slot."""
    if offer not in range(1, 5) or sum(counts.values()) != 6:
        raise ValueError("Expected six occupied slots and a tier from 1 to 4")
    direct = offer < 4 and counts.get(offer, 0) > 0
    direct_gain = value(offer + 1) - value(offer) if direct else float("-inf")
    best = None
    if gold is not None and price is not None and gold >= price >= 0:
        for tier in (1, 2, 3):
            if counts.get(tier, 0) < 2 or tier in blocked:
                continue
            gain = value(tier + 1) + value(offer) - 2 * value(tier)
            if best is None or gain > best.gain + .25:
                best = Merge("pair", tier, gain)
    if best and (best.gain > max(0., direct_gain + .5) or
                 (allow_blue_refill and not direct and best.tier == 2 and offer == 1)):
        return best
    return Merge("direct", offer, direct_gain) if direct else Merge("skip")


def slingshot_clear_time(wave, stats, weapons_owned, percept):
    """Return estimated first-blocker time in seconds and damage per second."""
    w_cnt = max(1, min(6, weapons_owned))
    ranged = float(stats.get("远程伤害", 0)) if stats else 0.0
    pct_dmg = float(stats.get("伤害", 0)) if stats else 0.0
    atk_spd = float(stats.get("攻击速度", 0)) if stats else 0.0
    crit_pct = max(0.0, min(100.0, float(stats.get("暴击率", 3)) if stats else 3.0))
    base_d = 10.5 if wave <= 3 else (13.0 if wave <= 8 else (16.0 if wave <= 13 else 18.5))
    hit_dmg = max(1.0, (base_d + 0.80 * ranged) * max(0.25, 1.0 + 0.01 * pct_dmg))
    exp_hit = hit_dmg * (1.0 + 0.01 * crit_pct)  # Slingshot 2.0x crit multiplier
    cd = 1.04 / max(0.35, 1.0 + 0.01 * atk_spd)
    enemy_cnt = int(percept.get("enemy_count", 0))
    bounce_focus = 1.20 if enemy_cnt >= 3 else 1.0
    front_dps = (w_cnt * exp_hit / cd) * bounce_focus

    nm = percept.get("nearest_mob_g")
    mob_area = float(nm[2]) if nm is not None else 180.0
    size_mult = 1.0 if mob_area <= 215.0 else (2.15 if mob_area <= 360.0 else 4.5)
    est_hp = (4.0 + 3.2 * (wave - 1)) * (1.0 + 0.08 * max(0, wave - 6)) * 1.35 * size_mult
    return est_hp / max(1.0, front_dps), front_dps

