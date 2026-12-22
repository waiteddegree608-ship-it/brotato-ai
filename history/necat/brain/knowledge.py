"""Nightmare-tuned game knowledge: stat weights, weapon synergies, and item scoring."""
from typing import Dict, List, Tuple


# Base stat priorities tuned for Nightmare difficulty (Danger 6 / high enemy dmg & speed)
def get_stat_weights(wave: int, stats: Dict[str, float]) -> Dict[str, float]:
    """Return dynamic per-point stat value weights given current wave and player stats."""
    hp = stats.get("stat_max_hp", 10.0)
    armor = stats.get("stat_armor", 0.0)
    dodge = stats.get("stat_dodge", 0.0)
    speed = stats.get("stat_speed", 0.0)
    hp_regen = stats.get("stat_hp_regeneration", 0.0)
    lifesteal = stats.get("stat_lifesteal", 0.0)
    attack_speed = stats.get("stat_attack_speed", 0.0)
    pct_dmg = stats.get("stat_percent_damage", 0.0)
    crit = stats.get("stat_crit_chance", 0.0)
    luck = stats.get("stat_luck", 0.0)
    harvesting = stats.get("stat_harvesting", 0.0)

    # Phase multipliers
    early = wave <= 6
    mid = 7 <= wave <= 13
    late = wave >= 14

    w: Dict[str, float] = {
        "stat_max_hp": 3.4 if early else (2.8 if mid else 2.2),
        "stat_hp_regeneration": 4.2 if hp_regen < 8 else (2.4 if hp_regen < 18 else 1.2),
        "stat_lifesteal": 3.6 if lifesteal < 8 else (2.0 if lifesteal < 18 else 1.0),
        "stat_percent_damage": 3.5 if pct_dmg < 40 else (2.8 if pct_dmg < 100 else 2.2),
        "stat_melee_damage": 3.2,
        "stat_ranged_damage": 3.8,
        "stat_elemental_damage": 2.2,
        "stat_attack_speed": 3.0 if attack_speed < 35 else (2.4 if attack_speed < 80 else 1.8),
        "stat_crit_chance": 2.2 if crit < 40 else (1.5 if crit < 75 else 0.6),
        "stat_engineering": 1.6,
        "stat_range": 0.9,
        "stat_armor": 5.2 if armor < 6 else (4.2 if armor < 14 else (2.8 if armor < 22 else 1.4)),
        "stat_dodge": 3.6 if dodge < 35 else (2.8 if dodge < 55 else (0.2 if dodge >= 60 else 1.4)),
        "stat_speed": 4.5 if speed < 15 else (3.0 if speed < 28 else (1.2 if speed < 42 else 0.3)),
        "stat_luck": 2.5 if early else (1.7 if mid else 0.6),
        "stat_harvesting": 4.8 if wave <= 5 else (2.6 if wave <= 10 else (0.3 if late else 1.2)),
        "stat_curse": 1.5,
    }

    # Survival emergency boosts on Nightmare
    if hp < 20 + wave * 2.5:
        w["stat_max_hp"] *= 1.55
    if armor < min(12, max(2, wave * 0.7)):
        w["stat_armor"] *= 1.45
    if speed < 10:
        w["stat_speed"] *= 1.6
    if hp_regen + lifesteal < 5 and wave >= 4:
        w["stat_hp_regeneration"] *= 1.35
        w["stat_lifesteal"] *= 1.35

    return w


# Weapon set synergies that shine on Nightmare difficulty
STRONG_WEAPON_SETS = {
    "set_gun": 1.35,
    "set_primitive": 1.30,
    "set_precise": 1.30,
    "set_blade": 1.20,
    "set_heavy": 1.25,
    "set_unarmed": 1.15,
    "set_ethereal": 1.30,
    "set_medical": 1.25,
    "set_explosive": 1.30,
    "set_tool": 1.15,
    "set_legendary": 1.60,
    "set_support": 1.15,
    "set_elemental": 1.20,
    "set_medieval": 1.15,
    "set_blunt": 1.10,
}

# Standout high-value items (partial lowercase ID match)
S_TIER_ITEM_KEYWORDS: List[Tuple[str, float]] = [
    ("coffee", 22.0),
    ("tree", 18.0),
    ("coupon", 24.0),
    ("gentle_alien", 20.0),
    ("mouse", 20.0),
    ("bag", 18.0),
    ("metal_detector", 22.0),
    ("crown", 28.0),
    ("piggy_bank", 20.0),
    ("fertilizer", 16.0),
    ("tractor", 16.0),
    ("wheelbarrow", 14.0),
    ("lemonade", 12.0),
    ("weird_food", 14.0),
    ("medikit", 24.0),
    ("cute_monkey", 18.0),
    ("fairy", 24.0),
    ("tardigrade", 26.0),
    ("bandana", 26.0),
    ("ricochet", 28.0),
    ("baby_with_a_beard", 28.0),
    ("anvil", 34.0),
    ("jellyshield", 22.0),
    ("spider", 24.0),
    ("giant_belt", 28.0),
    ("retromations_hoodie", 28.0),
    ("octopus", 22.0),
    ("mammoth", 22.0),
    ("community_support", 24.0),
    ("focus", 20.0),
    ("energy_bracelet", 16.0),
    ("wings", 22.0),
    ("adrenaline", 22.0),
    ("statue", 12.0),
    ("glasses", 14.0),
    ("sunglasses", 18.0),
    ("scythe", 26.0),
    ("chain_gun", 26.0),
    ("nuclear_launcher", 24.0),
    ("smg", 16.0),
    ("slingshot", 18.0),
    ("spear", 18.0),
    ("cacti_club", 16.0),
    ("ethereal", 18.0),
    ("shuriken", 16.0),
    ("pistol", 12.0),
    ("shotgun", 15.0),
    ("revolver", 16.0),
]

# Items that are usually risky/trap picks on Nightmare
AVOID_ITEM_KEYWORDS: List[Tuple[str, float]] = [
    ("shackles", -18.0),
    ("glass_cannon", -10.0),
    ("blindfold", -15.0),
    ("torture", -12.0),
    ("chameleon", -8.0),
]


def parse_effects_text(effects_text: str) -> List[Tuple[str, float]]:
    """Parse 'stat_max_hp:5, stat_speed:-2' into [(key, value), ...]."""
    out: List[Tuple[str, float]] = []
    if not effects_text:
        return out
    for part in effects_text.split(","):
        part = part.strip()
        if ":" not in part:
            continue
        k, v_str = part.split(":", 1)
        k = k.strip()
        v_str = v_str.strip()
        try:
            v = float(v_str)
            out.append((k, v))
        except ValueError:
            continue
    return out
