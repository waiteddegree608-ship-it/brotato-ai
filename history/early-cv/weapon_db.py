"""Built-in Brotato weapon scaling & effect encyclopedia (fills the OCR icon blind spot).

Maps Chinese weapon names -> scaling stat keys, weapon set tags, tier bonus, and special effects.
"""
from typing import Dict, Any

# scaling: list of (stat_name, weight)
WEAPON_DB: Dict[str, Dict[str, Any]] = {
    "弹弓": {"type": "ranged", "sets": ["原始"], "scaling": {"远程伤害": 0.80}, "effect": "bounce_1", "score": 58.0},
    "冲锋枪": {"type": "ranged", "sets": ["枪械"], "scaling": {"远程伤害": 0.50}, "effect": "rapid_fire", "score": 54.0},
    "霰弹枪": {"type": "ranged", "sets": ["枪械"], "scaling": {"远程伤害": 0.80}, "effect": "spread_pierce", "score": 50.0},
    "左轮": {"type": "ranged", "sets": ["枪械"], "scaling": {"远程伤害": 1.00}, "effect": "high_single", "score": 46.0},
    "手枪": {"type": "ranged", "sets": ["枪械"], "scaling": {"远程伤害": 1.00}, "effect": "pierce_1", "score": 38.0},
    "激光枪": {"type": "ranged", "sets": ["枪械"], "scaling": {"远程伤害": 4.00}, "effect": "pierce_1", "score": 50.0},
    "十字弓": {"type": "ranged", "sets": ["精准", "中世纪"], "scaling": {"远程伤害": 0.50, "范围": 0.05}, "effect": "crit_pierce", "score": 42.0},
    "碎纸机": {"type": "ranged", "sets": ["枪械", "爆炸"], "scaling": {"远程伤害": 0.50}, "effect": "explode", "score": 46.0},
    "医疗枪": {"type": "ranged", "sets": ["医疗", "枪械"], "scaling": {"远程伤害": 1.00}, "effect": "lifesteal", "score": 48.0},
    "加特林": {"type": "ranged", "sets": ["枪械"], "scaling": {"远程伤害": 0.50}, "effect": "boss_melter", "score": 72.0},
    "链枪": {"type": "ranged", "sets": ["枪械", "重型"], "scaling": {"远程伤害": 0.50}, "effect": "boss_melter", "score": 72.0},
    "火箭筒": {"type": "ranged", "sets": ["爆炸", "重型"], "scaling": {"远程伤害": 1.00}, "effect": "aoe_explode", "score": 60.0},
    "核弹": {"type": "ranged", "sets": ["爆炸", "重型"], "scaling": {"远程伤害": 1.00}, "effect": "mega_aoe", "score": 64.0},
    "手里剑": {"type": "ranged", "sets": ["精准"], "scaling": {"近战伤害": 0.50}, "effect": "crit_bounce", "score": 28.0},
    "飞镖": {"type": "ranged", "sets": ["精准"], "scaling": {"远程伤害": 0.50}, "effect": "rapid", "score": 32.0},
    "喷火器": {"type": "ranged", "sets": ["元素"], "scaling": {"元素伤害": 0.50}, "effect": "burn_lifesteal", "score": 40.0},
    "电击枪": {"type": "ranged", "sets": ["元素", "辅助"], "scaling": {"元素伤害": 0.50}, "effect": "slow_shock", "score": 34.0},
    "弹跳": {"type": "item", "sets": [], "scaling": {}, "effect": "plus_bounce", "score": 45.0},
}


def lookup_weapon(card_text: str) -> Dict[str, Any] | None:
    """Return encyclopedia entry if a known weapon name appears in OCR card text."""
    for name, info in WEAPON_DB.items():
        if name in card_text and info["type"] == "ranged":
            return {"name": name, **info}
    return None


def weapon_synergy_bonus(info: Dict[str, Any], preferred_scaling: str = "远程伤害", preferred_set: str = "原始") -> float:
    """Score how well this weapon fits our current Nightmare build scaling & set."""
    bonus = float(info.get("score", 0.0))
    scaling = info.get("scaling", {})
    if preferred_scaling in scaling:
        bonus += 16.0 * min(1.5, scaling[preferred_scaling])
    if preferred_set in info.get("sets", []):
        bonus += 14.0
    if info.get("effect") in ("bounce_1", "boss_melter", "aoe_explode", "mega_aoe", "lifesteal", "spread_pierce"):
        bonus += 8.0
    return bonus
