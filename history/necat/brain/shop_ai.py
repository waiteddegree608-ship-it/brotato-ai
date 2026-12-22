"""Nightmare-calibrated Shop, Level-Up Upgrade, and Crate Brain for NeCat (氦猫猫)."""
from typing import Any, Dict, List, Optional, Tuple
from brain.knowledge import (
    AVOID_ITEM_KEYWORDS,
    S_TIER_ITEM_KEYWORDS,
    STRONG_WEAPON_SETS,
    get_stat_weights,
    parse_effects_text,
)


class ShopAI:
    def __init__(self) -> None:
        self._rerolls_this_wave = 0
        self._last_wave = -1

    def reset_for_wave(self, wave: int) -> None:
        if wave != self._last_wave:
            self._last_wave = wave
            self._rerolls_this_wave = 0

    def _score_effects(self, effects_text: str, wave: int, stats: Dict[str, float]) -> float:
        weights = get_stat_weights(wave, stats)
        score = 0.0
        for key, val in parse_effects_text(effects_text):
            w = weights.get(key, 0.8)
            score += w * val
        return score

    def _score_item_keywords(self, item_id: str) -> float:
        low = item_id.lower()
        bonus = 0.0
        for kw, val in S_TIER_ITEM_KEYWORDS:
            if kw in low:
                bonus += val
        for kw, val in AVOID_ITEM_KEYWORDS:
            if kw in low:
                bonus += val
        return bonus

    def score_shop_item(
        self,
        item: Dict[str, Any],
        wave: int,
        gold: int,
        player_weapons: List[Dict[str, Any]],
        stats: Dict[str, float],
    ) -> float:
        item_id = str(item.get("id", ""))
        tier = int(item.get("tier", 0))
        value = max(1, int(item.get("value", 1)))
        is_weapon = bool(item.get("is_weapon", False))
        sets = list(item.get("sets", []))

        score = self._score_effects(str(item.get("effects_text", "")), wave, stats)
        score += self._score_item_keywords(item_id)
        score += tier * 9.0

        if is_weapon:
            num_weapons = len(player_weapons)
            owned_ids = [w.get("id", "") for w in player_weapons]
            owned_sets: Dict[str, int] = {}
            for w in player_weapons:
                for s in w.get("sets", []):
                    owned_sets[s] = owned_sets.get(s, 0) + 1

            # Early game: aggressively fill all 6 weapon slots!
            if num_weapons < 6:
                score += 48.0 if wave <= 4 else 32.0
            else:
                # Can combine matching weapons to upgrade tier!
                same_tier_match = any(
                    w.get("id") == item_id and int(w.get("tier", 0)) == tier for w in player_weapons
                )
                if same_tier_match:
                    score += 38.0
                else:
                    # Don't waste gold on unrelated lower-tier weapons when slots are full
                    score -= 22.0

            # Weapon set synergy bonus
            for s in sets:
                mult = STRONG_WEAPON_SETS.get(s, 1.05)
                if owned_sets.get(s, 0) > 0:
                    score += 22.0 * mult
                elif num_weapons <= 1:
                    score += 12.0 * mult

            # Duplicate weapon match bonus (easier tier combine)
            if item_id in owned_ids:
                score += 18.0

        # Value efficiency adjustment (prefer strong items per gold)
        if value > 0:
            score += (score / max(15.0, float(value))) * 6.0

        return score

    def decide_shop_action(self, state: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        """Return (command_dict, explanation_text) for the current shop state."""
        wave = int(state.get("wave", 1))
        gold = int(state.get("gold", 0))
        shop = state.get("shop", {})
        self.reset_for_wave(wave)

        items: List[Dict[str, Any]] = shop.get("items", [])
        reroll_price = int(shop.get("reroll_price", 0))
        free_rerolls = int(shop.get("free_rerolls", 0))
        stats_summary = shop.get("stats", {})
        player_weapons: List[Dict[str, Any]] = stats_summary.get("weapons", [])
        stats: Dict[str, float] = stats_summary.get("values", {})

        active_items = [it for it in items if it.get("active", False)]
        scored: List[Tuple[float, Dict[str, Any]]] = [
            (self.score_shop_item(it, wave, gold, player_weapons, stats), it)
            for it in active_items
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)

        # Threshold tuned for Nightmare (don't buy garbage, rush weapons early)
        min_buy_score = 10.0 if (wave <= 4 and len(player_weapons) < 6) else 14.0

        # 1. Buy the best affordable item above threshold
        for sc, it in scored:
            val = int(it.get("value", 9999))
            if sc >= min_buy_score and gold >= val:
                tag = "武器" if it.get("is_weapon") else "道具"
                return (
                    {"cmd": "shop_buy", "index": int(it["index"])},
                    f"买入{tag}【{it.get('name', it.get('id'))}】({val}金, 评分{sc:.0f})",
                )

        # 2. If there's a free reroll and nothing awesome left affordable, use it
        if free_rerolls > 0 and self._rerolls_this_wave < 12:
            self._rerolls_this_wave += 1
            return ({"cmd": "shop_reroll"}, "白嫖一次免费刷新！")

        # 3. Lock super high-value unaffordable item before leaving/rerolling
        for sc, it in scored:
            val = int(it.get("value", 9999))
            if sc >= 34.0 and gold < val and not it.get("locked", False):
                return (
                    {"cmd": "shop_lock", "index": int(it["index"])},
                    f"手头紧先锁住神装【{it.get('name', it.get('id'))}】(评分{sc:.0f})",
                )

        # 4. Smart reroll budget (keep some gold if already happy, roll harder mid/late)
        max_rerolls = 3 if wave <= 3 else (5 if wave <= 9 else 8)
        can_afford_reroll = gold >= reroll_price + (12 if wave <= 6 else 18)
        if can_afford_reroll and self._rerolls_this_wave < max_rerolls and reroll_price <= max(18, wave * 4):
            self._rerolls_this_wave += 1
            return (
                {"cmd": "shop_reroll"},
                f"刷新商店碰碰运气 ({reroll_price}金, 第{self._rerolls_this_wave}次)",
            )

        # 5. Ready for next wave!
        return ({"cmd": "shop_go"}, f"整备完毕，迎战第 {wave + 1} 波噩梦！")

    def decide_upgrade_action(self, state: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        """Return (command_dict, explanation_text) for UpgradesUI (level-up or crate)."""
        wave = int(state.get("wave", 1))
        gold = int(state.get("gold", 0))
        upg = state.get("upgrades", {})
        stats_summary = upg.get("stats", {})
        stats: Dict[str, float] = stats_summary.get("values", {})

        # Crate / Item drop screen
        if upg.get("showing_item") and upg.get("item"):
            item = upg["item"]
            sc = self._score_effects(str(item.get("effects_text", "")), wave, stats)
            sc += self._score_item_keywords(str(item.get("id", "")))
            sc += int(item.get("tier", 0)) * 6.0
            if sc >= -4.0:
                return (
                    {"cmd": "crate_take"},
                    f"箱子开出【{item.get('name', item.get('id'))}】，直接拿下！",
                )
            return (
                {"cmd": "crate_discard"},
                f"箱子【{item.get('name', item.get('id'))}】不太合算，回收换钱！",
            )

        # Level-up choices
        choices: List[Dict[str, Any]] = upg.get("choices", [])
        if not choices:
            return ({"cmd": "ping"}, "等待升级选项加载...")

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ch in choices:
            sc = self._score_effects(str(ch.get("effects_text", "")), wave, stats)
            sc += int(ch.get("tier", 0)) * 8.0
            scored.append((sc, ch))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        best_sc, best_ch = scored[0]
        reroll_price = int(upg.get("reroll_price", 999))
        if best_sc < 6.0 and gold >= reroll_price + 10 and reroll_price <= 8:
            return ({"cmd": "upgrade_reroll"}, f"升级选项一般，{reroll_price}金重随一波！")

        return (
            {"cmd": "upgrade_choose", "index": int(best_ch["index"])},
            f"升级选择【{best_ch.get('name', best_ch.get('id'))}】(评分{best_sc:.0f})",
        )
