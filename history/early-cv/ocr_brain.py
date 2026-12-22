"""v2 OCR Shop, Level-Up Upgrade, Crate & Menu Brain using RapidOCR + pixel price check.

Major v2 upgrades over v1:
  - Pure Ranged build lock (strongly prefers 弹弓 / 枪械 / 十字弓 / 投掷; hard-bans melee clutter)
  - Real regex +/- stat value parser (penalizes negative stats like -护甲 / -速度 / -最大生命!)
  - BGR red-price pixel detector (never wastes clicks on unaffordable red-priced items)
  - Automatic Lock for unaffordable S-tier items & weapons
  - Smart Reroll for garbage shops (respects wave cap and white/affordable reroll button)
  - Dynamic wave-aware stat weights (survival + weapons + harvesting early, armor + sustain + DPS mid/late)
"""
import re
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from cv_bot.weapon_db import lookup_weapon, weapon_synergy_bonus

_NORM_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")


def _clean_key(col: int, text: str) -> str:
    """Punctuation-proof dedupe key per shop column (prevents OCR jitter double-lock)."""
    core = _NORM_RE.sub("", text)[:8]
    return f"c{col}:{core}"

# Exact weapon whitelist (pure ranged synergy!)
RANGED_WEAPON_SCORES: List[Tuple[str, float]] = [
    ("弹弓", 55.0),
    ("冲锋枪", 52.0),
    ("霰弹枪", 48.0),
    ("左轮", 44.0),
    ("手枪", 36.0),
    ("激光枪", 48.0),
    ("十字弓", 38.0),
    ("医疗枪", 42.0),
    ("碎纸机", 42.0),
    ("加特林", 65.0),
    ("链枪", 65.0),
    ("火箭筒", 55.0),
    ("核弹", 58.0),
    ("飞镖", 34.0),
    ("手里剑", 40.0),
    ("喷火器", 44.0),
    ("电击枪", 38.0),
]

# Hard-ban melee/unmatched clutter so ranged damage never gets diluted
BANNED_WEAPON_WORDS: List[str] = [
    "树枝", "短斧", "刺棍", "石头", "砍刀", "拳头", "刀片", "小刀", "长矛",
    "魔杖", "法杖", "螺丝刀", "扳手", "剪刀", "盾牌", "尖牙", "木棍", "铁锤",
    "巨剑", "利剑", "锤子", "锯子", "手套", "火把", "铁爪",
]

# S-tier and high-synergy passive items
ITEM_KEYWORD_BONUS: List[Tuple[str, float]] = [
    ("咖啡", 42.0),
    ("优惠券", 42.0),
    ("头巾", 44.0),
    ("弹跳", 44.0),
    ("铁砧", 50.0),
    ("缓步动物", 40.0),
    ("仙女", 40.0),
    ("皇冠", 42.0),
    ("可爱猴子", 30.0),
    ("萌萌猴", 28.0),
    ("医疗", 26.0),
    ("存钱罐", 24.0),
    ("金属探测", 26.0),
    ("树木", 22.0),
    ("背包", 20.0),
    ("眼镜", 16.0),
    ("墨镜", 22.0),
    ("肾上腺素", 26.0),
    ("蜘蛛", 28.0),
    ("章鱼", 26.0),
    ("猛犸", 24.0),
    ("巨人腰带", 32.0),
    ("连帽衫", 32.0),
    ("老鼠", 22.0),
    ("温柔外星人", 20.0),
    ("丑牙", 18.0),
    ("象宝宝", 22.0),
    ("肥料", 18.0),
    ("拖拉机", 20.0),
    ("独轮车", 16.0),
    ("柠檬水", 14.0),
    ("蘑菇", 20.0),
    ("蛋糕", 16.0),
    ("护垫", 18.0),
    ("软糖狂战士", 18.0),
]

# Trap / negative-synergy items on Nightmare
TRAP_ITEMS: List[Tuple[str, float]] = [
    ("镣铐", -28.0),
    ("玻璃大炮", -20.0),
    ("眼罩", -22.0),
    ("酷刑", -20.0),
    ("变色龙", -14.0),
    ("惊恐的洋葱", -10.0),
]

# Stat weights mapped from Chinese UI names
STAT_PATTERNS: List[Tuple[str, float]] = [
    ("护甲", 5.8),
    ("最大生命值", 3.4),
    ("生命再生", 4.6),
    ("生命窃取", 4.2),
    ("远程伤害", 4.8),
    ("攻击速度", 3.2),
    ("伤害", 2.8),
    ("闪避", 3.4),
    ("速度", 3.6),
    ("暴击率", 2.4),
    ("暴击", 2.2),
    ("收获", 3.4),
    ("幸运", 2.4),
    ("范围", 0.9),
    ("近战伤害", -0.2),
    ("元素伤害", 0.4),
    ("工程学", 0.4),
]

_STAT_RE = re.compile(r"([+\-−])\s*(\d+)\s*%?\s*(最大生命值|生命再生|生命窃取|远程伤害|近战伤害|元素伤害|攻击速度|暴击率|暴击|工程学|范围|护甲|闪避|速度|幸运|收获|伤害)")


def score_stat_text(text: str, wave: int = 1) -> float:
    """Parse exact +X / -X stat modifiers from Chinese text and compute weighted score."""
    total = 0.0
    for sign_ch, num_str, stat_name in _STAT_RE.findall(text):
        sign = 1.0 if sign_ch == "+" else -1.0
        val = float(num_str) * sign
        w = 1.0
        for name, base_w in STAT_PATTERNS:
            if name == stat_name:
                w = base_w
                break
        # Dynamic wave scaling
        if stat_name == "收获":
            w = 4.6 if wave <= 5 else (2.4 if wave <= 10 else 0.2)
        elif stat_name == "护甲":
            w = 6.2 if wave <= 8 else 5.2
        elif stat_name in ("生命再生", "生命窃取"):
            w = 4.8 if wave >= 3 else 4.0
        # Penalize negative stats slightly harder on Nightmare (avoid crippling speed/armor/HP)
        if val < 0 and stat_name in ("护甲", "速度", "最大生命值"):
            total += val * w * 1.45
        else:
            total += val * w
    return total


def is_region_red_text(bgr_1280: np.ndarray, cx: int, cy: int, rx: int = 44, ry: int = 18) -> bool:
    """Return True if the price text around (cx, cy) on a 1280x800 frame is RED (unaffordable)."""
    h, w = bgr_1280.shape[:2]
    x1, x2 = max(0, cx - rx), min(w, cx + rx)
    y1, y2 = max(0, cy - ry), min(h, cy + ry)
    if x2 <= x1 or y2 <= y1:
        return False
    roi = bgr_1280[y1:y2, x1:x2]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    red_px = int(np.sum((r > 175) & (g < 100) & (b < 100)))
    return red_px >= 28


class OCRBrain:
    def __init__(self) -> None:
        self.ocr = RapidOCR()

    def scan(self, bgr_full: np.ndarray, width: int = 1280, height: int = 800) -> List[Tuple[int, int, str, float]]:
        small = cv2.resize(bgr_full, (width, height), interpolation=cv2.INTER_AREA)
        res, _ = self.ocr(small)
        out = []
        for box, txt, conf in (res or []):
            cx = int(sum(p[0] for p in box) / 4)
            cy = int(sum(p[1] for p in box) / 4)
            out.append((cx, cy, str(txt).strip(), float(conf)))
        return out

    def classify_screen(self, items: List[Tuple[int, int, str, float]]) -> str:
        texts = " ".join(t for _, _, t, _ in items)
        if "重新挑战当前的敌袭" in texts or ("战败" in texts and "重新挑战" in texts):
            return "retry_wave"
        if "结束本轮游戏" in texts or ("继续" in texts and "重新开始" in texts and "战败" not in texts and "胜利" not in texts):
            return "pause"
        if any(k in texts for k in ["已阵亡", "游戏结束", "你赢了", "胜利", "通关"]) or ("战败" in texts and "返回主菜单" in texts):
            return "end_run"
        if "角色选择" in texts:
            return "character_select"
        if "难度选择" in texts:
            return "danger_select"
        if any(k in texts for k in ["升级!", "升级！", "拿取", "回收", "选择"]):
            if "商店" not in texts and "出发" not in texts:
                return "upgrades"
        if any(k in texts for k in ["商店", "出发", "购买"]):
            return "shop"
        if "升级" in texts and "商店" not in texts:
            return "upgrades"
        if "BROTATO" in texts.upper() or ("开始" in texts and "退出" in texts):
            return "title"
        return "unknown"

    def find_button(
        self,
        items: List[Tuple[int, int, str, float]],
        keywords: List[str],
        min_y: int = 0,
        max_y: int = 800,
    ) -> Optional[Tuple[int, int, str]]:
        for cx, cy, txt, conf in items:
            if conf < 0.55 or not (min_y <= cy <= max_y):
                continue
            for kw in keywords:
                if kw in txt:
                    return cx, cy, txt
        return None

    def pick_best_upgrade(self, items: List[Tuple[int, int, str, float]], wave: int = 1) -> Tuple[int, int, str]:
        """Pick best upgrade card using real +/- stat scoring (or exact Take button on crate)."""
        for cx, cy, txt, conf in items:
            t = txt.strip()
            if conf >= 0.55 and 350 <= cy <= 680 and len(t) <= 6 and t in ("拿取", "拿走", "保留", "拾取"):
                return cx, cy, f"拿取箱子({t})"
        texts_all = " ".join(t for _, _, t, _ in items)
        if "发现道具" in texts_all or "回收" in texts_all:
            return 495, 495, "拿取箱子(默认坐标)"

        col_texts = ["", "", "", ""]
        col_btns = [None, None, None, None]
        for cx, cy, txt, conf in items:
            if cy < 150 or cy > 620 or cx > 985:
                continue
            col = min(3, max(0, (cx - 15) // 242))
            col_texts[col] += " " + txt
            if "选择" in txt:
                col_btns[col] = (cx, cy)

        best_col = 0
        best_score = -1e9
        for i in range(4):
            t = col_texts[i]
            if not t.strip():
                continue
            sc = score_stat_text(t, wave=wave)
            # Slight fallback tie-breaker for partial OCR
            if sc == 0.0:
                for kw, w in [("护甲", 18), ("最大生命", 14), ("生命再生", 16), ("远程伤害", 16), ("速度", 14), ("攻击速度", 12), ("闪避", 12), ("收获", 12)]:
                    if kw in t:
                        sc += w
            if sc > best_score:
                best_score = sc
                best_col = i

        if col_btns[best_col]:
            bx, by = col_btns[best_col]
            return bx, by, f"升级卡#{best_col + 1}(分{best_score:.1f})"
        return 132 + best_col * 242, 495, f"升级卡#{best_col + 1}"

    def _score_shop_card(self, text: str, wave: int) -> float:
        # Check melee weapon hard-ban
        for bad_w in BANNED_WEAPON_WORDS:
            if bad_w in text and ("伤害" in text or "冷却" in text or "范围" in text):
                return -80.0

        sc = score_stat_text(text, wave=wave)

        # Consult built-in weapon scaling DB (solves OCR icon blind spot!)
        w_info = lookup_weapon(text)
        if w_info is not None:
            sc += weapon_synergy_bonus(w_info, preferred_scaling="远程伤害", preferred_set="原始")
            if wave <= 5:
                sc += 16.0  # rush 6 ranged weapons ASAP
        else:
            for kw, w in RANGED_WEAPON_SCORES:
                if kw in text:
                    sc += w
                    if wave <= 5:
                        sc += 16.0
                    break

        # Item synergies & traps
        for kw, w in ITEM_KEYWORD_BONUS:
            if kw in text:
                sc += w
        for kw, w in TRAP_ITEMS:
            if kw in text:
                sc += w

        if "原始" in text and "伤害" in text and w_info is None and not any(rw in text for rw, _ in RANGED_WEAPON_SCORES):
            sc -= 50.0
        return sc

    def decide_shop_click(
        self,
        items: List[Tuple[int, int, str, float]],
        buys_done: int,
        skip_labels: Optional[Dict[str, int]] = None,
        bgr_full: Optional[np.ndarray] = None,
        wave: int = 1,
        rerolls_done: int = 0,
    ) -> Tuple[int, int, str, str, str]:
        """Return (x_1280, y_800, description, action_type, card_key).

        action_type in {"buy", "lock", "reroll", "go"}.
        """
        skip_labels = skip_labels or {}
        bgr_1280 = cv2.resize(bgr_full, (1280, 800), interpolation=cv2.INTER_AREA) if bgr_full is not None else None
        go_btn = self.find_button(items, ["出发", "下一波", "开始第"], min_y=550)
        reroll_btn = self.find_button(items, ["刷新", "重随"], min_y=40, max_y=140)

        # Group the 4 shop cards (excluding right stats panel x > 985)
        card_texts = ["", "", "", ""]
        card_price_btns = [None, None, None, None]
        card_lock_btns = [None, None, None, None]
        card_locked = [False, False, False, False]

        for cx, cy, txt, conf in items:
            if cy < 130 or cy > 640 or cx < 20 or cx > 985:
                continue
            col = min(3, max(0, (cx - 20) // 240))
            if "已锁定" in txt or "解锁" in txt:
                card_locked[col] = True
                continue
            if "锁定" in txt:
                card_lock_btns[col] = (cx, cy)
                continue
            if "禁用" in txt:
                continue
            card_texts[col] += " " + txt
            if (txt.isdigit() and 360 <= cy <= 560) or "购买" in txt:
                card_price_btns[col] = (cx, cy)

        # Evaluate each card
        affordable_buys = []
        lock_candidates = []
        if buys_done < 7:
            for i in range(4):
                t = card_texts[i].strip()
                if not t:
                    continue
                card_key = _clean_key(i, t)
                col_lock_key = f"locked_col:{i}"
                if skip_labels.get(card_key, 0) >= 1:
                    continue
                sc = self._score_shop_card(t, wave=wave)
                pbtn = card_price_btns[i] or (140 + i * 240, 465)
                is_unaffordable = False
                if bgr_1280 is not None:
                    is_unaffordable = is_region_red_text(bgr_1280, pbtn[0], pbtn[1])

                if is_unaffordable:
                    if (
                        sc >= 38.0
                        and not card_locked[i]
                        and not skip_labels.get(col_lock_key, 0)
                        and card_lock_btns[i] is not None
                    ):
                        lock_candidates.append((sc, card_lock_btns[i][0], card_lock_btns[i][1], t[:18], col_lock_key))
                else:
                    min_buy = 12.0 if wave <= 4 else 14.0
                    if sc >= min_buy:
                        affordable_buys.append((sc, pbtn[0], pbtn[1], t[:18], card_key))

        # 1. Buy best affordable card
        if affordable_buys:
            affordable_buys.sort(key=lambda x: x[0], reverse=True)
            sc, bx, by, label, card_key = affordable_buys[0]
            return bx, by, f"买入【{label}】(分{sc:.0f})", "buy", card_key

        # 2. Lock unaffordable S-tier item/weapon before rerolling or leaving
        if lock_candidates:
            lock_candidates.sort(key=lambda x: x[0], reverse=True)
            sc, lx, ly, label, card_key = lock_candidates[0]
            return lx, ly, f"锁定神装【{label}】(分{sc:.0f})", "lock", card_key

        # 3. Smart reroll when shop is weak and reroll button is affordable (not red)
        max_rerolls = 2 if wave <= 3 else (4 if wave <= 10 else 6)
        if reroll_btn and rerolls_done < max_rerolls:
            rx, ry, rtxt = reroll_btn
            reroll_red = is_region_red_text(bgr_1280, rx, ry, rx=65, ry=20) if bgr_1280 is not None else False
            if not reroll_red:
                return rx, ry, f"刷新商店({rtxt}, 第{rerolls_done + 1}次)", "reroll", ""

        # 4. Go to next wave!
        if go_btn:
            return go_btn[0], go_btn[1], "点击出发进入下一波", "go", ""
        return 1120, 680, "点击出发(默认坐标)", "go", ""
