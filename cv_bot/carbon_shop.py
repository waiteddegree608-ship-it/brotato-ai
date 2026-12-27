"""Carbon Stat-Aware Shop, Upgrade, Crate & Pure-Slingshot Economy Brain.

Fixes every strategic & UI flaw of the old OCR brain:
  1. Purchase Execution Order Law: Discount/economy multipliers (`优惠券`, `回收装置`, `存钱罐`)
      ALWAYS execute at Priority Tier 0 BEFORE buying weapons or items on the same screen!
  2. Live Right-Panel `属性` OCR Reader: parses actual current Max HP, HP Regen, Lifesteal,
     % Damage, Ranged Damage, Attack Speed, Crit, Armor, Dodge, Speed, Luck, and Harvesting
     so stat weights adapt dynamically to real deficits & caps (e.g. Dodge cap 60%, Speed floor!).
  3. Pure 6x `弹弓` (`Slingshot`) Weapon-Pool Lock: keeps 100% weapon-pool purity so Brotato's
     shop RNG floods us with `弹弓`s for +15 Max HP Primitive synergy and fast Tier-2/3/4 combines!
  4. Pixel-Verified Lock State (`is_lock_button_active`): inspects the silver-grey locked button
     fill (`mean_gray > 95`) so it NEVER double-toggles a locked card!
  5. Exact Gold & Reroll Cost Discipline: never wastes gold rerolling when broke.
"""
import re
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from cv_bot.item_db import ITEM_DB, lookup_item

_NORM_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
_STAT_MOD_RE = re.compile(
    r"([+\-−十])\s*(\d+)\s*%?\s*(最大生命值|生命再生|生命窃取|远程伤害|近战伤害|元素伤害|攻击速度|暴击率|暴击|工程学|范围|护甲|闪避|速度|幸运|收获|伤害)"
)
_PRICE_NUM_RE = re.compile(r"(\d+)")
_FULLWIDTH_TRANS = str.maketrans("０１２３４５６７８９＋－", "0123456789+-")

# Priority Tier 0: MUST buy BEFORE spending gold on other cards on the same screen!
DISCOUNT_FIRST_ITEMS = ("优惠券",)

# Core Weapon (#1 priority: 6x Slingshot for bouncing AoE + Primitive MaxHP set bonus!)
CORE_WEAPON_NAME = "弹弓"

_MELEE_PRIMITIVE = ("尖牙", "短斧", "火把", "矛", "木棍", "石头", "树枝", "仙人掌", "骨", "棍", "近战")


def is_sling_text(t: str) -> bool:
    """Slingshot detection that stays correct for characters able to roll melee primitive weapons."""
    if CORE_WEAPON_NAME in t:
        return True
    if "原始" not in t or not ("伤害：" in t or "伤害:" in t or "冷却" in t):
        return False
    if "标枪" in t or "吹箭" in t:
        return False
    if _os.environ.get("BOT_CHAR", "ranger").lower() == "ranger":
        return True  # Ranger cannot hold melee: keep the original (OCR-tolerant) behavior exactly
    return "远战" in t and not any(m in t for m in _MELEE_PRIMITIVE)


import os as _os
_GOLEM = _os.environ.get("BOT_CHAR", "").lower() == "golem"  # 魔像: cannot heal -> sustain stats worthless, HP/armor scale +33%
_SUSTAIN_ONLY_ITEMS = ("磨刀石", "蝙蝠", "小蝙蝠", "水蛭", "血蛭", "触手", "花园", "柠檬水", "萌萌猴", "可爱猴子", "再生药水", "肉盾", "蛋糕隐", "患者")


def _armor_target(wave: int) -> int:
    return 0 if wave <= 2 else (2 if wave <= 4 else (4 if wave <= 6 else (7 if wave <= 8 else (10 if wave <= 11 else (13 if wave <= 14 else 17)))))


_DEF_MODE = _os.environ.get("BOT_DEF", "0")  # 0=original logic (default), 1=armor/HP targets + offense damping (tested WORSE: median W7), 2=armor/HP targets only
_DEF_ON = _DEF_MODE in ("1", "2")


# High-synergy S-tier Ranged weapons allowed when weapons_owned < 6:
# Every single one scales massively with flat 远程伤害 + %攻击速度 + %生命窃取 (removed weak 5-dmg Tier-1 Shredder/Blowgun!)
BACKUP_RANGED_WEAPONS: Tuple[Tuple[str, float], ...] = (
    ("冲锋枪", 116.0),
    ("医疗枪", 116.0),
    ("双管霰弹枪", 114.0),
    ("霰弹枪", 112.0),
    ("左轮", 108.0),
    ("激光枪", 106.0),
    ("加特林", 125.0),
    ("核弹", 122.0),
    ("火箭筒", 115.0),
    ("狙击枪", 108.0),
    ("手枪", 92.0),
)

# Weapons with "远战" range tag that do NOT scale well with flat 远程伤害 (skip so slots go to Slingshot & S-tier guns!)
ELEMENTAL_ONLY_RANGED = ("魔杖", "喷火器", "电击枪", "火球", "等离子", "手里剑", "飞镖", "十字弓", "幽魂节杖", "粉碎者", "吹箭", "冰锥", "水枪", "粒子加速器", "土豆发射器")

# All other weapons (recognized by having "伤害：" + "冷却"/"范围" on card) are skipped!
OTHER_WEAPON_NAMES = (
    "树枝", "短斧", "刺棍", "石头", "砍刀", "拳头", "刀片", "小刀", "长矛",
    "魔杖", "法杖", "螺丝刀", "扳手", "剪刀", "盾牌", "尖牙", "木棍", "铁锤",
    "巨剑", "利剑", "锤子", "锯子", "手套", "火把", "铁爪", "电击枪", "喷火器",
    "手枪", "左轮", "冲锋枪", "霰弹枪", "激光枪", "十字弓", "医疗枪", "碎纸机",
    "飞镖", "手里剑", "吹箭", "冰锥", "盗贼匕首", "仙人掌棍", "弹弓"
)

# Exact official `.pck`-decoded Knockback table (100% immune to RapidOCR stat-icon noise between `-3` and `击退`!):
ITEM_KNOCKBACK: Dict[str, int] = {
    "异变": -3,
    "磨刀石": -3,
    "酸液": -2,
    "旗帜": -5,
    "尖头子弹": -3,
    "灯笼": 15,
    "异形之舌": 1,
    "拳击手套": 3,
    "巨臂": 3,
    "线圈": 5,
    "猛犸": 5,
    "齿轮": 1,
    "黑带": 3,
    "路障": 3,
}

# High-impact passive items for 6x Slingshot Nightmare build (Simplified Chinese UI)
PASSIVE_ITEM_BONUSES: List[Tuple[str, float]] = [
    ("优惠券", 58.0),
    ("跳弹", 148.0),      # Official Simplified Chinese name of Ricochet (+1 0%-falloff bounce on all 6 Slingshots)!
    ("弹跳", 148.0),      # Extra 0%-falloff auto-aimed bounce!
    ("海盗眼罩", 58.0),   # DLC Crit -> +1 Piercing after all bounces!
    ("鱼钩", 38.0),       # DLC Pity-curse multiplier!
    ("头巾", 28.0),       # Pierces + bounces multiply total Lifesteal hit checks across Nightmare hordes!
    ("铁砧", 92.0),
    ("社区支持", 156.0),  # +1% Attack Speed per living enemy (+25..45% AS in Nightmare hordes = S++ Tier-3 Unique!)
    ("带胡子的婴儿", 72.0),
    ("再生药水", 68.0),   # Doubles low-HP Regen & boosts consumable heal!
    ("石头皮肤", 52.0),
    ("咖啡", 10.0),       # Stat modifier (+10% atk spd -2% dmg) already scored; avoid double-counting over Ranged/Armor!
    ("萌萌猴", 98.0),     # Best reliable heal while vacuuming 45+ coins/wave (1st monkey = +68 net after -1 Ranged; 2nd+ capped at +4)!
    ("可爱猴子", 98.0),
    ("水熊虫", 82.0),     # Official Simplified Chinese name of Tardigrade (nullifies 1 hit per wave)!
    ("缓步动物", 78.0),   # Nullifies 1 hit per wave on Nightmare!
    ("花园", 78.0),       # Spawns healing fruit every 15s -> S++ Ranger multi-channel burst sustain!
    ("王冠", 46.0),       # Official Simplified Chinese name of Crown!
    ("皇冠", 46.0),
    ("肾上腺素", 84.0),   # +5% dodge & 50% chance to heal 5 HP on dodge -> S++ Unique Nightmare sustain!
    ("连帽衫", 44.0),
    ("巨型带", 78.0),     # Official Simplified Chinese name of Giant Belt (10% Boss/Elite current HP on Crit)!
    ("巨人腰带", 78.0),   # Crits deal 10% of Boss/Elite current HP -> melts Nightmare Elites & W20 Bosses!
    ("鱼饵", 52.0),       # Official item_lure ('鱼饵'): +2 HP Regen & spawns 2 Looters next wave = 2 FREE Crates!
    ("狩猎战利品", 86.0), # 33% chance for +1 gold on every Crit kill -> massive snowball on 6x bouncing Slingshots!
    ("南瓜", 28.0),       # +15% Pierce damage ONLY (gated below on actually owning Pierce like 头巾/海盗眼罩/尖头子弹!)
    ("回收装置", 54.0),   # +35% crate recycle gold (pays for itself across 4-6 Nightmare crates in Waves <=9)!
    ("鳍", 22.0),         # +10% Speed +3% Lifesteal (-8 Luck minor in late game)!
    ("头部创伤", 18.0),   # +10% Damage -4% Attack Speed (multiplicative late-game damage scaler)!
    ("合金", 26.0),       # +3 Melee +3 Ranged +5% Crit +5% Dodge!
    ("四叶草", 14.0),
    ("皮革背心", 12.0),   # +2护甲 +6%闪避 already scored dynamically!
    ("金属板", 12.0),     # +2护甲 already scored dynamically!
    ("翅膀", 10.0),       # +10%速度 already scored dynamically!
    ("头盔", 10.0),       # +1护甲 already scored dynamically!
    ("勋章", 18.0),
    ("无檐小便帽", 6.0),  # +4%速度 already scored dynamically!
    ("蜘蛛", 24.0),
    ("章鱼", 22.0),
    ("存钱罐", 62.0),     # S++ Compounding engine (+20% unspent materials every wave up to Wave 20)!

    ("金属探测器", 16.0),
    ("生成更多树木", 24.0),
    ("伐木工人衬衫", 8.0),
    ("背包", 14.0),
    ("肥料", 24.0),     # +8 Harvesting (-1 Melee is 100% FREE on Ranger!) -> S-tier W1-5 compounding economy!
    ("柠檬水", 28.0),     # +1 Consumable heal -> essential healing multiplier on Ranger!
    ("外星小黄瓜", 24.0),
    ("奇怪的食物", 28.0),
    ("怪异食物", 28.0),
    ("怪异的食物", 28.0),
    ("护垫", 36.0),       # Huge synergy with Piggy Bank principal reserve (+1 Max HP per 80/100 materials)!
    ("墨镜", 4.0),
    ("小型弹匣", 16.0),   # +2远程 +10%攻速 already scored dynamically!
    ("异变", 12.0),       # +1远程 already scored dynamically!
    ("镜片", 12.0),       # +1远程 already scored dynamically!
    ("瞄准镜", 18.0),     # +2远程 + Crit/Range synergy!
    ("触手", 76.0),       # +3% Crit & 20% chance to heal 1 HP on Crit kill -> S++ multi-bounce Crit sustain engine (key to Iter63_W18!)!
    ("水蛭", 26.0),       # Strong sustain item (+2% Lifesteal, -HP Regen is FREE on Ranger)!
    ("血蛭", 26.0),
    ("蝙蝠", 24.0),       # +2% Lifesteal (-Harvesting minor) -> key early Lifesteal source on Ranger!
    ("小蝙蝠", 24.0),
    ("磨刀石", 30.0),     # +4% Lifesteal -> S-tier multi-bounce Slingshot sustain!
    ("网络球", 18.0),
    ("丑牙", 148.0),      # S+++ #1 Anti-Pursuer keystone: -3% enemy speed/hit up to -30% -> neuters 600-spd Pursuers to 420!
    ("敌人时能使其速度", 148.0),  # OCR-split fallback when RapidOCR drops '丑' on Ugly Tooth crate/shop card!
    ("银质子弹", 54.0),   # Official Simplified Chinese name of Silver Bullet (+25% damage to Elites & Bosses)!
    ("银弹", 54.0),       # +25% damage to Elites & Bosses (critical for Waves 11/14/17/20)!
    ("穿甲弹", 44.0),
    ("Retromation", 68.0),
    ("背心", 12.0),
    ("幻影", 24.0),
    ("溜冰鞋", 10.0),
    ("机械臂", 40.0),
    ("夜视镜", 34.0),
    ("危险的兔子", 34.0), # +1 free shop reroll every single wave!
    ("蜗牛", 56.0),       # -8% ALL enemy speed -> direct Wiki counter to Wave 11-20 Pursuer acceleration!
    ("异形之舌", 30.0),   # +30% pickup range (greedy gold vacuum!) (+1 Knockback scored dynamically below!)
    ("拳击手套", 4.0),    # +3 Knockback is ALREADY scored dynamically by Smooth Knockback Dip-and-Recover (avoid double-counting to 109 pts at 远:3, Iter15_W8 fix!)
    ("灯笼", 42.0),       # +50 Range +10% Damage + 75% Fog Visibility (+15 Knockback scored dynamically below!)
]

TRAP_ITEMS: List[Tuple[str, float]] = [
    ("奇怪的幽灵", -500.0),   # Starts next wave at 1 HP -> deadly on Nightmare!
    ("手铐", -150.0),         # Caps Max HP -> deadly in Waves 10-20!
    ("以1点生命值开始", -500.0),
    ("1点生命值开始", -500.0),
    ("三角形之力", -200.0),
    ("三角之力", -200.0),     # Official Simplified Chinese name of Triangle of Power!
    ("镣铐", -60.0),
    ("玻璃大炮", -45.0),
    ("酷刑", -180.0),
    ("拷问", -180.0),          # Official Simplified Chinese name of Torture (blocks all other healing)!
    ("怪异的幽灵", -220.0),    # Starts next wave at 1 HP -> instant Nightmare death!
    ("1点生命值开始", -220.0),
    ("腐肉", -140.0),          # Costs 65g for 0 immediate stats AND dyes the white potato monster-burgundy!
    ("血淋淋的手", -180.0),
    ("献血", -180.0),          # Official Simplified Chinese name of Blood Donation (1 dmg/sec self-bleed)!
    ("捐血", -180.0),          # Takes 1 damage/sec -> strips Tardigrade & kills on low HP!
    ("每秒受到", -180.0),      # Catches '每秒受到 1 点伤害' even when RapidOCR splits around the damage icon!
    ("外星绅士", -145.0),     # +5%/+10% enemies on Nightmare spawns extra Slasher Eggs & Pursuers in W11 Elite!
    ("幼年异形", -85.0),      # +5% enemies on Nightmare!
    ("温柔的外星人", -145.0),
    ("温柔外星人", -145.0),
    ("老鼠", -145.0),         # +10% enemies on Nightmare right before Horde waves + 125g price trap!
    ("+10%敌人", -145.0),
    ("+10% 敌人", -145.0),
    ("+5%敌人", -95.0),
    ("+5% 敌人", -95.0),
    ("仙女", 42.0),         # Verified live on Wave 7 right-panel: Ranger only blocks Regen LEVEL-UPS; shop items grant full HP Regen!
    ("医疗箱", 52.0),
    ("急救包", 52.0),
    ("再生药水", 34.0),
    ("诱饵", -200.0),         # Official Simplified Chinese name of Bait (item_bait: spawns extra Lamprey chargers next wave)!
    ("出现特殊敌人", -200.0),
    ("芹菜茶", -250.0),       # Doubles (+100%) all Nightmare enemy HP next wave -> instant DPS wall!
    ("敌人生命值", -250.0),
    ("尖头子弹", -65.0),      # -70% pierce damage on Slingshot forfeits 100%-dmg auto-aimed bounce on isolated Eggs/Chargers!
    ("雕像", -90.0),          # 'Standing still +40% atk spd, -10% speed' -> pure -10% speed trap for kiting AI!
    ("路障", -60.0),          # 'Standing still +8 armor, -5% speed' -> pure -5% speed trap!
    ("软糖狂战士", -25.0),    # Costs precious early Armor (-1 护甲)!
    ("变色龙", -20.0),
    ("改进工具", -62.0),      # 122g Engineering turret item — pure Slingshot has ZERO offensive structures!
    ("你的构筑物", -65.0),    # Official Simplified Chinese wording on 一堆书 ('你的构筑物可以暴击'), spares 花园!
    ("构筑物的", -65.0),
    ("每个构筑物", -65.0),
    ("一堆书", -65.0),
    ("构造物", -42.0),
    ("构建物", -42.0),        # Official Simplified Chinese wording ('+10% 构建物的攻击速度' on 机械黄蜂)!
    ("机械黄蜂", -36.0),
    ("口袋工厂", -65.0),
    ("炮塔", -50.0),
    ("地雷", -50.0),
    ("泰勒", -55.0),
    ("惊恐的洋葱", -18.0),
    ("和平主义者", -40.0),
    ("异形虫", -75.0),        # Permanently nerfs EVERY green fruit heal by -1 HP -> deadly sustain trap!
    ("利爪树", -22.0),        # Overpriced +1 Melee / +3% Crit / -1 Max HP trap on Ranger!
    ("刺猬", -45.0),          # Overpriced +2 Melee/+1 Ranged hybrid that drains HP Regen (60g waste in Iter45_W5 & Iter46_W7)!
    ("蛋糕", -22.0),          # Low-efficiency +3 HP / -1..-3% Damage filler that bleeds %Damage negative!
    ("辣酱", -38.0),          # Elemental-burn consumable explosion item (0 Elemental on Ranger -> overpriced retail +3 HP lock trap in Iter12_W7 & Iter45_W8!)
]

# IMPORTANT: Ordered longest-first so "伤害" NEVER swallows "远程伤害" / "近战伤害" / "元素伤害"!
RIGHT_PANEL_STATS = [
    "最大生命值", "生命再生", "生命窃取", "近战伤害", "远程伤害",
    "元素伤害", "攻击速度", "暴击率", "工程学", "范围", "护甲",
    "闪避", "速度", "幸运", "收获", "伤害",
]


def _clean_key(col: int, text: str) -> str:
    core = _NORM_RE.sub("", text)[:10]
    return f"c{col}:{core}"


def is_region_red_text(
    bgr_1280: np.ndarray, cx: int, cy: int, rx: int = 44, ry: int = 18, min_red_px: int = 26
) -> bool:
    h, w = bgr_1280.shape[:2]
    x1, x2 = max(0, cx - rx), min(w, cx + rx)
    y1, y2 = max(0, cy - ry), min(h, cy + ry)
    if x2 <= x1 or y2 <= y1:
        return False
    roi = bgr_1280[y1:y2, x1:x2]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    return int(np.sum((r > 175) & (g < 100) & (b < 100))) >= min_red_px


def is_lock_button_visually_locked(bgr_1280: np.ndarray, lx: int, ly: int) -> bool:
    """In Brotato UI, ONLY a genuinely locked button has BOTH a bright fill (med_g > 130) AND the dark padlock icon on its right end!"""
    h, w = bgr_1280.shape[:2]
    col = min(3, max(0, (lx - 20) // 240))
    ccx = 134 + col * 242
    x1, x2 = max(0, ccx - 75), min(w, ccx + 96)
    y1, y2 = max(0, 486 - 12), min(h, 486 + 12)
    if x2 <= x1 or y2 <= y1:
        return False
    roi_gray = cv2.cvtColor(bgr_1280[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    med_g = float(np.median(roi_gray))
    if med_g < 128.0:
        return False
    # Check far-right padlock icon region [ccx+63 : ccx+94] (strictly right of '锁定' text so white hover never triggers!)
    px1, px2 = max(0, ccx + 63 - x1), min(roi_gray.shape[1], ccx + 94 - x1)
    pad_roi = roi_gray[3:-3, px1:px2]
    return pad_roi.size > 0 and int(np.count_nonzero(pad_roi < 105)) >= 16


class CarbonShopBrain:
    def __init__(self, budget: Optional[ object ] = None) -> None:
        self._budget_fn = budget
        self.ocr = RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)
        self.last_stats: Dict[str, int] = {}
        self._last_weapons_owned: int = 1
        self.owned_sidearms: set = set()
        self.has_piggy_bank: bool = False
        self.has_adrenaline: bool = False
        self.has_padding: bool = False
        self.has_handcuffs: bool = False
        self.has_crit_synergy: bool = False
        self.monkey_count: int = 0
        self.garden_count: int = 0
        self.net_knockback: int = 0
        self._pending_merge: bool = False

    @property
    def weapons_owned(self) -> int:
        return int(getattr(self, "_last_weapons_owned", 1))

    def reset_run(self) -> None:
        self._refresh_balance = None
        self.last_stats = {}
        self.owned_sidearms = set()
        self.has_piggy_bank = False
        self.has_adrenaline = False
        self.has_padding = False
        self.has_handcuffs = False
        self.has_crit_synergy = False
        self.monkey_count = 0
        self.garden_count = 0
        self.net_knockback = 0
        self._pending_merge = False
        if hasattr(self, "ocr"):
            setattr(self.ocr, "_persist_locked", {})
            self.ocr._savings = {}

    def scan(self, bgr_1280: np.ndarray) -> List[Tuple[int, int, str, float]]:
        if bgr_1280.shape[1] != 1280 or bgr_1280.shape[0] != 800:
            bgr_1280 = cv2.resize(bgr_1280, (1280, 800), interpolation=cv2.INTER_AREA)
        res, _ = self.ocr(bgr_1280)
        out = []
        for box, txt, conf in (res or []):
            cx = int(sum(p[0] for p in box) / 4)
            cy = int(sum(p[1] for p in box) / 4)
            out.append((cx, cy, str(txt).strip(), float(conf)))
        return out

    def classify_screen(self, items: List[Tuple[int, int, str, float]]) -> str:
        texts = " ".join(t for _, _, t, _ in items)
        if "全屏模式" in texts or ("声音" in texts and "视频" in texts and "辅助功能" in texts):
            return "settings"
        if "是否重新开始" in texts or "是否结束本轮" in texts:
            return "confirm_restart"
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
        if any(k in texts for k in ["升级!", "升级！", "发现道具", "拿取", "选择"]):
            if "商店" not in texts and "出发" not in texts:
                return "upgrades"
        if any(k in texts for k in ["商店", "出发", "购买"]):
            return "shop"
        if "升级" in texts and "商店" not in texts:
            return "upgrades"
        if "BROTATO" in texts.upper() or ("开始" in texts and "退出" in texts):
            return "title"
        return "unknown"

    def parse_right_panel_stats(
        self, items: List[Tuple[int, int, str, float]], bgr_1280: Optional[np.ndarray] = None
    ) -> Dict[str, int]:
        """Parse live stats from the right-hand `属性` panel (`x >= 980`).
        Uses padded 1.6x ROI OCR when bgr_1280 is supplied so single-digit values near x=1238 are never clipped!
        """
        src_items = items
        texts_joined = " ".join(t for _, _, t, _ in items)
        is_shop_layout = ("商店" in texts_joined) or ("出发" in texts_joined)
        px1_rp, px2_rp = (1015, 1272) if is_shop_layout else (735, 998)
        min_cx_rp = 980 if is_shop_layout else 720
        if bgr_1280 is not None:
            if bgr_1280.shape[1] != 1280 or bgr_1280.shape[0] != 800:
                bgr_1280 = cv2.resize(bgr_1280, (1280, 800), interpolation=cv2.INTER_AREA)
            rp = bgr_1280[145:665, px1_rp:px2_rp]
            rp_pad = cv2.copyMakeBorder(rp, 14, 14, 14, 38, cv2.BORDER_CONSTANT, value=(35, 35, 35))
            # Disable RapidOCR 180-deg angle classifier (`use_cls=False`) on the right-hand stats panel:
            # Game UI digits are ALWAYS upright (0 deg); `use_cls=True` flipped single-digit '9' into '6' (Run 190025 W7)!
            rp_up = cv2.resize(rp_pad, None, fx=2.6, fy=1.75, interpolation=cv2.INTER_CUBIC)
            try:
                res_rp, _ = self.ocr(rp_up, use_cls=False)
            except TypeError:
                res_rp, _ = self.ocr(rp_up)
            if res_rp:
                src_items = []
                for box, txt, conf in res_rp:
                    cx = int(sum(p[0] for p in box) / 4 / 2.6) - 14 + px1_rp
                    cy = int(sum(p[1] for p in box) / 4 / 1.75) - 14 + 145
                    src_items.append((cx, cy, str(txt).strip(), float(conf)))

        labels: List[Tuple[int, str]] = []
        numbers: List[Tuple[int, int, int]] = []  # (cy, cx, val)
        for cx, cy, txt, conf in src_items:
            if cx < min_cx_rp or cy < 110 or cy > 675 or conf < 0.45:
                continue
            t_clean = txt.translate(_FULLWIDTH_TRANS).replace("%", "").strip()
            if "|" in t_clean and 155 <= cy <= 215:
                # '40|40' on Max HP row means Handcuffs (`手铐`) capped Max HP -> zero out +MaxHP weight & surge Dodge/Armor!
                self.has_handcuffs = True
                t_clean = t_clean.split("|")[0].strip()
            if re.fullmatch(r"[+\-−]?\d+", t_clean):
                val = int(t_clean.replace("−", "-"))
                if val > 0 and bgr_1280 is not None and is_region_red_text(bgr_1280, cx, cy, rx=22, ry=10, min_red_px=8):
                    val = -val
                numbers.append((cy, cx, val))
            else:
                for st in RIGHT_PANEL_STATS:
                    if st in t_clean:
                        labels.append((cy, st))
                        m_tail = re.search(r"([+\-−]?\d+)\s*$", t_clean)
                        if m_tail:
                            v_tail = int(m_tail.group(1).replace("−", "-"))
                            numbers.append((cy, cx, v_tail))
                        break

        max_plausible = {
            "最大生命值": 260, "范围": 600, "收获": 999, "攻击速度": 260, "伤害": 260, "幸运": 260,
            "生命再生": 110, "生命窃取": 100, "护甲": 90, "闪避": 95, "速度": 120,
            "远程伤害": 140, "近战伤害": 140, "元素伤害": 140, "工程学": 140, "暴击率": 130,
        }
        prev_stats: Dict[str, int] = {
            k: v for k, v in (self.last_stats or {}).items()
            if k.startswith("_") or abs(v) <= max_plausible.get(k, 200)
        }
        fresh_stats: Dict[str, int] = {}
        used_num_idx = set()
        labels_sorted = sorted(labels, key=lambda x: x[0])
        # Pass 1: Exact single-row match (row pitch is ~21px, so genuine single-row numbers have |ny - ly| <= 8px!)
        for ly, name in labels_sorted:
            best_idx = None
            best_dy = 8
            cap_v = max_plausible.get(name, 200)
            for idx_n, (ny, _nx, val) in enumerate(numbers):
                if idx_n in used_num_idx or abs(val) > cap_v:
                    continue
                dy = abs(ny - ly)
                if dy <= best_dy:
                    best_dy = dy
                    best_idx = idx_n
            if best_idx is not None:
                used_num_idx.add(best_idx)
                fresh_stats[name] = numbers[best_idx][2]

        # Pass 2: Handle RapidOCR vertically merging two adjacent 1-digit rows (e.g. green '3' + red '-1' -> '31' at midpoint!)
        for i_l in range(len(labels_sorted) - 1):
            ly1, name1 = labels_sorted[i_l]
            ly2, name2 = labels_sorted[i_l + 1]
            if name1 in fresh_stats or name2 in fresh_stats or not (14 <= (ly2 - ly1) <= 30):
                continue
            mid_y = 0.5 * (ly1 + ly2)
            for idx_n, (ny, nx, val) in enumerate(numbers):
                if idx_n in used_num_idx:
                    continue
                if abs(ny - mid_y) <= 6.5 and 10 <= abs(val) <= 99:
                    used_num_idx.add(idx_n)
                    d1, d2 = abs(val) // 10, abs(val) % 10
                    if d1 > 0 and bgr_1280 is not None and is_region_red_text(bgr_1280, nx, ly1, rx=20, ry=7, min_red_px=6):
                        d1 = -d1
                    if d2 > 0 and bgr_1280 is not None and is_region_red_text(bgr_1280, nx, ly2, rx=20, ry=7, min_red_px=6):
                        d2 = -d2
                    fresh_stats[name1] = d1
                    fresh_stats[name2] = d2
                    break

        # Guard against single-frame green-font OCR misreads (e.g. '38' -> '68' jump of +30 without 2-frame confirmation)
        if "最大生命值" in fresh_stats and "最大生命值" in prev_stats:
            new_hp = fresh_stats["最大生命值"]
            old_hp = prev_stats["最大生命值"]
            if new_hp - old_hp >= 22:
                if getattr(self, "_hp_jump_cand", None) == new_hp:
                    self._hp_jump_cand = None
                else:
                    self._hp_jump_cand = new_hp
                    fresh_stats["最大生命值"] = old_hp
            else:
                self._hp_jump_cand = None

        stats = dict(prev_stats)
        stats.update(fresh_stats)
        stats["_net_kb"] = int(getattr(self, "net_knockback", 0))
        if stats:
            self.last_stats = stats
        return self.last_stats

    def _after_refresh(self, wave, gold):
        # Only trust a corrected suffix if the immediately preceding refresh
        # and its price independently predict all remaining digits.
        prior = getattr(self, "_refresh_balance", None)
        self._refresh_balance = None
        if prior is None or prior[0] != wave or gold is None:
            return gold
        _, before, fee = prior
        if not 0 < fee <= before or fee >= 900 or gold <= before:
            return gold
        expected = before - fee
        if expected >= 10 and str(gold)[1:] == str(expected):
            print(f"[shop-hud] W{wave} read={gold} corrected={expected} after {before}-{fee}")
            return expected
        return gold

    def parse_hud_gold_and_weapons(
        self, items: List[Tuple[int, int, str, float]], bgr_1280: Optional[np.ndarray] = None
    ) -> Tuple[Optional[int], int]:
        """Extract current gold (top center of shop) and equipped weapon count `武器 (X/6)`."""
        gold: Optional[int] = None
        weapons_owned = int(getattr(self, "_last_weapons_owned", 1))
        found_w_hdr = False
        for cx, cy, txt, conf in items:
            # Top-center gold in shop: x in 480..680, y in 20..112
            if 480 <= cx <= 680 and 20 <= cy <= 112 and "刷新" not in txt and "商店" not in txt:
                t_c = txt.translate(_FULLWIDTH_TRANS)
                m_g = _PRICE_NUM_RE.search(t_c)
                if m_g:
                    gold = int(m_g.group(1))
            # Weapon count header: "武器 (5/6)" or "武器(5/6)" (note: covered when weapon popup is open!)
            if "武器" in txt and "/" in txt:
                m = re.search(r"(\d)\s*/\s*6", txt)
                if m:
                    weapons_owned = int(m.group(1))
                    self._last_weapons_owned = weapons_owned
                    found_w_hdr = True
        self._found_w_hdr = found_w_hdr
        # Always verify/crop digits with green coin icon masked out so 3..4-digit gold (e.g. 1050g!) is read 100% cleanly!
        digits = 0
        if bgr_1280 is not None:
            white = (bgr_1280[48:116,500:706].min(2)>175).astype(np.uint8)
            boxes = [(x,x+w) for x,y,w,h,a in cv2.connectedComponentsWithStats(white)[2][1:]
                         if 20<=h<=32 and 6<=w<=26 and 15<=y<=30 and a>60]
            digits = len(boxes)
        mismatch = gold is not None and 1<=digits<=4 and len(str(gold))!=digits
        if bgr_1280 is not None and (gold is None or gold >= 450 or mismatch):
            if 1<=digits<=4:
                left,right = min(x for x,_ in boxes),max(y for _,y in boxes)
                g_roi = bgr_1280[60:110,493+left:507+right].copy()
            else:
                g_roi = bgr_1280[42:119, 500:708].copy()
            g_hsv = cv2.cvtColor(g_roi, cv2.COLOR_BGR2HSV)
            g_coin_m = cv2.inRange(g_hsv, (34, 70, 65), (90, 255, 255))
            g_coin_m = cv2.dilate(g_coin_m, np.ones((3, 3), np.uint8), iterations=1)
            g_roi[g_coin_m > 0] = (50, 50, 50)
            g_pad = cv2.copyMakeBorder(g_roi, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=(50, 50, 50))
            g_up = cv2.resize(g_pad, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            g_res, _ = self.ocr(g_up)
            if g_res:
                for _, g_txt, g_conf in g_res:
                    if g_conf >= 0.40:
                        m_g = _PRICE_NUM_RE.search(str(g_txt).translate(_FULLWIDTH_TRANS))
                        if m_g:
                            check = int(m_g.group(1))
                            if not digits or len(str(check))==digits:
                                if check != gold:
                                    print(f"[shop-hud] full={gold} digits={digits} crop={check}")
                                gold = check
                                break
        self.last_hud_gold = gold
        return gold, weapons_owned

    def dynamic_stat_weights(self, wave: int, stats: Dict[str, int]) -> Dict[str, float]:
        """Compute exact per-point stat weights given live character deficits & caps."""
        max_hp = stats.get("最大生命值", 15 + wave * 2)
        regen = stats.get("生命再生", 0)
        lifesteal = stats.get("生命窃取", 0)
        ranged = stats.get("远程伤害", 0)
        pct_dmg = stats.get("伤害", 0)
        atk_spd = stats.get("攻击速度", 0)
        crit = stats.get("暴击率", 0)
        armor = stats.get("护甲", 0)
        dodge = stats.get("闪避", 0)
        speed = stats.get("速度", 5)
        harvest = stats.get("收获", 8)

        # Live Effective Slingshot DPS Curve + Multiplicative Flat-Ranged Law (v95 W11 Pursuer Horde fix!):
        # Even at +40% Damage & +40% Attack Speed, only +3 flat Ranged Damage hits Wave 11 Pursuers (追猎怪) for just 21 dmg!
        # Require flat Ranged Damage to keep pace with `max(3, wave - 2)` AND Speed to reach >=18% before Wave 11 Pursuers!
        dps_power = max(4.0, 10.0 + ranged * 0.85) * max(0.5, 1.0 + 0.01 * pct_dmg) * max(0.5, 1.0 + 0.01 * atk_spd)
        dps_target = 10.2 + wave * 1.45
        flat_ranged_deficit = (wave >= 3) and (ranged < max(2, int(wave * 0.85)))
        dps_starved = (wave >= 5) and (dps_power < dps_target)
        bleed_sustain_needed = (harvest >= 48 and wave <= 11) and ((regen + lifesteal * 1.4) < 15.0)

        # Wave-Scaled Slingshot Bounce-Lifesteal Law (Wiki-verified exact multi-bounce hit math!):
        #   - Every Slingshot bounce independently rolls Life Steal (0.1s global ICD = up to 10.0 HP/s!).
        #     6x Slingshots produce 20..30 hits/sec, so 1% Life Steal yields ~0.24..0.30 HP/s (~2.5x 1 pt of HP Regen!).
        #   - Therefore prioritize Life Steal (target 14%..22%) as primary sustain engine, keeping HP Regen (4..6 pts) as light kiting buffer!
        eff_sustain = max(0.0, float(regen)) * 0.85 + min(24.0, float(lifesteal)) * 1.95
        sustain_target = (
            0.0 if wave <= 3 else (7.5 if wave <= 5 else (13.5 if wave <= 7 else (19.5 if wave <= 9 else (26.0 if wave <= 12 else 33.0))))
        )
        sustain_crit = (wave >= 5) and (eff_sustain < sustain_target * 0.55)
        sustain_need = (wave >= 4) and (eff_sustain < sustain_target)

        w: Dict[str, float] = {
            # Normalized by Brotato's Tier-1 upgrade unit sizes (+1 Ranged/+1 Armor vs +2 Regen/+2 Lifesteal vs +5 AtkSpd)!
            # On Ranger (+50% Ranged Damage scaling!), flat Ranged Damage is our #1 multiplicative wave-clear engine: never enter Wave 6-7 at 0 Ranged!
            "远程伤害": (
                118.0 if (ranged < max(5, wave - 1) and wave >= 6)
                else (
                    96.0 if ((ranged <= 2 and wave >= 2) or (ranged < wave and wave >= 3))
                    else (
                        68.0 if (flat_ranged_deficit or dps_starved or (ranged < 2 + wave and wave >= 6))
                        else (50.0 if ranged < 6 + int(wave * 1.40) else (36.0 if ranged < 8 + int(wave * 1.55) else (22.0 if ranged < 10 + wave * 1.7 else (14.0 if ranged < 32 else 8.5))))
                    )
                )
            ),
            "攻击速度": (
                21.0 if ((atk_spd <= 12 and wave >= 5) or (atk_spd <= 18 and wave >= 8))
                else (
                    18.2 if (atk_spd < 28 and wave >= 9)
                    else (16.8 if (atk_spd < 26 and wave >= 6) else (14.2 if (atk_spd < 38 and wave >= 7) else (11.0 if (atk_spd < 28 and wave >= 4) else (7.8 if atk_spd < 48 else (3.8 if atk_spd < 68 else 1.8)))))
                )
            ),
            "伤害": (
                19.5 if (pct_dmg <= -6 and wave >= 6)
                else (
                    18.5 if (wave >= 10 and ranged >= 12 and pct_dmg <= 12)
                    else (
                        16.5 if (pct_dmg < 0 and wave >= 6)
                        else (
                            (
                                16.2 if (pct_dmg <= 8 or (wave >= 11 and ranged >= 16 and pct_dmg < 22))
                                else (
                                    14.0 if (wave >= 11 and ranged >= 16 and pct_dmg < 32)
                                    else (13.2 if (wave >= 11 and ranged >= 14 and pct_dmg < 26) else (10.8 if pct_dmg < 28 else (6.5 if pct_dmg < 55 else 3.2)))
                                )
                            )
                            if (wave >= 7 and ranged >= 7)
                            else (11.5 if (pct_dmg <= -6 and wave >= 4) else (9.8 if (pct_dmg <= 0 and wave >= 5) else ((8.2 if pct_dmg < 22 else 5.2) if dps_starved else (7.4 if (pct_dmg < 15 and wave >= 7) else (4.8 if pct_dmg < 24 else (3.4 if pct_dmg < 55 else 2.2))))))
                        )
                    )
                )
            ),
            # CRITICAL BOUNCE & MULTIPLICATIVE CRIT SCALING:
            # Every Slingshot bounce rolls Crit independently for x2.0..x2.25 double damage (and triggers 狩猎战利品/触手/巨人腰带 + Crit-bounce)!
            # Scale Tier-1 (+3%=40.5pt) & Tier-2 (+6%=81pt) competitively against Ranged/Armor so Crit builds smoothly to 25%..48%!
            "暴击率": (
                (15.2 if (wave >= 8 or getattr(self, "has_crit_synergy", False)) else 13.5) if crit < 15
                else (
                    (15.0 if getattr(self, "has_crit_synergy", False) else (12.2 if wave >= 8 else (11.5 if wave >= 4 else 7.8)))
                    if crit < 38
                    else ((10.2 if getattr(self, "has_crit_synergy", False) else 7.8) if crit < 60 else 3.8)
                )
            ),
            "暴击": (
                (15.2 if (wave >= 8 or getattr(self, "has_crit_synergy", False)) else 13.5) if crit < 15
                else (
                    (15.0 if getattr(self, "has_crit_synergy", False) else (12.2 if wave >= 8 else (11.5 if wave >= 4 else 7.8)))
                    if crit < 38
                    else ((10.2 if getattr(self, "has_crit_synergy", False) else 7.8) if crit < 60 else 3.8)
                )
            ),
            # Nightmare survival pillars (+1 Armor MUST score >=46 even in Waves 2-4, and 0-Armor emergency at Wave >=5 gets 115/pt!):
            "护甲": (
                122.0 if ((armor <= 0 and wave >= 5) or (armor <= 2 and wave >= 6) or (armor <= 4 and wave >= 8) or (armor <= 6 and wave >= 10))
                else (
                    98.0 if ((armor <= 1 and wave >= 4) or (armor <= 3 and wave >= 6) or (armor <= 5 and wave >= 8) or (armor <= 8 and wave >= 11) or (armor <= 10 and wave >= 13))
                    else (
                        72.0 if ((armor <= 4 and wave >= 7) or (armor <= 6 and wave >= 9) or (armor <= 9 and wave >= 11) or (armor <= 12 and wave >= 14))
                        else (
                            48.0 if (armor < 2 and wave >= 2)
                            else (42.0 if (armor < 4 + wave // 2) else (25.0 if armor < 16 else 10.0))
                        )
                    )
                )
            ),
            "最大生命值": 0.0 if getattr(self, "has_handcuffs", False) else (
                (
                    31.0 if (max_hp < 14.0 + wave * 2.25 and wave >= 6)
                    else (22.5 if (max_hp < 17.0 + wave * 2.55 and wave >= 6)
                    else (15.5 if (max_hp < 20.0 + wave * 2.85 and wave >= 5) else (10.5 if max_hp < 24.0 + wave * 3.10 else (6.5 if max_hp < 98 else 1.8))))
                )
                if wave <= 9
                else (
                    33.0 if max_hp < 18.0 + wave * 2.35
                    else (26.0 if max_hp < 22.0 + wave * 2.65
                    else (18.8 if max_hp < 26.0 + wave * 3.05 else (13.2 if max_hp < 30.0 + wave * 3.25 else (7.8 if max_hp < 36.0 + wave * 3.5 else (3.5 if max_hp < 98 else 1.8)))))
                )
            ),
            # On Ranger, Life Steal +6x bouncing Slingshots is our primary healing engine (42..52/pt); keep HP Regen modest (4.5..7.5/pt)
            # so 45g `蘑菇 (+3生命再生 -2幸运)` NEVER scores 52+ to clog lock slots or steal Armor/HP/Speed/Ranged money!
            "生命再生": (
                15.5 if (sustain_crit and regen < 5 and getattr(self, "garden_count", 0) == 0 and wave >= 7)
                else (8.5 if (regen <= 1 and lifesteal <= 3 and wave >= 7) else (5.5 if (sustain_crit and regen < 5) else 2.5))
            ),
            "生命窃取": (
                2.2 if lifesteal >= 24
                else (
                    68.0 if (lifesteal <= 1 and wave >= 8)
                    else (
                        56.0 if (lifesteal <= 3 and wave >= 6)
                        else (
                            48.0 if (lifesteal <= 4 and wave >= 9 and getattr(self, "garden_count", 0) == 0 and getattr(self, "monkey_count", 0) == 0)
                            else (
                                40.0 if (lifesteal <= 5 and wave >= 5)
                                else (
                                    23.0 if (lifesteal <= 10)
                                    else (14.5 if lifesteal <= 16 else 6.5)
                                )
                            )
                        )
                    )
                )
            ),
            # Use the same marginal value for OCR fallback and parsed rolls; pay back `< 3%` Speed debt immediately (`丑牙` -3% Speed payback before W7 Slashers!)
            # and never enter W11 Pursuers/Elites at <=9% Speed (Iter39_W12 +3% Speed & Iter43_W11 +3% Speed fix!):
            "速度": (
                34.0 if ((speed <= 9 and wave >= 7) or (speed <= 11 and wave >= 10))
                else (26.0 if (speed < 3 and wave >= 3) else (22.0 if ((speed < 14 and wave >= 9) or (speed < 15 and wave >= 11)) else (21.0 if (speed < 13 and wave >= 6) else (16.5 if speed < 8 else (12.0 if speed < 19 else 5.0)))))
            ),
            "闪避": 0.0 if dodge >= 60 else (
                (9.2 if dodge < 36 else 10.6)
                if (getattr(self, "has_adrenaline", False) or getattr(self, "has_handcuffs", False))
                else ((6.8 if dodge < 36 else 8.2) if wave >= 8 else (4.6 if dodge < 40 else 5.6))
            ),
            # Economy (+5 Harvesting Tier-1 = 15.5 pts early; drop to 0.8 at W7-8 so 55g 肥料 never steals Ranged/Armor money!)
            "收获": 3.1 if wave <= 4 else (1.8 if wave <= 6 else (0.8 if wave <= 8 else (0.3 if wave <= 11 else 0.0))),
            "幸运": 1.6 if wave <= 8 else 0.8,
            # Penalize stacking >2 negative-Range items on Ranger (starts at +50 Range; dropping <25 or <=0 hurts Slingshot bounce reach, Iter67_W12 `范围:-5` fix!),
            # while tapering smoothly to 0.15 above +85 Range so `219g 翅膀 (+30范围)` isn't padded by +18 pts at +106 Range (`Iter80_W13` fix!)!
            "范围": 6.2 if stats.get("范围", 50) <= 5 else (3.6 if stats.get("范围", 50) <= 25 else (1.6 if stats.get("范围", 50) <= 55 else (0.55 if stats.get("范围", 50) <= 85 else 0.15))),
            "近战伤害": 0.0,
            "元素伤害": 0.0,
            "工程学": 0.0,
        }
        if not _GOLEM and _DEF_ON:
            # Defense-first law (claude v2): the Ranger run that reached W12 had 15 ranged / 55% AS but 0 armor until
            # W10, 24 HP at W8 and 7% speed -> every pursuer/charger hit took 25-40% HP. Offense was already enough.
            arm_target = _armor_target(wave)
            if wave >= 3 and armor < arm_target:
                w["护甲"] = max(w["护甲"], 128.0)
            # Smooth wave-paced Armor-credited HP target on Ranger (`Iter63_W18` `65 HP / 13 Armor` + `Iter82_W8` `45 HP / 10% AS / -8 Luck` balance!):
            # Keep W4-W9 on a disciplined `15 + 2.8*wave` curve (W7:35, W8:37, W9:40) so early gold upgrades Slingshots & Attack Speed,
            # then ramp smoothly in W10-W15 (`14 + 3.4*wave` -> W12:55, W15:65) for the 3.5-hit late-game EHP cushion!
            hp_target = (
                (15.0 + 2.8 * wave)
                if wave <= 9
                else min(64.0 + max(0.0, 11.0 - float(armor)) * 2.0, 14.0 + 3.4 * wave)
            )
            if wave >= 4 and max_hp < hp_target:
                thin_pre_boss = (wave >= 9) and (max_hp < (37.0 if wave == 9 else (44.0 if wave <= 11 else 50.0)))
                hp_urgent = thin_pre_boss or (max_hp < 14.0 + 2.2 * wave) or (wave >= 12 and max_hp < 50)
                w["最大生命值"] = max(w["最大生命值"], 37.5 if thin_pre_boss else (30.0 if hp_urgent else 20.5))
            # Require genuine wave-scaled DPS surplus (flat Ranged + %Damage + Attack Speed) before throttling late-wave offense
            # (`Iter80_W10-W15` `off_ok` choking `远:15, 伤:13%` into 82-bullet W16 & inflating `219g 翅膀` at +15% Speed fix!):
            off_ok = (
                _DEF_MODE == "1"
                and wave >= 5
                and ranged >= (wave + 2 if wave <= 9 else int(wave * 1.45) + 4)
                and atk_spd >= (28 if wave <= 10 else 44)
                and (wave <= 9 or pct_dmg >= wave + 10)
            )
            if off_ok:
                w["远程伤害"] = min(w["远程伤害"], 36.0)
                w["攻击速度"] = min(w["攻击速度"], 8.5)
                w["暴击率"] = min(w["暴击率"], 11.5)
                w["暴击"] = min(w["暴击"], 11.5)
                if speed < (18 if wave <= 10 else 15):
                    w["速度"] = max(w["速度"], 30.0)
        if _GOLEM:
            w["生命窃取"] = 0.0
            w["生命再生"] = 0.0
            w["最大生命值"] = max(w["最大生命值"], 30.0 if wave >= 3 else 18.0)
            w["护甲"] = max(w["护甲"], 74.0 if wave >= 3 else 50.0)
        if wave <= 12 and atk_spd < (18 if wave <= 7 else 30):
            # Prevent entering Wave 9 Frog Horde at `10%` Attack Speed (`Iter82_W9` 40-Frog pileup fix!):
            w["攻击速度"] = max(
                w["攻击速度"],
                (21.0 if atk_spd <= 12 else 16.5) if wave >= 6 else 14.5,
            )
        if wave <= 5 and harvest < 28:
            # Build an early +20..+35 Harvesting snowball engine (outscoring +5 Luck = 36 pts!) while never letting
            # Waves 3-4 starve flat Ranged Damage & Speed to 0 entering Wave 5 Horned Chargers (Iter #10 W5 fix!):
            if wave >= 4 and (ranged <= 1 or speed < 0):
                w["收获"] = 2.8
            else:
                w["收获"] = 8.4 if wave <= 2 else (6.6 if wave <= 4 else 4.5)
        if (not _GOLEM) and wave >= 5 and ranged < max(3, wave - 4) and lifesteal >= 4:
            # Anti-DPS-Starvation Law (Iter #3 W7-W9 3x 蝙蝠 at 0 Ranged Damage fix!):
            # Once basic Lifesteal (>=4%) is online, never let redundant Lifesteal drown out flat Ranged Damage!
            w["生命窃取"] = min(w["生命窃取"], 20.0)
            w["远程伤害"] = max(w["远程伤害"], 88.0)
        if (not _GOLEM) and wave >= 6 and armor <= 2 and lifesteal >= 4:
            # Once 4%+ Lifesteal is online, prioritize getting Armor out of the 0..2 danger zone before buying extra Bats (Iter27_W6 `甲:1` fix!)
            w["生命窃取"] = min(w["生命窃取"], 26.0)
            w["护甲"] = max(w["护甲"], 126.0)
        if (not _GOLEM) and wave <= 10 and armor >= 6 and (ranged < wave or max_hp < 18 + wave * 2.4):
            # Smooth marginal taper (Iter23_W10 `HP:30, 甲:9, 远:6` fix): once 6 Armor (28.6% DR) is online in Waves <=10,
            # don't let a second +3 Armor card (3*72=216) starve flat Ranged Damage or Max HP below wave curve!
            w["护甲"] = min(w["护甲"], 46.0)
        return w

    def score_stat_modifiers(self, text: str, wave: int, stats: Dict[str, int]) -> float:
        weights = self.dynamic_stat_weights(wave, stats)
        speed_now = stats.get("速度", 5)
        armor_now = stats.get("护甲", 0)
        hp_now = stats.get("最大生命值", 20)

        total = 0.0
        # Strip conditional '当站立不动时+X...' & '对头目和精英怪造成+25%伤害' clauses so conditional effects NEVER
        # hallucinate +245 pts of unconditional global stats (fixes 157g 银质子弹 starving Wave 11 Lifesteal)!
        clean_text = re.sub(r"当?站立不动时[^，。.\n]*", " ", text)
        clean_text = re.sub(r"对头目和精英怪[^，。.\n]*", " ", clean_text)
        clean_text = re.sub(r"每\s*1\s*击退[^，。.\n]*", " ", clean_text)
        clean_text = re.sub(r"持有每[一]?种不同的武器[\s\S]{0,20}?攻击速度", " ", clean_text)
        clean_text = re.sub(r"构[建筑]物的?\s*攻击速度", "工程学", clean_text)
        for sign_ch, num_str, stat_name in _STAT_MOD_RE.findall(clean_text):
            sign = 1.0 if sign_ch in ("+", "十") else -1.0
            val = float(num_str) * sign
            w = weights.get(stat_name, 1.0)
            if _GOLEM and stat_name in ("生命窃取", "生命再生"):
                continue

            if stat_name == "幸运" and 1 <= wave <= 6:
                # First cheap points compete with filler. Avoid paying for
                # luck by giving up an immediately useful combat upgrade.
                luck = stats.get("幸运",0)
                early = 7.2 if wave <= 3 else (6.2 if wave == 4 else 4.6)
                if val > 0:
                    first = min(val,max(0,10-luck))
                    second = min(val-first,max(0,20-luck-first))
                    total += min(62., first*early + second*3. + (val-first-second)*w)
                else:
                    total += val*(3.0 if luck < 10 else w)
                continue
            if stat_name == "生命窃取" and val >= 3 and not _GOLEM:
                # Piecewise marginal Lifesteal integration (`Iter78_W8` `204g 斗篷 +5%窃取 -2远程` `5*56=280 -> 165` fix!):
                # Never multiply all +5% Lifesteal points by the `<=3%` emergency bracket!
                cur_ls = float(stats.get("生命窃取", 0))
                rem_ls = float(val)
                while rem_ls > 1e-4:
                    step_ls = min(1.0, rem_ls)
                    if cur_ls >= 24.0:
                        ls_w = 2.2
                    elif cur_ls < 4.0 and wave >= 6:
                        ls_w = min(w, 56.0)
                    elif cur_ls < 6.0 and wave >= 5:
                        ls_w = min(w, 40.0)
                    elif cur_ls < 11.0:
                        ls_w = min(w, 23.0)
                    elif cur_ls < 17.0:
                        ls_w = min(w, 14.5)
                    else:
                        ls_w = min(w, 6.5)
                    total += step_ls * ls_w
                    cur_ls += step_ls
                    rem_ls -= step_ls
                continue
            if stat_name == "最大生命值" and val > 5 and not _GOLEM:
                # Piecewise marginal HP integration ONLY on large `+6..+12 HP` chunks (`220g 熊猫 +12HP -9%伤害` in Iter67_W10 fix!),
                # NEVER crushing small `+3..+5 HP` items/crates (`蛋糕 +3HP` recycled for +11g at 49 HP in Iter79_W12 fix!)!
                eff_hp_gain = float(val) * 0.85
                cur_h = float(hp_now)
                h_b1 = (14.0 + wave * 2.25) if wave <= 9 else (18.0 + wave * 2.35)
                h_b2 = (17.0 + wave * 2.55) if wave <= 9 else (22.0 + wave * 2.65)
                h_b3 = (20.0 + wave * 2.85) if wave <= 9 else (26.0 + wave * 3.05)
                h_b4 = (24.0 + wave * 3.10) if wave <= 9 else (30.0 + wave * 3.25)
                rem_h = eff_hp_gain
                while rem_h > 1e-4:
                    step_h = min(1.0, rem_h)
                    if cur_h < h_b1 and wave >= 6:
                        mh_w = max(w, 29.0)
                    elif cur_h < h_b2 and wave >= 6:
                        mh_w = min(w, 22.5)
                    elif cur_h < h_b3:
                        mh_w = min(w, 15.5)
                    elif cur_h < h_b4:
                        mh_w = min(w, 10.5)
                    else:
                        mh_w = min(w, 6.5)
                    total += step_h * mh_w
                    cur_h += step_h
                    rem_h -= step_h
                continue
            if stat_name == "速度" and val > 5:
                # Wave-scaled piecewise marginal utility: caps 167g..219g `翅膀` smoothly once +15% Speed is online (`Iter12_W8` & `Iter80_W13` fix!),
                # while letting low-Speed Pursuer-era mobility upgrades (`+6%/+9%/+12% 速度` when Speed <= 11%) get full deficit weight!
                s_full = 10.0 if wave <= 8 else (15.0 if wave <= 10 else 16.0)
                s_mid = 16.0 if wave <= 8 else (20.0 if wave <= 10 else 22.0)
                w_mid = min(w, 7.5)
                rem_v = float(val)
                cur_s = float(speed_now)
                debt_pb = min(rem_v, max(0.0, 3.0 - cur_s)) if wave >= 3 else 0.0
                total += debt_pb * 9.5
                if cur_s < s_full and rem_v > 0:
                    c1 = min(rem_v, s_full - cur_s)
                    total += c1 * w
                    cur_s += c1
                    rem_v -= c1
                if cur_s < s_mid and rem_v > 0:
                    c2 = min(rem_v, s_mid - cur_s)
                    total += c2 * w_mid
                    cur_s += c2
                    rem_v -= c2
                if rem_v > 0:
                    total += rem_v * 2.5
                continue
            if stat_name == "生命窃取" and wave <= 3 and val>0 and stats.get("生命窃取",0)<=0:
                total += 4.
            if stat_name == "幸运" and val < 0 and 5 <= wave <= 19:
                # Smooth convex sub-zero Luck protection across Waves 5-19 (`Iter82_W8` `157g 外星魔法` & `Iter102_W14` `218g 外星魔法` `Luck: -14 -> -21` fix!):
                cur_lk = float(stats.get("幸运", 0))
                above_z = max(0.0, min(cur_lk, -float(val))) if cur_lk > 0.0 else 0.0
                rem_neg = -float(val) - above_z
                mid_z = max(0.0, min(rem_neg, max(0.0, 6.0 + min(0.0, cur_lk))))
                deep_z = max(0.0, rem_neg - mid_z)
                total -= above_z * 3.2 + mid_z * (7.8 if wave <= 10 else 6.2) + deep_z * 9.5
                continue
            if val < 0:
                # Smooth Convex Dip-and-Recover Utility (v17: NO arbitrary early/mid -185/-110 cliffs; temporary dips are
                # allowed for high-surplus snowball cards and automatically paid back via dynamic deficit weights!):
                if stat_name == "速度":
                    new_spd = speed_now + val
                    is_ugly_tooth_card = ("丑牙" in text) or ("敌人时能使其速度" in text.replace(" ", ""))
                    if is_ugly_tooth_card and new_spd >= -5:
                        # NEVER recycle/skip `丑牙` (-30% enemy speed S+++ keystone!) over a temporary -3% Speed dip on Wave 1-20 (Iter14_W2 fix!):
                        w = 10.5
                    elif wave <= 7:
                        if new_spd >= 6:
                            w = 10.5
                        elif new_spd >= 0:
                            w = 17.5
                        else:
                            w = 28.0
                            total -= 45.0
                    else:
                        spd_target_f = 14 if wave >= 10 else 11
                        if new_spd >= spd_target_f:
                            w = 11.5
                        elif new_spd >= (8 if wave >= 10 else 5):
                            # Smooth minor `-2%..-3%` dip (`强化钢 +2远 -3%速` crate at `+11%` Speed in Iter74_W14!):
                            # keep moderate 14.5/pt for small `<=3%` dips above +8% Speed so we never recycle free +2 Ranged crates!
                            w = 14.5 if val >= -3.0 else 22.0
                        else:
                            w = 34.0
                            if wave >= 10:
                                total -= 65.0
                elif stat_name == "护甲":
                    new_arm = armor_now + val
                    arm_floor = (
                        2 if (4 <= wave <= 5 and hp_now < 28) else (1 if wave <= 5 else (4 if wave <= 8 else (5 if wave <= 11 else (9 if wave <= 14 else 11))))
                    )
                    if "社区支持" in text and new_arm >= 0 and wave <= 9:
                        w = 42.0
                    elif new_arm < arm_floor:
                        w = max(w * 1.12, 88.0 if wave >= 12 else 76.0)
                        if wave >= 10 and new_arm < 2:
                            total -= 75.0
                    else:
                        w = max(w * 0.85, 36.0)
                elif stat_name == "攻击速度":
                    aspd_now = stats.get("攻击速度", 0)
                    w = max(w, 13.5) if (wave >= 6 and (aspd_now + val) < 10) else max(w * 0.85, 6.5)
                elif stat_name == "最大生命值":
                    # On Ranger (-25% Max HP modifications!), losing -2/-3 Max HP (`注射剂`, `皮革背心`, `胶带`) when already critically thin hurts survival!
                    if (hp_now + val) < (16.0 + wave * 2.0):
                        w = 38.0
                        total -= 34.0
                    elif (hp_now + val) < min(42.0, 22.0 + wave * 2.5):
                        w = 28.0
                        total -= 22.0
                    else:
                        w = 16.5 if (hp_now + val) < (26 + wave * 2.5) else 6.5
                elif stat_name == "远程伤害":
                    ranged_now = stats.get("远程伤害", 0)
                    is_monkey_card = ("萌萌猴" in text) or ("可爱猴子" in text)
                    # On Ranger (+50% Ranged scaling -> -1 card Ranged often costs -2 effective Ranged, e.g. 18->16 on W15 174g `休穆糖`!),
                    # price Ranged Damage loss symmetrically to replacement cost unless taking Cute Monkey when sustain is needed!
                    if is_monkey_card:
                        w = 64.0 if (ranged_now + val) < (3 if wave >= 5 else 1) else 34.0
                    else:
                        w = max(w * 1.35, 76.0 if (ranged_now + val) < wave + 2 else 54.0)
                elif stat_name == "伤害":
                    pct_now = stats.get("伤害", 0)
                    # Protect scarce multiplicative %Damage in Waves 10+ once flat Ranged Damage >= 12 (Iter25_W15 `精神异常 -3%伤害 -> 7%伤害` fix!)
                    w = max(w, 16.5) if (wave >= 10 and stats.get("远程伤害", 0) >= 12 and (pct_now + val) < 12) else max(w, 8.5)
                elif stat_name == "范围":
                    range_now = stats.get("范围", 50)
                    w = (
                        9.5
                        if (wave >= 10 and (range_now + val) < 26)
                        else (
                            6.5
                            if (wave >= 10 and (range_now + val) < 32)
                            else (5.2 if (range_now + val) < 25 else (3.6 if (range_now + val) < 35 else (2.3 if (range_now + val) < 55 else 1.1)))
                        )
                    )
                elif stat_name == "生命再生":
                    cur_r = stats.get(stat_name, 0)
                    w = 14.0 if (cur_r + val) < 1 else 6.5
                elif stat_name == "生命窃取":
                    cur_s = stats.get(stat_name, 0)
                    has_strong_regen_swap = any(rk in clean_text.replace(" ", "") for rk in ("+3生命再生", "+4生命再生", "+5生命再生"))
                    w = (22.0 if has_strong_regen_swap else 56.0) if (cur_s + val) < 4 else 24.0
                elif stat_name in ("暴击率", "暴击"):
                    crit_now = float(stats.get("暴击率", 0))
                    above_zero_c = max(0.0, min(crit_now, -float(val))) if crit_now > 0.0 else 0.0
                    below_zero_c = max(0.0, -float(val) - above_zero_c)
                    c_rate_pos = 13.8 if (crit_now + val) < 15.0 else 7.5
                    total -= above_zero_c * c_rate_pos + below_zero_c * 18.5
                    continue
                elif stat_name == "闪避":
                    if getattr(self, "has_adrenaline", False) or getattr(self, "has_handcuffs", False):
                        w = max(w, 11.2)
                elif stat_name in ("近战伤害", "元素伤害", "工程学"):
                    w = 0.0  # Free negative dump stats for pure Slingshot!
                total += val * w
            elif stat_name == "攻击速度" and 7 <= wave <= 10 and val > 0:
                deficit = max(0, 35 - stats.get("攻击速度", 99))
                urgent = min(val, deficit) if stats.get("远程伤害", 0) >= wave-3 else 0.
                total += urgent * max(w, 20.) + (val-urgent)*w
            elif stat_name == "速度" and val > 0.0:
                # Pay back negative/near-zero Speed debt (`speed_now < 3`, e.g. after Wave 2 `丑牙`) at high priority before Wave 7 Egg/Slasher wave,
                # while tapering smoothly once Speed >= 15% so `219g 翅膀 (+10%速度)` never starves late-wave DPS/Crit (`Iter80_W13` fix!)!
                target = 8 if wave <= 3 else (13 if wave <= 6 else (15 if wave <= 10 else 16))
                need = min(val, max(0., target - speed_now))
                extra = min(val - need, max(0., target + 6 - speed_now - need))
                debt_payback = min(val, max(0.0, 3.0 - speed_now)) if wave >= 3 else 0.0
                if 7 <= wave <= 10 and stats.get("生命窃取", 0) >= 4:
                    total += 8. * min(need, max(0., 12 - speed_now))
                base_spd_rate = max(w, 19.0 if wave >= 4 else 16.0) if speed_now < 13 else w
                total += debt_payback * 9.5 + base_spd_rate * need + 7. * extra + 2. * (val - need - extra)
            else:
                total += val * w
        # First recurring healing source has high value when entering the
        # charger waves. Apply once, independent of the size of the roll.
        if (not _GOLEM) and wave >= 4 and stats.get("生命再生",0) <= 0 and stats.get("生命窃取",0) <= 0:
            for sign, amount, key in _STAT_MOD_RE.findall(clean_text):
                if sign in ("+", "十") and key in ("生命再生","生命窃取") and float(amount)+stats.get(key,0)>0:
                    total += 52. if key=="生命窃取" else 38.
                    break
        # Smooth Convex Knockback Dip-and-Recover Law (`slingshot_stats.tres`: base knockback = 5):
        # Allow temporary negative knockback dips for high-value tempo items (`异变`, `磨刀石`, `旗帜`, `酸液`),
        # steepen marginal cost smoothly only if stacking deep into negative knockback near Wave 11, AND strongly
        # boost `+击退` (`拳击手套`, `异形之舌`, `巨臂`, `线圈`, `灯笼`) whenever `net_kb < 0` to pay back the deficit!
        net_kb = int(getattr(self, "net_knockback", 0))
        eff_kb = 5 + net_kb
        db_kb_lookup = lookup_item(clean_text)
        item_kb_exact = ITEM_KNOCKBACK.get(db_kb_lookup[0], 0) if db_kb_lookup is not None else 0
        if item_kb_exact == 0:
            for kb_sign, kb_num in re.findall(r"([+\-−十])\s*(\d+)\D{0,4}击退", clean_text):
                item_kb_exact += int(kb_num) * (1 if kb_sign in ("+", "十") else -1)
        if item_kb_exact > 0:
            debt_recover = min(item_kb_exact, max(0, -net_kb))
            surplus_kb = max(0, min(item_kb_exact - debt_recover, 14 - max(5, eff_kb)))
            ranged_starved_kb = (wave >= 5) and (stats.get("远程伤害", 0) < max(5, wave - 2))
            recover_rate = 9.5 if ranged_starved_kb else (13.5 if wave >= 9 else 11.0)
            surplus_rate = 3.0 if ranged_starved_kb else 5.0
            # Cap total pure-knockback score at 34.0 so 165g Tier-3 `线圈 (+5击退)` NEVER outranks/starves 145g `合金` or Slingshots in W11 pre-Boss shop (Iter60_W11 fix!), while still taking free crate `线圈`/`拳击手套`!
            total += min(34.0, debt_recover * recover_rate + surplus_kb * surplus_rate)
        elif item_kb_exact < 0:
            # Integrate piecewise-convex marginal cost step by step (1 point at a time):
            kb_pen = 0.0
            for step_i in range(abs(item_kb_exact)):
                next_net = net_kb - step_i - 1
                if next_net >= -3:
                    kb_pen += 5.0 if wave <= 8 else 10.5
                elif next_net >= -5:
                    # Still >= 0 total effective Slingshot knockback (`5 + (-5) = 0`): smooth moderate dip allowed,
                    # steeper when `has_ugly_tooth` is NOT owned so `92..111g 旗帜 (-5击退)` doesn't wipe out 100% of knockback + slow in W6-8 (Iter69/71 fix)!
                    no_slow_mult = 1.0 if getattr(self, "has_ugly_tooth", False) else 1.35
                    kb_pen += (22.5 if wave <= 7 else (26.0 if wave <= 10 else 32.0)) * no_slow_mult
                else:
                    # Below -5 (`eff_kb < 0` reversed vacuum pull-in! Iter26_W12 `_net_kb=-7` & Iter93_W7 `_net_kb=-8` crate `旗帜` fix!):
                    # Reversed pull-in pulls charging/spitting mobs INWARD on every bounce across all waves; steepen smoothly so crate `旗帜` recycles for +23g when `net_kb <= -3`!
                    kb_pen += 60.0 if wave <= 7 else 62.0
            if item_kb_exact <= -5 and not getattr(self, "has_ugly_tooth", False) and net_kb <= 0:
                kb_pen += 34.0
            total -= kb_pen
        return total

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

    def pick_best_upgrade(
        self, items: List[Tuple[int, int, str, float]], wave: int = 1, bgr_1280: Optional[np.ndarray] = None
    ) -> Tuple[int, int, str]:
        stats = self.parse_right_panel_stats(items, bgr_1280=bgr_1280)

        # The Ranger loses three ranged damage for a nominal -2.
        # With little engineering the Nail cannot offset this on a slingshot.
        card = "".join(x[2] for x in items if 290<x[0]<690 and 220<x[1]<475).replace(" ","")
        if "钉子" in card and "工程" in card and stats.get("工程学",0)<8:
            rec = self.find_button(items, ["回收"], min_y=500, max_y=620)
            if rec and 280<rec[0]<710:
                return rec[0],rec[1],"回收箱子(钉子，工程不足)"
        # Full 236-Item Crate Valuation + New Dawn `禁用(X/9)(+gold)` Ban-and-Recycle Engine (`发现道具！`):
        texts_all = " ".join(t for _, _, t, _ in items)
        take_btn = None
        for cx, cy, txt, conf in items:
            t_s = txt.strip()
            if conf >= 0.50 and 350 <= cy <= 680 and len(t_s) <= 6 and t_s in ("拿取", "拿走", "保留"):
                take_btn = (cx, cy, t_s)
                break
        is_crate_popup = (take_btn is not None) or ("发现道具" in texts_all) or (
            any("回收" in t and 450 <= cy <= 680 for _, cy, t, _ in items) and "选择" not in texts_all
        )
        if is_crate_popup:
            crate_txt = " ".join(x[2] for x in items if 240 <= x[0] <= 760 and 135 <= x[1] <= 495).strip()
            db_hit = lookup_item(crate_txt)
            item_name = db_hit[0] if db_hit else (crate_txt[:14] or "未知箱子道具")
            ban_flag = bool(db_hit and db_hit[1].get("ban", False))

            rec_cands = []
            paren_cands = []
            for bx_rg, by_rg, txt_rg, conf_rg in items:
                if conf_rg >= 0.45 and 240 <= bx_rg <= 760 and 485 <= by_rg <= 690:
                    tn_rg = txt_rg.translate(_FULLWIDTH_TRANS)
                    # Prefer `(+13)` inside `禁用 (0/11) (+13)` (no green coin icon `🟢` to be misread as trailing `'0'` -> `+130`!),
                    # and sanitize 3-digit `回收 +130` coin-icon OCR artifacts (`>=95` -> `//10`, Iter56_W13 `回收 +13 🟢 -> +120g` fix!):
                    for m_p in re.finditer(r"\(\s*\+\s*(\d{1,3})\s*\)", tn_rg):
                        vp = int(m_p.group(1))
                        if vp >= 95 and (vp // 10) >= 8:
                            vp = vp // 10
                        paren_cands.append(vp)
                    for m_r in re.finditer(r"回收\s*[+]?\s*(\d{1,3})(?!\s*/)", tn_rg):
                        vr = int(m_r.group(1))
                        if vr >= 95 and (vr // 10) >= 8:
                            vr = vr // 10
                        rec_cands.append(vr)
            if paren_cands:
                rec_gold = max(7, min(90, min(paren_cands)))
            elif rec_cands:
                rec_gold = max(7, min(90, min(rec_cands)))
            else:
                rec_gold = 20

            w_owned_now = int(getattr(self, "_last_weapons_owned", 6))
            prio_c, crate_score = self._evaluate_card(crate_txt, wave, stats, w_owned_now, is_crate=True)
            # Keep threshold scales with actual recycle gold (+24g -> need >=13.2 pts; +45g -> need >=24.8 pts)
            keep_thresh = max(11.0, min(28.0, rec_gold * 0.55))

            rec_btn = self.find_button(items, ["回收"], min_y=470, max_y=650)
            ban_btn = None
            can_ban = False
            for bx_b, by_b, txt_b, conf_b in items:
                if conf_b >= 0.45 and 490 <= by_b <= 690 and "禁用" in txt_b:
                    ban_btn = (bx_b, by_b, txt_b)
                    tb_n = txt_b.translate(_FULLWIDTH_TRANS)
                    m_b = re.search(r"(\d+)\s*/\s*(\d+)", tb_n)
                    if m_b:
                        # In Brotato UI (`42/42` HP, `禁用 (0/10)`), first number is AVAILABLE tokens remaining!
                        can_ban = int(m_b.group(1)) > 0
                    else:
                        can_ban = ("0/" not in tb_n) and ("9/9" not in tb_n)
                    break

            if prio_c >= 3 or crate_score < keep_thresh:
                # In New Dawn, clicking `禁用 (X/9) (+24)` grants the FULL recycle gold AND permanently removes bad items!
                if ban_btn is not None and can_ban and (ban_flag or crate_score <= 4.0 or prio_c >= 3):
                    return ban_btn[0], ban_btn[1], f"🚫禁用并回收【{item_name}】(分{crate_score:.1f} < +{rec_gold}g)"
                if rec_btn is not None:
                    return rec_btn[0], rec_btn[1], f"♻️回收箱子【{item_name}】(分{crate_score:.1f} < +{rec_gold}g)"
                return 488, 565, f"♻️回收箱子默认坐标【{item_name}】(分{crate_score:.1f} < +{rec_gold}g)"

            # Worth keeping! Track acquired synergies immediately:
            if "存钱罐" in crate_txt:
                self.has_piggy_bank = True
            if "肾上腺素" in crate_txt:
                self.has_adrenaline = True
            if "护垫" in crate_txt:
                self.has_padding = True
            if any(k in crate_txt for k in ("狩猎战利品", "触手", "巨型带", "巨人腰带", "海盗眼罩")):
                self.has_crit_synergy = True
            if any(k in crate_txt for k in ("萌萌猴", "可爱猴子")):
                self.monkey_count = getattr(self, "monkey_count", 0) + 1
            if "花园" in crate_txt:
                self.garden_count = getattr(self, "garden_count", 0) + 1
            kb_crate = ITEM_KNOCKBACK.get(db_hit[0], 0) if db_hit is not None else 0
            if kb_crate == 0:
                for kb_s, kb_n in re.findall(r"([+\-−十])\s*(\d+)\D{0,4}击退", crate_txt):
                    kb_crate += int(kb_n) * (1 if kb_s in ("+", "十") else -1)
            self.net_knockback = int(getattr(self, "net_knockback", 0)) + kb_crate
            self.last_stats["_net_kb"] = self.net_knockback
            if take_btn is not None:
                return take_btn[0], take_btn[1], f"📦拿取箱子【{item_name}】(分{crate_score:.1f} >= +{rec_gold}g)"
            return 490, 516, f"📦拿取箱子默认坐标【{item_name}】(分{crate_score:.1f})"

        col_texts = ["", "", "", ""]
        col_btns = [None, None, None, None]
        for cx, cy, txt, conf in items:
            if cy < 150 or cy > 620 or cx > 985:
                continue
            col = min(3, max(0, (cx - 15) // 242))
            col_texts[col] += " " + txt
            if "选择" in txt:
                col_btns[col] = (cx, cy)

        weights = self.dynamic_stat_weights(wave, stats)
        best_col = 0
        best_score = -1e9
        for i in range(4):
            t = col_texts[i]
            if not t.strip():
                continue
            sc = self.score_stat_modifiers(t, wave, stats)
            # W11 recorded nonfatal HP loss, upper quartile by armor band
            # (runs 1-31). This is a planning estimate, not a damage formula.
            # Only value explicit HP upgrades, never shop or conditional text.
            if (6 <= wave <= 10 and not self.has_handcuffs and sc > 0
                    and "护甲" in stats and "最大生命值" in stats
                    and not (wave <= 8 and stats["护甲"] <= 2 and stats["最大生命值"] >= 28)):
                armor = stats["护甲"]
                hit = 19 if armor < 4 else (17 if armor < 7 else 15)
                missing = 3 * hit + 1 - stats["最大生命值"]
                if missing > 0:
                    for sign, amount, key in _STAT_MOD_RE.findall(t):
                        if key == "最大生命值" and sign in ("+", "十") and int(amount) in (3,6,9,12):
                            # +3 HP clears the reroll floor but stays below critical +1 armor.
                            sc += min(missing, int(amount)) * max(0., 29. - weights[key])
                            break
            # Before Waves 10-15 Pursuers & Elite Bosses (`魔母` 140g/s lunge in Iter39_W12 at +3% Speed fix!),
            # ensure explicit `+3%/+6%/+9%/+12% 速度` level-up rolls clear `armor_fish` (118) whenever Speed <= 7%
            # WITHOUT double-counting +157 pts on top of `w["速度"]=34` (`482.5` pts in Iter50_W8 starving HP/Armor/Ranged!).
            if 7 <= wave <= 15 and stats.get("速度", 99) <= 9:
                spd_cur_u = stats.get("速度", 5)
                for sign, amount, stat in _STAT_MOD_RE.findall(t):
                    if stat == "速度" and sign in ("+", "十") and int(amount) >= 3:
                        if spd_cur_u <= 7:
                            sc = max(sc, 122.0 + 4.0 * min(int(amount), 9))
                        break
            if sc == 0.0:
                for st_name, w in weights.items():
                    if st_name in t and w > 0:
                        sc += w * 1.5
            if sc > best_score:
                best_score = sc
                best_col = i

        # Smart Level-Up Reroll: never waste a precious level-up on dead filler (+10 Luck = 16 pts)
        # when rerolling for +2/+3 Armor (116..174 pts) or +2/+3 Ranged Damage (108..162 pts) costs pennies!
        if getattr(self, "_upg_reroll_wave", -1) != wave:
            self._upg_reroll_wave = wave
            self._upg_reroll_cnt = 0
        core_deficit = (
            wave >= 4
            and (
                stats.get("护甲", 0) < (2 if wave <= 6 else (4 if wave <= 9 else 7))
                or stats.get("最大生命值", 20) < (18 + wave * 2)
                or stats.get("远程伤害", 0) < max(2, wave - 3)
                or (wave >= 5 and stats.get("攻击速度", 0) < 20)
                or (wave >= 6 and (stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.35) < (9.0 if wave <= 8 else 15.0))
                or stats.get("速度", 5) <= (13 if wave >= 8 else 8)
            )
        )
        ranged_starved_upg = (wave >= 3) and (stats.get("远程伤害", 0) < max(2 if wave >= 4 else 1, wave - 2))
        arm_upg_floor = 1 if wave <= 6 else (3 if wave <= 9 else (5 if wave <= 12 else (8 if wave <= 15 else 10)))
        def_starved_upg = (wave >= 5 and stats.get("护甲", 0) <= arm_upg_floor) or (wave >= 6 and stats.get("生命窃取", 0) <= 2)
        spd_ls_crisis_upg = (not _GOLEM) and wave >= 8 and (
            stats.get("生命窃取", 0) <= 1 or stats.get("速度", 5) <= (8 if wave <= 9 else 10)
        )
        ranged_zero_crisis = (not _GOLEM) and (wave >= 4) and (stats.get("远程伤害", 0) <= max(1, wave - 4))
        best_has_ranged_or_crit_arm = (
            ("远程伤害" in col_texts[best_col])
            or (stats.get("护甲", 0) <= 1 and "护甲" in col_texts[best_col])
            or ("攻击速度" in col_texts[best_col] and best_score >= 82.0)
            or ("伤害" in col_texts[best_col].replace("近战伤害", "").replace("元素伤害", "") and best_score >= 82.0)
        )
        # Never burn precious Waves 1-5 gold rerolling solid Tier-1 white upgrades, EXCEPT when entering W4+ at 0-1 Ranged Damage (Iter24_W7 `远:0` fix!)
        if ranged_zero_crisis and not best_has_ranged_or_crit_arm:
            min_accept_upg = 106.0
        elif wave <= 5:
            min_accept_upg = 40.0 if wave >= 3 else 26.0
            if (
                wave >= 4
                and (stats.get("护甲", 0) <= 2 or stats.get("最大生命值", 20) <= 24 or stats.get("远程伤害", 0) <= 3)
                and not any(
                    k_e in col_texts[best_col]
                    for k_e in ("护甲", "远程伤害", "最大生命值", "攻击速度", "速度", "收获", "生命窃取", "生命再生", "伤害")
                )
            ):
                # Reroll `46.0`-pt `+10 幸运` on Waves 4-5 when Armor<=2 / HP<=24 (`Iter96_W5` `甲:1, HP:22` fix!)
                min_accept_upg = max(min_accept_upg, 58.0)
        else:
            min_accept_upg = 76.0 if ranged_starved_upg else (76.0 if def_starved_upg else (42.0 if core_deficit else 26.0))
            if (not _GOLEM) and 6 <= wave <= 9 and stats.get("护甲", 0) <= 2 and ("护甲" not in col_texts[best_col]):
                # When dangerously thin at 0..2 Armor in Waves 6-9 (`Iter96_W6-W8` entering Horned Brutes at `甲:1` fix!),
                # spend 1 cheap reroll past `76..96`-pt Tier-1 cards (`+1远` 96pt) to fish for `+2/+3 护甲`, keeping `>=100`-pt Tier-2+ cards!
                min_accept_upg = max(min_accept_upg, 98.0)
        if spd_ls_crisis_upg and not any(
            k_u in col_texts[best_col] for k_u in ("生命窃取", "速度", "护甲", "远程伤害", "最大生命值")
        ):
            # Prevent `76.0`-pt `+5% 暴击率` (`5 * 15.2 == 76.0`) from bypassing upgrade reroll at `0%` Lifesteal / `+7%` Speed (`Iter83_W9` fix!)
            min_accept_upg = max(min_accept_upg, 92.0)
        # Non-extremist Armor-deficit upgrade threshold (`Iter79_W13` `-33g` rerolling `103/112`-pt Tier-2/3 cards into an `80`-pt card fix!):
        # Only reject weak `< 92`-pt white filler cards when Armor is below curve (or `< 108` in true `<= 4` Armor crisis at `wave >= 10`),
        # NEVER burning `-14g..-19g` rerolling past an already-strong `95..115`-pt Max-HP / DPS / Speed Tier-2/3 upgrade!
        if (not _GOLEM) and wave >= 10 and stats.get("护甲", 0) <= arm_upg_floor and ("护甲" not in col_texts[best_col]):
            min_accept_upg = max(min_accept_upg, 108.0 if stats.get("护甲", 0) <= 4 else 92.0)
        armor_fish = (not _GOLEM) and _DEF_ON and wave >= 3 and stats.get("护甲", 0) < _armor_target(wave)
        if armor_fish:
            min_accept_upg = max(min_accept_upg, 106.0 if (wave >= 8 and stats.get("护甲", 0) <= 3) else 92.0)
        if best_score < min_accept_upg and getattr(self, "_upg_reroll_cnt", 0) < (3 if armor_fish else 2):
            reroll_u = self.find_button(items, ["刷新"], min_y=510, max_y=655)
            if reroll_u:
                rcost_u = 10
                m_ru = _PRICE_NUM_RE.search(reroll_u[2].translate(_FULLWIDTH_TRANS))
                if m_ru:
                    rcost_u = int(m_ru.group(1))
                upg_gold: Optional[int] = None
                for gx, gy, gtxt, gconf in items:
                    if gconf >= 0.45 and gx <= 210 and 110 <= gy <= 185:
                        mg_u = _PRICE_NUM_RE.search(gtxt.translate(_FULLWIDTH_TRANS))
                        if mg_u:
                            upg_gold = int(mg_u.group(1))
                            break
                savings = getattr(self.ocr,"_savings",{})
                keep = savings.get("left",0) if self.has_piggy_bank and wave<19 else 0
                if keep and (upg_gold is None or upg_gold-rcost_u < keep+keep//5):
                    return (*(col_btns[best_col] or (132+best_col*242,495)), f"保本升级#{best_col+1} {col_texts[best_col][:18]}")
                if rcost_u <= (28 + wave * 3) and (upg_gold is None or upg_gold >= rcost_u + 16):
                    self._upg_reroll_cnt = getattr(self, "_upg_reroll_cnt", 0) + 1
                    return reroll_u[0], reroll_u[1], f"🔄重刷低分升级卡(最高{best_score:.1f}<{min_accept_upg:.0f} | {reroll_u[2]})"

        self._upg_reroll_cnt = 0
        if col_btns[best_col]:
            bx, by = col_btns[best_col]
            return bx, by, f"升级卡#{best_col + 1}(分{best_score:.1f} | {col_texts[best_col].strip()[:16]})"
        return 132 + best_col * 242, 495, f"升级卡#{best_col + 1}"

    def _evaluate_card(
        self, text: str, wave: int, stats: Dict[str, int], weapons_owned: int, is_crate: bool = False
    ) -> Tuple[int, float]:
        """Return (priority_tier, score). Lower priority_tier buys FIRST when affordable!
        Tier 0: Discount multipliers (`优惠券`, `回收装置`, early `存钱罐`) -> ALWAYS BUY FIRST!
        Tier 1: Core Weapon (`弹弓`) -> 100% pure Slingshot pool!
        Tier 2: High-value passive items!
        """
        # CRITICAL (Wave 6 头部创伤 '+6%伤害 -8范围'): Passive items often have '+X%伤害' AND '+/-Y范围' or '击退'!
        # Real weapon cards ALWAYS have '伤害：'/'伤害:' (with colon) or '冷却' or '(远战)'/'(近战)'!
        is_weapon_card = (
            ("伤害：" in text or "伤害:" in text or "冷却" in text)
            and (
                "冷却" in text
                or "（远战）" in text
                or "(远战)" in text
                or "（近战）" in text
                or "(近战)" in text
                or "击退：" in text
                or "击退:" in text
                or "暴击：x" in text
                or "暴击:x" in text
            )
        )

        is_slingshot = is_sling_text(text)
        if is_slingshot:
            return 1, 160.0 + 30.0 * self._parse_slingshot_tier(text)

        for b_name, b_score in BACKUP_RANGED_WEAPONS:
            if b_name in text and (is_weapon_card or "远战" in text or "枪械" in text or "医疗" in text):
                # Hybrid Sustain-Insurance Sidearm Law (Carbon v14.0):
                #   - Allow up to 1x `医疗枪` (40-55% innate Lifesteal, 0.58s fast heal beam, 100% Ranged scaling!)
                #     OR 1x `冲锋枪` (0.17s = 6 hits/sec rapid Lifesteal & Ugly-Tooth slow trigger!) whenever <6 weapons
                #     so sustain NEVER depends solely on rolling `磨刀石/蘑菇` in shop RNG, while keeping 5x Primitive Slingshots!
                sustain_low_now = (stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.35) < 14.5
                has_lifesteal_for_smg = stats.get("生命窃取", 0) >= 3 or getattr(self, "has_crit_synergy", False)
                # Pure 6x Primitive (`弹弓`) Tag-Pool Discipline (Carbon v14.8):
                # Buying `医疗枪` (`医疗, 枪械`) in Wave 2-3 pollutes shop weapon-tag rolls with 2 non-Primitive tags, loses 6/6 Primitive HP,
                # and adds an off-center white gun sprite; only take a backup ranged weapon if starved at <=3 weapons in Wave >=4!
                if (
                    (weapons_owned <= 3 and wave >= 4 and b_name in ("冲锋枪", "医疗枪"))
                    or (weapons_owned < 6 and b_name in self.owned_sidearms)
                    or (weapons_owned == 6 and b_name in self.owned_sidearms and self._parse_slingshot_tier(text) >= 2)
                    or (b_name in ("加特林", "核弹") and weapons_owned < 6 and wave >= 8 and len(self.owned_sidearms) < 1)
                ):
                    return 1, b_score
                return 3, -100.0

        # Disable generic '远战' catch-all in Wave 1 so tag pool stays 100% Primitive (弹弓)!
        if (
            is_weapon_card
            and "远战" in text
            and wave >= 3
            and weapons_owned <= 2
            and "元素" not in text
            and "虚灵" not in text
            and not any(el in text for el in ELEMENTAL_ONLY_RANGED)
        ):
            return 1, 90.0
        if is_weapon_card and "远战" in text:
            return 3, -100.0

        if is_weapon_card or "（近战）" in text or "(近战)" in text:
            return 3, -100.0
        for wname in OTHER_WEAPON_NAMES:
            if wname != CORE_WEAPON_NAME and wname in text and ("原始" in text or "枪械" in text or "精准" in text or "医疗" in text or "元素" in text or "徒手" in text or "重型" in text):
                return 3, -100.0

        # OCR-PROOF NIGHTMARE RUN-KILLER, BUILD-CAP & SPEED-FLOOR HARD VETOES:
        # Never allow high raw stats (+3 Armor / +15% Damage on 链球, +8 Ranged on 手铐, +20% AtkSpd on 灰烬, +15 HP on 拷问)
        # to overpower a soft penalty! Return (3, -900.0) unconditionally so they are NEVER bought/locked and ALWAYS banished in crates!
        t_nosp = text.replace(" ", "")
        if (
            "手铐" in t_nosp
            or "链球" in t_nosp
            or "武器冷却时间不低于" in t_nosp
            or "冷却时间最短" in t_nosp
            or "镣铐" in t_nosp
            or "速度上限" in t_nosp
            or "为上限" in t_nosp
            or ("最大生命值现在" in t_nosp)
            or ("+8近战" in t_nosp and "+8远程" in t_nosp)
            or ("-1消耗性治疗" in t_nosp)
            or ("-2消耗性治疗" in t_nosp)
            or ("-3消耗性治疗" in t_nosp)
            or ("+10%敌人" in t_nosp)
            or any(
                deadly in t_nosp
                for deadly in (
                    "异形虫", "老鼠", "外星绅士", "温柔的外星人", "温柔外星人",
                    "蝾螈", "灰烬", "沙漏", "破损沙漏", "奇怪的幽灵", "怪异的幽灵", "1点生命值开始",
                    "拷问", "酷刑", "献血", "捐血", "血淋淋的手", "每秒受到", "孔雀", "芹菜茶", "诱饵",
                    "出现特殊敌人", "黑旗", "雕像", "三角之力", "三角形之力",
                )
            )
        ):
            return 3, -900.0
        # Guard against `玻璃大炮 (+25%伤害 -3护甲)` slashing Ranger's scarce Armor below 10 (`Iter81_W10` `159g` `甲:7->4` before W12 defeat fix!),
        # and prevent retail `82g 机械黄蜂 (+10%构建物的攻击速度 +6%速度)` from exploiting high Speed weight on turretless Slingshot (`Iter81_W7` fix!):
        if "玻璃大炮" in t_nosp and stats.get("护甲", 0) < 13:
            return 3, -240.0
        if (not is_crate) and "机械黄蜂" in t_nosp and stats.get("速度", 5) >= 3:
            return 3, -45.0
        # Verified +3 armor/+5 HP/-5 speed variant: apply as a minimum score floor AFTER full stat evaluation
        # (NEVER an early `return 2, 145.0` ceiling that crushed `士兵头盔` from 425 -> 145 behind `218g 章鱼 分331` at W10 `甲:4` in Iter #86!).
        helmet_def_floor = (
            9 <= wave <= 11
            and weapons_owned == 6
            and "士兵头盔" in t_nosp
            and all(k in t_nosp for k in ("+3护甲", "+5最大生命值", "-5%速度"))
            and 13 <= stats.get("速度", 0) < 24
            and stats.get("护甲", 99) <= 4
            and stats.get("最大生命值", 99) < 18 + 2 * wave
        )
        # Only guard against heavy -8%/-10% speed armor right at Pursuit waves (W10+) when Speed is critically low (<12%):
        if any(hw in text for hw in ("士兵头盔", "勇士头盔", "重甲")) and wave >= 10 and stats.get("速度", 5) < 12:
            return 3, -120.0
        # 3) Sad Tomato (`悲伤的番茄`: +8 HP Regen, start wave at 50% HP):
        #    Avoid starting at half HP in bursts. Ranger's penalty applies to max HP.
        if "悲伤的番茄" in text or "50%生命值开始" in t_nosp:
            return 3, -240.0
        # Avoid trading scarce armor for crit on a fragile midgame build.
        if ("墨镜" in t_nosp and wave >= 7 and stats.get("护甲", 99) <= 3
                and stats.get("最大生命值", 99) <= 18 + 2*wave
                and not self.has_crit_synergy):
            return 3, -40.0
        if "眼罩" in text and "海盗眼罩" not in text:
            return 3, -40.0

        # Never lock/buy `猪猪存钱罐` in Waves >= 7 (or Wave 6 when Attack Speed < 20%): buying a 77..130g Piggy Bank in W7+
        # froze W7-W8 rerolls/combines (`0x T3, 15% AS, 0% Dmg, 513g corpse` in Iter72_W9 & `506g corpse` in Iter66_W14!).
        if "存钱罐" in text:
            if (
                weapons_owned < 6
                or wave >= 7
                or (wave == 6 and (stats.get("攻击速度", 0) < 20 or stats.get("护甲", 0) < 3))
                or stats.get("速度", 0) < 0
                or stats.get("最大生命值", 20) < (15 + 2 * wave)
                or (wave >= 4 and stats.get("护甲", 0) < (1 if wave <= 5 else 2))
                or (wave >= 5 and max(stats.get("生命窃取", 0), stats.get("生命再生", 0)) <= 0)
                or (wave >= 5 and stats.get("远程伤害", 0) < max(2, wave - 2))
            ):
                return 3, -25.0
        # Six slingshots count as one weapon type (`果冻` gives only +1 Max HP, and `280g 蜘蛛` gives only +6% AS instead of +36% AS
        # while charging full Red Tier-4 `280g` retail price & clogging W13-W14 lock slots in `Iter92_W13-W14`! Keep FREE crate `蜘蛛`!).
        if (weapons_owned >= 5 and wave >= 4 and len(self.owned_sidearms) <= 1 and "果冻" in t_nosp
                and ("武器" in t_nosp or "最大生命" in t_nosp)):
            return 3, -60.0
        if (not is_crate) and weapons_owned >= 5 and len(self.owned_sidearms) == 0 and "蜘蛛" in t_nosp:
            return 3, -35.0
        if (not is_crate) and wave >= 13 and "狩猎战利品" in t_nosp:
            return 3, -25.0
        if "钉子" in t_nosp and "工程" in t_nosp and stats.get("工程学",0)<8:
            return 3, -80.
        # Keep the next offensive purchase affordable when HP is already on target (retail shop only — never reject FREE crate `触手`!).
        if ((not is_crate) and weapons_owned==6 and 8<=wave<=10 and stats.get("最大生命值",0)>=42
                and stats.get("护甲",0)>=3 and stats.get("生命窃取",0)>=4
                and stats.get("远程伤害",99)<wave-2 and stats.get("攻击速度",99)<30):
            if "酸液" in t_nosp:
                return 3,-40.
        db_hit = lookup_item(text)
        if db_hit is not None:
            db_name, db_info = db_hit
            # `结` (Knot) permanently locks weapon slots and blocks Slingshot combines!
            if db_name == "结" and (wave <= 17 or weapons_owned < 6):
                return 3, -240.0
        else:
            db_name, db_info = None, None

        # Per-stat `ITEM_DB` reconciliation: dark-red negative lines at the bottom of shop cards (e.g. `-3最大生命值` on `皮革背心` in Iter45_W7!)
        # are frequently truncated by RapidOCR even when green positive lines (`+2护甲 +6%闪避`) were parsed. Supply any missing `ITEM_DB` stats!
        eval_text = text
        if db_info is not None and db_info.get("stats"):
            clean_for_keys = re.sub(r"当?站立不动时[^，。.\n]*", " ", text)
            clean_for_keys = re.sub(r"对头目和精英怪[^，。.\n]*", " ", clean_for_keys)
            clean_for_keys = re.sub(r"构[建筑]物的?\s*攻击速度", "工程学", clean_for_keys)
            parsed_keys = {("暴击率" if k == "暴击" else k) for _, _, k in _STAT_MOD_RE.findall(clean_for_keys)}
            missing_parts = [
                f"{'+' if v >= 0 else '-'}{abs(int(round(v)))}{k}"
                for k, v in db_info["stats"].items()
                if v != 0 and ("暴击率" if k == "暴击" else k) not in parsed_keys
            ]
            if missing_parts:
                eval_text = f"{text} {' '.join(missing_parts)}"
        # Retail Anti-Immobilization Speed Floor (`Iter83_W8-W10` `蜂蜜(-3%)+勋章(-4%)+丑牙(-3%) -> +4% Speed` & W10 locking 2nd `勋章 -> 0% Speed` fix!):
        # Exempts `丑牙` (-30% enemy slow S+++ keystone!) and FREE `0g` crates (`is_crate == True`), while preventing retail gold
        # from buying/locking non-Ugly-Tooth negative-Speed items that slash kiting Speed below +6% (W8) / +10% (W9-10) / +11% (W11+)!
        if (not is_crate) and wave >= 8 and not ("丑牙" in text or db_name == "丑牙" or "敌人时能使其速度" in t_nosp):
            spd_cut_card = sum(
                -float(ns)
                for sg, ns, sk in _STAT_MOD_RE.findall(eval_text.replace("攻击速度", "攻速"))
                if sk == "速度" and sg not in ("+", "十")
            )
            if spd_cut_card < 0.0:
                heavy_armor_rescue = (
                    stats.get("护甲", 0) <= (5 if wave <= 10 else 6)
                    and any(ak in eval_text.replace(" ", "") for ak in ("+3护甲", "+4护甲", "士兵头盔"))
                )
                min_retail_spd = (
                    5.0
                    if heavy_armor_rescue
                    else (6.0 if wave == 8 else (10.0 if wave <= 10 else 11.0))
                )
                if (float(stats.get("速度", 5)) + spd_cut_card) < min_retail_spd:
                    return 3, -85.0
        sc = self.score_stat_modifiers(eval_text, wave, stats)
        if helmet_def_floor:
            sc = max(sc, 145.0)

        matched_legacy_kw = False
        for kw, bonus in PASSIVE_ITEM_BONUSES:
            if (kw in text) or (db_name is not None and kw == db_name):
                matched_legacy_kw = True
                if _GOLEM and kw in _SUSTAIN_ONLY_ITEMS:
                    continue
                if kw == "敌人时能使其速度" and ("丑牙" in text or db_name == "丑牙"):
                    continue
                if kw == "触手":
                    # +3% Crit + 20% heal on Crit kill across 6x 4-bounce Slingshots (~24 crit rolls/sec, built-in Slingshot base Crit!):
                    # Key multi-channel burst sustain engine from `Iter63_W18` (`5x` W16 hits healed back to 100%)!
                    # Retail readiness gate (`Iter101_W3` `49g 触手` at `5/6` weapons & `0%` Crit burning `86%` of W3 gold and starving
                    # the 6th Slingshot across W3-W4! Always keep FREE crate `触手` `is_crate == True`!).
                    if (not is_crate) and weapons_owned < 6 and wave <= 6:
                        sc += 10.0
                    elif (
                        (not is_crate)
                        and wave <= 7
                        and stats.get("暴击率", 0) < 12
                        and (
                            stats.get("远程伤害", 0) < wave
                            or stats.get("攻击速度", 0) < 20
                            or stats.get("_t1", 0) >= 3
                        )
                    ):
                        sc += bonus * 0.22
                    else:
                        sc += bonus * min(1.05, max(0.58, (stats.get("暴击率", 0) + 9.0) / 20.0))
                    continue
                if kw == "南瓜":
                    # Pumpkin ONLY buffs Piercing (`贯通伤害`), NOT Slingshot Bounce! Only score bonus if we own Pierce!
                    if getattr(self, "has_pierce_item", False):
                        sc += bonus
                    continue
                if kw == "回收装置":
                    # Retail `64g 回收装置` (`Iter95_W6` at `甲:3, 远:4`!) needs ~10 recycled crates to even break even (`-40g` net midgame tempo loss!).
                    # Keep FREE crate `回收装置` (`is_crate == True`), while pricing retail `回收装置` at its true net residual value (`14 pts`).
                    if wave <= 9 and weapons_owned >= 6 and stats.get("远程伤害", 0) >= 4:
                        sc += (34.0 if is_crate else 14.0) * (1.0 if wave <= 7 else 0.55)
                    continue
                if kw == "存钱罐" and wave >= 7:
                    continue
                if kw == "鱼饵":
                    # `鱼饵` (`item_lure`): +2 HP Regen & spawns 2 `搜刮者` (Loot Aliens = 2 FREE Crates!) next wave!
                    # Eagerly take/buy ONLY when DPS, flat Ranged Damage & Slingshot tiers can melt +2 450-HP auto-aim-distracting Looters
                    # (`Iter88_W7` `远:3, 3白3蓝` buying `67g 鱼饵` into Wave-8 Horned Brutes `13 dmg/hit` wipeout fix!):
                    t34_bonus_base = (stats.get("_t3", 0) * 1.5 + stats.get("_t4", 0) * 3.0)
                    r_now_lure = stats.get("远程伤害", 0)
                    dps_chk_lure = (
                        max(4.0, 10.0 + t34_bonus_base + r_now_lure * 0.85)
                        * max(0.5, 1.0 + 0.01 * stats.get("伤害", 0))
                        * max(0.5, 1.0 + 0.01 * stats.get("攻击速度", 0))
                    )
                    w8_brute_unready = ((wave + 1) == 8) and (
                        r_now_lure < 9 or (stats.get("_t3", 0) + stats.get("_t4", 0)) < 1
                    )
                    if (
                        (wave + 1) in (11, 12, 14, 15, 17, 18, 20)
                        or w8_brute_unready
                        or (wave >= 5 and r_now_lure < wave + 1)
                        or (wave >= 7 and stats.get("_t1", 0) >= 2)
                        or (wave >= 6 and dps_chk_lure < 11.5 + wave * 1.65)
                        or ((not is_crate) and wave >= 9 and stats.get("生命窃取", 0) <= 1 and stats.get("速度", 5) <= 8)
                    ):
                        return 3, -45.0
                    sc += bonus
                    continue
                if kw == "蜗牛" and stats.get("速度", 5) < 13:
                    continue
                if kw == "危险的兔子" and wave >= 13:
                    continue
                if kw == "肥料" and wave >= 6:
                    continue
                if kw == "旗帜" and (not is_crate) and stats.get("范围", 50) >= 68 and (5 + int(getattr(self, "net_knockback", 0)) - 5) <= 0:
                    # At +68..+95 Range, buying `118g 旗帜 (-5击退)` wipes out 100% of Slingshot base knockback while starving HP (`Iter89_W9-W10` `36 HP` fix!)
                    sc -= 34.0
                    continue
                if kw in ("翅膀", "溜冰鞋", "无檐小便帽", "指南针") and stats.get("速度", 5) >= 5 and wave >= 5 and stats.get("远程伤害", 0) < max(4, wave - 2):
                    # When Ranged-starved in Waves 5-9 (`远程伤害 <= 3` at W7 in Iter47_W7 77g `指南针` at +14% Speed fix!), never burn weapon/DPS gold on extra Speed!
                    sc -= 58.0 if stats.get("速度", 5) >= 10 else 36.0
                    continue
                if kw in ("翅膀", "溜冰鞋", "无檐小便帽", "指南针") and stats.get("速度", 5) >= 15:
                    if wave >= 7 and (stats.get("护甲", 0) <= 5 or stats.get("攻击速度", 0) < 35 or (wave >= 10 and stats.get("伤害", 0) < wave)):
                        continue
                    sc += 6.0
                    continue
                if kw in ("金属探测器", "生成更多树木", "背包", "肥料") and wave >= 6 and (
                    stats.get("护甲", 0) <= 4
                    or (
                        max(4.0, 10.0 + stats.get("远程伤害", 0) * 0.85)
                        * max(0.5, 1.0 + 0.01 * stats.get("伤害", 0))
                        * max(0.5, 1.0 + 0.01 * stats.get("攻击速度", 0))
                        < 10.2 + wave * 1.38
                    )
                ):
                    continue
                if kw in ("头盔", "金属板", "石头皮肤") and "-2%速度" in text.replace(" ", "") and stats.get("速度", 5) <= 9 and wave >= 7:
                    continue
                if kw == "狩猎战利品" and (stats.get("暴击率", 0) < 15 or ((wave + 1) in (11, 12, 14, 17, 18, 20) and stats.get("护甲", 0) <= 5)):
                    # Never spend 136g retail gold on Hunting Trophy right before W11 Elite at 6% Crit (Run 183417 W10 fix!),
                    # EXCEPT in a FREE `0g` loot crate (`Iter78_W12` `狩猎战利品 < +33g` fix!), where 0-downside Crit gold snowballs +180..300g!
                    if is_crate and wave <= 16 and stats.get("暴击率", 0) >= 6:
                        sc += max(42.0, bonus * min(1.0, (stats.get("暴击率", 0) + 4.0) / 18.0))
                    else:
                        sc += 10.0
                    continue
                if kw == "咖啡" and stats.get("攻击速度", 0) >= 48:
                    sc += 14.0
                    continue
                if kw in ("银质子弹", "银弹") and wave <= 12 and (stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.5) < 8.5:
                    continue
                if kw == "小型弹匣" and stats.get("伤害", 0) <= -8:
                    continue
                if kw in ("萌萌猴", "可爱猴子"):
                    if getattr(self, "monkey_count", 0) >= 1 and wave <= 12:
                        sc += 4.0
                        continue
                    # On Ranger (+50% Ranged modifier!), `-1 远程伤害` on Cute Monkey costs -2 effective Ranged Damage (`9->7` in Iter55_W7!);
                    # when sustain (`花园` or `regen + 1.4*lifesteal >= 6`) is ALREADY online, do not cut Ranged below `max(9, wave + 1)`!
                    sustain_ok_m = (stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.4) >= 6.0 or getattr(self, "garden_count", 0) >= 1
                    if (not is_crate) and wave >= 6 and (stats.get("远程伤害", 0) - 2) < max(5, wave - 2):
                        return 3, -35.0
                    if sustain_ok_m and (stats.get("远程伤害", 0) - 2) < max(9, wave + 1):
                        continue
                    if (not sustain_ok_m) and stats.get("远程伤害", 0) < max(8, wave - 1):
                        continue
                if kw == "花园" and getattr(self, "garden_count", 0) >= 1 and wave <= 13:
                    # A 2nd retail Garden (`121g` in Iter48_W11 at `远:6`!) starves Slingshot/Ranged upgrades before W12 Elite Boss!
                    if stats.get("远程伤害", 0) < wave + 1 or stats.get("生命窃取", 0) >= 5:
                        sc += 12.0
                        continue
                sc += bonus
        matched_trap_kw = False
        for kw, pen in TRAP_ITEMS:
            if (kw in text) or (db_name is not None and kw == db_name):
                matched_trap_kw = True
                sc += pen

        # Apply exact official 236-item encyclopedia passive valuation / trap penalty for any item not in legacy lists
        # (e.g. Sifd的圣物, Grind的魔法绿叶, 高脚杯, 义警戒指, 灰烬, 蝾螈, 沙漏, 破损沙漏, 孔雀, 围巾, 黑旗, 海星, 骨骰, 鬼火):
        if db_info is not None:
            db_bonus = float(db_info.get("bonus", 0.0))
            if db_name == "Grind的魔法绿叶":
                # Avoid double-counting `+3HP/+1%窃取/+1再生` parsed from `"敌袭结束时..."` prose AND decay by remaining waves!
                rem_w_frac = max(0.0, min(1.0, (18.0 - float(wave)) / 11.0))
                sustain_now_g = stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.35 + getattr(self, "garden_count", 0) * 6.0
                if wave >= 10 and (stats.get("远程伤害", 0) < wave + 3 or stats.get("攻击速度", 0) < 28) and stats.get("最大生命值", 0) >= 42 and sustain_now_g >= 10.5:
                    sc = min(sc, 26.0)
                else:
                    sc = sc * 0.25 + db_bonus * rem_w_frac
            elif db_name == "线圈":
                # `线圈` (`+5击退, 每1击退会+1%伤害 [net_kb]`): exact %Damage gain after +5 KB is `net_kb + 5`
                # (`-5 + 5 = 0%` at `net_kb = -5` in Iter60_W11 `165g 线圈`, and `+5%` at `net_kb = 0` in Iter64_W7 lock fix!).
                # Do not double-count `+27.5` positive-KB surplus with `15.5/pt` %Dmg so `线圈` isn't locked/bought at 115..165g when `net_kb <= 2`!
                net_kb_now = int(getattr(self, "net_knockback", 0))
                eff_coil_dmg = float(net_kb_now + 5)
                w_dmg_coil = min(7.2, float(self.dynamic_stat_weights(wave, stats).get("伤害", 7.2)))
                kb_overlap = 14.0 if net_kb_now >= 0 else 0.0
                sc += max(-12.0, min(75.0, eff_coil_dmg * w_dmg_coil - kb_overlap))
            elif db_name == "蜘蛛":
                # `蜘蛛` (`+12%伤害 -3%闪避 -5收获, 持有每一种不同的武器+6%攻击速度`, `280g` in `Iter92_W13-W14`!):
                # Score exact weapon-family diversity count (`1 + len(owned_sidearms)`) ONCE without double-counting `db_bonus = +26`!
                n_wtypes = 1 + len(self.owned_sidearms)
                w_as_sp = min(11.5, float(self.dynamic_stat_weights(wave, stats).get("攻击速度", 8.5)))
                sc += float(n_wtypes) * 6.0 * w_as_sp
            elif db_bonus < 0.0 and not matched_trap_kw:
                sc += db_bonus
            elif db_bonus > 0.0 and not matched_legacy_kw:
                if not (_GOLEM and db_name in _SUSTAIN_ONLY_ITEMS):
                    sc += db_bonus

        # Retail Shop Anti-Vacuum-Suction Knockback Floor (`Iter100_W13-W15` locking & buying 2nd `162g 酸液` at `net_kb=-5 -> -7`,
        # causing `eff_kb = 5 + (-7) = -2` 48-bounces/sec vacuum pull-in of Wave 15 `疯狂斩击者` + 40-mob horde!):
        # Moderate dips down to `net_kb = -5` (`eff_kb >= 0`, zero pull-in) remain allowed & recoverable via `+击退`,
        # but never spend retail gold to push `net_kb` into `<= -6` active vacuum suction once HP is healthy!
        if not is_crate:
            db_kb_ret = lookup_item(eval_text)
            card_kb_ret = ITEM_KNOCKBACK.get(db_kb_ret[0], 0) if db_kb_ret is not None else 0
            if card_kb_ret == 0:
                for _ks, _kn in re.findall(r"([+\-−十])\s*(\d+)\D{0,4}击退", eval_text):
                    card_kb_ret += int(_kn) * (1 if _ks in ("+", "十") else -1)
            if (
                card_kb_ret < 0
                and (int(getattr(self, "net_knockback", 0)) + card_kb_ret) <= -6
                and stats.get("最大生命值", 30) >= (18 + wave * 1.6)
            ):
                sc = min(sc, 16.0)

        # A fragile build with recurring healing still needs to survive
        # the second charge. Prioritize simultaneous HP and armor gains.
        if (7 <= wave <= 10 and weapons_owned == 6 and
                0 < stats.get("最大生命值",99) < 15+2*wave and
                stats.get("护甲",99) <= 4 and stats.get("生命窃取",0) >= 4):
            gains = {k:int(n) for sign,n,k in _STAT_MOD_RE.findall(t_nosp)
                     if sign in ("+", "十")}
            if gains.get("最大生命值",0)>=3 and gains.get("护甲",0)>=1 and sc>=90:
                sc += 52.
        # Defer a new discount or a second healing engine in retail shop when the next
        # waves need immediate damage or mobility (NEVER zero out FREE `0g` loot crate `花园` or `优惠券`, `Iter78_W9` fix!).
        if (not is_crate) and 8 <= wave <= 10 and weapons_owned == 6:
            slow = stats.get("速度",99) < 10
            low_rate = stats.get("攻击速度",99) < 30
            if slow or low_rate:
                if "优惠券" in text and (wave >= 9 or (slow and low_rate)):
                    return 2, 0.
                if "花园" in text and stats.get("生命窃取",0) >= 8:
                    return 2, 0.
        # Before Wave 11 Pursuers / Wave 12 Elite Boss, do not spend retail gold on a -5% coupon over HP/Armor/Speed survival.
        if (not is_crate) and wave in (10, 11) and weapons_owned == 6:
            if "优惠券" in text and (
                stats.get("远程伤害", 99) < 11
                or stats.get("护甲", 99) < 7
                or stats.get("最大生命值", 99) < 42
            ):
                return 2, 0.
        if wave==10 and weapons_owned==6:
            # The generic HP penalty jumps at 42. At 43+ HP the vest
            # buys more effective health even with a full -3 HP charge.
            if ("皮革背心" in text and stats.get("最大生命值",0)>=43
                    and 0<=stats.get("护甲",99)<=7 and stats.get("闪避",99)<50):
                sc=max(sc,108.)
        # Otherwise retain discount and stabilized Piggy Bank priorities (only when 6/6 weapons & healthy tempo are already online!).
        piggy_ready = (
            "存钱罐" in text
            and 4 <= wave <= 6
            and weapons_owned >= 6
            and stats.get("速度", 0) >= 3
            and stats.get("最大生命值", 20) >= (16 + 2 * wave)
            and stats.get("远程伤害", 0) >= max(3, wave - 2)
            and (wave <= 5 or stats.get("攻击速度", 0) >= 20)
        )
        discount_ready = (
            wave <= 9
            and any(d in text for d in DISCOUNT_FIRST_ITEMS)
            and (weapons_owned >= 5 or (wave >= 4 and weapons_owned >= 4))
        )
        if discount_ready or piggy_ready:
            return 0, max(sc, 75.0)
        if any(d in text for d in DISCOUNT_FIRST_ITEMS) and wave >= 10:
            # Late-wave retail `-5%` Coupon (`44..75g` in Iter67_W11) cannot pay back 880..1500g in time, whereas a FREE crate Coupon in W10-W16 still saves 40..75g!
            return 2, (max(sc, 38.0) if (is_crate and wave <= 16) else min(sc, 22.0))
        if any(d in text for d in DISCOUNT_FIRST_ITEMS) and weapons_owned < 5 and wave <= 3:
            # Never let a Wave 1-3 `-5%` Coupon starve guaranteed early Slingshot slots (`weapons=3->4` in Iter31_W1-W4 fix!)
            return 2, min(sc, 35.0)

        return 2, sc

    @staticmethod
    def _parse_slingshot_tier(text: str) -> int:
        """Deterministically parse Slingshot Tier 1..4 using exact base damage (`|10`,`|13`,`|16`,`|20`)
        and bounce count (`反弹: 1/2/3/4`) BEFORE Roman numerals so RapidOCR '弹弓ⅡI'/'川' never misclassifies T2 as T3!"""
        tn = text.translate(_FULLWIDTH_TRANS).replace(" ", "")
        if "|20" in tn or "|22" in tn or "反弹：4" in tn or "反弹:4" in tn:
            return 4
        if "|16" in tn or "反弹：3" in tn or "反弹:3" in tn:
            return 3
        if "|13" in tn or "反弹：2" in tn or "反弹:2" in tn:
            return 2
        if "|10" in tn or "反弹：1" in tn or "反弹:1" in tn:
            return 1
        head = tn[:18]
        if "IV" in head:
            return 4
        if "III" in head or "川" in head or "Ⅲ" in head:
            return 3
        if "II" in head or "Ⅱ" in head:
            return 2
        return 1

    @staticmethod
    def _scan_equipped_weapon_tiers(bgr_1280: np.ndarray, weapons_owned: int) -> Dict[int, List[Tuple[int, int]]]:
        """Read exact Tier 1/2/3/4 colors of ONLY the first `weapons_owned` equipped weapon slots (verified on w10_shop_off56.png!)."""
        eq_by_tier: Dict[int, List[Tuple[int, int]]] = {1: [], 2: [], 3: [], 4: []}
        slots = [
            (788, 648), (860, 648), (930, 648),
            (788, 718), (860, 718), (930, 718),
        ]
        n_fill = max(0, min(6, int(weapons_owned)))
        for wx_s, wy_s in slots[:n_fill]:
            patch_bgr = bgr_1280[wy_s - 23:wy_s - 13, wx_s - 23:wx_s - 13]
            if patch_bgr.size == 0:
                continue
            mh, ms, mv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).mean(axis=0)
            if ms < 54.0 or mv < 52.0:
                eq_by_tier[1].append((wx_s, wy_s))
            elif 84.0 <= mh <= 122.0:
                eq_by_tier[2].append((wx_s, wy_s))
            elif 123.0 <= mh <= 163.0:
                eq_by_tier[3].append((wx_s, wy_s))
            else:
                eq_by_tier[4].append((wx_s, wy_s))
        return eq_by_tier

    def _piggy_bank_policy(self, wave, stats, weapons_owned, gold):
        """Freeze the savings target on first observation each shop.
        The OCR object survives wave reloads. Only carry actual departure gold.
        """
        if not self.has_piggy_bank:
            return 0, False
        bank = self.ocr._savings if hasattr(self.ocr,"_savings") else {}
        self.ocr._savings = bank
        if gold is not None and bank.get("wave") != wave:
            carry = bank.get("left",0) if bank.get("wave")==wave-1 else 0
            # Reinvest previous principal + estimated interest, and save a sensible
            # interest base (160..235g -> +32..47g/wave) WITHOUT hoarding 287..564g at 5x Blue T2 Slingshots (Iter44_W10-W11 fix!)!
            target = max(carry + carry // 5, (gold * 32) // 100, 45)
            cap = {9: 115, 10: 110, 11: 115, 12: 115, 13: 115, 14: 110, 15: 100, 16: 90, 17: 60, 18: 0, 19: 0}.get(wave, 125)
            bank.update(wave=wave, opening=gold, target=min(gold, target, cap))
        reserve = bank.get("target",0) if wave < 19 else 0
        sustain_eff_p = max(0, stats.get("生命再生", 0)) + stats.get("生命窃取", 0) * 1.5 + getattr(self, "garden_count", 0) * 6.0
        armor_hp_credit = min(8, max(0, stats.get("护甲", 0) - 7) * 2)
        critical = wave >= 5 and (stats.get("护甲",0)<wave//3 or
                    stats.get("最大生命值",0)<(18+2*wave-armor_hp_credit) or
                    max(stats.get("生命窃取",0),stats.get("生命再生",0))<=0 or
                    (wave >= 9 and sustain_eff_p < 7.5))
        # The first Pursuer wave needs room to kite and recover between hits.
        # Keep rerolls above principal. Allow defensive purchases only under
        # the existing half-reserve rule when both stats are weak.
        critical = critical or (wave == 10 and stats.get("速度", 99) < 10
            and max(stats.get("生命窃取", 99), stats.get("生命再生", 99)) < 5)
        return reserve, critical

    def decide_shop_click(
        self,
        items: List[Tuple[int, int, str, float]],
        buys_done: int,
        skip_labels: Optional[Dict[str, int]],
        bgr_1280: np.ndarray,
        wave: int = 1,
        rerolls_done: int = 0,
    ) -> Tuple[int, int, str, str, str]:
        """Return (x_1280, y_800, description, action_type, card_key)."""
        skip_labels = skip_labels or {}
        if bgr_1280.shape[1] != 1280 or bgr_1280.shape[0] != 800:
            bgr_1280 = cv2.resize(bgr_1280, (1280, 800), interpolation=cv2.INTER_AREA)

        # Override wave with exact OCR '商店 (第X波)' / '出发 (第Y波)' if visible so wave-curve scaling is never off by 1!
        for _, cy_w, txt_w, _ in items:
            if cy_w <= 120 and "商店" in txt_w:
                mw = re.search(r"第\s*(\d+)\s*波", txt_w)
                if mw:
                    wave = int(mw.group(1))
                    break
            if cy_w >= 600 and "出发" in txt_w:
                mw = re.search(r"第\s*(\d+)\s*波", txt_w)
                if mw:
                    wave = max(1, int(mw.group(1)) - 1)
                    break

        stats = self.parse_right_panel_stats(items, bgr_1280=bgr_1280)
        gold, weapons_owned = self.parse_hud_gold_and_weapons(items, bgr_1280=bgr_1280)
        gold = self._after_refresh(wave, gold)
        self._eval_gold_hint = int(gold or 0)
        print(f"[shop-hud] W{wave} gold={gold} weapons={weapons_owned} rolls={rerolls_done}")
        # Each verified refill authorizes exactly one merge click. Godot
        # can auto-select the next weapon while obscuring the slot counter.
        combine_btn = None
        for cx, cy, txt, conf in items:
            if conf >= 0.48 and 300 <= cy <= 785 and txt.strip() in ("合成", "合并"):
                combine_btn = (cx, cy, txt)
                break
        cancel_btn = self.find_button(items, ["取消"], min_y=380, max_y=780)
        if (
            getattr(self, "_pending_merge", False)
            and getattr(self, "_found_w_hdr", False)
            and weapons_owned < getattr(self, "_merge_start_weapons", 6)
        ):
            self._pending_merge = False
        if combine_btn:
            if getattr(self, "_pending_merge", False):
                self._pending_merge = False
                return combine_btn[0], combine_btn[1], "🔧自动合成升阶武器！", "buy", ""
            if cancel_btn:
                return cancel_btn[0], cancel_btn[1], "关闭多余合成弹窗(保5/6槽位)", "lock", "inv_cancel_done"
        if cancel_btn:
            self._pending_merge = False
            return cancel_btn[0], cancel_btn[1], "关闭武器弹窗", "lock", "inv_cancel_done"
        # Visual inventory tray check for Piggy Bank & Adrenaline (preserves synergy flags across wave hot-reloads!):
        inv_tray = bgr_1280[610:785, 65:560]
        ib, ig, ir = inv_tray[:, :, 0], inv_tray[:, :, 1], inv_tray[:, :, 2]
        if not getattr(self, "has_piggy_bank", False):
            if int(np.sum((ir > 215) & (ig >= 125) & (ig <= 185) & (ib >= 135) & (ib <= 205) & (ir > ig + 45))) >= 60:
                self.has_piggy_bank = True
        if not getattr(self, "has_adrenaline", False):
            # Adrenaline brain icon has bright lavender-pink pixels (R 185..235, G 145..195, B 185..238) inside purple frame
            if stats.get("闪避", 0) >= 5 and int(np.sum((ir >= 185) & (ig >= 145) & (ig <= 198) & (ib >= 185) & (ib >= ig + 20))) >= 45:
                self.has_adrenaline = True
        eq_tiers_all = self._scan_equipped_weapon_tiers(bgr_1280, weapons_owned) if weapons_owned >= 1 else None
        if eq_tiers_all is not None:
            for _tk in (1, 2, 3, 4):
                self.last_stats[f"_t{_tk}"] = len(eq_tiers_all[_tk])
        self.last_stats["_net_kb"] = int(getattr(self, "net_knockback", 0))
        eq_tiers_pre = eq_tiers_all if weapons_owned >= 6 else None

        piggy_reserve, piggy_emergency = self._piggy_bank_policy(wave, stats, weapons_owned, gold)
        # Budget the next fight first (including weapon-tier progression so Piggy Bank NEVER stops at 2 rerolls
        # with 287g unspent while carrying 5x Blue T2 Slingshots into Wave 11, Iter44_W10-W11 564g-corpse fix!).
        weak = []
        if 7 <= wave <= 18 and weapons_owned >= 6:
            for key, goal in (
                ("远程伤害", wave + 2 if wave >= 10 else wave),
                ("伤害", max(0, wave - 4) if wave >= 8 else -4),
                ("攻击速度", min(50, 3 * wave + 5)),
                ("护甲", wave // 2 + (1 if wave >= 10 else 0)),
                ("最大生命值", 18 + 2 * wave),
                ("速度", 15 if wave >= 10 else (12 if wave >= 8 else 8)),
            ):
                if stats.get(key, 999) < goal:
                    weak.append(key)
            if max(stats.get("生命窃取", 99), stats.get("生命再生", 99)) < (6 if wave >= 10 else 4):
                weak.append("回复")
            if eq_tiers_pre is not None:
                n_t1, n_t2, n_t3, n_t4 = (
                    len(eq_tiers_pre[1]),
                    len(eq_tiers_pre[2]),
                    len(eq_tiers_pre[3]),
                    len(eq_tiers_pre[4]),
                )
                if (
                    (wave <= 9 and (n_t1 >= 2 or (wave >= 8 and (n_t3 + n_t4) == 0)))
                    or (10 <= wave <= 13 and (n_t1 >= 1 or (n_t1 + n_t2) >= 3))
                    or (wave >= 14 and ((n_t1 + n_t2) >= 1 or n_t4 == 0))
                ):
                    weak.append("武器阶数")
        urgent_shop = bool(weak) and (8 <= wave <= 18)
        search = urgent_shop or (bool(weak) and self.has_piggy_bank and wave >= 7)
        immobile = (wave in (10, 11) and weapons_owned == 6 and
                    0 < stats.get("最大生命值", 99) < 38 and stats.get("速度", 99) < 6)
        if search and self.has_piggy_bank and gold is not None:
            if immobile:
                piggy_reserve = min(30, piggy_reserve)
                piggy_emergency = True
            initial = self.ocr._savings.get("opening", gold)
            gap_cap = 36 if len(weak) >= 3 else (55 if len(weak) >= 2 else 80)
            piggy_reserve = min(piggy_reserve, min(gap_cap, initial // 6) if urgent_shop
                                else min(95, initial // 4))
            print(f"[bank-search] W{wave} gaps={weak} floor={piggy_reserve} gold={gold}")
        go_btn = None
        for cx_g, cy_g, txt_g, conf_g in items:
            if conf_g >= 0.55 and cx_g >= 960 and 595 <= cy_g <= 725 and ("出发" in txt_g or "下一波" in txt_g):
                go_btn = (cx_g, cy_g, txt_g)
                break
        reroll_btn = self.find_button(items, ["刷新", "重随"], min_y=35, max_y=140)

        reroll_cost = 999
        if reroll_btn:
            m = _PRICE_NUM_RE.search(reroll_btn[2])
            if m:
                reroll_cost = int(m.group(1))
            else:
                # Sometimes number is a separate OCR box right next to "刷新"
                for cx, cy, txt, _ in items:
                    if abs(cy - reroll_btn[1]) <= 24 and 0 < (cx - reroll_btn[0]) <= 130 and txt.isdigit():
                        reroll_cost = int(txt)
                        break

        card_texts = ["", "", "", ""]
        card_price_btns: List[Optional[Tuple[int, int, int]]] = [None, None, None, None]  # (cx, cy, price)
        card_lock_btns: List[Optional[Tuple[int, int]]] = [None, None, None, None]
        card_locked = [False, False, False, False]

        for cx, cy, txt, conf in items:
            if cy < 130 or cy > 680 or cx < 20 or cx > 985:
                continue
            col = min(3, max(0, (cx - 20) // 240))
            if "已锁定" in txt or "已锁" in txt or "解锁" in txt:
                card_locked[col] = True
                continue
            if "锁定" in txt:
                card_lock_btns[col] = (cx, cy)
                if is_lock_button_visually_locked(bgr_1280, cx, cy):
                    card_locked[col] = True
                continue
            if "禁用" in txt:
                continue
            t_num = txt.translate(_FULLWIDTH_TRANS).strip()
            # Ruler-verified 1280x800 shop geometry (y_ruler.png):
            #   - Card body text: y = 140..396
            #   - Price/Buy button ([ 31 🟢 ]): y = 402..465 (center y = 434)
            #   - Lock button ([ E 锁定 ]): y = 470..506 (center y = 486)
            #   - Banish button ([ R 禁用 ]): y = 514..552 (center y = 532 — NEVER click!)
            if 400 <= cy <= 466:
                if t_num.isdigit():
                    card_price_btns[col] = (cx, cy, int(t_num))
                    continue
                mp = re.match(r"^\D{0,2}(\d{1,4})\D{0,2}$", t_num)
                if mp:
                    card_price_btns[col] = (cx, cy, int(mp.group(1)))
                    continue
            card_texts[col] += " " + txt

        affordable_buys = []  # (priority_tier, -score, score, bx, by, label, card_key)
        unlock_candidates = []  # (col_idx, lx, ly, desc)
        lock_candidates = []  # (score, lx, ly, label, col_lock_key)
        locked_count = sum(1 for x in card_locked if x)

        # Cross-wave persistent lock table stored on `self.ocr` (survives between-wave importlib.reload in runner.py!)
        sess_locks = getattr(self.ocr, "_persist_locked", None)
        if sess_locks is None or (wave == 1 and buys_done == 0 and rerolls_done == 0):
            sess_locks = {}
            setattr(self.ocr, "_persist_locked", sess_locks)

        min_eq_tier = (
            min((tk for tk in (1, 2, 3, 4) if eq_tiers_pre and eq_tiers_pre[tk]), default=1)
            if weapons_owned >= 6
            else 1
        )

        # A tray with >=3 white T1 Slingshots in Waves 4-9 still lacks multi-bounce horde clear (Iter12_W9 4xT1 fix!).
        # Reserve the next roll plus a Slingshot combine refill, and avoid blowing 130g+ on non-keystone stat sticks before merging!
        thin_tray = (4 <= wave <= 9 and weapons_owned == 6 and eq_tiers_pre
                     and len(eq_tiers_pre[1]) >= (4 if wave <= 6 else 3) and not self.has_piggy_bank)
        self.shop_budget_note = ""
        reserved_upgrade = False
        if buys_done < 16:
            for i in range(4):
                t = card_texts[i].strip()
                if not t:
                    continue
                lbtn = card_lock_btns[i] or (134 + i * 242, 486)
                physically_locked = card_locked[i] or is_lock_button_visually_locked(bgr_1280, lbtn[0], lbtn[1])
                if physically_locked:
                    card_locked[i] = True
                saved_lk = sess_locks.get(i)
                if saved_lk:
                    if not physically_locked and rerolls_done > 0:
                        sess_locks.pop(i, None)
                    else:
                        t_head = re.sub(r"(原始|道具|伤害|独特|限制|\s)+", "", t)[:10]
                        matched_chars = sum(1 for ch in saved_lk if ch in t_head)
                        if matched_chars >= 2 or (saved_lk and saved_lk in t_head):
                            card_locked[i] = True
                        else:
                            sess_locks.pop(i, None)

                card_key = _clean_key(i, t)
                col_lock_key = f"locked_col:{i}"
                if skip_labels.get(card_key, 0) >= 1:
                    continue

                prio_tier, sc = self._evaluate_card(t, wave, stats, weapons_owned)
                is_card_sling = is_sling_text(t)
                card_sling_t = self._parse_slingshot_tier(t) if is_card_sling else 0
                if card_locked[i] and card_sling_t >= 2:
                    reserved_upgrade = True
                if is_card_sling:
                    # A legal core upgrade takes priority over all passives.
                    prio_tier, sc = -1, 160.0 + 30.0 * card_sling_t

                # Don't stack `惊恐的洋葱 (-6幸运)` once basic kiting speed is already met (`Luck -> -20` in Iter72_W6 & `Iter102_W4` `+9%` Speed `Luck -> -6` fix!).
                if ("惊恐的洋葱" in t and wave <= 14 and stats.get("速度", 0) >= (8 if wave <= 6 else 13)
                        and stats.get("幸运", 0) <= (2 if (wave <= 5 and stats.get("速度", 0) >= 9) else -1)):
                    sc = 0.
                if "无檐小便帽" in t and 6 <= wave <= 13 and stats.get("速度", 0) >= 15:
                    sc = min(sc, 18.0)
                pinfo = card_price_btns[i]
                px_btn = pinfo[0] if pinfo else (134 + i * 242)
                py_btn = pinfo[1] if pinfo else 434
                price_val = pinfo[2] if pinfo else None

                if (weapons_owned == 6 and wave <= 16 and "壁虎宝宝" in t
                        and (
                            getattr(self, "gecko_count", 0) < 1
                            or (
                                getattr(self, "gecko_count", 0) < 2
                                and (
                                    wave >= 10
                                    or (
                                        stats.get("护甲", 0) >= 5
                                        and stats.get("远程伤害", 0) >= wave
                                        and stats.get("攻击速度", 0) >= 20
                                    )
                                )
                            )
                        )
                        and not any(gk in t.replace(" ", "") for gk in ("限制(2/4)", "限制(3/4)", "限制(4/4)"))
                        and price_val is not None and price_val <= (38 + 2 * wave) and gold is not None
                        and gold - price_val >= piggy_reserve + (18 if not self.has_piggy_bank else 85)):
                    sc = max(sc, 64.0)
                if (immobile and not is_card_sling and prio_tier==2 and gold is not None
                        and price_val is not None and 0 < reroll_cost < 900
                        and gold-price_val < piggy_reserve+reroll_cost+110
                        and stats.get("远程伤害",0)>=12 and stats.get("攻击速度",0)>=35
                        and ("镜片" in t or "旗帜" in t)):
                    sc=0.
                # Gold-efficiency adjustment & strict pts/gold gate for Tier-2 passives so overpriced filler epics
                # (Iter #5 W11 187g 毒性补品 at 远:4, W10 120g 仪式, W8 95g 肌肉小子!) NEVER starve Ranged Damage & Slingshot combines!
                garden_allowed_ks = ((wave >= 8) or (stats.get("远程伤害", 0) >= 3)) and (
                    getattr(self, "garden_count", 0) == 0 or (wave >= 14 and stats.get("远程伤害", 0) >= wave)
                )
                comm_support_ks = ("社区支持" in t) and (stats.get("护甲", 0) >= (4 if wave <= 8 else 5))
                tardigrade_ready_ks = any(tk in t for tk in ("水熊虫", "缓步动物")) and (
                    wave >= 10
                    or (
                        wave >= 8
                        and stats.get("护甲", 0) >= 5
                        and stats.get("远程伤害", 0) >= wave
                        and stats.get("攻击速度", 0) >= 22
                        and not bool(eq_tiers_pre and len(eq_tiers_pre[1]) >= 1)
                    )
                )
                is_keystone_passive = any(
                    ks in t
                    for ks in (
                        "跳弹", "弹跳", "肾上腺素", "铁砧", "巨型带", "巨人腰带",
                        "存钱罐", "猪猪存钱罐", "丑牙", "头巾", "Sifd的圣物", "Grind的魔法绿叶",
                    )
                ) or tardigrade_ready_ks or comm_support_ks or (garden_allowed_ks and "花园" in t)
                if prio_tier == 2:
                    # Evaluate unaffordable cards (where red price digits occasionally drop `price_val=None`) under the SAME
                    # wave-calibrated price & efficiency model so we NEVER lock an item at 110 pts only to unlock it at 18 pts next wave (Iter42_W9-W11 fix!)!
                    eff_price = price_val if price_val is not None else int(round(36.0 + wave * 8.5 + max(0, wave - 8) * 8.0))
                    t_ns_chk = t.replace(" ", "")
                    db_card_hit = lookup_item(t)
                    if price_val is None and db_card_hit is not None:
                        # When red unaffordable price digits (`280` on `蜘蛛` in `Iter92_W13`) drop `price_val=None`, bound `eff_price`
                        # by `ITEM_DB` base price * Brotato's `1 + 0.112*wave` wave inflation so Tier-4 items never masquerade as 186g!
                        db_est_p = int(round(float(db_card_hit[1].get("price", 45)) * (1.0 + 0.112 * wave)))
                        eff_price = max(eff_price, db_est_p)
                    db_card_stats = (db_card_hit[1].get("stats") or {}) if db_card_hit is not None else {}
                    if db_card_stats:
                        # Reconcile right-edge-clipped OCR text (e.g. `强化钢 道具 +2远程伤` dropping `'害'` in Iter70_W8!)
                        # so `fixes_urgent_pillar` & `_has_pos_stat_line` NEVER falsely penalize/unlock a locked `+2远程伤害` card!
                        t_ns_chk = t_ns_chk + "".join(
                            f"{'+' if v_s >= 0 else '-'}{abs(int(round(v_s)))}{k_s}"
                            for k_s, v_s in db_card_stats.items()
                            if v_s != 0
                        )
                    db_hp_delta = float(db_card_stats.get("最大生命值", 0.0))
                    if db_hp_delta == 0.0:
                        for _hs, _hn, _hk in _STAT_MOD_RE.findall(t_ns_chk):
                            if _hk == "最大生命值":
                                db_hp_delta += float(_hn) * (1.0 if _hs in ("+", "十") else -1.0)
                    # Penalize retail items whose shop price pays for dead +Melee Damage with zero Ranged/Armor (Iter29_W8/W9 & Iter43_W7 95g `肌肉小子` fix!):
                    has_dead_melee_tax = (
                        ("肌肉小子" in t or any(mk in t_ns_chk for mk in ("+2近战伤害", "+3近战伤害", "+4近战伤害", "+6近战伤害")))
                        and not any(rk in t_ns_chk for rk in ("+1远程伤害", "+2远程伤害", "+3远程伤害", "+1护甲", "+2护甲", "+3护甲"))
                    )
                    has_hybrid_melee_tax = (
                        any(mk in t_ns_chk for mk in ("+3近战伤害", "+4近战伤害", "+6近战伤害"))
                        and any(rk in t_ns_chk for rk in ("+1远程伤害", "+2远程伤害", "+3远程伤害"))
                    )
                    if has_dead_melee_tax:
                        sc = min(sc, 8.0)
                    elif has_hybrid_melee_tax:
                        # Discount dead +4 Melee (+ late +10 Harvest) price share on retail `小麦` (`139g` in Iter64_W7 & `229g` at `甲:5` in Iter65_W15 fix!)
                        if (
                            stats.get("护甲", 0) < (4 + wave // 2)
                            or stats.get("速度", 5) < (10 if wave <= 8 else 15)
                            or stats.get("最大生命值", 30) < 18 + wave * 2.4
                            or (wave >= 12 and eff_price >= 165)
                        ):
                            sc -= 58.0
                        else:
                            sc -= 26.0
                    if ("辣酱" in t and stats.get("元素伤害", 0) <= 0 and stats.get("最大生命值", 30) >= 24) or (
                        "刺猬" in t and eff_price >= 48
                    ) or (
                        "机械黄蜂" in t and eff_price >= 55 and stats.get("工程学", 0) < 8 and stats.get("速度", 5) >= 8
                    ):
                        # Save 83g (`辣酱`), 68g (`刺猬`), and 104..122g (`机械黄蜂` x2 in Iter74_W10/W14!) retail gold for real Slingshots/Ranged while keeping free crate pickups intact!
                        sc = min(sc, 26.0)
                    # Do not blow `95g` retail gold on `水熊虫` in Waves <= 9 (`Iter95_W7` `甲:3, 远:4, 攻速:15%, 白武未清`!)
                    # before permanent Armor (`>=5`), Ranged Damage (`>=wave`), and Attack Speed (`>=20%`) are online:
                    if (
                        wave <= 9
                        and any(tk in t for tk in ("水熊虫", "缓步动物"))
                        and (not tardigrade_ready_ks)
                    ):
                        sc -= 46.0
                    # Do not blow `122g` retail gold on unarmored HP-only `酸液 (+8HP -4%闪避 -2击退 -> +6 Ranger HP)` in Waves <= 9
                    # (`Iter96_W7` `甲:1, 0x T3` spending `122g/209g` on Roll-0 `酸液` and missing `92g 弹弓III` on Roll 1 — free crate `酸液` stays 175pt!):
                    if (
                        wave <= 9
                        and eff_price >= 105
                        and ("酸液" in t_ns_chk or (db_hp_delta >= 7 and not _has_pos_stat_line(t_ns_chk, "护甲") and not any(_has_pos_stat_line(t_ns_chk, ok_a) for ok_a in ("远程伤害", "攻击速度", "暴击率", "伤害"))))
                        and (
                            stats.get("护甲", 0) <= 2
                            or (
                                bool(eq_tiers_pre and (len(eq_tiers_pre[3]) + len(eq_tiers_pre[4])) == 0)
                                and (gold is None or (gold - eff_price) < 105)
                            )
                        )
                    ):
                        sc = min(sc, 24.0)
                    # Never shrink an already thin Max-HP pool (`(hp + delta) < 15 + 2*wave` -> 2-hit instant-death zone, e.g. 24 HP in Iter50_W6 buying `皮革背心 -3HP` -> 22 HP!):
                    if (
                        wave >= 5
                        and db_hp_delta <= -2
                        and (stats.get("最大生命值", 30) + db_hp_delta) < (15 + wave * 2)
                    ):
                        sc = min(sc, 14.0)
                    elif (
                        wave >= 6
                        and db_hp_delta < 0
                        and (stats.get("最大生命值", 30) + db_hp_delta) < (17 + wave * 2)
                    ):
                        sc -= 42.0
                    raw_sc = sc
                    is_filler_trap_card = any(tk in t for tk in ("辣酱", "蛋糕", "刺猬", "利爪树", "惊恐的洋葱", "和平主义者", "异形虫"))
                    cuts_ranged_now = (
                        any(rk in t_ns_chk for rk in ("-1远程伤害", "-2远程伤害", "-3远程伤害"))
                        and "萌萌猴" not in t_ns_chk
                        and "可爱猴子" not in t_ns_chk
                        and stats.get("远程伤害", 0) < wave + 5
                    )
                    fixes_urgent_pillar = (not has_dead_melee_tax) and (not is_filler_trap_card) and (not cuts_ranged_now) and (
                        (stats.get("护甲", 0) <= max(2, wave // 2 - 1) and any(ak in t_ns_chk for ak in ("+1护甲", "+2护甲", "+3护甲", "+4护甲")))
                        or (wave >= 6 and stats.get("最大生命值", 24) < (16 + wave * 2.3) and any(hk in t_ns_chk for hk in ("+3最大生命值", "+4最大生命值", "+5最大生命值", "+6最大生命值", "+8最大生命值", "+12最大生命值")))
                        or (wave >= 5 and stats.get("攻击速度", 0) < 18 and "攻击速度" in t_ns_chk and "-" not in t_ns_chk.split("攻击速度")[0][-4:])
                        or (wave >= 5 and stats.get("远程伤害", 0) < max(4, wave - 3) and "远程伤害" in t_ns_chk and "-" not in t_ns_chk.split("远程伤害")[0][-4:])
                        or (wave >= 7 and (stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.35) < 8.5 and (
                            ("生命窃取" in t_ns_chk and "-" not in t_ns_chk.split("生命窃取")[0][-4:])
                            or ("生命再生" in t_ns_chk and "-" not in t_ns_chk.split("生命再生")[0][-4:])
                        ))
                        or (wave >= 7 and stats.get("速度", 5) < (14 if wave >= 9 else 10) and "速度" in t_ns_chk.replace("攻击速度", "") and "-" not in t_ns_chk.replace("攻击速度", "").split("速度")[0][-4:])
                    )
                    # Charge scarce gold for marginal passives while the build is thin (exempting cards that directly fix the missing pillar!).
                    if wave <= 8 and (not fixes_urgent_pillar) and (stats.get("攻击速度", 0) < 15 or stats.get("护甲", 0) < 2):
                        sc -= .28 * eff_price
                    # Wave-calibrated shop inflation curve (fixes Iter25_W13-W15 double-penalty rejecting `110g 头部创伤`, `161g 鳍`, `138g 旗帜`!):
                    fair_price = 30.0 + wave * 6.5 + max(0, wave - 8) * 7.5
                    if eff_price > fair_price:
                        over_rate = 0.62 if wave <= 7 else (0.40 if wave <= 11 else 0.25)
                        sc -= (eff_price - fair_price) * over_rate
                    def _has_pos_stat_line(t_ns_s: str, stat_k: str) -> bool:
                        if stat_k not in t_ns_s:
                            return False
                        for seg in t_ns_s.split(stat_k)[:-1]:
                            tail = seg[-4:]
                            if "+" in tail and "-" not in tail[-2:]:
                                return True
                            if "-" not in tail:
                                return True
                        return False

                    # Penalize retail shop cards that SUBTRACT Ranged Damage (`-1/-2远程伤害` on `204g 斗篷` in Iter78_W8 & `151g 休穆糖` in Iter76_W12!)
                    # whenever Ranged Damage is below `wave + 5` (unless Cute Monkey when sustain is genuinely missing):
                    if (
                        5 <= wave <= 19
                        and ("-1远程伤害" in t_ns_chk or "-2远程伤害" in t_ns_chk or "-3远程伤害" in t_ns_chk)
                        and stats.get("远程伤害", 0) < wave + 5
                        and "萌萌猴" not in t_ns_chk
                        and "可爱猴子" not in t_ns_chk
                    ):
                        sc -= 52.0 if ("-2远程伤害" in t_ns_chk or "-3远程伤害" in t_ns_chk) else 36.0
                    if (
                        5 <= wave <= 16
                        and stats.get("远程伤害", 0) < max(5, wave - 1)
                        and eff_price >= 85
                        and (not _has_pos_stat_line(t_ns_chk, "远程伤害"))
                        and (not fixes_urgent_pillar)
                        and (not is_keystone_passive)
                    ):
                        sc -= 42.0 if stats.get("远程伤害", 0) <= max(3, wave - 4) else 24.0
                    # Protect reroll & mobility budget in Waves 7-13 when Speed is critically low (`<= 7%`, Iter39_W9 & Iter64_W7 +5% Speed fix!):
                    if (
                        7 <= wave <= 13
                        and stats.get("速度", 5) <= 7
                        and eff_price >= 125
                        and (not _has_pos_stat_line(t_ns_chk.replace("攻击速度", ""), "速度"))
                        and (not _has_pos_stat_line(t_ns_chk, "护甲"))
                        and (not _has_pos_stat_line(t_ns_chk, "远程伤害"))
                        and (not fixes_urgent_pillar)
                        and (not is_keystone_passive)
                    ):
                        sc -= 36.0
                    # Protect weapon-combine & sustain budget in Waves 5-9 when >=4..3 Slingshots are still White Tier-1 (Iter12_W8 & Iter31_W8 5xT1 fix!):
                    if thin_tray and (not is_keystone_passive) and (not fixes_urgent_pillar):
                        if eff_price >= 120:
                            sc -= 46.0
                        elif eq_tiers_pre and len(eq_tiers_pre[1]) >= 4 and eff_price >= 72 and not any(pk in t_ns_chk for pk in ("+3最大生命值", "+4最大生命值", "+5最大生命值", "+6最大生命值", "+8最大生命值", "+1护甲", "+2护甲", "+3护甲", "+1远程伤害", "+2远程伤害", "+3远程伤害")):
                            sc -= 24.0
                    # Protect Wave 9-18 offensive & T4-weapon tempo against expensive >=155g zero-offense sustain/utility cards
                    # (`267g Grind的魔法绿叶` in Iter53_W12 AND `228g 再生药水 分47` at `远:13, 伤:5%, 8%吸血` in Iter56_W15 fix!)
                    # when HP & sustain are ALREADY healthy (`HP >= 44`, `sustain >= 9.5`) so bankroll goes into T4 Slingshots / Ranged / %Dmg!
                    sustain_tot_chk = stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.35 + getattr(self, "garden_count", 0) * 6.0
                    has_off_gain_chk = any(
                        _has_pos_stat_line(t_ns_chk, ok_k)
                        for ok_k in ("远程伤害", "攻击速度", "暴击率", "伤害")
                    )
                    needs_t4_or_dps = (
                        stats.get("远程伤害", 0) < wave + 3
                        or stats.get("攻击速度", 0) < 28
                        or (wave >= 13 and stats.get("伤害", 0) < 22)
                        or (wave >= 13 and bool(eq_tiers_pre and (len(eq_tiers_pre[1]) + len(eq_tiers_pre[2]) + len(eq_tiers_pre[3])) >= 3))
                    )
                    if (
                        9 <= wave <= 18
                        and eff_price >= 155
                        and (not has_off_gain_chk)
                        and (not is_keystone_passive)
                        and (not fixes_urgent_pillar)
                        and stats.get("最大生命值", 0) >= 44
                        and stats.get("护甲", 0) >= 6
                        and sustain_tot_chk >= 9.5
                        and needs_t4_or_dps
                    ):
                        sc -= 58.0
                    # Armor-Starvation Bankroll Protection (`Iter86_W10` `甲:4, HP:36, gold:247g` blowing `218g` on `章鱼` -> `29g` unable to buy `士兵头盔` fix!):
                    # When Armor is critically starved (`<=4` in W9-10, `<=6` in W11-12, `<=8` in W13+) and HP is already `>=34..44`,
                    # do not let a `>=170g` zero-Armor, zero-DPS item drain the wallet below `105g`!
                    arm_starved_lim = 4 if wave <= 10 else (6 if wave <= 12 else 8)
                    if (
                        wave >= 9
                        and stats.get("护甲", 0) <= arm_starved_lim
                        and stats.get("最大生命值", 0) >= (34 if wave <= 10 else 44)
                        and eff_price >= 170
                        and (not _has_pos_stat_line(t_ns_chk, "护甲"))
                        and (not has_off_gain_chk)
                        and (not is_keystone_passive)
                        and (gold is not None and (gold - eff_price) < 105)
                    ):
                        sc -= 125.0 if (eff_price >= 195 and stats.get("生命窃取", 0) >= 4) else 90.0
                    # Prevent locking/buying `159g 外星魔法 (+8HP +3Regen -8Luck)` in Waves 7-10 when HP is already on curve (`>=14+2.5*wave`)
                    # while Attack Speed (`<25%`) or Lifesteal (`<=4%`) or Armor (`<=4`) still needs that 159g (`Iter87_W8-W9` `攻速:15%, 窃取:4%` fix!):
                    if (
                        7 <= wave <= 10
                        and ("外星魔法" in t_ns_chk or ("-8幸运" in t_ns_chk and "+8最大生命值" in t_ns_chk))
                        and stats.get("最大生命值", 0) >= (14 + 2.5 * wave)
                        and (stats.get("攻击速度", 0) < 25 or stats.get("生命窃取", 0) <= 4 or stats.get("护甲", 0) <= 4)
                    ):
                        sc -= 52.0
                    # Thin-HP Pre-Boss Bankroll Guard (`Iter89_W10` `HP:35, gold:557g` spending `180g` on Roll-0 `旗帜+头部创伤` -> entering W11 Monk Elite at `36 HP` fix!):
                    if (
                        wave >= 10
                        and stats.get("最大生命值", 0) <= (40 if wave <= 11 else 46)
                        and (not getattr(self, "has_handcuffs", False))
                        and db_hp_delta <= 0.0
                        and (not _has_pos_stat_line(t_ns_chk, "护甲"))
                        and (not is_keystone_passive)
                        and raw_sc < 118.0
                        and (rerolls_done < 3 or (gold is not None and (gold - eff_price) < 160))
                    ):
                        sc -= 42.0
                    # Wave-inflation-adjusted value-per-gold floor calibrated to Brotato's 2.1x W10-W12 price curve
                    # (preserves `强化钢 +2远 102/128g=0.80`, `墨镜 +10%暴 86/135g=0.64`, `小麦 113/150g=0.75` in Iter42_W10-W11 while still rejecting 45pt/209g `夜视镜` & 47pt/228g `再生药水`!):
                    rich_surplus = (
                        (not self.has_piggy_bank)
                        and (gold is not None)
                        and (
                            (gold >= 265 and wave >= 9 and weapons_owned >= 6)
                            or (
                                gold >= 240
                                and wave >= 13
                                and stats.get("护甲", 0) >= 8
                                and stats.get("远程伤害", 0) >= wave + 2
                                and stats.get("伤害", 0) >= 18
                            )
                        )
                    )
                    need_more_t4 = (wave >= 13) and bool(eq_tiers_pre and len(eq_tiers_pre[4]) < 3)
                    min_raw_pts_per_g = (
                        0.84 if wave <= 6 else (0.76 if wave <= 8 else (0.64 if wave == 9 else (0.48 if wave == 10 else (0.45 if wave <= 12 else ((0.44 if need_more_t4 else 0.36) if wave <= 14 else (0.36 if need_more_t4 else 0.28))))))
                    ) * (0.78 if rich_surplus else 1.0)
                    if (not is_keystone_passive) and (not fixes_urgent_pillar) and eff_price >= 45 and (raw_sc / float(eff_price)) < min_raw_pts_per_g:
                        sc = min(sc, 18.0)

                # Auto-unlock ONLY when physically verified locked (padlock icon present!) — NEVER via sess_locks!
                unaffordable = is_region_red_text(bgr_1280, px_btn, py_btn) or is_region_red_text(
                    bgr_1280, 134 + i * 242, 434, rx=52, ry=20
                )
                if price_val is not None and gold is not None and gold < price_val:
                    unaffordable = True
                if physically_locked and ((prio_tier >= 2 and sc < 36.0) or (unaffordable and prio_tier == 2 and sc < 52.0)) and not skip_labels.get(f"unlock_col:{i}", 0):
                    # Queue into `unlock_candidates` (executed AFTER `affordable_buys` and BEFORE `reroll`!) so buying an affordable
                    # `+速度` / `+远程` card in Slots #1..#3 (`Iter91_W9` Slot #1 `106g 勋章 +3%速度` next to locked `士兵头盔`!) happens FIRST!
                    unlock_candidates.append((i, lbtn[0], lbtn[1], f"🔓解锁低效锁位【{t[:12]}】(分{sc:.0f})"))
                    continue

                if unaffordable:
                    # Never waste a cross-wave lock slot on a lower-tier T1 Slingshot when already 6/6 all >= T2 Blue!
                    if weapons_owned >= 6 and is_card_sling and card_sling_t < min_eq_tier:
                        continue
                    # STRICT LOCK DISCIPLINE: Lock ONLY genuinely high-value cards we will actually BUY next wave (`>=62`), and max 2 slots!
                    if weapons_owned < 4 and wave <= 3:
                        lock_thresh = 78.0 if prio_tier >= 2 else 50.0
                    else:
                        lock_thresh = 64.0 if prio_tier >= 2 else 48.0
                    # Before 6/6 weapons are filled and while Ranged Damage <= 1 (`Iter99_W2-W3` `5/6` Slingshots at `远:0` locking `20g 肥料`
                    # and entering W4 with `甲:0, 远:1` unable to clear Spitters!), keep all 4 early shop slots open for Slingshots & combat stats!
                    t_no_dump = t.replace("近战伤害", "").replace("元素伤害", "")
                    if (
                        prio_tier >= 2
                        and wave <= 3
                        and weapons_owned < 6
                        and stats.get("远程伤害", 0) <= 1
                        and "收获" in t
                        and not any(ck_e in t_no_dump for ck_e in ("远程伤害", "攻击速度", "护甲", "最大生命值", "伤害", "速度", "生命窃取", "生命再生"))
                    ):
                        lock_thresh = max(lock_thresh, 110.0)
                    if (
                        prio_tier >= 2
                        and wave >= 9
                        and (stats.get("速度", 5) <= 8 or stats.get("生命窃取", 0) <= 1)
                        and stats.get("最大生命值", 0) >= 40
                        and not any(lk_k in t for lk_k in ("速度", "生命窃取", "护甲", "远程伤害", "触手", "丑牙"))
                    ):
                        lock_thresh = max(lock_thresh, 138.0)
                    if (
                        prio_tier >= 2
                        and wave >= 9
                        and (not getattr(self, "has_handcuffs", False))
                        and stats.get("最大生命值", 0) <= (36 if wave == 9 else (41 if wave <= 11 else 46))
                        and not any(lk_h in t for lk_h in ("最大生命值", "护甲", "触手", "丑牙", "缓步动物", "水熊虫"))
                    ):
                        lock_thresh = max(lock_thresh, 128.0)
                    if (
                        sc >= lock_thresh
                        and not card_locked[i]
                        and not skip_labels.get(col_lock_key, 0)
                        and locked_count < 2
                    ):
                        lock_candidates.append((sc, lbtn[0], lbtn[1], t[:16], col_lock_key))
                else:
                    is_piggy_hold = False
                    # GOLDEN RULE OF BROTATO WAVES 1-4: NEVER let passives steal weapon money before 5/6 weapons!
                    if prio_tier <= 1:
                        min_buy = 15.0
                    elif weapons_owned < 5 and wave <= 4:
                        # Only allow true S++ game-breaking keystones (头巾/弹跳/丑牙/存钱罐) before hitting 5/6 weapons (Iter31_W3 咖啡+小便帽 starving 5th/6th Slingshot fix!)!
                        min_buy = 999.0 if weapons_owned < 3 else (75.0 if is_keystone_passive else 142.0)
                    elif weapons_owned < 6:
                        # When at 5/6 weapons (including right after active T1/T2/T3 weapon merge!), protect weapon-refill budget
                        # from 21-pt filler items (蛋糕/刺猬), while NEVER unlocking/discarding a cheap `+远程伤害` card (`28g 异变` on W3 in Iter88!)
                        t_ns_w5 = t.replace(" ", "")
                        has_pos_ranged_w5 = ("远程伤害" in t_ns_w5) and not any(
                            nr_k in t_ns_w5 for nr_k in ("-1远程伤害", "-2远程伤害", "-3远程伤害")
                        )
                        if weapons_owned == 5 and has_pos_ranged_w5 and stats.get("远程伤害", 0) <= wave + 1:
                            min_buy = 34.0
                        else:
                            min_buy = 64.0 if wave <= 8 else 56.0
                    else:
                        # Balanced deficit check: NEVER let `severe_ranged_def` block vital MaxHP/Armor/Speed/Lifesteal when entering W8 at 24HP/1Armor/6%Spd!
                        ranged_def_now = wave >= 5 and stats.get("远程伤害", 0) < (wave if wave >= 8 else max(3, wave - 2))
                        severe_ranged_def = wave >= 5 and stats.get("远程伤害", 0) < max(4, wave - 3)
                        armor_def_now = wave >= 5 and stats.get("护甲", 0) < max(3, wave // 2)
                        hp_def_now = wave >= 5 and stats.get("最大生命值", 24) < (22 + wave * 2.5)
                        spd_def_now = wave >= 5 and stats.get("速度", 5) < (10 if (wave <= 8 or severe_ranged_def) else 14)
                        atk_spd_def_now = wave >= 5 and stats.get("攻击速度", 0) < (20 if wave <= 6 else 28)
                        sustain_eff_now = (
                            stats.get("生命再生", 0)
                            + stats.get("生命窃取", 0) * 1.35
                            + getattr(self, "garden_count", 0) * 6.0
                        )
                        sustain_def_now = wave >= 5 and sustain_eff_now < (
                            7.5 if severe_ranged_def else (9.0 if wave <= 8 else 14.5)
                        )
                        t_ns_def = t.replace(" ", "")
                        def _pos_def(k_d: str, src_d: str = t_ns_def) -> bool:
                            if k_d not in src_d:
                                return False
                            for sg in src_d.split(k_d)[:-1]:
                                tl = sg[-4:]
                                if "+" in tl and "-" not in tl[-2:]:
                                    return True
                                if "-" not in tl:
                                    return True
                            return False
                        addresses_deficit = (
                            (CORE_WEAPON_NAME in t)
                            or (_pos_def("远程伤害") and ranged_def_now)
                            or (_pos_def("护甲") and armor_def_now)
                            or (_pos_def("最大生命值") and hp_def_now and not severe_ranged_def)
                            or (_pos_def("速度", t_ns_def.replace("攻击速度", "")) and spd_def_now)
                            or (_pos_def("攻击速度") and atk_spd_def_now and not severe_ranged_def and not ("-1护甲" in t_ns_def and stats.get("攻击速度", 0) >= 18))
                            or ((_pos_def("生命窃取") or _pos_def("生命再生")) and sustain_def_now and not (price_val is not None and price_val >= 155 and sc < 56.0))
                            or any(k in t for k in ("跳弹", "弹跳", "头巾", "水熊虫", "缓步动物", "肾上腺素", "铁砧", "丑牙", "存钱罐", "银弹", "银质子弹", "社区支持", "石头皮肤", "萌萌猴", "可爱猴子", "护垫", "巨型带", "鱼饵"))
                            or ("花园" in t and (wave >= 8 or stats.get("远程伤害", 0) >= 3))
                        )
                        crit_spd_starved = (7 <= wave <= 14) and (stats.get("速度", 5) <= 9)
                        cheap_ranged_bargain = (
                            gold is not None
                            and price_val is not None
                            and gold >= 240
                            and price_val <= 58
                            and _pos_def("远程伤害")
                            and stats.get("远程伤害", 0) < wave + 4
                        )
                        if (severe_ranged_def or crit_spd_starved) and weapons_owned >= 6 and not addresses_deficit and not cheap_ranged_bargain:
                            min_buy = 84.0 if crit_spd_starved else 68.0
                        elif (ranged_def_now or armor_def_now or hp_def_now or spd_def_now or atk_spd_def_now or sustain_def_now) and weapons_owned >= 6 and not addresses_deficit:
                            min_buy = 56.0 if wave >= 8 else 42.0
                        elif wave >= 8 and weapons_owned >= 6 and stats.get("最大生命值", 36) >= 40 and (CORE_WEAPON_NAME not in t):
                            # Never burn 88g on weak Tier-1 filler (`蛋糕 +3HP -1%Dmg`) once HP >= 40, while letting rich 240g+ W13-19 mature builds buy solid upgrades (>=45)!
                            mature_rich = (
                                (not self.has_piggy_bank)
                                and gold is not None
                                and gold >= 240
                                and wave >= 13
                                and stats.get("护甲", 0) >= 8
                                and stats.get("远程伤害", 0) >= wave + 2
                                and stats.get("伤害", 0) >= 18
                                and (price_val is None or price_val <= 95 or (sc / max(1.0, float(price_val))) >= 0.38)
                            )
                            min_buy = 45.0 if mature_rich else 56.0
                        else:
                            min_buy = 35.0 if weapons_owned >= 6 else 22.0

                    # Check budget BEFORE pre-merging or ranking purchases.
                    if prio_tier == 2 and gold is not None and price_val is not None:
                        # When the price of another roll would crowd out an upgrade,
                        # leave low-value filler. Never suppress a weapon or a heal.
                        many_t1 = bool(eq_tiers_pre and len(eq_tiers_pre[1]) >= 4)
                        budget = (24 if many_t1 else 18) + 2 * wave + reroll_cost
                        thin_sc_cap = 76 if (many_t1 and rerolls_done < 2) else 55
                        t_ns_b = t.replace(" ", "")
                        t_no_aspd_b = t_ns_b.replace("攻击速度", "")
                        pos_spd_rescue_b = (
                            ("速度" in t_no_aspd_b)
                            and not any(
                                nsk in t_no_aspd_b
                                for nsk in ("-1%速度", "-2%速度", "-3%速度", "-4%速度", "-5%速度", "-6%速度", "-8%速度", "-10%速度", "-1速度", "-2速度", "-3速度", "-4速度", "-5速度")
                            )
                            and stats.get("速度", 5) < (8 if wave <= 7 else 11)
                        )
                        if (thin_tray and 0 < reroll_cost <= wave+4 and rerolls_done < 3
                                and gold >= budget > gold-price_val and sc < thin_sc_cap
                                and not physically_locked and not is_keystone_passive
                                and not pos_spd_rescue_b
                                and not any(k in t for k in ("最大生命值","护甲","远程伤害","缓步动物"))):
                            self.shop_budget_note = f"留补武器预算{budget}，跳过{t[:7]}"
                            continue
                        # Protect early weapon-upgrade rerolls in Waves 6-15 when lingering White T1 Slingshots (`len(t1) >= 1`) still need pairing (`Iter55_W7` & `Iter74_W10-W14` `(1,2,3,0)` fix!):
                        has_lingering_t1 = (6 <= wave <= 15) and bool(eq_tiers_pre and len(eq_tiers_pre[1]) >= 1)
                        redundant_sustain_many_t1 = (
                            many_t1
                            and price_val >= 72
                            and (stats.get("生命窃取", 0) >= 2 or stats.get("生命再生", 0) >= 2 or getattr(self, "garden_count", 0) >= 1)
                            and ("生命窃取" in t or "生命再生" in t)
                            and not any(ck_s in t for ck_s in ("远程伤害", "护甲", "最大生命值", "攻击速度"))
                            and not pos_spd_rescue_b
                        )
                        lingering_t1_cap = 108.0 if wave >= 10 else (96.0 if redundant_sustain_many_t1 else 78.0)
                        if (
                            has_lingering_t1
                            and weapons_owned >= 6
                            and rerolls_done < 2
                            and 0 < reroll_cost <= wave + 8
                            and price_val >= 45
                            and sc < lingering_t1_cap
                            and not physically_locked
                            and not is_keystone_passive
                            and not pos_spd_rescue_b
                            and not ("护甲" in t and "-1护甲" not in t_ns_b and stats.get("护甲", 0) < max(3, wave // 2))
                            and not ("远程伤害" in t and "-1远程伤害" not in t_ns_b and stats.get("远程伤害", 0) < wave)
                            and not ("最大生命值" in t and stats.get("最大生命值", 30) < 18 + 2 * wave)
                        ):
                            self.shop_budget_note = f"清白武优先前2刷找弹弓，跳过{t[:7]}"
                            continue
                        # Also protect Roll-0/1 weapon-tier upgrade budget in Waves 8-11 when 0 Purple T3s, AND Waves 11-16 when 0 Red T4s & >=2 White/Blue (`Iter74_W11-W14` 0-reroll W11 entering W15 with 0xT4 fix!):
                        no_t3_yet = (8 <= wave <= 11) and bool(eq_tiers_pre and (len(eq_tiers_pre[3]) + len(eq_tiers_pre[4])) == 0)
                        no_t4_half_low = (11 <= wave <= 16) and bool(eq_tiers_pre and len(eq_tiers_pre[4]) == 0 and (len(eq_tiers_pre[1]) + len(eq_tiers_pre[2])) >= 2)
                        if (
                            (no_t3_yet or no_t4_half_low)
                            and weapons_owned >= 6
                            and rerolls_done < (2 if no_t4_half_low else 1)
                            and 0 < reroll_cost <= wave + 8
                            and price_val >= (85 if no_t4_half_low else 70)
                            and (not no_t4_half_low or (gold - price_val) < 85 + reroll_cost)
                            and sc < (112.0 if no_t4_half_low else 92.0)
                            and not physically_locked
                            and not is_keystone_passive
                            and not pos_spd_rescue_b
                            and not ("护甲" in t and stats.get("护甲", 0) < max(4, wave // 2 + 1))
                            and not ("最大生命值" in t and stats.get("最大生命值", 36) < 22 + 2.4 * wave)
                            and not ("远程伤害" in t and "-1远程伤害" not in t_ns_b and stats.get("远程伤害", 0) < wave)
                            and not ("生命窃取" in t and stats.get("生命窃取", 0) < 6)
                        ):
                            self.shop_budget_note = f"{'0红武优先前2刷升阶' if no_t4_half_low else '0紫武优先首刷找T3'}，跳过{t[:7]}"
                            continue
                        # Do not pay for a net loss of life steal (e.g. Plant).
                        if (6 <= wave <= 10 and weapons_owned == 6 and rerolls_done >= 2
                                and not self.has_piggy_bank and price_val <= 55
                                and "蘑菇" in t and "+3生命再生" in t.replace(" ","")
                                and stats.get("生命再生",99) in (-1,0,1)
                                and stats.get("生命窃取",99) <= 2
                                and stats.get("最大生命值",99) < 18 + 2*wave
                                and stats.get("远程伤害",0) >= wave-2):
                            sc = max(sc, 45.)
                    is_unmergeable_t1_sling = (
                        weapons_owned >= 6
                        and (is_card_sling or prio_tier == 1)
                        and card_sling_t <= 1
                        and min_eq_tier >= 2
                        and wave >= 8
                    )
                    if self.has_piggy_bank and wave < 19 and weapons_owned >= 6:
                        floor = piggy_reserve
                        life = (piggy_emergency and sc >= 70 and any(
                            k in t for k in ("护甲","最大生命值","生命窃取","生命再生","缓步动物")))
                        mobility = (wave == 10 and piggy_emergency and sc >= 70
                            and stats.get("速度", 99) < 10 and any(
                                sign in ("+", "十") and key == "速度"
                                for sign, _, key in _STAT_MOD_RE.findall(t)))
                        if life or mobility or card_sling_t >= 3:
                            floor //= 2
                        if gold is None or price_val is None or gold-price_val < floor:
                            if (not is_unmergeable_t1_sling and sc >= max(65,min_buy) and not card_locked[i] and locked_count < 2
                                    and not skip_labels.get(col_lock_key,0)):
                                lock_candidates.append((sc,lbtn[0],lbtn[1],f"保本:{t[:11]}",col_lock_key))
                            continue
                    if is_unmergeable_t1_sling:
                        if physically_locked and not skip_labels.get(f"unlock_col:{i}", 0):
                            unlock_candidates.append((i, lbtn[0], lbtn[1], f"🔓腾槽解锁低阶白弓【{t[:12]}】"))
                    elif sc >= min_buy:
                        affordable_buys.append((prio_tier, -sc, sc, px_btn, py_btn, t[:16], card_key, t, price_val))
                    elif physically_locked and (not is_piggy_hold) and not skip_labels.get(f"unlock_col:{i}", 0):
                        # IRON-CLAD PRE-REROLL UNLOCK LAW:
                        # If a card is physically LOCKED and AFFORDABLE right now, yet fails `sc >= min_buy`,
                        # queue it for immediate UNLOCK right after affordable buys and BEFORE any reroll!
                        unlock_candidates.append((i, lbtn[0], lbtn[1], f"🔓腾槽解锁未买锁卡【{t[:12]}】(分{sc:.0f}<{min_buy:.0f})"))

        # 1. Buy affordable items sorted by (Priority Tier ASC, Score DESC) -> Core weapons first, then economy and passives.
        if affordable_buys:
            affordable_buys.sort(key=lambda x: (x[0], x[1]))
        for prio, _, sc, bx, by, label, card_key, full_t, buy_price in affordable_buys:
            # IRON-CLAD 6/6 GUARANTEED-REFILL & CLOSED-FORM OPTIMAL STAIRCASE WEAPON MERGE LAW:
            #   - NEVER merge equipped weapons (`6/6 -> 5/6`) unless `gold >= buy_price` is explicitly confirmed!
            #   - Solve exact 6-slot team DPS ΔF across Direct-Combine vs Min-Tier-First Pre-Merge so we ALWAYS climb
            #     in uniform staircase order (全白 -> 全蓝 -> 全紫 -> 全红) and NEVER make a DPS-losing top-heavy merge!
            is_true_sling = is_sling_text(full_t)
            is_sling_buy = (prio == 1) or is_true_sling
            if is_sling_buy and weapons_owned >= 6:
                if not is_true_sling:
                    # Sidearm direct-combine upgrade (never pre-merge equipped Slingshots for a 2nd sidearm!)
                    pass
                else:
                    shop_t = self._parse_slingshot_tier(full_t)
                    eq_by_tier = eq_tiers_pre or self._scan_equipped_weapon_tiers(bgr_1280, weapons_owned)
                    r_stat = float(stats.get("远程伤害", 0))

                    _SLING_SPECS = {
                        1: (2.0, 10.0, 1.22),
                        2: (3.0, 13.0, 1.17),
                        3: (4.0, 16.0, 1.13),
                        4: (5.0, 20.0, 1.10),
                    }

                    def _sling_val(tk: int) -> float:
                        hk, bk, cdk = _SLING_SPECS[max(1, min(4, tk))]
                        eff_hits = 0.68 * hk + 0.32 * 1.0  # Weighted Horde/Double-Boss multi-bounce (68%) + Single-Elite (32%)
                        return eff_hits * (bk + 0.8 * r_stat) / cdk

                    can_direct_combine = (shop_t < 4) and (len(eq_by_tier[shop_t]) >= 1)
                    confirmed_affordable = (buy_price is not None) and (gold is not None) and (gold >= buy_price)
                    df_direct = (_sling_val(shop_t + 1) - _sling_val(shop_t)) if can_direct_combine else -1e9

                    best_mt = None
                    best_df_pre = -1e9
                    for mt in (1, 2, 3):
                        # Never break a Blue/Purple Slingshot pair on Wave >=8 just to put a 1-bounce White T1 (`shop_t == 1`) in slot 6 (Iter20_W10 fix!)!
                        if wave >= 8 and shop_t == 1 and mt >= 2:
                            continue
                        if len(eq_by_tier[mt]) >= 2 and not skip_labels.get(f"pre_merge_t{mt}", 0):
                            df_mt = _sling_val(mt + 1) + _sling_val(shop_t) - 2.0 * _sling_val(mt)
                            if df_mt > best_df_pre + 0.25:
                                best_df_pre = df_mt
                                best_mt = mt

                    # Allow a white refill after pairing blues ONLY in early Waves <=7.
                    if (confirmed_affordable and best_mt is not None
                            and (best_df_pre > max(0.0, df_direct + 0.5)
                                 or (wave <= 7 and not can_direct_combine and best_mt == 2 and shop_t == 1))):
                        mkey = f"pre_merge_t{best_mt}"
                        mx_s, my_s = eq_by_tier[best_mt][0]
                        self._pending_merge = True
                        self._merge_start_weapons = weapons_owned
                        return (
                            mx_s,
                            my_s,
                            f"🔧最优均升({gold}>={buy_price},+Δ{best_df_pre:.1f}DPS)合T{best_mt}->T{best_mt + 1}补T{shop_t}",
                            "lock",
                            mkey,
                        )
                    elif not can_direct_combine:
                        # Neither direct-combine nor any net-positive confirmed-affordable pre-merge exists: skip!
                        continue

            for b_name, _ in BACKUP_RANGED_WEAPONS:
                if b_name in label:
                    self.owned_sidearms.add(b_name)
            if "存钱罐" in label:
                self.has_piggy_bank = True
            if "肾上腺素" in label:
                self.has_adrenaline = True
            if "护垫" in label:
                self.has_padding = True
            if any(ck in full_t for ck in ("狩猎战利品", "触手", "巨人腰带", "海盗眼罩", "手里剑")):
                self.has_crit_synergy = True
            if "萌萌猴" in label or "可爱猴子" in label:
                self.monkey_count = getattr(self, "monkey_count", 0) + 1
            if "花园" in full_t:
                self.garden_count = getattr(self, "garden_count", 0) + 1
            if "壁虎宝宝" in full_t:
                self.gecko_count = getattr(self, "gecko_count", 0) + 1
            if any(pk in full_t for pk in ("头巾", "海盗眼罩", "尖头子弹")):
                self.has_pierce_item = True
            db_buy_hit = lookup_item(full_t)
            kb_buy = ITEM_KNOCKBACK.get(db_buy_hit[0], 0) if db_buy_hit is not None else 0
            if kb_buy == 0:
                for kb_s, kb_n in re.findall(r"([+\-−十])\s*(\d+)\D{0,4}击退", full_t):
                    kb_buy += int(kb_n) * (1 if kb_s in ("+", "十") else -1)
            self.net_knockback = int(getattr(self, "net_knockback", 0)) + kb_buy
            self.last_stats["_net_kb"] = self.net_knockback
            p_tag = "⚡优先折扣" if prio == 0 else ("🎯远程武器" if is_sling_buy else "买入")
            try:
                buy_col = min(3, max(0, (bx - 20) // 240))
                sess_locks.pop(buy_col, None)
            except Exception:
                pass
            return bx, by, f"{p_tag}【{label}】(分{sc:.0f})", "buy", card_key

        # 1.5. Unlock any physically-locked card that is affordable yet rejected by `min_buy` BEFORE rerolling!
        if unlock_candidates:
            ui_col, ulx, uly, udesc = unlock_candidates[0]
            sess_locks.pop(ui_col, None)
            return ulx, uly, udesc, "lock", f"unlock_col:{ui_col}"

        # 2. Lock unaffordable Slingshot / S-tier item (pixel-verified + cross-wave-memory-verified not already locked!)
        if lock_candidates:
            lock_candidates.sort(key=lambda x: x[0], reverse=True)
            sc, lx, ly, label, col_lock_key = lock_candidates[0]
            try:
                lk_col = int(col_lock_key.split(":")[-1])
                sess_locks[lk_col] = re.sub(r"\s+", "", card_texts[lk_col])[:6]
            except Exception:
                pass
            return lx, ly, f"🔒锁定【{label}】(分{sc:.0f})", "lock", col_lock_key

        # 3. Smart Reroll & Piggy Bank Compounding Discipline:
        if weapons_owned < 6:
            max_rerolls = 6 if wave <= 3 else 8
        elif wave >= 19:
            # Wave 19 Final Shop before Wave 20 Double Bosses -> 100% FULL CASH-OUT of Piggy Bank fortune!
            max_rerolls = 22
        elif wave >= 17:
            max_rerolls = 14
        elif piggy_reserve > 0 and not piggy_emergency:
            # During Piggy Bank compounding phase (Waves 4..16), cap non-emergency rerolls so we NEVER burn 156g
            # into thin air on escalating -21/-24/-27/-30 rerolls (Run 104717 W9 fix) — let principal compound at 1.20x/wave!
            max_rerolls = 2 if (gold is not None and gold < piggy_reserve + 75) else 4
        elif not getattr(self, "has_piggy_bank", False) and wave >= 8:
            # Without Piggy Bank, unspent gold earns 0% interest: scale reroll cap up to 13 when rich (>=220g) so we NEVER
            # strand 380g idle entering Wave 16 (Iter25_W15 `gold=380, rolls=4` fix!)!
            if gold is not None and gold >= 220 and wave >= 11:
                max_rerolls = 13
            else:
                max_rerolls = 9 if (wave >= 9 or stats.get("护甲", 0) <= 4 or (gold is not None and gold >= 85)) else 7
        else:
            max_rerolls = 3 if wave <= 4 else 4

        # Allow one extra defense search only with enough left to buy a card.
        if (6 <= wave <= 8 and not self.has_piggy_bank and weapons_owned == 6
                and stats.get("护甲",0) < 3 and stats.get("最大生命值",0) < 35
                and gold is not None and reroll_cost <= 16 and gold-reroll_cost >= 95):
            max_rerolls = max(max_rerolls, 5)
        # Only pay higher refresh costs while a useful item/weapon remains affordable above `piggy_reserve`.
        # CRITICAL (Iter47_W8 `gold=166, floor=69, 远=3 -> 0 rerolls` fix!): NEVER zero out `max_rerolls = 0` when `gold - reroll_cost`
        # still clears `piggy_reserve + max(42, 4*wave)` (enough to buy a Slingshot or item while keeping 100% of Piggy principal!).
        funded = (search and gold is not None and 0 <= reroll_cost < 900
                  and gold - reroll_cost >= piggy_reserve + max(65, 7 * wave))
        if search and self.has_piggy_bank and not funded and reroll_cost > 0:
            if gold is None or (gold - reroll_cost) < piggy_reserve + max(42, 4 * wave):
                max_rerolls = 0
            else:
                max_rerolls = min(max_rerolls, 3)
        if funded:
            piggy_surplus = max(0, gold - piggy_reserve - 110) if (self.has_piggy_bank and gold is not None) else 0
            max_rerolls = max(max_rerolls, min(11, (6 if urgent_shop else 4) + piggy_surplus // 45))
        if reroll_btn and rerolls_done < max_rerolls and locked_count < 3:
            rx, ry, rtxt = reroll_btn
            reroll_red = is_region_red_text(bgr_1280, rx, ry, rx=65, ry=20)
            enough_budget = not (self.has_piggy_bank and (gold is None or reroll_cost >= 900))
            if gold is not None and reroll_cost < 900:
                # Scale max_fee_cap smoothly with surplus gold (INCLUDING Piggy Bank excess above `piggy_reserve + 110` so W10 719g banks
                # NEVER hoard 458g unspent at +6% Speed before W11 Pursuers, Iter34_W10-W11 fix!)
                surplus_fee_allow = (
                    max(0, (gold - piggy_reserve - 110) // 6)
                    if self.has_piggy_bank
                    else (max(0, (gold - 150) // 6) if (gold - reroll_cost) >= (55 + 3 * wave) else 0)
                )
                max_fee_cap = (
                    int(8 + wave * 1.25) + (12 if funded and urgent_shop else 0) + surplus_fee_allow
                    if self.has_piggy_bank
                    else (
                        max(24, int(16 + wave * 2.15) + surplus_fee_allow)
                        if (sum(card_locked) == 0 and (gold - reroll_cost) >= (44 + 3 * min(wave, 14)))
                        else max(24, int(12 + wave * 1.85) + surplus_fee_allow)
                    )
                )
                if wave <= 16 and weapons_owned >= 6 and reroll_cost > max_fee_cap:
                    enough_budget = False
                if (not self.has_piggy_bank) and wave >= 7 and weapons_owned >= 6 and reroll_cost > (int(8 + wave * 1.25) + surplus_fee_allow) and (gold - reroll_cost) < (24 + wave):
                    enough_budget = False
                # With >=1 card already locked and escalated refresh fee (> 8 + 1.25*wave), never burn -27g into thin air when remaining gold
                # drops below a wave-viable purchase floor (`Iter90_W10` `92g -> -27g -> 65g` after already locking `138g 弹弓III` fix!):
                if (not self.has_piggy_bank) and 8 <= wave <= 17 and weapons_owned >= 6 and sum(card_locked) >= 1 and (
                    (reroll_cost > (int(8 + wave * 1.25) + surplus_fee_allow) and (gold - reroll_cost) < (42 + 3 * min(wave, 14)))
                    or (rerolls_done >= 3 and reroll_cost >= (int(6 + wave * 1.2) + surplus_fee_allow) and (gold - reroll_cost) < (52 + 4 * min(wave, 14)))
                ):
                    enough_budget = False
                if weapons_owned < 5 and reroll_cost <= 3 and locked_count == 0 and (gold - reroll_cost) >= 0:
                    # Only allow broke (<1 card price) reroll in Waves 1-3 when 0 cards are locked yet, to find 1 Slingshot to lock!
                    min_left = 0
                elif self.has_piggy_bank and weapons_owned >= 6:
                    min_left = piggy_reserve
                    # Match the half-reserve allowed for emergency defense.
                    # Rerolls themselves still cannot consume principal.
                    defense_search = (piggy_emergency and 7 <= wave <= 16
                                      and gold - reroll_cost >= piggy_reserve//2 + 95)
                    if wave <= 16 and not defense_search and gold - reroll_cost < min_left + 30:
                        enough_budget = False
                else:
                    # Broke Window-Shopping Prevention Law (Iter25_W2 `16g->12g->7g` & W4 `18g->13g` fix!):
                    # Never pay -4g/-5g to reroll when remaining gold cannot even afford the cheapest card of the wave (`15 + 2*wave`),
                    # unless `weapons_owned < 6 and locked_count == 0 and reroll_cost <= 4` (hunting 1 Slingshot to lock)!
                    if weapons_owned < 6 and locked_count == 0 and reroll_cost <= 4:
                        min_left = 4
                    else:
                        min_left = max(16, 15 + 2 * min(wave, 12))
                # With slot six already reserved and only two open cards,
                # stop if the next paid roll leaves less than a white sling.
                if (wave in (3,4) and weapons_owned == 5 and reserved_upgrade
                        and sum(card_locked) >= 2 and reroll_cost > 0):
                    min_left = max(min_left, 21)
                # With two locks in hand, don't pay escalated fees for two new slots when buying power would drop too low
                # (`Iter77_W12` `-29g/-33g` & `Iter92_W14` `154g -> -30g -> 124g -> -35g -> 89g` dual-lock `-65g` burn fix!).
                if (7 <= wave <= 18 and weapons_owned == 6 and sum(card_locked) >= 2 and reroll_cost > wave):
                    dual_lock_floor = max(45, (25 + 7 * min(wave, 16)) if wave >= 10 else (18 + 5 * wave))
                    dual_lock_fee_cap = int(8 + wave * 1.35) + surplus_fee_allow
                    if (gold - reroll_cost < dual_lock_floor) or (not self.has_piggy_bank and reroll_cost > dual_lock_fee_cap):
                        enough_budget = False
                        self.shop_budget_note = "双锁保留购买力"
                if enough_budget:
                    enough_budget = (gold - reroll_cost) >= min_left
            if not reroll_red and enough_budget:
                if gold is not None:
                    self._refresh_balance = (wave, gold, reroll_cost)
                return rx, ry, f"🔄刷新商店({rtxt}, 剩{gold}金, 存留>={min_left if gold is not None else 0}, 武{weapons_owned}/6)", "reroll", ""

        # 4. Enter next wave!
        if self.has_piggy_bank and gold is not None:
            self.ocr._savings["left"] = gold
            print(f"[bank] W{wave} opening={self.ocr._savings.get('opening')} target={piggy_reserve} left={gold} expected_interest={gold//5 if wave<19 else 0}")
        if go_btn:
            return go_btn[0], go_btn[1], f"🚀出发迎战第{wave + 1}波(HP:{stats.get('最大生命值','?')} 甲:{stats.get('护甲','?')} 远:{stats.get('远程伤害','?')})", "go", ""
        return 1125, 650, f"🚀出发迎战第{wave + 1}波", "go", ""
