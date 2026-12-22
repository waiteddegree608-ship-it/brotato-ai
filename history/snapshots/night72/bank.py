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

# High-impact passive items for 6x Slingshot Nightmare build (Simplified Chinese UI)
PASSIVE_ITEM_BONUSES: List[Tuple[str, float]] = [
    ("优惠券", 58.0),
    ("跳弹", 148.0),      # Official Simplified Chinese name of Ricochet (+1 0%-falloff bounce on all 6 Slingshots)!
    ("弹跳", 148.0),      # Extra 0%-falloff auto-aimed bounce!
    ("海盗眼罩", 58.0),   # DLC Crit -> +1 Piercing after all bounces!
    ("鱼钩", 38.0),       # DLC Pity-curse multiplier!
    ("头巾", 28.0),       # Pierces + bounces multiply total Lifesteal hit checks across Nightmare hordes!
    ("铁砧", 82.0),
    ("社区支持", 56.0),   # Massive attack speed during Nightmare hordes!
    ("带胡子的婴儿", 62.0),
    ("再生药水", 68.0),   # Doubles low-HP Regen & boosts consumable heal!
    ("石头皮肤", 52.0),
    ("咖啡", 10.0),       # Stat modifier (+10% atk spd -2% dmg) already scored; avoid double-counting over Ranged/Armor!
    ("萌萌猴", 58.0),     # Best reliable heal while vacuuming coins!
    ("可爱猴子", 58.0),
    ("缓步动物", 78.0),   # Nullifies 1 hit per wave on Nightmare!
    ("花园", 64.0),       # Spawns healing fruit every 15s -> S++ Ranger sustain (bypasses -100% HP Regen block)!
    ("皇冠", 46.0),
    ("肾上腺素", 84.0),   # +5% dodge & 50% chance to heal 5 HP on dodge -> S++ Unique Nightmare sustain!
    ("连帽衫", 44.0),
    ("巨人腰带", 78.0),   # Crits deal 10% of Boss/Elite current HP -> melts Nightmare Elites & W20 Bosses!
    ("狩猎战利品", 86.0), # 33% chance for +1 gold on every Crit kill -> massive snowball on 6x bouncing Slingshots!
    ("南瓜", 42.0),       # +15% Pierce/Bounce damage -> direct multiplier on every Slingshot bounce!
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
    ("肥料", 6.0),
    ("柠檬水", 28.0),     # +1 Consumable heal -> essential healing multiplier on Ranger!
    ("外星小黄瓜", 24.0),
    ("奇怪的食物", 28.0),
    ("怪异食物", 28.0),
    ("怪异的食物", 28.0),
    ("护垫", 36.0),       # Huge synergy with Piggy Bank principal reserve (+1 Max HP per 80/100 materials)!
    ("墨镜", 14.0),
    ("小型弹匣", 16.0),   # +2远程 +10%攻速 already scored dynamically!
    ("异变", 12.0),       # +1远程 already scored dynamically!
    ("镜片", 12.0),       # +1远程 already scored dynamically!
    ("瞄准镜", 18.0),     # +2远程 + Crit/Range synergy!
    ("触手", 62.0),       # +3% Crit & 20% chance to heal 1 HP on Crit kill -> S++ Crit-bounce sustain on Ranger!
    ("水蛭", 26.0),       # Strong sustain item (+2% Lifesteal, -HP Regen is FREE on Ranger)!
    ("血蛭", 26.0),
    ("蝙蝠", 24.0),       # +2% Lifesteal (-Harvesting minor) -> key early Lifesteal source on Ranger!
    ("小蝙蝠", 24.0),
    ("磨刀石", 30.0),     # +4% Lifesteal -> S-tier multi-bounce Slingshot sustain!
    ("网络球", 18.0),
    ("丑牙", 88.0),       # Unique S++ kiting item: slows every bounced monster/Pursuer/Elite by up to 30%!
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
    ("蜗牛", 18.0),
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
    ("诱饵", -200.0),         # Spawns brutal extra Lamprey chargers next wave!
    ("鱼饵", -200.0),         # Official Simplified Chinese name of Bait ('在下一波...出现特殊敌人')!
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
    ("刺猬", -22.0),          # Overpriced +2 Melee/+1 Ranged hybrid that drains HP Regen!
    ("蛋糕", -10.0),          # Low-efficiency +3 HP / -3% Damage filler!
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
    def __init__(self) -> None:
        self.ocr = RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)
        self.last_stats: Dict[str, int] = {}
        self.owned_sidearms: set = set()
        self.has_piggy_bank: bool = False
        self.has_adrenaline: bool = False
        self.has_padding: bool = False
        self.has_handcuffs: bool = False
        self.has_crit_synergy: bool = False
        self.monkey_count: int = 0
        self._pending_merge: bool = False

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
        if bgr_1280 is not None:
            if bgr_1280.shape[1] != 1280 or bgr_1280.shape[0] != 800:
                bgr_1280 = cv2.resize(bgr_1280, (1280, 800), interpolation=cv2.INTER_AREA)
            rp = bgr_1280[145:565, 1015:1272]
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
                    cx = int(sum(p[0] for p in box) / 4 / 2.6) - 14 + 1015
                    cy = int(sum(p[1] for p in box) / 4 / 1.75) - 14 + 145
                    src_items.append((cx, cy, str(txt).strip(), float(conf)))

        labels: List[Tuple[int, str]] = []
        numbers: List[Tuple[int, int, int]] = []  # (cy, cx, val)
        for cx, cy, txt, conf in src_items:
            if cx < 980 or cy < 110 or cy > 610 or conf < 0.45:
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
            k: v for k, v in (self.last_stats or {}).items() if abs(v) <= max_plausible.get(k, 200)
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
            "远程伤害": 96.0 if ((ranged <= 1 and wave >= 2) or (ranged < max(4, wave - 2) and wave >= 4)) else (68.0 if (flat_ranged_deficit or dps_starved or (ranged < 2 + wave and wave >= 6)) else (50.0 if ranged < 4 + wave else (36.0 if ranged < 5 + int(wave * 1.35) else (22.0 if ranged < 8 + wave * 1.6 else (14.0 if ranged < 28 else 8.5))))),
            "攻击速度": (20.5 if (atk_spd <= 12 and wave >= 5) else (16.8 if (atk_spd < 26 and wave >= 6) else (14.2 if (atk_spd < 38 and wave >= 7) else (11.0 if (atk_spd < 28 and wave >= 4) else (7.8 if atk_spd < 48 else (3.8 if atk_spd < 68 else 1.8)))))),
            "伤害": (11.5 if (pct_dmg <= -8 and wave >= 5) else (9.8 if (pct_dmg <= 0 and wave >= 6) else ((8.2 if pct_dmg < 22 else 5.2) if dps_starved else (7.4 if (pct_dmg < 15 and wave >= 7) else (6.8 if pct_dmg < 0 else (4.8 if pct_dmg < 24 else (3.4 if pct_dmg < 55 else 2.2))))))),
            # CRITICAL BOUNCE & MULTIPLICATIVE CRIT SCALING:
            # Every Slingshot bounce rolls Crit independently for x2.0..x2.25 double damage (and triggers 狩猎战利品/触手/巨人腰带 + Crit-bounce)!
            # Scale Tier-1 (+3%=40.5pt) & Tier-2 (+6%=81pt) competitively against Ranged/Armor so Crit builds smoothly to 25%..48%!
            "暴击率": (
                13.5 if crit < 12
                else (
                    (14.0 if getattr(self, "has_crit_synergy", False) else (11.5 if wave >= 4 else 7.8))
                    if crit < 38
                    else ((10.2 if getattr(self, "has_crit_synergy", False) else 7.8) if crit < 60 else 3.8)
                )
            ),
            "暴击": (
                13.5 if crit < 12
                else (
                    (14.0 if getattr(self, "has_crit_synergy", False) else (11.5 if wave >= 4 else 7.8))
                    if crit < 38
                    else ((10.2 if getattr(self, "has_crit_synergy", False) else 7.8) if crit < 60 else 3.8)
                )
            ),
            # Nightmare survival pillars (+1 Armor MUST score >=46 even in Waves 2-4, and critically deficit Armor <=2@W6 / <=4@W8 / <=6@W11 / <=8@W13 gets 88/pt!):
            "护甲": (
                88.0 if ((armor <= 1 and wave >= 5) or (armor <= 2 and wave >= 6) or (armor <= 4 and wave >= 8) or (armor <= 6 and wave >= 11) or (armor <= 8 and wave >= 13))
                else (
                    68.0 if ((armor <= 3 and wave >= 7) or (armor <= 5 and wave >= 9) or (armor <= 7 and wave >= 11) or (armor <= 10 and wave >= 14))
                    else (
                        46.0 if (armor < 2 and wave >= 2)
                        else (42.0 if (armor < 4 + wave // 2) else (25.0 if armor < 16 else 10.0))
                    )
                )
            ),
            "最大生命值": 0.0 if getattr(self, "has_handcuffs", False) else (
                25.5 if (max_hp < 20 + wave * 2.5 and wave >= 6)
                else (16.5 if (max_hp < 25 + wave * 2.9 and wave >= 5) else (11.2 if max_hp < 29 + wave * 3.1 else (6.5 if max_hp < 35 + wave * 3.4 else (3.5 if max_hp < 98 else 1.8))))
            ),
            # On Ranger, Life Steal +6x bouncing Slingshots is our primary healing engine (42..52/pt); keep HP Regen modest (4.5..7.5/pt)
            # so 45g `蘑菇 (+3生命再生 -2幸运)` NEVER scores 52+ to clog lock slots or steal Armor/HP/Speed/Ranged money!
            "生命再生": (
                7.5 if (regen <= 1 and lifesteal <= 2 and wave >= 7)
                else (5.0 if (sustain_crit and regen < 5) else 2.5)
            ),
            "生命窃取": (
                2.2 if lifesteal >= 24
                else (
                    52.0 if (lifesteal <= 4 and wave >= 6)
                    else (
                        42.0 if (lifesteal <= 7 and wave >= 5)
                        else (
                            35.0 if (lifesteal <= 10 and wave >= 8)
                            else (28.0 if (sustain_crit or bleed_sustain_needed or lifesteal < 13) else (19.5 if (sustain_need or lifesteal < 17) else (12.0 if lifesteal < 21 else 5.5)))
                        )
                    )
                )
            ),
            # Use the same marginal value for OCR fallback and parsed rolls.
            "速度": 16.0 if speed < 8 else (10.0 if speed < 12 else 5.0),
            "闪避": 0.0 if dodge >= 60 else (
                (9.2 if dodge < 36 else 10.6)
                if (getattr(self, "has_adrenaline", False) or getattr(self, "has_handcuffs", False))
                else ((6.8 if dodge < 36 else 8.2) if wave >= 8 else (4.6 if dodge < 40 else 5.6))
            ),
            # Economy (+5 Harvesting Tier-1 = 15.5 pts early; drop to 0.8 at W7-8 so 55g 肥料 never steals Ranged/Armor money!)
            "收获": 3.1 if wave <= 4 else (1.8 if wave <= 6 else (0.8 if wave <= 8 else (0.3 if wave <= 11 else 0.0))),
            "幸运": 1.6 if wave <= 8 else 0.8,
            # Penalize stacking >2 negative-Range items (e.g. 3x 镜片 + 头部创伤 -> -23 Range forces closer Brute kiting!)
            "范围": 1.9 if stats.get("范围", 0) <= -15 else 0.6,
            "近战伤害": 0.0,
            "元素伤害": 0.0,
            "工程学": 0.0,
        }
        if wave <= 7 and atk_spd < 15:
            w["攻击速度"] = max(w["攻击速度"], 14.0)
        if wave <= 4 and harvest < 12:
            w["收获"] = 8.0 if wave <= 3 else 6.0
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
        for sign_ch, num_str, stat_name in _STAT_MOD_RE.findall(clean_text):
            sign = 1.0 if sign_ch in ("+", "十") else -1.0
            val = float(num_str) * sign
            w = weights.get(stat_name, 1.0)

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
            if stat_name == "生命窃取" and wave <= 3 and val>0 and stats.get("生命窃取",0)<=0:
                total += 4.
            if stat_name == "幸运" and val < 0 and 7 <= wave <= 12:
                total += val * (6. if stats.get("幸运",0)<=0 else 3.)
                continue
            if val < 0:
                # Protect survival floors on Nightmare (Run 104717 W10->W11 士兵头盔 14%->6% Speed crash fix!):
                if stat_name == "速度":
                    # Protect >=13% Speed floor from Wave 6 onward so `-2% 速度` (`头盔`) NEVER leaves Wave 8 Horned Brutes at 8% Speed (Run 190025 fix!)
                    spd_floor = (15 if armor_now <= 5 else 16) if wave >= 9 else (13 if wave >= 6 else (11 if wave >= 4 else 8))
                    if ("丑牙" in text and (speed_now + val) >= 6) or ((speed_now + val) >= spd_floor):
                        w = 11.5
                    else:
                        w = 32.0
                        total -= 185.0
                elif stat_name == "护甲":
                    # Never price negative Armor below positive Armor weight (fixes W9 墨镜 dropping Armor 2->1 for half penalty!)
                    arm_floor = 2 if wave <= 5 else (3 if wave <= 7 else (5 if wave <= 9 else (7 if wave <= 12 else 9)))
                    if (armor_now + val) < arm_floor:
                        w = max(w * 1.15, 88.0)
                        if wave >= 6 and (armor_now + val) <= 1:
                            total -= 110.0
                    else:
                        w = max(w * 0.85, 36.0)
                elif stat_name == "攻击速度":
                    aspd_now = stats.get("攻击速度", 0)
                    w = max(w, 13.5) if (wave >= 6 and (aspd_now + val) < 10) else max(w * 0.85, 6.5)
                elif stat_name == "最大生命值":
                    # On Ranger (-25% Max HP modifications!), losing -2 Max HP (`注射剂`) when < 42 Max HP hurts survival!
                    if (hp_now + val) < min(42.0, 22.0 + wave * 2.5):
                        w = 28.0
                        total -= 22.0
                    else:
                        w = 16.5 if (hp_now + val) < (26 + wave * 2.5) else 6.5
                elif stat_name == "远程伤害":
                    ranged_now = stats.get("远程伤害", 0)
                    w = 64.0 if (ranged_now + val) < (3 if wave >= 5 else 1) else 30.0
                elif stat_name == "范围":
                    range_now = stats.get("范围", 0)
                    w = 2.8 if (range_now + val) < -25 else 0.9
                elif stat_name == "生命再生":
                    cur_r = stats.get(stat_name, 0)
                    w = 14.0 if (cur_r + val) < 1 else 6.5
                elif stat_name == "生命窃取":
                    cur_s = stats.get(stat_name, 0)
                    w = 56.0 if (cur_s + val) < 4 else 24.0
                elif stat_name in ("暴击率", "暴击"):
                    crit_now = stats.get("暴击率", 0)
                    w = 13.8 if (crit_now + val) < 15 else 7.5
                elif stat_name in ("近战伤害", "元素伤害", "工程学"):
                    w = 0.0  # Free negative dump stats for pure Slingshot!
                total += val * w
            elif stat_name == "攻击速度" and 7 <= wave <= 10 and val > 0:
                deficit = max(0, 35 - stats.get("攻击速度", 99))
                urgent = min(val, deficit) if stats.get("远程伤害", 0) >= wave-3 else 0.
                total += urgent * max(w, 20.) + (val-urgent)*w
            elif stat_name == "速度" and val > 0.0:
                # Value only the points below each mobility target at its full rate.
                # Pay for mobility before pursuit waves, taper once the build
                # has room to kite. Keep early damage and armor competitive.
                target = 8 if wave <= 3 else (14 if wave <= 6 else (18 if wave <= 10 else 20))
                need = min(val, max(0., target - speed_now))
                extra = min(val - need, max(0., target + 6 - speed_now - need))
                if 7 <= wave <= 10 and stats.get("生命窃取", 0) >= 4:
                    total += 8. * min(need, max(0., 12 - speed_now))
                total += (19. if wave >= 4 else 16.) * need + 7. * extra + 2. * (val - need - extra)
            else:
                total += val * w
        # First recurring healing source has high value when entering the
        # charger waves. Apply once, independent of the size of the roll.
        if wave >= 4 and stats.get("生命再生",0) <= 0 and stats.get("生命窃取",0) <= 0:
            for sign, amount, key in _STAT_MOD_RE.findall(clean_text):
                if sign in ("+", "十") and key in ("生命再生","生命窃取") and float(amount)+stats.get(key,0)>0:
                    total += 52. if key=="生命窃取" else 38.
                    break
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
        # Crate popup check ("拿取" vs "回收")
        for cx, cy, txt, conf in items:
            t = txt.strip()
            if conf >= 0.55 and 350 <= cy <= 680 and len(t) <= 6 and t in ("拿取", "拿走", "保留"):
                # Check if crate item is a deadly trap (e.g. 镣铐 / 酷刑 / 玻璃大炮)
                all_txt = " ".join(x[2] for x in items if x[0] < 700 and 140 <= x[1] <= 470)
                bad_hits = [bad for bad, pen in TRAP_ITEMS if pen <= -40.0 and bad in all_txt]
                if bad_hits:
                    rec = self.find_button(items, ["回收"], min_y=400, max_y=700)
                    if rec:
                        return rec[0], rec[1], f"回收陷阱箱子({bad_hits[0]})"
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
                    and "护甲" in stats and "最大生命值" in stats):
                armor = stats["护甲"]
                hit = 19 if armor < 4 else (17 if armor < 7 else 15)
                missing = 3 * hit + 1 - stats["最大生命值"]
                if missing > 0:
                    for sign, amount, key in _STAT_MOD_RE.findall(t):
                        if key == "最大生命值" and sign in ("+", "十") and int(amount) in (3,6,9,12):
                            # +3 HP clears the reroll floor but stays below critical +1 armor.
                            sc += min(missing, int(amount)) * max(0., 29. - weights[key])
                            break
            # Before the wave 11 volleys, prioritize the first mobility roll
            # once recurring healing is available. Only score explicit move speed.
            if 7 <= wave <= 10 and stats.get("速度", 99) < 8 and stats.get("生命窃取", 0) >= 4:
                for sign, amount, stat in _STAT_MOD_RE.findall(t):
                    if stat == "速度" and sign in ("+", "十"):
                        sc += 4.0 * min(int(amount), 12 - stats["速度"])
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
        ranged_starved_upg = (wave >= 5) and (stats.get("远程伤害", 0) < max(3, wave - 2))
        def_starved_upg = (wave >= 5 and stats.get("护甲", 0) <= (1 if wave <= 6 else 3)) or (wave >= 6 and stats.get("生命窃取", 0) <= 2)
        min_accept_upg = 86.0 if ranged_starved_upg else (82.0 if def_starved_upg else (42.0 if core_deficit else 26.0))
        if best_score < min_accept_upg and getattr(self, "_upg_reroll_cnt", 0) < 2:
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

    def _evaluate_card(self, text: str, wave: int, stats: Dict[str, int], weapons_owned: int) -> Tuple[int, float]:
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

        is_slingshot = (CORE_WEAPON_NAME in text and (is_weapon_card or "原始" in text)) or (
            is_weapon_card and "原始" in text and "远战" in text and "标枪" not in text and "吹箭" not in text
        )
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

        # OCR-PROOF NIGHTMARE RUN-KILLER & SPEED FLOOR GUARDS:
        # 1) `手铐` (Handcuffs: '+8近战伤害 +8远程伤害 +8元素伤害, 你的最大生命值现在以X为上限') permanently locks Max HP at 39!
        #    RapidOCR often drops '铐' -> '手 独特的 +8近战...'; catch ALL substrings & return -900 so it auto-unlocks immediately!
        t_nosp = text.replace(" ", "")
        if "手铐" in t_nosp or "为上限" in t_nosp or ("最大生命值现在" in t_nosp) or ("+8近战" in t_nosp and "+8远程" in t_nosp):
            return 3, -900.0
        # Verified +3 armor/+5 HP/-5 speed variant. Keep weapon priority,
        # require eight speed after purchase and both defensive deficits.
        if (9 <= wave <= 11 and weapons_owned == 6 and "士兵头盔" in t_nosp
                and all(k in t_nosp for k in ("+3护甲", "+5最大生命值", "-5%速度"))
                and 13 <= stats.get("速度", 0) < 24
                and stats.get("护甲", 99) <= 4 and stats.get("最大生命值", 99) < 18 + 2 * wave):
            return 2, 145.0
        # 2) Never trust RapidOCR on tiny red '-8%'/'-10%' digits on 士兵头盔 / 勇士头盔 / 重甲 unless Speed is already >= 24%!
        if any(hw in text for hw in ("士兵头盔", "勇士头盔", "重甲")) and stats.get("速度", 5) < 24:
            return 3, -240.0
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

        # Avoid committing to a savings strategy with no sustain and low
        # armor. This also prevents two overlapping piggy bank name bonuses.
        if "存钱罐" in text and wave >= 5 and stats.get("护甲",0)<3 and max(stats.get("生命窃取",0),stats.get("生命再生",0))<=0:
            return 2, 0.
        # Six slingshots count as one weapon type. Save the cost of Jelly
        # for stronger cards while another shop remains before the elite.
        if (weapons_owned == 6 and 6 <= wave <= 9 and "果冻" in t_nosp
                and "武器" in t_nosp and "最大生命" in t_nosp):
            return 3, -40.0
        if "钉子" in t_nosp and "工程" in t_nosp and stats.get("工程学",0)<8:
            return 3, -80.
        # Keep the next offensive purchase affordable when HP is already on target.
        if (weapons_owned==6 and 8<=wave<=10 and stats.get("最大生命值",0)>=42
                and stats.get("护甲",0)>=3 and stats.get("生命窃取",0)>=4
                and stats.get("远程伤害",99)<wave-2 and stats.get("攻击速度",99)<30):
            if "酸液" in t_nosp or ("触手" in t_nosp and stats.get("暴击率",0)<=3):
                return 3,-40.
        sc = self.score_stat_modifiers(text, wave, stats)
        for kw, bonus in PASSIVE_ITEM_BONUSES:
            if kw in text:
                if kw == "触手":
                    # Crit-kill healing has low value when effective crit is near zero.
                    sc += bonus * min(1., max(0., stats.get("暴击率", 0) + 3) / 18.)
                    continue
                if kw == "存钱罐" and wave >= 10:
                    continue
                if kw == "危险的兔子" and wave >= 13:
                    continue
                if kw == "肥料" and wave >= 6:
                    continue
                if kw in ("翅膀", "溜冰鞋", "无檐小便帽", "指南针") and stats.get("速度", 5) >= 5 and wave >= 5 and stats.get("远程伤害", 0) < max(4, wave - 2):
                    # When Ranged-starved in Waves 5-8 (`远程伤害 <= 2` at W6, Run 182024 fix!), never burn 109g on Speed items!
                    sc -= 36.0
                    continue
                if kw in ("翅膀", "溜冰鞋", "无檐小便帽", "指南针") and stats.get("速度", 5) >= 17:
                    if wave >= 7 and (stats.get("护甲", 0) <= 5 or stats.get("攻击速度", 0) < 35):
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
                    # Never spend 136g on Hunting Trophy right before Wave 11 Elite when Crit is only 6% (Run 183417 W10 fix!)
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
                    # On Ranger (+50% Ranged modifier!), `-1 远程伤害` on Cute Monkey costs -2 effective Ranged Damage (6->4 in Run 204616 W7!);
                    # wait until Ranged Damage >= 8 (or Wave >= 9) before taking Cute Monkey!
                    if stats.get("远程伤害", 0) < 8 and wave <= 8:
                        continue
                sc += bonus
        for kw, pen in TRAP_ITEMS:
            if kw in text:
                sc += pen

        # A fragile build with recurring healing still needs to survive
        # the second charge. Prioritize simultaneous HP and armor gains.
        if (7 <= wave <= 10 and weapons_owned == 6 and
                0 < stats.get("最大生命值",99) < 15+2*wave and
                stats.get("护甲",99) <= 4 and stats.get("生命窃取",0) >= 4):
            gains = {k:int(n) for sign,n,k in _STAT_MOD_RE.findall(t_nosp)
                     if sign in ("+", "十")}
            if gains.get("最大生命值",0)>=3 and gains.get("护甲",0)>=1 and sc>=90:
                sc += 52.
        # Defer a new discount or a second healing engine when the next
        # waves need immediate damage or mobility. Never spend piggy principal.
        if 8 <= wave <= 10 and weapons_owned == 6:
            slow = stats.get("速度",99) < 10
            low_rate = stats.get("攻击速度",99) < 30
            if slow or low_rate:
                if "优惠券" in text and (wave >= 9 or (slow and low_rate)):
                    return 2, 0.
                if "花园" in text and stats.get("生命窃取",0) >= 8:
                    return 2, 0.
        # Before the first elite, do not defer protection to fund a discount.
        if wave==10 and weapons_owned==6:
            if "优惠券" in text and (stats.get("远程伤害",99)<9 or stats.get("护甲",99)<5):
                return 2,0.
            # The generic HP penalty jumps at 42. At 43+ HP the vest
            # buys more effective health even with a full -3 HP charge.
            if ("皮革背心" in text and stats.get("最大生命值",0)>=43
                    and 0<=stats.get("护甲",99)<=7 and stats.get("闪避",99)<50):
                sc=max(sc,108.)
        # Otherwise retain the existing discount and savings priorities.
        if any(d in text for d in DISCOUNT_FIRST_ITEMS) or ("存钱罐" in text and wave <= 8) or ("蜂蜜" in text and sc >= 30.0):
            return 0, max(sc, 75.0)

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
            # Reinvest previous principal + estimated interest, and save part
            # of fresh income. Release principal over the last shops.
            target = max(carry + carry//5, (gold*55)//100, 55)
            cap = {16:420,17:275,18:140,19:0}.get(wave,520)
            bank.update(wave=wave, opening=gold, target=min(gold,target,cap))
        reserve = bank.get("target",0) if wave < 19 else 0
        critical = wave >= 5 and (stats.get("护甲",0)<wave//3 or
                    stats.get("最大生命值",0)<18+2*wave or
                    max(stats.get("生命窃取",0),stats.get("生命再生",0))<=0)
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
        piggy_reserve, piggy_emergency = self._piggy_bank_policy(wave, stats, weapons_owned, gold)
        # Budget the next fight first. Re-evaluate after each purchase so
        # an already repaired build can resume saving the remaining balance.
        weak = []
        if 7 <= wave <= 18 and weapons_owned >= 6:
            for key, goal in (("远程伤害", wave-1), ("攻击速度", min(50, 3*wave+5)),
                              ("护甲", wave//2), ("最大生命值", 18+2*wave),
                              ("速度", 12 if wave>=9 else 8)):
                if stats.get(key,999) < goal:
                    weak.append(key)
            if max(stats.get("生命窃取",99),stats.get("生命再生",99)) < 4:
                weak.append("回复")
        urgent_shop = bool(weak) and wave in (10,11,14,15,16,17,18)
        search = urgent_shop or (bool(weak) and self.has_piggy_bank and wave>=7)
        immobile = (wave in (10,11) and weapons_owned==6 and
                    0 < stats.get("最大生命值",99) < 38 and stats.get("速度",99) < 6)
        if search and self.has_piggy_bank and gold is not None:
            # A 95g item must still fit after the reroll, but an additional
            # 20% reserve can strand the build without HP or movement.
            if immobile:
                piggy_reserve = min(30,piggy_reserve)
                piggy_emergency = True
            # 20% of opening balance at most before high-risk fights.
            initial = self.ocr._savings.get("opening",gold)
            piggy_reserve = min(piggy_reserve, min(160, initial//5) if urgent_shop
                                else min(300, initial*2//5))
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
                mp = re.match(r"^(\d{1,4})\D{0,2}$", t_num)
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

        eq_tiers_pre = self._scan_equipped_weapon_tiers(bgr_1280, weapons_owned) if weapons_owned >= 6 else None
        min_eq_tier = (
            min((tk for tk in (1, 2, 3, 4) if eq_tiers_pre and eq_tiers_pre[tk]), default=1)
            if weapons_owned >= 6
            else 1
        )

        # A full tray of whites still lacks bounce damage. Reserve the next
        # cheap roll plus a white refill, not just the price of the roll.
        thin_tray = (4 <= wave <= 6 and weapons_owned == 6 and eq_tiers_pre
                     and len(eq_tiers_pre[1]) >= 4 and not self.has_piggy_bank)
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
                is_card_sling = (CORE_WEAPON_NAME in t) or (
                    "原始" in t and ("伤害：" in t or "伤害:" in t or "冷却" in t) and "标枪" not in t and "吹箭" not in t
                )
                card_sling_t = self._parse_slingshot_tier(t) if is_card_sling else 0
                if card_locked[i] and card_sling_t >= 2:
                    reserved_upgrade = True
                if is_card_sling:
                    # A legal core upgrade takes priority over all passives.
                    prio_tier, sc = -1, 160.0 + 30.0 * card_sling_t

                # Don't stack another luck penalty once kiting speed is met.
                if ("惊恐的洋葱" in t and 7<=wave<=12 and stats.get("速度",0)>=14
                        and stats.get("幸运",0)<0):
                    sc = 0.
                pinfo = card_price_btns[i]
                px_btn = pinfo[0] if pinfo else (134 + i * 242)
                py_btn = pinfo[1] if pinfo else 434
                price_val = pinfo[2] if pinfo else None

                if (weapons_owned==6 and wave<=10 and "壁虎宝宝" in t and
                        price_val is not None and price_val<=60 and gold is not None
                        and gold-price_val >= piggy_reserve+135):
                    sc = max(sc, 58.)
                if (immobile and not is_card_sling and prio_tier==2 and gold is not None
                        and price_val is not None and 0 < reroll_cost < 900
                        and gold-price_val < piggy_reserve+reroll_cost+110
                        and stats.get("远程伤害",0)>=12 and stats.get("攻击速度",0)>=35
                        and ("镜片" in t or "旗帜" in t)):
                    sc=0.
                # Gold-efficiency adjustment for Tier-2 passives so overpriced filler epics (e.g. 138g 毒性补品)
                # never clog lock slots or starve flat Ranged Damage / Armor / Slingshot upgrades!
                if prio_tier == 2 and price_val is not None:
                    # Charge scarce gold for marginal passives while the build is thin.
                    if wave <= 8 and (stats.get("攻击速度", 0) < 15 or stats.get("护甲", 0) < 2):
                        sc -= .32 * price_val
                    fair_price = 26.0 + wave * 4.2
                    if price_val > fair_price:
                        over_rate = 0.88 if wave <= 7 else 0.52
                        sc -= (price_val - fair_price) * over_rate
                    if (
                        6 <= wave <= 10
                        and stats.get("远程伤害", 0) <= 1
                        and price_val >= 85
                        and "远程伤害" not in t
                        and "护甲" not in t
                        and "弹跳" not in t
                        and "跳弹" not in t
                        and "头巾" not in t
                    ):
                        sc -= 24.0

                # Auto-unlock ONLY when physically verified locked (padlock icon present!) — NEVER via sess_locks!
                unaffordable = is_region_red_text(bgr_1280, px_btn, py_btn) or is_region_red_text(
                    bgr_1280, 134 + i * 242, 434, rx=52, ry=20
                )
                if price_val is not None and gold is not None and gold < price_val:
                    unaffordable = True
                if physically_locked and ((prio_tier >= 2 and sc < 36.0) or (unaffordable and prio_tier == 2 and sc < 52.0)) and not skip_labels.get(f"unlock_col:{i}", 0):
                    sess_locks.pop(i, None)
                    return lbtn[0], lbtn[1], f"🔓解锁低效锁位【{t[:12]}】(分{sc:.0f})", "lock", f"unlock_col:{i}"

                if unaffordable:
                    # Never waste a cross-wave lock slot on a lower-tier T1 Slingshot when already 6/6 all >= T2 Blue!
                    if weapons_owned >= 6 and is_card_sling and card_sling_t < min_eq_tier:
                        continue
                    # STRICT LOCK DISCIPLINE: Lock ONLY genuinely high-value cards we will actually BUY next wave (`>=62`), and max 2 slots!
                    if weapons_owned < 4 and wave <= 3:
                        lock_thresh = 78.0 if prio_tier >= 2 else 50.0
                    else:
                        lock_thresh = 64.0 if prio_tier >= 2 else 48.0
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
                        # Only allow true S++ game-breaking keystones (头巾/弹跳 >= 80 pts) before hitting 5/6 weapons!
                        min_buy = 999.0 if weapons_owned < 3 else 82.0
                    elif weapons_owned < 6:
                        # When at 5/6 weapons (including right after active T1/T2/T3 weapon merge!), protect weapon-refill budget
                        # from 21-pt filler items (蛋糕/刺猬) so rerolls cleanly buy the 6th Slingshot!
                        min_buy = 64.0 if wave <= 8 else 56.0
                    else:
                        # Balanced deficit check: NEVER let `severe_ranged_def` block vital MaxHP/Armor/Speed/Lifesteal when entering W8 at 24HP/1Armor/6%Spd!
                        ranged_def_now = wave >= 5 and stats.get("远程伤害", 0) < max(3, wave - 2)
                        severe_ranged_def = wave >= 5 and stats.get("远程伤害", 0) <= max(1, wave - 5)
                        armor_def_now = wave >= 5 and stats.get("护甲", 0) < max(3, wave // 2)
                        hp_def_now = wave >= 5 and stats.get("最大生命值", 24) < (22 + wave * 2.5)
                        spd_def_now = wave >= 5 and stats.get("速度", 5) < 15
                        atk_spd_def_now = wave >= 5 and stats.get("攻击速度", 0) < (20 if wave <= 6 else 28)
                        sustain_def_now = wave >= 5 and (stats.get("生命再生", 0) + stats.get("生命窃取", 0) * 1.35) < (9.0 if wave <= 8 else 16.0)
                        addresses_deficit = (
                            (CORE_WEAPON_NAME in t)
                            or ("远程伤害" in t and ranged_def_now)
                            or ("护甲" in t and armor_def_now)
                            or ("最大生命值" in t and hp_def_now)
                            or ("速度" in t.replace("攻击速度", "") and spd_def_now)
                            or ("攻击速度" in t and atk_spd_def_now and not severe_ranged_def)
                            or ("生命窃取" in t and sustain_def_now)
                            or any(k in t for k in ("跳弹", "弹跳", "头巾", "缓步动物", "肾上腺素", "铁砧", "丑牙", "存钱罐", "银弹", "银质子弹", "社区支持", "石头皮肤", "萌萌猴", "可爱猴子", "护垫", "水蛭", "血蛭", "花园"))
                        )
                        if severe_ranged_def and weapons_owned >= 6 and not addresses_deficit:
                            min_buy = 68.0
                        elif (ranged_def_now or armor_def_now or hp_def_now or spd_def_now or atk_spd_def_now or sustain_def_now) and weapons_owned >= 6 and not addresses_deficit:
                            min_buy = 42.0
                        else:
                            min_buy = 22.0

                    # Check budget BEFORE pre-merging or ranking purchases.
                    if prio_tier == 2 and gold is not None and price_val is not None:
                        # When the price of another roll would crowd out an upgrade,
                        # leave low-value filler. Never suppress a weapon or a heal.
                        budget = 18 + 2 * wave + reroll_cost
                        if (thin_tray and 0 < reroll_cost <= wave+3 and rerolls_done < 3
                                and gold >= budget > gold-price_val and sc < 55
                                and not physically_locked and not any(k in t for k in
                                    ("生命","护甲","远程伤害","攻击速度","缓步动物"))):
                            self.shop_budget_note = f"留补武器预算{budget}，跳过{t[:7]}"
                            continue
                        # Cheap, unconditional regen is a fallback after two searches.
                        # Do not pay for a net loss of life steal (e.g. Plant).
                        if (6 <= wave <= 10 and weapons_owned == 6 and rerolls_done >= 2
                                and not self.has_piggy_bank and price_val <= 55
                                and "蘑菇" in t and "+3生命再生" in t.replace(" ","")
                                and stats.get("生命再生",99) in (-1,0,1)
                                and stats.get("生命窃取",99) <= 2
                                and stats.get("最大生命值",99) < 18 + 2*wave
                                and stats.get("远程伤害",0) >= wave-2):
                            sc = max(sc, 45.)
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
                            if (sc >= max(65,min_buy) and not card_locked[i] and locked_count < 2
                                    and not skip_labels.get(col_lock_key,0)):
                                lock_candidates.append((sc,lbtn[0],lbtn[1],f"保本:{t[:11]}",col_lock_key))
                            continue
                    if sc >= min_buy:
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
            is_true_sling = (
                CORE_WEAPON_NAME in full_t
                or ("原始" in full_t and ("伤害：" in full_t or "伤害:" in full_t or "冷却" in full_t) and "标枪" not in full_t and "吹箭" not in full_t)
            )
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
                        if len(eq_by_tier[mt]) >= 2 and not skip_labels.get(f"pre_merge_t{mt}", 0):
                            df_mt = _sling_val(mt + 1) + _sling_val(shop_t) - 2.0 * _sling_val(mt)
                            if df_mt > best_df_pre + 0.25:
                                best_df_pre = df_mt
                                best_mt = mt

                    # Allow a white refill after pairing blues. Avoid breaking a
                    # purple pair for a white if it loses estimated damage.
                    if (confirmed_affordable and best_mt is not None
                            and (best_df_pre > max(0.0, df_direct + 0.5)
                                 or (not can_direct_combine and best_mt == 2 and shop_t == 1))):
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
        elif not getattr(self, "has_piggy_bank", False) and wave >= 9:
            max_rerolls = 7 if stats.get("护甲", 0) <= 3 else 5
        else:
            max_rerolls = 3 if wave <= 4 else 4

        # Allow one extra defense search only with enough left to buy a card.
        if (6 <= wave <= 8 and not self.has_piggy_bank and weapons_owned == 6
                and stats.get("护甲",0) < 3 and stats.get("最大生命值",0) < 35
                and gold is not None and reroll_cost <= 16 and gold-reroll_cost >= 95):
            max_rerolls = max(max_rerolls, 5)
        # Only pay higher refresh costs while a useful item remains affordable.
        funded = (search and gold is not None and 0 <= reroll_cost < 900
                  and gold - reroll_cost >= piggy_reserve + max(95, 9*wave))
        if search and self.has_piggy_bank and not funded and reroll_cost > 0:
            max_rerolls = 0
        if funded:
            max_rerolls = max(max_rerolls, 6 if urgent_shop else 4)
        if reroll_btn and rerolls_done < max_rerolls and locked_count < 3:
            rx, ry, rtxt = reroll_btn
            reroll_red = is_region_red_text(bgr_1280, rx, ry, rx=65, ry=20)
            enough_budget = not (self.has_piggy_bank and (gold is None or reroll_cost >= 900))
            if gold is not None and reroll_cost < 900:
                # Never burn gold into escalating reroll fees (> 8 + wave*1.2) before Wave 17!
                if wave <= 16 and weapons_owned >= 6 and reroll_cost > (int(8 + wave * 1.25) + (12 if funded and urgent_shop else 0)):
                    enough_budget = False
                if weapons_owned < 5 and reroll_cost <= 5 and locked_count < 2 and (gold - reroll_cost) >= 0:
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
                    min_left = 12 if wave <= 4 else 16
                # With slot six already reserved and only two open cards,
                # stop if the next paid roll leaves less than a white sling.
                if (wave in (3,4) and weapons_owned == 5 and reserved_upgrade
                        and sum(card_locked) >= 2 and reroll_cost > 0):
                    min_left = max(min_left, 21)
                # With two locks in hand, don't pay for two new slots when
                # there would be almost no buying power. Free scans still allowed.
                if (7 <= wave <= 10 and weapons_owned == 6 and sum(card_locked)>=2
                        and reroll_cost > wave and gold-reroll_cost < 45):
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
