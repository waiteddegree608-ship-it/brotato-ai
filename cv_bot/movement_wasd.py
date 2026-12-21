"""Exact 9-action WASD Combat Planner for pure-vision Brotato.

Fixes the two critical flaws of continuous-angle + smoothed MovementAI on keyboard WASD:
  1. Zero continuous-to-discrete clipping: scores the EXACT 9 executable actions
     (standstill + W/A/S/D/WA/WD/SA/SD). What wins IS what the keyboard presses.
  2. Zero lag blending into bullets: picks the safest instant escape vector immediately.
  3. Strong safe-gold pickup: actively sprints toward the nearest SAFE material coin
     instead of letting orbit/inertia drown out gold attraction.
"""
import math
from typing import Any, Dict, List, Optional, Tuple

_SQRT2_INV = 1.0 / math.sqrt(2.0)
# Exact 9 keyboard actions: (dx, dy, name)
_ACTIONS: List[Tuple[float, float, str]] = [
    (0.0, 0.0, "stop"),
    (1.0, 0.0, "D"),
    (-1.0, 0.0, "A"),
    (0.0, 1.0, "S"),
    (0.0, -1.0, "W"),
    (_SQRT2_INV, _SQRT2_INV, "SD"),
    (_SQRT2_INV, -_SQRT2_INV, "WD"),
    (-_SQRT2_INV, _SQRT2_INV, "SA"),
    (-_SQRT2_INV, -_SQRT2_INV, "WA"),
]
_HORIZONS = (0.06, 0.14, 0.24, 0.36)


class WASDPlanner:
    def __init__(self) -> None:
        self._last_action = (0.0, 0.0)
        self._orbit_sign = 1.0

    def reset(self) -> None:
        self._last_action = (0.0, 0.0)
        self._orbit_sign = 1.0

    def compute(self, state: Dict[str, Any]) -> Tuple[float, float, str]:
        player = state.get("player")
        if not player:
            return 0.0, 0.0, "no_player"

        px = float(player["x"])
        py = float(player["y"])
        hp = float(player["hp"])
        max_hp = max(1.0, float(player["max_hp"]))
        hp_ratio = hp / max_hp
        # Calibrated virtual-space speed (~460 in 1920x1200 virtual coords)
        speed = max(320.0, float(player.get("speed", 460.0)))

        bounds = state.get("bounds", [0.0, 0.0, 1920.0, 1200.0])
        min_x, min_y, max_x, max_y = (float(b) for b in bounds)
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)

        # Parse threats
        threats: List[Tuple[float, float, float, float, bool]] = []
        for e in state.get("enemies", []) + state.get("bosses", []):
            if len(e) < 5:
                continue
            ex, ey, evx, evy = float(e[0]), float(e[1]), float(e[2]), float(e[3])
            is_boss = bool(e[4])
            sp = math.hypot(evx, evy)
            if sp > 750.0:
                evx *= 750.0 / sp
                evy *= 750.0 / sp
            threats.append((ex, ey, evx, evy, is_boss))
        threats.sort(key=lambda t: (t[0] - px) ** 2 + (t[1] - py) ** 2 - (150000.0 if t[4] else 0.0))
        threats = threats[:36]

        projs: List[Tuple[float, float, float, float]] = []
        for p in state.get("projectiles", []):
            if len(p) < 4:
                continue
            prx, pry, prvx, prvy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            sp = math.hypot(prvx, prvy)
            if sp > 1100.0:
                prvx *= 1100.0 / sp
                prvy *= 1100.0 / sp
            projs.append((prx, pry, prvx, prvy))
        projs.sort(key=lambda p: (p[0] - px) ** 2 + (p[1] - py) ** 2)
        projs = projs[:30]

        births: List[Tuple[float, float]] = [
            (float(b[0]), float(b[1])) for b in state.get("births", []) if len(b) >= 2
        ]

        # Fruits (healing)
        fruits = [
            (float(c[0]), float(c[1]))
            for c in state.get("consumables", [])
            if len(c) >= 3 and not c[2]
        ]

        # Safe gold selection: pick nearest coin that is NOT camped by an enemy/bullet
        safe_golds: List[Tuple[float, float, float]] = []
        for g in state.get("golds", []):
            if len(g) < 2:
                continue
            gx, gy = float(g[0]), float(g[1])
            d_p = math.hypot(gx - px, gy - py)
            if d_p > 760.0:
                continue
            # Check safety around coin
            danger_near = False
            for ex, ey, _, _, is_boss in threats:
                if math.hypot(gx - ex, gy - ey) < (150.0 if is_boss else 105.0):
                    danger_near = True
                    break
            if not danger_near:
                for prx, pry, _, _ in projs:
                    if math.hypot(gx - prx, gy - pry) < 100.0:
                        danger_near = True
                        break
            if not danger_near:
                safe_golds.append((d_p, gx, gy))
        safe_golds.sort(key=lambda t: t[0])

        # Determine primary objective (fruit when hurt > safe gold!)
        obj: Optional[Tuple[float, float, float, str]] = None
        if fruits and hp_ratio < 0.80:
            fruits.sort(key=lambda f: math.hypot(f[0] - px, f[1] - py))
            w = 4.5 if hp_ratio < 0.45 else 2.8
            obj = (fruits[0][0], fruits[0][1], w, "seek_fruit")
        elif safe_golds:
            _, gx, gy = safe_golds[0]
            obj = (gx, gy, 2.4, "pickup_gold")

        # Gentle orbital bias (much weaker than gold & dodging!)
        rcx, rcy = px - cx, py - cy
        r_dist = math.hypot(rcx, rcy)
        if r_dist > 1.0:
            orb_x, orb_y = (-rcy / r_dist) * self._orbit_sign, (rcx / r_dist) * self._orbit_sign
        else:
            orb_x, orb_y = 1.0, 0.0

        best_score = -1e18
        best_act = (0.0, 0.0)
        best_reason = "orbit"

        for dx, dy, name in _ACTIONS:
            score = 0.0
            reason = "orbit"

            # Mild inertia ONLY when no threat forces a dodge (tiny 6 pts vs 12000 bullet penalty!)
            score += (dx * self._last_action[0] + dy * self._last_action[1]) * 6.0

            # Gentle orbital flow
            score += (dx * orb_x + dy * orb_y) * 8.0

            # Tiny penalty for standing still when enemies exist
            if dx == 0.0 and dy == 0.0 and (threats or projs):
                score -= 10.0

            # Evaluate future positions across 4 time horizons
            for hi, t in enumerate(_HORIZONS):
                hw = (1.6, 1.25, 0.9, 0.55)[hi]
                fx = px + dx * speed * t
                fy = py + dy * speed * t

                # Arena wall margins
                pad = 115.0
                if fx < min_x + pad:
                    p = min_x + pad - fx
                    score -= hw * (18.0 * p + 0.1 * p * p)
                if fx > max_x - pad:
                    p = fx - (max_x - pad)
                    score -= hw * (18.0 * p + 0.1 * p * p)
                if fy < min_y + pad:
                    p = min_y + pad - fy
                    score -= hw * (18.0 * p + 0.1 * p * p)
                if fy > max_y - pad:
                    p = fy - (max_y - pad)
                    score -= hw * (18.0 * p + 0.1 * p * p)

                # Corner penalty
                for kcx, kcy in ((min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y)):
                    cd = math.hypot(fx - kcx, fy - kcy)
                    if cd < 310.0:
                        score -= hw * (310.0 - cd) * 1.8

                # Bullets (ABSOLUTE #1 PRIORITY — zero lag!)
                for prx, pry, prvx, prvy in projs:
                    ppx = prx + prvx * t
                    ppy = pry + prvy * t
                    d = math.hypot(fx - ppx, fy - ppy)
                    if d < 88.0:
                        score -= hw * 14000.0
                        reason = "dodge_bullet"
                    elif d < 185.0:
                        norm = (185.0 - d) / 185.0
                        score -= hw * norm * norm * 3200.0
                        if reason == "orbit":
                            reason = "dodge_bullet"

                # Enemies & Bosses
                for ex, ey, evx, evy, is_boss in threats:
                    pex = ex + evx * t
                    pey = ey + evy * t
                    d = math.hypot(fx - pex, fy - pey)
                    kill_r = 120.0 if is_boss else 78.0
                    danger_r = 280.0 if is_boss else 195.0
                    if d < kill_r:
                        score -= hw * (6500.0 if is_boss else 4200.0)
                        if reason != "dodge_bullet":
                            reason = "dodge_boss" if is_boss else "dodge_enemy"
                    elif d < danger_r:
                        norm = (danger_r - d) / danger_r
                        score -= hw * norm * norm * (1800.0 if is_boss else 900.0)

                # Red spawn X indicators
                for bx, by in births:
                    d = math.hypot(fx - bx, fy - by)
                    if d < 125.0:
                        norm = (125.0 - d) / 125.0
                        score -= hw * norm * norm * 1400.0
                        if reason == "orbit":
                            reason = "avoid_spawn"

            # Strong direct objective attraction (safe gold or healing fruit!)
            if obj is not None:
                ox, oy, ow, olabel = obj
                rx = px + dx * speed * 0.22
                ry = py + dy * speed * 0.22
                gain = (math.hypot(px - ox, py - oy) - math.hypot(rx - ox, ry - oy)) * ow
                score += gain
                if gain > 15.0 and reason == "orbit":
                    reason = olabel

            if score > best_score:
                best_score = score
                best_act = (dx, dy)
                best_reason = reason

        self._last_action = best_act
        return best_act[0], best_act[1], best_reason
