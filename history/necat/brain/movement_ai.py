"""Nightmare-grade real-time combat movement engine using multi-horizon directional sampling.

Instead of naive potential-field vector summing (which cancels out between enemies and traps
the player in corners), this engine evaluates 33 candidate movement vectors (32 compass angles +
standstill) across three future horizons (0.09s, 0.21s, 0.36s), combining:
  - Swept-circle projectile trajectory prediction & perpendicular dodging
  - Velocity-predicted enemy collision avoidance (extra safety for Bosses/Elites/Chargers)
  - Red spawn indicator (EntityBirth) avoidance
  - Arena boundary margin & corner-escape pressure
  - Smooth orbital kiting flow (clockwise/counter-clockwise around crowd centroid)
  - HP-adaptive healing fruit & item crate magnetizing
  - Safe material (gold) vacuuming with end-of-wave sweep
  - Smooth temporal hysteresis so movement looks decisive and human-impossible
"""
import math
from typing import Any, Dict, List, Optional, Tuple


_NUM_ANGLES = 32
_CANDIDATES: List[Tuple[float, float]] = [(0.0, 0.0)] + [
    (math.cos(2.0 * math.pi * i / _NUM_ANGLES), math.sin(2.0 * math.pi * i / _NUM_ANGLES))
    for i in range(_NUM_ANGLES)
]
_HORIZONS = (0.09, 0.21, 0.36)


class MovementAI:
    def __init__(self) -> None:
        self._last_dir: Tuple[float, float] = (1.0, 0.0)
        self._orbit_sign: float = 1.0
        self._orbit_flip_timer: float = 0.0
        self._last_t: float = 0.0
        self._last_reason: str = "init"
        self.debug_info: Dict[str, Any] = {}

    def reset(self) -> None:
        self._last_dir = (1.0, 0.0)
        self._orbit_sign = 1.0
        self._orbit_flip_timer = 0.0
        self._last_t = 0.0
        self._last_reason = "reset"

    def compute(self, state: Dict[str, Any]) -> Tuple[float, float, str]:
        player = state.get("player")
        if not player:
            return 0.0, 0.0, "no_player"

        px = float(player["x"])
        py = float(player["y"])
        hp = float(player["hp"])
        max_hp = max(1.0, float(player["max_hp"]))
        hp_ratio = hp / max_hp
        base_speed = max(220.0, float(player.get("speed", 450.0)))
        t_now = float(state.get("t", 0.0))
        dt = max(0.01, min(0.2, t_now - self._last_t)) if self._last_t > 0.0 else 0.033
        self._last_t = t_now

        bounds = state.get("bounds", [0.0, 0.0, 1920.0, 1080.0])
        min_x, min_y, max_x, max_y = (float(b) for b in bounds)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        time_left = float(state.get("time_left", 20.0))
        wave = int(state.get("wave", 1))

        # Parse threats
        # Enemy tuple: [x, y, vx, vy, is_boss, is_loot, charmed, hp, enemy_id]
        enemies_raw = state.get("enemies", []) + state.get("bosses", [])
        threats: List[Tuple[float, float, float, float, bool]] = []
        loot_targets: List[Tuple[float, float]] = []
        crowd_x, crowd_y, crowd_w = 0.0, 0.0, 0.0

        for e in enemies_raw:
            if len(e) < 7:
                continue
            ex, ey, evx, evy = float(e[0]), float(e[1]), float(e[2]), float(e[3])
            is_boss = bool(e[4])
            is_loot = bool(e[5])
            charmed = bool(e[6])
            if charmed:
                continue
            if is_loot:
                loot_targets.append((ex, ey))
                continue
            # Clamp extreme velocity spikes (teleport/spawn glitches)
            spd_sq = evx * evx + evy * evy
            if spd_sq > 900.0 * 900.0:
                scale = 900.0 / math.sqrt(spd_sq)
                evx *= scale
                evy *= scale
            threats.append((ex, ey, evx, evy, is_boss))
            d_sq = (ex - px) ** 2 + (ey - py) ** 2
            if d_sq < 650.0 * 650.0:
                w = 3.0 if is_boss else 1.0
                crowd_x += ex * w
                crowd_y += ey * w
                crowd_w += w

        # Pre-filter nearest threats for ultra-fast 30–60Hz execution
        threats.sort(key=lambda th: (th[0] - px) ** 2 + (th[1] - py) ** 2 - (120000.0 if th[4] else 0.0))
        threats = threats[:48]

        # Projectiles: [x, y, vx, vy]
        projs_raw = state.get("projectiles", [])
        projs: List[Tuple[float, float, float, float]] = []
        for pr in projs_raw:
            if len(pr) < 4:
                continue
            prx, pry, prvx, prvy = float(pr[0]), float(pr[1]), float(pr[2]), float(pr[3])
            if (prx - px) ** 2 + (pry - py) ** 2 < 650.0 * 650.0:
                projs.append((prx, pry, prvx, prvy))
        projs.sort(key=lambda p: (p[0] - px) ** 2 + (p[1] - py) ** 2)
        projs = projs[:40]

        # Red spawn X indicators: [x, y]
        births: List[Tuple[float, float]] = [
            (float(b[0]), float(b[1])) for b in state.get("births", []) if len(b) >= 2
        ]

        # Consumables: [x, y, is_crate, id]
        crates: List[Tuple[float, float]] = []
        fruits: List[Tuple[float, float]] = []
        for c in state.get("consumables", []):
            if len(c) < 3:
                continue
            if c[2]:
                crates.append((float(c[0]), float(c[1])))
            else:
                fruits.append((float(c[0]), float(c[1])))

        # Materials / Gold: [x, y, value]
        golds: List[Tuple[float, float, float]] = [
            (float(g[0]), float(g[1]), float(g[2]) if len(g) > 2 else 1.0)
            for g in state.get("golds", []) if len(g) >= 2
        ]

        # Determine orbital kiting direction & flip when pinned near walls
        self._orbit_flip_timer = max(0.0, self._orbit_flip_timer - dt)
        wall_margin = 165.0
        near_wall = (
            px < min_x + wall_margin or px > max_x - wall_margin
            or py < min_y + wall_margin or py > max_y - wall_margin
        )
        if near_wall and self._orbit_flip_timer <= 0.0:
            # Flip orbit direction if it points toward a corner
            rx, ry = px - cx, py - cy
            tx, ty = -ry * self._orbit_sign, rx * self._orbit_sign
            nx, ny = px + tx * 0.25, py + ty * 0.25
            if nx < min_x + 120 or nx > max_x - 120 or ny < min_y + 120 or ny > max_y - 120:
                self._orbit_sign *= -1.0
                self._orbit_flip_timer = 1.2

        # Desired orbit tangent vector around center (keeps flow wide & open on Nightmare)
        rcx, rcy = px - cx, py - cy
        r_dist = math.hypot(rcx, rcy)
        if r_dist > 1.0:
            orb_x = (-rcy / r_dist) * self._orbit_sign
            orb_y = (rcx / r_dist) * self._orbit_sign
        else:
            orb_x, orb_y = 1.0, 0.0

        # Pick best primary objective
        obj_target: Optional[Tuple[float, float, float, str]] = None
        if crates:
            crates.sort(key=lambda c: (c[0] - px) ** 2 + (c[1] - py) ** 2)
            obj_target = (crates[0][0], crates[0][1], 140.0, "crate")
        elif fruits and hp_ratio < 0.85:
            fruits.sort(key=lambda f: (f[0] - px) ** 2 + (f[1] - py) ** 2)
            urgency = 320.0 if hp_ratio < 0.45 else (200.0 if hp_ratio < 0.65 else 95.0)
            obj_target = (fruits[0][0], fruits[0][1], urgency, "fruit")
        elif loot_targets:
            loot_targets.sort(key=lambda lt: (lt[0] - px) ** 2 + (lt[1] - py) ** 2)
            if (loot_targets[0][0] - px) ** 2 + (loot_targets[0][1] - py) ** 2 < 520.0 ** 2:
                obj_target = (loot_targets[0][0], loot_targets[0][1], 75.0, "loot_alien")

        # Determine wave-end material sweep boost
        gold_boost = 1.8 if time_left < 3.5 else (1.2 if len(threats) < 6 else 1.0)

        # Evaluate every candidate direction
        best_score = -1e18
        best_dir = (0.0, 0.0)
        best_reason = "orbit"
        nearest_enemy_dist = 9999.0
        nearest_proj_dist = 9999.0

        if threats:
            nearest_enemy_dist = math.hypot(threats[0][0] - px, threats[0][1] - py)
        if projs:
            nearest_proj_dist = math.hypot(projs[0][0] - px, projs[0][1] - py)

        # Safety scaling increases on higher waves / low HP
        safety_mult = 1.0 + (0.45 if hp_ratio < 0.5 else 0.0) + min(0.35, wave * 0.015)

        for dx, dy in _CANDIDATES:
            score = 0.0
            hit_reason = "orbit"

            # Mild penalty for standing completely still on Nightmare
            if dx == 0.0 and dy == 0.0:
                score -= 24.0

            # Temporal smoothness (prevents jitter/oscillation)
            dot_prev = dx * self._last_dir[0] + dy * self._last_dir[1]
            score += dot_prev * 26.0

            # Orbital kiting flow
            score += (dx * orb_x + dy * orb_y) * 28.0

            # Multi-horizon collision & proximity evaluation
            for hi, t in enumerate(_HORIZONS):
                hw = (1.35, 1.0, 0.65)[hi]
                fx = px + dx * base_speed * t
                fy = py + dy * base_speed * t

                # Arena walls (hard penalty for entering wall zone / corners!)
                wall_pad = 95.0
                if fx < min_x + wall_pad:
                    pen = (min_x + wall_pad - fx)
                    score -= hw * (12.0 * pen + 0.08 * pen * pen)
                if fx > max_x - wall_pad:
                    pen = (fx - (max_x - wall_pad))
                    score -= hw * (12.0 * pen + 0.08 * pen * pen)
                if fy < min_y + wall_pad:
                    pen = (min_y + wall_pad - fy)
                    score -= hw * (12.0 * pen + 0.08 * pen * pen)
                if fy > max_y - wall_pad:
                    pen = (fy - (max_y - wall_pad))
                    score -= hw * (12.0 * pen + 0.08 * pen * pen)

                # Corner penalty (never get trapped!)
                for corner_x, corner_y in ((min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y)):
                    cd = math.hypot(fx - corner_x, fy - corner_y)
                    if cd < 290.0:
                        score -= hw * (290.0 - cd) * 1.4

                # Slight pull away from wall edge back toward open ring (~42% radius)
                if r_dist > 0.72 * min(max_x - cx, max_y - cy):
                    dc = math.hypot(fx - cx, fy - cy)
                    score -= hw * max(0.0, dc - r_dist) * 0.65

                # Enemies
                for ex, ey, evx, evy, is_boss in threats:
                    pex = ex + evx * t
                    pey = ey + evy * t
                    d = math.hypot(fx - pex, fy - pey)
                    danger_r = 250.0 if is_boss else 175.0
                    kill_r = 95.0 if is_boss else 58.0
                    if d < kill_r:
                        score -= hw * safety_mult * (4200.0 if is_boss else 2800.0)
                        hit_reason = "dodge_boss" if is_boss else "dodge_enemy"
                    elif d < danger_r:
                        norm = (danger_r - d) / danger_r
                        score -= hw * safety_mult * (norm * norm * (1650.0 if is_boss else 780.0))
                        if norm > 0.45 and hit_reason == "orbit":
                            hit_reason = "kite_boss" if is_boss else "kite_enemy"

                # Projectiles (ultra-high priority on Nightmare!)
                for prx, pry, prvx, prvy in projs:
                    ppx = prx + prvx * t
                    ppy = pry + prvy * t
                    d = math.hypot(fx - ppx, fy - ppy)
                    if d < 56.0:
                        score -= hw * safety_mult * 5600.0
                        hit_reason = "dodge_bullet"
                    elif d < 125.0:
                        norm = (125.0 - d) / 125.0
                        score -= hw * safety_mult * (norm * norm * 1650.0)
                        if hit_reason == "orbit":
                            hit_reason = "dodge_bullet"

                # Red spawn X indicators
                for bx, by in births:
                    d = math.hypot(fx - bx, fy - by)
                    if d < 115.0:
                        norm = (115.0 - d) / 115.0
                        score -= hw * safety_mult * (norm * norm * 900.0)
                        if hit_reason == "orbit":
                            hit_reason = "avoid_spawn"

            # Rewards at first horizon (smooth attraction toward objectives & gold)
            rx = px + dx * base_speed * 0.20
            ry = py + dy * base_speed * 0.20

            if obj_target is not None:
                ox, oy, ow, olabel = obj_target
                d_now = math.hypot(px - ox, py - oy)
                d_next = math.hypot(rx - ox, ry - oy)
                score += (d_now - d_next) * (ow / 100.0) * 1.4
                if hit_reason == "orbit" and d_next < d_now:
                    hit_reason = f"seek_{olabel}"

            # Gold / materials
            best_g_bonus = 0.0
            for gx, gy, gval in golds:
                d_now = math.hypot(px - gx, py - gy)
                if d_now < 480.0:
                    d_next = math.hypot(rx - gx, ry - gy)
                    gain = (d_now - d_next) * (0.45 + 0.12 * min(gval, 5.0)) * gold_boost
                    gain *= max(0.25, 1.0 - d_now / 520.0)
                    if gain > best_g_bonus:
                        best_g_bonus = gain
            score += best_g_bonus
            if best_g_bonus > 22.0 and hit_reason == "orbit":
                hit_reason = "pickup_gold"

            if score > best_score:
                best_score = score
                best_dir = (dx, dy)
                best_reason = hit_reason

        # Smooth blend to eliminate sharp frame-to-frame micro-twitching
        alpha = 0.62 if best_reason.startswith("dodge_") else 0.42
        bx = self._last_dir[0] * (1.0 - alpha) + best_dir[0] * alpha
        by = self._last_dir[1] * (1.0 - alpha) + best_dir[1] * alpha
        mag = math.hypot(bx, by)
        if mag > 0.05:
            bx /= mag
            by /= mag
        else:
            bx, by = best_dir

        self._last_dir = (bx, by)
        self._last_reason = best_reason
        self.debug_info = {
            "reason": best_reason,
            "threats": len(threats),
            "projs": len(projs),
            "births": len(births),
            "nearest_enemy": round(nearest_enemy_dist, 1),
            "nearest_proj": round(nearest_proj_dist, 1),
            "hp_ratio": round(hp_ratio, 3),
            "dir": [round(bx, 2), round(by, 2)],
        }
        return bx, by, best_reason
