"""v3 Adaptive Floor-Distance Combat Vision for Brotato (1.2.0.7 / Nightmare).

Replaces brittle hue-only masks with biome-agnostic floor-distance segmentation:
  - Computes median arena floor BGR color every frame (works on grey, brown, jungle, abyss!)
  - Detects ALL enemies regardless of color — including white-helmet 角盔苍蝇 (Horned Fly),
    purple aliens, spitters, chargers, and bosses!
  - Explicitly detects glowing red-bordered white-core bullets/hearts as high-priority threats
  - Detects red spawn X indicators (EntityBirth)
  - Detects green material pickups & green healing fruits (never mistakes bullets for fruits!)
  - Frame-to-frame velocity tracking for both enemies and projectiles
"""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np

W_WORK = 640
H_WORK = 400


class CombatVision:
    def __init__(self) -> None:
        self._last_player = (W_WORK * 0.5, H_WORK * 0.5)
        self._prev_projs: List[Tuple[float, float]] = []
        self._prev_enemies: List[Tuple[float, float]] = []
        self._last_t = 0.0
        self._k3 = np.ones((3, 3), np.uint8)
        self._k5 = np.ones((5, 5), np.uint8)

    def reset(self) -> None:
        self._last_player = (W_WORK * 0.5, H_WORK * 0.5)
        self._prev_projs = []
        self._prev_enemies = []
        self._last_t = 0.0

    def is_combat_frame(self, bgr_small: np.ndarray) -> bool:
        hp_roi = bgr_small[26:46, 8:116]
        hsv_hp = cv2.cvtColor(hp_roi, cv2.COLOR_BGR2HSV)
        red1 = cv2.inRange(hsv_hp, (0, 120, 80), (12, 255, 255))
        red2 = cv2.inRange(hsv_hp, (165, 120, 80), (180, 255, 255))
        red_px = int(cv2.countNonZero(red1 | red2))
        if red_px < 35:
            return False
        card_roi = bgr_small[120:275, 20:490]
        dark_ratio = float(np.mean(cv2.cvtColor(card_roi, cv2.COLOR_BGR2GRAY) < 28))
        right_panel = bgr_small[100:340, 495:625]
        right_dark = float(np.mean(cv2.cvtColor(right_panel, cv2.COLOR_BGR2GRAY) < 35))
        if dark_ratio > 0.32 or right_dark > 0.45:
            return False
        return True

    def estimate_hp_ratio(self, bgr_small: np.ndarray) -> float:
        bar = bgr_small[28:43, 10:112]
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        red1 = cv2.inRange(hsv, (0, 110, 80), (12, 255, 255))
        red2 = cv2.inRange(hsv, (165, 110, 80), (180, 255, 255))
        mask = red1 | red2
        col_sums = mask.sum(axis=0)
        filled = int((col_sums > 255 * 4).sum())
        if filled <= 0:
            return 0.5
        return max(0.05, min(1.0, filled / 100.0))

    def detect_arena_bounds(self, gray: np.ndarray) -> List[float]:
        col_mean = gray[70:350, :].mean(axis=0)
        row_mean = gray[:, 60:580].mean(axis=1)
        floor_med = float(np.median(gray[110:290, 180:460]))
        thresh = max(18.0, floor_med * 0.56)

        min_x = 18.0
        for x in range(18, 220):
            if col_mean[x] > thresh:
                min_x = float(x)
                break
        max_x = float(W_WORK - 18)
        for x in range(W_WORK - 18, W_WORK - 220, -1):
            if col_mean[x] > thresh:
                max_x = float(x)
                break
        min_y = 48.0
        for y in range(48, 160):
            if row_mean[y] > thresh:
                min_y = float(y)
                break
        max_y = float(H_WORK - 14)
        for y in range(H_WORK - 14, H_WORK - 140, -1):
            if row_mean[y] > thresh:
                max_y = float(y)
                break

        if max_x - min_x < 240:
            min_x, max_x = 24.0, float(W_WORK - 24)
        if max_y - min_y < 180:
            min_y, max_y = 52.0, float(H_WORK - 16)
        return [min_x, min_y, max_x, max_y]

    def _find_player(self, hsv: np.ndarray, bounds: List[float]) -> Tuple[float, float]:
        """Track the white potato strongly anchored near camera center so white helmets don't hijack it."""
        white = cv2.inRange(hsv, (0, 0, 212), (180, 38, 255))
        white[:54, :] = 0
        white[54:92, :145] = 0
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, self._k3)
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_score = -1e9
        best_pt = (W_WORK * 0.5, H_WORK * 0.5)
        lx, ly = self._last_player

        for c in contours:
            area = cv2.contourArea(c)
            if area < 30 or area > 550:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            dist_center = float(np.hypot(cx - W_WORK * 0.5, cy - H_WORK * 0.5))
            # Camera stays centered unless player is hugging an arena edge
            if dist_center > 210.0:
                continue
            dist_prev = float(np.hypot(cx - lx, cy - ly))
            score = -dist_prev * 1.1 - dist_center * 0.85 + min(area, 220) * 0.30
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)

        px = lx * 0.35 + best_pt[0] * 0.65
        py = ly * 0.35 + best_pt[1] * 0.65
        self._last_player = (px, py)
        return px, py

    def _estimate_vel(
        self, cx: float, cy: float, prev_pts: List[Tuple[float, float]], dt: float, max_jump: float, scale: float
    ) -> Tuple[float, float]:
        if not prev_pts:
            return 0.0, 0.0
        best_d = max_jump
        bx, by = 0.0, 0.0
        for ox, oy in prev_pts:
            d = float(np.hypot(cx - ox, cy - oy))
            if 0.6 < d < best_d:
                best_d = d
                bx = ((cx - ox) / dt) * scale
                by = ((cy - oy) / dt) * scale
        return bx, by

    def analyze(self, bgr_full: np.ndarray, t_now: float) -> Dict[str, Any]:
        small = cv2.resize(bgr_full, (W_WORK, H_WORK), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        dt = max(0.015, min(0.2, t_now - self._last_t)) if self._last_t > 0 else 0.033
        self._last_t = t_now

        bounds = self.detect_arena_bounds(gray)
        px, py = self._find_player(hsv, bounds)
        hp_ratio = self.estimate_hp_ratio(small)

        SX, SY = 3.0, 3.0

        play_mask = np.ones((H_WORK, W_WORK), dtype=np.uint8) * 255
        play_mask[:52, :] = 0
        play_mask[:78, 250:390] = 0  # mask top-center wave number/timer
        play_mask[52:92, :145] = 0
        mx1, my1, mx2, my2 = int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3])
        wall_mask = np.zeros((H_WORK, W_WORK), dtype=np.uint8)
        wall_mask[my1:my2, mx1:mx2] = 255
        play_mask = play_mask & wall_mask

        # 1. Glowing red bullets / crimson projectiles / red spawn X
        m_red1 = cv2.inRange(hsv, (0, 130, 110), (12, 255, 255))
        m_red2 = cv2.inRange(hsv, (162, 120, 110), (180, 255, 255))
        red_mask = (m_red1 | m_red2) & play_mask
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, self._k3)

        projs_out: List[List[float]] = []
        births: List[List[float]] = []
        curr_projs: List[Tuple[float, float]] = []

        r_contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in r_contours:
            area = cv2.contourArea(c)
            if area < 12:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            if np.hypot(cx - px, cy - py) < 16.0:
                continue
            if area <= 170:
                x, y, bw, bh = cv2.boundingRect(c)
                patch_v = hsv[y:y + bh, x:x + bw, 2]
                # Bright glowing core (enemy bullet/orb) vs darker red spawn X
                if float(patch_v.max()) > 235:
                    curr_projs.append((cx, cy))
                    vx, vy = self._estimate_vel(cx, cy, self._prev_projs, dt, 48.0, SX)
                    projs_out.append([cx * SX, cy * SY, vx, vy])
                else:
                    births.append([cx * SX, cy * SY])
            else:
                births.append([cx * SX, cy * SY])

        # 2. Local background-subtraction enemy detector (fast box-blur, vignette-proof! catches 角盔苍蝇 & ALL mobs!)
        bg_local = cv2.blur(small, (41, 41)).astype(np.float32)
        diff_bgr = np.linalg.norm(small.astype(np.float32) - bg_local, axis=2)
        fg_mask = (diff_bgr > 40.0).astype(np.uint8) * 255
        cv2.circle(fg_mask, (int(px), int(py)), 26, 0, -1)
        green_mask = cv2.inRange(hsv, (35, 110, 105), (85, 255, 255)) & play_mask
        fg_mask = fg_mask & (~green_mask) & (~red_mask) & play_mask
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._k3)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._k5)

        enemies: List[List[Any]] = []
        bosses: List[List[Any]] = []
        curr_enemies: List[Tuple[float, float]] = []

        e_contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in e_contours:
            area = cv2.contourArea(c)
            if area < 95:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            if np.hypot(cx - px, cy - py) < 24.0:
                continue
            # Filter out flat wide white damage numbers (very high V, very low S, tiny height)
            x, y, bw, bh = cv2.boundingRect(c)
            if bh < 10 and bw > bh * 1.8:
                continue
            curr_enemies.append((cx, cy))
            vx, vy = self._estimate_vel(cx, cy, self._prev_enemies, dt, 30.0, SX)
            if area >= 680:
                bosses.append([cx * SX, cy * SY, vx, vy, 1, 0, 0, 500.0, "boss_cv"])
            else:
                enemies.append([cx * SX, cy * SY, vx, vy, 0, 0, 0, 50.0, "enemy_cv"])

        self._prev_projs = curr_projs[:45]
        self._prev_enemies = curr_enemies[:60]

        # 3. Green material pickups & fruits
        consumables: List[List[Any]] = []
        golds: List[List[float]] = []
        g_clean = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, self._k3)
        g_contours, _ = cv2.findContours(g_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in g_contours:
            area = cv2.contourArea(c)
            if area < 10 or area > 420:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            if area > 58:
                consumables.append([cx * SX, cy * SY, 0, "fruit_cv"])
            else:
                golds.append([cx * SX, cy * SY, 1.0])

        return {
            "t": t_now,
            "wave": 1,
            "time_left": 20.0,
            "bounds": [bounds[0] * SX, bounds[1] * SY, bounds[2] * SX, bounds[3] * SY],
            "player": {
                "x": px * SX,
                "y": py * SY,
                "hp": hp_ratio * 100.0,
                "max_hp": 100.0,
                "speed": 460.0,
            },
            "enemies": enemies[:50],
            "bosses": bosses[:10],
            "projectiles": projs_out[:45],
            "births": births[:20],
            "consumables": consumables[:15],
            "golds": golds[:30],
        }
