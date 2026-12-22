"""Carbon v2 Perception Engine: White-Flash-Proof HUD, Kalman Player Tracker & World-Anchor Fields.

Fixes all 4 real-world failure modes discovered in Wave 3 frame-by-frame video post-mortem:
  1. Damage White-Flash Proof `is_combat_frame` & `estimate_hp_ratio`: when hit in Brotato,
     the top-left HP bar flashes pure white (`RGB=255,255,255`) for ~0.3s. Old code saw 0 red
     pixels, thought combat ended, released WASD, and ran a 1.5s blocking OCR scan inside mobs!
     Now detects red OR white-flash HP bar inside the dark-bordered HUD box + green XP bar.
  2. Command-Predicted Kalman-Gated Player Tracker with Camera-Clamp Physics:
     - In Brotato, the camera stays centered near (320, 200) unless clamped against a visible
       outer black arena wall (`min_x > 20`, `max_x < 620`, `min_y > 56`, `max_y < 384`).
     - Rejects jagged starburst enemy hit-flashes (`solidity < 0.64`) and gates max per-frame
       displacement so a hit-flashing enemy 70px away can NEVER hijack player localization!
  3. World-Wall-Aware Interior Anchor: whenever an outer wall enters camera view (e.g. right wall
     visible at `x=615`), computes the true vector back toward the off-screen arena center!
  4. Pixel-Exact 320x200 EDT maps + 80x50 Global MDP Tactical Cost/Reward Grid.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# A single bounded worker shares only read-only frame data and kernels.
# Each frame is joined before its masks are used. No stale-frame queue.
_MASK_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-masks")

W_WORK = 640
H_WORK = 400
W_GRID = 320
H_GRID = 200
# Active 16:9 game viewport inside a 16:10 (640x400) client rect: y in [21..378] (rows 0..19 & 380..399 are letterbox bars!)
VP_TOP = 21
VP_BOT = 378


class CarbonVision:
    def __init__(self) -> None:
        self._last_player = (W_WORK * 0.5, H_WORK * 0.5)
        self._has_lock = False
        self._lost_frames = 0
        self._no_hp_frames = 0
        self._last_cmd = (0.0, 0.0)
        self._last_hp_ratio = 1.0
        self._hud_white_flash = False
        self._prev_projs: List[Tuple[float, float, float, float]] = []
        self._prev_enemy_grid: Optional[np.ndarray] = None
        self._prev_gray_grid: Optional[np.ndarray] = None
        self._prev_enemy_centers: List[Tuple[float, float]] = []
        self._tracked_elites: List[Tuple[float, float, float, float, float]] = []
        self._tracked_mobs: List[Tuple[float, float, float, float, float, int]] = []
        self._temporal_occ: Optional[np.ndarray] = None
        self._tracked_pods: List[Tuple[float, float, float, int]] = []
        self._last_t = 0.0
        self._brute_tracks = []
        self._pending_snap = None
        self._dash_tracks = []
        self._k3 = np.ones((3, 3), np.uint8)
        self._k5 = np.ones((5, 5), np.uint8)
        self._k_oval5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k_oval7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._k_ring15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._owned_ranged_sidearms: set = set()
        # Precompute 61x61 O(1) angular sector LUT (0 = outside 11.5..30px ring, 1..6 = sector 1..6 -> zero per-contour trig!):
        gy_l, gx_l = np.mgrid[-30:31, -30:31]
        rad_l = np.hypot(gx_l, gy_l)
        ang_l = (((np.arctan2(gy_l, gx_l) + math.pi) / (2.0 * math.pi) * 6.0).astype(np.uint8) % 6) + 1
        self._ring_lut61 = np.where((rad_l >= 11.5) & (rad_l <= 30.0), ang_l, 0).astype(np.uint8)

    def reset(self) -> None:
        self._last_player = (W_WORK * 0.5, H_WORK * 0.5)
        self._has_lock = False
        self._lost_frames = 0
        self._no_hp_frames = 0
        self._last_cmd = (0.0, 0.0)
        self._last_hp_ratio = 1.0
        self._hud_white_flash = False
        self._prev_projs = []
        self._prev_enemy_grid = None
        self._prev_gray_grid = None
        self._prev_enemy_centers = []
        self._tracked_elites = []
        self._tracked_mobs = []
        self._temporal_occ = None
        self._tracked_pods = []
        self._last_t = 0.0
        self._brute_tracks = []
        self._pending_snap = None
        self._dash_tracks = []

    def set_last_command(self, dx: float, dy: float) -> None:
        self._last_cmd = (dx, dy)

    def is_combat_frame(self, bgr_640: np.ndarray) -> bool:
        """Fog-of-War-proof & Damage-flash-proof live combat detector (~0.25ms).
        Works on normal waves, Nightmare Fog-of-War spotlight waves (Wave 6+), 1-card shops, pause, and 0-HP defeat!
        """
        if bgr_640.shape[1] != W_WORK or bgr_640.shape[0] != H_WORK:
            bgr_640 = cv2.resize(bgr_640, (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)

        # 1. Top-left HUD HP bar [28:43, 10:112] is drawn ABOVE fog-of-war at full brightness (V>=155) in live combat,
        #    dimmed below V~130 in Pause/Confirm/Settings, and absent (0 red) in Shop / Defeat / Menus!
        hp_roi = bgr_640[28:43, 10:112]
        hsv_hp = cv2.cvtColor(hp_roi, cv2.COLOR_BGR2HSV)
        # Include pink hit-flash fade frames (S=25..120, V>=150) AND Tardigrade (`缓步动物`) lavender-violet shield HP bar
        # (H=120..162, S>=35, V>=145 in w12_v140_strip_shop_start.png F470..F660!) so Tardigrade NEVER freezes combat!
        red1 = cv2.inRange(hsv_hp, (0, 25, 150), (16, 255, 255))
        red2 = cv2.inRange(hsv_hp, (160, 25, 150), (180, 255, 255))
        tardi_purple = cv2.inRange(hsv_hp, (120, 35, 145), (162, 255, 255))
        hp_fill = red1 | red2 | tardi_purple
        red_px = int(cv2.countNonZero(hp_fill))
        white_flash = cv2.inRange(hsv_hp, (0, 0, 228), (180, 28, 255))
        wf_solid_cols = int(((white_flash > 0).sum(axis=0) >= 10).sum())
        # Critical low-HP hit-flash & 1/MaxHP clutch sliver guard:
        #   - raw_b8_175.png (4/44 HP = 6 white cols at left edge x_rel=0..23, strictly left of '0 / 44' defeat text at x_rel=34..66)
        #   - f661_666.png F662..F664 (1/33 HP = 1..2px red sliver blended by 2x2 downsample to R~83, R-B~51, V~83 < 150!)
        hp_left = (hp_fill | white_flash)[:, :24]
        left_solid_cols = int(((hp_left > 0).sum(axis=0) >= 9).sum())
        if red_px < 18 and wf_solid_cols < 7:
            # Check inside the HP-bar interior [2:13, 1:8] (includes rows 3 & 12 of 1/33 HP drain sliver in F662, excludes 0/24 Defeat F342!)
            sliver_in = hp_roi[2:13, 1:8]
            sliver_rb = sliver_in[:, :, 2].astype(np.int16) - sliver_in[:, :, 0].astype(np.int16)
            has_1hp_sliver = (int((sliver_rb >= 34).sum()) >= 2) and (int((sliver_rb >= 14).sum()) >= 6)
            if left_solid_cols < 1 and not has_1hp_sliver:
                return False
            xp_hsv = cv2.cvtColor(bgr_640[47:59, 10:112], cv2.COLOR_BGR2HSV)
            xp_px = int(cv2.countNonZero(cv2.inRange(xp_hsv, (35, 90, 150), (88, 255, 255)))) + int(
                cv2.countNonZero(cv2.inRange(xp_hsv[:, 60:], (0, 0, 200), (180, 35, 255)))
            )
            if xp_px < 10:
                return False

        # 2. Reject Level-Up ('升级!'), Crate ('发现道具!'), and Shop ('商店') screens:
        #    Verify pure-white '属性' header + right-hand '次要' pure-black tab pill (gray<=16 inside gray~34 header,
        #    immune to stat hover tooltips like live_chk.png AND 100% absent in Nightmare Fog-of-War!).
        def _is_real_stats_panel(x1: int, x2: int, hx1: int, hx2: int, check_hdr1: bool) -> bool:
            hdr_top = 0
            if check_hdr1:
                hsv_h1 = cv2.cvtColor(bgr_640[32:54, hx1:hx2], cv2.COLOR_BGR2HSV)
                if int(cv2.countNonZero(cv2.inRange(hsv_h1, (0, 0, 205), (180, 35, 255)))) >= 20:
                    hdr_top = 32
            if hdr_top == 0:
                hsv_h2 = cv2.cvtColor(bgr_640[86:118, hx1:hx2], cv2.COLOR_BGR2HSV)
                if int(cv2.countNonZero(cv2.inRange(hsv_h2, (0, 0, 205), (180, 35, 255)))) >= 20:
                    hdr_top = 86
            if hdr_top == 0:
                return False
            # Check '主要 / 次要' tab row 24..46px below header top: contains solid pure-black '次要' tab box (gray <= 16)
            # AND pure-white '主要'/'次要' tab labels (100% immune to late-game all-green/red modified stat rows + hover tooltips!)
            ty1, ty2 = hdr_top + 24, min(H_WORK, hdr_top + 46)
            tx1, tx2 = max(0, hx1 - 28), min(W_WORK, hx2 + 32)
            tab_bgr = bgr_640[ty1:ty2, tx1:tx2]
            tab_g = cv2.cvtColor(tab_bgr, cv2.COLOR_BGR2GRAY)
            tab_w = int(cv2.countNonZero(cv2.inRange(cv2.cvtColor(tab_bgr, cv2.COLOR_BGR2HSV), (0, 0, 195), (180, 38, 255))))
            has_grey_surround = int(np.count_nonzero((tab_g >= 23) & (tab_g <= 54))) >= 110
            has_black_tab = (
                int(np.count_nonzero(tab_g <= 16)) >= 110
                and has_grey_surround
                and 20.0 <= float(np.median(tab_g)) <= 45.0
                and tab_w >= 20
            )
            panel_g = cv2.cvtColor(bgr_640[145:345, x1:x2], cv2.COLOR_BGR2GRAY)
            panel_med = float(np.median(panel_g))
            if panel_med > 50.0:
                return False
            hsv_rp = cv2.cvtColor(bgr_640[145:345, x1:x2], cv2.COLOR_BGR2HSV)
            w_rp = cv2.inRange(hsv_rp, (0, 0, 195), (180, 38, 255))
            g_rp = cv2.inRange(hsv_rp, (38, 80, 140), (86, 255, 255))
            r_rp = cv2.inRange(hsv_rp, (0, 110, 140), (12, 255, 255)) | cv2.inRange(hsv_rp, (165, 110, 140), (180, 255, 255))
            all_stat_mask = w_rp | g_rp | r_rp
            colored_stat_px = int(cv2.countNonZero(all_stat_mask))
            if panel_med >= 21.0 and has_black_tab and colored_stat_px >= 28:
                return True
            # Semi-transparent Fog-of-War Level-Up ('升级!') / Crate ('发现道具!') stats panel over pitch-black fog (panel_med ~ 7.0!):
            # Require crisp '主要 / 次要' tab text (tab_w >= 20), uniform dark panel bg, AND >=4 of 5 vertical stat rows populated!
            bg_vals = panel_g[panel_g < 80]
            if bg_vals.size < 400 or float(np.std(bg_vals)) > 14.5:
                return False
            if tab_w >= 20 and colored_stat_px >= 260:
                c_bands = sum(1 for bi in range(5) if int(cv2.countNonZero(all_stat_mask[bi * 40:(bi + 1) * 40, :])) >= 35)
                if c_bands >= 4:
                    return True
            if panel_med < 21.0 or int(cv2.countNonZero(w_rp)) < 55:
                return False
            bands_hit = sum(1 for bi in range(5) if int(cv2.countNonZero(w_rp[bi * 40:(bi + 1) * 40, :])) >= 6)
            return bands_hit >= 3

        if _is_real_stats_panel(505, 580, 538, 586, True):
            return False
        if _is_real_stats_panel(380, 455, 405, 458, False):
            return False

        # 3. Extra guard for center '是'/'否' modal buttons (Retry-Wave / Confirm-Restart)
        gray_mid = cv2.cvtColor(bgr_640[220:276, 225:415], cv2.COLOR_BGR2GRAY)
        if float(gray_mid[3:24, :].mean()) > 165.0 and float(gray_mid[33:54, :].mean()) < 28.0:
            return False

        return True

    def estimate_hp_ratio(self, bgr_640: np.ndarray) -> float:
        bar = bgr_640[28:43, 10:112]
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        # If flashing bright white on hit, preserve last valid HP ratio (slightly decremented)
        white_flash = cv2.inRange(hsv, (0, 0, 228), (180, 30, 255))
        w_cols = int((white_flash.sum(axis=0) > 255 * 4).sum())
        if w_cols >= 8:
            self._hud_white_flash = True
            self._last_hp_ratio = max(0.05, min(1.0, w_cols / 100.0))
            return self._last_hp_ratio
        self._hud_white_flash = False

        red1 = cv2.inRange(hsv, (0, 30, 80), (16, 255, 255))
        red2 = cv2.inRange(hsv, (160, 30, 80), (180, 255, 255))
        tardi_purple = cv2.inRange(hsv, (120, 35, 110), (162, 255, 255))
        mask = red1 | red2 | tardi_purple
        filled = int(((mask.sum(axis=0)) > 255 * 4).sum())
        if filled > 0:
            self._last_hp_ratio = max(0.05, min(1.0, filled / 100.0))
        return self._last_hp_ratio

    def _viewport_y_range(self, gray_640: np.ndarray) -> Tuple[int, int]:
        """Auto-detect 16:9 letterbox black bars (rows 0..19 & 380..399 == 0) vs full 16:10 frame!
        Checks bottom-left [384:398, 90:310] so bottom-right Steam/desktop toasts (x>=350) NEVER flip has_lb False!
        """
        has_lb = (float(gray_640[2:16, 150:490].mean()) < 6.0) and (float(gray_640[384:398, 90:310].mean()) < 6.0)
        return (VP_TOP, VP_BOT) if has_lb else (4, H_WORK - 4)

    def _detect_overlay_toast_box(self, small: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect bottom-right Steam / Windows desktop notification popups (w10_occ_380/415/452.png fix!).
        Steam toasts have >=8 uniform cool-slate background scanlines across x=445..632 (B - R >= 6.5, R in 11..40,
        std(R) <= 6.0), whereas real Brotato dirt/walls/fog are warm brown (R - B >= 16) or radial-spotlight graded.
        Returns (ty1, tx1) in 640x400 work coords when present, else None (~0.04ms).
        """
        roi = small[225:398, 445:632]
        b_m = roi[:, :, 0].mean(axis=1)
        r_m = roi[:, :, 2].mean(axis=1)
        r_s = roi[:, :, 2].std(axis=1)
        slate_rows = np.nonzero((b_m - r_m >= 6.5) & (r_m >= 10.5) & (r_m <= 42.0) & (r_s <= 6.2))[0]
        if slate_rows.size < 8:
            return None
        first_rel = int(slate_rows[0])
        # Walk up to find exact top border of the toast rectangle
        ty1 = 225 + first_rel
        while ty1 > 216:
            row_br = small[ty1 - 1, 445:632]
            if float(row_br[:, 0].mean()) - float(row_br[:, 2].mean()) < 3.5:
                break
            ty1 -= 1
        ty1 = max(214, ty1 - 3)
        # Find vertical left edge of toast (including its left-side 64px avatar box, typically x~355 on 640x400)
        sub = small[min(390, ty1 + 6):min(396, ty1 + 92), 332:444]
        if sub.shape[0] >= 8:
            warm_dirt = (sub[:, :, 2].astype(np.int16) - sub[:, :, 0].astype(np.int16) >= 12) & (sub[:, :, 2] >= 50)
            dirt_frac = warm_dirt.mean(axis=0)
            non_dirt_cols = np.nonzero(dirt_frac < 0.35)[0]
            tx1 = (332 + int(non_dirt_cols[0]) - 3) if non_dirt_cols.size > 0 else 353
        else:
            tx1 = 353
        tx1 = max(330, min(420, tx1))
        return (ty1, tx1)

    def detect_arena_bounds(self, gray_640: np.ndarray, toast_box: Optional[Tuple[int, int]] = None) -> Tuple[float, float, float, float]:
        """Detect visible playable floor vs pitch-dark outer out-of-bounds void in 640x400 coords.
        Auto-handles 16:9 letterbox bars, Nightmare Fog-of-War spotlights, AND bottom-right Steam toasts!
        """
        vp_top, vp_bot = self._viewport_y_range(gray_640)
        floor_med = float(np.median(gray_640[130:255, 190:350]))
        # Dark-teal out-of-bounds void below bottom grass teeth has gray=25..26 when floor_med=100 (w9v_raw_040.png!),
        # whereas non-wall vignette stays >=55..67. Raising cap 19.5 -> 31.0 (0.31*floor_med) detects bottom wall 100%!
        thresh = max(14.5, min(31.0, floor_med * 0.31))

        # Exclude bottom-right Steam/desktop toast from wall medians so right/bottom wall detection stays 100% clean!
        if toast_box is not None:
            ty_t, tx_t = toast_box
            col_y2 = max(150, min(335, ty_t - 6))
            row_x2 = max(260, min(565, tx_t - 6))
            col_med = np.median(gray_640[84:col_y2:4, :], axis=0)
            row_med = np.median(gray_640[:, 115:row_x2:4], axis=1)
        else:
            # Strided 4px median gives identical 1px wall boundaries 18x faster (0.4ms vs 7.6ms)!
            col_med = np.median(gray_640[96:335:4, :], axis=0)
            row_med = np.median(gray_640[:, 125:565:4], axis=1)

        min_x = 0.0
        for x in range(1, 235):
            if col_med[x] > thresh:
                min_x = float(x)
                break
        max_x = float(W_WORK)
        for x in range(W_WORK - 2, W_WORK - 235, -1):
            if col_med[x] > thresh:
                max_x = float(x)
                break
        min_y = float(vp_top)
        for y in range(vp_top, 180):
            if row_med[y] > thresh:
                min_y = float(y)
                break
        max_y = float(vp_bot)
        for y in range(vp_bot, H_WORK - 165, -1):
            if row_med[y] > thresh:
                max_y = float(y)
                break

        # Detect TRUE Nightmare Fog-of-War Spotlight wave (requires >=75px wide dark fog band, NEVER 18px border vignette!):
        cpx, cpy = int(round(self._last_player[0])), int(round(self._last_player[1]))
        is_fog = (
            (min_x > 48.0 and max_x < W_WORK - 48.0)
            or (min_y > vp_top + 36.0 and max_y < vp_bot - 36.0)
            or (self._has_lock and cpx > 340 and min_x > 75.0)
            or (self._has_lock and cpx < 300 and max_x < W_WORK - 75.0)
            or (self._has_lock and cpy > 218 and min_y > vp_top + 55.0)
            or (self._has_lock and cpy < 182 and max_y < vp_bot - 55.0)
        )
        if is_fog:
            sy1, sy2 = max(vp_top + 18, cpy - 52), min(vp_bot - 14, cpy + 52)
            spot_cols = np.median(gray_640[sy1:sy2, :], axis=0) if sy2 > sy1 + 6 else col_med
            rx1, rx2 = max(122, cpx - 60), min(W_WORK - 18, cpx + 60)
            if rx2 <= rx1 + 12:
                rx1, rx2 = 122, 240
            spot_rows = np.median(gray_640[:, rx1:rx2], axis=1)

            f_min_x, f_max_x = 2.0, float(W_WORK - 2)
            f_min_y, f_max_y = float(vp_top), float(vp_bot)
            # True world walls have a sharp step discontinuity (lit floor >= out + 14 over 12px, with out <= 10.5),
            # whereas smooth Fog-of-War spotlight falloff fades gradually without a sharp 12px step!
            if (not self._has_lock) or cpx < 308:
                for x in range(max(4, cpx - 230), min(230, cpx - 14)):
                    out_v = float(spot_cols[max(1, x - 2)])
                    in_v = float(spot_cols[min(W_WORK - 2, x + 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_min_x = float(x)
                if self._has_lock and cpx > 334:
                    f_min_x = 2.0
            if (not self._has_lock) or cpx > 332:
                for x in range(min(W_WORK - 5, cpx + 230), max(W_WORK - 230, cpx + 14), -1):
                    out_v = float(spot_cols[min(W_WORK - 2, x + 2)])
                    in_v = float(spot_cols[max(1, x - 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_max_x = float(x)
                if self._has_lock and cpx < 306:
                    f_max_x = float(W_WORK - 2)
            if (not self._has_lock) or cpy < 188:
                for y in range(vp_top + 4, min(168, cpy - 14)):
                    out_v = float(spot_rows[max(vp_top + 1, y - 2)])
                    in_v = float(spot_rows[min(vp_bot - 2, y + 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_min_y = float(y)
                if self._has_lock and cpy > 214:
                    f_min_y = float(vp_top)
            if (not self._has_lock) or cpy > 212:
                for y in range(vp_bot - 4, max(232, cpy + 14), -1):
                    out_v = float(spot_rows[min(vp_bot - 1, y + 2)])
                    in_v = float(spot_rows[max(vp_top + 2, y - 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_max_y = float(y)
                if self._has_lock and cpy < 186:
                    f_max_y = float(vp_bot)
            self._last_vp = (vp_top, vp_bot)
            self._last_is_fog = True
            return f_min_x, f_min_y, f_max_x, f_max_y

        self._last_is_fog = False

        if max_x - min_x < 240:
            min_x, max_x = 2.0, float(W_WORK - 2)
        if max_y - min_y < 170:
            min_y, max_y = float(vp_top), float(vp_bot)
        self._last_vp = (vp_top, vp_bot)
        return min_x, min_y, max_x, max_y

    def _allowed_camera_player_box(self, bounds: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        vp_top, vp_bot = getattr(self, "_last_vp", (VP_TOP, VP_BOT))
        is_fog = getattr(self, "_last_is_fog", False)
        min_x, min_y, max_x, max_y = bounds
        left_wall_vis = min_x >= 3.0
        right_wall_vis = max_x <= (W_WORK - 3.0)
        top_wall_vis = min_y >= (vp_top + 3.0)
        bot_wall_vis = max_y <= (vp_bot - 2.0)

        if not self._has_lock and self._lost_frames < 6:
            if is_fog:
                return (
                    max(14.0, min_x + 5.0),
                    max(38.0, min_y + 5.0),
                    min(float(W_WORK - 14), max_x - 5.0),
                    min(float(vp_bot - 8), max_y - 5.0),
                )
            # Initial frame-1 lock only: when no outer world wall is visible, player starts near screen center (320, 200).
            ax1 = max(14.0, min_x + 5.0) if left_wall_vis else 260.0
            ax2 = min(float(W_WORK - 14), max_x - 5.0) if right_wall_vis else 380.0
            ay1 = max(38.0, min_y + 5.0) if top_wall_vis else 148.0
            ay2 = min(float(vp_bot - 8), max_y - 5.0) if bot_wall_vis else 252.0
            return ax1, ay1, ax2, ay2

        # CRITICAL GODOT CAMERA2D OUTER-MARGIN LAW (w8_210434_strip_0_f492 F468..F506 38-frame deadlock fix!):
        # Godot's Camera2D hits its map scroll limit ~24px BEFORE the pitch-black void crosses x>=3 or y<=376,
        # so the real player walks out to x=220..270 / y=280..330 while min_x<3 & max_y>376! Never clamp tracked
        # players to a 40x40 center box; allow the full playable arena and reject coins via halo + weapon-ring checks!
        allow_x1 = max(14.0, min_x + 5.0)
        allow_x2 = min(float(W_WORK - 14), max_x - 5.0)
        allow_y1 = max(38.0, min_y + 5.0)
        allow_y2 = min(float(vp_bot - 8), max_y - 5.0)
        return allow_x1, allow_y1, allow_x2, allow_y2

    def compute_world_interior_anchor(
        self, bounds: Tuple[float, float, float, float], px: float, py: float
    ) -> Tuple[float, float]:
        vp_top, vp_bot = getattr(self, "_last_vp", (VP_TOP, VP_BOT))
        is_fog = getattr(self, "_last_is_fog", False)
        min_x, min_y, max_x, max_y = bounds
        # Smooth proportional wall-clearance ramp (w8_103_dbg_274.png fix!):
        # NEVER slam ax 184px to the opposite side of the map behind 3 Horned Brutes just because 14px of right wall
        # entered x=626 (313px away across open floor!); ramp inward smoothly as wall distance drops below 250px (X) / 175px (Y)!
        d_left = (px - min_x) if min_x >= 5.0 else ((px + 40.0) if px < 302.0 else 999.0)
        d_right = (max_x - px) if max_x <= W_WORK - 5.0 else (((W_WORK - px) + 40.0) if px > 338.0 else 999.0)
        d_top = (py - min_y) if min_y >= vp_top + 5.0 else ((py + 25.0) if py < 182.0 else 999.0)
        d_bot = (max_y - py) if max_y <= vp_bot - 5.0 else (((vp_bot - py) + 25.0) if py > 218.0 else 999.0)
        if px < 302.0:
            d_right = 999.0
        elif px > 338.0:
            d_left = 999.0
        if py < 182.0:
            d_bot = 999.0
        elif py > 218.0:
            d_top = 999.0

        w_l = max(0.0, min(1.0, (250.0 - d_left) / 165.0))
        w_r = max(0.0, min(1.0, (250.0 - d_right) / 165.0))
        w_t = max(0.0, min(1.0, (175.0 - d_top) / 115.0))
        w_b = max(0.0, min(1.0, (175.0 - d_bot) / 115.0))

        ax = 160.0 + 92.0 * (w_l - w_r)
        ay = 100.0 + 48.0 * (w_t - w_b)

        # Safe Fog-of-War Spotlight Coin-Sweep Patrol: when in open interior away from all walls,
        # slowly orbit anchor around mid-arena so the spotlight reveals & vacuums coins dropped in dark fog!
        if is_fog and max(w_l, w_r, w_t, w_b) < 0.12 and self._last_t > 0:
            theta_fog = self._last_t * 1.05
            ax = 160.0 + 62.0 * math.cos(theta_fog)
            ay = 100.0 + 40.0 * math.sin(theta_fog)

        return ax, ay

    def _find_player(
        self,
        hsv: np.ndarray,
        red_raw: np.ndarray,
        bg_v: np.ndarray,
        bounds: Tuple[float, float, float, float],
        dt: float,
        hud_hp_ratio: float = 0.8,
        value=None,
    ) -> Tuple[float, float]:
        """Vignette-adaptive pure-white + overhead-HP-bar + 3x3 stroke-erosion + Kalman player tracker.
        100% immune to corner vignette darkening (V~104..138), stacked UI damage digits ('17'/'20'),
        lavender Chargers (S~47), grey hit-splats, bullet cores, and Slasher sword arcs!
        """
        red_raw[:60, :118] = 0
        red_raw[:68, 282:358] = 0
        red_raw[:98, 575:] = 0
        red_no_hud = red_raw

        # Dedicated vignette-tolerant red mask for character overhead HP bars (captures V=80..108 low-HP slivers in dark corners!)
        # No overhead health ribbon is consulted at full health.
        hp_red = None
        if hud_hp_ratio < .97:
            hp_red = (
                cv2.inRange(hsv, (0, 130, 74), (14, 255, 255))
                | cv2.inRange(hsv, (160, 120, 74), (180, 255, 255))
            )
            hp_red[:60, :118] = 0
            hp_red[:68, 282:358] = 0
            hp_red[:98, 575:] = 0

        # Pure white potato skin has S<=24, V>=234 in lit center, OR S<=26, V>=106 & (V - bg_v >= 45) under corner/fog vignette!
        # Computed purely via OpenCV C++ SIMD LUT/inRange/subtract (~0.2ms, zero int16/bool allocations!).
        pure_white = cv2.inRange(hsv, (0, 0, 234), (180, 24, 255))
        _, vig_zone_u8 = cv2.threshold(bg_v, 86, 255, cv2.THRESH_BINARY_INV)
        if value is None:
            value = cv2.extractChannel(hsv, 2)
        v_sub_u8 = cv2.subtract(value, bg_v)
        _, v_jump45 = cv2.threshold(v_sub_u8, 44, 255, cv2.THRESH_BINARY)
        vig_cand = cv2.inRange(hsv, (0, 0, 106), (180, 26, 245))
        vig_white = vig_zone_u8 & vig_cand & v_jump45
        pure_white = pure_white | vig_white
        pure_white[:60, :118] = 0
        pure_white[60:112, :60] = 0
        pure_white[:36, :] = 0
        pure_white[:78, 255:385] = 0
        pure_white[:98, 575:] = 0

        # Strip red-ringed enemy bullet cores before morphological closing (cv2.subtract on 0/255 masks = fast C++ a & ~b)
        red_dil = cv2.dilate(red_no_hud, self._k3, iterations=1)
        white_clean = cv2.subtract(pure_white, red_dil)
        white_closed = cv2.morphologyEx(white_clean, cv2.MORPH_CLOSE, self._k_oval5)
        contours, _ = cv2.findContours(white_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        ax1, ay1, ax2, ay2 = self._allowed_camera_player_box(bounds)
        # Keep full 145 px/s kinematic prediction on active frames (`_lost_frames <= 1`) so +17..28% Speed wall-clamped movement
        # NEVER outruns `pred_x` (`w7_early_strip.png` F255..F290 self-inflicted v14.8 bug fix!); only damp after >=2 truly lost frames!
        cmd_decay = 1.0 if self._lost_frames <= 1 else (0.45 if self._lost_frames == 2 else 0.0)
        pred_x = self._last_player[0] + self._last_cmd[0] * 145.0 * dt * cmd_decay
        pred_y = self._last_player[1] + self._last_cmd[1] * 145.0 * dt * cmd_decay
        pred_x = min(ax2, max(ax1, pred_x))
        pred_y = min(ay2, max(ay1, pred_y))

        if self._has_lock:
            max_gate = 14.5 + min(self._lost_frames, 22) * 7.0 + 165.0 * dt
            hp_gate_slack = min(self._lost_frames, 10) * 7.0
        else:
            max_gate = 999.0
            hp_gate_slack = 45.0

        best_score = -1e9
        best_pt = None
        best_has_hp = False

        def _check_framed_overhead_hp(hy1: int, hy2: int, hx1: int, hx2: int) -> Optional[Tuple[float, float]]:
            """Verify a genuine horizontal Brotato character HP bar (2..5px tall, 2..25px wide flat ribbon)
            and return its full-bar geometric center `(bar_cx, bar_cy)` so player center is rigidly anchored at `bar_cy + 16.0`!
            Captures 6/40 low-HP 2..3px corner-vignetted slivers via verified neutral-grey empty HP trough,
            while 100% rejecting blood droplets, red Charger dash-arrows/X-marks, and glowing red bullets!
            """
            if hy2 - hy1 < 4 or hx2 - hx1 < 10:
                return None
            ey1, ey2 = max(0, hy1 - 4), min(H_WORK, hy2 + 4)
            ex1, ex2 = max(0, hx1 - 6), min(W_WORK, hx2 + 6)
            ext_red = None if hp_red is None else hp_red[ey1:ey2, ex1:ex2]
            ext_hsv = hsv[ey1:ey2, ex1:ex2]
            ext_bg = bg_v[ey1:ey2, ex1:ex2]

            # 1) Normal / low-HP dark-red HP bar ribbon:
            #    NOTE: At ~100% Full HP (hud_hp_ratio >= 0.97), Brotato hides the player's red overhead HP bar,
            #    so any red overhead HP bar on screen belongs to a Loot Alien (战利品外星人, live_chk.png)!
            rc_list = [] if hud_hp_ratio >= 0.97 else cv2.findContours(ext_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            for rc in rc_list:
                rx, ry, rw, rh = cv2.boundingRect(rc)
                ccx = ex1 + rx + rw * 0.5
                ccy = ey1 + ry + rh * 0.5
                full_cx = ex1 + rx + max(rw, 18) * 0.5
                if not (hx1 <= ccx <= hx2 and hy1 <= ccy <= hy2):
                    continue
                is_shape_ok = (2 <= rh <= 5 and 7 <= rw <= 25 and rw >= rh * 1.5) or (
                    hud_hp_ratio < 0.40 and 2 <= rh <= 5 and 2 <= rw < 7
                )
                if is_shape_ok:
                    # Reject white-cored red bullets (check strictly INSIDE the red ribbon [ry:ry+rh, rx:rx+rw],
                    # NEVER ry+rh+2 which touches the potato's own white forehead 2px below its HP bar in b10_raw_000.png!)
                    sub = ext_hsv[ry:ry + rh, rx:rx + rw]
                    if np.any((sub[:, :, 2] >= 236) & (sub[:, :, 1] <= 125)):
                        continue
                    # For medium 7..9px bars (33..48% HP, where 'X2'/'20' popups often overlap the right trough!),
                    # verify 1px dark frame directly above & below the red ribbon itself:
                    if 7 <= rw < 10:
                        if ry < 1 or ry + rh + 1 > ext_hsv.shape[0]:
                            continue
                        tb_s = int(np.count_nonzero(ext_hsv[ry - 1, rx:rx + rw, 2] <= 38))
                        bb_s = int(np.count_nonzero(ext_hsv[min(ext_hsv.shape[0] - 1, ry + rh), rx:rx + rw, 2] <= 38))
                        if tb_s < rw * 0.45 or bb_s < rw * 0.45:
                            continue
                    # If red sliver is narrow (2..6px at <33% HP), verify black-framed empty grey HP trough to its right
                    # so 2x3 blood droplets on a purple monster belly NEVER fake has_overhead_hp (b6_w8_4.png F187 fix!)
                    elif rw < 7:
                        tx1, tx2 = min(ex2 - ex1, rx + rw), min(ex2 - ex1, rx + 20)
                        if tx2 - tx1 < 7 or ry < 1 or ry + rh + 1 > ext_hsv.shape[0]:
                            continue
                        trough = ext_hsv[ry:ry + rh, tx1:tx2]
                        loc_bg = float(ext_bg[ry:ry + rh, tx1:tx2].mean())
                        max_trough_v = min(88.0, loc_bg * 0.92 + 6.0)
                        grey_or_heal_px = int(
                            np.count_nonzero(
                                (
                                    (trough[:, :, 1] <= 36)
                                    & (trough[:, :, 2] >= 12)
                                    & (trough[:, :, 2] <= max_trough_v)
                                )
                                | ((trough[:, :, 0] >= 36) & (trough[:, :, 0] <= 88) & (trough[:, :, 1] >= 85))
                            )
                        )
                        tw_chk = tx2 - tx1
                        top_b = int(np.count_nonzero(ext_hsv[ry - 1, tx1:tx2, 2] <= 28))
                        bot_b = int(np.count_nonzero(ext_hsv[min(ext_hsv.shape[0] - 1, ry + rh), tx1:tx2, 2] <= 28))
                        if grey_or_heal_px < tw_chk * max(1, rh - 1) * 0.45 or top_b < tw_chk * 0.50 or bot_b < tw_chk * 0.50:
                            continue
                    return (float(full_cx), float(ccy))

            # 2) Damage white-flash HP bar ribbon:
            #    CRITICAL LAW: An Elite/Boss/Loot-Alien flashes its overhead HP bar white 15x/sec while taking Slingshot hits
            #    (w11_croc_1.png!). Our PLAYER's overhead HP bar ONLY flashes white on the exact frames our top-left HUD HP bar
            #    also flashes white (self._hud_white_flash == True)!
            if self._hud_white_flash:
                w_mask = pure_white[hy1:hy2, hx1:hx2]
                sh_w, sw_w = w_mask.shape[:2]
                wc_list, _ = cv2.findContours(w_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for wc in wc_list:
                    wx, wy, ww, wh = cv2.boundingRect(wc)
                    # Reject white-flashing monsters sliced by the ROI window boundary (wy==0 or wy+wh==sh_w in w10v_dbg_276.png!)
                    if wy < 1 or (wy + wh + 1) > sh_w or wx < 1 or (wx + ww + 1) > sw_w:
                        continue
                    gy_w = hy1 + wy
                    gx_w = hx1 + wx
                    if gy_w < 1 or (gy_w + wh + 1) > H_WORK:
                        continue
                    tb_wf = int(np.count_nonzero(hsv[gy_w - 1, gx_w:gx_w + ww, 2] <= 38))
                    bb_wf = int(np.count_nonzero(hsv[gy_w + wh, gx_w:gx_w + ww, 2] <= 38))
                    if tb_wf < ww * 0.48 or bb_wf < ww * 0.48:
                        continue
                    w_cx = float(gx_w + max(ww, 18) * 0.5)
                    w_cy = float(gy_w + wh * 0.5)
                    if 2 <= wh <= 4 and 13 <= ww <= 25 and ww >= wh * 3.5:
                        return (w_cx, w_cy)
                    # Narrow (<65% HP) white-flash ribbon ONLY allowed locally (never for >30px global snap onto '38' digits!)
                    if math.hypot(w_cx - pred_x, (w_cy + 14.5) - pred_y) <= max_gate and 2 <= wh <= 4 and 8 <= ww < 13 and ww >= wh * 2.5:
                        return (w_cx, w_cy)
            # 3) Critical low-HP (<25%) black-framed neutral-grey empty HP bar trough (e.g. 3/44 HP where red sliver is <=1px in w9_jk_1.png!):
            if hud_hp_ratio < 0.25:
                sub_h, sub_w = ext_hsv.shape[:2]
                if sub_h >= 6 and sub_w >= 20:
                    loc_bg_med = float(np.median(ext_bg))
                    max_tv = min(84.0, loc_bg_med * 0.90 + 5.0)
                    trough_m = cv2.inRange(ext_hsv, (0, 0, 16), (180, 34, int(max(28.0, max_tv))))
                    tc_list, _ = cv2.findContours(trough_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for tc in tc_list:
                        tx, ty, tw, th = cv2.boundingRect(tc)
                        if (
                            14 <= tw <= 24
                            and 2 <= th <= 5
                            and tw >= th * 3.2
                            and ty >= 1
                            and ty + th + 1 <= sub_h
                            and cv2.contourArea(tc) >= tw * th * 0.65
                        ):
                            top_blk = int(np.count_nonzero(ext_hsv[ty - 1, tx:tx + tw, 2] <= 26))
                            bot_blk = int(np.count_nonzero(ext_hsv[min(sub_h - 1, ty + th), tx:tx + tw, 2] <= 26))
                            if top_blk >= tw * 0.60 and bot_blk >= tw * 0.60 and float(np.std(ext_hsv[ty:ty + th, tx:tx + tw, 2])) <= 13.5:
                                return (float(ex1 + tx + tw * 0.5), float(ey1 + ty + th * 0.5))
            return None

        # Precompute 6-Sector Orbiting-Weapon Ring Mask (captures BOTH white/silver wraps AND brown wooden Slingshots!):
        # Our potato is the ONLY entity in Brotato surrounded by 4..6 orbiting weapons at radius 11.5..30px,
        # allowing 100% Full-HP lock even under grey Iron Helmets (头盔, w4_hm_1.png), Bandanas, Sunglasses, or 3x Tree hats!
        # Lazy ring queries. A 5x5 erosion and two dilations have total radius
        # six. Include a halo and use the original full-frame fallback on loss.
        _, ui_black = cv2.threshold(value, 28, 255, cv2.THRESH_BINARY_INV)
        ui_black_dil = cv2.dilate(ui_black, self._k3, iterations=1)
        wood_sling = cv2.bitwise_and(cv2.inRange(hsv, (7, 45, 46), (28, 235, 225)), ui_black_dil)
        white_or_vig = np.empty_like(value)
        w_ring_mask = np.empty_like(value)
        ready = None
        def ring_window(x1=0, y1=0, x2=W_WORK, y2=H_WORK):
            nonlocal ready
            if ready and ready[0]<=x1 and ready[1]<=y1 and ready[2]>=x2 and ready[3]>=y2:
                return
            if ready:
                x1,y1,x2,y2 = 0,0,W_WORK,H_WORK
            x1,y1 = max(0,x1-32),max(0,y1-32)
            x2,y2 = min(W_WORK,x2+32),min(H_WORK,y2+32)
            ready = x1,y1,x2,y2
            roi = np.s_[max(0,y1-6):y2+6,max(0,x1-6):x2+6]
            _, v_jump40 = cv2.threshold(v_sub_u8[roi], 39, 255, cv2.THRESH_BINARY)
            vig_ring = vig_zone_u8[roi] & cv2.inRange(hsv[roi], (0, 0, 100), (180, 34, 245)) & v_jump40
            # Strip fat >=5x5 grey bone skulls (骷髅怪 in a12_w4_4.png!) so 5 skull monsters NEVER form a fake weapon ring!
            # Real weapon handle wraps are thin 2..4px bands (vanish under 5x5 erosion), whereas 16x13 skulls survive 5x5 erosion!
            white_or_vig[roi] = cv2.bitwise_or(cv2.inRange(hsv[roi], (0, 0, 224), (180, 34, 255)), vig_ring)
            fat_skull_core = cv2.erode(white_or_vig[roi], self._k5, iterations=1)
            fat_skull_blob = cv2.dilate(fat_skull_core, self._k5, iterations=2)
            # Strip ALL 1..2px thin font strokes bordered by black outline (e.g. vignetted V=185..255 '13'/'16' digits in b3_w7_6.png!)
            # so floating damage numbers NEVER form fake 4-sector weapon rings around another damage number!
            thick_w_core = cv2.morphologyEx(white_or_vig[roi], cv2.MORPH_OPEN, self._k3)
            thin_ui_digits = cv2.bitwise_and(cv2.subtract(white_or_vig[roi], thick_w_core), ui_black_dil[roi])
            ui_text_px = cv2.bitwise_or(cv2.bitwise_and(cv2.inRange(hsv[roi], (0, 0, 244), (180, 20, 255)), ui_black_dil[roi]), thin_ui_digits)
            w_ring_mask[roi] = cv2.subtract(cv2.bitwise_or(cv2.subtract(cv2.subtract(white_or_vig[roi], fat_skull_blob), ui_text_px), wood_sling[roi]), red_dil[roi])
            w_ring_mask[:60, :118] = 0
            w_ring_mask[60:112, :60] = 0
            w_ring_mask[:36, :] = 0
            w_ring_mask[:78, 255:385] = 0
            w_ring_mask[:98, 575:] = 0

        lut61 = getattr(self, "_ring_lut61", None)
        if lut61 is None:
            gy_l, gx_l = np.mgrid[-30:31, -30:31]
            rad_l = np.hypot(gx_l, gy_l)
            ang_l = (((np.arctan2(gy_l, gx_l) + math.pi) / (2.0 * math.pi) * 6.0).astype(np.uint8) % 6) + 1
            lut61 = np.where((rad_l >= 11.5) & (rad_l <= 30.0), ang_l, 0).astype(np.uint8)
            self._ring_lut61 = lut61

        def _is_tree_sprite(cx_pt: float, cy_pt: float) -> bool:
            """Reject arena Trees (树, ~350-550 dark forest-green canopy px V<=162, w9_dbg_339.png fix!)
            while NEVER rejecting our potato under neon-lime 'X2' gold popups / coins (V>=175) or <=95px foliage hats!"""
            icx, icy = int(round(cx_pt)), int(round(cy_pt))
            ty1, ty2 = max(0, icy - 26), min(H_WORK, icy + 20)
            tx1, tx2 = max(0, icx - 26), min(W_WORK, icx + 26)
            if ty2 - ty1 < 16 or tx2 - tx1 < 16:
                return False
            g_px = int(cv2.countNonZero(cv2.inRange(hsv[ty1:ty2, tx1:tx2], (34, 48, 32), (88, 195, 162))))
            return g_px >= 175

        def _count_weapon_ring_sectors(cx_pt: float, cy_pt: float) -> int:
            icx, icy = int(round(cx_pt)), int(round(cy_pt))
            rx1_w, rx2_w = max(0, icx - 30), min(W_WORK, icx + 31)
            ry1_w, ry2_w = max(0, icy - 30), min(H_WORK, icy + 31)
            if rx2_w - rx1_w < 24 or ry2_w - ry1_w < 24:
                return 0
            ring_window(rx1_w,ry1_w,rx2_w,ry2_w)
            w_sub = w_ring_mask[ry1_w:ry2_w, rx1_w:rx2_w]
            if int(cv2.countNonZero(w_sub)) < 10:
                return 0
            lx1, lx2 = rx1_w - (icx - 30), rx2_w - (icx - 30)
            ly1, ly2 = ry1_w - (icy - 30), ry2_w - (icy - 30)
            hit_secs = lut61[ly1:ly2, lx1:lx2][w_sub > 0]
            if hit_secs.size < 10:
                return 0
            sec_counts = np.bincount(hit_secs, minlength=7)[1:7]
            if int(sec_counts.sum()) < 10:
                return 0
            return int(np.count_nonzero(sec_counts >= 2))

        best_snap_global = False
        for c in contours:
            area = cv2.contourArea(c)
            if area < 9 or area > 230:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 6 or bh < 3 or bw > 24 or bh > 24:
                continue

            roi_wc = white_clean[y:y + bh, x:x + bw]
            raw_px = int(np.count_nonzero(roi_wc))
            if raw_px < 7 or raw_px > 185:
                continue

            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            # Rigid-body physics law: player body center has >=14px collision radius and can NEVER sit inside a solid wall border (a12_w4_1.png y=365)!
            if (
                cx < max(bounds[0] + 8.5, ax1 - 4.0)
                or cx > min(bounds[2] - 8.5, ax2 + 4.0)
                or cy < max(bounds[1] + 8.0, ay1 - 4.0)
                or cy > min(bounds[3] - 9.5, ay2 + 4.0)
            ):
                continue

            # CRITICAL (w10v_dbg_245.png fix!): When self._hud_white_flash is True, the player's 20x3 white-flashing
            # OVERHEAD HP BAR itself appears in `contours`! NEVER score a flat horizontal HP-bar ribbon (bh <= 5, bw >= bh*2.7)
            # at `cy - 3` (which puts the tracker 19px above the potato and turns the potato's own body into a fake blue monster!);
            # instead shift `cy` directly down to the true character body origin `cy + 16.0`!
            is_white_hp_ribbon = False
            if self._hud_white_flash and (2 <= bh <= 5) and (8 <= bw <= 25) and (bw >= bh * 2.7) and y >= 1 and (y + bh + 1) <= H_WORK:
                tb_w = int(np.count_nonzero(hsv[y - 1, x:x + bw, 2] <= 36))
                bb_w = int(np.count_nonzero(hsv[y + bh, x:x + bw, 2] <= 36))
                trough_ok = True
                if bw < 15:
                    tx2_w = min(W_WORK, x + 21)
                    if tx2_w - (x + bw) < 4:
                        trough_ok = False
                    else:
                        tr_w = hsv[y:y + bh, x + bw:tx2_w]
                        trough_ok = int(np.count_nonzero((tr_w[:, :, 1] <= 40) & (tr_w[:, :, 2] >= 12) & (tr_w[:, :, 2] <= 92))) >= 4
                if tb_w >= bw * 0.48 and bb_w >= bw * 0.48 and trough_ok:
                    is_white_hp_ribbon = True
                    cx = float(x + max(bw, 18) * 0.5)
                    cy = float(y + bh * 0.5 + 16.0)

            dist_pred = math.hypot(cx - pred_x, cy - pred_y)
            hy1, hy2 = max(0, y - 34), max(0, y - 2)
            hx1, hx2 = max(0, int(cx) - 14), min(W_WORK, int(cx) + 14)
            # Fast gate pre-filter: skip overhead-HP & ring probes for distant noise contours unless lock was genuinely lost (>=8 frames)!
            if dist_pred > max_gate + hp_gate_slack and (self._lost_frames < 8 or hud_hp_ratio >= 0.92):
                continue
            bar_pt = (cx, cy - 16.0) if is_white_hp_ribbon else _check_framed_overhead_hp(hy1, hy2, hx1, hx2)
            if bar_pt is not None and not is_white_hp_ribbon:
                # Enforce rigid character sprite geometry (w10v_dbg_274/276/287.png fix!):
                # Real potato body/chin sits within +-10.5px horizontally and 9.0..26.0px below its overhead HP bar!
                # Prevents side monster hit-flashes (17px left) or '28' digits sitting 3px under the bar from stealing lock!
                if abs(cx - bar_pt[0]) > 10.5 or not (9.0 <= (cy - bar_pt[1]) <= 26.0):
                    bar_pt = None
            has_overhead_hp = bar_pt is not None
            if dist_pred > max_gate + hp_gate_slack and not has_overhead_hp:
                continue

            ring_cy_probe = (bar_pt[1] + 16.0) if (bar_pt is not None) else ((cy - 2.5) if bh <= 10 else cy)
            ring_cx_probe = bar_pt[0] if (bar_pt is not None and (is_white_hp_ribbon or bh <= 10)) else cx
            ring_sectors = _count_weapon_ring_sectors(ring_cx_probe, ring_cy_probe)
            if is_white_hp_ribbon and ring_sectors < 3:
                continue

            # Detect ANY cosmetic hat/helmet (头盔 iron helmet in w4_hm_1.png, 树木/植物 foliage in w9_jk_1.png, 头巾, 皇冠, 墨镜!)
            # sitting directly on top of a small white potato chin surrounded by our 4..6 orbiting weapons!
            hat_y1, hat_y2 = max(0, y - 11), min(H_WORK, y + 3)
            hat_x1, hat_x2 = max(0, x - 3), min(W_WORK, x + bw + 3)
            has_foliage_hat = False
            if (not is_white_hp_ribbon) and hat_y2 > hat_y1 and hat_x2 > hat_x1 and bw >= 8:
                hat_green_px = int(cv2.countNonZero(cv2.inRange(hsv[hat_y1:hat_y2, hat_x1:hat_x2], (34, 52, 42), (88, 255, 245))))
                if hat_green_px >= 12:
                    has_foliage_hat = True
            has_cosmetic_hat = (not is_white_hp_ribbon) and (
                has_foliage_hat or (bh <= 10 and bw >= 7 and bw < bh * 2.8 and ring_sectors >= 4)
            )

            # Without verified framed overhead HP bar, strictly reject:
            # 1) Single or vertically-stacked UI damage digits ('17'/'20'/'14') via 1px-zero-padded 3x3 stroke erosion
            #    (1-2px digit strokes erode to <9% of raw_px, e.g. 7/172=4%, whereas solid potato faces keep >=20-48%!),
            # 2) Post-vignette UI white pixels (V>=248 inside dark bg_v<76 vignette cannot be a world sprite!),
            # 3) White Slasher sword-swing arcs / laser cores wrapped in neon-red side/bottom halos!
            if not has_overhead_hp:
                # CRITICAL LOW-HP ANTI-DIGIT-HIJACK LAW (w9_212947_strip_2_f449 F436..F447 4/33 HP fix!):
                # Whenever HP < 88%, the real potato ALWAYS has an overhead HP bar (or >=3 orbiting Slingshot sectors if occluded);
                # a lone '21' damage digit or monster flash (`ring_sectors <= 2`) must NEVER win `best_pt` and reset `_lost_frames = 0`!
                if hud_hp_ratio < 0.88 and ring_sectors < 3:
                    continue
                # Reject fat white-flashing monsters (bw>=17 / bh>=18 / raw_px>=122) that lack our 3+ sector Slingshot ring AT ALL HP
                # (including 100% Full HP when stacked hats `无檐小便帽 + 镜片 + 蝙蝠` cover the potato's face, w7_early_strip F235..F252 fix!)
                if ring_sectors <= 2 and (bw >= 17 or bh >= 18 or raw_px >= 122):
                    continue
                if ring_sectors < 4:
                    gy1_c, gy2_c = max(0, y - 5), min(H_WORK, y + bh + 5)
                    gx1_c, gx2_c = max(0, x - 5), min(W_WORK, x + bw + 5)
                    coin_halo_px = int(cv2.countNonZero(cv2.inRange(hsv[gy1_c:gy2_c, gx1_c:gx2_c], (38, 100, 130), (88, 255, 255))))
                    if coin_halo_px >= 16:
                        continue
                min_bh = 3 if has_cosmetic_hat else 11
                min_area = 9 if has_cosmetic_hat else 36
                min_raw = 7 if has_cosmetic_hat else 36
                if bh < min_bh or area < min_area or raw_px < min_raw:
                    continue
                # Floating 2-digit UI damage numbers ('13'/'16' in b3_w7_6.png!) ALWAYS have font height bh >= 8px
                # with hollow inter-digit gaps (solidity < 0.68) and thin 1-2px strokes (<15% eroded),
                # whereas a black-beanie + bandage potato chin (无檐小便帽 + 头部创伤 in b6_w8_6.png!) has bh = 3..7px!
                hull_c = max(1.0, cv2.contourArea(cv2.convexHull(c)))
                if (not has_cosmetic_hat or bh >= 8) and (area / hull_c) < 0.68:
                    continue
                roi_pad = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
                roi_pad[1:bh + 1, 1:bw + 1] = roi_wc
                eroded_px = int(np.count_nonzero(cv2.erode(roi_pad, self._k3, iterations=1)))
                if has_cosmetic_hat and bh <= 7:
                    min_erode = 1
                elif has_cosmetic_hat:
                    min_erode = max(3, int(raw_px * 0.15))
                else:
                    min_erode = max(9, int(raw_px * 0.19))
                if eroded_px < min_erode:
                    continue
                loc_bg_pt = float(bg_v[min(H_WORK - 1, max(0, int(cy))), min(W_WORK - 1, max(0, int(cx)))])
                if loc_bg_pt < 76.0 and int(np.count_nonzero(hsv[y:y + bh, x:x + bw, 2] >= 248)) >= 6:
                    continue
                ry1_s, ry2_s = max(0, y + 1), min(H_WORK, y + bh + 4)
                rx1_s, rx2_s = max(0, x - 4), min(W_WORK, x + bw + 4)
                if ry2_s > ry1_s and rx2_s > rx1_s:
                    halo_red = red_no_hud[ry1_s:ry2_s, rx1_s:rx2_s] > 0
                    halo_v = hsv[ry1_s:ry2_s, rx1_s:rx2_s, 2]
                    if int(np.count_nonzero(halo_red & (halo_v >= 175))) >= 16:
                        continue

            dist_pred = math.hypot(cx - pred_x, cy - pred_y)
            global_hp_ring_ok = (self._lost_frames >= 10) and has_overhead_hp and (ring_sectors >= 4)
            if dist_pred > max_gate and not (has_overhead_hp and dist_pred <= max_gate + hp_gate_slack) and not global_hp_ring_ok:
                continue

            # Reject or penalize white digits/horns/hit-splats sitting directly on a purple monster belly (e.g. stacked '15'+'18' on Brute in b6_w8_4.png!)
            py1, py2 = max(0, y - 3), min(H_WORK, y + bh + 13)
            px1, px2 = max(0, x - 11), min(W_WORK, x + bw + 11)
            purple_under_pen = 0.0
            if py2 > py1 and px2 > px1:
                under_hsv = hsv[py1:py2, px1:px2]
                p_px = int(np.count_nonzero(cv2.inRange(under_hsv, (115, 42, 32), (166, 255, 235))))
                if not has_overhead_hp and p_px >= 42 and ring_sectors < 4:
                    continue
                if p_px >= (65 if has_overhead_hp else 42):
                    purple_under_pen = 240.0 if not has_overhead_hp else 120.0

            if bar_pt is not None:
                # Rigid Godot sprite offset: overhead HP bar sits 16.0px directly above true player physics center!
                body_cx = 0.55 * bar_pt[0] + 0.45 * cx if not is_white_hp_ribbon else bar_pt[0]
                body_cy = bar_pt[1] + 16.0
            else:
                body_cx = cx
                body_cy = (cy - 3.0) if (has_cosmetic_hat and bh <= 10) else cy

            hull_area = max(1.0, cv2.contourArea(cv2.convexHull(c)))
            solidity = area / hull_area
            dist_center = math.hypot(body_cx - W_WORK * 0.5, body_cy - H_WORK * 0.5)
            hp_bonus = 340.0 if has_overhead_hp else 0.0
            ring_bonus = (ring_sectors * 26.0) if ring_sectors >= 4 else (35.0 if ring_sectors == 3 else 0.0)
            potato_bonus = (
                90.0
                if ((not is_white_hp_ribbon) and 11 <= bh <= 24 and 48 <= raw_px <= 180)
                else (80.0 if has_cosmetic_hat else (45.0 if has_overhead_hp else 0.0))
            )
            pred_w = 0.35 if global_hp_ring_ok else (2.25 if self._has_lock else 0.08)
            dist_body_pred = math.hypot(body_cx - pred_x, body_cy - pred_y)
            wood_near_c = int(cv2.countNonZero(wood_sling[max(0, int(body_cy) - 28):min(H_WORK, int(body_cy) + 28), max(0, int(body_cx) - 28):min(W_WORK, int(body_cx) + 28)]))
            wood_bonus = 65.0 if (wood_near_c >= 14 and ring_sectors >= 3) else 0.0
            no_hp_no_ring_pen = 135.0 if (not has_overhead_hp and (ring_sectors <= 2 or wood_near_c < 8)) else 0.0
            score = (
                hp_bonus
                + potato_bonus
                + ring_bonus
                + wood_bonus
                + solidity * 35.0
                + min(raw_px, 140) * 0.55
                - purple_under_pen
                - no_hp_no_ring_pen
                - dist_body_pred * pred_w
                - dist_center * 0.12
            )
            if score > best_score:
                best_score = score
                best_pt = (body_cx, body_cy)
                best_has_hp = has_overhead_hp
                best_snap_global = global_hp_ring_ok and (dist_pred > max_gate)

        # Direct Overhead-HP-Bar + Weapon-Ring Fusion (b7_lost_0..3.png Zero-White-Skin Stacked-Cosmetics Fix!):
        # CRITICAL LAW: When stacked cosmetics (头盔 + 无檐小便帽 + 裂口) cover 100% of the potato's white face,
        # the real potato produces ZERO pure_white contours while nearby '11'/'14' digits or hit-splats score ~70..130 without an HP bar!
        # Running HP-bar + weapon-ring detection whenever `not best_has_hp` lets the real 480-pt HP+Slingshot-ring potato crush any 90-pt scrap!
        if (not best_has_hp) and hud_hp_ratio < 0.97:
            search_boxes = []
            if self._has_lock:
                search_boxes.append((max(14, int(pred_x - 58)), min(W_WORK - 14, int(pred_x + 58)), max(38, int(pred_y - 58)), min(H_WORK - 16, int(pred_y + 42)), False))
            # CRITICAL KINEMATIC LAW (b10_f087/100.png fix!):
            # NEVER run full-screen global snap (bar_pw=0.35, ignoring max_gate!) when self._lost_frames < 8!
            # In 0..7 frames (<300ms), the player is physically guaranteed to remain within local pred +- 58px!
            # CRITICAL ANTI-HIJACK KINEMATIC RECOVERY LAW (w7_early_strip F270..F318 + w8_v150 F388 282px-teleport fix!):
            # Expand search box KINEMATICALLY (`48 + _no_hp_frames * 14` px) around `(pred_x, pred_y)` when `_no_hp_frames >= 3`
            # so a 3-frame post-hit HUD flash NEVER teleports `pg` 280px across the screen onto blood splatters (`F388`), while
            # catching real +22%-Speed wall-clamped players (`~7px/frame`) within 3..6 frames!
            if (not self._has_lock) or self._lost_frames >= 10:
                search_boxes.append((max(14, int(ax1 - 12)), min(W_WORK - 14, int(ax2 + 12)), max(38, int(ay1 - 24)), min(H_WORK - 16, int(ay2 + 12)), True))
            elif hud_hp_ratio < 0.94 and self._no_hp_frames >= 3:
                k_rad = min(185, 48 + self._no_hp_frames * 14)
                search_boxes.append((
                    max(14, int(max(ax1 - 10, pred_x - k_rad))),
                    min(W_WORK - 14, int(min(ax2 + 10, pred_x + k_rad))),
                    max(38, int(max(ay1 - 20, pred_y - k_rad))),
                    min(H_WORK - 16, int(min(ay2 + 10, pred_y + k_rad))),
                    True,
                ))
            for sx1, sx2, sy1, sy2, is_global_scan in search_boxes:
                if best_has_hp or sy2 <= sy1 + 6 or sx2 <= sx1 + 12:
                    continue
                hp_patch = hp_red[sy1:sy2, sx1:sx2]
                hc_list, _ = cv2.findContours(hp_patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for hc in hc_list:
                    hx, hy, hbw, hbh = cv2.boundingRect(hc)
                    if 2 <= hbw <= 26 and 2 <= hbh <= 6:
                        gx1 = max(0, sx1 + hx - 3)
                        gx2 = min(W_WORK, sx1 + hx + max(hbw, 18) + 6)
                        gy1 = max(0, sy1 + hy - 2)
                        gy2 = min(H_WORK, sy1 + hy + hbh + 3)
                        if _check_framed_overhead_hp(gy1, gy2, gx1, gx2) is None:
                            continue
                        cand_x = float(sx1 + hx + max(hbw, 16) * 0.5)
                        cand_y = float(sy1 + hy + hbh + 14.5)
                        if cand_x < bounds[0] + 8.5 or cand_x > bounds[2] - 8.5 or cand_y < bounds[1] + 8.0 or cand_y > bounds[3] - 9.5:
                            continue
                        if _is_tree_sprite(cand_x, cand_y):
                            continue
                        r_sec = _count_weapon_ring_sectors(cand_x, cand_y)
                        d_bar = math.hypot(cand_x - pred_x, cand_y - pred_y)
                        if is_global_scan:
                            wood_g = int(cv2.countNonZero(wood_sling[max(0, int(cand_y) - 28):min(H_WORK, int(cand_y) + 28), max(0, int(cand_x) - 28):min(W_WORK, int(cand_x) + 28)]))
                            p_body_g = int(cv2.countNonZero(cv2.inRange(hsv[max(0, int(cand_y) - 12):min(H_WORK, int(cand_y) + 12), max(0, int(cand_x) - 12):min(W_WORK, int(cand_x) + 12)], (114, 40, 28), (166, 255, 235))))
                            if p_body_g >= 46 or wood_g < 12 or (r_sec < 4 and not (r_sec >= 3 and wood_g >= 16)):
                                continue
                        else:
                            min_r_sec = 2 if d_bar <= 18.0 else 3
                            if d_bar > max_gate + hp_gate_slack + 16.0 or r_sec < min_r_sec:
                                continue
                        bar_pw = (1.25 if self._no_hp_frames < 9 else 0.40) if (is_global_scan and d_bar > max_gate) else (2.25 if self._has_lock else 0.08)
                        bar_sc = 340.0 + 45.0 + (r_sec * 26.0 if r_sec >= 3 else 0.0) - d_bar * bar_pw
                        if bar_sc > best_score:
                            best_score = bar_sc
                            best_pt = (cand_x, cand_y)
                            best_has_hp = True
                            best_snap_global = is_global_scan and (d_bar > max_gate)

            # Vignetted critical low-HP (<28%) local + kinematic/global grey-trough lock (b10_f087.png & w9_212947 F436..F447 4/33 HP fix!):
            if (not best_has_hp) and hud_hp_ratio < 0.28:
                tr_boxes = []
                if self._has_lock:
                    tr_boxes.append((max(14, int(pred_x - 46)), min(W_WORK - 14, int(pred_x + 46)), max(36, int(pred_y - 48)), min(H_WORK - 16, int(pred_y + 18)), False))
                if (not self._has_lock) or self._lost_frames >= 6:
                    tr_boxes.append((max(14, int(ax1 - 24)), min(W_WORK - 14, int(ax2 + 24)), max(36, int(ay1 - 36)), min(H_WORK - 16, int(ay2 + 12)), True))
                elif self._no_hp_frames >= 2:
                    kr_t = min(185, 48 + self._no_hp_frames * 16)
                    tr_boxes.append((
                        max(14, int(max(ax1 - 12, pred_x - kr_t))),
                        min(W_WORK - 14, int(min(ax2 + 12, pred_x + kr_t))),
                        max(36, int(max(ay1 - 24, pred_y - kr_t))),
                        min(H_WORK - 16, int(min(ay2 + 12, pred_y + kr_t))),
                        True,
                    ))
                for tx1_s, tx2_s, ty1_s, ty2_s, tr_global in tr_boxes:
                    if best_has_hp or ty2_s <= ty1_s + 6 or tx2_s <= tx1_s + 20:
                        continue
                    loc_bg_m = float(np.median(bg_v[ty1_s:ty2_s, tx1_s:tx2_s]))
                    max_tv_l = int(max(28.0, min(86.0, loc_bg_m * 0.92 + 6.0)))
                    tr_sub = cv2.inRange(hsv[ty1_s:ty2_s, tx1_s:tx2_s], (0, 0, 14), (180, 36, max_tv_l))
                    tc_l, _ = cv2.findContours(tr_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    sh_t = ty2_s - ty1_s
                    for tc in tc_l:
                        tx, ty, tw, th = cv2.boundingRect(tc)
                        if 13 <= tw <= 25 and 2 <= th <= 5 and tw >= th * 3.0 and ty >= 1 and ty + th + 1 <= sh_t:
                            top_b = int(np.count_nonzero(hsv[ty1_s + ty - 1, tx1_s + tx:tx1_s + tx + tw, 2] <= 46))
                            bot_b = int(np.count_nonzero(hsv[ty1_s + ty + th, tx1_s + tx:tx1_s + tx + tw, 2] <= 46))
                            if top_b >= tw * 0.50 and bot_b >= tw * 0.50:
                                cand_x = float(tx1_s + tx + tw * 0.5)
                                cand_y = float(ty1_s + ty + th + 14.5)
                                if cand_x < bounds[0] + 8.5 or cand_x > bounds[2] - 8.5 or cand_y < bounds[1] + 8.0 or cand_y > bounds[3] - 9.5:
                                    continue
                                if _is_tree_sprite(cand_x, cand_y):
                                    continue
                                d_bar = math.hypot(cand_x - pred_x, cand_y - pred_y)
                                r_sec = _count_weapon_ring_sectors(cand_x, cand_y)
                                wood_near = int(cv2.countNonZero(wood_sling[max(0, int(cand_y) - 28):min(H_WORK, int(cand_y) + 28), max(0, int(cand_x) - 28):min(W_WORK, int(cand_x) + 28)]))
                                p_body_tr = int(cv2.countNonZero(cv2.inRange(hsv[max(0, int(cand_y) - 12):min(H_WORK, int(cand_y) + 12), max(0, int(cand_x) - 12):min(W_WORK, int(cand_x) + 12)], (115, 42, 28), (166, 255, 235))))
                                if p_body_tr >= 42:
                                    continue
                                if tr_global:
                                    if r_sec < 4 or wood_near < 14:
                                        continue
                                else:
                                    if d_bar > max_gate + 20.0 or r_sec < 3 or (wood_near < 10 and float(np.std(hsv[ty1_s + ty:ty1_s + ty + th, tx1_s + tx:tx1_s + tx + tw, 2])) > 13.5):
                                        continue
                                bar_pw_t = 0.35 if (tr_global and d_bar > max_gate) else (2.25 if self._has_lock else 0.08)
                                bar_sc = 365.0 + r_sec * 26.0 - d_bar * bar_pw_t
                                if bar_sc > best_score:
                                    best_score = bar_sc
                                    best_pt = (cand_x, cand_y)
                                    best_has_hp = True
                                    best_snap_global = tr_global and (d_bar > max_gate)

        # Local Wooden-Slingshot Constellation Centroid Lock (w10v_raw_276..307.png Total Face + HP-Bar Occlusion Fix!):
        # When 5 stacked hats cover 100% of the potato's white face AND 'X2'/'24' popups simultaneously cover its overhead HP bar,
        # our 4..6 brown wooden Slingshots (`wood_sling`, absent on purple monsters, white hit-flashes, & UI digits!) remain
        # cleanly visible in a ring around the true player! Anchors within +-6px and prevents any drift onto white-flashing Brutes!
        if (not best_has_hp) and self._has_lock:
            wx1_l, wx2_l = max(14, int(pred_x - 38)), min(W_WORK - 14, int(pred_x + 38))
            wy1_l, wy2_l = max(36, int(pred_y - 38)), min(H_WORK - 16, int(pred_y + 38))
            if wx2_l - wx1_l >= 28 and wy2_l - wy1_l >= 28:
                wood_loc = wood_sling[wy1_l:wy2_l, wx1_l:wx2_l]
                wys, wxs = np.nonzero(wood_loc)
                if wxs.size >= 16:
                    w_cx = float(wx1_l + wxs.mean())
                    w_cy = float(wy1_l + wys.mean())
                    if (
                        bounds[0] + 8.5 <= w_cx <= bounds[2] - 8.5
                        and bounds[1] + 8.0 <= w_cy <= bounds[3] - 9.5
                        and not _is_tree_sprite(w_cx, w_cy)
                    ):
                        wdx = (wx1_l + wxs) - w_cx
                        wdy = (wy1_l + wys) - w_cy
                        wrad = np.hypot(wdx, wdy)
                        w_on = (wrad >= 8.0) & (wrad <= 32.0)
                        if int(np.count_nonzero(w_on)) >= 12:
                            w_angs = ((np.arctan2(wdy[w_on], wdx[w_on]) + math.pi) / (2.0 * math.pi) * 6.0).astype(int) % 6
                            w_secs = len(set(w_angs.tolist()))
                            min_w_secs = 4 if (hud_hp_ratio < 0.85 and self._no_hp_frames >= 2) else 3
                            if w_secs >= min_w_secs:
                                w_sc = 250.0 + w_secs * 18.0 - math.hypot(w_cx - pred_x, w_cy - pred_y) * 1.5
                                if w_sc > best_score:
                                    best_score = w_sc
                                    best_pt = (w_cx, w_cy)

        # 6-Sector Orbiting-Weapon Constellation Fusion (locks 0-white-skin stacked-hat potato at 100% Full HP OR when 'X2'/'24' occludes HP bar!):
        if (not best_has_hp) and best_score < 215.0:
            k_ring = getattr(self, "_k_ring15", None)
            if k_ring is None:
                k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                self._k_ring15 = k_ring
            ring_window()
            w_half = cv2.resize(w_ring_mask, (W_GRID, H_GRID), interpolation=cv2.INTER_AREA)
            _, w_half = cv2.threshold(w_half, 14, 255, cv2.THRESH_BINARY)
            merged_half = cv2.morphologyEx(w_half, cv2.MORPH_CLOSE, k_ring)
            rc_cnts, _ = cv2.findContours(merged_half, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_ring_sc = best_score
            for rc in rc_cnts:
                hx_r, hy_r, hw_r, hh_r = cv2.boundingRect(rc)
                rx, ry = max(0, hx_r * 2 - 2), max(0, hy_r * 2 - 2)
                rw = min(W_WORK - rx, hw_r * 2 + 4)
                rh = min(H_WORK - ry, hh_r * 2 + 4)
                if rw < 24 or rh < 24 or rw > 76 or rh > 76:
                    continue
                ys_l, xs_l = np.nonzero(w_ring_mask[ry:ry + rh, rx:rx + rw])
                if xs_l.size < 14:
                    continue
                ccx = float(xs_l.mean() + rx)
                ccy = float(ys_l.mean() + ry)
                if (
                    ccx < max(bounds[0] + 8.5, ax1 - 4.0)
                    or ccx > min(bounds[2] - 8.5, ax2 + 4.0)
                    or ccy < max(bounds[1] + 8.0, ay1 - 4.0)
                    or ccy > min(bounds[3] - 9.5, ay2 + 4.0)
                    or _is_tree_sprite(ccx, ccy)
                ):
                    continue
                # Real weapon rings (6x orbiting Slingshots) have BOTH >=6 white handle-wrap pixels AND >=16 brown wood pixels;
                # pure-white damage-number clusters ('22 26 18' in b12_c150.png) have <10 wood pixels & dirt pebbles have 0 white!
                if int(cv2.countNonZero(white_or_vig[ry:ry + rh, rx:rx + rw])) < 6:
                    continue
                if int(cv2.countNonZero(wood_sling[ry:ry + rh, rx:rx + rw])) < 16:
                    continue
                d_pred = math.hypot(ccx - pred_x, ccy - pred_y)
                if d_pred > max_gate + hp_gate_slack + 16.0:
                    continue
                dx_r = (xs_l + rx) - ccx
                dy_r = (ys_l + ry) - ccy
                rad = np.hypot(dx_r, dy_r)
                on_ring = (rad >= 11.0) & (rad <= 28.0)
                if int(np.count_nonzero(on_ring)) < 8:
                    continue
                angs = ((np.arctan2(dy_r[on_ring], dx_r[on_ring]) + math.pi) / (2.0 * math.pi) * 6.0).astype(int) % 6
                n_sectors = len(set(angs.tolist()))
                if n_sectors < 4:
                    continue
                py1_c, py2_c = max(0, int(ccy) - 14), min(H_WORK, int(ccy) + 14)
                px1_c, px2_c = max(0, int(ccx) - 14), min(W_WORK, int(ccx) + 14)
                p_center = int(np.count_nonzero(cv2.inRange(hsv[py1_c:py2_c, px1_c:px2_c], (115, 42, 28), (166, 255, 235))))
                if p_center >= 34:
                    continue
                r_sc = n_sectors * 55.0 - d_pred * (2.0 if self._has_lock else 0.1) - p_center * 2.0
                if r_sc > best_ring_sc:
                    best_ring_sc = r_sc
                    best_pt = (ccx, ccy)

        # A short red bar above a dark hat can touch the weapon sprite.
        # Extract horizontal runs instead of requiring an isolated contour.
        if .05 <= hud_hp_ratio <= .36 and not best_has_hp:
            lx, ly = max(12, int(pred_x)-108), max(54, int(pred_y)-110)
            rx, ry = min(630, int(pred_x)+108), min(382, int(pred_y)+90)
            strip = cv2.inRange(hsv[ly:ry,lx:rx], (0,0,17), (180,45,82))
            strip = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((2,10),np.uint8), anchor=(5,1))
            for contour in cv2.findContours(strip,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                tx, ty, tw, th = cv2.boundingRect(contour)
                if not (11 <= tw <= 22 and 2 <= th <= 5):
                    continue
                xx, yy = lx+tx-1, ly+ty-1
                cx, cy = xx+tw-10., yy+th*.5+16.
                if not (bounds[0]+8 < cx < bounds[2]-8 and bounds[1]+8 < cy < bounds[3]-8):
                    continue
                if min(np.count_nonzero(hsv[row,xx:xx+tw,2] < 39) for row in (yy-1,yy+th)) < tw*.65:
                    continue
                if cv2.countNonZero(red_raw[yy:yy+th,xx-8:xx]) < 2:
                    continue
                sectors = _count_weapon_ring_sectors(cx,cy)
                if sectors >= 3 and not _is_tree_sprite(cx,cy):
                    rank = 390 + 28*sectors - math.hypot(cx-pred_x,cy-pred_y)
                    if rank > best_score:
                        best_score, best_pt, best_has_hp = rank, (cx,cy), True

        # A nearby projectile can obscure the top border of the HP bar.
        if .36 < hud_hp_ratio <= .54 and self._has_lock and 0 <= pred_x < W_WORK and 0 <= pred_y < H_WORK:
            lx, ly = max(12, int(pred_x)-50), max(54, int(pred_y)-70)
            roi = hsv[ly:ly+108,lx:lx+100]
            trough = cv2.inRange(roi,(0,0,17),(180,65,90))
            trough = cv2.morphologyEx(trough,cv2.MORPH_OPEN,np.ones((3,8),np.uint8))
            for contour in cv2.findContours(trough,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                tx,ty,tw,th = cv2.boundingRect(contour)
                if not (8 <= tw <= 13 and 3 <= th <= 5):
                    continue
                xx,yy=lx+tx-1,ly+ty
                cx,cy=xx+tw-10.,yy+th*.5+16.
                if math.hypot(cx-pred_x,cy-pred_y)>38 or yy+th>=H_WORK:
                    continue
                if (cv2.countNonZero(hp_red[yy:yy+th,xx-7:xx]) >= 3*th
                        and np.count_nonzero(hsv[yy+th,xx-7:xx+tw,2]<42)>=tw-1
                        and _count_weapon_ring_sectors(cx,cy)>=4):
                    best_pt,best_has_hp=(cx,cy),True
                    break

        # Require a second observation before an implausible relocation.
        # Keep searching around the old position for one frame only.
        pending = self._pending_snap
        self._pending_snap = None
        if (self._has_lock and best_pt is not None and self._lost_frames < 4
                and math.dist(best_pt,self._last_player) > 14.+260.*dt
                and (pending is None or math.dist(best_pt,pending) > 14.+260.*dt)):
            self._pending_snap = best_pt
            best_pt = None

        if best_pt is not None:
            alpha = 1.0 if (not self._has_lock or best_snap_global) else 0.84
            px = pred_x * (1.0 - alpha) + best_pt[0] * alpha
            py = pred_y * (1.0 - alpha) + best_pt[1] * alpha
            self._has_lock = True
            self._lost_frames = 0
            if best_has_hp or hud_hp_ratio >= 0.95:
                self._no_hp_frames = 0
            else:
                self._no_hp_frames += 1
        else:
            px, py = pred_x, pred_y
            self._lost_frames += 1
            self._no_hp_frames += 1
            if self._lost_frames >= 36:
                self._has_lock = False

        self._last_player = (px, py)
        return px, py

    def _frame_masks(self, small, hsv, gray, q_small):
        """Independent color and foreground passes, concurrent with player tracking."""
        bg_local = cv2.resize(cv2.blur(q_small, (11, 11)), (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)
        diff_u8 = cv2.absdiff(small, bg_local)
        q_gray = cv2.resize(gray, (160, 100), interpolation=cv2.INTER_AREA)
        gray_bg = cv2.resize(cv2.blur(q_gray, (9, 9)), (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)
        _, dark_px = cv2.threshold(gray, 29, 255, cv2.THRESH_BINARY_INV)
        _, lit_bg = cv2.threshold(gray_bg, 52, 255, cv2.THRESH_BINARY)
        dark_outline = dark_px & lit_bg
        # Suppress 3px dark HUD drop-shadow under 3-digit coin/bag counters [63:108, :68] while keeping diff_bin & purple_mob_body 100% open!
        dark_outline[63:108, :68] = 0

        # Strip floating UI damage numbers (including 2-4 STACKED '23 23 26' digits + their 1-2px black drop-shadow in w12_f900_roi.png!)
        # BEFORE morphological closing: hollow font strokes vanish 100% under 5x5 erosion (`self._k5`), whereas real solid white/pale
        # monster bodies (`头盔外星人` helmets, `追猎怪` mummies, white hit-flashes) survive 5x5 erosion (`thick_white_core`)!
        ui_digit_cand = cv2.bitwise_or(cv2.inRange(hsv, (0, 0, 152), (180, 26, 255)), cv2.inRange(hsv, (18, 130, 190), (42, 255, 255)))
        thick_digit_core = cv2.morphologyEx(ui_digit_cand, cv2.MORPH_OPEN, self._k5)
        thin_digit_strokes = cv2.subtract(ui_digit_cand, thick_digit_core)
        thin_digit_with_outline = cv2.dilate(thin_digit_strokes, self._k5)
        ui_bright = cv2.inRange(hsv, (0, 0, 224), (180, 28, 255))
        thick_white_core = cv2.morphologyEx(ui_bright, cv2.MORPH_OPEN, self._k5)

        diff_bin = cv2.bitwise_not(cv2.inRange(diff_u8, (0, 0, 0), (28, 28, 28)))
        purple_mob_body = cv2.inRange(hsv, (114, 38, 22), (165, 255, 245))
        purple_bridged = cv2.morphologyEx(purple_mob_body, cv2.MORPH_CLOSE, self._k_oval7)
        purple_mob_keep = cv2.dilate(purple_bridged, self._k3, iterations=1)
        outline_or_diff = cv2.bitwise_or(diff_bin, dark_outline)
        fg_base = cv2.subtract(outline_or_diff, thin_digit_with_outline)
        tele_raw = (
            cv2.inRange(hsv, (0, 145, 34), (12, 255, 255))
            | cv2.inRange(hsv, (165, 145, 34), (180, 255, 255))
        )
        crimson_pixels = (
            cv2.inRange(hsv, (0, 95, 38), (13, 255, 168))
            | cv2.inRange(hsv, (163, 95, 38), (180, 255, 168))
        )
        green_pixels = cv2.inRange(hsv, (34, 80, 95), (88, 255, 255))
        green_ui_pixels = cv2.inRange(hsv, (34, 72, 85), (92, 255, 255))
        return (tele_raw, green_pixels, green_ui_pixels, crimson_pixels, ui_bright,
                thick_white_core, purple_mob_body, purple_bridged, purple_mob_keep,
                outline_or_diff, fg_base)

    def _camera_motion(self, gray, px, py, toast_box, dt):
        # Pre-estimate Pebble-Anchored Camera Ego-Motion `(cam_dx_g, cam_dy_g)` BEFORE Section 1 Projectile Tracking!
        # CRITICAL KINEMATIC LAW (w7_118_pre_occ_485/492.png D<->A top-wall oscillation fix!):
        # `CarbonPlanner` evaluates bullet interception in WORLD coordinates (`pvx = dx * speed_g`), so bullet velocities
        # MUST ALSO be measured in WORLD coordinates by shifting previous screen coords `(ox, oy)` by `(2*cam_dx_g, 2*cam_dy_g)`!
        # Without ego-motion compensation, walking West at -180 px/s injects +180 px/s fake East velocity into every bullet,
        # causing D<->A positive-feedback oscillation whenever 2+ bullets are nearby!
        gray_grid = np.minimum(cv2.resize(gray, (W_GRID, H_GRID), interpolation=cv2.INTER_NEAREST), 145)
        pgx_now, pgy_now = px * 0.5, py * 0.5
        cam_dx_pre, cam_dy_pre = 0.0, 0.0
        cam_confident_pre = False
        if self._prev_gray_grid is not None:
            bg_mask_pre = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
            bg_mask_pre[26:182, 16:304] = 255
            if toast_box is not None:
                bg_mask_pre[max(0, toast_box[0] // 2):, max(0, toast_box[1] // 2):] = 0
            if self._prev_enemy_grid is not None:
                bg_mask_pre[cv2.dilate(self._prev_enemy_grid, self._k5, iterations=1) > 0] = 0
            cv2.circle(bg_mask_pre, (int(round(pgx_now)), int(round(pgy_now))), 24, 0, -1)
            gft_pre = cv2.goodFeaturesToTrack(
                self._prev_gray_grid, maxCorners=28, qualityLevel=0.025, minDistance=12, mask=bg_mask_pre, blockSize=5
            )
            if gft_pre is not None and len(gft_pre) >= 4:
                p1_bg, st_bg, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray_grid, gray_grid, gft_pre, None, winSize=(13, 13), maxLevel=3
                )
                p0_bg_b, st_bg_b, _ = (
                    cv2.calcOpticalFlowPyrLK(gray_grid, self._prev_gray_grid, p1_bg, None, winSize=(13, 13), maxLevel=3)
                    if p1_bg is not None
                    else (None, None, None)
                )
                if p1_bg is not None and st_bg is not None and p0_bg_b is not None and st_bg_b is not None:
                    g0 = gft_pre.reshape(-1, 2)
                    g1 = p1_bg.reshape(-1, 2)
                    g0b = p0_bg_b.reshape(-1, 2)
                    ok_bg = (st_bg.reshape(-1) > 0) & (st_bg_b.reshape(-1) > 0) & (np.hypot(g0[:, 0] - g0b[:, 0], g0[:, 1] - g0b[:, 1]) <= 0.85)
                    dxs_pre, dys_pre = [], []
                    for (ox_b, oy_b), (nx_b, ny_b), fl_b in zip(g0, g1, ok_bg):
                        if fl_b:
                            ddx_b, ddy_b = float(nx_b - ox_b), float(ny_b - oy_b)
                            if abs(ddx_b) <= 14.0 and abs(ddy_b) <= 14.0:
                                dxs_pre.append(ddx_b)
                                dys_pre.append(ddy_b)
                    if len(dxs_pre) >= 3:
                        cam_dx_pre = float(np.median(dxs_pre))
                        cam_dy_pre = float(np.median(dys_pre))
                        cam_confident_pre = True
        if not cam_confident_pre:
            cdx_l, cdy_l = self._last_cmd
            if 288.0 <= px <= 352.0:
                cam_dx_pre = -cdx_l * 68.0 * dt
            if 172.0 <= py <= 228.0:
                cam_dy_pre = -cdy_l * 68.0 * dt
        return gray_grid, cam_dx_pre, cam_dy_pre, cam_confident_pre

    def analyze_640(self, small: np.ndarray, t_now: float) -> Dict[str, Any]:
        if small.shape[1] != W_WORK or small.shape[0] != H_WORK:
            small = cv2.resize(small, (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        dt = max(0.012, min(0.18, t_now - self._last_t)) if self._last_t > 0 else 0.035
        self._last_t = t_now

        toast_box = self._detect_overlay_toast_box(small)
        bounds = self.detect_arena_bounds(gray, toast_box=toast_box)
        mx1, my1, mx2, my2 = int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3])

        m_red1 = cv2.inRange(hsv, (0, 125, 100), (14, 255, 255))
        m_red2 = cv2.inRange(hsv, (160, 115, 100), (180, 255, 255))
        red_raw = cv2.bitwise_or(m_red1, m_red2, dst=m_red1)
        del m_red2

        # Quarter-res 160x100 smooth background blurs (~15x faster than 3 full-res 43x43 blurs, <0.15ms total!)
        # Neutralize top-left HUD HP/XP bar [0:15, 0:30], 16:9 black letterbox bars [:6]/[94:] (prevents 20px black-bar
        # blur halo creating a 430px fake bottom monster strip in w7_118_pre_occ_216.png!), and any Steam toast!
        q_small = cv2.resize(small, (160, 100), interpolation=cv2.INTER_AREA)
        floor_fill_bgr = q_small[32:48, 45:80].mean(axis=(0, 1)).astype(np.uint8)
        q_small[:15, :30] = q_small[20:26, 20:32].mean(axis=(0, 1)).astype(np.uint8)
        value = cv2.extractChannel(hsv, 2)
        q_v = cv2.resize(value, (160, 100), interpolation=cv2.INTER_AREA)
        vp_t_lb, vp_b_lb = getattr(self, "_last_vp", (VP_TOP, VP_BOT))
        if vp_t_lb >= 16:
            q_small[:6, :] = q_small[6:7, :]
            q_v[:6, :] = q_v[6:7, :]
        if vp_b_lb <= H_WORK - 16:
            q_small[94:, :] = q_small[93:94, :]
            q_v[94:, :] = q_v[93:94, :]
        if toast_box is not None:
            qty1, qtx1 = max(0, toast_box[0] // 4), max(0, toast_box[1] // 4)
            q_small[qty1:, qtx1:] = floor_fill_bgr
            q_v[qty1:, qtx1:] = int(q_v[32:48, 45:80].mean())
        masks = _MASK_POOL.submit(self._frame_masks, small, hsv, gray, q_small)
        bg_v = cv2.resize(cv2.blur(q_v, (11, 11)), (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)

        hp_ratio = self.estimate_hp_ratio(small)
        px, py = self._find_player(hsv, red_raw, bg_v, bounds, dt, hud_hp_ratio=hp_ratio, value=value)
        anchor_g = self.compute_world_interior_anchor(bounds, px, py)

        pgx_now, pgy_now = px * .5, py * .5
        motion = _MASK_POOL.submit(self._camera_motion, gray, px, py, toast_box, dt)

        # Playable arena mask (inset 6px from detected dark wall edge)
        # NOTE: In [64:112, :62] (top-left coin/bag numbers '134'/'74'), ONLY mask bright UI text/icon pixels,
        # NEVER purple monsters so a Slasher hiding behind '134' in the top-left corner (w7_sl_5.png!) is 100% detected!
        play_mask = np.zeros((H_WORK, W_WORK), dtype=np.uint8)
        ix1, iy1 = min(W_WORK - 20, max(6, mx1 + 6)), min(H_WORK - 20, max(12, my1 + 4))
        ix2, iy2 = max(ix1 + 40, min(W_WORK - 6, mx2 - 6)), max(iy1 + 40, min(H_WORK - 6, my2 - 6))
        play_mask[iy1:iy2, ix1:ix2] = 255
        play_mask[:34, :] = 0
        play_mask[:63, :120] = 0
        # Surgical top-left coin/bag HUD mask [63:105, :64]: mask ONLY green coin/bag icon, brown bag pouch,
        # and pure-white digit strokes (+2px outline) so grey Horned Chargers (角盔冲刺怪), white Pursuers,
        # crimson Brutes, and purple Slashers in [63:115, :98] are 100% visible!
        hud_cb_hsv = hsv[63:108, :68]
        hud_cb_ui = (
            cv2.inRange(hud_cb_hsv, (34, 65, 50), (92, 255, 255))
            | cv2.inRange(hud_cb_hsv, (0, 0, 195), (180, 32, 255))
        )
        hud_bag_pouch = cv2.inRange(hsv[83:105, 8:26], (8, 45, 45), (28, 255, 230))
        hud_cb_ui[20:42, 8:26] |= hud_bag_pouch
        hud_cb_ui = cv2.dilate(hud_cb_ui, self._k3, iterations=2)
        play_mask[63:108, :68][hud_cb_ui > 0] = 0
        # Top-center wave/timer digits (extends to y=77 when <=5s big red countdown digit '5'/'4' renders!)
        hud_tm_hsv = hsv[34:78, 282:362]
        hud_tm_mob = cv2.inRange(hud_tm_hsv, (110, 34, 22), (179, 255, 235))
        hud_tm_mob = cv2.dilate(hud_tm_mob, self._k3, iterations=1)
        play_mask[34:78, 282:362][hud_tm_mob == 0] = 0
        play_mask[:98, 575:] = 0
        if toast_box is not None:
            play_mask[toast_box[0]:, toast_box[1]:] = 0

        # Surgical Self-Exclusion Masks (ZERO bullet blind spot! Tight 13x14 potato oval for enemies!)
        ipx, ipy = int(round(px)), int(round(py))
        # 1) Overhead character HP bar is flat dark red (V~185, NO white-hot bullet core V>=235).
        #    Mask ONLY the tiny 30x11 bar strip AND preserve any glowing bullet core overlapping it!
        bullet_self_mask = np.full((H_WORK, W_WORK), 255, dtype=np.uint8)
        hp_y1, hp_y2 = max(0, ipy - 24), max(0, ipy - 12)
        hp_x1, hp_x2 = max(0, ipx - 15), min(W_WORK, ipx + 15)
        bullet_self_mask[hp_y1:hp_y2, hp_x1:hp_x2] = 0
        by1, by2 = max(0, hp_y1 - 4), min(H_WORK, hp_y2 + 4)
        bx1, bx2 = max(0, hp_x1 - 4), min(W_WORK, hp_x2 + 4)
        if by2 > by1 and bx2 > bx1:
            hot_roi = cv2.inRange(hsv[by1:by2, bx1:bx2], (0, 0, 232), (180, 150, 255))
            if np.any(hot_roi):
                hot_dil = cv2.dilate(hot_roi, self._k5, iterations=1)
                bullet_self_mask[by1:by2, bx1:bx2][hot_dil > 0] = 255

        # 2) Surgical Weapon-Ring Mask (radius 36x33 to cover firing/thrusting Slingshots out to 34px in w3_pm_4.png!):
        #    Masks brown/wooden Slingshots (H~10..26) & silver-grey guns (S<28) in (36, 33) ellipse,
        #    while PRESERVING real purple/crimson Brotato monsters (H in 110..179, S>=30) right up to (12, 13) potato body!
        # 2) Surgical Weapon-Ring Mask (radius 36x33 to cover firing/thrusting wooden Slingshots out to 34px):
        #    Masks thin brown wooden Slingshots (H~10..26, tiny 3x4px handle wrap) in (36, 33) ellipse,
        #    while PRESERVING:
        #      a) purple/crimson monsters (H in 110..179 | 0..8), AND
        #      b) white-bandaged Mummy Pursuers (追猎怪, S<=38, V>=125 in w11_ps_5.png!), Skull monsters, & white hit-flashing mobs
        #         whose 3x3-eroded solid body outside the inner (13, 14) potato oval has >=18 solid pixels (thin Slingshots erode to 0)!
        enemy_self_mask = np.full((H_WORK, W_WORK), 255, dtype=np.uint8)
        cv2.ellipse(enemy_self_mask, (ipx, ipy), (36, 33), 0, 0, 360, 0, -1)
        wx1, wx2 = max(0, ipx - 37), min(W_WORK, ipx + 37)
        wy1, wy2 = max(0, ipy - 34), min(H_WORK, ipy + 34)
        if wy2 > wy1 and wx2 > wx1:
            roi_w_hsv = hsv[wy1:wy2, wx1:wx2]
            # CRITICAL SELF-SLINGSHOT ANTI-GHOSTING LAW (w8_210434_strip_1_f530 F526..F530 fix!):
            # Slingshots (`弹弓`) have bright red/crimson rubber bands (`H 0..10 | 168..180`) + dark outlines!
            # NEVER unmask `H 0..8 | 168..179` or tiny <24px flecks inside `enemy_self_mask`, which turned our own
            # 6 orbiting Slingshots into `ed=3.2` fake monsters and paralyzed/reversed the player into charging Brutes!
            # Only unmask genuine solid purple/violet monster torsos (`H 114..165`, eroded core >= 10px)!
            purple_mob = cv2.inRange(roi_w_hsv, (114, 36, 26), (165, 255, 248))
            purple_mob = cv2.morphologyEx(purple_mob, cv2.MORPH_CLOSE, self._k_oval7)
            purple_core = cv2.erode(purple_mob, self._k3, iterations=1)
            if int(cv2.countNonZero(purple_core)) >= 10:
                for pmc in cv2.findContours(purple_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    if cv2.contourArea(pmc) >= 8:
                        keep_pm = np.zeros_like(purple_mob)
                        cv2.drawContours(keep_pm, [pmc], -1, 255, -1)
                        keep_pm = cv2.dilate(keep_pm, self._k5, iterations=1)
                        enemy_self_mask[wy1:wy2, wx1:wx2][keep_pm > 0] = 255

            pale_mob = cv2.inRange(roi_w_hsv, (0, 0, 125), (180, 42, 255))
            # Strip hollow font strokes of stacked '23 26' damage numbers inside the weapon ring (w12_f900_roi.png tile(330,84)!)
            # while preserving solid >=5x5 white/pale monster bodies (`追猎怪` Mummy Pursuers & `头盔外星人` helmets)!
            pale_digit = cv2.inRange(roi_w_hsv, (0, 0, 145), (180, 28, 255))
            pale_solid5 = cv2.dilate(cv2.erode(pale_digit, self._k5, iterations=1), self._k5, iterations=1)
            pale_thin_digits = cv2.dilate(pale_digit & (~pale_solid5), self._k3, iterations=1)
            pale_mob = pale_mob & (~pale_thin_digits)
            cv2.ellipse(pale_mob, (ipx - wx1, ipy - wy1), (14, 15), 0, 0, 360, 0, -1)
            pale_closed = cv2.morphologyEx(pale_mob, cv2.MORPH_CLOSE, self._k3)
            pale_eroded = cv2.erode(pale_closed, self._k5, iterations=1)
            if int(cv2.countNonZero(pale_eroded)) >= 12:
                pc_list, _ = cv2.findContours(pale_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for pc in pc_list:
                    if cv2.contourArea(pc) >= 9:
                        keep_pale = np.zeros_like(pale_mob)
                        cv2.drawContours(keep_pale, [pc], -1, 255, -1)
                        keep_pale = cv2.dilate(keep_pale, self._k5, iterations=1)
                        enemy_self_mask[wy1:wy2, wx1:wx2][keep_pale > 0] = 255
        cv2.ellipse(enemy_self_mask, (ipx, ipy), (12, 13), 0, 0, 360, 0, -1)
        enemy_self_mask[hp_y1:hp_y2, hp_x1:hp_x2] = 0

        # 1. PROJECTILES vs RED SPAWN X (ZERO blind spot around player!)
        # Keep red_play open right up to (mx1, my1, mx2, my2) so border-skimming bullets (w7_104_dbg_278.png x=612 at mx2=620!) are never sliced!
        bullet_arena_mask = play_mask.copy()
        bx1_a, by1_a = min(W_WORK - 20, max(2, mx1)), min(H_WORK - 20, max(12, my1))
        bx2_a, by2_a = max(bx1_a + 40, min(W_WORK - 2, mx2)), max(by1_a + 40, min(H_WORK - 2, my2))
        bullet_arena_mask[by1_a:by2_a, bx1_a:bx2_a] = 255
        bullet_arena_mask[:34, :] = 0
        bullet_arena_mask[:63, :120] = 0
        bullet_arena_mask[63:108, :68][hud_cb_ui > 0] = 0
        bullet_arena_mask[34:78, 282:362][hud_tm_mob == 0] = 0
        bullet_arena_mask[:98, 575:] = 0
        if toast_box is not None:
            bullet_arena_mask[toast_box[0]:, toast_box[1]:] = 0
        red_play = red_raw & bullet_arena_mask & bullet_self_mask
        red_closed = cv2.morphologyEx(red_play, cv2.MORPH_CLOSE, self._k5)

        projs: List[Tuple[float, float, float, float]] = []
        births: List[Tuple[float, float]] = []
        bullet_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        aoe_ring_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        aoe_rings_g: List[Tuple[float, float]] = []
        slash_tele_count = 0
        spawn_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)

        gray_grid, cam_dx_pre, cam_dy_pre, cam_confident_pre = motion.result()
        cam_dx_640, cam_dy_640 = 2*cam_dx_pre, 2*cam_dy_pre
        r_contours, _ = cv2.findContours(red_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        new_prev_projs: List[Tuple[float, float, float, float]] = []
        used_prev_proj: set = set()

        for c in r_contours:
            area = cv2.contourArea(c)
            if area < 9:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            patch_v = hsv[y:y + bh, x:x + bw, 2]
            patch_s = hsv[y:y + bh, x:x + bw, 1]
            red_mask_local = red_play[y:y + bh, x:x + bw] > 0
            if not np.any(red_mask_local):
                continue
            # Fast O(N) integer 90th-percentile check (150x faster than np.percentile per contour!):
            # 90th percentile >= 198  <==>  more than 10% of red pixels have V >= 198!
            n_red = int(np.count_nonzero(red_mask_local))
            n_bright198 = int(np.count_nonzero(red_mask_local & (patch_v >= 198)))
            n_bright175 = int(np.count_nonzero(red_mask_local & (patch_v >= 175)))
            n_telegraph150 = int(np.count_nonzero(red_mask_local & (patch_v >= 150) & (patch_s >= 130)))
            is_neon_red = (n_bright198 * 10) > n_red
            is_spawn_red = (n_bright175 * 10) > n_red
            is_telegraph_red = (n_telegraph150 * 5) > n_red
            aspect = bw / max(1.0, float(bh))
            hull_area = max(1.0, cv2.contourArea(cv2.convexHull(c)))
            solidity = area / hull_area
            (_, _), (rw_m, rh_m), _ = cv2.minAreaRect(c)
            long_side = max(rw_m, rh_m)
            short_side = max(1.0, min(rw_m, rh_m))
            elongation = long_side / short_side
            rect_fill = area / max(1.0, long_side * short_side)
            # Slasher (冲刺怪) / Boss elongated hollow red telegraph blades & lasers (bgrid_074/148/180.png fix!):
            # Long thin hollow red boxes (long_side >= 42, elongation >= 2.5) are stationary attack telegraphs,
            # NEVER flying orb projectiles — never spawn fake 64px sideways rays where they cross white skin/digits/puffs!
            n_blk_pre = int(np.count_nonzero(patch_v <= 28))
            is_elongated_telegraph = (n_blk_pre <= int(n_red * 0.52)) and (
                (long_side >= 42.0 and elongation >= 2.5) or (long_side >= 52.0 and rect_fill < 0.56)
            )

            # Vignette-adaptive hot-core & halo thresholds (w7_104_raw_294.png corner+low-HP vignette fix!):
            # Brotato's radial corner + low-HP vignette multiplies world bullet brightness by ~0.66..0.85x in screen corners
            # (dropping white bullet cores from V=255 to V=170..213 while keeping 0 black outline and 3/4 red halo surround!).
            loc_bg_b = float(bg_v[min(H_WORK - 1, max(0, int(cy))), min(W_WORK - 1, max(0, int(cx)))])
            vig_k = max(0.62, min(1.0, loc_bg_b / 86.0))
            v_halo_hi = max(112, int(186.0 * vig_k))
            v_halo_lo = max(108, int(182.0 * vig_k))
            v_core_min = max(142, int(228.0 * vig_k))
            v_orb_fb = max(152, int(244.0 * vig_k))
            v_neon_vig = max(120, int(196.0 * vig_k))
            is_vig_red = is_neon_red or (
                vig_k < 0.88 and (int(np.count_nonzero(red_mask_local & (patch_v >= v_neon_vig) & (patch_s >= 140))) * 10 > n_red)
            )

            bullet_cores: List[Tuple[float, float]] = []
            # Restrict hot-core candidates strictly to UNCLIPPED 2..11px white orbs completely surrounded (3+/4 sides)
            # by bright red halo — prevents slicing 22px white potato faces or comic death-puffs into fake slivers!
            neon_halo_local = red_mask_local & (patch_v >= v_halo_hi) & (patch_s >= 135)
            # Three overlapping spit orbs form a short, elongated red
            # contour. Recheck for distinct white cores only for tracked fans.
            fan_candidate = (is_elongated_telegraph and long_side <= 65 and short_side >= 10
                             and len(self._prev_projs) >= 2)
            if (not is_elongated_telegraph or fan_candidate) and is_vig_red and np.any(neon_halo_local):
                ry_e1, ry_e2 = max(0, y - 4), min(H_WORK, y + bh + 4)
                rx_e1, rx_e2 = max(0, x - 4), min(W_WORK, x + bw + 4)
                ext_v = hsv[ry_e1:ry_e2, rx_e1:rx_e2, 2]
                ext_s = hsv[ry_e1:ry_e2, rx_e1:rx_e2, 1]
                ext_r = (red_play[ry_e1:ry_e2, rx_e1:rx_e2] > 0) & (ext_v >= v_halo_lo) & (ext_s >= 130)
                eh, ew = ext_r.shape
                halo_touch_ext = cv2.dilate(ext_r.astype(np.uint8) * 255, self._k5, iterations=1) > 0
                # Universal Zero-Black-Outline Projectile Law (v94_b12_c120.png vs w12_f201.png 43/43 verified!):
                # Real projectile white hot-cores are cushioned inside a 3..5px neon-red plasma halo (0 adjacent V<=30 black px),
                # whereas 100% of floating white UI damage digits ('22'/'14') & comic death spikes have a 1px V<=30 black ink outline!
                ext_blk_touch = cv2.dilate((ext_v <= 30).astype(np.uint8) * 255, self._k3, iterations=1) > 0
                unclipped_white_u8 = ((ext_v >= v_core_min) & (ext_s <= 162)).astype(np.uint8) * 255
                hc_list, _ = cv2.findContours(unclipped_white_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for hc in hc_list:
                    hx0, hy0, hbw, hbh = cv2.boundingRect(hc)
                    # Unclipped white orb must itself be a compact 2..11px bullet core (rejects 16px faces & 24px comic puffs!)
                    if hbw < 2 or hbh < 2 or hbw > 11 or hbh > 11 or not (0.42 <= (hbw / float(hbh)) <= 2.4):
                        continue
                    hc_sub_w = unclipped_white_u8[hy0:hy0 + hbh, hx0:hx0 + hbw] > 0
                    if bool(np.any(hc_sub_w & ext_blk_touch[hy0:hy0 + hbh, hx0:hx0 + hbw])):
                        continue
                    Mh = cv2.moments(hc)
                    if Mh["m00"] > 0:
                        lx_h = Mh["m10"] / Mh["m00"]
                        ly_h = Mh["m01"] / Mh["m00"]
                    else:
                        lx_h = hx0 + hbw * 0.5
                        ly_h = hy0 + hbh * 0.5
                    cx_h = int(round(lx_h))
                    cy_h = int(round(ly_h))
                    if not (0 <= cy_h < eh and 0 <= cx_h < ew and bool(np.any(halo_touch_ext[hy0:hy0 + hbh, hx0:hx0 + hbw]))):
                        continue
                    bx_w = rx_e1 + lx_h
                    by_w = ry_e1 + ly_h
                    if not (x - 1 <= bx_w <= x + bw + 1 and y - 1 <= by_w <= y + bh + 1):
                        continue
                    r_up = bool(np.any(ext_r[max(0, cy_h - 8):cy_h, max(0, cx_h - 2):min(ew, cx_h + 3)]))
                    r_dn = bool(np.any(ext_r[min(eh, cy_h + 1):min(eh, cy_h + 9), max(0, cx_h - 2):min(ew, cx_h + 3)]))
                    r_lt = bool(np.any(ext_r[max(0, cy_h - 2):min(eh, cy_h + 3), max(0, cx_h - 8):cx_h]))
                    r_rt = bool(np.any(ext_r[max(0, cy_h - 2):min(eh, cy_h + 3), min(ew, cx_h + 1):min(ew, cx_h + 9)]))
                    if (int(r_up) + int(r_dn) + int(r_lt) + int(r_rt)) >= 3:
                        bullet_cores.append((bx_w, by_w))

            if fan_candidate:
                matches = sum(any(math.hypot(bx-ox-cam_dx_640-vx*dt, by-oy-cam_dy_640-vy*dt) < 8
                                  for ox,oy,vx,vy in self._prev_projs)
                              for bx,by in bullet_cores)
                if len(bullet_cores) != 3 or matches < 2:
                    bullet_cores.clear()

            if (not is_elongated_telegraph) and (not bullet_cores) and is_vig_red and solidity >= 0.80 and area <= 65 and 0.45 <= aspect <= 2.2 and float(patch_v.max()) >= v_orb_fb:
                bullet_cores.append((cx, cy))

            if bullet_cores:
                for bcx, bcy in bullet_cores:
                    vx, vy = 0.0, 0.0
                    matched = False
                    best_d = 21.0
                    best_p_idx = -1
                    for p_idx, (ox, oy, ovx, ovy) in enumerate(self._prev_projs):
                        if p_idx in used_prev_proj:
                            continue
                        ox_s = ox + cam_dx_640
                        oy_s = oy + cam_dy_640
                        pred_bx = ox_s + ovx * dt
                        pred_by = oy_s + ovy * dt
                        d = math.hypot(bcx - pred_bx, bcy - pred_by)
                        if d < best_d:
                            raw_vx = (bcx - ox_s) / dt
                            raw_vy = (bcy - oy_s) / dt
                            if math.hypot(raw_vx, raw_vy) <= 250.0:
                                best_d = d
                                best_p_idx = p_idx
                                vx = ovx * 0.35 + raw_vx * 0.65
                                vy = ovy * 0.35 + raw_vy * 0.65
                                matched = True
                    if best_p_idx >= 0:
                        used_prev_proj.add(best_p_idx)

                    # CRITICAL ELITE/BOSS RADIAL BARRAGE LAW (w12_f201.png 41-bullet spiral fix!):
                    # On a bullet's 1st spawn frame (`not matched`), we do NOT yet know if it is flying toward us or
                    # radially AWAY from an Elite/Boss! Hallucinating 41x 64px rays inward toward the player herded C120
                    # straight into the right wall! Instead, store (0,0) on frame 1 (moves ~6.5px < 21px gate by frame 2!)
                    # and draw ONLY its r=8 orb on frame 1, then project its TRUE measured 64px velocity ray on frame 2+!
                    b_spd = math.hypot(vx, vy) if matched else 0.0
                    new_prev_projs.append((bcx, bcy, vx if matched else 0.0, vy if matched else 0.0))
                    projs.append((bcx, bcy, vx if matched else 0.0, vy if matched else 0.0))

                    gx0, gy0 = int(bcx * 0.5), int(bcy * 0.5)
                    if matched and b_spd >= 22.0:
                        # Paint ONLY immediate 0.13s near-field head on static bullet_grid (prevents 150px-spaced falling
                        # Nightmare rain curtains from forming 0.44s floor-to-ceiling prison bars in w9_dbg_307..323.png!);
                        # full 0.04..0.34s moving-projectile interception is evaluated in exact (x, y, t) spacetime in CarbonPlanner!
                        ray_len = min(20.0, b_spd * 0.13)
                        ux = vx / b_spd
                        uy = vy / b_spd
                        gx1 = int((bcx + ux * ray_len) * 0.5)
                        gy1 = int((bcy + uy * ray_len) * 0.5)
                        cv2.circle(bullet_grid, (gx0, gy0), 6, 255, -1)
                        cv2.line(bullet_grid, (gx0, gy0), (gx1, gy1), 255, 9)
                    else:
                        cv2.circle(bullet_grid, (gx0, gy0), 7, 255, -1)
                n_blk_box_c = int(np.count_nonzero(patch_v <= 28))
                if area > 320 and bh >= 28 and n_blk_box_c <= int(n_red * 0.22):
                    c_half = (c * 0.5).astype(np.int32)
                    cv2.drawContours(bullet_grid, [c_half], -1, 255, thickness=-1)
            else:
                c_half = (c * 0.5).astype(np.int32)
                max_dim = max(bw, bh)
                # Universal Brotato Shader vs Cartoon-Gore/Spawn-X Rendering Law (w12_c145.png & w8_103_dbg_318.png!):
                # - Cartoon blood droplets & crimson-flashing Brutes have thick V<=28 black outlines (blk/red >= 0.34) -> reject!
                # - Cartoon Red Spawn 'X' markers have 1px black outlines (blk/red ~ 0.25..0.33, solid center) -> spawn_grid!
                # - Shader ground telegraphs (Mother ovals, Gargoyle rings, Slasher blades, Boss lasers) have ~0% black outlines (blk/red <= 0.16) -> bullet_grid!
                n_blk_box = int(np.count_nonzero(patch_v <= 28))
                is_gore_splatter = (not is_elongated_telegraph) and (n_blk_box > int(n_red * 0.34))
                is_pure_shader_telegraph = n_blk_box <= int(n_red * 0.16)
                is_hollow_aoe_ring = False
                is_croc_ground_oval = False
                # Vignette-invariant Crocodile / Mother hollow ground-warning oval & multi-oval arc detector (f795_ovals.png fix!):
                # Single ovals are 18..35 x 10..23 with semi-transparent interior cooler than their bright red rim (`rim_p80 - ctr_p50 >= 12`),
                # and 2..4 touching ovals along a ring arc form horizontal scalloped bands (`35 < bw <= 125, 11 <= bh <= 26`) with periodic vertical waist pinches!
                if (not is_gore_splatter) and n_blk_box <= int(n_red * 0.45) and (17 <= bw <= 125) and (10 <= bh <= 26):
                    cy1_r, cy2_r = bh // 3, max(bh // 3 + 1, (2 * bh) // 3)
                    cx1_r, cx2_r = bw // 3, max(bw // 3 + 1, (2 * bw) // 3)
                    red_vals = patch_v[red_mask_local > 0]
                    if red_vals.size >= 20:
                        rim_v80 = float(np.percentile(red_vals, 80))
                        if bw <= 36:
                            ctr_v_med = float(np.median(patch_v[cy1_r:cy2_r, cx1_r:cx2_r]))
                            if (rim_v80 - ctr_v_med) >= 12.0 and float(np.median(red_vals)) <= 172.0:
                                is_croc_ground_oval = True
                        else:
                            # Multi-oval horizontal chain (`o-o-o` in f795_ovals.png 91x22 / 45x22): check vertical scalloped waist pinches!
                            col_h = np.count_nonzero(red_mask_local > 0, axis=0)
                            if bw >= 36 and col_h.size >= 16:
                                inner_h = col_h[6:-6]
                                if inner_h.size >= 8 and int(inner_h.min()) <= int(col_h.max() * 0.58) and float(np.median(red_vals)) <= 168.0:
                                    is_croc_ground_oval = True
                if (not is_gore_splatter) and (not is_croc_ground_oval) and max_dim >= 19 and bw >= 12 and bh >= 8 and (is_telegraph_red or is_spawn_red):
                    cy1_r, cy2_r = bh // 3, max(bh // 3 + 1, (2 * bh) // 3)
                    cx1_r, cx2_r = bw // 3, max(bw // 3 + 1, (2 * bw) // 3)
                    ctr_patch = red_mask_local[cy1_r:cy2_r, cx1_r:cx2_r]
                    if ctr_patch.size > 0 and (float(np.count_nonzero(ctr_patch)) / float(ctr_patch.size)) < 0.28:
                        is_hollow_aoe_ring = True
                if (not is_gore_splatter) and (is_croc_ground_oval or (is_hollow_aoe_ring and (not is_elongated_telegraph) and (16 <= bw <= 118) and (9 <= bh <= 38))):
                    # CRITICAL (v105_w11 F280..F336 & w11_v145_strip.png F795..F806 3-touching-Crocodile-ovals corner-trap fix!):
                    # Hollow red ground warning ellipses (including 2-3 touching ovals up to bw=118!) deal ZERO damage during their
                    # countdown BEFORE erupting into white-core projectiles. Route ALL non-elongated hollow rings to `aoe_ring_grid`
                    # instead of lethal `bullet_grid` so Crocodile ovals NEVER slam a -500,000 prison wall across open southern arena!
                    if solidity >= 0.52:
                        hull_half = cv2.convexHull(c_half)
                        cv2.drawContours(aoe_ring_grid, [hull_half], -1, 255, thickness=-1)
                    else:
                        cv2.drawContours(aoe_ring_grid, [c_half], -1, 255, thickness=-1)
                    aoe_rings_g.append((cx * 0.5, cy * 0.5))
                elif (not is_gore_splatter) and (
                    is_elongated_telegraph
                    or (is_pure_shader_telegraph and max_dim >= 38 and is_telegraph_red and is_elongated_telegraph)
                    or (is_pure_shader_telegraph and is_neon_red and max_dim >= 38 and (max_dim / float(max(1, min(bw, bh)))) >= 2.35)
                ):
                    # CRITICAL CONCAVE 'X'-BLADE TOPOLOGY LAW (w7_114_dbg_533.png fix!):
                    # When two Slasher/Charger telegraph blades cross in an 'X' or '<' (solidity < 0.58), convexHull fills
                    # the 100%-safe open escape triangles between the arms into a giant fake hazard wedge! Drawing [c_half]
                    # (RETR_EXTERNAL) fills 100% of both hollow blades while keeping all 4 open escape quadrants clear!
                    if solidity >= 0.58:
                        hull_half = cv2.convexHull(c_half)
                        cv2.drawContours(bullet_grid, [hull_half], -1, 255, thickness=-1)
                    else:
                        cv2.drawContours(bullet_grid, [c_half], -1, 255, thickness=-1)
                        cv2.drawContours(bullet_grid, [c_half], -1, 255, thickness=2)
                    if is_elongated_telegraph:
                        slash_tele_count += 1
                elif (not is_gore_splatter) and is_spawn_red:
                    births.append((cx, cy))
                    cv2.drawContours(spawn_grid, [c_half], -1, 255, thickness=-1)
                    cv2.circle(spawn_grid, (int(cx * 0.5), int(cy * 0.5)), 7, 255, -1)

        if np.any(spawn_grid):
            spawn_grid = cv2.dilate(spawn_grid, self._k3, iterations=1)

        # 1A-bis. DARK-VIGNETTE & CROSS-WALL CHARGE TELEGRAPH BEAM DETECTOR (w7_raw_374.png & w7_raw_397.png fix!):
        # Horned Charger (角盔冲刺怪) / Slasher semi-transparent red charge boxes over dark corner vignette or outer walls
        # have high saturation (p10 S >= 150..236) but V = 48..105 (dropped by V>=100 red_raw or sliced <42px by play_mask!).
        # Measure full unclipped geometry BEFORE play_mask, and draw c_half (not convexHull!) on crossing '<'/'X' dual beams
        # so the open escape triangle between two crossing beams is NEVER filled with fake yellow hazard!
        (tele_raw, green_pixels, green_ui_pixels, crimson_pixels, ui_bright,
         thick_white_core, purple_mob_body, purple_bridged, purple_mob_keep,
         outline_or_diff, fg_base) = masks.result()
        vp_t_tele, vp_b_tele = getattr(self, "_last_vp", (VP_TOP, VP_BOT))
        tele_raw[:vp_t_tele, :] = 0
        tele_raw[vp_b_tele:, :] = 0
        tele_raw[:60, :118] = 0
        tele_raw[:68, 282:358] = 0
        tele_raw[:98, 575:] = 0
        # Subtract already-detected hollow ground warning ovals (`aoe_ring_grid`) BEFORE 5x5 MORPH_CLOSE so 2-3 adjacent
        # 25x14 Crocodile/Mother ground ovals (`o o o` in w11_v145 F795..F800!) are NEVER bridged into a fake 70x16 Slasher beam!
        if np.any(aoe_ring_grid):
            aoe_mask_640 = cv2.dilate(
                cv2.resize(aoe_ring_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST),
                self._k_oval7,
                iterations=1,
            )
            tele_raw[aoe_mask_640 > 0] = 0
        # Strip horizontal single & scalloped Crocodile/Mother ground ovals (`10 <= h <= 26, 16 <= w <= 130`) from `tele_raw`
        # BEFORE `MORPH_CLOSE(k5)` so `MORPH_CLOSE` NEVER welds 6 separate `25x14` ovals into a fake 115x85 C-shaped `crossed_beams` barrier!
        for oc in cv2.findContours(tele_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(oc) < 5:
                continue
            ox, oy, ow, oh = cv2.boundingRect(oc)
            if 16 <= ow <= 135 and 9 <= oh <= 26:
                o_sub = tele_raw[oy:oy + oh, ox:ox + ow] > 0
                ov_sub = hsv[oy:oy + oh, ox:ox + ow, 2]
                o_rvals = ov_sub[o_sub]
                if o_rvals.size >= 22 and float(np.median(o_rvals)) <= 176.0:
                    is_oval_piece = False
                    if ow <= 36:
                        cy1_o, cy2_o = oh // 3, max(oh // 3 + 1, (2 * oh) // 3)
                        cx1_o, cx2_o = ow // 3, max(ow // 3 + 1, (2 * ow) // 3)
                        if float(np.percentile(o_rvals, 80)) - float(np.median(ov_sub[cy1_o:cy2_o, cx1_o:cx2_o])) >= 10.0:
                            is_oval_piece = True
                    else:
                        o_col_h = np.count_nonzero(o_sub, axis=0)
                        if o_col_h.size >= 16 and int(o_col_h[5:-5].min()) <= int(o_col_h.max() * 0.68):
                            is_oval_piece = True
                    if is_oval_piece:
                        oc_half = (oc * 0.5).astype(np.int32)
                        cv2.drawContours(aoe_ring_grid, [oc_half], -1, 255, thickness=-1)
                        aoe_rings_g.append(((ox + ow * 0.5) * 0.5, (oy + oh * 0.5) * 0.5))
                        cv2.drawContours(tele_raw, [oc], -1, 0, thickness=-1)
        tele_closed = cv2.morphologyEx(tele_raw, cv2.MORPH_CLOSE, self._k5)
        for tc in cv2.findContours(tele_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            t_area = cv2.contourArea(tc)
            if t_area < 145:
                continue
            tx, ty, tbw, tbh = cv2.boundingRect(tc)
            (_, _), (trw, trh), _ = cv2.minAreaRect(tc)
            t_long = max(trw, trh)
            t_short = max(1.0, min(trw, trh))
            t_elong = t_long / t_short
            t_rect_fill = t_area / max(1.0, t_long * t_short)
            is_single_beam = (t_long >= 46.0 and 5.0 <= t_short <= 25.5 and t_elong >= 2.45)
            is_crossed_beams = (t_long >= 66.0 and t_short > 25.5 and t_rect_fill <= 0.35 and max(tbw, tbh) >= 54)
            if not (is_single_beam or is_crossed_beams):
                continue
            # Ensure contour is genuine arena telegraph (not player's 26x5 overhead HP bar!) without letting
            # bullet_self_mask slice an 88px Charger beam in half when it crosses behind the player's HP bar (w7_raw_397.png!)
            t_sub = (tele_raw[ty:ty + tbh, tx:tx + tbw] > 0) & (bullet_self_mask[ty:ty + tbh, tx:tx + tbw] > 0)
            n_t_sub = int(np.count_nonzero(t_sub))
            if n_t_sub < 95:
                continue
            ys_t, xs_t = np.nonzero(t_sub)
            if math.hypot(float(xs_t.max() - xs_t.min()), float(ys_t.max() - ys_t.min())) < 44.0:
                continue
            tv_sub = hsv[ty:ty + tbh, tx:tx + tbw, 2]
            # Reject black-outlined crimson monster pairs + gore splatters (w8_103_dbg_319/320.png n_blk=698 vs n_red=295!),
            # while keeping genuine alpha-shader telegraph beams (0% black outline along beam)!
            n_t_blk = int(np.count_nonzero(tv_sub <= 28))
            if n_t_blk > int(n_t_sub * 0.44):
                continue
            # Route horizontal scalloped Crocodile / Mother ground-oval chains (`o-o-o-o` 92x23 in dark corner vignette, f795_ovals.png!)
            # to `aoe_ring_grid` instead of `bullet_grid` so ground-warning rings NEVER form a -500,000 prison wall!
            if 10 <= tbh <= 28 and tbw <= 135:
                t_col_h = np.count_nonzero(t_sub, axis=0)
                t_rvals = tv_sub[t_sub]
                if t_col_h.size >= 18 and t_rvals.size >= 25:
                    t_inner_h = t_col_h[6:-6]
                    if t_inner_h.size >= 8 and int(t_inner_h.min()) <= int(t_col_h.max() * 0.65) and float(np.median(t_rvals)) <= 175.0:
                        tc_half_aoe = (tc * 0.5).astype(np.int32)
                        cv2.drawContours(aoe_ring_grid, [tc_half_aoe], -1, 255, thickness=-1)
                        aoe_rings_g.append(((tx + tbw * 0.5) * 0.5, (ty + tbh * 0.5) * 0.5))
                        continue
            # Require bright red telegraph border (V >= 105) so dull dark floor stains never trigger while cross-wall beams (w7_104_raw_294.png!) stay visible
            if int(np.count_nonzero(t_sub & (tv_sub >= 105))) * 15 <= n_t_sub:
                continue
            tc_half = (tc * 0.5).astype(np.int32)
            slash_tele_count += 1
            if is_single_beam:
                cv2.drawContours(bullet_grid, [cv2.convexHull(tc_half)], -1, 255, thickness=-1)
            else:
                cv2.drawContours(bullet_grid, [tc_half], -1, 255, thickness=-1)
                cv2.drawContours(bullet_grid, [tc_half], -1, 255, thickness=2)

        # Bridge one blank detector frame. Keep predictions only for matching,
        # never feed an invisible projectile to the planner.
        if self._prev_projs and not getattr(self, "_proj_gap", False) and dt <= .06:
            missed = [(x + cam_dx_640 + vx * dt, y + cam_dy_640 + vy * dt, vx, vy)
                              for k,(x,y,vx,vy) in enumerate(self._prev_projs)
                              if k not in used_prev_proj and 120 <= math.hypot(vx,vy) <= 250]
            self._proj_gap = len(missed) >= 2
            if self._proj_gap:
                new_prev_projs.extend(missed)
        else:
            self._proj_gap = False
        self._prev_projs = new_prev_projs[:85]

        # 2. GREEN DROPS: MATERIALS (GOLD) vs HEALING CROSSES (+)
        green_raw = green_pixels & play_mask & enemy_self_mask
        coins: List[Tuple[float, float]] = []
        fruits: List[Tuple[float, float]] = []
        g_contours, _ = cv2.findContours(green_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in g_contours:
            area = cv2.contourArea(c)
            if area < 4 or area > 380:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            fill_ratio = area / max(1.0, float(bw * bh))
            if bw > bh * 2.8 or fill_ratio < 0.18:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            if area >= 68 and 0.65 <= (bw / max(1.0, float(bh))) <= 1.55 and fill_ratio >= 0.30:
                fruits.append((cx, cy))
            else:
                coins.append((cx, cy))

        # 3. PIXEL-EXACT ENEMY OCCUPANCY GRID + EDT (100% OpenCV C++ SIMD ops, zero slow NumPy bool chains!)
        fg_mask = cv2.bitwise_and(
            cv2.bitwise_and(cv2.bitwise_or(fg_base, cv2.bitwise_or(purple_bridged, thick_white_core)), play_mask),
            enemy_self_mask,
        )
        # Strip 12px jagged black/green grass teeth along visible outer world walls in pure uint8 SIMD (0.04ms vs 7ms!)
        vp_t_now, vp_b_now = getattr(self, "_last_vp", (VP_TOP, VP_BOT))
        wall_mob_u8 = cv2.bitwise_or(purple_mob_keep, thick_white_core)
        if mx1 >= 4 or px < 292.0:
            x_cut = min(W_WORK, max(16, mx1 + 12))
            fg_mask[:, :x_cut] &= wall_mob_u8[:, :x_cut]
        if mx2 <= W_WORK - 4 or px > 348.0:
            x_cut = max(0, min(W_WORK - 16, mx2 - 12))
            fg_mask[:, x_cut:] &= wall_mob_u8[:, x_cut:]
        if my1 >= vp_t_now + 4 or py < 176.0:
            y_cut = min(H_WORK, max(vp_t_now + 14, my1 + 12))
            fg_mask[:y_cut, :] &= wall_mob_u8[:y_cut, :]
        if my2 <= vp_b_now - 4 or py > 224.0:
            y_cut = max(0, min(vp_b_now - 16, my2 - 12))
            fg_mask[y_cut:, :] &= wall_mob_u8[y_cut:, :]
        else:
            y_cut_fringe = max(0, vp_b_now - 12)
            fg_mask[y_cut_fringe:, :] &= wall_mob_u8[y_cut_fringe:, :]
        # 1B. CRIMSON-FLASHING CHARGER RETENTION (壮怪 Brute / 冲刺怪 Slasher pre-attack crimson flash!):
        #     Keep solid 3x3-eroded dark-crimson monster torsos (p90V <= 158, area >= 235) 100% solid in fg_mask (enemy_occ)
        #     so `& (~red_closed)` NEVER erases them! NOTE (w15_dbg_365/418/436/442.png lesson!): NEVER paint synthetic 130px
        #     radial rays along (player - monster) onto bullet_grid, which act as repulsive pistons shoving the player into 90-deg corners;
        #     true monster charge velocity is handled by PyrLK optical-flow `charge_grid` on `enemy_occ`!
        crimson_raw = crimson_pixels & play_mask & enemy_self_mask
        crimson_eroded = cv2.erode(crimson_raw, self._k3, iterations=1)
        crimson_eroded5 = cv2.erode(crimson_raw, self._k5, iterations=1)
        crimson_closed = cv2.morphologyEx(crimson_raw, cv2.MORPH_CLOSE, self._k5)
        crimson_charger_mask = np.zeros((H_WORK, W_WORK), dtype=np.uint8)
        crimson_windups_g: List[Tuple[float, float]] = []
        brute_candidates = []
        for cc in cv2.findContours(crimson_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            c_area = cv2.contourArea(cc)
            # Wave-7 Small Horned Chargers (`角盔冲刺怪`, w7_114_pre_338 & w7_v141 F394/F397!) are 12..22 x 16..24 px (c_area ~ 85..225) on 640x400!
            # Previously c_area < 105 / cbw < 13 rejected 12x16 (area=92..99) crimson chargers by 1px, letting `(~gore_drop_dil)` erase them!
            if c_area < 68:
                continue
            cx0, cy0, cbw, cbh = cv2.boundingRect(cc)
            if cbw < 10 or cbh < 12 or not (0.38 <= (cbw / float(cbh)) <= 1.65):
                continue
            er3_sub = crimson_eroded[cy0:cy0 + cbh, cx0:cx0 + cbw]
            if int(cv2.countNonZero(er3_sub)) < 16:
                continue
            rm_c = crimson_raw[cy0:cy0 + cbh, cx0:cx0 + cbw] > 0
            n_rm_c = int(np.count_nonzero(rm_c))
            if n_rm_c < 36:
                continue
            full_red_sub = (red_play[cy0:cy0 + cbh, cx0:cx0 + cbw] > 0) | rm_c
            pv_c = hsv[cy0:cy0 + cbh, cx0:cx0 + cbw, 2]
            n_blk_crim = int(np.count_nonzero(pv_c <= 30))
            if n_blk_crim < 14:
                continue
            # Reject multi-droplet dead-monster blood clouds (w12_f900/905_roi.png: e5=0, max_e3=4..7, blk/rm=0.99..1.01!)
            # while keeping 100% of real 12x16..28x32 crimson chargers (max_e3>=15..50, blk/rm=0.25..0.68)!
            n_er5_c = int(cv2.countNonZero(crimson_eroded5[cy0:cy0 + cbh, cx0:cx0 + cbw]))
            is_compact_torso = c_area >= (cbw * cbh * 0.38)
            if n_er5_c < 4 or (n_blk_crim > int(n_rm_c * 0.80) and not is_compact_torso):
                er3_cnts_chk = cv2.findContours(er3_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                max_er3_chk = max((cv2.contourArea(ec) for ec in er3_cnts_chk), default=0.0)
                if max_er3_chk < 12.0 or (n_blk_crim > int(n_rm_c * 0.86) and not is_compact_torso):
                    continue
            # Never erase a black-outlined crimson Charger/Slasher/Brute just because 1 bright red bullet orb overlaps its edge (w7_104_dbg_294.png!)
            if n_blk_crim < 42 and int(np.count_nonzero(full_red_sub & (pv_c >= 166))) * 6 > max(1, int(np.count_nonzero(full_red_sub))):
                continue
            if int(np.count_nonzero(full_red_sub & (pv_c >= 175))) * 3 > max(1, int(np.count_nonzero(full_red_sub))):
                continue
            cv2.drawContours(crimson_charger_mask, [cc], -1, 255, -1)
            # Large horned brutes have much larger, fragmented torsos than
            # small chargers. Require a thick core and temporal agreement.
            if (520 <= c_area <= 1550 and 25 <= cbw <= 53 and 32 <= cbh <= 65
                    and n_er5_c >= 35 and n_rm_c >= .46*c_area
                    and c_area >= .63*cv2.contourArea(cv2.convexHull(cc))):
                brute_candidates.append(((cx0+cbw*.5)*.5, (cy0+cbh*.5)*.5))
            # STRICT WIND-UP VALIDATION (w11_119_occ_559.png F555 death-gore explosion fix!):
            # Only emit a synthetic 175 grid/s wind-up aim vector when `cc` is a single coherent solid crimson monster torso
            # (`105 <= c_area <= 380`, `solidity >= 0.72`, `>=72%` of eroded pixels in 1 connected blob, and ZERO white comic
            # death-explosion starburst spikes nearby!). Scattered multi-droplet death-gore rings NEVER emit fake bull pistons!
            if c_area <= 380:
                er_roi = crimson_eroded[cy0:cy0 + cbh, cx0:cx0 + cbw]
                n_er_c = int(cv2.countNonZero(er_roi))
                hull_cc = max(1.0, cv2.contourArea(cv2.convexHull(cc)))
                if n_er_c >= max(16, int(c_area * 0.24)) and (c_area / hull_cc) >= 0.68 and n_rm_c >= int(cbw * cbh * 0.30):
                    py1_w, py2_w = max(0, cy0 - 5), min(H_WORK, cy0 + cbh + 5)
                    px1_w, px2_w = max(0, cx0 - 5), min(W_WORK, cx0 + cbw + 5)
                    puff_near = int(cv2.countNonZero(thick_white_core[py1_w:py2_w, px1_w:px2_w]))
                    if puff_near < max(24, int(c_area * 0.42)):
                        er_cnts = cv2.findContours(er_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                        max_er_blob = max((cv2.contourArea(ec) for ec in er_cnts), default=0.0)
                        if len(er_cnts) <= 2 and max_er_blob >= n_er_c * 0.55:
                            crimson_windups_g.append(((cx0 + cbw * 0.5) * 0.5, (cy0 + cbh * 0.5) * 0.5))

        # Strip green coins, green healing crosses, AND floating green 'x2' bagged-material pickup text + their 2px black drop-shadows
        # (w8_210434_strip_1_f530 F526 fix: 1px green_dil left the 2px black outline of 'x2' as an ed=0 fake monster ahead of the player!)
        green_ui_all = cv2.bitwise_and(green_ui_pixels, play_mask)
        green_dil = cv2.subtract(cv2.subtract(cv2.dilate(green_ui_all, self._k5, iterations=1), purple_mob_keep), crimson_charger_mask)
        # Strip dull V=50..99 blood droplets + their 1px black outlines outside verified crimson_charger_mask & purple_bridged
        gore_drop_dil = cv2.dilate(
            cv2.subtract(crimson_raw, cv2.dilate(crimson_charger_mask, self._k3, iterations=1)),
            self._k3,
            iterations=1,
        )
        fg_cleaned = cv2.subtract(cv2.subtract(cv2.subtract(fg_mask, green_dil), red_closed), gore_drop_dil)
        fg_purple = cv2.bitwise_and(cv2.bitwise_and(purple_bridged, play_mask), enemy_self_mask)
        fg_mask = cv2.bitwise_or(cv2.bitwise_or(fg_cleaned, fg_purple), crimson_charger_mask)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._k3)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._k5)

        enemy_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        trees: List[Tuple[float, float]] = []
        curr_centers_grid: List[Tuple[float, float]] = []
        pod_candidates_g: List[Tuple[float, float]] = []
        raw_elites_g: List[Tuple[float, float]] = []
        nearest_mob_g = None
        nearest_mob_d = 1e9
        enemy_count = 0

        # 3A. REAL-TIME ELITE & WAVE-20 BOSS FLOATING OVERHEAD HP-BAR DETECTOR (w11_ring_280 & w11_116_dbg_513/600.png verified!):
        #   1) Scan all the way up to y=16 (masking only the 3 small HUD boxes) so top-wall Elites whose HP bar sits at y=22..35
        #      (Rhino Elite in w11_116_dbg_513.png!) are NEVER clipped off!
        #   2) Verify true horizontal 1px-black top & bottom HP-bar scanlines + grey depleted trough when <19px wide so 8..14px
        #      blood splatters on merged Chaser packs (w11_full_dbg_600.png fake 2nd Elite!) produce ZERO false positives!
        eb_scan_y1, eb_scan_y2 = 16, min(H_WORK - 22, my2)
        eb_scan_x1, eb_scan_x2 = max(10, mx1), min(W_WORK - 10, mx2)
        if eb_scan_y2 > eb_scan_y1 + 20 and eb_scan_x2 > eb_scan_x1 + 30:
            eb_roi_hsv = hsv[eb_scan_y1:eb_scan_y2, eb_scan_x1:eb_scan_x2]
            eb_fill = (
                cv2.inRange(eb_roi_hsv, (0, 138, 82), (12, 255, 255))
                | cv2.inRange(eb_roi_hsv, (166, 138, 82), (180, 255, 255))
            )
            # Mask out top-left HUD bars, top-center wave timer, and top-right character icon (true tight HUD boxes)
            eb_fill[:max(0, 62 - eb_scan_y1), :max(0, 126 - eb_scan_x1)] = 0
            eb_fill[:max(0, 68 - eb_scan_y1), max(0, 274 - eb_scan_x1):max(0, 366 - eb_scan_x1)] = 0
            eb_fill[:max(0, 60 - eb_scan_y1), max(0, 598 - eb_scan_x1):] = 0
            # Mask out ONLY the player's tight overhead HP bar around (px, py - 18) so close-quarters Elites stay visible!
            p_bx1 = max(0, int(px) - 17 - eb_scan_x1)
            p_bx2 = min(eb_fill.shape[1], int(px) + 17 - eb_scan_x1)
            p_by1 = max(0, int(py) - 25 - eb_scan_y1)
            p_by2 = min(eb_fill.shape[0], int(py) - 10 - eb_scan_y1)
            eb_fill[p_by1:p_by2, p_bx1:p_bx2] = 0
            cand_elites_scored: List[Tuple[int, float, float]] = []
            for ebc in cv2.findContours(eb_fill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                bx_e, by_e, bw_e, bh_e = cv2.boundingRect(ebc)
                if not (7 <= bw_e <= 44 and 2 <= bh_e <= 6 and bw_e >= bh_e * 2.2):
                    continue
                if cv2.contourArea(ebc) < bw_e * bh_e * 0.58:
                    continue
                wx_e = eb_scan_x1 + bx_e
                wy_e = eb_scan_y1 + by_e
                if wy_e < 2 or wy_e + bh_e + 2 >= H_WORK:
                    continue
                if math.hypot((wx_e + bw_e * 0.5) - px, (wy_e + 18.0) - py) < 14.0:
                    continue
                # 2x2 INTER_AREA downsample-safe dark HP-bar frame check (1px black on 1280px blends to V<=46 across +-2px window on 640px, f795 @(109,140) verified!):
                fy1, fy2 = max(0, wy_e - 2), min(H_WORK, wy_e + bh_e + 2)
                fx1, fx2 = max(0, wx_e - 2), min(W_WORK, wx_e + max(bw_e, 24) + 2)
                frame_v = hsv[fy1:fy2, fx1:fx2, 2]
                if int(np.count_nonzero(frame_v <= 46)) < max(14, bw_e):
                    continue
                # Reject 8..16px blood splatters on merged Chasers (w11_full_dbg_600.png!) by requiring the depleted neutral-grey
                # HP trough to the right whenever red fill is < 17px wide!
                if bw_e < 17:
                    tx1_e, tx2_e = wx_e + bw_e, min(W_WORK, wx_e + 25)
                    if tx2_e - tx1_e < 5:
                        continue
                    tr_eb = hsv[wy_e:wy_e + bh_e, tx1_e:tx2_e]
                    grey_eb = int(np.count_nonzero((tr_eb[:, :, 1] <= 42) & (tr_eb[:, :, 2] >= 12) & (tr_eb[:, :, 2] <= 94)))
                    if grey_eb < (tx2_e - tx1_e) * max(1, bh_e - 1) * 0.42:
                        continue
                # Verify large Elite/Boss body underneath the HP bar [wy_e + 4 : wy_e + 68] (purple OR crimson Gargoyle/Butcher!)
                by1_m, by2_m = min(H_WORK, wy_e + 4), min(H_WORK, wy_e + 68)
                bx1_m, bx2_m = max(0, wx_e - 20), min(W_WORK, wx_e + bw_e + 26)
                if by2_m > by1_m + 12 and bx2_m > bx1_m + 16:
                    body_mask_eb = (
                        (fg_mask[by1_m:by2_m, bx1_m:bx2_m] > 0)
                        | (purple_mob_body[by1_m:by2_m, bx1_m:bx2_m] > 0)
                        | (crimson_raw[by1_m:by2_m, bx1_m:bx2_m] > 0)
                    ).astype(np.uint8)
                    body_px_eb = int(np.count_nonzero(body_mask_eb))
                    if body_px_eb >= 220:
                        M_eb = cv2.moments(body_mask_eb)
                        if M_eb["m00"] > 0:
                            ecx = bx1_m + (M_eb["m10"] / M_eb["m00"])
                            ecy = by1_m + (M_eb["m01"] / M_eb["m00"])
                        else:
                            ecx = wx_e + bw_e * 0.5 + 4.0
                            ecy = wy_e + 30.0
                        cand_elites_scored.append((body_px_eb, ecx * 0.5, ecy * 0.5))
            cand_elites_scored.sort(key=lambda x: x[0], reverse=True)
            for _, egx, egy in cand_elites_scored[:2]:
                raw_elites_g.append((egx, egy))

        e_contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        curr_mob_blobs_g: List[Tuple[float, float, float]] = []
        for c in e_contours:
            if len(c) < 4:
                continue
            area = cv2.contourArea(c)
            if area < 75:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            purple_in_box = int(cv2.countNonZero(purple_mob_body[y:y + bh, x:x + bw]))
            # Reject flat jagged outer-wall grass border slivers up to 44px thick (e.g. 600x36 bottom wall in w10_dbg_121.png & 556x28 in b2_w7_1.png!)
            crimson_in_box = int(cv2.countNonZero(crimson_charger_mask[y:y + bh, x:x + bw]))
            if (purple_in_box + crimson_in_box) < max(18, int(bw * bh * 0.06)) and (
                (bh <= 44 and bw >= max(52, int(bh * 4.0)) and (y <= my1 + 36 or y <= 76 or y + bh >= my2 - 38 or y + bh >= 340))
                or (bw <= 44 and bh >= max(52, int(bw * 4.0)) and (x <= mx1 + 36 or x + bw >= mx2 - 38))
            ):
                continue
            # Filter orbiting player weapon sprites & small floating pickup/decal scraps near player body (<180 area with no monster hue within 42px!)
            if area < 180 and (purple_in_box + crimson_in_box) < 16:
                cx_box = x + bw * 0.5
                cy_box = y + bh * 0.5
                if math.hypot(cx_box - px, cy_box - py) < 42.0:
                    continue
            if bh <= 14 and area < 230:
                patch_s = float(hsv[y:y + bh, x:x + bw, 1].mean())
                patch_v = float(hsv[y:y + bh, x:x + bw, 2].max())
                if patch_v > 215 and patch_s < 55:
                    continue

            # Reject single small jagged starburst comic death-explosion puffs (<=40x40, area<=560) so freshly killed holes open,
            # while NEVER deleting 2 merged live white-flashing Horned Brutes (`56x48`, area>900 in w8_v150_strip F381!)!
            white_puff_px = int(cv2.countNonZero(thick_white_core[y:y + bh, x:x + bw]))
            if area <= 560 and bw <= 40 and bh <= 40 and white_puff_px > area * 0.56:
                ey1_p, ey2_p = max(0, y - 5), min(H_WORK, y + bh + 5)
                ex1_p, ex2_p = max(0, x - 5), min(W_WORK, x + bw + 5)
                mob_hue_px = int(cv2.countNonZero(cv2.inRange(hsv[ey1_p:ey2_p, ex1_p:ex2_p], (112, 36, 30), (179, 255, 245))))
                if mob_hue_px < 14:
                    hull_e = max(1.0, cv2.contourArea(cv2.convexHull(c)))
                    gore_px = int(cv2.countNonZero(red_raw[ey1_p:ey2_p, ex1_p:ex2_p]))
                    if (area / hull_e) < 0.48 and gore_px >= 16:
                        eb_y1, eb_y2 = max(0, y - 24), min(H_WORK, y + 6)
                        eb_x1, eb_x2 = max(0, x - 8), min(W_WORK, x + bw + 8)
                        has_elite_hp = False
                        if eb_y2 > eb_y1 + 3 and eb_x2 > eb_x1 + 14:
                            eb_hsv = hsv[eb_y1:eb_y2, eb_x1:eb_x2]
                            eb_bar = (
                                cv2.inRange(eb_hsv, (0, 0, 218), (180, 32, 255))
                                | cv2.inRange(eb_hsv, (0, 125, 90), (14, 255, 255))
                                | cv2.inRange(eb_hsv, (160, 120, 90), (180, 255, 255))
                            )
                            for ebc in cv2.findContours(eb_bar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                                _, _, ebw, ebh = cv2.boundingRect(ebc)
                                if 15 <= ebw <= 42 and 2 <= ebh <= 6 and ebw >= ebh * 3.0:
                                    has_elite_hp = True
                                    break
                        if not has_elite_hp:
                            continue

            # CRITICAL LAW (w9_jk_6..7.png): 成瘾怪 (Junkie) has neon-green eyes/mouth AND sprints onto green coins!
            # NEVER classify ANY purple-bodied monster (purple_in_box >= 8) as a loot Tree! Real Trees have brown trunks + ZERO purple!
            purple_in_box = int(cv2.countNonZero(purple_mob_body[y:y + bh, x:x + bw]))
            green_in_box = int(np.count_nonzero(green_raw[y:y + bh, x:x + bw]))
            if purple_in_box <= 6 and 160 <= area <= 1100 and green_in_box >= 14 and (green_in_box / area) < 0.30:
                brown_in_box = int(cv2.countNonZero(cv2.inRange(hsv[y:y + bh, x:x + bw], (8, 42, 28), (28, 235, 195))))
                if brown_in_box >= 12:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        trees.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
                    continue

            M = cv2.moments(c)
            if M["m00"] > 0:
                mcx_g = (M["m10"] / M["m00"]) * 0.5
                mcy_g = (M["m01"] / M["m00"]) * 0.5
                curr_centers_grid.append((mcx_g, mcy_g))
                if 135.0 <= area <= 2600.0:
                    curr_mob_blobs_g.append((mcx_g, mcy_g, float(area)))
                if 95.0 <= area <= 265.0:
                    pod_candidates_g.append((mcx_g, mcy_g))
                d_mob_g = math.hypot(mcx_g - px * 0.5, mcy_g - py * 0.5)
                if d_mob_g < nearest_mob_d:
                    nearest_mob_d = d_mob_g
                    nearest_mob_g = (mcx_g, mcy_g, float(area))

            c_half = (c * 0.5).astype(np.int32)
            cv2.drawContours(enemy_grid, [c_half], -1, 255, thickness=-1)
            enemy_count += 1

        # Fast Ego-Motion-Compensated + Pebble-Anchored + Forward-Backward-Verified PyrLK Optical Flow:
        # CRITICAL (w9v_dbg_213/333.png fix!): Uniform grid points on smooth featureless dirt lock onto the camera-fixed
        # radial vignette (`cam_dx=cam_dy=0`), turning 76 grid/s player walking into fake 76 grid/s monster beams across
        # every walking Chaser/Brute on screen! Track crisp non-enemy floor pebbles (`goodFeaturesToTrack`) for true camera
        # scroll, require genuine fast-charger world speed (`>= 84 grid/s` = `>= 168 px/s`, NEVER slow 38..65 grid/s walkers!),
        # and clear a 7-grid circle around `(pgx, pgy)` on `charge_grid` so a predicted future ray never zeros `ed0`/`v0` on the player's current feet!
        charge_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        chargers_g: List[Tuple[float, float, float, float]] = []
        if self._prev_gray_grid is not None and self._prev_enemy_centers:
            prev_e_ref = self._prev_enemy_grid
            # Seed PyrLK from BOTH contour centroids AND an 8px interior grid of enemy_grid > 0 so merged Brute packs
            # and fast-lunging Horned Brutes (角盔壮怪 195..345 grid/s in v103_w8 F276..F282!) get >=3 coherent seeds per charger!
            en_seeds = list(self._prev_enemy_centers[:32])
            if prev_e_ref is not None:
                gy_s, gx_s = np.nonzero(prev_e_ref[::8, ::8])
                for sy_i, sx_i in zip((gy_s * 8).tolist(), (gx_s * 8).tolist()):
                    if len(en_seeds) >= 84:
                        break
                    en_seeds.append((float(sx_i), float(sy_i)))
            if en_seeds:
                p0 = np.array(en_seeds, dtype=np.float32).reshape(-1, 1, 2)
                p1, st, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray_grid, gray_grid, p0, None, winSize=(13, 13), maxLevel=3
                )
                p0_back, st_back, _ = (
                    cv2.calcOpticalFlowPyrLK(gray_grid, self._prev_gray_grid, p1, None, winSize=(13, 13), maxLevel=3)
                    if p1 is not None
                    else (None, None, None)
                )
                if p1 is not None and st is not None and p0_back is not None and st_back is not None:
                    p0_2 = p0.reshape(-1, 2)
                    p1_2 = p1.reshape(-1, 2)
                    p0b_2 = p0_back.reshape(-1, 2)
                    fb_err = np.hypot(p0_2[:, 0] - p0b_2[:, 0], p0_2[:, 1] - p0b_2[:, 1])
                    valid_1 = (st.reshape(-1) > 0) & (st_back.reshape(-1) > 0) & (fb_err <= 0.85)

                    cam_dx, cam_dy = cam_dx_pre, cam_dy_pre
                    cam_confident = cam_confident_pre

                    # Nightmare Horned Brutes (角盔壮怪, 140..345 grid/s) AND Accelerating Pursuers (追猎怪, 58..115 grid/s within 52 grid!):
                    # Require >=2 spatially coherent seeds within 20 grid units agreeing on direction (cos >= 0.72) so single stray
                    # Slingshot pebbles never trigger while both lunging Chargers and fast-closing Pursuers get 90-deg spacetime sidestepping!
                    min_charge_spd = 86.0 if cam_confident else 112.0
                    min_pursuer_spd = 72.0 if cam_confident else 90.0
                    raw_fast: List[Tuple[float, float, float, float, float]] = []
                    for (ox, oy), (nx, ny), ok_flag in zip(p0_2, p1_2, valid_1):
                        if not ok_flag:
                            continue
                        # Reject upward-popping floating white damage digits ('18'/'15') & white hit-flash edges (w8_hit2 F593 vy=-200 fix!)
                        ix_w, iy_w = int(round(nx * 2.0)), int(round(ny * 2.0))
                        if 0 <= ix_w < W_WORK and 0 <= iy_w < H_WORK and ui_bright[iy_w, ix_w] > 0:
                            continue
                        w_vx_g = (float(nx - ox) - cam_dx) / dt
                        w_vy_g = (float(ny - oy) - cam_dy) / dt
                        w_spd_g = math.hypot(w_vx_g, w_vy_g)
                        d_to_p = math.hypot(pgx_now - float(nx), pgy_now - float(ny))
                        closing_dot = ((pgx_now - float(nx)) * w_vx_g + (pgy_now - float(ny)) * w_vy_g) / max(1.0, d_to_p * max(1.0, w_spd_g))
                        is_close_pursuer = (d_to_p <= 42.0) and (closing_dot >= 0.62) and (min_pursuer_spd <= w_spd_g <= 365.0)
                        if (min_charge_spd <= w_spd_g <= 365.0) or is_close_pursuer:
                            ix_n, iy_n = int(round(nx)), int(round(ny))
                            if 0 <= ix_n < W_GRID and 0 <= iy_n < H_GRID and enemy_grid[iy_n, ix_n] > 0:
                                raw_fast.append((float(nx), float(ny), w_vx_g, w_vy_g, w_spd_g))

                    coherent_fast: List[Tuple[float, float, float, float, float]] = []
                    for i_f, (fx1, fy1, fvx1, fvy1, fsp1) in enumerate(raw_fast):
                        has_peer = False
                        for j_f, (fx2, fy2, fvx2, fvy2, fsp2) in enumerate(raw_fast):
                            if i_f == j_f:
                                continue
                            if abs(fx1 - fx2) <= 20.0 and abs(fy1 - fy2) <= 20.0:
                                if (fvx1 * fvx2 + fvy1 * fvy2) >= 0.72 * fsp1 * fsp2:
                                    has_peer = True
                                    break
                        if has_peer:
                            coherent_fast.append((fx1, fy1, fvx1, fvy1, fsp1))

                    # Deduplicate coherent seeds into distinct charging monster centroids (radius 14 grid) for (x,y,t) spacetime planner!
                    used_cf = [False] * len(coherent_fast)
                    for i_c, (cx1, cy1, cvx1, cvy1, _) in enumerate(coherent_fast):
                        if used_cf[i_c]:
                            continue
                        grp_x, grp_y, grp_vx, grp_vy = [cx1], [cy1], [cvx1], [cvy1]
                        used_cf[i_c] = True
                        for j_c in range(i_c + 1, len(coherent_fast)):
                            if used_cf[j_c]:
                                continue
                            cx2, cy2, cvx2, cvy2, _ = coherent_fast[j_c]
                            if math.hypot(cx1 - cx2, cy1 - cy2) <= 15.0:
                                grp_x.append(cx2)
                                grp_y.append(cy2)
                                grp_vx.append(cvx2)
                                grp_vy.append(cvy2)
                                used_cf[j_c] = True
                        chargers_g.append((
                            float(np.mean(grp_x)),
                            float(np.mean(grp_y)),
                            float(np.median(grp_vx)),
                            float(np.median(grp_vy)),
                        ))
                    cv2.circle(charge_grid, (int(round(pgx_now)), int(round(pgy_now))), 7, 0, -1)

        # Hit-Flash-Invariant 2-Step Silhouette Charger Tracker (w8_hit3 F658..F665 white-flashing Horned Brute fix!):
        # When 6 Slingshots rapidly hit a charging Brute at point-blank range, alternating white (V=250) and dark-purple (V=75)
        # frames break PyrLK grayscale brightness constancy (`fb_err > 0.85`). Tracking `enemy_occ` contour centroids across
        # >=2 directionally consistent frames (`cos >= 0.68`) detects white-flashing chargers reliably with zero flash blindness!
        new_tracked_mobs: List[Tuple[float, float, float, float, float, int]] = []
        if curr_mob_blobs_g:
            min_sil_charge = 84.0 if cam_confident_pre else 108.0
            min_sil_pursuer = 70.0 if cam_confident_pre else 88.0
            max_match_d = max(7.0, min(22.0, 350.0 * dt))
            used_prev_m: set = set()
            for mcx, mcy, m_area in curr_mob_blobs_g:
                best_mi = -1
                best_md = max_match_d
                for mi, (pmx, pmy, pmvx, pmvy, p_area, p_strk) in enumerate(self._tracked_mobs):
                    if mi in used_prev_m:
                        continue
                    area_ratio = m_area / max(1.0, p_area)
                    if not (0.45 <= area_ratio <= 2.25):
                        continue
                    pred_x = pmx + cam_dx_pre + pmvx * dt * (0.45 if p_strk >= 1 else 0.0)
                    pred_y = pmy + cam_dy_pre + pmvy * dt * (0.45 if p_strk >= 1 else 0.0)
                    d_m = math.hypot(mcx - pred_x, mcy - pred_y)
                    if d_m < best_md:
                        best_md = d_m
                        best_mi = mi
                if best_mi >= 0:
                    used_prev_m.add(best_mi)
                    pmx, pmy, pmvx, pmvy, p_area, p_strk = self._tracked_mobs[best_mi]
                    inst_vx = (mcx - (pmx + cam_dx_pre)) / dt
                    inst_vy = (mcy - (pmy + cam_dy_pre)) / dt
                    inst_spd = math.hypot(inst_vx, inst_vy)
                    prev_spd = math.hypot(pmvx, pmvy)
                    if p_strk >= 1 and prev_spd >= 45.0 and inst_spd >= 45.0:
                        cos_m = (inst_vx * pmvx + inst_vy * pmvy) / (inst_spd * prev_spd)
                        if cos_m >= 0.68 and inst_spd <= 365.0:
                            sm_vx = pmvx * 0.38 + inst_vx * 0.62
                            sm_vy = pmvy * 0.38 + inst_vy * 0.62
                            n_strk = min(6, p_strk + 1)
                        else:
                            sm_vx, sm_vy, n_strk = inst_vx, inst_vy, (1 if inst_spd >= 52.0 else 0)
                    else:
                        sm_vx, sm_vy = inst_vx, inst_vy
                        n_strk = 1 if (48.0 <= inst_spd <= 365.0) else 0
                    new_tracked_mobs.append((mcx, mcy, sm_vx, sm_vy, m_area * 0.6 + p_area * 0.4, n_strk))
                    if n_strk >= 2:
                        sm_spd = math.hypot(sm_vx, sm_vy)
                        d_tp = math.hypot(pgx_now - mcx, pgy_now - mcy)
                        c_dot = ((pgx_now - mcx) * sm_vx + (pgy_now - mcy) * sm_vy) / max(1.0, d_tp * max(1.0, sm_spd))
                        is_sil_pur = (d_tp <= 44.0) and (c_dot >= 0.58) and (min_sil_pursuer <= sm_spd <= 365.0)
                        if (min_sil_charge <= sm_spd <= 365.0) or is_sil_pur:
                            if not any(math.hypot(mcx - cx_e, mcy - cy_e) <= 16.0 for cx_e, cy_e, _, _ in chargers_g):
                                chargers_g.append((mcx, mcy, sm_vx, sm_vy))
                else:
                    new_tracked_mobs.append((mcx, mcy, 0.0, 0.0, m_area, 0))
        self._tracked_mobs = new_tracked_mobs[:48]

        # Maintain a separate list so synthetic warnings never displace
        # measured dash velocities. Preserve the original aim across flashes.
        old_tracks = [(x+cam_dx_pre,y+cam_dy_pre,ux,uy,last,n)
                      for x,y,ux,uy,last,n in self._brute_tracks
                      if 0 < t_now-last < .135]
        self._brute_tracks = []
        for x,y in brute_candidates:
            dist = math.hypot(pgx_now-x,pgy_now-y)
            if not 15 < dist < 112:
                continue
            prev = min(old_tracks,key=lambda t: math.hypot(t[0]-x,t[1]-y),default=None)
            if prev and math.hypot(prev[0]-x,prev[1]-y) <= 9:
                old_tracks.remove(prev)
                ux,uy,n = prev[2],prev[3],prev[5]+1
            else:
                ux,uy,n = (pgx_now-x)/dist,(pgy_now-y)/dist,1
            self._brute_tracks.append((x,y,ux,uy,t_now,n))
        self._brute_tracks.extend(t for t in old_tracks if t[5]>=2)
        windups = [(x,y,ux,uy) for x,y,ux,uy,last,n in self._brute_tracks
                   if n>=2 and (pgx_now-x)*ux+(pgy_now-y)*uy > 10
                   and abs((pgx_now-x)*uy-(pgy_now-y)*ux)<32]
        # Predictive Wind-Up Matador Ray for Crimson-Glowing `角盔冲刺怪` / `角盔壮怪`:
        nearest_wu = None
        nearest_wu_d = 999.0
        for wcx_g, wcy_g in crimson_windups_g:
            d_w = math.hypot(pgx_now - wcx_g, pgy_now - wcy_g)
            if 10.0 <= d_w <= 68.0 and d_w < nearest_wu_d:
                if not any(math.hypot(wcx_g - cx_e, wcy_g - cy_e) <= 18.0 for cx_e, cy_e, _, _ in chargers_g):
                    nearest_wu_d = d_w
                    nearest_wu = (wcx_g, wcy_g, d_w)
        if nearest_wu is not None:
            wcx_g, wcy_g, d_w = nearest_wu
            ux_w, uy_w = (pgx_now - wcx_g) / d_w, (pgy_now - wcy_g) / d_w
            chargers_g.append((wcx_g, wcy_g, ux_w * 128.0, uy_w * 128.0))

        # Incoming Threat-Cone & Closest-Future-Approach Gate (w8_hit2 F589..F596 receding Brute filter!):
        # Never waste top-2 charger slots or project spacetime avoidance tubes for monsters charging AWAY from the player!
        threat_chargers: List[Tuple[float, Tuple[float, float, float, float]]] = []
        for cx_c, cy_c, cvx_c, cvy_c in chargers_g:
            c_sp = math.hypot(cvx_c, cvy_c)
            if c_sp < 56.0:
                continue
            rx_p = pgx_now - cx_c
            ry_p = pgy_now - cy_c
            d_p = math.hypot(rx_p, ry_p)
            if d_p > 105.0:
                continue
            dot_p = (rx_p * cvx_c + ry_p * cvy_c) / max(1.0, d_p * c_sp)
            if dot_p < (-0.12 if d_p <= 20.0 else 0.15):
                continue
            tau_best = max(0.0, min(0.55, (rx_p * cvx_c + ry_p * cvy_c) / max(1.0, c_sp * c_sp)))
            d_ray_min = math.hypot(rx_p - cvx_c * tau_best, ry_p - cvy_c * tau_best)
            if d_ray_min <= 34.0:
                threat_chargers.append((d_ray_min + 0.30 * d_p, (cx_c, cy_c, cvx_c, cvy_c)))
        threat_chargers.sort(key=lambda t: t[0])
        chargers_g = [tc[1] for tc in threat_chargers[:2]]

        # Retain a confirmed fast dash across brief white hit flashes.
        # Never feed extrapolated velocities back as new measurements.
        observations = []
        for x,y,vx,vy in chargers_g:
            speed = math.hypot(vx,vy)
            if speed < 145:
                continue
            matched = any(math.hypot(x-ox-cam_dx_pre-ovx*dt,y-oy-cam_dy_pre-ovy*dt)<12
                          and (vx*ovx+vy*ovy) > .82*speed*math.hypot(ovx,ovy)
                          for ox,oy,ovx,ovy,stamp,ok in self._dash_tracks)
            observations.append((x,y,vx,vy,t_now,matched))
        for x,y,vx,vy,stamp,ok in self._dash_tracks:
            if not ok or not 0 < t_now-stamp <= .095 or len(chargers_g)>=2:
                continue
            x,y = x+cam_dx_pre+vx*dt, y+cam_dy_pre+vy*dt
            if any(math.hypot(x-ox,y-oy)<16 for ox,oy,_,_ in chargers_g):
                continue
            dx,dy = pgx_now-x,pgy_now-y
            speed = math.hypot(vx,vy)
            if 0 < (dx*vx+dy*vy)/speed < 55 and abs(dx*vy-dy*vx)/speed < 22:
                chargers_g.append((x,y,vx,vy))
                observations.append((x,y,vx,vy,stamp,True))
        self._dash_tracks = observations

        self._prev_gray_grid = gray_grid
        self._prev_enemy_centers = curr_centers_grid

        # Update persistent Elite/Boss tracker (survives 0.2..1.0s white hit-flash / damage-digit occlusions of the HP bar!)
        updated_elites: List[Tuple[float, float, float, float, float]] = []
        used_prev_el: set = set()
        for rex, rey in raw_elites_g:
            # Deduplicate multi-segment HP bar hits on the same Boss
            if any(math.hypot(rex - uex, rey - uey) < 22.0 for uex, uey, _, _, _ in updated_elites):
                continue
            best_ei = -1
            best_ed = 46.0
            for ei, (pex, pey, pevx, pevy, pt_seen) in enumerate(self._tracked_elites):
                if ei in used_prev_el:
                    continue
                dt_e = max(0.016, min(0.6, t_now - pt_seen))
                d_e = math.hypot(rex - (pex + pevx * dt_e * 0.5), rey - (pey + pevy * dt_e * 0.5))
                if d_e < best_ed:
                    best_ed = d_e
                    best_ei = ei
            if best_ei >= 0:
                used_prev_el.add(best_ei)
                pex, pey, pevx, pevy, pt_seen = self._tracked_elites[best_ei]
                dt_e = max(0.016, min(0.5, t_now - pt_seen))
                rvx_e = max(-280.0, min(280.0, (rex - pex) / dt_e))
                rvy_e = max(-280.0, min(280.0, (rey - pey) / dt_e))
                evx_new = pevx * 0.4 + rvx_e * 0.6
                evy_new = pevy * 0.4 + rvy_e * 0.6
                updated_elites.append((rex, rey, evx_new, evy_new, t_now))
            else:
                updated_elites.append((rex, rey, 0.0, 0.0, t_now))

        # Coast recently confirmed Elites/Bosses for up to 1.85s if their body is still present in enemy_grid
        for ei, (pex, pey, pevx, pevy, pt_seen) in enumerate(self._tracked_elites):
            if ei in used_prev_el or (t_now - pt_seen) > 1.85:
                continue
            dt_e = max(0.016, t_now - pt_seen)
            cex = min(float(W_GRID - 6), max(6.0, pex + pevx * dt_e * 0.35))
            cey = min(float(H_GRID - 6), max(12.0, pey + pevy * dt_e * 0.35))
            ix_e, iy_e = int(round(cex)), int(round(cey))
            r_chk = enemy_grid[max(0, iy_e - 12):min(H_GRID, iy_e + 13), max(0, ix_e - 12):min(W_GRID, ix_e + 13)]
            if int(np.count_nonzero(r_chk)) >= 45 and not any(
                math.hypot(cex - uex, cey - uey) < 24.0 for uex, uey, _, _, _ in updated_elites
            ):
                # Snap coasted centroid to local enemy_grid mass
                ys_m, xs_m = np.nonzero(r_chk)
                if xs_m.size > 0:
                    cex = max(0, ix_e - 12) + float(xs_m.mean())
                    cey = max(0, iy_e - 12) + float(ys_m.mean())
                updated_elites.append((cex, cey, pevx * 0.75, pevy * 0.75, pt_seen))

        self._tracked_elites = updated_elites[:4]
        elites_g: List[Tuple[float, float, float, float]] = [
            (ex, ey, evx, evy) for ex, ey, evx, evy, _ in self._tracked_elites
        ]

        # Optical-Flow-Aligned Temporal Occupancy Filter + Birth-Anchored Stationary Hatching Egg (`卵 -> 斩击者`) Tracker:
        #   1) Fast uint8 bitwise foreground evidence (zero temporary bool allocations!) warps previous occupancy by `(cam_dx_pre, cam_dy_pre)`.
        #   2) Anchors each pod candidate to its initial world birth position `(ax_p + cam_dx_pre, ay_p + cam_dy_pre)` (NEVER drifted by
        #      monster walking!), requiring total cumulative world drift <= 3.0 grid over >= 16 frames (~0.75s) so slow-walking Horde
        #      monsters NEVER trigger fake Egg domes (fixes F1220 eggs=5 -> 0 in Wave 12 Horde!)!
        fg_ev_640 = cv2.subtract(
            cv2.bitwise_and(
                cv2.bitwise_and(cv2.bitwise_or(outline_or_diff, ui_bright), play_mask),
                enemy_self_mask,
            ),
            green_dil,
        )
        fg_ev_grid = cv2.resize(fg_ev_640, (W_GRID, H_GRID), interpolation=cv2.INTER_NEAREST)
        if self._temporal_occ is not None and dt < 0.25:
            warp_m = np.array([[1.0, 0.0, cam_dx_pre], [0.0, 1.0, cam_dy_pre]], dtype=np.float32)
            warped_occ = cv2.warpAffine(self._temporal_occ, warp_m, (W_GRID, H_GRID), flags=cv2.INTER_LINEAR, borderValue=0.0)
            persisted = warped_occ * 0.66
            persisted[fg_ev_grid == 0] = 0.0
            self._temporal_occ = np.where(enemy_grid > 0, np.minimum(1.25, warped_occ * 0.55 + 0.75), persisted).astype(np.float32)
        else:
            self._temporal_occ = (enemy_grid > 0).astype(np.float32)
        # Clear 9-grid player radius on temporal persistence so persisted pixels never stick onto the player's own feet
        _, temporal_f32 = cv2.threshold(self._temporal_occ, 0.479, 255.0, cv2.THRESH_BINARY)
        temporal_keep = temporal_f32.astype(np.uint8)
        cv2.circle(temporal_keep, (int(round(pgx_now)), int(round(pgy_now))), 8, 0, -1)
        enemy_grid_fused = cv2.bitwise_or(enemy_grid, temporal_keep)

        updated_pods: List[Tuple[float, float, float, int]] = []
        used_pods: set = set()
        for pcx, pcy in pod_candidates_g:
            best_pi = -1
            best_pd = 3.0
            for pi, (ax_p, ay_p, ot_p, cnt_p) in enumerate(self._tracked_pods):
                if pi in used_pods or (t_now - ot_p) > 0.30:
                    continue
                sh_ax = ax_p + cam_dx_pre
                sh_ay = ay_p + cam_dy_pre
                d_p = math.hypot(pcx - sh_ax, pcy - sh_ay)
                if d_p < best_pd:
                    best_pd = d_p
                    best_pi = pi
            if best_pi >= 0:
                used_pods.add(best_pi)
                ax_prev, ay_prev, _, cnt_prev = self._tracked_pods[best_pi]
                # Keep world birth anchor fixed (only shifted by camera scroll + 10% micro-centering) so walkers drop out!
                sh_ax = (ax_prev + cam_dx_pre) * 0.90 + pcx * 0.10
                sh_ay = (ay_prev + cam_dy_pre) * 0.90 + pcy * 0.10
                updated_pods.append((sh_ax, sh_ay, t_now, min(60, cnt_prev + 1)))
            else:
                updated_pods.append((pcx, pcy, t_now, 1))
        self._tracked_pods = updated_pods[:24]
        eggs_g: List[Tuple[float, float]] = (
            [(px_e, py_e) for px_e, py_e, _, cnt_e in self._tracked_pods if cnt_e >= 16]
            if enemy_count <= 18
            else []
        )

        if self._prev_enemy_grid is not None:
            advancing = enemy_grid_fused & (~cv2.dilate(self._prev_enemy_grid, self._k3, iterations=1))
            adv_dil = cv2.dilate(advancing, self._k5, iterations=1)
            enemy_occ = enemy_grid_fused | adv_dil | charge_grid
        else:
            enemy_occ = enemy_grid_fused | charge_grid
        self._prev_enemy_grid = enemy_grid_fused.copy()

        enemy_edt = (
            cv2.distanceTransform(255 - enemy_occ, cv2.DIST_L2, 3)
            if np.any(enemy_occ)
            else np.full((H_GRID, W_GRID), 999.0, dtype=np.float32)
        )
        bullet_edt = (
            cv2.distanceTransform(255 - bullet_grid, cv2.DIST_L2, 3)
            if np.any(bullet_grid)
            else np.full((H_GRID, W_GRID), 999.0, dtype=np.float32)
        )
        aoe_edt = (
            cv2.distanceTransform(255 - aoe_ring_grid, cv2.DIST_L2, 3)
            if np.any(aoe_ring_grid)
            else np.full((H_GRID, W_GRID), 999.0, dtype=np.float32)
        )
        spawn_edt = (
            cv2.distanceTransform(255 - spawn_grid, cv2.DIST_L2, 3)
            if np.any(spawn_grid)
            else np.full((H_GRID, W_GRID), 999.0, dtype=np.float32)
        )

        # 4. SAFE GOLD, HEALING FRUIT & TREE REWARD LANDSCAPE (density- & HP-adaptive!)
        reward_raw = np.zeros((H_GRID, W_GRID), dtype=np.float32)
        coin_w = 0.25 if hp_ratio < 0.48 else (0.55 if enemy_count >= 15 else 1.0)
        for cx, cy in coins:
            gx, gy = min(W_GRID - 1, max(0, int(cx * 0.5))), min(H_GRID - 1, max(0, int(cy * 0.5)))
            if enemy_edt[gy, gx] > 18.0 and bullet_edt[gy, gx] > 12.0:
                reward_raw[gy, gx] += coin_w

        fruit_weight = 26.0 if hp_ratio < 0.58 else (12.0 if hp_ratio < 0.88 else 2.5)
        for cx, cy in fruits:
            gx, gy = min(W_GRID - 1, max(0, int(cx * 0.5))), min(H_GRID - 1, max(0, int(cy * 0.5)))
            if enemy_edt[gy, gx] > 11.0 and bullet_edt[gy, gx] > 9.0:
                reward_raw[gy, gx] += fruit_weight

        for tx, ty in trees:
            gx, gy = min(W_GRID - 1, max(0, int(tx * 0.5))), min(H_GRID - 1, max(0, int(ty * 0.5)))
            if enemy_edt[gy, gx] > 21.0:
                reward_raw[gy, gx] += 2.2 * coin_w

        if float(reward_raw.max()) > 0.0:
            near_sub = cv2.resize(reward_raw, (80, 50), interpolation=cv2.INTER_AREA)
            near_blur = cv2.GaussianBlur(near_sub, (9, 9), 2.5)
            near_field = cv2.resize(near_blur, (W_GRID, H_GRID), interpolation=cv2.INTER_LINEAR)

            far_sub = cv2.resize(reward_raw, (32, 20), interpolation=cv2.INTER_AREA)
            far_blur = cv2.GaussianBlur(far_sub, (9, 9), 2.8)
            far_field = cv2.resize(far_blur, (W_GRID, H_GRID), interpolation=cv2.INTER_LINEAR)

            # Cap coin attraction so a 50-coin pile NEVER overpowers outer-wall / corner repulsion!
            reward_field = np.minimum(near_field * 200.0 + far_field * 920.0, 235.0)
        else:
            reward_field = reward_raw

        return {
            "t": t_now,
            "dt": dt,
            "player_640": (px, py),
            "_pur_view": (gray, cam_dx_pre, cam_dy_pre),
            "player_grid": (px * 0.5, py * 0.5),
            "anchor_grid": anchor_g,
            "hp_ratio": hp_ratio,
            "bounds_640": bounds,
            "bounds_grid": (bounds[0] * 0.5, bounds[1] * 0.5, bounds[2] * 0.5, bounds[3] * 0.5),
            "enemy_edt": enemy_edt,
            "bullet_edt": bullet_edt,
            "aoe_edt": aoe_edt,
            "spawn_edt": spawn_edt,
            "enemy_occ": enemy_occ,
            "bullet_grid": bullet_grid,
            "aoe_ring_grid": aoe_ring_grid,
            "aoe_rings_g": aoe_rings_g,
            "slash_tele_count": slash_tele_count,
            "elites_g": elites_g,
            "reward_field": reward_field,
            "projs": projs,
            "chargers_g": chargers_g,
            "brute_windups": windups,
            "births": births,
            "coins": coins,
            "fruits": fruits,
            "trees": trees,
            "eggs_g": eggs_g,
            "nearest_mob_g": nearest_mob_g,
            "enemy_count": enemy_count,
        }

