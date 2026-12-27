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

# Avoid OpenCV internal 14-thread spinlock contention against `_MASK_POOL` on hundreds of tiny 20x20 ROI ops:
cv2.setNumThreads(0)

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
        self._tracked_elites: List[Any] = []
        self._tracked_mobs: List[Tuple[float, float, float, float, float, int]] = []
        self._yg640, self._xg640 = np.mgrid[0:H_WORK, 0:W_WORK].astype(np.float32)
        self._yg320, self._xg320 = np.mgrid[0:H_GRID, 0:W_GRID].astype(np.float32)
        self._colossus_ring: Optional[Tuple[float, float, float, float, float, float, float]] = None
        self._temporal_occ: Optional[np.ndarray] = None
        self._tracked_pods: List[Tuple[float, float, float, int]] = []
        self._tracked_looters: List[Tuple[float, float, float, int]] = []
        self._mem_coins: List[List[float]] = []
        self._mem_eggs: List[List[float]] = []
        self._mem_trees: List[List[float]] = []
        self._mem_fruits: List[List[float]] = []
        self._world_walls: List[Optional[float]] = [None, None, None, None]
        self._wall_snapped: List[bool] = [False, False, False, False]
        self._last_t = 0.0
        self._brute_tracks = []
        self._pending_snap = None
        self._dash_tracks = []
        self._colossus_ring = None
        self._slash_streak: int = 0
        self._prev_slash_beam: Optional[np.ndarray] = None
        self._prev_slash_cnt: int = 0
        self._prev_slash_t: float = -10.0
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
        self._tracked_looters = []
        self._mem_coins = []
        self._mem_eggs = []
        self._mem_trees = []
        self._mem_fruits = []
        self._world_walls = [None, None, None, None]
        self._wall_snapped = [False, False, False, False]
        self._last_t = 0.0
        self._brute_tracks = []
        self._pending_snap = None
        self._dash_tracks = []
        self._colossus_ring = None
        self._slash_streak = 0
        self._prev_slash_beam = None
        self._prev_slash_cnt = 0
        self._prev_slash_t = -10.0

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
            # Check inside the HP-bar interior [2:13, 1:8] (includes 2x2-blended 1/36..1/60 HP slivers max_rb=18..22 in Iter47_W9 f=12488..12492,
            # while still 100% rejecting 0/36..0/44 Defeat empty grey troughs max_rb=4 in f=12500..12503 & F342!)
            sliver_in = hp_roi[2:13, 1:8]
            sliver_rb = sliver_in[:, :, 2].astype(np.int16) - sliver_in[:, :, 0].astype(np.int16)
            has_1hp_sliver = (int((sliver_rb >= 15).sum()) >= 1) and (int((sliver_rb >= 11).sum()) >= 6)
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
        # Dark-teal out-of-bounds void below the pure-black (`gray~5`) bottom wall border at y=362 has `gray=31..34` (`R=0, G=46, B=40`
        # on Iter70_W10 f=15674..15700 when `floor_med=78..105`!), whereas real vignetted floor stays `>=52..68`.
        # Jump inward past any pure-black (`<=15.5`) outer wall border line first so outer teal void NEVER spoofs `max_y = 378`!
        thresh = max(14.5, min(37.5, floor_med * 0.36))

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
        y_start_bot = vp_bot
        for y_bw in range(max(H_WORK - 155, vp_bot - 42), vp_bot + 1):
            if row_med[y_bw] <= 15.5:
                y_start_bot = y_bw - 1
                break
        for y in range(y_start_bot, H_WORK - 165, -1):
            if row_med[y] > thresh:
                max_y = float(y)
                break

        # Detect TRUE Nightmare Fog-of-War Spotlight wave:
        # In Fog-of-War waves, >=25% of the active arena interior is pitch-black fog (gray<=7; empirically 55%..75%,
        # whereas normal waves even in corners have <4% gray<=7!). Using black_fog_frac works 100% regardless of where
        # the player/spotlight stands on screen (fixes off-center spotlight missing is_fog in Run65_W16!).
        cpx, cpy = int(round(self._last_player[0])), int(round(self._last_player[1]))
        fog_probe = gray_640[76:348:4, 24:616:4]
        black_fog_frac = float(np.count_nonzero(fog_probe <= 7)) / float(max(1, fog_probe.size))
        is_fog = (
            black_fog_frac >= 0.22
            or (min_x > 48.0 and max_x < W_WORK - 48.0)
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
            # True world walls only enter the spotlight inside `r <= 122px` of `(cpx, cpy)` when the camera is physically
            # clamped off-center (`cpx < 292 | > 348`, `cpy < 168 | > 232`). Searching out to `155px` (`Iter97_W16` fix!)
            # previously mistook the circular `r ~ 155px` spotlight darkness step (`gray 26 -> 4`) for a fake `b1=36` top wall!
            if (not self._has_lock) or cpx < 292:
                for x in range(max(4, cpx - 122), max(5, min(220, cpx - 16))):
                    out_v = float(spot_cols[max(1, x - 2)])
                    in_v = float(spot_cols[min(W_WORK - 2, x + 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_min_x = float(x)
                if self._has_lock and cpx > 334:
                    f_min_x = 2.0
            if (not self._has_lock) or cpx > 348:
                for x in range(min(W_WORK - 5, cpx + 122), min(W_WORK - 6, max(W_WORK - 220, cpx + 16)), -1):
                    out_v = float(spot_cols[min(W_WORK - 2, x + 2)])
                    in_v = float(spot_cols[max(1, x - 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_max_x = float(x)
                if self._has_lock and cpx < 306:
                    f_max_x = float(W_WORK - 2)
            if (not self._has_lock) or cpy < 168:
                for y in range(max(vp_top + 4, cpy - 120), max(vp_top + 5, min(158, cpy - 16))):
                    out_v = float(spot_rows[max(vp_top + 1, y - 2)])
                    in_v = float(spot_rows[min(vp_bot - 2, y + 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_min_y = float(y)
                if self._has_lock and cpy > 214:
                    f_min_y = float(vp_top)
            if (not self._has_lock) or cpy > 232:
                for y in range(min(vp_bot - 4, cpy + 120), min(vp_bot - 5, max(242, cpy + 16)), -1):
                    out_v = float(spot_rows[min(vp_bot - 1, y + 2)])
                    in_v = float(spot_rows[max(vp_top + 2, y - 11)])
                    if out_v <= 10.5 and (in_v - out_v) >= 14.0:
                        f_max_y = float(y)
                if self._has_lock and cpy < 186:
                    f_max_y = float(vp_bot)
            # In Brotato camera-clamp geometry, outer world walls never sit inside the central arena
            # interior; prevent spotlight penumbra falloff from producing fake inward walls (Run65_W16 t=1151s).
            f_min_x = min(f_min_x, 26.0)
            f_max_x = max(f_max_x, float(W_WORK - 26))
            f_min_y = min(f_min_y, float(vp_top + 54))
            f_max_y = max(f_max_y, float(vp_bot - 22))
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
        # One-Sided Wall-Pin Camera Invariant (`Iter73_W12` f=19172 & f=20137 fix!):
        # Preserves 100% of Godot's pre-void 24px scroll margin when NO wall is visible (`min_x < 10, max_x > 630`),
        # while forbidding opposite-half hijacks once one wall is clearly pinned onscreen (`left` pinned -> `px <= 342`, `top` pinned -> `py <= 224`)!
        if min_x >= 10.0 and max_x >= W_WORK - 6.0:
            allow_x2 = min(allow_x2, 342.0)
        elif max_x <= W_WORK - 10.0 and min_x <= 6.0:
            allow_x1 = max(allow_x1, 298.0)
        if min_y >= vp_top + 12.0 and max_y >= vp_bot - 6.0:
            allow_y2 = min(allow_y2, 224.0)
        elif max_y <= vp_bot - 10.0 and min_y <= vp_top + 6.0:
            allow_y1 = max(allow_y1, 176.0)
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
        sat_ch=None,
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
        cmd_decay = 1.0 if self._lost_frames <= 1 else (0.70 if self._lost_frames <= 3 else (0.35 if self._lost_frames <= 5 else 0.0))
        pred_x = self._last_player[0] + self._last_cmd[0] * 145.0 * dt * cmd_decay
        pred_y = self._last_player[1] + self._last_cmd[1] * 145.0 * dt * cmd_decay
        pred_x = min(ax2, max(ax1, pred_x))
        pred_y = min(ay2, max(ay1, pred_y))

        # Darkness Spotlight GPU-Shader Inner-Disc Beacon (`Iter97_W16` f=27850..27888 `"+1 +1"` green lifesteal HP-bar occlusion fix!):
        # On Darkness Spotlight waves (`_last_is_fog == True`), Brotato's GPU shader renders the `r ~ 72px` bright inner disc
        # (`V >= 58`, `area_80 ~ 210..290`) strictly centered on `(player_x, player_y)`. Use it (`0.04ms` on 80x50) to keep
        # `pred_x, pred_y` and `best_pt` immune to 30..65px jumps onto `'53'` digits or red bullet clusters!
        spot_beacon: Optional[Tuple[float, float, bool]] = None
        if getattr(self, "_last_is_fog", False):
            q_sp = cv2.resize(value, (80, 50), interpolation=cv2.INTER_AREA)
            q_sp[:8, :16] = 0
            q_sp[:10, 35:45] = 0
            q_sp[:13, 72:] = 0
            sp_disc = (cv2.medianBlur(q_sp, 5) >= 58).astype(np.uint8)
            n_sp, _, st_sp, cen_sp = cv2.connectedComponentsWithStats(sp_disc, connectivity=8)
            if n_sp > 1:
                b_sp = 1 + int(np.argmax(st_sp[1:, cv2.CC_STAT_AREA]))
                a_sp = int(st_sp[b_sp, cv2.CC_STAT_AREA])
                if 135 <= a_sp <= 420:
                    sx_sp, sy_sp, sw_sp, sh_sp, _ = st_sp[b_sp].tolist()
                    unclip_sp = (210 <= a_sp <= 340 and sx_sp >= 2 and (sx_sp + sw_sp) <= 78 and sy_sp >= 5 and (sy_sp + sh_sp) <= 47)
                    bcx_sp = min(ax2, max(ax1, (float(cen_sp[b_sp, 0]) + 0.5) * 8.0))
                    bcy_sp = min(ay2, max(ay1, (float(cen_sp[b_sp, 1]) + 0.5) * 8.0))
                    spot_beacon = (bcx_sp, bcy_sp, unclip_sp)
                    d_sp_pred = math.hypot(pred_x - bcx_sp, pred_y - bcy_sp)
                    max_sp_drift = 24.0 if unclip_sp else 38.0
                    if d_sp_pred > max_sp_drift:
                        pred_x = bcx_sp if unclip_sp else (0.65 * bcx_sp + 0.35 * pred_x)
                        pred_y = bcy_sp if unclip_sp else (0.65 * bcy_sp + 0.35 * pred_y)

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
            rc_list = [] if (hud_hp_ratio >= 0.97 or ext_red is None) else list(cv2.findContours(ext_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
            if rc_list and any(cv2.boundingRect(c)[3] > 5 and cv2.boundingRect(c)[2] >= 4 for c in rc_list):
                # Sever 1-2px vertical stems from red '-14' player damage popups touching the bottom of the HP bar (Iter37_W15 f=26399 fix!)
                ext_red_h = cv2.morphologyEx(ext_red, cv2.MORPH_OPEN, np.ones((2, 4), dtype=np.uint8))
                rc_list.extend(cv2.findContours(ext_red_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                # Sever diagonal pure-shader red telegraph lasers (`V=195..255`, 0 black border) crossing directly over the player's
                # 1px-black-framed (`V<=48`) horizontal overhead HP bar (`Iter79_W15` f=26010..26014 & f=27062..27078 `lost=17` fix!):
                v_dark_band = cv2.dilate((ext_hsv[:, :, 2] <= 50).astype(np.uint8) * 255, np.ones((7, 1), dtype=np.uint8))
                ext_red_framed = cv2.bitwise_and(ext_red, cv2.bitwise_and((ext_hsv[:, :, 2] <= 224).astype(np.uint8) * 255, v_dark_band))
                ext_red_framed = cv2.morphologyEx(ext_red_framed, cv2.MORPH_OPEN, np.ones((2, 5), dtype=np.uint8))
                rc_list.extend(cv2.findContours(ext_red_framed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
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
                    # Player red HP fill width `rw` scales with `hud_hp_ratio * 20px`; reject wide blood streaks / full Loot-Alien bars at low HP!
                    if hud_hp_ratio < 0.72 and rw > max(8, int(hud_hp_ratio * 21.5 + 5.0)):
                        continue
                    # Reject sparse diagonal blood-droplet bounding boxes (Iter37_W15 f=26399 (109,183,7,3) 47%-fill splatter fix!):
                    # A genuine horizontal Brotato HP ribbon fills its bounding box solidly with at least one nearly full-width row.
                    sub_red = ext_red[ry:ry + rh, rx:rx + rw]
                    if rw >= 5 and (
                        int(np.count_nonzero(sub_red)) < max(4, int(rw * rh * 0.56))
                        or int(np.max(np.count_nonzero(sub_red > 0, axis=1))) < max(2, rw - 1)
                    ):
                        continue
                    # Reject white-cored red bullets (check strictly INSIDE the red ribbon [ry:ry+rh, rx:rx+rw],
                    # NEVER ry+rh+2 which touches the potato's own white forehead 2px below its HP bar in b10_raw_000.png!)
                    sub = ext_hsv[ry:ry + rh, rx:rx + rw]
                    if np.any((sub[:, :, 2] >= 236) & (sub[:, :, 1] <= 125)):
                        continue
                    # Verify 1px dark horizontal frame above & below the red ribbon for medium/wide bars (`rw >= 7`):
                    if rw >= 7:
                        if ry < 1 or ry + rh + 1 > ext_hsv.shape[0]:
                            continue
                        top_v_s = np.minimum(ext_hsv[ry - 1, rx:rx + rw, 2], ext_hsv[ry, rx:rx + rw, 2]) if rh >= 4 else ext_hsv[ry - 1, rx:rx + rw, 2]
                        bot_v_s = (
                            np.minimum(ext_hsv[min(ext_hsv.shape[0] - 1, ry + rh), rx:rx + rw, 2], ext_hsv[ry + rh - 1, rx:rx + rw, 2])
                            if rh >= 4
                            else ext_hsv[min(ext_hsv.shape[0] - 1, ry + rh), rx:rx + rw, 2]
                        )
                        if int(np.count_nonzero(top_v_s <= 42)) < rw * 0.50 or int(np.count_nonzero(bot_v_s <= 42)) < rw * 0.50:
                            # 2x2 INTER_AREA half-pixel vertical phase on lit floors (`Iter102_W15` vf=25742..25755 fix!): when hurt (`<90%` HP)
                            # and missing our overhead HP bar (`_no_hp_frames >= 3`), accept `<=58` when surrounded by our `>=4`-sector Slingshot ring!
                            if getattr(self, "_last_is_fog", False) or hud_hp_ratio >= 0.90 or self._no_hp_frames < 3:
                                continue
                            top_v2 = ext_hsv[max(0, ry - 2):ry + 1, rx:rx + rw, 2].min(axis=0)
                            bot_v2 = ext_hsv[max(0, ry + rh - 1):min(ext_hsv.shape[0], ry + rh + 2), rx:rx + rw, 2].min(axis=0)
                            if (
                                int(np.count_nonzero(top_v2 <= 58)) < rw * 0.45
                                or int(np.count_nonzero(bot_v2 <= 58)) < rw * 0.45
                                or _count_weapon_ring_sectors(float(full_cx), float(ccy) + 16.0) < 4
                            ):
                                continue
                    # Depleted neutral-grey HP-trough verification for all `<65%` HP bars (`rw <= 12`, including `rw < 7` AND `7 <= rw <= 12`):
                    # CRITICAL (Iter46_W11 f=17675/17681 blood + green '+1' Lifesteal popup hijack fix!):
                    #   1) NEVER let green '+1' heal popups (`heal_px`) pass with `grey_px = 1..7` (require real neutral-grey trough pixels!),
                    #   2) Reject scattered blood droplets (`red_in_tr >= 3`) inside the depleted right-hand trough!
                    if rw <= 12:
                        tx1, tx2 = min(ex2 - ex1, rx + rw), min(ex2 - ex1, rx + 20)
                        tw_chk = tx2 - tx1
                        if (rw < 7 and tw_chk < 7) or ry < 1 or ry + rh + 1 > ext_hsv.shape[0]:
                            continue
                        if tw_chk >= 5:
                            trough = ext_hsv[ry:ry + rh, tx1:tx2]
                            loc_bg = float(ext_bg[ry:ry + rh, tx1:tx2].mean())
                            max_trough_v = min(88.0, loc_bg * 0.92 + 6.0)
                            grey_px = int(
                                np.count_nonzero(
                                    (trough[:, :, 1] <= 54)
                                    & (trough[:, :, 2] >= 12)
                                    & (trough[:, :, 2] <= max_trough_v)
                                )
                            )
                            heal_px = int(
                                np.count_nonzero(
                                    (trough[:, :, 0] >= 36) & (trough[:, :, 0] <= 88) & (trough[:, :, 1] >= 85)
                                )
                            )
                            if tw_chk > 2:
                                tr_tail = trough[:, 2:]
                                red_in_tr = int(
                                    np.count_nonzero(
                                        ((tr_tail[:, :, 0] <= 14) | (tr_tail[:, :, 0] >= 160))
                                        & (tr_tail[:, :, 1] >= 115)
                                        & (tr_tail[:, :, 2] >= 65)
                                    )
                                )
                                if red_in_tr >= max(3, tw_chk // 4):
                                    continue
                            min_grey_pure = tw_chk * (rh * 0.33 if rh <= 2 else max(1, rh - 1) * 0.34)
                            eff_trough_px = grey_px + min(heal_px, grey_px // 2)
                            min_eff_trough = tw_chk * (rh * 0.44 if rh <= 2 else max(1, rh - 1) * 0.45)
                            if grey_px < min_grey_pure or eff_trough_px < min_eff_trough:
                                continue
                            if rw < 7:
                                top_v_t = np.minimum(ext_hsv[ry - 1, tx1:tx2, 2], ext_hsv[ry, tx1:tx2, 2]) if rh >= 4 else ext_hsv[ry - 1, tx1:tx2, 2]
                                bot_v_t = (
                                    np.minimum(ext_hsv[min(ext_hsv.shape[0] - 1, ry + rh), tx1:tx2, 2], ext_hsv[ry + rh - 1, tx1:tx2, 2])
                                    if rh >= 4
                                    else ext_hsv[min(ext_hsv.shape[0] - 1, ry + rh), tx1:tx2, 2]
                                )
                                if int(np.count_nonzero(top_v_t <= 42)) < tw_chk * 0.50 or int(np.count_nonzero(bot_v_t <= 42)) < tw_chk * 0.50:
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
                    min_ww_loc = 5 if hud_hp_ratio < 0.42 else 8
                    if math.hypot(w_cx - pred_x, (w_cy + 14.5) - pred_y) <= max_gate and 2 <= wh <= 4 and min_ww_loc <= ww < 13 and ww >= wh * (1.6 if hud_hp_ratio < 0.42 else 2.5):
                        if ww >= 8:
                            return (w_cx, w_cy)
                        tx2_wf = min(W_WORK, gx_w + 19)
                        if tx2_wf - (gx_w + ww) >= 6:
                            tr_wf = hsv[gy_w:gy_w + wh, gx_w + ww:tx2_wf]
                            if int(np.count_nonzero((tr_wf[:, :, 1] <= 44) & (tr_wf[:, :, 2] >= 12) & (tr_wf[:, :, 2] <= 92))) >= 6:
                                return (w_cx, w_cy)
            # 3) Critical low-HP (<35%) black-framed neutral-grey empty HP bar trough (e.g. 3/44 or 11/40 HP under bullet overlap in Iter61_W11 f=18018..18025!):
            if hud_hp_ratio < 0.35:
                sub_h, sub_w = ext_hsv.shape[:2]
                if sub_h >= 6 and sub_w >= 18:
                    loc_bg_med = float(np.median(ext_bg))
                    max_tv = min(84.0, loc_bg_med * 0.90 + 5.0)
                    trough_m = cv2.inRange(ext_hsv, (0, 0, 16), (180, 36, int(max(28.0, max_tv))))
                    tc_list, _ = cv2.findContours(trough_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    min_tw_tr = 11 if (hud_hp_ratio >= 0.22) else 14
                    for tc in tc_list:
                        tx, ty, tw, th = cv2.boundingRect(tc)
                        if (
                            min_tw_tr <= tw <= 24
                            and 2 <= th <= 5
                            and tw >= th * 2.7
                            and ty >= 1
                            and ty + th + 1 <= sub_h
                            and cv2.contourArea(tc) >= tw * th * 0.62
                        ):
                            cand_tcx = float(ex1 + max(0, tx - (20 - tw)) + 10.0) if tw < 16 else float(ex1 + tx + tw * 0.5)
                            cand_tcy = float(ey1 + ty + th * 0.5)
                            if self._has_lock and self._lost_frames < 8 and math.hypot(cand_tcx - pred_x, (cand_tcy + 15.5) - pred_y) > max_gate + hp_gate_slack:
                                continue
                            top_blk = int(np.count_nonzero(ext_hsv[ty - 1, tx:tx + tw, 2] <= 28))
                            bot_blk = int(np.count_nonzero(ext_hsv[min(sub_h - 1, ty + th), tx:tx + tw, 2] <= 28))
                            if top_blk >= tw * 0.58 and bot_blk >= tw * 0.58 and float(np.std(ext_hsv[ty:ty + th, tx:tx + tw, 2])) <= 14.0:
                                return (cand_tcx, cand_tcy)
            return None

        # Precompute 6-Sector Orbiting-Weapon Ring Mask (captures BOTH white/silver wraps AND brown wooden Slingshots!):
        # Our potato is the ONLY entity in Brotato surrounded by 4..6 orbiting weapons at radius 11.5..30px,
        # allowing 100% Full-HP lock even under grey Iron Helmets (头盔, w4_hm_1.png), Bandanas, Sunglasses, or 3x Tree hats!
        _, v_jump40 = cv2.threshold(v_sub_u8, 39, 255, cv2.THRESH_BINARY)
        vig_ring = vig_zone_u8 & cv2.inRange(hsv, (0, 0, 100), (180, 34, 245)) & v_jump40
        # Strip fat >=5x5 grey bone skulls (骷髅怪 in a12_w4_4.png!) so 5 skull monsters NEVER form a fake weapon ring!
        # Real weapon handle wraps are thin 2..4px bands (vanish under 5x5 erosion), whereas 16x13 skulls survive 5x5 erosion!
        white_or_vig = cv2.bitwise_or(cv2.inRange(hsv, (0, 0, 224), (180, 34, 255)), vig_ring)
        fat_skull_core = cv2.erode(white_or_vig, self._k5, iterations=1)
        fat_skull_blob = cv2.dilate(fat_skull_core, self._k5, iterations=2)
        _, ui_black = cv2.threshold(value, 28, 255, cv2.THRESH_BINARY_INV)
        ui_black_dil = cv2.dilate(ui_black, self._k3, iterations=1)
        # Strip ALL 1..2px thin font strokes bordered by black outline (e.g. vignetted V=185..255 '13'/'16' digits in b3_w7_6.png!)
        # so floating damage numbers NEVER form fake 4-sector weapon rings around another damage number!
        thick_w_core = cv2.morphologyEx(white_or_vig, cv2.MORPH_OPEN, self._k3)
        thin_ui_digits = cv2.bitwise_and(cv2.subtract(white_or_vig, thick_w_core), ui_black_dil)
        ui_text_px = cv2.bitwise_or(cv2.bitwise_and(cv2.inRange(hsv, (0, 0, 244), (180, 20, 255)), ui_black_dil), thin_ui_digits)
        if sat_ch is None:
            sat_ch = cv2.extractChannel(hsv, 1)
        bg_s_small = cv2.medianBlur(cv2.resize(sat_ch, (80, 50), interpolation=cv2.INTER_AREA), 5)
        bg_s = cv2.resize(bg_s_small, (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)
        _, s_jump13 = cv2.threshold(cv2.subtract(sat_ch, bg_s), 12, 255, cv2.THRESH_BINARY)
        _, v_diff16 = cv2.threshold(cv2.absdiff(value, bg_v), 15, 255, cv2.THRESH_BINARY)
        # Cap `maroon_blood` at `V <= 162` AND strip the 5x5 anti-aliased fringe (`V=110..162`) around additive neon-red
        # Slasher / `凶暴成瘾怪` telegraph lasers (`V>=198, S>=165`), while allowing Slingshot wood (`H=10..26`, distinct from
        # `H<=7` red-tinted dirt!) whose 1px black outline was lifted above `V=28` by additive red laser light (`Iter79_W15` f=27062..27078 `lost=17->0` fix!):
        laser_bright_px = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 165, 198), (12, 255, 255)),
            cv2.inRange(hsv, (165, 165, 198), (180, 255, 255)),
        )
        laser_halo5 = cv2.dilate(laser_bright_px, self._k5, iterations=1)
        maroon_blood = cv2.subtract(
            cv2.bitwise_or(
                cv2.inRange(hsv, (0, 62, 26), (9, 255, 162)),
                cv2.inRange(hsv, (165, 62, 26), (180, 255, 162)),
            ),
            laser_halo5,
        )
        maroon_dil3 = cv2.dilate(maroon_blood, self._k3, iterations=1)
        # Dirt-floor & blood-puddle immunity + Cool-Stone/Fog Wave 8/10 (`bg_s~26`, Slingshot wood `S=40..72` Iter33_W10 f=15248) preservation:
        # `wood_warm` catches S>=38 whenever S jumps +13 above cool stone/fog floors (0 false px on brown dirt bg_s~70!),
        # while `wood_contrast` catches S>=60 with |V-bg_v|>=16 on brown dirt floors!
        # Exclude neon yellow-gold crit damage digits ('54'/'64', S>=180 & V>=196 in Iter56_W16 f=28644/28650!) from `wood_raw`!
        crit_yellow_px = cv2.inRange(hsv, (17, 178, 194), (32, 255, 255))
        wood_warm = cv2.bitwise_and(cv2.inRange(hsv, (9, 38, 36), (26, 215, 215)), s_jump13)
        wood_contrast = cv2.bitwise_and(cv2.inRange(hsv, (9, 60, 38), (26, 215, 215)), v_diff16)
        wood_raw = cv2.subtract(cv2.bitwise_or(wood_warm, wood_contrast), crit_yellow_px)
        wood_outline_ok = cv2.bitwise_or(ui_black_dil, cv2.bitwise_and(laser_halo5, cv2.inRange(hsv, (10, 56, 38), (26, 225, 225))))
        wood_sling = cv2.subtract(cv2.bitwise_and(wood_raw, wood_outline_ok), maroon_dil3)
        wood_sling[:36, :] = 0
        wood_sling[377:, :] = 0
        w_ring_white = cv2.subtract(cv2.subtract(cv2.subtract(white_or_vig, fat_skull_blob), ui_text_px), red_dil)
        w_ring_mask = cv2.bitwise_or(w_ring_white, wood_sling)
        w_ring_mask[:60, :118] = 0
        w_ring_mask[60:112, :60] = 0
        w_ring_mask[:36, :] = 0
        w_ring_mask[377:, :] = 0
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
            while NEVER rejecting our potato under neon-lime 'X2' gold popups / coins (`Iter73_W12` f=19171 `g_px=175, wood=157`!) or <=95px foliage hats!"""
            icx, icy = int(round(cx_pt)), int(round(cy_pt))
            ty1, ty2 = max(0, icy - 26), min(H_WORK, icy + 20)
            tx1, tx2 = max(0, icx - 26), min(W_WORK, icx + 26)
            if ty2 - ty1 < 16 or tx2 - tx1 < 16:
                return False
            g_mask_t = cv2.inRange(hsv[ty1:ty2, tx1:tx2], (34, 48, 32), (88, 195, 162))
            g_px = int(cv2.countNonZero(g_mask_t))
            if g_px < 195:
                return False
            # Arena Trees never wear a dense 4..6-sector ring of orbiting wooden Slingshots (`wood_px = 157..232` on player!)
            wood_t = int(cv2.countNonZero(wood_sling[max(0, icy - 28):min(H_WORK, icy + 28), max(0, icx - 28):min(W_WORK, icx + 28)]))
            if wood_t >= 85:
                return False
            # Require a solid connected dark-green canopy dome (`area >= 135`), rejecting scattered 1-2px `'X2'` popup outlines!
            g_cnts_t = cv2.findContours(g_mask_t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            return max((cv2.contourArea(gc) for gc in g_cnts_t), default=0.0) >= 135.0

        def _count_weapon_ring_sectors(cx_pt: float, cy_pt: float) -> int:
            icx, icy = int(round(cx_pt)), int(round(cy_pt))
            rx1_w, rx2_w = max(0, icx - 30), min(W_WORK, icx + 31)
            ry1_w, ry2_w = max(0, icy - 30), min(H_WORK, icy + 31)
            if rx2_w - rx1_w < 24 or ry2_w - ry1_w < 24:
                return 0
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
        coarse_local_only = self._has_lock and (self._lost_frames < 8 or hud_hp_ratio >= 0.92)
        coarse_rx = max_gate + hp_gate_slack + 18.0
        coarse_ry = max_gate + hp_gate_slack + 24.0
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 6 or bh < 3 or bw > 24 or bh > 24:
                continue
            if coarse_local_only and (
                abs((x + bw * 0.5) - pred_x) > coarse_rx or abs((y + bh * 0.5) - pred_y) > coarse_ry
            ):
                continue
            area = cv2.contourArea(c)
            if area < 9 or area > 230:
                continue

            roi_wc = white_clean[y:y + bh, x:x + bw]
            raw_px = int(cv2.countNonZero(roi_wc))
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
            if self._hud_white_flash and (2 <= bh <= 5) and (8 <= bw <= 25) and (bw >= bh * 2.4) and y >= 1 and (y + bh + 1) <= H_WORK:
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
                m_px = int(cv2.countNonZero(maroon_blood[py1:py2, px1:px2]))
                if not has_overhead_hp and (p_px >= 42 or m_px >= 225) and ring_sectors < 4:
                    continue
                if p_px >= (65 if has_overhead_hp else 42):
                    purple_under_pen = 240.0 if not has_overhead_hp else 120.0
                elif m_px >= 245:
                    purple_under_pen = 185.0 if not has_overhead_hp else 95.0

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
            # Reject >20px non-HP relocation jumps onto grey `头盔外星人` helmet clusters (`wood_near_c <= 5`, Iter37_W15 & Iter68_W15 Full-HP fix!)
            # AND reject close `wood_near_c < 7` white-wigged `带鳍外星人` (`Iter102_W15` vf=25728..25851 hijack fix!) whenever hurt (`<90%` HP) or missing HP bar (`_no_hp_frames >= 3`)!
            if (not has_overhead_hp) and wood_near_c < 7 and (
                (self._has_lock and dist_body_pred > 20.0)
                or ((not getattr(self, "_last_is_fog", False)) and hud_hp_ratio < 0.90 and self._no_hp_frames >= 3)
            ):
                continue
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

        def _is_monster_body_or_no_white_ring(cx_f: float, cy_f: float) -> bool:
            ix, iy = int(cx_f), int(cy_f)
            p_box = hsv[max(0, iy - 24):min(H_WORK, iy + 16), max(0, ix - 16):min(W_WORK, ix + 16)]
            if p_box.size > 0 and int(cv2.countNonZero(cv2.inRange(p_box, (114, 40, 28), (166, 255, 235)))) >= 38:
                return True
            w_near = int(cv2.countNonZero(white_or_vig[max(0, iy - 25):min(H_WORK, iy + 25), max(0, ix - 25):min(W_WORK, ix + 25)]))
            if w_near < 5:
                return True
            m_near = int(cv2.countNonZero(maroon_blood[max(0, iy - 24):min(H_WORK, iy + 16), max(0, ix - 16):min(W_WORK, ix + 16)]))
            if m_near >= 350 and w_near < 32:
                return True
            return False

        def _has_real_slingshot_ring_and_no_monster(cx_f: float, cy_f: float, min_wood_px: int = 14, min_wood_secs: int = 3) -> bool:
            ix, iy = int(cx_f), int(cy_f)
            wx1, wx2 = max(0, ix - 28), min(W_WORK, ix + 28)
            wy1, wy2 = max(0, iy - 28), min(H_WORK, iy + 28)
            w_sub = wood_sling[wy1:wy2, wx1:wx2]
            wys_s, wxs_s = np.nonzero(w_sub)
            if wxs_s.size < min_wood_px:
                return False
            wdx_s = (wx1 + wxs_s) - cx_f
            wdy_s = (wy1 + wys_s) - cy_f
            wrad_s = np.hypot(wdx_s, wdy_s)
            won_s = (wrad_s >= 8.0) & (wrad_s <= 32.0)
            n_won_s = int(np.count_nonzero(won_s))
            if n_won_s < max(7, min_wood_px - 4):
                return False
            wangs_s = ((np.arctan2(wdy_s[won_s], wdx_s[won_s]) + math.pi) / (2.0 * math.pi) * 6.0).astype(int) % 6
            n_wsecs_s = len(set(wangs_s.tolist()))
            if n_wsecs_s < min_wood_secs:
                return False
            # When surrounded by a dense `>=22px, >=4-sector` wooden Slingshot constellation (`Iter102_W15` vf=25730..25754 fix!),
            # check only the tight 13x13 inner torso core (`<72` purple px, matching Phase 1) so adjacent purple `带鳍外星人` shoulders never block HP-bar recovery!
            if (not getattr(self, "_last_is_fog", False)) and hud_hp_ratio < 0.90 and self._no_hp_frames >= 3 and n_won_s >= 22 and n_wsecs_s >= 4:
                p_core = hsv[max(0, iy - 7):min(H_WORK, iy + 6), max(0, ix - 6):min(W_WORK, ix + 7)]
                if p_core.size > 0 and int(cv2.countNonZero(cv2.inRange(p_core, (114, 40, 28), (166, 255, 235)))) >= 72:
                    return False
                wrw_s = int(cv2.countNonZero(w_ring_white[max(0, iy - 26):min(H_WORK, iy + 26), max(0, ix - 26):min(W_WORK, ix + 26)]))
                g_bush = hsv[max(0, iy - 14):min(H_WORK, iy + 22), max(0, ix - 20):min(W_WORK, ix + 20)]
                if wrw_s < 18 and g_bush.size > 0 and int(cv2.countNonZero(cv2.inRange(g_bush, (30, 36, 26), (92, 240, 174)))) >= 145:
                    return False
                return int(cv2.countNonZero(white_or_vig[max(0, iy - 25):min(H_WORK, iy + 25), max(0, ix - 25):min(W_WORK, ix + 25)])) >= 4
            return not _is_monster_body_or_no_white_ring(cx_f, cy_f)

        # Phase 1 (Local-First Lock): Check local HP bar, local <28% grey trough, and local Wooden-Slingshot ring BEFORE any global snap!
        if (not best_has_hp) and hud_hp_ratio < 0.97 and self._has_lock:
            sx1, sx2 = max(14, int(pred_x - 58)), min(W_WORK - 14, int(pred_x + 58))
            sy1, sy2 = max(38, int(pred_y - 58)), min(H_WORK - 16, int(pred_y + 42))
            if sy2 > sy1 + 6 and sx2 > sx1 + 12:
                hp_patch = hp_red[sy1:sy2, sx1:sx2]
                hc_list = list(cv2.findContours(hp_patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                if hc_list and any(cv2.boundingRect(c)[3] > 6 and cv2.boundingRect(c)[2] >= 4 for c in hc_list):
                    hp_patch_h = cv2.morphologyEx(hp_patch, cv2.MORPH_OPEN, np.ones((2, 4), dtype=np.uint8))
                    hc_list.extend(cv2.findContours(hp_patch_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                    loc_v_p1 = hsv[sy1:sy2, sx1:sx2, 2]
                    vd_band_p1 = cv2.dilate((loc_v_p1 <= 50).astype(np.uint8) * 255, np.ones((7, 1), dtype=np.uint8))
                    hp_framed_p1 = cv2.bitwise_and(hp_patch, cv2.bitwise_and((loc_v_p1 <= 224).astype(np.uint8) * 255, vd_band_p1))
                    hp_framed_p1 = cv2.morphologyEx(hp_framed_p1, cv2.MORPH_OPEN, np.ones((2, 5), dtype=np.uint8))
                    hc_list.extend(cv2.findContours(hp_framed_p1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                for hc in hc_list:
                    hx, hy, hbw, hbh = cv2.boundingRect(hc)
                    if 2 <= hbw <= 26 and 2 <= hbh <= 6:
                        if hud_hp_ratio >= 0.40 and hbw < 6:
                            continue
                        cand_x = float(sx1 + hx + max(hbw, 16) * 0.5)
                        cand_y = float(sy1 + hy + hbh + 14.5)
                        if (
                            cand_x < max(bounds[0] + 8.5, ax1 - 4.0)
                            or cand_x > min(bounds[2] - 8.5, ax2 + 4.0)
                            or cand_y < max(bounds[1] + 8.0, ay1 - 4.0)
                            or cand_y > min(bounds[3] - 9.5, ay2 + 4.0)
                        ):
                            continue
                        d_bar = math.hypot(cand_x - pred_x, cand_y - pred_y)
                        min_r_sec = 2 if d_bar <= 18.0 else 3
                        if d_bar > max_gate + hp_gate_slack + 24.0:
                            continue
                        r_sec = _count_weapon_ring_sectors(cand_x, cand_y)
                        if r_sec < min_r_sec:
                            continue
                        if d_bar > 22.0 and int(cv2.countNonZero(wood_sling[max(0, int(cand_y) - 28):min(H_WORK, int(cand_y) + 28), max(0, int(cand_x) - 28):min(W_WORK, int(cand_x) + 28)])) < 5:
                            continue
                        if _is_tree_sprite(cand_x, cand_y):
                            continue
                        gx1 = max(0, sx1 + hx - 3)
                        gx2 = min(W_WORK, sx1 + hx + max(hbw, 18) + 6)
                        gy1 = max(0, sy1 + hy - 2)
                        gy2 = min(H_WORK, sy1 + hy + hbh + 3)
                        if _check_framed_overhead_hp(gy1, gy2, gx1, gx2) is None:
                            continue
                        p_loc = int(cv2.countNonZero(cv2.inRange(hsv[max(0, int(cand_y) - 7):min(H_WORK, int(cand_y) + 6), max(0, int(cand_x) - 6):min(W_WORK, int(cand_x) + 7)], (114, 40, 28), (166, 255, 235)))) if d_bar <= 18.0 else int(cv2.countNonZero(cv2.inRange(hsv[max(0, int(cand_y) - 20):min(H_WORK, int(cand_y) + 14), max(0, int(cand_x) - 14):min(W_WORK, int(cand_x) + 14)], (114, 40, 28), (166, 255, 235))))
                        m_loc = int(cv2.countNonZero(maroon_blood[max(0, int(cand_y) - 20):min(H_WORK, int(cand_y) + 14), max(0, int(cand_x) - 14):min(W_WORK, int(cand_x) + 14)]))
                        if p_loc >= (72 if d_bar <= 18.0 else 46) or (d_bar > 14.0 and m_loc >= 235):
                            continue
                        bar_sc = 340.0 + 45.0 + (r_sec * 26.0 if r_sec >= 3 else 0.0) - d_bar * 2.25
                        if bar_sc > best_score:
                            best_score = bar_sc
                            best_pt = (cand_x, cand_y)
                            best_has_hp = True
                            best_snap_global = False

            # Local <28% HP grey-trough lock within +-46px of pred:
            if (not best_has_hp) and hud_hp_ratio < 0.28:
                tx1_s, tx2_s = max(14, int(pred_x - 46)), min(W_WORK - 14, int(pred_x + 46))
                ty1_s, ty2_s = max(36, int(pred_y - 48)), min(H_WORK - 16, int(pred_y + 18))
                if ty2_s > ty1_s + 6 and tx2_s > tx1_s + 20:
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
                                if (
                                    cand_x < max(bounds[0] + 8.5, ax1 - 4.0)
                                    or cand_x > min(bounds[2] - 8.5, ax2 + 4.0)
                                    or cand_y < max(bounds[1] + 8.0, ay1 - 4.0)
                                    or cand_y > min(bounds[3] - 9.5, ay2 + 4.0)
                                ):
                                    continue
                                if _is_tree_sprite(cand_x, cand_y):
                                    continue
                                d_bar = math.hypot(cand_x - pred_x, cand_y - pred_y)
                                r_sec = _count_weapon_ring_sectors(cand_x, cand_y)
                                wood_near = int(cv2.countNonZero(wood_sling[max(0, int(cand_y) - 28):min(H_WORK, int(cand_y) + 28), max(0, int(cand_x) - 28):min(W_WORK, int(cand_x) + 28)]))
                                if _is_monster_body_or_no_white_ring(cand_x, cand_y):
                                    continue
                                # CRITICAL (Iter37_W15 f=26400..26418 fix!): NEVER allow `wood_near == 0` on a dark crease between
                                # grey `头盔外星人` helmets; always require >=9 real Slingshot wood pixels!
                                if d_bar > max_gate + 20.0 or r_sec < 3 or wood_near < 9:
                                    continue
                                bar_sc = 365.0 + r_sec * 26.0 - d_bar * 2.25
                                if bar_sc > best_score:
                                    best_score = bar_sc
                                    best_pt = (cand_x, cand_y)
                                    best_has_hp = True
                                    best_snap_global = False

        # Local Wooden-Slingshot Constellation Centroid Lock (w10v_raw_276..307.png & Iter27_W7 f=8956 Total Face + Low-HP Occlusion Fix!):
        # Runs BEFORE any global kinematic recovery scan so an active, genuine 4..6-sector wooden-Slingshot ring right at `(pred_x, pred_y)`
        # (`best_score >= 280`) NEVER gets hijacked by a distant monster shadow or wall crack!
        local_wood_ring_strong = False
        if (not best_has_hp) and self._has_lock:
            wx1_l, wx2_l = max(14, int(pred_x - 38)), min(W_WORK - 14, int(pred_x + 38))
            wy1_l, wy2_l = max(36, int(pred_y - 38)), min(H_WORK - 16, int(pred_y + 38))
            if wx2_l - wx1_l >= 28 and wy2_l - wy1_l >= 28:
                wood_loc = wood_sling[wy1_l:wy2_l, wx1_l:wx2_l]
                wys, wxs = np.nonzero(wood_loc)
                if wxs.size >= 13:
                    w_cx = float(wx1_l + wxs.mean())
                    w_cy = float(wy1_l + wys.mean())
                    if (
                        max(bounds[0] + 8.5, ax1 - 4.0) <= w_cx <= min(bounds[2] - 8.5, ax2 + 4.0)
                        and max(bounds[1] + 8.0, ay1 - 4.0) <= w_cy <= min(bounds[3] - 9.5, ay2 + 4.0)
                        and not _is_tree_sprite(w_cx, w_cy)
                    ):
                        p_wloc = int(cv2.countNonZero(cv2.inRange(hsv[max(0, int(w_cy) - 14):min(H_WORK, int(w_cy) + 14), max(0, int(w_cx) - 14):min(W_WORK, int(w_cx) + 14)], (115, 42, 28), (166, 255, 235))))
                        m_wloc = int(cv2.countNonZero(maroon_blood[max(0, int(w_cy) - 16):min(H_WORK, int(w_cy) + 16), max(0, int(w_cx) - 16):min(W_WORK, int(w_cx) + 16)]))
                        wdx = (wx1_l + wxs) - w_cx
                        wdy = (wy1_l + wys) - w_cy
                        wrad = np.hypot(wdx, wdy)
                        w_on = (wrad >= 8.0) & (wrad <= 32.0)
                        n_won = int(np.count_nonzero(w_on))
                        d_w = math.hypot(w_cx - pred_x, w_cy - pred_y)
                        w_secs = (
                            len(set((((np.arctan2(wdy[w_on], wdx[w_on]) + math.pi) / (2.0 * math.pi) * 6.0).astype(int) % 6).tolist()))
                            if n_won >= 9
                            else 0
                        )
                        p_wloc_lim = (
                            128
                            if (self._lost_frames >= 1 and (best_pt is None or best_score < 195.0) and n_won >= 24 and w_secs >= 4 and d_w <= 22.0)
                            else 38
                        )
                        if p_wloc < p_wloc_lim and m_wloc < 190 and n_won >= 9:
                            need_hurt_wrap = (not getattr(self, "_last_is_fog", False)) and (hud_hp_ratio < 0.90) and (self._no_hp_frames >= 3)
                            wht_wloc = int(cv2.countNonZero(white_or_vig[wy1_l:wy2_l, wx1_l:wx2_l]))
                            wht_cent = (
                                int(cv2.countNonZero(white_or_vig[max(0, int(w_cy) - 28):min(H_WORK, int(w_cy) + 28), max(0, int(w_cx) - 28):min(W_WORK, int(w_cx) + 28)]))
                                if need_hurt_wrap
                                else 99
                            )
                            close_dense_3sec = (d_w <= 24.0 and n_won >= 18 and p_wloc < 24 and wht_wloc >= 8)
                            min_w_secs = 3 if close_dense_3sec else (4 if (hud_hp_ratio < 0.85 and self._no_hp_frames >= 2) else 3)
                            if w_secs >= min_w_secs and wht_cent >= 5:
                                w_sc = 250.0 + w_secs * 18.0 - d_w * 1.5
                                if (w_secs >= 4 or close_dense_3sec) and d_w <= 26.0 and wht_wloc >= 5:
                                    local_wood_ring_strong = True
                                if w_sc > best_score:
                                    best_score = w_sc
                                    best_pt = (w_cx, w_cy)

        # Phase 2 (Global / Kinematic Recovery Scan):
        # CRITICAL ANTI-TELEPORT LAW (Iter27_W7 f=8956 82px-Slasher-jump fix!):
        # NEVER run global/expanded HP-bar or grey-trough snap while `local_wood_ring_strong` (or a solid local potato+ring `best_score >= 285`)
        # is actively locked on our orbiting wooden Slingshots with `_lost_frames < 4`, UNLESS hurt (`<88%` HP) with `>=5` consecutive missing-HP frames on lit floors!
        allow_global_recovery = (
            (not self._has_lock)
            or (self._lost_frames >= 4)
            or ((not getattr(self, "_last_is_fog", False)) and hud_hp_ratio < 0.88 and self._no_hp_frames >= 5)
            or (not local_wood_ring_strong and best_score < 285.0)
        )
        if (not best_has_hp) and hud_hp_ratio < 0.97 and allow_global_recovery:
            g_hp_boxes = []
            if (not self._has_lock) or self._lost_frames >= 10:
                g_hp_boxes.append((max(14, int(ax1 - 12)), min(W_WORK - 14, int(ax2 + 12)), max(38, int(ay1 - 24)), min(H_WORK - 16, int(ay2 + 12))))
            elif hud_hp_ratio < 0.94 and self._no_hp_frames >= 5:
                k_rad = min(185, 48 + self._no_hp_frames * 14)
                g_hp_boxes.append((
                    max(14, int(max(ax1 - 10, pred_x - k_rad))),
                    min(W_WORK - 14, int(min(ax2 + 10, pred_x + k_rad))),
                    max(38, int(max(ay1 - 20, pred_y - k_rad))),
                    min(H_WORK - 16, int(min(ay2 + 10, pred_y + k_rad))),
                ))
            for sx1, sx2, sy1, sy2 in g_hp_boxes:
                if best_has_hp or sy2 <= sy1 + 6 or sx2 <= sx1 + 12:
                    continue
                hp_patch = hp_red[sy1:sy2, sx1:sx2]
                hc_list = list(cv2.findContours(hp_patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                if hc_list and any(cv2.boundingRect(c)[3] > 6 and cv2.boundingRect(c)[2] >= 4 for c in hc_list):
                    hp_patch_h = cv2.morphologyEx(hp_patch, cv2.MORPH_OPEN, np.ones((2, 4), dtype=np.uint8))
                    hc_list.extend(cv2.findContours(hp_patch_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                    loc_v_p2 = hsv[sy1:sy2, sx1:sx2, 2]
                    vd_band_p2 = cv2.dilate((loc_v_p2 <= 50).astype(np.uint8) * 255, np.ones((7, 1), dtype=np.uint8))
                    hp_framed_p2 = cv2.bitwise_and(hp_patch, cv2.bitwise_and((loc_v_p2 <= 224).astype(np.uint8) * 255, vd_band_p2))
                    hp_framed_p2 = cv2.morphologyEx(hp_framed_p2, cv2.MORPH_OPEN, np.ones((2, 5), dtype=np.uint8))
                    hc_list.extend(cv2.findContours(hp_framed_p2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                for hc in hc_list:
                    hx, hy, hbw, hbh = cv2.boundingRect(hc)
                    if 2 <= hbw <= 26 and 2 <= hbh <= 6:
                        if hud_hp_ratio >= 0.40 and hbw < 6:
                            continue
                        cand_x = float(sx1 + hx + max(hbw, 16) * 0.5)
                        cand_y = float(sy1 + hy + hbh + 14.5)
                        if (
                            cand_x < max(bounds[0] + 8.5, ax1 - 4.0)
                            or cand_x > min(bounds[2] - 8.5, ax2 + 4.0)
                            or cand_y < max(bounds[1] + 8.0, ay1 - 4.0)
                            or cand_y > min(bounds[3] - 9.5, ay2 + 4.0)
                        ):
                            continue
                        r_sec = _count_weapon_ring_sectors(cand_x, cand_y)
                        if r_sec < 3 or not _has_real_slingshot_ring_and_no_monster(cand_x, cand_y, min_wood_px=13, min_wood_secs=3):
                            continue
                        if _is_tree_sprite(cand_x, cand_y):
                            continue
                        gx1 = max(0, sx1 + hx - 3)
                        gx2 = min(W_WORK, sx1 + hx + max(hbw, 18) + 6)
                        gy1 = max(0, sy1 + hy - 2)
                        gy2 = min(H_WORK, sy1 + hy + hbh + 3)
                        if _check_framed_overhead_hp(gy1, gy2, gx1, gx2) is None:
                            continue
                        d_bar = math.hypot(cand_x - pred_x, cand_y - pred_y)
                        bar_pw = (1.25 if self._no_hp_frames < 9 else 0.40) if d_bar > max_gate else (2.25 if self._has_lock else 0.08)
                        bar_sc = 340.0 + 45.0 + (r_sec * 26.0 if r_sec >= 3 else 0.0) - d_bar * bar_pw
                        if bar_sc > best_score:
                            best_score = bar_sc
                            best_pt = (cand_x, cand_y)
                            best_has_hp = True
                            best_snap_global = d_bar > max_gate

            if (not best_has_hp) and hud_hp_ratio < 0.28:
                g_tr_boxes = []
                if (not self._has_lock) or self._lost_frames >= 6:
                    g_tr_boxes.append((max(14, int(ax1 - 24)), min(W_WORK - 14, int(ax2 + 24)), max(36, int(ay1 - 36)), min(H_WORK - 16, int(ay2 + 12))))
                elif self._no_hp_frames >= 5:
                    kr_t = min(185, 48 + self._no_hp_frames * 16)
                    g_tr_boxes.append((
                        max(14, int(max(ax1 - 12, pred_x - kr_t))),
                        min(W_WORK - 14, int(min(ax2 + 12, pred_x + kr_t))),
                        max(36, int(max(ay1 - 24, pred_y - kr_t))),
                        min(H_WORK - 16, int(min(ay2 + 12, pred_y + kr_t))),
                    ))
                for tx1_s, tx2_s, ty1_s, ty2_s in g_tr_boxes:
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
                                if (
                                    cand_x < max(bounds[0] + 8.5, ax1 - 4.0)
                                    or cand_x > min(bounds[2] - 8.5, ax2 + 4.0)
                                    or cand_y < max(bounds[1] + 8.0, ay1 - 4.0)
                                    or cand_y > min(bounds[3] - 9.5, ay2 + 4.0)
                                ):
                                    continue
                                if _is_tree_sprite(cand_x, cand_y):
                                    continue
                                r_sec = _count_weapon_ring_sectors(cand_x, cand_y)
                                if r_sec < 4 or not _has_real_slingshot_ring_and_no_monster(cand_x, cand_y, min_wood_px=16, min_wood_secs=4):
                                    continue
                                d_bar = math.hypot(cand_x - pred_x, cand_y - pred_y)
                                bar_pw_t = 0.45 if d_bar > max_gate else (2.25 if self._has_lock else 0.08)
                                bar_sc = 365.0 + r_sec * 26.0 - d_bar * bar_pw_t
                                if bar_sc > best_score:
                                    best_score = bar_sc
                                    best_pt = (cand_x, cand_y)
                                    best_has_hp = True
                                    best_snap_global = d_bar > max_gate

        # 6-Sector Orbiting-Weapon Constellation Fusion (locks 0-white-skin stacked-hat potato at 100% Full HP OR when 'X2'/'24' occludes HP bar!):
        if (not best_has_hp) and best_score < 215.0:
            k_ring = getattr(self, "_k_ring15", None)
            if k_ring is None:
                k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                self._k_ring15 = k_ring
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
                # Real weapon rings (6x orbiting Slingshots) have BOTH >=6 white handle-wrap pixels AND >=11 brown wood pixels;
                # pure-white damage-number clusters ('22 26 18' in b12_c150.png) have <10 wood pixels & dirt pebbles have 0 white!
                if int(cv2.countNonZero(white_or_vig[ry:ry + rh, rx:rx + rw])) < 6:
                    continue
                if int(cv2.countNonZero(wood_sling[ry:ry + rh, rx:rx + rw])) < 13:
                    continue
                if int(cv2.countNonZero(maroon_blood[max(0, int(ccy) - 16):min(H_WORK, int(ccy) + 16), max(0, int(ccx) - 16):min(W_WORK, int(ccx) + 16)])) >= 190:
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
        # CRITICAL (Iter27_W7 f=8956..8959 fix!): NEVER search +-108px when locked (`_lost_frames < 4`), NEVER override a
        # solid >=255 weapon-ring lock, and ALWAYS reject purple monster bodies (`p_center >= 34`) so low-HP lock NEVER teleports onto a Slasher!
        if .05 <= hud_hp_ratio <= .36 and not best_has_hp and best_score < 255.0:
            rad_x = 44 if (self._has_lock and self._lost_frames < 4) else 108
            rad_y = 44 if (self._has_lock and self._lost_frames < 4) else 100
            lx, ly = max(12, int(pred_x) - rad_x), max(54, int(pred_y) - rad_y)
            rx, ry = min(630, int(pred_x) + rad_x), min(382, int(pred_y) + rad_y)
            strip = cv2.inRange(hsv[ly:ry,lx:rx], (0,0,17), (180,45,82))
            strip = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((2,10),np.uint8), anchor=(5,1))
            for contour in cv2.findContours(strip,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                tx, ty, tw, th = cv2.boundingRect(contour)
                if not (11 <= tw <= 22 and 2 <= th <= 5):
                    continue
                xx, yy = lx+tx-1, ly+ty-1
                cx, cy = xx+tw-10., yy+th*.5+16.
                if not (
                    max(bounds[0] + 8.0, ax1 - 4.0) < cx < min(bounds[2] - 8.0, ax2 + 4.0)
                    and max(bounds[1] + 8.0, ay1 - 4.0) < cy < min(bounds[3] - 8.0, ay2 + 4.0)
                ):
                    continue
                if min(np.count_nonzero(hsv[row,xx:xx+tw,2] < 39) for row in (yy-1,yy+th)) < tw*.65:
                    continue
                if cv2.countNonZero(red_raw[yy:yy+th,xx-8:xx]) < 2:
                    continue
                if not _has_real_slingshot_ring_and_no_monster(cx, cy, min_wood_px=9, min_wood_secs=3):
                    continue
                sectors = _count_weapon_ring_sectors(cx,cy)
                if sectors >= 4 and not _is_tree_sprite(cx,cy):
                    rank = 340 + 26*sectors - math.hypot(cx-pred_x,cy-pred_y) * 1.5
                    if rank > best_score:
                        best_score, best_pt, best_has_hp = rank, (cx,cy), True

        # A nearby projectile can obscure the top border of the HP bar.
        # CRITICAL (Iter37_W15 f=26395..26400 fix!): NEVER run when `best_has_hp` is already True or `best_score >= 255`,
        # and ALWAYS require real Slingshot wood sectors so blood droplets next to `头盔外星人` grey helmets NEVER steal lock!
        if .36 < hud_hp_ratio <= .54 and not best_has_hp and best_score < 255.0 and self._has_lock and 0 <= pred_x < W_WORK and 0 <= pred_y < H_WORK:
            lx, ly = max(12, int(pred_x)-44), max(54, int(pred_y)-58)
            roi = hsv[ly:min(H_WORK, ly+96), lx:min(W_WORK, lx+88)]
            trough = cv2.inRange(roi,(0,0,17),(180,65,90))
            trough = cv2.morphologyEx(trough,cv2.MORPH_OPEN,np.ones((3,8),np.uint8))
            for contour in cv2.findContours(trough,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                tx,ty,tw,th = cv2.boundingRect(contour)
                if not (8 <= tw <= 13 and 3 <= th <= 5):
                    continue
                xx,yy=lx+tx-1,ly+ty
                cx,cy=xx+tw-10.,yy+th*.5+16.
                if (
                    math.hypot(cx-pred_x,cy-pred_y)>36
                    or yy+th>=H_WORK
                    or not (ax1 - 4.0 <= cx <= ax2 + 4.0 and ay1 - 4.0 <= cy <= ay2 + 4.0)
                ):
                    continue
                if (cv2.countNonZero(hp_red[yy:yy+th,xx-7:xx]) >= 3*th
                        and np.count_nonzero(hsv[yy+th,xx-7:xx+tw,2]<42)>=tw-1
                        and _count_weapon_ring_sectors(cx,cy)>=4
                        and _has_real_slingshot_ring_and_no_monster(cx, cy, min_wood_px=9, min_wood_secs=3)
                        and not _is_tree_sprite(cx, cy)):
                    best_pt,best_has_hp=(cx,cy),True
                    break

        # Require a second observation before an implausible large relocation (> max(38px, max_gate + 16px)),
        # while NEVER blocking normal local 20..36px movement within the local search gate (Iter27_W7 f=8941 & Iter81_W12 f=20011 fix!).
        pending = self._pending_snap
        pend_ttl = int(getattr(self, "_pending_snap_ttl", 0))
        if (not getattr(self, "_last_is_fog", False)) and hud_hp_ratio < 0.90 and self._no_hp_frames >= 3 and pend_ttl > 1 and best_pt is None:
            self._pending_snap_ttl = pend_ttl - 1
        else:
            self._pending_snap = None
            self._pending_snap_ttl = 0
        reloc_slack = 8.0 if ((not best_has_hp) and hud_hp_ratio >= 0.95) else 16.0
        reloc_gate = max(38.0, max_gate + reloc_slack, 22.0 + 320.0 * dt)
        if (self._has_lock and best_pt is not None and self._lost_frames < 4
                and math.hypot(best_pt[0] - pred_x, best_pt[1] - pred_y) > reloc_gate
                and (pending is None or math.dist(best_pt, pending) > 26.0 + 320.0 * dt)):
            self._pending_snap = best_pt
            self._pending_snap_ttl = 2
            best_pt = None

        if spot_beacon is not None:
            bcx_sp, bcy_sp, unclip_sp = spot_beacon
            max_pt_sp = 30.0 if unclip_sp else 44.0
            if best_pt is not None and math.hypot(best_pt[0] - bcx_sp, best_pt[1] - bcy_sp) > max_pt_sp:
                best_pt = (bcx_sp, bcy_sp) if unclip_sp else None
            elif best_pt is None and unclip_sp:
                best_pt = (bcx_sp, bcy_sp)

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

    def _frame_masks(self, small, hsv, gray, q_small, is_fog: bool = False, px: float = 320.0, py: float = 200.0):
        """Independent color and foreground passes, concurrent with projectile & optical-flow tracking."""
        if is_fog:
            # Edge-Preserving Bilateral Spotlight Normalization (pure OpenCV C++ uint8, <1.5ms, zero ring artifacts!):
            q_bilat = cv2.bilateralFilter(q_small, 9, 24, 9)
            q_bilat = cv2.bilateralFilter(q_bilat, 7, 20, 7)
            bg_lin = cv2.resize(q_bilat, (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)
            bg_near = cv2.resize(q_bilat, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST)
            step_diff = cv2.cvtColor(cv2.absdiff(bg_lin, bg_near), cv2.COLOR_BGR2GRAY)
            _, step_mask = cv2.threshold(step_diff, 6, 255, cv2.THRESH_BINARY)
            bg_local = bg_lin.copy()
            cv2.copyTo(bg_near, step_mask, bg_local)
            gray_bg = cv2.cvtColor(bg_local, cv2.COLOR_BGR2GRAY)
            _, spot_lit = cv2.threshold(gray_bg, 17, 255, cv2.THRESH_BINARY)
            _, inner_lit = cv2.threshold(gray_bg, 61, 255, cv2.THRESH_BINARY)
            penumbra_mask = cv2.subtract(spot_lit, inner_lit)
            raw_diff = cv2.absdiff(small, bg_local)
            boosted = cv2.convertScaleAbs(raw_diff, alpha=1.65, beta=0)
            diff_u8 = cv2.bitwise_and(raw_diff, raw_diff, mask=inner_lit)
            cv2.copyTo(boosted, penumbra_mask, diff_u8)
            seam_dil = cv2.dilate(step_mask, self._k3, iterations=1)
            bare_floor = cv2.compare(gray, cv2.convertScaleAbs(gray_bg, alpha=0.58), cv2.CMP_GE)
            bare_seam = cv2.bitwise_and(seam_dil, bare_floor)
            half_diff = cv2.convertScaleAbs(diff_u8, alpha=0.5)
            cv2.copyTo(half_diff, bare_seam, diff_u8)
            dark_thresh_map = cv2.convertScaleAbs(gray_bg, alpha=0.44)
            dark_cand = cv2.compare(gray, dark_thresh_map, cv2.CMP_LT)
            dark_outline = cv2.bitwise_and(dark_cand, spot_lit)
            dark_outline[63:108, :68] = 0
        else:
            bg_local = cv2.resize(cv2.blur(q_small, (11, 11)), (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)
            diff_u8 = cv2.absdiff(small, bg_local)
            q_gray = cv2.resize(gray, (160, 100), interpolation=cv2.INTER_AREA)
            gray_bg = cv2.resize(cv2.blur(q_gray, (9, 9)), (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)
            _, dark_px = cv2.threshold(gray, 29, 255, cv2.THRESH_BINARY_INV)
            _, lit_bg = cv2.threshold(gray_bg, 52, 255, cv2.THRESH_BINARY)
            dark_outline = dark_px & lit_bg
            # Suppress 3px dark HUD drop-shadow under 3-digit coin/bag counters [63:108, :68] while keeping diff_bin & purple_mob_body 100% open!
            dark_outline[63:108, :68] = 0

        # Geometrically separate 1-2px floating UI damage numbers (both fresh `V=225..255` AND fading `V=138..224` '20 20 20'/'39'
        # digits + their 2px black drop-shadow) from solid >=12x8 `头盔外星人` (`Helmeted Alien`) silver domes (`V=138..218`) & hit-flashes:
        #   - Any solid dome/hit-flash survives `5x5` ellipse `MORPH_OPEN` (`_k_oval5`) with `contourArea >= 14.0`;
        #   - Every floating damage digit stroke ('20 20 20', '39', '+3', '-11') is 1-2px thin at 640x400 and produces `0` >=14px cores!
        floor_gray_cap = np.minimum(gray_bg, 124)
        _, silver_jump = cv2.threshold(cv2.subtract(gray, floor_gray_cap), 18, 255, cv2.THRESH_BINARY)
        # Include `V=92..125` (`gray - floor_gray_cap >= 18`) so wall/corner-vignetted `头盔外星人` silver domes (`V=92..122` over `bg=52..75`
        # on Wave 14 cool-stone floors in `Iter76_W14` f=23874/23881!) stay 100% visible in `silver_helmet_body` & `wall_mob_u8`!
        achrom_bright = cv2.bitwise_and(cv2.inRange(hsv, (0, 0, 92), (180, 44, 255)), silver_jump)
        achrom_arena = achrom_bright.copy()
        achrom_arena[:44, :] = 0
        achrom_arena[63:108, :68] = 0
        dome_cores_raw = cv2.morphologyEx(achrom_arena, cv2.MORPH_OPEN, self._k_oval5)
        dome_cores_clean = np.zeros_like(dome_cores_raw)
        for shc in cv2.findContours(dome_cores_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(shc) >= 14.0:
                cv2.drawContours(dome_cores_clean, [shc], -1, 255, -1)
        # Bridge 1px black digit-outline slits across metallic silver `头盔外星人` domes (`V=92..218`, excluding V>=219 pure-white font/puffs!)
        # so overlapping `"38"`/`"84"`/`"94"` damage numbers NEVER slice a 18x12 silver dome below `_k_oval5` and erase it via `thin_digit_with_outline` (Iter63_W18 f=32843/32849 fix!)!
        achrom_mid = cv2.bitwise_and(achrom_arena, cv2.inRange(hsv, (0, 0, 92), (180, 44, 218)))
        dome_bridged_raw = cv2.morphologyEx(cv2.morphologyEx(achrom_mid, cv2.MORPH_CLOSE, self._k3), cv2.MORPH_OPEN, self._k_oval5)
        for shc_b in cv2.findContours(dome_bridged_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(shc_b) >= 28.0:
                cv2.drawContours(dome_cores_clean, [shc_b], -1, 255, -1)
        # Reconstruct the 1-2px rounded edge of genuine domes clipped to `achrom_arena`:
        solid_domes = cv2.bitwise_and(cv2.dilate(dome_cores_clean, self._k3), achrom_arena)

        # Strip ALL fresh + fading floating digits (`V >= 138`) + yellow crit digits (`H=18..42`), while protecting `solid_domes` (+1px rim)
        # so `thin_digit_with_outline` NEVER eats `头盔外星人` outlines AND fading '20 20 20' NEVER form fake `ed=8.3` blocks!
        ui_digit_cand = cv2.bitwise_or(
            cv2.bitwise_and(cv2.inRange(hsv, (0, 0, 138), (180, 30, 255)), silver_jump),
            cv2.inRange(hsv, (18, 130, 175), (42, 255, 255)),
        )
        thin_digit_strokes = cv2.subtract(ui_digit_cand, cv2.dilate(solid_domes, self._k3))
        thin_digit_with_outline = cv2.dilate(thin_digit_strokes, self._k5)
        ui_bright = cv2.inRange(hsv, (0, 0, 224), (180, 28, 255))
        thick_white_core = cv2.morphologyEx(ui_bright, cv2.MORPH_OPEN, self._k5)

        silver_helmet_body = cv2.bitwise_and(solid_domes, cv2.inRange(hsv, (0, 0, 92), (180, 44, 218)))
        silver_helmet_body[63:108, :68] = 0

        diff_bin = cv2.bitwise_not(cv2.inRange(diff_u8, (0, 0, 0), (28, 28, 28)))
        purple_mob_body = cv2.inRange(hsv, (114, 38, 22), (165, 255, 245))
        vivid_purple_640 = cv2.inRange(hsv, (112, 54, 24), (168, 255, 248))
        deep_purple_640 = cv2.inRange(hsv, (114, 82, 24), (166, 255, 248))
        purple_bridged = cv2.bitwise_or(
            cv2.morphologyEx(purple_mob_body, cv2.MORPH_CLOSE, self._k_oval7),
            silver_helmet_body,
        )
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
        green_pixels = cv2.inRange(hsv, (34, 80, 62 if is_fog else 95), (88, 255, 255))
        green_ui_pixels = cv2.inRange(hsv, (34, 72, 85), (92, 255, 255))
        tree_canopy_640 = cv2.inRange(hsv, (30, 36, 26), (92, 240, 174))
        sat_leaf_640 = cv2.inRange(hsv, (36, 70, 40), (86, 255, 178))
        crystal_green_640 = cv2.inRange(hsv, (36, 98, 128), (88, 255, 255))
        return (tele_raw, green_pixels, green_ui_pixels, crimson_pixels, ui_bright,
                thick_white_core, purple_mob_body, vivid_purple_640, deep_purple_640,
                silver_helmet_body, purple_bridged, purple_mob_keep,
                outline_or_diff, fg_base, tree_canopy_640, sat_leaf_640, crystal_green_640)

    def analyze_640(self, small: np.ndarray, t_now: float) -> Dict[str, Any]:
        if small.shape[1] != W_WORK or small.shape[0] != H_WORK:
            small = cv2.resize(small, (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        dt = max(0.012, min(0.18, t_now - self._last_t)) if self._last_t > 0 else 0.035
        self._last_t = t_now

        self._frame_seq = int(getattr(self, "_frame_seq", 0)) + 1
        if self._frame_seq == 1 or (self._frame_seq & 15) == 0:
            self._cached_toast_box = self._detect_overlay_toast_box(small)
        toast_box = getattr(self, "_cached_toast_box", None)
        bounds = self.detect_arena_bounds(gray, toast_box=toast_box)
        mx1, my1, mx2, my2 = int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3])

        is_fog_now = bool(getattr(self, "_last_is_fog", False))
        v_red_min = 40 if is_fog_now else 100
        s_red_min1 = 140 if is_fog_now else 125
        s_red_min2 = 132 if is_fog_now else 115
        m_red1 = cv2.inRange(hsv, (0, s_red_min1, v_red_min), (14, 255, 255))
        m_red2 = cv2.inRange(hsv, (160, s_red_min2, v_red_min), (180, 255, 255))
        red_raw = cv2.bitwise_or(m_red1, m_red2, dst=m_red1)
        del m_red2

        # Quarter-res 160x100 smooth background blurs (~15x faster than 3 full-res 43x43 blurs, <0.15ms total!)
        # Neutralize top-left HUD HP/XP bar [0:15, 0:30], 16:9 black letterbox bars [:6]/[94:] (prevents 20px black-bar
        # blur halo creating a 430px fake bottom monster strip in w7_118_pre_occ_216.png!), and any Steam toast!
        q_small = cv2.resize(small, (160, 100), interpolation=cv2.INTER_AREA)
        floor_fill_bgr = q_small[32:48, 45:80].mean(axis=(0, 1)).astype(np.uint8)
        q_small[:15, :30] = q_small[20:26, 20:32].mean(axis=(0, 1)).astype(np.uint8)
        sat_full = cv2.extractChannel(hsv, 1)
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
        bg_v = cv2.resize(cv2.blur(q_v, (11, 11)), (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)

        hp_ratio = self.estimate_hp_ratio(small)
        px, py = self._find_player(hsv, red_raw, bg_v, bounds, dt, hud_hp_ratio=hp_ratio, value=value, sat_ch=sat_full)
        anchor_g = self.compute_world_interior_anchor(bounds, px, py)
        masks = _MASK_POOL.submit(
            self._frame_masks, small, hsv, gray, q_small, getattr(self, "_last_is_fog", False), px, py
        )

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
            # CRITICAL FOG-WAVE & BULLET-VOLLEY EGO-MOTION LAW (Iter65_W16 f=28605..28618 `matched_n=0/4` fix!):
            # Never place `goodFeaturesToTrack` floor corners in dark fog (`prev_gray < 42`) or on flying red bullets
            # (`red_raw` / `_prev_projs`), where 20 upward-flying `角盔苍蝇` orbs became the ONLY high-contrast corners in the
            # black fog and caused `cam_dy_pre` to measure the bullet volley's own velocity and cancel every bullet to `(0,0)`!
            bg_mask_pre[self._prev_gray_grid < 42] = 0
            red_grid_pre = cv2.resize(red_raw, (W_GRID, H_GRID), interpolation=cv2.INTER_NEAREST)
            bg_mask_pre[cv2.dilate(red_grid_pre, self._k5, iterations=1) > 0] = 0
            for _p_pr in self._prev_projs:
                cv2.circle(bg_mask_pre, (int(round(_p_pr[0] * 0.5)), int(round(_p_pr[1] * 0.5))), 6, 0, -1)
            if is_fog_now:
                fog_spot_m = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
                cv2.circle(fog_spot_m, (int(round(pgx_now)), int(round(pgy_now))), 36, 255, -1)
                bg_mask_pre &= fog_spot_m
            if self._prev_enemy_grid is not None:
                bg_mask_pre[cv2.dilate(self._prev_enemy_grid, self._k5, iterations=1) > 0] = 0
            cv2.circle(bg_mask_pre, (int(round(pgx_now)), int(round(pgy_now))), 20 if is_fog_now else 24, 0, -1)
            gft_pre = cv2.goodFeaturesToTrack(
                self._prev_gray_grid, maxCorners=28, qualityLevel=0.025, minDistance=12, mask=bg_mask_pre, blockSize=5
            )
            if gft_pre is not None and len(gft_pre) >= 4:
                p1_bg, st_bg, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray_grid, gray_grid, gft_pre, None, winSize=(11, 11), maxLevel=2
                )
                p0_bg_b, st_bg_b, _ = (
                    cv2.calcOpticalFlowPyrLK(gray_grid, self._prev_gray_grid, p1_bg, None, winSize=(11, 11), maxLevel=2)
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
        # Enforce Brotato's hard world-boundary camera pin: when the player has walked off screen center (`|px-320| > 36` or `|py-200| > 32`),
        # that camera axis is physically clamped against the outer world wall (`true cam_d == 0.0`)!
        if px < 284.0 or px > 356.0:
            cam_dx_pre = 0.0
        if py < 168.0 or py > 232.0:
            cam_dy_pre = 0.0
        cam_dx_640 = 2.0 * cam_dx_pre
        cam_dy_640 = 2.0 * cam_dy_pre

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
        # Mask tracked Elite/Boss overhead HP-bar zone from flat-red bullet false positives while keeping hot-core orbs!
        for tr_el in self._tracked_elites:
            ex_b = int(round((tr_el[0] + cam_dx_pre) * 2.0))
            ey_b = int(round((tr_el[1] + cam_dy_pre) * 2.0))
            ehy1, ehy2 = max(0, ey_b - 44), max(0, ey_b - 12)
            ehx1, ehx2 = max(0, ex_b - 24), min(W_WORK, ex_b + 24)
            if ehy2 > ehy1 and ehx2 > ehx1:
                bullet_self_mask[ehy1:ehy2, ehx1:ehx2] = 0
                hot_el = cv2.inRange(hsv[ehy1:ehy2, ehx1:ehx2], (0, 0, 228), (180, 150, 255))
                if np.any(hot_el):
                    bullet_self_mask[ehy1:ehy2, ehx1:ehx2][cv2.dilate(hot_el, self._k5, iterations=1) > 0] = 255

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
        near_cool_mob_640 = np.zeros((H_WORK, W_WORK), dtype=np.uint8)
        cv2.ellipse(enemy_self_mask, (ipx, ipy), (36, 33), 0, 0, 360, 0, -1)
        wx1, wx2 = max(0, ipx - 37), min(W_WORK, ipx + 37)
        wy1, wy2 = max(0, ipy - 34), min(H_WORK, ipy + 34)
        if wy2 > wy1 and wx2 > wx1:
            roi_w_hsv = hsv[wy1:wy2, wx1:wx2]
            # CRITICAL SELF-SLINGSHOT ANTI-GHOSTING LAW (w8_210434_strip_1_f530 F526..F530 fix!):
            # Slingshots (`弹弓`) have bright red/crimson rubber bands (`H 0..10 | 168..180`) + dark outlines!
            # NEVER unmask `H 0..8 | 168..179` or tiny <24px flecks inside `enemy_self_mask`, which turned our own
            # 6 orbiting Slingshots into `ed=3.2` fake monsters and paralyzed/reversed the player into charging Brutes!
            # Only unmask genuine solid purple/violet/slate-lavender monster torsos (`H 104..166`),
            # including `10px`-thin `触手` (`Tentacles`) sliced by `'26 26'` digits inside `(36,33)` (`MORPH_OPEN(_k3), area >= 9`
            # on saturated purple `H=114..166, S>=36` — 0 overlap with wooden/red Slingshots, Iter57_W12 f=20827/20831 `ed:16.4->6.0` fix!),
            # `S=18..35` slate-lavender `带鳍外星人` inside bright spotlight floor (`Iter56_W16 f=28638/28644` fix!),
            # PLUS 5x5-eroded solid crimson monster torsos (thin 2px Slingshot rubber bands vanish 100% under 5x5 erosion!):
            roi_bg_s_med = int(np.median(roi_w_hsv[:, :, 1]))
            min_slate_s = max(17, min(34, roi_bg_s_med + 9))
            sat_purple = cv2.inRange(roi_w_hsv, (114, 36, 24), (166, 255, 248))
            sat_p_open = cv2.morphologyEx(sat_purple, cv2.MORPH_OPEN, self._k3)
            if int(cv2.countNonZero(sat_p_open)) >= 9:
                for spc in cv2.findContours(sat_p_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    if cv2.contourArea(spc) >= 8:
                        keep_sp = np.zeros_like(sat_purple)
                        cv2.drawContours(keep_sp, [spc], -1, 255, -1)
                        keep_sp = cv2.dilate(keep_sp, self._k3, iterations=1)
                        enemy_self_mask[wy1:wy2, wx1:wx2][keep_sp > 0] = 255
            purple_mob = cv2.bitwise_or(
                sat_purple,
                cv2.inRange(roi_w_hsv, (104, min_slate_s, 24), (166, 255, 248)),
            )
            purple_mob = cv2.morphologyEx(purple_mob, cv2.MORPH_CLOSE, self._k_oval7)
            purple_core = cv2.erode(purple_mob, self._k3, iterations=1)
            if int(cv2.countNonZero(purple_core)) >= 10:
                for pmc in cv2.findContours(purple_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    if cv2.contourArea(pmc) >= 8:
                        keep_pm = np.zeros_like(purple_mob)
                        cv2.drawContours(keep_pm, [pmc], -1, 255, -1)
                        keep_pm = cv2.dilate(keep_pm, self._k5, iterations=1)
                        enemy_self_mask[wy1:wy2, wx1:wx2][keep_pm > 0] = 255
            # Subtract Slingshot wood/tan handles + 3x3 halo inside this tiny 74x68 ROI so our own 6 Slingshots never unmask,
            # EXCEPT never treat bright neon-yellow crit digits (`"84"`, `"94"`, H=17..33, S>=175, V>=190) as wood (Iter63_W18 f=32843/32849 fix!)!
            roi_wood = cv2.inRange(roi_w_hsv, (8, 36, 36), (30, 255, 238))
            roi_crit_y = cv2.inRange(roi_w_hsv, (17, 175, 190), (33, 255, 255))
            roi_wood = cv2.subtract(roi_wood, roi_crit_y)
            roi_wood_d = cv2.dilate(roi_wood, self._k3, iterations=1)
            crim_roi = cv2.bitwise_or(
                cv2.inRange(roi_w_hsv, (0, 95, 38), (13, 255, 168)),
                cv2.inRange(roi_w_hsv, (163, 95, 38), (180, 255, 168)),
            )
            # Bridge 1px internal horn/visor slits (`MORPH_CLOSE(_k3)`) before 5x5 solid-core erosion so crescent-horned
            # dark helmets (`cc(373,143)` in Iter63_W18 f=32829) aren't sliced in half at `(36,33)`, while 2px Slingshot bands still erode to 0!
            crim_core5 = cv2.erode(cv2.morphologyEx(crim_roi, cv2.MORPH_CLOSE, self._k3), self._k5, iterations=1)
            if int(cv2.countNonZero(crim_core5)) >= 6:
                for cmc in cv2.findContours(crim_core5, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    if cv2.contourArea(cmc) >= 5:
                        keep_cm = np.zeros_like(crim_roi)
                        cv2.drawContours(keep_cm, [cmc], -1, 255, -1)
                        keep_cm = cv2.dilate(keep_cm, self._k5, iterations=1)
                        enemy_self_mask[wy1:wy2, wx1:wx2][keep_cm > 0] = 255
            # Unmask compact Spotlight-Fog-darkened crimson Horned Chargers (`角盔冲刺怪`, `is_fog_now == True`, `V=18..90, S=68..255`,
            # `14..20x14..20px` in `Iter101_W7` vf=8674..8678 where spotlight fog dropped `V` below `38` inside `(36,33)`!):
            # Strictly gated on `is_fog_now` so lit dirt/blood-splatter waves (`W9 f=13861`, `W15`) remain 100% pixel-identical!
            keep_cd_any = np.zeros_like(crim_roi)
            if is_fog_now:
                crim_dark_roi = cv2.subtract(
                    cv2.bitwise_or(
                        cv2.inRange(roi_w_hsv, (0, 68, 18), (11, 255, 168)),
                        cv2.inRange(roi_w_hsv, (164, 68, 18), (180, 255, 168)),
                    ),
                    roi_wood_d,
                )
                cv2.ellipse(crim_dark_roi, (ipx - wx1, ipy - wy1), (12, 13), 0, 0, 360, 0, -1)
                crim_dark_er3 = cv2.erode(cv2.morphologyEx(crim_dark_roi, cv2.MORPH_CLOSE, self._k3), self._k3, iterations=1)
                if int(cv2.countNonZero(crim_dark_er3)) >= 14:
                    for cdc in cv2.findContours(crim_dark_er3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        if cv2.contourArea(cdc) >= 16.0:
                            keep_cd = np.zeros_like(crim_roi)
                            cv2.drawContours(keep_cd, [cdc], -1, 255, -1)
                            keep_cd = cv2.dilate(keep_cd, self._k3, iterations=1)
                            keep_cd_any = cv2.bitwise_or(keep_cd_any, keep_cd)
                            enemy_self_mask[wy1:wy2, wx1:wx2][keep_cd > 0] = 255

            # Unmask BOTH white/pale AND mid-grey (`头盔外星人` V=58..255 S<=58, striped `追猎怪` Tornado Pursuers, & V=251..255 pure-white hit-flashing `壮怪` in Iter45_W9 f=13050/13051!) inside the
            # r=14..36 weapon ring using 3x3 (NOT 5x5, which erased all 13x9 Helmeted Aliens in Iter37_W15 f=26378!) solid-core check,
            # while subtracting `wood_sling` and 1-2px thin fresh/fading UI digit strokes so our 6 orbiting Slingshots & '33' popups NEVER ghost!
            pale_mob = cv2.inRange(roi_w_hsv, (0, 0, 62), (180, 56, 255))
            # Subtract local dirt/stone floor background (`|V - min(bg_v, 124)| < 14`) so flat grey fog floor never fills `pale_mob`
            # AND dense `"39"` white digit clouds never bleach `roi_bg_v` to 175 and blind point-blank `头盔外星人` (including mid-grey iron rims on V~100 W18 floors)!
            roi_bg_v = np.minimum(bg_v[wy1:wy2, wx1:wx2], 124)
            _, fg_v_jump = cv2.threshold(cv2.absdiff(roi_w_hsv[:, :, 2], roi_bg_v), 14, 255, cv2.THRESH_BINARY)
            pale_mob = cv2.bitwise_and(pale_mob, fg_v_jump)
            pale_mob = cv2.subtract(pale_mob, roi_wood_d)
            # Strip 1..2px thin fresh & fading UI font strokes (`V >= 138`) while preserving solid >=5x5 oval `头盔外星人` domes
            # (including `V=90..123` vignetted iron helmets inside `(36,33)`, matching `silver_helmet_body` `V>=92` in `Iter78_W16` f=69780/69946 fix!)!
            pale_digit = cv2.bitwise_and(cv2.inRange(roi_w_hsv, (0, 0, 138), (180, 30, 255)), fg_v_jump)
            pale_solid5 = cv2.morphologyEx(pale_digit, cv2.MORPH_OPEN, self._k_oval5)
            roi_pos_jump = (
                (roi_w_hsv[:, :, 2].astype(np.int16) - np.minimum(bg_v[wy1:wy2, wx1:wx2], 106).astype(np.int16)) >= 16
            ).astype(np.uint8) * 255
            pale_mid_dome = cv2.subtract(
                cv2.bitwise_and(cv2.inRange(roi_w_hsv, (0, 0, 90), (180, 44, 218)), roi_pos_jump),
                roi_wood_d,
            )
            pale_mid_bridged = cv2.morphologyEx(cv2.morphologyEx(pale_mid_dome, cv2.MORPH_CLOSE, self._k3), cv2.MORPH_OPEN, self._k_oval5)
            for pmb_c in cv2.findContours(pale_mid_bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                if cv2.contourArea(pmb_c) >= 20.0:
                    cv2.drawContours(pale_solid5, [pmb_c], -1, 255, -1)
                    cv2.drawContours(pale_mob, [pmb_c], -1, 255, -1)
            pale_thin_digits = cv2.subtract(pale_digit, cv2.dilate(pale_solid5, self._k3))
            pale_mob = cv2.subtract(pale_mob, pale_thin_digits)
            # Unmask cool-grey / dark-iron / dark-slate monster bodies (`头盔外星人` & `带鳍外星人` whose `V~85..112` matches
            # `bg_v~98` warm-brown dirt so `|V - bg_v| < 14`, `Iter92_W15` f=27188/27200/27232/27280 `(36,33)` blind-ring fix!):
            # Uses 3-channel BGR foreground jump against `q_small` floor blur while excluding wooden Slingshot forks, red bands,
            # green drops, and 1-2px `'31'` UI digit strokes + outlines, requiring a solid >=5x5 oval core (`area >= 20`)!
            if not is_fog_now:
                arena_sample = small[80:330:8, 60:580:8]
                # Measure true arena-wide floor warmth (`median(R - B) >= 16`, e.g. Wave 15 warm-brown dirt `+25..+30`),
                # 100% immune to local red Butcher lasers (`f=16775` grey floor `+1`!) & cool-grey stone (`f=19708` `+5`!):
                if float(np.median(arena_sample[:, :, 2].astype(np.int16) - arena_sample[:, :, 0].astype(np.int16))) >= 16.0:
                    bg_bgr_full = cv2.resize(cv2.blur(q_small, (11, 11)), (W_WORK, H_WORK), interpolation=cv2.INTER_LINEAR)
                    roi_bg_sub = bg_bgr_full[wy1:wy2, wx1:wx2]
                    sx1_e, sx2_e = max(0, ipx - 54), min(W_WORK, ipx + 54)
                    sy1_e, sy2_e = max(0, ipy - 51), min(H_WORK, ipy + 51)
                    ext_diff = cv2.absdiff(small[sy1_e:sy2_e, sx1_e:sx2_e], bg_bgr_full[sy1_e:sy2_e, sx1_e:sx2_e])
                    ext_fg = cv2.bitwise_not(cv2.inRange(ext_diff, (0, 0, 0), (26, 26, 26)))
                    ext_hsv_sub = hsv[sy1_e:sy2_e, sx1_e:sx2_e]
                    ext_bright_red = cv2.bitwise_and(
                        red_raw[sy1_e:sy2_e, sx1_e:sx2_e],
                        (ext_hsv_sub[:, :, 2] >= 132).astype(np.uint8) * 255,
                    )
                    ext_excl = cv2.bitwise_or(
                        cv2.dilate(ext_bright_red, self._k_oval7, iterations=1),
                        cv2.dilate(cv2.inRange(ext_hsv_sub, (33, 50, 45), (94, 255, 255)), self._k5, iterations=1),
                    )
                    ext_fg = cv2.subtract(ext_fg, ext_excl)
                    ext_ann = np.zeros_like(ext_fg)
                    cv2.ellipse(ext_ann, (ipx - sx1_e, ipy - sy1_e), (52, 49), 0, 0, 360, 255, -1)
                    cv2.ellipse(ext_ann, (ipx - sx1_e, ipy - sy1_e), (36, 33), 0, 0, 360, 0, -1)
                    ext_ann_raw = cv2.morphologyEx(cv2.bitwise_and(ext_fg, ext_ann), cv2.MORPH_OPEN, self._k3)
                    ext_ann_fg = np.zeros_like(ext_ann_raw)
                    for eac in cv2.findContours(ext_ann_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        if cv2.contourArea(eac) >= 95.0:
                            cv2.drawContours(ext_ann_fg, [eac], -1, 255, -1)
                    if np.any(ext_ann_fg):
                        k45_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
                        ext_reach_roi = cv2.dilate(ext_ann_fg, k45_e, iterations=1)[
                            (wy1 - sy1_e):(wy2 - sy1_e), (wx1 - sx1_e):(wx2 - sx1_e)
                        ]
                        roi_bgr = small[wy1:wy2, wx1:wx2]
                        roi_bgr_diff = cv2.absdiff(roi_bgr, roi_bg_sub)
                        roi_fg3 = cv2.bitwise_not(cv2.inRange(roi_bgr_diff, (0, 0, 0), (24, 24, 24)))
                        roi_dark_out = ((roi_w_hsv[:, :, 2] <= 34) & (bg_v[wy1:wy2, wx1:wx2] >= 52)).astype(np.uint8) * 255
                        roi_cmax = np.maximum(np.maximum(roi_bgr[:, :, 0], roi_bgr[:, :, 1]), roi_bgr[:, :, 2])
                        roi_cmin = np.minimum(np.minimum(roi_bgr[:, :, 0], roi_bgr[:, :, 1]), roi_bgr[:, :, 2])
                        roi_achrom_dark = (((roi_cmax - roi_cmin) <= 28) & (roi_w_hsv[:, :, 2] <= 224)).astype(np.uint8) * 255
                        roi_cool_cand = cv2.bitwise_and(cv2.bitwise_or(roi_fg3, roi_dark_out), roi_achrom_dark)
                        roi_sling_red = cv2.dilate(
                            cv2.bitwise_or(
                                cv2.inRange(roi_w_hsv, (0, 68, 36), (14, 255, 255)),
                                cv2.inRange(roi_w_hsv, (162, 68, 36), (180, 255, 255)),
                            ),
                            self._k3,
                            iterations=1,
                        )
                        roi_grn_d = cv2.dilate(cv2.inRange(roi_w_hsv, (33, 55, 45), (94, 255, 255)), self._k3, iterations=1)
                        roi_cool_cand = cv2.subtract(
                            cv2.subtract(cv2.subtract(cv2.subtract(roi_cool_cand, roi_wood_d), roi_sling_red), roi_grn_d),
                            pale_thin_digits,
                        )
                        cv2.ellipse(roi_cool_cand, (ipx - wx1, ipy - wy1), (12, 13), 0, 0, 360, 0, -1)
                        roi_cool_solid = cv2.morphologyEx(
                            cv2.morphologyEx(roi_cool_cand, cv2.MORPH_CLOSE, self._k3),
                            cv2.MORPH_OPEN,
                            self._k_oval5,
                        )
                        roi_dk_dil = cv2.dilate(roi_dark_out, self._k3, iterations=1)
                        for rcc in cv2.findContours(roi_cool_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                            rcc_area = cv2.contourArea(rcc)
                            if rcc_area < 18.0:
                                continue
                            rcc_m = np.zeros_like(roi_cool_solid)
                            cv2.drawContours(rcc_m, [rcc], -1, 255, -1)
                            if int(np.count_nonzero(cv2.bitwise_and(rcc_m, roi_dk_dil))) < 6:
                                continue
                            if not bool(np.any(cv2.bitwise_and(rcc_m, ext_reach_roi))):
                                continue
                            pale_mob = cv2.bitwise_or(pale_mob, rcc_m)
                            if rcc_area >= 26.0:
                                near_cool_mob_640[wy1:wy2, wx1:wx2] = cv2.bitwise_or(near_cool_mob_640[wy1:wy2, wx1:wx2], rcc_m)
            cv2.ellipse(pale_mob, (ipx - wx1, ipy - wy1), (12, 13), 0, 0, 360, 0, -1)
            pale_closed = cv2.morphologyEx(pale_mob, cv2.MORPH_CLOSE, self._k3)
            pale_eroded = cv2.erode(pale_closed, self._k3, iterations=1)
            if int(cv2.countNonZero(pale_eroded)) >= 10:
                pc_list, _ = cv2.findContours(pale_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for pc in pc_list:
                    if cv2.contourArea(pc) >= 9:
                        keep_pale = np.zeros_like(pale_mob)
                        cv2.drawContours(keep_pale, [pc], -1, 255, -1)
                        keep_pale = cv2.dilate(keep_pale, self._k3, iterations=1)
                        enemy_self_mask[wy1:wy2, wx1:wx2][keep_pale > 0] = 255
        cv2.ellipse(enemy_self_mask, (ipx, ipy), (12, 13), 0, 0, 360, 0, -1)
        # Mask ONLY actual flat-red / neutral-grey dark-trough pixels inside the tight 28x7 player HP bar strip (`ipy-22:ipy-15`)
        # so silver `头盔外星人` domes (`S<=48, V>=105`), purple mobs, & dark-crimson `角盔冲刺怪` standing North of the player are NEVER erased!
        ehp_y1, ehp_y2 = max(0, ipy - 22), max(0, ipy - 15)
        ehp_x1, ehp_x2 = max(0, ipx - 14), min(W_WORK, ipx + 14)
        if ehp_y2 > ehp_y1 and ehp_x2 > ehp_x1:
            ehp_hsv = hsv[ehp_y1:ehp_y2, ehp_x1:ehp_x2]
            ehp_bar_px = (
                (((ehp_hsv[:, :, 0] <= 14) | (ehp_hsv[:, :, 0] >= 166)) & (ehp_hsv[:, :, 1] >= 110) & (ehp_hsv[:, :, 2] >= 74))
                | ((ehp_hsv[:, :, 2] <= 64) & (ehp_hsv[:, :, 1] <= 58))
            )
            if wy2 > wy1 and wx2 > wx1 and np.any(keep_cd_any):
                cd_sub = keep_cd_any[(ehp_y1 - wy1):(ehp_y2 - wy1), (ehp_x1 - wx1):(ehp_x2 - wx1)]
                if cd_sub.shape == ehp_bar_px.shape:
                    ehp_bar_px = ehp_bar_px & (cd_sub == 0)
            enemy_self_mask[ehp_y1:ehp_y2, ehp_x1:ehp_x2][ehp_bar_px] = 0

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
        slash_beam_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        spawn_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)

        r_contours, _ = cv2.findContours(red_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        new_prev_projs: List[Tuple[float, float, float, float]] = []
        used_prev_proj: set = set()
        raw_bullet_cores: List[Tuple[float, float]] = []
        _, blk30_u8 = cv2.threshold(value, 30, 255, cv2.THRESH_BINARY_INV)
        blk30_dil3 = cv2.dilate(blk30_u8, self._k3, iterations=1)
        vp_t_r, vp_b_r = getattr(self, "_last_vp", (VP_TOP, VP_BOT))

        for c in r_contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if (bw >= 210 or bh >= 165) and (x <= 14 or x + bw >= W_WORK - 14 or y <= vp_t_r + 16 or y + bh >= vp_b_r - 14):
                continue
            area = cv2.contourArea(c)
            if area < 9:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            patch_v = value[y:y + bh, x:x + bw]
            patch_s = sat_full[y:y + bh, x:x + bw]
            red_play_sub = red_play[y:y + bh, x:x + bw]
            n_red = int(cv2.countNonZero(red_play_sub))
            if n_red == 0:
                continue
            red_mask_local = red_play_sub > 0
            # Vignette-adaptive & Spotlight-Fog-adaptive brightness scale (Iter53_W13 corner Spawn 'X', Iter65_W16 fog-ring,
            # & Iter77_W16 f=29516/29534/29542 multi-orb `bg_v` self-inflation in screen-border radial vignette fix!):
            loc_bg_b = float(bg_v[min(H_WORK - 1, max(0, int(cy))), min(W_WORK - 1, max(0, int(cx)))])
            rad_vig_cap = max(0.72, 1.04 - 0.31 * math.hypot((cx - 320.0) / 320.0, (cy - 200.0) / 200.0))
            vig_floor = 0.28 if is_fog_now else 0.62
            vig_k = max(vig_floor, min(1.0, loc_bg_b / 86.0, rad_vig_cap))
            v_spawn_vig = max(112, int(172.0 * vig_k))
            v_tele_vig = max(105, int(150.0 * vig_k))
            # Fast O(N) integer 90th-percentile check (150x faster than np.percentile per contour!):
            # 90th percentile >= 198  <==>  more than 10% of red pixels have V >= 198!
            pv_red = patch_v[red_mask_local]
            ps_red = patch_s[red_mask_local]
            n_bright198 = int((pv_red >= 198).sum())
            n_bright_spawn = int(((pv_red >= v_spawn_vig) & (ps_red >= 112)).sum())
            n_telegraph150 = int(((pv_red >= v_tele_vig) & (ps_red >= 130)).sum())
            is_neon_red = (n_bright198 * 10) > n_red
            is_spawn_red = (n_bright_spawn * 10) > n_red
            is_telegraph_red = (n_telegraph150 * 5) > n_red
            aspect = bw / max(1.0, float(bh))
            # Exact 2D Bounding-Box Diagonal Theorem: when `bw <= 28 and bh <= 28`, `long_side <= hypot(28, 28) = 39.6 < 42.0`,
            # so `has_x_beam_gap`, `is_straight_tilted_beam`, `is_curved_oval_arch`, and `is_elongated_telegraph` are guaranteed False!
            solidity: Optional[float] = None
            red_band_pre: Optional[np.ndarray] = None
            n_blk_pre = 0
            col_h_pre: Optional[np.ndarray] = None
            has_x_beam_gap = False
            is_straight_tilted_beam = False
            is_curved_oval_arch = False
            is_elongated_telegraph = False
            long_side = float(max(bw, bh))
            short_side = float(max(1, min(bw, bh)))
            elongation = long_side / short_side
            rect_fill = area / max(1.0, long_side * short_side)
            if bw > 28 or bh > 28:
                hull_area = max(1.0, cv2.contourArea(cv2.convexHull(c)))
                solidity = area / hull_area
                (_, _), (rw_m, rh_m), _ = cv2.minAreaRect(c)
                long_side = max(rw_m, rh_m)
                short_side = max(1.0, min(rw_m, rh_m))
                elongation = long_side / short_side
                rect_fill = area / max(1.0, long_side * short_side)
                red_band_pre = cv2.dilate(red_play_sub, self._k3, iterations=1) > 0
                n_blk_pre = int((red_band_pre & (patch_v <= 28)).sum())
                col_h_pre = np.count_nonzero(red_mask_local, axis=0)
                if bw >= 54 and bh >= 26 and max(bw, bh) >= 68 and n_blk_pre <= int(n_red * 0.28):
                    act_cols = np.flatnonzero(col_h_pre >= 4)
                    if act_cols.size >= 14:
                        sub_act = red_mask_local[:, act_cols]
                        y_top_c = np.argmax(sub_act, axis=0)
                        y_bot_c = bh - 1 - np.argmax(sub_act[::-1, :], axis=0)
                        if int(np.max((y_bot_c - y_top_c + 1) - col_h_pre[act_cols])) >= 14:
                            has_x_beam_gap = True
                is_straight_tilted_beam = (long_side >= 46.0) and (
                    (short_side <= 21.5 and elongation >= 3.8)
                    or (short_side <= 25.5 and elongation >= 4.0 and rect_fill >= 0.43)
                    or (long_side >= 80.0 and short_side <= 33.0 and elongation >= 3.35 and n_blk_pre <= int(n_red * 0.22) and not has_x_beam_gap and int(np.median(col_h_pre[col_h_pre > 0])) >= 10)
                )
                is_curved_oval_arch = (
                    (not is_straight_tilted_beam)
                    and (not has_x_beam_gap)
                    and n_blk_pre <= int(n_red * 0.18)
                    and 36 <= bw <= 185
                    and 22 <= bh <= 68
                    and int(col_h_pre.max()) <= 28
                    and (int(col_h_pre.max()) <= int(bh * 0.78))
                    and (col_h_pre.size < 16 or int(col_h_pre[6:-6].min()) <= int(col_h_pre.max() * 0.66))
                )
                is_elongated_telegraph = (not is_curved_oval_arch) and (
                    n_blk_pre <= int(n_red * (0.64 if is_straight_tilted_beam else 0.52))
                ) and (
                    (long_side >= 42.0 and short_side <= 25.5 and elongation >= 2.5)
                    or (long_side >= 58.0 and short_side <= 25.5 and rect_fill < 0.56)
                    or (long_side >= 72.0 and short_side <= 33.5 and elongation >= 3.25)
                    or (has_x_beam_gap and long_side >= 66.0 and rect_fill <= 0.48)
                )

            # Vignette-adaptive hot-core & halo thresholds (w7_104_raw_294.png corner+low-HP vignette fix!):
            # Brotato's radial corner + low-HP vignette multiplies world bullet brightness by ~0.66..0.85x in screen corners
            # (dropping white bullet cores from V=255 to V=170..213 while keeping 0 black outline and 3/4 red halo surround!).
            is_penumbra_box = is_fog_now and (
                math.hypot((x + bw * 0.5) - px, (y + bh * 0.5) - py) > 66.0
                or math.hypot(float(x if (x + bw * 0.5) < px else (x + bw)) - px, float(y if (y + bh * 0.5) < py else (y + bh)) - py) > 74.0
            )
            v_halo_hi = 46 if is_penumbra_box else max(66 if is_fog_now else 112, int(186.0 * vig_k))
            v_halo_lo = 40 if is_penumbra_box else max(60 if is_fog_now else 108, int(182.0 * vig_k))
            v_core_min = 68 if is_penumbra_box else max(96 if is_fog_now else 142, int(228.0 * vig_k))
            v_orb_fb = 82 if is_penumbra_box else max(112 if is_fog_now else 152, int(244.0 * vig_k))
            v_neon_vig = 48 if is_penumbra_box else max(70 if is_fog_now else 120, int(196.0 * vig_k))
            is_vig_red = is_neon_red or is_penumbra_box or (
                vig_k < 0.88 and (int(((pv_red >= v_neon_vig) & (ps_red >= 140)).sum()) * 10 > n_red)
            )

            bullet_cores: List[Tuple[float, float]] = []
            has_white_laser_core = False
            has_neon_halo = bool(((pv_red >= v_halo_hi) & (ps_red >= (128 if is_penumbra_box else 135))).any())
            fan_candidate = (is_elongated_telegraph and short_side >= 10.0 and len(self._prev_projs) >= 2) or (
                is_penumbra_box and is_elongated_telegraph and short_side >= 9.0
            )
            is_verified_orb_fan = False
            if (not is_elongated_telegraph or fan_candidate) and is_vig_red and has_neon_halo:
                ry_e1, ry_e2 = max(0, y - 4), min(H_WORK, y + bh + 4)
                rx_e1, rx_e2 = max(0, x - 4), min(W_WORK, x + bw + 4)
                ext_v = value[ry_e1:ry_e2, rx_e1:rx_e2]
                ext_s = sat_full[ry_e1:ry_e2, rx_e1:rx_e2]
                eh, ew = ext_v.shape
                if is_penumbra_box:
                    # Pixelwise GPU spotlight shader step (`r = 71px` around `(px, py)` where brightness drops 1.0x -> 0.34x,
                    # `Iter97_W16` f=27862 `54x46` cross-boundary 10-orb cluster fix!):
                    gy_e = (np.arange(ry_e1, ry_e2, dtype=np.float32) - py)[:, None]
                    gx_e = (np.arange(rx_e1, rx_e2, dtype=np.float32) - px)[None, :]
                    in_pen = (gx_e * gx_e + gy_e * gy_e) > (71.0 * 71.0)
                    v_core_map = np.where(in_pen, 66, max(168, int(228.0 * min(1.0, rad_vig_cap))))
                    v_halo_map = np.where(in_pen, 40, max(135, int(182.0 * min(1.0, rad_vig_cap))))
                    uw_bool = (ext_v >= v_core_map) & (ext_s <= 124)
                    has_uw = bool(uw_bool.any())
                else:
                    in_pen = None
                    v_halo_map = v_halo_lo
                    uw_bool = (ext_v >= v_core_min) & (ext_s <= 118)
                    has_uw = bool(uw_bool.any())
                if has_uw or max(ew, eh) >= 24:
                    ext_r = (red_play[ry_e1:ry_e2, rx_e1:rx_e2] > 0) & (ext_v >= v_halo_map) & (ext_s >= (124 if is_penumbra_box else 130))
                    halo_touch_ext = None
                    if is_penumbra_box and in_pen is not None:
                        blk_pen = cv2.dilate((ext_v <= 11).astype(np.uint8), self._k3, iterations=1) > 0
                        ext_blk_touch = np.where(in_pen, blk_pen, blk30_dil3[ry_e1:ry_e2, rx_e1:rx_e2] > 0)
                    elif is_fog_now and loc_bg_b < 58.0:
                        blk_thr_f = max(10, int(loc_bg_b * 0.42))
                        ext_blk_touch = cv2.dilate((ext_v <= blk_thr_f).astype(np.uint8), self._k3, iterations=1) > 0
                    else:
                        ext_blk_touch = blk30_dil3[ry_e1:ry_e2, rx_e1:rx_e2] > 0
                    if max(ew, eh) >= 24:
                        white_laser_clean = ((ext_v >= max(175, v_core_min - 18)) & (ext_s <= 162) & (~ext_blk_touch)).astype(np.uint8) * 255
                        if cv2.countNonZero(white_laser_clean) >= 20:
                            halo_touch_ext = cv2.dilate(ext_r.astype(np.uint8), self._k5, iterations=1) > 0
                            for lhc in cv2.findContours(white_laser_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                                lhx, lhy, lhbw, lhbh = cv2.boundingRect(lhc)
                                if max(lhbw, lhbh) >= 24 and len(lhc) >= 5:
                                    (_, _), (lhrw, lhrh), _ = cv2.minAreaRect(lhc)
                                    hl_c, hs_c = max(lhrw, lhrh), max(1.0, min(lhrw, lhrh))
                                    if hl_c >= 26.0 and hs_c <= 12.5 and (hl_c / hs_c) >= 3.4:
                                        lhc_mask = white_laser_clean[lhy:lhy + lhbh, lhx:lhx + lhbw] > 0
                                        n_lhc = max(1, int(lhc_mask.sum()))
                                        n_halo_lhc = int((lhc_mask & halo_touch_ext[lhy:lhy + lhbh, lhx:lhx + lhbw]).sum())
                                        if n_halo_lhc * 4 >= n_lhc * 3:
                                            has_white_laser_core = True
                                            lhc_world_half = ((lhc + np.array([[[rx_e1, ry_e1]]], dtype=np.int32)) * 0.5).astype(np.int32)
                                            cv2.drawContours(bullet_grid, [lhc_world_half], -1, 255, thickness=-1)
                                            cv2.drawContours(bullet_grid, [lhc_world_half], -1, 255, thickness=6)
                                            cv2.drawContours(slash_beam_grid, [lhc_world_half], -1, 255, thickness=-1)
                                            cv2.drawContours(slash_beam_grid, [lhc_world_half], -1, 255, thickness=6)
                                            slash_tele_count += 1
                    if has_uw:
                        unclipped_white_u8 = uw_bool.astype(np.uint8) * 255
                        hc_list, _ = cv2.findContours(unclipped_white_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        for hc in hc_list:
                            hx0, hy0, hbw, hbh = cv2.boundingRect(hc)
                            if hbw < 2 or hbh < 2 or hbw > 13 or hbh > 13 or not (0.42 <= (hbw / float(hbh)) <= 2.4):
                                continue
                            hc_sub_w = uw_bool[hy0:hy0 + hbh, hx0:hx0 + hbw]
                            if bool((hc_sub_w & ext_blk_touch[hy0:hy0 + hbh, hx0:hx0 + hbw]).any()):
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
                            if not (
                                0 <= cy_h < eh
                                and 0 <= cx_h < ew
                                and bool(ext_r[max(0, hy0 - 2):min(eh, hy0 + hbh + 2), max(0, hx0 - 2):min(ew, hx0 + hbw + 2)].any())
                            ):
                                continue
                            bx_w = rx_e1 + lx_h
                            by_w = ry_e1 + ly_h
                            if not (x - 1 <= bx_w <= x + bw + 1 and y - 1 <= by_w <= y + bh + 1):
                                continue
                            r_up = bool(ext_r[max(0, cy_h - 8):cy_h, max(0, cx_h - 2):min(ew, cx_h + 3)].any())
                            r_dn = bool(ext_r[min(eh, cy_h + 1):min(eh, cy_h + 9), max(0, cx_h - 2):min(ew, cx_h + 3)].any())
                            r_lt = bool(ext_r[max(0, cy_h - 2):min(eh, cy_h + 3), max(0, cx_h - 8):cx_h].any())
                            r_rt = bool(ext_r[max(0, cy_h - 2):min(eh, cy_h + 3), min(ew, cx_h + 1):min(ew, cx_h + 9)].any())
                            n_card_r = int(r_up) + int(r_dn) + int(r_lt) + int(r_rt)
                            if n_card_r >= 3:
                                bullet_cores.append((bx_w, by_w))
                            elif n_card_r == 2 and hbw <= 13 and hbh <= 13 and len(hc_list) >= 2:
                                if halo_touch_ext is None:
                                    halo_touch_ext = cv2.dilate(ext_r.astype(np.uint8), self._k5, iterations=1) > 0
                                if int((hc_sub_w & halo_touch_ext[hy0:hy0 + hbh, hx0:hx0 + hbw]).sum()) == int(hc_sub_w.sum()):
                                    bullet_cores.append((bx_w, by_w))

            if fan_candidate:
                if has_white_laser_core:
                    bullet_cores.clear()
                else:
                    matched_fan_cores = [
                        (bx, by)
                        for bx, by in bullet_cores
                        if any(
                            math.hypot(
                                bx - p_pr[0] - cam_dx_640 - p_pr[2] * dt,
                                by - p_pr[1] - cam_dy_640 - p_pr[3] * dt,
                            ) < 11.5
                            for p_pr in self._prev_projs
                        )
                    ]
                    n_fc = len(bullet_cores)
                    n_fm = len(matched_fan_cores)
                    max_pair_d = 0.0
                    if n_fc >= 2:
                        for i_fc in range(n_fc):
                            for j_fc in range(i_fc + 1, n_fc):
                                d_fc = math.hypot(
                                    bullet_cores[i_fc][0] - bullet_cores[j_fc][0],
                                    bullet_cores[i_fc][1] - bullet_cores[j_fc][1],
                                )
                                if d_fc > max_pair_d:
                                    max_pair_d = d_fc
                    # Preserve newly-spit 2..4-orb `角盔苍蝇` / `苍蝇` volleys on spawn frame 1 (`n_fm == 0`, Iter77_W16
                    # f=29516/29534/29542 `sl=3` fix!) so compact zero-black-outline round white orb cores spanning the
                    # contour are NEVER `.clear()`ed into fake `slash_tele` laser beams that disable the 740 orb-risk cap!
                    is_spawn_orb_volley = (
                        n_fc >= 2
                        and short_side >= 11.0
                        and long_side <= (28.0 * n_fc + 8.0)
                        and max_pair_d >= max(8.5, long_side * 0.28)
                    )
                    if (n_fc >= 3 and n_fm >= 2) or (n_fc == 2 and long_side <= 70.0 and n_fm == 2) or is_spawn_orb_volley:
                        is_verified_orb_fan = True
                    else:
                        bullet_cores.clear()

            if (not is_elongated_telegraph) and (not bullet_cores) and is_vig_red and area <= 65 and 0.45 <= aspect <= 2.2 and float(patch_v.max()) >= v_orb_fb:
                if solidity is None:
                    solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(c)))
                if solidity >= 0.80:
                    bullet_cores.append((cx, cy))

            # Reject glowing red eyes embedded inside purple-and-black multi-eyed Spider/Crab carapaces (`爪怪` in Iter63_W18:
            # 17x17 patch has purp>=150, blk>=52, true_wht==0, whereas real orbs have purp<=15 or true_wht>=12..34!)
            if bullet_cores:
                clean_bcores: List[Tuple[float, float]] = []
                wht_v_thr = max(195, v_core_min)
                for bx_c, by_c in bullet_cores:
                    ix_c, iy_c = int(round(bx_c)), int(round(by_c))
                    sh_c = hsv[max(0, iy_c - 8):min(H_WORK, iy_c + 9), max(0, ix_c - 8):min(W_WORK, ix_c + 9)]
                    sh_s = sh_c[:, :, 1]
                    sh_v = sh_c[:, :, 2]
                    n_wht_c = int(((sh_s <= 108) & (sh_v >= wht_v_thr)).sum())
                    if n_wht_c <= 3:
                        sh_h = sh_c[:, :, 0]
                        n_purp_c = int(((sh_h >= 114) & (sh_h <= 166) & (sh_s >= 45) & (sh_v >= 28)).sum())
                        n_blk_c = int((sh_v <= 32).sum())
                        if n_purp_c >= 90 and n_blk_c >= 28:
                            continue
                    clean_bcores.append((bx_c, by_c))
                bullet_cores = clean_bcores

            if bullet_cores:
                raw_bullet_cores.extend(bullet_cores)
                if (not is_verified_orb_fan) and (has_white_laser_core or len(bullet_cores) <= 2) and (is_elongated_telegraph or is_straight_tilted_beam):
                    if red_band_pre is None:
                        red_band_pre = cv2.dilate(red_play_sub, self._k3, iterations=1) > 0
                        n_blk_pre = int((red_band_pre & (patch_v <= 28)).sum())
                    n_blk_band_c = n_blk_pre
                    blk_lim_beam = 0.64 if is_straight_tilted_beam else 0.44
                    if area > 220 and max(bw, bh) >= 38 and n_blk_band_c <= int(n_red * blk_lim_beam):
                        c_half = (c * 0.5).astype(np.int32)
                        cv2.drawContours(bullet_grid, [c_half], -1, 255, thickness=-1)
                        cv2.drawContours(slash_beam_grid, [c_half], -1, 255, thickness=-1)
                        slash_tele_count += 1
                elif (not has_white_laser_core) and len(bullet_cores) <= 1 and area > 460 and bh >= 22:
                    if red_band_pre is None:
                        red_band_pre = cv2.dilate(red_play_sub, self._k3, iterations=1) > 0
                        n_blk_pre = int((red_band_pre & (patch_v <= 28)).sum())
                    if col_h_pre is None:
                        col_h_pre = np.count_nonzero(red_mask_local, axis=0)
                    n_blk_band_c = n_blk_pre
                    if n_blk_band_c <= int(n_red * 0.24):
                        c_half = (c * 0.5).astype(np.int32)
                        ys_l = np.flatnonzero(red_mask_local[:, :min(bw, 14)].any(axis=1))
                        ys_r = np.flatnonzero(red_mask_local[:, max(0, bw - 14):].any(axis=1))
                        is_diagonal_ramp = (ys_l.size > 0 and ys_r.size > 0 and abs(float(ys_l.mean()) - float(ys_r.mean())) >= 20.0)
                        if (not is_diagonal_ramp) and (is_curved_oval_arch or (bw >= 52 and bh <= 44 and int(col_h_pre.max()) <= 28)):
                            cv2.drawContours(aoe_ring_grid, [c_half], -1, 255, thickness=-1)
                            for sx_a in np.linspace(10, max(12, bw - 10), max(3, bw // 26)):
                                ix_a = min(bw - 1, max(0, int(round(sx_a))))
                                ys_col = np.flatnonzero(red_mask_local[:, ix_a])
                                if ys_col.size > 0:
                                    aoe_rings_g.append(((x + float(ix_a)) * 0.5, (y + float(ys_col.mean())) * 0.5))
            else:
                if solidity is None:
                    solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(c)))
                if red_band_pre is None:
                    red_band_pre = cv2.dilate(red_play_sub, self._k3, iterations=1) > 0
                    n_blk_pre = int((red_band_pre & (patch_v <= 28)).sum())
                if col_h_pre is None:
                    col_h_pre = np.count_nonzero(red_mask_local, axis=0)
                c_half = (c * 0.5).astype(np.int32)
                max_dim = max(bw, bh)
                red_band_local = red_band_pre
                n_blk_box = n_blk_pre
                is_gore_splatter = (not is_elongated_telegraph) and (not is_straight_tilted_beam) and (n_blk_box > int(n_red * 0.34))
                is_pure_shader_telegraph = n_blk_box <= int(n_red * 0.16)
                is_hollow_aoe_ring = False
                is_croc_ground_oval = False
                is_large_ring_cage = False
                ring_octant_pts: List[Tuple[float, float]] = []
                # Colossus / Gargoyle / Crocodile Merged Multi-Oval Ring Cage Detector (`巨神怪` Iter1_W12 t=1059..1060s fix!):
                # An inscribed circular/elliptical ring has p95(rad) <= 1.08 and >=5 octants, whereas a V-shaped Slasher laser fan (`<`, Iter42_W12 f=19445!)
                # shoots into bounding-box corners (rad -> 1.35, p95 >= 1.14, only 4 octants)!
                if (not is_gore_splatter) and (not is_elongated_telegraph) and (not is_straight_tilted_beam) and n_blk_box <= int(n_red * 0.42) and (52 <= bw <= 235) and (46 <= bh <= 215) and (0.52 <= (bw / float(bh)) <= 1.85):
                    ys_rc, xs_rc = np.nonzero(red_mask_local)
                    if xs_rc.size >= 110:
                        nx_rc = (xs_rc.astype(np.float32) - bw * 0.5) / max(1.0, bw * 0.5)
                        ny_rc = (ys_rc.astype(np.float32) - bh * 0.5) / max(1.0, bh * 0.5)
                        rad_rc = np.hypot(nx_rc, ny_rc)
                        if (
                            int(np.count_nonzero(rad_rc < 0.44)) <= int(xs_rc.size * 0.065)
                            and float(np.std(rad_rc)) <= 0.22
                            and float(np.percentile(rad_rc, 95)) <= 1.08
                            and (0.58 <= float(np.median(rad_rc)) <= 1.06)
                        ):
                            oct_rc = (((np.arctan2(ny_rc, nx_rc) + math.pi) / (2.0 * math.pi) * 8.0).astype(np.int32)) % 8
                            u_octs = np.unique(oct_rc)
                            if u_octs.size >= 5:
                                is_large_ring_cage = True
                                for uo in u_octs:
                                    m_o = oct_rc == uo
                                    ring_octant_pts.append(((x + float(xs_rc[m_o].mean())) * 0.5, (y + float(ys_rc[m_o].mean())) * 0.5))
                # Vignette-invariant Crocodile / Mother / Colossus ground-warning oval & curved multi-oval arch detector:
                # 1) Single ground ovals (`巨神怪` 26x15 solid shader ovals OR `鳄鱼/母体` hollow ovals): horizontal 18..36 x 10..22
                #    pure-shader ellipses (`bw >= bh * 1.35`, ~0% black outline `n_blk <= 4`, rejecting square black-outlined Spawn 'X'!).
                # 2) Multi-oval horizontal chains & curved arches (`128x37` Colossus 5-oval top/bottom arches!): `36 < bw <= 185`,
                #    `10 <= bh <= 68`, where every vertical slice is <= 1 oval thick (`col_h.max() <= 28`).
                # CRITICAL (Iter56_W16 f=28630/28638/28650 fix!):
                #   1) 2+ adjacent white-cored enemy bullets (`white_bullet_cores >= 4`, `V >= 226 & S <= 65`) must NEVER be stolen
                #      from `bullet_grid`/`projs` into `aoe_ring_grid`;
                #   2) Black-outlined `'-16'` red player damage popups (`n_blk_box > 0.20 * n_red` for `bw <= 48`) are UI text, NEVER ground ovals!
                white_bullet_cores = 0
                if (not is_gore_splatter) and (not is_elongated_telegraph) and (not is_straight_tilted_beam) and bw >= 12 and bh >= 8:
                    red_near5_local = cv2.dilate(red_play_sub, self._k5, iterations=1) > 0
                    white_bullet_cores = int((red_near5_local & (patch_v >= 226) & (patch_s <= 65)).sum())
                has_bullet_or_text_sig = (
                    has_white_laser_core
                    or white_bullet_cores >= (4 if bw <= 56 else 12)
                    or (bw <= 48 and n_blk_box > int(n_red * 0.20))
                )
                if has_bullet_or_text_sig:
                    is_large_ring_cage = False
                    ring_octant_pts.clear()
                if (not is_gore_splatter) and (not is_elongated_telegraph) and (not is_straight_tilted_beam) and (not has_bullet_or_text_sig) and n_blk_box <= int(n_red * 0.45) and (17 <= bw <= 185) and (10 <= bh <= 68):
                    cy1_r, cy2_r = bh // 3, max(bh // 3 + 1, (2 * bh) // 3)
                    cx1_r, cx2_r = bw // 3, max(bw // 3 + 1, (2 * bw) // 3)
                    red_vals = patch_v[red_mask_local > 0]
                    if red_vals.size >= 20:
                        if bw <= 36 and bh <= 26:
                            rim_v80 = float(np.percentile(red_vals, 80))
                            ctr_v_med = float(np.median(patch_v[cy1_r:cy2_r, cx1_r:cx2_r]))
                            if (n_blk_box <= max(5, int(n_red * 0.14)) and (rim_v80 - ctr_v_med) >= 12.0 and float(np.median(red_vals)) <= 172.0) or (
                                n_blk_box <= max(4, int(n_red * 0.05)) and bw >= bh * 1.35 and solidity >= 0.72 and 11 <= bh <= 21
                            ):
                                is_croc_ground_oval = True
                        elif is_curved_oval_arch:
                            is_croc_ground_oval = True
                        elif bh <= 30:
                            col_h = col_h_pre
                            if bw >= 36 and col_h.size >= 16:
                                inner_h = col_h[6:-6]
                                if inner_h.size >= 8 and int(inner_h.min()) <= int(col_h.max() * 0.62) and (
                                    float(np.median(red_vals)) <= 172.0 or n_blk_box <= max(6, int(n_red * 0.06))
                                ):
                                    is_croc_ground_oval = True
                if (not is_gore_splatter) and (not is_croc_ground_oval) and (not is_straight_tilted_beam) and (not has_bullet_or_text_sig) and max_dim >= 19 and bw >= 12 and bh >= 8 and (is_telegraph_red or is_spawn_red):
                    cy1_r, cy2_r = bh // 3, max(bh // 3 + 1, (2 * bh) // 3)
                    cx1_r, cx2_r = bw // 3, max(bw // 3 + 1, (2 * bw) // 3)
                    ctr_patch = red_mask_local[cy1_r:cy2_r, cx1_r:cx2_r]
                    if ctr_patch.size > 0 and (float(np.count_nonzero(ctr_patch)) / float(ctr_patch.size)) < 0.28:
                        is_hollow_aoe_ring = True
                if (not is_gore_splatter) and is_large_ring_cage:
                    # Keep the interior hollow (NEVER convexHull!) and emit >=4..8 rim anchors so CarbonPlanner activates `ring_cage` escape!
                    cv2.drawContours(aoe_ring_grid, [c_half], -1, 255, thickness=-1)
                    aoe_rings_g.extend(ring_octant_pts)
                elif (not is_gore_splatter) and (is_croc_ground_oval or (is_hollow_aoe_ring and (not is_elongated_telegraph) and (16 <= bw <= 140) and (9 <= bh <= 44))):
                    # Route ALL ground warning ovals & curved multi-oval arches (`[c_half]` for arches so concave interior stays hollow!)
                    # to `aoe_ring_grid` + emit multiple anchor points along wide arches so `ring_cage` (>=5 points) triggers reliably!
                    if solidity >= 0.62 and bw <= 42:
                        hull_half = cv2.convexHull(c_half)
                        cv2.drawContours(aoe_ring_grid, [hull_half], -1, 255, thickness=-1)
                    else:
                        cv2.drawContours(aoe_ring_grid, [c_half], -1, 255, thickness=-1)
                    if bw >= 52:
                        for sx_a in np.linspace(10, max(12, bw - 10), max(3, bw // 26)):
                            ix_a = min(bw - 1, max(0, int(round(sx_a))))
                            ys_col = np.flatnonzero(red_mask_local[:, ix_a])
                            if ys_col.size > 0:
                                aoe_rings_g.append(((x + float(ix_a)) * 0.5, (y + float(ys_col.mean())) * 0.5))
                    else:
                        aoe_rings_g.append((cx * 0.5, cy * 0.5))
                elif (not is_gore_splatter) and (
                    is_elongated_telegraph
                    or is_straight_tilted_beam
                    or has_white_laser_core
                    or (is_pure_shader_telegraph and max_dim >= 38 and is_telegraph_red and is_elongated_telegraph)
                    or (is_pure_shader_telegraph and is_neon_red and max_dim >= 38 and (max_dim / float(max(1, min(bw, bh)))) >= 2.35)
                ):
                    # Apply the same physical beam-purity guards as `1A-bis` (`Iter77_W16` f=29514/29528..29532/29552 fix!):
                    #   1) Reject hollow red pre-charge outlines around purple `角盔壮怪` (`Horned Brute`) monster torsos,
                    #   2) Reject white-flashing dying monster + blood-splatter gore blobs (`wht >= 145` & `n_blk >= 0.30 * n_red`),
                    #   3) Require solid uniform beam-ribbon thickness (`p90_edt >= 3.45`) on wide `has_x_beam_gap` / `short_side > 25.5`
                    #      candidates so 71x50..121x87 fragmented blood + orb clusters never pass as crossed Slasher beams!
                    patch_h = hsv[y:y + bh, x:x + bw, 0]
                    c_purp_px = int(np.count_nonzero((patch_h >= 114) & (patch_h <= 166) & (patch_s >= 45) & (patch_v >= 28)))
                    c_wht_gore = int(np.count_nonzero((patch_s <= 110) & (patch_v >= 210)))
                    is_thin_single_laser = is_straight_tilted_beam or (short_side <= 21.5 and elongation >= 3.15)
                    reject_sec1_beam = False
                    if (not has_white_laser_core) and (not is_thin_single_laser):
                        if c_purp_px >= max(115, int(n_red * 0.34)) and n_blk_box >= int(n_red * 0.20):
                            reject_sec1_beam = True
                        elif c_wht_gore >= 145 and n_blk_box >= int(n_red * 0.30):
                            reject_sec1_beam = True
                        elif short_side > 25.5 or has_x_beam_gap:
                            c_edt = cv2.distanceTransform(red_mask_local.astype(np.uint8), cv2.DIST_L2, 3)
                            c_edt_vals = c_edt[red_mask_local]
                            c_p90_rad = float(np.percentile(c_edt_vals, 90)) if c_edt_vals.size > 0 else 0.0
                            if c_p90_rad < 3.45:
                                reject_sec1_beam = True
                    if not reject_sec1_beam:
                        # CRITICAL CONCAVE 'X'-BLADE TOPOLOGY LAW (w7_114_dbg_533.png fix!):
                        # When two Slasher/Charger telegraph blades cross in an 'X' or '<' (solidity < 0.58), convexHull fills
                        # the 100%-safe open escape triangles between the arms into a giant fake hazard wedge! Drawing [c_half]
                        # (RETR_EXTERNAL) fills 100% of both hollow blades while keeping all 4 open escape quadrants clear!
                        if solidity >= 0.58:
                            hull_half = cv2.convexHull(c_half)
                            cv2.drawContours(bullet_grid, [hull_half], -1, 255, thickness=-1)
                            cv2.drawContours(slash_beam_grid, [hull_half], -1, 255, thickness=-1)
                        else:
                            cv2.drawContours(bullet_grid, [c_half], -1, 255, thickness=-1)
                            cv2.drawContours(bullet_grid, [c_half], -1, 255, thickness=2)
                            cv2.drawContours(slash_beam_grid, [c_half], -1, 255, thickness=-1)
                            cv2.drawContours(slash_beam_grid, [c_half], -1, 255, thickness=2)
                        if is_elongated_telegraph:
                            slash_tele_count += 1
                elif (not is_gore_splatter) and is_spawn_red and bw <= 44 and bh <= 44 and area <= 820:
                    births.append((cx, cy))
                    cv2.drawContours(spawn_grid, [c_half], -1, 255, thickness=-1)
                    cv2.circle(spawn_grid, (int(cx * 0.5), int(cy * 0.5)), 7, 255, -1)

        # Global Distance-Sorted 1-to-1 Bipartite Projectile Tracker (Iter62_W16 f=27521..27527 35-bullet volley fix!):
        # Prevents top-to-bottom contour order or 28px gates from cross-matching neighboring West-flying orbs into fake
        # +118 g/s South-East rays across open escape corridors!
        if raw_bullet_cores:
            dedup_bcores: List[Tuple[float, float]] = []
            for bcx, bcy in raw_bullet_cores:
                if not any((bcx - dx_b) * (bcx - dx_b) + (bcy - dy_b) * (bcy - dy_b) < 10.24 for dx_b, dy_b in dedup_bcores):
                    dedup_bcores.append((bcx, bcy))
            cand_pairs: List[Tuple[float, int, int, float, float, int]] = []
            max_new_gate = max(7.5, min(16.5, 330.0 * dt + 3.0))
            max_trk_gate = max(6.5, min(18.5, 200.0 * dt + 3.0))
            if self._prev_projs:
                b_arr = np.array(dedup_bcores, dtype=np.float64)
                p_arr = np.array([p_pr[:4] for p_pr in self._prev_projs], dtype=np.float64)
                p_uncoasted = np.array([len(p_pr) < 5 for p_pr in self._prev_projs], dtype=bool)
                ox_s = p_arr[:, 0] + cam_dx_640
                oy_s = p_arr[:, 1] + cam_dy_640
                ovx = p_arr[:, 2]
                ovy = p_arr[:, 3]
                prev_sp = np.hypot(ovx, ovy)
                dx_stay = b_arr[:, 0:1] - ox_s[None, :]
                dy_stay = b_arr[:, 1:2] - oy_s[None, :]
                d_stay = np.hypot(dx_stay, dy_stay)
                hold_mask = (prev_sp[None, :] >= 65.0) & p_uncoasted[None, :] & (d_stay <= 2.5)
                if bool(hold_mask.any()):
                    h_ci, h_pi = np.nonzero(hold_mask)
                    for c_i, p_i in zip(h_ci.tolist(), h_pi.tolist()):
                        cand_pairs.append((float(d_stay[c_i, p_i]) + 1.5, c_i, p_i, float(ovx[p_i] * 0.92), float(ovy[p_i] * 0.92), 1))
                pred_bx = ox_s + ovx * dt
                pred_by = oy_s + ovy * dt
                d_mat = np.hypot(b_arr[:, 0:1] - pred_bx[None, :], b_arr[:, 1:2] - pred_by[None, :])
                gate_row = np.where(prev_sp >= 42.0, max_trk_gate, max_new_gate)
                cand_m = (~hold_mask) & (d_mat < gate_row[None, :])
                if bool(cand_m.any()):
                    m_ci, m_pi = np.nonzero(cand_m)
                    inv_dt = 1.0 / dt
                    for c_i, p_i in zip(m_ci.tolist(), m_pi.tolist()):
                        rvx = float(dx_stay[c_i, p_i]) * inv_dt
                        rvy = float(dy_stay[c_i, p_i]) * inv_dt
                        rsp = math.hypot(rvx, rvy)
                        if not (42.0 <= rsp <= 345.0):
                            continue
                        psp = float(prev_sp[p_i])
                        d_val = float(d_mat[c_i, p_i])
                        if psp >= 42.0:
                            ovx_i, ovy_i = float(ovx[p_i]), float(ovy[p_i])
                            min_cos_p = 0.45 if d_val <= 4.5 else 0.70
                            if (rvx * ovx_i + rvy * ovy_i) < min_cos_p * rsp * psp:
                                continue
                            vx = ovx_i * 0.35 + rvx * 0.65
                            vy = ovy_i * 0.35 + rvy * 0.65
                            sort_d = d_val - 1.8
                        else:
                            vx, vy = rvx, rvy
                            sort_d = d_val
                        cand_pairs.append((sort_d, c_i, p_i, vx, vy, 0))
            cand_pairs.sort(key=lambda t: t[0])
            matched_curr: Dict[int, Tuple[float, float, int]] = {}
            for _, c_idx, p_idx, vx, vy, h_fl in cand_pairs:
                if c_idx in matched_curr or p_idx in used_prev_proj:
                    continue
                matched_curr[c_idx] = (vx, vy, h_fl)
                used_prev_proj.add(p_idx)
            for c_idx, (bcx, bcy) in enumerate(dedup_bcores):
                mv = matched_curr.get(c_idx)
                matched = mv is not None
                vx, vy = (mv[0], mv[1]) if matched else (0.0, 0.0)
                b_spd = math.hypot(vx, vy) if matched else 0.0
                if matched and mv[2] > 0:
                    new_prev_projs.append((bcx, bcy, vx, vy, 1))
                else:
                    new_prev_projs.append((bcx, bcy, vx, vy))
                projs.append((bcx, bcy, vx, vy))
                gx0, gy0 = int(bcx * 0.5), int(bcy * 0.5)
                if matched and b_spd >= 40.0:
                    ray_len = min(20.0, b_spd * 0.13)
                    ux = vx / b_spd
                    uy = vy / b_spd
                    gx1 = int((bcx + ux * ray_len) * 0.5)
                    gy1 = int((bcy + uy * ray_len) * 0.5)
                    cv2.circle(bullet_grid, (gx0, gy0), 6, 255, -1)
                    cv2.line(bullet_grid, (gx0, gy0), (gx1, gy1), 255, 9)
                else:
                    cv2.circle(bullet_grid, (gx0, gy0), 7, 255, -1)

        if np.any(spawn_grid):
            spawn_grid = cv2.dilate(spawn_grid, self._k3, iterations=1)

        # 1A-bis. DARK-VIGNETTE & CROSS-WALL CHARGE TELEGRAPH BEAM DETECTOR (w7_raw_374.png & w7_raw_397.png fix!):
        # Horned Charger (角盔冲刺怪) / Slasher semi-transparent red charge boxes over dark corner vignette or outer walls
        # have high saturation (p10 S >= 150..236) but V = 48..105 (dropped by V>=100 red_raw or sliced <42px by play_mask!).
        # Measure full unclipped geometry BEFORE play_mask, and draw c_half (not convexHull!) on crossing '<'/'X' dual beams
        # so the open escape triangle between two crossing beams is NEVER filled with fake yellow hazard!
        (tele_raw, green_pixels, green_ui_pixels, crimson_pixels, ui_bright,
         thick_white_core, purple_mob_body, vivid_purple_640, deep_purple_640,
         silver_helmet_body, purple_bridged, purple_mob_keep,
         outline_or_diff, fg_base, tree_canopy_640, sat_leaf_640, crystal_green_640) = masks.result()
        vp_t_tele, vp_b_tele = getattr(self, "_last_vp", (VP_TOP, VP_BOT))
        tele_raw[:vp_t_tele, :] = 0
        tele_raw[vp_b_tele:, :] = 0
        tele_raw[:60, :118] = 0
        tele_raw[:68, 282:358] = 0
        tele_raw[:98, 575:] = 0
        # Strip already-detected hollow ground warning ovals & large ring cages (`aoe_ring_grid`) BEFORE 5x5 MORPH_CLOSE
        # so `1A-bis` NEVER turns a Colossus/Crocodile C-ring into a fake `is_crossed_beams` lethal laser prison!
        if np.any(aoe_ring_grid):
            aoe_mask_640 = cv2.dilate(
                cv2.resize(aoe_ring_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST),
                self._k_oval7,
                iterations=2,
            )
            tele_raw[aoe_mask_640 > 0] = 0
        # Also detect dark-vignette merged C-ring / O-ring oval cages directly in tele_raw before tele_closed
        # (excluding already-detected white-cored bullets in `bullet_grid` so 6 Spitter orbs NEVER weld into an 8-octant fake ring cage on Wave 16!):
        tele_for_ovals = tele_raw.copy()
        if np.any(bullet_grid):
            b_mask_640 = cv2.dilate(
                cv2.resize(bullet_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST),
                self._k5,
                iterations=1,
            )
            tele_for_ovals[b_mask_640 > 0] = 0
        for oc_r in cv2.findContours(cv2.morphologyEx(tele_for_ovals, cv2.MORPH_CLOSE, self._k5), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            ox_r, oy_r, ow_r, oh_r = cv2.boundingRect(oc_r)
            if 52 <= ow_r <= 235 and 46 <= oh_r <= 215 and (0.52 <= (ow_r / float(oh_r)) <= 1.85):
                sub_tr = tele_raw[oy_r:oy_r + oh_r, ox_r:ox_r + ow_r] > 0
                ys_tr, xs_tr = np.nonzero(sub_tr)
                if 100 <= xs_tr.size <= 3500 and float(np.percentile(hsv[oy_r:oy_r + oh_r, ox_r:ox_r + ow_r, 2][sub_tr], 85)) <= 202.0:
                    nx_tr = (xs_tr.astype(np.float32) - ow_r * 0.5) / max(1.0, ow_r * 0.5)
                    ny_tr = (ys_tr.astype(np.float32) - oh_r * 0.5) / max(1.0, oh_r * 0.5)
                    rad_tr = np.hypot(nx_tr, ny_tr)
                    if (
                        int(np.count_nonzero(rad_tr < 0.44)) <= int(xs_tr.size * 0.065)
                        and float(np.std(rad_tr)) <= 0.22
                        and float(np.percentile(rad_tr, 95)) <= 1.08
                        and (0.58 <= float(np.median(rad_tr)) <= 1.06)
                    ):
                        oct_tr = (((np.arctan2(ny_tr, nx_tr) + math.pi) / (2.0 * math.pi) * 8.0).astype(np.int32)) % 8
                        u_oct_tr = np.unique(oct_tr)
                        if u_oct_tr.size >= 5:
                            cv2.drawContours(aoe_ring_grid, [(oc_r * 0.5).astype(np.int32)], -1, 255, thickness=-1)
                            for uo in u_oct_tr:
                                m_o = oct_tr == uo
                                aoe_rings_g.append(((ox_r + float(xs_tr[m_o].mean())) * 0.5, (oy_r + float(ys_tr[m_o].mean())) * 0.5))
                            cv2.drawContours(tele_raw, [oc_r], -1, 0, thickness=-1)
        # Strip horizontal single & scalloped Crocodile/Mother ground ovals (`10 <= h <= 26, 16 <= w <= 130`) from `tele_raw`
        # BEFORE `MORPH_CLOSE(k5)` so `MORPH_CLOSE` NEVER welds 6 separate `25x14` ovals into a fake 115x85 C-shaped `crossed_beams` barrier!
        # CRITICAL (Iter39_W12 `魔母` f=19350/19357 fix!): NEVER strip elongated straight laser beams (`elong >= 2.45, short <= 22`)!
        for oc in cv2.findContours(tele_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(oc) < 5:
                continue
            ox, oy, ow, oh = cv2.boundingRect(oc)
            if 16 <= ow <= 155 and (9 <= oh <= 26 or (ow >= 56 and 26 < oh <= 48)):
                (_, _), (orw, orh), _ = cv2.minAreaRect(oc)
                o_long, o_short = max(orw, orh), max(1.0, min(orw, orh))
                if o_long >= 40.0 and (
                    (o_short <= 22.5 and (o_long / o_short) >= 2.45)
                    or (o_short <= 26.5 and (o_long / o_short) >= 3.15)
                ):
                    continue
                o_sub_u8 = tele_raw[oy:oy + oh, ox:ox + ow]
                o_sub = o_sub_u8 > 0
                ov_sub = value[oy:oy + oh, ox:ox + ow]
                o_rvals = ov_sub[o_sub]
                if o_rvals.size < 22:
                    continue
                c_gt182 = int((o_rvals > 182).sum())
                if c_gt182 * 2 > o_rvals.size or (c_gt182 * 2 == o_rvals.size and float(np.median(o_rvals)) > 182.0):
                    continue
                os_sub = sat_full[oy:oy + oh, ox:ox + ow]
                o_band = cv2.dilate(o_sub_u8, self._k3, iterations=1) > 0
                o_near5 = cv2.dilate(o_sub_u8, self._k5, iterations=1) > 0
                n_o_blk = int((o_band & (ov_sub <= 28)).sum())
                n_o_wcore = int((o_near5 & (ov_sub >= 226) & (os_sub <= 65)).sum())
                if (
                    n_o_wcore < (4 if ow <= 56 else 12)
                    and not (ow <= 48 and n_o_blk > int(o_rvals.size * 0.20))
                ):
                    is_oval_piece = False
                    if ow <= 36 and oh <= 26:
                        cy1_o, cy2_o = oh // 3, max(oh // 3 + 1, (2 * oh) // 3)
                        cx1_o, cx2_o = ow // 3, max(ow // 3 + 1, (2 * ow) // 3)
                        if float(np.percentile(o_rvals, 80)) - float(np.median(ov_sub[cy1_o:cy2_o, cx1_o:cx2_o])) >= 10.0 or (
                            n_o_blk <= max(4, int(o_rvals.size * 0.05)) and ow >= oh * 1.35
                        ):
                            is_oval_piece = True
                    else:
                        o_col_h = np.count_nonzero(o_sub, axis=0)
                        o_act = np.flatnonzero(o_col_h >= 4)
                        has_o_xgap = False
                        if o_act.size >= 14:
                            o_sa = o_sub[:, o_act]
                            oy_t = np.argmax(o_sa, axis=0)
                            oy_b = oh - 1 - np.argmax(o_sa[::-1, :], axis=0)
                            if int(np.max((oy_b - oy_t + 1) - o_col_h[o_act])) >= 14:
                                has_o_xgap = True
                        oys_l = np.flatnonzero(o_sub[:, :min(ow, 14)].any(axis=1))
                        oys_r = np.flatnonzero(o_sub[:, max(0, ow - 14):].any(axis=1))
                        is_o_diag = (oys_l.size > 0 and oys_r.size > 0 and abs(float(oys_l.mean()) - float(oys_r.mean())) >= 18.0)
                        if (
                            (not has_o_xgap)
                            and (not is_o_diag)
                            and o_col_h.size >= 16
                            and int(o_col_h.max()) <= 26
                            and int(o_col_h[5:-5].min()) <= int(o_col_h.max() * 0.68)
                        ):
                            is_oval_piece = True
                    if is_oval_piece:
                        oc_half = (oc * 0.5).astype(np.int32)
                        cv2.drawContours(aoe_ring_grid, [oc_half], -1, 255, thickness=-1)
                        if ow >= 56:
                            for sx_o in np.linspace(10, max(12, ow - 10), max(3, ow // 26)):
                                ix_o = min(ow - 1, max(0, int(round(sx_o))))
                                ys_oc = np.flatnonzero(o_sub[:, ix_o])
                                if ys_oc.size > 0:
                                    aoe_rings_g.append(((ox + float(ix_o)) * 0.5, (oy + float(ys_oc.mean())) * 0.5))
                        else:
                            aoe_rings_g.append(((ox + ow * 0.5) * 0.5, (oy + oh * 0.5) * 0.5))
                        cv2.drawContours(tele_raw, [oc], -1, 0, thickness=-1)
        # CRITICAL WAVE 16..20 MULTI-ORB ANTI-FUSION LAW (Iter69_W16 f=30268/30276/30288 `sl=3, projs:37->21` fix!):
        # Strip `r=9px` red halos around already-detected round white-cored projectiles (`dedup_bcores` that are NOT on an
        # active `slash_beam_grid`) BEFORE `MORPH_CLOSE(_k5)` so 4..7 flying `角盔苍蝇` orbs NEVER weld together (or onto a
        # `角盔壮怪`'s 40x38 red windup outline!) into a fake 106x74 `slash_tele` laser wall that deletes 16 real moving orbs!
        if raw_bullet_cores:
            for bcx_t, bcy_t in dedup_bcores:
                gx_t = min(W_GRID - 1, max(0, int(bcx_t * 0.5)))
                gy_t = min(H_GRID - 1, max(0, int(bcy_t * 0.5)))
                if slash_beam_grid[gy_t, gx_t] == 0:
                    cv2.circle(tele_raw, (int(round(bcx_t)), int(round(bcy_t))), 9, 0, -1)
        tele_closed = cv2.morphologyEx(tele_raw, cv2.MORPH_CLOSE, self._k5)
        for tc in cv2.findContours(tele_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            t_area = cv2.contourArea(tc)
            if t_area < 145:
                continue
            tx, ty, tbw, tbh = cv2.boundingRect(tc)
            if (tbw >= 210 or tbh >= 165) and (tx <= 14 or tx + tbw >= W_WORK - 14 or ty <= vp_t_tele + 16 or ty + tbh >= vp_b_tele - 14):
                continue
            (_, _), (trw, trh), _ = cv2.minAreaRect(tc)
            t_long = max(trw, trh)
            t_short = max(1.0, min(trw, trh))
            t_elong = t_long / t_short
            t_rect_fill = t_area / max(1.0, t_long * t_short)
            is_single_beam = (
                t_long >= 46.0
                and (
                    (5.0 <= t_short <= 25.5 and t_elong >= 2.45)
                    or (5.0 <= t_short <= 35.5 and t_elong >= 3.25)
                )
            )
            is_crossed_beams = (
                (not is_single_beam)
                and t_long >= 66.0
                and t_short > 25.5
                and t_rect_fill <= (0.49 if t_short <= 46.0 else 0.36)
                and max(tbw, tbh) >= 54
            )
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
            # Reject black-outlined crimson monster pairs + gore splatters while measuring ONLY a 3x3 band
            # around the beam mask `t_sub` (NEVER empty corners of a 90x90 45-deg Slasher bounding box where purple monsters stand! Iter17_W7 f=8550 fix!)
            t_band = cv2.dilate(t_sub.astype(np.uint8), self._k3, iterations=1) > 0
            n_t_blk = int(np.count_nonzero(t_band & (tv_sub <= 28)))
            t_blk_lim = 0.64 if (is_single_beam and t_short <= 35.5 and t_elong >= 3.25) else 0.48
            if n_t_blk > int(n_t_sub * t_blk_lim):
                continue
            # Route horizontal scalloped Crocodile / Mother ground-oval chains (`o-o-o-o` 92x23 in dark corner vignette, f795_ovals.png!)
            # to `aoe_ring_grid` instead of `bullet_grid` — NEVER straight laser beams (`is_single_beam`, Iter39_W12 & Iter57_W12 `魔母` f=20827 pentagon top bar fix!)!
            if (10 <= tbh <= 28 or (tbw >= 56 and 28 < tbh <= 48)) and tbw <= 155 and not (is_single_beam and t_short <= 25.5 and t_elong >= 2.45):
                t_col_h = np.count_nonzero(t_sub, axis=0)
                t_rvals = tv_sub[t_sub]
                if t_col_h.size >= 18 and t_rvals.size >= 25 and int(t_col_h.max()) <= 26:
                    t_near5 = cv2.dilate(t_sub.astype(np.uint8), self._k5, iterations=1) > 0
                    t_wcores = int(np.count_nonzero(t_near5 & (tv_sub >= 220) & (hsv[ty:ty + tbh, tx:tx + tbw, 1] <= 65)))
                    t_act = np.flatnonzero(t_col_h >= 4)
                    has_t_xgap = False
                    if t_act.size >= 14:
                        t_sa = t_sub[:, t_act]
                        ty_t = np.argmax(t_sa, axis=0)
                        ty_b = tbh - 1 - np.argmax(t_sa[::-1, :], axis=0)
                        if int(np.max((ty_b - ty_t + 1) - t_col_h[t_act])) >= 14:
                            has_t_xgap = True
                    tys_l = np.flatnonzero(t_sub[:, :min(tbw, 14)].any(axis=1))
                    tys_r = np.flatnonzero(t_sub[:, max(0, tbw - 14):].any(axis=1))
                    is_t_diag = (tys_l.size > 0 and tys_r.size > 0 and abs(float(tys_l.mean()) - float(tys_r.mean())) >= 18.0)
                    t_inner_h = t_col_h[6:-6]
                    if (not has_t_xgap) and (not is_t_diag) and t_wcores < 4 and t_inner_h.size >= 8 and int(t_inner_h.min()) <= int(t_col_h.max() * 0.65) and float(np.median(t_rvals)) <= 182.0:
                        tc_half_aoe = (tc * 0.5).astype(np.int32)
                        cv2.drawContours(aoe_ring_grid, [tc_half_aoe], -1, 255, thickness=-1)
                        if tbw >= 56:
                            for sx_t in np.linspace(10, max(12, tbw - 10), max(3, tbw // 26)):
                                ix_t = min(tbw - 1, max(0, int(round(sx_t))))
                                ys_tc = np.flatnonzero(t_sub[:, ix_t])
                                if ys_tc.size > 0:
                                    aoe_rings_g.append(((tx + float(ix_t)) * 0.5, (ty + float(ys_tc.mean())) * 0.5))
                        else:
                            aoe_rings_g.append(((tx + tbw * 0.5) * 0.5, (ty + tbh * 0.5) * 0.5))
                        continue
            # Reject hollow red pre-charge outlines around purple `角盔壮怪` (`Horned Brute`) monster torsos & white-flash gore blobs
            # (`Iter69_W16` f=30288/30294 & `Iter77_W16` f=29528..29532/29552 `76x50..70x28` Brute-outline `sl=1..3` fix!):
            ts_sub = hsv[ty:ty + tbh, tx:tx + tbw, 1]
            th_sub = hsv[ty:ty + tbh, tx:tx + tbw, 0]
            t_purp_px = max(
                int(np.count_nonzero(purple_mob_body[ty:ty + tbh, tx:tx + tbw])),
                int(np.count_nonzero((th_sub >= 114) & (th_sub <= 166) & (ts_sub >= 45) & (tv_sub >= 28))),
            )
            if (not is_single_beam or t_short > 21.5) and t_purp_px >= max(115, int(n_t_sub * 0.34)) and n_t_blk >= int(n_t_sub * 0.24):
                continue
            t_wht_gore = int(np.count_nonzero((ts_sub <= 110) & (tv_sub >= 210)))
            if not (is_single_beam and t_short <= 21.5 and t_elong >= 3.25) and t_wht_gore >= 165 and n_t_blk >= int(n_t_sub * 0.34):
                continue
            if int(np.count_nonzero(t_sub & (tv_sub >= 105))) * 15 <= n_t_sub:
                continue
            # CRITICAL (Iter49_W16 f=28201..28231 146x135 dead-monster blood pool + bullet cluster fix!):
            # Real Slasher/Boss laser beams are solid uniform ribbons (`p90_edt >= 4.65..5.60`, Charger beams `>= 2.95`),
            # whereas 5x5-closed floor blood splatter droplets bridged across bullet orbs have thin fragmented `p90_edt = 1.37..2.87`!
            t_edt = cv2.distanceTransform(t_sub.astype(np.uint8), cv2.DIST_L2, 3)
            t_edt_vals = t_edt[t_sub]
            t_p90_rad = float(np.percentile(t_edt_vals, 90)) if t_edt_vals.size > 0 else 0.0
            if is_crossed_beams and not is_single_beam:
                if t_p90_rad < 3.55:
                    continue
            elif t_p90_rad < 2.75 and (int(np.count_nonzero(t_sub & (tv_sub >= 145))) * 2 < n_t_sub):
                continue
            tc_half = (tc * 0.5).astype(np.int32)
            slash_tele_count += 1
            if is_single_beam and t_short <= 23.5:
                hull_tc = cv2.convexHull(tc_half)
                cv2.drawContours(bullet_grid, [hull_tc], -1, 255, thickness=-1)
                cv2.drawContours(slash_beam_grid, [hull_tc], -1, 255, thickness=-1)
            else:
                cv2.drawContours(bullet_grid, [tc_half], -1, 255, thickness=-1)
                cv2.drawContours(bullet_grid, [tc_half], -1, 255, thickness=2)
                cv2.drawContours(slash_beam_grid, [tc_half], -1, 255, thickness=-1)
                cv2.drawContours(slash_beam_grid, [tc_half], -1, 255, thickness=2)

        # Strip fake beam-fragment projectiles created when coins/mobs chop a white-cored Slasher slash line into pieces (Iter17_W7 projs=21 fix!):
        if slash_tele_count > 0 and projs:
            beam_dil = cv2.dilate(slash_beam_grid, self._k5, iterations=1)
            projs = [
                p_it for p_it in projs
                if beam_dil[min(H_GRID - 1, max(0, int(p_it[1] * 0.5))), min(W_GRID - 1, max(0, int(p_it[0] * 0.5)))] == 0
            ]
            new_prev_projs = [
                p_it for p_it in new_prev_projs
                if beam_dil[min(H_GRID - 1, max(0, int(p_it[1] * 0.5))), min(W_GRID - 1, max(0, int(p_it[0] * 0.5)))] == 0
            ]

        # Bridge one blank detector frame (even for a SINGLE Spitter bullet crossing a damage digit, Iter28_W7 f=9245 fix!).
        # Keep predictions only for next-frame velocity matching (coasted_flag=1 prevents multi-frame ghost coasting).
        if self._prev_projs and dt <= 0.085:
            missed = [
                (p_pr[0] + cam_dx_640 + p_pr[2] * dt, p_pr[1] + cam_dy_640 + p_pr[3] * dt, p_pr[2], p_pr[3], 1)
                for k, p_pr in enumerate(self._prev_projs)
                if k not in used_prev_proj and len(p_pr) < 5 and 75.0 <= math.hypot(p_pr[2], p_pr[3]) <= 385.0
            ]
            if missed:
                new_prev_projs.extend(missed)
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
            if area >= 52 and 0.60 <= (bw / max(1.0, float(bh))) <= 1.62 and fill_ratio >= 0.30:
                fruits.append((cx, cy))
            else:
                coins.append((cx, cy))

        # Detect olive-green spotted Brotato Consumable Alien Fruits (`果子` spawned by `树` & `花园`, `10..19x11..22px`,
        # `med_S <= 118, p95_V <= 168` with dark spots `V<=38`, strictly excluding `喷吐怪` Spitters whose silver helmet has `achrom > 4`!):
        olive_fruit_m = None if is_fog_now else cv2.bitwise_and(
            cv2.inRange(hsv, (33, 45, 46), (78, 150, 168)),
            cv2.bitwise_and(play_mask, enemy_self_mask),
        )
        olive_cnts = () if olive_fruit_m is None else cv2.findContours(cv2.morphologyEx(olive_fruit_m, cv2.MORPH_CLOSE, self._k3), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for oc_f in olive_cnts:
            ox_f, oy_f, ow_f, oh_f = cv2.boundingRect(oc_f)
            if not (10 <= ow_f <= 19 and 11 <= oh_f <= 22 and 0.56 <= (ow_f / float(oh_f)) <= 1.28):
                continue
            oa_f = cv2.contourArea(oc_f)
            if not (48.0 <= oa_f <= 290.0):
                continue
            ol_sub = olive_fruit_m[oy_f:oy_f + oh_f, ox_f:ox_f + ow_f]
            if int(cv2.countNonZero(ol_sub)) < 32:
                continue
            ey1_f, ey2_f = max(0, oy_f - 14), min(H_WORK, oy_f + oh_f + 6)
            ex1_f, ex2_f = max(0, ox_f - 8), min(W_WORK, ox_f + ow_f + 8)
            if int(cv2.countNonZero(purple_mob_body[ey1_f:ey2_f, ex1_f:ex2_f])) > 12:
                continue
            ext_hsv_f = hsv[ey1_f:ey2_f, ex1_f:ex2_f]
            if int(np.count_nonzero((ext_hsv_f[:, :, 1] <= 46) & (ext_hsv_f[:, :, 2] >= 92))) > 4:
                continue
            ov_f = value[oy_f:oy_f + oh_f, ox_f:ox_f + ow_f]
            if int(np.count_nonzero(ov_f <= 38)) < 22 or float(np.percentile(ov_f, 95)) > 168.0:
                continue
            os_vals = sat_full[oy_f:oy_f + oh_f, ox_f:ox_f + ow_f][ol_sub > 0]
            if os_vals.size == 0 or float(np.median(os_vals)) > 118.0:
                continue
            fcx_o, fcy_o = ox_f + ow_f * 0.5, oy_f + oh_f * 0.5
            if not any((fcx_o - ex_f) ** 2 + (fcy_o - ey_f) ** 2 <= 100.0 for ex_f, ey_f in fruits):
                fruits.append((fcx_o, fcy_o))

        # 3. PIXEL-EXACT ENEMY OCCUPANCY GRID + EDT (100% OpenCV C++ SIMD ops, zero slow NumPy bool chains!)
        # Strip firing white Slasher/Boss laser beams (`slash_beam_grid`, Iter60_W12 f=20986 `+210 g/s` fake laser-flash charger fix!)
        # from `thick_white_core` so a flashing white lightsaber beam stays strictly on `bullet_grid` and NEVER enters `enemy_occ` / `chargers_g`!
        if np.any(slash_beam_grid):
            slash_beam_dil_g = cv2.dilate(slash_beam_grid, self._k5, iterations=1)
            slash_beam_640 = cv2.resize(slash_beam_dil_g, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST)
            thick_white_mob = cv2.subtract(thick_white_core, slash_beam_640)
        else:
            slash_beam_dil_g = None
            thick_white_mob = thick_white_core
        fg_mask = cv2.bitwise_and(
            cv2.bitwise_and(cv2.bitwise_or(fg_base, cv2.bitwise_or(purple_bridged, thick_white_mob)), play_mask),
            enemy_self_mask,
        )
        # Strip 12px jagged black/green grass teeth along visible outer world walls in pure uint8 SIMD (0.04ms vs 7ms!)
        vp_t_now, vp_b_now = getattr(self, "_last_vp", (VP_TOP, VP_BOT))
        wall_mob_u8 = cv2.bitwise_or(purple_mob_keep, thick_white_mob)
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
        # CRITICAL (Iter53_W13 f=22258/22270 corner Spawn 'X' at (55,115) & (190,104) fix!):
        # Strip detected Spawn 'X' marks (`spawn_grid`) from `crimson_raw` so vignette-dimmed red Spawn 'X' marks
        # are NEVER painted onto `crimson_charger_mask` / `enemy_occ` as solid blocking walls or fake `132 g/s` chargers!
        if np.any(spawn_grid):
            spawn_mask_640 = cv2.dilate(
                cv2.resize(spawn_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST),
                self._k5,
                iterations=1,
            )
            crimson_raw = cv2.subtract(crimson_raw, spawn_mask_640)
        crimson_cl3 = cv2.morphologyEx(crimson_raw, cv2.MORPH_CLOSE, self._k3)
        crimson_eroded_raw = cv2.erode(crimson_raw, self._k3, iterations=1)
        crimson_eroded = cv2.erode(crimson_cl3, self._k3, iterations=1)
        crimson_eroded5 = cv2.erode(crimson_cl3, self._k5, iterations=1)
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
            n_er3_c = int(cv2.countNonZero(er3_sub))
            if n_er3_c < 16:
                continue
            rm_c = crimson_raw[cy0:cy0 + cbh, cx0:cx0 + cbw] > 0
            n_rm_c = int(np.count_nonzero(rm_c))
            n_er5_c = int(cv2.countNonZero(crimson_eroded5[cy0:cy0 + cbh, cx0:cx0 + cbw]))
            if n_rm_c < (28 if n_er5_c >= 6 else 36):
                continue
            full_red_sub = (red_play[cy0:cy0 + cbh, cx0:cx0 + cbw] > 0) | rm_c
            pv_c = hsv[cy0:cy0 + cbh, cx0:cx0 + cbw, 2]
            n_blk_crim = int(np.count_nonzero(pv_c <= 30))
            if n_blk_crim < 14:
                continue
            # Reject multi-droplet dead-monster blood clouds (w12_f900/905_roi.png: e5=0..1, max_e3=4..8, blk/rm=0.99..1.01!)
            # while keeping 100% of real 12x16..28x32 crimson chargers & crescent-horned dark helmets (`cc(373,143)` in Iter63_W18: e5=12, er3=61, max_e3=37.5)!
            is_compact_torso = (c_area >= (cbw * cbh * 0.38)) or (n_er5_c >= 8 and n_er3_c >= 28)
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
            # STRICT WIND-UP VALIDATION (w11_119_occ_559.png F555 death-gore & Iter51_W11 tall crimson Buffer/Slasher fix!):
            # Only emit a synthetic wind-up aim vector for compact small crimson Horned Chargers (`角盔冲刺怪`, `68 <= c_area <= 265, cbh <= 28`),
            # NEVER tall slow-walking crimson Buffers (`缓冲怪`) or Slashers (`切割者`, `cbh >= 29` / `c_area > 265` on Wave 11+)!
            if c_area <= 265 and cbh <= 28:
                er_roi = crimson_eroded_raw[cy0:cy0 + cbh, cx0:cx0 + cbw]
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

        # 1B-bis. BRIGHT-RED / CORAL PRE-CHARGE BRUTE AURA & SALMON FLASH RETENTION (`Iter79_W15` f=26005/26008 & f=27139..27141 `凶暴成瘾怪` fix!):
        # `凶暴成瘾怪` (`Fierce Bruiser`) & `角盔壮怪` (`Horned Brute`) wrap their 26..60 x 30..72 black-outlined torso in a bright
        # `V=170..255` red pre-charge aura or coral/salmon flash (dropped by `crimson_pixels V<=168`), causing `red_closed` to
        # carve holes in `fg_mask` AND starving `brute_candidates` (`_brute_tracks`) right before a 145 g/s lethal lunge!
        bright_brute_src = cv2.bitwise_and(cv2.bitwise_or(red_play, crimson_raw), enemy_self_mask)
        if np.any(spawn_grid):
            bright_brute_src = cv2.subtract(bright_brute_src, spawn_mask_640)
        if np.any(aoe_ring_grid):
            aoe_b_640 = cv2.dilate(
                cv2.resize(aoe_ring_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST),
                self._k5,
                iterations=1,
            )
            bright_brute_src = cv2.subtract(bright_brute_src, aoe_b_640)
        if np.any(slash_beam_grid):
            sb_b_640 = cv2.dilate(
                cv2.resize(slash_beam_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST),
                self._k3,
                iterations=1,
            )
            bright_brute_src = cv2.subtract(bright_brute_src, sb_b_640)
        if np.any(bullet_grid):
            bul_b_640 = cv2.resize(bullet_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST)
            bright_brute_src = cv2.subtract(bright_brute_src, bul_b_640)
        bright_brute_cl = cv2.morphologyEx(bright_brute_src, cv2.MORPH_CLOSE, self._k5)
        for bbc in cv2.findContours(bright_brute_cl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            bb_area = cv2.contourArea(bbc)
            if not (450.0 <= bb_area <= 4200.0):
                continue
            bx0, by0, bbw, bbh = cv2.boundingRect(bbc)
            if not (24 <= bbw <= 78 and 27 <= bbh <= 92 and 0.48 <= (bbw / float(bbh)) <= 1.58):
                continue
            if len(bbc) >= 5:
                (_, _), (bbrw, bbrh), _ = cv2.minAreaRect(bbc)
                if max(bbrw, bbrh) / max(1.0, min(bbrw, bbrh)) >= 2.25:
                    continue
            bb_hull = max(1.0, cv2.contourArea(cv2.convexHull(bbc)))
            if (bb_area / bb_hull) < 0.68:
                continue
            bb_red_px = int(np.count_nonzero(bright_brute_src[by0:by0 + bbh, bx0:bx0 + bbw]))
            if bb_red_px < int(bb_area * 0.44):
                continue
            bb_v = hsv[by0:by0 + bbh, bx0:bx0 + bbw, 2]
            bb_blk = int(np.count_nonzero(bb_v <= 48))
            # Require giant `凶暴成瘾怪` / `角盔壮怪` torso (`area >= 520`, `25x28+`, `blk >= 32`, `fg >= 85`) so 20x25 red-robed
            # Wave-13 Spitters (`area ~ 320..480` in `Iter84_W13` f=21414!) NEVER hallucinate 135 g/s Brute dash rails!
            if bb_blk < 32 or int(np.count_nonzero(fg_mask[by0:by0 + bbh, bx0:bx0 + bbw])) < 85:
                continue
            cv2.drawContours(crimson_charger_mask, [bbc], -1, 255, -1)
            bb_gx, bb_gy = (bx0 + bbw * 0.5) * 0.5, (by0 + bbh * 0.5) * 0.5
            if not any(math.hypot(bb_gx - ex_b, bb_gy - ey_b) <= 9.0 for ex_b, ey_b in brute_candidates):
                brute_candidates.append((bb_gx, bb_gy))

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
        # Strip jagged dark outer-wall grass/border teeth near visible arena walls from `near_cool_mob_640` (`Iter90_W12` f=19708 bottom-wall laser exit fix!)
        if np.any(near_cool_mob_640):
            if mx1 >= 4 or px < 292.0:
                near_cool_mob_640[:, :min(W_WORK, max(20, mx1 + 20))] = 0
            if mx2 <= W_WORK - 4 or px > 348.0:
                near_cool_mob_640[:, max(0, min(W_WORK - 20, mx2 - 20)):] = 0
            if my1 >= vp_t_now + 4 or py < 176.0:
                near_cool_mob_640[:min(H_WORK, max(vp_t_now + 18, my1 + 18)), :] = 0
            if my2 <= vp_b_now - 4 or py > 224.0:
                near_cool_mob_640[max(0, min(vp_b_now - 22, my2 - 22)):, :] = 0
            else:
                near_cool_mob_640[max(0, vp_b_now - 18):, :] = 0
        fg_cleaned = cv2.subtract(cv2.subtract(cv2.subtract(fg_mask, green_dil), red_closed), gore_drop_dil)
        near_cool_verified = cv2.bitwise_and(near_cool_mob_640, play_mask)
        fg_purple = cv2.bitwise_and(cv2.bitwise_and(purple_bridged, play_mask), enemy_self_mask)
        # Strip `H>=152` pink-magenta shader fringes of confirmed red lasers (`slash_beam_grid`) & red bullets (`bullet_grid`)
        # from `fg_purple` (which previously re-injected `H=160..165` `red_closed` pixels back into `fg_mask` after `fg_cleaned`
        # subtracted `red_closed`!), plus tight 6px halo around isolated flying `projs` orbs (`Iter90_W12` `石像鬼` f=19708 fix,
        # while NEVER touching `fg_cleaned` dark/crimson mobs along `Iter81_W12` Tentacle lasers, `H=114..151` violet mobs, or `near_cool_verified`!):
        if np.any(bullet_grid) or np.any(slash_beam_grid):
            haz_g_union = cv2.bitwise_or(bullet_grid, slash_beam_grid)
            haz_halo_640 = cv2.resize(
                cv2.dilate(haz_g_union, self._k5, iterations=1),
                (W_WORK, H_WORK),
                interpolation=cv2.INTER_NEAREST,
            )
            true_violet_or_dome = cv2.bitwise_or(
                cv2.inRange(hsv, (114, 42, 24), (151, 255, 242)),
                cv2.bitwise_and(purple_bridged, cv2.inRange(hsv, (0, 0, 90), (180, 46, 222))),
            )
            keep_violet_640 = cv2.dilate(true_violet_or_dome, self._k3, iterations=1)
            haz_strip_640 = cv2.subtract(haz_halo_640, keep_violet_640)
            fg_purple = cv2.subtract(fg_purple, haz_strip_640)
            if projs:
                proj_ring_640 = np.zeros((H_WORK, W_WORK), dtype=np.uint8)
                for _bcx, _bcy, _bvx, _bvy in projs:
                    if (_bvx * _bvx + _bvy * _bvy) >= 484.0:
                        cv2.circle(proj_ring_640, (int(round(_bcx)), int(round(_bcy))), 7, 255, -1)
                proj_strip_640 = cv2.subtract(proj_ring_640, keep_violet_640)
                fg_cleaned = cv2.subtract(fg_cleaned, proj_strip_640)
        fg_purple = cv2.bitwise_or(fg_purple, near_cool_verified)
        fg_mask = cv2.bitwise_or(cv2.bitwise_or(fg_cleaned, fg_purple), crimson_charger_mask)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._k3)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._k5)

        enemy_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        trees: List[Tuple[float, float]] = []
        tree_contours: List[Any] = []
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
            # Bright UI-red pass (V>=168) cleanly separates 19x4 bright red HP bars from V=85..155 crimson Gargoyle/Butcher wing tips (Iter11_W12 f=20316!),
            # and Pure-White hit-flash bar pass (S<=34, V>=224) catches Boss HP bars flashing white under 6x Slingshot volleys (Iter11_W12 f=20248/20362!)
            eb_bright = (
                cv2.inRange(eb_roi_hsv, (0, 132, 168), (12, 255, 255))
                | cv2.inRange(eb_roi_hsv, (166, 132, 168), (180, 255, 255))
            )
            eb_white = cv2.inRange(eb_roi_hsv, (0, 0, 224), (180, 34, 255))
            # Subtract verified pure-shader Slasher / Tentacle (`触手`) red telegraph laser bars (`slash_beam_grid`, 0 dark border!)
            # so horizontal red laser segments over a Wave-12 Horde (`Iter81_W12` f=20010..20061 `el=1`!) NEVER hallucinate a fake Boss HP bar!
            if np.any(slash_beam_grid):
                sb_eb_640 = cv2.dilate(
                    cv2.resize(slash_beam_grid, (W_WORK, H_WORK), interpolation=cv2.INTER_NEAREST),
                    self._k5,
                    iterations=1,
                )[eb_scan_y1:eb_scan_y2, eb_scan_x1:eb_scan_x2]
                eb_fill = cv2.subtract(eb_fill, sb_eb_640)
                eb_bright = cv2.subtract(eb_bright, sb_eb_640)
            for _eb_m in (eb_fill, eb_bright, eb_white):
                # Mask out top-left HUD bars, top-center wave timer, and top-right character icon (true tight HUD boxes)
                _eb_m[:max(0, 62 - eb_scan_y1), :max(0, 126 - eb_scan_x1)] = 0
                _eb_m[:max(0, 68 - eb_scan_y1), max(0, 274 - eb_scan_x1):max(0, 366 - eb_scan_x1)] = 0
                _eb_m[:max(0, 60 - eb_scan_y1), max(0, 598 - eb_scan_x1):] = 0
                # Mask out ONLY the player's overhead HP bar around (px, py - 18), widening to 32px during lost-lock/hit-flash frames
                # (`Iter81_W12` f=20011..20063 fix: 17px let the player's own depleted HP bar peek 5px out and self-lock as a fake Elite Boss!)
                pad_eb_px = 32 if self._lost_frames > 0 else 22
                p_bx1 = max(0, int(px) - pad_eb_px - eb_scan_x1)
                p_bx2 = min(_eb_m.shape[1], int(px) + pad_eb_px - eb_scan_x1)
                p_by1 = max(0, int(py) - 30 - eb_scan_y1)
                p_by2 = min(_eb_m.shape[0], int(py) - 7 - eb_scan_y1)
                _eb_m[p_by1:p_by2, p_bx1:p_bx2] = 0
            cand_elites_scored: List[Tuple[int, float, float]] = []
            eb_white_cnts = list(cv2.findContours(eb_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
            if any(len(tr_e) > 6 and tr_e[6] >= 4 for tr_e in self._tracked_elites):
                # Sever `"37"` white damage digits touching the bottom of a dashing Boss's white-flashing HP bar (`Iter73_W12` f=19941..19942 `+145g/s` lunge fix!)
                eb_white_h = cv2.morphologyEx(eb_white, cv2.MORPH_OPEN, np.ones((2, 9), dtype=np.uint8))
                eb_white_cnts.extend(cv2.findContours(eb_white_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
            eb_contour_batches = (
                (cv2.findContours(eb_fill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], False),
                (cv2.findContours(eb_bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], False),
                (eb_white_cnts, True),
            )
            for _cnt_list, is_white_bar in eb_contour_batches:
                for ebc in _cnt_list:
                    bx_e, by_e, bw_e, bh_e = cv2.boundingRect(ebc)
                    if not (2 <= bh_e <= 6 and 5 <= bw_e <= 44):
                        continue
                    wx_e = eb_scan_x1 + bx_e
                    wy_e = eb_scan_y1 + by_e
                    near_known_elite = any(
                        (len(tr_e) > 6 and tr_e[6] >= 4)
                        and math.hypot((wx_e + bw_e * 0.5) * 0.5 - (tr_e[0] + cam_dx_pre), (wy_e + 28.0) * 0.5 - (tr_e[1] + cam_dy_pre)) < 26.0
                        for tr_e in self._tracked_elites
                    )
                    if is_white_bar:
                        # Strict horizontal solid ribbon geometry for white-flashing Boss HP bars (rejects '28' digits & hit-flashing mobs!)
                        if not (12 <= bw_e <= 27 and 2 <= bh_e <= 5 and bw_e >= bh_e * 3.0):
                            continue
                        if cv2.contourArea(ebc) < bw_e * bh_e * 0.68:
                            continue
                        if wy_e < 2 or wy_e + bh_e + 2 >= H_WORK:
                            continue
                        top_dk = int(np.count_nonzero(hsv[wy_e - 1, wx_e:wx_e + bw_e, 2] <= 62))
                        bot_dk = int(np.count_nonzero(hsv[min(H_WORK - 1, wy_e + bh_e), wx_e:wx_e + bw_e, 2] <= 62))
                        if top_dk < bw_e * 0.48 or bot_dk < bw_e * 0.48:
                            continue
                    else:
                        min_bw_e = 5 if near_known_elite else 7
                        max_bw_e = 44 if near_known_elite else 30
                        if not (min_bw_e <= bw_e <= max_bw_e and 2 <= bh_e <= 6 and bw_e >= (bh_e * 1.5 if near_known_elite else bh_e * 2.2)):
                            continue
                        if cv2.contourArea(ebc) < bw_e * bh_e * 0.56:
                            continue
                        if not near_known_elite and wy_e >= 2 and wy_e + bh_e + 2 < H_WORK:
                            top_min_v = hsv[wy_e - 2:wy_e, wx_e:wx_e + bw_e, 2].min(axis=0)
                            bot_min_v = hsv[wy_e + bh_e:wy_e + bh_e + 2, wx_e:wx_e + bw_e, 2].min(axis=0)
                            if int(np.count_nonzero(top_min_v <= 66)) < int(bw_e * 0.30) or int(np.count_nonzero(bot_min_v <= 66)) < int(bw_e * 0.30):
                                continue
                    if wy_e < 2 or wy_e + bh_e + 2 >= H_WORK:
                        continue
                    if math.hypot((wx_e + bw_e * 0.5) - px, (wy_e + 18.0) - py) < (32.0 if self._lost_frames > 0 else 22.0):
                        continue
                    # 2x2 INTER_AREA downsample-safe dark HP-bar frame check (Iter11_W12 f=20350 17px V<=58 fix!):
                    fy1, fy2 = max(0, wy_e - 2), min(H_WORK, wy_e + bh_e + 2)
                    fx1, fx2 = max(0, wx_e - 2), min(W_WORK, wx_e + max(bw_e, 24) + 2)
                    frame_v = hsv[fy1:fy2, fx1:fx2, 2]
                    if int(np.count_nonzero(frame_v <= 58)) < max(11, int(bw_e * 0.68)):
                        continue
                    # Reject 8..16px blood splatters on merged Chasers (w11_full_dbg_600.png!) by requiring the depleted neutral-grey
                    # HP trough to the right whenever red fill is < 17px wide!
                    if (not is_white_bar) and bw_e < 17:
                        tx1_e, tx2_e = wx_e + bw_e, min(W_WORK, wx_e + 25)
                        if tx2_e - tx1_e < 5:
                            continue
                        tr_eb = hsv[wy_e:wy_e + bh_e, tx1_e:tx2_e]
                        grey_eb = int(np.count_nonzero((tr_eb[:, :, 1] <= 46) & (tr_eb[:, :, 2] >= 12) & (tr_eb[:, :, 2] <= 98)))
                        min_grey_req = (tx2_e - tx1_e) * max(1, bh_e - 1) * (0.24 if near_known_elite else 0.40)
                        if grey_eb < min_grey_req:
                            continue
                    # Verify large Elite/Boss body underneath the HP bar [wy_e + 4 : wy_e + 68] (purple, crimson, OR stone-grey Gargoyle!)
                    by1_m, by2_m = min(H_WORK, wy_e + 4), min(H_WORK, wy_e + 68)
                    bx1_m, bx2_m = max(0, wx_e - 20), min(W_WORK, wx_e + bw_e + 26)
                    if by2_m > by1_m + 12 and bx2_m > bx1_m + 16:
                        body_mask_eb = (
                            (fg_mask[by1_m:by2_m, bx1_m:bx2_m] > 0)
                            | (purple_mob_body[by1_m:by2_m, bx1_m:bx2_m] > 0)
                            | (crimson_raw[by1_m:by2_m, bx1_m:bx2_m] > 0)
                        ).astype(np.uint8)
                        body_px_eb = int(np.count_nonzero(body_mask_eb))
                        min_body_req = 350 if (is_white_bar and not near_known_elite) else (220 if near_known_elite else 315)
                        if body_px_eb >= min_body_req:
                            # Anchor Elite/Boss center rigidly to the left-aligned overhead HP bar container `(wx_e + 12.5, wy_e + bh_e*0.5 + 26.0)`
                            # so adjacent small mobs walking into `body_mask_eb` or half-body white hit-flashes NEVER inject fake 90-deg 105g/s velocity spikes (Iter39_W12 `魔母` f=19307/19365 fix!)!
                            bar_ecx = float(wx_e) + max(float(bw_e), 25.0) * 0.5
                            bar_ecy = float(wy_e) + float(bh_e) * 0.5 + 26.0
                            # Reject allied `花园` (`Garden`) / `树` (`Tree`) horizontal fruit-spawn progress bars when monsters walk past the bush (`Iter102_W15` vf=25728..25837 fix!):
                            gy1_eb, gy2_eb = min(H_WORK, wy_e + 2), min(H_WORK, wy_e + 40)
                            gx1_eb, gx2_eb = max(0, int(bar_ecx) - 20), min(W_WORK, int(bar_ecx) + 20)
                            if gy2_eb > gy1_eb + 8 and gx2_eb > gx1_eb + 8:
                                if (
                                    int(cv2.countNonZero(sat_leaf_640[gy1_eb:gy2_eb, gx1_eb:gx2_eb])) >= 78
                                    or int(cv2.countNonZero(tree_canopy_640[gy1_eb:gy2_eb, gx1_eb:gx2_eb])) >= 135
                                ):
                                    continue
                            M_eb = cv2.moments(body_mask_eb)
                            if M_eb["m00"] > 0 and not is_white_bar:
                                mom_ecx = bx1_m + (M_eb["m10"] / M_eb["m00"])
                                mom_ecy = by1_m + (M_eb["m01"] / M_eb["m00"])
                                ecx = 0.78 * bar_ecx + 0.22 * mom_ecx
                                ecy = 0.78 * bar_ecy + 0.22 * mom_ecy
                            else:
                                ecx = bar_ecx
                                ecy = bar_ecy
                            if not any(math.hypot(ecx * 0.5 - cx_d, ecy * 0.5 - cy_d) < 18.0 for _, cx_d, cy_d in cand_elites_scored):
                                cand_elites_scored.append((body_px_eb, ecx * 0.5, ecy * 0.5))
            cand_elites_scored.sort(key=lambda x: x[0], reverse=True)
            for _, egx, egy in cand_elites_scored[:2]:
                raw_elites_g.append((egx, egy))

        # Detect Crash Zone `追猎怪` (Tornado Mummy Pursuer: mid-grey striped bandages V=88..218, S<=42 with >=4 vertical
        # light/dark bandage transitions, 100% distinct from V>=238 UI damage digits and S>=60 purple/crimson mobs!):
        tornado_cands_g: List[Tuple[float, float]] = []
        mid_grey_pur = cv2.inRange(hsv, (0, 0, 88), (180, 42, 218)) & play_mask & enemy_self_mask
        if int(cv2.countNonZero(mid_grey_pur)) >= 48:
            dark_stripe_pur = cv2.inRange(hsv, (0, 0, 0), (180, 105, 45)) & play_mask
            rib_pur = mid_grey_pur & cv2.dilate(dark_stripe_pur, self._k3, iterations=1)
            rib_pur[:65, :125] = 0
            rib_pur[:70, 280:360] = 0
            rib_pur[:98, 575:] = 0
            pur_blobs = cv2.morphologyEx(rib_pur, cv2.MORPH_CLOSE, self._k5)
            for pc_t in cv2.findContours(pur_blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                tx_p, ty_p, tw_p, th_p = cv2.boundingRect(pc_t)
                if not (16 <= tw_p <= 40 and 17 <= th_p <= 44):
                    continue
                ta_p = cv2.contourArea(pc_t)
                if 115 <= ta_p <= 920:
                    if int(cv2.countNonZero(mid_grey_pur[ty_p:ty_p + th_p, tx_p:tx_p + tw_p])) < 42:
                        continue
                    cx1_p, cx2_p = max(0, tw_p // 5), min(tw_p, tw_p - tw_p // 5)
                    roi_vp = value[ty_p:ty_p + th_p, tx_p + cx1_p:tx_p + cx2_p]
                    roi_sp = sat_full[ty_p:ty_p + th_p, tx_p + cx1_p:tx_p + cx2_p]
                    if roi_vp.size == 0:
                        continue
                    c_gt43 = int((roi_sp > 43).sum())
                    if c_gt43 * 2 > roi_sp.size or (c_gt43 * 2 == roi_sp.size and float(np.median(roi_sp)) > 43.0):
                        continue
                    w_rv = roi_vp.shape[1]
                    c_ge88 = (roi_vp >= 88).sum(axis=1)
                    if (w_rv & 1) == 1:
                        row_ge88 = (c_ge88 * 2 > w_rv).astype(np.int32)
                    else:
                        row_ge88 = (c_ge88 * 2 > w_rv).astype(np.int32)
                        ties = c_ge88 * 2 == w_rv
                        if bool(ties.any()):
                            row_ge88[ties] = (np.median(roi_vp[ties], axis=1) >= 88).astype(np.int32)
                    tr_p = int(np.count_nonzero(np.diff(row_ge88) != 0))
                    if tr_p >= 4:
                        p_box_hsv = hsv[ty_p:ty_p + th_p, tx_p:tx_p + tw_p]
                        purp_p = int(cv2.countNonZero(cv2.inRange(p_box_hsv, (115, 58, 35), (175, 255, 255))))
                        grn_p = int(cv2.countNonZero(cv2.inRange(p_box_hsv, (35, 75, 65), (92, 255, 255))))
                        if purp_p < tw_p * th_p * 0.22 and grn_p < tw_p * th_p * 0.18:
                            tornado_cands_g.append(((tx_p + tw_p * 0.5) * 0.5, (ty_p + th_p * 0.5) * 0.5))

        e_contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        curr_mob_blobs_g: List[Tuple[float, float, float]] = []
        raw_looters_g: List[Tuple[float, float]] = []
        for c in e_contours:
            if len(c) < 4:
                continue
            area = cv2.contourArea(c)
            x, y, bw, bh = cv2.boundingRect(c)
            near_cool_px = int(cv2.countNonZero(near_cool_verified[y:y + bh, x:x + bw]))
            if area < (36 if near_cool_px >= 26 else 75):
                continue
            purple_in_box = int(cv2.countNonZero(purple_mob_body[y:y + bh, x:x + bw]))
            # Reject flat jagged outer-wall grass border slivers up to 44px thick (e.g. 600x36 bottom wall in w10_dbg_121.png & 556x28 in b2_w7_1.png!)
            crimson_in_box = int(cv2.countNonZero(crimson_charger_mask[y:y + bh, x:x + bw]))
            if (purple_in_box + crimson_in_box) < max(18, int(bw * bh * 0.06)) and (
                (bh <= 44 and bw >= max(52, int(bh * 4.0)) and (y <= my1 + 36 or y <= 76 or y + bh >= my2 - 38 or y + bh >= 340))
                or (bw <= 44 and bh >= max(52, int(bw * 4.0)) and (x <= mx1 + 36 or x + bw >= mx2 - 38))
            ):
                continue
            # Filter orbiting player weapon sprites & small floating pickup/decal scraps near player body (<180 area with no monster hue within 42px!),
            # NEVER deleting a solid pure-white hit-flashing monster (`thick_white_core >= 18`, Iter52_W10 f=15244/15245 1s-left point-blank flash fix!)!
            white_puff_px = int(cv2.countNonZero(thick_white_core[y:y + bh, x:x + bw]))
            bridged_mob_in_box = int(cv2.countNonZero(purple_bridged[y:y + bh, x:x + bw])) + int(
                cv2.countNonZero(near_cool_verified[y:y + bh, x:x + bw])
            )
            if area < 180 and (bridged_mob_in_box + crimson_in_box) < 18 and white_puff_px < 18:
                cx_box = x + bw * 0.5
                cy_box = y + bh * 0.5
                if math.hypot(cx_box - px, cy_box - py) < 42.0:
                    if is_fog_now:
                        box_hsv_c = hsv[y:y + bh, x:x + bw]
                        dk_crim_px = int(
                            cv2.countNonZero(
                                cv2.bitwise_or(
                                    cv2.inRange(box_hsv_c, (0, 68, 18), (11, 255, 168)),
                                    cv2.inRange(box_hsv_c, (164, 68, 18), (180, 255, 168)),
                                )
                            )
                        )
                        if (bridged_mob_in_box + crimson_in_box + dk_crim_px) >= 18:
                            pass
                        else:
                            continue
                    else:
                        continue
            if bh <= 14 and area < 230 and near_cool_px < 26 and bridged_mob_in_box < 28:
                patch_s = float(hsv[y:y + bh, x:x + bw, 1].mean())
                patch_v = float(hsv[y:y + bh, x:x + bw, 2].max())
                if patch_v > 215 and patch_s < 55:
                    continue

            # Reject jagged starburst comic death-explosion puffs (single <=40x40 area<=560, OR larger 41..66x64 area<=1280
            # Wave 15+ `带鳍外星人`/`爪怪` starburst puffs in `Iter92_W15` f=27280!) so freshly killed holes open immediately,
            # while NEVER deleting round/convex (`area/hull >= 0.58`) merged live white-flashing Horned Brutes (`w8_v150_strip F381`)!
            is_large_starburst_puff = (560 < area <= 1280 and bw <= 66 and bh <= 64 and white_puff_px > area * 0.62)
            if (area <= 560 and bw <= 40 and bh <= 40 and white_puff_px > area * 0.56) or is_large_starburst_puff:
                ey1_p, ey2_p = max(0, y - 5), min(H_WORK, y + bh + 5)
                ex1_p, ex2_p = max(0, x - 5), min(W_WORK, x + bw + 5)
                mob_hue_px = int(cv2.countNonZero(cv2.inRange(hsv[ey1_p:ey2_p, ex1_p:ex2_p], (112, 36, 30), (179, 255, 245))))
                if mob_hue_px < 14:
                    hull_e = max(1.0, cv2.contourArea(cv2.convexHull(c)))
                    gore_px = int(cv2.countNonZero(crimson_raw[ey1_p:ey2_p, ex1_p:ex2_p]))
                    max_puff_sol = 0.44 if is_large_starburst_puff else 0.48
                    if (area / hull_e) < max_puff_sol and gore_px >= 16:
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

            # CRITICAL LAW (w9_jk_6..7.png & Iter63_W18 f=32819..32849):
            #   1) NEVER classify ANY purple monster, silver-domed `头盔外星人` (`bridged_mob_in_box` includes `silver_helmet_body`!),
            #      or pure-white hit-flashing monster (`white_puff_px >= 24`) as a loot Tree or allied Garden bush — even when standing
            #      right on top of our Garden bush or under `"+1"` green lifesteal + `"94"` yellow crit popups (Iter63_W18 f=32843/32849 fix!)!
            #   2) Require actual forest-green leaf canopy (`V <= 172`, `canopy_in_box >= 36`) + dark wood trunk (`H <= 25, V <= 165`),
            #      never `"+1"` neon UI green (`V >= 195`) + `"94"` yellow crit edge!
            purple_in_box = int(cv2.countNonZero(purple_mob_body[y:y + bh, x:x + bw]))
            green_in_box = int(cv2.countNonZero(green_raw[y:y + bh, x:x + bw]))
            if (
                crimson_in_box <= 10
                and white_puff_px < 24
                and 145 <= area <= 1550
                and bridged_mob_in_box < max(14, int(area * 0.14))
            ):
                canopy_in_box = int(cv2.countNonZero(tree_canopy_640[y:y + bh, x:x + bw]))
                if canopy_in_box >= 36 and (canopy_in_box + green_in_box) > bridged_mob_in_box * 2.5:
                    roi_tree_hsv = hsv[y:y + bh, x:x + bw]
                    roi_no_crit = cv2.subtract(
                        cv2.inRange(roi_tree_hsv, (6, 28, 22), (26, 240, 172)),
                        cv2.inRange(roi_tree_hsv, (17, 170, 185), (34, 255, 255)),
                    )
                    brown_in_box = int(cv2.countNonZero(roi_no_crit))
                    if brown_in_box >= 10:
                        M = cv2.moments(c)
                        if M["m00"] > 0:
                            trees.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
                        tree_contours.append(c)
                        continue
                    elif canopy_in_box >= max(110, int(area * 0.36)):
                        tree_contours.append(c)
                        continue
            # Recognize Abyssal Terrors / Crash Zone Alien Trees (`树`: muted slate-lavender canopy `H~123, S~60, S<82`
            # dotted with glowing green crystal buds `sat_leaf_640` + forked brown trunk/mound) AND weapon-ring-clipped
            # Tree / `花园` (`Garden`) stumps (`Iter94_W11 f=17744..17750` `South_Tree_1` fix!), while strictly rejecting
            # ANY silver-domed `头盔外星人` (`helmet_or_cool == 0`), ANY vivid purple monster/Looter (`deep_purple_640 <= 14`),
            # and ANY white hit-flashing monster (`white_puff_px < 18`) (`Iter63_W18 f=32843/32849` law!).
            dist_c_px = math.hypot(x + bw * 0.5 - px, y + bh * 0.5 - py)
            is_ring_stump = (45 <= area < 420 and bw <= 34 and bh <= 34 and dist_c_px <= 54.0)
            is_abyss_tree_cand = (145 <= area <= 1450 and bw <= 58 and bh <= 58)
            if (
                (is_ring_stump or is_abyss_tree_cand)
                and crimson_in_box <= 8
                and white_puff_px < 18
            ):
                helmet_or_cool = int(cv2.countNonZero(silver_helmet_body[y:y + bh, x:x + bw])) + near_cool_px
                deep_purp_box = int(cv2.countNonZero(deep_purple_640[y:y + bh, x:x + bw]))
                if helmet_or_cool <= 5 and deep_purp_box <= (10 if is_ring_stump else 14):
                    if is_ring_stump:
                        # Tight vertical+6px probe (`y-8..y+bh+16`, `x-6..x+bw+6`): covers BOTH clipped upper canopy AND
                        # weapon-ring-masked lower trunk below `[338,240,20,12]` (`Iter94_W11 f=17749`) without reaching sideways into nearby mobs!
                        ey1_t, ey2_t = max(0, y - 8), min(H_WORK, y + bh + 16)
                        ex1_t, ex2_t = max(0, x - 6), min(W_WORK, x + bw + 6)
                    else:
                        ey1_t, ey2_t = max(0, y - 3), min(H_WORK, y + bh + 3)
                        ex1_t, ex2_t = max(0, x - 3), min(W_WORK, x + bw + 3)
                    sat_leaf_near = int(cv2.countNonZero(sat_leaf_640[ey1_t:ey2_t, ex1_t:ex2_t]))
                    ext_helmet = int(cv2.countNonZero(silver_helmet_body[ey1_t:ey2_t, ex1_t:ex2_t]))
                    ext_deep_purp = int(cv2.countNonZero(deep_purple_640[ey1_t:ey2_t, ex1_t:ex2_t]))
                    min_leaf_req = max(36 if is_ring_stump else 48, int(purple_in_box * 1.15))
                    if sat_leaf_near >= min_leaf_req and ext_helmet <= 6 and ext_deep_purp <= 16:
                        roi_stump_hsv = hsv[y:ey2_t, x:x + bw]
                        roi_stump_wood = cv2.subtract(
                            cv2.inRange(roi_stump_hsv, (6, 24, 22), (26, 240, 172)),
                            cv2.inRange(roi_stump_hsv, (17, 170, 185), (34, 255, 255)),
                        )
                        brown_stump = int(cv2.countNonZero(roi_stump_wood))
                        if brown_stump >= (8 if is_ring_stump else 14) or sat_leaf_near >= max(95, int(purple_in_box * 1.5)):
                            M = cv2.moments(c)
                            if M["m00"] > 0:
                                trees.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
                            tree_contours.append(c)
                            continue

            # Detect Crash Zone special loot alien `搜刮者` (`looter`: round purple body carrying bright neon-green crystal basket,
            # plus small floating red HP bar once chipped; flees and drops 100% guaranteed Crate + 8x gold + fruit!):
            is_looter_cand = False
            if 75.0 <= area <= 560.0 and 12 <= bw <= 42 and 12 <= bh <= 42 and purple_in_box >= 18 and crimson_in_box <= 14:
                crystal_green_px = int(cv2.countNonZero(crystal_green_640[y:y + bh, x:x + bw]))
                if crystal_green_px >= 9 and (0.038 <= crystal_green_px / max(1.0, float(area)) <= 0.48):
                    roi_l_hsv = hsv[y:y + bh, x:x + bw]
                    brown_chk = int(cv2.countNonZero(cv2.inRange(roi_l_hsv, (6, 26, 22), (30, 242, 202))))
                    if brown_chk < 12 and math.hypot(x + bw * 0.5 - px, y + bh * 0.5 - py) > 20.0:
                        is_looter_cand = True

            M = cv2.moments(c)
            if M["m00"] > 0:
                mcx_g = (M["m10"] / M["m00"]) * 0.5
                mcy_g = (M["m01"] / M["m00"]) * 0.5
                curr_centers_grid.append((mcx_g, mcy_g))
                if is_looter_cand:
                    raw_looters_g.append((mcx_g, mcy_g))
                if 135.0 <= area <= 1380.0:
                    curr_mob_blobs_g.append((mcx_g, mcy_g, float(area)))
                if 95.0 <= area <= 310.0:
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
                    if len(en_seeds) >= 60:
                        break
                    en_seeds.append((float(sx_i), float(sy_i)))
            if en_seeds:
                p0 = np.array(en_seeds, dtype=np.float32).reshape(-1, 1, 2)
                p1, st, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray_grid, gray_grid, p0, None, winSize=(11, 11), maxLevel=2
                )
                p0_back, st_back, _ = (
                    cv2.calcOpticalFlowPyrLK(gray_grid, self._prev_gray_grid, p1, None, winSize=(11, 11), maxLevel=2)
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
                    min_charge_spd = 96.0 if cam_confident else 115.0
                    min_pursuer_spd = 93.0 if cam_confident else 104.0
                    ui_bright_dil = cv2.dilate(ui_bright, self._k3, iterations=1)
                    raw_fast: List[Tuple[float, float, float, float, float]] = []
                    for (ox, oy), (nx, ny), ok_flag in zip(p0_2, p1_2, valid_1):
                        if not ok_flag:
                            continue
                        # Reject upward-popping floating white damage digits ('34'/'18') + their 1px black outlines & white hit-flash edges
                        ix_w, iy_w = int(round(nx * 2.0)), int(round(ny * 2.0))
                        iox_w, ioy_w = int(round(ox * 2.0)), int(round(oy * 2.0))
                        if 0 <= ix_w < W_WORK and 0 <= iy_w < H_WORK and ui_bright_dil[iy_w, ix_w] > 0:
                            continue
                        if 0 <= iox_w < W_WORK and 0 <= ioy_w < H_WORK and ui_bright_dil[ioy_w, iox_w] > 0:
                            continue
                        w_vx_g = (float(nx - ox) - cam_dx) / dt
                        w_vy_g = (float(ny - oy) - cam_dy) / dt
                        w_spd_g = math.hypot(w_vx_g, w_vy_g)
                        d_to_p = math.hypot(pgx_now - float(nx), pgy_now - float(ny))
                        closing_dot = ((pgx_now - float(nx)) * w_vx_g + (pgy_now - float(ny)) * w_vy_g) / max(1.0, d_to_p * max(1.0, w_spd_g))
                        is_close_pursuer = (d_to_p <= 42.0) and (closing_dot >= 0.62) and (min_pursuer_spd <= w_spd_g <= 225.0)
                        if (min_charge_spd <= w_spd_g <= 225.0) or is_close_pursuer:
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
        sil_confirmed_pts: List[Tuple[float, float]] = []
        if curr_mob_blobs_g:
            min_sil_charge = 95.0 if cam_confident_pre else 112.0
            min_sil_pursuer = 93.0 if cam_confident_pre else 104.0
            max_match_d = max(7.0, min(18.0, 235.0 * dt))
            used_prev_m: set = set()
            for mcx, mcy, m_area in curr_mob_blobs_g:
                best_mi = -1
                best_md = max_match_d
                for mi, (pmx, pmy, pmvx, pmvy, p_area, p_strk) in enumerate(self._tracked_mobs):
                    if mi in used_prev_m:
                        continue
                    area_ratio = m_area / max(1.0, p_area)
                    # Reject 2-mob merges (`ratio ~ 1.6..2.2`) & dying-mob pack splits (`ratio ~ 0.45..0.68`) whose centroid shifts
                    # masqueraded as 150..215 g/s fake chargers on merged Chaser clusters (Iter64_W8 f=11487/11545/11559 fix!)!
                    if not (0.72 <= area_ratio <= 1.38):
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
                    min_req_strk = 3 if m_area >= 920.0 else 2
                    if n_strk >= min_req_strk:
                        sm_spd = math.hypot(sm_vx, sm_vy)
                        d_tp = math.hypot(pgx_now - mcx, pgy_now - mcy)
                        c_dot = ((pgx_now - mcx) * sm_vx + (pgy_now - mcy) * sm_vy) / max(1.0, d_tp * max(1.0, sm_spd))
                        is_sil_pur = (d_tp <= 44.0) and (c_dot >= 0.58) and (min_sil_pursuer <= sm_spd <= 225.0)
                        if (min_sil_charge <= sm_spd <= 225.0) or is_sil_pur:
                            sil_confirmed_pts.append((mcx, mcy))
                            if not any(math.hypot(mcx - cx_e, mcy - cy_e) <= 16.0 for cx_e, cy_e, _, _ in chargers_g):
                                chargers_g.append((mcx, mcy, sm_vx, sm_vy))
                else:
                    new_tracked_mobs.append((mcx, mcy, 0.0, 0.0, m_area, 0))
        self._tracked_mobs = new_tracked_mobs[:48]

        # Maintain a separate list so synthetic warnings never displace
        # measured dash velocities. Smoothly update aim during crimson wind-up,
        # then advance `(x, y)` kinematically at `142 g/s` across the 0.42s purple dash
        # after wind-up ends (`Iter71_W10` f=15128..15133 Brute windup->dash dropout fix!)!
        old_tracks = []
        for x, y, ux, uy, last, n in self._brute_tracks:
            age_b = t_now - last
            max_coast_b = 0.42 if n >= 3 else 0.14
            if 0.0 < age_b < max_coast_b:
                step_b = (142.0 * dt) if (n >= 3 and age_b > 0.02) else 0.0
                old_tracks.append((
                    x + cam_dx_pre + ux * step_b,
                    y + cam_dy_pre + uy * step_b,
                    ux,
                    uy,
                    last,
                    n,
                ))
        self._brute_tracks = []
        looter_ex_pts = list(raw_looters_g) + [
            (lx_e + cam_dx_pre, ly_e + cam_dy_pre)
            for lx_e, ly_e, lt_se, _ in self._tracked_looters
            if (t_now - lt_se) <= 0.42
        ]
        for x, y in brute_candidates:
            if any(math.hypot(x - lx_p, y - ly_p) <= 18.5 for lx_p, ly_p in looter_ex_pts):
                continue
            dist = math.hypot(pgx_now - x, pgy_now - y)
            if not 12.0 < dist < 116.0:
                continue
            prev = min(old_tracks, key=lambda t: math.hypot(t[0] - x, t[1] - y), default=None)
            aim_ux, aim_uy = (pgx_now - x) / dist, (pgy_now - y) / dist
            if prev and (t_now - prev[4]) < 0.14 and math.hypot(prev[0] - x, prev[1] - y) <= 10.5:
                old_tracks.remove(prev)
                bx_u = prev[2] * 0.55 + aim_ux * 0.45
                by_u = prev[3] * 0.55 + aim_uy * 0.45
                bn_u = max(1e-4, math.hypot(bx_u, by_u))
                ux, uy, n = bx_u / bn_u, by_u / bn_u, prev[5] + 1
            else:
                ux, uy, n = aim_ux, aim_uy, 1
            self._brute_tracks.append((x, y, ux, uy, t_now, n))
        self._brute_tracks.extend(t for t in old_tracks if t[5] >= 2)
        # NOTE (Iter51_W11 & Iter53_W13 f=22258..22275 fix!):
        # Do NOT append static 0-velocity `crimson_windups_g` radial `132.0 g/s` pistons into `chargers_g`!
        # Static unmoving red blobs firing `132 g/s` vectors along `(player - blob)` hard-banned North/East escape corridors;
        # all genuine lunging chargers (`角盔冲刺怪`, `角盔壮怪`, `带鳍外星人`) are measured in 20ms by 2-frame PyrLK + Silhouette!
        added_wu: List[Tuple[float, float]] = []

        # Incoming Threat-Cone & Closest-Future-Approach Gate (w8_hit2 F589..F596 receding Brute filter!):
        # Never waste top-2 charger slots or project spacetime avoidance tubes for monsters charging AWAY from the player!
        threat_chargers: List[Tuple[float, Tuple[float, float, float, float]]] = []
        for cx_c, cy_c, cvx_c, cvy_c in chargers_g:
            if slash_beam_dil_g is not None:
                icx_sb = min(W_GRID - 1, max(0, int(round(cx_c))))
                icy_sb = min(H_GRID - 1, max(0, int(round(cy_c))))
                if slash_beam_dil_g[icy_sb, icx_sb] > 0:
                    continue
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

        # Retain 2-frame confirmed fast dashes (including Wave 5-10 Small Horned Chargers `角盔冲刺怪` & Wave 11+ `带鳍外星人` at 92..225 grid/s)
        # across brief 0.16s hit-flashes, while suppressing 1-frame Slingshot-stone / optical-flow glitches (Iter52_W10 f=15243 1s-left fix!).
        observations = []
        confirmed_chargers: List[Tuple[float, float, float, float]] = []
        for x,y,vx,vy in chargers_g:
            if any(math.hypot(x - wx_s, y - wy_s) <= 1.5 for wx_s, wy_s in added_wu):
                confirmed_chargers.append((x, y, vx, vy))
                continue
            speed = math.hypot(vx,vy)
            if speed < 92:
                continue
            matched = any(math.hypot(x-ox-cam_dx_pre-ovx*dt,y-oy-cam_dy_pre-ovy*dt)<14
                          and (vx*ovx+vy*ovy) > .76*speed*math.hypot(ovx,ovy)
                          for ox,oy,ovx,ovy,stamp,ok in self._dash_tracks)
            is_sil2 = any(math.hypot(x - sx_c, y - sy_c) <= 2.0 for sx_c, sy_c in sil_confirmed_pts)
            is_conf = bool(matched or is_sil2)
            observations.append((x,y,vx,vy,t_now,is_conf))
            if is_conf:
                confirmed_chargers.append((x, y, vx, vy))
        for x,y,vx,vy,stamp,ok in self._dash_tracks:
            if not ok or len(confirmed_chargers)>=2:
                continue
            age_d = t_now - stamp
            if not (0 < age_d <= .28):
                continue
            nx_d, ny_d = x+cam_dx_pre+vx*dt, y+cam_dy_pre+vy*dt
            speed = math.hypot(vx,vy)
            if age_d > .16:
                # Giant Horned Brute (`角盔壮怪`, `>=135 g/s`) lunges last ~0.34s (`Iter96_W8` t=451.960 `0.163s` mid-lunge dropout fix!):
                # allow coasting up to 0.28s ONLY while a live `enemy_grid` body still occupies `(nx_d, ny_d)`!
                if speed < 135.0:
                    continue
                ix_d, iy_d = min(W_GRID - 1, max(0, int(round(nx_d)))), min(H_GRID - 1, max(0, int(round(ny_d))))
                if not bool(np.any(enemy_grid[max(0, iy_d - 6):min(H_GRID, iy_d + 7), max(0, ix_d - 6):min(W_GRID, ix_d + 7)] > 0)):
                    continue
            x, y = nx_d, ny_d
            if any(math.hypot(x-ox,y-oy)<16 for ox,oy,_,_ in confirmed_chargers):
                continue
            dx,dy = pgx_now-x,pgy_now-y
            if -4 < (dx*vx+dy*vy)/speed < 58 and abs(dx*vy-dy*vx)/speed < 24:
                confirmed_chargers.append((x,y,vx,vy))
                observations.append((x,y,vx,vy,stamp,True))
        chargers_g = confirmed_chargers[:2]
        self._dash_tracks = observations

        windups = []
        for x, y, ux, uy, last, n in self._brute_tracks:
            if n < 2:
                continue
            if any(math.hypot(x - lx_p, y - ly_p) <= 18.5 for lx_p, ly_p in looter_ex_pts):
                continue
            along_b = (pgx_now - x) * ux + (pgy_now - y) * uy
            perp_b = abs((pgx_now - x) * uy - (pgy_now - y) * ux)
            if not (along_b > -3.0 and perp_b < 34.0):
                continue
            # Deduplicate ONLY against confirmed `chargers_g` so unconfirmed PyrLK seeds NEVER drop out Brute dash rails!
            if (t_now - last) > 0.03 and any(
                math.hypot(x - cx_e, y - cy_e) <= 19.0 and (cvx_e * ux + cvy_e * uy) >= 45.0
                for cx_e, cy_e, cvx_e, cvy_e in chargers_g
            ):
                continue
            windups.append((x, y, ux, uy))

        self._prev_gray_grid = gray_grid
        self._prev_enemy_centers = curr_centers_grid

        # Update camera-compensated persistent Elite/Boss tracker (survives continuous Slingshot damage-digit / hit-flash HP-bar occlusion!)
        shifted_prev_elites = []
        for tr_e in self._tracked_elites:
            pex, pey, pevx, pevy, pt_seen = tr_e[:5]
            pt_body = tr_e[5] if len(tr_e) > 5 else pt_seen
            p_hits = tr_e[6] if len(tr_e) > 6 else 2
            shifted_prev_elites.append((pex + cam_dx_pre, pey + cam_dy_pre, pevx, pevy, pt_seen, pt_body, p_hits))

        updated_elites: List[Any] = []
        used_prev_el: set = set()
        for rex, rey in raw_elites_g:
            # Deduplicate multi-segment HP bar hits on the same Boss
            if any(math.hypot(rex - uex, rey - uey) < 22.0 for uex, uey, *_ in updated_elites):
                continue
            best_ei = -1
            best_ed = 52.0
            for ei, (pex, pey, pevx, pevy, pt_seen, pt_body, p_hits) in enumerate(shifted_prev_elites):
                if ei in used_prev_el:
                    continue
                dt_e = max(0.016, min(0.6, t_now - pt_body))
                d_e = math.hypot(rex - (pex + pevx * dt_e * 0.5), rey - (pey + pevy * dt_e * 0.5))
                if d_e < best_ed:
                    best_ed = d_e
                    best_ei = ei
            if best_ei >= 0:
                used_prev_el.add(best_ei)
                pex, pey, pevx, pevy, pt_seen, pt_body, p_hits = shifted_prev_elites[best_ei]
                dt_e = max(0.016, min(0.5, t_now - pt_body))
                rvx_e = max(-185.0, min(185.0, (rex - pex) / dt_e))
                rvy_e = max(-185.0, min(185.0, (rey - pey) / dt_e))
                evx_new = pevx * 0.62 + rvx_e * 0.38
                evy_new = pevy * 0.62 + rvy_e * 0.38
                updated_elites.append((rex, rey, evx_new, evy_new, t_now, t_now, min(30, p_hits + 1)))
            else:
                updated_elites.append((rex, rey, 0.0, 0.0, t_now, t_now, 1))

        # Coast confirmed Elites/Bosses (`p_hits >= 4`) up to 2.2s across dense `"28 28 28"` damage-digit / Stone-Statue phases
        # ONLY while a genuinely GIANT Boss torso (`best_area >= 135` grid px = >= 540 work px, 3x larger than any Pursuer!)
        # stays inside 18 grids (still zero chance of jumping onto 30..60-grid-px Pursuers as in Iter4_W11!).
        purple_grid_el = None
        white_grid_el = None
        for ei, (pex, pey, pevx, pevy, pt_seen, pt_body, p_hits) in enumerate(shifted_prev_elites):
            max_hp_gap = 2.20 if p_hits >= 4 else 0.30
            max_body_gap = 0.72 if p_hits >= 4 else 0.28
            if ei in used_prev_el or (t_now - pt_seen) > max_hp_gap or (t_now - pt_body) > max_body_gap:
                continue
            if p_hits < 4:
                updated_elites.append((pex, pey, pevx, pevy, pt_seen, pt_body, p_hits))
                continue
            dt_b = max(0.016, min(0.32, t_now - pt_body))
            cex = min(float(W_GRID - 6), max(6.0, pex + pevx * dt_b * 0.50))
            cey = min(float(H_GRID - 6), max(12.0, pey + pevy * dt_b * 0.50))
            ix_e, iy_e = int(round(cex)), int(round(cey))
            win_r = 18
            y1_c, y2_c = max(0, iy_e - win_r), min(H_GRID, iy_e + win_r + 1)
            x1_c, x2_c = max(0, ix_e - win_r), min(W_GRID, ix_e + win_r + 1)
            if purple_grid_el is None:
                purple_grid_el = cv2.resize(purple_mob_body, (W_GRID, H_GRID), interpolation=cv2.INTER_NEAREST)
                white_grid_el = cv2.resize(thick_white_core, (W_GRID, H_GRID), interpolation=cv2.INTER_NEAREST)
            r_chk = (
                (enemy_grid[y1_c:y2_c, x1_c:x2_c] > 0)
                | (purple_grid_el[y1_c:y2_c, x1_c:x2_c] > 0)
                | (white_grid_el[y1_c:y2_c, x1_c:x2_c] > 0)
            )
            min_coast_area = 135 if (t_now - pt_seen) > 0.68 else 88
            if int(np.count_nonzero(r_chk)) >= min_coast_area and not any(
                math.hypot(cex - uex, cey - uey) < 22.0 for uex, uey, *_ in updated_elites
            ):
                num_l, lbl_c, st_c, cen_c = cv2.connectedComponentsWithStats(r_chk.astype(np.uint8), connectivity=8)
                best_area = int(st_c[1:, cv2.CC_STAT_AREA].max()) if num_l > 1 else 0
                if best_area >= min_coast_area:
                    best_l = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
                    nx_e = 0.65 * cex + 0.35 * (x1_c + float(cen_c[best_l, 0]))
                    ny_e = 0.65 * cey + 0.35 * (y1_c + float(cen_c[best_l, 1]))
                    # Never difference an HP-bar-anchored `(pex, pey)` against a raw white-flash blob centroid `cen_c`
                    # (which sits 8-10g higher and injected fake -180g/s upward velocity in Iter39_W12 `魔母` f=19307/19365!);
                    # smoothly decay the true HP-bar-measured velocity across brief flash frames instead!
                    updated_elites.append((nx_e, ny_e, pevx * 0.88, pevy * 0.88, pt_seen, t_now, p_hits))
            elif (t_now - pt_body) <= 0.24:
                updated_elites.append((cex, cey, pevx * 0.85, pevy * 0.85, pt_seen, pt_body, p_hits))

        # Rank persistent Elites/Bosses by hit-confirmation count descending so the true Boss (`ph=30`) ALWAYS ranks #1
        # ahead of any 4-frame transient blood/orb false positive (`Iter73_W12` f=20130..20136 phantom 2nd Boss fix!)!
        updated_elites.sort(key=lambda item: item[6], reverse=True)
        self._tracked_elites = updated_elites[:4]
        elites_g: List[Tuple[float, float, float, float]] = [
            (ex, ey, evx, evy) for ex, ey, evx, evy, _, _, ph in self._tracked_elites if ph >= 4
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
        if tree_contours:
            cv2.drawContours(fg_ev_640, tree_contours, -1, 0, -1)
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
                sh_ax = (ax_prev + cam_dx_pre) * 0.93 + pcx * 0.07
                sh_ay = (ay_prev + cam_dy_pre) * 0.93 + pcy * 0.07
                updated_pods.append((sh_ax, sh_ay, t_now, min(60, cnt_prev + 1)))
            else:
                updated_pods.append((pcx, pcy, t_now, 1))
        for pi, (ax_p, ay_p, ot_p, cnt_p) in enumerate(self._tracked_pods):
            if pi not in used_pods and cnt_p >= 8 and (t_now - ot_p) <= 0.28:
                sh_px, sh_py = ax_p + cam_dx_pre, ay_p + cam_dy_pre
                if 4.0 <= sh_px <= W_GRID - 4.0 and 14.0 <= sh_py <= H_GRID - 12.0:
                    updated_pods.append((sh_px, sh_py, ot_p, cnt_p))
        self._tracked_pods = updated_pods[:24]
        eggs_g: List[Tuple[float, float]] = (
            [(px_e, py_e) for px_e, py_e, _, cnt_e in self._tracked_pods if cnt_e >= 12]
            if enemy_count <= 28
            else []
        )

        # Update camera-compensated `搜刮者` (Looter) tracker (requires >=2 frames confirmation, coasts 0.35s across white hit-flashes):
        cur_raw_looters: List[Tuple[float, float]] = raw_looters_g
        updated_looters: List[Tuple[float, float, float, int]] = []
        used_lt: set = set()
        for lcx, lcy in cur_raw_looters:
            best_li = -1
            best_ld = 16.0
            for li, (plx, ply, plt_s, pl_cnt) in enumerate(self._tracked_looters):
                if li in used_lt or (t_now - plt_s) > 0.38:
                    continue
                d_lt = math.hypot(lcx - (plx + cam_dx_pre), lcy - (ply + cam_dy_pre))
                if d_lt < best_ld:
                    best_ld = d_lt
                    best_li = li
            if best_li >= 0:
                used_lt.add(best_li)
                _, _, _, pl_cnt = self._tracked_looters[best_li]
                updated_looters.append((lcx, lcy, t_now, min(40, pl_cnt + 1)))
            else:
                updated_looters.append((lcx, lcy, t_now, 1))
        for li, (plx, ply, plt_s, pl_cnt) in enumerate(self._tracked_looters):
            if li not in used_lt and pl_cnt >= 2 and (t_now - plt_s) <= 0.32:
                sh_lx, sh_ly = plx + cam_dx_pre, ply + cam_dy_pre
                if 4.0 <= sh_lx <= W_GRID - 4.0 and 14.0 <= sh_ly <= H_GRID - 12.0:
                    updated_looters.append((sh_lx, sh_ly, plt_s, pl_cnt))
        self._tracked_looters = updated_looters[:8]
        looters_g: List[Tuple[float, float]] = (
            [(lx, ly) for lx, ly, _, lcnt in self._tracked_looters if lcnt >= 2]
            if enemy_count <= 20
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
        # Track `巨神怪` (Colossus) / Gargoyle 16-oval drifting ring (`R ~ 33.6g`, translates at ~45 g/s for 0.54s before
        # erupting 16 bullets strictly on its circumference; Iter58_W15 f=26485..26583 7-hit trash-compactor fix!):
        # While `t_rem > 0.07s`, the moving red warning ovals deal ZERO contact damage — unmask ONLY the verified ring
        # annulus from `aoe_ring_grid` so the player sprints clean across the harmless warning rim instead of getting pinned!
        colossus_ring_info = None
        if len(aoe_rings_g) >= 7:
            pts_cr = np.asarray(aoe_rings_g, dtype=np.float32)
            m_cr = len(pts_cr)
            best_inl = None
            best_n_inl = 0
            for step_cr in (max(1, m_cr // 3), max(1, m_cr // 4)):
                for s_cr in range(min(m_cr, 12)):
                    i1, i2, i3 = s_cr, (s_cr + step_cr) % m_cr, (s_cr + 2 * step_cr) % m_cr
                    if i1 == i2 or i2 == i3 or i1 == i3:
                        continue
                    x1_c, y1_c = float(pts_cr[i1, 0]), float(pts_cr[i1, 1])
                    x2_c, y2_c = float(pts_cr[i2, 0]), float(pts_cr[i2, 1])
                    x3_c, y3_c = float(pts_cr[i3, 0]), float(pts_cr[i3, 1])
                    d_det_c = 2.0 * (x1_c * (y2_c - y3_c) + x2_c * (y3_c - y1_c) + x3_c * (y1_c - y2_c))
                    if abs(d_det_c) < 1e-3:
                        continue
                    n1 = x1_c * x1_c + y1_c * y1_c
                    n2 = x2_c * x2_c + y2_c * y2_c
                    n3 = x3_c * x3_c + y3_c * y3_c
                    cx0 = (n1 * (y2_c - y3_c) + n2 * (y3_c - y1_c) + n3 * (y1_c - y2_c)) / d_det_c
                    cy0 = (n1 * (x3_c - x2_c) + n2 * (x1_c - x3_c) + n3 * (x2_c - x1_c)) / d_det_c
                    r0 = math.hypot(x1_c - cx0, y1_c - cy0)
                    if not (26.0 <= r0 <= 41.5):
                        continue
                    inl_m = np.abs(np.hypot(pts_cr[:, 0] - cx0, pts_cr[:, 1] - cy0) - r0) <= 2.8
                    n_inl_m = int(np.count_nonzero(inl_m))
                    if n_inl_m > best_n_inl:
                        best_n_inl = n_inl_m
                        best_inl = inl_m
            if best_inl is not None and best_n_inl >= 7:
                sub_cr = pts_cr[best_inl]
                a_mat = np.column_stack([2.0 * sub_cr[:, 0], 2.0 * sub_cr[:, 1], np.ones(len(sub_cr), dtype=np.float32)])
                b_vec = sub_cr[:, 0] ** 2 + sub_cr[:, 1] ** 2
                sol_cr, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
                cx_f, cy_f = float(sol_cr[0]), float(sol_cr[1])
                r_f = float(math.sqrt(max(1.0, float(sol_cr[2]) + cx_f * cx_f + cy_f * cy_f)))
                med_err = float(np.median(np.abs(np.hypot(sub_cr[:, 0] - cx_f, sub_cr[:, 1] - cy_f) - r_f)))
                octs_cr = (((np.arctan2(sub_cr[:, 1] - cy_f, sub_cr[:, 0] - cx_f) + math.pi) / (2.0 * math.pi) * 8.0).astype(np.int32)) % 8
                if 26.5 <= r_f <= 41.0 and med_err <= 1.8 and np.unique(octs_cr).size >= 4:
                    if self._colossus_ring is not None:
                        pcx_r, pcy_r, pvx_r, pvy_r, pr_r, pt0_r, plast_r = self._colossus_ring
                        dt_r = t_now - plast_r
                        sh_cx_r, sh_cy_r = pcx_r + cam_dx_pre, pcy_r + cam_dy_pre
                        pred_cx_r, pred_cy_r = sh_cx_r + pvx_r * dt_r, sh_cy_r + pvy_r * dt_r
                        if 0.005 <= dt_r <= 0.18 and math.hypot(cx_f - pred_cx_r, cy_f - pred_cy_r) <= 16.5:
                            ivx_r = (cx_f - sh_cx_r) / dt_r
                            ivy_r = (cy_f - sh_cy_r) / dt_r
                            ispd_r = math.hypot(ivx_r, ivy_r)
                            if ispd_r > 85.0:
                                ivx_r *= 85.0 / ispd_r
                                ivy_r *= 85.0 / ispd_r
                            if plast_r > pt0_r + 0.01:
                                nvx_r = 0.42 * pvx_r + 0.58 * ivx_r
                                nvy_r = 0.42 * pvy_r + 0.58 * ivy_r
                            else:
                                nvx_r, nvy_r = 0.78 * ivx_r, 0.78 * ivy_r
                            self._colossus_ring = (cx_f, cy_f, nvx_r, nvy_r, 0.5 * pr_r + 0.5 * r_f, pt0_r, t_now)
                        else:
                            self._colossus_ring = (cx_f, cy_f, 0.0, 0.0, r_f, t_now, t_now)
                    else:
                        self._colossus_ring = (cx_f, cy_f, 0.0, 0.0, r_f, t_now, t_now)
        if self._colossus_ring is not None and (t_now - self._colossus_ring[6]) <= 0.055:
            rcx_c, rcy_c, rvx_c, rvy_c, rrad_c, rt0_c, _ = self._colossus_ring
            t_age_c = max(0.0, t_now - rt0_c)
            t_rem_c = max(0.03, 0.54 - t_age_c)
            # Colossus's 16-oval ring decelerates/stops right before erupting (`Iter91_W12` f=20578..20627 fix:
            # 1.0x constant-velocity extrapolation overshot actual detonation by 7..10g); 0.72x matches true stop point,
            # and `ring_ann <= 11.5` clears tilted perspective oval chords so `sl` drops cleanly to 0 across the breakout rim!
            det_cx_c = rcx_c + rvx_c * t_rem_c * 0.72
            det_cy_c = rcy_c + rvy_c * t_rem_c * 0.72
            colossus_ring_info = (det_cx_c, det_cy_c, rrad_c, t_rem_c, rcx_c, rcy_c, rvx_c, rvy_c)
            if t_rem_c > 0.07:
                ring_ann = np.abs(np.hypot(self._xg320 - rcx_c, self._yg320 - rcy_c) - rrad_c) <= 11.5
                if np.any(aoe_ring_grid):
                    aoe_ring_grid[ring_ann] = 0
                self._prev_slash_beam = None
                # Also purge non-white-cored warning ovals on `ring_ann` that matched `_prev_projs` at ~45 g/s ring-drift speed
                # (`Iter91_W12` f=20582 fake `bd=1.9` bullet on left warning oval poisoning `W/NW` breakout & flipping `can_break_out`!):
                # Real enemy orbs ALWAYS contain a bright white/pale core (`V>=224, S<=75`), whereas pre-detonation ground ovals are pure red!
                ring_dirty = False
                if projs:
                    kept_projs = []
                    for p_it in projs:
                        gx_pr, gy_pr = p_it[0] * 0.5, p_it[1] * 0.5
                        if abs(math.hypot(gx_pr - rcx_c, gy_pr - rcy_c) - rrad_c) <= 8.5:
                            ipx_b, ipy_b = int(round(p_it[0])), int(round(p_it[1]))
                            sub_b = hsv[max(0, ipy_b - 4):min(H_WORK, ipy_b + 5), max(0, ipx_b - 4):min(W_WORK, ipx_b + 5)]
                            has_w_core = sub_b.size > 0 and bool(np.any((sub_b[:, :, 2] >= 224) & (sub_b[:, :, 1] <= 78)))
                            if not has_w_core:
                                ring_dirty = True
                                continue
                        kept_projs.append(p_it)
                    if ring_dirty:
                        projs = kept_projs
                if np.any(bullet_grid) and bool(np.any(bullet_grid[ring_ann] > 0)):
                    bullet_grid[ring_ann] = 0
                    ring_dirty = True
                # Defense-in-depth (`Iter75_W14` f=28006..28017 & `Iter91_W12` f=20578/20624..20626 fix):
                # When 3..5 Colossus warning ovals merge into a curved arch, `hull_tc` draws an inner convex-hull chord inside
                # `r = 18..22g` (`< rrad_c - 11.5`) onto `slash_beam_grid` & `bullet_grid`! Clear EVERY `slash_beam_grid`
                # connected component that touches `ring_ann` or sits inside `rrad_c + 12.5` (preserving all real `projs`!)
                # so a harmless warning arch NEVER leaves an inner chord laser wall blocking the outward sprint!
                if np.any(slash_beam_grid):
                    ring_disk = np.hypot(self._xg320 - rcx_c, self._yg320 - rcy_c) <= (rrad_c + 12.5)
                    if bool(np.any(slash_beam_grid[ring_disk] > 0)):
                        n_cc_sb, lbl_sb = cv2.connectedComponents(slash_beam_grid)
                        leaked_cc = np.zeros_like(slash_beam_grid)
                        for cid in range(1, n_cc_sb):
                            comp_m = (lbl_sb == cid)
                            if bool(np.any(comp_m & ring_disk)):
                                leaked_cc[comp_m] = 255
                        if np.any(leaked_cc):
                            leaked_dil = cv2.dilate(leaked_cc, self._k3, iterations=1)
                            slash_beam_grid[leaked_cc > 0] = 0
                            bullet_grid[leaked_dil > 0] = 0
                            slash_tele_count = max(0, int(cv2.connectedComponents(slash_beam_grid)[0]) - 1) if np.any(slash_beam_grid) else 0
                            ring_dirty = True
                if ring_dirty:
                    for bcx_p, bcy_p, bvx_p, bvy_p in projs:
                        gx_p, gy_p = int(bcx_p * 0.5), int(bcy_p * 0.5)
                        bsp_p = math.hypot(bvx_p, bvy_p)
                        if bsp_p >= 40.0:
                            rlen_p = min(20.0, bsp_p * 0.13)
                            cv2.circle(bullet_grid, (gx_p, gy_p), 6, 255, -1)
                            cv2.line(bullet_grid, (gx_p, gy_p), (int((bcx_p + (bvx_p / bsp_p) * rlen_p) * 0.5), int((bcy_p + (bvy_p / bsp_p) * rlen_p) * 0.5)), 255, 9)
                        else:
                            cv2.circle(bullet_grid, (gx_p, gy_p), 7, 255, -1)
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

        # 4. HUMAN-LIKE OFF-SCREEN SPATIAL WORLD MEMORY (`视野之外空间记忆缓存`: Coins, Trees & Hatching Eggs!)
        # Shifts remembered off-screen coordinates by ego-motion `(cam_dx_pre, cam_dy_pre)`, clamps against real visible
        # outer arena walls, and IMMEDIATELY clears/refreshes any region currently inside the visible unmasked viewport
        # (so picked-up coins & destroyed eggs self-clear with zero ghost chasing!).
        b_gx1, b_gy1, b_gx2, b_gy2 = bounds[0] * 0.5, bounds[1] * 0.5, bounds[2] * 0.5, bounds[3] * 0.5
        if dt < 0.40:
            mem_dx, mem_dy = cam_dx_pre, cam_dy_pre
            if (not cam_confident_pre) and 136.0 <= pgx_now <= 184.0 and 82.0 <= pgy_now <= 118.0:
                mem_dx = -self._last_cmd[0] * 72.0 * dt
                mem_dy = -self._last_cmd[1] * 72.0 * dt
        else:
            mem_dx, mem_dy = 0.0, 0.0

        # Bridge 1-frame pre-detonation laser blink on confirmed (>=3 consecutive frames) Slasher / Tentacle / Butcher red telegraphs
        # (`Iter87_W11` f=16770..16774 `sl=6` -> f=16775 `sl=0, bd0=49` 1-frame blink -> f=16776 `sl=6` -> f=16777 `-33%` hit fix!
        # Requires `_slash_streak >= 3` so single-frame W16 orb alignments like `f=29516` are NEVER extended!):
        if slash_tele_count > 0 and np.any(slash_beam_grid):
            self._slash_streak = getattr(self, "_slash_streak", 0) + 1
            if self._slash_streak >= 3:
                self._prev_slash_beam = slash_beam_grid.copy()
                self._prev_slash_cnt = int(slash_tele_count)
                self._prev_slash_t = float(t_now)
            # Align thin 1..2g CV red telegraph lines with `sim_env` physical cleaver-blade hurtbox half-width (`_k_oval7`, +3.0g)
            # once >=2 beams or confirmed streak>=2 (`Butcher` fan / `Slasher` cross) so crawling 3.8g parallel along a Butcher ray (`f=16742 SW`) is never marked safe!
            if slash_tele_count >= 2 or self._slash_streak >= 2:
                beam_hurtbox = cv2.dilate(slash_beam_grid, self._k_oval7, iterations=1)
                bullet_grid = cv2.bitwise_or(bullet_grid, beam_hurtbox)
                bullet_edt = cv2.distanceTransform(255 - bullet_grid, cv2.DIST_L2, 3)
        else:
            prev_sb = getattr(self, "_prev_slash_beam", None)
            if (
                prev_sb is not None
                and colossus_ring_info is None
                and 0.0 < (float(t_now) - getattr(self, "_prev_slash_t", -10.0)) <= 0.068
            ):
                sdx_b = int(round(mem_dx))
                sdy_b = int(round(mem_dy))
                shifted_sb = np.zeros_like(prev_sb)
                x_src0, x_src1 = max(0, -sdx_b), min(W_GRID, W_GRID - sdx_b)
                y_src0, y_src1 = max(0, -sdy_b), min(H_GRID, H_GRID - sdy_b)
                x_dst0, x_dst1 = max(0, sdx_b), min(W_GRID, W_GRID + sdx_b)
                y_dst0, y_dst1 = max(0, sdy_b), min(H_GRID, H_GRID + sdy_b)
                if x_src1 > x_src0 and y_src1 > y_src0:
                    shifted_sb[y_dst0:y_dst1, x_dst0:x_dst1] = prev_sb[y_src0:y_src1, x_src0:x_src1]
                if np.any(shifted_sb):
                    slash_beam_grid = shifted_sb
                    slash_tele_count = int(getattr(self, "_prev_slash_cnt", 1))
                    beam_hurtbox = cv2.dilate(shifted_sb, self._k_oval7, iterations=1)
                    bullet_grid = cv2.bitwise_or(bullet_grid, beam_hurtbox)
                    bullet_edt = cv2.distanceTransform(255 - bullet_grid, cv2.DIST_L2, 3)
            self._prev_slash_beam = None
            self._slash_streak = 0

        # Track 4 physical world arena walls `[wx1, wy1, wx2, wy2]` across camera scrolling:
        # At wave start (`ww == [None]*4`), player spawns at dead-center of Crash Zone (~510 x 316 planner grids = +-255 x +-158);
        # whenever ANY wall enters camera view, snap it pixel-exact AND anchor the opposite wall across the known arena span
        # (fixes Iter9_W11 t=703.2s knowing bottom wall y=180 -> knowing top wall y~18 BEFORE climbing into top-right corner!).
        ww = self._world_walls
        ws = self._wall_snapped
        if ww[0] is None and ww[1] is None and ww[2] is None and ww[3] is None:
            ww[0], ww[1], ww[2], ww[3] = pgx_now - 255.0, pgy_now - 158.0, pgx_now + 255.0, pgy_now + 158.0
        else:
            if ww[0] is not None:
                ww[0] += mem_dx
            if ww[1] is not None:
                ww[1] += mem_dy
            if ww[2] is not None:
                ww[2] += mem_dx
            if ww[3] is not None:
                ww[3] += mem_dy
        if b_gx1 >= 3.5:
            ww[0] = b_gx1
            ws[0] = True
            if not ws[2]:
                ww[2] = max(float(W_GRID + 2), b_gx1 + 510.0)
        elif ww[0] is not None:
            ww[0] = min(ww[0], -2.0)
        if b_gx2 <= float(W_GRID) - 3.5:
            ww[2] = b_gx2
            ws[2] = True
            if not ws[0]:
                ww[0] = min(-2.0, b_gx2 - 510.0)
        elif ww[2] is not None:
            ww[2] = max(ww[2], float(W_GRID + 2))
        if b_gy1 >= 14.5:
            ww[1] = b_gy1
            ws[1] = True
            if not ws[3]:
                ww[3] = max(190.0, b_gy1 + 316.0)
        elif ww[1] is not None:
            ww[1] = min(ww[1], 8.0)
        if b_gy2 <= 185.0:
            ww[3] = b_gy2
            ws[3] = True
            if not ws[1]:
                ww[1] = min(8.0, b_gy2 - 316.0)
        elif ww[3] is not None:
            ww[3] = max(ww[3], 190.0)
        world_bounds_grid = (
            ww[0] if ww[0] is not None else -220.0,
            ww[1] if ww[1] is not None else -150.0,
            ww[2] if ww[2] is not None else float(W_GRID + 220),
            ww[3] if ww[3] is not None else float(H_GRID + 150),
        )

        def _in_visible_clear_box(gx_m: float, gy_m: float) -> bool:
            if not (14.0 <= gx_m <= float(W_GRID - 14) and 25.0 <= gy_m <= 178.0):
                return False
            if gy_m < 48.0 and (gx_m < 62.0 or gx_m > 284.0):
                return False
            if toast_box is not None and gy_m >= toast_box[0] * 0.5 - 4.0 and gx_m >= toast_box[1] * 0.5 - 4.0:
                return False
            return True

        def _within_world_walls(gx_m: float, gy_m: float) -> bool:
            if not (-250.0 <= gx_m <= float(W_GRID + 250) and -175.0 <= gy_m <= float(H_GRID + 175)):
                return False
            if b_gx1 >= 3.5 and gx_m < b_gx1 + 2.5:
                return False
            if b_gx2 <= float(W_GRID) - 3.5 and gx_m > b_gx2 - 2.5:
                return False
            if b_gy1 >= 14.5 and gy_m < b_gy1 + 2.5:
                return False
            if b_gy2 <= 185.0 and gy_m > b_gy2 - 2.5:
                return False
            return True

        # Shift & retain strictly OFF-SCREEN coin clusters (TTL 26s), trees (TTL 26s), and confirmed stationary eggs (TTL 10.5s):
        next_mem_coins: List[List[float]] = []
        for mx, my, mw, mt in self._mem_coins:
            nx_m, ny_m = mx + mem_dx, my + mem_dy
            if (t_now - mt) <= 26.0 and _within_world_walls(nx_m, ny_m) and (not _in_visible_clear_box(nx_m, ny_m)):
                next_mem_coins.append([nx_m, ny_m, mw, mt])
        # Bin currently visible coins into compact 16x16-grid clusters so memory updates stay O(1) (<0.05ms):
        vis_bins: Dict[Tuple[int, int], List[float]] = {}
        for cx, cy in coins:
            cgx, cgy = cx * 0.5, cy * 0.5
            bk = (int(cgx) // 16, int(cgy) // 16)
            slot = vis_bins.get(bk)
            if slot is None:
                vis_bins[bk] = [cgx, cgy, 1.0]
            else:
                slot[0] += cgx
                slot[1] += cgy
                slot[2] += 1.0
        for sx_b, sy_b, cnt_b in vis_bins.values():
            next_mem_coins.append([sx_b / cnt_b, sy_b / cnt_b, min(18.0, cnt_b), t_now])
        self._mem_coins = next_mem_coins[-72:]

        next_mem_trees: List[List[float]] = []
        for tx_m, ty_m, mt_t in self._mem_trees:
            nx_t, ny_t = tx_m + mem_dx, ty_m + mem_dy
            if (t_now - mt_t) <= 38.0 and _within_world_walls(nx_t, ny_t) and (not _in_visible_clear_box(nx_t, ny_t)):
                next_mem_trees.append([nx_t, ny_t, mt_t])
        for tx, ty in trees:
            tgx_c, tgy_c = tx * 0.5, ty * 0.5
            if not any(math.hypot(tgx_c - ox_t, tgy_c - oy_t) < 9.0 for ox_t, oy_t, _ in next_mem_trees):
                next_mem_trees.append([tgx_c, tgy_c, t_now])
        self._mem_trees = next_mem_trees[-24:]

        # Persistent Full-Wave Spatial Memory of Un-Eaten Green Healing Fruits (`未吃果子全图记忆缓存`, TTL 58s = full wave!):
        # Brotato fruits NEVER despawn during a wave! Only clear a remembered fruit when:
        #   1) Player walks within pickup radius (`<= 13.5` grids -> eaten!), OR
        #   2) Camera scrolls back over `_in_visible_clear_box` (re-inserted below if still on ground, or gone if eaten!).
        next_mem_fruits: List[List[float]] = []
        for fx_m, fy_m, mt_f in self._mem_fruits:
            nx_f, ny_f = fx_m + mem_dx, fy_m + mem_dy
            if (
                (t_now - mt_f) <= 58.0
                and _within_world_walls(nx_f, ny_f)
                and math.hypot(nx_f - pgx_now, ny_f - pgy_now) > 13.5
                and (not _in_visible_clear_box(nx_f, ny_f))
            ):
                next_mem_fruits.append([nx_f, ny_f, mt_f])
        for fx_v, fy_v in fruits:
            fgx_v, fgy_v = fx_v * 0.5, fy_v * 0.5
            if math.hypot(fgx_v - pgx_now, fgy_v - pgy_now) > 4.5 and not any(
                math.hypot(fgx_v - ox_f, fgy_v - oy_f) < 9.0 for ox_f, oy_f, _ in next_mem_fruits
            ):
                next_mem_fruits.append([fgx_v, fgy_v, t_now])
        self._mem_fruits = next_mem_fruits[-28:]

        offscreen_fruits_g: List[Tuple[float, float]] = [
            (fx_m, fy_m)
            for fx_m, fy_m, _ in self._mem_fruits
            if (fx_m < 10.0 or fx_m > float(W_GRID - 10) or fy_m < 20.0 or fy_m > 181.0)
            and math.hypot(fx_m - pgx_now, fy_m - pgy_now) <= 310.0
        ]
        offscreen_trees_g: List[Tuple[float, float]] = [
            (tx_m, ty_m)
            for tx_m, ty_m, _ in self._mem_trees
            if (tx_m < 10.0 or tx_m > float(W_GRID - 10) or ty_m < 20.0 or ty_m > 181.0)
            and math.hypot(tx_m - pgx_now, ty_m - pgy_now) <= 280.0
        ]

        next_mem_eggs: List[List[float]] = []
        for ex_m, ey_m, mt_e in self._mem_eggs:
            nx_e, ny_e = ex_m + mem_dx, ey_m + mem_dy
            if (t_now - mt_e) <= 10.5 and _within_world_walls(nx_e, ny_e) and (not _in_visible_clear_box(nx_e, ny_e)):
                next_mem_eggs.append([nx_e, ny_e, mt_e])
        for egx, egy in eggs_g:
            next_mem_eggs.append([egx, egy, t_now])
        self._mem_eggs = next_mem_eggs[-12:]

        offscreen_eggs_g: List[Tuple[float, float]] = [
            (ex_m, ey_m)
            for ex_m, ey_m, _ in self._mem_eggs
            if (ex_m < 10.0 or ex_m > float(W_GRID - 10) or ey_m < 20.0 or ey_m > 181.0)
            and math.hypot(ex_m - pgx_now, ey_m - pgy_now) <= 220.0
        ]

        # 5. SAFE GOLD, HEALING FRUIT, TREE & OFF-SCREEN MEMORY REWARD LANDSCAPE (density- & HP-adaptive!)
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

        # Project remembered off-screen coin piles & unkilled loot trees onto the viewport rim + compute richest off-screen focus:
        off_nodes: List[Tuple[float, float, float]] = []
        total_off_val = 0.0
        for mx, my, mw, mt in self._mem_coins:
            if mx < 8.0 or mx > float(W_GRID - 8) or my < 18.0 or my > 182.0:
                age_f = max(0.35, 1.0 - 0.45 * ((t_now - mt) / 26.0))
                w_eff = mw * age_f
                off_nodes.append((mx, my, w_eff))
                total_off_val += w_eff
        for tx_m, ty_m, mt_t in self._mem_trees:
            if tx_m < 8.0 or tx_m > float(W_GRID - 8) or ty_m < 18.0 or ty_m > 182.0:
                off_nodes.append((tx_m, ty_m, 2.4))
                total_off_val += 2.4

        offscreen_coin_focus_g: Optional[Tuple[float, float, float]] = None
        if off_nodes:
            best_f_val = 0.0
            for i_o, (ox1, oy1, _) in enumerate(off_nodes):
                d_o = math.hypot(ox1 - pgx_now, oy1 - pgy_now)
                if d_o < 24.0 or d_o > 245.0:
                    continue
                # Project onto viewport rim [8..311, 18..181] for far_field gradient attraction:
                rx_v, ry_v = ox1 - pgx_now, oy1 - pgy_now
                scale_r = 1.0
                if rx_v < 0 and pgx_now + rx_v < 8.0:
                    scale_r = min(scale_r, (pgx_now - 8.0) / max(1.0, -rx_v))
                elif rx_v > 0 and pgx_now + rx_v > float(W_GRID - 9):
                    scale_r = min(scale_r, (float(W_GRID - 9) - pgx_now) / max(1.0, rx_v))
                if ry_v < 0 and pgy_now + ry_v < 18.0:
                    scale_r = min(scale_r, (pgy_now - 18.0) / max(1.0, -ry_v))
                elif ry_v > 0 and pgy_now + ry_v > 181.0:
                    scale_r = min(scale_r, (181.0 - pgy_now) / max(1.0, ry_v))
                rim_x = min(W_GRID - 1, max(0, int(round(pgx_now + rx_v * scale_r))))
                rim_y = min(H_GRID - 1, max(0, int(round(pgy_now + ry_v * scale_r))))
                if enemy_edt[rim_y, rim_x] > 16.0 and bullet_edt[rim_y, rim_x] > 12.0:
                    reward_raw[rim_y, rim_x] += min(7.5, off_nodes[i_o][2] * 0.65) * coin_w

                # Score 56-grid neighborhood cluster value penalized gently by travel distance:
                c_sum_w = 0.0
                c_wx = 0.0
                c_wy = 0.0
                for ox2, oy2, ow2 in off_nodes:
                    if math.hypot(ox1 - ox2, oy1 - oy2) <= 56.0:
                        c_sum_w += ow2
                        c_wx += ox2 * ow2
                        c_wy += oy2 * ow2
                eff_rank = c_sum_w - 0.022 * d_o
                if c_sum_w >= 4.0 and eff_rank > best_f_val:
                    best_f_val = eff_rank
                    offscreen_coin_focus_g = (c_wx / c_sum_w, c_wy / c_sum_w, round(c_sum_w, 1))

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
            "world_bounds_grid": world_bounds_grid,
            "enemy_edt": enemy_edt,
            "bullet_edt": bullet_edt,
            "aoe_edt": aoe_edt,
            "spawn_edt": spawn_edt,
            "enemy_occ": enemy_occ,
            "bullet_grid": bullet_grid,
            "aoe_ring_grid": aoe_ring_grid,
            "aoe_rings_g": aoe_rings_g,
            "colossus_ring": colossus_ring_info,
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
            "looters_g": looters_g,
            "tornado_cands_g": tornado_cands_g,
            "offscreen_eggs_g": offscreen_eggs_g,
            "offscreen_fruits_g": offscreen_fruits_g,
            "offscreen_trees_g": offscreen_trees_g,
            "offscreen_coin_focus_g": offscreen_coin_focus_g,
            "mem_stats": (len(off_nodes), round(total_off_val, 1), len(offscreen_eggs_g), len(offscreen_fruits_g)),
            "nearest_mob_g": nearest_mob_g,
            "enemy_count": enemy_count,
            "tracked_mobs_g": self._tracked_mobs,
            "hsv_s_grid": cv2.resize(hsv[:, :, 1], (W_GRID, H_GRID), interpolation=cv2.INTER_NEAREST),
            "colored_mob_grid": cv2.resize(
                cv2.bitwise_or(vivid_purple_640, cv2.bitwise_or(sat_leaf_640, green_pixels)),
                (W_GRID, H_GRID),
                interpolation=cv2.INTER_NEAREST,
            ),
        }

