"""Pure visual movement planning on 320 x 200 distance fields.

The 80 x 50 value field estimates the space available around obstacles.
Local reactions compare nine actions over 0.24 s. A short route search
can rerank them, but either search can still end inside a closing pocket.
On waves 11 and 12 a visible corner can activate a 1.44 s exit search.
Early waves can use a safe detour to collect nearby materials.
"""
import math
from typing import Any, Dict, List, Tuple
import cv2
from cv_bot import carbon_routes as routes
from cv_bot import carbon_collect, carbon_breakout, carbon_sweep
import numpy as np

from cv_bot.carbon_vision import H_GRID, W_GRID

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
W_MDP = 80
H_MDP = 50

# Precompute coordinate grids on 80x50 (mapped to 320x200 coords: x*4+2, y*4+2)
_XS_MDP, _YS_MDP = np.meshgrid(
    np.arange(W_MDP, dtype=np.float32) * 4.0 + 2.0,
    np.arange(H_MDP, dtype=np.float32) * 4.0 + 2.0,
)

_DIRS_8: List[Tuple[float, float, str]] = [
    (1.0, 0.0, "D"),
    (_INV_SQRT2, _INV_SQRT2, "SD"),
    (0.0, 1.0, "S"),
    (-_INV_SQRT2, _INV_SQRT2, "SA"),
    (-1.0, 0.0, "A"),
    (-_INV_SQRT2, -_INV_SQRT2, "WA"),
    (0.0, -1.0, "W"),
    (_INV_SQRT2, -_INV_SQRT2, "WD"),
]


# 14x12 grayscale descriptor from our #33 capture, bandage and eye region.
_PUR = np.frombuffer(bytes.fromhex("43434335230704081d36403f41454632133867646166542625433d4f2a884d7d514e5252545c3820314f39be843554484e3c314b2e841c36266fa97b4b463607301d7fb064253c2b05131a0808182c8fb1995321933229482a03043d574e3a0f2e0ea6b9995e5a5029011d0c06382485100a363a1810051519080534979c3e2737312922354c516ca295753c75a35d5a23210c15070202081b391a0b25150b371523202a2f2f2b26"), np.uint8).reshape(12,14)
_PUR_TEMPLATES = (_PUR, cv2.flip(_PUR,1))

def _pursuers(owner, p, now):
    # Keep observations in camera-compensated grid coordinates. Never extrapolate
    # through a stall, and never let a prediction refresh its own expiry time.
    if owner._wave not in (11,12,17,19) or "_pur_view" not in p:
        return []
    gray,cx,cy = p["_pur_view"]
    px,py = p["player_grid"]
    dt = now-getattr(owner,"_pur_time",-10.)
    prev = getattr(owner,"_pur_tracks",[]) if 0 < dt <= .16 else []
    owner._pur_time = now
    prev = [(x+cx,y+cy,s,n,t) for x,y,s,n,t in prev if now-t <= (.175 if n >= 2 else .105)]
    tracks = []
    # At 17-24 FPS one missed scan used to erase a confirmed track.
    # Keep a short association window and scan each new low-rate frame.
    if not prev or dt >= .038 or now-getattr(owner,"_pur_scan",-10.) >= .047:
        owner._pur_scan = now
        x0,y0 = max(0,int(px)-102),max(0,int(py)-102)
        roi = cv2.resize(gray[2*y0:2*(int(py)+102),2*x0:2*(int(px)+102)],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        m = np.maximum(*[cv2.matchTemplate(roi,k,cv2.TM_CCOEFF_NORMED) for k in _PUR_TEMPLATES])
        for _ in range(8):
            _,score,_,(i,j) = cv2.minMaxLoc(m)
            if score < .48:
                break
            m[max(0,j-7):j+8,max(0,i-7):i+8] = 0
            x,y = x0+i+7,y0+j+8
            r = math.hypot(x-px,y-py)
            if not 9 < r <= 96:
                continue
            best = min(prev,key=lambda a:math.hypot(a[0]-x,a[1]-y),default=None)
            # Accept a partially occluded bandage only near a known track.
            # A weak observation cannot start a track or promote an unconfirmed one.
            if score < .59:
                if not best or best[3] < 2:
                    continue
                delta = (now-best[4])*best[2] / max(1.,math.hypot(best[0]-px,best[1]-py))
                if math.hypot(best[0]+delta*(px-best[0])-x,best[1]+delta*(py-best[1])-y)>5:
                    continue
            s,n = 44.,(2 if score >= .73 else 1)
            if best and math.hypot(best[0]-x,best[1]-y) <= 5+115*(now-best[4]):
                prev.remove(best)
                ox,oy,old,n,t = best
                radial = (math.hypot(ox-px,oy-py)-r)/max(.02,now-t)
                s = .6*old+.4*min(110.,max(24.,radial))
                n += 1
            tracks.append((x,y,s,n,now))
    tracks.extend(prev)
    owner._pur_tracks = tracks[:12]
    out = []
    for x,y,s,n,t in owner._pur_tracks:
        r = math.hypot(x-px,y-py)
        if n >= 2 and 14 < r <= 96 and now-t <= .105:
            factor = 1-s*(now-t)/r
            out.append(((x-px)*factor,(y-py)*factor,s))
    return sorted(out,key=lambda a:math.hypot(*a[:2])/a[2])[:3]

def _pursuit_cost(threats, vx, vy, lag, limits):
    # Re-aim every 100 ms, allowing for one speed step. Stop at first contact.
    xmin,xmax,ymin,ymax = limits
    worst = 0.
    for x,y,s in threats:
        for k in range(1,9):
            t = .1*k-lag
            rx = x-min(xmax,max(xmin,vx*t))
            ry = y-min(ymax,max(ymin,vy*t))
            r = math.hypot(rx,ry)
            step = .1*(s+8 if k>=4 else s)
            gap = r-step
            worst = max(worst, min(1.,(26-gap)/13)*(1.1-.1*k))
            if gap <= 13:
                break
            x -= step*rx/r
            y -= step*ry/r
    return worst


class CarbonPlanner:
    def __init__(self) -> None:
        self._last_dir = (0.0, 0.0)
        self._last_charge = -10.
        self._dash_history = ()
        self.coasted_dashes = ()
        self._wave = 1
        self._stats: Dict[str, int] = {}
        self._weapons_owned = 6
        self._orbit_sign = 1.0
        self._prev_hp_ratio = 1.0
        self._close_contact = None
        self._exit_goal = None
        self.breakout_decision = None
        self.collect_decision = None
        self._collect_clear_since = None
        self._material_goal = None
        self._last_t = -1.0
        self._iframe_until_t = -1.0
        self.last_boss_status = ""

    def reset(self) -> None:
        self._last_dir = (0.0, 0.0)
        self._last_charge = -10.
        self._dash_history = ()
        self.coasted_dashes = ()
        self._orbit_sign = 1.0
        self._prev_hp_ratio = 1.0
        self._close_contact = None
        self._exit_goal = None
        self.breakout_decision = None
        self.collect_decision = None
        self._collect_clear_since = None
        self._material_goal = None
        self._last_t = -1.0
        self._iframe_until_t = -1.0
        self.last_boss_status = ""

    def set_combat_context(self, wave: int, stats: Dict[str, int], weapons_owned: int = 6) -> None:
        self._wave = max(1, int(wave))
        self._stats = dict(stats or {})
        self._weapons_owned = max(1, int(weapons_owned))

    def _estimate_front_ttk(self, percept: Dict[str, Any]) -> Tuple[float, float]:
        """Real-time Slingshot primary-target DPS & nearest-blocker TTK estimation (seconds)."""
        w_cnt = max(1, min(6, self._weapons_owned))
        ranged = float(self._stats.get("远程伤害", 0)) if self._stats else 0.0
        pct_dmg = float(self._stats.get("伤害", 0)) if self._stats else 0.0
        atk_spd = float(self._stats.get("攻击速度", 0)) if self._stats else 0.0
        crit_pct = max(0.0, min(100.0, float(self._stats.get("暴击率", 3)) if self._stats else 3.0))
        base_d = 10.5 if self._wave <= 3 else (13.0 if self._wave <= 8 else (16.0 if self._wave <= 13 else 18.5))
        hit_dmg = max(1.0, (base_d + 0.80 * ranged) * max(0.25, 1.0 + 0.01 * pct_dmg))
        exp_hit = hit_dmg * (1.0 + 0.01 * crit_pct)  # Slingshot 2.0x crit multiplier
        cd = 1.04 / max(0.35, 1.0 + 0.01 * atk_spd)
        enemy_cnt = int(percept.get("enemy_count", 0))
        bounce_focus = 1.20 if enemy_cnt >= 3 else 1.0
        front_dps = (w_cnt * exp_hit / cd) * bounce_focus

        nm = percept.get("nearest_mob_g")
        mob_area = float(nm[2]) if nm is not None else 180.0
        size_mult = 1.0 if mob_area <= 215.0 else (2.15 if mob_area <= 360.0 else 4.5)
        est_hp = (4.0 + 3.2 * (self._wave - 1)) * (1.0 + 0.08 * max(0, self._wave - 6)) * 1.35 * size_mult
        return est_hp / max(1.0, front_dps), front_dps

    def _assess_boss_mode(self, percept: Dict[str, Any]) -> Dict[str, Any]:
        """Classify active Elite/Boss archetype & evaluate build readiness -> evasive_kite vs aggressive_kill!"""
        max_el = 2 if self._wave >= 20 else 1
        elites_g: List[Tuple[float, float, float, float]] = list(percept.get("elites_g", ()))[:max_el]
        aoe_rings_g: List[Tuple[float, float]] = list(percept.get("aoe_rings_g", ()))
        slash_cnt = int(percept.get("slash_tele_count", 0))
        projs = percept.get("projs", ())
        hp_ratio = float(percept.get("hp_ratio", 1.0))
        wave = self._wave
        stats = self._stats

        # Ring-cage check (Crocodile / Gargoyle 10..19-oval ring trap around player, w11_ring_280 & w11_110_dbg_136/216.png!):
        # Keep ring_cage active all the way out to `r_rad + 24.0` (48px outside the erupting rim!) so the player NEVER
        # stops right on the magenta ring perimeter or walks tangentially along the landmines right as they erupt!
        pgx, pgy = percept["player_grid"]
        near_rings = [(rx, ry) for rx, ry in aoe_rings_g if math.hypot(rx - pgx, ry - pgy) <= 108.0]
        ring_cage = None
        if len(near_rings) >= 5:
            rcx = sum(p[0] for p in near_rings) / len(near_rings)
            rcy = sum(p[1] for p in near_rings) / len(near_rings)
            r_rad = max(24.0, sum(math.hypot(p[0] - rcx, p[1] - rcy) for p in near_rings) / len(near_rings))
            d_player_rc = math.hypot(pgx - rcx, pgy - rcy)
            if d_player_rc <= r_rad + 24.0:
                ring_cage = (rcx, rcy, r_rad)

        has_boss = len(elites_g) > 0 or (wave == 20 and int(percept.get("enemy_count", 0)) > 0) or (ring_cage is not None)
        if not has_boss:
            self.last_boss_status = ""
            return {"active": False, "evasive": False, "archetype": "", "standoff": 0.0, "ring_cage": ring_cage}

        max_el_spd = max((math.hypot(evx, evy) for _, _, evx, evy in elites_g), default=0.0)
        if ring_cage is not None or len(near_rings) >= 4 or max_el_spd >= 82.0:
            archetype = "鳄鱼/犀牛(红圈突进)"
        elif slash_cnt >= 2:
            archetype = "屠夫/母体(斩击召唤)"
        elif wave == 20 or len(projs) >= 5:
            archetype = "双首领/僧侣(弹幕)" if wave == 20 else "僧侣/捕食者(弹幕)"
        else:
            archetype = "精英首领"

        # Quantitative Build-Development Readiness Assessment (发育评估):
        # If stats were provided by runner, check single-target DPS & Nightmare tank/sustain benchmarks;
        # when under-developed (or Wave 20 Double Boss / HP < 65% / Phase-2 ring/bullet frenzy), switch to
        # pure EVASIVE PERIMETER KITING ("避战大圈绕Boss放风筝") — surviving the timer wins 100% of Brotato waves!
        if stats:
            ranged = stats.get("远程伤害", 0)
            pct_dmg = stats.get("伤害", 0)
            atk_spd = stats.get("攻击速度", 0)
            armor = stats.get("护甲", 0)
            regen = stats.get("生命再生", 0)
            lifesteal = stats.get("生命窃取", 0)
            speed_pct = stats.get("速度", 10)
            dps_power = max(4.0, 10.0 + ranged * 0.88) * max(0.5, 1.0 + 0.01 * pct_dmg) * max(0.5, 1.0 + 0.01 * atk_spd)
            dps_ready = dps_power >= (14.5 + wave * 2.55)
            def_ready = (
                armor >= (7 if wave <= 12 else (10 if wave <= 16 else 13))
                and (regen + lifesteal * 1.35) >= (13.0 if wave <= 12 else 19.0)
                and speed_pct >= 14
            )
            under_developed = (not dps_ready) or (not def_ready)
        else:
            under_developed = True

        evasive = (
            wave == 20
            or under_developed
            or hp_ratio < 0.65
            or ring_cage is not None
            or len(projs) >= 6
        )
        standoff = 138.0 if evasive else 94.0
        mode_lbl = "避战大圈风筝" if evasive else "拉扯集火夺箱"
        self.last_boss_status = f"🎯{archetype}->{mode_lbl}"
        return {
            "active": True,
            "evasive": evasive,
            "archetype": archetype,
            "standoff": standoff,
            "ring_cage": ring_cage,
            "max_el": max_el,
        }

    @staticmethod
    def _solve_global_mdp(percept: Dict[str, Any], boss_info: Dict[str, Any] = None, low_dps_kite: bool = False) -> np.ndarray:
        """Compute 72-step global 8-neighbor MDP navigation value map on 80x50 grid (~1.4ms)."""
        boss_info = boss_info or {"active": False, "evasive": False, "standoff": 0.0, "ring_cage": None}
        min_x, min_y, max_x, max_y = percept["bounds_grid"]
        ax, ay = percept["anchor_grid"]

        # Downsample EDTs: use INTER_AREA for enemy_edt so 4x4 min-pooling NEVER pinches shut 36..48px flank escape
        # corridors along arena walls (w11_dbg_286/331.png F331 v_mdp=7.1 -> 340+ fix!), while keeping conservative min for bullets!
        e_edt_4 = cv2.resize(percept["enemy_edt"], (W_MDP, H_MDP), interpolation=cv2.INTER_AREA)
        b_edt_4 = percept["bullet_edt"].reshape(H_MDP, 4, W_MDP, 4).min(axis=(1, 3))
        aoe_src = percept.get("aoe_edt")
        aoe_edt_4 = (
            cv2.resize(aoe_src, (W_MDP, H_MDP), interpolation=cv2.INTER_AREA)
            if aoe_src is not None
            else np.full((H_MDP, W_MDP), 999.0, dtype=np.float32)
        )
        s_edt_4 = cv2.resize(percept["spawn_edt"], (W_MDP, H_MDP), interpolation=cv2.INTER_AREA)
        rew_4 = cv2.resize(percept["reward_field"], (W_MDP, H_MDP), interpolation=cv2.INTER_LINEAR)

        # 1. Wall-Bounded True Arena Open-Space Reward + World-Interior Anchor:
        #    CRITICAL GEOMETRIC LAW (a12_w4_0.png): Raw e_edt_4 measures distance ONLY to enemies, NOT to solid walls!
        #    Without bounding open-space reward by visible outer wall clearance, a dead-end 90-degree corner achieves
        #    e_edt_4 = 64 (+736 max reward!) whenever a monster pack approaches from center, luring the player into the corner!
        #    Bounding true_open_4 by (w_dist_x + 15, w_dist_y + 15) eliminates 100% of dead-end corner lures!
        pgx, pgy = percept["player_grid"]
        eff_max_y = min(max_y, 181.0) if pgy > 114.0 else max_y
        left_vis = ((min_x >= 2.5) or (pgx < 152.0)) and not (pgx > 168.0)
        right_vis = ((max_x <= W_GRID - 2.5) or (pgx > 168.0)) and not (pgx < 152.0)
        top_vis = ((min_y >= 13.0) or (pgy < 92.0)) and not (pgy > 108.0)
        bot_vis = ((eff_max_y <= 186.5) or (pgy > 108.0)) and not (pgy < 92.0)

        w_dist_x = np.full_like(_XS_MDP, 999.0)
        w_dist_y = np.full_like(_YS_MDP, 999.0)
        if left_vis:
            w_dist_x = np.minimum(w_dist_x, np.maximum(0.0, _XS_MDP - min_x))
        if right_vis:
            w_dist_x = np.minimum(w_dist_x, np.maximum(0.0, max_x - _XS_MDP))
        if top_vis:
            w_dist_y = np.minimum(w_dist_y, np.maximum(0.0, _YS_MDP - min_y))
        if bot_vis:
            w_dist_y = np.minimum(w_dist_y, np.maximum(0.0, eff_max_y - 3.5 - _YS_MDP))

        min_w_dist = np.minimum(w_dist_x, w_dist_y)
        true_open_4 = np.minimum(
            np.minimum(e_edt_4, 64.0),
            min_w_dist,
        )
        dist_anchor = np.hypot(_XS_MDP - ax, _YS_MDP - ay)

        enemy_cnt = int(percept.get("enemy_count", 0))
        slash_cnt = int(percept.get("slash_tele_count", 0))
        hp_now = float(percept.get("hp_ratio", 1.0))
        # Keep 1-wall flank highways (`30..36` grid from a single wall) wide open for outer-perimeter kiting around Brute packs (w8_v146 F677..F685!),
        # while enforcing STRONG 2-wall 90-deg dead-end corner repulsion (`74 x 66` at `0.38..0.52`: 0 on 1-wall highways, u=0 inside 48x44 corner traps, w7_v149 F317..F340 fix!)
        wall_zone = (36.0 if enemy_cnt >= 16 else (33.0 if enemy_cnt >= 11 else 30.0)) + (2.0 if low_dps_kite else 0.0)
        wx_pen = np.maximum(0.0, wall_zone - w_dist_x)
        wy_pen = np.maximum(0.0, wall_zone - w_dist_y)
        wall_pen = wx_pen + wy_pen
        cx_pen = np.maximum(0.0, 78.0 - w_dist_x)
        cy_pen = np.maximum(0.0, 70.0 - w_dist_y)
        corner_w_mdp = 0.58 if slash_cnt >= 1 else 0.44

        # Opposite-Hemisphere Multi-Pack & Wall-vs-Horde Pincer Repulsion (w8_v146 F677..F689 + w8_v150 F368..F380 left-wall sandwich fix!):
        # Penalize both (Monster Pack <-> Monster Pack) saddle points AND (Solid Outer Wall <-> Approaching Monster Line) sandwiches,
        # while keeping 1-wall open flanks (Wall on 1 side, ZERO monsters on opposite side -> wall * 0 == 0!) 100% penalty-free!
        e_pres_4 = cv2.GaussianBlur((e_edt_4 <= 5.0).astype(np.float32), (17, 17), 4.2)
        w_bar_l = cv2.GaussianBlur((w_dist_x <= 12.0).astype(np.float32), (13, 13), 3.2)
        w_bar_t = cv2.GaussianBlur((w_dist_y <= 12.0).astype(np.float32), (13, 13), 3.2)
        dens_w = np.zeros_like(e_pres_4)
        dens_e = np.zeros_like(e_pres_4)
        dens_n = np.zeros_like(e_pres_4)
        dens_s = np.zeros_like(e_pres_4)
        dens_w[:, 8:] = e_pres_4[:, :-8]
        dens_e[:, :-8] = e_pres_4[:, 8:]
        dens_n[7:, :] = e_pres_4[:-7, :]
        dens_s[:-7, :] = e_pres_4[7:, :]
        wall_w = np.zeros_like(w_bar_l)
        wall_e = np.zeros_like(w_bar_l)
        wall_n = np.zeros_like(w_bar_t)
        wall_s = np.zeros_like(w_bar_t)
        wall_w[:, 6:] = w_bar_l[:, :-6]
        wall_e[:, :-6] = w_bar_l[:, 6:]
        wall_n[5:, :] = w_bar_t[:-5, :]
        wall_s[:-5, :] = w_bar_t[5:, :]
        dens_nw = np.zeros_like(e_pres_4)
        dens_se = np.zeros_like(e_pres_4)
        dens_ne = np.zeros_like(e_pres_4)
        dens_sw = np.zeros_like(e_pres_4)
        dens_nw[6:, 6:] = e_pres_4[:-6, :-6]
        dens_se[:-6, :-6] = e_pres_4[6:, 6:]
        dens_ne[6:, :-6] = e_pres_4[:-6, 6:]
        dens_sw[:-6, 6:] = e_pres_4[6:, :-6]
        ew_pincer = np.sqrt(np.maximum(dens_w * dens_e, 0.78 * np.maximum(wall_w * dens_e, dens_w * wall_e)))
        ns_pincer = np.sqrt(np.maximum(dens_n * dens_s, 0.78 * np.maximum(wall_n * dens_s, dens_n * wall_s)))
        pincer_4 = np.clip(
            (
                ew_pincer
                + ns_pincer
                + 0.75 * (np.sqrt(dens_nw * dens_se) + np.sqrt(dens_ne * dens_sw))
            ) * 265.0,
            0.0,
            84.0,
        )

        # 2. C^1-Smooth Pedestal-Free Strictly-Monotonic Positivity Map (b1_w11_2.png + b4_d_0.png + w11_113_dbg_581.png):
        eff_e_edt_4 = np.minimum(e_edt_4, np.maximum(10.5, min_w_dist))
        d_player_4 = np.hypot(_XS_MDP - pgx, _YS_MDP - pgy)
        close_shrink = np.where((min_w_dist < 40.0) & (d_player_4 > 15.0) & (d_player_4 < 94.0), 4.2, 1.5)
        e_future_raw_4 = np.maximum(0.0, e_edt_4 - close_shrink)
        eff_future_e_4 = np.minimum(e_future_raw_4, np.maximum(10.5, min_w_dist))

        # NEVER let coins/fruits inside or adjacent to monster packs (`e_edt_4 < 26`) outscore wide-open monster-free arena (`w8_v143 F284..F298` fix!):
        loot_mult = 0.14 if (boss_info.get("evasive") and hp_now >= 0.72) else (0.38 if (enemy_cnt >= 16 or hp_now < 0.45) else 0.75)
        safe_loot_4 = np.where(
            (e_edt_4 >= 27.0) & (b_edt_4 >= 16.0),
            np.clip(rew_4 * 0.16 * loot_mult, 0.0, 24.0),
            0.0,
        )
        # Never pull toward arena center (`anchor_grid`) when monsters occupy the center or when kiting 7+ enemies!
        ax_m = min(W_MDP - 1, max(0, int(round(ax / 4.0))))
        ay_m = min(H_MDP - 1, max(0, int(round(ay / 4.0))))
        center_crowded = float(e_edt_4[ay_m, ax_m]) < 28.0
        perimeter_kite = bool(boss_info.get("evasive")) or center_crowded or (enemy_cnt >= (7 if low_dps_kite else 8))
        anchor_pull = (
            np.maximum(0.0, np.abs(dist_anchor - 62.0) - 24.0) * 0.34
            if perimeter_kite
            else dist_anchor * 0.45
        )
        aoe_w_mdp = 0.65 if (boss_info.get("ring_cage") is not None) else 1.85
        u = (
            true_open_4 * 2.55
            - anchor_pull
            + safe_loot_4
            - pincer_4
            - (wall_pen * 1.10 + (wall_pen ** 2) * 0.030 + (cx_pen * cy_pen) * corner_w_mdp)
            - np.maximum(0.0, 24.0 - eff_e_edt_4) * 1.85
            - np.maximum(0.0, 22.0 - eff_future_e_4) * 0.95
            - np.maximum(0.0, 15.0 - b_edt_4) * 3.6
            - np.maximum(0.0, 10.0 - aoe_edt_4) * aoe_w_mdp
            - np.maximum(0.0, 14.0 - s_edt_4) * 2.2
            + 18.0
        )
        # Stationary Hatching Slasher Egg (`卵 -> 斩击者`) Bomb Repulsion on Global 80x50 MDP:
        for egg_x, egg_y in list(percept.get("eggs_g", ()))[:5]:
            d_egg_4 = np.hypot(_XS_MDP - egg_x, _YS_MDP - egg_y)
            egg_w_4 = np.where(min_w_dist < 48.0, 1.75, 1.05)
            u -= np.maximum(0.0, 42.0 - d_egg_4) * egg_w_4

        # Wide Boss Repulsion Dome on Global 80x50 MDP: routes globally AROUND Elites/Bosses across the arena!
        if boss_info.get("active") and percept.get("elites_g"):
            standoff = float(boss_info.get("standoff", 125.0))
            for ex_g, ey_g, evx_g, evy_g in list(percept["elites_g"])[:int(boss_info.get("max_el", 2))]:
                pex_g = ex_g + evx_g * 0.18
                pey_g = ey_g + evy_g * 0.18
                d_boss_4 = np.hypot(_XS_MDP - pex_g, _YS_MDP - pey_g)
                u -= np.maximum(0.0, standoff - d_boss_4) * (0.92 if boss_info.get("evasive") else 0.55)
                u -= (np.maximum(0.0, 76.0 - d_boss_4) ** 2) * 0.024

        # Crocodile / Gargoyle Ring-Cage Breakout Potential: strongly rewards cells >= 20 grid OUTSIDE `r_rad`!
        if boss_info.get("ring_cage") is not None:
            rcx, rcy, r_rad = boss_info["ring_cage"]
            d_ring_4 = np.hypot(_XS_MDP - rcx, _YS_MDP - rcy)
            # Penalize standing ON the ring rim `|d - r_rad| < 12` AND reward moving cleanly outside `r_rad + 22`!
            rim_pen_4 = np.maximum(0.0, 12.0 - np.abs(d_ring_4 - r_rad)) * 2.2
            u += np.clip((d_ring_4 - r_rad) * 1.55, -26.0, 42.0) - rim_pen_4

        oob_l = (_XS_MDP < (min_x + 7.5 if (left_vis and min_x >= 2.5) else min_x + 3.5))
        oob_r = (_XS_MDP > (max_x - 7.5 if (right_vis and max_x <= W_GRID - 2.5) else max_x - 3.5))
        oob_t = (_YS_MDP < (min_y + 7.5 if (top_vis and min_y >= 13.0) else min_y + 3.5))
        oob_b = (_YS_MDP > (eff_max_y - 8.5 if (bot_vis and eff_max_y <= 186.5) else eff_max_y - 5.0))
        oob = oob_l | oob_r | oob_t | oob_b
        # CRITICAL ANTI-CORNER-MIRAGE & SOFT-PERMEABLE RING LAW (w7_v122_strip.png F590/F597 Slasher corner fix!):
        #   - ONLY solid outer world walls (`oob`) are hard-zero absorbing (`V = 0`).
        #   - Enemy interiors (`deep_enemy = e_edt_4 <= 4.6`) yield ZERO local reward (`r_pos = 0.0`) so standing in a mob
        #     never accumulates value, BUT retain `step_disc = 0.45` Bellman permeability:
        #       * 1 thin monster (`2` MDP cells = 8 grid) transmits `0.45^2 * 1750 ~ 350` outward escape gradient toward
        #         the thinnest breach point of a surrounding ring (`W (-1.0, 0.0)` out of top-right corner!),
        #       * Thick 3-4 mob hordes (`7..9` MDP cells) transmit `0.45^8 < 0.002` (~0), strictly routing around flanks!
        blocked = oob
        deep_enemy = (~blocked) & (e_edt_4 <= 4.6)
        tight_pinch = (~blocked) & (~deep_enemy) & (e_edt_4 <= 6.8)
        squeeze_enemy = (~blocked) & (~deep_enemy) & (~tight_pinch) & (e_edt_4 <= 9.5)
        grazing_enemy = (~blocked) & (~deep_enemy) & (~tight_pinch) & (~squeeze_enemy) & (e_edt_4 <= 12.2)
        u_neg = np.minimum(0.0, np.maximum(-950.0, u))
        r_smooth = np.where(u >= 0.0, u + 18.0, 18.0 * np.exp(u_neg / 135.0))
        r_pos = np.where(blocked | deep_enemy, 0.0, np.minimum(210.0, r_smooth)).astype(np.float32)

        # 4. 72 iterations of Positive-Reward Absorbing-Obstacle 8-neighbor Bellman Value Iteration (~1.4ms, wraps full 80x50 hordes!)
        gamma_card = np.float32(0.976)
        gamma_diag = np.float32(0.965)
        # Damp Bellman propagation through narrow 1-potato cracks flush against solid outer walls (`min_w_dist < 16 & e_edt_4 < 19`)
        # AND narrow horde-vs-outer-wall pincer tunnels (`enemy_cnt >= 12 & min_w_dist < 34 & e_edt_4 < 28`, w14_strip_a.png F882/F885 fix!)
        # so value routes around open interior flanks instead of threading between a 40-mob horde and a solid outer wall!
        wall_pinch = (~blocked) & (~deep_enemy) & (min_w_dist < 16.0) & (e_future_raw_4 < 19.0)
        wall_corridor = (~blocked) & (~deep_enemy) & (~wall_pinch) & (enemy_cnt >= 11) & (min_w_dist < 36.0) & (e_future_raw_4 < 28.0)
        corner_dead = (~blocked) & (w_dist_x < 52.0) & (w_dist_y < 46.0)
        step_disc = np.where(
            deep_enemy,
            0.56,
            np.where(
                tight_pinch,
                0.66,
                np.where(
                    wall_pinch,
                    0.58,
                    np.where(
                        wall_corridor,
                        0.80,
                        np.where(
                            b_edt_4 <= 5.2,
                            0.85,
                            np.where(squeeze_enemy, 0.84, np.where(grazing_enemy, 0.94, 1.0)),
                        ),
                    ),
                ),
            ),
        ).astype(np.float32)
        step_disc = np.where(corner_dead, step_disc * 0.72, step_disc).astype(np.float32)
        vp = np.zeros((H_MDP + 2, W_MDP + 2), dtype=np.float32)
        vp[1:-1, 1:-1] = r_pos

        for _ in range(72):
            best_card = np.maximum(
                np.maximum(vp[1:-1, 2:], vp[1:-1, :-2]),
                np.maximum(vp[2:, 1:-1], vp[:-2, 1:-1]),
            ) * gamma_card
            best_diag = np.maximum(
                np.maximum(vp[2:, 2:], vp[2:, :-2]),
                np.maximum(vp[:-2, 2:], vp[:-2, :-2]),
            ) * gamma_diag
            v_inner = r_pos + step_disc * np.maximum(best_card, best_diag)
            v_inner[blocked] = 0.0
            vp[1:-1, 1:-1] = v_inner

        return cv2.resize(vp[1:-1, 1:-1], (W_GRID, H_GRID), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _local_reflex_cost(
        gx: float,
        gy: float,
        bounds_g: Tuple[float, float, float, float],
        enemy_edt: np.ndarray,
        bullet_edt: np.ndarray,
        spawn_edt: np.ndarray,
        hp_ratio: float,
        bullet_scale: float = 1.0,
        aoe_edt: np.ndarray = None,
        aoe_scale: float = 1.0,
        enemy_scale: float = 1.0,
        slash_active: bool = False,
    ) -> Tuple[float, str]:
        """High-resolution 320x200 immediate collision & bullet reflex cost."""
        min_x, min_y, max_x, max_y = bounds_g
        ix = min(W_GRID - 1, max(0, int(round(gx))))
        iy = min(H_GRID - 1, max(0, int(round(gy))))

        val = 0.0
        tag = "kite"

        # Tight physical wall buffer (13 grid = 26px on 640x400):
        # CRITICAL LAW (w11_dbg_286/331.png fix!): An oversized 30-grid (60px!) local wall penalty (-14,500) blocked
        # 30..55px wall-flank escape corridors (making UP-RIGHT WD pay -14,500 near top wall while LEFT A into the
        # top-left 90-degree corner paid 0!). Global MDP + wall_pin_pen already prevent corner camping; local reflex
        # only guards the immediate 13-grid physical wall contact strip!
        wall_pad = 13.5
        if min_x >= 2.5 and gx < min_x + wall_pad:
            p = (min_x + wall_pad) - gx
            val -= 95.0 * p + 12.0 * p * p
        elif max_x <= W_GRID - 2.5 and gx > max_x - wall_pad:
            p = gx - (max_x - wall_pad)
            val -= 95.0 * p + 12.0 * p * p

        if min_y >= 13.0 and gy < min_y + wall_pad:
            p = (min_y + wall_pad) - gy
            val -= 95.0 * p + 12.0 * p * p
        elif max_y <= 186.5 and gy > (max_y - 3.5) - wall_pad:
            p = gy - ((max_y - 3.5) - wall_pad)
            val -= 95.0 * p + 12.0 * p * p

        # Multiplicative 2-Wall 90-Degree Dead-End Corner Repulsion (w15_dbg_359/418/442.png top-right corner fix!):
        # Zero penalty along ANY 1-wall flank corridor (dx_w >= 46 or dy_w >= 42), while strongly ejecting from
        # 2-wall 90-degree dead-end corners (up to -3,600/step = -17,500 total) even when bullets/hordes press nearby!
        dx_w = 999.0
        if min_x >= 2.5:
            dx_w = min(dx_w, max(0.0, gx - min_x))
        if max_x <= W_GRID - 2.5:
            dx_w = min(dx_w, max(0.0, max_x - gx))
        dy_w = 999.0
        if min_y >= 13.0:
            dy_w = min(dy_w, max(0.0, gy - min_y))
        if max_y <= 186.5:
            dy_w = min(dy_w, max(0.0, (max_y - 3.5) - gy))
        corner_rx = 66.0 if slash_active else 54.0
        corner_ry = 58.0 if slash_active else 48.0
        if dx_w < corner_rx and dy_w < corner_ry:
            cx_n = (corner_rx - dx_w) / corner_rx
            cy_n = (corner_ry - dy_w) / corner_ry
            val -= (16500.0 if slash_active else 7800.0) * (cx_n * cy_n)

        # Bullet & Slasher-Telegraph Minkowski-hurtbox swept-ray tube:
        # Unlike `enemy_occ` (which includes 5x5 `adv_dil` = +2.5 grid dilation), `bullet_grid` is undilated; matching physical
        # hurtbox clearance at `bd <= 7.2` ensures an erupting 28-dmg Slasher blade at `bd=5.5` (w12_strip_a F905!) ALWAYS
        # outweighs a 5.7-grid dilated shoulder graze on an unslashed open East corridor!
        bd = float(bullet_edt[iy, ix])
        if bd <= 7.2:
            val -= bullet_scale * (26000.0 + (7.2 - bd) * 9800.0)
            tag = "dodge_bullet"
        elif bd < 20.0:
            norm = (20.0 - bd) / 12.8
            val -= bullet_scale * (10500.0 * norm * norm)
            tag = "dodge_bullet"

        # Enemy pixel-exact EDT repulsion (C^0-Continuous 3-Zone Curve aligned with Global MDP blocked <= 6.2!):
        #   - Zone A (ed <= 6.8 = <=13.6px from dilated enemy_occ): Hard physical hitbox contact barrier (-14,500..-56,000/step)!
        #   - Zone B (6.8 < ed < 11.2 = 13.6..22.4px): Smooth squeeze corridor (-950..-6,550/step, ZERO cliff at 10.5!) so 35..44px
        #     breakout gaps (w10_dbg_124/304.png F129/F133 W +54,632 MDP & F401 A +19,869 MDP!) are NEVER slammed shut by a 90k cliff!
        #   - Zone C (11.2 <= eff_ed < 26.0): Wall-bounded soft comfort cushion (<= -950/step) so dead-end walls never fake clearance!
        ed = float(enemy_edt[iy, ix])
        safety_mult = (1.25 if (hp_ratio < 0.48 and enemy_scale >= 0.95) else 1.0) * enemy_scale
        if ed <= 6.8:
            val -= safety_mult * (14500.0 + (6.8 - ed) * 6200.0)
            if tag != "dodge_bullet":
                tag = "dodge_enemy"
        elif ed < 11.2:
            s_norm = (11.2 - ed) / 4.4
            val -= safety_mult * (950.0 + 5600.0 * (s_norm ** 2.2))
            if tag != "dodge_bullet":
                tag = "dodge_enemy"
        else:
            w_clear_ed = 999.0
            if min_x >= 2.5:
                w_clear_ed = min(w_clear_ed, max(0.0, gx - min_x + 8.0))
            if max_x <= W_GRID - 2.5:
                w_clear_ed = min(w_clear_ed, max(0.0, max_x - gx + 8.0))
            if min_y >= 13.0:
                w_clear_ed = min(w_clear_ed, max(0.0, gy - min_y + 8.0))
            if max_y <= 186.5:
                w_clear_ed = min(w_clear_ed, max(0.0, (max_y - 3.5) - gy + 8.0))
            eff_ed = min(ed, max(11.2, w_clear_ed))
            if eff_ed < 26.0:
                norm = (26.0 - eff_ed) / 14.8
                val -= safety_mult * (950.0 * (norm ** 2.1))
                if ed < 20.0 and tag == "kite":
                    tag = "dodge_enemy"

        # Red Spawn X repulsion
        sd = float(spawn_edt[iy, ix])
        if sd < 14.0:
            norm = (14.0 - sd) / 14.0
            val -= 2200.0 * norm * norm
            if tag == "kite":
                tag = "avoid_spawn"

        # Hollow Ground Warning Ring repulsion (soft 0.35x while escaping center, steep -11,500 once at/outside rim so player NEVER stands on a landmine!):
        if aoe_edt is not None:
            ad = float(aoe_edt[iy, ix])
            if ad <= 3.5:
                val -= aoe_scale * (7200.0 + (3.5 - ad) * 1800.0)
                if tag == "kite":
                    tag = "avoid_aoe"
            elif ad < 10.5:
                norm_a = (10.5 - ad) / 7.0
                val -= aoe_scale * (3200.0 * norm_a * norm_a)
                if tag == "kite":
                    tag = "avoid_aoe"

        return val, tag

    def compute(self, percept: Dict[str, Any]) -> Tuple[float, float, str]:
        # Slasher eggs do not spawn before wave 7. A stationary blob
        # cannot justify a detour around early materials.
        if self._wave < 7 and percept.get("eggs_g"):
            percept = dict(percept, eggs_g=[])
        pgx, pgy = percept["player_grid"]
        bounds_g = percept["bounds_grid"]
        enemy_edt = percept["enemy_edt"]
        bullet_edt = percept["bullet_edt"]
        aoe_edt = percept.get("aoe_edt")
        spawn_edt = percept["spawn_edt"]
        reward_field = percept["reward_field"]
        hp_ratio = float(percept["hp_ratio"])

        t_now = float(percept.get("t", 0.0))
        # Keep a fast incoming charge for one missing observation in W8.
        # Account for camera motion. Expire it immediately if already in
        # contact, hit, or two other charges occupy the detector's slots.
        self.coasted_dashes = ()
        if self._wave == 8 and '_pur_view' in percept:
            measured = percept['chargers_g']
            _, mx, my = percept['_pur_view']
            missing = []
            for stamp, x0, y0, vx, vy in self._dash_history:
                dt = t_now - stamp
                if not 0. < dt <= .09:
                    continue
                x, y = x0 + mx + vx * dt, y0 + my + vy * dt
                if any(math.hypot(x - cx, y - cy) < 15 for cx, cy, _, _ in measured):
                    continue
                speed = math.hypot(vx, vy)
                rx, ry = pgx - x, pgy - y
                along = (rx*vx + ry*vy) / speed
                side = abs(rx*vy - ry*vx) / speed
                if 10 < along < 48 and side < 15:
                    missing.append((x, y, vx, vy))
            # Do not feed planner extrapolations back to the next frame.
            self._dash_history = [(t_now, x, y, vx, vy) for x, y, vx, vy in measured
                                  if 140. <= math.hypot(vx, vy) <= 315.]
            if (missing and len(measured) < 2 and t_now >= self._iframe_until_t and hp_ratio >= self._prev_hp_ratio - .065
                    and enemy_edt[round(pgy), round(pgx)] >= 10):
                self.coasted_dashes = tuple(missing)
                percept = dict(percept, chargers_g=list(measured) + missing)
        else:
            self._dash_history = ()

        if self._last_t < 0.0 or t_now < self._last_t - 0.5 or hp_ratio > self._prev_hp_ratio + 0.28:
            self._iframe_until_t = -1.0
        elif hp_ratio < self._prev_hp_ratio - .065:
            # W8: two hits 429ms apart. Reserve time for capture, key delay
            # and clearing the first part of a breach before immunity ends.
            self._iframe_until_t = t_now + .25
        self._prev_hp_ratio = hp_ratio
        self._last_t = t_now
        in_iframes = t_now < self._iframe_until_t

        ttk_nearest, _ = self._estimate_front_ttk(percept)
        low_dps_kite = ttk_nearest >= 1.15
        slash_active = int(percept.get("slash_tele_count", 0)) >= 1

        boss_info = self._assess_boss_mode(percept)
        # 1. Solve global 80x50 MDP navigation function (routes around packs & Boss repulsion domes away from walls!)
        v_mdp = self._solve_global_mdp(percept, boss_info=boss_info, low_dps_kite=low_dps_kite)

        speed_pct = float(self._stats.get("速度", 5)) if self._stats else 5.0
        speed_g = max(58.0, min(115.0, 72.5 * (1.0 + 0.01 * speed_pct)))
        max_el = 2 if self._wave >= 20 else 1
        elites_g: List[Tuple[float, float, float, float]] = list(percept.get("elites_g", ()))[:max_el]
        ring_cage = boss_info.get("ring_cage")
        # Keep aoe_scale soft (0.35x) ONLY while deep inside the ring (`d < r_rad - 7`) so the player isn't trapped inside;
        # as soon as the player reaches/crosses the rim (`d >= r_rad - 7`), restore FULL 1.35x oval repulsion so it steps OFF
        # every magenta oval immediately instead of standing on the rim at F136/F216!
        if ring_cage is not None:
            d_rc_now = math.hypot(pgx - ring_cage[0], pgy - ring_cage[1])
            aoe_scale = 0.35 if d_rc_now < (ring_cage[2] - 7.0) else 1.35
        else:
            aoe_scale = 1.10

        # Update hysteresis-stabilized Perimeter Orbit Direction ("Mowing-the-Lawn" Boss & Pursuer-Horde Kiting!)
        enemy_cnt = int(percept.get("enemy_count", 0))
        horde_kite = (not boss_info.get("active")) and (enemy_cnt >= 14)
        orbit_tx, orbit_ty = 0.0, 0.0
        if boss_info.get("active") or horde_kite:
            ax_g, ay_g = percept["anchor_grid"]
            rx_a = pgx - ax_g
            ry_a = pgy - ay_g
            r_len = math.hypot(rx_a, ry_a)
            if r_len < 12.0 and elites_g:
                rx_a = pgx - elites_g[0][0]
                ry_a = pgy - elites_g[0][1]
                r_len = max(1.0, math.hypot(rx_a, ry_a))
            if r_len >= 1.0:
                # Tangent vectors around arena interior anchor: CW (-ry, rx) vs CCW (ry, -rx)
                cw_x, cw_y = -ry_a / r_len, rx_a / r_len
                threat_pt = None
                if elites_g:
                    threat_pt = (elites_g[0][0], elites_g[0][1])
                elif horde_kite:
                    e_occ = percept.get("enemy_occ")
                    if e_occ is not None:
                        ys_e, xs_e = np.nonzero(e_occ)
                        if len(xs_e) >= 20:
                            threat_pt = (float(xs_e.mean()), float(ys_e.mean()))
                if threat_pt is not None:
                    away_x, away_y = pgx - threat_pt[0], pgy - threat_pt[1]
                    away_l = max(1.0, math.hypot(away_x, away_y))
                    away_x /= away_l
                    away_y /= away_l
                    cw_align = cw_x * away_x + cw_y * away_y
                    # Only flip orbit sign when the opposite direction points significantly further away from the Boss/Horde!
                    if cw_align * self._orbit_sign < -0.32:
                        self._orbit_sign = 1.0 if cw_align >= 0.0 else -1.0
                orbit_tx = cw_x * self._orbit_sign
                orbit_ty = cw_y * self._orbit_sign
        ix0 = min(W_GRID - 1, max(0, int(round(pgx))))
        iy0 = min(H_GRID - 1, max(0, int(round(pgy))))
        v0 = float(v_mdp[iy0, ix0])
        rew0 = float(reward_field[iy0, ix0])

        candidates: List[Tuple[int, float, float, str]] = [
            (i, d[0], d[1], d[2]) for i, d in enumerate(_DIRS_8)
        ] + [(-1, 0.0, 0.0, "stop")]

        best_total = -1e18
        best_dir = (0.0, 0.0)
        best_reason = "orbit"

        raw_min_x, raw_min_y, raw_max_x, raw_max_y = bounds_g
        eff_max_y_g = min(raw_max_y, 181.0) if pgy > 114.0 else raw_max_y
        bounds_g = (raw_min_x, raw_min_y, raw_max_x, eff_max_y_g)
        min_x, min_y, max_x, max_y = bounds_g
        # Physical solid-wall kinematic clamp (w10_occ_415/421/440.png top-wall empirical calibration!):
        # Pressing into a visible outer wall physically stops the potato body at `wall + 10.2..10.5` grid (e.g. pgy=45.5 at min_y=35.0,
        # pgx=19.5 at min_x=9.0), NEVER `wall + 7.0`! Using min/max with current pgx/pgy guarantees zero phantom 3.5-grid tunnel inside walls!
        clamp_x1 = min(pgx, min_x + 10.2) if min_x >= 2.5 else (10.5 if pgx < 145.0 else 2.0)
        clamp_x2 = max(pgx, max_x - 10.2) if max_x <= W_GRID - 2.5 else ((W_GRID - 10.5) if pgx > 175.0 else (W_GRID - 2.0))
        clamp_y1 = min(pgy, min_y + 10.2) if min_y >= 13.0 else (20.0 if pgy < 88.0 else 11.0)
        clamp_y2 = max(pgy, max_y - 10.5) if max_y <= 186.5 else (170.5 if pgy > 112.0 else 188.0)

        ed0 = float(enemy_edt[iy0, ix0])
        bd0 = float(bullet_edt[iy0, ix0])
        # Pursuers can disappear under the player mask and hit flashes.
        # For a brief gap keep their last bearing, without painting fake walls.
        blind_contact = None
        mob = percept.get("nearest_mob_g")
        if self._wave >= 11 and mob and mob[2] >= 120:
            rx, ry = pgx - mob[0], pgy - mob[1]
            dist = math.hypot(rx, ry)
            if 6 <= dist <= 22 and ed0 < 15:
                self._close_contact = (t_now, rx / dist, ry / dist)
        if self._wave >= 11 and self._close_contact and ed0 >= 16:
            stamp, away_x, away_y = self._close_contact
            age = t_now - stamp
            if 0 < age < .23 and bd0 >= 12 and not slash_active:
                blind_contact = (away_x, away_y, 1. - age / .23)

        moving_projs_g: List[Tuple[float, float, float, float]] = []
        for bcx, bcy, bvx, bvy in percept.get("projs", ()):
            if (bvx * bvx + bvy * bvy) >= 484.0:
                moving_projs_g.append((bcx * 0.5, bcy * 0.5, bvx * 0.5, bvy * 0.5))
        chargers_g: List[Tuple[float, float, float, float]] = list(percept.get("chargers_g", ()))
        eggs_g: List[Tuple[float, float]] = list(percept.get("eggs_g", ()))[:5]

        max_v_escape = v0
        max_v_breach = v0
        safe_exit_exists = False
        for _d0, _d1, _ in _DIRS_8:
            _mx = min(W_GRID - 1, max(0, int(round(min(clamp_x2, max(clamp_x1, pgx + _d0 * speed_g * 0.14))))))
            _my = min(H_GRID - 1, max(0, int(round(min(clamp_y2, max(clamp_y1, pgy + _d1 * speed_g * 0.14))))))
            _ex = min(W_GRID - 1, max(0, int(round(min(clamp_x2, max(clamp_x1, pgx + _d0 * speed_g * 0.24))))))
            _ey = min(H_GRID - 1, max(0, int(round(min(clamp_y2, max(clamp_y1, pgy + _d1 * speed_g * 0.24))))))
            _bx = min(W_GRID - 1, max(0, int(round(min(clamp_x2, max(clamp_x1, pgx + _d0 * speed_g * 0.42))))))
            _by = min(H_GRID - 1, max(0, int(round(min(clamp_y2, max(clamp_y1, pgy + _d1 * speed_g * 0.42))))))
            _b5x = min(W_GRID - 1, max(0, int(round(min(clamp_x2, max(clamp_x1, pgx + _d0 * speed_g * 0.54))))))
            _b5y = min(H_GRID - 1, max(0, int(round(min(clamp_y2, max(clamp_y1, pgy + _d1 * speed_g * 0.54))))))
            _ve = float(v_mdp[_ey, _ex])
            _disp_e = math.hypot(_ex - pgx, _ey - pgy)
            if float(bullet_edt[_ey, _ex]) >= 7.0 and _disp_e >= 10.5:
                max_v_escape = max(max_v_escape, _ve)
                max_v_breach = max(max_v_breach, _ve, 0.82 * float(v_mdp[_by, _bx]), 0.72 * float(v_mdp[_b5y, _b5x]))
            if (
                _disp_e >= 10.5
                and float(enemy_edt[_my, _mx]) >= 7.5
                and float(enemy_edt[_ey, _ex]) >= 9.2
                and float(bullet_edt[_my, _mx]) >= 6.8
                and float(bullet_edt[_ey, _ex]) >= 7.5
                and _ve >= 235.0
            ):
                safe_exit_exists = True

        # Controlled HP-Trade Breakout (`换血突围`) & Active Post-Hit i-Frame Phase-Through (`无敌帧穿怪`):
        max_hp_est = max(20.0, float(self._stats.get("最大生命值", 35)) if self._stats else 35.0)
        armor_est = float(self._stats.get("护甲", 0)) if self._stats else 0.0
        armor_mult = 1.0 / (1.0 + max(0.0, armor_est) / 15.0)
        est_contact_dmg = (7.5 + self._wave * 1.15) * 1.35 * armor_mult
        can_afford_trade = (hp_ratio >= 0.48) and ((hp_ratio * max_hp_est) >= est_contact_dmg * 1.65)
        dx_w0 = min(
            pgx - min_x if min_x >= 2.5 else 999.0,
            max_x - pgx if max_x <= W_GRID - 2.5 else 999.0,
        )
        dy_w0 = min(
            pgy - min_y if min_y >= 13.0 else 999.0,
            (max_y - 3.5) - pgy if max_y <= 186.5 else 999.0,
        )
        in_corner_trap = (dx_w0 < 74.0 and dy_w0 < 62.0 and v0 < 235.0)
        trade_emergency = (not safe_exit_exists) and (v0 < 205.0 or in_corner_trap) and can_afford_trade

        # Real-time nearest-target auto-aim kill-clearance vector (`实时DPS/攻速斩杀走位`):
        nm_info = percept.get("nearest_mob_g")
        kill_dir = None
        if (
            nm_info is not None
            # A low time-to-kill on one target does not clear a crowd
            # in a volley. Keep the ordinary collision costs in this case.
            and not (self._wave == 10 and percept["enemy_count"] >= 14
                     and len(percept["projs"]) >= 6)
            and ttk_nearest <= 0.58
            and float(nm_info[2]) <= 315.0
            and (not slash_active)
            and (not elites_g)
        ):
            knx, kny = float(nm_info[0]) - pgx, float(nm_info[1]) - pgy
            k_dist = math.hypot(knx, kny)
            if 5.0 <= k_dist <= 44.0:
                kill_dir = (knx / k_dist, kny / k_dist)

        # Score collectible drops along the actual first movement segment.
        # CV returns work pixels, while the planner uses half-resolution cells.
        nearby = []
        windups = percept.get("brute_windups", ())
        if hp_ratio >= .50 and ed0 >= 22 and bd0 >= 15 and not chargers_g and not windups:
            for cx, cy in percept["coins"] + (percept["fruits"] if hp_ratio >= .9 else []):
                rx, ry = cx * .5 - pgx, cy * .5 - pgy
                dist = math.hypot(rx, ry)
                if 5 < dist <= 38 and enemy_edt[int(cy*.5), int(cx*.5)] >= 18:
                    nearby.append((rx, ry, dist))

        # A wall slide can look safe for 240ms but leave only one way out.
        # Count unobstructed onward directions from each candidate endpoint.
        corner_lookahead = dx_w0 < 122 and dy_w0 < 100
        if corner_lookahead:
            def exits_at(x, y):
                count = 0
                for ux, uy, _ in _DIRS_8:
                    for t in (.13, .26, .39):
                        ex, ey = x + ux * speed_g * t, y + uy * speed_g * t
                        if not (clamp_x1 <= ex <= clamp_x2 and clamp_y1 <= ey <= clamp_y2):
                            break
                        if enemy_edt[int(ey), int(ex)] < 10 or bullet_edt[int(ey), int(ex)] < 6:
                            break
                    else:
                        count += 1
                return count
            current_exits = exits_at(pgx, pgy)
            def corner_risk(x, y):
                wx = min(x - min_x if min_x >= 2.5 else 999.,
                         max_x - x if max_x <= W_GRID - 2.5 else 999.)
                wy = min(y - min_y if min_y >= 13. else 999.,
                         max_y - y - 3.5 if max_y <= 186.5 else 999.)
                return max(0., 1. - wx / 120.) * max(0., 1. - wy / 96.)
            here_risk = corner_risk(pgx, pgy)

        self.pursuers = _pursuers(self, percept, t_now)
        self.route_decision = None
        totals = np.empty(8)
        rerank = []
        lookahead = (self.pursuers and not (in_iframes or slash_active or windups)
                     and ed0 >= 10 and bd0 >= 12
                     and sum(math.hypot(x*.5-pgx,y*.5-pgy) < 70
                             for x,y,*_ in percept.get("projs",())) < 5)
        limits = clamp_x1-pgx,clamp_x2-pgx,clamp_y1-pgy,clamp_y2-pgy
        for idx, dx, dy, _name in candidates:
            # NEVER stand still (idx == -1) when enemies or bullets are nearby (prevents surround freeze in a8_pm_5.png!)
            if idx == -1 and (ed0 < 36.0 or bd0 < 24.0):
                continue

            mid_fx = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * 0.14))
            mid_fy = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * 0.14))
            mid_x = min(W_GRID - 1, max(0, int(round(mid_fx))))
            mid_y = min(H_GRID - 1, max(0, int(round(mid_fy))))
            end_fx = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * 0.24))
            end_fy = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * 0.24))
            end_x = min(W_GRID - 1, max(0, int(round(end_fx))))
            end_y = min(H_GRID - 1, max(0, int(round(end_fy))))

            reflex_score = 0.0
            tag = "orbit"
            wall_rub_pen = 0.0
            # CRITICAL LAW (b2_w7_6.png + bgrid_078.png unified Slasher telegraph escape!):
            # 1) ONLY shift weight toward t=0.18..0.24s when CURRENTLY INSIDE the telegraph/bullet paint (bd0 <= 0.8)
            #    or grazing a monster hitbox (ed0 <= 9.5).
            # 2) Once ALREADY OUTSIDE (bd0 > 0.8, e.g. F078 bd0=1.9 right above the Slasher blade!), NEVER discount
            #    t=0.05..0.18s bullet penalty and strictly VETO tunneling across a thin 14px live blade!
            inside_hazard = bd0 <= 0.8
            v_end_c = float(v_mdp[end_y, end_x])
            ed_end_c = float(enemy_edt[end_y, end_x])
            br_fx = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * 0.42))
            br_fy = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * 0.42))
            br_x = min(W_GRID - 1, max(0, int(round(br_fx))))
            br_y = min(H_GRID - 1, max(0, int(round(br_fy))))
            v_br_c = float(v_mdp[br_y, br_x])
            br52_fx = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * 0.54))
            br52_fy = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * 0.54))
            br52_x = min(W_GRID - 1, max(0, int(round(br52_fx))))
            br52_y = min(H_GRID - 1, max(0, int(round(br52_fy))))
            v_br52_c = float(v_mdp[br52_y, br52_x])

            # 2-STAGE CURVED SPACETIME TRAJECTORY ROLLOUT (Stage 1: 0..0.24s -> Stage 2: 0.24..0.50s across 5 turn angles = 40 curved paths!):
            # Breaks out of single-ray local optima by discovering two-segment curved escapes (e.g. step S for 0.22s to clear a top-wall
            # Slasher blade, THEN curve SW/W around a blocking spider into open arena!) while accounting for closing monster pincers & TTK decay!
            best_s2_score = 0.0
            best_s2_v = v_end_c
            if idx != -1:
                best_s2_score = -1e18
                for turn_off in (-2, -1, 0, 1, 2):
                    j2 = (idx + turn_off) % 8
                    dx2, dy2, _ = _DIRS_8[j2]
                    s2_mfx = min(clamp_x2, max(clamp_x1, end_fx + dx2 * speed_g * 0.13))
                    s2_mfy = min(clamp_y2, max(clamp_y1, end_fy + dy2 * speed_g * 0.13))
                    s2_efx = min(clamp_x2, max(clamp_x1, end_fx + dx2 * speed_g * 0.26))
                    s2_efy = min(clamp_y2, max(clamp_y1, end_fy + dy2 * speed_g * 0.26))
                    s2_mx = min(W_GRID - 1, max(0, int(round(s2_mfx))))
                    s2_my = min(H_GRID - 1, max(0, int(round(s2_mfy))))
                    s2_ex = min(W_GRID - 1, max(0, int(round(s2_efx))))
                    s2_ey = min(H_GRID - 1, max(0, int(round(s2_efy))))

                    bd2_m = float(bullet_edt[s2_my, s2_mx])
                    bd2_e = float(bullet_edt[s2_ey, s2_ex])
                    v2_e = float(v_mdp[s2_ey, s2_ex])
                    # CRITICAL SPACETIME vs STATIC-RAY LAW (w8_210434 F526 fix!):
                    # Static `bullet_edt` paints moving bullets at their t=0 position; at Stage-2 (t=0.37..0.50s) a moving orb has
                    # already traveled 20..28 grid away! Only use static `bullet_edt` -75k in Stage 2 when real Slasher/Charger
                    # telegraph beams (`slash_active`) are on screen; evaluate moving projectiles at their true t=0.37..0.50s positions!
                    b2_pen = 0.0
                    if slash_active:
                        if (not inside_hazard) and (bd2_m <= 4.8 or bd2_e <= 4.8):
                            b2_pen = -75000.0
                        elif bd2_e <= 7.2 or bd2_m <= 6.5:
                            b2_pen = -16500.0
                    if moving_projs_g:
                        for bx0_2, by0_2, bvx_2, bvy_2 in moving_projs_g:
                            d2_m = math.hypot(s2_mfx - (bx0_2 + bvx_2 * 0.37), s2_mfy - (by0_2 + bvy_2 * 0.37))
                            d2_e = math.hypot(s2_efx - (bx0_2 + bvx_2 * 0.50), s2_efy - (by0_2 + bvy_2 * 0.50))
                            d2_min = min(d2_m, d2_e)
                            if d2_min <= 8.5:
                                b2_pen = min(b2_pen, -48000.0)
                            elif d2_min <= 13.5:
                                b2_pen = min(b2_pen, -12000.0)
                    if b2_pen == 0.0:
                        best_s2_v = max(best_s2_v, v2_e)

                    s2_dx_w = min(
                        s2_efx - min_x if min_x >= 2.5 else 999.0,
                        max_x - s2_efx if max_x <= W_GRID - 2.5 else 999.0,
                    )
                    s2_dy_w = min(
                        s2_efy - min_y if min_y >= 13.0 else 999.0,
                        (max_y - 3.5) - s2_efy if max_y <= 186.5 else 999.0,
                    )
                    s2_near_wall = (s2_dx_w < 44.0) or (s2_dy_w < 40.0)
                    pincer_shrink = (2.8 if enemy_cnt >= 11 else 1.6) if s2_near_wall else 0.8
                    if kill_dir is not None and (dx2 * kill_dir[0] + dy2 * kill_dir[1]) >= 0.45:
                        pincer_shrink -= 2.6 * math.exp(-ttk_nearest / 0.55)
                    ed2_eff = min(float(enemy_edt[s2_my, s2_mx]), float(enemy_edt[s2_ey, s2_ex])) - pincer_shrink

                    s2_into_dead = (
                        (s2_dx_w < 54.0 and s2_dy_w < 48.0)
                        or (dx_w0 < 72.0 and s2_dx_w < dx_w0 - 5.0)
                        or (dy_w0 < 62.0 and s2_dy_w < dy_w0 - 5.0)
                    )
                    s2_e_scale = (
                        (0.18 if in_iframes else 0.28)
                        if ((not safe_exit_exists) and (in_iframes or trade_emergency) and not s2_into_dead and v2_e >= v0 + 120.0)
                        else 1.0
                    )
                    if ed2_eff <= 6.4:
                        e2_pen = -s2_e_scale * (14000.0 + (6.4 - ed2_eff) * 3400.0)
                    elif ed2_eff < 10.8:
                        e2_pen = -s2_e_scale * (2800.0 * (((10.8 - ed2_eff) / 4.4) ** 2))
                    else:
                        e2_pen = 0.0

                    egg2_pen = 0.0
                    for egx, egy in eggs_g:
                        d_eg2 = math.hypot(s2_efx - egx, s2_efy - egy)
                        if d_eg2 < 25.0:
                            egg2_pen -= 7500.0 * ((25.0 - d_eg2) / 25.0)

                    turn_pen = 0.0 if turn_off == 0 else (300.0 if abs(turn_off) == 1 else 820.0)
                    s2_sc = b2_pen + e2_pen + egg2_pen + (v2_e - v_end_c) * 18.0 - turn_pen
                    if s2_sc > best_s2_score:
                        best_s2_score = s2_sc
                best_s2_score = max(-26000.0, min(22000.0, best_s2_score))

            v_reach_c = max(v_end_c, v_br_c, v_br52_c, best_s2_v)

            is_pocket_breach = (
                idx != -1
                and (not inside_hazard)
                and (v0 < 230.0 or ed0 <= 7.8)
                and (v_end_c >= max(280.0, v0 + 220.0))
                and (ed_end_c >= max(5.8, ed0 - 1.2))
                and (float(bullet_edt[mid_y, mid_x]) >= 6.0 and float(bullet_edt[end_y, end_x]) >= 7.5)
            )
            # Evaluate Controlled HP-Trade / Post-Hit i-Frame Phase-Through across a thin 1-mob blockade into open arena:
            # CRITICAL LAW (w7_v141_strip.png F357 fix!): ONLY activate phase-through when ALL safe exits are genuinely sealed
            # (`not safe_exit_exists`)! If an open monster-free exit exists, ALWAYS take the clean exit instead of charging back through mobs!
            is_trade_breach = False
            trade_breach_gain = 0.0
            if idx != -1 and (not safe_exit_exists) and (in_iframes or trade_emergency) and (not inside_hazard):
                net_disp_52 = math.hypot(br52_fx - pgx, br52_fy - pgy)
                dx_w_52 = min(
                    br52_fx - min_x if min_x >= 2.5 else 999.0,
                    max_x - br52_fx if max_x <= W_GRID - 2.5 else 999.0,
                )
                dy_w_52 = min(
                    br52_fy - min_y if min_y >= 13.0 else 999.0,
                    (max_y - 3.5) - br52_fy if max_y <= 186.5 else 999.0,
                )
                into_dead_wall = (
                    (dx_w_52 < 56.0 and dy_w_52 < 50.0)
                    or (dx_w0 < 72.0 and dx_w_52 < dx_w0 - 5.0)
                    or (dy_w0 < 62.0 and dy_w_52 < dy_w0 - 5.0)
                )
                if (
                    (not into_dead_wall)
                    and net_disp_52 >= 24.0
                    and v_reach_c >= max(210.0, v0 + 125.0)
                    and float(bullet_edt[mid_y, mid_x]) >= 6.2
                    and float(bullet_edt[end_y, end_x]) >= 7.2
                    and float(bullet_edt[br_y, br_x]) >= 7.2
                ):
                    n_contact_samples = 0
                    for _ks in range(1, 9):
                        _ts = 0.068 * _ks
                        _sx = min(W_GRID - 1, max(0, int(round(min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * _ts))))))
                        _sy = min(H_GRID - 1, max(0, int(round(min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * _ts))))))
                        if float(enemy_edt[_sy, _sx]) <= 6.8:
                            n_contact_samples += 1
                    # Punch through a thin 1-mob ring (`<= 6` contact samples or clear open space beyond at 0.54s), NEVER a deep 4-mob horde!
                    if n_contact_samples <= 6 or float(enemy_edt[br52_y, br52_x]) >= 7.2:
                        is_trade_breach = True
                        trade_breach_gain = min(48000.0, max(0.0, v_reach_c - v0) * (46.0 if in_iframes else 40.0))

            is_kill_clear = (
                idx != -1
                and kill_dir is not None
                and (not inside_hazard)
                and (dx * kill_dir[0] + dy * kill_dir[1]) >= 0.55
                and v_reach_c >= max(250.0, v0 + 105.0)
                and float(bullet_edt[mid_y, mid_x]) >= 6.8
                and float(bullet_edt[end_y, end_x]) >= 7.5
            )
            # CRITICAL OVERLAP & COLLAPSING-POCKET ESCAPE LAW (w11_119_occ_548.png F548 & w14_strip_b.png F915/F918 fix!):
            # When ALREADY overlapping a monster (`ed0 <= 5.2`) OR breaking out of a collapsing wall/horde pincer (`v0 < 230` -> `v_end >= 280+`),
            # reduce t=0.05..0.11s shoulder-graze weight so 1 outer mob never traps the player inside a 0.3s dead-end coffin!
            sub_steps = (
                ((0.05, 0.24), (0.11, 0.56), (0.18, 1.38), (0.24, 1.92))
                if (ed0 <= 5.2 and not inside_hazard)
                else (
                    ((0.05, 0.24), (0.11, 0.44), (0.18, 1.02), (0.24, 1.38))
                    if (is_pocket_breach or is_trade_breach)
                    else (
                        ((0.05, 0.65), (0.11, 1.15), (0.18, 1.45), (0.24, 1.75))
                        if (inside_hazard or ed0 <= 9.5)
                        else ((0.05, 1.45), (0.11, 1.30), (0.18, 1.10), (0.24, 0.95))
                    )
                )
            )
            crossed_live_hazard = False
            crossed_live_enemy = False
            if idx != -1:
                # 1) Immediate Solid-Monster Core Veto (t in 0.04..0.18s):
                #    Because 0-displacement wall-clamped rays pay -205,000+ (`wall_pin_pen`), -175,000 NEVER prefers ramming a dead wall
                #    while strictly preventing far 0.24s telegraphs from scaring the player into a 0.06s monster core (F1186/F1190)!
                if (not is_trade_breach) and ed0 > 3.4:
                    for _ke in range(1, 7):
                        _te = 0.03 * _ke
                        _gxe = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * _te))
                        _gye = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * _te))
                        if float(enemy_edt[min(H_GRID - 1, max(0, int(round(_gye)))), min(W_GRID - 1, max(0, int(round(_gxe))))]) <= min(2.8, ed0 - 0.8):
                            crossed_live_enemy = True
                            break
                # 2) Dense 6-sample Minkowski-hurtbox anti-tunneling sweep over immediate 0.18s commit window (Stage 2 handles 0.24..0.50s turns!):
                if (not inside_hazard) and bd0 > 5.2:
                    for _k_chk in range(1, 7):
                        _t_chk = 0.03 * _k_chk
                        _gx_c = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * _t_chk))
                        _gy_c = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * _t_chk))
                        if float(bullet_edt[min(H_GRID - 1, max(0, int(round(_gy_c)))), min(W_GRID - 1, max(0, int(round(_gx_c))))]) <= 4.1:
                            crossed_live_hazard = True
                            break
            for t, w_t in sub_steps:
                raw_gx = pgx + dx * speed_g * t
                raw_gy = pgy + dy * speed_g * t
                gx = min(clamp_x2, max(clamp_x1, raw_gx))
                gy = min(clamp_y2, max(clamp_y1, raw_gy))
                # Penalize perpendicular wall-pushing while capping tangential 45-deg wall-flank slides (F337 WA top-wall slide fix!)
                wall_rub_pen -= min(550.0, (abs(raw_gx - gx) + abs(raw_gy - gy)) * 120.0) * w_t
                b_scale = (0.55 if t < 0.08 else (1.05 if t < 0.15 else 1.45)) if inside_hazard else 1.0
                if (not inside_hazard) and float(bullet_edt[min(H_GRID - 1, max(0, int(round(gy)))), min(W_GRID - 1, max(0, int(round(gx))))]) <= 0.8:
                    crossed_live_hazard = True
                e_scale = (
                    (0.16 if in_iframes else 0.25)
                    if is_trade_breach
                    else (0.52 if (is_kill_clear and t >= 0.16) else 1.0)
                )
                c_val, c_tag = self._local_reflex_cost(
                    gx,
                    gy,
                    bounds_g,
                    enemy_edt,
                    bullet_edt,
                    spawn_edt,
                    hp_ratio,
                    bullet_scale=b_scale,
                    aoe_edt=aoe_edt,
                    aoe_scale=aoe_scale,
                    enemy_scale=e_scale,
                    slash_active=slash_active,
                )
                reflex_score += w_t * c_val + wall_rub_pen
                if c_tag in ("dodge_bullet", "dodge_enemy") and tag != "dodge_bullet":
                    tag = c_tag
                elif c_tag != "kite" and tag == "orbit":
                    tag = c_tag
            if crossed_live_enemy:
                reflex_score -= 175000.0
                if tag != "dodge_bullet":
                    tag = "dodge_enemy"
            if crossed_live_hazard:
                reflex_score -= 165000.0
                tag = "dodge_bullet"
                is_trade_breach = False
                trade_breach_gain = 0.0
            elif is_trade_breach:
                reflex_score += trade_breach_gain
                tag = "iframe_breach" if in_iframes else "hp_trade_breach"
            elif is_kill_clear and tag != "dodge_bullet":
                reflex_score += max(0.0, 0.60 - ttk_nearest) * 3200.0
                tag = "kill_clear"

            # Exact Continuous-Time (x, y, t) Moving-Projectile Interception Check over t in [0.00, 0.34s]:
            # Evaluates analytical closest-approach distance d_seg(t*) on 4 spacetime sub-segments so:
            #   1) Fast projectiles can NEVER tunnel between discrete time samples, AND
            #   2) Staggered falling Nightmare rain curtains (150px apart in w9_dbg_307..323.png) remain passable
            #      ahead of or behind each falling bullet instead of forming static 0.44s floor-to-ceiling prison bars!
            if moving_projs_g:
                spacetime_pen = 0.0
                hit_spacetime = False
                for t_a, t_b, w_seg in ((0.00, 0.08, 1.45), (0.08, 0.16, 1.35), (0.16, 0.25, 1.20), (0.25, 0.34, 0.95)):
                    dt_s = t_b - t_a
                    px_a = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * t_a))
                    py_a = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * t_a))
                    px_b = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * t_b))
                    py_b = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * t_b))
                    pvx = (px_b - px_a) / dt_s
                    pvy = (py_b - py_a) / dt_s
                    for bx0, by0, bvx_g, bvy_g in moving_projs_g:
                        bxa = bx0 + bvx_g * t_a
                        bya = by0 + bvy_g * t_a
                        rx_s = px_a - bxa
                        ry_s = py_a - bya
                        if abs(rx_s) > 48.0 and abs(ry_s) > 48.0:
                            continue
                        rvx = pvx - bvx_g
                        rvy = pvy - bvy_g
                        rv2 = rvx * rvx + rvy * rvy
                        tau = 0.0 if rv2 < 1e-6 else max(0.0, min(dt_s, -(rx_s * rvx + ry_s * rvy) / rv2))
                        d_seg = math.hypot(rx_s + rvx * tau, ry_s + rvy * tau)
                        if d_seg <= 9.5:
                            d0_b = math.hypot(pgx - bx0, pgy - by0)
                            if d0_b <= 9.5:
                                w_esc = 0.45 if t_a == 0.00 else 1.30
                                spacetime_pen -= w_esc * (38000.0 + (10.0 - d_seg) * 8500.0)
                            else:
                                spacetime_pen -= w_seg * (52000.0 + (10.0 - d_seg) * 9500.0)
                            hit_spacetime = True
                        elif d_seg < 18.5:
                            norm_b = (18.5 - d_seg) / 9.0
                            spacetime_pen -= w_seg * (5200.0 * norm_b * norm_b)
                            hit_spacetime = True
                reflex_score += spacetime_pen
                if hit_spacetime:
                    tag = "dodge_bullet"

            # Reward perpendicular clearance, not retreat down the dash axis.
            # Only penalize exposure; a solid obstacle still vetoes the turn.
            for wx, wy, ux, uy in windups:
                ahead = (pgx-wx)*ux + (pgy-wy)*uy
                if not 10 < ahead < 96:
                    continue
                side = (pgx-wx)*uy - (pgy-wy)*ux
                projected = (end_fx-wx)*uy - (end_fy-wy)*ux
                clearance = abs(projected)
                if side * projected < 0 and abs(side) > 6:
                    clearance *= .4
                exposure = max(0., 1. - clearance/25.)
                cost = exposure * min(1., (96.-ahead)/35.) * 23500.
                reflex_score -= cost
                if cost > 2000 and tag == "orbit":
                    tag = "sidestep_brute"
            # MATADOR CONTINUOUS-TIME (x, y, t) SPACETIME BULL-CHARGER SIDESTEP (v103_w8 F276..F285 Horned Brute fix!):
            # Static spatial EDT gradient in front of a 220..320 grid/s charging Horned Brute (角盔壮怪) points COLINEARLY
            # down the bull's charge line (+V_bull), tricking a 76 grid/s player into trying to outrun a 250 grid/s bull
            # in a straight line instead of sidestepping perpendicularly! Evaluating analytical closest approach d_seg(t*)
            # over t in [0.00, 0.38s] penalizes staying on the charge track (-72,000) and rewards perpendicular sidesteps!
            if chargers_g:
                chg_pen = 0.0
                hit_chg = False
                # Between capture and the next key event the previous keys
                # remain in effect. Only integrate controllable motion from there.
                lag = min(.075, max(0., percept.get("input_lag",0.)))
                ox = min(clamp_x2,max(clamp_x1,pgx+self._last_dir[0]*speed_g*lag))
                oy = min(clamp_y2,max(clamp_y1,pgy+self._last_dir[1]*speed_g*lag))
                for t_a, t_b, w_seg in ((0.00, 0.09, 1.35), (0.09, 0.18, 1.25), (0.18, 0.30, 0.95)):
                    dt_s = t_b - t_a
                    px_a = min(clamp_x2, max(clamp_x1, ox + dx * speed_g * t_a))
                    py_a = min(clamp_y2, max(clamp_y1, oy + dy * speed_g * t_a))
                    px_b = min(clamp_x2, max(clamp_x1, ox + dx * speed_g * t_b))
                    py_b = min(clamp_y2, max(clamp_y1, oy + dy * speed_g * t_b))
                    pvx = (px_b - px_a) / dt_s
                    pvy = (py_b - py_a) / dt_s
                    for cx0_g, cy0_g, cvx_g, cvy_g in chargers_g:
                        # Only project bull-charge threats moving toward or past the player's half-space
                        if ((pgx - cx0_g) * cvx_g + (pgy - cy0_g) * cvy_g) < -180.0:
                            continue
                        cxa = cx0_g + cvx_g * (lag+t_a)
                        cya = cy0_g + cvy_g * (lag+t_a)
                        rx_c = px_a - cxa
                        ry_c = py_a - cya
                        if abs(rx_c) > 84.0 and abs(ry_c) > 84.0:
                            continue
                        rvx_c = pvx - cvx_g
                        rvy_c = pvy - cvy_g
                        rv2_c = rvx_c * rvx_c + rvy_c * rvy_c
                        tau_c = 0.0 if rv2_c < 1e-6 else max(0.0, min(dt_s, -(rx_c * rvx_c + ry_c * rvy_c) / rv2_c))
                        d_chg = math.hypot(rx_c + rvx_c * tau_c, ry_c + rvy_c * tau_c)
                        if d_chg <= 13.8:
                            d0_c = math.hypot(pgx - cx0_g, pgy - cy0_g)
                            w_c = (0.45 if t_a == 0.00 else 1.25) if d0_c <= 13.8 else w_seg
                            chg_pen -= w_c * (46000.0 + (14.5 - d_chg) * 6200.0)
                            hit_chg = True
                        elif d_chg < 28.5:
                            norm_c = (28.5 - d_chg) / 14.7
                            chg_pen -= w_seg * (9600.0 * norm_c * norm_c)
                            hit_chg = True
                # Anti-Wall-Herding Matador Law (w8_111_dbg_055..069.png fix!):
                # Never retreat colinearly ahead of a fast charger INTO a nearby visible outer wall (< 82 grid away),
                # which delays impact by 0.15s only to get pinned dead against the wall; force an early 90-deg cut!
                if idx != -1:
                    for cx0_g, cy0_g, cvx_g, cvy_g in chargers_g:
                        if math.hypot(pgx - cx0_g, pgy - cy0_g) > 96.0:
                            continue
                        c_spd = math.hypot(cvx_g, cvy_g)
                        if c_spd < 56.0:
                            continue
                        ux_c, uy_c = cvx_g / c_spd, cvy_g / c_spd
                        if ((pgx - cx0_g) * ux_c + (pgy - cy0_g) * uy_c) < -8.0:
                            continue
                        align_c = dx * ux_c + dy * uy_c
                        d0_pur = math.hypot(pgx - cx0_g, pgy - cy0_g)
                        if align_c > 0.22:
                            # Close Pursuer (`追猎怪`, w11_fatal_16 F1218..F1225) anti-colinear retreat law:
                            # Running straight down a faster Pursuer's velocity vector when it's within 38 grid cells lets it bite our back!
                            if d0_pur < 38.0 and c_spd >= speed_g * 0.72:
                                chg_pen -= (align_c - 0.15) * 24000.0 * ((38.0 - d0_pur) / 38.0)
                                hit_chg = True
                            w_ahead = 999.0
                            if ux_c < -0.35 and min_x >= 2.5:
                                w_ahead = min(w_ahead, max(0.0, pgx - min_x))
                            elif ux_c > 0.35 and max_x <= W_GRID - 2.5:
                                w_ahead = min(w_ahead, max(0.0, max_x - pgx))
                            if uy_c < -0.35 and min_y >= 13.0:
                                w_ahead = min(w_ahead, max(0.0, pgy - min_y))
                            elif uy_c > 0.35 and max_y <= 186.5:
                                w_ahead = min(w_ahead, max(0.0, (max_y - 3.5) - pgy))
                            if w_ahead < 82.0:
                                chg_pen -= (align_c - 0.15) * 18500.0 * ((82.0 - w_ahead) / 82.0)
                                hit_chg = True
                reflex_score += chg_pen
                if hit_chg and tag != "dodge_bullet":
                    tag = "dodge_enemy"

            # WIDE-BODY ELITE & BOSS SPACETIME AVOIDANCE + CROCODILE RING-CAGE BREAKOUT + PERIMETER ORBIT KITING:
            boss_bonus = 0.0
            if elites_g:
                for t_a, t_b, w_seg in ((0.00, 0.12, 1.35), (0.12, 0.26, 1.25), (0.26, 0.42, 1.05)):
                    dt_s = t_b - t_a
                    px_a = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * t_a))
                    py_a = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * t_a))
                    px_b = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * t_b))
                    py_b = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * t_b))
                    pvx = (px_b - px_a) / dt_s
                    pvy = (py_b - py_a) / dt_s
                    for ex0_g, ey0_g, evx_g, evy_g in elites_g:
                        exa = ex0_g + evx_g * t_a
                        eya = ey0_g + evy_g * t_a
                        rx_e = px_a - exa
                        ry_e = py_a - eya
                        if abs(rx_e) > 105.0 and abs(ry_e) > 105.0:
                            continue
                        rvx_e = pvx - evx_g
                        rvy_e = pvy - evy_g
                        rv2_e = rvx_e * rvx_e + rvy_e * rvy_e
                        tau_e = 0.0 if rv2_e < 1e-6 else max(0.0, min(dt_s, -(rx_e * rvx_e + ry_e * rvy_e) / rv2_e))
                        d_el = math.hypot(rx_e + rvx_e * tau_e, ry_e + rvy_e * tau_e)
                        # Elites/Bosses have 56..80px wide jaws/bodies -> enforce wider 23.5-grid (47px) hard clearance!
                        if d_el <= 23.5:
                            d0_e = math.hypot(pgx - ex0_g, pgy - ey0_g)
                            w_e = (0.50 if t_a == 0.00 else 1.30) if d0_e <= 23.5 else w_seg
                            boss_bonus -= w_e * (36000.0 + (24.0 - d_el) * 5200.0)
                        elif boss_info.get("evasive") and d_el < 58.0:
                            norm_e = (58.0 - d_el) / 34.5
                            boss_bonus -= w_seg * (5400.0 * norm_e * norm_e)

            if ring_cage is not None and idx != -1:
                rcx, rcy, r_rad_c = ring_cage
                end_gx_r = min(clamp_x2, max(clamp_x1, pgx + dx * speed_g * 0.24))
                end_gy_r = min(clamp_y2, max(clamp_y1, pgy + dy * speed_g * 0.24))
                d_r0 = math.hypot(pgx - rcx, pgy - rcy)
                d_r1 = math.hypot(end_gx_r - rcx, end_gy_r - rcy)
                boss_bonus += (d_r1 - d_r0) * 760.0
                # Extra penalty if 0.24s endpoint lands right on the erupting ring rim `|d_r1 - r_rad_c| < 9`!
                if abs(d_r1 - r_rad_c) < 9.0:
                    boss_bonus -= (9.0 - abs(d_r1 - r_rad_c)) * 680.0
                if elites_g:
                    ex0_r, ey0_r, _, _ = elites_g[0]
                    d_be0 = math.hypot(pgx - ex0_r, pgy - ey0_r)
                    d_be1 = math.hypot(end_gx_r - ex0_r, end_gy_r - ey0_r)
                    boss_bonus += (d_be1 - d_be0) * 520.0
                if tag in ("orbit", "kite", "avoid_aoe"):
                    tag = "escape_ring"

            # CRITICAL (w11_110_dbg_216.png fix!): Disable tangential orbit while escaping a `ring_cage` so orbit flow NEVER
            # steers the player tangentially along a circle of erupting magenta ovals!
            if (boss_info.get("active") or horde_kite) and (ring_cage is None) and idx != -1 and ed0 >= 10.5 and bd0 >= 8.5:
                w_orb = 2400.0 if boss_info.get("evasive") else (1450.0 if horde_kite else 1200.0)
                boss_bonus += (dx * orbit_tx + dy * orbit_ty) * w_orb
                if boss_info.get("evasive") and tag in ("orbit", "kite"):
                    tag = "boss_kite"

            # 3-TIER SURVIVAL HIERARCHY:
            #   Tier 1: Immediate Hitbox Contact (-75,000) & Bullet Swept-Tube (-135,000) -> ALWAYS wins!
            #   Tier 2: 72-Step Positive-Reward Global MDP Flank Routing + Terminal-Coffin Veto -> routes out of wall pincers!
            #   Tier 3: Medium-Range Soft Cushion (-1,000..-4,500) & Safe Coin Pickup (clipped [-800, +800])!

            # UNIVERSAL ANTI-WALL-PINNING & 45-DEG WALL-GRIND SPEED-LOSS LAW:
            # When enemies or bullets are nearby, pressing straight into a wall produces near-zero displacement, AND
            # pressing 45-deg into a wall we are ALREADY flush against (`clamped_loss > 5.5`, F943 NW vs W at top wall!)
            # cuts tangential escape speed to 70.7% along the exact same wall line so Pursuers/Helmet Aliens catch us!
            wall_pin_pen = 0.0
            if idx != -1 and (ed0 < 32.0 or bd0 < 20.0):
                raw_end_x = pgx + dx * speed_g * 0.24
                raw_end_y = pgy + dy * speed_g * 0.24
                clamped_loss = abs(raw_end_x - end_fx) + abs(raw_end_y - end_fy)
                net_disp = math.hypot(end_fx - pgx, end_fy - pgy)
                if net_disp < 9.2 and (ed0 < 24.0 or bd0 < 16.0):
                    wall_pin_pen = -210000.0 - (10.0 - net_disp) * 12000.0
                elif net_disp < 11.8:
                    wall_pin_pen = -(12.8 - net_disp) * 16500.0
                elif clamped_loss > 5.5 and (ed0 < 20.0 or enemy_cnt >= 14):
                    axis_dead = (abs(dy) > 0.5 and abs(end_fy - pgy) < 1.5) or (abs(dx) > 0.5 and abs(end_fx - pgx) < 1.5)
                    wall_pin_pen = -56000.0 if axis_dead else -min(36000.0, (clamped_loss - 3.5) * 2600.0)
                elif clamped_loss > 3.5:
                    wall_pin_pen = -min(2200.0, (clamped_loss - 2.5) * 320.0)

            # ANTI-WALL-BACKING HORDE DEFLECTION LAW (w11_113_dbg_575..601.png Pursuer Horde fix!):
            # When enemies are pressing (`ed0 < 28` or `enemy_cnt >= 10`) and a visible outer wall is within 54 grid (108px),
            # NEVER back radially straight into that wall (`dx < 0` near left wall, etc.) to get corner-pinned by accelerating
            # Pursuers; leave tangential wall-flank slides (`dx == 0`) & outward escapes (`dx > 0`) 100% penalty-free!
            if idx != -1 and (ed0 < 28.0 or enemy_cnt >= 8):
                horde_mult = 1.45 if enemy_cnt >= 14 else 0.95
                wall_back_pen = 0.0
                near_l = (min_x >= 2.5) and ((pgx - min_x) < 72.0)
                near_r = (max_x <= W_GRID - 2.5) and ((max_x - pgx) < 72.0)
                near_t = (min_y >= 13.0) and ((pgy - min_y) < 62.0)
                near_b = (max_y <= 186.5) and (((max_y - 3.5) - pgy) < 62.0)

                if min_x >= 2.5 and (pgx - min_x) < 38.0 and dx < -0.15:
                    w_closeness = (38.0 - max(10.0, pgx - min_x)) / 28.0
                    wall_back_pen += (-dx) * (w_closeness ** 1.45) * 8200.0 * horde_mult
                    if (pgx - min_x) < 20.5 and dx < -0.85 and abs(dy) < 0.25:
                        wall_back_pen += 48000.0
                    # Dead-axis diagonal wall-grind: already touching left wall (<14.5 grid), pushing dx<0 wastes 29% speed!
                    elif (pgx - min_x) < 14.5 and dx < -0.25:
                        wall_back_pen += (-dx) * 42000.0
                if max_x <= W_GRID - 2.5 and (max_x - pgx) < 38.0 and dx > 0.15:
                    w_closeness = (38.0 - max(10.0, max_x - pgx)) / 28.0
                    wall_back_pen += dx * (w_closeness ** 1.45) * 8200.0 * horde_mult
                    if (max_x - pgx) < 20.5 and dx > 0.85 and abs(dy) < 0.25:
                        wall_back_pen += 48000.0
                    elif (max_x - pgx) < 14.5 and dx > 0.25:
                        wall_back_pen += dx * 42000.0
                if min_y >= 13.0 and (pgy - min_y) < 34.0 and dy < -0.15:
                    w_closeness = (34.0 - max(10.0, pgy - min_y)) / 24.0
                    wall_back_pen += (-dy) * (w_closeness ** 1.45) * 8200.0 * horde_mult
                    if (pgy - min_y) < 20.0 and dy < -0.85 and abs(dx) < 0.25:
                        wall_back_pen += 48000.0
                    elif (pgy - min_y) < 14.0 and dy < -0.25:
                        wall_back_pen += (-dy) * 42000.0
                if max_y <= 186.5 and ((max_y - 3.5) - pgy) < 34.0 and dy > 0.15:
                    w_closeness = (34.0 - max(10.0, (max_y - 3.5) - pgy)) / 24.0
                    wall_back_pen += dy * (w_closeness ** 1.45) * 8200.0 * horde_mult
                    if ((max_y - 3.5) - pgy) < 20.0 and dy > 0.85 and abs(dx) < 0.25:
                        wall_back_pen += 48000.0
                    elif ((max_y - 3.5) - pgy) < 14.0 and dy > 0.25:
                        wall_back_pen += dy * 42000.0

                # Anti-2-Wall-Corner-Slide Law (w7_v149 F330..F340 bottom-left corner trap fix!):
                # When near a horizontal wall (<26 grid) AND within 72 grid of a visible side wall, NEVER slide laterally
                # TOWARD that 90-deg corner vertex (`dx < 0` toward left wall while hugging bottom/top wall, etc.)!
                if ed0 >= 5.0:
                    if ((min_y >= 13.0 and (pgy - min_y) < 26.0) or (max_y <= 186.5 and ((max_y - 3.5) - pgy) < 26.0)):
                        if near_l and dx < -0.15:
                            wall_back_pen += (-dx) * ((72.0 - max(10.0, pgx - min_x)) / 62.0) * 38000.0
                        if near_r and dx > 0.15:
                            wall_back_pen += dx * ((72.0 - max(10.0, max_x - pgx)) / 62.0) * 38000.0
                    if ((min_x >= 2.5 and (pgx - min_x) < 28.0) or (max_x <= W_GRID - 2.5 and (max_x - pgx) < 28.0)):
                        if near_t and dy < -0.15:
                            wall_back_pen += (-dy) * ((62.0 - max(10.0, pgy - min_y)) / 52.0) * 38000.0
                        if near_b and dy > 0.15:
                            wall_back_pen += dy * ((62.0 - max(10.0, (max_y - 3.5) - pgy)) / 52.0) * 38000.0
                wall_pin_pen -= wall_back_pen

            # Bellman Principle of Optimality + Terminal-Coffin Veto (w14_strip_b.png F915/F918 fix!):
            mdp_scale = 36.0 if v0 < 230.0 else 32.0
            mdp_cap = 56000.0 if v0 < 230.0 else 42000.0
            raw_mdp = ((float(v_mdp[end_y, end_x]) - v0) * mdp_scale + (float(v_mdp[mid_y, mid_x]) - v0) * 11.0)
            if idx != -1 and (ed0 < 8.0 or v0 < 210.0) and v_end_c < 85.0:
                raw_mdp += min(22000.0, max(0.0, max(v_br_c, v_br52_c) - v0) * 16.0)
            mdp_gain = max(-mdp_cap, min(mdp_cap, raw_mdp))
            eff_escape_ref = max_v_breach if (in_iframes or trade_emergency) else max_v_escape
            if idx != -1 and eff_escape_ref >= 260.0:
                v_eff_c = max(v_end_c, 0.82 * v_br_c, 0.72 * v_br52_c, 0.76 * best_s2_v)
                trap_thresh = min(155.0, eff_escape_ref * 0.24)
                if v_eff_c < trap_thresh:
                    mdp_gain -= 82000.0 * ((trap_thresh - v_eff_c) / max(1.0, trap_thresh))
            if ed0 >= 28.0 and bd0 >= 18.0 and float(enemy_edt[end_y, end_x]) >= 25.0:
                raw_rew = ((float(reward_field[end_y, end_x]) - rew0) * 3.2 + (float(reward_field[mid_y, mid_x]) - rew0) * 1.2)
                rew_gain = max(-1600.0, min(1600.0, raw_rew))
            else:
                rew_gain = 0.0

            if (nearby and idx != -1 and tag == "orbit"
                    and min(enemy_edt[mid_y, mid_x], enemy_edt[end_y, end_x]) >= 20
                    and min(bullet_edt[mid_y, mid_x], bullet_edt[end_y, end_x]) >= 14):
                pickup = 0.0
                for rx, ry, dist in nearby:
                    along = rx * dx + ry * dy
                    if along <= 0:
                        continue
                    travel = min(along, speed_g * .24)
                    miss = math.hypot(rx - dx * travel, ry - dy * travel)
                    pickup += max(0., 1. - miss / 14.) * min(1., (dist - miss) / 6.)
                rew_gain += min(4200., pickup * 2350.)

            # Wall-Bounded Close-Quarters Breakout Boost:
            # CRITICAL LAW (w8_br_1..7.png): Raw enemy_edt increases monotonically into the black void beyond solid outer walls!
            # Bounding clearance by visible wall distance ensures breakout_gain NEVER mistakes a 24px dead-end wall strip for open space,
            # and capping to [-11000, +11000] keeps Global MDP flank-routing (42,000) strictly authoritative!
            breakout_gain = 0.0
            if ed0 < 12.0:
                def _wall_bounded_ed(gx_pt: float, gy_pt: float, raw_ed: float) -> float:
                    w_clear = 999.0
                    if min_x >= 2.5:
                        w_clear = min(w_clear, max(0.0, gx_pt - min_x - 11.0))
                    if max_x <= W_GRID - 2.5:
                        w_clear = min(w_clear, max(0.0, max_x - gx_pt - 11.0))
                    if min_y >= 13.0:
                        w_clear = min(w_clear, max(0.0, gy_pt - min_y - 11.0))
                    if max_y <= 186.5:
                        w_clear = min(w_clear, max(0.0, max_y - gy_pt - 13.5))
                    return min(raw_ed, w_clear)

                eff0 = _wall_bounded_ed(pgx, pgy, ed0)
                eff_mid = _wall_bounded_ed(float(mid_x), float(mid_y), float(enemy_edt[mid_y, mid_x]))
                eff_end = _wall_bounded_ed(float(end_x), float(end_y), float(enemy_edt[end_y, end_x]))
                raw_bo = (eff_end - eff0) * 1950.0 + (eff_mid - eff0) * 750.0
                breakout_gain = max(-11000.0, min(11000.0, raw_bo))

            bd_escape_gain = 0.0
            if bd0 <= 6.8:
                bd_end = min(22.0, float(bullet_edt[end_y, end_x]))
                bd_mid = min(22.0, float(bullet_edt[mid_y, mid_x]))
                bd_escape_gain = max(-18000.0, min(24000.0, (bd_end - min(22.0, bd0)) * 2400.0 + (bd_mid - min(22.0, bd0)) * 950.0))

            egg1_pen = 0.0
            if idx != -1 and eggs_g:
                for egx, egy in eggs_g:
                    d_eg1 = math.hypot(end_fx - egx, end_fy - egy)
                    if d_eg1 < 24.0:
                        egg1_pen -= 8500.0 * ((24.0 - d_eg1) / 24.0)

            total = reflex_score + best_s2_score + egg1_pen + mdp_gain + rew_gain + breakout_gain + bd_escape_gain + wall_pin_pen + boss_bonus
            if (corner_lookahead and idx != -1 and not in_iframes
                    and not (crossed_live_enemy or crossed_live_hazard)):
                drift = here_risk - corner_risk(end_fx, end_fy)
                # Only reward a clear exit. Never downgrade an emergency dodge.
                if drift > 0:
                    for fraction in (.25, .5, .75, 1.):
                        sx = int(round(pgx + fraction * (end_fx - pgx)))
                        sy = int(round(pgy + fraction * (end_fy - pgy)))
                        if enemy_edt[sy, sx] < 11 or bullet_edt[sy, sx] < 9:
                            break
                    else:
                        exit_delta = exits_at(end_fx, end_fy) - current_exits
                        total += max(0., min(18500., 3000. * exit_delta + 160000. * drift))

            if rew_gain > 2.0 and tag == "orbit":
                tag = "seek_fruit" if (percept["fruits"] and hp_ratio < 0.85) else "pickup_gold"

            # Directional commitment hysteresis: prevents 22Hz 180-deg A<->D / W<->S paralysis in symmetric pockets
            # (w9_dbg_307..319.png!) while keeping 90-deg perpendicular dodges 100% penalty-free (dot == 0 -> 0)!
            if idx != -1 and (self._last_dir[0] != 0.0 or self._last_dir[1] != 0.0):
                dot = dx * self._last_dir[0] + dy * self._last_dir[1]
                if dot >= 0.0:
                    total += dot * 520.0
                elif dot < -0.35:
                    # Limit backtracking during a dash without fixing a heading.
                    penalty = 14000. if (windups or chargers_g) and not slash_active else 2400.
                    total -= (-dot - 0.35) * penalty

            if idx == -1:
                if float(enemy_edt[iy0, ix0]) < 34.0 or float(bullet_edt[iy0, ix0]) < 22.0:
                    total -= 22000.0
                elif percept["coins"] or percept["fruits"]:
                    total -= 9500.0
                elif percept["enemy_count"] > 0 or percept["projs"]:
                    total -= 1200.0

            if blind_contact and idx != -1 and not chargers_g and not windups:
                ux, uy, confidence = blind_contact
                alignment = dx*ux + dy*uy
                if alignment < 0:
                    total += 12500. * confidence * alignment
                elif (min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 14
                      and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 10
                      and wall_pin_pen >= 0 and not crossed_live_hazard):
                    total += 6000. * confidence * alignment
                    if tag in ("orbit","pickup_gold","seek_fruit"):
                        tag = "clear_contact"

            # Let a clear heading survive noisy MDP sign changes. Never
            # discount a measured collision or suppress emergency steering.
            if (self._wave >= 7 and idx != -1 and not in_iframes
                    and not (slash_active or chargers_g or windups or crossed_live_hazard or crossed_live_enemy)
                    and not moving_projs_g and ed0 < 32 and reflex_score > -10500
                    and dx*self._last_dir[0]+dy*self._last_dir[1] > .99
                    and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 9
                    and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 11
                    and wall_pin_pen >= 0):
                total += 18000.

            # Keep a clear dodge for a short time after losing a charge track.
            if (self._wave >= 7 and 0 < t_now-self._last_charge < .14
                    and idx != -1 and not (in_iframes or slash_active or chargers_g or windups)
                    and ed0 >= 16 and bd0 >= 16 and not (crossed_live_enemy or crossed_live_hazard)
                    and dx*self._last_dir[0]+dy*self._last_dir[1] > .65
                    and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 14
                    and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 12
                    and wall_pin_pen >= 0 and reflex_score > -10000):
                total += 46000.

            if lookahead:
                danger = _pursuit_cost(self.pursuers,dx*speed_g,dy*speed_g,min(.075,max(0.,percept.get("input_lag",0.))),limits)
                safe = (idx != -1 and not (crossed_live_enemy or crossed_live_hazard)
                        and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 10
                        and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 12
                        and not (moving_projs_g and hit_spacetime) and not (chargers_g and hit_chg)
                        and wall_pin_pen >= 0 and reflex_score > -8500)
                rerank.append((total,danger,safe,(dx,dy)))
            if idx != -1:
                totals[idx] = total
            if total > best_total:
                best_total = total
                best_dir = (dx, dy)
                best_reason = tag

        if chargers_g:
            self._last_charge = t_now
        if rerank:
            base = max(rerank,key=lambda a:a[0])[1]
            if base >= .35:
                value = best_total
                for score,danger,safe,direction in rerank:
                    adjusted = score + 36000*(base-danger)
                    if safe and danger <= base-.20 and adjusted > value:
                        value,best_dir,best_reason = adjusted,direction,"evade_pursuer"
        if (self._wave >= 7 and best_dir != (0.,0.) and not in_iframes
                and not ring_cage and not windups and best_reason != 'evade_pursuer'):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            k, self.route_decision = routes.choose(percept, self._last_dir, speed_g, limits,
                                                   self.pursuers, base, totals)
            if k != base:
                best_dir = _DIRS_8[k][:2]
                best_reason = "evade_pursuer" if self.pursuers else "escape_route"
        self.breakout_decision = None
        if self._wave in (11, 12) and not ring_cage and best_dir != (0., 0.):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.breakout_decision = carbon_breakout.steer(
                self, percept, base, self._last_dir, speed_g, limits, self.pursuers,
                can_afford_trade, max(0., self._iframe_until_t - t_now))
            if self.breakout_decision:
                best_dir = _DIRS_8[self.breakout_decision["legs"][0]][:2]
                best_reason = "breakout"
                self.route_decision = None
        else:
            self._exit_goal = None
        # Approach the firing perimeter, never the egg itself. Auto-aim
        # chooses the actual target. Maintain clearance from nearby enemies.
        if (7 <= self._wave and eggs_g and hp_ratio >= .60 and not self.pursuers
                and not (in_iframes or ring_cage or slash_active or chargers_g or windups
                         or elites_g or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit","pickup_gold") and ed0 >= 23 and bd0 >= 24):
            k = carbon_collect.egg_lane(percept, speed_g, limits, totals, best_dir, self._last_dir)
            if k is not None:
                best_dir = _DIRS_8[k][:2]
                best_reason = "egg_lane"
        self.collect_decision = None
        # One clear frame can simply mean the threat flashed white. Require a
        # sustained opening before adding any material detour to the normal plan.
        if (self._wave > 10 or ed0 < 20 or bd0 < 22 or in_iframes
                or slash_active or chargers_g or windups or self.pursuers or self.breakout_decision):
            self._collect_clear_since = None
        elif self._collect_clear_since is None or self._collect_clear_since > t_now:
            self._collect_clear_since = t_now
        # Before wave 11, plan a route through multiple materials. The
        # general planner keeps authority over combat and emergency movement.
        if (1 <= self._wave <= 10 and ed0 >= 17 and bd0 >= 18
                and not (in_iframes or ring_cage or slash_active or windups
                         or self.pursuers or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit","pickup_gold","seek_fruit","egg_lane")
                and best_dir != (0.,0.)):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.collect_decision = carbon_sweep.sweep(
                self, percept, self._last_dir, speed_g, limits, base, totals)
            if self.collect_decision:
                best_dir = _DIRS_8[self.collect_decision['direction']][:2]
                best_reason = "collect_lane"
        else:
            self._material_goal = None
        if (not self.collect_decision and self._wave <= 10 and self._collect_clear_since is not None
                and t_now - self._collect_clear_since >= .10
                and not in_iframes and not ring_cage
                and best_reason in ("orbit", "pickup_gold") and not self.route_decision
                and best_dir != (0., 0.)):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.collect_decision = carbon_collect.lane(
                percept, self._wave, self._last_dir, speed_g, limits, base, totals)
            if self.collect_decision:
                best_dir = _DIRS_8[self.collect_decision['direction']][:2]
                best_reason = "collect_lane"
        self._last_dir = best_dir
        return best_dir[0], best_dir[1], best_reason
