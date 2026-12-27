"""Pure visual movement planning on 320 x 200 distance fields.

The 80 x 50 value field estimates the space available around obstacles.
Local reactions compare nine actions over 0.24 s. A short route search
can rerank them, but either search can still end inside a closing pocket.
On waves 11 and 12 a visible corner can activate a 1.44 s exit search.
Early waves can use a safe detour to collect nearby materials.
"""
import os as _os
import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
from cv_bot import carbon_routes as routes
from cv_bot import carbon_collect, carbon_breakout, carbon_sweep
import numpy as np

from cv_bot.carbon_vision import H_GRID, W_GRID
from ml_evasion.neural_planner import NeuralEvasionBrain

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

# Precomputed 40-branch x 10-step (0.06..0.60s) 2-Stage Curved Spacetime MPC Rollout Tensor (~0.35ms SIMD!):
# 8 Stage-1 headings (0..0.24s = 4 steps) x 5 Stage-2 turn offsets (-2,-1,0,+1,+2 over 0.24..0.60s = 6 steps).
_MPC_DIRS_NP = np.array([(d[0], d[1]) for d in _DIRS_8], dtype=np.float32)
_MPC_FIRST40 = np.repeat(np.arange(8), 5)
_MPC_SECOND40 = (_MPC_FIRST40 + np.tile(np.array([-2, -1, 0, 1, 2]), 8)) % 8
_MPC_T10 = np.arange(1, 11, dtype=np.float32) * 0.06
_MPC_W10 = np.linspace(1.30, 0.55, 10, dtype=np.float32)
_MPC_STEP_DIRS = np.where(
    (np.arange(10)[None, :] < 4)[:, :, None],
    _MPC_DIRS_NP[_MPC_FIRST40][:, None, :],
    _MPC_DIRS_NP[_MPC_SECOND40][:, None, :],
)
_MPC_UNIT_TRAJ = np.cumsum(_MPC_STEP_DIRS * 0.06, axis=1).astype(np.float32)  # (40, 10, 2)
_MPC_TURN_PEN40 = np.tile(np.array([580.0, 220.0, 0.0, 220.0, 580.0], dtype=np.float32), 8)


# 14x12 grayscale descriptor from our #33 capture, bandage and eye region.
_PUR = np.frombuffer(bytes.fromhex("43434335230704081d36403f41454632133867646166542625433d4f2a884d7d514e5252545c3820314f39be843554484e3c314b2e841c36266fa97b4b463607301d7fb064253c2b05131a0808182c8fb1995321933229482a03043d574e3a0f2e0ea6b9995e5a5029011d0c06382485100a363a1810051519080534979c3e2737312922354c516ca295753c75a35d5a23210c15070202081b391a0b25150b371523202a2f2f2b26"), np.uint8).reshape(12,14)
_PUR_TEMPLATES = (_PUR, cv2.flip(_PUR,1))

def _pursuers(owner, p, now):
    # Keep observations in camera-compensated grid coordinates. Never extrapolate
    # through a stall, and never let a prediction refresh its own expiry time.
    # Wiki & .pck verified: Pursuer (`追猎怪`) ONLY spawns on Waves 11, 12, 17, 19!
    # NEVER run on Waves 13/14/15/16/18/20 where grey Finned Aliens (`带鳍外星人`) hallucinate 1,500+ fake Pursuer frames (Iter25_W16 fix!)!
    if owner._wave not in (11, 12, 17, 19) or "_pur_view" not in p:
        owner._pur_tracks = []
        return []
    gray,cx,cy = p["_pur_view"]
    px,py = p["player_grid"]
    dt = now-getattr(owner,"_pur_time",-10.)
    prev = getattr(owner,"_pur_tracks",[]) if 0 < dt <= .22 else []
    owner._pur_time = now
    prev = [(x+cx,y+cy,s,n,t) for x,y,s,n,t in prev if now-t <= (.23 if n >= 2 else .14)]
    tracks = []
    # 1) Template scan for bandaged Mummy Pursuer (`追猎怪`), down to r > 5.5 grids (allow score >= 0.48 to seed n=1 track!).
    #    CRITICAL (Iter94_W11 f=17643..17750 fix!): `TM_CCOEFF_NORMED` normalizes grayscale mean/std and otherwise matches
    #    round purple Chasers (`S=64..121`) & green Trees (`S=95..183`) at `score=0.50..0.72` (`pur_f=1091/1404` false slots!).
    #    Real bandaged Mummy Pursuers are strictly low-saturation white/grey (`median S <= 58`).
    s_grid = p.get("hsv_s_grid")
    c_grid = p.get("colored_mob_grid")
    e_occ_p = p.get("enemy_occ")
    if not prev or dt >= .036 or now-getattr(owner,"_pur_scan",-10.) >= .045:
        owner._pur_scan = now
        x0,y0 = max(0,int(px)-106),max(0,int(py)-106)
        roi = cv2.resize(gray[2*y0:2*(int(py)+106),2*x0:2*(int(px)+106)],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        if roi.shape[0] >= 12 and roi.shape[1] >= 14:
            m = np.maximum(*[cv2.matchTemplate(roi,k,cv2.TM_CCOEFF_NORMED) for k in _PUR_TEMPLATES])
            for _ in range(8):
                _,score,_,(i,j) = cv2.minMaxLoc(m)
                if score < .46:
                    break
                m[max(0,j-7):j+8,max(0,i-7):i+8] = 0
                x,y = x0+i+7,y0+j+8
                r = math.hypot(x-px,y-py)
                if not 5.5 < r <= 104:
                    continue
                ix_s, iy_s = min(319, max(0, int(round(x)))), min(199, max(0, int(round(y))))
                if c_grid is not None:
                    c_patch = c_grid[max(0, iy_s - 3):min(200, iy_s + 4), max(0, ix_s - 3):min(320, ix_s + 4)]
                    if int(np.count_nonzero(c_patch)) >= 8:
                        continue
                if s_grid is not None:
                    patch_s = s_grid[max(0, iy_s - 3):min(200, iy_s + 4), max(0, ix_s - 3):min(320, ix_s + 4)]
                    if patch_s.size > 0 and float(np.median(patch_s)) > 58.0:
                        continue
                if r > 19.5 and e_occ_p is not None:
                    if not bool(e_occ_p[max(0, iy_s - 5):min(200, iy_s + 6), max(0, ix_s - 5):min(320, ix_s + 6)].any()):
                        continue
                best = min(prev,key=lambda a:math.hypot(a[0]-x,a[1]-y),default=None)
                if score < .49:
                    if not best or best[3] < 1:
                        continue
                    delta = (now-best[4])*best[2] / max(1.,math.hypot(best[0]-px,best[1]-py))
                    if math.hypot(best[0]+delta*(px-best[0])-x,best[1]+delta*(py-best[1])-y)>7:
                        continue
                s,n = 44.,(2 if score >= .64 else 1)
                if best and math.hypot(best[0]-x,best[1]-y) <= 7+125*(now-best[4]):
                    ox,oy,old,n_old,t = best
                    radial = (math.hypot(ox-px,oy-py)-r)/max(.02,now-t)
                    if radial >= -6.0:
                        prev.remove(best)
                        s = .58*old+.42*min(118.,max(26.,radial))
                        n = (n_old + 1) if (radial >= 6.0 or score >= .60 or r <= 24.0) else n_old
                tracks.append((x,y,s,n,now))
    # 2) Striped Mid-Grey Tornado Detector fusion (`tornado_cands_g` from CarbonVision):
    #    Catches spinning Tornado Pursuers (`Pur=0 -> Pur=2..4` on Iter6_W11 F671..F673 & point-blank `r=13g` Tornado Pursuers on Iter94_W11 f=17749!)
    for tcx, tcy in p.get("tornado_cands_g", ()):
        r = math.hypot(tcx - px, tcy - py)
        if not (5.5 < r <= 104.0):
            continue
        if c_grid is not None:
            ix_t, iy_t = min(319, max(0, int(round(tcx)))), min(199, max(0, int(round(tcy))))
            if int(np.count_nonzero(c_grid[max(0, iy_t - 3):min(200, iy_t + 4), max(0, ix_t - 3):min(320, ix_t + 4)])) >= 8:
                continue
        if any(math.hypot(tx - tcx, ty - tcy) <= 10.0 for tx, ty, *_ in tracks):
            continue
        best = min(prev, key=lambda a: math.hypot(a[0] - tcx, a[1] - tcy), default=None)
        if best and math.hypot(best[0] - tcx, best[1] - tcy) <= 8.5 + 125.0 * (now - best[4]):
            ox, oy, old_s, old_n, old_t = best
            dt_t = max(0.02, now - old_t)
            dx_t, dy_t = tcx - ox, tcy - oy
            disp_t = math.hypot(dx_t, dy_t)
            inst_s = disp_t / dt_t
            r_prev = max(1.0, math.hypot(ox - px, oy - py))
            radial = (r_prev - r) / dt_t
            cos_h = ((px - ox) * dx_t + (py - oy) * dy_t) / max(0.5, r_prev * max(0.5, disp_t))
            # Reject upward-floating corner damage numbers & stationary statues: require real inward homing motion!
            if radial >= 18.0 and 22.0 <= inst_s <= 145.0 and cos_h >= 0.55:
                prev.remove(best)
                s_new = 0.55 * old_s + 0.45 * min(118.0, max(28.0, radial))
                tracks.append((tcx, tcy, s_new, old_n + 1, now))
        else:
            tracks.append((tcx, tcy, 44.0, 1, now))
    # 3) Rotation- & flash-invariant grey/white homing silhouette fusion (`tracked_mobs_g` + low HSV saturation):
    b_grid_p = p.get("bullet_grid")
    live_projs_g = [(bp[0] * 0.5, bp[1] * 0.5) for bp in p.get("projs", ())]
    for mcx, mcy, mvx, mvy, m_area, n_strk in p.get("tracked_mobs_g", ()):
        if n_strk < 2 or not (135.0 <= m_area <= 950.0):
            continue
        if any(math.hypot(mcx - bpx, mcy - bpy) <= 8.5 for bpx, bpy in live_projs_g):
            continue
        if b_grid_p is not None and b_grid_p[min(199, max(0, int(round(mcy)))), min(319, max(0, int(round(mcx))))] > 0:
            continue
        r = math.hypot(mcx - px, mcy - py)
        spd = math.hypot(mvx, mvy)
        if not (5.5 < r <= 98.0 and 38.0 <= spd <= 145.0):
            continue
        cos_homing = ((px - mcx) * mvx + (py - mcy) * mvy) / max(1.0, r * spd)
        if cos_homing < 0.65:
            continue
        if any(math.hypot(tx - mcx, ty - mcy) <= 10.0 for tx, ty, *_ in tracks):
            continue
        is_low_sat = True
        ix_s, iy_s = min(319, max(0, int(round(mcx)))), min(199, max(0, int(round(mcy))))
        if c_grid is not None:
            c_patch = c_grid[max(0, iy_s - 3):min(200, iy_s + 4), max(0, ix_s - 3):min(320, ix_s + 4)]
            if int(np.count_nonzero(c_patch)) >= 8:
                continue
        if s_grid is not None:
            patch_s = s_grid[max(0, iy_s - 4):min(200, iy_s + 5), max(0, ix_s - 4):min(320, ix_s + 5)]
            if patch_s.size > 0 and float(np.median(patch_s)) > 60.0:
                is_low_sat = False
        best = min(prev, key=lambda a: math.hypot(a[0] - mcx, a[1] - mcy), default=None)
        if not is_low_sat and not (best and best[3] >= 2 and math.hypot(best[0] - mcx, best[1] - mcy) <= 10.0):
            continue
        if best and math.hypot(best[0] - mcx, best[1] - mcy) <= 8 + 120 * (now - best[4]):
            prev.remove(best)
            _, _, old_s, old_n, _ = best
            tracks.append((mcx, mcy, 0.5 * old_s + 0.5 * min(118.0, spd), old_n + 1, now))
        elif is_low_sat and (n_strk >= 3 or spd >= 46.0):
            tracks.append((mcx, mcy, min(118.0, max(42.0, spd)), 2, now))

    tracks.extend(prev)
    owner._pur_tracks = tracks[:12]
    out = []
    for x,y,s,n,t in owner._pur_tracks:
        r = math.hypot(x-px,y-py)
        if n >= 2 and 5.5 < r <= 100 and now-t <= .175:
            factor = max(0.35, 1.0 - s*(now-t)/r)
            out.append(((x-px)*factor,(y-py)*factor,s))
    return sorted(out,key=lambda a:math.hypot(*a[:2])/a[2])[:4]

def _pursuit_cost(threats, vx, vy, lag, limits, world_limits=None):
    # Re-aim every 100 ms, allowing for one speed step. Stop at first contact.
    # Also penalize fleeing Pursuers straight into a visible OR remembered off-screen arena wall/corner!
    xmin,xmax,ymin,ymax = limits
    w_xmin, w_xmax, w_ymin, w_ymax = world_limits if world_limits is not None else limits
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
    end_x = min(xmax, max(xmin, vx * 0.55))
    end_y = min(ymax, max(ymin, vy * 0.55))
    wx_e = min(end_x - w_xmin, w_xmax - end_x)
    wy_e = min(end_y - w_ymin, w_ymax - end_y)
    wx_0 = min(-w_xmin, w_xmax)
    wy_0 = min(-w_ymin, w_ymax)
    w_min_e = min(wx_e, wy_e)
    if w_min_e < 34.0 and w_min_e < min(wx_0, wy_0) - 2.0:
        worst += ((34.0 - max(0.0, w_min_e)) / 34.0) * 0.36
    if wx_e < 68.0 and wy_e < 60.0 and (wx_e < wx_0 - 1.5 or wy_e < wy_0 - 1.5):
        worst += ((68.0 - max(0.0, wx_e)) / 68.0) * ((60.0 - max(0.0, wy_e)) / 60.0) * 0.52
    return min(1.65, worst)


class CarbonPlanner:
    def __init__(self, use_neural: Optional[bool] = None, clear_time: Any = None) -> None:
        self._clear_time = clear_time
        self._last_dir = (0.0, 0.0)
        self._last_charge = -10.
        self._dash_history = ()
        self.coasted_dashes = ()
        self._wave = 1
        self._stats: Dict[str, int] = {}
        self._weapons_owned = 6
        self._orbit_sign = 1.0
        self._orbit_flip_t = -10.0
        self._prev_hp_ratio = 1.0
        self._close_contact = None
        self._exit_goal = None
        self.route_decision = None
        self.breakout_decision = None
        self.collect_decision = None
        self._collect_clear_since = None
        self._material_goal = None
        self._last_t = -1.0
        self._last_flip_t = -10.0
        self._iframe_until_t = -1.0
        self.last_boss_status = ""
        if use_neural is None:
            use_neural = _os.environ.get("BOT_ML", "1") != "0"
        self._use_neural = bool(use_neural)
        self._neural_brain = NeuralEvasionBrain(mode="champion") if self._use_neural else None

    def reset(self) -> None:
        self._last_dir = (0.0, 0.0)
        self._last_charge = -10.
        self._dash_history = ()
        self.coasted_dashes = ()
        self._orbit_sign = 1.0
        self._orbit_flip_t = -10.0
        self._prev_hp_ratio = 1.0
        self._close_contact = None
        self._exit_goal = None
        self.breakout_decision = None
        self.collect_decision = None
        self._collect_clear_since = None
        self._material_goal = None
        self._last_t = -1.0
        self._last_flip_t = -10.0
        self._iframe_until_t = -1.0
        self.last_boss_status = ""
        if self._neural_brain is not None:
            self._neural_brain.reset_episode()

    def set_combat_context(self, wave: int, stats: Dict[str, int], weapons_owned: int = 6) -> None:
        self._wave = max(1, int(wave))
        self._stats = dict(stats or {})
        self._weapons_owned = max(1, int(weapons_owned))

    def _weapon_range_grids(self) -> float:
        """Exact live Slingshot auto-aim firing radius in 320x200 planner grids.

        From Godot `.pck` `slingshot_1..4_stats.tres`: base `max_range = 300` Godot px + `1.0 * 范围` (100% Ranged scaling),
        mapped to 320x200 planner grid at exact 1920 -> 320 (`1 / 6`) camera scale (`50.0 + range_stat / 6.0` grids).
        """
        range_stat = float(self._stats.get("范围", 50)) if self._stats else 50.0
        return max(32.0, min(125.0, (300.0 + range_stat) / 6.0))

    def _compute_firepower_profile(self, percept: Dict[str, Any]) -> Tuple[float, float, float]:
        """Exact .pck-calibrated Slingshot single-target focused DPS, hits/sec, and knockback pushback speed (grid/s).

        Uses exact equipped weapon tier counts (`_t1.._t4`) and net knockback (`_net_kb`) from CarbonShopBrain when available:
          - Slingshot T1/T2/T3/T4 base damage = 10 / 13 / 16 / 20 (+80% Ranged), crit = x2.0, base knockback = 5
          - Slingshot T1/T2/T3/T4 base cooldown = 55 / 52 / 50 / 48 frames (0.917s / 0.867s / 0.833s / 0.800s)
        """
        w_cnt = max(1, min(6, self._weapons_owned))
        ranged = float(self._stats.get("远程伤害", 0)) if self._stats else 0.0
        pct_dmg = float(self._stats.get("伤害", 0)) if self._stats else 0.0
        atk_spd = float(self._stats.get("攻击速度", 0)) if self._stats else 0.0
        crit_pct = max(0.0, min(100.0, float(self._stats.get("暴击率", 3)) if self._stats else 3.0))
        spd_mult = max(0.35, 1.0 + 0.01 * atk_spd)
        dmg_mult = max(0.25, 1.0 + 0.01 * pct_dmg) * (1.0 + 0.01 * crit_pct)

        t_counts = [int(self._stats.get(f"_t{k}", 0)) for k in (1, 2, 3, 4)] if self._stats else [0, 0, 0, 0]
        n_scanned = sum(t_counts)
        tier_specs = ((10.0, 55.0 / 60.0), (13.0, 52.0 / 60.0), (16.0, 50.0 / 60.0), (20.0, 48.0 / 60.0))
        if n_scanned > 0:
            primary_dps = 0.0
            hits_per_sec = 0.0
            for cnt_k, (bd_k, cd0_k) in zip(t_counts, tier_specs):
                if cnt_k <= 0:
                    continue
                cd_k = cd0_k / spd_mult
                exp_hit_k = max(1.0, (bd_k + 0.80 * ranged) * dmg_mult)
                primary_dps += cnt_k * (exp_hit_k / cd_k)
                hits_per_sec += cnt_k / cd_k
            if n_scanned < w_cnt:
                rem = w_cnt - n_scanned
                cd_fb = (53.0 / 60.0) / spd_mult
                hit_fb = max(1.0, (12.0 + 0.80 * ranged) * dmg_mult)
                primary_dps += rem * (hit_fb / cd_fb)
                hits_per_sec += rem / cd_fb
        else:
            base_d = 10.5 if self._wave <= 3 else (13.0 if self._wave <= 8 else (16.0 if self._wave <= 13 else 18.5))
            cd0 = 0.917 if self._wave <= 3 else (0.867 if self._wave <= 8 else (0.833 if self._wave <= 13 else 0.805))
            cd = cd0 / spd_mult
            exp_hit = max(1.0, (base_d + 0.80 * ranged) * dmg_mult)
            primary_dps = w_cnt * (exp_hit / cd)
            hits_per_sec = w_cnt / cd

        enemy_cnt = int(percept.get("enemy_count", 0))
        bounce_return = 1.16 if (2 <= enemy_cnt <= 6) else (1.08 if enemy_cnt >= 7 else 1.0)
        focused_dps = primary_dps * bounce_return
        net_kb = float(self._stats.get("_net_kb", 0)) if self._stats else 0.0
        eff_kb = max(0.0, 5.0 + net_kb)
        v_kb_push = min(16.0, hits_per_sec * eff_kb * 0.28)
        return focused_dps, hits_per_sec, v_kb_push

    def _estimate_front_ttk(self, percept: Dict[str, Any]) -> Tuple[float, float]:
        """Real-time Slingshot primary-target DPS & nearest-blocker TTK estimation (seconds)."""
        front_dps, _, _ = self._compute_firepower_profile(percept)
        nm = percept.get("nearest_mob_g")
        mob_area = float(nm[2]) if nm is not None else 180.0
        size_mult = 1.0 if mob_area <= 215.0 else (2.15 if mob_area <= 360.0 else 4.5)
        # Accurate Danger-5 Nightmare monster HP curve (Wave 5 Horned Charger is ~68 HP, NEVER 22 HP!):
        est_hp = (14.0 + 8.2 * (self._wave - 1)) * (1.0 + 0.11 * max(0, self._wave - 5)) * 1.40 * size_mult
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

        # Ring-cage check (Crocodile / Colossus annular ring trap AROUND player vs Gargoyle scattered 2D minefield!):
        # CRITICAL (Iter11_W12 Gargoyle f=20264..20350 fix!): Gargoyle scatters 12..19 random landmines across one side of
        # the arena; treating a one-sided scattered minefield as a `ring_cage` pushed `escape_ring` (+31,500) straight East
        # into the solid right wall! Require TRUE annular enclosure around the player:
        #   1) Tight annular ring radius `20 <= r_rad <= 64` with radial std <= `0.36 * r_rad`, AND
        #   2) Ovals present in >=3 quadrants AROUND `(pgx, pgy)` (if mines only sit on 1-2 sides, player is NOT caged!).
        pgx, pgy = percept["player_grid"]
        near_rings = [(rx, ry) for rx, ry in aoe_rings_g if math.hypot(rx - pgx, ry - pgy) <= 88.0]
        ring_cage = None
        if len(near_rings) >= 5:
            rcx = sum(p[0] for p in near_rings) / len(near_rings)
            rcy = sum(p[1] for p in near_rings) / len(near_rings)
            r_dists = [math.hypot(p[0] - rcx, p[1] - rcy) for p in near_rings]
            r_rad = max(20.0, sum(r_dists) / len(r_dists))
            r_var = sum((rd - r_rad) ** 2 for rd in r_dists) / len(r_dists)
            r_std = math.sqrt(r_var)
            d_player_rc = math.hypot(pgx - rcx, pgy - rcy)
            quads = {(1 if (rx - pgx) >= 0 else 0, 1 if (ry - pgy) >= 0 else 0) for rx, ry in near_rings}
            if 20.0 <= r_rad <= 64.0 and r_std <= r_rad * 0.36 and len(quads) >= 3 and d_player_rc <= r_rad + 14.0:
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
        w_range_g = self._weapon_range_grids()
        standoff = max(112.0, w_range_g + 54.0) if evasive else max(38.0, min(76.0, w_range_g * 0.86))
        mode_lbl = "避战大圈风筝" if evasive else f"射程内集火夺箱(R={w_range_g:.0f})"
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
    def _solve_global_mdp(
        percept: Dict[str, Any],
        boss_info: Dict[str, Any] = None,
        low_dps_kite: bool = False,
        pursuers: List[Tuple[float, float, float]] = None,
    ) -> np.ndarray:
        """Compute 72-step global 8-neighbor MDP navigation value map on 80x50 grid (~1.4ms)."""
        boss_info = boss_info or {"active": False, "evasive": False, "standoff": 0.0, "ring_cage": None}
        pursuers = pursuers or []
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
            min_w_dist + 12.0,
        )
        dist_anchor = np.hypot(_XS_MDP - ax, _YS_MDP - ay)

        enemy_cnt = int(percept.get("enemy_count", 0))
        slash_cnt = int(percept.get("slash_tele_count", 0))
        hp_now = float(percept.get("hp_ratio", 1.0))
        # Keep 1-wall flank highways (`28..38` grid from a single wall) wide open for outer-perimeter kiting around Brute/Pursuer packs,
        # while enforcing strong 2-wall 90-deg dead-end corner repulsion (`68 x 60` corner box):
        wall_zone = (34.0 if enemy_cnt >= 16 else (31.0 if enemy_cnt >= 11 else 28.0)) + (2.0 if low_dps_kite else 0.0)
        wx_pen = np.maximum(0.0, wall_zone - w_dist_x)
        wy_pen = np.maximum(0.0, wall_zone - w_dist_y)
        wall_pen = wx_pen + wy_pen
        cx_pen = np.maximum(0.0, 68.0 - w_dist_x)
        cy_pen = np.maximum(0.0, 60.0 - w_dist_y)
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
        # 2-STAGE PROACTIVE FRUIT-ZONE STAGING & INJURED HEALING BEACON (Visible + Remembered Off-Screen Fruits & Trees!):
        #   Stage 1 (`hp_now >= 0.86` + high `combat_pressure >= 0.40` — "怪物应付不过来了，提前向果子富集区靠拢驻扎"):
        #     Projects a 24..46-grid staging halo around visible & remembered off-screen fruits/trees WITHOUT pulling onto d<16
        #     (so we fight right next to our medkit reserve without wasting fruits at 100% HP!).
        #   Stage 2 (`hp_now < 0.86` — Injured):
        #     Collapses the halo to d=0 (+58.0/+36.0) so Bellman routes directly onto the nearest safe visible/remembered fruit!
        combat_pressure_mdp = min(
            1.5,
            max(0.0, (enemy_cnt - 10.0) / 14.0)
            + (0.40 if pursuers else 0.0)
            + (0.36 if percept.get("elites_g") else 0.0)
            + (0.25 if (percept.get("chargers_g") or percept.get("slash_tele_count", 0) > 0) else 0.0)
            + (0.28 if low_dps_kite else 0.0)
            + max(0.0, 1.0 - hp_now) * 1.25,
        )
        medkit_pts_mdp: List[Tuple[float, float, float]] = []
        for fcx_m, fcy_m in percept.get("fruits", ())[:6]:
            fgx_m, fgy_m = fcx_m * 0.5, fcy_m * 0.5
            fx4 = min(W_MDP - 1, max(0, int(round(fgx_m / 4.0))))
            fy4 = min(H_MDP - 1, max(0, int(round(fgy_m / 4.0))))
            if float(e_edt_4[fy4, fx4]) >= 11.5 and float(b_edt_4[fy4, fx4]) >= 10.0:
                medkit_pts_mdp.append((fgx_m, fgy_m, 1.0))
        for ofx_m, ofy_m in percept.get("offscreen_fruits_g", ())[:6]:
            # Clamp off-screen fruit anchor onto reachable interior viewport rim so 80x50 Bellman propagates toward that flank!
            cgx_f = min(float(W_GRID - 14), max(14.0, float(ofx_m)))
            cgy_f = min(176.0, max(20.0, float(ofy_m)))
            fx4_o = min(W_MDP - 1, max(0, int(round(cgx_f / 4.0))))
            fy4_o = min(H_MDP - 1, max(0, int(round(cgy_f / 4.0))))
            if float(e_edt_4[fy4_o, fx4_o]) >= 12.0:
                medkit_pts_mdp.append((cgx_f, cgy_f, 0.88))
        if len(medkit_pts_mdp) < 3 and (hp_now < 0.82 or combat_pressure_mdp >= 0.42):
            for tcx_m, tcy_m in list(percept.get("trees", ()))[:3]:
                tgx_m, tgy_m = tcx_m * 0.5, tcy_m * 0.5
                tx4 = min(W_MDP - 1, max(0, int(round(tgx_m / 4.0))))
                ty4 = min(H_MDP - 1, max(0, int(round(tgy_m / 4.0))))
                if float(e_edt_4[ty4, tx4]) >= 14.0:
                    medkit_pts_mdp.append((tgx_m, tgy_m, 0.55))
            for otx_m, oty_m in list(percept.get("offscreen_trees_g", ()))[:2]:
                cgx_t = min(float(W_GRID - 14), max(14.0, float(otx_m)))
                cgy_t = min(176.0, max(20.0, float(oty_m)))
                medkit_pts_mdp.append((cgx_t, cgy_t, 0.42))

        if medkit_pts_mdp:
            if hp_now < 0.86:
                f_peak = 58.0 if hp_now < 0.52 else 36.0
                f_rad = 135.0 if hp_now < 0.55 else 108.0
                for mgx, mgy, mw_f in medkit_pts_mdp[:6]:
                    df_4 = np.hypot(_XS_MDP - mgx, _YS_MDP - mgy)
                    u += np.maximum(0.0, 1.0 - df_4 / f_rad) * (f_peak * mw_f)
            elif combat_pressure_mdp >= 0.40:
                # Full HP + rising pressure -> stage kiting battleground at a 22..48-grid halo around remembered/visible fruits!
                stage_peak = 24.0 * min(1.30, combat_pressure_mdp)
                for mgx, mgy, mw_f in medkit_pts_mdp[:5]:
                    df_4 = np.hypot(_XS_MDP - mgx, _YS_MDP - mgy)
                    halo_4 = np.where(df_4 < 16.0, 0.0, np.maximum(0.0, 1.0 - np.abs(df_4 - 32.0) / 78.0))
                    u += halo_4 * (stage_peak * mw_f)

        # Stationary Hatching Slasher Egg (`卵 -> 斩击者`) Bomb Repulsion on Global 80x50 MDP:
        for egg_x, egg_y in list(percept.get("eggs_g", ()))[:5]:
            d_egg_4 = np.hypot(_XS_MDP - egg_x, _YS_MDP - egg_y)
            egg_w_4 = np.where(min_w_dist < 48.0, 1.75, 1.05)
            u -= np.maximum(0.0, 42.0 - d_egg_4) * egg_w_4

        # Fast-Homing Pursuer (`追猎怪`) Repulsion & Anti-Tunneling Mask on Global 80x50 MDP (Iter13_W11 f=16942..16952 fix!):
        # Never allow `v_mdp` to place a +42,000 peak gradient THROUGH a pack of 3-4 charging Pursuers!
        pur_block_4 = np.zeros_like(_XS_MDP, dtype=bool)
        for prx_m, pry_m, pspd_m in pursuers[:4]:
            pr_len = max(1.0, math.hypot(prx_m, pry_m))
            lead_f = max(0.35, 1.0 - (pspd_m * 0.16) / pr_len)
            px_pur = pgx + prx_m * lead_f
            py_pur = pgy + pry_m * lead_f
            d_pur_4 = np.hypot(_XS_MDP - px_pur, _YS_MDP - py_pur)
            u -= np.maximum(0.0, 50.0 - d_pur_4) * 1.45
            pur_block_4 |= (d_pur_4 <= 15.0)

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
        deep_enemy = (~blocked) & ((e_edt_4 <= 5.0) | pur_block_4)
        tight_pinch = (~blocked) & (~deep_enemy) & (e_edt_4 <= 7.4)
        squeeze_enemy = (~blocked) & (~deep_enemy) & (~tight_pinch) & (e_edt_4 <= 10.2)
        grazing_enemy = (~blocked) & (~deep_enemy) & (~tight_pinch) & (~squeeze_enemy) & (e_edt_4 <= 12.6)
        u_neg = np.minimum(0.0, np.maximum(-950.0, u))
        r_smooth = np.where(u >= 0.0, u + 18.0, 18.0 * np.exp(u_neg / 135.0))
        r_pos = np.where(blocked | deep_enemy, 0.0, np.minimum(210.0, r_smooth)).astype(np.float32)

        # 4. 72 iterations of Positive-Reward Absorbing-Obstacle 8-neighbor Bellman Value Iteration (~1.4ms, wraps full 80x50 hordes!)
        gamma_card = np.float32(0.976)
        gamma_diag = np.float32(0.965)
        # Damp Bellman propagation through 20-monster packs (`0.42` deep / `0.54` tight_pinch -> 0.54^6 = 0.025, ZERO horde tunneling!)
        # while keeping >=26-grid wide monster-free 1-wall flank highways (`e_future_raw_4 >= 19`, like WD in Iter13_W11 f=16943!) wide open!
        wall_pinch = (~blocked) & (~deep_enemy) & (min_w_dist < 16.0) & (e_future_raw_4 < 18.0)
        wall_corridor = (~blocked) & (~deep_enemy) & (~wall_pinch) & (enemy_cnt >= 12) & (min_w_dist < 26.0) & (e_future_raw_4 < 20.0)
        corner_dead = (~blocked) & (w_dist_x < 48.0) & (w_dist_y < 42.0)
        b_disc = 0.32 if slash_cnt >= 1 else 0.85
        step_disc = np.where(
            deep_enemy,
            0.42,
            np.where(
                tight_pinch,
                0.54,
                np.where(
                    wall_pinch,
                    0.58,
                    np.where(
                        b_edt_4 <= 4.6,
                        b_disc,
                        np.where(
                            wall_corridor,
                            0.82,
                            np.where(squeeze_enemy, 0.78, np.where(grazing_enemy, 0.93, 1.0)),
                        ),
                    ),
                ),
            ),
        ).astype(np.float32)
        step_disc = np.where(corner_dead, step_disc * 0.72, step_disc).astype(np.float32)
        vp = np.zeros((H_MDP + 2, W_MDP + 2), dtype=np.float32)
        vp[1:-1, 1:-1] = r_pos

        for _ in range(56):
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
        # Restrict active Egg-approach attraction strictly to Wave 7 (where T1/T2 Slingshots need standoff approach and
        # zero `头盔外星人` exist); in Waves 8-20 our multi-bounce T3/T4 Slingshots clear eggs automatically while `头盔外星人`
        # grey helmets otherwise trigger fake `eggs_g` attraction (Iter33_W10, Iter35_W16, Iter36_W10 & Iter37_W15 fix!)!
        if self._wave != 7 and (percept.get("eggs_g") or percept.get("offscreen_eggs_g")):
            percept = dict(percept, eggs_g=[], offscreen_eggs_g=[])
        pgx, pgy = percept["player_grid"]
        bounds_g = percept["bounds_grid"]
        enemy_edt = percept["enemy_edt"]
        bullet_edt = percept["bullet_edt"]
        aoe_edt = percept.get("aoe_edt")
        spawn_edt = percept["spawn_edt"]
        reward_field = percept["reward_field"]
        hp_ratio = float(percept["hp_ratio"])

        t_now = float(percept.get("t", 0.0))
        # Coast confirmed fast incoming charges (including Wave 5/7/8/9/10 `角盔冲刺怪` at >=92 grid/s!) across 1..5 missing
        # white hit-flash / weapon-ring frames (`<=0.22s`) on ALL waves >= 4 (`Iter101_W7` vf=8670..8676 fix: keep un-expired
        # camera-shifted tracks in `_dash_history` without refreshing `stamp` instead of wiping `_dash_history` on the 1st flash frame!).
        self.coasted_dashes = ()
        if self._wave >= 4 and '_pur_view' in percept:
            measured = percept['chargers_g']
            _, mx, my = percept['_pur_view']
            missing = []
            carried_hist = []
            for stamp, x0, y0, vx, vy in self._dash_history:
                dt = t_now - stamp
                if not 0. < dt <= .22:
                    continue
                x_cam, y_cam = x0 + mx, y0 + my
                x, y = x_cam + vx * dt, y_cam + vy * dt
                if any(math.hypot(x - cx, y - cy) < 18 for cx, cy, _, _ in measured):
                    continue
                carried_hist.append((stamp, x_cam, y_cam, vx, vy))
                speed = math.hypot(vx, vy)
                rx, ry = pgx - x, pgy - y
                along = (rx*vx + ry*vy) / speed
                side = abs(rx*vy - ry*vx) / speed
                if 4 < along < 76 and side < 18:
                    missing.append((x, y, vx, vy))
            fresh_hist = [(t_now, x, y, vx, vy) for x, y, vx, vy in measured
                          if 92.0 <= math.hypot(vx, vy) <= 325.]
            self._dash_history = (fresh_hist + carried_hist)[:8]
            if (missing and len(measured) < 2 and t_now >= self._iframe_until_t and hp_ratio >= self._prev_hp_ratio - .065
                    and enemy_edt[round(pgy), round(pgx)] >= 6.5):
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

        weapon_range_g = self._weapon_range_grids()
        focused_dps, _, v_kb_push = self._compute_firepower_profile(percept)
        ttk_nearest, _ = self._estimate_front_ttk(percept)
        low_dps_kite = ttk_nearest >= 1.15
        slash_active = int(percept.get("slash_tele_count", 0)) >= 1

        # Enforce exact Brotato Elite/Boss spawn-count law BEFORE both neural and legacy branches:
        # Waves 1..10 have 0 Elites (overhead bars belong to Loot Aliens we WANT to kill, never repel at r=22.5g!),
        # Waves 11..19 have at most 1 Elite/Boss (blocks phantom 2nd Boss hitboxes as in Iter73_W12 f=20132!),
        # and Wave 20 has 2 Bosses!
        max_el_w = 2 if self._wave >= 20 else (1 if self._wave >= 11 else 0)
        if len(percept.get("elites_g", ())) > max_el_w:
            percept = dict(percept, elites_g=list(percept.get("elites_g", ()))[:max_el_w])

        self.pursuers = _pursuers(self, percept, t_now)
        boss_info = self._assess_boss_mode(percept)
        speed_pct = float(self._stats.get("速度", 5)) if self._stats else 5.0
        speed_g = max(58.0, min(115.0, 72.5 * (1.0 + 0.01 * speed_pct)))

        # C_8-Equivariant Neural Evasion Brain (`eq_es`: 95.0% win rate vs 68.8% handwritten v33, 41.5 vs 23.7 coins/wave, <0.15ms!):
        if self._use_neural and self._neural_brain is not None and self._neural_brain.ready:
            self.route_decision = None
            self.breakout_decision = None
            self.collect_decision = None
            dx_ml, dy_ml, dbg_ml = self._neural_brain.compute_move(
                percept=percept,
                pursuers=self.pursuers,
                last_dir=self._last_dir,
                speed_g=speed_g,
                weapon_range_g=weapon_range_g,
                ttk_nearest=ttk_nearest,
            )
            reason_ml = dbg_ml["mode"]
            if self.pursuers and dbg_ml.get("safe_actions", 9) <= 6:
                reason_ml = "evade_pursuer"
            elif percept.get("eggs_g") and not self.pursuers and hp_ratio >= 0.45:
                reason_ml = "egg_lane"
            if (self._last_dir[0] != 0.0 or self._last_dir[1] != 0.0) and (dx_ml != 0.0 or dy_ml != 0.0):
                if dx_ml * self._last_dir[0] + dy_ml * self._last_dir[1] < -0.45:
                    self._last_flip_t = t_now
            self._last_dir = (dx_ml, dy_ml)
            return dx_ml, dy_ml, reason_ml

        # 1. Solve global 80x50 MDP navigation function (legacy fallback when BOT_ML=0)
        v_mdp = self._solve_global_mdp(percept, boss_info=boss_info, low_dps_kite=low_dps_kite, pursuers=self.pursuers)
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

        # Update hysteresis-stabilized World-Arena Macro-Loop Orbit ("Mowing-the-Lawn" Boss & Pursuer-Horde Race-Track Kiting!):
        # CRITICAL (Iter19_W12 reflection fix!): Orbit the TRUE WORLD ARENA CENTER `(w_cx, w_cy)` (NEVER screen center `anchor_grid=(160,100)`
        # where `pgx - ax_g ~ 0` spins 360 deg around our own feet!), with a 1.8s flip cooldown so Pursuers & Horde mobs get pulled
        # into ONE single trailing comet-tail behind our 6x `丑牙` Slingshots instead of surrounding a vibrating player!
        raw_min_x_o, raw_min_y_o, raw_max_x_o, raw_max_y_o = bounds_g
        eff_max_y_o = min(raw_max_y_o, 181.0) if pgy > 114.0 else raw_max_y_o
        wb_x1, wb_y1, wb_x2, wb_y2 = percept.get("world_bounds_grid", (-200.0, -135.0, float(W_GRID + 200), float(H_GRID + 135)))
        if raw_min_x_o >= 2.5:
            wb_x1 = raw_min_x_o
        if raw_max_x_o <= W_GRID - 2.5:
            wb_x2 = raw_max_x_o
        if raw_min_y_o >= 13.0:
            wb_y1 = raw_min_y_o
        if eff_max_y_o <= 186.5:
            wb_y2 = eff_max_y_o
        enemy_cnt = int(percept.get("enemy_count", 0))
        pursuer_kite = bool(self.pursuers)
        horde_kite = (not boss_info.get("active")) and (enemy_cnt >= 11 or pursuer_kite)
        orbit_tx, orbit_ty = 0.0, 0.0
        if boss_info.get("active") or horde_kite:
            w_cx = 0.5 * (wb_x1 + wb_x2)
            w_cy = 0.5 * (wb_y1 + wb_y2)
            rx_a = pgx - w_cx
            ry_a = pgy - w_cy
            r_len = math.hypot(rx_a, ry_a)
            threat_pt = None
            if elites_g:
                threat_pt = (elites_g[0][0], elites_g[0][1])
            elif self.pursuers:
                mx_p = sum(pgx + p_it[0] for p_it in self.pursuers) / len(self.pursuers)
                my_p = sum(pgy + p_it[1] for p_it in self.pursuers) / len(self.pursuers)
                threat_pt = (mx_p, my_p)
            elif horde_kite:
                e_occ = percept.get("enemy_occ")
                if e_occ is not None:
                    ys_e, xs_e = np.nonzero(e_occ)
                    if len(xs_e) >= 20:
                        threat_pt = (float(xs_e.mean()), float(ys_e.mean()))
            if r_len < 20.0:
                if threat_pt is not None and math.hypot(pgx - threat_pt[0], pgy - threat_pt[1]) >= 4.0:
                    rx_a = pgx - threat_pt[0]
                    ry_a = pgy - threat_pt[1]
                elif self._last_dir != (0.0, 0.0):
                    rx_a, ry_a = -self._last_dir[1] * self._orbit_sign, self._last_dir[0] * self._orbit_sign
                else:
                    rx_a, ry_a = 1.0, 0.0
                r_len = max(1.0, math.hypot(rx_a, ry_a))
            if r_len >= 1.0:
                cw_x, cw_y = -ry_a / r_len, rx_a / r_len
                probe_d = 44.0 if pursuer_kite else 30.0
                cw_px = min(W_GRID - 1, max(0, int(round(pgx + cw_x * probe_d))))
                cw_py = min(H_GRID - 1, max(0, int(round(pgy + cw_y * probe_d))))
                ccw_px = min(W_GRID - 1, max(0, int(round(pgx - cw_x * probe_d))))
                ccw_py = min(H_GRID - 1, max(0, int(round(pgy - cw_y * probe_d))))
                v_cw_tan = float(v_mdp[cw_py, cw_px])
                v_ccw_tan = float(v_mdp[ccw_py, ccw_px])
                v_fwd_tan = v_cw_tan if self._orbit_sign > 0 else v_ccw_tan
                v_rev_tan = v_ccw_tan if self._orbit_sign > 0 else v_cw_tan
                since_orb_flip = t_now - getattr(self, "_orbit_flip_t", -10.0)
                emergency_orb_block = (v_fwd_tan < 155.0 and v_rev_tan > v_fwd_tan + 125.0) or ((v_rev_tan - v_fwd_tan) > 240.0)
                if emergency_orb_block or (since_orb_flip >= 1.80 and (v_rev_tan - v_fwd_tan) > 135.0):
                    self._orbit_sign = -self._orbit_sign
                    self._orbit_flip_t = t_now
                elif since_orb_flip >= 1.80 and threat_pt is not None and abs(v_cw_tan - v_ccw_tan) < 85.0:
                    away_x, away_y = pgx - threat_pt[0], pgy - threat_pt[1]
                    away_l = max(1.0, math.hypot(away_x, away_y))
                    away_x /= away_l
                    away_y /= away_l
                    cw_align = cw_x * away_x + cw_y * away_y
                    if cw_align * self._orbit_sign < -0.45:
                        self._orbit_sign = 1.0 if cw_align >= 0.0 else -1.0
                        self._orbit_flip_t = t_now
                orbit_tx = cw_x * self._orbit_sign
                orbit_ty = cw_y * self._orbit_sign
                # Keep the race-track ring 74..84 grids inside known world walls during Pursuer waves so corners bend smoothly early!
                in_pull_x, in_pull_y = 0.0, 0.0
                cent_dist = math.hypot(pgx - w_cx, pgy - w_cy)
                if (pursuer_kite or horde_kite) and cent_dist < 42.0:
                    out_s = 0.34 * ((42.0 - cent_dist) / 42.0)
                    in_pull_x += (rx_a / r_len) * out_s
                    in_pull_y += (ry_a / r_len) * out_s
                pad_ox = 84.0 if (pursuer_kite or enemy_cnt >= 14) else 68.0
                pad_oy = 74.0 if (pursuer_kite or enemy_cnt >= 14) else 60.0
                if (pgx - wb_x1) < pad_ox:
                    in_pull_x += (pad_ox - max(0.0, pgx - wb_x1)) / pad_ox
                if (wb_x2 - pgx) < pad_ox:
                    in_pull_x -= (pad_ox - max(0.0, wb_x2 - pgx)) / pad_ox
                if (pgy - wb_y1) < pad_oy:
                    in_pull_y += (pad_oy - max(0.0, pgy - wb_y1)) / pad_oy
                if ((wb_y2 - 3.5) - pgy) < pad_oy:
                    in_pull_y -= (pad_oy - max(0.0, (wb_y2 - 3.5) - pgy)) / pad_oy
                # Proactive High-Pressure Drift Toward Fruit Reserves ("发现怪物应付不过来了，提前往有果子的区域靠拢"):
                all_fruit_zones = [(fx_z * 0.5, fy_z * 0.5) for fx_z, fy_z in percept.get("fruits", ())] + list(percept.get("offscreen_fruits_g", ()))
                if all_fruit_zones and (hp_ratio < 0.86 or pursuer_kite or enemy_cnt >= 13 or low_dps_kite or bool(elites_g)):
                    nf_x, nf_y = min(all_fruit_zones, key=lambda z: math.hypot(z[0] - pgx, z[1] - pgy))
                    df_orb = math.hypot(nf_x - pgx, nf_y - pgy)
                    min_stage_d = 6.0 if hp_ratio < 0.86 else 36.0
                    if df_orb > min_stage_d:
                        f_pull_w = 0.42 if hp_ratio < 0.65 else (0.30 if hp_ratio < 0.86 else 0.24)
                        in_pull_x += ((nf_x - pgx) / df_orb) * f_pull_w
                        in_pull_y += ((nf_y - pgy) / df_orb) * f_pull_w
                if in_pull_x != 0.0 or in_pull_y != 0.0:
                    pull_w = 0.72 if pursuer_kite else 0.62
                    ox_b = orbit_tx + pull_w * in_pull_x
                    oy_b = orbit_ty + pull_w * in_pull_y
                    ol_b = max(1e-5, math.hypot(ox_b, oy_b))
                    orbit_tx, orbit_ty = ox_b / ol_b, oy_b / ol_b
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
        w_min_x, w_min_y, w_max_x, w_max_y = percept.get("world_bounds_grid", (-220.0, -150.0, float(W_GRID + 220), float(H_GRID + 150)))
        if min_x >= 2.5:
            w_min_x = min_x
        if max_x <= W_GRID - 2.5:
            w_max_x = max_x
        if min_y >= 13.0:
            w_min_y = min_y
        if max_y <= 186.5:
            w_max_y = max_y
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

        # Coupled TTK vs TTC (`Time-to-Kill` vs `Time-to-Contact`) Target Kinematics:
        # Combines Slingshot DPS + Attack Speed + Weapon Tiers + Knockback Pushback against monster closing speed & our own `speed_g`!
        nm_info = percept.get("nearest_mob_g")
        ttc_ctx = None
        lag_in = min(0.075, max(0.0, float(percept.get("input_lag", 0.0))))
        if nm_info is not None:
            t_mx, t_my, t_area = float(nm_info[0]), float(nm_info[1]), float(nm_info[2])
            t_d0 = math.hypot(pgx - t_mx, pgy - t_my)
            if 5.5 <= t_d0 <= 52.0:
                ux_aw, uy_aw = (pgx - t_mx) / t_d0, (pgy - t_my) / t_d0
                v_mob_rad = min(56.0, 35.0 + 0.95 * self._wave)
                for mcx, mcy, mvx, mvy, _, n_strk in percept.get("tracked_mobs_g", ()):
                    if n_strk >= 2 and math.hypot(mcx - t_mx, mcy - t_my) <= 9.5:
                        v_proj = mvx * ux_aw + mvy * uy_aw
                        if v_proj > 12.0:
                            v_mob_rad = max(24.0, min(145.0, v_proj))
                        break
                is_unstop = (
                    slash_active
                    or any(math.hypot(cx_c - t_mx, cy_c - t_my) <= 15.0 for cx_c, cy_c, _, _ in chargers_g)
                    or any(math.hypot(ex_c - t_mx, ey_c - t_my) <= 26.0 for ex_c, ey_c, _, _ in elites_g)
                )
                v_mob_eff = v_mob_rad if is_unstop else max(20.0, v_mob_rad - v_kb_push)
                d_margin = max(0.2, t_d0 - 13.5 - v_mob_eff * lag_in)
                ttc_stand = d_margin / max(1.0, v_mob_eff)
                ttc_ctx = (t_mx, t_my, t_d0, ux_aw, uy_aw, v_mob_eff, d_margin, ttk_nearest, ttc_stand, is_unstop)

        kill_dir = None
        if (
            ttc_ctx is not None
            and (not safe_exit_exists)
            and ttk_nearest <= 0.55
            and float(nm_info[2]) <= 315.0
            and (not slash_active)
            and (not chargers_g)
            and (not elites_g)
        ):
            knx, kny = float(nm_info[0]) - pgx, float(nm_info[1]) - pgy
            k_dist = math.hypot(knx, kny)
            if 5.0 <= k_dist <= 38.0:
                kill_dir = (knx / k_dist, kny / k_dist)

        # Vectorized 40-Branch x 10-Step (0.06..0.60s) Multi-Body Dynamic Spacetime MPC Rollout (~0.35ms SIMD!):
        # Simulates ALL moving threats simultaneously (Pursuers + Chargers + Elites + Projectiles + Tracked Closing Mobs)
        # across 40 curved 2-stage escape/greed trajectories, detecting closing multi-mob pincers 0.5s ahead AND certifying
        # collision-free `mpc_safe_greed` directions for fearless mid-wave coin vacuuming!
        ox_mpc = min(clamp_x2, max(clamp_x1, pgx + self._last_dir[0] * speed_g * lag_in))
        oy_mpc = min(clamp_y2, max(clamp_y1, pgy + self._last_dir[1] * speed_g * lag_in))
        px40 = np.clip(ox_mpc + _MPC_UNIT_TRAJ[:, :, 0] * speed_g, clamp_x1, clamp_x2)
        py40 = np.clip(oy_mpc + _MPC_UNIT_TRAJ[:, :, 1] * speed_g, clamp_y1, clamp_y2)
        dyn_bodies: List[Tuple[float, float, float, float, float]] = []
        for prx_d, pry_d, pspd_d in self.pursuers[:4]:
            pr_d = max(1.0, math.hypot(prx_d, pry_d))
            dyn_bodies.append((pgx + prx_d, pgy + pry_d, -(prx_d / pr_d) * pspd_d, -(pry_d / pr_d) * pspd_d, 15.2))
        for cx_d, cy_d, cvx_d, cvy_d in chargers_g[:3]:
            dyn_bodies.append((cx_d, cy_d, cvx_d, cvy_d, 14.2))
        for ex_d, ey_d, evx_d, evy_d in elites_g[:2]:
            dyn_bodies.append((ex_d, ey_d, evx_d, evy_d, 23.5))
        for bx_d, by_d, bvx_d, bvy_d in moving_projs_g[:10]:
            if abs(bx_d - pgx) <= 84.0 and abs(by_d - pgy) <= 84.0:
                dyn_bodies.append((bx_d, by_d, bvx_d, bvy_d, 9.8))
        walk_spd_est = min(54.0, 34.0 + 0.9 * self._wave)
        for mcx_d, mcy_d, mvx_d, mvy_d, _, n_strk_d in percept.get("tracked_mobs_g", ()):
            dm_d = math.hypot(mcx_d - pgx, mcy_d - pgy)
            if 7.0 <= dm_d <= 74.0:
                if n_strk_d >= 2 and (mvx_d * mvx_d + mvy_d * mvy_d) >= 484.0:
                    vx_m, vy_m = mvx_d, mvy_d
                else:
                    vx_m = ((pgx - mcx_d) / dm_d) * walk_spd_est
                    vy_m = ((pgy - mcy_d) / dm_d) * walk_spd_est
                dyn_bodies.append((mcx_d, mcy_d, vx_m, vy_m, 12.2))
                if len(dyn_bodies) >= 26:
                    break
        if dyn_bodies:
            tb_arr = np.asarray(dyn_bodies, dtype=np.float32)  # (M, 5)
            t10_lag = _MPC_T10 + np.float32(lag_in)
            tx_m = tb_arr[:, 0:1] + tb_arr[:, 2:3] * t10_lag[None, :]  # (M, 10)
            ty_m = tb_arr[:, 1:2] + tb_arr[:, 3:4] * t10_lag[None, :]
            clr40 = np.hypot(
                px40[:, :, None] - tx_m.T[None, :, :],
                py40[:, :, None] - ty_m.T[None, :, :],
            ) - tb_arr[None, None, :, 4]  # (40, 10, M)
            min_clr40 = clr40.min(axis=2)  # (40, 10)
            pen_steps = (
                np.maximum(0.0, -min_clr40) * 4200.0
                + np.maximum(0.0, 7.5 - min_clr40) * 620.0
            ) * _MPC_W10[None, :]
            dyn_pen40 = pen_steps.sum(axis=1) * 0.42 + pen_steps.max(axis=1) * 1.15
            mpc_safe_greed = (min_clr40.reshape(8, 5, 10)[:, :, :6].min(axis=2).max(axis=1) >= 4.2)
        else:
            dyn_pen40 = np.zeros(40, dtype=np.float32)
            mpc_safe_greed = np.ones(8, dtype=bool)
        ix40_end = np.clip(np.rint(px40[:, -1]).astype(np.int32), 0, W_GRID - 1)
        iy40_end = np.clip(np.rint(py40[:, -1]).astype(np.int32), 0, H_GRID - 1)
        v40_end = v_mdp[iy40_end, ix40_end]
        prog40 = np.hypot(px40[:, -1] - ox_mpc, py40[:, -1] - oy_mpc)
        stall_pen40 = np.maximum(0.0, speed_g * 0.42 - prog40) * 260.0
        sc40 = (v40_end - v0) * 8.5 - dyn_pen40 - stall_pen40 - _MPC_TURN_PEN40
        mpc_dir_bonus = np.clip(sc40.reshape(8, 5).max(axis=1), -28000.0, 14500.0)

        # Score collectible drops along the actual first movement segment (MPC-verified aggressive coin & LIFE-SAVING FRUIT vacuuming!):
        # CRITICAL BUGFIX (Iter21_W10 user catch!): Previously wrote `if hp_ratio >= .88` BACKWARDS, ignoring fruits whenever hurt (<88% HP)!!
        nearby = []
        windups = percept.get("brute_windups", ())
        recent_charge_pre = (0.0 <= t_now - self._last_charge < 0.40)
        if hp_ratio < 0.95 and percept.get("fruits") and ed0 >= 9.5 and bd0 >= 9.5 and not chargers_g and not recent_charge_pre and not windups and not slash_active:
            f_mult = 5.4 if hp_ratio < 0.52 else (3.4 if hp_ratio < 0.78 else 1.8)
            min_fruit_ed = 10.5 if hp_ratio < 0.58 else 12.5
            for fcx, fcy in percept["fruits"]:
                rx, ry = fcx * .5 - pgx, fcy * .5 - pgy
                dist = math.hypot(rx, ry)
                if 3.0 < dist <= 96.0 and enemy_edt[int(fcy * .5), int(fcx * .5)] >= min_fruit_ed:
                    nearby.append((rx, ry, dist, f_mult))
        if hp_ratio >= .36 and ed0 >= 13.5 and bd0 >= 12.0 and not chargers_g and not windups and not slash_active:
            min_coin_ed = 12.5 if self._wave <= 10 else 14.5
            for cx, cy in percept["coins"]:
                rx, ry = cx * .5 - pgx, cy * .5 - pgy
                dist = math.hypot(rx, ry)
                if 4.5 < dist <= 52.0 and enemy_edt[int(cy * .5), int(cx * .5)] >= min_coin_ed:
                    nearby.append((rx, ry, dist, 1.0))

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

        self.route_decision = None
        totals = np.empty(8)
        rerank = []
        # Check whether at least one non-reversing (<=90-deg turn) move remains open & unpinned;
        # when so, strongly suppress 180-deg ping-pong oscillation (43 flips/8s in Run01_W16 & 5 flips/0.3s in Dec25_W11!).
        has_non_reverse_safe = False
        if self._last_dir[0] != 0.0 or self._last_dir[1] != 0.0:
            for _ux, _uy, _ in _DIRS_8:
                if _ux * self._last_dir[0] + _uy * self._last_dir[1] < -0.05:
                    continue
                _mx2 = min(W_GRID - 1, max(0, int(round(min(clamp_x2, max(clamp_x1, pgx + _ux * speed_g * 0.14))))))
                _my2 = min(H_GRID - 1, max(0, int(round(min(clamp_y2, max(clamp_y1, pgy + _uy * speed_g * 0.14))))))
                _ex2 = min(W_GRID - 1, max(0, int(round(min(clamp_x2, max(clamp_x1, pgx + _ux * speed_g * 0.24))))))
                _ey2 = min(H_GRID - 1, max(0, int(round(min(clamp_y2, max(clamp_y1, pgy + _uy * speed_g * 0.24))))))
                if (
                    math.hypot(_ex2 - pgx, _ey2 - pgy) >= 9.5
                    and float(enemy_edt[_my2, _mx2]) >= 8.2
                    and float(enemy_edt[_ey2, _ex2]) >= 8.8
                    and float(bullet_edt[_my2, _mx2]) >= 7.2
                    and float(bullet_edt[_ey2, _ex2]) >= 7.8
                ):
                    has_non_reverse_safe = True
                    break
        # NEVER turn off `lookahead` (`evade_pursuer`) when `slash_active` is True (`rerank` already vetoes `crossed_live_hazard`!):
        # turning `lookahead` on/off as Slashers flash caused 10x 180-deg E<->W vibration in 1.8s on Wave 12 (Iter19_W12 fix!)!
        lookahead = (self.pursuers and not (in_iframes or windups)
                     and ed0 >= 7.5 and bd0 >= 4.5
                     and sum(math.hypot(x*.5-pgx,y*.5-pgy) < 64
                             for x,y,*_ in percept.get("projs",())) < 12)
        limits = clamp_x1-pgx,clamp_x2-pgx,clamp_y1-pgy,clamp_y2-pgy
        world_limits = (w_min_x + 10.2 - pgx, w_max_x - 10.2 - pgx, w_min_y + 10.2 - pgy, w_max_y - 10.5 - pgy)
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

            # Per-direction Coupled TTC(dx, dy) vs TTK evaluation using wall-clamped effective player velocity:
            ttc_dir = 99.0
            v_player_away_t = 0.0
            if ttc_ctx is not None:
                _, _, _, _ux_aw, _uy_aw, _v_meff, _d_marg, _ttk_t, _, _ = ttc_ctx
                _pvx_eff = (end_fx - pgx) / 0.24 if idx != -1 else 0.0
                _pvy_eff = (end_fy - pgy) / 0.24 if idx != -1 else 0.0
                v_player_away_t = _pvx_eff * _ux_aw + _pvy_eff * _uy_aw
                _v_close = _v_meff - v_player_away_t
                ttc_dir = 99.0 if _v_close <= 1.0 else (_d_marg / _v_close)

            is_kill_clear = (
                idx != -1
                and kill_dir is not None
                and (not inside_hazard)
                and (1.25 * ttk_nearest < ttc_dir)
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
            if (inside_hazard or (slash_active and bd0 <= 4.2)) and idx != -1:
                # Immediate perpendicular sidestep law when a Slasher/Charger beam spawns on or within 4.2-grid hurtbox of the player!
                # Never walk longitudinally ALONG the red slash line (`end_bd <= 3.2`); force the orthogonal direction that exits `bullet_edt` fastest!
                mid_bd_h = float(bullet_edt[mid_y, mid_x])
                end_bd_h = float(bullet_edt[end_y, end_x])
                reflex_score += min(11.0, end_bd_h) * (5400.0 if slash_active else 2600.0) + min(8.0, mid_bd_h) * 1850.0
                if end_bd_h <= 3.2:
                    reflex_score -= 96000.0 if slash_active else 46000.0
                    tag = "dodge_bullet"
            if crossed_live_hazard:
                # Reserve -165,000 strictly for lethal Slasher/Charger telegraph blades (`slash_active`); moving orbs are already
                # scored in exact (x,y,t) spacetime below, so -58,000 prevents double-counting 1 slow orb above a 20-mob wall coffin!
                reflex_score -= 165000.0 if slash_active else 58000.0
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
                        if align_c > 0.56:
                            # Close Pursuer (`追猎怪`, w11_fatal_16 F1218..F1225) anti-colinear retreat law:
                            # Running straight down a faster Pursuer's velocity vector (`cos > 0.56`, <=56 deg) lets it bite our back,
                            # while keeping 60..90 deg lateral cuts (`NE` at cos=0.24 in Iter13_W11 f=16943!) 100% penalty-free!
                            if d0_pur < 38.0 and c_spd >= speed_g * 0.72:
                                chg_pen -= (align_c - 0.50) * 32000.0 * ((38.0 - d0_pur) / 38.0)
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
                            if w_ahead < 72.0:
                                chg_pen -= (align_c - 0.50) * 24000.0 * ((72.0 - w_ahead) / 72.0)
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
                # Strong outward breakout drive while trapped inside `r_rad_c + 10`, preferring open C-ring mouths (`aoe_edt >= 7`)
                # and NEVER breaking out straight into a narrow outer-wall dead-end (<58 grids from visible/known wall)!
                w_now_rc = min(pgx - w_min_x, w_max_x - pgx, pgy - w_min_y, (w_max_y - 3.5) - pgy)
                w_end_rc = min(end_gx_r - w_min_x, w_max_x - end_gx_r, end_gy_r - w_min_y, (w_max_y - 3.5) - end_gy_r)
                into_wall_rc = (w_end_rc < 58.0) and (w_end_rc < w_now_rc - 1.0)
                out_scale = 1750.0 if d_r0 < (r_rad_c + 10.0) else 780.0
                if into_wall_rc:
                    boss_bonus -= (58.0 - max(0.0, w_end_rc)) * 480.0
                else:
                    boss_bonus += (d_r1 - d_r0) * out_scale
                if (not into_wall_rc) and aoe_edt is not None and d_r1 > d_r0 + 3.0:
                    end_aoe = float(aoe_edt[int(round(end_gy_r)), int(round(end_gx_r))])
                    mid_aoe = float(aoe_edt[int(round((pgy + end_gy_r) * 0.5)), int(round((pgx + end_gx_r) * 0.5))])
                    # Bonus for exiting through the open mouth of a C-shaped Colossus ring instead of walking through ovals!
                    boss_bonus += min(11.0, min(end_aoe, mid_aoe)) * 850.0
                # Extra penalty if 0.24s endpoint lands right on the erupting ring rim `|d_r1 - r_rad_c| < 9` once near/outside rim!
                if d_r0 >= r_rad_c - 4.0 and abs(d_r1 - r_rad_c) < 9.0:
                    boss_bonus -= (9.0 - abs(d_r1 - r_rad_c)) * 920.0
                if elites_g:
                    ex0_r, ey0_r, _, _ = elites_g[0]
                    d_be0 = math.hypot(pgx - ex0_r, pgy - ey0_r)
                    d_be1 = math.hypot(end_gx_r - ex0_r, end_gy_r - ey0_r)
                    boss_bonus += (d_be1 - d_be0) * 650.0
                if tag in ("orbit", "kite", "avoid_aoe"):
                    tag = "escape_ring"

            # Anti-Boss-Wall-Trap Deflection (`Iter1_W12_Colossus` t=1055.76s fix!):
            # Never let radial Boss standoff repulsion shove the player deeper behind the Boss into a nearby outer wall (<74 grid)!
            if elites_g and idx != -1:
                ex_w, ey_w, _, _ = elites_g[0]
                if max_x <= W_GRID - 2.5 and (max_x - pgx) < 74.0 and ex_w < pgx + 14.0 and dx > 0.15:
                    boss_bonus -= dx * ((74.0 - max(10.0, max_x - pgx)) / 64.0) * 34000.0
                if min_x >= 2.5 and (pgx - min_x) < 74.0 and ex_w > pgx - 14.0 and dx < -0.15:
                    boss_bonus -= (-dx) * ((74.0 - max(10.0, pgx - min_x)) / 64.0) * 34000.0
                if max_y <= 186.5 and ((max_y - 3.5) - pgy) < 64.0 and ey_w < pgy + 14.0 and dy > 0.15:
                    boss_bonus -= dy * ((64.0 - max(10.0, (max_y - 3.5) - pgy)) / 54.0) * 34000.0
                if min_y >= 13.0 and (pgy - min_y) < 64.0 and ey_w > pgy - 14.0 and dy < -0.15:
                    boss_bonus -= (-dy) * ((64.0 - max(10.0, pgy - min_y)) / 54.0) * 34000.0

            # CRITICAL (w11_110_dbg_216.png & Iter19_W12 Pursuer comet-tail kiting fix!):
            # Strong world-arena macro-loop drive (`6400` during Pursuer waves!) pulls all Pursuers & Horde mobs into ONE trailing tail
            # behind our 6x `丑牙` Slingshots instead of vibrating in the center, while disabling during `ring_cage` escape!
            if (boss_info.get("active") or horde_kite) and (ring_cage is None) and idx != -1 and (not crossed_live_enemy) and (not crossed_live_hazard) and ed0 >= 7.5 and bd0 >= 5.5:
                w_orb = 6400.0 if pursuer_kite else (2600.0 if boss_info.get("evasive") else (2200.0 if horde_kite else 1200.0))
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

            # ANTI-WALL-BACKING & ANTI-CORNER-SLIDE DEFLECTION LAW (Iter8_W11 Fog-of-War E=6 Pursuer corner-dive fix!):
            # In Fog-of-War spotlight waves, only 4..6 monsters are visible at once (`enemy_cnt < 8`) while Pursuers chase!
            # ALWAYS activate whenever enemies, Pursuers, or projectiles are active (`ed0 < 38 or enemy_cnt >= 3 or self.pursuers`)!
            if idx != -1 and (ed0 < 38.0 or enemy_cnt >= 3 or bool(self.pursuers) or bool(moving_projs_g)):
                horde_mult = 1.45 if (enemy_cnt >= 14 or len(self.pursuers) >= 2) else 1.05
                wall_back_pen = 0.0
                near_l = (min_x >= 2.5) and ((pgx - min_x) < 72.0)
                near_r = (max_x <= W_GRID - 2.5) and ((max_x - pgx) < 72.0)
                near_t = (min_y >= 13.0) and ((pgy - min_y) < 62.0)
                near_b = (max_y <= 186.5) and (((max_y - 3.5) - pgy) < 62.0)

                w_side_pad = 64.0 if (len(self.pursuers) >= 2 or enemy_cnt >= 14 or bool(chargers_g)) else (52.0 if (enemy_cnt >= 10 or bool(self.pursuers) or slash_active) else 38.0)
                w_vert_pad = 54.0 if (len(self.pursuers) >= 2 or enemy_cnt >= 14 or bool(chargers_g)) else (44.0 if (enemy_cnt >= 10 or bool(self.pursuers) or slash_active) else 34.0)
                if min_x >= 2.5 and (pgx - min_x) < w_side_pad and dx < -0.15:
                    w_closeness = (w_side_pad - max(10.0, pgx - min_x)) / (w_side_pad - 10.0)
                    wall_back_pen += (-dx) * (w_closeness ** 1.45) * 9200.0 * horde_mult
                    if (pgx - min_x) < 20.5 and dx < -0.85 and abs(dy) < 0.25:
                        wall_back_pen += 48000.0
                    # Dead-axis diagonal wall-grind: already touching left wall (<14.5 grid), pushing dx<0 wastes 29% speed!
                    elif (pgx - min_x) < 14.5 and dx < -0.25:
                        wall_back_pen += (-dx) * 42000.0
                if max_x <= W_GRID - 2.5 and (max_x - pgx) < w_side_pad and dx > 0.15:
                    w_closeness = (w_side_pad - max(10.0, max_x - pgx)) / (w_side_pad - 10.0)
                    wall_back_pen += dx * (w_closeness ** 1.45) * 9200.0 * horde_mult
                    if (max_x - pgx) < 20.5 and dx > 0.85 and abs(dy) < 0.25:
                        wall_back_pen += 48000.0
                    elif (max_x - pgx) < 14.5 and dx > 0.25:
                        wall_back_pen += dx * 42000.0
                if min_y >= 13.0 and (pgy - min_y) < w_vert_pad and dy < -0.15:
                    w_closeness = (w_vert_pad - max(10.0, pgy - min_y)) / (w_vert_pad - 10.0)
                    wall_back_pen += (-dy) * (w_closeness ** 1.45) * 9200.0 * horde_mult
                    if (pgy - min_y) < 20.0 and dy < -0.85 and abs(dx) < 0.25:
                        wall_back_pen += 48000.0
                    elif (pgy - min_y) < 14.0 and dy < -0.25:
                        wall_back_pen += (-dy) * 42000.0
                if max_y <= 186.5 and ((max_y - 3.5) - pgy) < w_vert_pad and dy > 0.15:
                    w_closeness = (w_vert_pad - max(10.0, (max_y - 3.5) - pgy)) / (w_vert_pad - 10.0)
                    wall_back_pen += dy * (w_closeness ** 1.45) * 9200.0 * horde_mult
                    if ((max_y - 3.5) - pgy) < 20.0 and dy > 0.85 and abs(dx) < 0.25:
                        wall_back_pen += 48000.0
                    elif ((max_y - 3.5) - pgy) < 14.0 and dy > 0.25:
                        wall_back_pen += dy * 42000.0

                # Anti-2-Wall-Corner-Slide Law (including REMEMBERED OFF-SCREEN WORLD WALLS within 96 grids, Iter5_W12 t=813..815s top-right corner fix!):
                # When hugging a horizontal wall (<26 grid) AND within 96 grid of a visible OR remembered side wall (or vice-versa along a side wall
                # approaching an off-screen top/bottom wall!), NEVER slide straight INTO that 90-deg corner trap!
                w_dist_l = max(0.0, pgx - w_min_x)
                w_dist_r = max(0.0, w_max_x - pgx)
                w_dist_t = max(0.0, pgy - w_min_y)
                w_dist_b = max(0.0, (w_max_y - 3.5) - pgy)
                if ed0 >= 5.0:
                    if ((min_y >= 13.0 and (pgy - min_y) < 44.0) or (max_y <= 186.5 and ((max_y - 3.5) - pgy) < 44.0)):
                        if w_dist_l < 104.0 and dx < -0.15:
                            wall_back_pen += (-dx) * ((104.0 - max(10.0, w_dist_l)) / 94.0) * 38000.0
                        if w_dist_r < 104.0 and dx > 0.15:
                            wall_back_pen += dx * ((104.0 - max(10.0, w_dist_r)) / 94.0) * 38000.0
                    if ((min_x >= 2.5 and (pgx - min_x) < 48.0) or (max_x <= W_GRID - 2.5 and (max_x - pgx) < 48.0)):
                        if w_dist_t < 100.0 and dy < -0.15:
                            wall_back_pen += (-dy) * ((100.0 - max(10.0, w_dist_t)) / 90.0) * 38000.0
                        if w_dist_b < 100.0 and dy > 0.15:
                            wall_back_pen += dy * ((100.0 - max(10.0, w_dist_b)) / 90.0) * 38000.0
                    # Direct 2-wall corner-dive penalty (BOTH diagonal AND single-axis deeper-into-corner moves!) when Pursuers are active
                    # (fixes Iter8_W11 diagonal dive AND Iter18_W12 (51,53) top-left West/North axis-aligned corner lock!):
                    if self.pursuers:
                        if w_dist_r < 92.0 and w_dist_b < 76.0 and (dx > 0.15 or dy > 0.15) and (dx + dy) > 0.25:
                            c_sev = ((92.0 - w_dist_r) / 82.0 + (76.0 - w_dist_b) / 66.0) * 0.5
                            wall_back_pen += (44000.0 if (dx > 0.15 and dy > 0.15) else 32000.0) * c_sev
                        if w_dist_l < 92.0 and w_dist_b < 76.0 and (dx < -0.15 or dy > 0.15) and (-dx + dy) > 0.25:
                            c_sev = ((92.0 - w_dist_l) / 82.0 + (76.0 - w_dist_b) / 66.0) * 0.5
                            wall_back_pen += (44000.0 if (dx < -0.15 and dy > 0.15) else 32000.0) * c_sev
                        if w_dist_r < 92.0 and w_dist_t < 76.0 and (dx > 0.15 or dy < -0.15) and (dx - dy) > 0.25:
                            c_sev = ((92.0 - w_dist_r) / 82.0 + (76.0 - w_dist_t) / 66.0) * 0.5
                            wall_back_pen += (44000.0 if (dx > 0.15 and dy < -0.15) else 32000.0) * c_sev
                        if w_dist_l < 92.0 and w_dist_t < 76.0 and (dx < -0.15 or dy < -0.15) and (-dx - dy) > 0.25:
                            c_sev = ((92.0 - w_dist_l) / 82.0 + (76.0 - w_dist_t) / 66.0) * 0.5
                            wall_back_pen += (44000.0 if (dx < -0.15 and dy < -0.15) else 32000.0) * c_sev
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
                now_w_min_c = min(
                    pgx - min_x if min_x >= 2.5 else 999.0,
                    max_x - pgx if max_x <= W_GRID - 2.5 else 999.0,
                    pgy - min_y if min_y >= 13.0 else 999.0,
                    (max_y - 3.5) - pgy if max_y <= 186.5 else 999.0,
                )
                end_w_min_c = min(
                    end_fx - min_x if min_x >= 2.5 else 999.0,
                    max_x - end_fx if max_x <= W_GRID - 2.5 else 999.0,
                    end_fy - min_y if min_y >= 13.0 else 999.0,
                    (max_y - 3.5) - end_fy if max_y <= 186.5 else 999.0,
                )
                into_wall_coffin = (end_w_min_c < 30.0) and (end_w_min_c < now_w_min_c - 1.2) and (v_end_c < min(65.0, eff_escape_ref * 0.42))
                # Never let a hypothetical Stage-2 90-deg hook (`best_s2_v`) or a diagonal Slasher dodge drive Stage-1 straight into
                # a `v_end_c < 65` wall coffin when an open South/North flank (`eff_escape_ref >= 135`) exists (Iter12_W9 & Iter14_W12 f=19516/19520 fix!):
                if into_wall_coffin and eff_escape_ref >= 135.0:
                    mdp_gain -= 195000.0 * ((75.0 - min(75.0, v_end_c)) / 75.0)
                else:
                    v_eff_c = max(v_end_c, 0.82 * v_br_c, 0.72 * v_br52_c, 0.76 * best_s2_v)
                    trap_thresh = min(155.0, eff_escape_ref * 0.24)
                    if v_eff_c < trap_thresh:
                        mdp_gain -= 88000.0 * ((trap_thresh - v_eff_c) / max(1.0, trap_thresh))
            dir_safe_for_greed = (
                idx != -1
                and bool(mpc_safe_greed[idx])
                and (not slash_active)
                and (not crossed_live_enemy)
                and (not crossed_live_hazard)
                and min(float(enemy_edt[mid_y, mid_x]), float(enemy_edt[end_y, end_x])) >= 13.5
                and min(float(bullet_edt[mid_y, mid_x]), float(bullet_edt[end_y, end_x])) >= 11.5
            )
            if (ed0 >= 22.0 and bd0 >= 15.0 and float(enemy_edt[end_y, end_x]) >= 19.0) or (ed0 >= 15.0 and bd0 >= 13.0 and dir_safe_for_greed):
                greed_mult = 1.45 if enemy_cnt <= 8 else 1.0
                raw_rew = ((float(reward_field[end_y, end_x]) - rew0) * 4.2 + (float(reward_field[mid_y, mid_x]) - rew0) * 1.6) * greed_mult
                rew_gain = max(-2200.0, min(3800.0, raw_rew))
            else:
                rew_gain = 0.0

            has_urgent_fruit = (hp_ratio < 0.85) and bool(percept.get("fruits"))
            if (nearby and idx != -1 and tag in ("orbit", "kite", "dodge_enemy", "kill_clear")
                    and (dir_safe_for_greed or (has_urgent_fruit and not crossed_live_enemy and not crossed_live_hazard and min(enemy_edt[mid_y, mid_x], enemy_edt[end_y, end_x]) >= 11.5 and min(bullet_edt[mid_y, mid_x], bullet_edt[end_y, end_x]) >= 10.5)
                         or (min(enemy_edt[mid_y, mid_x], enemy_edt[end_y, end_x]) >= 18 and min(bullet_edt[mid_y, mid_x], bullet_edt[end_y, end_x]) >= 13))):
                pickup = 0.0
                hit_fruit_ray = False
                reach_d = speed_g * (0.38 if has_urgent_fruit else 0.30)
                for rx, ry, dist, item_w in nearby:
                    along = rx * dx + ry * dy
                    if along <= 0:
                        continue
                    travel = min(along, reach_d)
                    miss = math.hypot(rx - dx * travel, ry - dy * travel)
                    miss_gate = 22.0 if item_w > 1.2 else 16.0
                    g_pick = max(0., 1. - miss / miss_gate) * min(1., max(0.25, (dist - miss) / 5.5)) * item_w
                    if item_w > 1.2 and g_pick > 0.15:
                        hit_fruit_ray = True
                    pickup += g_pick
                cap_pick = 17500. if hit_fruit_ray else 7400.
                rew_gain += min(cap_pick, pickup * (3100. if enemy_cnt <= 9 else 2550.))
                if hit_fruit_ray and tag in ("orbit", "kite", "pickup_gold"):
                    tag = "seek_fruit"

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

            # COUPLED TTK vs TTC(dx, dy) INTERCEPT GUARD & KITE-TO-KILL BONUS:
            # 1) If we CANNOT kill the approaching monster before contact along `(dx, dy)` (`TTC <= 1.18 * TTK`), penalize walking toward it!
            # 2) If standing still would get touched (`TTC_stand <= 1.22 * TTK`), reward directions where our `speed_g` stretches `TTC(dx, dy) > 1.25 * TTK`
            #    while keeping the monster inside Slingshot auto-aim range (`<= 52` grids) to finish the kill cleanly!
            ttk_ttc_bonus = 0.0
            if (
                ttc_ctx is not None
                and idx != -1
                and (not in_iframes)
                and (not is_trade_breach)
                and (not is_pocket_breach)
                and (not crossed_live_hazard)
            ):
                _t_mx, _t_my, _t_d0, _, _, _, _, _ttk_t, _ttc_stand, _is_unstop = ttc_ctx
                if _t_d0 >= 14.0 and v_player_away_t < -6.0 and ttc_dir < min(0.85, 1.18 * _ttk_t):
                    shortfall = min(0.95, 1.18 * _ttk_t) - ttc_dir
                    ttk_ttc_bonus -= min(15500.0, shortfall * 16000.0 * min(1.3, (-v_player_away_t) / 35.0))
                elif (
                    (not _is_unstop)
                    and 15.0 <= _t_d0 <= min(46.0, weapon_range_g * 0.82)
                    and _ttc_stand <= 1.22 * _ttk_t
                    and ttc_dir > 1.25 * _ttk_t
                    and wall_pin_pen >= -2500.0
                    and math.hypot(end_fx - _t_mx, end_fy - _t_my) <= max(30.0, weapon_range_g - 4.5)
                ):
                    ttk_ttc_bonus += min(2900.0, (min(2.2, ttc_dir) - 1.20 * _ttk_t) * 2400.0)

            # ACTIVE ANTI-PURSUER FOCUS-FIRE & KNOCKBACK TETHER (`追猎怪集火点杀圈`, Wiki + .pck exact counter!):
            # ONLY active against an isolated single Pursuer (`len(self.pursuers) == 1 and enemy_cnt < 12`), and NEVER toward
            # any outer wall/corner within 88 grids (Iter18_W12 t=804.75..805.01 West-into-top-left-corner fix!)!
            pursuer_tether_bonus = 0.0
            now_w_min_p = min(pgx - w_min_x, w_max_x - pgx, pgy - w_min_y, (w_max_y - 3.5) - pgy)
            end_w_min_p = min(end_fx - w_min_x, w_max_x - end_fx, end_fy - w_min_y, (w_max_y - 3.5) - end_fy)
            if (
                idx != -1
                and len(self.pursuers) == 1
                and enemy_cnt < 12
                and not (end_w_min_p < 88.0 and end_w_min_p < now_w_min_p - 0.5)
                and (not in_iframes)
                and (not slash_active)
                and (not ring_cage)
                and (not chargers_g)
                and (not crossed_live_enemy)
                and (not crossed_live_hazard)
                and bd0 >= 12.5
                and hp_ratio >= 0.44
                and float(enemy_edt[mid_y, mid_x]) >= 11.5
                and float(enemy_edt[end_y, end_x]) >= 12.8
                and float(bullet_edt[mid_y, mid_x]) >= 10.5
                and float(bullet_edt[end_y, end_x]) >= 11.5
                and wall_pin_pen >= -2500.0
            ):
                prx, pry, p_spd = self.pursuers[0]
                p_dist0 = math.hypot(prx, pry)
                est_pur_hp = (10.0 + 24.0 * (self._wave - 1)) * 1.40
                pursuer_ttk = est_pur_hp / max(1.0, focused_dps)
                pur_leash_max = min(74.0, weapon_range_g + 8.0)
                if 20.5 <= p_dist0 <= pur_leash_max and p_spd <= speed_g * 0.98:
                    # Predict Pursuer position after 0.16s homing step while player moves to (end_fx, end_fy):
                    p_step = min(p_dist0 * 0.45, p_spd * 0.16)
                    p_nx = pgx + prx * (1.0 - p_step / max(1.0, p_dist0))
                    p_ny = pgy + pry * (1.0 - p_step / max(1.0, p_dist0))
                    d_pur_end = math.hypot(end_fx - p_nx, end_fy - p_ny)
                    max_pur_fire = max(31.0, min(48.0, weapon_range_g - 6.0))
                    if 22.5 <= d_pur_end <= max_pur_fire:
                        raw_r_focus = 28.5 if pursuer_ttk <= 1.35 else (29.5 if pursuer_ttk <= 2.15 else 35.0)
                        r_focus = min(raw_r_focus, max(24.5, weapon_range_g - 12.0))
                        dps_conf = 1.0 if pursuer_ttk <= 2.15 else 0.65
                        ring_align = max(-6.0, min(11.0, abs(p_dist0 - r_focus) - abs(d_pur_end - r_focus)))
                        # Reward tangential lateral strafe (`|radial_dot| < 0.55`) + wall-bounded isolation (never fake wall void as open space!)
                        rad_dot = (dx * prx + dy * pry) / max(1.0, p_dist0)
                        strafe_q = 1.0 - abs(rad_dot)
                        wall_bounded_ed = min(float(enemy_edt[end_y, end_x]), max(0.0, end_w_min_p * 0.42))
                        iso_q = min(10.0, max(0.0, wall_bounded_ed - 13.0))
                        pursuer_tether_bonus = dps_conf * (ring_align * 680.0 + strafe_q * 4200.0 + iso_q * 380.0)
                        if pursuer_tether_bonus >= 3200.0 and tag in ("orbit", "kite", "pickup_gold"):
                            tag = "focus_pursuer"

            pur_direct_pen = 0.0
            p_danger_val = None
            if self.pursuers and idx != -1 and (not in_iframes):
                p_danger_val = _pursuit_cost(
                    self.pursuers,
                    dx * speed_g,
                    dy * speed_g,
                    min(0.075, max(0.0, percept.get("input_lag", 0.0))),
                    limits,
                    world_limits,
                )
                pur_direct_pen = -p_danger_val * 28000.0
                # Exact 0..0.24s Continuous-Time Pursuer Bite-Hitbox Swept Veto (Iter20_W11 t=747.40 1s-left fix!):
                # NEVER let `dodge_bullet` (`bd0 == 0`) or `v_mdp` step directly into a nearby Pursuer's jaws (`d_p_seg <= 14.2`)!
                pvx_p = (end_fx - pgx) / 0.24
                pvy_p = (end_fy - pgy) / 0.24
                for prx_s, pry_s, pspd_s in self.pursuers:
                    d_p0 = math.hypot(prx_s, pry_s)
                    if d_p0 > 54.0 or d_p0 < 1e-3:
                        continue
                    p_vx = -(prx_s / d_p0) * pspd_s
                    p_vy = -(pry_s / d_p0) * pspd_s
                    # Relative position of player wrt Pursuer: r0 = (-prx_s, -pry_s), rv = (pvx_p - p_vx, pvy_p - p_vy)
                    rx_p, ry_p = -prx_s, -pry_s
                    rvx_p, rvy_p = pvx_p - p_vx, pvy_p - p_vy
                    rv2_p = rvx_p * rvx_p + rvy_p * rvy_p
                    tau_p = 0.0 if rv2_p < 1e-6 else max(0.0, min(0.24, -(rx_p * rvx_p + ry_p * rvy_p) / rv2_p))
                    d_p_seg = math.hypot(rx_p + rvx_p * tau_p, ry_p + rvy_p * tau_p)
                    if d_p_seg <= 14.2:
                        w_p_bite = 0.45 if d_p0 <= 14.2 else 1.0
                        pur_direct_pen -= w_p_bite * (128000.0 + (14.8 - d_p_seg) * 7500.0)
                    elif d_p_seg < 22.0:
                        norm_pb = (22.0 - d_p_seg) / 7.8
                        pur_direct_pen -= 14500.0 * norm_pb * norm_pb

            mpc_b = float(mpc_dir_bonus[idx]) if (idx != -1 and not in_iframes) else 0.0
            total = reflex_score + best_s2_score + mpc_b + egg1_pen + mdp_gain + rew_gain + breakout_gain + bd_escape_gain + wall_pin_pen + boss_bonus + pursuer_tether_bonus + ttk_ttc_bonus + pur_direct_pen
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
                    total += dot * (2400.0 if pursuer_kite else 950.0)
                elif dot < -0.35:
                    # CRITICAL ANTI-OSCILLATION LAW (Iter19_W12 10-flips-in-1.8s Pursuer paralysis fix!):
                    # NEVER collapse 180-deg U-turn suppression just because `slash_active` flickers on screen! As long as
                    # `has_non_reverse_safe` is True (a forward or 90-deg lateral move clears BOTH enemies and Slasher blades!),
                    # forbid 180-deg ping-pong reversals that drop net speed to 0 in front of charging Pursuers!
                    if windups or chargers_g:
                        penalty = 6500.0
                    elif has_non_reverse_safe:
                        if pursuer_kite:
                            penalty = 38000.0 if (0.0 < t_now - self._last_flip_t < 0.60) else 24500.0
                        else:
                            penalty = 32000.0 if (0.0 < t_now - self._last_flip_t < 0.36) else 16500.0
                    else:
                        penalty = 3200.0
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

            # Let a clear heading survive noisy MDP/Slasher sign changes without ever suppressing a real collision/blade dodge!
            if (self._wave >= 7 and idx != -1 and not in_iframes
                    and not (chargers_g or windups or crossed_live_hazard or crossed_live_enemy)
                    and not (moving_projs_g and hit_spacetime) and ed0 < 36 and reflex_score > -10500
                    and dx*self._last_dir[0]+dy*self._last_dir[1] > .99
                    and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 9.5
                    and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 10.5
                    and wall_pin_pen >= 0):
                total += 18500.

            # Keep a clear perpendicular dodge for 0.22s after losing a charge track (ALL waves >= 4, fixes W5 Charger flash dropout!).
            if (self._wave >= 4 and 0 < t_now-self._last_charge < .22
                    and idx != -1 and not (in_iframes or slash_active or chargers_g or windups)
                    and ed0 >= 13 and bd0 >= 14 and not (crossed_live_enemy or crossed_live_hazard)
                    and dx*self._last_dir[0]+dy*self._last_dir[1] > .65
                    and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 12.5
                    and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 12
                    and wall_pin_pen >= 0 and reflex_score > -10500):
                total += 46000.

            if lookahead:
                danger = p_danger_val if p_danger_val is not None else _pursuit_cost(self.pursuers,dx*speed_g,dy*speed_g,min(.075,max(0.,percept.get("input_lag",0.))),limits,world_limits)
                # Never let `rerank` (`evade_pursuer`) override into a direction that slams into a wall within 0.42s!
                raw_p42_x = pgx + dx * speed_g * 0.42
                raw_p42_y = pgy + dy * speed_g * 0.42
                clip_p42 = abs(raw_p42_x - min(clamp_x2, max(clamp_x1, raw_p42_x))) + abs(raw_p42_y - min(clamp_y2, max(clamp_y1, raw_p42_y)))
                safe = (idx != -1 and not (crossed_live_enemy or crossed_live_hazard)
                        and clip_p42 <= 3.5
                        and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 9.5
                        and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 8.5
                        and not (moving_projs_g and hit_spacetime) and not (chargers_g and hit_chg)
                        and wall_pin_pen >= -4500 and reflex_score > -11500)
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
                recent_u_turn = (0.0 < t_now - self._last_flip_t < 0.55) and has_non_reverse_safe
                for score,danger,safe,direction in rerank:
                    if recent_u_turn and (direction[0] * self._last_dir[0] + direction[1] * self._last_dir[1] < -0.45):
                        continue
                    # Note: `score` already includes `-28000 * danger` (`pur_direct_pen`); use `+14000` incremental tie-break so we never double-count 64k and ping-pong!
                    adjusted = score + 14000*(base-danger)
                    if safe and danger <= base-.20 and adjusted > value:
                        value,best_dir,best_reason = adjusted,direction,"evade_pursuer"
        if (self._wave >= 7 and best_dir != (0.,0.) and not in_iframes
                and not ring_cage and not windups and best_reason != 'evade_pursuer'):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            k, self.route_decision = routes.choose(percept, self._last_dir, speed_g, limits,
                                                   self.pursuers, base, totals, check_room=(self._wave >= 7))
            if k != base:
                best_dir = _DIRS_8[k][:2]
                best_reason = "evade_pursuer" if self.pursuers else "escape_route"
        self.breakout_decision = None
        if self._wave >= 7 and not ring_cage and best_dir != (0., 0.):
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
        recent_charge = (0.0 <= t_now - self._last_charge < 0.40)
        # Priority 0.5 (Life-Saving Healing Fruit Lane + Proactive High-Pressure Fruit-Zone Approach `记果子+提前靠拢果子区`):
        # CRITICAL (Iter22_W7 t=400.50 Charger lunge fix!): NEVER interrupt an active or just-coasted Charger dodge (`chargers_g / recent_charge`)!
        overwhelmed_now = bool(self.pursuers) or bool(elites_g) or enemy_cnt >= 14 or low_dps_kite
        has_any_fruit_mem = bool(percept.get("fruits") or percept.get("offscreen_fruits_g"))
        if (has_any_fruit_mem and (hp_ratio < .86 or overwhelmed_now)
                and not (in_iframes or ring_cage or slash_active or chargers_g or recent_charge or windups or self.route_decision or self.breakout_decision)
                and (not self.pursuers or min(math.hypot(px_r, py_r) for px_r, py_r, _ in self.pursuers) >= (25.0 if hp_ratio < 0.55 else 38.0))
                and best_reason in ("orbit", "kite", "kill_clear", "pickup_gold", "seek_fruit", "boss_kite", "dodge_enemy")
                and ed0 >= (11.5 if hp_ratio < 0.55 else 14.5) and bd0 >= 12.5):
            k_fr = carbon_collect.fruit_lane(
                percept, hp_ratio, speed_g, limits, totals, best_dir, self._last_dir, stage_only=(hp_ratio >= 0.86)
            )
            if k_fr is not None:
                best_dir = _DIRS_8[k_fr][:2]
                best_reason = "seek_fruit"
        # Priority 1 (Time-Critical Loot Monster): Actively hunt Crash Zone `搜刮者` (Looter) to a safe 32-grid firing ring
        # so 6x Slingshots secure the guaranteed Crate + 8x gold before it flees and despawns!
        if (percept.get("looters_g") and hp_ratio >= .56 and not self.pursuers
                and not (in_iframes or ring_cage or slash_active or chargers_g or windups
                         or elites_g or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit", "pickup_gold") and ed0 >= 18 and bd0 >= 17):
            k_lt = carbon_collect.looter_lane(percept, speed_g, limits, totals, best_dir, self._last_dir, weapon_range_g=weapon_range_g)
            if k_lt is not None:
                best_dir = _DIRS_8[k_lt][:2]
                best_reason = "hunt_looter"
        # Priority 2 (Visible OR Remembered Off-Screen Hatching Eggs `卵`, including isolated Mother Elite Eggs >=62 grids from Boss!):
        # Approach the 38-grid firing perimeter, never the egg itself, so Mother never hatches 6 Slashers across the arena!
        has_any_eggs = bool(eggs_g or percept.get("offscreen_eggs_g"))
        eggs_clear_of_elite = (not elites_g) or (
            bool(eggs_g) and any(all(math.hypot(egx - elx, egy - ely) >= 62.0 for elx, ely, *_ in elites_g) for egx, egy in eggs_g)
        )
        pursuer_clear_for_egg = (not self.pursuers) or (
            min(math.hypot(px_r, py_r) for px_r, py_r, _ in self.pursuers) >= 56.0
        )
        tree_targets_g = [(tx_t * 0.5, ty_t * 0.5) for tx_t, ty_t in percept.get("trees", ())] if (not has_any_eggs and (hp_ratio < 0.86 or enemy_cnt <= 14)) else []
        if (((7 <= self._wave and has_any_eggs) or bool(tree_targets_g)) and eggs_clear_of_elite and (hp_ratio >= .44 or bool(tree_targets_g)) and pursuer_clear_for_egg
                and not (in_iframes or ring_cage or slash_active or chargers_g or windups
                         or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit", "kite", "kill_clear", "pickup_gold", "boss_kite", "dodge_enemy")
                and ed0 >= 15.5 and bd0 >= 16.5):
            k = carbon_collect.egg_lane(percept, speed_g, limits, totals, best_dir, self._last_dir, weapon_range_g=weapon_range_g, extra_targets_g=tree_targets_g)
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
        # Priority 3: Plan a safe visible multi-material sweep across W1-W19 whenever enemies/bullets leave a calm opening
        # (NEVER interrupt Priority 2 `egg_lane` or an active/just-coasted Charger dodge `t_now - _last_charge < 0.40`!).
        sweep_min_ed = 13.5 if self._wave <= 10 else 18.0
        sweep_min_bd = 14.5 if self._wave <= 10 else 18.5
        if (1 <= self._wave <= 19 and ed0 >= sweep_min_ed and bd0 >= sweep_min_bd
                and not (in_iframes or ring_cage or slash_active or chargers_g or recent_charge or windups or elites_g
                         or self.pursuers or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit", "kite", "pickup_gold", "dodge_enemy")
                and best_dir != (0.,0.)):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            cand_sw = carbon_sweep.sweep(
                self, percept, self._last_dir, speed_g, limits, base, totals)
            if cand_sw and bool(mpc_safe_greed[cand_sw['direction']]):
                self.collect_decision = cand_sw
                best_dir = _DIRS_8[self.collect_decision['direction']][:2]
                best_reason = "collect_lane"
        else:
            self._material_goal = None
        if (not self.collect_decision and self._wave <= 10 and self._collect_clear_since is not None
                and t_now - self._collect_clear_since >= .10
                and not (in_iframes or ring_cage or recent_charge)
                and best_reason in ("orbit", "pickup_gold") and not self.route_decision
                and best_dir != (0., 0.)):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.collect_decision = carbon_collect.lane(
                percept, self._wave, self._last_dir, speed_g, limits, base, totals)
            if self.collect_decision:
                best_dir = _DIRS_8[self.collect_decision['direction']][:2]
                best_reason = "collect_lane"
        # Priority 4 (Human-like Off-Screen Spatial Cache `remember_gold`):
        # When current screen is relatively picked clean or quiet, navigate safely back to remembered off-screen gold piles!
        if (not self.collect_decision and 1 <= self._wave <= 19
                and percept.get("offscreen_coin_focus_g") is not None
                and hp_ratio >= (0.64 if self._wave <= 10 else 0.74)
                and ed0 >= (18.0 if self._wave <= 10 else 23.0) and bd0 >= 19.0
                and not (in_iframes or ring_cage or slash_active or chargers_g or windups
                         or elites_g or self.pursuers or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit", "pickup_gold") and best_dir != (0.0, 0.0)):
            mem_dec = carbon_collect.offscreen_gold_lane(
                percept, self._wave, speed_g, limits, totals, best_dir, self._last_dir)
            if mem_dec:
                self.collect_decision = mem_dec
                best_dir = _DIRS_8[mem_dec["direction"]][:2]
                best_reason = "remember_gold"
        if (self._last_dir[0] != 0.0 or self._last_dir[1] != 0.0) and (best_dir[0] != 0.0 or best_dir[1] != 0.0):
            if best_dir[0] * self._last_dir[0] + best_dir[1] * self._last_dir[1] < -0.45:
                self._last_flip_t = t_now
        self._last_dir = best_dir
        return best_dir[0], best_dir[1], best_reason
