"""Zero-Sim-to-Real-Gap Multi-Band Egocentric 16-Ray Sensor Extractor & 0.18s Kinematic Safety Shield (v2).

Upgrades over v1 (fixing the 4.5..45g min-pooling blindness discovered in Round-1 Tournament):
  - Splits each of the 16 polar rays into 5 distinct physical range bands + wall + goal (`7 x 16 = 112` ray features):
      1) `ray_wall_dist`:   0..108g first arena wall distance
      2) `ray_step_mob`:    9.0..18.0g (`0.12..0.24s` immediate step body clearance — never contaminated by rear contact at 4.5g or safe kiting targets at 40g!)
      3) `ray_mid_mob`:     22.5..45.0g (`0.30..0.60s` Slingshot kiting ring clearance)
      4) `ray_far_open`:    49.5..108.0g (`0.65..1.45s` macro escape corridor openness)
      5) `ray_step_haz`:    9.0..22.5g (`0.12..0.30s` immediate Slasher-blade / projectile clearance)
      6) `ray_mid_haz`:     27.0..63.0g (`0.35..0.85s` incoming bullet / ground-ring clearance)
      7) `ray_goal`:        proactive high-pressure fruit staging, hurt fruit pull, safe coins, looters, eggs & trees
  - Plus `8`-direction 0.48s continuous-time dynamic spacetime clearance `dyn_clr_8` (`8` floats) + `22` global state features
  = `142`-dim clean sensor vector (`OBS_DIM = 142`) -> maps cleanly to `(8, 48)` C_8-Equivariant directional features!
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Tuple
import numpy as np

W_GRID = 320
H_GRID = 200

DIRS_9 = np.array(
    [
        [1.0, 0.0],
        [0.70710678, 0.70710678],
        [0.0, 1.0],
        [-0.70710678, 0.70710678],
        [-1.0, 0.0],
        [-0.70710678, -0.70710678],
        [0.0, -1.0],
        [0.70710678, -0.70710678],
        [0.0, 0.0],
    ],
    dtype=np.float32,
)

N_RAYS = 16
_RAY_ANGLES = np.arange(N_RAYS, dtype=np.float32) * (2.0 * math.pi / N_RAYS)
_RAY_COS = np.cos(_RAY_ANGLES)
_RAY_SIN = np.sin(_RAY_ANGLES)
# 24 samples spaced every 4.5 grids: index 0=4.5, 1=9.0, 2=13.5, 3=18.0, 4=22.5, ..., 9=45.0, 10=49.5, ..., 23=108.0
_RAY_RADII = np.linspace(4.5, 108.0, 24, dtype=np.float32)
_RAY_DX = _RAY_COS[:, None] * _RAY_RADII[None, :]  # (16, 24)
_RAY_DY = _RAY_SIN[:, None] * _RAY_RADII[None, :]  # (16, 24)

# 8-direction x 6-step (0.08..0.48s) spacetime trajectory offsets
_ST_TIMES = np.linspace(0.08, 0.48, 6, dtype=np.float32)  # (6,)
_ST_UNIT_DX = DIRS_9[:8, 0:1] * _ST_TIMES[None, :]  # (8, 6)
_ST_UNIT_DY = DIRS_9[:8, 1:2] * _ST_TIMES[None, :]  # (8, 6)

OBS_DIM = N_RAYS * 7 + 8 + 22  # 112 + 8 + 22 = 142 floats


def compute_spacetime_clearance_8(
    pgx: float,
    pgy: float,
    speed_g: float,
    w_bounds: Tuple[float, float, float, float],
    dyn_threats: List[Tuple[float, float, float, float, float]],
    moving_projs: List[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Compute normalized [-1, 1] 0.08..0.48s dynamic moving-body & homing-Pursuer clearance for all 8 compass actions."""
    w_min_x, w_min_y, w_max_x, w_max_y = w_bounds
    cx1, cx2 = min(pgx, w_min_x + 10.2), max(pgx, w_max_x - 10.2)
    cy1, cy2 = min(pgy, w_min_y + 10.2), max(pgy, w_max_y - 10.5)

    px8 = np.clip(pgx + _ST_UNIT_DX * speed_g, cx1, cx2) - pgx  # (8, 6) relative to current pgx
    py8 = np.clip(pgy + _ST_UNIT_DY * speed_g, cy1, cy2) - pgy  # (8, 6)

    min_clr = np.full(8, 45.0, dtype=np.float32)
    # Effective clamped 8-direction velocity over 0.36s for analytical zero-tunneling closest-approach!
    ex36 = np.clip(pgx + DIRS_9[:8, 0] * (speed_g * 0.36), cx1, cx2)
    ey36 = np.clip(pgy + DIRS_9[:8, 1] * (speed_g * 0.36), cy1, cy2)
    pvx8 = (ex36 - pgx) / 0.36
    pvy8 = (ey36 - pgy) / 0.36
    for trx, try_, tvx, tvy, trad in dyn_threats:
        tx_t = trx + tvx * _ST_TIMES[None, :]  # (1, 6)
        ty_t = try_ + tvy * _ST_TIMES[None, :]
        d_t = (np.hypot(px8 - tx_t, py8 - ty_t) - trad).min(axis=1)
        if tvx * tvx + tvy * tvy >= 8464.0:  # >= 92 g/s linear Charger/Brute/Boss dash: zero-tunneling continuous 0.48s rail!
            rvx_c = pvx8 - tvx
            rvy_c = pvy8 - tvy
            rv2_c = np.maximum(1e-5, rvx_c * rvx_c + rvy_c * rvy_c)
            tau_c = np.clip((trx * rvx_c + try_ * rvy_c) / rv2_c, 0.02, 0.48)
            d_cont_c = np.hypot(pvx8 * tau_c - (trx + tvx * tau_c), pvy8 * tau_c - (try_ + tvy * tau_c)) - trad
            d_t = np.minimum(d_t, d_cont_c)
        min_clr = np.minimum(min_clr, d_t)
    for brx, bry, bvx_g, bvy_g in moving_projs[:14]:
        # Continuous analytical closest-approach over tau in [0.02, 0.48]s (zero discrete 0.08s tunneling on 115g/s Spitter orbs!)
        rvx = pvx8 - bvx_g
        rvy = pvy8 - bvy_g
        rv2 = np.maximum(1e-5, rvx * rvx + rvy * rvy)
        tau = np.clip((brx * rvx + bry * rvy) / rv2, 0.02, 0.48)
        d_cont = np.hypot(pvx8 * tau - (brx + bvx_g * tau), pvy8 * tau - (bry + bvy_g * tau)) - 10.8
        bx_t = brx + bvx_g * _ST_TIMES[None, :]
        by_t = bry + bvy_g * _ST_TIMES[None, :]
        d_b = np.minimum(d_cont, (np.hypot(px8 - bx_t, py8 - by_t) - 10.8).min(axis=1))
        min_clr = np.minimum(min_clr, d_b)
    return np.clip(min_clr / 25.0, -1.0, 1.0).astype(np.float32)


def extract_features_and_mask(
    percept: Dict[str, Any],
    pursuers: List[Tuple[float, float, float]],
    last_dir: Tuple[float, float],
    speed_g: float,
    weapon_range_g: float = 58.3,
    ttk_nearest: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 142-dim multi-band egocentric feature vector in [-1, 1] + 9-action hard kinematic safety mask."""
    pgx, pgy = percept["player_grid"]
    hp_ratio = float(percept.get("hp_ratio", 1.0))
    enemy_edt: np.ndarray = percept["enemy_edt"]
    bullet_edt: np.ndarray = percept["bullet_edt"]
    aoe_edt = percept.get("aoe_edt")
    spawn_edt = percept.get("spawn_edt")
    enemy_cnt = int(percept.get("enemy_count", 0))
    slash_active = int(percept.get("slash_tele_count", 0)) >= 1

    min_x, min_y, max_x, max_y = percept["bounds_grid"]
    eff_max_y = min(max_y, 181.0) if pgy > 114.0 else max_y
    w_min_x, w_min_y, w_max_x, w_max_y = percept.get(
        "world_bounds_grid", (-160.0, -110.0, float(W_GRID + 160), float(H_GRID + 110))
    )
    if min_x >= 2.5:
        w_min_x = min_x
    if max_x <= W_GRID - 2.5:
        w_max_x = max_x
    if min_y >= 13.0:
        w_min_y = min_y
    if eff_max_y <= 186.5:
        w_max_y = eff_max_y
    # Empirical Sim-to-Real 4-Wall Collider Calibration + Anti-Corner Cushion (`Iter63_W18` `v40` vs `Iter79_W15` wall-pin fusion!):
    # Visible dark arena bounds `(b0=9, b1=35, b2=310, b3=180)` still contain an inward 6..12g impassable jagged wall/grass
    # sprite before the player's own 10.2g collider radius (`true stops`: left~27.7, top~49.7, right~292.3, bot~158.0).
    # Restoring `(+8.5, +4.5, -7.5, -11.5)` aligns live `cx1/cx2/cy1/cy2` 1:1 with `sim_env.py` wall-stall vetoes AND restores
    # `Iter63_W18`'s anti-corner cushion, while `iw_x1/iw_y1 = min(pg - 0.5, ...)` below guarantees parallel rays never zero out!
    if not percept.get("_is_sim", False):
        if w_min_x > -90.0:
            w_min_x += 8.5
        if w_min_y > -60.0:
            w_min_y += 4.5
        if w_max_x < W_GRID + 90.0:
            w_max_x -= 7.5
        if w_max_y < H_GRID + 90.0:
            w_max_y -= 11.5

    rx_grid = pgx + _RAY_DX  # (16, 24)
    ry_grid = pgy + _RAY_DY
    # Guarantee `(pgx, pgy)` is always strictly inside `in_world` (100% identical in `sim_env.py` where `pg in [w_min+10.2, w_max-10.2]`,
    # and eliminates the Iter68_W15 `pgy=46.4 < 53.3` bug where parallel-to-wall `W`/`E` escape highways were zeroed to `0.00`!):
    iw_x1 = min(pgx - 0.5, w_min_x + 9.5)
    iw_x2 = max(pgx + 0.5, w_max_x - 9.5)
    iw_y1 = min(pgy - 0.5, w_min_y + 9.5)
    iw_y2 = max(pgy + 0.5, w_max_y - 10.0)
    in_world = (
        (rx_grid >= iw_x1)
        & (rx_grid <= iw_x2)
        & (ry_grid >= iw_y1)
        & (ry_grid <= iw_y2)
    )
    any_oob = ~in_world
    first_oob_idx = np.where(any_oob.any(axis=1), any_oob.argmax(axis=1), 24)
    ray_wall_dist = np.clip((first_oob_idx.astype(np.float32) * (108.0 / 24.0)) / 108.0, 0.0, 1.0)

    ix = np.clip(np.rint(rx_grid).astype(np.int32), 0, W_GRID - 1)
    iy = np.clip(np.rint(ry_grid).astype(np.int32), 0, H_GRID - 1)

    raw_e_samples = np.where(in_world, enemy_edt[iy, ix], 0.0)
    e_samples = raw_e_samples
    b_samples = np.where(in_world, bullet_edt[iy, ix], 0.0)
    if aoe_edt is not None:
        b_samples = np.minimum(b_samples, np.where(in_world, aoe_edt[iy, ix] + 2.0, 0.0))

    # CRITICAL SIM-TO-REAL SPAWN-X LAW (`Iter80_W16` 9s-left f=28745..28748 `a6_North step_m=-0.73` fix!):
    # Keep `spawn_edt + 3.0` 100% intact for melee/egg/boss waves (`<24` projectiles -> preserves 96.9% `eval_v6.py` W7/W12!),
    # while during extreme 24+ projectile bullet-hell (`W16..W20` 60-orb swarms), do NOT let harmless 0-damage floor `'X'` marks
    # poison open escape corridors as point-blank `ed=3.0` monsters!
    if spawn_edt is not None and len(percept.get("projs", ())) < 38:
        e_samples = np.minimum(e_samples, np.where(in_world, spawn_edt[iy, ix] + 3.0, 0.0))

    # Multi-band range decomposition (ZERO near/far aliasing!):
    ray_step_mob = np.clip(e_samples[:, 1:4].min(axis=1) / 22.0, 0.0, 1.0)    # r = 9.0..18.0g (immediate step!)
    ray_mid_mob = np.clip(e_samples[:, 4:10].min(axis=1) / 32.0, 0.0, 1.0)    # r = 22.5..45.0g (Slingshot ring!)
    ray_far_open = np.clip(e_samples[:, 10:].mean(axis=1) / 42.0, 0.0, 1.0)   # r = 49.5..108.0g (escape corridor!)
    ray_step_haz = np.clip(b_samples[:, 1:5].min(axis=1) / 18.0, 0.0, 1.0)    # r = 9.0..22.5g (Slasher blade exit!)
    ray_mid_haz = np.clip(b_samples[:, 5:14].min(axis=1) / 28.0, 0.0, 1.0)    # r = 27.0..63.0g (incoming orbs/rings!)

    dyn_threats: List[Tuple[float, float, float, float, float]] = []
    for prx, pry, pspd in pursuers[:4]:
        plen = max(1.0, math.hypot(prx, pry))
        dyn_threats.append((prx, pry, -(prx / plen) * pspd, -(pry / plen) * pspd, 14.5))
    for cx_c, cy_c, cvx, cvy in percept.get("chargers_g", ())[:4]:
        dyn_threats.append((cx_c - pgx, cy_c - pgy, cvx, cvy, 14.0))
    for wx_b, wy_b, ux_b, uy_b in percept.get("brute_windups", ())[:2]:
        dyn_threats.append((wx_b - pgx, wy_b - pgy, ux_b * 135.0, uy_b * 135.0, 13.5))
    for ex_e, ey_e, evx, evy in percept.get("elites_g", ())[:2]:
        dyn_threats.append((ex_e - pgx, ey_e - pgy, evx, evy, 22.5))
    moving_projs: List[Tuple[float, float, float, float]] = []
    for bcx, bcy, bvx, bvy in percept.get("projs", ()):
        if bvx * bvx + bvy * bvy >= 400.0:
            moving_projs.append((bcx * 0.5 - pgx, bcy * 0.5 - pgy, bvx * 0.5, bvy * 0.5))
    # CRITICAL WAVE 16..20 BULLET-HELL LAW (Iter35_W16 40-projectile unsorted raster truncation fix!):
    # OpenCV findContours orders bullets top-to-bottom across the entire 640x400 screen; ALWAYS sort by distance
    # to the player so `moving_projs[:14]` evaluates the 14 nearest threatening bullets rather than distant background orbs!
    if len(moving_projs) > 1:
        moving_projs.sort(key=lambda p_item: p_item[0] * p_item[0] + p_item[1] * p_item[1])

    dyn_clr_8 = compute_spacetime_clearance_8(
        pgx, pgy, speed_g, (w_min_x, w_min_y, w_max_x, w_max_y), dyn_threats, moving_projs
    )

    pressure = min(
        1.5,
        max(0.0, (enemy_cnt - 10.0) / 14.0)
        + (0.42 if pursuers else 0.0)
        + (0.38 if percept.get("elites_g") else 0.0)
        + (0.25 if (percept.get("chargers_g") or slash_active) else 0.0)
        + max(0.0, ttk_nearest - 0.70) * 0.35
        + max(0.0, 1.0 - hp_ratio) * 1.25,
    )

    ray_goal = np.zeros(N_RAYS, dtype=np.float32)
    vis_fruits_g = [(fx * 0.5, fy * 0.5) for fx, fy in percept.get("fruits", ())]
    off_fruits_g = list(percept.get("offscreen_fruits_g", ()))
    all_fruits_g = vis_fruits_g + off_fruits_g

    nearest_fruit_vec = (0.0, 0.0, 0.0)
    if all_fruits_g:
        # Prefer accessible fruits (`enemy_edt >= 7.5`) over Garden fruits buried dead-center under a 70-monster pack (`Iter68_W15` fix!):
        def _fruit_sort_key(z: Tuple[float, float]) -> float:
            d_f = math.hypot(z[0] - pgx, z[1] - pgy)
            if 0.0 <= z[0] < W_GRID and 0.0 <= z[1] < H_GRID:
                ed_f = float(enemy_edt[int(z[1]), int(z[0])])
                if ed_f < 4.5:
                    return d_f + 95.0
                if ed_f < 9.0:
                    return d_f + 35.0
            return d_f

        nfx, nfy = min(all_fruits_g, key=_fruit_sort_key)
        frx, fry = nfx - pgx, nfy - pgy
        fd = max(1.0, math.hypot(frx, fry))
        f_ed = (
            float(enemy_edt[int(nfy), int(nfx)])
            if (0.0 <= nfx < W_GRID and 0.0 <= nfy < H_GRID)
            else 16.0
        )
        nearest_fruit_vec = (
            float(np.clip(frx / 140.0, -1.0, 1.0)),
            float(np.clip(fry / 140.0, -1.0, 1.0)),
            0.25 if (fd > 16.0 and f_ed < 4.5) else 1.0,
        )
        f_cos = np.maximum(0.0, (_RAY_COS * frx + _RAY_SIN * fry) / fd)
        # Corridor passability gate: keep 1.0x pull on open flanking rays so the player flanks AROUND hordes toward fruits,
        # while never blasting +0.92 direct pull straight into a solid `step_mob=0, mid_mob=0` 70-monster wall (`Iter68_W15` fix!)!
        if fd > 16.0:
            f_pass = np.clip(ray_step_mob * 1.65 + ray_mid_mob * 2.25, 0.05 if f_ed < 4.5 else 0.14, 1.0)
            if f_ed < 4.5:
                f_pass *= 0.35
            f_cos = f_cos * f_pass
        if hp_ratio < 0.86:
            ray_goal += f_cos * (1.0 if hp_ratio < 0.55 else 0.72)
        elif pressure >= 0.38 and fd > 34.0:
            ray_goal += f_cos * 0.45 * min(1.0, pressure)

    if hp_ratio >= 0.40:
        has_near_coin = False
        far_safe_coin = None
        far_safe_d = 999.0
        for cx, cy in percept.get("coins", ())[:28]:
            crx, cry = cx * 0.5 - pgx, cy * 0.5 - pgy
            cd = math.hypot(crx, cry)
            ix_c = min(W_GRID - 1, max(0, int(cx * 0.5)))
            iy_c = min(H_GRID - 1, max(0, int(cy * 0.5)))
            if enemy_edt[iy_c, ix_c] >= 13.0:
                if 4.0 < cd < 72.0:
                    has_near_coin = True
                    ray_goal += np.maximum(0.0, (_RAY_COS * crx + _RAY_SIN * cry) / cd) * (0.16 / (1.0 + cd * 0.035))
                elif 72.0 <= cd < far_safe_d and pressure < 0.30:
                    far_safe_d = cd
                    far_safe_coin = (crx, cry, cd)
        if not has_near_coin and far_safe_coin is not None:
            fcrx, fcry, fcd = far_safe_coin
            ray_goal += np.maximum(0.0, (_RAY_COS * fcrx + _RAY_SIN * fcry) / fcd) * 0.22
        off_cf = percept.get("offscreen_coin_focus_g")
        if off_cf is not None and pressure < 0.72:
            ocrx, ocry = float(off_cf[0]) - pgx, float(off_cf[1]) - pgy
            ocd = max(1.0, math.hypot(ocrx, ocry))
            ray_goal += np.maximum(0.0, (_RAY_COS * ocrx + _RAY_SIN * ocry) / ocd) * 0.20

    r_stand = weapon_range_g * 0.74
    if (
        (not pursuers)
        and (not percept.get("chargers_g"))
        and (not percept.get("brute_windups"))
        and hp_ratio >= 0.58
        and pressure < 0.68
    ):
        for lgx, lgy in list(percept.get("looters_g", ()))[:2]:
            lrx, lry = lgx - pgx, lgy - pgy
            ld = math.hypot(lrx, lry)
            if r_stand < ld < 190.0:
                ray_goal += np.maximum(0.0, (_RAY_COS * lrx + _RAY_SIN * lry) / ld) * 0.52
    all_eggs_g = list(percept.get("eggs_g", ()))[:3] + list(percept.get("offscreen_eggs_g", ()))[:2]
    if not pursuers and not percept.get("chargers_g") and not slash_active and pressure < 0.45 and enemy_cnt <= 13:
        for egx, egy in all_eggs_g[:3]:
            erx, ery = egx - pgx, egy - pgy
            ed_egg = math.hypot(erx, ery)
            if r_stand + 3.0 < ed_egg < 185.0:
                near_egg_wall = (egx - w_min_x < 34.0) or (w_max_x - egx < 34.0) or (egy - w_min_y < 34.0) or (w_max_y - egy < 34.0)
                egg_w = 0.18 if near_egg_wall else 0.38
                ray_goal += np.maximum(0.0, (_RAY_COS * erx + _RAY_SIN * ery) / ed_egg) * egg_w
    if not all_fruits_g and (hp_ratio < 0.88 or pressure >= 0.35):
        vis_trees_g = [(tx * 0.5, ty * 0.5) for tx, ty in percept.get("trees", ())]
        all_trees_g = vis_trees_g + list(percept.get("offscreen_trees_g", ()))
        if all_trees_g:
            ntx, nty = min(all_trees_g, key=lambda z: math.hypot(z[0] - pgx, z[1] - pgy))
            trx_t, try_t = ntx - pgx, nty - pgy
            td_t = math.hypot(trx_t, try_t)
            if r_stand < td_t < 190.0:
                ray_goal += np.maximum(0.0, (_RAY_COS * trx_t + _RAY_SIN * try_t) / td_t) * 0.32

    # Exact `巨神怪` (Colossus) Drifting 16-Oval Ring Detonation Escape (`Iter58_W15` 7-hit trash-compactor fix!):
    # Predicts the ring's 0.54s future detonation circle `(det_cx, det_cy, r_col)`:
    #   - Regime 1 (`can_break_out == True`): sprints radially OUTWARD across the 0-damage red warning ovals into open arena (`d_det >= r_col + 10.5`);
    #   - Regime 2 (`can_break_out == False`, late ring when already deep inside): centers tightly in the 0-damage hollow eye `(det_cx, det_cy)` (`d_det <= r_col - 11.5`)!
    col_ring_mask_arg = None
    col_ring = percept.get("colossus_ring")
    if col_ring is not None:
        det_cx, det_cy, r_col, t_rem_col, rcx_now, rcy_now, _, _ = col_ring
        d_det_now = math.hypot(pgx - det_cx, pgy - det_cy)
        d_curr_now = math.hypot(pgx - rcx_now, pgy - rcy_now)
        d_min_ring = min(d_det_now, d_curr_now)
        # CRITICAL (`Iter91_W12` `壮怪/巨神怪` 8-hit ring-rim ride fix!):
        # Because `carbon_vision.py` zeroes `aoe_ring_grid` along the warning ovals (`ad0=999`), shutting `col_ring_mask_arg` off
        # at `d_det_now >= r_col + 13.0` made the erased ring 100% invisible the moment the player stepped 13g outside `det_c`
        # (or while still `d_curr = 26g` inside!), causing the player to immediately reverse back onto the exploding 33.5g rim!
        # Keep `col_ring_mask_arg` active out to `r_col + 34.0` so no action can EVER step back onto the erased ring before detonation!
        if d_min_ring < r_col + 34.0:
            t_eval_r = max(0.16, min(0.58, float(t_rem_col) + 0.04))
            step_cap_r = np.maximum(0.0, np.minimum(ray_wall_dist * 108.0 - 4.0, speed_g * t_eval_r))
            end_rx_r = pgx + _RAY_COS * step_cap_r - det_cx
            end_ry_r = pgy + _RAY_SIN * step_cap_r - det_cy
            end_d_det = np.hypot(end_rx_r, end_ry_r)
            mid_cx_r = 0.45 * rcx_now + 0.55 * det_cx
            mid_cy_r = 0.45 * rcy_now + 0.55 * det_cy
            end_d_mid = np.hypot(pgx + _RAY_COS * step_cap_r - mid_cx_r, pgy + _RAY_SIN * step_cap_r - mid_cy_r)
            end_d_out = np.minimum(end_d_det, end_d_mid)
            ray_open_r = (e_samples[:, 1:4].min(axis=1) >= 8.0) & (b_samples[:, 1:4].min(axis=1) >= 5.5)
            req_out_margin = 4.5 if (d_min_ring >= r_col - 6.5) else 10.5
            out_rays_ok = ray_open_r & (end_d_out >= r_col + req_out_margin)
            can_break_out = True if (d_min_ring >= r_col + 14.0) else bool(np.any(out_rays_ok))
            if d_min_ring < r_col + 16.5:
                if can_break_out:
                    out_gain = np.where(ray_open_r, np.clip((end_d_out - r_col) / 20.0, -0.5, 1.0), -0.5)
                    ray_goal += out_gain.astype(np.float32) * 0.95
                else:
                    to_cx, to_cy = det_cx - pgx, det_cy - pgy
                    to_cd = max(1.0, math.hypot(to_cx, to_cy))
                    if d_det_now > 3.5:
                        ray_goal += np.maximum(0.0, (_RAY_COS * to_cx + _RAY_SIN * to_cy) / to_cd) * 0.92
            col_ring_mask_arg = (
                float(det_cx),
                float(det_cy),
                float(r_col),
                float(t_rem_col),
                can_break_out,
                float(rcx_now),
                float(rcy_now),
            )

    ray_goal = np.clip(ray_goal, -1.0, 1.0)

    wl = float(np.clip((pgx - w_min_x) / 160.0, 0.0, 1.0))
    wr = float(np.clip((w_max_x - pgx) / 160.0, 0.0, 1.0))
    wt = float(np.clip((pgy - w_min_y) / 120.0, 0.0, 1.0))
    wb = float(np.clip((w_max_y - pgy) / 120.0, 0.0, 1.0))
    w_cx = 0.5 * (w_min_x + w_max_x)
    w_cy = 0.5 * (w_min_y + w_max_y)
    rel_cx = float(np.clip((pgx - w_cx) / 220.0, -1.0, 1.0))
    rel_cy = float(np.clip((pgy - w_cy) / 150.0, -1.0, 1.0))

    dyn_sorted = sorted(dyn_threats, key=lambda item: math.hypot(item[0], item[1]) / max(25.0, math.hypot(item[2], item[3])))
    t_feats: List[float] = []
    for k_t in range(2):
        if k_t < len(dyn_sorted):
            trx, try_, tvx, tvy, _ = dyn_sorted[k_t]
            t_feats.extend([
                float(np.clip(trx / 100.0, -1.0, 1.0)),
                float(np.clip(try_ / 100.0, -1.0, 1.0)),
                float(np.clip(tvx / 105.0, -1.0, 1.0)),
                float(np.clip(tvy / 105.0, -1.0, 1.0)),
            ])
        else:
            t_feats.extend([0.0, 0.0, 0.0, 0.0])

    global_vec = np.array(
        [
            wl * 2.0 - 1.0,
            wr * 2.0 - 1.0,
            wt * 2.0 - 1.0,
            wb * 2.0 - 1.0,
            rel_cx,
            rel_cy,
            float(last_dir[0]),
            float(last_dir[1]),
            hp_ratio * 2.0 - 1.0,
            float(np.clip(pressure - 0.5, -1.0, 1.0)),
            float(np.clip((speed_g - 72.5) / 30.0, -1.0, 1.0)),
            nearest_fruit_vec[0],
            nearest_fruit_vec[1],
            nearest_fruit_vec[2],
            *t_feats,
        ],
        dtype=np.float32,
    )

    obs_vec = np.concatenate(
        [
            ray_wall_dist * 2.0 - 1.0,   # [0:16]
            ray_step_mob * 2.0 - 1.0,    # [16:32]
            ray_mid_mob * 2.0 - 1.0,     # [32:48]
            ray_far_open * 2.0 - 1.0,    # [48:64]
            ray_step_haz * 2.0 - 1.0,    # [64:80]
            ray_mid_haz * 2.0 - 1.0,     # [80:96]
            ray_goal,                    # [96:112]
            dyn_clr_8,                   # [112:120]
            global_vec,                  # [120:142]
        ]
    ).astype(np.float32)

    # CRITICAL SIM-TO-REAL LANDMINE PARITY LAW (Iter40_W11 Crocodile `鳄鱼` `aoe_edt=0.0` one-shot fix!):
    # In `sim_env.py` training (`get_fast_obs_and_mask`), `ring_cages` (`b_rad=5.0` = `aoe_edt + 2.0`) WERE included in `b_dist_all`
    # inside the kinematic safety mask! Passing `np.minimum(bullet_edt, aoe_edt + 2.0)` aligns live safety masking 1:1 with
    # training so the player NEVER stands on or walks onto Crocodile/Mother/Colossus ground eruption ovals!
    # Contour-merge-proof effective monster load (`Iter92_W15` f=27188..27287 fix: when 30+ monsters weld into 1 giant
    # connected continent of 4,500+ grid cells, OpenCV `enemy_count` drops to 11..15 — never shut off horde-meatball guards!):
    eff_enemy_load = max(enemy_cnt, int(np.count_nonzero(enemy_edt <= 0.5) // 135))
    haz_edt = np.minimum(bullet_edt, aoe_edt + 2.0) if aoe_edt is not None else bullet_edt
    mask = compute_kinematic_safety_mask(
        pgx=pgx,
        pgy=pgy,
        speed_g=speed_g,
        w_bounds=(w_min_x, w_min_y, w_max_x, w_max_y),
        enemy_edt=enemy_edt,
        bullet_edt=haz_edt,
        dyn_threats=dyn_threats,
        moving_projs=moving_projs,
        slash_active=slash_active,
        last_dir=last_dir,
        colossus_ring=col_ring_mask_arg,
        n_raw_projs=len(percept.get("projs", ())),
        enemy_cnt=eff_enemy_load,
        has_elite=bool(percept.get("elites_g")),
        hp_ratio=hp_ratio,
    )
    # Bullet-Hell Deep-Horde vs Wide-Open Highway Escape Filter (`Iter80_W16` 9s-left f=28746..28752 `61..71` orbs `a1_SE/a2_S`
    # 35-mob bullet-nest dive vs `a6_North` `smob=1.00, mmob=1.00, fopn=1.00` wide-open highway fix — strictly gated on `>=38` projectiles!):
    ix0_m = min(W_GRID - 1, max(0, int(round(pgx))))
    iy0_m = min(H_GRID - 1, max(0, int(round(pgy))))
    if (
        slash_active
        and (bool(percept.get("elites_g")) or int(percept.get("slash_tele_count", 0)) >= 4)
        and col_ring_mask_arg is None
        and float(haz_edt[iy0_m, ix0_m]) <= 3.5
    ):
        # Universal Orthogonal Red-Laser Exit Dominance (`Iter87_W11` f=16742 Butcher fan & `Iter100_W15` vf=26168 `疯狂斩击者` `'X'`-cross
        # where `sl=1..6` and damage digits hide `elites_g`, pruning `N end_bd=1.0, end_ed=0.0` in favor of `NW end_bd=5.5, end_ed=4.1`!):
        w_cx1, w_cx2 = min(pgx, w_min_x + 10.2), max(pgx, w_max_x - 10.2)
        w_cy1, w_cy2 = min(pgy, w_min_y + 10.2), max(pgy, w_max_y - 10.5)
        end_bds8 = np.zeros(8, dtype=np.float32)
        end_eds8 = np.zeros(8, dtype=np.float32)
        for ai in range(8):
            iy_e = min(H_GRID - 1, max(0, int(round(min(w_cy2, max(w_cy1, pgy + float(DIRS_9[ai, 1]) * speed_g * 0.20))))))
            ix_e = min(W_GRID - 1, max(0, int(round(min(w_cx2, max(w_cx1, pgx + float(DIRS_9[ai, 0]) * speed_g * 0.20))))))
            end_bds8[ai] = float(haz_edt[iy_e, ix_e])
            end_eds8[ai] = float(enemy_edt[iy_e, ix_e])
        if bool(np.any(mask[:8] & (end_bds8 >= 6.2))):
            keep_orth = mask[:8] & (end_bds8 > 3.6)
            if bool(np.any(keep_orth)):
                mask[:8] = keep_orth
        elif bool(np.any(mask[:8] & (end_bds8 >= 4.8) & (end_eds8 >= 3.0))):
            keep_orth = mask[:8] & (end_bds8 > 2.8) & ~((end_bds8 < 4.5) & (end_eds8 <= 1.5))
            if bool(np.any(keep_orth)):
                mask[:8] = keep_orth
    elif (
        (not percept.get("_is_sim", False))
        and (not pursuers)
        and slash_active
        and col_ring_mask_arg is None
        and float(haz_edt[iy0_m, ix0_m]) <= 2.5
        and int(np.count_nonzero(mask[:8])) >= 2
    ):
        # Monster/Charger/Wall-Verified Perpendicular Slasher-Laser Exit (`Iter101_W7` vf=8651..8652 `sl=1..2, bd0=0.0`
        # walking `SW bd20=2.7..3.7` along the Slasher blade for 8 frames instead of `S bd20=7.5..9.4, bd28=13.2..15.2, ed20>=10.1`!):
        # Only prunes `end_bds8 <= 4.0` blade-lingering steps when a safe action simultaneously clears the laser (`bd20>=7.2, bd28>=12`),
        # monsters (`ed20>=9.5, ed28>=12`), walls (`ray_wall_dist>=0.35`), and dynamic chargers/pursuers (`dyn_clr_8>=0.35`)!
        w_cx1_s, w_cx2_s = min(pgx, w_min_x + 10.2), max(pgx, w_max_x - 10.2)
        w_cy1_s, w_cy2_s = min(pgy, w_min_y + 10.2), max(pgy, w_max_y - 10.5)
        end_bds8_s = np.zeros(8, dtype=np.float32)
        bd28_8_s = np.zeros(8, dtype=np.float32)
        end_eds8_s = np.zeros(8, dtype=np.float32)
        ed28_8_s = np.zeros(8, dtype=np.float32)
        for ai in range(8):
            if not mask[ai]:
                continue
            ux_s, uy_s = float(DIRS_9[ai, 0]), float(DIRS_9[ai, 1])
            ix20_s = min(W_GRID - 1, max(0, int(round(min(w_cx2_s, max(w_cx1_s, pgx + ux_s * speed_g * 0.20))))))
            iy20_s = min(H_GRID - 1, max(0, int(round(min(w_cy2_s, max(w_cy1_s, pgy + uy_s * speed_g * 0.20))))))
            ix28_s = min(W_GRID - 1, max(0, int(round(min(w_cx2_s, max(w_cx1_s, pgx + ux_s * speed_g * 0.28))))))
            iy28_s = min(H_GRID - 1, max(0, int(round(min(w_cy2_s, max(w_cy1_s, pgy + uy_s * speed_g * 0.28))))))
            end_bds8_s[ai] = float(haz_edt[iy20_s, ix20_s])
            bd28_8_s[ai] = float(haz_edt[iy28_s, ix28_s])
            end_eds8_s[ai] = float(enemy_edt[iy20_s, ix20_s])
            ed28_8_s[ai] = float(enemy_edt[iy28_s, ix28_s])
        ed0_s = float(enemy_edt[iy0_m, ix0_m])
        req_ed20_s = max(7.8, min(9.5, ed0_s + 2.0))
        act_wall8_s = ray_wall_dist[0:16:2]
        orth_cands_s = (
            mask[:8]
            & (end_bds8_s >= 7.2)
            & (bd28_8_s >= 12.0)
            & (end_eds8_s >= req_ed20_s)
            & (ed28_8_s >= 11.0)
            & (act_wall8_s >= 0.35)
        )
        if bool(np.any(orth_cands_s)):
            best_orth_dyn = float(np.max(dyn_clr_8[orth_cands_s]))
            prune_linger_s = (
                mask[:8]
                & (end_bds8_s <= 4.0)
                & ((best_orth_dyn >= 0.20) | (best_orth_dyn >= dyn_clr_8 - 0.18))
            )
            keep_orth_s = mask[:8] & (~prune_linger_s)
            if bool(np.any(keep_orth_s)):
                mask[:8] = keep_orth_s

    if col_ring_mask_arg is None and enemy_cnt >= 16 and len(percept.get("projs", ())) >= 38:
        act_wall8 = ray_wall_dist[0:16:2]
        act_smob8 = ray_step_mob[0:16:2]
        act_mmob8 = ray_mid_mob[0:16:2]
        act_fopn8 = ray_far_open[0:16:2]
        act_shaz8 = ray_step_haz[0:16:2]
        has_wide_highway = bool(
            np.any(
                mask[:8]
                & (act_wall8 >= 0.72)
                & (act_smob8 >= 0.80)
                & (act_mmob8 >= 0.75)
                & (act_fopn8 >= 0.72)
                & (act_shaz8 >= 0.22)
            )
        )
        if has_wide_highway:
            crowded_horde_sector = (act_mmob8 <= 0.35) & (act_fopn8 <= 0.32)
            if np.any(mask[:8] & (~crowded_horde_sector)):
                mask[:8] &= ~crowded_horde_sector
    elif (
        col_ring_mask_arg is None
        and (not percept.get("chargers_g"))
        and (not percept.get("elites_g"))
        and eff_enemy_load >= 16
        and hp_ratio <= 0.55
        and len(percept.get("projs", ())) <= 16
    ):
        # True Live-Horde Meatball vs Wide-Open Arena Escape Filter (`Iter84_W13` f=21448/21452 & `Iter86_W11` Pursuer+Horde meatball fix!
        # Uses `raw_e_samples` without `spawn_edt` so W7/W12 floor `'X'` marks are NEVER misclassified as a meatball,
        # and checks `dyn_clr_8 >= 0.12` so it remains active on Pursuer waves whenever a Pursuer-free open escape exists!):
        act_wall8 = ray_wall_dist[0:16:2]
        raw_smob8 = np.clip(raw_e_samples[0:16:2, 1:4].min(axis=1) / 22.0, 0.0, 1.0)
        raw_mmob8 = np.clip(raw_e_samples[0:16:2, 4:10].min(axis=1) / 32.0, 0.0, 1.0)
        raw_fopn8 = np.clip(raw_e_samples[0:16:2, 10:].mean(axis=1) / 42.0, 0.0, 1.0)
        act_shaz8 = ray_step_haz[0:16:2]
        act_mhaz8 = ray_mid_haz[0:16:2]
        has_clear_escape = bool(
            np.any(
                mask[:8]
                & (dyn_clr_8 >= 0.12)
                & (act_wall8 >= 0.48)
                & (raw_smob8 >= 0.42)
                & (raw_mmob8 >= 0.35)
                & (act_shaz8 >= 0.85)
                & (act_mhaz8 >= 0.35)
            )
        )
        if has_clear_escape:
            meatball_or_wall_dive = (raw_mmob8 <= 0.04) & ((raw_fopn8 <= 0.14) | (act_wall8 <= 0.25))
            if np.any(mask[:8] & (~meatball_or_wall_dive)):
                mask[:8] &= ~meatball_or_wall_dive

    # Close-Contact Monster-Hitbox Graze Dominance Pruning (`Iter95_W9` Hit #4 f=13858..13861 `NW min_ed=5.6` into
    # 2 point-blank `带鳍外星人` jaws vs `W min_ed=12.4` wide-open floor fix!):
    # Because `compute_kinematic_safety_mask` returns a binary boolean mask (`PPO` ignores `risk[a]` among `safe=True`),
    # an action that plunges `>=3.2g` closer to a monster down to `min_ed <= 6.3g` (inside the `6.8g` combined body hitbox!)
    # must NEVER remain `safe=True` when another `safe=True` direction offers `>=11.0g` (`+5.0g` wider!) monster clearance,
    # `>=26g` wall room, and equal-or-better bullet & dynamic-threat clearance!
    if (
        (not percept.get("_is_sim", False))
        and col_ring_mask_arg is None
        and (not slash_active)
        and len(percept.get("projs", ())) < 28
        and int(np.count_nonzero(mask[:8])) >= 2
    ):
        ed0_cur = float(enemy_edt[iy0_m, ix0_m])
        w_cx1_g, w_cx2_g = min(pgx, w_min_x + 10.2), max(pgx, w_max_x - 10.2)
        w_cy1_g, w_cy2_g = min(pgy, w_min_y + 10.2), max(pgy, w_max_y - 10.5)
        act_wall8_g = ray_wall_dist[0:16:2]
        s_med = np.zeros(8, dtype=np.float32)
        s_mbd = np.zeros(8, dtype=np.float32)
        safe_idxs = [ai for ai in range(8) if mask[ai]]
        for ai in safe_idxs:
            ex_g = min(w_cx2_g, max(w_cx1_g, pgx + float(DIRS_9[ai, 0]) * speed_g * 0.20))
            ey_g = min(w_cy2_g, max(w_cy1_g, pgy + float(DIRS_9[ai, 1]) * speed_g * 0.20))
            med_i = 999.0
            mbd_i = 999.0
            for fr_g in (0.35, 0.56, 0.78, 1.0):
                ix_g = min(W_GRID - 1, max(0, int(round(pgx + (ex_g - pgx) * fr_g))))
                iy_g = min(H_GRID - 1, max(0, int(round(pgy + (ey_g - pgy) * fr_g))))
                if fr_g >= 0.55:
                    med_i = min(med_i, float(enemy_edt[iy_g, ix_g]))
                mbd_i = min(mbd_i, float(haz_edt[iy_g, ix_g]))
            s_med[ai] = med_i
            s_mbd[ai] = mbd_i
        prune_m = np.zeros(8, dtype=bool)
        req_open_ed = 8.5 if ed0_cur <= 5.5 else 11.0
        for ai in safe_idxs:
            if not (s_med[ai] <= 6.3 and s_med[ai] <= max(6.2, ed0_cur - 2.6)):
                continue
            for bi in safe_idxs:
                if bi == ai:
                    continue
                if (
                    s_med[bi] >= max(req_open_ed, float(s_med[ai]) + 4.2)
                    and s_mbd[bi] >= min(13.0, float(s_mbd[ai]) - 0.8)
                    and float(act_wall8_g[bi]) >= 0.24
                    and (float(dyn_clr_8[bi]) >= float(dyn_clr_8[ai]) - 0.18 or float(dyn_clr_8[bi]) >= 0.35)
                ):
                    prune_m[ai] = True
                    break
        if bool(np.any(prune_m)) and bool(np.any(mask[:8] & (~prune_m))):
            mask[:8] &= ~prune_m
    return obs_vec, mask


def compute_kinematic_safety_mask(
    pgx: float,
    pgy: float,
    speed_g: float,
    w_bounds: Tuple[float, float, float, float],
    enemy_edt: np.ndarray,
    bullet_edt: np.ndarray,
    dyn_threats: List[Tuple[float, float, float, float, float]],
    moving_projs: List[Tuple[float, float, float, float]],
    slash_active: bool,
    last_dir: Tuple[float, float] = (0.0, 0.0),
    colossus_ring: Any = None,
    n_raw_projs: int = 0,
    enemy_cnt: int = 0,
    has_elite: bool = False,
    hp_ratio: float = 1.0,
) -> np.ndarray:
    """Mask out instantaneously suicidal 0.20s moves & wall-pin approaches under heavy threat.
    Uses smooth convex penetration energy (NO step-cliffs!) so surrounded tie-breaks ALWAYS pick the widest perpendicular dodge!
    """
    w_min_x, w_min_y, w_max_x, w_max_y = w_bounds
    cx1, cx2 = min(pgx, w_min_x + 10.2), max(pgx, w_max_x - 10.2)
    cy1, cy2 = min(pgy, w_min_y + 10.2), max(pgy, w_max_y - 10.5)

    ix0 = min(W_GRID - 1, max(0, int(round(pgx))))
    iy0 = min(H_GRID - 1, max(0, int(round(pgy))))
    ed0 = float(enemy_edt[iy0, ix0])
    bd0 = float(bullet_edt[iy0, ix0])
    haz_thresh = 6.5 if slash_active else 5.2
    under_threat = (ed0 < 34.0) or (bd0 < 26.0) or bool(dyn_threats) or bool(moving_projs)
    heavy_threat = (ed0 < 23.0) or (bd0 < 18.0) or bool(dyn_threats) or slash_active

    d_wl0, d_wr0 = pgx - w_min_x, w_max_x - pgx
    d_wt0, d_wb0 = pgy - w_min_y, w_max_y - pgy

    risk = np.zeros(9, dtype=np.float32)
    safe = np.ones(9, dtype=bool)
    slide_1w_cand = np.zeros(9, dtype=bool)
    hard_collided = np.zeros(9, dtype=bool)

    for a in range(9):
        dx, dy = float(DIRS_9[a, 0]), float(DIRS_9[a, 1])
        if a == 8 and under_threat:
            safe[a] = False
            hard_collided[a] = True
            risk[a] += 220.0
            continue

        # Surrounded Breach-Commitment Hysteresis (Iter26_W12 `SE -> W -> E` 20ms chattering & Iter74_W15 `NW <-> SE` top-wall tie-break fix!):
        # Only affects `risk[a]` tie-breaking when `not safe.any()` fires, ensuring committed punch-through instead of 0-velocity vibration!
        if a < 8 and (last_dir[0] != 0.0 or last_dir[1] != 0.0):
            ldot = dx * last_dir[0] + dy * last_dir[1]
            risk[a] -= 68.0 * ldot
            if ldot < -0.45:
                risk[a] += 88.0

        raw_ex = pgx + dx * speed_g * 0.20
        raw_ey = pgy + dy * speed_g * 0.20
        ex = min(cx2, max(cx1, raw_ex))
        ey = min(cy2, max(cy1, raw_ey))
        disp = math.hypot(ex - pgx, ey - pgy)
        if a < 8 and under_threat and disp < speed_g * 0.11:
            safe[a] = False
            hard_collided[a] = True
            stall_pen = speed_g * 0.15 - disp
            risk[a] += 260.0 + stall_pen * stall_pen * 4.5

        pvx, pvy = (ex - pgx) / 0.20, (ey - pgy) / 0.20
        min_ed_s, min_bd_s = 999.0, 999.0
        for frac in (0.30, 0.55, 0.80, 1.00):
            sx = min(W_GRID - 1, max(0, int(round(pgx + (ex - pgx) * frac))))
            sy = min(H_GRID - 1, max(0, int(round(pgy + (ey - pgy) * frac))))
            min_ed_s = min(min_ed_s, float(enemy_edt[sy, sx]))
            min_bd_s = min(min_bd_s, float(bullet_edt[sy, sx]))

        # Unclamped Early Wall-Pin, Wall-Slam Tie-Break Shield & True 2D Radial Corner-Vertex Ejection
        # (preserves 95.8%+ `d_w0 < 27.5` `safe[a]` distribution while preventing `not safe.any()` from preferring a point-blank
        # `min_ed_s=4.6` monster collision over a wide-open `min_ed_s>=12.5` diagonal 1-wall highway slide in Iter52_W10 f=15244!):
        #   1) When centering inside the hollow eye of a late Colossus ring (`colossus_ring[4] == False`), relax the soft 27.5g
        #      wall-approach buffer down to 14.5g so a nearby wall NEVER pushes the player out of the safe eye onto the exploding rim!
        #   2) When ONLY pure flying orbs are nearby (`pure_orb_dodge`: `ed0 >= 25.0`, zero chargers/pursuers/elites, zero Slasher lasers,
        #      `Iter77_W16` Hit #1 f=28692..28696 fix!), relax the anti-monster-pin 27.5g/40.0g buffer to 15.5g/23.0g so a lone orb
        #      NEVER hard-bans bullet-free South/SW/West dodges at `d_wb0=26g` and forces the player NW straight into the bullet!
        pure_orb_dodge = (ed0 >= 25.0) and (not dyn_threats) and (not slash_active) and (colossus_ring is None)
        w_buf_lim = (
            14.5
            if (colossus_ring is not None and not colossus_ring[4])
            else (15.5 if pure_orb_dodge else 27.5)
        )
        corner_v_lim = 23.0 if pure_orb_dodge else 40.0
        if a < 8 and heavy_threat:
            d_wl1, d_wr1 = raw_ex - w_min_x, w_max_x - raw_ex
            d_wt1, d_wb1 = raw_ey - w_min_y, w_max_y - raw_ey
            in_2wall_corner = (min(d_wl0, d_wr0) < 56.0) and (min(d_wt0, d_wb0) < 48.0)
            xv_c = w_min_x if d_wl0 < d_wr0 else w_max_x
            yv_c = w_min_y if d_wt0 < d_wb0 else w_max_y
            dv0_c = math.hypot(pgx - xv_c, pgy - yv_c)
            dv1_c = math.hypot(raw_ex - xv_c, raw_ey - yv_c)
            escapes_2wall_corner = (dv1_c >= dv0_c + 2.5) and (min(d_wl1, d_wr1, d_wt1, d_wb1) >= 13.5)
            end_ed_slide = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey)))), min(W_GRID - 1, max(0, int(round(ex))))])
            end_bd_c = float(bullet_edt[min(H_GRID - 1, max(0, int(round(ey)))), min(W_GRID - 1, max(0, int(round(ex))))])
            clean_laser_exit_1w = (
                slash_active
                and bd0 <= haz_thresh
                and min_ed_s >= 5.5
                and end_bd_c >= max(8.8, bd0 + 4.5)
                and min_bd_s >= max(1.8, bd0 - 0.3)
                and disp >= speed_g * 0.14
            )
            ex36_sl = min(cx2, max(cx1, pgx + dx * speed_g * 0.36))
            ey36_sl = min(cy2, max(cy1, pgy + dy * speed_g * 0.36))
            ed36_slide = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey36_sl)))), min(W_GRID - 1, max(0, int(round(ex36_sl))))])
            is_open_1wall_slide = (
                ((not in_2wall_corner) or escapes_2wall_corner)
                and ((not (slash_active and min(d_wl1, d_wr1, d_wt1, d_wb1) < 10.5)) or clean_laser_exit_1w)
                and (dx != 0.0 and dy != 0.0)
                and (disp >= speed_g * 0.13)
                and (
                    min_ed_s >= 12.5
                    or (end_ed_slide >= max(8.5, ed0 + 2.5) and min_ed_s >= min(4.6, ed0 - 0.2))
                    or (min_ed_s >= 7.8 and end_ed_slide >= max(8.5, ed0 + 0.5))
                    or (min_ed_s >= 5.0 and end_ed_slide >= 6.5 and ed36_slide >= max(12.0, ed0 + 3.5))
                )
                and ((min_bd_s >= haz_thresh + 3.5) or clean_laser_exit_1w)
            )
            if is_open_1wall_slide and min(d_wl1, d_wr1, d_wt1, d_wb1) >= 10.2:
                slide_1w_cand[a] = True
            c_mult = (0.75 if is_open_1wall_slide else 3.2) if in_2wall_corner else (0.75 if is_open_1wall_slide else 1.8)
            slam_mult = 1.8 if is_open_1wall_slide else 14.0
            eff_w_lim = 13.5 if clean_laser_exit_1w else w_buf_lim
            eff_wb_lim = 9.5 if clean_laser_exit_1w else (w_buf_lim + 0.5)
            if d_wl0 < eff_w_lim and d_wl1 < d_wl0 - 1.2:
                safe[a] = False
                risk[a] += (29.5 - max(-12.0, d_wl1)) ** 2 * c_mult
                if d_wl1 < 14.5:
                    risk[a] += (15.5 - max(-12.0, d_wl1)) ** 2 * slam_mult
            if d_wr0 < eff_w_lim and d_wr1 < d_wr0 - 1.2:
                safe[a] = False
                risk[a] += (29.5 - max(-12.0, d_wr1)) ** 2 * c_mult
                if d_wr1 < 14.5:
                    risk[a] += (15.5 - max(-12.0, d_wr1)) ** 2 * slam_mult
            if d_wt0 < eff_w_lim and d_wt1 < d_wt0 - 1.2:
                safe[a] = False
                risk[a] += (29.5 - max(-12.0, d_wt1)) ** 2 * c_mult
                if d_wt1 < 14.5:
                    risk[a] += (15.5 - max(-12.0, d_wt1)) ** 2 * slam_mult
            if d_wb0 < eff_wb_lim and d_wb1 < d_wb0 - 1.2:
                safe[a] = False
                risk[a] += (30.0 - max(-12.0, d_wb1)) ** 2 * c_mult
                if d_wb1 < 15.0:
                    risk[a] += (16.0 - max(-12.0, d_wb1)) ** 2 * slam_mult
            open_parallel_corridor_c = False
            if min(d_wl0, d_wr0) < 50.0 and min(d_wt0, d_wb0) < 48.0:
                clean_laser_dodge_c = (
                    slash_active
                    and bd0 <= haz_thresh
                    and min_ed_s >= 7.8
                    and min_bd_s >= bd0 + 2.2
                    and end_bd_c >= 14.0
                    and min(d_wl1, d_wr1, d_wt1, d_wb1) >= 11.0
                    and disp >= speed_g * 0.16
                )
                open_parallel_corridor_c = (
                    ed0 <= 7.5
                    and (dx == 0.0 or dy == 0.0)
                    and min(d_wl1, d_wr1, d_wt1, d_wb1) >= 21.0
                    and disp >= speed_g * 0.17
                    and end_ed_slide >= max(12.0, ed0 + 5.5)
                    and min_ed_s >= max(4.8, ed0 + 0.3)
                    and min_bd_s >= haz_thresh + 3.5
                )
                eff_corner_lim = (
                    28.0
                    if clean_laser_dodge_c
                    else (30.0 if open_parallel_corridor_c else corner_v_lim)
                )
                if dv1_c < eff_corner_lim and dv1_c < dv0_c - 1.5:
                    safe[a] = False
                    hard_collided[a] = True
                    # Steep corner-coffin energy (* 8.5) so `not safe.any()` ALWAYS punches North/East out of a closing corner rather than diving West into 0-velocity certain death!
                    risk[a] += (44.0 - max(-12.0, dv1_c)) ** 2 * 8.5
                elif (not pure_orb_dodge) and colossus_ring is None and (not is_open_1wall_slide) and (not clean_laser_dodge_c) and (not open_parallel_corridor_c):
                    # Corner Near-Wall Direct Slam Guard (`Iter88_W8` f=10741 `d_wr0=29.6 > 27.5, d_wt0=42.1` vetoing `N` at `dv1_c=39.8`
                    # while leaving `E (+1,0) -> d_wr1=14.1` straight into the Right Wall as `safe=['E','SE']` fix!):
                    min_dw1_c = min(
                        d_wl1 if d_wl1 < d_wl0 - 7.5 else 999.0,
                        d_wr1 if d_wr1 < d_wr0 - 7.5 else 999.0,
                        d_wt1 if d_wt1 < d_wt0 - 7.5 else 999.0,
                        d_wb1 if d_wb1 < d_wb0 - 7.5 else 999.0,
                    )
                    if min_dw1_c < 16.0:
                        safe[a] = False
                        hard_collided[a] = True
                        risk[a] += (18.5 - max(-12.0, min_dw1_c)) ** 2 * 12.5
            # Anti-Wall-Monster-Sandwich Cul-de-Sac Veto (`Iter78_W16` f=69945..69947 `safe=[4]` 180-deg West reversal fix!):
            # When walking TOWARD an outer wall `<48g` away and a monster pack ALREADY blocks `0.34s` ahead (`ed34 <= 3.2`),
            # that `0.20s` pocket is a sealed coffin between the horde and the wall — never leave it as the sole `safe=True` action!
            if (
                (dx < -0.3 and d_wl0 < 48.0)
                or (dx > 0.3 and d_wr0 < 48.0)
                or (dy < -0.3 and d_wt0 < 44.0)
                or (dy > 0.3 and d_wb0 < 44.0)
            ):
                ex34_w = min(cx2, max(cx1, pgx + dx * speed_g * 0.34))
                ey34_w = min(cy2, max(cy1, pgy + dy * speed_g * 0.34))
                disp34_w = math.hypot(ex34_w - pgx, ey34_w - pgy)
                ed34_w = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey34_w)))), min(W_GRID - 1, max(0, int(round(ex34_w))))])
                if ed34_w <= 3.2 or (disp34_w < speed_g * 0.29 and ed34_w <= 6.5):
                    safe[a] = False
                    hard_collided[a] = True
                    risk[a] += (7.2 - min(6.8, ed34_w)) ** 2 * 30.0
                elif ed0 <= 6.8 and (not open_parallel_corridor_c):
                    # Horde-On-Back Dead-End Wall-Coffin Veto (`Iter82_W9` f=13381 `ed0=3.8, d_wr0=36.8 -> msk=[1,0,0,0,0,0,0,0]` East wall-pin fix!):
                    # When a monster pack is ALREADY touching our back (`ed0 <= 6.8`), walking directly into a solid wall `< 0.44s` ahead
                    # (`disp44_w < speed_g * 0.37`) seals us inside a 0-velocity trash-compactor strip — never leave it as `safe=True`!
                    ex44_w = min(cx2, max(cx1, pgx + dx * speed_g * 0.44))
                    ey44_w = min(cy2, max(cy1, pgy + dy * speed_g * 0.44))
                    if math.hypot(ex44_w - pgx, ey44_w - pgy) < speed_g * 0.37:
                        safe[a] = False
                        if not (is_open_1wall_slide and (not in_2wall_corner) and ed36_slide >= 11.5 and min(d_wl1, d_wr1, d_wt1, d_wb1) >= 10.2):
                            hard_collided[a] = True
                        risk[a] += 460.0

        if ed0 > 5.0 and min_ed_s <= min(4.8, ed0 - 0.6):
            safe[a] = False
            hard_collided[a] = True
        elif ed0 <= 5.0:
            # Symmetric close-contact monster-pack shield (`Iter74_W15` f=26862/26889 `ed0=2.9..3.8` plunging into `end_ed=0.0` 60-mob pack,
            # `Iter86_W11` f=17566 `enemy_cnt>=20, ed0=4.65 -> min_ed_s=0.0`, & `Iter90_W12` f=19768 Elite/low-HP `ed0=3.8..4.8 -> SE min_ed_s=2.3` core-tunneling fix!):
            end_ed = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey)))), min(W_GRID - 1, max(0, int(round(ex))))])
            if (
                end_ed <= min(4.8, ed0 + 1.2)
                or (enemy_cnt >= 20 and ed0 >= 3.8 and min_ed_s <= 0.5)
                or ((has_elite or hp_ratio <= 0.36) and ed0 >= 3.4 and min_ed_s <= ed0 - 1.4)
            ):
                safe[a] = False
                hard_collided[a] = True
        if min_ed_s < 10.2:
            e_pen = 10.2 - min_ed_s
            # Melee monster pack collision deals 25..40 multi-hit body-block damage vs ~7 dmg for grazing 1 orb (Iter35_W16 fix!)
            risk[a] += e_pen * e_pen * 18.5

        proj_risk_a = 0.0
        if bd0 > haz_thresh and min_bd_s <= haz_thresh - 0.2:
            safe[a] = False
            hard_collided[a] = True
        elif bd0 <= haz_thresh:
            end_bd = float(bullet_edt[min(H_GRID - 1, max(0, int(round(ey)))), min(W_GRID - 1, max(0, int(round(ex))))])
            if end_bd <= min(haz_thresh, bd0 + 1.6):
                safe[a] = False
                hard_collided[a] = True
                proj_risk_a += (haz_thresh + 3.0 - end_bd) ** 2 * 8.5
                if slash_active and has_elite and bd0 <= 2.2 and end_bd <= 1.0:
                    # Extra Boss/Mad-Slasher laser-centerline linger penalty:
                    proj_risk_a += 380.0
        if slash_active:
            min_bd_dense = min_bd_s
            for frac_b in (0.18, 0.42, 0.68):
                sx_b = min(W_GRID - 1, max(0, int(round(pgx + (ex - pgx) * frac_b))))
                sy_b = min(H_GRID - 1, max(0, int(round(pgy + (ey - pgy) * frac_b))))
                min_bd_dense = min(min_bd_dense, float(bullet_edt[sy_b, sx_b]))
            if bd0 > 2.5 and min_bd_dense <= 2.2:
                # Tie-break only: never jump back across a live red laser core (`Iter87_W11` f=17016 `E` fix!)
                proj_risk_a += (3.6 - min_bd_dense) ** 2 * 165.0
        if min_bd_s < haz_thresh + 3.5:
            b_pen = (haz_thresh + 3.5) - min_bd_s
            proj_risk_a += b_pen * b_pen * (10.0 if slash_active else 7.5)

        ex36 = min(cx2, max(cx1, pgx + dx * speed_g * 0.36))
        ey36 = min(cy2, max(cy1, pgy + dy * speed_g * 0.36))
        pvx36, pvy36 = (ex36 - pgx) / 0.36, (ey36 - pgy) / 0.36
        ex46 = min(cx2, max(cx1, pgx + dx * speed_g * 0.46))
        ey46 = min(cy2, max(cy1, pgy + dy * speed_g * 0.46))
        pvx46, pvy46 = (ex46 - pgx) / 0.46, (ey46 - pgy) / 0.46

        # Delayed-Detonation Red Laser (`斩击者` / `触手`, `slash_active == True`) Tie-Break Only (`Iter81_W12` f=19792 & `Iter101_W7` vf=8547 `SE bd20=3.8, bd28=0.0` gap-jump fix!):
        # NEVER alter `safe[a]` beyond 0.20s (which traps W7/W12 kiting at 31g away!); ONLY break `not safe.any()` ties
        # away from walking directly onto a `min(bd28, bd36) <= 3.5` red laser core 0.28..0.36s ahead!
        if a < 8 and slash_active:
            end_bd20_s = float(bullet_edt[min(H_GRID - 1, max(0, int(round(ey)))), min(W_GRID - 1, max(0, int(round(ex))))])
            ex28_s = min(cx2, max(cx1, pgx + dx * speed_g * 0.28))
            ey28_s = min(cy2, max(cy1, pgy + dy * speed_g * 0.28))
            bd28_s = float(bullet_edt[min(H_GRID - 1, max(0, int(round(ey28_s)))), min(W_GRID - 1, max(0, int(round(ex28_s))))])
            ix36_s = min(W_GRID - 1, max(0, int(round(ex36))))
            iy36_s = min(H_GRID - 1, max(0, int(round(ey36))))
            bd36_s = float(bullet_edt[iy36_s, ix36_s])
            if bd28_s <= 2.5 and bd28_s < end_bd20_s - 1.0:
                bd36_s = min(bd36_s, bd28_s)
            if bd36_s < 9.5:
                proj_risk_a += (10.5 - bd36_s) ** 2 * 12.0

        # Bullet-Hell Mid-Horizon (`0.36..0.46s`) Horde-Wall Tie-Break Energy (`Iter80_W16` f=28746..28752 fix!):
        # When `not safe.any()` fires in an extreme 38+ orb bullet storm, NEVER assign `0.0` monster risk to marching
        # straight into an `ed=0.0` 35-monster wall `0.36s` ahead (`a1_SE`) over a monster-free `ed>=32g` North highway (`a6_N`)!
        if a < 8 and (len(moving_projs) >= 32 or n_raw_projs >= 38):
            ed36_m = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey36)))), min(W_GRID - 1, max(0, int(round(ex36))))])
            ed46_m = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey46)))), min(W_GRID - 1, max(0, int(round(ex46))))])
            min_ed_mid = min(ed36_m, ed46_m)
            if min_ed_mid < 13.5:
                m_pen = 13.5 - min_ed_mid
                risk[a] += m_pen * m_pen * 11.5
        elif a < 8 and enemy_cnt >= 18 and (not slash_active):
            # Melee-Horde Mid/Far-Horizon (`0.36..0.66s`) Forward-Wall-Bounded Meatball Repulsion
            # (`Iter85_W12`, `Iter82_W9` f=13381 Right-Wall coffin & `Iter86_W11` f=17408/17552/17566 fix!):
            # Bound `ed` ONLY by walls in the forward half-space `(dx, dy)` is approaching so a 10g wall strip (`E/NE` at f=13381)
            # NEVER fakes `ed=29.5` open space while parallel wall-highway escapes (`N` at f=13381, `W` at f=17566) keep full clearance!
            def _fwd_wall_ed(gx_p: float, gy_p: float) -> float:
                raw_e = float(enemy_edt[min(H_GRID - 1, max(0, int(round(gy_p)))), min(W_GRID - 1, max(0, int(round(gx_p))))])
                fw = 999.0
                if dx > 0.2:
                    fw = min(fw, max(0.0, w_max_x - gx_p - 8.0))
                elif dx < -0.2:
                    fw = min(fw, max(0.0, gx_p - w_min_x - 8.0))
                if dy > 0.2:
                    fw = min(fw, max(0.0, w_max_y - gy_p - 8.5))
                elif dy < -0.2:
                    fw = min(fw, max(0.0, gy_p - w_min_y - 8.0))
                return min(raw_e, fw)

            ex28 = min(cx2, max(cx1, pgx + dx * speed_g * 0.28))
            ey28 = min(cy2, max(cy1, pgy + dy * speed_g * 0.28))
            ed28_raw = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey28)))), min(W_GRID - 1, max(0, int(round(ex28))))])
            ed36_raw = float(enemy_edt[min(H_GRID - 1, max(0, int(round(ey36)))), min(W_GRID - 1, max(0, int(round(ex36))))])
            if colossus_ring is None and ed0 >= 3.2 and ed28_raw <= 1.2 and ed36_raw <= 1.2:
                # 0.28..0.36s Head-On Solid Meatball Dive Veto & Tie-Break Repulsion (`Iter92_W15` f=27127 `SW ed28=0.0, ed36=1.0` dive fix!):
                safe[a] = False
                hard_collided[a] = True
                risk[a] += 620.0
            ex66 = min(cx2, max(cx1, pgx + dx * speed_g * 0.66))
            ey66 = min(cy2, max(cy1, pgy + dy * speed_g * 0.66))
            ed28_h = _fwd_wall_ed(ex28, ey28)
            ed36_h = _fwd_wall_ed(ex36, ey36)
            ed46_h = _fwd_wall_ed(ex46, ey46)
            ed66_h = _fwd_wall_ed(ex66, ey66)
            min_ed_h = min(ed28_h, ed36_h, ed46_h)
            if min_ed_h < 10.5:
                h_pen = 10.5 - min_ed_h
                risk[a] += h_pen * h_pen * 9.5
            if ed46_h < 8.5 and ed66_h < 6.0:
                d_pen = 8.8 - 0.5 * (ed46_h + ed66_h)
                risk[a] += d_pen * d_pen * 13.5
            elif ed66_h < 4.2 and ed66_h < ed0 - 2.0:
                risk[a] += (6.8 - ed66_h) ** 2 * 12.0

        for trx, try_, tvx, tvy, trad in dyn_threats:
            rx0, ry0 = -trx, -try_
            is_fast_dash = (tvx * tvx + tvy * tvy) >= 8464.0
            t_hor = 0.46 if is_fast_dash else 0.24
            vx_use, vy_use = (pvx46, pvy46) if is_fast_dash else (pvx, pvy)
            rvx, rvy = vx_use - tvx, vy_use - tvy
            rv2 = rvx * rvx + rvy * rvy
            tau = 0.0 if rv2 < 1e-6 else max(0.0, min(t_hor, -(rx0 * rvx + ry0 * rvy) / rv2))
            d_min = math.hypot(rx0 + rvx * tau, ry0 + rvy * tau)
            d_now = math.hypot(trx, try_)
            if d_min <= trad and (d_now > trad or d_min < d_now - 0.5):
                safe[a] = False
                hard_collided[a] = True
            if d_min < trad + 3.5:
                t_pen = (trad + 3.5) - d_min
                risk[a] += t_pen * t_pen * (8.0 if is_fast_dash else 5.5)
        for brx, bry, bvx_g, bvy_g in moving_projs[:16]:
            rx0, ry0 = -brx, -bry
            rvx, rvy = pvx36 - bvx_g, pvy36 - bvy_g
            rv2 = rvx * rvx + rvy * rvy
            tau = 0.0 if rv2 < 1e-6 else max(0.0, min(0.34, -(rx0 * rvx + ry0 * rvy) / rv2))
            d_b = math.hypot(rx0 + rvx * tau, ry0 + rvy * tau)
            d_now_b = math.hypot(brx, bry)
            if d_b <= 10.5 and (d_now_b > 10.5 or d_b < d_now_b - 0.4):
                safe[a] = False
                hard_collided[a] = True
            if d_b < 13.5:
                p_pen = 13.5 - d_b
                proj_risk_a += p_pen * p_pen * 6.0
        # Cap pure-orb tie-break risk (`<=740` when no Slasher/Boss laser is active) so 2 overlapping W16 Finned-Alien orbs
        # NEVER herd a 75HP/12Armor player into a 1,300+ risk wall-pin or 2,000+ risk melee monster pack!
        risk[a] += proj_risk_a if slash_active else min(740.0, proj_risk_a)

        # Colossus (`巨神怪` / `壮怪`) 0.54s Drifting 16-Oval Ring Detonation Annulus Shield:
        if colossus_ring is not None:
            det_cx_m, det_cy_m, r_col_m, t_rem_m, break_out_m = colossus_ring[:5]
            rcx_m = float(colossus_ring[5]) if len(colossus_ring) >= 7 else det_cx_m
            rcy_m = float(colossus_ring[6]) if len(colossus_ring) >= 7 else det_cy_m
            t_ev_m = max(0.16, min(0.58, t_rem_m + 0.04))
            ex_col = min(cx2, max(cx1, pgx + dx * speed_g * t_ev_m))
            ey_col = min(cy2, max(cy1, pgy + dy * speed_g * t_ev_m))
            d_det_a = math.hypot(ex_col - det_cx_m, ey_col - det_cy_m)
            d_mid_a = math.hypot(ex_col - (0.45 * rcx_m + 0.55 * det_cx_m), ey_col - (0.45 * rcy_m + 0.55 * det_cy_m))
            # Also check 0.20s step endpoint `(ex, ey)` against the imminent ring rim so a player already outside `r_col + 14`
            # never takes a 0.20s step back onto the `r_col` exploding circumference while `t_ev_m` is long!
            d_step_det = math.hypot(ex - det_cx_m, ey - det_cy_m)
            ann_err = min(abs(d_det_a - r_col_m), abs(d_mid_a - r_col_m))
            if ann_err < 10.5 or (t_rem_m <= 0.26 and abs(d_step_det - r_col_m) < 10.5):
                safe[a] = False
                hard_collided[a] = True
                risk[a] += (11.0 - min(10.5, ann_err)) ** 2 * 22.0
            if break_out_m:
                d_eff_out = min(d_det_a, d_mid_a)
                if d_eff_out < r_col_m + 11.0 or d_step_det < min(r_col_m + 9.5, math.hypot(pgx - det_cx_m, pgy - det_cy_m) - 1.5):
                    safe[a] = False
                    hard_collided[a] = True
                    risk[a] += max(0.0, r_col_m + 12.0 - d_eff_out) ** 2 * 12.0
            else:
                if d_det_a > r_col_m - 10.5:
                    safe[a] = False
                    hard_collided[a] = True
                    risk[a] += (d_det_a - (r_col_m - 11.5)) ** 2 * 18.0

    if not safe.any():
        order = np.argsort(risk[:8])
        r_best = float(risk[int(order[0])])
        safe[int(order[0])] = True
        for k_ord in (1, 2):
            if float(risk[int(order[k_ord])]) <= r_best + 165.0:
                safe[int(order[k_ord])] = True
    else:
        # 0.28..0.36s Mid-Horizon Monster-Wall Dominance & 1-Wall Open-Highway Bypass
        # (`Iter98_W10` vf=15661 `SW ed28=2.7, ed36=0.0` vs `SE ed28=5.7, ed36=2.7` & vf=15768 `W ed28=2.7, ed36=1.9` vs `NW ed28=18.8, ed36=21.0` fix!):
        # Never unconditionally empty `safe` (preserving 100% of tight Chaser/Boss gap escapes on W10/W12!); ONLY prune a
        # `0.28..0.36s` meatball dive (`ed28 <= 2.9 and ed36 <= 2.0`) when a strictly wider safe/1-wall-highway escape exists!
        if colossus_ring is None and (not slash_active) and (not has_elite) and n_raw_projs < 30 and ed0 >= 5.8:
            ed28_8 = np.zeros(8, dtype=np.float32)
            ed36_8 = np.zeros(8, dtype=np.float32)
            bd20_8 = np.zeros(8, dtype=np.float32)
            dw1_8 = np.full(8, 999.0, dtype=np.float32)
            for ai in range(8):
                if not (safe[ai] or (slide_1w_cand[ai] and not hard_collided[ai])):
                    continue
                ux_a, uy_a = float(DIRS_9[ai, 0]), float(DIRS_9[ai, 1])
                rx20_a, ry20_a = pgx + ux_a * speed_g * 0.20, pgy + uy_a * speed_g * 0.20
                dw1_8[ai] = min(rx20_a - w_min_x, w_max_x - rx20_a, ry20_a - w_min_y, w_max_y - ry20_a)
                x20_a = min(cx2, max(cx1, rx20_a))
                y20_a = min(cy2, max(cy1, ry20_a))
                x28_a = min(cx2, max(cx1, pgx + ux_a * speed_g * 0.28))
                y28_a = min(cy2, max(cy1, pgy + uy_a * speed_g * 0.28))
                x36_a = min(cx2, max(cx1, pgx + ux_a * speed_g * 0.36))
                y36_a = min(cy2, max(cy1, pgy + uy_a * speed_g * 0.36))
                ed28_8[ai] = float(enemy_edt[min(H_GRID - 1, max(0, int(round(y28_a)))), min(W_GRID - 1, max(0, int(round(x28_a))))])
                ed36_8[ai] = float(enemy_edt[min(H_GRID - 1, max(0, int(round(y36_a)))), min(W_GRID - 1, max(0, int(round(x36_a))))])
                bd20_8[ai] = float(bullet_edt[min(H_GRID - 1, max(0, int(round(y20_a)))), min(W_GRID - 1, max(0, int(round(x20_a))))])
            s_now = [ai for ai in range(8) if safe[ai]]
            in_2w_now = (min(d_wl0, d_wr0) < 50.0) and (min(d_wt0, d_wb0) < 48.0)
            all_trapped_now = bool(s_now) and all(
                (ed28_8[ai] <= 2.9 and ed36_8[ai] <= 2.0)
                or (
                    in_2w_now
                    and (
                        (dw1_8[ai] < 21.0 and ed36_8[ai] < max(9.5, ed0 - 5.5))
                        or (ed36_8[ai] <= 7.5 and bd20_8[ai] <= 7.5)
                    )
                )
                for ai in s_now
            )
            if all_trapped_now:
                sl_ok = [
                    bi for bi in range(8)
                    if slide_1w_cand[bi]
                    and (not hard_collided[bi])
                    and (not dyn_threats)
                    and ed28_8[bi] >= (16.0 if in_2w_now else 11.5)
                    and ed36_8[bi] >= (18.0 if in_2w_now else 11.5)
                    and bd20_8[bi] >= 19.5
                ]
                if sl_ok:
                    for ai in s_now:
                        safe[ai] = False
                    for bi in sl_ok:
                        safe[bi] = True
                    s_now = [ai for ai in range(8) if safe[ai]]
            if len(s_now) >= 2:
                dom_drop = np.zeros(8, dtype=bool)
                for ai in s_now:
                    if not (ed28_8[ai] <= 2.9 and ed36_8[ai] <= 2.0):
                        continue
                    for bi in s_now:
                        if bi != ai and ed28_8[bi] >= 5.2 and ed36_8[bi] >= ed36_8[ai] + 2.4 and bd20_8[bi] >= min(16.0, bd20_8[ai] - 2.0) and risk[bi] <= risk[ai] + 180.0:
                            dom_drop[ai] = True
                            break
                if bool(np.any(dom_drop)) and bool(np.any(safe[:8] & (~dom_drop))):
                    safe[:8] &= ~dom_drop
    return safe
