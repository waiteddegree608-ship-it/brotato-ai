"""Use visible material clusters to break ties between open lanes."""

import math
import numpy as np

_H = np.arange(8) * math.pi / 4
_U = np.round(np.cos(_H), 8)
_V = np.round(np.sin(_H), 8)
_TIMES = np.arange(1, 9) * 0.06
_DX = _U[:, None] * _TIMES
_DY = _V[:, None] * _TIMES


def lane(d, wave, last, speed, limits, base, totals):
    """Consider a detour only in a quiet frame. All distances are planner cells."""
    if not 1 <= wave <= 10 or d["hp_ratio"] < (0.70 if wave <= 6 else 0.82):
        return None
    if (
        not (d["coins"] or d.get("fruits"))
        or d["slash_tele_count"]
        or d["chargers_g"]
        or d.get("brute_windups")
        or d.get("elites_g")
        or d.get("aoe_rings_g")
        or len(d["projs"]) > 8
        or d["enemy_count"] > 24
    ):
        return None
    x, y = d["player_grid"]
    enemy, bullet = d["enemy_edt"], d["bullet_edt"]
    ix, iy = round(x), round(y)
    min_enemy = 20
    if enemy[iy, ix] < min_enemy or bullet[iy, ix] < 22:
        return None
    lag = min(0.10, max(0.0, d.get("input_lag", 0.0)) + 0.016)
    sx, sy = last[0] * speed * lag, last[1] * speed * lag
    # Ignore pickups already flying to us. One screen location counts once.
    dots = []
    for cx, cy in d["coins"] + d.get("fruits", []):
        rx, ry = cx * 0.5 - x - sx, cy * 0.5 - y - sy
        if 14**2 <= rx * rx + ry * ry <= (0.48 * speed + 10) ** 2:
            if not any((rx - a) ** 2 + (ry - b) ** 2 < 25 for a, b in dots):
                dots.append((rx, ry))
    if not dots:
        return None
    # Approximate a swept pickup disc, including a short approach after 0.24s.
    rx, ry = np.asarray(dots).T
    t = np.clip(_U[:, None] * rx + _V[:, None] * ry, 0.0, speed * 0.48)
    miss = np.hypot(rx - _U[:, None] * t, ry - _V[:, None] * t)
    coverage = np.clip((13.0 - miss) / 6.0, 0.0, 1.0) * (
        1.0 - 0.36 * t / (speed * 0.48)
    )
    gain = np.minimum(3.0, coverage.sum(1))
    # Rescue and emergency commands are never passed in by the caller.
    # Preserve a pickup already in reach, and never turn back through a pack.
    extra = gain - gain[base]
    valid = (
        (extra >= 0.36)
        & (_U * last[0] + _V * last[1] >= -0.001)
        & (_U * _U[base] + _V * _V[base] >= -0.001)
        & (totals >= totals[base] - 11500.0)
    )
    if not valid.any():
        return None
    lo, hi, top, bot = limits
    xx, yy = _DX * speed + sx, _DY * speed + sy
    valid &= (
        (xx >= lo + 6.0) & (xx <= hi - 6.0) & (yy >= top + 6.0) & (yy <= bot - 6.0)
    ).all(1)
    X = np.clip(np.rint(xx + x).astype(np.int32), 0, enemy.shape[1] - 1)
    Y = np.clip(np.rint(yy + y).astype(np.int32), 0, enemy.shape[0] - 1)
    room = enemy[Y, X].min(1)
    # Leave space to continue or turn without pulling materials through a spawn.
    valid &= room >= 16
    valid &= room >= min(24.0, room[base]) - 5.0
    valid &= (bullet[Y, X].min(1) >= 18) & (d["spawn_edt"][Y, X].min(1) >= 17)
    if d.get("aoe_edt") is not None:
        valid &= d["aoe_edt"][Y, X].min(1) >= 15
    if not valid.any():
        return None
    # Ignore distant bullets only if their swept path also misses us.
    for bx, by, vx, vy in d["projs"]:
        rx, ry = bx * 0.5 - x, by * 0.5 - y
        for start, duration, ux, uy, ax, ay in (
            (0.0, lag, last[0], last[1], 0.0, 0.0),
            (lag, 0.48, _U, _V, sx, sy),
        ):
            a, b = rx + vx * 0.5 * start - ax, ry + vy * 0.5 * start - ay
            u, v = vx * 0.5 - ux * speed, vy * 0.5 - uy * speed
            t = np.clip(-(a * u + b * v) / (u * u + v * v + 1e-6), 0.0, duration)
            valid &= (a + t * u) ** 2 + (b + t * v) ** 2 >= 17**2
    if not valid.any():
        return None
    value = totals + np.minimum(2.0, extra) * 11500.0
    k = int(np.argmax(np.where(valid, value, -np.inf)))
    if value[k] <= totals[base] + 600.0:
        return None
    return dict(
        base=base,
        direction=k,
        expected=round(float(extra[k]), 2),
        clearance=round(float(room[k]), 1),
        count=len(dots),
    )


def fruit_lane(d, hp_ratio: float, speed, limits, totals, best, last, stage_only: bool = False):
    """Actively steer toward visible OR remembered off-screen green Healing Fruits!
    - When `stage_only=False` (hurt `hp < 86%`): steers all the way onto the fruit to eat & heal!
    - When `stage_only=True` (full HP `>= 86%` under heavy monster pressure): steers toward distant/off-screen fruit reserves
      until within a 34-grid tactical staging halo so medkits are right next to us BEFORE we get chipped!
    """
    raw_vis_fruits = d.get("fruits") or ()
    raw_off_fruits = d.get("offscreen_fruits_g") or ()
    if (not raw_vis_fruits and not raw_off_fruits) or len(d.get("projs", ())) > 11 or d.get("aoe_rings_g") or best == (0.0, 0.0):
        return None
    x, y = d["player_grid"]
    enemy = d["enemy_edt"]
    min_f_ed = 11.0 if hp_ratio < 0.55 else 13.5
    min_dist_gate = 36.0 if stage_only else 3.5
    cand_fruits = []
    for fcx, fcy in raw_vis_fruits:
        fx, fy = fcx * 0.5, fcy * 0.5
        dist = math.hypot(fx - x, fy - y)
        ix_f, iy_f = min(319, max(0, int(round(fx)))), min(199, max(0, int(round(fy))))
        if min_dist_gate < dist < 195.0 and float(enemy[iy_f, ix_f]) >= min_f_ed:
            cand_fruits.append((dist - min(18.0, float(enemy[iy_f, ix_f])) * 0.6, fx, fy, dist))
    for ofx, ofy in raw_off_fruits:
        dist_o = math.hypot(ofx - x, ofy - y)
        if max(min_dist_gate, 24.0) < dist_o < 310.0:
            # Check edge clearance in the direction of the remembered off-screen fruit:
            ux_o, uy_o = (ofx - x) / dist_o, (ofy - y) / dist_o
            px_chk = min(318, max(1, int(round(x + ux_o * 26.0))))
            py_chk = min(188, max(12, int(round(y + uy_o * 26.0))))
            if float(enemy[py_chk, px_chk]) >= min_f_ed:
                cand_fruits.append((dist_o * 1.08, ofx, ofy, dist_o))
    if not cand_fruits:
        return None
    _, fx, fy, dist = min(cand_fruits, key=lambda z: z[0])
    base = round(math.atan2(best[1], best[0]) * 4 / math.pi) % 8
    lag = min(0.10, d.get("input_lag", 0.0) + 0.016)
    sx, sy = last[0] * speed * lag, last[1] * speed * lag
    xx, yy = _DX[:, :6] * speed + sx, _DY[:, :6] * speed + sy
    lo, hi, top, bot = limits
    ok = ((xx >= lo + 7) & (xx <= hi - 7) & (yy >= top + 7) & (yy <= bot - 7)).all(1)
    X, Y = (
        np.clip(np.rint(xx + x).astype(int), 0, 319),
        np.clip(np.rint(yy + y).astype(int), 0, 199),
    )
    req_e = 11.5 if (hp_ratio < 0.55 and not stage_only) else 14.0
    for field, gap in (
        ("enemy_edt", req_e),
        ("bullet_edt", 13.5),
        ("spawn_edt", 12.5),
        ("aoe_edt", 13.0),
    ):
        if d.get(field) is not None:
            ok &= d[field][Y, X].min(1) >= gap
    if not ok.any():
        return None
    for bx, by, vx, vy in d.get("projs", ()):
        rx, ry = bx * 0.5 - x, by * 0.5 - y
        for start, duration, ux, uy, ax, ay in (
            (0.0, lag, last[0], last[1], 0.0, 0.0),
            (lag, 0.36, _U, _V, sx, sy),
        ):
            a, b = rx + vx * 0.5 * start - ax, ry + vy * 0.5 * start - ay
            u, v = vx * 0.5 - ux * speed, vy * 0.5 - uy * speed
            t_hit = np.clip(-(a * u + b * v) / (u * u + v * v + 1e-6), 0.0, duration)
            ok &= (a + t_hit * u) ** 2 + (b + t_hit * v) ** 2 >= 15**2
    for cx_c, cy_c, cvx, cvy in d.get("chargers_g", ()):
        if cvx * cvx + cvy * cvy < 484.0:
            continue
        rx_c, ry_c = cx_c - x, cy_c - y
        a_c, b_c = rx_c + cvx * lag - sx, ry_c + cvy * lag - sy
        u_c, v_c = cvx - _U * speed, cvy - _V * speed
        t_c = np.clip(-(a_c * u_c + b_c * v_c) / (u_c * u_c + v_c * v_c + 1e-6), 0.0, 0.36)
        ok &= (a_c + t_c * u_c) ** 2 + (b_c + t_c * v_c) ** 2 >= 16**2
    if not ok.any():
        return None
    end = np.hypot(xx[:, -1] + x - fx, yy[:, -1] + y - fy)
    advance = dist - end
    urgency = 9500.0 if stage_only else (24500.0 if hp_ratio < 0.55 else 15500.0)
    ok &= (advance > 3.5) & (_U * last[0] + _V * last[1] >= -0.45) & (totals >= totals[base] - urgency)
    if not ok.any():
        return None
    gain_scale = 680.0 if stage_only else (1550.0 if hp_ratio < 0.55 else 1050.0)
    best_k = int(np.argmax(np.where(ok, totals + advance * gain_scale, -np.inf)))
    if best_k == base or (totals[best_k] + float(advance[best_k]) * gain_scale) <= totals[base] + 450.0:
        return best_k if float(advance[base]) > 4.5 and bool(ok[base]) else None
    return best_k


def egg_lane(d, speed, limits, totals, best, last, weapon_range_g: float = 58.3, extra_targets_g=()):
    if len(d.get("projs", ())) > 12 or d.get("aoe_rings_g") or best == (0.0, 0.0):
        return None
    all_eggs = list(d.get("eggs_g", ())) + list(d.get("offscreen_eggs_g", ()))
    if not all_eggs and extra_targets_g:
        all_eggs = list(extra_targets_g)
    if not all_eggs:
        return None
    x, y = d["player_grid"]
    ex, ey = min(all_eggs, key=lambda z: math.hypot(z[0] - x, z[1] - y))
    dist = math.hypot(ex - x, ey - y)
    r_egg = max(27.0, min(46.0, weapon_range_g * 0.72))
    if not (r_egg + 4.0) < dist < 220:
        return None
    base = round(math.atan2(best[1], best[0]) * 4 / math.pi) % 8
    lag = min(0.10, d.get("input_lag", 0.0) + 0.016)
    sx, sy = last[0] * speed * lag, last[1] * speed * lag
    xx, yy = _DX[:, :6] * speed + sx, _DY[:, :6] * speed + sy
    lo, hi, top, bot = limits
    ok = ((xx >= lo + 10) & (xx <= hi - 10) & (yy >= top + 10) & (yy <= bot - 10)).all(
        1
    )
    X, Y = (
        np.clip(np.rint(xx + x).astype(int), 0, 319),
        np.clip(np.rint(yy + y).astype(int), 0, 199),
    )
    for field, gap in (
        ("enemy_edt", 15),
        ("bullet_edt", 16),
        ("spawn_edt", 15),
        ("aoe_edt", 14),
    ):
        if d.get(field) is not None:
            ok &= d[field][Y, X].min(1) >= gap
    if not ok.any():
        return None
    for bx, by, vx, vy in d.get("projs", ()):
        rx, ry = bx * 0.5 - x, by * 0.5 - y
        for start, duration, ux, uy, ax, ay in (
            (0.0, lag, last[0], last[1], 0.0, 0.0),
            (lag, 0.36, _U, _V, sx, sy),
        ):
            a, b = rx + vx * 0.5 * start - ax, ry + vy * 0.5 * start - ay
            u, v = vx * 0.5 - ux * speed, vy * 0.5 - uy * speed
            t_hit = np.clip(-(a * u + b * v) / (u * u + v * v + 1e-6), 0.0, duration)
            ok &= (a + t_hit * u) ** 2 + (b + t_hit * v) ** 2 >= 16**2
    if not ok.any():
        return None
    end = np.hypot(xx[:, -1] + x - ex, yy[:, -1] + y - ey)
    gain = abs(end[base] - r_egg) - np.abs(end - r_egg)
    ok &= (
        (end >= max(24.0, r_egg - 7.0)) & (end < dist) & (gain > 4.0) & (_U * last[0] + _V * last[1] >= -0.02)
    )
    ok &= totals >= totals[base] - 11500
    if not ok.any():
        return None
    return int(np.argmax(np.where(ok, totals + gain * 820.0, -np.inf)))


def looter_lane(d, speed, limits, totals, best, last, weapon_range_g: float = 58.3):
    """Actively pursue Crash Zone `搜刮者` (Looter) to a safe range-scaled firing standoff so 6x Slingshots secure the Crate!"""
    looters = d.get("looters_g")
    if not looters or len(d.get("projs", ())) > 6 or d.get("aoe_rings_g") or best == (0.0, 0.0):
        return None
    x, y = d["player_grid"]
    lx, ly = min(looters, key=lambda z: math.hypot(z[0] - x, z[1] - y))
    dist = math.hypot(lx - x, ly - y)
    r_loot = max(24.0, min(42.0, weapon_range_g * 0.62))
    if not (r_loot - 4.0) < dist < 150.0:
        return None
    base = round(math.atan2(best[1], best[0]) * 4 / math.pi) % 8
    lag = min(0.10, d.get("input_lag", 0.0) + 0.016)
    xx, yy = (
        _DX[:, :6] * speed + last[0] * speed * lag,
        _DY[:, :6] * speed + last[1] * speed * lag,
    )
    lo, hi, top, bot = limits
    ok = ((xx >= lo + 8) & (xx <= hi - 8) & (yy >= top + 8) & (yy <= bot - 8)).all(1)
    X, Y = (
        np.clip(np.rint(xx + x).astype(int), 0, 319),
        np.clip(np.rint(yy + y).astype(int), 0, 199),
    )
    for field, gap in (
        ("enemy_edt", 15),
        ("bullet_edt", 15),
        ("spawn_edt", 14),
        ("aoe_edt", 14),
    ):
        if d.get(field) is not None:
            ok &= d[field][Y, X].min(1) >= gap
    end = np.hypot(xx[:, -1] + x - lx, yy[:, -1] + y - ly)
    gain = abs(end[base] - r_loot) - np.abs(end - r_loot)
    ok &= (
        (end >= max(21.0, r_loot - 8.0)) & (end < dist + 2.0) & (gain > 4.0) & (_U * last[0] + _V * last[1] >= -0.05)
    )
    ok &= totals >= totals[base] - 11500.0
    if not ok.any():
        return None
    return int(np.argmax(np.where(ok, totals + gain * 850.0, -np.inf)))


def offscreen_gold_lane(d, wave, speed, limits, totals, best, last):
    """March back across open arena toward remembered off-screen coin clusters (`视野外缓存贪钱`) during safe lulls."""
    focus = d.get("offscreen_coin_focus_g")
    if not focus or len(d.get("projs", ())) > 5 or d.get("aoe_rings_g") or best == (0.0, 0.0):
        return None
    fx, fy, f_val = focus
    vis_coins = len(d.get("coins", ()))
    min_need = 4.0 if vis_coins <= 3 else 7.5
    if f_val < min_need:
        return None
    x, y = d["player_grid"]
    dist = math.hypot(fx - x, fy - y)
    if not 26.0 < dist < 245.0:
        return None
    base = round(math.atan2(best[1], best[0]) * 4 / math.pi) % 8
    lag = min(0.10, d.get("input_lag", 0.0) + 0.016)
    xx, yy = (
        _DX[:, :6] * speed + last[0] * speed * lag,
        _DY[:, :6] * speed + last[1] * speed * lag,
    )
    lo, hi, top, bot = limits
    ok = ((xx >= lo + 8) & (xx <= hi - 8) & (yy >= top + 8) & (yy <= bot - 8)).all(1)
    X, Y = (
        np.clip(np.rint(xx + x).astype(int), 0, 319),
        np.clip(np.rint(yy + y).astype(int), 0, 199),
    )
    min_e = 16 if wave <= 10 else 20
    for field, gap in (
        ("enemy_edt", min_e),
        ("bullet_edt", 16),
        ("spawn_edt", 15),
        ("aoe_edt", 14),
    ):
        if d.get(field) is not None:
            ok &= d[field][Y, X].min(1) >= gap
    end = np.hypot(xx[:, -1] + x - fx, yy[:, -1] + y - fy)
    advance = dist - end
    ref_adv = max(0.0, dist - float(end[base]))
    ok &= (
        (advance > max(7.0, ref_adv + 4.5))
        & (_U * last[0] + _V * last[1] >= -0.05)
        & (totals >= totals[base] - 8800.0)
    )
    if not ok.any():
        return None
    k = int(np.argmax(np.where(ok, totals + advance * 520.0 + min(18.0, f_val) * 260.0, -np.inf)))
    return dict(
        base=base,
        direction=k,
        offscreen_coins=f_val,
        advance=round(float(advance[k]), 1),
    )
