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


def egg_lane(d, speed, limits, totals, best, last):
    if d["projs"] or d.get("aoe_rings_g") or best == (0.0, 0.0):
        return None
    x, y = d["player_grid"]
    ex, ey = min(d["eggs_g"], key=lambda z: math.hypot(z[0] - x, z[1] - y))
    dist = math.hypot(ex - x, ey - y)
    if not 44 < dist < 94:
        return None
    base = round(math.atan2(best[1], best[0]) * 4 / math.pi) % 8
    lag = min(0.10, d.get("input_lag", 0.0) + 0.016)
    xx, yy = (
        _DX[:, :6] * speed + last[0] * speed * lag,
        _DY[:, :6] * speed + last[1] * speed * lag,
    )
    lo, hi, top, bot = limits
    ok = ((xx >= lo + 10) & (xx <= hi - 10) & (yy >= top + 10) & (yy <= bot - 10)).all(
        1
    )
    X, Y = (
        np.clip(np.rint(xx + x).astype(int), 0, 319),
        np.clip(np.rint(yy + y).astype(int), 0, 199),
    )
    for field, gap in (
        ("enemy_edt", 18),
        ("bullet_edt", 18),
        ("spawn_edt", 16),
        ("aoe_edt", 15),
    ):
        if d.get(field) is not None:
            ok &= d[field][Y, X].min(1) >= gap
    end = np.hypot(xx[:, -1] + x - ex, yy[:, -1] + y - ey)
    gain = abs(end[base] - 38) - np.abs(end - 38)
    ok &= (
        (end >= 31) & (end < dist) & (gain > 5) & (_U * last[0] + _V * last[1] >= -0.01)
    )
    ok &= totals >= totals[base] - 10500
    if not ok.any():
        return None
    return int(np.argmax(np.where(ok, totals + gain * 700.0, -np.inf)))
