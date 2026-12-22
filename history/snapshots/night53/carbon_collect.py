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
    if not 1 <= wave <= 3 or d["hp_ratio"] < 0.85:
        return None
    if (
        not d["coins"]
        or d["slash_tele_count"]
        or d["chargers_g"]
        or d.get("brute_windups")
        or d.get("elites_g")
        or d.get("aoe_rings_g")
        or len(d["projs"])
        or d["enemy_count"] > 9
    ):
        return None
    x, y = d["player_grid"]
    enemy, bullet = d["enemy_edt"], d["bullet_edt"]
    ix, iy = round(x), round(y)
    min_enemy = 24
    if enemy[iy, ix] < min_enemy or bullet[iy, ix] < 30:
        return None
    lag = min(0.10, max(0.0, d.get("input_lag", 0.0)) + 0.016)
    sx, sy = last[0] * speed * lag, last[1] * speed * lag
    # Ignore pickups already flying to us. One screen location counts once.
    dots = []
    for cx, cy in d["coins"]:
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
    coverage = np.clip((13.0 - miss) / 6.0, 0.0, 1.0) * (1.0 - 0.36 * t / (speed * 0.48))
    gain = np.minimum(3.0, coverage.sum(1))
    # Rescue and emergency commands are never passed in by the caller.
    # Preserve a pickup already in reach, and never turn back through a pack.
    extra = gain - gain[base]
    valid = (
        (extra >= 0.46)
        & (_U * last[0] + _V * last[1] >= -0.001)
        & (_U * _U[base] + _V * _V[base] >= -0.001)
        & (totals >= totals[base] - 11500.0)
    )
    if not valid.any():
        return None
    lo, hi, top, bot = limits
    xx, yy = _DX * speed + sx, _DY * speed + sy
    valid &= ((xx >= lo + 6.0) & (xx <= hi - 6.0) & (yy >= top + 6.0) & (yy <= bot - 6.0)).all(1)
    X = np.clip(np.rint(xx + x).astype(np.int32), 0, enemy.shape[1] - 1)
    Y = np.clip(np.rint(yy + y).astype(np.int32), 0, enemy.shape[0] - 1)
    room = enemy[Y, X].min(1)
    # Leave space to continue or turn without pulling materials through a spawn.
    valid &= room >= 20
    valid &= room >= min(30.0, room[base]) - 4.0
    valid &= (bullet[Y, X].min(1) >= 18) & (d["spawn_edt"][Y, X].min(1) >= 17)
    if d.get("aoe_edt") is not None:
        valid &= d["aoe_edt"][Y, X].min(1) >= 15
    if not valid.any():
        return None
    value = totals + np.minimum(2.0, extra) * 8200.0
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
