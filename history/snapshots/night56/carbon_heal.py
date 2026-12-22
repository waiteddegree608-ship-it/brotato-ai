"""Evaluate a visible healing pickup and at least two ways to leave it."""

import math
import numpy as np

_A = np.arange(8) * math.pi / 4
_DIR = np.stack((np.cos(_A), np.sin(_A)), axis=1)
_T = np.arange(1, 11) * 0.05
_RAY = _DIR[:, None, :] * _T[None, :, None]


def choose(d, last, base, speed, limits, totals, targets):
    x, y = d["player_grid"]
    if not targets or d["hp_ratio"] >= 0.82 or d["enemy_count"] > 15:
        return None
    if (
        d["slash_tele_count"]
        or d["chargers_g"]
        or d["brute_windups"]
        or d["elites_g"]
        or d.get("aoe_rings_g")
    ):
        return None
    lag = min(0.10, max(0.0, d.get("input_lag", 0.0)) + 0.016)
    origin = np.array([x, y]) + np.array(last) * speed * lag
    delta = np.asarray(targets) - origin
    ds = np.linalg.norm(delta, axis=1)
    keep = (ds >= 13) & (ds <= speed * 0.45 + 7)
    if not np.any(keep):
        return None
    delta = delta[keep]
    path = origin + _RAY * speed
    lo, hi, top, bot = limits

    def room(pts):
        xx, yy = pts[..., 0], pts[..., 1]
        ix = np.clip(np.rint(xx).astype(int), 0, 319)
        iy = np.clip(np.rint(yy).astype(int), 0, 199)
        wall = np.minimum.reduce((xx - x - lo, x + hi - xx, yy - y - top, y + bot - yy))
        return np.minimum.reduce(
            (
                wall - 5,
                d["enemy_edt"][iy, ix] - 15,
                d["bullet_edt"][iy, ix] - 13,
                d["spawn_edt"][iy, ix] - 13,
                d["aoe_edt"][iy, ix] - 11,
            )
        )

    space = room(path)
    shots = []
    for bx, by, u, v in d["projs"]:
        if math.hypot(bx * 0.5 - x, by * 0.5 - y) > 110:
            continue
        shots.append((np.array([bx, by]) * 0.5, np.array([u, v]) * 0.5))
        rel = path - 0.5 * (np.array([bx, by]) + (_T + lag)[:, None] * np.array([u, v]))
        np.minimum(space, np.linalg.norm(rel, axis=-1) - 15, out=space)
    dist = np.linalg.norm((_RAY * speed)[:, :, None, :] - delta, axis=-1)
    miss = dist.min(axis=1)
    if miss[base].min() <= 8:
        return None
    valid = (miss <= 8) & ((_DIR @ last)[:, None] >= -0.001) & ((_DIR @ _DIR[base])[:, None] >= -0.001)
    valid &= totals[:, None] >= totals[base] - 9500
    best = None
    for k, j in zip(*np.where(valid)):
        step = int(dist[k, :, j].argmin())
        if space[k, : step + 1].min() < 0:
            continue
        out = path[k, step] + _RAY[:, :5] * speed
        free = room(out).min(axis=1) >= 0
        for center, velocity in shots:
            future = center + (_T[step] + lag + _T[:5])[:, None] * velocity
            free &= np.linalg.norm(out - future, axis=-1).min(axis=1) >= 15
        exits = int((free & ((_DIR @ _DIR[k]) >= -0.001)).sum())
        if exits < 2:
            continue
        gain = totals[k] - totals[base] + (12 - miss[k, j]) * 850 + exits * 550 - step * 240
        if gain <= 0 or (best and best[0] >= gain):
            continue
        best = (
            gain,
            dict(
                base=base,
                direction=int(k),
                target=np.rint(origin + delta[j]).astype(int).tolist(),
                eta=round(float(_T[step] + lag), 3),
                exits=exits,
                hp=round(float(d["hp_ratio"]), 2),
            ),
        )
    return best and best[1]
