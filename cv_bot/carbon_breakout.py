"""Escape from a closing corner. Track an open destination across camera movement."""

import math
import numpy as np

_A = np.arange(8) * math.pi / 4
_D = np.stack((np.cos(_A), np.sin(_A)), axis=1).astype(np.float32)
_a, _b, _c = np.indices((8, 5, 3)).reshape(3, -1)
_b = (_a + _b - 2) % 8
_SEQ = np.column_stack((_a, _b, (_b + _c - 1) % 8))
_T = np.arange(1, 25, dtype=np.float32) * 0.06
_RAYS = _D[_SEQ[:, np.repeat([0, 1, 2], [4, 8, 12])]].cumsum(1) * 0.06
_X, _Y = _RAYS[:, :, 0].copy(), _RAYS[:, :, 1].copy()


def steer(owner, d, base, last, speed, limits, threats, can_trade, immune):
    """Predict a corridor to open ground, not just the nearest untouchable tile.
    A short common prefix may change when a fresh hazard crosses it.
    """
    t = d["t"]
    px, py = d["player_grid"]
    x0, y0, x1, y1 = d["bounds_grid"]
    wx = min(px - x0 if x0 >= 2.5 else 999.0, x1 - px if x1 <= 317.5 else 999.0)
    wy = min(py - y0 if y0 >= 13.0 else 999.0, y1 - py if y1 <= 186.5 else 999.0)
    lock = owner._exit_goal
    if lock:
        stamp, until, gx, gy = lock
        gx += d["_pur_view"][1]
        gy += d["_pur_view"][2]
        if (
            not 0 < t - stamp <= 0.16
            or t >= until
            or math.hypot(gx - px, gy - py) < 21
            or (max(wx, wy) > min(96.0, speed * 1.2) and min(wx, wy) > 34.0)
            or min(wx, wy) > 56
        ):
            owner._exit_goal = lock = None
        else:
            owner._exit_goal = (t, until, gx, gy)
    ipx_b = min(319, max(0, int(round(px))))
    ipy_b = min(199, max(0, int(round(py))))
    ed_here = float(d["enemy_edt"][ipy_b, ipx_b])
    in_two_wall_corner = (
        wx <= min(78.0, speed * 1.0)
        and wy <= min(66.0, speed * 0.85)
        and min(wx, wy) <= 46.0
        and d["enemy_count"] >= 8
    )
    in_one_wall_pin = (min(wx, wy) <= 18.0 and d["enemy_count"] >= 10 and ed_here <= 14.5)
    if not lock and not (in_two_wall_corner or in_one_wall_pin):
        return None
    if d["brute_windups"]:
        return None
    lag = min(0.10, max(0.0, d.get("input_lag", 0.0)) + 0.016)
    lo, hi, top, bot = limits
    sx, sy = last[0] * lag * speed, last[1] * lag * speed
    xx = np.clip(_X * speed + sx, lo, hi)
    yy = np.clip(_Y * speed + sy, top, bot)
    ix = np.clip(np.rint(xx + px).astype(np.int32), 0, 319)
    iy = np.clip(np.rint(yy + py).astype(np.int32), 0, 199)
    e = d["enemy_edt"][iy, ix]
    b = d["bullet_edt"][iy, ix]
    # Current telegraphs and moving shots veto dangerous first steps.
    # Farther out use the shape of the crowd, not a stationary projectile.
    for obs, scale, field, pad in ((d["projs"], 0.5, b, 4.0), (d["chargers_g"], 1.0, e, 7.0)):
        for x, y, u, v in obs:
            rx, ry = x * scale - px, y * scale - py
            if abs(rx) > 92 or abs(ry) > 92 or u * u + v * v < 484:
                continue
            dx = xx[:, :6] - (rx + u * scale * (_T[:6] + lag))
            dy = yy[:, :6] - (ry + v * scale * (_T[:6] + lag))
            np.minimum(field[:, :6], np.sqrt(dx * dx + dy * dy) - pad, out=field[:, :6])
    for x, y, u, v in d["elites_g"][:2]:
        dist = np.hypot(px + xx - x - u * _T, py + yy - y - v * _T)
        np.minimum(e, dist - 12.0, out=e)
    for rx, ry, s in threats:
        qx, qy = rx, ry
        for j in range(8):
            dx, dy = xx[:, j] - qx, yy[:, j] - qy
            r = np.sqrt(dx * dx + dy * dy)
            step = s * (0.06 + lag if j == 0 else 0.06)
            np.minimum(e[:, j], r - step - 7.0, out=e[:, j])
            f = step / np.maximum(r, step)
            qx = qx + dx * f
            qy = qy + dy * f
    # Constrain the whole projected path to the actual playable region.
    wall = np.minimum(np.minimum(xx - lo, hi - xx), np.minimum(yy - top, bot - yy))
    progress = np.hypot(xx, yy)
    # A single wall is usable for a tangential sprint. Penalize a corner instead.
    along = np.maximum(np.minimum(xx - lo, hi - xx), np.minimum(yy - top, bot - yy))
    open_space = np.minimum(np.maximum(e, 0.0), np.maximum(0.0, along) + 7.0)
    area = np.minimum(open_space[:, 12:], 32.0).mean(1)
    tail = np.minimum(open_space[:, -4:], 32.0).mean(1)
    # Prefer an exit big enough to keep moving. Do not bounce off the same
    # corner to reach a transient safe pocket or aim straight into an elite.
    future = area * 0.60 + tail * 0.40 + np.minimum(progress[:, -1], speed) * 0.22
    future += 0.34 * np.minimum(44.0, wall[:, -1])
    future -= 0.5 * np.maximum(0.0, speed * 0.46 - progress[:, 9])
    future -= 0.25 * np.maximum(0.0, 14.0 - d["spawn_edt"][iy[:, 9:], ix[:, 9:]].min(1))
    # Penalize first-leg 45-deg wall-grinding AND first-leg diving deeper into a 90-deg corner
    # (Iter6_W11 t=668..674s [South into corner -> imaginary West hook] ping-pong fix!):
    raw_x3, raw_y3 = _X[:, 3] * speed + sx, _Y[:, 3] * speed + sy
    grind3 = np.abs(raw_x3 - xx[:, 3]) + np.abs(raw_y3 - yy[:, 3])
    wx0_c = min(-lo, hi)
    wy0_c = min(-top, bot)
    wx3_c = np.minimum(xx[:, 3] - lo, hi - xx[:, 3])
    wy3_c = np.minimum(yy[:, 3] - top, bot - yy[:, 3])
    c_depth0 = max(0.0, 84.0 - wx0_c) * max(0.0, 74.0 - wy0_c)
    c_depth3 = np.maximum(0.0, 84.0 - wx3_c) * np.maximum(0.0, 74.0 - wy3_c)
    corner_dive3 = np.maximum(0.0, c_depth3 - c_depth0)
    # Never allow Leg 0 (0..0.24s) to step directly TOWARD a nearby wall (<52 grids away, Iter11_W12 f=20336/20340 East-into-right-wall fix!):
    wall_dive3 = ((wx0_c < 52.0) & (wx3_c < wx0_c - 2.5)) | ((wy0_c < 46.0) & (wy3_c < wy0_c - 2.5))
    if lock:
        future -= 0.24 * np.minimum(90.0, np.hypot(px + xx[:, -1] - gx, py + yy[:, -1] - gy))
    # Allow one short contact band only if a hit is affordable or the
    # overlap lies inside the remaining post-hit movement window.
    protected = _T + lag < immune
    exposed = np.where(protected, 99.0, e)
    touch = exposed[:, :12] < 6.0
    first = np.argmax(touch, axis=1)
    thin = (touch.sum(1) <= 4) & (np.max(np.where(touch, np.arange(12), 0), axis=1) - first <= 4)
    thin &= (e[:, 9:14].min(1) > 7.0) & (tail > 12.0)
    hazard = np.minimum(b, d["aoe_edt"][iy, ix])
    en = exposed[:, :3].min(1)
    bu = hazard[:, :3].min(1)
    ref = 15 * base
    min_bu_gate = 6.2 if min(wx, wy) <= 30.0 else 8.2
    safe = (bu >= min(min_bu_gate, bu[ref])) & (progress[:, 3] >= speed * 0.135)
    safe &= hazard[:, 3:6].min(1) >= (4.2 if min(wx, wy) <= 30.0 else 5.0)
    safe &= (en >= min(9.0 if min(wx, wy) <= 30.0 else 10.0, en[ref])) | ((immune > lag) & (en >= 5.0))
    safe &= (~touch.any(1)) | (can_trade & thin & (en >= min(6.0, en[ref])))
    # A path ending in a blocked wall is not an exit even with a clean endpoint.
    # NEVER allow Leg 1 to dive deeper into a 90-deg corner (Iter9_W11 t=704.4s North into top-right corner fix!):
    safe &= np.hypot(xx[:, -1] - xx[:, -6], yy[:, -1] - yy[:, -6]) >= speed * 0.18
    safe &= (progress[:, -1] >= speed * 0.66) & (area >= 9.0) & (tail >= 11.0)
    safe &= (corner_dive3 <= 220.0) & (~wall_dive3)
    cost = (np.maximum(0.0, 13.0 - exposed[:, :8]) * np.linspace(1.0, 0.35, 8)).max(1)
    cost += np.maximum(0.0, 10.0 - hazard[:, :5]).max(1) * 1.5
    cost += np.where(touch.any(1), 12.0, 0.0) + grind3 * 1.45 + corner_dive3 * 0.022
    value = future - cost
    value += 2.0 * (_D[_a, 0] * last[0] + _D[_a, 1] * last[1])
    value[~safe] = -np.inf
    k = int(value.argmax())
    if not np.isfinite(value[k]):
        return None
    alt = int(_a[k])
    best_base = float(value[ref : ref + 15].max())
    if alt != base and value[k] < best_base + (2.0 if lock else 5.0):
        k = ref + int(value[ref : ref + 15].argmax())
        alt = base
    if not lock:
        owner._exit_goal = (t, t + 0.80, px + float(xx[k, -1]), py + float(yy[k, -1]))
    if alt == base:
        return None
    return dict(
        base=base,
        # E, SE, S, SW, W, NW, N, NE. Gap through 0.24s and number
        # of viable suffixes. Hazard includes shots and area telegraphs.
        options=dict(enemy=exposed[::15,:4].min(1).clip(-99,99).astype(int).tolist(),
                     bullet=b[::15,:4].min(1).clip(-99,99).astype(int).tolist(),
                     aoe=d["aoe_edt"][iy[::15,:4],ix[::15,:4]].min(1).clip(-99,99).astype(int).tolist(),
                     viable=safe.reshape(8,15).sum(1).tolist(),
                     previous=[round(float(x),2) for x in last[:2]]),
        legs=_SEQ[k].tolist(),
        target=[round(px + float(xx[k, -1])), round(py + float(yy[k, -1]))],
        area=round(float(area[k]), 1),
        clearance=[round(float(en[k]), 1), round(float(bu[k]), 1)],
        trade=bool(touch[k].any()),
        post_hit=bool(immune > lag),
        held=bool(lock),
    )
