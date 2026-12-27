"""Choose a two-leg collection route and revalidate its first step every frame."""

import math
import numpy as np

A = np.arange(8) * math.pi / 4
D = np.stack((np.cos(A), np.sin(A)), axis=1).astype(np.float32)
FIRST = np.repeat(np.arange(8), 5)
SECOND = (FIRST + np.tile(np.arange(-2, 3), 8)) % 8
T = np.arange(1, 21, dtype=np.float32) * 0.06
RAYS = (
    D[FIRST, None, :] * np.minimum(T, 0.36)[None, :, None]
    + D[SECOND, None, :] * np.maximum(0.0, T - 0.36)[None, :, None]
)


def sweep(owner, d, last, speed, limits, base, totals):
    t = d["t"]
    goal = owner._material_goal
    owner._material_goal = None
    has_hurt_fruit = bool(d.get("fruits")) and d["hp_ratio"] < 0.84
    if (
        (d["hp_ratio"] < 0.44 and not has_hurt_fruit)
        or d["hp_ratio"] < 0.18
        or d["elites_g"]
        or d.get("aoe_rings_g")
        or len(d["projs"]) > 10
    ):
        return
    x, y = d["player_grid"]
    lag = min(0.10, max(0.0, d.get("input_lag", 0.0)) + 0.016)
    ox, oy = x + last[0] * speed * lag, y + last[1] * speed * lag
    mid = getattr(owner, "_wave", 1) >= 8
    if mid and d["hp_ratio"] < 0.54 and not has_hurt_fruit:
        return
    drops = []
    drop_weights = []
    f_w = 4.6 if d["hp_ratio"] < 0.55 else (2.8 if d["hp_ratio"] < 0.84 else 1.2)
    for is_fr, seq in ((True, d["fruits"]), (False, d["coins"])):
        if (not is_fr) and d["hp_ratio"] < 0.38:
            continue
        for u, v in seq:
            a, b = u * 0.5 - ox, v * 0.5 - oy
            if (9 if is_fr else 13) ** 2 < a * a + b * b < (190 if (mid or is_fr) else speed * 1.2 + 11) ** 2:
                if not any((a - m) ** 2 + (b - n) ** 2 < 20 for m, n in drops):
                    drops.append((a, b))
                    drop_weights.append(f_w if is_fr else 1.0)
                    if len(drops) >= 64:
                        break
        if len(drops) >= 64:
            break
    if not drops:
        return
    path = RAYS * speed
    xx, yy = path[:, :, 0] + ox - x, path[:, :, 1] + oy - y
    lo, hi, top, bot = limits
    inside = (xx >= lo + 3) & (xx <= hi - 3) & (yy >= top + 3) & (yy <= bot - 3)
    ix = np.clip(np.rint(xx + x).astype(np.int32), 0, 319)
    iy = np.clip(np.rint(yy + y).astype(np.int32), 0, 199)
    e = d["enemy_edt"][iy, ix]
    b = d["bullet_edt"][iy, ix]
    for bx, by, vx, vy in d["projs"]:
        dx = xx[:, :9] + x - 0.5 * (bx + vx * (lag + T[:9]))
        dy = yy[:, :9] + y - 0.5 * (by + vy * (lag + T[:9]))
        np.minimum(b[:, :9], np.hypot(dx, dy) - 4.0, out=b[:, :9])
    for bx, by, vx, vy in d.get("chargers_g", ()):
        spd_c = math.hypot(vx, vy)
        if spd_c < 22:
            continue
        if math.hypot(bx - x, by - y) < 45:
            return
        dx = xx[:, :10] + x - (bx + vx * (lag + T[:10]))
        dy = yy[:, :10] + y - (by + vy * (lag + T[:10]))
        np.minimum(e[:, :10], np.hypot(dx, dy) - 10.0, out=e[:, :10])
    spawn = d["spawn_edt"][iy, ix]
    aoe = d["aoe_edt"][iy, ix]
    clear = inside & (e >= 10) & (b >= 11) & (spawn >= 11) & (aoe >= 12)
    clear[:, :5] &= (e[:, :5] >= 12.5) & (b[:, :5] >= 13)
    if mid:
        clear[:, :7] &= (e[:, :7] >= 14.0) & (b[:, :7] >= 14) & (spawn[:, :7] >= 13.5)
    open_path = np.logical_and.accumulate(clear, axis=1)
    # Stop scoring beyond the first obstruction. Do not demand a clear
    # full second if we can pick up the cluster and turn earlier.
    allowed = open_path[:, 6] & (totals[FIRST] >= totals[base] - 17500.0)
    if not allowed.any():
        return
    ids = np.flatnonzero(allowed)
    pts = np.asarray(drops, dtype=np.float32)
    dx = path[ids, :, 0, None] - pts[:, 0]
    dy = path[ids, :, 1, None] - pts[:, 1]
    dsq = dx * dx + dy * dy
    hit = np.clip((144.0 - dsq) / 95.0, 0.0, 1.0) * open_path[ids, :, None]
    gain = (hit * (1.0 - 0.38 * T[None, :, None])).max(1)
    h = FIRST[ids]
    reward = (gain * np.asarray(drop_weights, dtype=np.float32)[None, :]).sum(1)
    heading = D[h] @ np.asarray(last)
    utility = (
        reward
        + 0.18 * heading
        + 0.000020 * np.clip(totals[h] - totals[base], -17500.0, 0.0)
    )
    utility -= 0.10 * (SECOND[ids] != h) + 0.30 * (heading < -0.8)
    held = False
    if goal and 0 < t - goal[0] < 0.095 and t < goal[1]:
        _, cx, cy = d["_pur_view"]
        j = int(
            np.argmin(
                (pts[:, 0] + ox - goal[2] - cx) ** 2
                + (pts[:, 1] + oy - goal[3] - cy) ** 2
            )
        )
        if (
            math.hypot(pts[j, 0] + ox - goal[2] - cx, pts[j, 1] + oy - goal[3] - cy)
            < 6.0
        ):
            utility += 0.65 * gain[:, j]
            held = True
    k = int(utility.argmax())
    direction = int(h[k])
    best = float(reward[k])
    old = float(reward[h == base].max(initial=0.0))
    # If no drop is reachable in 1.2 s, move toward the near edge
    # of a dense patch via an open waypoint. Do not aim at its centre.
    if mid and best < 0.90 and len(drops) >= 6 and not d.get("chargers_g"):
        radii = np.hypot(pts[:, 0], pts[:, 1])
        far = pts[radii > speed * 0.75]
        if len(far) >= 6:
            near = (
                np.hypot(far[:, 0, None] - far[:, 0], far[:, 1, None] - far[:, 1])
                < 36.0
            )
            count = near.sum(1)
            edge_idx = int(np.argmax(count - 0.04 * np.linalg.norm(far, axis=1)))
            if count[edge_idx] >= 5:
                # Pick an exposed pickup on the rim, not the deepest point
                # of a guarded pile. Keep existing first-leg safety checks.
                if owner._wave == 9:
                    fx = np.clip(np.rint(far[:, 0] + ox).astype(int), 0, 319)
                    fy = np.clip(np.rint(far[:, 1] + oy).astype(int), 0, 199)
                    room = np.minimum(d["enemy_edt"][fy, fx], d["bullet_edt"][fy, fx])
                    room = np.minimum(room, d["spawn_edt"][fy, fx])
                    rim = (count >= 3) & (room >= 14)
                    if rim.any():
                        rank = (
                            np.linalg.norm(far, axis=1)
                            - np.minimum(room, 25) * 0.7
                            - np.minimum(count, 7) * 2.0
                        )
                        edge_idx = int(np.argmin(np.where(rim, rank, np.inf)))
                focus = far[edge_idx]
                p = path[ids, 8]
                delta = np.linalg.norm(focus) - np.linalg.norm(focus - p, axis=1)
                feasible = (
                    open_path[ids, 8] & (heading >= -0.01) & (D[h] @ D[base] >= -0.01)
                )
                feasible &= (totals[h] >= totals[base] - 9000.0) & (
                    e[ids, :9].min(1) >= 19.0
                )
                delta = np.where(feasible, delta, -100.0)
                ref = max(0.0, float(delta[h == base].max(initial=0.0)))
                z = int(np.argmax(delta + heading * 3.0 + reward * 8.0))
                if delta[z] > max(16.0, ref + 9.0) and reward[z] >= old - 0.30:
                    return dict(
                        base=base,
                        direction=int(h[z]),
                        expected=round(float(reward[z]) - old, 2),
                        clearance=round(float(e[ids[z], :9].min()), 1),
                        count=len(drops),
                        sweep=True,
                        approach=True,
                        cluster=int(count[edge_idx]),
                        advance=round(float(delta[z]), 1),
                    )
    if best < 0.42 or (direction != base and best - old < 0.16 and not held):
        return
    if (
        direction != base
        and (heading[k] < -0.8 or D[direction] @ D[base] < -0.8)
        and best < 1.18
    ):
        return
    if not mid and direction != base:
        if D[direction] @ D[base] < -0.01 or heading[k] < -0.01:
            return
        if len(d["projs"]) and D[direction] @ D[base] < 0.5:
            return
    if mid and direction != base:
        if heading[k] < -0.01 or D[direction] @ D[base] < -0.01 or best < 0.9:
            return
        if totals[direction] < totals[base] - 9500:
            return
    target = int(gain[k].argmax())
    if held and gain[k, j] > 0.25:
        target = j
    else:
        held = False
    owner._material_goal = (
        t,
        goal[1] if held else t + 0.56,
        float(ox + pts[target, 0]),
        float(oy + pts[target, 1]),
    )
    return dict(
        base=base,
        direction=direction,
        expected=round(best - old, 2),
        clearance=round(float(e[ids[k], :7].min()), 1),
        count=len(drops),
        sweep=True,
        held=held,
        leg=int(SECOND[ids[k]]),
        coverage=round(best, 2),
    )
