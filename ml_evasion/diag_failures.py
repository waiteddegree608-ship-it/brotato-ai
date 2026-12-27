"""Quick 4-second diagnostic of why agents die on w7_egg_slasher and w12_pursuer_hell."""
from __future__ import annotations
import os, sys, math
import cv2, numpy as np
cv2.setNumThreads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml_evasion.sim_env import BrotatoSimEnv
import cv_bot.carbon_planner as cp_mod
from cv_bot.carbon_planner import CarbonPlanner

_orig_pur = cp_mod._pursuers
cp_mod._pursuers = lambda owner, p, now: p["sim_pursuers"] if "sim_pursuers" in p else _orig_pur(owner, p, now)

for scen in ("w7_egg_slasher", "w12_pursuer_hell"):
    causes = {"slash_beam": 0, "pursuer": 0, "charger": 0, "proj": 0, "chaser_sl": 0}
    wall_deaths = 0
    deaths = 0
    for ep in range(12):
        env = BrotatoSimEnv(scenario=scen, seed=5000 + ep, domain_rand=True, need_reward_field=True)
        obs = env.reset()
        pl = CarbonPlanner()
        pl.reset()
        pl.set_combat_context(env.wave, {
            "速度": round((env.speed_g / 72.5 - 1.0) * 100.0),
            "最大生命值": round(env.max_hp),
            "护甲": round(env.armor),
            "范围": round(env.range_stat),
            "远程伤害": max(4, round((env.dps - 45.0) / 11.0)),
            "_has_ugly_tooth": int(env.has_ugly_tooth),
        }, 6)
        done = False
        last_reason = ""
        while not done:
            prev_hp = env.hp
            prev_beams = list(env.slash_beams)
            dx, dy, last_reason = pl.compute(obs)
            obs, _, done, info = env.step(dx, dy)
            if env.hp <= 0.0 and prev_hp > 0.0:
                deaths += 1
                near_wall = (env.px < 45 or env.px > 455 or env.py < 45 or env.py > 285)
                if near_wall:
                    wall_deaths += 1
                # Identify killer
                hit_kind = "proj"
                for bm in prev_beams:
                    if bm[4] <= 0.055 and len(bm) >= 6:
                        hit_kind = "slash_beam"
                for m in env.mobs:
                    hr = 9.2 if m[6] in (2, 4, 5) else (8.5 if m[6] in (0, 1) else 0.0)
                    if hr > 0 and math.hypot(m[0] - env.px, m[1] - env.py) <= hr + 1.5:
                        hit_kind = {5: "pursuer", 2: "charger", 4: "chaser_sl", 0: "chaser_sl", 1: "chaser_sl"}[int(m[6])]
                causes[hit_kind] += 1
                print(f"  [{scen} ep={ep:2d}] DIED t={env.t:4.1f}s pos=({env.px:5.1f},{env.py:5.1f}) wall={near_wall} killer={hit_kind:10s} reason={last_reason} mobs={len(env.mobs)} sl={sum(1 for m in env.mobs if m[6]==4)} pur={sum(1 for m in env.mobs if m[6]==5)}")
    print(f"SUMMARY {scen}: deaths={deaths}/12, wall_deaths={wall_deaths}, causes={causes}\n")
