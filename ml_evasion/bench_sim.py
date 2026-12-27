"""Multi-core benchmark of BrotatoSimEnv + Baseline CarbonPlanner (v33)."""
from __future__ import annotations
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, Tuple
import cv2
import numpy as np

cv2.setNumThreads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml_evasion.features import DIRS_9, OBS_DIM, extract_features_and_mask
from ml_evasion.sim_env import BrotatoSimEnv
import cv_bot.carbon_planner as cp_mod
from cv_bot.carbon_planner import CarbonPlanner

_orig_pursuers = cp_mod._pursuers
def _sim_aware_pursuers(owner, p, now):
    if "sim_pursuers" in p:
        return p["sim_pursuers"]
    return _orig_pursuers(owner, p, now)
cp_mod._pursuers = _sim_aware_pursuers


def _run_v33_ep(args: Tuple[str, int]) -> Dict[str, Any]:
    cv2.setNumThreads(1)
    cp_mod._pursuers = _sim_aware_pursuers
    scen, seed = args
    env = BrotatoSimEnv(scenario=scen, seed=seed, domain_rand=True, need_reward_field=True)
    obs = env.reset()
    planner = CarbonPlanner()
    planner.reset()
    planner.set_combat_context(
        wave=env.wave,
        stats={
            "速度": round((env.speed_g / 72.5 - 1.0) * 100.0),
            "最大生命值": round(env.max_hp),
            "护甲": round(env.armor),
            "范围": round(env.range_stat),
            "远程伤害": max(4, round((env.dps - 45.0) / 11.0)),
            "_has_ugly_tooth": int(env.has_ugly_tooth),
        },
        weapons_owned=6,
    )
    done = False
    prev_d = (0.0, 0.0)
    flips = 0
    while not done:
        dx, dy, _ = planner.compute(obs)
        if (dx * prev_d[0] + dy * prev_d[1]) < -0.55:
            flips += 1
        if dx != 0.0 or dy != 0.0:
            prev_d = (dx, dy)
        obs, _, done, info = env.step(dx, dy)
    info["scen"] = scen
    info["flip_rate"] = flips / max(1.0, info["survived_s"])
    return info


def main() -> None:
    env = BrotatoSimEnv(scenario="w12_pursuer_hell", seed=42, domain_rand=False)
    cos_sims, mask_matches = [], []
    for _ in range(60):
        obs_dict = env.get_percept()
        v_edt, m_edt = extract_features_and_mask(
            obs_dict, obs_dict["sim_pursuers"], env.last_dir, env.speed_g, env.weapon_range_g
        )
        v_fast, m_fast = env.get_fast_obs_and_mask()
        cos_sims.append(float(np.dot(v_edt, v_fast) / (np.linalg.norm(v_edt) * np.linalg.norm(v_fast) + 1e-8)))
        mask_matches.append(float(np.mean(m_edt == m_fast)))
        a = int(np.flatnonzero(m_fast)[0])
        _, _, done, _ = env.step(float(DIRS_9[a, 0]), float(DIRS_9[a, 1]), fast_obs=True)
        if done:
            env.reset_fast(seed=99)
    print(f"[EQUIVALENCE] Fast Analytical vs Full OpenCV 320x200 EDT: cosine_sim={np.mean(cos_sims):.4f}, mask_match={100*np.mean(mask_matches):.2f}%")

    eps_per_scen = 16
    jobs = [(scen, 5000 + si * 100 + ep) for si, scen in enumerate(BrotatoSimEnv.SCENARIOS) for ep in range(eps_per_scen)]
    t0 = time.perf_counter()
    with mp.Pool(processes=12) as pool:
        results = pool.map(_run_v33_ep, jobs)
    dt = time.perf_counter() - t0
    print(f"\n=== Held-Out Baseline Handwritten CarbonPlanner (v33) [{len(jobs)} eps in {dt:.1f}s] ===")
    total_wins = 0
    for scen in BrotatoSimEnv.SCENARIOS:
        sub = [r for r in results if r["scen"] == scen]
        wins = sum(int(r["victory"]) for r in sub)
        total_wins += wins
        print(
            f"  {scen:20s} | win={wins:2d}/{eps_per_scen} ({100*wins/eps_per_scen:5.1f}%) "
            f"| avg_surv={np.mean([r['survived_s'] for r in sub]):5.1f}s "
            f"| coins={np.mean([r['coins'] for r in sub]):4.1f} "
            f"| 180_flips/s={np.mean([r['flip_rate'] for r in sub]):.2f}"
        )
    print(f"  OVERALL BASELINE (v33) WIN RATE: {total_wins}/{len(jobs)} ({100*total_wins/len(jobs):.1f}%)")


if __name__ == "__main__":
    main()
