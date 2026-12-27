"""Warm-Started Sim-to-Real Fine-Tuning of `eq_es` after Iteration 24 Post-Mortem Fixes.

Adapts our 95.0%-win `eq_es` champion to:
  1) Exact live `CarbonVision` partial-wall odometry (`_seen_wall_x` / `_seen_wall_y`)
  2) Low-DPS Wave 7 multi-charger / multi-slasher survival (`dps = 52..122`)
  3) Smooth convex collision-penetration `risk[a]` + early `<25g` wall-pin veto
"""
from __future__ import annotations
import multiprocessing as mp
import os
import sys
import time
import cv2
import numpy as np

cv2.setNumThreads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml_evasion.es_agent import SeparableEvolutionStrategy
from ml_evasion.features import DIRS_9, extract_features_and_mask
from ml_evasion.neural_planner import WEIGHTS_DIR, NeuralEvasionBrain
from ml_evasion.sim_env import BrotatoSimEnv
from ml_evasion.train_equivariant_arena import (
    EquivariantEsPolicy,
    _eval_eq_es_job,
    _eval_heldout_full_edt,
    _init_worker,
)


def main() -> None:
    env0 = BrotatoSimEnv(scenario="w7_egg_slasher", seed=42, domain_rand=True)
    od = env0.get_percept()
    ve, me = extract_features_and_mask(od, od["sim_pursuers"], env0.last_dir, env0.speed_g, env0.weapon_range_g)
    vf, mf = env0.get_fast_obs_and_mask()
    cs = float(np.dot(ve, vf) / (np.linalg.norm(ve) * np.linalg.norm(vf) + 1e-8))
    print(f"[EQUIV CHECK] cosine_sim={cs:.4f} mask_match={100*np.mean(me==mf):.1f}%")

    ckpt_path = os.path.join(WEIGHTS_DIR, "eq_es_best.npz")
    pol = EquivariantEsPolicy()
    d = np.load(ckpt_path)
    init_flat = np.concatenate([d[k].ravel() for k in ("W1", "b1", "lg", "lb", "W2", "b2", "stop_b")]).astype(np.float32)
    pol.set_flat_params(init_flat)

    es = SeparableEvolutionStrategy(
        num_params=pol.num_params,
        init_mean=init_flat,
        pop_pairs=16,
        sigma_init=0.045,
        lr_mean=0.025,
        lr_sigma=0.010,
        seed=2027,
    )

    t0 = time.perf_counter()
    with mp.Pool(processes=12, initializer=_init_worker) as pool:
        # Check warm-start baseline on 80 held-out seeds with new Sim-to-Real domain randomization!
        pre_jobs = [
            ("eq_es", scen, 5000 + si * 100 + ep)
            for si, scen in enumerate(BrotatoSimEnv.SCENARIOS)
            for ep in range(16)
        ]
        pre_res = pool.map(_eval_heldout_full_edt, pre_jobs)
        pre_wr = float(np.mean([r["victory"] for r in pre_res]))
        pre_sc = " | ".join(
            f"{sc.split('_')[0]}:{100*np.mean([r['victory'] for r in pre_res if r['scen']==sc]):3.0f}%"
            for sc in BrotatoSimEnv.SCENARIOS
        )
        print(f"[PRE-FINETUNE HELD-OUT] WIN={100*pre_wr:5.1f}% || {pre_sc}")

        best_fit = -1e9
        best_flat = init_flat.copy()
        n_gens = 10
        for gen in range(1, n_gens + 1):
            cands, eps = es.ask()
            gseed = 400000 + gen * 307
            res = pool.map(_eval_eq_es_job, [(cands[i], gseed) for i in range(len(cands))])
            fits = np.array([r[0] for r in res], dtype=np.float32)
            wins = np.array([r[1] for r in res], dtype=np.float32)
            es.tell(eps, fits)
            m_fit, m_win = _eval_eq_es_job((es.mean, gseed))
            if m_fit >= best_fit:
                best_fit = m_fit
                best_flat = es.mean.copy()
            print(
                f"  [Sim2Real-ES] gen={gen:2d}/{n_gens} ({time.perf_counter()-t0:4.0f}s) | mean_win={100*m_win:5.1f}% "
                f"| top_win={100*wins.max():5.1f}% | fit={m_fit:6.1f}"
            )

        # Save candidate & verify on 80 held-out Full-OpenCV-EDT episodes; keep whichever wins higher!
        pol.set_flat_params(best_flat)
        pol.save_npz(ckpt_path, extra={"best_fit": best_fit})
        post_res = pool.map(_eval_heldout_full_edt, pre_jobs)
        post_wr = float(np.mean([r["victory"] for r in post_res]))
        post_sc = " | ".join(
            f"{sc.split('_')[0]}:{100*np.mean([r['victory'] for r in post_res if r['scen']==sc]):3.0f}%"
            for sc in BrotatoSimEnv.SCENARIOS
        )
        print(f"[POST-FINETUNE HELD-OUT] WIN={100*post_wr:5.1f}% || {post_sc}")
        if post_wr < pre_wr:
            print("  Reverting weights to pre-finetune checkpoint (higher held-out win rate) while keeping upgraded safety mask!")
            pol.set_flat_params(init_flat)
            pol.save_npz(ckpt_path)


if __name__ == "__main__":
    main()
