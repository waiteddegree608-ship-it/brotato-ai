"""25-Second 12-Core 96-Episode Shootout: `iter25_eq_es` vs `iter26_eq_es` vs `blend_es` + `eq_ppo` with Breach-Commitment Mask!"""
from __future__ import annotations
import json, multiprocessing as mp, os, shutil, sys, time
import cv2, numpy as np
cv2.setNumThreads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml_evasion.neural_planner import WEIGHTS_DIR, LoadedModelWrapper, NeuralEvasionBrain
from ml_evasion.sim_env import BrotatoSimEnv
from ml_evasion.neat_agent import NeatGenome

V2_NPZ = os.path.join(ROOT, "takeover_backup", "goal_iter25_ml_eq_es_v2", "ml_evasion", "weights", "eq_es_best.npz")
V3_NPZ = os.path.join(WEIGHTS_DIR, "eq_es_best.npz")
PPO_NPZ = os.path.join(WEIGHTS_DIR, "eq_ppo_best.npz")


def _load_es_tuple(path: str):
    d = np.load(path)
    return (d["W1"], d["b1"], d["lg"], d["lb"], d["W2"], d["b2"], d["stop_b"])


def _eval_cand(args):
    cv2.setNumThreads(1)
    cand_name, scen, seed = args
    env = BrotatoSimEnv(scenario=scen, seed=seed, domain_rand=True, need_reward_field=False)
    obs = env.reset()
    brain = NeuralEvasionBrain(weights_dir=WEIGHTS_DIR, mode="eq_es")
    brain.models.clear()
    if cand_name == "v2_es":
        brain.models.append(LoadedModelWrapper("eq_es", _load_es_tuple(V2_NPZ), 1.0))
    elif cand_name == "v3_es":
        brain.models.append(LoadedModelWrapper("eq_es", _load_es_tuple(V3_NPZ), 1.0))
    elif cand_name == "v2_v3_es":
        brain.models.append(LoadedModelWrapper("eq_es", _load_es_tuple(V2_NPZ), 0.55))
        brain.models.append(LoadedModelWrapper("eq_es", _load_es_tuple(V3_NPZ), 0.45))
    elif cand_name == "v2_v3_ppo":
        brain.models.append(LoadedModelWrapper("eq_es", _load_es_tuple(V2_NPZ), 0.45))
        brain.models.append(LoadedModelWrapper("eq_es", _load_es_tuple(V3_NPZ), 0.35))
        dp = np.load(PPO_NPZ)
        brain.models.append(LoadedModelWrapper("eq_ppo", (dp["W1"], dp["b1"], dp["W2"], dp["b2"], dp["W3"], dp["b3"], dp["Ws"], dp["bs"]), 0.25))

    done = False
    prev_d = (0.0, 0.0)
    flips = 0
    while not done:
        dx, dy, _ = brain.compute_move(obs, obs["sim_pursuers"], prev_d, env.speed_g, env.weapon_range_g)
        if (dx * prev_d[0] + dy * prev_d[1]) < -0.55:
            flips += 1
        if dx != 0.0 or dy != 0.0:
            prev_d = (dx, dy)
        obs, _, done, info = env.step(dx, dy, fast_obs=False)
    return {"cand": cand_name, "scen": scen, "win": int(info["victory"]), "surv": info["survived_s"], "coins": info["coins"], "flips": flips / max(1.0, info["survived_s"])}


def main():
    cands = ["v2_es", "v3_es", "v2_v3_es", "v2_v3_ppo"]
    jobs = [(c, sc, 5000 + si * 100 + ep) for c in cands for si, sc in enumerate(BrotatoSimEnv.SCENARIOS) for ep in range(16)]
    t0 = time.perf_counter()
    with mp.Pool(12) as pool:
        res = pool.map(_eval_cand, jobs)
    print(f"Evaluated {len(jobs)} full-OpenCV-EDT episodes in {time.perf_counter()-t0:.1f}s:")
    best_c, best_key = None, (-1.0, -1.0)
    for c in cands:
        sub = [r for r in res if r["cand"] == c]
        wr = float(np.mean([r["win"] for r in sub]))
        sv = float(np.mean([r["surv"] for r in sub]))
        cn = float(np.mean([r["coins"] for r in sub]))
        fl = float(np.mean([r["flips"] for r in sub]))
        w12_wr = float(np.mean([r["win"] for r in sub if "w12" in r["scen"]]))
        sc_s = " | ".join(f"{sc.split('_')[0]}:{100*np.mean([r['win'] for r in sub if r['scen']==sc]):3.0f}%" for sc in BrotatoSimEnv.SCENARIOS)
        print(f"  {c:12s} | WIN={100*wr:5.1f}% | surv={sv:5.1f}s | coins={cn:4.1f} | flips/s={fl:.2f} || {sc_s}")
        key = (wr, w12_wr, sv)
        if key > best_key:
            best_key = key
            best_c = c
    print(f"\n>>> WINNER: `{best_c}`!")
    # Save winning configuration into WEIGHTS_DIR!
    shutil.copyfile(V2_NPZ, os.path.join(WEIGHTS_DIR, "eq_es_v2.npz"))
    shutil.copyfile(V3_NPZ, os.path.join(WEIGHTS_DIR, "eq_es_v3.npz"))
    if best_c == "v2_es":
        shutil.copyfile(V2_NPZ, V3_NPZ)
        deploy = "eq_es"
    elif best_c == "v3_es":
        deploy = "eq_es"
    else:
        deploy = best_c
    meta_path = os.path.join(WEIGHTS_DIR, "champion_meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["deploy_mode"] = deploy
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Updated champion_meta.json -> deploy_mode=`{deploy}`")


if __name__ == "__main__":
    main()
