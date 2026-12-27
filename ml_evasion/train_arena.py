"""Head-to-Head Multi-Core Training & Held-Out OpenCV-EDT Benchmark Arena.

Trains all 3 paradigms across 12 CPU cores on the 5-Scenario Nightmare Torture-Chamber Simulator:
  1) Speciated NEAT (`neat_agent.py` -> `weights/neat_best.json`)
  2) Antithetic Rank-Normalized Sep-CMA-ES / NES (`es_agent.py` -> `weights/es_best.npz`)
  3) Action-Masked PyTorch PPO Actor-Critic (`ppo_agent.py` -> `weights/ppo_best.npz`)

Then benchmarks all 3 + their Ensemble against Handwritten `CarbonPlanner (v33)` on 80 held-out
episodes using 100% FULL OpenCV `320x200` `cv2.distanceTransform` (`get_percept()`)!
"""
from __future__ import annotations
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn

cv2.setNumThreads(1)
torch.set_num_threads(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml_evasion.es_agent import CompactMlpPolicy, SeparableEvolutionStrategy
from ml_evasion.features import DIRS_9, OBS_DIM, extract_features_and_mask
from ml_evasion.neat_agent import NeatGenome, NeatPopulation
from ml_evasion.neural_planner import WEIGHTS_DIR, NeuralEvasionBrain
from ml_evasion.ppo_agent import MaskedActorCritic
from ml_evasion.sim_env import BrotatoSimEnv
import cv_bot.carbon_planner as cp_mod
from cv_bot.carbon_planner import CarbonPlanner

_orig_pursuers = cp_mod._pursuers
def _sim_aware_pursuers(owner, p, now):
    if "sim_pursuers" in p:
        return p["sim_pursuers"]
    return _orig_pursuers(owner, p, now)
cp_mod._pursuers = _sim_aware_pursuers


def _init_worker() -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cp_mod._pursuers = _sim_aware_pursuers


# ==============================================================================
# 1. Worker Evaluation Helpers for NEAT & Sep-CMA-ES
# ==============================================================================
def _eval_neat_job(args: Tuple[Dict[str, Any], int]) -> Tuple[float, float]:
    g_dict, gen_seed = args
    genome = NeatGenome.from_dict(g_dict)
    total_rew = 0.0
    wins = 0.0
    for si, scen in enumerate(BrotatoSimEnv.SCENARIOS):
        env = BrotatoSimEnv(scenario=scen, seed=gen_seed + si * 31, domain_rand=True)
        obs_vec, mask = env.reset_fast()
        done = False
        while not done:
            a = genome.act(obs_vec, mask)
            (obs_vec, mask), r, done, info = env.step(float(DIRS_9[a, 0]), float(DIRS_9[a, 1]), fast_obs=True)
            total_rew += r
        wins += float(info["victory"])
    n_sc = len(BrotatoSimEnv.SCENARIOS)
    return total_rew / n_sc, wins / n_sc


def _eval_es_job(args: Tuple[np.ndarray, int]) -> Tuple[float, float]:
    flat_params, gen_seed = args
    policy = CompactMlpPolicy()
    policy.set_flat_params(flat_params)
    total_rew = 0.0
    wins = 0.0
    for si, scen in enumerate(BrotatoSimEnv.SCENARIOS):
        env = BrotatoSimEnv(scenario=scen, seed=gen_seed + si * 31, domain_rand=True)
        obs_vec, mask = env.reset_fast()
        done = False
        while not done:
            a = policy.act(obs_vec, mask)
            (obs_vec, mask), r, done, info = env.step(float(DIRS_9[a, 0]), float(DIRS_9[a, 1]), fast_obs=True)
            total_rew += r
        wins += float(info["victory"])
    n_sc = len(BrotatoSimEnv.SCENARIOS)
    return total_rew / n_sc, wins / n_sc


# ==============================================================================
# 2. Persistent Subprocess Vector Environment for Fast Action-Masked PPO
# ==============================================================================
def _ppo_env_worker(conn, worker_id: int, base_seed: int) -> None:
    cv2.setNumThreads(1)
    rng = np.random.default_rng(base_seed + worker_id * 997)
    # Oversample the two primary Nightmare bottlenecks (`w7_egg_slasher` & `w12_pursuer_hell`) 2x during PPO training!
    scens = (
        "w7_egg_slasher",
        "w7_egg_slasher",
        "w10_charger_horde",
        "w12_pursuer_hell",
        "w12_pursuer_hell",
        "w15_boss_pursuer",
        "w20_dual_boss",
    )
    scen_idx = worker_id % len(scens)
    env = BrotatoSimEnv(scenario=scens[scen_idx], seed=int(rng.integers(1, 10_000_000)), domain_rand=True)
    obs_vec, mask = env.reset_fast()

    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            scen_idx = (scen_idx + 1) % len(scens)
            obs_vec, mask = env.reset_fast(scenario=scens[scen_idx], seed=int(rng.integers(1, 10_000_000)))
            conn.send((obs_vec, mask))
        elif cmd == "step":
            a = int(data)
            (obs_vec, mask), rew, done, info = env.step(float(DIRS_9[a, 0]), float(DIRS_9[a, 1]), fast_obs=True)
            if done:
                scen_idx = (scen_idx + 1) % len(scens)
                obs_vec, mask = env.reset_fast(scenario=scens[scen_idx], seed=int(rng.integers(1, 10_000_000)))
            conn.send((obs_vec, mask, rew, done, info))
        elif cmd == "close":
            conn.close()
            break


class SubprocVecEnv:
    def __init__(self, n_envs: int = 12, base_seed: int = 777) -> None:
        self.n_envs = n_envs
        self.parent_conns, self.child_conns = zip(*[mp.Pipe() for _ in range(n_envs)])
        self.procs = [
            mp.Process(target=_ppo_env_worker, args=(cc, i, base_seed), daemon=True)
            for i, cc in enumerate(self.child_conns)
        ]
        for p in self.procs:
            p.start()
        for cc in self.child_conns:
            cc.close()

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        for pc in self.parent_conns:
            pc.send(("reset", None))
        res = [pc.recv() for pc in self.parent_conns]
        obs = np.stack([r[0] for r in res], axis=0)
        masks = np.stack([r[1] for r in res], axis=0)
        return obs, masks

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for pc, a in zip(self.parent_conns, actions):
            pc.send(("step", int(a)))
        res = [pc.recv() for pc in self.parent_conns]
        obs = np.stack([r[0] for r in res], axis=0)
        masks = np.stack([r[1] for r in res], axis=0)
        rews = np.array([r[2] for r in res], dtype=np.float32)
        dones = np.array([r[3] for r in res], dtype=np.float32)
        infos = [r[4] for r in res]
        return obs, masks, rews, dones, infos

    def close(self) -> None:
        for pc in self.parent_conns:
            try:
                pc.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)


# ==============================================================================
# 3. Training Loops: PPO, Sep-CMA-ES, and Speciated NEAT
# ==============================================================================
def train_ppo(total_updates: int = 140, n_envs: int = 12, n_steps: int = 512) -> str:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    save_path = os.path.join(WEIGHTS_DIR, "ppo_best.npz")
    print(f"\n[1/3] Training Action-Masked PyTorch PPO ({total_updates * n_envs * n_steps:,} steps across {n_envs} workers)...")
    t0 = time.perf_counter()
    torch.set_num_threads(4)

    vec_env = SubprocVecEnv(n_envs=n_envs, base_seed=2026)
    model = MaskedActorCritic(OBS_DIM, 9)
    optimizer = torch.optim.Adam(model.parameters(), lr=3.2e-4, eps=1e-5)

    obs_np, mask_np = vec_env.reset()
    obs_buf = np.zeros((n_steps, n_envs, OBS_DIM), dtype=np.float32)
    mask_buf = np.zeros((n_steps, n_envs, 9), dtype=bool)
    act_buf = np.zeros((n_steps, n_envs), dtype=np.int64)
    logp_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    rew_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    done_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    val_buf = np.zeros((n_steps, n_envs), dtype=np.float32)

    ep_wins: List[float] = []
    ep_surv: List[float] = []
    best_win_rate = -1.0

    for upd in range(1, total_updates + 1):
        frac = 1.0 - (upd - 1.0) / total_updates
        optimizer.param_groups[0]["lr"] = max(4e-5, 3.2e-4 * frac)
        ent_coef = 0.004 + 0.012 * frac

        for step in range(n_steps):
            obs_buf[step] = obs_np
            mask_buf[step] = mask_np
            with torch.no_grad():
                o_t = torch.from_numpy(obs_np)
                m_t = torch.from_numpy(mask_np)
                act_t, lp_t, _, v_t = model.get_action_and_value(o_t, m_t)
            acts = act_t.numpy()
            act_buf[step] = acts
            logp_buf[step] = lp_t.numpy()
            val_buf[step] = v_t.numpy()

            obs_np, mask_np, rews, dones, infos = vec_env.step(acts)
            # Scale reward by 1/50 for crisp value-critic conditioning!
            rew_buf[step] = rews * 0.02
            done_buf[step] = dones
            for d_flag, inf in zip(dones, infos):
                if d_flag > 0.5:
                    ep_wins.append(float(inf["victory"]))
                    ep_surv.append(float(inf["survived_s"]))

        with torch.no_grad():
            next_val = model.forward_critic(torch.from_numpy(obs_np)).numpy()

        # GAE(gamma=0.993, lam=0.95)
        adv_buf = np.zeros_like(rew_buf)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        gamma, gae_lam = 0.993, 0.95
        for t in reversed(range(n_steps)):
            non_term = 1.0 - done_buf[t]
            nv = next_val if t == n_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * nv * non_term - val_buf[t]
            last_gae = delta + gamma * gae_lam * non_term * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM))
        b_mask = torch.from_numpy(mask_buf.reshape(-1, 9))
        b_act = torch.from_numpy(act_buf.reshape(-1))
        b_logp = torch.from_numpy(logp_buf.reshape(-1))
        b_adv = torch.from_numpy(adv_buf.reshape(-1))
        b_ret = torch.from_numpy(ret_buf.reshape(-1))

        batch_size = n_steps * n_envs
        mb_size = 512
        idxs = np.arange(batch_size)
        for _ in range(4):
            np.random.shuffle(idxs)
            for start in range(0, batch_size, mb_size):
                mb = idxs[start : start + mb_size]
                _, new_lp, ent, new_v = model.get_action_and_value(b_obs[mb], b_mask[mb], b_act[mb])
                logratio = new_lp - b_logp[mb]
                ratio = logratio.exp()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()
                loss = pg_loss - ent_coef * ent.mean() + 0.5 * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        recent_wr = float(np.mean(ep_wins[-120:])) if len(ep_wins) >= 20 else 0.0
        recent_sv = float(np.mean(ep_surv[-120:])) if len(ep_surv) >= 20 else 0.0
        if len(ep_wins) >= 40 and recent_wr >= best_win_rate:
            best_win_rate = recent_wr
            model.export_numpy_policy(save_path, extra={"train_win_rate": recent_wr})
        if upd % 20 == 0 or upd == 1 or upd == total_updates:
            el = time.perf_counter() - t0
            steps_done = upd * batch_size
            print(
                f"  [PPO] upd={upd:3d}/{total_updates} | steps={steps_done:7,d} ({steps_done/el:,.0f} st/s) "
                f"| recent_win={100*recent_wr:5.1f}% | avg_surv={recent_sv:4.1f}s | best_win={100*max(0.0, best_win_rate):5.1f}%"
            )

    if not os.path.isfile(save_path):
        model.export_numpy_policy(save_path, extra={"train_win_rate": recent_wr})
    vec_env.close()
    return save_path


def train_es(pool: mp.Pool, n_gens: int = 32, pop_pairs: int = 24) -> str:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    save_path = os.path.join(WEIGHTS_DIR, "es_best.npz")
    policy = CompactMlpPolicy()
    es = SeparableEvolutionStrategy(
        num_params=policy.num_params,
        init_mean=policy.flat,
        pop_pairs=pop_pairs,
        sigma_init=0.09,
        lr_mean=0.042,
        lr_sigma=0.015,
    )
    print(f"\n[2/3] Training Antithetic Sep-CMA-ES / NES ({2*pop_pairs} candidates x {n_gens} gens, {policy.num_params} params)...")
    t0 = time.perf_counter()
    best_fit = -1e9
    best_flat = es.mean.copy()

    for gen in range(1, n_gens + 1):
        cands, eps = es.ask()
        gen_seed = 20000 + gen * 197
        jobs = [(cands[i], gen_seed) for i in range(len(cands))]
        res = pool.map(_eval_es_job, jobs)
        fits = np.array([r[0] for r in res], dtype=np.float32)
        wins = np.array([r[1] for r in res], dtype=np.float32)
        es.tell(eps, fits)

        # Evaluate updated mean cleanly on this generation's seed tuple
        mean_fit, mean_win = _eval_es_job((es.mean, gen_seed))
        top_idx = int(np.argmax(fits))
        cand_best_fit = float(fits[top_idx])
        if mean_fit >= best_fit:
            best_fit = mean_fit
            best_flat = es.mean.copy()
        elif cand_best_fit > best_fit + 18.0:
            best_fit = cand_best_fit
            best_flat = cands[top_idx].copy()

        if gen % 4 == 0 or gen == 1 or gen == n_gens:
            print(
                f"  [Sep-CMA-ES] gen={gen:2d}/{n_gens} ({time.perf_counter()-t0:4.0f}s) "
                f"| pop_mean_fit={fits.mean():6.1f} | mean_pol_win={100*mean_win:5.1f}% "
                f"| top_cand_win={100*wins[top_idx]:5.1f}% | sigma={es.sigma.mean():.3f}"
            )

    policy.set_flat_params(best_flat)
    policy.save_npz(save_path, extra={"best_fit": best_fit})
    return save_path


def train_neat(pool: mp.Pool, n_gens: int = 28, pop_size: int = 48) -> str:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    save_path = os.path.join(WEIGHTS_DIR, "neat_best.json")
    pop = NeatPopulation(pop_size=pop_size, seed=314)
    print(f"\n[3/3] Training Speciated NEAT ({pop_size} genomes x {n_gens} gens, evolving hidden nodes & DAG topology)...")
    t0 = time.perf_counter()
    champ: NeatGenome | None = None
    best_fit = -1e9

    for gen in range(1, n_gens + 1):
        gen_seed = 60000 + gen * 211
        jobs = [(g.to_dict(), gen_seed) for g in pop.genomes]
        res = pool.map(_eval_neat_job, jobs)
        wins = []
        for g, (fit, wr) in zip(pop.genomes, res):
            g.fitness = float(fit)
            wins.append(wr)
        gen_best = pop.evolve_next_generation()
        top_wr = max(wins)
        if gen_best.fitness >= best_fit:
            best_fit = gen_best.fitness
            champ = gen_best
        if gen % 4 == 0 or gen == 1 or gen == n_gens:
            n_hid = len(gen_best.hidden_nodes)
            n_act_c = sum(1 for c in gen_best.conns.values() if c[3])
            print(
                f"  [NEAT] gen={gen:2d}/{n_gens} ({time.perf_counter()-t0:4.0f}s) "
                f"| species={len(pop.species_reps):2d} | best_fit={gen_best.fitness:6.1f} "
                f"| top_win={100*top_wr:5.1f}% | topo=({n_hid} hidden, {n_act_c} active synapses)"
            )

    assert champ is not None
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(champ.to_dict(), f)
    return save_path


# ==============================================================================
# 4. Held-Out Benchmark on FULL 320x200 OpenCV `cv2.distanceTransform` `get_percept()`!
# ==============================================================================
def _eval_heldout_full_edt(args: Tuple[str, str, int]) -> Dict[str, Any]:
    _init_worker()
    agent_tag, scen, seed = args
    need_rf = agent_tag == "handwritten_v33"
    env = BrotatoSimEnv(scenario=scen, seed=seed, domain_rand=True, need_reward_field=need_rf)
    obs = env.reset()

    if agent_tag == "handwritten_v33":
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
        brain = None
    else:
        planner = None
        brain = NeuralEvasionBrain(weights_dir=WEIGHTS_DIR, mode=agent_tag)

    done = False
    prev_d = (0.0, 0.0)
    flips = 0
    while not done:
        if planner is not None:
            dx, dy, _ = planner.compute(obs)
        else:
            dx, dy, _ = brain.compute_move(
                percept=obs,
                pursuers=obs["sim_pursuers"],
                last_dir=prev_d,
                speed_g=env.speed_g,
                weapon_range_g=env.weapon_range_g,
            )
        if (dx * prev_d[0] + dy * prev_d[1]) < -0.55:
            flips += 1
        if dx != 0.0 or dy != 0.0:
            prev_d = (dx, dy)
        obs, _, done, info = env.step(dx, dy, fast_obs=False)

    return {
        "agent": agent_tag,
        "scen": scen,
        "victory": int(info["victory"]),
        "survived_s": float(info["survived_s"]),
        "coins": int(info["coins"]),
        "fruits": int(info["fruits"]),
        "hp_ratio": float(info["hp_ratio"]),
        "flip_rate": flips / max(1.0, float(info["survived_s"])),
    }


def run_heldout_tournament(pool: mp.Pool, eps_per_scen: int = 16) -> Dict[str, Any]:
    print("\n=======================================================================================")
    print("  HELD-OUT TOURNAMENT ON 100% FULL OPENCV 320x200 EDT (`get_percept()`, 80 seeds/agent)")
    print("=======================================================================================")

    # First evaluate the 3 single paradigms + handwritten v33 baseline
    base_agents = ["handwritten_v33", "neat", "es", "ppo"]
    jobs = [
        (ag, scen, 5000 + si * 100 + ep)
        for ag in base_agents
        for si, scen in enumerate(BrotatoSimEnv.SCENARIOS)
        for ep in range(eps_per_scen)
    ]
    res = pool.map(_eval_heldout_full_edt, jobs)

    summary: Dict[str, Any] = {}
    win_rates: Dict[str, float] = {}
    for ag in base_agents:
        sub = [r for r in res if r["agent"] == ag]
        wr = float(np.mean([r["victory"] for r in sub]))
        win_rates[ag] = wr
        summary[ag] = {
            "overall_win_rate": round(wr, 4),
            "avg_survived_s": round(float(np.mean([r["survived_s"] for r in sub])), 2),
            "avg_coins": round(float(np.mean([r["coins"] for r in sub])), 2),
            "avg_fruits": round(float(np.mean([r["fruits"] for r in sub])), 2),
            "avg_flip_rate": round(float(np.mean([r["flip_rate"] for r in sub])), 3),
            "by_scenario": {
                sc: round(float(np.mean([r["victory"] for r in sub if r["scen"] == sc])), 3)
                for sc in BrotatoSimEnv.SCENARIOS
            },
        }

    # Save provisional meta so `ensemble` weights each neural model by its held-out win rate!
    best_single = max(("ppo", "es", "neat"), key=lambda k: (win_rates[k], summary[k]["avg_survived_s"]))
    prov_meta = {
        "champion": best_single,
        "deploy_mode": best_single,
        "win_rates": {k: win_rates[k] for k in ("ppo", "es", "neat")},
    }
    meta_path = os.path.join(WEIGHTS_DIR, "champion_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(prov_meta, f, indent=2)

    # Now evaluate the rank-weighted Logit Ensemble on the exact same 80 held-out seeds!
    ens_jobs = [
        ("ensemble", scen, 5000 + si * 100 + ep)
        for si, scen in enumerate(BrotatoSimEnv.SCENARIOS)
        for ep in range(eps_per_scen)
    ]
    ens_res = pool.map(_eval_heldout_full_edt, ens_jobs)
    wr_ens = float(np.mean([r["victory"] for r in ens_res]))
    summary["ensemble"] = {
        "overall_win_rate": round(wr_ens, 4),
        "avg_survived_s": round(float(np.mean([r["survived_s"] for r in ens_res])), 2),
        "avg_coins": round(float(np.mean([r["coins"] for r in ens_res])), 2),
        "avg_fruits": round(float(np.mean([r["fruits"] for r in ens_res])), 2),
        "avg_flip_rate": round(float(np.mean([r["flip_rate"] for r in ens_res])), 3),
        "by_scenario": {
            sc: round(float(np.mean([r["victory"] for r in ens_res if r["scen"] == sc])), 3)
            for sc in BrotatoSimEnv.SCENARIOS
        },
    }

    deploy_mode = "ensemble" if wr_ens > win_rates[best_single] + 0.01 else best_single
    final_meta = {
        "champion": best_single,
        "deploy_mode": deploy_mode,
        "win_rates": {k: round(win_rates[k], 4) for k in ("ppo", "es", "neat")},
        "ensemble_win_rate": round(wr_ens, 4),
        "baseline_v33_win_rate": round(win_rates["handwritten_v33"], 4),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(final_meta, f, indent=2)
    with open(os.path.join(WEIGHTS_DIR, "arena_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for ag in ["handwritten_v33", "neat", "es", "ppo", "ensemble"]:
        s = summary[ag]
        sc_str = " | ".join(f"{sc.split('_')[0]}:{100*v:3.0f}%" for sc, v in s["by_scenario"].items())
        print(
            f"  {ag:16s} | WIN={100*s['overall_win_rate']:5.1f}% | surv={s['avg_survived_s']:5.1f}s "
            f"| coins={s['avg_coins']:4.1f} | flips/s={s['avg_flip_rate']:.2f} || {sc_str}"
        )
    print(f"\n  >>> DEPLOYED CHAMPION MODE: `{deploy_mode}` (saved to {meta_path})")
    return summary


def main() -> None:
    t_all = time.perf_counter()
    train_ppo(total_updates=180, n_envs=12, n_steps=512)
    with mp.Pool(processes=12, initializer=_init_worker) as pool:
        train_es(pool, n_gens=36, pop_pairs=26)
        train_neat(pool, n_gens=32, pop_size=52)
        run_heldout_tournament(pool, eps_per_scen=16)
    print(f"\n[DONE] Full Arena Training + Held-Out Tournament completed in {(time.perf_counter()-t_all)/60.0:.2f} min!")


if __name__ == "__main__":
    main()
