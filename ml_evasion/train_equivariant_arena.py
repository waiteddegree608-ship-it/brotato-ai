"""Round-2 C_8 Rotationally-Equivariant Multi-Band + Spacetime Arena.

Trains & benchmarks 4 C_8-Equivariant Neural Paradigms across 12 CPU cores:
  1) `eq_ppo`:     Pure From-Scratch C_8-Equivariant Action-Masked PPO (`(8, 48) -> 64 -> 32 -> 1`)
  2) `eq_es`:      Pure From-Scratch C_8-Equivariant Antithetic Sep-CMA-ES (`1,226` params, 2x5 episodes/cand)
  3) `eq_neat`:    Pure From-Scratch C_8-Equivariant Speciated NEAT (`48 -> evolved DAG -> 1`)
  4) `eq_bc_ppo`:  Winning-Trajectory Filtered Imitation + Critic-Warmup Equivariant PPO RL Fine-Tuning!

Evaluates all 4 + `eq_ensemble` head-to-head against `handwritten_v33` on 80 held-out test episodes
using 100% FULL OpenCV `320x200` `cv2.distanceTransform` (`get_percept()`)!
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
import torch.nn.functional as F
from torch.distributions import Categorical

cv2.setNumThreads(1)
torch.set_num_threads(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml_evasion.equivariant_features import EQ_DIM, obs102_to_equivariant_8x42
from ml_evasion.es_agent import SeparableEvolutionStrategy
from ml_evasion.features import DIRS_9, OBS_DIM, extract_features_and_mask
from ml_evasion.neat_agent import NeatGenome, NeatPopulation
from ml_evasion.neural_planner import WEIGHTS_DIR, NeuralEvasionBrain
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
# 1. C_8-Equivariant Models
# ==============================================================================
class EquivariantEsPolicy:
    """Shared `(8, 48) -> (8, 24) LayerNorm+Tanh -> (8, 1)` + stop_logit (`1,226` params)."""

    def __init__(self, n_in: int = EQ_DIM, n_hid: int = 24) -> None:
        self.n_in = n_in
        self.n_hid = n_hid
        self.shapes = [(n_in, n_hid), (n_hid,), (n_hid,), (n_hid,), (n_hid, 1), (1,), (1,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.num_params = sum(self.sizes)
        rng = np.random.default_rng(19)
        W1 = rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(n_in, n_hid)).astype(np.float32)
        b1 = np.zeros(n_hid, dtype=np.float32)
        lg = np.ones(n_hid, dtype=np.float32)
        lb = np.zeros(n_hid, dtype=np.float32)
        W2 = rng.normal(0.0, 0.25 / np.sqrt(n_hid), size=(n_hid, 1)).astype(np.float32)
        b2 = np.zeros(1, dtype=np.float32)
        stop_b = np.array([-0.5], dtype=np.float32)
        self.set_flat_params(np.concatenate([p.ravel() for p in (W1, b1, lg, lb, W2, b2, stop_b)]))

    def set_flat_params(self, flat: np.ndarray) -> None:
        self.flat = flat.astype(np.float32, copy=True)
        idx = 0
        out = []
        for shp, sz in zip(self.shapes, self.sizes):
            out.append(self.flat[idx : idx + sz].reshape(shp))
            idx += sz
        self.W1, self.b1, self.lg, self.lb, self.W2, self.b2, self.stop_b = out

    def logits9(self, obs_vec: np.ndarray) -> np.ndarray:
        eq = obs102_to_equivariant_8x42(obs_vec)
        h = eq @ self.W1 + self.b1
        m = h.mean(axis=1, keepdims=True)
        s = np.sqrt(((h - m) ** 2).mean(axis=1, keepdims=True) + 1e-5)
        h_act = np.tanh(((h - m) / s) * self.lg + self.lb)
        l8 = (h_act @ self.W2 + self.b2).ravel()
        return np.concatenate([l8, self.stop_b])

    def act(self, obs_vec: np.ndarray, mask: np.ndarray) -> int:
        l9 = np.where(mask, self.logits9(obs_vec), -1e9)
        return int(np.argmax(l9))

    def save_npz(self, path: str, extra: Dict[str, float] | None = None) -> None:
        payload = {
            "arch": np.array("eq_es_24"),
            "W1": self.W1,
            "b1": self.b1,
            "lg": self.lg,
            "lb": self.lb,
            "W2": self.W2,
            "b2": self.b2,
            "stop_b": self.stop_b,
        }
        if extra:
            for k, v in extra.items():
                payload[k] = np.array(v, dtype=np.float32)
        np.savez(path, **payload)


def eval_eq_neat_logits9(genome: NeatGenome, obs_vec: np.ndarray) -> np.ndarray:
    if genome._compiled is None:
        genome.compile_dag()
    eq = obs102_to_equivariant_8x42(obs_vec)  # (8, 48)
    acts = np.zeros((8, genome._max_node_id), dtype=np.float32)
    acts[:, : genome.n_in] = eq
    for hid, hbias in genome.hidden_nodes.items():
        acts[:, hid] = hbias
    out_id = genome.n_in
    acts[:, out_id] = genome.out_bias[0]
    n_layers = len(genome._compiled)
    for li, (srcs, dsts, ws) in enumerate(genome._compiled):
        np.add.at(acts.T, dsts, (acts[:, srcs] * ws[None, :]).T)
        if li < n_layers - 1:
            uh = np.unique(dsts)
            acts[:, uh] = np.tanh(acts[:, uh])
    l8 = acts[:, out_id]
    stop_logit = np.array([float(l8.mean() - 0.35)], dtype=np.float32)
    return np.concatenate([l8, stop_logit])


class EquivariantNeatPopulation(NeatPopulation):
    def __init__(self, pop_size: int = 48, seed: int = 31415) -> None:
        self.pop_size = pop_size
        self.rng = np.random.default_rng(seed)
        self.next_node_id = EQ_DIM + 1
        self.next_innov_id = 0
        self.innov_map = {}
        self.species_reps = []
        self.genomes = [self._create_eq_genome() for _ in range(pop_size)]

    def _create_eq_genome(self) -> NeatGenome:
        g = NeatGenome(EQ_DIM, 1)
        self.next_node_id = EQ_DIM + 1 + 4
        g.hidden_nodes = {EQ_DIM + 1 + k: float(self.rng.normal(0.0, 0.12)) for k in range(4)}
        h_ids = list(g.hidden_nodes.keys())
        out_id = EQ_DIM
        for u in range(EQ_DIM):
            if self.rng.random() < 0.70:
                inn = self._get_innov(u, out_id)
                g.conns[inn] = [u, out_id, float(self.rng.normal(0.0, 0.32)), True]
            for hid in h_ids:
                if self.rng.random() < 0.42:
                    inn = self._get_innov(u, hid)
                    g.conns[inn] = [u, hid, float(self.rng.normal(0.0, 0.35)), True]
        for hid in h_ids:
            inn = self._get_innov(hid, out_id)
            g.conns[inn] = [hid, out_id, float(self.rng.normal(0.0, 0.42)), True]
        g.out_bias = np.zeros(1, dtype=np.float32)
        g.compile_dag()
        return g

    def crossover(self, p1: NeatGenome, p2: NeatGenome) -> NeatGenome:
        if p2.fitness > p1.fitness:
            p1, p2 = p2, p1
        child = NeatGenome(p1.n_in, p1.n_out)
        child.hidden_nodes = dict(p1.hidden_nodes)
        child.out_bias = p1.out_bias.copy()
        lim = p1.n_in + p1.n_out
        for inn, c1 in p1.conns.items():
            if inn in p2.conns and self.rng.random() < 0.5:
                cpk = p2.conns[inn]
                if (cpk[0] < lim or cpk[0] in child.hidden_nodes) and (cpk[1] < lim or cpk[1] in child.hidden_nodes):
                    en = c1[3] and cpk[3]
                    if not en and self.rng.random() < 0.25:
                        en = True
                    child.conns[inn] = [cpk[0], cpk[1], float(cpk[2]), en]
                    continue
            child.conns[inn] = [c1[0], c1[1], float(c1[2]), bool(c1[3])]
        return child

    def mutate(self, g: NeatGenome) -> None:
        lim = g.n_in + g.n_out
        if self.rng.random() < 0.90:
            for c in g.conns.values():
                r = self.rng.random()
                if r < 0.80:
                    c[2] = float(np.clip(c[2] + self.rng.normal(0.0, 0.18), -4.5, 4.5))
                elif r < 0.86:
                    c[2] = float(self.rng.normal(0.0, 0.60))
            for hid in list(g.hidden_nodes.keys()):
                if self.rng.random() < 0.5:
                    g.hidden_nodes[hid] = float(np.clip(g.hidden_nodes[hid] + self.rng.normal(0.0, 0.14), -3.0, 3.0))
        if self.rng.random() < 0.34:
            sources = list(range(g.n_in)) + list(g.hidden_nodes.keys())
            targets = list(g.hidden_nodes.keys()) + [g.n_in]
            for _ in range(12):
                u = int(self.rng.choice(sources))
                v = int(self.rng.choice(targets))
                if u == v:
                    continue
                inn = self._get_innov(u, v)
                if inn in g.conns:
                    continue
                if u >= lim and v >= lim and g._creates_cycle(u, v):
                    continue
                g.conns[inn] = [u, v, float(self.rng.normal(0.0, 0.45)), True]
                break
        if self.rng.random() < 0.15 and len(g.hidden_nodes) < 22:
            act_inns = [inn for inn, c in g.conns.items() if c[3]]
            if act_inns:
                p_inn = int(self.rng.choice(act_inns))
                src, dst, old_w, _ = g.conns[p_inn]
                g.conns[p_inn][3] = False
                nh = self.next_node_id
                self.next_node_id += 1
                g.hidden_nodes[nh] = 0.0
                g.conns[self._get_innov(src, nh)] = [src, nh, 1.0, True]
                g.conns[self._get_innov(nh, dst)] = [nh, dst, float(old_w), True]
        g.invalidate()
        g.compile_dag()


class EquivariantActorCritic(nn.Module):
    def __init__(self, eq_dim: int = EQ_DIM) -> None:
        super().__init__()
        self.a_fc1 = nn.Linear(eq_dim, 64)
        self.a_fc2 = nn.Linear(64, 32)
        self.a_out = nn.Linear(32, 1)
        self.stop_head = nn.Linear(32, 1)

        self.c_fc1 = nn.Linear(eq_dim, 64)
        self.c_fc2 = nn.Linear(128, 64)
        self.c_out = nn.Linear(64, 1)

        for m in (self.a_fc1, self.a_fc2, self.c_fc1, self.c_fc2):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
            nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.a_out.weight, gain=0.02)
        nn.init.constant_(self.a_out.bias, 0.0)
        nn.init.orthogonal_(self.stop_head.weight, gain=0.02)
        nn.init.constant_(self.stop_head.bias, -0.3)
        nn.init.orthogonal_(self.c_out.weight, gain=1.0)
        nn.init.constant_(self.c_out.bias, 0.0)

    def actor_parameters(self):
        return list(self.a_fc1.parameters()) + list(self.a_fc2.parameters()) + list(self.a_out.parameters()) + list(self.stop_head.parameters())

    def critic_parameters(self):
        return list(self.c_fc1.parameters()) + list(self.c_fc2.parameters()) + list(self.c_out.parameters())

    def forward_logits_and_val(self, eq_obs: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ha = torch.tanh(self.a_fc2(torch.tanh(self.a_fc1(eq_obs))))
        l8 = self.a_out(ha).squeeze(-1)
        l_stop = self.stop_head(ha.mean(dim=1))
        logits9 = torch.cat([l8, l_stop], dim=-1).masked_fill(~mask, -1e8)

        hc = torch.tanh(self.c_fc1(eq_obs))
        pooled = torch.cat([hc.mean(dim=1), hc.max(dim=1).values], dim=-1)
        val = self.c_out(torch.tanh(self.c_fc2(pooled))).squeeze(-1)
        return logits9, val

    def export_npz(self, path: str, extra: Dict[str, float] | None = None) -> None:
        with torch.no_grad():
            payload = {
                "arch": np.array("eq_ppo_64_32"),
                "W1": self.a_fc1.weight.cpu().numpy().T.astype(np.float32),
                "b1": self.a_fc1.bias.cpu().numpy().astype(np.float32),
                "W2": self.a_fc2.weight.cpu().numpy().T.astype(np.float32),
                "b2": self.a_fc2.bias.cpu().numpy().astype(np.float32),
                "W3": self.a_out.weight.cpu().numpy().T.astype(np.float32),
                "b3": self.a_out.bias.cpu().numpy().astype(np.float32),
                "Ws": self.stop_head.weight.cpu().numpy().T.astype(np.float32),
                "bs": self.stop_head.bias.cpu().numpy().astype(np.float32),
            }
        if extra:
            for k, v in extra.items():
                payload[k] = np.array(v, dtype=np.float32)
        np.savez(path, **payload)


# ==============================================================================
# 2. Winning-Trajectory Expert Demonstration Harvester (for `eq_bc_ppo`)
# ==============================================================================
def _harvest_winning_demo_job(args: Tuple[str, int]) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
    _init_worker()
    scen, seed = args
    # Try up to 4 seeds until finding a full 60s WINNING trajectory!
    for attempt in range(4):
        env = BrotatoSimEnv(scenario=scen, seed=seed + attempt * 7919, domain_rand=True, need_reward_field=True)
        obs = env.reset()
        pl = CarbonPlanner()
        pl.reset()
        pl.set_combat_context(
            env.wave,
            {
                "速度": round((env.speed_g / 72.5 - 1.0) * 100.0),
                "最大生命值": round(env.max_hp),
                "护甲": round(env.armor),
                "范围": round(env.range_stat),
                "远程伤害": max(4, round((env.dps - 45.0) / 11.0)),
                "_has_ugly_tooth": int(env.has_ugly_tooth),
            },
            6,
        )
        eq_list: List[np.ndarray] = []
        mk_list: List[np.ndarray] = []
        ac_list: List[int] = []
        prev_d = (0.0, 0.0)
        done = False
        while not done:
            obs_vec, mask = extract_features_and_mask(
                obs, obs["sim_pursuers"], prev_d, env.speed_g, env.weapon_range_g
            )
            dx, dy, _ = pl.compute(obs)
            if abs(dx) < 1e-4 and abs(dy) < 1e-4:
                a_exp = 8
            else:
                dots = DIRS_9[:8, 0] * dx + DIRS_9[:8, 1] * dy
                a_exp = int(np.argmax(dots))
            if mask[a_exp]:
                eq_list.append(obs102_to_equivariant_8x42(obs_vec))
                mk_list.append(mask)
                ac_list.append(a_exp)
            if dx != 0.0 or dy != 0.0:
                prev_d = (dx, dy)
            obs, _, done, info = env.step(dx, dy, fast_obs=False)
        if info["victory"]:
            return eq_list, mk_list, ac_list
    return [], [], []


# ==============================================================================
# 3. Parallel Evaluation & Training Workers
# ==============================================================================
def _eval_eq_es_job(args: Tuple[np.ndarray, int]) -> Tuple[float, float]:
    flat, gen_seed = args
    pol = EquivariantEsPolicy()
    pol.set_flat_params(flat)
    tot_r, wins = 0.0, 0.0
    # 2 seeds x 5 scenarios = 10 episodes/candidate for low-variance rank ordering!
    for rep in range(2):
        for si, sc in enumerate(BrotatoSimEnv.SCENARIOS):
            env = BrotatoSimEnv(scenario=sc, seed=gen_seed + rep * 503 + si * 37, domain_rand=True)
            obs_vec, mask = env.reset_fast()
            done = False
            while not done:
                a = pol.act(obs_vec, mask)
                (obs_vec, mask), r, done, inf = env.step(float(DIRS_9[a, 0]), float(DIRS_9[a, 1]), fast_obs=True)
                tot_r += r
            wins += float(inf["victory"])
    n = 2 * len(BrotatoSimEnv.SCENARIOS)
    return tot_r / n, wins / n


def _eval_eq_neat_job(args: Tuple[Dict[str, Any], int]) -> Tuple[float, float]:
    gd, gen_seed = args
    g = NeatGenome.from_dict(gd)
    tot_r, wins = 0.0, 0.0
    for rep in range(2):
        for si, sc in enumerate(BrotatoSimEnv.SCENARIOS):
            env = BrotatoSimEnv(scenario=sc, seed=gen_seed + rep * 503 + si * 37, domain_rand=True)
            obs_vec, mask = env.reset_fast()
            done = False
            while not done:
                l9 = np.where(mask, eval_eq_neat_logits9(g, obs_vec), -1e9)
                a = int(np.argmax(l9))
                (obs_vec, mask), r, done, inf = env.step(float(DIRS_9[a, 0]), float(DIRS_9[a, 1]), fast_obs=True)
                tot_r += r
            wins += float(inf["victory"])
    n = 2 * len(BrotatoSimEnv.SCENARIOS)
    return tot_r / n, wins / n


def _eq_ppo_worker(conn, wid: int, base_seed: int) -> None:
    cv2.setNumThreads(1)
    rng = np.random.default_rng(base_seed + wid * 991)
    scens = (
        "w7_egg_slasher",
        "w7_egg_slasher",
        "w10_charger_horde",
        "w12_pursuer_hell",
        "w12_pursuer_hell",
        "w15_boss_pursuer",
        "w20_dual_boss",
    )
    s_idx = wid % len(scens)
    env = BrotatoSimEnv(scenario=scens[s_idx], seed=int(rng.integers(1, 10_000_000)), domain_rand=True)
    obs_vec, mask = env.reset_fast()
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            s_idx = (s_idx + 1) % len(scens)
            obs_vec, mask = env.reset_fast(scenario=scens[s_idx], seed=int(rng.integers(1, 10_000_000)))
            conn.send((obs102_to_equivariant_8x42(obs_vec), mask))
        elif cmd == "step":
            a = int(data)
            (obs_vec, mask), rew, done, info = env.step(float(DIRS_9[a, 0]), float(DIRS_9[a, 1]), fast_obs=True)
            if done:
                s_idx = (s_idx + 1) % len(scens)
                obs_vec, mask = env.reset_fast(scenario=scens[s_idx], seed=int(rng.integers(1, 10_000_000)))
            conn.send((obs102_to_equivariant_8x42(obs_vec), mask, rew, done, info))
        elif cmd == "close":
            conn.close()
            break


def _run_ppo_loop(
    model: EquivariantActorCritic,
    save_path: str,
    label: str,
    total_updates: int,
    lr_init: float = 4.2e-4,
    clip_eps: float = 0.20,
    ent_init: float = 0.012,
    critic_warmup_upds: int = 0,
    seed_offset: int = 8888,
) -> str:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    n_envs, n_steps = 12, 512

    p_conns, c_conns = zip(*[mp.Pipe() for _ in range(n_envs)])
    procs = [mp.Process(target=_eq_ppo_worker, args=(cc, i, seed_offset), daemon=True) for i, cc in enumerate(c_conns)]
    for p in procs:
        p.start()
    for cc in c_conns:
        cc.close()

    for pc in p_conns:
        pc.send(("reset", None))
    init_res = [pc.recv() for pc in p_conns]
    eq_np = np.stack([r[0] for r in init_res], axis=0)
    mask_np = np.stack([r[1] for r in init_res], axis=0)

    opt_actor = torch.optim.Adam(model.actor_parameters(), lr=lr_init, eps=1e-5)
    opt_critic = torch.optim.Adam(model.critic_parameters(), lr=max(5e-4, lr_init), eps=1e-5)

    eq_buf = np.zeros((n_steps, n_envs, 8, EQ_DIM), dtype=np.float32)
    mask_buf = np.zeros((n_steps, n_envs, 9), dtype=bool)
    act_buf = np.zeros((n_steps, n_envs), dtype=np.int64)
    logp_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    rew_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    done_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    val_buf = np.zeros((n_steps, n_envs), dtype=np.float32)

    ep_wins, ep_surv = [], []
    best_wr = -1.0
    if critic_warmup_upds > 0:
        model.export_npz(save_path, extra={"train_win_rate": 0.0})

    for upd in range(1, total_updates + 1):
        frac = 1.0 - (upd - 1.0) / total_updates
        opt_actor.param_groups[0]["lr"] = max(3e-5, lr_init * frac)
        ent_c = 0.002 + ent_init * frac

        for st in range(n_steps):
            eq_buf[st] = eq_np
            mask_buf[st] = mask_np
            with torch.no_grad():
                l9, vt = model.forward_logits_and_val(torch.from_numpy(eq_np), torch.from_numpy(mask_np))
                dist = Categorical(logits=l9)
                at = dist.sample()
                lpt = dist.log_prob(at)
            acts = at.numpy()
            act_buf[st] = acts
            logp_buf[st] = lpt.numpy()
            val_buf[st] = vt.numpy()

            for pc, a in zip(p_conns, acts):
                pc.send(("step", int(a)))
            s_res = [pc.recv() for pc in p_conns]
            eq_np = np.stack([r[0] for r in s_res], axis=0)
            mask_np = np.stack([r[1] for r in s_res], axis=0)
            rews = np.array([r[2] for r in s_res], dtype=np.float32)
            dones = np.array([r[3] for r in s_res], dtype=np.float32)
            rew_buf[st] = rews * 0.02
            done_buf[st] = dones
            for df, inf in zip(dones, [r[4] for r in s_res]):
                if df > 0.5:
                    ep_wins.append(float(inf["victory"]))
                    ep_surv.append(float(inf["survived_s"]))

        with torch.no_grad():
            _, nxt_v = model.forward_logits_and_val(torch.from_numpy(eq_np), torch.from_numpy(mask_np))
            next_val = nxt_v.numpy()

        adv_buf = np.zeros_like(rew_buf)
        lg_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(n_steps)):
            nt = 1.0 - done_buf[t]
            nv = next_val if t == n_steps - 1 else val_buf[t + 1]
            lg_gae = (rew_buf[t] + 0.993 * nv * nt - val_buf[t]) + 0.993 * 0.95 * nt * lg_gae
            adv_buf[t] = lg_gae
        ret_buf = adv_buf + val_buf

        b_eq = torch.from_numpy(eq_buf.reshape(-1, 8, EQ_DIM))
        b_mk = torch.from_numpy(mask_buf.reshape(-1, 9))
        b_ac = torch.from_numpy(act_buf.reshape(-1))
        b_lp = torch.from_numpy(logp_buf.reshape(-1))
        b_ad = torch.from_numpy(adv_buf.reshape(-1))
        b_rt = torch.from_numpy(ret_buf.reshape(-1))

        bsz = n_steps * n_envs
        idxs = np.arange(bsz)
        warmup_only = upd <= critic_warmup_upds
        for _ in range(4):
            np.random.shuffle(idxs)
            for s0 in range(0, bsz, 512):
                mb = idxs[s0 : s0 + 512]
                l9, nv = model.forward_logits_and_val(b_eq[mb], b_mk[mb])
                vl = 0.5 * ((nv - b_rt[mb]) ** 2).mean()
                if warmup_only:
                    opt_critic.zero_grad()
                    vl.backward()
                    nn.utils.clip_grad_norm_(model.critic_parameters(), 0.5)
                    opt_critic.step()
                else:
                    dist = Categorical(logits=l9)
                    nlp = dist.log_prob(b_ac[mb])
                    ratio = (nlp - b_lp[mb]).exp()
                    ma = (b_ad[mb] - b_ad[mb].mean()) / (b_ad[mb].std() + 1e-8)
                    pgl = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)).mean()
                    loss = pgl - ent_c * dist.entropy().mean() + 0.5 * vl
                    opt_actor.zero_grad()
                    opt_critic.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt_actor.step()
                    opt_critic.step()

        r_wr = float(np.mean(ep_wins[-100:])) if len(ep_wins) >= 20 else 0.0
        r_sv = float(np.mean(ep_surv[-100:])) if len(ep_surv) >= 20 else 0.0
        if len(ep_wins) >= 30 and r_wr >= best_wr:
            best_wr = r_wr
            model.export_npz(save_path, extra={"train_win_rate": r_wr})
        if upd % 20 == 0 or upd == 1 or upd == total_updates:
            el = time.perf_counter() - t0
            print(
                f"  [{label}] upd={upd:3d}/{total_updates} ({el:4.0f}s) | recent_stoch_win={100*r_wr:5.1f}% "
                f"| avg_surv={r_sv:4.1f}s | best_stoch_win={100*max(0.0, best_wr):5.1f}%"
            )

    for pc in p_conns:
        try:
            pc.send(("close", None))
        except Exception:
            pass
    for p in procs:
        p.join(timeout=2.0)
    return save_path


def train_eq_bc_ppo(pool: mp.Pool) -> str:
    save_path = os.path.join(WEIGHTS_DIR, "eq_bc_ppo_best.npz")
    print("\n[1/4] Harvesting Filtered WINNING Demonstrations (60s victories only!) across 12 workers...")
    t0 = time.perf_counter()
    # Oversample w7 & w12 winning runs so Filtered-BC absorbs ONLY the winning 38% trajectories!
    demo_scens = (
        ["w7_egg_slasher"] * 12
        + ["w12_pursuer_hell"] * 12
        + ["w10_charger_horde"] * 6
        + ["w15_boss_pursuer"] * 6
        + ["w20_dual_boss"] * 6
    )
    jobs = [(sc, 300000 + i * 131) for i, sc in enumerate(demo_scens)]
    res = pool.map(_harvest_winning_demo_job, jobs)
    eqs, mks, acs = [], [], []
    win_demos = 0
    for e_l, m_l, a_l in res:
        if e_l:
            win_demos += 1
            eqs.extend(e_l)
            mks.extend(m_l)
            acs.extend(a_l)
    X_eq = torch.from_numpy(np.stack(eqs, axis=0))
    X_mk = torch.from_numpy(np.stack(mks, axis=0))
    Y_ac = torch.tensor(acs, dtype=torch.long)
    print(f"  Harvested {win_demos}/{len(jobs)} pure-victory episodes ({ len(Y_ac):,d} state-action pairs) in {time.perf_counter()-t0:.1f}s!")

    model = EquivariantActorCritic(EQ_DIM)
    # Re-scale output layer gain slightly larger for crisp supervised classification + smooth PPO fine-tuning
    nn.init.orthogonal_(model.a_out.weight, gain=0.35)
    opt_bc = torch.optim.Adam(model.actor_parameters(), lr=1.8e-3, weight_decay=1e-4)
    torch.set_num_threads(4)
    n_samples = len(Y_ac)
    idxs = np.arange(n_samples)
    for epoch in range(1, 19):
        np.random.shuffle(idxs)
        tot_loss, correct = 0.0, 0
        for s0 in range(0, n_samples, 256):
            mb = idxs[s0 : s0 + 256]
            l9, _ = model.forward_logits_and_val(X_eq[mb], X_mk[mb])
            # Label-smoothed cross entropy so logits remain calibrated (not +-20) for PPO exploration!
            loss = F.cross_entropy(l9, Y_ac[mb], label_smoothing=0.08)
            opt_bc.zero_grad()
            loss.backward()
            opt_bc.step()
            tot_loss += float(loss.item()) * len(mb)
            correct += int((l9.argmax(dim=-1) == Y_ac[mb]).sum().item())
        if epoch in (1, 9, 18):
            print(f"  [Filtered-BC] epoch={epoch:2d}/18 | loss={tot_loss/n_samples:.3f} | top1_acc={100*correct/n_samples:.1f}%")

    # Save Filtered-BC checkpoint immediately as baseline floor, then fine-tune with Critic-Warmup Equivariant PPO!
    model.export_npz(save_path, extra={"bc_acc": correct / n_samples})
    print("  Fine-tuning Filtered-BC policy with Critic-Warmup Action-Masked Equivariant PPO (100 updates = 614,400 steps)...")
    return _run_ppo_loop(
        model=model,
        save_path=save_path,
        label="Eq-BC+PPO",
        total_updates=100,
        lr_init=1.4e-4,
        clip_eps=0.14,
        ent_init=0.004,
        critic_warmup_upds=10,
        seed_offset=4444,
    )


def train_eq_ppo() -> str:
    print("\n[2/4] Training Pure From-Scratch C_8-Equivariant PPO (140 updates = 860,160 steps)...")
    model = EquivariantActorCritic(EQ_DIM)
    return _run_ppo_loop(
        model=model,
        save_path=os.path.join(WEIGHTS_DIR, "eq_ppo_best.npz"),
        label="Eq-PPO",
        total_updates=140,
        lr_init=4.5e-4,
        clip_eps=0.20,
        ent_init=0.012,
        critic_warmup_upds=0,
        seed_offset=8888,
    )


def train_eq_es(pool: mp.Pool, n_gens: int = 26, pop_pairs: int = 18) -> str:
    save_path = os.path.join(WEIGHTS_DIR, "eq_es_best.npz")
    pol = EquivariantEsPolicy()
    es = SeparableEvolutionStrategy(
        num_params=pol.num_params,
        init_mean=pol.flat,
        pop_pairs=pop_pairs,
        sigma_init=0.11,
        lr_mean=0.055,
        lr_sigma=0.018,
    )
    print(f"\n[3/4] Training Pure C_8-Equivariant Sep-CMA-ES ({2*pop_pairs} cands x {n_gens} gens x 10 eps, {pol.num_params} params)...")
    t0 = time.perf_counter()
    best_fit = -1e9
    best_flat = es.mean.copy()
    for gen in range(1, n_gens + 1):
        cands, eps = es.ask()
        gseed = 90000 + gen * 223
        res = pool.map(_eval_eq_es_job, [(cands[i], gseed) for i in range(len(cands))])
        fits = np.array([r[0] for r in res], dtype=np.float32)
        wins = np.array([r[1] for r in res], dtype=np.float32)
        es.tell(eps, fits)
        m_fit, m_win = _eval_eq_es_job((es.mean, gseed))
        top_i = int(np.argmax(fits))
        if m_fit >= best_fit:
            best_fit = m_fit
            best_flat = es.mean.copy()
        elif float(fits[top_i]) > best_fit + 15.0:
            best_fit = float(fits[top_i])
            best_flat = cands[top_i].copy()
        if gen % 5 == 0 or gen == 1 or gen == n_gens:
            print(
                f"  [Eq-CMA-ES] gen={gen:2d}/{n_gens} ({time.perf_counter()-t0:4.0f}s) | mean_win={100*m_win:5.1f}% "
                f"| top_cand_win={100*wins[top_i]:5.1f}% | mean_fit={m_fit:6.1f} | sigma={es.sigma.mean():.3f}"
            )
    pol.set_flat_params(best_flat)
    pol.save_npz(save_path, extra={"best_fit": best_fit})
    return save_path


def train_eq_neat(pool: mp.Pool, n_gens: int = 24, pop_size: int = 36) -> str:
    save_path = os.path.join(WEIGHTS_DIR, "eq_neat_best.json")
    pop = EquivariantNeatPopulation(pop_size=pop_size, seed=2718)
    print(f"\n[4/4] Training Pure C_8-Equivariant Speciated NEAT ({pop_size} genomes x {n_gens} gens x 10 eps, 48->DAG->1)...")
    t0 = time.perf_counter()
    champ = None
    best_fit = -1e9
    for gen in range(1, n_gens + 1):
        gseed = 130000 + gen * 251
        res = pool.map(_eval_eq_neat_job, [(g.to_dict(), gseed) for g in pop.genomes])
        wins = []
        for g, (fit, wr) in zip(pop.genomes, res):
            g.fitness = float(fit)
            wins.append(wr)
        g_best = pop.evolve_next_generation(compat_thresh=0.85)
        if g_best.fitness >= best_fit:
            best_fit = g_best.fitness
            champ = g_best
        if gen % 4 == 0 or gen == 1 or gen == n_gens:
            nh = len(g_best.hidden_nodes)
            nc = sum(1 for c in g_best.conns.values() if c[3])
            print(
                f"  [Eq-NEAT] gen={gen:2d}/{n_gens} ({time.perf_counter()-t0:4.0f}s) | species={len(pop.species_reps):2d} "
                f"| top_win={100*max(wins):5.1f}% | best_fit={g_best.fitness:6.1f} | topo=({nh} hid, {nc} syn)"
            )
    assert champ is not None
    d_out = champ.to_dict()
    d_out["type"] = "eq_neat"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(d_out, f)
    return save_path


# ==============================================================================
# 4. Held-Out 80-Seed Full-OpenCV-EDT Tournament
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
    print("  ROUND-2 C_8-EQUIVARIANT HELD-OUT TOURNAMENT ON FULL OPENCV 320x200 EDT (80 seeds)")
    print("=======================================================================================")

    base_agents = ["handwritten_v33", "eq_neat", "eq_es", "eq_ppo", "eq_bc_ppo"]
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

    neural_tags = ("eq_bc_ppo", "eq_ppo", "eq_es", "eq_neat")
    best_single = max(neural_tags, key=lambda k: (win_rates[k], summary[k]["avg_survived_s"]))
    meta_path = os.path.join(WEIGHTS_DIR, "champion_meta.json")
    prov_meta = {
        "champion": best_single,
        "deploy_mode": best_single,
        "win_rates": {k: win_rates[k] for k in neural_tags},
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(prov_meta, f, indent=2)

    ens_jobs = [
        ("eq_ensemble", scen, 5000 + si * 100 + ep)
        for si, scen in enumerate(BrotatoSimEnv.SCENARIOS)
        for ep in range(eps_per_scen)
    ]
    ens_res = pool.map(_eval_heldout_full_edt, ens_jobs)
    wr_ens = float(np.mean([r["victory"] for r in ens_res]))
    summary["eq_ensemble"] = {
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

    deploy_mode = "eq_ensemble" if wr_ens > win_rates[best_single] + 0.005 else best_single
    final_meta = {
        "champion": best_single,
        "deploy_mode": deploy_mode,
        "win_rates": {k: round(win_rates[k], 4) for k in neural_tags},
        "eq_ensemble_win_rate": round(wr_ens, 4),
        "baseline_v33_win_rate": round(win_rates["handwritten_v33"], 4),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(final_meta, f, indent=2)
    with open(os.path.join(WEIGHTS_DIR, "eq_arena_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for ag in ["handwritten_v33", "eq_neat", "eq_es", "eq_ppo", "eq_bc_ppo", "eq_ensemble"]:
        s = summary[ag]
        sc_str = " | ".join(f"{sc.split('_')[0]}:{100*v:3.0f}%" for sc, v in s["by_scenario"].items())
        print(
            f"  {ag:16s} | WIN={100*s['overall_win_rate']:5.1f}% | surv={s['avg_survived_s']:5.1f}s "
            f"| coins={s['avg_coins']:4.1f} | flips/s={s['avg_flip_rate']:.2f} || {sc_str}"
        )
    print(f"\n  >>> DEPLOYED EQUIVARIANT CHAMPION: `{deploy_mode}` (saved to {meta_path})")
    return summary


def main() -> None:
    # Quick 1-second equivalence sanity check for v2 142-dim + (8, 48) features!
    env0 = BrotatoSimEnv(scenario="w12_pursuer_hell", seed=42, domain_rand=False)
    od = env0.get_percept()
    ve, me = extract_features_and_mask(od, od["sim_pursuers"], env0.last_dir, env0.speed_g, env0.weapon_range_g)
    vf, mf = env0.get_fast_obs_and_mask()
    eq = obs102_to_equivariant_8x42(vf)
    cs = float(np.dot(ve, vf) / (np.linalg.norm(ve) * np.linalg.norm(vf) + 1e-8))
    print(f"[SANITY v2] obs={vf.shape} eq={eq.shape} cosine_sim={cs:.4f} mask_match={100*np.mean(me==mf):.1f}%")
    assert vf.shape == (OBS_DIM,) and eq.shape == (8, EQ_DIM) and cs > 0.995

    t_all = time.perf_counter()
    with mp.Pool(processes=12, initializer=_init_worker) as pool:
        train_eq_bc_ppo(pool)
    train_eq_ppo()
    with mp.Pool(processes=12, initializer=_init_worker) as pool:
        train_eq_es(pool, n_gens=26, pop_pairs=18)
        train_eq_neat(pool, n_gens=24, pop_size=36)
        run_heldout_tournament(pool, eps_per_scen=16)
    print(f"\n[DONE] Round-2 C_8-Equivariant Arena completed in {(time.perf_counter()-t_all)/60.0:.2f} min!")


if __name__ == "__main__":
    main()
