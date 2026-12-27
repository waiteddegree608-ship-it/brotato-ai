"""Unified Zero-Overhead Live Neural Evasion Brain (`< 0.15ms` per frame in pure NumPy).

Supports loading:
  - Speciated NEAT DAG genomes (`neat_best.json`)
  - Sep-CMA-ES / NES LayerNorm-MLP checkpoints (`es_best.npz`)
  - Action-Masked PPO MLP checkpoints (`ppo_best.npz`)
  - Rank-weighted Logit Ensemble of top neural checkpoints!
"""
from __future__ import annotations
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ml_evasion.equivariant_features import obs102_to_equivariant_8x42
from ml_evasion.features import DIRS_9, extract_features_and_mask
from ml_evasion.neat_agent import NeatGenome

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


class LoadedModelWrapper:
    def __init__(self, kind: str, model: Any, weight: float = 1.0) -> None:
        self.kind = kind
        self.model = model
        self.weight = weight

    def logits(self, obs_vec: np.ndarray) -> np.ndarray:
        if self.kind == "neat":
            raw = self.model.forward_logits(obs_vec)
        elif self.kind == "es":
            W1, b1, ln_g, ln_b, W2, b2 = self.model
            h = obs_vec @ W1 + b1
            m = h.mean()
            s = np.sqrt(((h - m) ** 2).mean() + 1e-5)
            raw = np.tanh(((h - m) / s) * ln_g + ln_b) @ W2 + b2
        elif self.kind == "ppo":
            W1, b1, W2, b2, W3, b3 = self.model
            h1 = np.tanh(obs_vec @ W1 + b1)
            h2 = np.tanh(h1 @ W2 + b2)
            raw = h2 @ W3 + b3
        elif self.kind == "eq_es":
            W1, b1, lg, lb, W2, b2, stop_b = self.model
            eq = obs102_to_equivariant_8x42(obs_vec)
            h = eq @ W1 + b1
            m = h.mean(axis=1, keepdims=True)
            s = np.sqrt(((h - m) ** 2).mean(axis=1, keepdims=True) + 1e-5)
            l8 = (np.tanh(((h - m) / s) * lg + lb) @ W2 + b2).ravel()
            raw = np.concatenate([l8, stop_b.ravel()])
        elif self.kind == "eq_ppo":
            W1, b1, W2, b2, W3, b3, Ws, bs = self.model
            eq = obs102_to_equivariant_8x42(obs_vec)
            ha = np.tanh(np.tanh(eq @ W1 + b1) @ W2 + b2)  # (8, 32)
            l8 = (ha @ W3 + b3).ravel()
            ls = (ha.mean(axis=0) @ Ws + bs).ravel()
            raw = np.concatenate([l8, ls])
        elif self.kind == "eq_neat":
            g = self.model
            if g._compiled is None:
                g.compile_dag()
            eq = obs102_to_equivariant_8x42(obs_vec)
            acts = np.zeros((8, g._max_node_id), dtype=np.float32)
            acts[:, : g.n_in] = eq
            for hid, hbias in g.hidden_nodes.items():
                acts[:, hid] = hbias
            out_id = g.n_in
            acts[:, out_id] = g.out_bias[0]
            n_l = len(g._compiled)
            for li, (srcs, dsts, ws) in enumerate(g._compiled):
                np.add.at(acts.T, dsts, (acts[:, srcs] * ws[None, :]).T)
                if li < n_l - 1:
                    uh = np.unique(dsts)
                    acts[:, uh] = np.tanh(acts[:, uh])
            l8 = acts[:, out_id]
            raw = np.concatenate([l8, np.array([float(l8.mean() - 0.35)], dtype=np.float32)])
        else:
            raise ValueError(f"Unknown model kind: {self.kind}")
        # Z-normalize logits across unmasked actions later so ensemble weights combine cleanly
        std = float(np.std(raw))
        if std > 1e-5:
            raw = (raw - float(np.mean(raw))) / std
        return raw


class NeuralEvasionBrain:
    """Drop-in neural combat controller operating on `CarbonVision.analyze_640()` percepts."""

    def __init__(self, weights_dir: str = WEIGHTS_DIR, mode: str = "champion") -> None:
        self.weights_dir = weights_dir
        self.mode = mode
        self.models: List[LoadedModelWrapper] = []
        self.active_name = "unloaded"
        self._flip_lock_dir: Tuple[float, float] = (0.0, 0.0)
        self._flip_lock_idx: int = -1
        self._flip_lock_steps: int = 0
        self._since_last_flip: int = 99
        self._prev_flip_from_dir: Tuple[float, float] = (0.0, 0.0)
        self.reload(mode=mode)

    def reset_episode(self) -> None:
        self._flip_lock_dir = (0.0, 0.0)
        self._flip_lock_idx = -1
        self._flip_lock_steps = 0
        self._since_last_flip = 99
        self._prev_flip_from_dir = (0.0, 0.0)

    def reload(self, mode: Optional[str] = None) -> bool:
        if mode is not None:
            self.mode = mode
        self.models.clear()
        meta_path = os.path.join(self.weights_dir, "champion_meta.json")
        target = self.mode
        weights_map = {"ppo": 1.0, "es": 1.0, "neat": 1.0}
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if target == "champion":
                target = meta.get("deploy_mode", meta.get("champion", "ppo"))
            for k_m in ("eq_bc_ppo", "eq_ppo", "eq_es", "eq_neat", "ppo", "es", "neat"):
                if k_m in meta.get("win_rates", {}):
                    weights_map[k_m] = max(0.05, float(meta["win_rates"][k_m]))

        def _load_single(tag: str, w: float = 1.0) -> Optional[LoadedModelWrapper]:
            if tag == "neat":
                p = os.path.join(self.weights_dir, "neat_best.json")
                if os.path.isfile(p):
                    with open(p, "r", encoding="utf-8") as f:
                        return LoadedModelWrapper("neat", NeatGenome.from_dict(json.load(f)), w)
            elif tag == "es":
                p = os.path.join(self.weights_dir, "es_best.npz")
                if os.path.isfile(p):
                    d = np.load(p)
                    return LoadedModelWrapper("es", (d["W1"], d["b1"], d["ln_g"], d["ln_b"], d["W2"], d["b2"]), w)
            elif tag == "ppo":
                p = os.path.join(self.weights_dir, "ppo_best.npz")
                if os.path.isfile(p):
                    d = np.load(p)
                    return LoadedModelWrapper("ppo", (d["W1"], d["b1"], d["W2"], d["b2"], d["W3"], d["b3"]), w)
            elif tag == "eq_neat":
                p = os.path.join(self.weights_dir, "eq_neat_best.json")
                if os.path.isfile(p):
                    with open(p, "r", encoding="utf-8") as f:
                        return LoadedModelWrapper("eq_neat", NeatGenome.from_dict(json.load(f)), w)
            elif tag == "eq_es":
                p = os.path.join(self.weights_dir, "eq_es_best.npz")
                if os.path.isfile(p):
                    d = np.load(p)
                    return LoadedModelWrapper("eq_es", (d["W1"], d["b1"], d["lg"], d["lb"], d["W2"], d["b2"], d["stop_b"]), w)
            elif tag in ("eq_ppo", "eq_bc_ppo"):
                fname = "eq_bc_ppo_best.npz" if tag == "eq_bc_ppo" else "eq_ppo_best.npz"
                p = os.path.join(self.weights_dir, fname)
                if os.path.isfile(p):
                    d = np.load(p)
                    return LoadedModelWrapper("eq_ppo", (d["W1"], d["b1"], d["W2"], d["b2"], d["W3"], d["b3"], d["Ws"], d["bs"]), w)
            return None

        if target == "v2_v3_es":
            for fname, wt in (("eq_es_v2.npz", 0.55), ("eq_es_v3.npz", 0.45)):
                p = os.path.join(self.weights_dir, fname)
                if os.path.isfile(p):
                    d = np.load(p)
                    self.models.append(LoadedModelWrapper("eq_es", (d["W1"], d["b1"], d["lg"], d["lb"], d["W2"], d["b2"], d["stop_b"]), wt))
            self.active_name = "ml_eq_es_duo"
        elif target == "v2_v3_ppo":
            for fname, wt in (("eq_es_v2.npz", 0.45), ("eq_es_v3.npz", 0.35)):
                p = os.path.join(self.weights_dir, fname)
                if os.path.isfile(p):
                    d = np.load(p)
                    self.models.append(LoadedModelWrapper("eq_es", (d["W1"], d["b1"], d["lg"], d["lb"], d["W2"], d["b2"], d["stop_b"]), wt))
            mp_p = _load_single("eq_ppo", 0.25)
            if mp_p is not None:
                self.models.append(mp_p)
            self.active_name = "ml_eq_trio"
        elif target == "eq_ensemble":
            for tag in ("eq_bc_ppo", "eq_ppo", "eq_es", "eq_neat"):
                if weights_map.get(tag, 0.0) >= 0.45:
                    m = _load_single(tag, weights_map.get(tag, 1.0))
                    if m is not None:
                        self.models.append(m)
            if not self.models:
                for tag in ("eq_bc_ppo", "eq_ppo", "eq_es", "eq_neat"):
                    m = _load_single(tag, 1.0)
                    if m is not None:
                        self.models.append(m)
            self.active_name = "ml_eq_ensemble(" + "+".join(m.kind for m in self.models) + ")"
        elif target == "ensemble":
            for tag in ("ppo", "es", "neat"):
                m = _load_single(tag, weights_map.get(tag, 1.0))
                if m is not None:
                    self.models.append(m)
            self.active_name = "ml_ensemble(" + "+".join(m.kind for m in self.models) + ")"
        else:
            m = _load_single(target, 1.0)
            if m is not None:
                self.models.append(m)
                self.active_name = f"ml_{target}"
            else:
                for fallback in ("ppo", "es", "neat"):
                    mf = _load_single(fallback, 1.0)
                    if mf is not None:
                        self.models.append(mf)
                        self.active_name = f"ml_{fallback}"
                        break
        return len(self.models) > 0

    @property
    def ready(self) -> bool:
        return len(self.models) > 0

    def act_from_obs(
        self,
        obs_vec: np.ndarray,
        mask: np.ndarray,
        prev_dir: Tuple[float, float] = (0.0, 0.0),
        tight_non_pursuer_crowd: bool = False,
    ) -> int:
        comb = np.zeros(9, dtype=np.float32)
        for m in self.models:
            comb += m.logits(obs_vec) * m.weight
        # Keep 100% identical razor-sharp 0.08 agility on single dodges & Wave-7 Egg retreats (`w7: 94%+`),
        # and ONLY engage an 8-step commitment lock once >=2 rapid 180-deg reversals within <=6 frames confirm
        # a true 0-velocity T-junction Buridan's-Ass ping-pong oscillation (`Iter61_W11` 7x `-1 <-> +1` freeze fix!):
        if prev_dir[0] != 0.0 or prev_dir[1] != 0.0:
            h_w = 0.15 if tight_non_pursuer_crowd else 0.08
            comb[:8] += (DIRS_9[:8, 0] * prev_dir[0] + DIRS_9[:8, 1] * prev_dir[1]) * h_w
        # Immediate hazard release (`Iter68_W15` fix): NEVER hold a flip-lock into a masked-out or collapsing monster/hazard lane!
        if self._flip_lock_steps > 0 and 0 <= self._flip_lock_idx < 8:
            ki = self._flip_lock_idx
            if (
                (not mask[ki])
                or float(obs_vec[16 + ki * 2]) < -0.50
                or float(obs_vec[64 + ki * 2]) < -0.45
            ):
                self._flip_lock_steps = 0
        if self._flip_lock_steps > 0 and (self._flip_lock_dir[0] != 0.0 or self._flip_lock_dir[1] != 0.0):
            ldot8 = DIRS_9[:8, 0] * self._flip_lock_dir[0] + DIRS_9[:8, 1] * self._flip_lock_dir[1]
            comb[:8] -= np.maximum(0.0, -ldot8 - 0.45) * (1.15 / 0.55)
        comb = np.where(mask, comb, -1e9)
        a = int(np.argmax(comb))
        dx_a, dy_a = float(DIRS_9[a, 0]), float(DIRS_9[a, 1])
        if self._flip_lock_steps > 0:
            self._flip_lock_steps -= 1
        self._since_last_flip = min(99, self._since_last_flip + 1)
        if (
            (prev_dir[0] != 0.0 or prev_dir[1] != 0.0)
            and (dx_a != 0.0 or dy_a != 0.0)
            and (dx_a * prev_dir[0] + dy_a * prev_dir[1]) < -0.55
        ):
            # True A -> B -> A ping-pong check (`dot(dx_a, _prev_flip_from_dir) >= 0.55`) + open corridor check:
            # Prevents wall-deflection sequences (`W -> E -> SW` at Top Wall in Iter68_W15!) from locking into a horde dive!
            is_true_ping_pong = (
                dx_a * self._prev_flip_from_dir[0] + dy_a * self._prev_flip_from_dir[1]
            ) >= 0.55
            lock_corridor_open = (
                a < 8
                and float(obs_vec[16 + a * 2]) >= -0.44
                and (float(obs_vec[32 + a * 2]) >= -0.76 or float(obs_vec[48 + a * 2]) >= -0.56)
            )
            if (
                self._since_last_flip <= 6
                and self._flip_lock_steps <= 0
                and is_true_ping_pong
                and lock_corridor_open
            ):
                self._flip_lock_dir = (dx_a, dy_a)
                self._flip_lock_idx = a
                self._flip_lock_steps = 8
            self._prev_flip_from_dir = (float(prev_dir[0]), float(prev_dir[1]))
            self._since_last_flip = 0
        return a

    def compute_move(
        self,
        percept: Dict[str, Any],
        pursuers: List[Tuple[float, float, float]],
        last_dir: Tuple[float, float],
        speed_g: float,
        weapon_range_g: float,
        ttk_nearest: float = 0.65,
    ) -> Tuple[float, float, Dict[str, Any]]:
        obs_vec, mask = extract_features_and_mask(
            percept=percept,
            pursuers=pursuers,
            last_dir=last_dir,
            speed_g=speed_g,
            weapon_range_g=weapon_range_g,
            ttk_nearest=ttk_nearest,
        )
        pgx, pgy = percept["player_grid"]
        ix0 = min(319, max(0, int(round(pgx))))
        iy0 = min(199, max(0, int(round(pgy))))
        ed0_now = float(percept["enemy_edt"][iy0, ix0])
        a = self.act_from_obs(
            obs_vec,
            mask,
            prev_dir=last_dir,
            tight_non_pursuer_crowd=(not pursuers and ed0_now < 11.5),
        )
        dx, dy = float(DIRS_9[a, 0]), float(DIRS_9[a, 1])
        dbg = {
            "mode": self.active_name,
            "action_idx": a,
            "safe_actions": int(np.count_nonzero(mask)),
            "ed": round(float(percept["enemy_edt"][iy0, ix0]), 1),
            "bd": round(float(percept["bullet_edt"][iy0, ix0]), 1),
            "pur": len(pursuers),
        }
        return dx, dy, dbg
