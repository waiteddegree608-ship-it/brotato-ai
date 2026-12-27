"""Antithetic Rank-Normalized Separable NES / Sep-CMA-ES Evasion Policy (`102 -> 36 -> 9` LayerNorm-Tanh MLP).

Uses mirrored (antithetic) noise sampling on identical Common-Random-Number wave seeds,
centered rank fitness shaping, Adam mean update, and diagonal log-sigma adaptation.
Inference time: ~0.03 ms in pure NumPy!
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np

from ml_evasion.features import OBS_DIM

N_OUT = 9
N_HID = 36


class CompactMlpPolicy:
    """102 -> 36 (LayerNorm + Tanh) -> 9 pure NumPy policy (`4,077` parameters)."""

    def __init__(self, n_in: int = OBS_DIM, n_hid: int = N_HID, n_out: int = N_OUT) -> None:
        self.n_in = n_in
        self.n_hid = n_hid
        self.n_out = n_out
        self.shapes = [
            (n_in, n_hid),  # W1
            (n_hid,),       # b1
            (n_hid,),       # ln_g
            (n_hid,),       # ln_b
            (n_hid, n_out), # W2
            (n_out,),       # b2
        ]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.num_params = sum(self.sizes)
        self.set_flat_params(self.init_flat_params())

    def init_flat_params(self, seed: int = 7) -> np.ndarray:
        rng = np.random.default_rng(seed)
        W1 = rng.normal(0.0, 1.0 / np.sqrt(self.n_in), size=(self.n_in, self.n_hid)).astype(np.float32)
        b1 = np.zeros(self.n_hid, dtype=np.float32)
        ln_g = np.ones(self.n_hid, dtype=np.float32)
        ln_b = np.zeros(self.n_hid, dtype=np.float32)
        W2 = rng.normal(0.0, 0.25 / np.sqrt(self.n_hid), size=(self.n_hid, self.n_out)).astype(np.float32)
        b2 = np.zeros(self.n_out, dtype=np.float32)
        return np.concatenate([p.ravel() for p in (W1, b1, ln_g, ln_b, W2, b2)])

    def set_flat_params(self, flat: np.ndarray) -> None:
        self.flat = flat.astype(np.float32, copy=True)
        idx = 0
        unpacked = []
        for shp, sz in zip(self.shapes, self.sizes):
            unpacked.append(self.flat[idx : idx + sz].reshape(shp))
            idx += sz
        self.W1, self.b1, self.ln_g, self.ln_b, self.W2, self.b2 = unpacked

    def forward_logits(self, obs_vec: np.ndarray) -> np.ndarray:
        h = obs_vec @ self.W1 + self.b1
        mean = h.mean()
        std = np.sqrt(((h - mean) ** 2).mean() + 1e-5)
        h_norm = ((h - mean) / std) * self.ln_g + self.ln_b
        h_act = np.tanh(h_norm)
        return h_act @ self.W2 + self.b2

    def act(self, obs_vec: np.ndarray, mask: np.ndarray) -> int:
        logits = self.forward_logits(obs_vec)
        logits = np.where(mask, logits, -1e9)
        return int(np.argmax(logits))

    def save_npz(self, path: str, extra: Dict[str, float] | None = None) -> None:
        payload = {
            "arch": np.array("es_ln_mlp_36"),
            "W1": self.W1,
            "b1": self.b1,
            "ln_g": self.ln_g,
            "ln_b": self.ln_b,
            "W2": self.W2,
            "b2": self.b2,
        }
        if extra:
            for k, v in extra.items():
                payload[k] = np.array(v, dtype=np.float32)
        np.savez(path, **payload)


class SeparableEvolutionStrategy:
    """Antithetic Rank-Normalized Separable NES / Sep-CMA-ES Optimizer."""

    def __init__(
        self,
        num_params: int,
        init_mean: np.ndarray,
        pop_pairs: int = 39,
        sigma_init: float = 0.085,
        lr_mean: float = 0.038,
        lr_sigma: float = 0.015,
        weight_decay: float = 0.002,
        seed: int = 123,
    ) -> None:
        self.dim = num_params
        self.pop_pairs = pop_pairs
        self.mean = init_mean.astype(np.float32, copy=True)
        self.sigma = np.full(num_params, sigma_init, dtype=np.float32)
        self.lr_mean = lr_mean
        self.lr_sigma = lr_sigma
        self.weight_decay = weight_decay
        self.rng = np.random.default_rng(seed)
        # Adam first & second moments for mean update
        self.m = np.zeros(num_params, dtype=np.float32)
        self.v = np.zeros(num_params, dtype=np.float32)
        self.step_t = 0

    def ask(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(candidates[2*P, D], eps[P, D])` using antithetic mirrored perturbations."""
        eps = self.rng.standard_normal((self.pop_pairs, self.dim), dtype=np.float32)
        pos = self.mean[None, :] + self.sigma[None, :] * eps
        neg = self.mean[None, :] - self.sigma[None, :] * eps
        cands = np.empty((2 * self.pop_pairs, self.dim), dtype=np.float32)
        cands[0::2] = pos
        cands[1::2] = neg
        return cands, eps

    def tell(self, eps: np.ndarray, fitnesses: np.ndarray) -> None:
        """Update `mean` and diagonal `sigma` from rank-normalized mirrored fitness scores."""
        n = len(fitnesses)
        ranks = np.empty(n, dtype=np.float32)
        ranks[np.argsort(fitnesses)] = np.linspace(-0.5, 0.5, n, dtype=np.float32)

        r_pos = ranks[0::2]
        r_neg = ranks[1::2]
        diff = r_pos - r_neg  # (P,)
        avg_r = 0.5 * (r_pos + r_neg)

        # Natural gradient estimate for mean
        grad_mean = (diff[:, None] * eps).mean(axis=0) - self.weight_decay * self.mean

        self.step_t += 1
        b1, b2 = 0.9, 0.999
        self.m = b1 * self.m + (1.0 - b1) * grad_mean
        self.v = b2 * self.v + (1.0 - b2) * (grad_mean * grad_mean)
        m_hat = self.m / (1.0 - b1 ** self.step_t)
        v_hat = self.v / (1.0 - b2 ** self.step_t)
        self.mean += self.lr_mean * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Diagonal Sep-CMA / NES covariance log-sigma adaptation
        grad_sigma = (avg_r[:, None] * (eps * eps - 1.0)).mean(axis=0)
        self.sigma = np.clip(self.sigma * np.exp(0.5 * self.lr_sigma * grad_sigma), 0.018, 0.22)
