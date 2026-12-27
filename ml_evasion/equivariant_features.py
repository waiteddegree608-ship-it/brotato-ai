"""C_8 Rotationally-Equivariant Multi-Band + Spacetime Sensor Representation `(8, 48)` (v2).

Transforms the 142-dim multi-band `obs_vec` into `(8, 48)` action-centric local-frame features:
  - 5 angular sectors x 5 clearance bands (`wall`, `step_mob 9..18g`, `mid_mob 22..45g`, `far_open 50..108g`, `step_haz 9..22g`) = 25
  - 3 angular sectors for `mid_haz 27..63g` + 3 angular sectors for `ray_goal` = 6 (subtotal = 31)
  - 3 directional spacetime clearance features (`dyn_clr[a]`, `0.5*(dyn_clr[a-1]+dyn_clr[a+1])`, `dyn_clr[a] - dyn_clr.mean()`) = 3
  - 10 local-frame projected vectors (`c_fwd`, `c_tan`, `c_abs_tan`, `m_fwd`, `m_tan`, `fr_fwd`, `t1_pf`, `t1_pt`, `t1_vf`, `t1_vt`) = 10
  - 4 arena & player scalars (`min_wall`, `corner_prox`, `hp_norm`, `pressure_norm`) = 4
  TOTAL = `48` rotationally-equivariant features per compass action!
"""
from __future__ import annotations
import numpy as np
from ml_evasion.features import DIRS_9

_ROT_IDX_8x16 = (2 * np.arange(8)[:, None] + np.arange(16)[None, :]) % 16
_LEFT8 = (np.arange(8) - 1) % 8
_RIGHT8 = (np.arange(8) + 1) % 8
_U_8x2 = DIRS_9[:8].astype(np.float32)
_N_8x2 = np.stack([-_U_8x2[:, 1], _U_8x2[:, 0]], axis=1).astype(np.float32)

EQ_DIM = 48


def _sector5(r8x16: np.ndarray, use_min: bool = True) -> np.ndarray:
    c0 = r8x16[:, 0:1]
    if use_min:
        s_r = np.minimum(r8x16[:, 1], r8x16[:, 2])[:, None]
        s_l = np.minimum(r8x16[:, 15], r8x16[:, 14])[:, None]
        f_r = r8x16[:, 3:6].min(axis=1, keepdims=True)
        f_l = r8x16[:, 11:14].min(axis=1, keepdims=True)
    else:
        s_r = 0.5 * (r8x16[:, 1] + r8x16[:, 2])[:, None]
        s_l = 0.5 * (r8x16[:, 15] + r8x16[:, 14])[:, None]
        f_r = r8x16[:, 3:6].mean(axis=1, keepdims=True)
        f_l = r8x16[:, 11:14].mean(axis=1, keepdims=True)
    return np.concatenate([c0, s_r, s_l, f_r, f_l], axis=1)


def obs102_to_equivariant_8x42(obs_vec: np.ndarray) -> np.ndarray:
    """Transform 142-dim multi-band `obs_vec` into `(8, 48)` equivariant directional features (name kept for API compat)."""
    wall16 = obs_vec[0:16][_ROT_IDX_8x16]
    smob16 = obs_vec[16:32][_ROT_IDX_8x16]
    mmob16 = obs_vec[32:48][_ROT_IDX_8x16]
    fopn16 = obs_vec[48:64][_ROT_IDX_8x16]
    shaz16 = obs_vec[64:80][_ROT_IDX_8x16]
    mhaz16 = obs_vec[80:96][_ROT_IDX_8x16]
    goal16 = obs_vec[96:112][_ROT_IDX_8x16]
    dyn8 = obs_vec[112:120]
    g = obs_vec[120:142]

    sec_wall = _sector5(wall16, use_min=True)   # (8, 5)
    sec_smob = _sector5(smob16, use_min=True)   # (8, 5)
    sec_mmob = _sector5(mmob16, use_min=True)   # (8, 5)
    sec_fopn = _sector5(fopn16, use_min=False)  # (8, 5)
    sec_shaz = _sector5(shaz16, use_min=True)   # (8, 5)
    sec_mhaz = np.concatenate(
        [
            mhaz16[:, 0:1],
            np.minimum(mhaz16[:, 1], mhaz16[:, 2])[:, None],
            np.minimum(mhaz16[:, 15], mhaz16[:, 14])[:, None],
        ],
        axis=1,
    )  # (8, 3)
    sec_goal = np.concatenate(
        [
            goal16[:, 0:1],
            0.5 * (goal16[:, 1:2] + goal16[:, 15:16]),
            goal16[:, 6:11].mean(axis=1, keepdims=True),
        ],
        axis=1,
    )  # (8, 3) -> 31 ray features

    dyn_feats = np.stack(
        [
            dyn8,
            0.5 * (dyn8[_LEFT8] + dyn8[_RIGHT8]),
            dyn8 - float(dyn8.mean()),
        ],
        axis=1,
    )  # (8, 3) -> 34 subtotal

    rel_c = g[4:6]
    last_d = g[6:8]
    fruit_v = g[11:13]
    t1_p, t1_v = g[14:16], g[16:18]

    proj_feats = np.stack(
        [
            _U_8x2 @ rel_c,
            _N_8x2 @ rel_c,
            np.abs(_N_8x2 @ rel_c),
            _U_8x2 @ last_d,
            np.abs(_N_8x2 @ last_d),
            (_U_8x2 @ fruit_v) * g[13],
            _U_8x2 @ t1_p,
            np.abs(_N_8x2 @ t1_p),
            _U_8x2 @ t1_v,
            np.abs(_N_8x2 @ t1_v),
        ],
        axis=1,
    )  # (8, 10) -> 44 subtotal

    walls_sorted = np.sort(g[0:4])
    scalars = np.broadcast_to(
        np.array([float(walls_sorted[0]), float(walls_sorted[1]), float(g[8]), float(g[9])], dtype=np.float32)[None, :],
        (8, 4),
    )  # (8, 4) -> 48 total!

    return np.concatenate(
        [sec_wall, sec_smob, sec_mmob, sec_fopn, sec_shaz, sec_mhaz, sec_goal, dyn_feats, proj_feats, scalars],
        axis=1,
    ).astype(np.float32)
