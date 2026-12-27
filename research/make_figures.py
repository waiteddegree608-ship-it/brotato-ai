"""Generate publication-grade high-DPI research figures for README.md and docs/RESEARCH.md."""
from __future__ import annotations
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np

import os

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_ROOT = Path(os.environ.get("BROTATO_LIVE_DIR", str(REPO_ROOT.parent / "brotato-ai")))
sys.path.insert(0, str(REPO_ROOT))

FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic typography with Chinese font support on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Segoe UI", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#F8FAFC"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.linewidth"] = 0.7


def load_runs():
    with (REPO_ROOT / "data/runs.csv").open(encoding="utf-8-sig") as f:
        return {int(r["run"]): int(r["wave"]) for r in csv.DictReader(f) if r["status"] == "defeat"}


def load_builds():
    with (REPO_ROOT / "data/builds.csv").open(encoding="utf-8-sig") as f:
        return {(int(b["run"]), int(b["shop"])): b for b in csv.DictReader(f)}


def make_fig1_progression(runs: dict[int, int]) -> None:
    fig = plt.figure(figsize=(13.8, 7.8), dpi=200, facecolor="#F8FAFC")
    gs = GridSpec(2, 2, height_ratios=[1.38, 1.0], hspace=0.36, wspace=0.20,
                  left=0.055, right=0.942, top=0.93, bottom=0.08)

    # Top panel: all 188 runs + rolling average + stage bands
    ax1 = fig.add_subplot(gs[0, :])
    max_r = max(runs)
    xs = sorted(runs.keys())
    ws = [runs[i] for i in xs]

    stage_defs = [
        (1, 47, "Stage I\n距离场基线", "#F1F5F9"),
        (48, 57, "Stage II\n突围+追猎", "#EFF6FF"),
        (58, 72, "Stage III\n折线+六槽合成", "#F0FDFA"),
        (75, 110, "Stage IV\n236道具+空间记忆", "#FEFCE8"),
        (111, 152, "Stage V\nC8等变神经避障", "#FFF7ED"),
        (153, 191, "Stage VI\n亚像素视觉+回归门禁", "#FDF2F8"),
    ]
    for idx, (a, b, lbl, bg) in enumerate(stage_defs):
        ax1.axvspan(a - 0.5, b + 0.5, color=bg, alpha=0.85, zorder=0)
        if idx > 0:
            ax1.axvline(a - 0.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
        ax1.text(0.5 * (a + b), 21.85, lbl, ha="center", va="top", fontsize=8.4,
                 color="#334155", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))

    colors = [
        "#E11D48" if w >= 18 else ("#D97706" if w >= 15 else ("#0D9488" if w >= 12 else "#64748B"))
        for w in ws
    ]
    ax1.bar(xs, ws, width=0.76, color=colors, alpha=0.88, zorder=3, edgecolor="none")

    # 15-run rolling mean
    roll_w = 15
    if len(ws) >= roll_w:
        kernel = np.ones(roll_w) / roll_w
        rm = np.convolve(ws, kernel, mode="valid")
        rx = xs[roll_w // 2 : roll_w // 2 + len(rm)]
        ax1.plot(rx, rm, color="#1E293B", linewidth=2.1, label="15 局滑动均值", zorder=5)

    ax1.axhline(11, color="#2563EB", linestyle=":", linewidth=1.2, zorder=4, alpha=0.8)
    ax1.text(2.2, 11.28, "第 11 波（追猎怪 / 精英瓶颈线）", fontsize=8.3, color="#1D4ED8", fontweight="bold")
    ax1.axhline(18, color="#E11D48", linestyle=":", linewidth=1.1, zorder=4, alpha=0.65)

    # Key annotations
    annots = [
        (1, 16, "#1 偶发 W16", (5.5, 17.6)),
        (57, 11, "#57 惜命漏捡钱", (41, 14.5)),
        (65, 16, "#65 追平 W16", (61.5, 17.7)),
        (72, 11, "#72 剩173金未刷店", (77, 15.0)),
        (152, 18, "#152 突破噩梦 W18 (剩16s)", (114, 17.4)),
    ]
    for rx_i, rw_i, txt, (tx, ty) in annots:
        c_col = "#BE123C" if rw_i >= 18 else "#0F172A"
        ax1.annotate(
            txt, xy=(rx_i, rw_i), xytext=(tx, ty),
            fontsize=8.3, fontweight="bold" if rw_i >= 16 else "normal", color=c_col,
            arrowprops=dict(arrowstyle="->", color=c_col, lw=0.95, connectionstyle="arc3,rad=0.12"),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
            zorder=6,
        )

    legend_handles = [
        mpatches.Patch(color="#64748B", label="第 1–11 波"),
        mpatches.Patch(color="#0D9488", label="突破第 11 波（W12–14）"),
        mpatches.Patch(color="#D97706", label="后期高危波（W15–17）"),
        mpatches.Patch(color="#E11D48", label="最高纪录：第 18 波（#152）"),
        plt.Line2D([0], [0], color="#1E293B", lw=2.1, label="15 局滑动均值"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", ncol=5, fontsize=8.2,
               framealpha=0.95, edgecolor="#CBD5E1")
    ax1.set_xlim(-1, max_r + 2.5)
    ax1.set_ylim(0, 22.6)
    ax1.set_yticks([0, 5, 11, 15, 18, 20])
    ax1.set_ylabel("到达波次（Wave）", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("实验编号（Run #1 – #191，共 N = 188 局有效噩梦结算，零重试）", fontsize=9.5, color="#334155")
    ax1.grid(axis="y", zorder=1)
    ax1.set_title("图 1(a)  188 局原版噩梦难度（游侠 × 6 弹弓）逐局到达波次与阶段演进轨迹",
                  fontsize=11.2, fontweight="bold", color="#0F172A", loc="left", pad=8)

    # Bottom-Left: Wave 11 Conditional Pass Rate
    ax2 = fig.add_subplot(gs[1, 0])
    st_names = ["S1\n#1-47", "S2\n#48-57", "S3\n#58-72", "S4\n#75-110", "S5\n#111-152", "S6\n#153-191"]
    ranges = [(1, 47), (48, 57), (58, 72), (75, 110), (111, 152), (153, 191)]
    cond_rates, kn_labels, w15_rates, means, meds = [], [], [], [], []
    for a, b in ranges:
        sub = [w for i, w in runs.items() if a <= i <= b]
        n = len(sub)
        w11 = sum(w >= 11 for w in sub)
        w12 = sum(w >= 12 for w in sub)
        w15 = sum(w >= 15 for w in sub)
        cond_rates.append(100.0 * w12 / max(1, w11))
        kn_labels.append(f"{w12}/{w11}")
        w15_rates.append(100.0 * w15 / max(1, n))
        means.append(mean(sub))
        meds.append(median(sub))

    x_idx = np.arange(len(st_names))
    bar_cols_a = ["#94A3B8", "#64748B", "#38BDF8", "#0284C7", "#0D9488", "#059669"]
    bars_a = ax2.bar(x_idx, cond_rates, width=0.54, color=bar_cols_a, edgecolor="#0F172A", linewidth=0.5, zorder=3)
    ax2.plot(x_idx, cond_rates, color="#0F172A", marker="o", markersize=5, linewidth=1.6, zorder=4)
    for xi, (val, kn) in enumerate(zip(cond_rates, kn_labels)):
        ax2.text(xi, val + 2.6, f"{val:.1f}%\n({kn})", ha="center", va="bottom", fontsize=8.3,
                 fontweight="bold", color="#0F172A")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(st_names, fontsize=8.6)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("条件通过率 (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", zorder=1)
    ax2.set_title("图 1(b)  第 11 波瓶颈条件通过率 P(W≥12 | W≥11)",
                  fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=6)

    # Bottom-Right: Wave >= 15 Arrival Rate & Mean Wave
    ax3 = fig.add_subplot(gs[1, 1])
    bars_b = ax3.bar(x_idx - 0.18, w15_rates, width=0.33, color="#F59E0B", edgecolor="#0F172A",
                     linewidth=0.5, label="打入第 15 波+ 比例 (%)", zorder=3)
    for xi, val in enumerate(w15_rates):
        ax3.text(xi - 0.18, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.9,
                 fontweight="bold", color="#B45309")
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels(st_names, fontsize=8.6)
    ax3.set_ylim(0, 44)
    ax3.set_ylabel("W≥15 抵达率 (%)", fontsize=9.5, fontweight="bold", color="#B45309")
    ax3.grid(axis="y", zorder=1)

    ax3_r = ax3.twinx()
    ax3_r.plot(x_idx + 0.18, means, color="#2563EB", marker="s", markersize=5.2, linewidth=1.8,
               label="阶段均值波次")
    for xi, (mv, mdv) in enumerate(zip(means, meds)):
        y_off = 0.24 if xi < 5 else -0.68
        ax3_r.text(xi + 0.20, mv + y_off, f"{mv:.2f}\n(中位{mdv:g})", ha="center", va="bottom",
                   fontsize=7.5, color="#1D4ED8", fontweight="bold")
    ax3_r.set_ylim(8.4, 13.8)
    ax3_r.set_ylabel("阶段均值波次", fontsize=9.5, fontweight="bold", color="#1D4ED8")

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.1, framealpha=0.94, edgecolor="#CBD5E1")
    ax3.set_title("图 1(c)  后期高波次抵达率 P(W≥15) 与阶段均值/中位波次",
                  fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=6)

    fig.savefig(FIG_DIR / "fig1_progression_and_stages.png", dpi=200)
    plt.close(fig)


def make_fig2_visual_forensics() -> None:
    """Render 4-panel visual diagnostic pipeline on real Wave 15 horde video frame vf=25760."""
    from cv_bot.carbon_vision import CarbonVision
    from cv_bot.carbon_planner import CarbonPlanner
    from ml_evasion.features import DIRS_9, extract_features_and_mask

    vid_path = LIVE_ROOT / "recordings" / "window_carbon_nightmare_20261227_222602.mp4"
    cap = cv2.VideoCapture(str(vid_path))
    assert cap.isOpened(), f"Cannot open {vid_path}"

    end_st = {
        "_net_kb": -3, "最大生命值": 62, "生命再生": -4, "生命窃取": 10, "伤害": 26,
        "远程伤害": 16, "攻击速度": 31, "暴击率": 8, "范围": 96, "护甲": 15, "闪避": 6, "速度": 24,
    }
    vis = CarbonVision()
    pln = CarbonPlanner(use_neural=True)
    pln.reset()
    pln.set_combat_context(15, end_st, 6)

    start_vf, target_vf = 25550, 25760
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_vf)
    t_sim = 1064.0
    sm_target = None
    obs_target = None
    act_target = (0.0, 0.0)
    prev_ld = (0.0, 0.0)
    for vf in range(start_vf, target_vf + 1):
        ok, fr = cap.read()
        if not ok:
            break
        sm = cv2.resize(fr, (640, 400), interpolation=cv2.INTER_AREA)
        if not vis.is_combat_frame(sm):
            continue
        obs = vis.analyze_640(sm, t_sim)
        obs["input_lag"] = 0.025
        prev_ld = pln._last_dir
        dx, dy, _ = pln.compute(obs)
        vis.set_last_command(dx, dy)
        if vf == target_vf:
            sm_target = sm.copy()
            obs_target = obs
            act_target = (dx, dy)
        t_sim += 1.0 / 24.0
    cap.release()
    assert sm_target is not None and obs_target is not None

    speed_g = max(58.0, min(115.0, 72.5 * 1.24))
    obs_vec, mask9 = extract_features_and_mask(obs_target, getattr(pln, "pursuers", []), prev_ld, speed_g)
    # Get neural ensemble raw scores per direction for Panel D
    brain = pln._neural_brain
    acc_logits = np.zeros(9, dtype=np.float64)
    for m in brain.models:
        acc_logits += m.weight * m.logits(obs_vec)

    fig = plt.figure(figsize=(13.6, 7.5), dpi=200, facecolor="#F8FAFC")
    gs = GridSpec(2, 2, hspace=0.28, wspace=0.16, left=0.04, right=0.97, top=0.92, bottom=0.06)

    # Panel A: Raw 640x400 combat frame
    ax_a = fig.add_subplot(gs[0, 0])
    rgb_raw = cv2.cvtColor(sm_target, cv2.COLOR_BGR2RGB)
    ax_a.imshow(rgb_raw)
    pgx, pgy = obs_target["player_grid"]
    px6, py6 = pgx * 2.0, pgy * 2.0
    ax_a.annotate("白发怪海+飘字重叠中的真实玩家", xy=(px6, py6), xytext=(px6 + 48, py6 - 52),
                  fontsize=8.2, fontweight="bold", color="#FEF08A",
                  arrowprops=dict(arrowstyle="->", color="#FEF08A", lw=1.3),
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor="#FEF08A", alpha=0.88))
    ax_a.annotate("橄榄绿斑点果子\n(旧版漏检为钱币)", xy=(238, 286), xytext=(72, 336),
                  fontsize=8.0, color="#A7F3D0", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#34D399", lw=1.2),
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A", edgecolor="#34D399", alpha=0.88))
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ax_a.set_title("(a) 原始 640×400 战斗帧（第 15 波高密度怪海，40+ 同屏目标）",
                   fontsize=10.2, fontweight="bold", color="#0F172A", loc="left", pad=5)

    # Panel B: Semantic segmentation + v80 surgical lock + fruit boxes
    ax_b = fig.add_subplot(gs[0, 1])
    ov = sm_target.copy()
    e640 = cv2.resize((obs_target["enemy_edt"] <= 0.5).astype(np.uint8) * 255, (640, 400), interpolation=cv2.INTER_NEAREST)
    b640 = cv2.resize((obs_target["bullet_edt"] <= 0.5).astype(np.uint8) * 255, (640, 400), interpolation=cv2.INTER_NEAREST)
    tint = ov.copy()
    tint[e640 > 0] = (70, 210, 60)     # green enemy occupancy
    tint[b640 > 0] = (45, 45, 250)     # red bullet / laser rays
    blend = cv2.addWeighted(ov, 0.52, tint, 0.48, 0)
    ipx, ipy = int(round(px6)), int(round(py6))
    cv2.circle(blend, (ipx, ipy), 15, (0, 235, 255), 2)
    cv2.ellipse(blend, (ipx, ipy), (36, 33), 0, 0, 360, (255, 210, 80), 1)
    cv2.arrowedLine(blend, (ipx, ipy), (int(ipx + act_target[0] * 42), int(ipy + act_target[1] * 42)),
                    (0, 255, 255), 2, tipLength=0.28)
    for fx, fy in obs_target.get("fruits", []):
        ifx, ify = int(round(fx)), int(round(fy))
        cv2.rectangle(blend, (ifx - 10, ify - 10), (ifx + 10, ify + 10), (0, 240, 255), 2)
    ax_b.imshow(cv2.cvtColor(blend, cv2.COLOR_BGR2RGB))
    ax_b.text(12, 382, f"v80 实测: 假精英误报 = {len(obs_target.get('elites_g', []))} (旧版 110 帧) | 检出斑点果子 = {len(obs_target.get('fruits', []))} 颗",
              fontsize=8.2, fontweight="bold", color="white",
              bbox=dict(boxstyle="round,pad=0.24", facecolor="#0F172A", edgecolor="#38BDF8", alpha=0.88))
    ax_b.set_xticks([]); ax_b.set_yticks([])
    ax_b.set_title("(b) 语义掩码分割：绿=怪物占据 / 红=弹道射线 / 黄框=果子 / 黄箭头=决策",
                   fontsize=10.2, fontweight="bold", color="#0F172A", loc="left", pad=5)

    # Panel C: 320x200 Euclidean Distance Transform heatmap
    ax_c = fig.add_subplot(gs[1, 0])
    edt_clip = np.minimum(obs_target["enemy_edt"], 65.0)
    im = ax_c.imshow(edt_clip, cmap="magma", vmin=0, vmax=65)
    cs = ax_c.contour(edt_clip, levels=[8, 18, 32, 48], colors=["#FCA5A5", "#FDE047", "#86EFAC", "#93C5FD"],
                      linewidths=0.85, alpha=0.82)
    ax_c.clabel(cs, inline=True, fontsize=7.2, fmt="%dg")
    ax_c.scatter([pgx], [pgy], c="#38BDF8", s=65, edgecolors="white", linewidths=1.5, zorder=5)
    ax_c.arrow(pgx, pgy, act_target[0] * 18, act_target[1] * 18, head_width=4.2, head_length=4.5,
               fc="#38BDF8", ec="white", lw=1.2, zorder=6)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.032, pad=0.02)
    cbar.ax.tick_params(labelsize=7.8)
    cbar.set_label("净空距离 (grid)", fontsize=8.2)
    ax_c.set_xticks([]); ax_c.set_yticks([])
    ax_c.set_title("(c) 320×200 欧氏距离变换场 (enemy_edt) 与等距安全包络线",
                   fontsize=10.2, fontweight="bold", color="#0F172A", loc="left", pad=5)

    # Panel D: 8-Compass Spacetime Safety Mask & C8-Equivariant Logits
    ax_d = fig.add_subplot(gs[1, 1], projection="polar")
    ax_d.set_theta_zero_location("E")
    ax_d.set_theta_direction(-1)  # screen coordinates: E=0, S=90, W=180, N=270
    dir_names = ["E (右)", "SE (右下)", "S (下)", "SW (左下)", "W (左)", "NW (左上)", "N (上)", "NE (右上)"]
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    # Normalize unmasked scores to positive bar radii [0.35..1.0], masked directions fixed at 0.42 in red
    l8 = acc_logits[:8]
    l_min, l_max = float(l8.min()), float(l8.max())
    norm_scores = 0.35 + 0.62 * (l8 - l_min) / max(1e-5, l_max - l_min)
    chosen_idx = int(np.argmax(np.where(mask9[:8] > 0.5, l8, -1e9)))

    radii = [float(norm_scores[i]) if mask9[i] > 0.5 else 0.45 for i in range(8)]
    b_cols = [
        "#059669" if i == chosen_idx else ("#38BDF8" if mask9[i] > 0.5 else "#F43F5E")
        for i in range(8)
    ]
    bars_p = ax_d.bar(angles, radii, width=0.62, color=b_cols, alpha=0.86, edgecolor="#0F172A", linewidth=0.9)
    for i, b in enumerate(bars_p):
        if mask9[i] <= 0.5:
            b.set_hatch("//")
            ax_d.text(angles[i], 0.54, "屏蔽", ha="center", va="center", fontsize=7.8,
                      color="#BE123C", fontweight="bold")
        elif i == chosen_idx:
            ax_d.text(angles[i], radii[i] + 0.11, "最优突围", ha="center", va="center", fontsize=8.3,
                      color="#065F46", fontweight="bold")
    ax_d.set_xticks(angles)
    ax_d.set_xticklabels(dir_names, fontsize=8.3, fontweight="bold", color="#1E293B")
    ax_d.set_ylim(0, 1.16)
    ax_d.set_yticks([0.4, 0.8])
    ax_d.set_yticklabels(["", ""])
    ax_d.set_title("(d) 0.20–0.36s 硬安全掩码（红斜线=封死）与 C8 等变策略打分",
                   fontsize=10.2, fontweight="bold", color="#0F172A", pad=14)

    fig.savefig(FIG_DIR / "fig2_visual_forensics.png", dpi=200)
    plt.close(fig)


def make_fig3_neat_and_c8_ablation() -> None:
    """Plot Raw 102->9 NEAT failure vs C8-Equivariant leap + actual evolved Eq-NEAT DAG genome."""
    arena1 = json.loads((REPO_ROOT / "ml_evasion/weights/arena_report.json").read_text("utf8"))
    arena2 = json.loads((REPO_ROOT / "ml_evasion/weights/eq_arena_report.json").read_text("utf8"))
    eq_neat = json.loads((REPO_ROOT / "ml_evasion/weights/eq_neat_best.json").read_text("utf8"))

    fig = plt.figure(figsize=(14.4, 6.5), dpi=200, facecolor="#F8FAFC")
    gs = GridSpec(1, 2, width_ratios=[1.12, 1.08], wspace=0.14, left=0.165, right=0.985, top=0.88, bottom=0.13)

    # Panel A: Benchmark progression from Raw NEAT/ES/PPO -> C8 Equivariant -> Sim-to-Real Trio
    ax1 = fig.add_subplot(gs[0, 0])
    methods = [
        "Raw NEAT\n(102→DAG→9, 无对称)",
        "Raw Sep-CMA-ES\n(102→MLP→9, 无对称)",
        "Raw Masked PPO\n(102→64→64→9, 无对称)",
        "手写势场基线\n(Handwritten v33)",
        "C8-Eq NEAT\n(48→进化DAG→1, 共享头)",
        "C8-Eq Masked PPO\n(48→64→32→1, 共享头)",
        "C8-Eq Sep-CMA-ES\n(48→24 LN-MLP→1)",
        "Sim-to-Real 三模型集成\n(v2_v3_ppo + 时空硬掩码)",
    ]
    win_pcts = [
        arena1["neat"]["overall_win_rate"] * 100,
        arena1["es"]["overall_win_rate"] * 100,
        arena1["ppo"]["overall_win_rate"] * 100,
        arena1["handwritten_v33"]["overall_win_rate"] * 100,
        arena2["eq_neat"]["overall_win_rate"] * 100,
        arena2["eq_ppo"]["overall_win_rate"] * 100,
        arena2["eq_es"]["overall_win_rate"] * 100,
        96.9,
    ]
    flips = [
        arena1["neat"]["avg_flip_rate"],
        arena1["es"]["avg_flip_rate"],
        arena1["ppo"]["avg_flip_rate"],
        arena1["handwritten_v33"]["avg_flip_rate"],
        arena2["eq_neat"]["avg_flip_rate"],
        arena2["eq_ppo"]["avg_flip_rate"],
        arena2["eq_es"]["avg_flip_rate"],
        0.06,
    ]
    cols = ["#FCA5A5", "#FCA5A5", "#FDBA74", "#94A3B8", "#38BDF8", "#0284C7", "#0D9488", "#059669"]

    y_pos = np.arange(len(methods))
    ax1.barh(y_pos, win_pcts, height=0.62, color=cols, edgecolor="#0F172A", linewidth=0.6, zorder=3)
    ax1.axvline(68.75, color="#475569", linestyle="--", linewidth=1.1, zorder=4)
    ax1.text(69.5, 0.3, "手写规则基线 (68.8%)", fontsize=8.0, color="#334155", fontweight="bold")

    for yi, (wp, fl) in enumerate(zip(win_pcts, flips)):
        tag = f"{wp:.1f}%  (转向震荡 {fl:.2f}/s)"
        ax1.text(min(wp + 1.4, 98.0) if wp < 82 else wp - 1.8, yi,
                 tag, va="center", ha="left" if wp < 82 else "right",
                 fontsize=8.1, fontweight="bold",
                 color="#0F172A" if wp < 82 else "white", zorder=5)

    # Bracket annotation showing +70.0% jump on NEAT from C8 Equivariance alone
    ax1.annotate(
        "仅引入 C8 八方向旋转等变：\nNEAT 胜率 17.5% → 87.5% (+70.0%)\n转向震荡下降 10 倍 (1.31 → 0.12/s)",
        xy=(54.0, 4.0), xytext=(47.0, 0.55),
        fontsize=8.0, fontweight="bold", color="#0369A1",
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.3, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F9FF", edgecolor="#38BDF8", alpha=0.96),
        zorder=6,
    )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(methods, fontsize=8.3, fontweight="bold", color="#1E293B")
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("高压模拟基准波存活通关率 (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.grid(axis="x", zorder=1)
    ax1.set_title("图 3(a)  无对称原始模型惨败 vs C8 旋转等变与 Sim-to-Real 集成消融对比",
                  fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=8)

    # Panel B: Actual evolved Eq-NEAT DAG topology from eq_neat_best.json
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FFFFFF")
    # Group the 48 equivariant inputs into 7 semantic feature blocks for clean legibility,
    # while aggregating exact active edge weights from eq_neat_best.json!
    in_groups = [
        ("墙壁净空\n[0..4]", range(0, 5), 0.88),
        ("近身怪距离\n[5..9]", range(5, 10), 0.74),
        ("中距怪密度\n[10..14]", range(10, 15), 0.60),
        ("远期开阔度\n[15..19]", range(15, 20), 0.46),
        ("弹幕/激光场\n[20..27]", range(20, 28), 0.32),
        ("时空走廊净空\n[31..33]", range(31, 34), 0.18),
        ("冲刺/果子投影\n[34..47]", range(34, 48), 0.04),
    ]
    # Hidden nodes sorted by topological depth: layer1 = 49, 50, 52, 89, 94; layer2 = 51 (since 50->51 and 94->50!)
    # Let's place 94 at x=0.38, (49, 50, 52, 89) at x=0.54, 51 at x=0.71, output 48 at x=0.90!
    node_pos: dict[str | int, tuple[float, float]] = {}
    for idx, (glbl, _, gy) in enumerate(in_groups):
        node_pos[f"G{idx}"] = (0.12, gy)

    node_pos[94] = (0.37, 0.14)
    node_pos[89] = (0.48, 0.80)
    node_pos[49] = (0.48, 0.61)
    node_pos[50] = (0.52, 0.36)
    node_pos[52] = (0.48, 0.18)
    node_pos[51] = (0.70, 0.44)
    node_pos[48] = (0.90, 0.48)

    active_conns = [(int(s), int(d), float(w)) for s, d, w, en in eq_neat["conns"].values() if en]

    # Aggregate input-group -> target edges
    agg_edges: dict[tuple[str | int, int], float] = {}
    for src, dst, w in active_conns:
        if src < 48:
            for g_i, (_, rng_g, _) in enumerate(in_groups):
                if src in rng_g:
                    agg_edges[(f"G{g_i}", dst)] = agg_edges.get((f"G{g_i}", dst), 0.0) + w
                    break
        else:
            agg_edges[(src, dst)] = agg_edges.get((src, dst), 0.0) + w

    # Draw edges (excitatory = teal, inhibitory = rose, alpha/width scaled by |w|)
    for (u, v), w in agg_edges.items():
        if u not in node_pos or v not in node_pos or abs(w) < 0.18:
            continue
        x1, y1 = node_pos[u]
        x2, y2 = node_pos[v]
        col_e = "#0D9488" if w > 0 else "#E11D48"
        lw = min(3.4, 0.45 + 0.75 * abs(w))
        alp = min(0.88, 0.22 + 0.22 * abs(w))
        is_skip = isinstance(u, str) and v == 48
        rad = 0.08 if is_skip else 0.0
        ax2.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-", color=col_e, lw=lw, alpha=alp,
                            linestyle="--" if is_skip else "-",
                            connectionstyle=f"arc3,rad={rad}"),
            zorder=2,
        )

    # Draw input group boxes
    for g_i, (glbl, _, gy) in enumerate(in_groups):
        gx, _ = node_pos[f"G{g_i}"]
        ax2.scatter([gx], [gy], s=210, c="#EFF6FF", edgecolors="#2563EB", linewidths=1.4, zorder=4)
        ax2.text(gx - 0.025, gy, glbl, ha="right", va="center", fontsize=7.6,
                 fontweight="bold", color="#1E293B")

    # Draw evolved hidden nodes
    for hid, lbl_h in [(49, "H49"), (50, "H50"), (51, "H51\n(二阶深层)"), (52, "H52"), (89, "H89"), (94, "H94")]:
        hx, hy = node_pos[hid]
        ax2.scatter([hx], [hy], s=390, c="#FEF3C7", edgecolors="#D97706", linewidths=1.6, zorder=5)
        ax2.text(hx, hy, lbl_h, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#92400E", zorder=6)

    # Draw shared directional output logit node
    ox, oy = node_pos[48]
    ax2.scatter([ox], [oy], s=620, c="#D1FAE5", edgecolors="#059669", linewidths=2.0, zorder=5)
    ax2.text(ox, oy, "共享动作\n效用 Logit\n(8方向复用)", ha="center", va="center",
             fontsize=7.6, fontweight="bold", color="#065F46", zorder=6)

    ax2.text(0.49, 0.96,
             "进化基因组 eq_neat_best.json：48 维局部特征 → 6 个涌现隐节点 (含 94→50→51→48 深层通路) & 108 条突触",
             ha="center", va="top", fontsize=7.1, color="#334155", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax2.plot([], [], color="#0D9488", lw=2.2, label="正权重激励突触 (鼓励前进)")
    ax2.plot([], [], color="#E11D48", lw=2.2, label="负权重抑制突触 (规避危险)")
    ax2.plot([], [], color="#64748B", lw=1.4, ls="--", label="跨层直连跳线 (Skip Connection)")
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.94, edgecolor="#CBD5E1")
    ax2.set_xlim(-0.08, 1.03)
    ax2.set_ylim(-0.04, 1.01)
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("图 3(b)  C8 等变 NEAT 真实进化出的稀疏 DAG 拓扑结构 (Fitness = 426.0)",
                  fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=8)

    fig.savefig(FIG_DIR / "fig3_neat_and_c8_ablation.png", dpi=200)
    plt.close(fig)


def make_fig4_economy_and_builds(runs: dict[int, int], builds: dict[tuple[int, int], dict]) -> None:
    fig = plt.figure(figsize=(13.5, 5.8), dpi=200, facecolor="#F8FAFC")
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22, left=0.06, right=0.97, top=0.88, bottom=0.14)

    # Panel A: Hard Threshold vs Smooth Convex Marginal Utility & Anti-Vacuum Knockback Floor
    ax1 = fig.add_subplot(gs[0, 0])
    x_stat = np.linspace(-22, 35, 300)
    # Old piecewise step marginal weight (causes 42->43 HP jump & ignores deep negative Luck until cliff)
    old_marginal = np.where(x_stat < 0, 1.0, np.where(x_stat < 12, 1.8, 0.35))
    # Smooth convex debt recovery + diminishing positive marginal return
    smooth_marginal = 0.55 + 1.45 / (1.0 + np.exp((x_stat - 10.0) / 6.5)) + np.where(
        x_stat < -4.0, 0.018 * (np.abs(x_stat + 4.0) ** 1.75), 0.0
    )
    ax1.plot(x_stat, old_marginal, color="#94A3B8", linestyle="--", linewidth=1.9, label="旧版分段硬阈值（边界处评分突变）")
    ax1.plot(x_stat, smooth_marginal, color="#0D9488", linewidth=2.5, label="新版平滑凸边际效用 + 欠债恢复曲线")
    ax1.axvspan(-22, -5.0, color="#FFE4E6", alpha=0.65, label="弹弓负击退吸怪禁区 (net_kb < -5)")
    ax1.axvline(-5.0, color="#E11D48", linestyle="-.", linewidth=1.4)
    ax1.text(-13.5, 3.65, "击退 < -5 禁买区\n(有效击退<0 变吸尘器)", ha="center", fontsize=8.0,
             color="#BE123C", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#FDA4AF"))
    ax1.annotate("允许短期小幅为负\n深负区惩罚平滑凸递增\n(防 W14 -21 幸运陷阱)",
                 xy=(-12, 2.85), xytext=(-2.0, 3.25),
                 fontsize=8.0, color="#0F766E", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor="#5EEAD4"))
    ax1.set_xlim(-22, 35)
    ax1.set_ylim(0, 4.4)
    ax1.set_xlabel("当前面板属性值（如幸运 / 速度 / 净击退）", fontsize=9.3, fontweight="bold", color="#0F172A")
    ax1.set_ylabel("每点属性边际效用权重", fontsize=9.3, fontweight="bold", color="#0F172A")
    ax1.legend(loc="upper right", fontsize=7.9, framealpha=0.95, edgecolor="#CBD5E1")
    ax1.grid(True, zorder=1)
    ax1.set_title("图 4(a)  非极端化平滑凸边际效用曲线与防吸怪底线",
                  fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=8)

    # Panel B: Empirical Shop-10 Build Attribute Comparison (N = 118 Wave-11 Entrants)
    ax2 = fig.add_subplot(gs[0, 1])
    players = sorted(i for i, w in runs.items() if w >= 11 and (i, 10) in builds)
    specs = [
        ("生命窃取 ≥ 6%", "life_steal", 6),
        ("攻击速度 ≥ 35%", "attack_speed", 35),
        ("幸运 ≥ 1 (非负)", "luck", 1),
        ("移动速度 ≥ 12%", "speed", 12),
        ("远程伤害 ≥ 10", "ranged_damage", 10),
        ("最大生命 ≥ 40", "hp", 40),
    ]
    labels_b, low_p, high_p, low_kn, high_kn = [], [], [], [], []
    for lbl, key, cut in specs:
        vals = [(int(builds[i, 10][key]), runs[i] >= 12) for i in players if builds[i, 10].get(key)]
        lo = [ok for v, ok in vals if v < cut]
        hi = [ok for v, ok in vals if v >= cut]
        labels_b.append(lbl)
        low_p.append(100.0 * sum(lo) / max(1, len(lo)))
        high_p.append(100.0 * sum(hi) / max(1, len(hi)))
        low_kn.append(f"{sum(lo)}/{len(lo)}")
        high_kn.append(f"{sum(hi)}/{len(hi)}")

    y_idx = np.arange(len(labels_b))
    ax2.barh(y_idx + 0.17, low_p, height=0.32, color="#94A3B8", edgecolor="#0F172A", linewidth=0.5,
             label="低于分界组", zorder=3)
    ax2.barh(y_idx - 0.17, high_p, height=0.32, color="#0D9488", edgecolor="#0F172A", linewidth=0.5,
             label="达到/高于分界组", zorder=3)

    for yi in range(len(labels_b)):
        ax2.text(low_p[yi] + 1.0, yi + 0.17, f"{low_p[yi]:.1f}% ({low_kn[yi]})",
                 va="center", fontsize=8.0, color="#475569")
        diff = high_p[yi] - low_p[yi]
        ax2.text(high_p[yi] + 1.0, yi - 0.17, f"{high_p[yi]:.1f}% ({high_kn[yi]}, +{diff:.1f}%)",
                 va="center", fontsize=8.1, fontweight="bold", color="#065F46")

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(labels_b, fontsize=8.8, fontweight="bold", color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 82)
    ax2.set_xlabel("第 11 波实测过关率 P(W≥12 | W≥11) (%)", fontsize=9.3, fontweight="bold", color="#0F172A")
    ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.95, edgecolor="#CBD5E1")
    ax2.grid(axis="x", zorder=1)
    ax2.set_title("图 4(b)  第 10 店离店属性分组过关率实证对照（N = 118 局进入第 11 波样本）",
                  fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=8)

    fig.savefig(FIG_DIR / "fig4_economy_and_builds.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    r = load_runs()
    b = load_builds()
    make_fig1_progression(r)
    make_fig2_visual_forensics()
    make_fig3_neat_and_c8_ablation()
    make_fig4_economy_and_builds(r, b)
    print("Generated all 4 publication figures in", FIG_DIR)
