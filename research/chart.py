"""Render publication-style run ledger and 6-stage progression SVG charts with standard Python."""
from pathlib import Path
import csv
from statistics import mean, median

root = Path(__file__).resolve().parents[1]
with (root / "data/runs.csv").open(encoding="utf-8-sig") as f:
    runs = {int(r["run"]): int(r["wave"]) for r in csv.DictReader(f)
            if r["status"] == "defeat"}

max_run = max(runs)
step = (932.0 - 58.0) / max(1, max_run)
bar_w = max(2.6, round(step * 0.74, 2))

# 1. Full 188-run chronological bar chart with Stage I..VI dividers
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 355" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" fill="#dce9fa">',
    '<rect width="980" height="355" rx="14" fill="#0d1626" stroke="#243654" stroke-width="1.5"/>',
    '<text x="32" y="38" font-size="19" font-weight="bold" fill="#f0f6fc">Fig. 1  Chronological Nightmare Wave Progression (Ranger x 6 Slingshots, Zero Retries)</text>',
    f'<text x="946" y="38" font-size="14" text-anchor="end" fill="#9fb6d4">N = {len(runs)} Completed Runs  |  Median W{median(runs.values()):g} (Stage VI: W12)  |  Peak W{max(runs.values())}</text>',
]

for wave in [5, 11, 15, 18, 20]:
    y = 285 - 10 * wave
    stroke = "#8b4c62" if wave == 18 else ("#3b6998" if wave == 11 else "#2c3e5a")
    s.append(f'<path d="M54 {y} H946" stroke="{stroke}" stroke-dasharray="3 4"/><text x="44" y="{y+4}" text-anchor="end" font-size="12" fill="#8ca5c6">W{wave}</text>')

stage_bounds = [
    (1, 47, "Stage I (#1-47)"),
    (48, 57, "II"),
    (58, 72, "III (#58-72)"),
    (75, 110, "Stage IV (#75-110)"),
    (111, 152, "Stage V (#111-152)"),
    (153, 191, "Stage VI (#153-191)"),
]
for idx, (st_a, st_b, label) in enumerate(stage_bounds):
    xa = round(58.0 + step * (st_a - 1), 2)
    xb = round(58.0 + step * st_b, 2)
    xm = round(0.5 * (xa + xb), 1)
    if idx > 0:
        s.append(f'<path d="M{round(xa - 1.5, 1)} 56 V292" stroke="#536b8d" stroke-width="1.2" stroke-dasharray="4 3"/>')
    s.append(f'<text x="{xm}" y="68" text-anchor="middle" font-size="11" fill="#9bb4d6">{label}</text>')

for i in range(1, max_run + 1):
    x = round(58.0 + step * (i - 1), 2)
    if i in runs:
        w = runs[i]
        color = "#ff6b6b" if w >= 18 else "#ffcb67" if w >= 15 else "#5ad7c2" if w >= 12 else "#5c82b5"
        s.append(f'<rect x="{x}" y="{285-10*w}" width="{bar_w}" height="{10*w}" rx="1.1" fill="{color}"><title>Run #{i}: Wave {w}</title></rect>')
        if w >= 18:
            s.append(f'<text x="{round(x + bar_w * 0.5, 1)}" y="{277-10*w}" fill="#ff8787" text-anchor="middle" font-size="12" font-weight="bold">W18 (#152)</text>')
        elif w >= 16 and i in (1, 65, 114, 134, 155, 180, 189):
            s.append(f'<text x="{round(x + bar_w * 0.5, 1)}" y="{278-10*w}" fill="#ffcb67" text-anchor="middle" font-size="11">{w}</text>')
    if i in (1, 25, 48, 58, 72, 95, 111, 130, 152, 170, max_run):
        s.append(f'<text x="{round(x + bar_w * 0.5, 1)}" y="308" text-anchor="middle" font-size="11" fill="#8ca5c6">#{i}</text>')

# Legend row
s.append('<rect x="58" y="326" width="10" height="10" rx="2" fill="#5c82b5"/><text x="74" y="335" font-size="11.5" fill="#9fb6d4">Wave 1-11</text>')
s.append('<rect x="165" y="326" width="10" height="10" rx="2" fill="#5ad7c2"/><text x="181" y="335" font-size="11.5" fill="#9fb6d4">Passed W11 (Wave 12-14)</text>')
s.append('<rect x="368" y="326" width="10" height="10" rx="2" fill="#ffcb67"/><text x="384" y="335" font-size="11.5" fill="#9fb6d4">Late Game (Wave 15-17)</text>')
s.append('<rect x="565" y="326" width="10" height="10" rx="2" fill="#ff6b6b"/><text x="581" y="335" font-size="11.5" fill="#9fb6d4">Peak Record: Wave 18 (Run #152, 16s remaining)</text>')
s.append('</svg>')

svg_waves = "\n".join(s) + "\n"
(root / "docs/waves.svg").write_text(svg_waves, encoding="utf8")
(root / "docs/waves_188.svg").write_text(svg_waves, encoding="utf8")

# 2. Six-Stage Quantitative Progression Comparison SVG (Fig. 2)
stages = [
    ("Stage I", "#1-47 (N=46)", "EDT + Heuristic", 1, 47),
    ("Stage II", "#48-57 (N=10)", "Breakout + Pursuer", 48, 57),
    ("Stage III", "#58-72 (N=15)", "Sweep + Merge", 58, 72),
    ("Stage IV", "#75-110 (N=36)", "236-Item + Memory", 75, 110),
    ("Stage V", "#111-152 (N=42)", "C8 Neural Trio", 111, 152),
    ("Stage VI", "#153-191 (N=39)", "Sub-px Vision v80", 153, 191),
]

p2 = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 340" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" fill="#dce9fa">',
    '<rect width="980" height="340" rx="14" fill="#0d1626" stroke="#243654" stroke-width="1.5"/>',
    '<text x="32" y="36" font-size="18.5" font-weight="bold" fill="#f0f6fc">Fig. 2  Stage-by-Stage Empirical Breakthrough Rates Across Algorithmic Iterations</text>',
    '<text x="32" y="56" font-size="12.5" fill="#8ca5c6">Left: Conditional Wave-11 Pass Rate P(Wave &gt;= 12 | Wave &gt;= 11)   |   Right: Late-Game Arrival P(Wave &gt;= 15) &amp; Stage Mean Wave</text>',
]

# Left panel: P(W>=12 | W>=11) bar/curve chart [x: 60..465, y: 88..265]
p2.append('<rect x="34" y="72" width="446" height="246" rx="10" fill="#121f36" stroke="#223553"/>')
p2.append('<text x="52" y="95" font-size="13.5" font-weight="bold" fill="#5ad7c2">A. Wave-11 Conditional Pass Rate (%)</text>')
for pct in [0, 25, 50, 75, 100]:
    yy = 262 - int(pct * 1.45)
    p2.append(f'<path d="M72 {yy} H458" stroke="#263a59" stroke-dasharray="3 3"/><text x="65" y="{yy+4}" text-anchor="end" font-size="11" fill="#7f9bbd">{pct}%</text>')

# Right panel: P(W>=15) & Mean wave [x: 500..946, y: 88..265]
p2.append('<rect x="500" y="72" width="446" height="246" rx="10" fill="#121f36" stroke="#223553"/>')
p2.append('<text x="518" y="95" font-size="13.5" font-weight="bold" fill="#ffcb67">B. Wave &gt;= 15 Arrival Rate (%) &amp; Mean Wave</text>')
for pct in [0, 10, 20, 30, 40]:
    yy = 262 - int(pct * 3.6)
    p2.append(f'<path d="M538 {yy} H926" stroke="#263a59" stroke-dasharray="3 3"/><text x="531" y="{yy+4}" text-anchor="end" font-size="11" fill="#7f9bbd">{pct}%</text>')

pts_a = []
pts_b = []
for idx, (st_title, st_sub, st_desc, a, b) in enumerate(stages):
    ws = [w for i, w in runs.items() if a <= i <= b]
    n = len(ws)
    w11 = sum(w >= 11 for w in ws)
    w12 = sum(w >= 12 for w in ws)
    w15 = sum(w >= 15 for w in ws)
    cond_p = 100.0 * w12 / max(1, w11)
    w15_p = 100.0 * w15 / max(1, n)
    mn_w = mean(ws)
    med_w = median(ws)

    # Panel A bar
    cx_a = 104 + idx * 65
    bh_a = round(cond_p * 1.45, 1)
    by_a = round(262 - bh_a, 1)
    col_a = "#5ad7c2" if idx >= 4 else ("#4ea8de" if idx >= 2 else "#5c82b5")
    p2.append(f'<rect x="{cx_a - 18}" y="{by_a}" width="36" height="{bh_a}" rx="4" fill="{col_a}" opacity="0.88"/>')
    p2.append(f'<text x="{cx_a}" y="{by_a - 7}" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#e6f1ff">{cond_p:.1f}%</text>')
    p2.append(f'<text x="{cx_a}" y="280" text-anchor="middle" font-size="11" font-weight="bold" fill="#c9dbf2">{st_title.replace("Stage ", "S")}</text>')
    p2.append(f'<text x="{cx_a}" y="294" text-anchor="middle" font-size="9.5" fill="#85a0c2">{w12}/{w11}</text>')
    pts_a.append(f"{cx_a},{by_a}")

    # Panel B bar
    cx_b = 570 + idx * 65
    bh_b = max(2.0, round(w15_p * 3.6, 1))
    by_b = round(262 - bh_b, 1)
    col_b = "#ff6b6b" if max(ws) >= 18 else ("#ffcb67" if w15 > 0 else "#415a77")
    p2.append(f'<rect x="{cx_b - 18}" y="{by_b}" width="36" height="{bh_b}" rx="4" fill="{col_b}" opacity="0.88"/>')
    p2.append(f'<text x="{cx_b}" y="{by_b - 7}" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#ffe8b3">{w15_p:.1f}%</text>')
    p2.append(f'<text x="{cx_b}" y="280" text-anchor="middle" font-size="11" font-weight="bold" fill="#c9dbf2">{st_title.replace("Stage ", "S")}</text>')
    p2.append(f'<text x="{cx_b}" y="294" text-anchor="middle" font-size="9.5" fill="#85a0c2">avg {mn_w:.1f}</text>')
    p2.append(f'<text x="{cx_b}" y="307" text-anchor="middle" font-size="9.5" fill="#9fb6d4">med W{med_w:g}</text>')

p2.append(f'<polyline points="{" ".join(pts_a)}" fill="none" stroke="#a8ffef" stroke-width="2" stroke-opacity="0.7"/>')
p2.append('</svg>')
(root / "docs/stage_progression.svg").write_text("\n".join(p2) + "\n", encoding="utf8")
