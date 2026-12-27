"""Render the run ledger with standard Python."""
from pathlib import Path
import csv
from statistics import median

root = Path(__file__).resolve().parents[1]
with (root / "data/runs.csv").open(encoding="utf-8-sig") as f:
    runs = {int(r["run"]): int(r["wave"]) for r in csv.DictReader(f)
            if r["status"] == "defeat"}
max_run = max(runs)
step = (925.0 - 63.0) / max(1, max_run)
bar_w = max(2.8, round(step * 0.74, 2))
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 330" font-family="monospace" fill="#dce9fa">',
     '<rect width="960" height="330" rx="18" fill="#101b2e"/>',
     '<text x="34" y="44" font-size="23" font-weight="bold">RANGER  /  SLINGSHOT  (NIGHTMARE)</text>',
     f'<text x="927" y="43" font-size="17" text-anchor="end">{len(runs)} RUNS   ·   MEDIAN {median(runs.values()):g}   ·   BEST {max(runs.values())}</text>']
for wave in [5, 11, 15, 18, 20]:
    y = 275 - 10 * wave
    stroke = "#7c5869" if wave == 18 else "#455974"
    s.append(f'<path d="M61 {y} H927" stroke="{stroke}" stroke-dasharray="3 4"/><text x="30" y="{y+5}" font-size="14">{wave}</text>')
for i in range(1, max_run + 1):
    x = round(63.0 + step * (i - 1), 2)
    if i in runs:
        w = runs[i]
        color = "#ff6b6b" if w >= 18 else "#ffcb67" if w >= 15 else "#5ad7c2" if w > 11 else "#6f90bd"
        s.append(f'<rect x="{x}" y="{275-10*w}" width="{bar_w}" height="{10*w}" rx="1.2" fill="{color}"><title>#{i} W{w}</title></rect>')
        if w >= 16 and (w >= 18 or i in (1, 65, 92, 134, 152, 180, 189)):
            s.append(f'<text x="{round(x + bar_w * 0.5, 1)}" y="{267-10*w}" fill="{color}" text-anchor="middle" font-size="13">{w}</text>')
    if i in (1, 25, 50, 72, 100, 125, 152, 175, max_run):
        s.append(f'<text x="{round(x + bar_w * 0.5, 1)}" y="304" text-anchor="middle" font-size="13">#{i}</text>')
s.append('</svg>')
(root / "docs/waves.svg").write_text("\n".join(s) + "\n", encoding="utf8")
