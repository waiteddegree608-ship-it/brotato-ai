"""Render the run ledger with standard Python."""
from pathlib import Path
import csv
from statistics import median

root = Path(__file__).resolve().parents[1]
with (root / "data/runs.csv").open(encoding="utf-8-sig") as f:
    runs = {int(r["run"]): int(r["wave"]) for r in csv.DictReader(f)
            if r["status"] == "defeat"}
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 330" font-family="monospace" fill="#dce9fa">',
     '<rect width="960" height="330" rx="18" fill="#101b2e"/>',
     '<text x="34" y="44" font-size="23" font-weight="bold">RANGER  /  SLINGSHOT</text>',
     f'<text x="927" y="43" font-size="17" text-anchor="end">{len(runs)} RUNS   ·   MEDIAN {median(runs.values())}   ·   BEST {max(runs.values())}</text>']
for wave in [5, 11, 15, 20]:
    y = 275 - 10 * wave
    s.append(f'<path d="M61 {y} H927" stroke="#455974" stroke-dasharray="3 4"/><text x="30" y="{y+5}" font-size="15">{wave}</text>')
for i in range(1, max(runs)+1):
    x = 65 + 12*(i-1)
    if i in runs:
        w = runs[i]
        color = "#ffcb67" if w >= 15 else "#5ad7c2" if w > 11 else "#6f90bd"
        s.append(f'<rect x="{x}" y="{275-10*w}" width="9" height="{10*w}" rx="2" fill="{color}"><title>#{i} W{w}</title></rect>')
        if w >= 15:
            s.append(f'<text x="{x+4}" y="{265-10*w}" fill="{color}" text-anchor="middle" font-size="17">{w}</text>')
    if i in (1,8,20,30,40,50,58,65,72):
        s.append(f'<text x="{x+4}" y="304" text-anchor="middle" font-size="15">#{i}</text>')
s.append('</svg>')
(root / "docs/waves.svg").write_text("\n".join(s)+"\n", encoding="utf8")
