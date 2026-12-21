"""Join logged breakout observations with HP drops. Run on a completed game only."""

from audit48 import read
from collections import defaultdict
import json
import sys
from pathlib import Path


def snapshot(event):
    r = event["frame"]
    px, py = r[1:3]
    x0, y0, x1, y1 = r[7]
    # A screen edge may be a camera crop. Never count a missing wall as success.
    dx = min(px - x0 if x0 >= 2.5 else 999.0, x1 - px if x1 <= 317.5 else 999.0)
    dy = min(py - y0 if y0 >= 13 else 999.0, y1 - py if y1 <= 186.5 else 999.0)
    return dict(
        t=event["t"],
        dt=round(event["t"] - event["start"], 3),
        x=px,
        y=py,
        wall_x=round(dx, 1) if dx < 999 else None,
        wall_y=round(dy, 1) if dy < 999 else None,
        hp=r[6],
        enemy=r[13][2],
        bullet=r[13][3],
        reason=r[5],
    )


def report(events):
    episodes = defaultdict(dict)
    for event in events:
        if event["event"] == "breakout_sample":
            episodes[event["wave"], event["start"]][event["sample"]] = snapshot(event)
    for (wave, start), samples in episodes.items():
        seq = [e for e in events if e.get("wave") == wave and start < e.get("t", 0) <= start + 1]
        hits = [round(e["t"] - start, 3) for e in seq if e["event"] == "hp_drop"]
        turns = [e for e in seq if e["event"] == "breakout"]
        # The first decision is logged before sample zero. Damage on that same
        # captured frame predates the instruction and is excluded from the counts.
        yield dict(
            wave=wave,
            start=start,
            first=samples.get(0),
            at04=samples.get(0.4),
            at1=samples.get(1),
            hit_times=hits,
            hits04=sum(dt <= 0.4 for dt in hits),
            hits1=len(hits),
            redirects_after_start=len(turns),
            observed_to_1s=1 in samples,
        )


if __name__ == "__main__":
    n = int(sys.argv[1])
    events, _ = read(n)
    assert events and events[-1].get("outcome") in ("defeat", "victory", "win")
    rows = list(report(events))
    folder = Path("takeover_backup/night51") / f"run{n}"
    folder.mkdir(exist_ok=True)
    (folder / "breakout.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf8")
    print("突围观测段", len(rows), "有1秒记录", sum(r["observed_to_1s"] for r in rows))
    for r in rows:
        print(
            r["wave"],
            r["start"],
            [
                (s["dt"], s["wall_x"], s["wall_y"], s["hp"]) if s else None
                for s in [r["first"], r["at04"], r["at1"]]
            ],
            "记录到的掉血时刻",
            r["hit_times"],
        )
