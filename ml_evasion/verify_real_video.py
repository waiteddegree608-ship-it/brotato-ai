"""End-to-End Offline Sim-to-Real Verification of CarbonVision + CarbonPlanner (`ml_eq_es`) on Real .mp4 Recordings."""
from __future__ import annotations
import glob
import os
import sys
import time
import cv2
import numpy as np

cv2.setNumThreads(2)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cv_bot.carbon_planner import CarbonPlanner
from cv_bot.carbon_vision import CarbonVision


def main() -> None:
    planner = CarbonPlanner()
    assert planner._neural_brain is not None and planner._neural_brain.ready
    print(f"[LOADED] CarbonPlanner end-to-end active brain: `{planner._neural_brain.active_name}`")

    rec_dir = os.path.join(ROOT, "recordings")
    mp4s = [p for p in sorted(glob.glob(os.path.join(rec_dir, "*.mp4")), key=os.path.getmtime) if os.path.getsize(p) > 200_000][-4:]
    if not mp4s:
        vis = CarbonVision()
        dummy = np.zeros((400, 640, 3), dtype=np.uint8)
        p = vis.analyze_640(dummy, 1.0)
        dx, dy, r = planner.compute(p)
        print(f"  Synthetic test OK: dir=({dx:.2f},{dy:.2f}) reason={r}")
        return

    for mp4_path in mp4s:
        cap = cv2.VideoCapture(mp4_path)
        if not cap.isOpened():
            continue
        vis = CarbonVision()
        planner.reset()
        planner.set_combat_context(wave=12, stats={"速度": 16, "范围": 70, "远程伤害": 12, "最大生命值": 42}, weapons_owned=6)

        n_frames = 0
        plan_ms = []
        vis_ms = []
        flips = 0
        prev_d = (0.0, 0.0)
        t_sim = 0.0
        while n_frames < 220:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != 640 or frame.shape[0] != 400:
                frame = cv2.resize(frame, (640, 400), interpolation=cv2.INTER_AREA)
            if not vis.is_combat_frame(frame):
                continue
            t_sim += 0.033
            tv0 = time.perf_counter()
            percept = vis.analyze_640(frame, t_sim)
            vis_ms.append((time.perf_counter() - tv0) * 1000.0)

            tp0 = time.perf_counter()
            dx, dy, reason = planner.compute(percept)
            vis.set_last_command(dx, dy)
            plan_ms.append((time.perf_counter() - tp0) * 1000.0)

            if (dx * prev_d[0] + dy * prev_d[1]) < -0.55:
                flips += 1
            if dx != 0.0 or dy != 0.0:
                prev_d = (dx, dy)
            n_frames += 1
        cap.release()
        if n_frames > 0:
            dur_s = max(0.1, n_frames * 0.033)
            print(
                f"  [REPLAY] {os.path.basename(mp4_path):36s} | combat_frames={n_frames:3d} "
                f"| vis={np.mean(vis_ms):5.2f}ms | planner_ml={np.mean(plan_ms):4.2f}ms "
                f"| flips/s={flips/dur_s:.2f}"
            )


if __name__ == "__main__":
    main()
