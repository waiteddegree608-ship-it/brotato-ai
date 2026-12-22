"""Carbon Autonomous Pure-Vision Nightmare Brotato Player & Recorder."""
from collections import deque
import json
import re
import sys
import time
from pathlib import Path

import cv2

cv2.setNumThreads(2)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.narrator import Narrator
from cv_bot.strategy import Strategy, ranger

REC_DIR = ROOT / "recordings"
LOG_DIR = ROOT / "logs"
SUBTITLE_PATH = ROOT / "overlay" / "subtitle.txt"
_WAVE_RE = re.compile(r"第\s*(\d+)\s*波")


def extract_ocr_wave(items) -> int | None:
    for cx, cy, txt, conf in items:
        if cy < 130 and conf >= 0.6:
            m = _WAVE_RE.search(txt)
            if m:
                w = int(m.group(1))
                if 1 <= w <= 20:
                    return w
    return None


def classify_result(wave, text):
    """Require affirmative evidence. Verification of difficulty and retries is separate."""
    text = re.sub(r"\s+", "", text)
    if "战败" in text or "失败" in text:
        return "defeat"
    if wave == 20 and ("胜利" in text or "通关" in text):
        return "victory_candidate"
    return "unverified"


def retry_no_button(items):
    # The no-killer layout shifts both buttons up by about 100 px.
    no = [(x,y) for x,y,t,c in items if t.strip()=="否" and c>=.75 and 580<=x<=700 and 400<=y<=570]
    if len(no) != 1:
        return None
    x,y = no[0]
    if any(t.strip()=="是" and c>=.75 and abs(u-x)<28 and 45<=y-v<=75 for u,v,t,c in items):
        return x,y
    return None


def select_nightmare_and_start(cap, keys, shop_brain, strategy: Strategy):
    rect = cap.rect
    click_norm = cap.click
    for _ in range(12):
        frame_1280 = cap.grab_1280(*rect)
        items = shop_brain.scan(frame_1280)
        screen = shop_brain.classify_screen(items)
        print(f"[menu-init] screen={screen}")
        if screen == "settings":
            keys.tap("esc")
            time.sleep(0.7)
            continue
        elif screen == "confirm_restart":
            yes_btn = shop_brain.find_button(items, ["是"], min_y=340, max_y=430)
            click_norm(rect, yes_btn[0] if yes_btn else 641, yes_btn[1] if yes_btn else 393)
            time.sleep(1.2)
            return
        elif screen == "pause":
            # Click 重新开始 on pause menu, then confirm "是" on confirmation popup!
            btn = shop_brain.find_button(items, ["重新开始"], min_y=200, max_y=650)
            if btn:
                click_norm(rect, btn[0], btn[1])
                time.sleep(0.7)
                frame_c = cap.grab_1280(*rect)
                items_c = shop_brain.scan(frame_c)
                if shop_brain.classify_screen(items_c) == "confirm_restart":
                    yes_btn = shop_brain.find_button(items_c, ["是"], min_y=340, max_y=430)
                    click_norm(rect, yes_btn[0] if yes_btn else 641, yes_btn[1] if yes_btn else 393)
                time.sleep(1.2)
                return
        elif screen == "retry_wave":
            no_btn = retry_no_button(items)
            if no_btn is not None:
                click_norm(rect, *no_btn)
            time.sleep(1.0)
        elif screen == "end_run":
            btn = shop_brain.find_button(items, ["新游戏"], min_y=600, max_y=780)
            if btn:
                click_norm(rect, btn[0], btn[1])
                time.sleep(1.0)
                continue
            btn_r = shop_brain.find_button(items, ["重新开始"], min_y=600, max_y=780)
            click_norm(rect, btn_r[0] if btn_r else 323, btn_r[1] if btn_r else 716)
            time.sleep(1.2)
            return
        elif screen == "title":
            btn = shop_brain.find_button(items, ["开始"])
            click_norm(rect, btn[0] if btn else 64, btn[1] if btn else 400)
            time.sleep(1.0)
        elif screen == "character_select":
            for point, delay in strategy.selections():
                click_norm(rect, *point)
                time.sleep(delay)
        elif screen == "danger_select":
            click_norm(rect, *strategy.difficulty)  # 红骷髅 噩梦难度 (Nightmare)
            time.sleep(1.2)
            return
        elif screen in ("shop", "upgrades"):
            # Already in shop/upgrades; if fresh requested, press Esc -> 重新开始
            keys.tap("esc")
            time.sleep(0.7)
        else:
            return


def play_run(
    cap, strategy: Strategy | None = None, *,
    max_seconds: int = 1800,
    record: bool = True,
    fresh_start: bool = False,
    stop_at_shop: bool = False,
    stop_after_wave: int = 0,
) -> dict:
    strategy = strategy or ranger()
    rect = cap.rect
    click_norm = cap.click
    keys = cap.keys()
    vision, planner, shop_brain = strategy.vision(), strategy.planner(), strategy.shop()
    shop_brain.reset_run()
    narrator = Narrator(SUBTITLE_PATH)
    recorder = cap.recorder(REC_DIR, fps=24) if record else None

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    REC_DIR.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"carbon_run_{run_id}.jsonl"

    def log(ev: dict) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    log({"event": "profile", "name": strategy.name, "fresh": fresh_start})
    if fresh_start:
        select_nightmare_and_start(cap, keys, shop_brain, strategy)
    rect = cap.rect

    rec_path = recorder.start("carbon_nightmare", crop_rect=rect) if record else None
    outcome = "timeout"
    wave_est = 1
    non_combat_frames = 0
    feed = None
    delays = []
    stage_times = []
    last_pressure = float("-inf")
    trail = deque(maxlen=260)
    route_changes = 0
    coast_frames = 0
    breakout_frames = 0
    exit_samples = deque()
    collect_frames = collect_turns = egg_frames = egg_approach = 0
    collecting = False
    prev_hp = None
    combat_ticks = 0
    pursuit_frames = pursuit_cuts = 0
    combat_time_acc = 0.0
    shop_buys = 0
    shop_rerolls = 0
    shop_skip_labels: dict = {}
    last_ui_sig = ""
    same_ui_count = 0
    last_ocr_t = 0.0
    t_start = time.monotonic()

    print(f"[carbon-cv] Nightmare run started! rect={rect}, max_s={max_seconds}")
    narrator.say("Carbon 视觉引擎上线！欧氏距离场 + 二阶MPC走位 + " + strategy.name, force=True)

    try:
        while (time.monotonic() - t_start) < max_seconds:
            if not cap.available():
                keys.release_all()
                if feed:
                    feed.close()
                    feed = None
                rect = cap.rect
                time.sleep(0.35)
                continue

            t_tick0 = time.perf_counter()
            if feed:
                small, now = feed.read()
            else:
                small = cap.grab_fast_640(*rect)
                now = time.monotonic()

            if vision.is_combat_frame(small):
                non_combat_frames = 0
                shop_buys = 0
                shop_rerolls = 0
                shop_skip_labels = {}

                if feed is None:
                    feed = cap.feed()
                analysis_start = time.monotonic()
                percept = vision.analyze_640(small, now)
                planner.set_combat_context(
                    wave_est,
                    shop_brain.last_stats,
                    int(getattr(shop_brain, "weapons_owned", 6)),
                )
                percept["input_lag"] = time.monotonic() - now
                dx, dy, reason = planner.compute(percept)
                vision.set_last_command(dx, dy)
                if not cap.available() or time.monotonic() - now > .15:
                    keys.release_all()
                    continue
                input_start = time.monotonic()
                delays.append((input_start - now) * 1000)
                keys.apply_vector(dx, dy, threshold=0.25)
                preplan = percept["input_lag"]
                stage_times.append((analysis_start-now, preplan-(analysis_start-now), input_start-now-preplan))
                threats = getattr(planner, "pursuers", ())
                route = getattr(planner, "route_decision", None)
                if percept.get("eggs_g"):
                    egg_frames += 1
                    if reason == "egg_lane":
                        egg_approach += 1
                        if egg_approach == 1 or egg_approach % 12 == 0:
                            log(dict(event="egg_lane",wave=wave_est,t=round(now-t_start,3),
                                     player=list(map(float,percept["player_grid"])),targets=[list(map(float,e)) for e in percept["eggs_g"]],move=[float(dx),float(dy)]))
                collect = getattr(planner, "collect_decision", None)
                if collect:
                    collect_frames += 1
                    if not collecting:
                        collect_turns += 1
                        log(dict(event="collect_lane", wave=wave_est, t=round(now-t_start,3), **collect))
                collecting = bool(collect)
                coast = getattr(planner, "coasted_dashes", ())
                if coast:
                    coast_frames += 1
                    log(dict(event="dash_coast", wave=wave_est, t=round(now-t_start,3),
                             player=[round(float(a),1) for a in percept["player_grid"]],
                             predicted=[[round(float(a),1) for a in row] for row in coast],
                             move=[round(dx,2),round(dy,2)], reason=reason))
                breakout = getattr(planner, "breakout_decision", None)
                if breakout:
                    breakout_frames += 1
                    log(dict(event="breakout", wave=wave_est, t=round(now-t_start,3), **breakout))
                if route:
                    route_changes += 1
                    log(dict(event="route_change", wave=wave_est, t=round(now-t_start,3), **route))
                if threats:
                    pursuit_frames += 1
                if reason == "evade_pursuer":
                    pursuit_cuts += 1
                    log(dict(event="pursuit_cut", wave=wave_est, t=round(now-t_start,3),
                             direction=[round(dx,2),round(dy,2)],
                             relative_xy_speed=[[round(v,1) for v in row] for row in threats]))

                hp_pct = percept["hp_ratio"] * 100.0
                gx, gy = percept["player_grid"]
                trail.append([round(now - t_start,3), round(gx,1), round(gy,1),
                              round(dx,2), round(dy,2), reason, round(hp_pct,1),
                              list(map(int, percept["bounds_grid"])), percept["slash_tele_count"],
                              round(delays[-1],1),
                              [[round(v,1) for v in row] for row in percept["chargers_g"]],
                              [[round(v,2) for v in row] for row in percept.get("brute_windups",())],
                              [[round(v,1) for v in row] for row in threats],
                              [int(percept["enemy_count"]),len(percept["projs"]),
                               round(float(percept["enemy_edt"][round(gy),round(gx)]),1),
                               round(float(percept["bullet_edt"][round(gy),round(gx)]),1)],
                              route, breakout])
                # Log the actual camera-adjusted lock separately from the
                # candidate endpoint. Sample calm periods too for survivor comparisons.
                if wave_est in (10, 11, 12, 15, 16, 17, 19) and (breakout or now-last_pressure >= .2):
                    goal = getattr(planner, "_exit_goal", None)
                    anchor = [round(float(x),1) for x in goal[2:]] if goal else None
                    log(dict(event="pressure", wave=wave_est, t=trail[-1][0],
                             anchor=anchor, frame=trail[-1][:14]))
                    last_pressure = now
                # Measure each breakout at entry and after 0.4 and 1.0 seconds.
                # Keep the original episode age through repeated steering changes.
                if breakout and not exit_samples:
                    exit_samples.extend((now, delay) for delay in (0., .4, 1.))
                if exit_samples and now >= sum(exit_samples[0]):
                    onset, sample = exit_samples.popleft()
                    log(dict(event="breakout_sample", wave=wave_est, t=round(now-t_start,3),
                             start=round(onset-t_start,3), sample=sample, frame=trail[-1]))
                while trail and trail[0][0] < now-t_start-4.25:
                    trail.popleft()
                if prev_hp is not None and prev_hp - hp_pct >= 7:
                    log(dict(event="hp_drop", wave=wave_est, t=round(now-t_start,3),
                             before=round(prev_hp,1), after=round(hp_pct,1), trail=list(trail)))
                prev_hp = hp_pct
                hud_reason = f"{planner.last_boss_status} | {reason}" if getattr(planner, "last_boss_status", "") else reason
                narrator.update_combat(hud_reason, wave_est, hp_pct, 100.0, 20.0)

                dt_tick = time.perf_counter() - t_tick0
                combat_ticks += 1
                combat_time_acc += max(.016, dt_tick)
                if dt_tick < 0.016:
                    time.sleep(0.016 - dt_tick)
                continue

            # Non-combat screen -> debounce 7 frames (~0.25s) before ever triggering blocking OCR!
            non_combat_frames += 1
            if non_combat_frames >= 2:
                keys.release_all()
            if non_combat_frames < 7 or (now - last_ocr_t) < 0.58:
                time.sleep(0.04)
                continue

            if feed:
                feed.close()
                feed = None
            if trail and prev_hp is not None and prev_hp < 50:
                log(dict(event="low_hp_end", wave=wave_est, trail=list(trail)))
            trail.clear()
            exit_samples.clear()
            prev_hp = None
            if combat_ticks > 20:
                log(dict(event="performance", wave=wave_est, frames=combat_ticks,
                         fps=round(combat_ticks/combat_time_acc, 2),
                         stage_median_ms={k:round(sorted(vals)[len(vals)//2]*1000,2)
                                          for k,vals in zip(("capture_age","vision","planner"),zip(*stage_times))},
                         pursuit_frames=pursuit_frames, pursuit_cuts=pursuit_cuts,
                         coast_frames=coast_frames, egg_frames=egg_frames, egg_approach=egg_approach,
                         breakout_frames=breakout_frames, route_changes=route_changes, collect_frames=collect_frames, collect_turns=collect_turns,
                         capture_done_to_input_p95_ms=round(sorted(delays)[int(.95*len(delays))], 2)))
                route_changes = pursuit_frames = pursuit_cuts = 0
                coast_frames = 0
                breakout_frames = 0
                collect_frames = collect_turns = egg_frames = egg_approach = 0
                collecting = False
                delays.clear()
                stage_times.clear()
                avg_ms = (combat_time_acc / combat_ticks) * 1000.0
                print(f"[carbon-perf] Wave {wave_est} combat loop: {combat_ticks} frames, avg={avg_ms:.1f}ms ({1000.0/max(1.0, avg_ms):.1f} FPS)")
                combat_ticks = 0
                combat_time_acc = 0.0

            last_ocr_t = now
            frame_1280 = cap.grab_1280(*rect)
            items = shop_brain.scan(frame_1280)
            ocr_w = extract_ocr_wave(items)
            if ocr_w is not None:
                wave_est = ocr_w

            screen = shop_brain.classify_screen(items)
            ui_sig = f"{screen}:{wave_est}:" + "".join(t for _, _, t, _ in items[:6])
            if ui_sig == last_ui_sig:
                same_ui_count += 1
            else:
                last_ui_sig = ui_sig
                same_ui_count = 0
            print(f"[carbon-ui] t={now - t_start:.1f}s screen={screen} wave={wave_est} (rep={same_ui_count})")

            if same_ui_count >= 5:
                print("[carbon-watchdog] Same UI repeated 5x -> pressing Esc / breaking stickiness!")
                snap = REC_DIR / f"watchdog_stuck_{run_id}.png"
                cv2.imwrite(str(snap), frame_1280)
                keys.tap("esc")
                same_ui_count = 0
                time.sleep(0.6)
                continue

            if screen == "settings":
                keys.tap("esc")
                time.sleep(0.55)

            elif screen == "confirm_restart":
                # During an active run, click '否' so we never discard progress!
                no_btn = shop_brain.find_button(items, ["否"], min_y=415, max_y=500)
                click_norm(rect, no_btn[0] if no_btn else 641, no_btn[1] if no_btn else 452)
                time.sleep(0.55)

            elif screen == "pause":
                btn = shop_brain.find_button(items, ["继续"], min_y=150, max_y=600)
                click_norm(rect, btn[0] if btn else 640, btn[1] if btn else 320)
                time.sleep(0.55)

            elif screen == "upgrades":
                bx, by, desc = shop_brain.pick_best_upgrade(items, wave=wave_est, bgr_1280=frame_1280)
                click_norm(rect, bx, by)
                narrator.say(desc, force=True)
                log({"t": round(now - t_start, 1), "event": "upgrade", "desc": desc, "wave": wave_est, "stats": shop_brain.last_stats})
                print(f"[W{wave_est} UPG] {desc}")
                time.sleep(0.52)

            elif screen == "shop":
                bx, by, desc, action, card_key = shop_brain.decide_shop_click(
                    items, shop_buys, shop_skip_labels, bgr_1280=frame_1280, wave=wave_est, rerolls_done=shop_rerolls
                )
                note = getattr(shop_brain, "shop_budget_note", "")
                if note and action in ("go", "reroll"):
                    desc += " [" + note + "]"
                if action == "go":
                    if stop_at_shop or (stop_after_wave > 0 and wave_est >= stop_after_wave):
                        snap = REC_DIR / f"carbon_shop_w{wave_est}_{run_id}.png"
                        cv2.imwrite(str(snap), frame_1280)
                        print(f"[carbon-cv] Wave {wave_est} shop ready -> paused for inspection ({snap})")
                        print(f"[carbon-cv] Live stats: {shop_brain.last_stats}")
                        outcome = "paused_shop"
                        break

                click_norm(rect, bx, by)
                narrator.say(desc, force=True)
                log({"t": round(now - t_start, 1), "event": "shop", "action": action, "desc": desc, "wave": wave_est, "stats": shop_brain.last_stats})
                print(f"[W{wave_est} SHOP:{action}] {desc}")

                if action == "go":
                    time.sleep(0.14)
                    click_norm(rect, bx, by)
                    wave_est += 1
                    shop_buys = 0
                    shop_rerolls = 0
                    shop_skip_labels = {}
                    # New perception and movement state per wave. The same shop
                    # instance owns run-long item flags, savings and OCR caches.
                    vision, planner = strategy.vision(), strategy.planner()
                    time.sleep(1.0)
                elif action == "reroll":
                    shop_rerolls += 1
                    shop_skip_labels = {}
                    time.sleep(0.55)
                elif action == "lock":
                    if card_key:
                        shop_skip_labels[card_key] = 1
                    time.sleep(0.45)
                elif action == "inv_cancel":
                    if card_key:
                        shop_skip_labels[card_key] = 1
                    time.sleep(0.45)
                    # Click all 6 equipped weapon slots (2 rows x 3 cols) to trigger in-inventory Combine!
                    merged = False
                    for wy in (648, 718):
                        for wx in (788, 860, 930):
                            click_norm(rect, wx, wy)
                            time.sleep(0.32)
                            f_inv = cap.grab_1280(*rect)
                            it_inv = shop_brain.scan(f_inv)
                            cmb = shop_brain.find_button(it_inv, ["合成"], min_y=340, max_y=740)
                            if cmb:
                                click_norm(rect, cmb[0], cmb[1])
                                print("[W-COMBINE] Merged equipped weapons to free slot!")
                                time.sleep(0.45)
                                merged = True
                                break
                        if merged:
                            break
                else:  # buy
                    if card_key:
                        shop_skip_labels[card_key] = 1
                    shop_buys += 1
                    time.sleep(0.48)

            elif screen == "retry_wave":
                texts = " ".join(t for _, _, t, _ in items)
                print(f"[carbon-cv] Defeat at Wave {wave_est}! ({texts[:100]})")
                snap = REC_DIR / f"carbon_defeat_w{wave_est}_{run_id}.png"
                cv2.imwrite(str(snap), frame_1280)
                no_btn = retry_no_button(items)
                if no_btn is not None:
                    click_norm(rect, *no_btn)
                outcome = "defeat"
                log({"t": round(now - t_start, 1), "event": "end", "outcome": "defeat", "wave": wave_est, "stats": shop_brain.last_stats, "text": texts[:180]})
                time.sleep(0.9)
                break

            elif screen == "end_run":
                texts = " ".join(t for _, _, t, _ in items)
                outcome = classify_result(wave_est, texts)
                print(f"[carbon-cv] RUN ENDED: {outcome} at wave={wave_est}! ({texts[:120]})")
                snap = REC_DIR / f"carbon_{outcome}_w{wave_est}_{run_id}.png"
                cv2.imwrite(str(snap), frame_1280)
                log({"t": round(now - t_start, 1), "event": "end", "outcome": outcome, "wave": wave_est, "stats": shop_brain.last_stats, "text": texts[:200]})
                break

            elif screen == "danger_select":
                click_norm(rect, *strategy.difficulty)
                time.sleep(1.0)

            elif screen == "unknown":
                take_btn = shop_brain.find_button(items, ["拿取", "继续", "确定"], min_y=350)
                if take_btn and len(take_btn[2]) <= 6:
                    click_norm(rect, take_btn[0], take_btn[1])
                    time.sleep(0.5)
                else:
                    time.sleep(0.25)

    finally:
        keys.release_all()
        if feed:
            feed.close()
        cap.close()
        saved = None
        if record:
            tag = f"CHECK_WIN_CARBON_{run_id}.mp4" if outcome == "victory_candidate" else None
            saved = recorder.stop(keep_as=tag)
        print(f"[carbon-cv] Summary: outcome={outcome}, wave={wave_est}, video={saved}")

    return {"outcome": outcome, "wave": wave_est, "video": str(saved) if saved else None, "log": str(log_path)}
