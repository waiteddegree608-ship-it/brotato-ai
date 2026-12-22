"""NeCat (氦猫猫) Brotato Nightmare AI Orchestrator.

Connects to the NeCat-BrotatoAI Godot bridge (127.0.0.1:47201), runs the real-time
sampling combat movement AI and Nightmare-calibrated shop/upgrade brain, writes live
subtitles for OBS, logs run telemetry, and serves a live OBS radar overlay on :47202.
"""
import argparse
import http.server
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from brain.movement_ai import MovementAI
from brain.narrator import Narrator
from brain.shop_ai import ShopAI

ROOT = Path(__file__).resolve().parent
OVERLAY_DIR = ROOT / "overlay"
LOGS_DIR = ROOT / "logs"
SUBTITLE_PATH = OVERLAY_DIR / "subtitle.txt"

BRIDGE_HOST = "127.0.0.1"
BRIDGE_PORT = 47201
OVERLAY_PORT = 47202

# Shared live snapshot for the OBS Browser Source overlay
_live_lock = threading.Lock()
_live_data: Dict[str, Any] = {
    "connected": False,
    "mode": "waiting",
    "wave": 0,
    "gold": 0,
    "time_left": 0.0,
    "thought": "Ne猫猫已上线，等待连接《土豆兄弟》...",
    "reason": "init",
    "hp": 0,
    "max_hp": 1,
    "bounds": [0, 0, 1920, 1080],
    "player": None,
    "enemies": [],
    "bosses": [],
    "projectiles": [],
    "births": [],
    "consumables": [],
    "golds": [],
    "move": [0.0, 0.0],
    "weapons": [],
    "character": "",
    "recent_actions": [],
}


def _update_live(updates: Dict[str, Any]) -> None:
    with _live_lock:
        _live_data.update(updates)


def _get_live_json() -> bytes:
    with _live_lock:
        return json.dumps(_live_data, ensure_ascii=False).encode("utf-8")


class _OverlayHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(OVERLAY_DIR), **kwargs)

    def do_GET(self):
        if self.path.startswith("/api/state"):
            body = _get_live_json()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()

    def log_message(self, fmt, *args):
        return  # Keep console clean


def _start_overlay_server(port: int) -> None:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _OverlayHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"[overlay] OBS Browser Source ready: http://127.0.0.1:{port}/")


class NeCatRunner:
    def __init__(self, shop_delay: float = 0.42, upgrade_delay: float = 0.45) -> None:
        self.move_ai = MovementAI()
        self.shop_ai = ShopAI()
        self.narrator = Narrator(SUBTITLE_PATH)
        self.shop_delay = shop_delay
        self.upgrade_delay = upgrade_delay
        self._last_ui_action = 0.0
        self._last_hud_push = 0.0
        self._last_mode = ""
        self._last_wave = -1
        self._recent_actions = []
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self._log_file = LOGS_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"

    def _log_event(self, event: Dict[str, Any]) -> None:
        try:
            with self._log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _push_recent(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self._recent_actions.insert(0, f"[{stamp}] {text}")
        self._recent_actions = self._recent_actions[:6]

    def _send_cmd(self, sock: socket.socket, cmd: Dict[str, Any]) -> None:
        data = (json.dumps(cmd, ensure_ascii=False) + "\n").encode("utf-8")
        sock.sendall(data)

    def _maybe_push_hud(self, sock: socket.socket, text: str, force: bool = False) -> None:
        now = time.monotonic()
        if force or (now - self._last_hud_push) >= 0.45:
            self._last_hud_push = now
            self._send_cmd(sock, {"cmd": "hud", "text": text})

    def handle_state(self, sock: socket.socket, state: Dict[str, Any]) -> None:
        mode = str(state.get("mode", ""))
        wave = int(state.get("wave", 0))
        gold = int(state.get("gold", 0))
        ai_enabled = bool(state.get("ai_enabled", True))
        paused = bool(state.get("paused", False))
        now = time.monotonic()

        if mode != self._last_mode or wave != self._last_wave:
            if mode == "combat" and self._last_mode != "combat":
                self.move_ai.reset()
                self.narrator.say(f"第 {wave} 波开战！Ne猫猫走位算法接管！", force=True)
                self._push_recent(f"进入第 {wave} 波战斗")
                self._log_event({"t": time.time(), "event": "wave_start", "wave": wave, "gold": gold})
            elif mode == "shop" and self._last_mode != "shop":
                self.shop_ai.reset_for_wave(wave)
                self.narrator.say(f"第 {wave} 波清完！进入商店开始构筑喵～", force=True)
                self._push_recent(f"进入第 {wave} 波商店 ({gold}金)")
                self._log_event({"t": time.time(), "event": "shop_enter", "wave": wave, "gold": gold})
            self._last_mode = mode
            self._last_wave = wave

        stats_summary = state.get("stats") or state.get("shop", {}).get("stats") or state.get("upgrades", {}).get("stats") or {}
        weapons = [w.get("name", w.get("id", "")) for w in stats_summary.get("weapons", [])]
        char_name = stats_summary.get("character_name", stats_summary.get("character", ""))

        if not ai_enabled or paused:
            _update_live({
                "connected": True,
                "mode": "paused" if paused else "manual",
                "wave": wave,
                "gold": gold,
                "thought": "AI 已暂停（按 F6 恢复自动接管）" if not ai_enabled else "游戏暂停中...",
                "weapons": weapons,
                "character": char_name,
            })
            return

        if mode == "combat":
            dx, dy, reason = self.move_ai.compute(state)
            self._send_cmd(sock, {"cmd": "move", "x": round(dx, 3), "y": round(dy, 3)})
            player = state.get("player") or {}
            hp = float(player.get("hp", 0))
            max_hp = float(player.get("max_hp", 1))
            time_left = float(state.get("time_left", 0.0))
            self.narrator.update_combat(reason, wave, hp, max_hp, time_left)
            self._maybe_push_hud(sock, f"W{wave} | {reason} | E:{len(state.get('enemies', []))} P:{len(state.get('projectiles', []))}")

            # Compact radar arrays for OBS overlay
            _update_live({
                "connected": True,
                "mode": "combat",
                "wave": wave,
                "gold": gold,
                "time_left": round(time_left, 1),
                "thought": self.narrator.current_line,
                "reason": reason,
                "hp": round(hp, 1),
                "max_hp": round(max_hp, 1),
                "bounds": state.get("bounds", [0, 0, 1920, 1080]),
                "player": [player.get("x", 0), player.get("y", 0)],
                "enemies": [[e[0], e[1], e[4], e[5]] for e in (state.get("enemies", []) + state.get("bosses", []))[:60]],
                "projectiles": [[p[0], p[1]] for p in state.get("projectiles", [])[:50]],
                "births": state.get("births", [])[:25],
                "consumables": [[c[0], c[1], c[2]] for c in state.get("consumables", [])[:20]],
                "golds": [[g[0], g[1]] for g in state.get("golds", [])[:35]],
                "move": [round(dx, 3), round(dy, 3)],
                "weapons": weapons,
                "character": char_name,
                "recent_actions": list(self._recent_actions),
            })

        elif mode == "upgrades":
            self._send_cmd(sock, {"cmd": "stop"})
            if (now - self._last_ui_action) >= self.upgrade_delay:
                cmd, text = self.shop_ai.decide_upgrade_action(state)
                if cmd.get("cmd") != "ping":
                    self._last_ui_action = now
                    self._send_cmd(sock, cmd)
                    self.narrator.say(text, force=True)
                    self._push_recent(text)
                    self._maybe_push_hud(sock, text, force=True)
                    self._log_event({"t": time.time(), "event": "upgrade", "wave": wave, "cmd": cmd, "text": text})
                    print(f"[W{wave} UPGRADE] {text}")
            _update_live({
                "connected": True,
                "mode": "upgrades",
                "wave": wave,
                "gold": gold,
                "thought": self.narrator.current_line,
                "weapons": weapons,
                "character": char_name,
                "recent_actions": list(self._recent_actions),
            })

        elif mode == "shop":
            self._send_cmd(sock, {"cmd": "stop"})
            if (now - self._last_ui_action) >= self.shop_delay:
                cmd, text = self.shop_ai.decide_shop_action(state)
                self._last_ui_action = now
                self._send_cmd(sock, cmd)
                self.narrator.say(text, force=True)
                self._push_recent(text)
                self._maybe_push_hud(sock, text, force=True)
                self._log_event({"t": time.time(), "event": "shop", "wave": wave, "gold": gold, "cmd": cmd, "text": text})
                print(f"[W{wave} SHOP] {text}")
            _update_live({
                "connected": True,
                "mode": "shop",
                "wave": wave,
                "gold": gold,
                "thought": self.narrator.current_line,
                "weapons": weapons,
                "character": char_name,
                "recent_actions": list(self._recent_actions),
            })

        else:
            self._send_cmd(sock, {"cmd": "stop"})
            _update_live({
                "connected": True,
                "mode": mode,
                "wave": wave,
                "gold": gold,
                "thought": "等待进入噩梦难度对局...（选好角色与武器开局后自动接管！）",
                "weapons": weapons,
                "character": char_name,
                "recent_actions": list(self._recent_actions),
            })

    def run_forever(self) -> None:
        print(f"[necat] Connecting to Brotato bridge at {BRIDGE_HOST}:{BRIDGE_PORT} ...")
        print(f"[necat] Telemetry log: {self._log_file}")
        print(f"[necat] Subtitle file: {SUBTITLE_PATH}")

        while True:
            sock: Optional[socket.socket] = None
            try:
                sock = socket.create_connection((BRIDGE_HOST, BRIDGE_PORT), timeout=3.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(2.0)
                print("[necat] Connected to NeCat-BrotatoAI bridge!")
                self.narrator.say("已连接《土豆兄弟》！Ne猫猫准备迎战噩梦难度！", force=True)
                _update_live({"connected": True, "thought": self.narrator.current_line})

                buf = ""
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        raise ConnectionError("Bridge closed connection")
                    buf += chunk.decode("utf-8", errors="replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            msg = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if msg.get("type") == "state":
                            self.handle_state(sock, msg)

            except (ConnectionRefusedError, TimeoutError, OSError, ConnectionError):
                _update_live({
                    "connected": False,
                    "mode": "waiting",
                    "thought": "等待《土豆兄弟》启动并加载 NeCat-BrotatoAI 模组...",
                })
                time.sleep(1.0)
            except KeyboardInterrupt:
                print("\n[necat] Stopped by user.")
                if sock is not None:
                    try:
                        self._send_cmd(sock, {"cmd": "stop"})
                    except OSError:
                        pass
                break
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="NeCat Brotato Nightmare AI")
    parser.add_argument("--shop-delay", type=float, default=0.42, help="Seconds between shop decisions")
    parser.add_argument("--upgrade-delay", type=float, default=0.45, help="Seconds between upgrade decisions")
    parser.add_argument("--no-overlay", action="store_true", help="Disable OBS overlay web server")
    args = parser.parse_args()

    if not args.no_overlay:
        _start_overlay_server(OVERLAY_PORT)

    runner = NeCatRunner(shop_delay=args.shop_delay, upgrade_delay=args.upgrade_delay)
    runner.run_forever()


if __name__ == "__main__":
    main()
