"""Ne猫猫 real-time subtitle / inner-monologue narrator for Bilibili OBS recording."""
from pathlib import Path
import time


_REASON_LINES = {
    "dodge_bullet": "弹幕来了！丝滑横跳躲开喵～",
    "dodge_boss": "警告！Boss 贴脸，紧急拉扯！",
    "kite_boss": "围绕 Boss 保持安全距离风筝输出",
    "dodge_enemy": "怪潮逼近，切线绕走不恋战",
    "kite_enemy": "保持安全弧度，让武器自动清场",
    "avoid_spawn": "红叉刷怪预警！提前让开",
    "seek_crate": "发现宝箱！绕过去舔包喵！",
    "seek_fruit": "血量有点紧张，赶紧吃口果子回血",
    "seek_loot_alien": "财神怪刷了！追上去爆金币",
    "pickup_gold": "顺路吸波材料，发育拉满",
    "orbit": "稳住阵脚，围绕场地中央走位风筝",
}


class Narrator:
    def __init__(self, subtitle_path: Path) -> None:
        self.subtitle_path = subtitle_path
        self.subtitle_path.parent.mkdir(parents=True, exist_ok=True)
        self.current_line = "Ne猫猫已上线，准备挑战噩梦难度！"
        self._last_write = 0.0
        self._last_combat_reason = ""
        self._write_file(self.current_line)

    def _write_file(self, text: str) -> None:
        try:
            self.subtitle_path.write_text(text, encoding="utf-8")
        except OSError:
            pass

    def say(self, text: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and text == self.current_line:
            return
        if not force and (now - self._last_write) < 0.8:
            return
        self.current_line = text
        self._last_write = now
        self._write_file(text)

    def update_combat(self, reason: str, wave: int, hp: float, max_hp: float, time_left: float) -> None:
        if reason != self._last_combat_reason:
            self._last_combat_reason = reason
            line = _REASON_LINES.get(reason, "专注走位中...")
            if time_left < 3.5 and reason == "pickup_gold":
                line = "波次最后几秒，冲进去扫光材料！"
            self.say(f"[第{wave}波 | HP {hp:.0f}/{max_hp:.0f}] {line}")
