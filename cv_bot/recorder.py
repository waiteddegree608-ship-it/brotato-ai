"""Zero-GDI-contention MP4 gameplay recorder using DXGI Desktop Duplication (ddagrab) with window crop."""
from pathlib import Path
import subprocess
import time
from typing import Optional, Tuple


class GameplayRecorder:
    def __init__(self, out_dir: Path, fps: int = 24) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._proc: Optional[subprocess.Popen] = None
        self.current_path: Optional[Path] = None

    def start(self, label: str = "carbon_nightmare", crop_rect: Optional[Tuple[int, int, int, int]] = None) -> Path:
        self.stop()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.current_path = self.out_dir / f"brotato_{label}_{stamp}.mp4"

        vf_parts = ["hwdownload", "format=bgra"]
        if crop_rect is not None:
            l, t, w, h = crop_rect
            if l >= 0 and t >= 0 and w >= 640 and h >= 400:
                cw = (w // 2) * 2
                ch = (h // 2) * 2
                vf_parts.append(f"crop={cw}:{ch}:{l}:{t}")
        vf_parts.append("scale=1280:800")

        cmd = [
            "ffmpeg",
            "-y",
            "-f", "lavfi",
            "-i", f"ddagrab=framerate={self.fps}:draw_mouse=0",
            "-vf", ",".join(vf_parts),
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-threads", "2",
            "-crf", "24",
            "-pix_fmt", "yuv420p",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
            str(self.current_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"[rec] DXGI GPU Recording started -> {self.current_path}")
        return self.current_path

    def stop(self, keep_as: Optional[str] = None) -> Optional[Path]:
        if self._proc is None:
            return None
        try:
            if self._proc.stdin:
                self._proc.stdin.write(b"q\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=8)
        except Exception:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
        self._proc = None
        saved = self.current_path
        if saved and saved.exists() and keep_as:
            renamed = saved.with_name(keep_as)
            try:
                saved.rename(renamed)
                saved = renamed
            except OSError:
                pass
        print(f"[rec] Recording stopped -> {saved}")
        return saved
