"""Window-only Brotato driver. No desktop capture or system input fallback."""
import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys
import time
import threading
import cv2
import win32gui, win32process

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".bgdeps"))
from windows_capture import WindowsCapture
from cv_bot import runner
from cv_bot.win32_io import VK_MAP, KeyController
from cv_bot.strategy import PROFILES
import argparse

def game_bgr_640(bgra):
    # Nearest-neighbor 2:1 reduction selects the same even pixels as [::2,::2].
    small = cv2.resize(bgra, (640, 400), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)

class GameWindow:
    def __init__(self):
        self.h = win32gui.FindWindow(None, "Brotato")
        if not self.h:
            raise RuntimeError("Open Brotato first")
        self.pid = win32process.GetWindowThreadProcessId(self.h)[1]
        import psutil
        if psutil.Process(self.pid).name().lower() != "brotato.exe":
            raise RuntimeError("Unexpected game process")
        self.check()
        self.latest = None
        self.closed = False
        self.update = threading.Condition()
        self.cap = WindowsCapture(window_hwnd=self.h,cursor_capture=False)
        @self.cap.event
        def on_frame_arrived(frame,control):
            if frame.width < 1280 or frame.height < 800:
                return
            rect = wintypes.RECT()
            if ctypes.windll.dwmapi.DwmGetWindowAttribute(self.h,9,ctypes.byref(rect),ctypes.sizeof(rect)):
                return
            x,y = win32gui.ClientToScreen(self.h,(0,0))
            x,y = x-rect.left,y-rect.top
            if not (0<=x<=frame.width-1280 and 0<=y<=frame.height-800):
                return
            data = frame.frame_buffer[y:y+800,x:x+1280].copy()
            with self.update:
                self.latest = (data,time.monotonic())
                self.update.notify_all()
        @self.cap.event
        def on_closed():
            self.closed = True
        self.control = self.cap.start_free_threaded()

    rect = (0, 0, 1280, 800)

    def available(self):
        if self.closed or not win32gui.IsWindow(self.h):
            raise RuntimeError("Brotato closed")
        return not win32gui.IsIconic(self.h)

    def keys(self):
        return WindowKeys(self)

    def feed(self):
        return WindowFeed(self)

    def recorder(self, out_dir, fps):
        return WindowVideo(self, out_dir, fps)

    def check(self):
        if not win32gui.IsWindow(self.h) or win32process.GetWindowThreadProcessId(self.h)[1]!=self.pid:
            raise RuntimeError("Brotato closed")
        if win32gui.IsIconic(self.h) or win32gui.GetClientRect(self.h)[2:] != (1280,800):
            raise RuntimeError("Keep game restored at 1280x800")

    def frame(self,after=0):
        self.check()
        # A menu transition may leave the last shop frame cached. Wait for
        # a fresh window frame, never send input based on the old image.
        with self.update:
            if not after and self.latest and time.monotonic() - self.latest[1] > 1:
                after = self.latest[1]
            if not self.update.wait_for(lambda: self.latest and self.latest[1]>after,2) or self.closed:
                raise RuntimeError("Game window capture stopped")
            data,t = self.latest
        if time.monotonic()-t>1:
            raise RuntimeError("Game image stale")
        self.check()
        return data,t

    def grab_1280(self,*args):
        return cv2.cvtColor(self.frame()[0],cv2.COLOR_BGRA2BGR)

    def grab_fast_640(self,*args):
        return game_bgr_640(self.frame()[0])

    def click(self,rect,x,y):
        self.check()
        if not (0<=x<1280 and 0<=y<800):
            raise ValueError("Invalid game coordinates")
        xy = (int(y)<<16)|int(x)
        win32gui.PostMessage(self.h,512,0,xy)
        time.sleep(.04)
        win32gui.PostMessage(self.h,513,1,xy)
        time.sleep(.065)
        win32gui.PostMessage(self.h,514,0,xy)

    def close(self):
        if self.control is not None:
            self.control.stop()
            self.control = None

class WindowFeed:
    def __init__(self, game):
        self.game = game
        self.t=0
    def read(self):
        f,self.t=self.game.frame(self.t)
        return game_bgr_640(f),self.t
    def close(self):
        pass

class WindowKeys(KeyController):
    def __init__(self, game):
        super().__init__()
        self.game = game

    def set_key(self,name,pressed):
        game = self.game
        if (name in self._held)==pressed:
            return
        if pressed:
            game.check()
        if win32gui.IsWindow(game.h) and win32process.GetWindowThreadProcessId(game.h)[1]==game.pid:
            vk,sc=VK_MAP[name]
            win32gui.PostMessage(game.h,256 if pressed else 257,vk,1|(sc<<16)|(0 if pressed else 0xc0000000))
        (self._held.add if pressed else self._held.discard)(name)

class WindowVideo:
    def __init__(self,game,out_dir,fps):
        self.game = game
        self.out_dir,self.fps=out_dir,fps
        self.out_dir.mkdir(parents=True,exist_ok=True)
        self.stop_event=threading.Event()
    def start(self,label,crop_rect=None):
        self.path=self.out_dir/('window_'+label+time.strftime('_%Y%m%d_%H%M%S.mp4'))
        self.proc=subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pixel_format','bgra',
            '-video_size','1280x800','-framerate',str(self.fps),'-i','pipe:0','-c:v','libx264',
            '-preset','ultrafast','-threads','2','-crf','24','-pix_fmt','yuv420p','-movflags',
            '+frag_keyframe+empty_moov+default_base_moof',str(self.path)],stdin=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW)
        def record():
            start=time.monotonic()
            i=0
            while not self.stop_event.is_set():
                data=self.game.latest
                if data:
                    self.proc.stdin.write(memoryview(data[0]).cast('B'))
                    i+=1
                self.stop_event.wait(max(.001,start+i/self.fps-time.monotonic()))
        self.thread=threading.Thread(target=record,daemon=True)
        self.thread.start()
        print('[window-video]',self.path)
        return self.path
    def stop(self,keep_as=None):
        self.stop_event.set()
        self.thread.join(4)
        self.proc.stdin.close()
        if self.proc.wait(timeout=10):
            raise RuntimeError('Video encoder failed')
        if keep_as:
            self.path=self.path.rename(self.out_dir/keep_as)
        return self.path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="ranger")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    game = GameWindow()
    try:
        print("[window-only]", game.pid, game.frame()[0].shape)
        if args.probe:
            cv2.imwrite("window_check.png", game.grab_fast_640())
            video = game.recorder(runner.REC_DIR, 24)
            video.start("test")
            try:
                time.sleep(2)
            finally:
                video.stop()
        else:
            from cv_bot.review_queue import publish
            result = runner.play_run(game, PROFILES[args.profile](), max_seconds=4500,
                                     fresh_start=args.fresh, record=True)
            publish(result)
            print(result)
    finally:
        game.close()


if __name__ == "__main__":
    main()
