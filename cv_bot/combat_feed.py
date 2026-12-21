"""One producer, latest frame only. GDI resources belong to the worker."""
import threading
import time
from cv_bot.win32_io import ScreenCapturer


class CombatFeed:
    def __init__(self, rect):
        self.rect = rect
        self.stop = threading.Event()
        self.ready = threading.Condition()
        self.frame = self.error = None
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _run(self):
        try:
            cap = ScreenCapturer()
            try:
                while not self.stop.is_set():
                    start = time.monotonic()
                    image = cap.grab_fast_640(*self.rect)
                    with self.ready:
                        self.frame = (image, time.monotonic())
                        self.ready.notify()
                    self.stop.wait(max(0, .014 - (time.monotonic() - start)))
            finally:
                cap.close()
        except Exception as exc:
            with self.ready:
                self.error = exc
                self.ready.notify()

    def read(self):
        with self.ready:
            if not self.ready.wait_for(lambda: self.frame is not None or self.error, .3):
                raise TimeoutError("GDI capture stalled")
            if self.error:
                raise self.error
            result, self.frame = self.frame, None
            return result

    def close(self):
        self.stop.set()
        self.worker.join(.5)
