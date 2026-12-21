"""High-speed Win32 zero-copy CreateDIBSection screen capture and SendInput controller."""
import ctypes
import ctypes.wintypes as wintypes
import time
from typing import Optional, Tuple
import cv2
import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

# Set proper argtypes/restype for 64-bit HANDLE/HGDIOBJ pointer safety on Windows x64
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.ReleaseDC.restype = ctypes.c_int

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.BitBlt.argtypes = [
    wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
]
gdi32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
gdi32.SetStretchBltMode.restype = ctypes.c_int
gdi32.StretchBlt.argtypes = [
    wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
]
gdi32.StretchBlt.restype = wintypes.BOOL
gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC,
    ctypes.c_void_p,
    wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p),
    wintypes.HANDLE,
    wintypes.DWORD,
]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

VK_MAP = {
    "w": (0x57, 0x11),
    "a": (0x41, 0x1E),
    "s": (0x53, 0x1F),
    "d": (0x44, 0x20),
    "enter": (0x0D, 0x1C),
    "space": (0x20, 0x39),
    "esc": (0x1B, 0x01),
    "up": (0x26, 0x48),
    "down": (0x28, 0x50),
    "left": (0x25, 0x4B),
    "right": (0x27, 0x4D),
}

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

PUL = ctypes.POINTER(ctypes.c_ulong)


class KeyBdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", PUL),
    ]


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", PUL),
    ]


class HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class Input_I(ctypes.Union):
    _fields_ = [("ki", KeyBdInput), ("mi", MouseInput), ("hi", HardwareInput)]


class Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("ii", Input_I)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def find_brotato_hwnd() -> Optional[int]:
    hwnd = user32.FindWindowW(None, "Brotato")
    if hwnd and user32.IsWindowVisible(hwnd):
        return hwnd
    found = []
    EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def _cb(h, _):
        if user32.IsWindowVisible(h):
            length = user32.GetWindowTextLengthW(h)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(h, buf, length + 1)
                if "brotato" in buf.value.lower():
                    found.append(h)
        return True

    user32.EnumWindows(EnumProc(_cb), 0)
    return found[0] if found else None


def get_client_rect_screen(hwnd: int) -> Tuple[int, int, int, int]:
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, rect.right - rect.left, rect.bottom - rect.top


def is_foreground(hwnd: int) -> bool:
    return bool(hwnd) and user32.GetForegroundWindow() == hwnd


def focus_window(hwnd: int) -> None:
    if not hwnd:
        return
    fg = user32.GetForegroundWindow()
    if fg == hwnd:
        return
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    time.sleep(0.08)


class ScreenCapturer:
    """Zero-copy CreateDIBSection desktop DWM capturer (always uses GetDC(0) so OpenGL never freezes!)."""

    def __init__(self, hwnd: Optional[int] = None) -> None:
        # IMPORTANT: Always use Desktop DC (0) for OpenGL/Godot windows so DWM returns live frames!
        self._hwnd = 0
        self._hdc_src = user32.GetDC(0)
        self._hdc_mem = gdi32.CreateCompatibleDC(self._hdc_src)
        gdi32.SetStretchBltMode(self._hdc_mem, 3)  # COLORONCOLOR fast decimation
        self._dib = None
        self._ptr = ctypes.c_void_p()
        self._view: Optional[np.ndarray] = None
        self._w = 0
        self._h = 0

    def _ensure_dib(self, w: int, h: int) -> None:
        if self._dib is None or self._w != w or self._h != h:
            if self._dib is not None:
                gdi32.DeleteObject(self._dib)
                self._dib = None
            bmi = BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = w
            bmi.bmiHeader.biHeight = -h  # top-down
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0
            ptr = ctypes.c_void_p()
            dib = gdi32.CreateDIBSection(self._hdc_src, ctypes.byref(bmi), 0, ctypes.byref(ptr), None, 0)
            if not dib or not ptr.value:
                raise RuntimeError("CreateDIBSection failed")
            gdi32.SelectObject(self._hdc_mem, dib)
            self._dib = dib
            self._ptr = ptr
            self._w = w
            self._h = h
            arr_type = ctypes.c_uint8 * (h * w * 4)
            raw = arr_type.from_address(ptr.value)
            self._view = np.ctypeslib.as_array(raw).reshape((h, w, 4))

    def grab_fast_640(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        """Direct GDI StretchBlt into a 640x400 DIB (1MB instead of 24MB readback!)."""
        self._ensure_dib(640, 400)
        gdi32.StretchBlt(self._hdc_mem, 0, 0, 640, 400, self._hdc_src, left, top, width, height, 0x00CC0020)
        return self._view[:, :, :3].copy()

    def grab_1280(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        """Direct GDI StretchBlt into a 1280x800 DIB for Shop/Upgrade OCR."""
        self._ensure_dib(1280, 800)
        gdi32.StretchBlt(self._hdc_mem, 0, 0, 1280, 800, self._hdc_src, left, top, width, height, 0x00CC0020)
        return self._view[:, :, :3].copy()

    def grab(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        """Backwards-compatible full-resolution grab."""
        self._ensure_dib(width, height)
        src_x = 0 if self._hwnd else left
        src_y = 0 if self._hwnd else top
        gdi32.BitBlt(self._hdc_mem, 0, 0, width, height, self._hdc_src, src_x, src_y, 0x00CC0020)
        return self._view[:, :, :3].copy()

    def close(self) -> None:
        if self._dib is not None:
            gdi32.DeleteObject(self._dib)
            self._dib = None
            self._view = None
        if self._hdc_mem:
            gdi32.DeleteDC(self._hdc_mem)
            self._hdc_mem = None
        if self._hdc_src:
            user32.ReleaseDC(self._hwnd if self._hwnd else 0, self._hdc_src)
            self._hdc_src = None


def _send_key_scancode(scan: int, down: bool) -> None:
    flags = KEYEVENTF_SCANCODE | (0 if down else KEYEVENTF_KEYUP)
    extra = ctypes.c_ulong(0)
    ii = Input_I()
    ii.ki = KeyBdInput(0, scan, flags, 0, ctypes.pointer(extra))
    inp = Input(ctypes.c_ulong(INPUT_KEYBOARD), ii)
    user32.SendInput(1, ctypes.pointer(inp), ctypes.sizeof(inp))


class KeyController:
    def __init__(self) -> None:
        self._held = set()

    def set_key(self, name: str, pressed: bool) -> None:
        if name not in VK_MAP:
            return
        if pressed and name not in self._held:
            _send_key_scancode(VK_MAP[name][1], True)
            self._held.add(name)
        elif not pressed and name in self._held:
            _send_key_scancode(VK_MAP[name][1], False)
            self._held.discard(name)

    def tap(self, name: str, hold: float = 0.05) -> None:
        self.set_key(name, True)
        time.sleep(hold)
        self.set_key(name, False)

    def apply_vector(self, dx: float, dy: float, threshold: float = 0.28) -> None:
        self.set_key("d", dx > threshold)
        self.set_key("a", dx < -threshold)
        self.set_key("s", dy > threshold)
        self.set_key("w", dy < -threshold)

    def release_all(self) -> None:
        for k in list(self._held):
            self.set_key(k, False)


def click_screen(x: int, y: int, delay: float = 0.05) -> None:
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.03)
    extra = ctypes.c_ulong(0)
    ii_down = Input_I()
    ii_down.mi = MouseInput(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, ctypes.pointer(extra))
    ii_up = Input_I()
    ii_up.mi = MouseInput(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, ctypes.pointer(extra))
    user32.SendInput(1, ctypes.pointer(Input(ctypes.c_ulong(INPUT_MOUSE), ii_down)), ctypes.sizeof(Input))
    time.sleep(delay)
    user32.SendInput(1, ctypes.pointer(Input(ctypes.c_ulong(INPUT_MOUSE), ii_up)), ctypes.sizeof(Input))
