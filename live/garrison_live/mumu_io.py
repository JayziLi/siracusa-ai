"""High-speed MuMu 12 IPC capture & touch controller for Arknights Stronghold Protocol.

Designed for livestreaming latency:
  - Shared-memory RGBA capture via external_renderer_ipc.dll (~5-12 ms/frame)
  - Native finger touch down/move/up (~15-30 ms/tap, ~80-120 ms/drag)
  - Visual-change polling helpers to replace blind time.sleep() calls
  - Emergency stop via F8 hotkey (Win32 GetAsyncKeyState) or STOP file
  - Graceful ADB fallback if MuMu IPC is unavailable
"""
from __future__ import annotations

import atexit
import ctypes
import ctypes.wintypes
import os
import subprocess
import threading
import time
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STOP_FILE = os.path.join(HERE, "STOP")
PAUSE_FILE = os.path.join(HERE, "PAUSE")

DEFAULT_MUMU_ROOT = os.environ.get("MUMU_ROOT", r"C:\Program Files\Netease\MuMu")
DEFAULT_ADB = os.path.join(DEFAULT_MUMU_ROOT, "nx_main", "adb.exe")
ARKNIGHTS_PACKAGES = (
    "com.hypergryph.arknights",
    "com.hypergryph.arknights.bilibili",
)


class StopRequested(Exception):
    """Raised immediately when F8 is pressed or STOP file exists."""


class StopGuard:
    """Checks F8 hotkey and STOP file with near-zero overhead."""

    VK_F8 = 0x77

    def __init__(self, stop_file: str = STOP_FILE, pause_file: str = PAUSE_FILE, enable_hotkey: bool = True):
        self.stop_file = stop_file
        self.pause_file = pause_file
        self.enable_hotkey = enable_hotkey and os.name == "nt"
        self._user32 = ctypes.windll.user32 if self.enable_hotkey else None
        self._tripped = False
        # Clear any stale F8 press state on startup
        if self._user32 is not None:
            self._user32.GetAsyncKeyState(self.VK_F8)

    def _check_stop_only(self) -> None:
        if self._tripped:
            raise StopRequested("Stop flag already tripped")
        if os.path.exists(self.stop_file):
            self._tripped = True
            raise StopRequested(f"Stop file detected: {self.stop_file}")
        if self._user32 is not None:
            state = self._user32.GetAsyncKeyState(self.VK_F8)
            if state & 0x8001:
                self._tripped = True
                raise StopRequested("Emergency stop hotkey F8 pressed")

    def check(self) -> None:
        self._check_stop_only()
        if self.pause_file and os.path.exists(self.pause_file):
            print(f"[{time.strftime('%H:%M:%S')}] ⏸ 已暂停（可在控制界面点击「继续」恢复）", flush=True)
            while os.path.exists(self.pause_file):
                self._check_stop_only()
                time.sleep(0.10)
            print(f"[{time.strftime('%H:%M:%S')}] ▶ 已恢复运行", flush=True)

    def sleep(self, seconds: float, step: float = 0.025) -> None:
        if seconds <= 0:
            self.check()
            return
        end = time.perf_counter() + seconds
        while True:
            self.check()
            rem = end - time.perf_counter()
            if rem <= 0:
                break
            time.sleep(min(step, rem))


def find_mumu_sdk(root_hint: Optional[str] = None) -> Optional[Tuple[str, str]]:
    candidates = []
    if root_hint:
        candidates.append(root_hint)
    candidates.extend([
        DEFAULT_MUMU_ROOT,
        r"C:\Program Files\Netease\MuMu",
        r"C:\Program Files\Netease\MuMuPlayer-12.0",
        r"D:\Program Files\Netease\MuMu",
        r"E:\Program Files\Netease\MuMuPlayer-12.0",
    ])
    rels = (
        "nx_main/sdk/external_renderer_ipc.dll",
        "nx_device/15.0/shell/sdk/external_renderer_ipc.dll",
        "nx_device/12.0/shell/sdk/external_renderer_ipc.dll",
        "shell/sdk/external_renderer_ipc.dll",
    )
    for root in candidates:
        if not root or not os.path.isdir(root):
            continue
        for rel in rels:
            dll = os.path.join(root, *rel.split("/"))
            if os.path.isfile(dll):
                return root, dll
    return None


def find_adb_exe(mumu_root: Optional[str] = None) -> str:
    roots = [mumu_root, DEFAULT_MUMU_ROOT]
    for r in roots:
        if not r:
            continue
        for rel in ("nx_main/adb.exe", "nx_device/15.0/shell/adb.exe", "shell/adb.exe"):
            p = os.path.join(r, *rel.split("/"))
            if os.path.isfile(p):
                return p
    return "adb"


def list_adb_devices(adb_exe: str) -> list[str]:
    try:
        r = subprocess.run(
            [adb_exe, "devices"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = []
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == "device":
                out.append(parts[0])
        return out
    except Exception:
        return []


class FastDevice:
    """Unified high-speed MuMu IPC (with ADB fallback) capture & input controller."""

    def __init__(
        self,
        mumu_root: Optional[str] = None,
        instance_index: int = 0,
        adb_exe: Optional[str] = None,
        adb_serial: Optional[str] = None,
        move_interval: float = 0.010,
        stop_guard: Optional[StopGuard] = None,
        allow_adb_fallback: bool = True,
        backend: str = "auto",
        window_title: str = "明日方舟",
    ):
        self.stop = stop_guard or StopGuard()
        self.move_interval = max(0.006, float(move_interval))
        self.width = 1920
        self.height = 1080
        self.backend = "none"
        self.package = ""
        self.display = 0
        self.index = int(instance_index)
        self._mumu_root_hint = mumu_root
        self._window_title = window_title
        self._hwnd = 0
        self.held = False
        self.last_xy: Optional[Tuple[int, int]] = None

        self._lock = threading.RLock()
        self._dll = None
        self._handle = 0
        self._buf = None
        self._adb = adb_exe or find_adb_exe(mumu_root)
        self._serial = adb_serial or f"127.0.0.1:{16384 + 32 * self.index}"

        if backend == "pc":
            self._init_pc_window(window_title)
            self.backend = "pc_win32"
        else:
            ipc_err = None
            try:
                self._init_mumu_ipc(mumu_root, self.index)
                self.backend = "mumu_ipc"
            except Exception as e:
                ipc_err = e
                self.close()
                if not allow_adb_fallback:
                    raise
                self._init_adb()
                self.backend = "adb"
                print(f"[FastDevice] MuMu IPC unavailable ({ipc_err}); fell back to ADB ({self._serial})", flush=True)

        atexit.register(self.close)

    def _init_pc_window(self, title_substr: str = "明日方舟") -> None:
        """Attach to official Arknights PC client window with Per-Monitor V2 DPI, mss capture, & SendInput."""
        import mss

        user32 = ctypes.windll.user32
        try:
            # Per-Monitor V2 DPI awareness so 125%/150% Windows scaling never shifts coordinates
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass

        found = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def enum_cb(hwnd, _lp):
            if not user32.IsWindowVisible(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            t = buf.value.strip()
            if (title_substr in t or t == "Arknights") and not any(
                bad in t for bad in ("MuMu", "Visual Studio", "Chrome", "Edge", "Firefox", "Antigravity", "红雪", "Hongxue")
            ):
                rect = ctypes.wintypes.RECT()
                user32.GetClientRect(hwnd, ctypes.byref(rect))
                cw, ch = int(rect.right - rect.left), int(rect.bottom - rect.top)
                if cw >= 800 and ch >= 450:
                    found.append((cw * ch, hwnd, t))
            return True

        user32.EnumWindows(enum_cb, 0)
        if not found:
            raise RuntimeError(f"未找到官方 PC 端窗口 '{title_substr}'（请先打开明日方舟 PC 端且不要最小化）")
        found.sort(reverse=True)
        _, hwnd, title = found[0]
        self._hwnd = int(hwnd)
        self.package = title
        self._sct = mss.mss()
        try:
            user32.SetForegroundWindow(self._hwnd)
        except Exception:
            pass
        _, _, cw, ch = self._pc_client_rect()
        self.width, self.height = cw, ch

    def _pc_client_rect(self) -> Tuple[int, int, int, int]:
        user32 = ctypes.windll.user32
        if user32.IsIconic(self._hwnd):
            raise RuntimeError("明日方舟 PC 端窗口已被最小化，请恢复显示")
        rect = ctypes.wintypes.RECT()
        user32.GetClientRect(self._hwnd, ctypes.byref(rect))
        pt = ctypes.wintypes.POINT(0, 0)
        user32.ClientToScreen(self._hwnd, ctypes.byref(pt))
        return int(pt.x), int(pt.y), max(1, int(rect.right - rect.left)), max(1, int(rect.bottom - rect.top))

    def _pc_mouse_event(self, flags: int, x: float, y: float) -> None:
        user32 = ctypes.windll.user32
        ox, oy, cw, ch = self._pc_client_rect()
        # Letterbox-safe 16:9 mapping (handles both exact 16:9 and slight aspect variations)
        sx = int(round(ox + x * cw / 1920.0))
        sy = int(round(oy + y * ch / 1080.0))
        vx = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        vy = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
        vw = max(1, user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        vh = max(1, user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        ax = int(round((sx - vx) * 65535.0 / max(1, vw - 1)))
        ay = int(round((sy - vy) * 65535.0 / max(1, vh - 1)))
        # MOUSEEVENTF_MOVE (0x0001) | MOUSEEVENTF_ABSOLUTE (0x8000) | MOUSEEVENTF_VIRTUALDESK (0x4000)
        user32.mouse_event(0x0001 | 0x8000 | 0x4000 | flags, ax, ay, 0, 0)

    def _reconnect_mumu_ipc(self) -> None:
        """Auto-recover from transient MuMu RPC 1717 disconnect."""
        self.close()
        time.sleep(0.4)
        self._init_mumu_ipc(self._mumu_root_hint, self.index)

    def _init_mumu_ipc(self, root_hint: Optional[str], index: int) -> None:
        loc = find_mumu_sdk(root_hint)
        if not loc:
            raise RuntimeError("external_renderer_ipc.dll not found")
        root, dll_path = loc
        dll = ctypes.CDLL(dll_path)
        sigs = {
            "nemu_connect": [ctypes.c_wchar_p, ctypes.c_int],
            "nemu_disconnect": [ctypes.c_int],
            "nemu_get_display_id": [ctypes.c_int, ctypes.c_char_p, ctypes.c_int],
            "nemu_capture_display": [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
            ],
            "nemu_input_event_finger_touch_down": [ctypes.c_int] * 5,
            "nemu_input_event_finger_touch_up": [ctypes.c_int] * 3,
        }
        for name, argtypes in sigs.items():
            fn = getattr(dll, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int

        handle = dll.nemu_connect(root, index)
        if not handle:
            raise RuntimeError(f"nemu_connect failed (root={root}, index={index}) - is MuMu running?")
        self._dll = dll
        self._handle = handle

        display = -1
        pkg_found = ""
        for pkg in ARKNIGHTS_PACKAGES:
            d = dll.nemu_get_display_id(handle, pkg.encode("utf-8"), 0)
            if d >= 0:
                display = d
                pkg_found = pkg
                break
        if display < 0:
            # Fallback to main display 0 (works even before Arknights is launched)
            display = 0
            pkg_found = "display0"

        w, h = ctypes.c_int(0), ctypes.c_int(0)
        ret = dll.nemu_capture_display(handle, display, 0, ctypes.byref(w), ctypes.byref(h), None)
        if ret != 0 or w.value <= 0 or h.value <= 0:
            raise RuntimeError(f"nemu_capture_display probe failed (ret={ret}, {w.value}x{h.value})")

        self.display = display
        self.package = pkg_found
        self.width = w.value
        self.height = h.value
        self._buf = (ctypes.c_ubyte * (self.width * self.height * 4))()

    def _init_adb(self) -> None:
        devs = list_adb_devices(self._adb)
        if self._serial not in devs:
            subprocess.run(
                [self._adb, "connect", self._serial],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            devs = list_adb_devices(self._adb)
        if self._serial not in devs:
            if len(devs) == 1:
                self._serial = devs[0]
            else:
                raise RuntimeError(f"No online ADB device (found={devs}, expected={self._serial})")

    def close(self) -> None:
        with self._lock:
            if self.backend == "pc_win32":
                if self.held:
                    try:
                        ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
                    except Exception:
                        pass
                if getattr(self, "_sct", None) is not None:
                    try:
                        self._sct.close()
                    except Exception:
                        pass
                    self._sct = None
            if self._handle and self._dll is not None:
                try:
                    if self.held:
                        self._dll.nemu_input_event_finger_touch_up(self._handle, self.display, 1)
                except Exception:
                    pass
                try:
                    self._dll.nemu_disconnect(self._handle)
                except Exception:
                    pass
            self.held = False
            self._handle = 0

    def shot(self) -> np.ndarray:
        """Capture 1920x1080 BGR uint8 frame."""
        self.stop.check()
        if self.backend == "pc_win32":
            ox, oy, cw, ch = self._pc_client_rect()
            self.width, self.height = cw, ch
            raw = self._sct.grab({"left": ox, "top": oy, "width": cw, "height": ch})
            bgr = np.ascontiguousarray(np.asarray(raw)[:, :, :3])
            if (cw, ch) != (1920, 1080):
                bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            return bgr
        if self.backend == "mumu_ipc":
            for attempt in range(2):
                with self._lock:
                    w, h = ctypes.c_int(self.width), ctypes.c_int(self.height)
                    ret = self._dll.nemu_capture_display(
                        self._handle, self.display, len(self._buf), ctypes.byref(w), ctypes.byref(h), self._buf
                    )
                    if ret == 0 and w.value == self.width and h.value == self.height:
                        rgba = np.ctypeslib.as_array(self._buf).reshape(self.height, self.width, 4)
                        bgr = np.ascontiguousarray(rgba[::-1, :, 2::-1])
                        break
                if attempt == 0:
                    self._reconnect_mumu_ipc()
                    continue
                raise RuntimeError(f"MuMu IPC capture failed (ret={ret}, {w.value}x{h.value})")
            if (self.width, self.height) != (1920, 1080):
                bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            return bgr

        # ADB fallback
        r = subprocess.run(
            [self._adb, "-s", self._serial, "exec-out", "screencap", "-p"],
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if r.returncode != 0 or not r.stdout:
            raise RuntimeError(f"ADB screencap failed (rc={r.returncode})")
        img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("ADB screencap PNG decode failed")
        if img.shape[1] != 1920 or img.shape[0] != 1080:
            img = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR)
        return img

    def _scale_xy(self, x: float, y: float) -> Tuple[int, int]:
        sx = int(round(x * self.width / 1920.0))
        sy = int(round(y * self.height / 1080.0))
        sx = max(0, min(self.width - 1, sx))
        sy = max(0, min(self.height - 1, sy))
        return sx, sy

    def touch_down(self, x: float, y: float, settle: float = 0.03) -> None:
        self.stop.check()
        if self.backend == "pc_win32":
            self.held = True
            self._pc_mouse_event(0x0002, x, y)  # MOUSEEVENTF_LEFTDOWN
            self.last_xy = (int(x), int(y))
            if settle > 0:
                self.stop.sleep(settle)
            return
        sx, sy = self._scale_xy(x, y)
        if self.backend == "mumu_ipc":
            with self._lock:
                if self.held:
                    self._dll.nemu_input_event_finger_touch_up(self._handle, self.display, 1)
                    self.held = False
                self.held = True
                ret = self._dll.nemu_input_event_finger_touch_down(self._handle, self.display, 1, sx, sy)
                if ret != 0:
                    self.held = False
                    raise RuntimeError(f"MuMu touch_down failed: {ret}")
                self.last_xy = (sx, sy)
            if settle > 0:
                self.stop.sleep(settle)
        else:
            self.last_xy = (sx, sy)
            self.held = True

    def touch_move(self, x: float, y: float) -> None:
        self.stop.check()
        if self.backend == "pc_win32":
            if not self.held:
                raise RuntimeError("touch_move called while mouse button is not down")
            self._pc_mouse_event(0, x, y)
            self.last_xy = (int(x), int(y))
            return
        sx, sy = self._scale_xy(x, y)
        if self.backend == "mumu_ipc":
            with self._lock:
                if not self.held:
                    raise RuntimeError("touch_move called while finger is not down")
                ret = self._dll.nemu_input_event_finger_touch_down(self._handle, self.display, 1, sx, sy)
                if ret != 0:
                    self.touch_up()
                    raise RuntimeError(f"MuMu touch_move failed: {ret}")
                self.last_xy = (sx, sy)

    def touch_up(self) -> None:
        if self.backend == "pc_win32":
            if self.held:
                ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTUP
            self.held = False
            return
        if self.backend == "mumu_ipc":
            with self._lock:
                if self.held and self._handle:
                    self._dll.nemu_input_event_finger_touch_up(self._handle, self.display, 1)
                self.held = False
        else:
            self.held = False

    def drag_path(self, x1: float, y1: float, x2: float, y2: float, steps: int = 8, interval: Optional[float] = None) -> None:
        """Move finger linearly from (x1,y1) to (x2,y2) while already held down."""
        iv = self.move_interval if interval is None else max(0.005, float(interval))
        steps = max(1, int(steps))
        try:
            for i in range(1, steps + 1):
                t = i / steps
                self.touch_move(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
                self.stop.sleep(iv)
        except BaseException:
            self.touch_up()
            raise

    def tap(self, x: float, y: float, wait: float = 0.0, hold: float = 0.025) -> None:
        self.stop.check()
        if self.backend in ("mumu_ipc", "pc_win32"):
            try:
                self.touch_down(x, y, settle=hold)
            finally:
                self.touch_up()
        else:
            sx, sy = self._scale_xy(x, y)
            subprocess.run(
                [self._adb, "-s", self._serial, "shell", "input", "tap", str(sx), str(sy)],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if wait > 0:
            self.stop.sleep(wait)

    def swipe(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        ms: int = 160,
        wait: float = 0.0,
        hold_start: float = 0.03,
        hold_end: float = 0.02,
    ) -> None:
        self.stop.check()
        if self.backend == "mumu_ipc":
            steps = max(2, int(round((ms / 1000.0) / self.move_interval)))
            try:
                self.touch_down(x1, y1, settle=hold_start)
                self.drag_path(x1, y1, x2, y2, steps=steps)
                if hold_end > 0:
                    self.stop.sleep(hold_end)
            finally:
                self.touch_up()
        else:
            sx1, sy1 = self._scale_xy(x1, y1)
            sx2, sy2 = self._scale_xy(x2, y2)
            subprocess.run(
                [self._adb, "-s", self._serial, "shell", "input", "swipe", str(sx1), str(sy1), str(sx2), str(sy2), str(ms)],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if wait > 0:
            self.stop.sleep(wait)

    # ---------------- Visual-change polling (replaces blind sleeps) ----------------
    def wait_until(
        self,
        pred: Callable[[np.ndarray], bool],
        timeout: float = 0.8,
        poll: float = 0.03,
    ) -> Tuple[bool, np.ndarray]:
        end = time.perf_counter() + timeout
        img = self.shot()
        if pred(img):
            return True, img
        while time.perf_counter() < end:
            self.stop.sleep(poll)
            img = self.shot()
            if pred(img):
                return True, img
        return False, img

    def wait_roi_change(
        self,
        ref_img: np.ndarray,
        box: Tuple[int, int, int, int],
        thresh: float = 6.0,
        timeout: float = 0.7,
        poll: float = 0.03,
    ) -> Tuple[bool, np.ndarray]:
        x1, y1, x2, y2 = box
        ref = ref_img[y1:y2, x1:x2]

        def changed(im: np.ndarray) -> bool:
            diff = cv2.absdiff(im[y1:y2, x1:x2], ref)
            return float(diff.mean()) >= thresh

        return self.wait_until(changed, timeout=timeout, poll=poll)

    def wait_roi_stable(
        self,
        box: Tuple[int, int, int, int],
        thresh: float = 2.0,
        stable_ms: int = 80,
        timeout: float = 0.6,
        poll: float = 0.03,
    ) -> np.ndarray:
        x1, y1, x2, y2 = box
        prev = self.shot()
        stable_since = time.perf_counter()
        end = stable_since + timeout
        while time.perf_counter() < end:
            self.stop.sleep(poll)
            cur = self.shot()
            diff = float(cv2.absdiff(cur[y1:y2, x1:x2], prev[y1:y2, x1:x2]).mean())
            if diff <= thresh:
                if (time.perf_counter() - stable_since) * 1000.0 >= stable_ms:
                    return cur
            else:
                stable_since = time.perf_counter()
            prev = cur
        return prev
