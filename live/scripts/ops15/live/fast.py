"""Time that the live player lost around its touches, taken out on 12-19. No touch, hold or drag is shorter than before: those times belong
to the client's own animations (measured on the recording of 12-18: the camera needs 240-310 ms after a pick-up, the shop 390-510 ms to
come back after a facing swipe).

  Device    the same picture, converted faster; a picture less than 20 ms old is not taken again unless a touch came after it
            and a finger that carries something which cannot be taken back does not let go of it half way (12-19)
  Auditor   the two PNG files of an action that failed (about 90 ms each) are written by a thread of their own, and none when the disk is nearly full
  raise_priority   the model ran below normal priority, so it waited for seconds whenever an evaluation kept all cores busy
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import shutil
import threading
import time

import cv2
import numpy as np

import audit
import mumu_io

ABOVE_NORMAL = 0x8000


def raise_priority(handle=None):
    """This process, or the one of a Popen handle, goes before the normal ones. Returns whether Windows did it."""
    if os.name != "nt":
        return False
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    return bool(k.SetPriorityClass(int(handle) if handle is not None else k.GetCurrentProcess(), ABOVE_NORMAL))


class Device(mumu_io.FastDevice):
    REUSE = 0.020           # seconds; every polling loop sleeps longer than this between two pictures
    _last = None            # (when it was taken, picture)
    away = None             # while this is set, a finger that comes up goes to this point first: an item let go half way is worn by whoever stands there

    def shot(self):
        if self.backend != "mumu_ipc":
            return super().shot()
        self.stop.check()
        if self._last is not None and time.perf_counter() - self._last[0] < self.REUSE:
            return self._last[1]
        for attempt in range(2):
            with self._lock:
                w, h = ctypes.c_int(self.width), ctypes.c_int(self.height)
                ret = self._dll.nemu_capture_display(
                    self._handle, self.display, len(self._buf), ctypes.byref(w), ctypes.byref(h), self._buf
                )
                if ret == 0 and w.value == self.width and h.value == self.height:
                    img = self.convert(np.ctypeslib.as_array(self._buf).reshape(self.height, self.width, 4))
                    break
            if attempt == 0:
                self._reconnect_mumu_ipc()
                continue
            raise RuntimeError(f"MuMu IPC capture failed (ret={ret}, {w.value}x{h.value})")
        self._last = time.perf_counter(), img
        return img

    @staticmethod
    def convert(rgba):
        """bottom-up RGBA of the emulator -> 1920x1080 BGR, byte for byte what mumu_io.FastDevice.shot gives"""
        img = cv2.flip(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR), 0)
        return img if img.shape[:2] == (1080, 1920) else cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR)

    def touch_down(self, *args, **kwargs):
        self._last = None
        return super().touch_down(*args, **kwargs)

    def touch_move(self, *args, **kwargs):
        self._last = None
        return super().touch_move(*args, **kwargs)

    def touch_up(self):
        self._last = None
        if self.away and self.held and self._handle and self.backend == "mumu_ipc":
            with self._lock:            # past touch_move, which asks for F8 first: this is what F8 in the middle of a drag comes to
                self._dll.nemu_input_event_finger_touch_down(self._handle, self.display, 1, *self._scale_xy(*self.away))
            time.sleep(.08)             # two pictures of the game
        self.away = None
        return super().touch_up()


def free_gb(folder):
    """GB that are free on the disk of this folder"""
    try:
        return shutil.disk_usage(folder).free / 2 ** 30
    except OSError:
        return 0.


class Auditor(audit.DecisionAuditor):
    """One thread, so the files appear in order; at the end of the program Python waits for those still to be written."""
    _pool = ThreadPoolExecutor(1, "audit-png")
    _room = threading.BoundedSemaphore(24)          # 6 MB a picture
    LOW = 2.                                        # GB: what is left on the disk is for the books of the games, not for pictures (12-20: it was full)

    def _save_png(self, img, filename):
        if not self.enabled or img is None or free_gb(self.run_dir) < self.LOW:
            return None
        if not self._room.acquire(blocking=False):
            return super()._save_png(img, filename)
        path = os.path.join(self.run_dir, filename)

        def write():
            try:
                cv2.imwrite(path, img)
            except Exception:
                pass
            finally:
                self._room.release()

        self._pool.submit(write)
        return filename
