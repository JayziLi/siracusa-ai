"""Launch the console (its window is desk.py) with an isolated OPS15 Siracusa profile (zero OCR).

The agent handles what goes wrong in a game by itself. Should its process end nevertheless (exit code other than 0), the console starts it
again and the game goes on from what memory says, until the games that were asked for are played or the user stops it."""
import ctypes
import os
import re
import sys
import time
import traceback
from runtime import FOCUS, HERE, MODEL_CFG, PROFILE, RUN, check_device, model_config, prepare

REFUSED = 2                     # agent.py: what it was started with is wrong, another start would not help
F8 = 0x77


class Keeper:
    """When to start the agent again. Knows nothing of windows or processes."""
    WAITS = 3, 10, 30, 60
    STEADY = 600.               # a process that lasted this long had no trouble at its start

    def __init__(self):
        self.games = self.done = self.fails = 0
        self.fresh = False
        self.due = None         # when the next start is to be made
        self.began = 0.

    def asked(self, games, fresh):
        """the user has pressed start"""
        self.games, self.done, self.fails, self.fresh, self.due = games, 0, 0, fresh, None

    def running(self, now):
        self.began, self.due = now, None

    def read(self, line):
        if "========== 开始第" in line:
            self.fresh = False              # the old book has been put away already, the one on the disk is of this game
        elif re.search(r"========== 第 \d+/\d+ 局结果", line):
            self.done += 1

    def cancel(self):
        waited, self.due, self.games = self.due is not None, None, 0
        return waited

    def ended(self, code, now):
        """-> seconds until the next start; None: there will be none"""
        if self.due is not None or code in (0, REFUSED) or self.done >= self.games:
            return None
        self.fails = 1 if now - self.began > self.STEADY else self.fails + 1
        wait = self.WAITS[min(self.fails, len(self.WAITS)) - 1]
        self.due = now + wait
        return wait

    def left(self):
        return max(1, self.games - self.done)


def f8():
    return bool(ctypes.windll.user32.GetAsyncKeyState(F8) & 0x8001)


def setup(ui, cfg):
    ui.AGENT_SCRIPT = str(HERE / "agent.py")
    ui.STOP_FILE, ui.PAUSE_FILE = str(RUN / "STOP"), str(RUN / "PAUSE")
    ui.TELEMETRY_FILE = str(RUN / "ui_telemetry.json")
    ui.SETTINGS_FILE = str(RUN / "stream_settings.json")
    ui.LIVE_LOG = str(RUN / "logs/live.log")
    ui.MODELS = [(cfg["name"], "local-ops15-attn")]
    ui.FOCUSES = [(PROFILE, str(FOCUS))]
    ui.DEFAULT_TITLE = "卫戍协议 · 叙拉古（铃兰 · 规程 20 · 纯内存零OCR）"


def alone():
    """whether this is the only console: two of them would touch the same game"""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    alone.handle = k.CreateMutexW(None, False, "Local\\ops15_console")          # kept until the process ends
    return ctypes.get_last_error() != 183                                          # ERROR_ALREADY_EXISTS


def desktop():
    if not alone():
        ctypes.windll.user32.MessageBoxW(None, "控制台已经开着了，同一时间只能开一个。", "叙拉古 AI", 0x40)
        return
    import garrison_ui as ui
    cfg = model_config()
    setup(ui, cfg)
    import desk                                                                     # after setup: it reads what setup has written into ui
    games = 1
    if "--games" in sys.argv:
        try:
            games = max(1, min(50, int(sys.argv[sys.argv.index("--games") + 1])))
        except (ValueError, IndexError):
            pass
    d = desk.Desk(cfg, Keeper(), f8, check_device, games)
    lines = [f"[OPS15] 纯只读内存（彻底禁用 OCR/红雪视觉桥）· AttnNet + 铃兰决策头 + AlphaArk 摆位 + 铃兰身前修正(front={cfg['front']})。",
             f"[OPS15] 权重: {cfg['checkpoint']}（写在 {MODEL_CFG}）。F8 急停。"]
    try:
        lines.append(f"[OPS15] MuMu 读取权限已确认，PID {check_device()}。尚未接管。")
    except (OSError, RuntimeError) as exc:
        lines.append(f"[OPS15] 还没连上 MuMu：{exc}")
    if "--autostart" in sys.argv:
        d.wanted.put({"do": "start"})
    desk.run(d, lines)

if __name__ == "__main__":
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    prepare()
    if sys.argv[1:] == ["check"]:
        from check import run
        run()
    else:
        try:
            desktop()
        except Exception:
            (RUN / "logs/console_error.log").write_text(traceback.format_exc(), encoding="utf8")
            raise
