"""Launch the installed GarrisonLive desktop with an isolated OPS15 Siracusa profile (zero OCR).

The agent handles what goes wrong in a game by itself. Should its process end nevertheless (exit code other than 0), the console starts it
again and the game goes on from what memory says, until the games that were asked for are played or the user stops it."""
import ctypes
import os
import re
import sys
import time
import traceback
from runtime import FOCUS, HERE, PROFILE, RUN, check_device, model_config, prepare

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


def window(ui):
    class Desktop(ui.GarrisonDesktopApp):
        def __init__(self, *q, **w):
            self.keeper, self._seen = Keeper(), None             # _seen: the process whose end has been looked at
            super().__init__(*q, **w)

        def _build_ui(self):
            super()._build_ui()
            self.var_second.set(False)
            self.var_mem.set(True)
            self.var_freeze.set(True)
            if "--games" in sys.argv:
                try:
                    self.var_games.set(str(int(sys.argv[sys.argv.index("--games") + 1])))
                except Exception:
                    pass

            def pin_options(widget):
                for child in widget.winfo_children():
                    if isinstance(child, ui.tk.Checkbutton):
                        if child.cget("variable") in (str(self.var_mem), str(self.var_second)):
                            child.configure(state="disabled")
                    else:
                        pin_options(child)

            pin_options(self.root)

        def _render_telemetry(self, t):
            super()._render_telemetry(t)
            if not t.get("mem_on"):
                self.lbl_mem_badge.configure(text="等待内存同步")

        def _say(self, text):
            self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] {text}")

        def _enqueue_log(self, line):
            self.keeper.read(line)
            super()._enqueue_log(line)

        def start_agent(self):
            if self._is_running():
                return super().start_agent()                     # goes on after a pause
            if self.keeper.due is not None:
                return self._start_again()                       # the button, while a start is due: now
            try:
                check_device()
                games = int(self.var_games.get())
                if not 1 <= games <= 50:
                    raise ValueError("局数须在 1 到 50 之间")
            except (ValueError, OSError, RuntimeError) as exc:
                self._enqueue_log(f"[未启动] {exc}")
                return
            self.keeper.asked(games, bool(self.var_fresh.get()))
            self._launch()

        def _launch(self):
            f8()                                                 # an old press does not count
            super().start_agent()
            self.keeper.running(time.monotonic())

        def _start_again(self):
            """the same game goes on: with its book, and with the games that are left"""
            shown = self.var_games.get(), self.var_fresh.get()
            self.var_games.set(str(self.keeper.left()))
            self.var_fresh.set(self.keeper.fresh)
            try:
                self._launch()
            finally:
                self.var_games.set(shown[0])
                self.var_fresh.set(shown[1])

        def stop_agent(self):
            if self.keeper.cancel():
                self._say("■ 已取消自动重启")
            super().stop_agent()

        def _poll_loop(self):
            super()._poll_loop()
            try:
                self._keep()
            except Exception as exc:
                self._say(f"✖ 自动重启出错: {exc!r}")

        def _keep(self):
            now, k = time.monotonic(), self.keeper
            if self._is_running():
                if k.games and f8():
                    self.stop_agent()                            # the agent looks for F8 as well, but not while it loads
                return
            if self.proc is not None and self.proc is not self._seen:
                self._seen = self.proc
                wait = k.ended(self.proc.returncode, now)
                if wait:
                    self._say(f"⚠ 代理意外退出 (code={self.proc.returncode})，{wait} 秒后自动重启并续局（连续第 {k.fails} 次，急停或 F8 取消）")
                    f8()
            if k.due is None:
                return
            if f8():
                self.stop_agent()
            elif now >= k.due:
                self._start_again()
            else:
                self.lbl_status.configure(text=f"● {k.due - now:.0f} 秒后重启", bg="#2a2618", fg=ui.WARN)
                self.btn_stop.configure(state="normal", bg="#9c3d37")

    return Desktop


def desktop():
    import garrison_ui as ui
    cfg = model_config()
    setup(ui, cfg)
    root = ui.tk.Tk()
    app = window(ui)(root, autostart=("--autostart" in sys.argv))
    root.title(f"GarrisonLive · {cfg['name']} · {PROFILE}")
    app._enqueue_log(
        f"[OPS15] 纯只读内存（彻底禁用 OCR/红雪视觉桥）· AttnNet + 铃兰决策头 + AlphaArk 摆位 + 铃兰身前修正(front={cfg['front']})。"
    )
    app._enqueue_log(f"[OPS15] 权重: {cfg['checkpoint']}（权重写在 live/model.json）。F8 急停。")
    try:
        pid = check_device()
        app._enqueue_log(f"[OPS15] MuMu 读取权限已确认，PID {pid}。尚未接管。")
    except (OSError, RuntimeError) as exc:
        app._enqueue_log(f"[未连接] {exc}。请先启动 MuMu 模拟器并进入游戏后再点击「开始行动」。")
    root.mainloop()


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
