"""The console's window (12-21): a page (desk.html) in a bare Edge window, and what stands behind it.

Desk keeps the agent's process and knows how the game stands. It has no window of its own, so it can be tested without one. The page asks it
four times a second over 127.0.0.1 and sends it the buttons. Starting, pausing and stopping the agent are the methods of the old window,
taken over as they are: they only read a few settings and need no Tk."""
import collections
import ctypes
import json
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from runtime import DATA, ROOT, RUN, read
import garrison_ui as ui

PAGE = Path(__file__).resolve().parent / "desk.html"
FACES = ROOT / "downloads/icons/avatar"         # <char id>.png; without them the page writes the names
Old = ui.GarrisonDesktopApp
PHASES = {"prep": "备战", "layout": "摆位", "battle": "战斗"}


class Field:
    """a setting, read and set the way the methods of the old window do it"""
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Book:
    """What the agent's lines tell about the game that is on, and the telemetry file does not."""
    LOST = re.compile(r"\[掉血核对\] R(\d+) .*实际掉血=(-?\d+) \(HP (\d+)→(\d+)\)")
    HOLD = re.compile(r"\[等你处理\] (.+?)。处理好会自动继续")
    SLOW = re.compile(r"\[MEM\] 已经 \d+ 秒：(.+?)，已写告警，继续等")
    CORE = re.compile(r"\[隐秘核心\] 场上是 (.+?)（")
    GAME = re.compile(r"========== 开始第 (\d+)/(\d+) 局")
    OVER = re.compile(r"===== 本局结束: (.+?) \| 叙拉古=(\d+)层")
    REFUSED = re.compile(r"\[(?:未启动|未连接)\] (.+)")
    # what is only written once the game goes on
    GOES_ON = re.compile(r"内存已恢复|续局核对|核对通过|开局选择|三选一 R|开战 ===|本局结束|开始第| Lv\d+ -> |进程已退出|急停")

    def __init__(self):
        self.new_game()
        self.hold = self.slow = self.refused = ""             # slow: it waits for the game, for more than a minute already

    def new_game(self):
        self.rounds, self.core, self.over, self.round = {}, "", None, 0

    def at(self, rnd):
        """the round of the telemetry"""
        if rnd and (self.over or rnd < self.round):         # a line may be missed, a round that goes back is another game
            self.new_game()
        self.round = rnd or self.round

    def read(self, line):
        if self.GOES_ON.search(line):
            self.hold = self.slow = ""
        if m := self.HOLD.search(line):
            self.hold = m[1]
        elif m := self.SLOW.search(line):
            self.slow = m[1]
        elif m := self.LOST.search(line):
            self.rounds[int(m[1])] = {"lost": int(m[2]), "lp": int(m[4])}
        elif m := self.CORE.search(line):
            self.core = m[1].replace("假想敌：", "")
        elif m := self.OVER.search(line):
            self.over = {"kind": "win" if "★ 通关" in m[1] else "core" if "14 回合通过" in m[1] else "lose", "round": self.round}
        elif self.GAME.search(line):
            self.refused = ""
        elif m := self.REFUSED.search(line):
            self.refused = m[1]


def running(name="MuMuNxDevice.exe"):
    """whether a program of this name runs; asks Windows itself, so that it may be done every few seconds"""
    class Entry(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("usage", ctypes.c_uint32), ("pid", ctypes.c_uint32), ("heap", ctypes.c_void_p), ("module", ctypes.c_uint32),
                    ("threads", ctypes.c_uint32), ("parent", ctypes.c_uint32), ("pri", ctypes.c_long), ("flags", ctypes.c_uint32), ("exe", ctypes.c_wchar * 260)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = ctypes.c_void_p, ctypes.POINTER(Entry)
    k.CloseHandle.argtypes = ctypes.c_void_p,
    snap = k.CreateToolhelp32Snapshot(2, 0)
    e = Entry(size=ctypes.sizeof(Entry))
    try:
        ok = k.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            if e.exe.lower() == name.lower():
                return True
            ok = k.Process32NextW(snap, ctypes.byref(e))
        return False
    finally:
        k.CloseHandle(snap)


def past(path, n=6):
    """the last games, the newest first"""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 16384))
            lines = f.read().decode("utf8", "replace").splitlines()
    except OSError:
        return []
    out = []
    for line in reversed(lines):
        try:
            g = json.loads(line)
            out.append({"ts": g["ts"][5:16], "kind": "win" if g["result"] == "win" else "core" if g.get("passed") == 14 else "lose",
                        "round": min(15, int(g.get("passed") or 0) + 1), "lp": g.get("lp"), "layers": g.get("siracusa_layers") or 0})
        except (ValueError, KeyError, TypeError):
            continue
        if len(out) == n:
            break
    return out


def boot(cfg):
    """what the page is told once: the fields of the stages, and who has a picture"""
    fields = {}
    for k, s in read(DATA / "stages.json").items():
        kind = {c: "home" if c == "E" else "gate" if c == "S" else "no" if t["buildable"] == "NONE" else "high" if t["height"] == "HIGH" else "low"
                for c, t in s["tiles"].items()}
        fields[k] = [[kind.get(c, "no") for c in s["rows"][r][2:11]] for r in (12, 11, 10, 9)]
    faces = {x["name"]: x["charId"] for x in read(DATA / "chess.json").values() if x.get("charId") and (FACES / f"{x['charId']}.png").is_file()}
    return {"model": cfg["name"], "weights": Path(cfg["checkpoint"]).name, "fields": fields, "faces": faces,
            "overlay": ui.OVERLAY_URL if os.path.isfile(ui.OVERLAY_HTML) else ""}


class Desk:
    _is_running, _status_str, _reader_worker = Old._is_running, Old._status_str, Old._reader_worker
    _start, _stop, toggle_pause, _filter = Old.start_agent, Old.stop_agent, Old.toggle_pause, Old._enqueue_log

    def __init__(self, cfg, keeper, f8, check, games=1, now=time.monotonic):
        self.cfg, self.keeper, self.f8, self.check, self.now = cfg, keeper, f8, check, now
        self.proc = self.started_at = self._seen = None
        self.var_model, self.var_focus = Field(ui.MODELS[0][0]), Field(ui.FOCUSES[0][0])
        self.var_games, self.var_fresh, self.var_freeze = Field(str(games)), Field(False), Field(True)
        self.var_mem, self.var_second = Field(True), Field(False)
        self.log_queue, self.wanted = queue.Queue(), queue.Queue()
        self.lock, self.lines, self.count = threading.Lock(), collections.deque(maxlen=3000), 0
        self.book, self.telemetry, self.note = Book(), None, None
        self._mtime = self._stamp()                 # what lies there from before is not this game
        self.settings = ui.load_settings()
        self.settings.setdefault("title", ui.DEFAULT_TITLE)
        self.feed = ui.OverlayFeed(self.settings["title"])
        self.feed.seed_from_file(ui.LIVE_LOG)
        self.past, self._looked, self.device = past(RUN / "logs/highlights.jsonl"), None, False
        self.asked_at, self.view = None, {}
        self.tick()

    @staticmethod
    def _stamp():
        try:
            return os.path.getmtime(ui.TELEMETRY_FILE)
        except OSError:
            return 0.

    # ------------------------------------------------------------------------------------------------ the agent
    def _enqueue_log(self, line):
        self.keeper.read(line)
        self._filter(line)

    def say(self, text):
        self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] {text}")

    def start_agent(self):
        """the start button: goes on after a pause, does not wait any longer for a restart that is due, or begins"""
        self.note = None
        if self._is_running():
            return self._start()
        if self.keeper.due is not None:
            return self._start_again()
        try:
            self.check()
            games = int(self.var_games.get())
            if not 1 <= games <= 50:
                raise ValueError("局数须在 1 到 50 之间")
        except (ValueError, OSError, RuntimeError) as e:
            self.note = "没能开始", str(e) if running() else "MuMu 模拟器没有开。先打开它，进到游戏里再点「开始」"
            return self._enqueue_log(f"[未启动] {e}")
        self.keeper.asked(games, bool(self.var_fresh.get()))
        self._launch()

    def _launch(self):
        self.f8()                                                # an old press does not count
        self._start()
        self.keeper.running(self.now())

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
            self.say("■ 已取消自动重启")
        self._stop()

    def keep(self):
        now, k = self.now(), self.keeper
        if self._is_running():
            if k.games and self.f8():
                self.stop_agent()                                # the agent looks for F8 as well, but not while it loads
            return
        if self.proc is not None and self.proc is not self._seen:
            self._seen = self.proc
            self.book.hold = self.book.slow = ""
            wait = k.ended(self.proc.returncode, now)
            if wait:
                self.say(f"⚠ 代理意外退出 (code={self.proc.returncode})，{wait} 秒后自动重启并续局（连续第 {k.fails} 次，急停或 F8 取消）")
                self.f8()
            elif self.proc.returncode:
                self.note = "停下来了", self.book.refused or "原因写在日志里"
        if k.due is not None:
            if self.f8():
                self.stop_agent()
            elif now >= k.due:
                self._start_again()

    def close(self):
        """the window is gone: nothing goes on without it"""
        self.stop_agent()
        if self._is_running():
            try:
                self.proc.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
        for f in (ui.STOP_FILE, ui.PAUSE_FILE):
            Path(f).unlink(missing_ok=True)

    # ------------------------------------------------------------------------------------------------ what the page asks for
    def do(self, x):
        """a button, in the thread that does everything else"""
        what = x.get("do")
        if what == "start":
            self.start_agent()
        elif what == "pause":
            self.toggle_pause()
        elif what == "stop":
            self.stop_agent()
        elif what == "set":
            if "games" in x:
                self.var_games.set(str(max(1, min(50, int(x["games"])))))
            if "fresh" in x:
                self.var_fresh.set(bool(x["fresh"]))
            if "freeze" in x:
                self.var_freeze.set(bool(x["freeze"]))
            for k in ("title", "theme"):
                if k in x:
                    self.settings[k] = str(x[k])[:60]
                    ui.save_settings(self.settings)

    def tick(self):
        while not self.wanted.empty():
            try:
                self.do(self.wanted.get_nowait())
            except (ValueError, TypeError, OSError) as e:
                self.say(f"✖ 没有做成: {e!r}")
        try:
            self.keep()
        except Exception as e:
            self.say(f"✖ 自动重启出错: {e!r}")
        new = []
        while not self.log_queue.empty():
            new.append(self.log_queue.get_nowait())
        for line in new:
            self.book.read(line)
            if "本局结束" in line:
                self.past = past(RUN / "logs/highlights.jsonl")
        if new:
            self.feed.add_logs(new)
            with self.lock:
                self.lines.extend(new)
                self.count += len(new)
        self._look()
        st = self._status_str()
        self.feed.update(st, self.started_at if st != "idle" else None, self.settings["title"])
        self.view = self._view(st)

    def _look(self):
        m = self._stamp()
        if m != self._mtime:
            try:
                t = read(ui.TELEMETRY_FILE)
            except (OSError, ValueError):
                return                                           # it is just being put in place
            self._mtime, self.telemetry = m, t
            self.book.at(t.get("round"))
            self.feed.set_telemetry(t, m)
        now = self.now()
        if not self._is_running() and (self._looked is None or now - self._looked > 3.):
            self._looked, self.device = now, running()

    def _view(self, st):
        k, b, t = self.keeper, self.book, self.telemetry
        wait = None if k.due is None else max(0, round(k.due - self.now()))
        return {
            "status": "waiting" if wait is not None else st, "wait": wait,
            "elapsed": int(time.time() - self.started_at) if st != "idle" and self.started_at else 0,
            "game": min(k.done + 1, k.games) if k.games else 0, "of": k.games,
            "games": int(self.var_games.get()), "fresh": self.var_fresh.get(), "freeze": self.var_freeze.get(),
            "hold": b.hold, "slow": b.slow, "note": self.note, "device": self.device or st != "idle",
            "t": t, "rounds": b.rounds, "core": b.core, "over": b.over, "past": self.past,
            "title": self.settings["title"], "theme": self.settings.get("theme", "auto"),
        }

    def answer(self, after):
        """for the page: how things stand, and the lines it has not got yet"""
        self.asked_at = self.now()
        with self.lock:
            n = max(0, min(self.count - after, len(self.lines), 1500)) if after <= self.count else len(self.lines)
            lines = [self.lines[i] for i in range(len(self.lines) - n, len(self.lines))]
            return {**self.view, "count": self.count, "lines": lines}


def serve(desk):
    """The page's server. Only this computer reaches it, and only who knows the key: any web page that is open could ask 127.0.0.1 as well."""
    key, start = secrets.token_urlsafe(18), boot(desk.cfg)
    page = PAGE.read_text(encoding="utf8").replace("/*BOOT*/null", json.dumps(start, ensure_ascii=False).replace("</", "<\\/"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code, body=b"", kind="text/plain", cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _asked(self):
            url = urllib.parse.urlsplit(self.path)
            q = dict(urllib.parse.parse_qsl(url.query))
            known = secrets.compare_digest(q.get("k", "").encode(), key.encode())
            return (url.path, q) if known and self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}" else (None, q)

        def do_GET(self):  # noqa: N802
            path, q = self._asked()
            if path is None:
                return self._send(403)
            if path == "/":
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if path == "/state":
                n = q.get("after", "0")
                return self._send(200, json.dumps(desk.answer(int(n) if n.isdigit() else 0), ensure_ascii=False).encode(), "application/json")
            if path == "/face" and q.get("id") in start["faces"].values():
                return self._send(200, (FACES / f"{q['id']}.png").read_bytes(), "image/png", "max-age=86400")
            self._send(404)

        def do_POST(self):  # noqa: N802
            path, _ = self._asked()
            if path != "/do":
                return self._send(403)
            try:
                x = json.loads(self.rfile.read(min(4096, int(self.headers.get("Content-Length") or 0))))
            except ValueError:
                return self._send(400)
            if not isinstance(x, dict):
                return self._send(400)
            desk.wanted.put(x)
            self._send(204)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .3}, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}/?k={key}"


def browser():
    """Edge, which every Windows 10 and 11 has, or else Chrome: both can show a page without tabs and address bar"""
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for exe in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            p = Path(os.environ.get(base) or "?") / exe
            if p.is_file():
                return p


class Window:
    """The browser window. It has a profile of its own in the temporary folder: with the user's one the process would hand the page over and
    end at once, and nobody could tell when the window is closed."""
    PROFILE = "siracusa_desk_"

    def __init__(self, url, exe=None, now=time.monotonic):
        self.url, self.exe, self.now, self.proc, self.dir, self.tries, self.since = url, exe or browser(), now, None, None, 0, now()
        self._open()

    def _open(self):
        self.tries, self.since = self.tries + 1, self.now()
        if not self.exe:
            webbrowser.open(self.url)
            return
        if not self.dir:
            for old in Path(tempfile.gettempdir()).glob(self.PROFILE + "*"):       # of a console that was killed
                try:
                    shutil.rmtree(old.rename(old.with_name("old_" + old.name)), ignore_errors=True)
                except OSError:
                    pass                                         # its window is still there
            self.dir = tempfile.mkdtemp(prefix=self.PROFILE)
        self.proc = subprocess.Popen([
            str(self.exe), f"--app={self.url}", f"--user-data-dir={self.dir}", "--window-size=1280,840", "--no-first-run", "--no-default-browser-check",
            "--disable-extensions", "--disable-sync", "--disable-background-mode", "--disable-background-networking", "--disable-component-update",
            "--disable-features=Translate,msEdgeSidebarV2,msHubApps,msUndersideButton"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def open(self, asked_at, busy):
        """asked_at: when the page has asked for something last; busy: a game is on"""
        if self.proc is None:                                    # a tab of some browser: gone when it does not ask any more
            return busy or self.now() - max(self.since, asked_at or 0.) < 30.
        code = self.proc.poll()
        if code is None:
            return True
        if code and self.tries < 4:                              # it has crashed, it was not closed
            self._open()
            return True
        return False

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                pass
        for _ in range(10):
            if not self.dir or not os.path.isdir(self.dir):
                return
            shutil.rmtree(self.dir, ignore_errors=True)
            time.sleep(.3)


def run(desk, opened=()):
    """opened: lines for the log"""
    overlay = None
    try:
        if os.path.isfile(ui.OVERLAY_HTML):
            overlay = ui.start_overlay_server(desk.feed)
            desk._enqueue_log(f"[UI] 直播叠加层已就绪: {ui.OVERLAY_URL}")
    except OSError as e:
        desk._enqueue_log(f"[UI] 直播叠加层未启动，端口 {ui.OVERLAY_PORT} 被占用: {e}")
    for line in opened:
        desk._enqueue_log(line)
    httpd, url = serve(desk)
    w = Window(url)
    try:
        while w.open(desk.asked_at, desk.view["status"] != "idle"):
            desk.tick()
            time.sleep(.2)
    finally:
        desk.close()
        w.close()
        for s in (httpd, overlay):
            if s is not None:
                s.shutdown()
                s.server_close()
