"""GarrisonLive Native Desktop UI — Rhodes Island style console.

Start/Pause/Stop controls, live RL model Top-3 outputs, real-time logs, and a local feed for the
1920x1080 stream overlay (overlay/overlay.html, served at http://127.0.0.1:8790/overlay for OBS).

Zero external dependencies (built-in Tkinter + http.server + Win32 High-DPI awareness).
Launch directly via `启动卫戍AI.bat` (no console window) or `python garrison_ui.py`.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tkinter import ttk
from typing import Any

# Enable sharp High-DPI rendering on Windows (2K / 4K monitors)
if os.name == "nt":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_EXE = sys.executable.replace("pythonw.exe", "python.exe")
if not os.path.isfile(PYTHON_EXE):
    PYTHON_EXE = sys.executable
AGENT_SCRIPT = os.path.join(HERE, "live_agent.py")
STOP_FILE = os.path.join(HERE, "STOP")
PAUSE_FILE = os.path.join(HERE, "PAUSE")
TELEMETRY_FILE = os.path.join(HERE, "ui_telemetry.json")
OVERLAY_HTML = os.path.join(HERE, "overlay", "overlay.html")
OVERLAY_ASSETS = os.path.join(HERE, "overlay", "assets")
ASSET_TYPES = {".png": "image/png", ".gif": "image/gif", ".webp": "image/webp", ".jpg": "image/jpeg", ".svg": "image/svg+xml"}
SETTINGS_FILE = os.path.join(HERE, "stream_settings.json")
LIVE_LOG = os.path.join(HERE, "logs", "live.log")
OVERLAY_PORT = 8790
OVERLAY_URL = f"http://127.0.0.1:{OVERLAY_PORT}/overlay"
DEFAULT_TITLE = "正在训练卫戍协议AI（叙拉古）"
# Log lines worth showing to viewers (the overlay's decision terminal): events, results, round summaries, controls.
# Policy decision lines ("R9 资金11 Lv4 -> 刷新 ...") pass too; the overlay drops them, the telemetry history has them richer.
OVERLAY_LOG_KEYS = ("->", "★", "===", "本局结束", "局结果", "急停", "已启动", "暂停", "恢复", "核对✗", "布阵规划", "布阵终检")

# Calm Arknights palette (after ak.hypergryph.com): near-black neutrals, white type, one sky-cyan accent
INK = "#0f0f0f"  # banner
BG = "#121212"
PANEL = "#181818"
PANEL2 = "#1f1f1f"
FIELD = "#111111"
BORDER = "#2a2a2a"
RULE = "#3a3a3a"
FG = "#f0f0f0"
MUTED = "#9a9a9a"
DIM = "#626262"
ACCENT = "#18d1ff"
ACCENT_HI = "#62e0ff"  # hover
ACCENT_BG = "#0f262d"  # tinted badge background
RED = "#e5534b"
GREEN = "#7cc9a0"
WARN = "#d6b25e"

CN = "Microsoft YaHei UI"
EN = "Bahnschrift"
ENC = "Bahnschrift SemiBold Condensed"  # condensed headings / numbers
MONO = "Consolas"

MODELS = [
]
FOCUSES = [
]


# ---------------- Stream overlay feed ----------------
def _overlay_version() -> int:
    """mtime of overlay.html; the page reloads itself when this changes (no manual refresh in OBS)."""
    try:
        return int(os.path.getmtime(OVERLAY_HTML))
    except OSError:
        return 0


class OverlayFeed:
    """What the Tk loop publishes and the overlay HTTP server reads (from another thread)."""

    def __init__(self, title: str) -> None:
        self.lock = threading.Lock()
        self.title = title
        self.status = "idle"
        self.started_at: float | None = None
        self.telemetry: dict[str, Any] | None = None
        self.telem_mtime = 0.0
        self.logs: collections.deque[str] = collections.deque(maxlen=120)

    @staticmethod
    def worthy(line: str) -> bool:
        return not line.startswith("[UI]") and "直接挪动" not in line and any(k in line for k in OVERLAY_LOG_KEYS)

    def add_logs(self, lines: list[str]) -> None:
        keep = [ln for ln in lines if self.worthy(ln)]
        if keep:
            with self.lock:
                self.logs.extend(keep)

    def seed_from_file(self, path: str) -> None:
        """Last key lines of the previous run, so the ticker is not empty before the agent starts."""
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 64 * 1024))
                tail = f.read().decode("utf-8", errors="replace").splitlines()[1:]
            self.add_logs(tail[-400:])
        except OSError:
            pass

    def update(self, status: str, started_at: float | None, title: str) -> None:
        with self.lock:
            self.status, self.started_at, self.title = status, started_at, title

    def set_telemetry(self, telem: dict[str, Any], mtime: float) -> None:
        with self.lock:
            self.telemetry, self.telem_mtime = telem, mtime

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = time.time()
            return {
                "title": self.title,
                "status": self.status,
                "uptime_s": int(now - self.started_at) if self.started_at else 0,
                "telemetry": self.telemetry,
                "telem_age_s": int(now - self.telem_mtime) if self.telem_mtime else None,
                "logs": list(self.logs)[-60:],
                "ui_ver": _overlay_version(),
            }


def start_overlay_server(feed: OverlayFeed) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/overlay"):
                try:
                    with open(OVERLAY_HTML, "rb") as f:
                        body = f.read()
                except OSError:
                    self._send(404, "overlay/overlay.html 不存在".encode("utf-8"), "text/plain; charset=utf-8")
                    return
                self._send(200, body, "text/html; charset=utf-8")
            elif path == "/api/state":
                body = json.dumps(feed.snapshot(), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            elif path.startswith("/assets/"):
                # images for the overlay (e.g. the dancing Amiya); plain file names only, no sub-paths
                name = path[len("/assets/"):]
                ext = os.path.splitext(name)[1].lower()
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name.startswith(".") or ext not in ASSET_TYPES:
                    self._send(404, b"not found", "text/plain")
                    return
                try:
                    with open(os.path.join(OVERLAY_ASSETS, name), "rb") as f:
                        body = f.read()
                except OSError:
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, body, ASSET_TYPES[ext], cache="max-age=300")
            else:
                self._send(404, b"not found", "text/plain")

    httpd = ThreadingHTTPServer(("127.0.0.1", OVERLAY_PORT), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.3}, daemon=True).start()
    return httpd


def load_settings() -> dict[str, Any]:
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_settings(data: dict[str, Any]) -> None:
    try:
        tmp = SETTINGS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, SETTINGS_FILE)
    except Exception:
        pass


def split_title(t: str) -> tuple[str, str]:
    """'正在训练卫戍协议AI（叙拉古）' -> ('正在训练卫戍协议AI', '（叙拉古）'): the bracketed part is drawn in yellow."""
    for o in ("（", "("):
        i = t.find(o)
        if i > 0:
            return t[:i], t[i:]
    return t, ""


class GarrisonDesktopApp:
    def __init__(self, root: tk.Tk, autostart: bool = False) -> None:
        self.root = root
        # OBS window capture matches this exact title: keep it unchanged
        self.root.title("GarrisonLive · 卫戍协议全自动 AI 控制台")
        self.k = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.root.geometry(f"{min(self.S(1320), sw - 40)}x{min(self.S(880), sh - 80)}")
        self.root.minsize(self.S(1080), self.S(700))
        self.root.configure(bg=BG)

        self.proc: subprocess.Popen | None = None
        self.started_at: float | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.all_logs: list[str] = []
        self._last_telem_mtime: float = 0.0

        self.settings = load_settings()
        self.var_title = tk.StringVar(value=self.settings.get("title") or DEFAULT_TITLE)
        self._title_save_job: str | None = None
        self.feed = OverlayFeed(self.var_title.get())
        self.feed.seed_from_file(LIVE_LOG)
        self.httpd: ThreadingHTTPServer | None = None
        self.overlay_err = ""
        try:
            self.httpd = start_overlay_server(self.feed)
        except OSError as e:
            self.overlay_err = f"端口 {OVERLAY_PORT} 被占用: {e}"

        self._setup_styles()
        self._build_ui()
        self.var_title.trace_add("write", lambda *_a: self._on_title_change())
        self._on_title_change(save=False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        if self.overlay_err:
            self._enqueue_log(f"[UI] 直播叠加层未启动: {self.overlay_err}")
        else:
            self._enqueue_log(f"[UI] 直播叠加层已就绪: {OVERLAY_URL}")

        # Ensure window is always visible & brought to front even if launched from a hidden-window parent
        self.root.update_idletasks()
        self.root.deiconify()
        if os.name == "nt":
            try:
                hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
                ctypes.windll.user32.ShowWindow(hwnd, 5)  # SW_SHOW
                ctypes.windll.user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(250, lambda: self.root.attributes("-topmost", False))

        self._poll_loop()
        if autostart:
            self.root.after(400, self.start_agent)

    def S(self, px: float) -> int:
        """Design pixels (96 DPI) -> screen pixels."""
        return int(round(px * self.k))

    # ---------------- Styles ----------------
    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=PANEL, foreground=FG, fieldbackground=FIELD, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
        style.configure("TCombobox", fieldbackground=FIELD, background=PANEL2, foreground=FG, arrowcolor=MUTED, bordercolor=BORDER, padding=self.S(3))
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", FIELD)],
            foreground=[("readonly", FG)],
            selectbackground=[("readonly", FIELD)],
            selectforeground=[("readonly", FG)],
        )
        self.root.option_add("*TCombobox*Listbox.background", PANEL2)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_BG)
        self.root.option_add("*TCombobox*Listbox.selectForeground", ACCENT)
        self.root.option_add("*TCombobox*Listbox.font", (CN, 9))
        style.configure(
            "Treeview",
            background=FIELD,
            foreground=FG,
            fieldbackground=FIELD,
            rowheight=self.S(25),
            borderwidth=0,
            font=(CN, 9),
        )
        style.configure("Treeview.Heading", background=PANEL2, foreground=MUTED, borderwidth=0, relief="flat", font=(CN, 9, "bold"))
        style.map("Treeview.Heading", background=[("active", PANEL2)])
        style.map("Treeview", background=[("selected", ACCENT_BG)], foreground=[("selected", "#ffffff")])
        style.configure(
            "Vertical.TScrollbar", background=PANEL2, troughcolor=FIELD, bordercolor=FIELD, lightcolor=PANEL2, darkcolor=PANEL2,
            arrowcolor=MUTED, gripcount=0
        )
        # clam paints disabled scrollbars light gray; keep them dark
        style.map("Vertical.TScrollbar", background=[("disabled", PANEL2), ("active", "#333333")], arrowcolor=[("disabled", DIM)])

    # ---------------- Small building blocks ----------------
    def _section(self, parent: tk.Misc, cn: str, en: str, bg: str = PANEL) -> tk.Frame:
        """Section heading: small cyan square, Chinese title, dim condensed English tag."""
        f = tk.Frame(parent, bg=bg)
        tk.Frame(f, bg=ACCENT, width=self.S(6), height=self.S(6)).pack(side="left", padx=(0, self.S(9)))
        tk.Label(f, text=cn, bg=bg, fg=FG, font=(CN, 10, "bold")).pack(side="left")
        tk.Label(f, text="//  " + en, bg=bg, fg=DIM, font=(ENC, 9)).pack(side="left", padx=(self.S(10), 0), pady=(self.S(2), 0))
        return f

    def _panel(self, parent: tk.Misc) -> tk.Frame:
        return tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)

    def _button(self, parent: tk.Misc, text: str, cmd: Any, bg: str, fg: str, abg: str, state: str = "normal") -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            activebackground=abg,
            activeforeground=fg,
            disabledforeground="#5a5a5a",
            relief="flat",
            bd=0,
            padx=self.S(18),
            pady=self.S(7),
            cursor="hand2",
            state=state,
            font=(CN, 10, "bold"),
        )

    # ---------------- Layout ----------------
    def _build_ui(self) -> None:
        S = self.S
        # ---------- 1. Banner: stream title + status + controls ----------
        ban = tk.Frame(self.root, bg=INK)
        ban.pack(fill="x")
        ban_in = tk.Frame(ban, bg=INK)
        ban_in.pack(fill="x", padx=S(22), pady=(S(14), S(13)))

        tb = tk.Frame(ban_in, bg=INK)
        tb.pack(side="left", padx=(0, S(20)))
        trow = tk.Frame(tb, bg=INK)
        trow.pack(anchor="w")
        tk.Frame(trow, bg=ACCENT, width=S(8), height=S(8)).pack(side="left", padx=(0, S(12)))
        self.lbl_title_main = tk.Label(trow, text="", bg=INK, fg=FG, font=(CN, 16, "bold"))
        self.lbl_title_main.pack(side="left")
        self.lbl_title_hl = tk.Label(trow, text="", bg=INK, fg=ACCENT, font=(CN, 16, "bold"))
        self.lbl_title_hl.pack(side="left")
        tk.Label(tb, text="ARKNIGHTS  //  GARRISON PROTOCOL  ·  AI CONSOLE", bg=INK, fg=DIM, font=(ENC, 10)).pack(
            anchor="w", padx=(S(20), 0)
        )

        self.lbl_status = tk.Label(ban_in, text="● 待命", bg=PANEL2, fg=MUTED, font=(CN, 9, "bold"), padx=S(10), pady=S(3))
        self.lbl_status.pack(side="left", padx=(S(4), S(10)))
        self.lbl_pid = tk.Label(ban_in, text="", bg=INK, fg=MUTED, font=(ENC, 11))
        self.lbl_pid.pack(side="left")

        right_h = tk.Frame(ban_in, bg=INK)
        right_h.pack(side="right")
        self.btn_start = self._button(right_h, "▶ 开始行动", self.start_agent, ACCENT, "#0b0b0b", ACCENT_HI)
        self.btn_start.pack(side="left", padx=S(4))
        self.btn_pause = self._button(right_h, "⏸ 暂停", self.toggle_pause, "#262626", FG, "#333333", state="disabled")
        self.btn_pause.pack(side="left", padx=S(4))
        self.btn_stop = self._button(right_h, "■ 急停 (F8)", self.stop_agent, "#9c3d37", "#ffffff", "#b8463f", state="disabled")
        self.btn_stop.pack(side="left", padx=S(4))
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x")

        # ---------- 2. Config bar ----------
        cfg = tk.Frame(self.root, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        cfg.pack(fill="x", padx=S(12), pady=(S(12), 0))
        cfg_in = tk.Frame(cfg, bg=PANEL)
        cfg_in.pack(fill="x", padx=S(8), pady=S(8))

        def _lbl(parent: tk.Frame, cn: str, en: str) -> None:
            tk.Label(parent, text=en, bg=PANEL, fg=DIM, font=(ENC, 9)).pack(side="left", padx=(S(12), S(4)), pady=(S(1), 0))
            tk.Label(parent, text=cn, bg=PANEL, fg=MUTED, font=(CN, 9)).pack(side="left", padx=(0, S(6)))

        _lbl(cfg_in, "模型", "MODEL")
        self.var_model = tk.StringVar(value=MODELS[0][0])
        ttk.Combobox(cfg_in, textvariable=self.var_model, values=[m[0] for m in MODELS], state="readonly", width=28, font=(CN, 9)).pack(side="left")

        _lbl(cfg_in, "策略表", "FOCUS")
        self.var_focus = tk.StringVar(value=FOCUSES[0][0])
        ttk.Combobox(cfg_in, textvariable=self.var_focus, values=[f[0] for f in FOCUSES], state="readonly", width=28, font=(CN, 9)).pack(side="left")

        _lbl(cfg_in, "局数", "GAMES")
        self.var_games = tk.StringVar(value="1")
        tk.Spinbox(
            cfg_in, from_=1, to=50, textvariable=self.var_games, width=4, bg=FIELD, fg=FG, insertbackground=FG, relief="flat",
            buttonbackground=PANEL2, highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT, font=(EN, 10)
        ).pack(side="left")

        self.var_mem = tk.BooleanVar(value=True)
        self.var_second = tk.BooleanVar(value=True)
        self.var_freeze = tk.BooleanVar(value=True)
        self.var_fresh = tk.BooleanVar(value=False)
        tk.Frame(cfg_in, bg=BORDER, width=1, height=S(20)).pack(side="left", padx=(S(16), S(4)))
        for text, var in [
            ("只读内存(--mem)", self.var_mem),
            ("32种子复核", self.var_second),
            ("允许冻结", self.var_freeze),
            ("忽略旧存档", self.var_fresh),
        ]:
            tk.Checkbutton(
                cfg_in, text=text, variable=var, bg=PANEL, fg=FG, selectcolor=FIELD, activebackground=PANEL,
                activeforeground=ACCENT, font=(CN, 9), bd=0, highlightthickness=0
            ).pack(side="left", padx=(S(8), 0))

        # ---------- 3. Stream bar: overlay title + URL ----------
        sb = tk.Frame(self.root, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        sb.pack(fill="x", padx=S(12), pady=(S(6), S(10)))
        sb_in = tk.Frame(sb, bg=PANEL)
        sb_in.pack(fill="x", padx=S(8), pady=S(7))
        tk.Label(sb_in, text="●", bg=PANEL, fg=RED, font=(EN, 8)).pack(side="left", padx=(S(12), S(4)))
        tk.Label(sb_in, text="LIVE", bg=PANEL, fg=DIM, font=(ENC, 9)).pack(side="left", padx=(0, S(4)))
        tk.Label(sb_in, text="直播标题", bg=PANEL, fg=MUTED, font=(CN, 9)).pack(side="left", padx=(0, S(6)))
        tk.Entry(
            sb_in, textvariable=self.var_title, width=34, bg=FIELD, fg=FG, insertbackground=FG, relief="flat",
            highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT, font=(CN, 10)
        ).pack(side="left", ipady=S(2))
        tk.Label(sb_in, text="OVERLAY", bg=PANEL, fg=DIM, font=(ENC, 9)).pack(side="left", padx=(S(20), S(4)))
        tk.Label(sb_in, text="叠加层", bg=PANEL, fg=MUTED, font=(CN, 9)).pack(side="left", padx=(0, S(6)))
        tk.Label(sb_in, text=OVERLAY_URL, bg=PANEL, fg=ACCENT if not self.overlay_err else RED, font=(EN, 9)).pack(side="left")
        tk.Button(
            sb_in, text="复制地址", command=self._copy_overlay_url, bg=PANEL2, fg=FG, activebackground=RULE, activeforeground=ACCENT,
            relief="flat", bd=0, padx=S(10), pady=S(2), cursor="hand2", font=(CN, 9)
        ).pack(side="left", padx=(S(10), 0))
        self.lbl_overlay = tk.Label(
            sb_in, text=("✗ " + self.overlay_err) if self.overlay_err else "OBS 浏览器源 · 1920×1080",
            bg=PANEL, fg=RED if self.overlay_err else DIM, font=(CN, 8)
        )
        self.lbl_overlay.pack(side="left", padx=(S(10), 0))

        # ---------- 4. Main vertical split (top: state + model / bottom: live log) ----------
        v_pane = tk.PanedWindow(self.root, orient="vertical", bg=BG, sashwidth=S(8), sashrelief="flat", bd=0)
        v_pane.pack(fill="both", expand=True, padx=S(12), pady=(0, S(12)))

        top_area = tk.Frame(v_pane, bg=BG)
        v_pane.add(top_area, minsize=S(340), height=S(460))
        top_area.columnconfigure(0, weight=11)
        top_area.columnconfigure(1, weight=10)
        top_area.rowconfigure(0, weight=1)

        # --- Left panel: live match state ---
        left_p = self._panel(top_area)
        left_p.grid(row=0, column=0, sticky="nsew", padx=(0, S(5)))

        lh = tk.Frame(left_p, bg=PANEL)
        lh.pack(fill="x", padx=S(12), pady=(S(10), S(6)))
        self._section(lh, "作战态势", "BATTLE STATUS").pack(side="left")
        self.lbl_mem_badge = tk.Label(lh, text="等待同步", bg=PANEL2, fg=MUTED, font=(CN, 8, "bold"), padx=S(8), pady=S(2))
        self.lbl_mem_badge.pack(side="right")

        stats_f = tk.Frame(left_p, bg=PANEL)
        stats_f.pack(fill="x", padx=S(12), pady=S(4))
        self.stat_vars: dict[str, tk.StringVar] = {}
        stat_defs = [
            ("round", "回合", "ROUND"),
            ("phase", "阶段", "PHASE"),
            ("lp", "生命值", "LIFE"),
            ("gold", "资金", "FUNDS"),
            ("lv", "商店等级", "SHOP"),
            ("up", "升本费", "UPGRADE"),
        ]
        for idx, (key, title, en) in enumerate(stat_defs):
            stats_f.columnconfigure(idx, weight=1, uniform="stat")
            box = tk.Frame(stats_f, bg=PANEL2)
            box.grid(row=0, column=idx, sticky="nsew", padx=S(2))
            hdr = tk.Frame(box, bg=PANEL2)
            hdr.pack(fill="x", padx=S(10), pady=(S(6), 0))
            tk.Label(hdr, text=en, bg=PANEL2, fg=DIM, font=(ENC, 9)).pack(side="left")
            tk.Label(hdr, text=title, bg=PANEL2, fg=MUTED, font=(CN, 8)).pack(side="right")
            v = tk.StringVar(value="-")
            self.stat_vars[key] = v
            tk.Label(box, textvariable=v, bg=PANEL2, fg=FG, font=(ENC, 19)).pack(anchor="w", padx=S(10), pady=(0, S(5)))

        self.var_meta = tk.StringVar(value="首领: -  |  地图: -  |  策略: -  |  主盟约: -")
        tk.Label(left_p, textvariable=self.var_meta, bg=PANEL, fg=MUTED, font=(CN, 9), anchor="w", justify="left").pack(
            fill="x", padx=S(14), pady=(S(6), S(4))
        )

        # Shop slots
        self._section(left_p, "当前商店", "SHOP").pack(anchor="w", padx=S(12), pady=(S(6), S(4)))
        self.shop_frame = tk.Frame(left_p, bg=PANEL)
        self.shop_frame.pack(fill="x", padx=S(12), pady=(0, S(6)))
        self.shop_labels: list[tuple[tk.Frame, tk.Label, tk.Label]] = []
        for i in range(6):
            self.shop_frame.columnconfigure(i, weight=1, uniform="shop")
            sf = tk.Frame(self.shop_frame, bg=PANEL2, highlightthickness=1, highlightbackground=BORDER)
            sf.grid(row=0, column=i, sticky="nsew", padx=S(2))
            l1 = tk.Label(sf, text="-", bg=PANEL2, fg=FG, font=(CN, 9, "bold"))
            l1.pack(anchor="w", padx=S(6), pady=(S(4), 0))
            l2 = tk.Label(sf, text="", bg=PANEL2, fg=MUTED, font=(CN, 8))
            l2.pack(anchor="w", padx=S(6), pady=(0, S(4)))
            self.shop_labels.append((sf, l1, l2))

        # Board & bench & items
        self._section(left_p, "部署阵容 / 备战区 / 装备", "DEPLOYMENT").pack(anchor="w", padx=S(12), pady=(S(6), S(4)))
        self.txt_board = tk.Text(
            left_p,
            height=5,
            bg=FIELD,
            fg=FG,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER,
            font=(CN, 9),
            wrap="word",
            state="disabled",
            padx=S(8),
            pady=S(6),
        )
        self.txt_board.tag_config("gold", foreground=ACCENT)
        self.txt_board.tag_config("head", foreground=MUTED)
        self.txt_board.pack(fill="both", expand=True, padx=S(12), pady=(0, S(6)))

        self.var_bonds = tk.StringVar(value="已叠层盟约: -")
        self.lbl_bonds = tk.Label(left_p, textvariable=self.var_bonds, bg=PANEL, fg="#c8c8c8", font=(CN, 9), anchor="w", justify="left", wraplength=S(600))
        self.lbl_bonds.pack(fill="x", padx=S(14), pady=(0, S(10)))

        # --- Right panel: RL model real-time output ---
        right_p = self._panel(top_area)
        right_p.grid(row=0, column=1, sticky="nsew", padx=(S(5), 0))

        rh = tk.Frame(right_p, bg=PANEL)
        rh.pack(fill="x", padx=S(12), pady=(S(10), S(6)))
        self._section(rh, "PRTS 决策核心", "AI DECISION").pack(side="left")
        self.var_latest_ts = tk.StringVar(value="-")
        tk.Label(rh, textvariable=self.var_latest_ts, bg=PANEL, fg=MUTED, font=(ENC, 11)).pack(side="right")

        # Highlighted latest decision box
        LAT = "#131313"
        lat_o = tk.Frame(right_p, bg=LAT, highlightthickness=1, highlightbackground=BORDER)
        lat_o.pack(fill="x", padx=S(12), pady=(S(2), S(8)))
        tk.Frame(lat_o, bg=ACCENT, width=S(2)).pack(side="left", fill="y")
        lat = tk.Frame(lat_o, bg=LAT)
        lat.pack(side="left", fill="both", expand=True)
        lat_top = tk.Frame(lat, bg=LAT)
        lat_top.pack(fill="x", padx=S(12), pady=(S(8), S(2)))
        self.var_latest_desc = tk.StringVar(value="等待模型输出...")
        tk.Label(lat_top, textvariable=self.var_latest_desc, bg=LAT, fg="#ffffff", font=(CN, 15, "bold")).pack(side="left")
        self.var_latest_conf = tk.StringVar(value="")
        tk.Label(lat_top, textvariable=self.var_latest_conf, bg=LAT, fg=ACCENT, font=(ENC, 24)).pack(side="right")

        self.var_latest_sub = tk.StringVar(value="来源: -  |  Value: -  |  耗时: -  |  核对: -")
        tk.Label(lat, textvariable=self.var_latest_sub, bg=LAT, fg=MUTED, font=(CN, 9)).pack(anchor="w", padx=S(12), pady=(0, S(6)))

        # Top-3 probability bars
        self.top3_rows: list[tuple[tk.Label, tk.Canvas, int, tk.Label]] = []
        self._top_probs: list[float] = [0.0, 0.0, 0.0]
        bars_f = tk.Frame(lat, bg=LAT)
        bars_f.pack(fill="x", padx=S(12), pady=(0, S(10)))
        bar_h = S(3)
        for idx in range(3):
            row = tk.Frame(bars_f, bg=LAT)
            row.pack(fill="x", pady=S(2))
            lb = tk.Label(row, text="-", width=22, anchor="w", bg=LAT, fg=FG if idx == 0 else MUTED, font=(CN, 9))
            lb.pack(side="left")
            cv = tk.Canvas(row, height=bar_h, bg="#262626", highlightthickness=0)
            cv.pack(side="left", fill="x", expand=True, padx=S(8))
            rect = cv.create_rectangle(0, 0, 0, bar_h, fill=ACCENT if idx == 0 else "#5a5a5a", width=0)
            cv.bind("<Configure>", lambda _e: self._redraw_bars())
            pct = tk.Label(row, text="0%", width=5, anchor="e", bg=LAT, fg=MUTED, font=(ENC, 10))
            pct.pack(side="right")
            self.top3_rows.append((lb, cv, rect, pct))

        # Decision history table
        self._section(right_p, "决策记录", "DECISION LOG").pack(anchor="w", padx=S(12), pady=(S(2), S(4)))
        cols = ("ts", "rnd", "gold", "desc", "conf", "rule", "ok")
        tree_wrap = tk.Frame(right_p, bg=PANEL)
        tree_wrap.pack(fill="both", expand=True, padx=S(12), pady=(0, S(10)))
        self.tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", selectmode="browse")
        headers = [("ts", "时间", 64), ("rnd", "回合", 44), ("gold", "资金", 42), ("desc", "模型动作", 175), ("conf", "置信度", 56), ("rule", "来源", 62), ("ok", "核对", 44)]
        for cid, title, w in headers:
            self.tree.heading(cid, text=title)
            self.tree.column(cid, width=S(w), anchor="center" if cid != "desc" else "w")
        self.tree.tag_configure("odd", background="#161616")
        self.tree.tag_configure("bad", foreground=RED)
        sb_t = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb_t.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb_t.pack(side="right", fill="y")

        # ---------- 5. Bottom live log console ----------
        log_p = self._panel(v_pane)
        v_pane.add(log_p, minsize=S(180))

        log_hdr = tk.Frame(log_p, bg=PANEL)
        log_hdr.pack(fill="x", padx=S(12), pady=(S(8), S(6)))
        self._section(log_hdr, "实时运行日志", "OPERATION LOG").pack(side="left")

        log_tools = tk.Frame(log_hdr, bg=PANEL)
        log_tools.pack(side="right")
        self.var_filter = tk.StringVar(value="全部关键日志")
        cb_flt = ttk.Combobox(
            log_tools,
            textvariable=self.var_filter,
            values=["全部关键日志", "仅决策与核对", "仅内存与布阵"],
            state="readonly",
            width=14,
            font=(CN, 9),
        )
        cb_flt.pack(side="left", padx=S(4))
        cb_flt.bind("<<ComboboxSelected>>", lambda _e: self._rerender_logs())

        self.var_autoscroll = tk.BooleanVar(value=True)
        tk.Checkbutton(
            log_tools, text="自动滚底", variable=self.var_autoscroll, bg=PANEL, fg=MUTED, selectcolor=FIELD,
            activebackground=PANEL, activeforeground=ACCENT, font=(CN, 9), bd=0, highlightthickness=0
        ).pack(side="left", padx=S(6))

        tk.Button(
            log_tools, text="清空日志", command=self.clear_logs, bg=PANEL2, fg=FG, activebackground=RULE, activeforeground=ACCENT,
            relief="flat", bd=0, padx=S(10), pady=S(2), cursor="hand2", font=(CN, 9)
        ).pack(side="left", padx=S(2))

        log_wrap = tk.Frame(log_p, bg=PANEL)
        log_wrap.pack(fill="both", expand=True, padx=S(12), pady=(0, S(10)))
        self.txt_log = tk.Text(
            log_wrap,
            bg="#0e0e0e",
            fg="#cfcfcf",
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER,
            font=(MONO, 10),
            wrap="word",
            state="disabled",
            padx=S(8),
            pady=S(6),
        )
        self.txt_log.tag_config("mem", foreground=ACCENT)
        self.txt_log.tag_config("ok", foreground=GREEN)
        self.txt_log.tag_config("err", foreground=RED)
        self.txt_log.tag_config("warn", foreground=WARN)
        sb_l = ttk.Scrollbar(log_wrap, orient="vertical", command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=sb_l.set)
        self.txt_log.pack(side="left", fill="both", expand=True)
        sb_l.pack(side="right", fill="y")

    # ---------- Stream title / overlay ----------
    def _on_title_change(self, save: bool = True) -> None:
        t = self.var_title.get()
        main, hl = split_title(t)
        self.lbl_title_main.configure(text=main)
        self.lbl_title_hl.configure(text=hl)
        self.feed.update(self._status_str(), self.started_at if self._is_running() else None, t)
        if not save:
            return
        if self._title_save_job is not None:
            self.root.after_cancel(self._title_save_job)
        self._title_save_job = self.root.after(600, self._save_title)

    def _save_title(self) -> None:
        self._title_save_job = None
        self.settings["title"] = self.var_title.get()
        save_settings(self.settings)

    def _copy_overlay_url(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(OVERLAY_URL)
        self.lbl_overlay.configure(text="✓ 已复制", fg=GREEN)
        self.root.after(1500, lambda: self.lbl_overlay.configure(text="OBS 浏览器源 · 1920×1080", fg=DIM))

    # ---------- Agent Process Lifecycle ----------
    def _is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _status_str(self) -> str:
        if not self._is_running():
            return "idle"
        return "paused" if os.path.exists(PAUSE_FILE) else "running"

    def _enqueue_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        if (
            clean.startswith("x: ")
            or clean.startswith("after convert,")
            or clean.startswith("product: MuMuPlayer")
            or clean.startswith("nemu_connect ")
            or clean == "connect not same day"
        ):
            return
        self.log_queue.put(clean)

    def _reader_worker(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._enqueue_log(line)
        except Exception as e:
            self._enqueue_log(f"[UI] 日志流结束: {e}")
        finally:
            rc = proc.wait()
            self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] ■ 进程已退出 (code={rc})")

    def start_agent(self) -> None:
        if self._is_running():
            if os.path.exists(PAUSE_FILE):
                try:
                    os.remove(PAUSE_FILE)
                except OSError:
                    pass
                self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] ▶ 已恢复运行")
            return

        for f in (STOP_FILE, PAUSE_FILE):
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass

        policy_url = dict(MODELS).get(self.var_model.get(), MODELS[0][1])
        focus_path = dict(FOCUSES).get(self.var_focus.get(), FOCUSES[0][1])
        games = max(1, int(self.var_games.get() or "1"))

        cmd = [
            PYTHON_EXE,
            "-u",
            AGENT_SCRIPT,
            "play",
            "--backend",
            "mumu",
            "--level",
            "18",
            "--instance",
            "0",
            "--focus",
            focus_path,
            "--policy-url",
            policy_url,
            "--games",
            str(games),
        ]
        if self.var_mem.get():
            cmd.append("--mem")
        if self.var_freeze.get():
            cmd.append("--allow-freeze")
        if self.var_second.get():
            cmd.append("--second-look")
        if self.var_fresh.get():
            cmd.append("--fresh")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(
            cmd,
            cwd=HERE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.started_at = time.time()
        self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] ▶ 已启动全自动代理 (PID={self.proc.pid})")
        threading.Thread(target=self._reader_worker, args=(self.proc,), daemon=True).start()

    def toggle_pause(self) -> None:
        if not self._is_running():
            return
        if os.path.exists(PAUSE_FILE):
            try:
                os.remove(PAUSE_FILE)
            except OSError:
                pass
            self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] ▶ 已请求恢复运行")
        else:
            with open(PAUSE_FILE, "w", encoding="utf-8") as f:
                f.write(str(time.time()))
            self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] ⏸ 已请求暂停（当前步骤完成后暂停）")

    def stop_agent(self) -> None:
        with open(STOP_FILE, "w", encoding="utf-8") as f:
            f.write(str(time.time()))
        if os.path.exists(PAUSE_FILE):
            try:
                os.remove(PAUSE_FILE)
            except OSError:
                pass
        proc = self.proc
        if proc is not None and proc.poll() is None:
            self._enqueue_log(f"[{time.strftime('%H:%M:%S')}] ■ 已触发急停，正在安全停止...")

            def _cleanup() -> None:
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                finally:
                    if os.path.exists(STOP_FILE):
                        try:
                            os.remove(STOP_FILE)
                        except OSError:
                            pass

            threading.Thread(target=_cleanup, daemon=True).start()
        else:
            if os.path.exists(STOP_FILE):
                try:
                    os.remove(STOP_FILE)
                except OSError:
                    pass

    def clear_logs(self) -> None:
        self.all_logs.clear()
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def _matches_filter(self, line: str) -> bool:
        flt = self.var_filter.get()
        if flt == "仅决策与核对":
            return any(k in line for k in ("->", "[核对", "铃兰指令", "公式", "本局结束"))
        if flt == "仅内存与布阵":
            return any(k in line for k in ("[MEM]", "布阵", "零抓起", "穿戴装备", "模拟器预计", "多种子复核"))
        return True

    def _line_tag(self, line: str) -> str:
        if any(k in line for k in ("[核对✗]", "失败", "异常", "Error", "急停")):
            return "err"
        if "[MEM]" in line:
            return "mem"
        if any(k in line for k in ("[核对✓]", "铃兰指令", "布阵规划", "模拟器预计", "布阵终检✓")):
            return "ok"
        if "⏸" in line or "⚠" in line:
            return "warn"
        return ""

    def _append_log_lines(self, lines: list[str]) -> None:
        if not lines:
            return
        self.txt_log.configure(state="normal")
        for ln in lines:
            if not self._matches_filter(ln):
                continue
            tag = self._line_tag(ln)
            self.txt_log.insert("end", ln + "\n", (tag,) if tag else ())
        # Cap buffer at 1500 lines
        nlines = int(self.txt_log.index("end-1c").split(".")[0])
        if nlines > 1500:
            self.txt_log.delete("1.0", f"{nlines - 1200}.0")
        if self.var_autoscroll.get():
            self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def _rerender_logs(self) -> None:
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")
        self._append_log_lines(self.all_logs[-1000:])

    def _render_telemetry(self, t: dict[str, Any]) -> None:
        ph_map = {"prep": "休整", "layout": "布阵", "battle": "战斗"}
        self.stat_vars["round"].set(f"R{t['round']}" if t.get("round") else "-")
        self.stat_vars["phase"].set(ph_map.get(t.get("phase", ""), t.get("phase") or "-"))
        self.stat_vars["lp"].set(str(t["lp"]) if t.get("lp") is not None else "-")
        self.stat_vars["gold"].set(str(t["gold"]) if t.get("gold") is not None else "-")
        self.stat_vars["lv"].set(f"Lv.{t['shop_level']}" if t.get("shop_level") else "-")
        self.stat_vars["up"].set(str(t["upgrade_cost"]) if t.get("upgrade_cost") is not None else "-")

        if t.get("mem_on"):
            self.lbl_mem_badge.configure(text="MEM 只读内存同步 ✓", bg=ACCENT_BG, fg=ACCENT)
        else:
            self.lbl_mem_badge.configure(text="VISION 视觉模式", bg=PANEL2, fg=MUTED)

        frz = "  |  ❄ 已冻结" if t.get("frozen") else ""
        focus_s = t.get("focus") or "-"
        if t.get("second"):
            focus_s += f" + {t['second']}"
        self.var_meta.set(
            f"首领: {t.get('boss') or '-'}  |  地图: {t.get('stage') or '-'}  |  策略: {t.get('band') or '-'}  |  主盟约: {focus_s}{frz}"
        )

        # Shop cards
        cards = t.get("cards") or []
        for i, (sf, l1, l2) in enumerate(self.shop_labels):
            if i < len(cards):
                c = cards[i]
                if c.get("empty"):
                    sf.configure(highlightbackground=BORDER)
                    l1.configure(text="已购空", fg=DIM)
                    l2.configure(text="-")
                else:
                    sf.configure(highlightbackground=ACCENT if t.get("frozen") else BORDER)
                    l1.configure(text=c.get("name") or "-", fg=FG)
                    kind = "干员" if c.get("op") else "装备"
                    l2.configure(text=f"{kind} · {c.get('cost', '?')}币", fg=MUTED if c.get("op") else DIM)
            else:
                sf.configure(highlightbackground=BORDER)
                l1.configure(text="-", fg=DIM)
                l2.configure(text="")

        # Board / Bench / Items text (elite operators in accent cyan)
        self.txt_board.configure(state="normal")
        self.txt_board.delete("1.0", "end")
        board = t.get("board") or []
        bench = t.get("bench") or []
        self.txt_board.insert("end", f"场上 ({len(board)})  ", ("head",))
        for u in board:
            pos = f"@{u['cell'][0]},{u['cell'][1]}" if u.get("cell") else ""
            eq = f"[{','.join(u['items'])}]" if u.get("items") else ""
            if u.get("golden"):
                self.txt_board.insert("end", f"★{u['name']}", ("gold",))
                self.txt_board.insert("end", f"{pos}{eq}   ")
            else:
                self.txt_board.insert("end", f"{u['name']}{pos}{eq}   ")
        if not board:
            self.txt_board.insert("end", "无")
        self.txt_board.insert("end", f"\n备战 ({len(bench)})  ", ("head",))
        for u in bench:
            if u.get("golden"):
                self.txt_board.insert("end", f"★{u['name']}   ", ("gold",))
            else:
                self.txt_board.insert("end", f"{u['name']}   ")
        if not bench:
            self.txt_board.insert("end", "无")
        it_parts = t.get("hand_items") or []
        if it_parts:
            self.txt_board.insert("end", f"\n装备 ({len(it_parts)})  ", ("head",))
            self.txt_board.insert("end", "   ".join(it_parts))
        self.txt_board.configure(state="disabled")

        bonds_s = "  ".join(f"{b['name']}{b['layers']}层" for b in (t.get("bonds") or [])) or "暂无"
        pred = t.get("pred")
        pred_s = f"   |   R{pred['round']} 模拟预计漏怪: {pred['lost']}" if pred else ""
        self.var_bonds.set(f"已叠层盟约: {bonds_s}{pred_s}")

        # Latest RL decision + Top-3 bars
        lat = t.get("latest")
        if lat:
            self.var_latest_ts.set(f"{lat.get('ts', '')} · R{lat.get('round', '?')}")
            self.var_latest_desc.set(lat.get("desc") or "-")
            self.var_latest_conf.set(f"{round((lat.get('conf') or 0) * 100)}%")
            v_str = "✓ 通过" if lat.get("verified") is True else ("✗ 失败" if lat.get("verified") is False else "执行中...")
            val_s = f"  |  Value: {lat['value']}" if lat.get("value") is not None else ""
            ms_s = f"  |  耗时: {lat['rtt_ms']}ms" if lat.get("rtt_ms") is not None else ""
            self.var_latest_sub.set(f"来源: {lat.get('rule') or 'policy'}{val_s}{ms_s}  |  核对: {v_str}")

            tops = lat.get("top") or []
            for idx, (lb, _cv, _rect, pct) in enumerate(self.top3_rows):
                if idx < len(tops):
                    p = max(0.0, min(1.0, float(tops[idx].get("prob", 0.0))))
                    lb.configure(text=tops[idx].get("desc", "-"))
                    pct.configure(text=f"{round(p * 100)}%")
                else:
                    p = 0.0
                    lb.configure(text="-")
                    pct.configure(text="")
                self._top_probs[idx] = p
            self._redraw_bars()

        # History table
        self.tree.delete(*self.tree.get_children())
        for i, h in enumerate(t.get("history") or []):
            ok_s = "✓" if h.get("verified") is True else ("✗" if h.get("verified") is False else "…")
            tags = ("odd",) if i % 2 else ()
            if h.get("verified") is False:
                tags = tags + ("bad",)
            self.tree.insert(
                "",
                "end",
                values=(
                    h.get("ts", ""),
                    f"R{h.get('round', '?')}",
                    h.get("gold", "-"),
                    h.get("desc", ""),
                    f"{round((h.get('conf') or 0) * 100)}%",
                    h.get("rule", ""),
                    ok_s,
                ),
                tags=tags,
            )

    def _redraw_bars(self) -> None:
        """Bar length = probability x the canvas's real width (known only after layout, so also redrawn on resize)."""
        for (_lb, cv, rect, _pct), p in zip(self.top3_rows, self._top_probs):
            cv.coords(rect, 0, 0, int(cv.winfo_width() * p), int(cv.cget("height")))

    def _poll_loop(self) -> None:
        # 1. Drain log queue
        batch: list[str] = []
        while True:
            try:
                batch.append(self.log_queue.get_nowait())
            except queue.Empty:
                break
        if batch:
            self.all_logs.extend(batch)
            if len(self.all_logs) > 2500:
                self.all_logs = self.all_logs[-2000:]
            self._append_log_lines(batch)
            self.feed.add_logs(batch)

        # 2. Refresh status & buttons
        st = self._status_str()
        if st == "running":
            self.lbl_status.configure(text="● 运行中", bg=ACCENT_BG, fg=ACCENT)
            self.btn_start.configure(state="disabled")
            self.btn_pause.configure(state="normal", text="⏸ 暂停", bg="#2c2c2c", fg=FG, activebackground="#383838", activeforeground=FG)
            self.btn_stop.configure(state="normal")
        elif st == "paused":
            self.lbl_status.configure(text="● 已暂停", bg="#2a2618", fg=WARN)
            self.btn_start.configure(state="normal")
            self.btn_pause.configure(state="normal", text="▶ 继续", bg=ACCENT, fg="#0b0b0b", activebackground=ACCENT_HI, activeforeground="#0b0b0b")
            self.btn_stop.configure(state="normal")
        else:
            self.lbl_status.configure(text="● 待命", bg=PANEL2, fg=MUTED)
            self.btn_start.configure(state="normal")
            self.btn_pause.configure(state="disabled", text="⏸ 暂停", bg="#1f1f1f", fg=FG)
            self.btn_stop.configure(state="disabled")
        self.btn_stop.configure(bg="#9c3d37" if st != "idle" else "#241b1a")
        self.btn_start.configure(bg=ACCENT if st != "running" else "#13343d")

        if self._is_running() and self.proc is not None and self.started_at:
            el = int(time.time() - self.started_at)
            self.lbl_pid.configure(text=f"PID {self.proc.pid} · {el // 3600:02d}:{el % 3600 // 60:02d}:{el % 60:02d}")
        else:
            self.lbl_pid.configure(text="")
        self.feed.update(st, self.started_at if self._is_running() else None, self.var_title.get())

        # 3. Refresh telemetry file if updated
        if os.path.isfile(TELEMETRY_FILE):
            try:
                mt = os.path.getmtime(TELEMETRY_FILE)
                if mt != self._last_telem_mtime:
                    self._last_telem_mtime = mt
                    with open(TELEMETRY_FILE, encoding="utf-8") as f:
                        telem = json.load(f)
                    self.feed.set_telemetry(telem, mt)
                    self._render_telemetry(telem)
            except Exception:
                pass

        self.root.after(200, self._poll_loop)

    def _on_close(self) -> None:
        if self._is_running():
            self.stop_agent()
            time.sleep(0.3)
        if self._title_save_job is not None:
            self._save_title()
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    ap = argparse.ArgumentParser(description="GarrisonLive Native Desktop UI")
    ap.add_argument("--autostart", action="store_true", help="Automatically start full-auto agent on open")
    ap.add_argument("--model", type=int, default=0, help="preselect MODELS[N] (12-10 Claude)")
    ap.add_argument("--focus", type=int, default=0, help="preselect FOCUSES[N] (12-10 Claude)")
    args = ap.parse_args()

    root = tk.Tk()
    app = GarrisonDesktopApp(root, autostart=args.autostart)
    # set before mainloop, so before the autostart callback (after 400 ms) reads them
    app.var_model.set(MODELS[max(0, min(args.model, len(MODELS) - 1))][0])
    app.var_focus.set(FOCUSES[max(0, min(args.focus, len(FOCUSES) - 1))][0])
    root.mainloop()


if __name__ == "__main__":
    main()
