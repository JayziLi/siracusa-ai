"""Bind an isolated OPS15 Siracusa (AttnNet + Suzuran) session to GarrisonLive."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # before numpy: it sets 740 MB aside for 32 threads that nothing here uses

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LIVE = ROOT / "garrison_live"
RUN = ROOT / "run"                 # logs, screenshots and the state of the game
FOCUS = RUN / "focus_ops15.json"
MODEL_CFG = ROOT / "model.json"
REPO = ROOT / "v042/Stronghold-Protocol"
DATA = REPO / "data/versions/act3autochess-v3_1_1"
MAIN = "siracusaShip"
BAND = "band_gain"
PROFILE = "铃兰 × 叙拉古 · 规程 20"

DEFAULT_CKPT = ROOT / "../model/siracusa-v23.pt"
PYTHON = os.environ.get("OPS15_PYTHON") or sys.executable.replace("pythonw.exe", "python.exe")      # the one that has torch
DEFAULT_FRONT = "14"
DEFAULT_BLIND = True
DEFAULT_DIY = "none"

if str(LIVE) not in sys.path:
    sys.path.insert(0, str(LIVE))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


def room():
    """GB of memory that Windows can still promise (the commit charge: what it runs out of here, long before the RAM is full)"""
    import ctypes
    from ctypes import wintypes as w

    class Status(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("load", w.DWORD), *((k, ctypes.c_ulonglong) for k in ("ram", "ram_free", "commit", "commit_free", "virtual", "virtual_free", "more"))]
    s = Status(size=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise ctypes.WinError()
    return s.commit_free / 2 ** 30


START, NEXT, KEEP = 12., 9.5, 8.    # GB that must be free: before offline games begin, for each further process, and while they run (8: the training asked for it on 12-20)


def enough(free=room):
    """before anything is loaded for offline games"""
    if free() < START:
        raise SystemExit(f"可提交内存只剩 {free():.1f} GB（要有 {START:.0f} GB 才开），没有开始")


def look_after(start, n, free=room, every=.5, apart=8.):
    """Runs n offline processes (start(i) -> Popen) and gives their exit codes. On 12-19 22:49 four of them took the last memory, and the
    training of another session crashed with its evaluation. So: not without room, one after the other, and all of them end when it gets scarce."""
    import time
    ps, next_at = [], 0.
    while len(ps) < n or any(q.poll() is None for q in ps):
        if free() < KEEP:
            for q in ps:
                if q.poll() is None:            # with everything it has started
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(q.pid)], capture_output=True)
            raise SystemExit(f"可提交内存低于 {KEEP:.0f} GB，离线测试已全部停下，免得拖垮别的程序。打完的局都留着，同一个名字再跑会接着打")
        if len(ps) < n and time.monotonic() >= next_at and free() >= NEXT:
            ps.append(start(len(ps)))
            next_at = time.monotonic() + apart      # what one takes shows after a few seconds
        time.sleep(every)
    return [q.returncode for q in ps]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def model_config():
    """Return active checkpoint & rule switches. Editable via model.json or env."""
    cfg = {
        "name": "V23 · 叙拉古",
        "checkpoint": str(DEFAULT_CKPT),
        "front": DEFAULT_FRONT,
        "blind": DEFAULT_BLIND,
        "diy": DEFAULT_DIY,
        "places": {},
    }
    if MODEL_CFG.is_file():
        user = read(MODEL_CFG)
        for k in ("name", "checkpoint", "front", "blind", "diy", "places"):
            if k in user and user[k] is not None:
                cfg[k] = user[k]
    if os.environ.get("OPS15_MODEL"):
        cfg["checkpoint"] = os.environ["OPS15_MODEL"]
    if os.environ.get("OPS15_FRONT") is not None:
        cfg["front"] = os.environ["OPS15_FRONT"]
    ckpt = Path(cfg["checkpoint"])
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    cfg["checkpoint"] = str(ckpt.resolve())
    if os.environ.get("OPS15_PLACES"):          # to try weights out before they are written into model.json
        cfg["places"] = json.loads(os.environ["OPS15_PLACES"])
    cfg["places"] = {r: str((ROOT / f).resolve()) for r, f in cfg["places"].items() if f}
    return cfg


def check_device():
    """Preflight strictly read-only MuMu memory access without scanning or sending input."""
    from mumu_bridge import mem_reader
    pid = mem_reader.find_mumu_pid()
    rights = mem_reader.PROCESS_QUERY_INFORMATION | mem_reader.PROCESS_VM_READ
    handle = mem_reader._k32.OpenProcess(rights, False, pid)
    if not handle:
        code = mem_reader.ctypes.get_last_error()
        raise PermissionError(f"Windows 错误 {code}，当前进程不能只读连接 MuMu，未发送触控")
    mem_reader._k32.CloseHandle(handle)
    return pid


def training_account():
    """The operators as the model was trained with them: {chess id: skill 1-3} and {char id: potential, cultivation}, both read from the
    game's memory. An operator that the first one does not name has the simulator's default skill."""
    cfg = read(ROOT / "config/env.json")["config"]
    return read(ROOT / cfg["SP_LOADOUT"]), read(ROOT / cfg["SP_OPS"])["ops"]


def prepare():
    for sub in ("logs", "runs", "night_watch"):
        (RUN / sub).mkdir(parents=True, exist_ok=True)
    cfg = model_config()
    if not MODEL_CFG.is_file():
        MODEL_CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # Reuse the exact verified real-account loadout and operator training data from OPS15.
    env_ref = read(ROOT / "config/env.json")
    skills = read(ROOT / env_ref["config"]["SP_LOADOUT"])
    chess = read(DATA / "chess.json")
    profile = dict(
        setting="OPS15_siracusa_attn",
        mains=[MAIN],
        seconds=env_ref["args"][env_ref["args"].index("--second") + 1].split(","),
        band=BAND,
        hi=env_ref["weights"],
        pack=read(ROOT / env_ref["config"]["SP_PACK"]),
        loadout={chess[k]["name"]: v for k, v in skills.items() if k in chess},
    )
    encoded = json.dumps(profile, ensure_ascii=False, indent=1)
    if not FOCUS.exists() or FOCUS.read_text(encoding="utf8") != encoded:
        tmp = FOCUS.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(encoded, encoding="utf8")
        tmp.replace(FOCUS)
    return cfg


def bridge_env(places, cfg):
    """Exact AlphaArk + OPS15 environment variables required by ops15_bridge.mjs. places: the servers of places.py ({}: none is needed)."""
    port = {r: str(x["port"]) for r, x in places.items()}
    return {
        "OPS12_PORT": port.get("normal", "0"),
        "OPS15_PORT_LEAD": port.get("lead", "0"),
        "OPS15_PORT_TOLD": port.get("told", "0"),
        "OPS15_LIVE_LAYOUT": str(LIVE / "layout_bridge.mjs"),
        "OPS15_MAIN": MAIN,
        "OPS15_FRONT": str(cfg["front"]),
        "OPS15_BLIND": "1" if cfg["blind"] else "0",
        "SP_REPO": str(REPO),
        "ECON_VERSION": "act3autochess@V3_1_1",
        "ECON_MORPHFEAT": "1",
        "ECON_NO_ITEM_SELL": "1",
        "ECON_OFFER_WAIT": "1",
        "SH_ITEM_ROW": "1",
        "ECON_OFFER_FEAT": "1",
        "ECON_MERGE_FEAT": "1",
        "SH_MAP_FEAT": "1",
        "SH_OFFER_LOCK": "1",
    }


@contextmanager
def models(cfg_override=None, urgent=False):
    """One CPU-only inference child per session (never touches GPU). urgent: a real game waits for its answers, so it goes before the
    evaluations that fill the cores (below normal it took 4-8 s instead of 5 ms an answer, 12-19). Checks and parity runs stay below."""
    cfg = prepare()
    if cfg_override:
        cfg.update(cfg_override)
    ckpt = Path(cfg["checkpoint"])
    if not ckpt.is_file():
        raise FileNotFoundError(f"找不到叙拉古模型权重: {ckpt}")
    for role, f in cfg["places"].items():
        if not Path(f).is_file():
            raise FileNotFoundError(f"找不到摆位模型（{role}）: {f}")
    logs = Path(tempfile.mkdtemp(prefix="model_", dir=RUN / "logs"))
    cmd = [
        PYTHON,
        "-B", "-u", "-X", "utf8",
        str(HERE / "model_worker.py"),
        str(logs),
        str(ckpt),
        str(cfg["front"]),
        "1" if cfg["blind"] else "0",
        json.dumps(cfg["places"]),
    ]
    child_env = dict(os.environ)
    child_env.pop("OPENBLAS_NUM_THREADS", None)            # the model computes as it always did
    # Keep GPU 100% free for background training / MuMu rendering.
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["PYTHONUTF8"] = "1"
    child_env["OPS15_URGENT"] = "1" if urgent else "0"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    with subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=child_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf8",
        creationflags=flags,
    ) as proc:
        try:
            def response():
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"OPS15 模型进程已退出，请检查 {logs}")
                return json.loads(line)

            hello = response()
            if not hello.get("ok"):
                raise RuntimeError(f"OPS15 模型启动失败: {hello}")
            os.environ.update(bridge_env(hello["places"], cfg))

            def ask(req):
                proc.stdin.write(json.dumps(req, allow_nan=False) + "\n")
                proc.stdin.flush()
                return response()

            yield hello, ask
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait(timeout=12)
