"""The servers that lay the board out: AlphaArk's serve_gen.py on the CPU, one for each set of weights.

model.json "places" names the weights (which round uses which: places.mjs):
    normal   rounds 1-13
    lead     rounds 14 and 15; round 15 is laid out for a stand-in, boss_15
    told     rounds 14 and 15 with the real core, once there is such a model; "lead" stays loaded for a core that is not known
Left out, normal and lead are AlphaArk's own placement-v0.1.0.pt, one server for both, as before 12-19.
The .pt files hold the same weights as the .genrs files of the Rust engine."""
from contextlib import contextmanager
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

import upstream

ROLES = "normal", "lead", "told"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stats(port):
    with OPENER.open(f"http://127.0.0.1:{port}/stats", timeout=3) as r:
        return json.load(r)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def serve(dest, files):
    """files {role: path or None} -> {role: {"port", "file", "sha"}}; the same file is served once"""
    upstream.verify()
    own = str(upstream.weights / "placement-v0.1.0.pt")
    files = {r: files.get(r) or (own if r != "told" else None) for r in ROLES}
    env = dict(os.environ, SP_REPO=str(upstream.ROOT / "v042/Stronghold-Protocol"), ECON_VERSION=upstream.VERSION,
               SH_TABLES=str(upstream.aa / "engine/tables_v3_1_1.json"), TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", PYTHONUTF8="1")
    procs, out, logs = {}, {}, []
    try:
        for role, f in files.items():
            if f and f not in procs:
                port, log = free_port(), open(dest / f"service_{role}.log", "w", encoding="utf8")
                logs.append(log)
                procs[f] = port, subprocess.Popen(
                    [sys.executable, "-B", "-u", str(upstream.aa / "training/train/gen/serve_gen.py"), f, str(port), "--scorer",
                     str(upstream.weights / "placement-scorer-v0.1.0.pt"), "--threads", "1", "--rate-b", "0", "--a-leader", "greedy", "--max-batch", "1"],
                    stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        end = time.monotonic() + 60
        for f, (port, p) in procs.items():
            while True:
                if p.poll() is not None:
                    raise RuntimeError(f"摆位服务没有起来（{f}），见 {dest}")
                try:
                    stats(port)
                    break
                except OSError:
                    if time.monotonic() > end:
                        raise TimeoutError(f"摆位服务启动超时（{f}）") from None
                    time.sleep(.12)
        for role, f in files.items():
            if f:
                with open(f, "rb") as h:
                    out[role] = {"port": procs[f][0], "file": f, "sha": hashlib.file_digest(h, "sha256").hexdigest()}
        yield out
        (dest / "placement.json").write_text(json.dumps({r: stats(x["port"]) for r, x in out.items()}), encoding="utf8")
    finally:
        for _, p in procs.values():
            if p.poll() is None:
                p.terminate()
        for _, p in procs.values():
            p.wait(timeout=10)
        for log in logs:
            log.close()
