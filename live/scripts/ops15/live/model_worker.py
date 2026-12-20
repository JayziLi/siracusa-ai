"""CPU-only OPS15 Siracusa inference worker (AttnNet + CommandPolicy + AlphaArk placement server)."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Strictly CPU-only so GPU stays 100% free for MuMu / background training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import net
import places


def send(obj):
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False), flush=True)


def go_first():
    """A real game waits: this process and the placement server that it has started go before the normal ones (Windows hands only the low
    priorities on to a child, so each is set)."""
    import psutil
    try:
        me = psutil.Process()
        for p in (me, *me.children(recursive=True)):
            p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
        return True
    except psutil.Error:
        return False


def load_model(ckpt_path: Path):
    torch.set_num_threads(2)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = raw["net"] if isinstance(raw, dict) and "net" in raw else raw
    model = net.Net()
    model.suzuran = net.CommandPolicy()
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def main():
    dest = Path(sys.argv[1]).resolve()
    ckpt = Path(sys.argv[2]).resolve()
    front = sys.argv[3] if len(sys.argv) > 3 else "14"
    blind = (sys.argv[4] != "0") if len(sys.argv) > 4 else True
    files = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}

    if not ckpt.is_file():
        send({"ok": False, "error": f"missing checkpoint: {ckpt}"})
        return
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    model = load_model(ckpt)

    with places.serve(dest, files) as servers:
        urgent = os.environ.get("OPS15_URGENT") == "1" and go_first()
        send({
            "ok": True,
            "urgent": urgent,
            "checkpoint": str(ckpt),
            "name": ckpt.parent.name + "/" + ckpt.name,
            "sha": sha,
            "port": servers["normal"]["port"],
            "places": servers,
            "front": front,
            "blind": blind,
        })
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req.get("cmd")
            t0 = time.perf_counter()
            if cmd == "econ":
                n = int(req["n"])
                k = int(req["k"])
                raw_bytes = base64.b64decode(req["raw_b64"])
                expected = n * 152 + k * 382
                if len(raw_bytes) != expected:
                    raise ValueError(f"tensor byte length mismatch: {len(raw_bytes)} != {expected}")
                x = net.data(raw_bytes, n, k, False)
                logits, value = model(net.batch(x))
                scores = logits[0].numpy()
                if k == 1:
                    best = 0
                    top = [[0, 1.0]]
                else:
                    best = int(np.argmax(scores))
                    probs = torch.softmax(logits[0], 0)
                    top_idx = sorted(range(k), key=lambda i: float(scores[i]), reverse=True)[:3]
                    top = [[i, float(probs[i])] for i in top_idx]
                send({
                    "ok": True,
                    "action": best,
                    "top": top,
                    "value": float(value[0].item()),
                    "rtt_ms": round(1000.0 * (time.perf_counter() - t0), 1),
                    "rule": f"OPS15 {ckpt.parent.name}/{ckpt.stem}",
                })
            elif cmd == "suzuran":
                info = req["info"]
                fx = net.features(info)
                lp, val = model.suzuran(
                    torch.from_numpy(fx)[None],
                    torch.ones((1, len(fx)), dtype=torch.bool),
                )
                scores = lp[0].numpy()
                probs = lp[0].exp().numpy()
                a = int(np.argmax(scores))
                choice = a + 1 if a < len(fx) - 1 else 0
                send({
                    "ok": True,
                    "choice": choice,
                    "probs": [float(p) for p in probs],
                    "value": float(val[0].item()),
                    "rtt_ms": round(1000.0 * (time.perf_counter() - t0), 1),
                })
            else:
                send({"ok": False, "error": f"unknown cmd: {cmd}"})


if __name__ == "__main__":
    main()
