"""Where setup_live.py puts AlphaArk and the simulator."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
aa = ROOT / "downloads/alpha-ark"
weights = ROOT / "downloads/alpha-models"
VERSION = "act3autochess@V3_1_1"
SCORER = "554dba3c8ffb33b0ad1f213b6f7b8313c8a0bdd89970c0b4758463195257364a"


def verify():
    f = weights / "placement-scorer-v0.1.0.pt"
    if not f.is_file() or not (aa / "training/train/gen/serve_gen.py").is_file():
        raise RuntimeError("还没有准备好：先在 live/ 里运行 python setup_live.py")
    if hashlib.sha256(f.read_bytes()).hexdigest() != SCORER:
        raise RuntimeError(f"AlphaArk 权重校验失败 {f.name}")
