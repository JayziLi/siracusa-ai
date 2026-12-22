"""下载实机接入需要的上游项目和权重，全部放在 live/ 下面。需要 git，其余只用标准库。

    python setup_live.py

- v042/Stronghold-Protocol    复刻版 v0.4.2 的固定版本，再打上 v042.patch（我们对它的改动）
- downloads/alpha-ark         AlphaArk 的固定版本
- downloads/alpha-models      AlphaArk 的摆位打分模型
- downloads/icons             认界面用的两个图标，和控制台里的干员头像，来自公开的素材镜像

下载的文件都核对指纹，重复运行会跳过已经有的。"""
import hashlib
import json
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOS = (
    ("https://github.com/sganggs/Stronghold-Protocol.git", "41776f6cc7b644a809ea5133502fdd92b9baf5cc", "v042/Stronghold-Protocol", "v042.patch"),
    ("https://github.com/Archettto/alpha-ark.git", "393a6cae23bc9e83455260c50568ac8325348459", "downloads/alpha-ark", None),
)
ART = "https://raw.githubusercontent.com/ArknightsAssets/ArknightsAssets2/cn/assets/dyn/ui/autochess/[uc]autochesscommon/arts/"
FILES = (
    ("https://github.com/Archettto/alpha-ark/releases/download/v0.3.0/placement-scorer-v0.1.0.pt", "downloads/alpha-models/placement-scorer-v0.1.0.pt", "554dba3c8ffb33b0ad1f213b6f7b8313c8a0bdd89970c0b4758463195257364a"),
    (ART + "bandicon/icon_lisa.png", "downloads/icons/band/band_gain.png", "8c319a04ffd94b5765546b931c1d2b7f3b8d0dd6a2cae22c2f3fbde5911b1fba"),
    (ART + "bondicon/icon_siracusaship.png", "downloads/icons/bond/siracusaShip.png", "84b4f55e0ec03f57c23b1bb3083bc5d05baed44a965236b4f0b57d8a0dad6e6c"),
)


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), *args], check=True)


def repo(url, commit, to, patch):
    d = HERE / to
    if (d / ".ready").is_file():
        print("已有", to)
        return
    print("下载", to, flush=True)
    d.mkdir(parents=True, exist_ok=True)
    if not (d / ".git").exists():
        git(d, "init", "-q")
        git(d, "config", "core.autocrlf", "false")
        git(d, "remote", "add", "origin", url)
    git(d, "fetch", "-q", "--depth", "1", "origin", commit)
    git(d, "checkout", "-q", "-f", commit)
    git(d, "clean", "-q", "-f", "-d")
    if patch:
        git(d, "apply", "--whitespace=nowarn", str(HERE / patch))
    (d / ".ready").write_text(commit, encoding="utf8")


def file(url, to, sha256, say=print):
    path = HERE / to
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        say("已有", to)
        return
    say("下载", to)
    with urllib.request.urlopen(urllib.parse.quote(url, safe=":/"), timeout=120) as r:
        b = r.read()
    if hashlib.sha256(b).hexdigest() != sha256:
        raise SystemExit(f"{url} 的内容和登记的指纹不符，没有保存")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b)


def faces():
    """干员头像只给控制台看，缺了界面上就写名字，不影响打牌"""
    d = json.loads((HERE / "config/avatars.json").read_text(encoding="utf8"))
    print(f"干员头像 {len(d['files'])} 张", flush=True)
    try:
        for k, sha in d["files"].items():
            file(f"https://raw.githubusercontent.com/ArknightsAssets/ArknightsAssets2/{d['commit']}/assets/dyn/arts/charavatars/{k}.png",
                 f"downloads/icons/avatar/{k}.png", sha, say=lambda *_: None)
    except OSError as e:
        print("头像没有下全，不影响使用。重新运行会接着下：", e)


if __name__ == "__main__":
    for x in REPOS:
        repo(*x)
    for x in FILES:
        file(*x)
    faces()
    print("完成")
