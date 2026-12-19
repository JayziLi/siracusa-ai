"""下载运行所需的上游文件到 third_party/，逐个核对 SHA-256。只用标准库。

    python setup.py

包括复刻版 Stronghold-Protocol v0.4.2 的游戏数据、AlphaArk 的数值表和实机敌人强化表，以及它的站位模型。地址和指纹写在 upstream.json。"""
import hashlib, json, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    for x in json.loads((HERE/'upstream.json').read_text(encoding='utf8')):
        path = HERE/'third_party'/x['to']
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == x['sha256']:
            print('已有', x['to'])
            continue
        print('下载', x['to'], flush=True)
        with urllib.request.urlopen(x['url'], timeout=120) as r:
            b = r.read()
        if hashlib.sha256(b).hexdigest() != x['sha256']:
            raise SystemExit(f"{x['url']} 的内容和登记的指纹不符，没有保存")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b)
    print('完成')
