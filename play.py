"""重算随附的对局记录，或者让 X6 在引擎里再打一遍。

    python play.py check                                重算 evidence/ 里三份记录的胜率，不需要引擎
    python play.py run --games 64 --threads 8           复刻版 v0.4.2 的敌人强度
    python play.py run --games 64 --enemies real        实机的敌人强度

`run` 需要先 `python setup.py`，再在 engine/ 里 `cargo build --release --bin ops15_env`。只用处理器，依赖 numpy。
默认从随附记录的第一个种子开始，打完逐局和记录比较。"""
import argparse, gzip, hashlib, json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
MAIN = 'siracusaShip'
EVIDENCE = dict(v042='v042_rust.jsonl.gz', real='real_rust.jsonl.gz')
SAME = ('off', 'boss', 'core', 'hidden', 'cleared', 'rounds', 'way', 'dash')


# ---- 怎样算胜
def steady(g):
    """击破隐秘核心；R10 到 R15 每回合叙拉古都激活，层数严格高于其他所有激活的盟约；R9 到 R14 叙拉古层数不降，最多停一回合。"""
    x = [v for v in g['way'] if v[0] >= 9]
    late = [v for v in x if v[0] >= 10]
    up = [b[2]-a[2] for a, b in zip(x, x[1:]) if b[0] <= 14]
    return bool(g['hidden'] and len(late) == 6 and all(on and layers > over for _, _, layers, on, over in late) and min(up, default=0) >= 0 and sum(v == 0 for v in up) <= 1)


def sixes(g):
    """上面的胜局里，R14 和 R15 都是六名叙拉古。"""
    return steady(g) and all(v[1] >= 2 for v in g['way'] if v[0] >= 14)


def rate(k, n):
    """胜率和 95% Wilson 区间"""
    p, z = k/n, 1.96
    m, h = (p+z*z/(2*n))/(1+z*z/n), z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return f'{100*p:5.1f}%  [{100*(m-h):.1f}, {100*(m+h):.1f}]  {k}/{n}'


def tell(name, rows):
    n = len(rows)
    print(name)
    for what, f in (('叙拉古持续领先并击破隐秘核心', steady), ('  其中六叙', sixes), ('击破隐秘核心', lambda g: g['hidden']), ('打过最终突击首领', lambda g: g['cleared'])):
        print(f'  {what:<16s}', rate(sum(bool(f(g)) for g in rows), n))


def load(f):
    with gzip.open(HERE/'evidence'/f, 'rt', encoding='utf8') as h:
        return [json.loads(x) for x in h]


# ---- 对局
def settings(enemies):
    """X6 训练和评测用的规则开关。含义见 engine/ 的源码和 AlphaArk 的 README。"""
    d, t = HERE/'data', HERE/'third_party'
    on = dict(ECON_VERSION='act3autochess@V3_1_1', ECON_REAL=1, ECON_REAL_PICK='all', ECON_PHI=0, ECON_SALT=0, ECON_NOHUNT=1, ECON_PICK_METRIC='mean', ECON_REAL_RW=1, ECON_COMP=0,
              ECON_REAL_TB_MODE='linear', ECON_REAL_TB_FA=.5, ECON_REAL_TB_HC=.5, ECON_DIY=1, ECON_DIY_POOL='all', ECON_DIY_TIERS='5,6', ECON_MORPHFEAT=1, ECON_LINEUP14=1, ECON_GEN_MODE='b',
              ECON_OFFER_WAIT=1, ECON_OFFER_FEAT=1, ECON_MERGE_FEAT=1, ECON_ITEM_DESTROY=0, ECON_NO_ITEM_SELL=1, ECON_EVAL_GREEDY=1, ECON_BAND='band_gain', SH_ITEM_ROW=1, SH_COCOON_FIX='timed',
              SH_NO_AUTOSELL=1, SH_DEV_FIXES='v042', SH_MAP_FEAT=1, SH_BOSSES=1, SH_DETAIL=1, SH_LITE=1, SH_TOK=0, SH_CORE_GROUP=MAIN, OPS12_GOAL=MAIN, OPS15_MAIN=MAIN, OPS15_FRONT=14, OPS15_DIY='none',
              SH_DATA_DIR=t/'data', SH_ECON_DIR=t/'econ',ECON_GEN_RS=t/'placement-v0.1.0.genrs', SH_SIMDATA=d/'simdata.json', SH_TABLES=d/'tables.json', SH_DIY=d/'diy.json', SH_LOADOUT=d/'loadout.json', OPS15_GAIN=d/'gain.json',
              OPS15_PRIOR=d/'prior.json')
    if enemies == 'real':
        on['SH_ENEMY_BUFFS'] = t/'enemy_buffs_single20.json'
    e = {k: v for k, v in os.environ.items() if not k.startswith(('SH_', 'ECON_', 'OPS12_', 'OPS15_'))}
    return {**e, **{k: str(v) for k, v in on.items()}}


def condense(z):
    """引擎的整局记录里，判定胜负和核对要用的部分。way 每回合是（叙拉古门槛档位，层数，是否激活，其他激活盟约的最高层数）。"""
    assert not z['errors'] and not z['stuck'], z['seed']
    way, dash = [], []
    for x in z['roundLog']:
        if 'bonds' in x:
            b = x['bonds']
            s, v, i = (b.get(k, [0]*4) for k in (MAIN, 'swiftShip', 'investShip'))
            way.append([x['r'], s[1] if s[3] else 0, s[2], bool(s[3]), max([y[2] for k, y in b.items() if k != MAIN and y[3]], default=0)])
            dash.append([x['r'], v[0], v[2], bool(v[3]), i[0], bool(i[3])])
    return dict(seed=z['seed'], off=z['off'], boss=z['boss'], core=z['hiddenBoss'], hidden=bool(z['hiddenCore']), cleared=bool(z['cleared']), rounds=z['rounds'], way=way, dash=dash)


def games(exe, seeds, threads, enemies):
    """每个种子打一局，贪心决策，按完成的先后给出。"""
    model = json.loads((HERE/'model/siracusa-x6.json').read_text(encoding='utf8'))
    raw = (HERE/'model/siracusa-x6.bin').read_bytes()
    if hashlib.sha256(raw).hexdigest() != model['sha256']:
        raise SystemExit('model/siracusa-x6.bin 的指纹不对')
    x = np.frombuffer(raw, '<f4')
    with subprocess.Popen([str(exe), 'serve', str(threads)], env=settings(enemies), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        def send(head, body=b''):
            p.stdin.write(json.dumps(head).encode()+b'\n'+body)
            p.stdin.flush()

        def answer():
            line = p.stdout.readline()
            if not line:
                raise SystemExit('引擎退出了，原因见上面的输出')
            h = json.loads(line)
            p.stdout.read(h['bytes'])
            if h['op'] in ('error', 'fail'):
                raise SystemExit(f"引擎报错：{h.get('seed', '')} {h['why']}")
            return h
        assert answer()['op'] == 'ready'
        send(dict(op='net', id='x6', bytes=x.nbytes, **model['spec']), x.tobytes())
        send(dict(op='play', net='x6', prior=[0.], temp=None, jobs=[[i, s] for i, s in enumerate(seeds)]))
        left = len(seeds)
        while left:
            h = answer()
            if h['op'] == 'game':
                left -= 1
                yield condense(h['z'])
        send(dict(op='quit'))


def run(o):
    known = {g['seed']: g for g in load(EVIDENCE[o.enemies])}
    first = o.seed or min(known)
    exe = Path(o.engine) if o.engine else HERE/'engine/target/release'/('ops15_env.exe' if os.name == 'nt' else 'ops15_env')
    if not exe.exists() or not (HERE/'third_party/placement-v0.1.0.genrs').exists():
        raise SystemExit('还没有准备好：先运行 python setup.py，再在 engine/ 里运行 cargo build --release --bin ops15_env')
    rows = []
    for g in games(exe, list(range(first, first+o.games)), o.threads, o.enemies):
        rows.append(g)
        print(f'\r{len(rows)}/{o.games}', end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)
    tell(f"X6，{dict(v042='复刻版 v0.4.2', real='实机')[o.enemies]}的敌人强度，种子 {first} 起", rows)
    same = [all(g[k] == known[g['seed']][k] for k in SAME) for g in rows if g['seed'] in known]
    if same:
        print(f'  和随附记录逐回合一致 {sum(same)}/{len(same)} 局')


def check():
    for name, f in (('复刻版 v0.4.2 的敌人强度，Rust 引擎，没见过的 4,096 个开局', EVIDENCE['v042']), ('同上，原版 JS 模拟器，另外 1,024 个开局', 'v042_js.jsonl.gz'), ('实机的敌人强度，Rust 引擎，4,096 个开局', EVIDENCE['real'])):
        tell(name, load(f))


if __name__ == '__main__':
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding='utf8')
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest='what', required=True)
    sub.add_parser('check')
    r = sub.add_parser('run')
    r.add_argument('--games', type=int, default=64)
    r.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 2)//2))
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--enemies', choices=('v042', 'real'), default='v042')
    r.add_argument('--engine', help='ops15_env 的路径，默认是 engine/target/release 里的')
    o = a.parse_args()
    check() if o.what == 'check' else run(o)
