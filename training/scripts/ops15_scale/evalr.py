"""Large-sample greedy evaluation in the Rust environment (D34). A measurement, never the acceptance: that stays with day.py.

    python -B -X utf8 scripts/ops15_scale/evalr.py TAG plan.json     plan: {"kind":"track","n":4096,"arms":{"name":{"ref":"day/ppo0410.pt","p":[0.0]}}}

Every arm plays the same seeds. A finished arm is kept in results/ops15/scale/eval/TAG/NAME.jsonl.gz and not played again."""
import collections, gzip, json, math, statistics as st, sys, time
import common as c
from common import HOME, OPS15, read, save, digest

import gain_policy as gp
from arena import MAINS
from native import primary
MAIN = gp.MAIN
ROUNDS = (4, 7, 10, 12, 14, 15)
FORM = ('siracusaShip', 'swiftShip', 'miraShip', 'investShip', 'soloShip', 'preciShip', 'skillfulShip', 'arcaneShip')


def data_way(bonds):
    import data         # it needs the engine's modules, which the readers of old records do without
    return data.way(bonds)


def data_mix(bonds):
    import data
    return data.mix(bonds)


def data_dash(bonds):
    import data
    return data.dash(bonds)


def condense(z):
    """What the reports need of a game record: about 1 KB of its 60."""
    at = {}
    for x in z['roundLog']:
        if x['r'] not in ROUNDS or 'bonds' not in x:
            continue
        act = {k: v for k, v in x['bonds'].items() if v[3]}
        s = x['bonds'].get(MAIN, [0]*4)
        top = max(act, key=lambda k: act[k][2], default=None)
        at[x['r']] = dict(lp=x['lp'], lvl=x['lvl'], funds=x.get('endFunds'), total=x.get('layers') or 0, members=s[0], tier=s[1], layers=s[2], active=bool(s[3]), top=top,
                          topl=act[top][2] if top else 0, cores={k: v[2] for k, v in act.items() if k in MAINS}, board=[b[0] for b in x['board']])
        if x['r'] >= 14:
            at[x['r']]['all'] = {k: [v[0], v[2]] for k, v in act.items()}
        if x['r'] == 15:        # as the team goes into the core fight, for the question what wins against which core
            at[15].update(start=x['funds'], acts=x.get('acts'), where=[b[1:3] for b in x['board']], items=[b[3] for b in x['board']])
    path = [[x['r'], *data_way(x['bonds'])] for x in z['roundLog'] if 'bonds' in x]
    return dict(way=path, dash=[[x['r'], *data_dash(x['bonds'])] for x in z['roundLog'] if 'bonds' in x], mix=[[x['r'], *data_mix(x['bonds'])] for x in z['roundLog'] if 'bonds' in x], seed=z['seed'], hidden=bool(z['hiddenCore']), main=primary(z), main15=primary(z, 15), cleared=bool(z['cleared']), rounds=z['rounds'], boss=z['boss'],
                core=z['hiddenBoss'], share=z.get('bossShare'), time=z.get('hiddenTime'), btime=z.get('bossTime'), hp=z['hp'], off=z['off'], steps=z['decisions'], past=z.get('unitRows') or [], at=at,
                refreshes=z['stats']['refreshes'], merges=z['stats']['merges'], gain=[[x['r'], e['target']] for x in z['roundLog'] for e in x.get('gain') or [] if e.get('used') and e.get('target')])


def joint(r):
    return r['hidden'] and r['main']


def real(r):
    """The standard of D44: at R14 no active covenant has more layers than Siracusa, it is active still as the core fight begins, and the core falls."""
    a, b = r['at'].get(14), r['at'].get(15)
    return bool(r['hidden'] and a and b and a['active'] and a['layers'] >= a['topl'] and b['active'])


def steady(r):
    """The standard of D45 (data.steady), for records that have every round's way."""
    import data
    return data.steady(r)


def sixes(r):
    import data
    return data.sixes(r)


def dashed(r):
    """The standard of D49 (data.dashed), for records that have it."""
    import data
    return data.dashed(r)


def swift(rows):
    """What became of 迅捷, for records since D49: how many games keep its standard; per round, of the games that had it: percent with 迅捷
    active, the middle of its layers in all games and where it is active, percent with the investors active; R14's games with 迅捷 active and
    the others: how many, percent steady, the middle of Siracusa's layers; 铃兰's skill from R7 on: percent of its uses on 忍冬."""
    out, n = dict(fit=sum(map(dashed, rows)), fitRate=rate(sum(map(dashed, rows)), len(rows)), rounds={}), len(rows)
    for k in (8, 10, 12, 13, 14, 15):
        g = [v for r in rows for v in r['dash'] if v[0] == k]
        if g:
            out['rounds'][k] = [len(g), round(100*sum(v[3] for v in g)/len(g), 1), st.median(v[2] for v in g), st.median([v[2] for v in g if v[3]] or [0]), round(100*sum(v[5] for v in g)/len(g), 1)]
    for name, on in (('with', True), ('without', False)):
        g = [r for r in rows if any(v[0] == 14 and v[3] == on for v in r['dash'])]
        out[name] = [len(g), round(100*sum(map(steady, g))/max(1, len(g)), 1), st.median([r['at'][14]['layers'] for r in g if 14 in r['at']] or [0])]
    use = [k for r in rows for i, k in r['gain'] if i >= 7]
    out['call'] = round(100*sum(k[:-1] == 'chess_char_3_13_' for k in use)/max(1, len(use)), 1)
    return out


def form(g):
    """What the teams of R14 are, in percent of them: with six Siracusa operators, with each of the covenants that matter for it, and the
    middle of Siracusa's part in all layers. `g`: the R14 rows, of evaluations since D44."""
    if not g or 'all' not in g[0]:
        return None
    part = [x['layers']/x['total'] for x in g if x['total']]
    return dict(six=round(100*sum(x['tier'] >= 2 and x['active'] for x in g)/len(g), 1), part=round(100*st.median(part), 1) if part else None,
                **{k: [round(100*sum(k in x['all'] for x in g)/len(g), 1), st.median([x['all'][k][1] for x in g if k in x['all']] or [0])] for k in FORM})


def way(rows):
    """Per round from R6, of the games that had it: percent with Siracusa the highest, percent with six, its middle layers, the other's."""
    out = {}
    for k in range(6, 16):
        g = [v for r in rows for v in r['way'] if v[0] == k]
        if g:
            out[k] = [len(g), round(100*sum(v[3] and v[2] > v[4] for v in g)/len(g), 1), round(100*sum(v[1] >= 2 for v in g)/len(g), 1), st.median(v[2] for v in g), st.median(v[4] for v in g)]
    return out


def pace(rows):
    """D83: how fast the bosses fall: of the won fights the seconds of the engine's clock (a fight's countdown ends at 240) at the fastest tenth,
    the middle and the slowest tenth, and the geometric mean of the team's DPS as a multiple of what the countdown asks for."""
    out = {}
    for k, won, t in (('core', 'hidden', 'time'), ('leader', 'cleared', 'btime')):
        x = sorted(r[t] for r in rows if r[won] and r.get(t))
        if x:
            out[k] = [*(round(x[int(q*(len(x)-1))], 1) for q in (.1, .5, .9)), round(math.exp(st.mean(math.log(240/max(1., v)) for v in x)), 3)]
    return out


def rate(k, n):
    """(percent, half width of the 95% interval)"""
    q = k/n
    return round(100*q, 2), round(196*math.sqrt(max(q*(1-q), 1/(4*n))/n), 2)


def report(rows):
    n = len(rows)
    g = [r['at'][14] for r in rows if 14 in r['at']]
    core, sound = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        core[r['core'] or '-'].append(joint(r))
        sound[r['core'] or '-'].append(real(r))
    count = lambda f: sum(map(f, rows))
    med = lambda k: st.median(x[k] for x in g) if g else None
    return dict(n=n, joint=count(joint), hidden=count(lambda r: r['hidden']), main=count(lambda r: r['main']), cleared=count(lambda r: r['cleared']),
                jointRate=rate(count(joint), n), hiddenRate=rate(count(lambda r: r['hidden']), n), mainRate=rate(count(lambda r: r['main']), n), clearedRate=rate(count(lambda r: r['cleared']), n),
                # how the main covenant is had: as the team's strongest covenant of all, or as three members beside another one
                r14=dict(reached=len(g), layers=med('layers'), members=med('members'), top=med('topl'), total=med('total'), lp=round(st.mean(x['lp'] for x in g), 2) if g else None,
                         lvl=round(st.mean(x['lvl'] for x in g), 2) if g else None, topIsMain=round(100*sum(x['top'] == MAIN for x in g)/max(1, len(g)), 1),
                         five=round(100*sum(x['members'] >= 5 for x in g)/max(1, len(g)), 1), tops=collections.Counter(x['top'] for x in g).most_common(5)),
                **(dict(steady=count(steady), steadyRate=rate(count(steady), n), sixes=count(sixes), sixesRate=rate(count(sixes), n), led=way(rows)) if rows and 'way' in rows[0] else {}), real=count(real), realRate=rate(count(real), n), form=form(g), realCores={k: [sum(v), len(v), round(100*sum(v)/len(v), 1)] for k, v in sorted(sound.items())},
                **(dict(swift=swift(rows)) if rows and 'dash' in rows[0] else {}), pace=pace(rows),
                trueJoint=rate(sum(joint(r) and 14 in r['at'] and r['at'][14]['top'] == MAIN for r in rows), n),
                cores={k: [sum(v), len(v), round(100*sum(v)/len(v), 1)] for k, v in sorted(core.items())},
                # the v042 chain cannot show a seat's 21st piece and stops when an action points at one; games where that came up
                past=count(lambda r: bool(r.get('past'))), steps=round(st.mean(r['steps'] for r in rows), 1))


def line(name, m):
    s = m['r14']
    f = m.get('form')
    sound = (f"持续领先联合 {m['steadyRate'][0]:5.1f}%±{m['steadyRate'][1]:.1f}  其中六叙 {m['sixesRate'][0]:.1f}%  " if m.get('steadyRate') else '')+f"真叙联合 {m['realRate'][0]:5.1f}%±{m['realRate'][1]:.1f}  六叙 {f['six']}%  叙占总层 {f['part']}%  " if f else ''
    return (f"{name:22s} n={m['n']} {sound}联合 {m['jointRate'][0]:5.1f}%±{m['jointRate'][1]:.1f}  隐秘 {m['hiddenRate'][0]:5.1f}%  为主 {m['mainRate'][0]:5.1f}%  首领 {m['clearedRate'][0]:5.1f}%"
            + ''.join(f"  {t}用时 {m['pace'][k][1]}（DPS {m['pace'][k][3]} 倍）" for k, t in (('core', '核心'), ('leader', '首领')) if k in (m.get('pace') or {}))+
            f"  R14 叙层中位 {s['layers']} 人数 {s['members']} 叙最高 {s['topIsMain']}%  总层 {s['total']}"
            + (f"  迅捷合格胜 {m['swift']['fitRate'][0]}%  R14 迅捷激活 {m['swift']['rounds'][14][1]}%（{m['swift']['rounds'][14][3]} 层）  R12 投资人激活 {m['swift']['rounds'][12][4]}%" if 14 in (m.get('swift') or {}).get('rounds', {}) and 12 in m['swift']['rounds'] else ''))


def games(arena, model, p, seeds, temp=None, window=512, each=None):
    """Condensed records in the order of the seeds. At most `window` games are out at a time."""
    seeds, out, q = list(seeds), [], collections.deque()
    i = 0
    while i < len(seeds) or q:
        if i < len(seeds) and len(q) <= window//2:
            q.extend(arena.submit(seeds[i:i+window//2], model, p, temp))
            i += window//2
        z, _ = q.popleft().result()
        out.append(condense(z))
        if each:
            each(len(out))
    assert [r['seed'] for r in out] == seeds
    return out


def keep(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    with gzip.open(tmp, 'wt', encoding='utf8', compresslevel=5) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(',', ':'))+'\n')
    tmp.replace(path)


def load(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        rows = [json.loads(x) for x in f]
    for r in rows:
        r['at'] = {int(k): v for k, v in r['at'].items()}
    return rows


def paired(a, b, f=joint):
    """b against a on the same seeds: (won, lost, difference in points, half width)"""
    assert [r['seed'] for r in a] == [r['seed'] for r in b]
    up, down, n = sum(f(y) and not f(x) for x, y in zip(a, b)), sum(f(x) and not f(y) for x, y in zip(a, b)), len(a)
    return up, down, round(100*(up-down)/n, 2), round(196*math.sqrt(max(up+down-(up-down)**2/n, 1))/n, 2)


def go_on():
    why = c.halt() or c.playing()
    if why:
        raise SystemExit('stopped: '+why)


def engine_of(arena):
    """The digest of the program that an arena plays with: its own (data.FlatArena), else the installed one."""
    return digest(getattr(arena, 'exe', None) or sys.modules['rust_env'].ENGINE)


def compare(tag, plan, arena, reused=None):
    """Play what is missing of a plan; {name: report}. `reused`: {arm: what its record that was put there beforehand is and where it
    comes from, the engine that played it included}; it is written down beside the plan as it is given."""
    folder = HOME/'eval'/tag
    seeds = list(c.seeds(plan['kind'], plan['n'], plan.get('skip', 0)))
    spec = dict(plan, arms={k: dict(v, net=digest(OPS15/v['ref'])) for k, v in plan['arms'].items()}, first=seeds[0], engine=engine_of(arena))
    for k, v in (reused or {}).items():
        spec['arms'][k]['reused'] = v
    if (folder/'plan.json').exists():
        old = read(folder/'plan.json')
        assert {k: v for k, v in old.items() if k != 'arms'} == {k: v for k, v in spec.items() if k != 'arms'} and all(spec['arms'].get(k, v) == v for k, v in old['arms'].items()), 'another plan has this tag'
        spec['arms'] = {**old['arms'], **spec['arms']}
    save(folder/'plan.json', spec)
    out, first = {}, None
    for name, arm in spec['arms'].items():
        f = folder/(name+'.jsonl.gz')
        t = time.monotonic()
        if not f.exists():
            keep(f, games(arena, gp.model_for(arm['ref']), arm['p'], seeds, each=lambda n: go_on() if n % 128 == 0 else None))
        rows = load(f)
        out[name] = dict(report(rows), sec=round(time.monotonic()-t, 1))
        if first:
            out[name]['against'] = [first[0], *paired(first[1], rows)]
        else:
            first = (name, rows)
        print(line(name, out[name]), f"| 对 {out[name]['against'][0]}: +{out[name]['against'][1]} −{out[name]['against'][2]} = {out[name]['against'][3]}±{out[name]['against'][4]} 点" if name != first[0] else '', f"| {out[name]['sec']} 秒", flush=True)
        save(folder/'report.json', out)
    return out


if __name__ == '__main__':
    from rust_env import RustArena
    c.polite()
    c.check_seeds()
    why = c.halt() or c.playing()
    if why:
        raise SystemExit('not now: '+why)
    tag, plan = sys.argv[1], read(c.ROOT/sys.argv[2])     # the old modules change the working directory on import
    assert tag.replace('-', '_').isidentifier()
    with RustArena(HOME/'eval'/tag/'engine') as a:
        compare(tag, plan, a)
