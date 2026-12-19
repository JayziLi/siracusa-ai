"""A version's games by the original chain, JavaScript simulator and PyTorch policy, beside the same seeds by the Rust engine (D34).

    python -B -X utf8 scripts/ops15_scale/cross.py TAG WEIGHTS [games] [skip] [workers] [servers]

TAG: results/ops15/scale/cross/TAG. WEIGHTS: relative to results/ops15. The seeds are the cross range's, which belongs to one frozen
version. Both sides play greedily by the weights alone. What counts is the original chain's rate by the standard of D45 (evalr.steady); the comparison says whether the
Rust engine's large samples can be trusted for this version. No training may run beside it: there is not memory enough.
A game once played is kept and not played again, so it can be stopped and started; that holds only for the same plan, which is checked
whole (weights, every seed in order, the programs and files of both sides). A tag whose report is written is not played again."""
import collections, json, sys, time
import common as c
from common import HOME, OPS15, digest, read, save
import evalr
import gain_policy as gp
from data import FlatArena

ENGINE = OPS15/'rust_gain/engine_v5/ops15_env.dll'        # what X5 and X6 play with
EXTRA = dict(OPS15_FRONT='14', OPS15_DIY='none')          # the user's rules (12-18): somebody in front of 铃兰, nobody brought along; on both sides
FRONT = c.ROOT/'scripts/ops15/rust_gain/front_js'         # the original chain with the same switches, checked game by game


def versions():
    """What decides the games on either side: the Rust program; the original chain's code, bridges and account."""
    import arena, gain_check
    js = dict(gain_policy=gp.__file__, arena=arena.__file__, gain_check=gain_check.__file__, gain_bridge=gain_check.BRIDGE, front_bridge=FRONT/'bridge.mjs', front=FRONT/'front.mjs',
              ops14_bridge=c.ROOT/'scripts/ops14/bridge.mjs', account=arena.OUT/'bonus_20261216/day/runtime/env.json')
    return dict(rust=digest(ENGINE), extra=EXTRA, js={k: digest(v) for k, v in js.items()})


def original(folder, workers, servers):
    """The original chain's arena, its players started by the bridge with the switches."""
    plain = gp.config

    def config(*a, **k):
        args, env = plain(*a, **k)
        args[1] = str(FRONT/'bridge.mjs')
        return args, {**env, **EXTRA}

    class Arena(gp.Arena):
        def start(self):
            gp.config = config
            try:
                super().start()
            finally:
                gp.config = plain
    return Arena(folder, workers, servers)


def rust(folder):
    """The engine that the runs play with, inside this process, with the same switches."""
    import inside, torch
    inside.limit(2)
    torch.cuda.set_per_process_memory_fraction(.45)
    return FlatArena(folder, exe=ENGINE, threads=192, extra=EXTRA)


def busy():
    """Why the card and the memory are not free for the original chain now, or None: a training run that is going or waits in the queue."""
    import keep
    failed = read(keep.STATE).get('failed', {}) if keep.STATE.exists() else {}
    runs = [n for n in (read(keep.QUEUE) if keep.QUEUE.exists() else []) if n not in failed and not keep.finished(n)]
    if runs:
        return f'training runs are not finished: {runs}'
    if c.room() < keep.NEED:
        return f'only {c.room()/1e9:.1f} GB of memory left for all programs'
    return None


def different(js, rs):
    """Where the records of the two chains first part: (round, field, what the one says, what the other says), None if nowhere. Rounds are
    compared one by one as far as both go, so a game that ended early on one side is still looked at from its start. What only one of them
    writes down is no difference: the original chain also keeps its gym's reward terms."""
    cut = lambda x: json.dumps(x, ensure_ascii=False)[:400]
    for a, b in zip(js['roundLog'], rs['roundLog']):
        for k in b:
            if k != 'pickMs' and k in a and a[k] != b[k]:
                return b['r'], k, cut(a[k]), cut(b[k])
    if len(js['roundLog']) != len(rs['roundLog']):
        m, n = len(js['roundLog']), len(rs['roundLog'])
        more = (js if m > n else rs)['roundLog'][min(m, n)]
        return more['r'], 'rounds', m, n
    for k in rs:
        if k not in ('roundLog', '_commands') and k in js and js[k] != rs[k]:
            return 15, k, cut(js[k]), cut(rs[k])
    return None


def whole(r):
    """The condensed record has every round, from the first to the one the game ended in: R15 if the core was fought, R14 if the leader fell
    and the core did not come, else the round after the last one that was won."""
    end = 15 if r['time'] is not None else 14 if r['cleared'] else r['rounds']+1
    return [v[0] for v in r['way']] == list(range(1, end+1))


def faults(rows, seeds):
    """What is wrong with a set of condensed records, {} if nothing: their order, games that had the seat's 21st piece, missing rounds."""
    out = dict(order=[r['seed'] for r in rows] != list(seeds), past=[r['seed'] for r in rows if r['past']], rounds=[r['seed'] for r in rows if not whole(r)])
    return {k: v for k, v in out.items() if v}


def pairs(seeds, js, rs, J, R):
    """Game by game: whether both sides had the same start (seed, bans, leader, hidden core), where their records first part, who won."""
    out = []
    for s, p, q, a, b in zip(seeds, js, rs, J, R, strict=True):
        start = [k for k in ('seed', 'off', 'boss', 'core') if a[k] != b[k]] + ([] if a['seed'] == s else ['order'])
        out.append(dict(seed=s, start=start, first=different(p, q), js=evalr.steady(a), rs=evalr.steady(b), off=b['off'], boss=b['boss'], core=b['core']))
    return out

def show(out):
    print(evalr.line('原 JS 链', out['js']))
    print(evalr.line('Rust', out['rs']))
    f = out['flips']
    print(f"开局不同 {len(out['startDiffers'])} 局；逐局记录相同 {out['same']}/{out['games']}；持续领先联合翻转 {len(f['jsOnly'])+len(f['rsOnly'])} 局："
          f"只有 JS 胜 {len(f['jsOnly'])}，只有 Rust 胜 {len(f['rsOnly'])}；JS 对 Rust {out['paired'][2]:+}±{out['paired'][3]} 点；"
          f"past JS {out['js']['past']} / Rust {out['rs']['past']}；回合不连续 JS {out['gaps'][0]} / Rust {out['gaps'][1]}", out['first'][:5])


def main(tag, ref, n=1024, skip=0, workers=12, servers=3):
    d = HOME/'cross'/tag
    seeds = list(c.seeds('cross', n, skip))
    plan = dict(ref=ref, net=digest(OPS15/ref), seeds=seeds, p=[0.], greedy=True, **versions())
    if (d/'plan.json').exists():
        old = read(d/'plan.json')
        if old != plan:
            raise SystemExit(f'{tag} was begun with another plan, it differs in {sorted(k for k in plan if old.get(k) != plan[k])}: take a new tag')
        if (d/'report.json').exists():
            show(read(d/'report.json'))
            return
    why = busy()
    if why:
        raise SystemExit('not now: '+why)
    save(d/'plan.json', plan)
    t = time.monotonic()
    with original(d/'js_runtime', workers, servers) as a:
        for i in range(0, n, workers*8):        # in parts, so that a game of the user's can stop it
            evalr.go_on()
            part = seeds[i:i+workers*8]
            missing = [s for s in part if not (d/'js'/f'game_{s}.json').exists()]
            (d/'js').mkdir(exist_ok=True)
            for j in range(0, len(missing), workers):
                for z in a.batch([(s, ref, (0.,)) for s in missing[j:j+workers]]):
                    save(d/'js'/f"game_{z['seed']}.json", z)
            print(i+len(part), 'of', n, round(time.monotonic()-t), 's', flush=True)
    js = [read(d/'js'/f'game_{s}.json') for s in seeds]
    with rust(d/'rs_runtime') as a:
        rs = [f.result()[0] for f in a.submit(seeds, gp.model_for(ref), (0.,))]
    J, R = [evalr.condense(z) for z in js], [evalr.condense(z) for z in rs]
    evalr.keep(d/'js.jsonl.gz', J)
    evalr.keep(d/'rs.jsonl.gz', R)
    each, out = summarize(seeds, js, rs, J, R)
    evalr.keep(d/'pairs.jsonl.gz', each)
    save(d/'report.json', dict(out, sec=round(time.monotonic()-t)))
    show(out)


def summarize(seeds, js, rs, J, R):
    """The games side by side, and what they come to: both rates by D45, how many games are the same, which ones the two chains decide
    differently and in which direction."""
    each = pairs(seeds, js, rs, J, R)
    out = dict(js=evalr.report(J), rs=evalr.report(R), games=len(seeds), same=sum(x['first'] is None for x in each),
               startDiffers=[x['seed'] for x in each if x['start']], first=collections.Counter(f"R{x['first'][0]} {x['first'][1]}" for x in each if x['first']).most_common(),
               flips=dict(jsOnly=[x['seed'] for x in each if x['js'] and not x['rs']], rsOnly=[x['seed'] for x in each if x['rs'] and not x['js']]),
               paired=evalr.paired(R, J, evalr.steady), goal='steady', gaps=[sum(not whole(r) for r in x) for x in (J, R)], at=c.stamp())
    return each, out


if __name__ == '__main__':
    c.polite()
    c.check_seeds()
    evalr.go_on()
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
