"""The end of a long run (D46): which weights, what they win on games that nobody has seen, and the original chain beside them.

    python -B -X utf8 scripts/ops15_scale/final.py choose L2 scale/runs/T1/w0153600.pt      the weights by the last checkpoint; the reference
    python -B -X utf8 scripts/ops15_scale/final.py play L2                                  the same games as in training? then the promotion seeds, once
    python -B -X utf8 scripts/ops15_scale/final.py cross L2                                 1024 games by the original chain beside Rust

The choice and every digest are on disk before a promotion game is played, and every later step checks them again. Both arms play with
ENGINE and cross.EXTRA, what the run itself played with; its last games are played once more first and have to be the same ones.
An arm once played is kept and not played again. What counts is the standard of D45 (evalr.steady)."""
import collections, importlib.util, math, sys
import numpy as np
import common as c
from common import HOME, OPS15, digest, read, save, stamp
import cross, evalr
import gain_policy as gp
import data, learn

spec = importlib.util.spec_from_file_location('scale_train', c.ROOT/'scripts/ops15_scale/train.py')      # plain `train` is scripts/ops15's
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
ENGINE = cross.ENGINE
CORE = dict(boss_8='胄', boss_9='铳', boss_10='管', boss_14='械', boss_16='鳍', boss_15='茧')
KINDS = (('长均值', 'm1_', 'mean1_'), ('短均值', 'm', 'mean'), ('当轮', 'w', 'eval'))       # a tie goes to the first


def ends(run, games, n):
    """The last evaluation of the three kinds, every one of them the whole list of n games in its order (Codex, D46-13)."""
    v = {e: evalr.load(HOME/'runs'/run/f'{e}{games:07d}.jsonl.gz') for _, _, e in KINDS}
    bad = {k: f for k, x in v.items() if (f := cross.faults(x, c.seeds('track', n)))}
    if bad:
        raise SystemExit(f'the last evaluation is not in order: { {k: {a: b if b is True else len(b) for a, b in f.items()} for k, f in bad.items()} }')
    return v


def choose(run, ref):
    d, out = HOME/'runs'/run, HOME/'final'/run
    last, cfg = read(d/'evals.json')[-1]['games'], read(d/'config.json')
    if last < cfg['total']:
        raise SystemExit(f'{run} has not ended: {last} of {cfg["total"]}')
    full = learn.Config(**cfg)
    if train.switches(full) != cross.EXTRA or digest(OPS15/full.engine) != digest(ENGINE):
        raise SystemExit(f'{run} played by other rules than the promotion: {train.switches(full)}, {full.engine}')
    last3 = ends(run, last, full.evalgames)
    won = {n: sum(map(evalr.steady, last3[e])) for n, _, e in KINDS}
    name, w, e = max(KINDS, key=lambda k: won[k[0]])
    x = dict(run=run, games=last, won=won, kind=name, ref=f'scale/runs/{run}/{w}{last:07d}.pt', record=f'{e}{last:07d}.jsonl.gz', base=ref, evalgames=full.evalgames, dashed={n: sum(map(data.dashed, last3[e])) for n, _, e in KINDS}, extra=cross.EXTRA, engine=digest(ENGINE), trained=digest(OPS15/cfg['engine']))
    x.update(net=digest(OPS15/x['ref']), baseNet=digest(OPS15/ref))
    if (out/'choice.json').exists():
        old = read(out/'choice.json')
        assert {k: v for k, v in old.items() if k != 'at'} == x, 'another choice is on disk'
    else:
        save(out/'choice.json', dict(x, at=stamp()))
    print(x)


def choice(run):
    x = read(HOME/'final'/run/'choice.json')
    assert digest(OPS15/x['ref']) == x['net'] and digest(OPS15/x['base']) == x['baseNet'] and digest(ENGINE) == x['engine'], 'a file has changed since the choice'
    return x


def against(a, b, f=evalr.steady):
    """b against a, nothing rounded before: (won, lost, difference in points, ends of the 95% interval)"""
    assert all(p[k] == q[k] for p, q in zip(a, b, strict=True) for k in ('seed', 'off', 'boss', 'core')), 'two different sets of games'
    x = np.array([int(f(q))-int(f(p)) for p, q in zip(a, b)], float)
    m, h = 100*x.mean(), 196*x.std()/math.sqrt(len(x))
    return int((x > 0).sum()), int((x < 0).sum()), float(m), float(m-h), float(m+h)


def tell(name, rows):
    print(evalr.line(name, evalr.report(rows)), f'| 迅捷合格胜 {100*np.mean([data.dashed(r) for r in rows]):.2f}%')
    g = collections.defaultdict(list)
    for r in rows:
        g[r['core']].append(evalr.steady(r))
    print('    '+'  '.join(f'{v} {sum(g[k])}/{len(g[k])} = {100*np.mean(g[k]):.1f}%' for k, v in CORE.items() if g[k]), '| past', sum(bool(r['past']) for r in rows), '| 回合不连续', sum(not cross.whole(r) for r in rows))


def play(run, kind='gate', n=4096, skip=4096, same=4096):
    x, out = choice(run), HOME/'final'/run
    evalr.go_on()
    look = lambda i: evalr.go_on() if i % 128 == 0 else None
    with cross.rust(out/'engine') as a:
        new, f = gp.model_for(x['ref']), out/f'track{same}.jsonl.gz'
        if not f.exists():
            evalr.keep(f, evalr.games(a, new, (0.,), c.seeds('track', same), each=look))
        was, now = evalr.load(HOME/'runs'/run/x['record'])[:same], evalr.load(f)
        odd = [p['seed'] for p, q in zip(was, now, strict=True) if p != q]
        print(f'训练时的评测在这个引擎上重打 {same} 局：不同 {len(odd)} 局', odd[:5], flush=True)
        if odd:
            raise SystemExit('the two engines do not play the same games: no promotion game is played')
        ends(run, x['games'], x['evalgames'])
        bad = cross.faults(now, c.seeds('track', same))
        if bad:
            raise SystemExit(f'the last evaluation is not in order, no promotion game is played: {bad}')
        seeds = list(c.seeds(kind, n, skip))
        for tag, net in (('base', gp.model_for(x['base'])), ('final', new)):
            f = out/f'{kind}_{tag}.jsonl.gz'
            if not f.exists():
                evalr.keep(f, evalr.games(a, net, (0.,), seeds, each=look))
    A, B = (evalr.load(out/f'{kind}_{tag}.jsonl.gz') for tag in ('base', 'final'))
    bad = {k: v for k, v in dict(base=cross.faults(A, seeds), final=cross.faults(B, seeds)).items() if v}
    tell('参照 '+x['base'], A)
    tell('定稿 '+x['ref'], B)
    r = against(A, B)
    print(f'定稿对参照：+{r[0]} −{r[1]}，{r[2]:+.2f} 点 [{r[3]:+.2f}, {r[4]:+.2f}]')
    save(out/f'{kind}.json', dict(choice=x, seeds=[seeds[0], len(seeds)], steady=[sum(map(evalr.steady, v)) for v in (A, B)], sixes=[sum(map(evalr.sixes, v)) for v in (A, B)], dashed=[sum(map(data.dashed, v)) for v in (A, B)], against=r,
                                  past=[sum(bool(q['past']) for q in v) for v in (A, B)], same=same, files={t: digest(out/f'{kind}_{t}.jsonl.gz') for t in ('base', 'final')}, faults=bad, at=stamp()))
    if bad:
        raise SystemExit(f'kept, but not in order: {bad}')


def ready(run, kind='gate'):
    """The choice, if its promotion games are there, whole, in order and of these very weights; no cross game is played before."""
    x, out = choice(run), HOME/'final'/run
    if not (out/f'{kind}.json').exists():
        raise SystemExit('the promotion games come first')
    r = read(out/f'{kind}.json')
    rows = {t: evalr.load(out/f'{kind}_{t}.jsonl.gz') for t in ('base', 'final')}
    seeds = c.seeds(kind, 4096, 4096)           # the half that was set aside, whatever the report says
    if r['seeds'] != [seeds[0], len(seeds)]:
        raise SystemExit(f'the promotion report is of other seeds: {r["seeds"]}')
    bad = r['faults'] or {t: f for t, v in rows.items() if (f := cross.faults(v, seeds))}
    if bad or r['choice'] != x or any(digest(out/f'{kind}_{t}.jsonl.gz') != d for t, d in r['files'].items()) or list(against(rows['base'], rows['final'])) != r['against']:
        raise SystemExit(f'the promotion report does not hold: {bad or "another choice or other records"}')
    return x


if __name__ == '__main__':
    c.polite()
    c.check_seeds()
    what, run = sys.argv[1:3]
    if what == 'choose':
        choose(run, sys.argv[3])
    elif what == 'play':
        play(run)
    elif what == 'cross':
        cross.main(run, ready(run)['ref'])