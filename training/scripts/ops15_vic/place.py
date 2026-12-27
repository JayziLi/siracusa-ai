"""The placement of the normal rounds taught on 维多利亚's own teams (D91 note 13, after D64 and D70, whose scripts stay as they are).

    place.py label RUN FIRST N THREADS [GEN K:S SHARE]     battles of other placements in the rounds a net reaches; on the processor, idle priority
    place.py fit OUT.pt EPOCHS LR FROM.pt RECORDS…     the scorer taught with them, from the scorer FROM
    place.py play TAG RUN GEN FIRST N                  greedy games of a net with a placement (GEN a .genrs below results/ops15); on the card
    place.py search TAG RUN GEN FIRST N THREADS K:S     the same with K more placements battled S times before every normal round; on the processor, idle priority
    place.py pair A B                                  the same openings under two tags, game by game

RUN is a run of ops15_vic (its final.pt). FIRST counts training seeds; 7,000,000 and on are this file's (no run of 维多利亚 has played them)."""
import ctypes, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = ROOT/'results/ops15/vic/place'
GEN3 = 'results/ops15/scale/place/gen3/gen.genrs'


def label(run, first, n, threads, gen=GEN3, ks='16:2', share='0.5'):
    import kit, common as c, data, evalr
    import gain_policy as gp
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    assert 7_000_000 <= first and first+n <= 7_100_000
    D.mkdir(parents=True, exist_ok=True)
    f = D/f'{run}_{first}_{n}.jsonl'
    assert not f.exists(), f
    x = dict(kit.switches(kit.seat_of(5, gen)), ECON_GEN_LABEL=ks, ECON_GEN_LABEL_PN=share, ECON_GEN_LABEL_FILE=str(f))
    t, won = time.time(), 0
    with data.FlatArena(D/f'engine_{first}', exe=c.OPS15/kit.ENGINE, threads=threads, extra=x, gpu=False) as a:
        q = a.submit(list(c.seeds('train', n, first)), gp.model_for(f'vic/runs/{run}/final.pt'), (0.,))
        for i, g in enumerate(q):
            won += data.steady(evalr.condense(g.result()[0]))
            q[i] = None
            if i % 100 == 99:
                print(i+1, 'games', round(time.time()-t), 's', won, 'won', f'{f.stat().st_size/1e6:.0f} MB', flush=True)
                if c.room() < 2.5e9:
                    import os
                    print('too little memory, stops', flush=True)
                    os._exit(3)
    print(n, 'games', round(time.time()-t), 's, records', sum(1 for _ in f.open(encoding='utf8')), 'won', won, 'bytes', f.stat().st_size)


def fit(out, epochs, lr, start, files):
    sys.path.insert(0, str(ROOT/'scripts/ops15_scale/place'))
    import place_fit as pf, scorer_ref as SR
    load = SR.load_scorer
    SR.load_scorer = lambda _, dev: load(start, dev)
    pf.fit(out, epochs, lr, files)


def play(tag, run, gen, first, n):
    import kit, common as c, data, evalr
    import gain_policy as gp
    assert 7_100_000 <= first and first+n <= 7_200_000
    why = c.halt() or c.playing()
    if why:
        raise SystemExit('not now: '+why)
    c.polite()
    f = D/'games'/f'{tag}.jsonl.gz'
    f.parent.mkdir(parents=True, exist_ok=True)
    assert not f.exists(), f
    kit.torch.cuda.set_per_process_memory_fraction(.3)
    t = time.time()
    with data.FlatArena(D/f'engine_{tag}', exe=c.OPS15/kit.ENGINE, threads=192, extra=kit.switches(kit.seat_of(5, 'results/ops15/'+gen))) as a:
        rows = evalr.games(a, gp.model_for(f'vic/runs/{run}/final.pt'), (0.,), c.seeds('train', n, first))
    evalr.keep(f, rows)
    print(evalr.line(tag, evalr.report(rows)), round(time.time()-t), 's')


def search(tag, run, gen, first, n, threads, ks):
    import os
    import kit, common as c, data, evalr
    import gain_policy as gp
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    assert 7_100_000 <= first and first+n <= 7_200_000
    f = D/'games'/f'{tag}.jsonl.gz'
    assert not f.exists(), f
    x = dict(kit.switches(kit.seat_of(5, 'results/ops15/'+gen)), **({'ECON_GEN_SEARCH_NORMAL': ks} if ks != '0' else {}))
    t, rows = time.time(), []
    with data.FlatArena(D/f'engine_{tag}', exe=c.OPS15/kit.ENGINE, threads=threads, extra=x, gpu=False) as a:
        q = a.submit(list(c.seeds('train', n, first)), gp.model_for(f'vic/runs/{run}/final.pt'), (0.,))
        for i, g in enumerate(q):
            rows.append(evalr.condense(g.result()[0]))
            q[i] = None
            if i % 100 == 99:
                print(i+1, round(time.time()-t), 's', sum(map(data.steady, rows)), f'{c.room()/1e9:.1f} GB', flush=True)
                if c.room() < 3e9:
                    print('too little memory, stops', flush=True)
                    os._exit(3)
    evalr.keep(f, rows)
    print(evalr.line(tag, evalr.report(rows)), round(time.time()-t), 's')


def pair(a, b):
    import kit, data, evalr
    import numpy as np
    A, B = (evalr.load(D/'games'/f'{t}.jsonl.gz') for t in (a, b))
    assert [g['seed'] for g in A] == [g['seed'] for g in B]
    for name, f in (('开着维赢', data.steady), ('到 R15', lambda g: '15' in g['at'] or 15 in g['at']), ('打过首领', lambda g: g['cleared'])):
        x = np.array([[bool(f(g)) for g in A], [bool(f(g)) for g in B]], float)*100
        d = x[1]-x[0]
        print(f'{name}: {a} {x[0].mean():.2f} → {b} {x[1].mean():.2f}  差 {d.mean():+.2f} ± {1.96*d.std()/len(d)**.5:.2f}  只有新的 {(d > 0).sum()} / 只有旧的 {(d < 0).sum()}')


if __name__ == '__main__':
    what, a = sys.argv[1], sys.argv[2:]
    if what == 'label':
        label(a[0], *map(int, a[1:4]), *a[4:])
    elif what == 'fit':
        fit(a[0], int(a[1]), float(a[2]), a[3], a[4:])
    elif what == 'play':
        play(*a[:3], *map(int, a[3:]))
    elif what == 'search':
        search(*a[:3], *map(int, a[3:6]), a[6])
    else:
        pair(*a)
