"""D68: one net learns whole games of several policies, so that a run starts from a policy that has more than one way of playing.

    python -B -X utf8 scripts/ops15_scale/blend.py NAME plan.json          results/ops15/scale/blend/NAME
    python -B -X utf8 scripts/ops15_scale/blend.py NAME plan.json dry      one block without learning: what every teacher has to show

Every teacher plays the same openings, one game each, with the switches of the run that the student is for. Kept are wins by the standard of
D49 with six. Of the first teacher, where the student starts, all of them; of the others only those that had at least two of 精准, 奥术 and 迅捷
active with layers at R14. A game is followed as a whole: at each of its decisions the student learns the distribution of the policy that
played it. An opening counts once, however many of its games are kept; the kinds of games get factors that bring their parts of the whole
near the wanted ones (`share`), none above `most`. Bans, pool and hand are in the input, so where one way of playing wins more often than
another the student sees more of it there. Plays training seeds that no run uses on these rules."""
import collections, copy, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import torch
import common as c
import data, learn, evalr, inside
import gain_policy as gp
import online
from common import HOME, OPS15, read, save, stamp

spec = importlib.util.spec_from_file_location('scale_train', Path(__file__).with_name('train.py'))      # 'train' alone would be the old line's
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)

PLAN = dict(run='X11', teachers=dict(X7='scale/runs/X7/m1_0921600.pt', X3='scale/runs/X3/m1_0153600.pt', X2='scale/runs/X2/m1_0102400.pt', L2='scale/runs/L2/m1_2457600.pt', T1='scale/runs/T1/w0153600.pt'),
            openings=512, blocks=32, seed0=1_300_000, epochs=2, mb=2048, lr=2e-4, headlr=1e-3, vf=.5, share=dict(one=.45, ps=.30, pa=.20, more=.05), most=6., evalgames=4096,
            start='',           # what the student is at first, if not the first teacher
            need='')            # 'p', 'a' or 's': of the other teachers only games with this one open are kept, all as the kind 'more' (D74)
NAMES = dict(one='单开', ps='精准+迅捷', pa='精准+奥术', more='奥术+迅捷或三开')


def open_at(g, r=14):
    """Which of 精准, 奥术 and 迅捷 are active with layers at the end of round r: 'p', 'a', 's' together, None for a game without that round."""
    m, d = (next((v for v in g[k] if v[0] == r), None) for k in ('mix', 'dash'))
    return None if m is None or d is None else ''.join(k for k, n, on in (('p', m[2], m[3]), ('a', m[5], m[6]), ('s', d[2], d[3])) if on and n > 0)


def kind(g, first, need=''):
    """The kind of a game that is kept, or None."""
    x = open_at(g)
    if x is None or not data.sixes(g):
        return None
    if need and (not first or need in x):
        return 'more' if need in x and len(x) >= 2 else None
    return {'ps': 'ps', 'pa': 'pa'}.get(x, 'more') if len(x) >= 2 else 'one' if first else None


def factors(seen, share, most, steps=60):
    """Factors of the kinds for which their parts of all openings (every one counts 1) come near `share`. `seen`: per opening the kinds of its games."""
    m, seen = dict.fromkeys(share, 1.), [x for x in seen if x]
    for _ in range(steps):
        part = dict.fromkeys(share, 0.)
        for x in seen:
            total = sum(m[k] for k in x)
            for k in x:
                part[k] += m[k]/total/len(seen)
        m = {k: m[k]*(share[k]/max(part[k], 1e-6))**.5 for k in m}
        m = {k: min(v/m['one'], most) for k, v in m.items()}
    return m, {k: round(v, 3) for k, v in part.items()}


def head_rows(b):
    """(features, mask, game) of 御守之力's decisions."""
    cn = np.concatenate([x[0] for x in b.com])
    x, mask = np.zeros((len(cn), int(cn.max()), gp.WIDTH), np.float32), np.arange(int(cn.max())) < cn[:, None]
    x[mask] = np.concatenate([y[5] for y in b.com])
    return torch.from_numpy(x).to(b.dev), torch.from_numpy(mask).to(b.dev), np.repeat(np.arange(len(b.com)), [len(y[0]) for y in b.com])


def told(m):
    return round(100*float(np.mean(m)), 1) if len(m) else None


def groups(rows):
    """Of the games that reached R14: percent with each, with at least two, with all three active and with layers."""
    x = [v for v in map(open_at, rows) if v is not None]
    return {**{k: told([q in v for v in x]) for q, k in (('p', '精准'), ('a', '奥术'), ('s', '迅捷'))}, '两个以上': told([len(v) >= 2 for v in x]), '精准+奥术': told([{'p', 'a'} <= set(v) for v in x]), '精准+迅捷': told([{'p', 's'} <= set(v) for v in x]), '三个': told([len(v) == 3 for v in x])}


def run(name, own, dry):
    q, folder = {**PLAN, **own}, HOME/'blend'/name
    if (folder/'student.pt').exists():
        raise SystemExit('done before: '+str(folder))
    cfg = learn.Config(**read(HOME/'runs'/q['run']/'config.json'))
    save(folder/'plan.json', dict(q, sha={k: c.digest(OPS15/v) for k, v in q['teachers'].items()}, switches=train.switches(cfg), engine=c.digest(OPS15/cfg.engine), started=stamp()))
    inside.limit(2)
    torch.cuda.set_per_process_memory_fraction(min(.9, 15.5e9/torch.cuda.get_device_properties(0).total_memory))
    names = list(q['teachers'])
    cpus = [gp.model_for(v) for v in q['teachers'].values()]
    for m in cpus:                                      # nobody is told the core
        learn.tie(m, start=True)
    cards = [copy.deepcopy(m).cuda().train().requires_grad_(False) for m in cpus]
    net = gp.model_for(q['start'] or q['teachers'][names[0]]).cuda().train()
    learn.tie(net, start=True)
    econ = [v for k, v in net.named_parameters() if not k.startswith('suzuran.')]
    opt = torch.optim.AdamW(econ, lr=q['lr'], eps=1e-5, weight_decay=0., fused=True)
    hopt = torch.optim.AdamW(net.suzuran.parameters(), lr=q['headlr'], eps=1e-5, weight_decay=0.)
    rng, seen, log, store, total = np.random.default_rng(q['seed0']), [], [], data.Store(), q['blocks']*q['epochs']

    def alive(*_):
        why = c.halt() or c.playing() or (c.room() < train.LEAST and 'little memory left')
        if why:
            raise SystemExit('stopped: '+why)
    with data.FlatArena(folder/'engine', exe=OPS15/cfg.engine, threads=192, extra=train.switches(cfg)) as a:
        for it in range(1 if dry else q['blocks']):
            t0, n = time.monotonic(), q['openings']
            seeds = list(c.seeds('train', n, q['seed0']+it*n))
            kept, kinds, about = [], [[] for _ in seeds], {}
            for k, m in enumerate(cpus):
                res, rows = a.submit(seeds, m, (0.,), 1.), []
                for i in range(n):
                    z, f = res[i].result()
                    res[i], g = None, data.brief(z)
                    rows.append(g)
                    if kd := kind(g, not k, q['need']):
                        kept.append((z, f, k, i, kd))
                        kinds[i].append(kd)
                    if i % 64 == 0:
                        alive()
                about[names[k]] = dict(胜=told([data.steady(g) for g in rows]), 留下=sum(x[2] == k for x in kept), 类=dict(collections.Counter(x[4] for x in kept if x[2] == k)), **groups(rows))
            seen += kinds
            fac, part = factors(seen, q['share'], q['most'])
            w = np.array([fac[kd]/sum(fac[x] for x in kinds[i]) for *_, i, kd in kept])
            t1 = time.monotonic()
            row = dict(block=it, games=len(kept), openings=sum(map(bool, kinds)), factors={k: round(v, 2) for k, v in fac.items()}, parts=part, teachers=about)
            if dry:
                print(json.dumps(row, ensure_ascii=False, indent=1), round(t1-t0, 1), 's'); return
            b = data.Batch('cuda', store, len(kept))
            for i in range(0, len(kept), 64):
                b.add([(z, f) for z, f, *_ in kept[i:i+64]])
            who = np.array([x[2] for x in kept])
            del kept
            data.untold(b.close())
            want, value, mate = torch.empty(len(b.ca), device=b.dev), torch.empty(b.n, device=b.dev), who[b.game]
            with torch.no_grad():
                for k, m in enumerate(cards):
                    for ids, s in b.sorted_ids(4096, np.flatnonzero(mate == k)):
                        x, cp, cm = b.rows(ids, s)
                        want[cp[cm]] = m(x)[0].masked_fill(~cm, -1e9).log_softmax(1)[cm]
                for ids, s in b.sorted_ids(4096):
                    value[ids] = cards[0](b.rows(ids, s)[0])[1]
            off = (want[b.ko+b.actd]-b.lpd).abs().max().item()
            assert off < .025, ('the engine plays another policy', off)
            wd = torch.as_tensor(w[b.game]/w[b.game].mean(), dtype=torch.float32, device=b.dev)
            spread, logs = float(value.std())+1e-6, []
            for ep in range(q['epochs']):
                j = it*q['epochs']+ep
                for g in opt.param_groups:
                    g['lr'] = q['lr']*min(1., (j+1)/2)*(1-.9*j/total)
                for part_ in learn.minibatches(b.kn, q['mb'], 4, rng):
                    ids = torch.from_numpy(part_).to(b.dev)
                    x, cp, cm = b.rows(ids, (int(b.tn[part_].max()), int(b.kn[part_].max())))
                    lg, v = net(x)
                    la, t = lg.masked_fill(~cm, -1e9).log_softmax(1), want[cp].masked_fill(~cm, -1e9)
                    kl = (t.exp()*(t-la).masked_fill(~cm, 0)).sum(1)
                    vl = ((v-value[ids])/spread).square().mean()
                    opt.zero_grad(set_to_none=True)
                    ((kl*wd[ids]).mean()+q['vf']*vl).backward()
                    torch.nn.utils.clip_grad_norm_(econ, 1., error_if_nonfinite=True)
                    opt.step()
                    first = torch.from_numpy(mate[part_] == 0).to(b.dev)
                    logs.append(torch.stack([(kl*first).sum()/first.sum().clamp(min=1), (kl*~first).sum()/(~first).sum().clamp(min=1), vl]).detach())
            learn.tie(net)
            x, mask, whose = head_rows(b)
            hw = torch.as_tensor(w[whose]/w[whose].mean(), dtype=torch.float32, device=b.dev)
            with torch.no_grad():
                hwant = torch.empty(mask.shape, device=b.dev)
                for k, m in enumerate(cards):
                    at = torch.from_numpy(np.flatnonzero(who[whose] == k)).to(b.dev)
                    if len(at):
                        hwant[at] = m.suzuran(x[at], mask[at])[0].float().masked_fill(~mask[at], -1e9)
            for _ in range(60):
                la = net.suzuran(x, mask)[0].float()
                hkl = ((hwant.exp()*(hwant-la).masked_fill(~mask, 0)).sum(1)*hw).mean()
                hopt.zero_grad(set_to_none=True)
                hkl.backward()
                hopt.step()
            ls = torch.stack(logs)
            assert torch.isfinite(ls).all() and torch.isfinite(hkl)
            row.update(kl=[[round(v, 4) for v in z.mean(0).tolist()] for z in (ls[:20], ls[-20:])], head=round(hkl.item(), 4), off=round(off, 5), decisions=b.n, sec=[round(t1-t0, 1), round(time.monotonic()-t1, 1)])
            log.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'teachers' or it % 8 == 0}, ensure_ascii=False), flush=True)
            save(folder/'log.json', log)
            del b, want, value, wd, x, mask, hwant, hw
        online.write_weights(net, folder/'student.part')
        (folder/'student.part').replace(folder/'student.pt')
        first = None
        for who, m in (('base', cpus[0]), ('student', gp.model_for(f'scale/blend/{name}/student.pt'))):     # greedily on the seeds that every run is followed by
            rows = evalr.games(a, m, (0.,), c.seeds('track', q['evalgames']), each=lambda n: alive() if n % 256 == 0 else None)
            evalr.keep(folder/f'eval_{who}.jsonl.gz', rows)
            print(evalr.line(who, evalr.report(rows)), '| R14 有层', groups(rows), '|', evalr.paired(first, rows, evalr.steady) if first else '', flush=True)
            first = first or rows
    save(folder/'result.json', dict(finished=stamp(), student=c.digest(folder/'student.pt')))


if __name__ == '__main__':
    why = c.halt() or c.playing()
    if why:
        raise SystemExit('not now: '+why)
    c.polite()
    c.check_seeds()
    run(sys.argv[1], read(c.ROOT/sys.argv[2]), sys.argv[3:] == ['dry'])      # the old modules change the working directory on import
