"""D91: one net learns whole won games that kept 维多利亚 open, so that a run starts from a policy that has this way of playing.

    python -B -X utf8 scripts/ops15_vic/teach.py NAME plan.json          results/ops15/vic/teach/NAME
    python -B -X utf8 scripts/ops15_vic/teach.py NAME plan.json dry      one block without learning: what every teacher has to show

A teacher is a net with one general leaning, more 维多利亚, of some strength; no condition about rounds, operators, items or levels goes into it.
Every teacher plays the same openings. Kept are the games that beat the core with the covenant open from R8 to the end (kit.steady). At each
decision of such a game the student learns the distribution of the policy that played it, leaning included, and then plays without one. An opening
counts once, however many of its games are kept. The student starts as `start`."""
import collections, copy, json, sys, time
import kit
import numpy as np, torch
import common as c, data, evalr, learn, inside, online
import gain_policy as gp
from common import OPS15, read, save, stamp

PLAN = dict(teachers={f'b{k}': dict(ref='vic/base.pt', p=[k]) for k in (14, 16, 18, 20, 22, 25)}, start='vic/base.pt', diy=5, place='results/ops15/scale/place/gen3/gen.genrs', lead='', engine=kit.ENGINE,
            openings=2048, blocks=12, seed0=6_000_000, epochs=3, mb=1024, lr=2e-4, vf=.5, window=384, evalgames=4096, card=6.5e9)


def alive():
    why = c.halt() or c.playing() or (c.room() < 1.5e9 and 'little memory left')
    if why:
        raise SystemExit('stopped: '+why)


def stream(a, m, p, seeds, window):
    """(place among the seeds, record, decisions) of a training game each; only `window` games are held at a time."""
    q, i = collections.deque(), 0
    while i < len(seeds) or q:
        if i < len(seeds) and len(q) <= window//2:
            q.extend(zip(range(i, i+window//2), a.submit(seeds[i:i+window//2], m, p, 1.)))
            i += window//2
        j, f = q.popleft()
        yield (j, *f.result())


def run(name, own, dry):
    q, folder = {**PLAN, **own}, kit.HOME/'teach'/name
    if (folder/'student.pt').exists():
        raise SystemExit('done before: '+str(folder))
    s = kit.seat_of(q['diy'], q['place'], q['lead'])
    save(folder/'plan.json', dict(q, sha={k: c.digest(OPS15/v['ref']) for k, v in q['teachers'].items()}, engineSha=c.digest(OPS15/q['engine']), switches=kit.switches(s), started=stamp()))
    inside.limit(2)
    torch.cuda.set_per_process_memory_fraction(q['card']/torch.cuda.get_device_properties(0).total_memory)
    names, refs = list(q['teachers']), sorted({v['ref'] for v in q['teachers'].values()})
    cpus = {r: gp.model_for(r) for r in refs}
    for m in cpus.values():
        learn.tie(m, start=True)
    cards = {r: copy.deepcopy(m).cuda().train().requires_grad_(False) for r, m in cpus.items()}
    first = gp.model_for(q['start'])
    learn.tie(first, start=True)
    net, old = copy.deepcopy(first).cuda().train(), copy.deepcopy(first).cuda().train().requires_grad_(False)
    econ = [v for k, v in net.named_parameters() if not k.startswith('suzuran.')]
    opt = torch.optim.AdamW(econ, lr=q['lr'], eps=1e-5, weight_decay=0., fused=True)
    rng, log, store, total = np.random.default_rng(q['seed0']), [], data.Store(), q['blocks']*q['epochs']
    with data.FlatArena(folder/'engine', exe=OPS15/q['engine'], threads=192, extra=kit.switches(s)) as a:
        for it in range(1 if dry else q['blocks']):
            t0, n = time.monotonic(), q['openings']
            seeds, kept, about = list(c.seeds('train', n, q['seed0']+it*n)), [], {}
            for k, who in enumerate(names):
                m, rows = q['teachers'][who], collections.Counter()
                for i, z, f in stream(a, cpus[m['ref']], m['p'], seeds, q['window']):
                    g = data.brief(z)
                    rows.update(won=g['hidden'], open=kit.kept(g), kept=kit.steady(g), whole=kit.sixes(g))
                    if kit.steady(g):
                        kept.append((z, f, k, i, g))
                    if i % 128 == 0:
                        alive()
                about[who] = dict(rows)
            per = collections.Counter(x[3] for x in kept)
            t1 = time.monotonic()
            x14 = [v for v in (kit.at(x[4], 14) for x in kept) if v]
            row = dict(block=it, kept=len(kept), openings=len(per), decisions=sum(len(x[1]) for x in kept), teachers=about, layers14=float(np.median([v[2] for v in x14])), members14=round(float(np.mean([v[3] for v in x14])), 2),
                       turned14=round(float(np.mean([v[5] > 0 for v in x14])), 3), own=round(float(np.mean([x[4]['own'] for x in kept])), 3))
            if dry:
                print(json.dumps(row, ensure_ascii=False, indent=1), round(t1-t0, 1), 's')
                return
            w, who = np.array([1/per[x[3]] for x in kept]), np.array([x[2] for x in kept])
            b = data.Batch('cuda', store, len(kept))
            for i in range(0, len(kept), 64):
                b.add([(z, f) for z, f, *_ in kept[i:i+64]])
            del kept
            data.untold(b.close())
            want, value, mate = torch.empty(len(b.ca), device=b.dev), torch.empty(b.n, device=b.dev), who[b.game]
            with torch.no_grad():
                for k, v in enumerate(names):
                    m = cards[q['teachers'][v]['ref']]
                    for ids, size in b.sorted_ids(2048, np.flatnonzero(mate == k)):
                        x, cp, cm = b.rows(ids, size)
                        want[cp[cm]] = (m(x)[0]+b.bias[cp]).masked_fill(~cm, -1e9).log_softmax(1)[cm]
                for ids, size in b.sorted_ids(2048):
                    value[ids] = old(b.rows(ids, size)[0])[1]
            off = (want[b.ko+b.actd]-b.lpd).abs().max().item()
            assert off < .025, ('the engine plays another policy', off)
            wd = torch.as_tensor(w[b.game]/w[b.game].mean(), dtype=torch.float32, device=b.dev)
            spread, logs = float(value.std())+1e-6, []
            for ep in range(q['epochs']):
                j = it*q['epochs']+ep
                for g in opt.param_groups:
                    g['lr'] = q['lr']*min(1., (j+1)/2)*(1-.9*j/total)
                for part in learn.minibatches(b.kn, q['mb'], 4, rng):
                    ids = torch.from_numpy(part).to(b.dev)
                    x, cp, cm = b.rows(ids, (int(b.tn[part].max()), int(b.kn[part].max())))
                    lg, v = net(x)
                    la, t = lg.masked_fill(~cm, -1e9).log_softmax(1), want[cp].masked_fill(~cm, -1e9)
                    kl = (t.exp()*(t-la).masked_fill(~cm, 0)).sum(1)
                    vl = ((v-value[ids])/spread).square().mean()
                    opt.zero_grad(set_to_none=True)
                    ((kl*wd[ids]).mean()+q['vf']*vl).backward()
                    torch.nn.utils.clip_grad_norm_(econ, 1., error_if_nonfinite=True)
                    opt.step()
                    logs.append(torch.stack([kl.mean(), vl]).detach())
            learn.tie(net)
            ls = torch.stack(logs)
            assert torch.isfinite(ls).all()
            row.update(kl=[round(z[:, 0].mean().item(), 4) for z in (ls[:20], ls[-20:])], off=round(off, 5), steps=len(ls), sec=[round(t1-t0, 1), round(time.monotonic()-t1, 1)])
            log.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'teachers' or it % 6 == 0}, ensure_ascii=False), flush=True)
            save(folder/'log.json', log)
            del b, want, value, wd
            online.write_weights(net, folder/'student.part')
        (folder/'student.part').replace(folder/'student.pt')
        rows = evalr.games(a, gp.model_for(f'vic/teach/{name}/student.pt'), (0.,), c.seeds('track', q['evalgames']), each=lambda n: alive() if n % 256 == 0 else None)
        evalr.keep(folder/'eval_student.jsonl.gz', rows)
        r = evalr.report(rows)
        print(evalr.line('student', r), flush=True)
    save(folder/'result.json', dict(finished=stamp(), student=c.digest(folder/'student.pt'), report=r))


if __name__ == '__main__':
    alive()
    c.polite()
    c.check_seeds()
    run(sys.argv[1], read(c.ROOT/sys.argv[2]), sys.argv[3:] == ['dry'])
