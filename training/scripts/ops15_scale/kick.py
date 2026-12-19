"""D49: show a trained policy what it never tries, once, and branch a run off with the weights that came of it.

    python -B -X utf8 scripts/ops15_scale/kick.py NAME plan.json            results/ops15/scale/kick/NAME
    python -B -X utf8 scripts/ops15_scale/kick.py NAME plan.json fork RUN   then runs/RUN: the old run's whole state with these weights

L2 buys an investor once in 2,262 chances and no 迅捷 operator beside 忍冬, so nothing it could learn from ever happens. The teacher is the
old policy itself with the chances of a few kinds of actions brought to 10 or 20 percent together (goal); within a kind and among all
others the old proportions stay. The student plays its own games, by its own weights alone, and learns the teacher's whole distribution
on them, the head for 御守之力 likewise, and the old critic's values. Afterwards no preference is left anywhere: what is worth keeping is
for the games to decide. Plays training seeds that no run uses."""
import copy, json, shutil, sys, time
import numpy as np
import torch
import common as c
import data, learn, evalr, inside
import gain_policy as gp
import online
from common import HOME, OPS15, read, save, stamp

BUY, SELL, FIELD, BENCH, EQUIP, OFFER = 1, 2, 6, 7, 8, 9        # cands.mjs TYPES
GRANT, NEW, COUNTS, WHICH = 48, 49, 52, 60                      # its columns for 变形同构体: gives a covenant, one the piece has not, that counts now; which
PLAN = dict(state='scale/runs/L2/state.pt', engine='rust_gain/engine_v3/ops15_env.dll', games=1024, rounds=8, epochs=2, seed0=7_100_000, mb=2048, lr=2e-4, headlr=1e-3, vf=.5,
            buy=.1, offer=.15, field=.2, room=.1, give=.15, call=.2, lose=.005, evalgames=4096, whole=None, ship=None, call_from=8, front='', diy='',
            weights='',         # what the teacher is, if not the state's trained weights: one of that run's means, say
            more=None,          # [games, offset]: training seeds that no run uses, played besides the evaluation's
            known='',           # its games on the evaluation's seeds under the same rules, if they were played before
            lend=None)          # D57: another policy is the teacher where the investors are not together, see lent()


def kinds(key):
    """The vocabulary's numbers (below elite) of the operators with a covenant of their own."""
    return np.array([i+1 for i, w in enumerate(read(data.VOCAB)['chess']) if w.endswith('_a') and key in (gp.CHESS.get(w) or {}).get('bonds', [])])


# D57: where three different investors are not there by round `since`, the play of `weights` (L2: 5 本 and three 精准) is what is learnt. A team
# that took that line buys no more of them, so the rule holds by itself to the end of the game. `few`: {round: fewer than so many}, if it is
# to depend on how many are there, e.g. {'10': 2, '12': 3}
LEND = dict(weights='scale/runs/L2/m1_2457600.pt', since=11, few=None, swift=False)        # `swift`: what it does with 迅捷 operators stays the old policy's


def lent(b, own_q):
    """Per decision: whether the other policy is the teacher there."""
    q = {**LEND, **own_q}
    step, who, _, bonds, _ = data.units(b)
    m = (bonds == data.BOND['invest']).any(1)
    n, below = data.different(step[m], who[m], b.n), np.zeros(17, int)
    for r, k in sorted((int(r), k) for r, k in (q['few'] or {q['since']: 3}).items()):
        below[r:] = k
    return n < below[b.rnd]


def swifts(b):
    """Per candidate: whether it buys, takes, sells, fields or benches a 迅捷 operator, or makes one with 变形同构体."""
    ca = b.ca[:, :2].cpu().numpy()
    kind, piece = ca[:, 0], data.base_of()[ca[:, 1]]
    cd = b.cd[:, [GRANT, NEW, COUNTS, WHICH+data.BOND['swift']-1]].float().cpu().numpy() > .5
    return np.isin(piece, kinds('swiftShip')) & np.isin(kind, (BUY, OFFER, SELL, FIELD, BENCH)) | (kind == EQUIP) & cd.all(1)


def mixed(old, new, own, n, m):
    """The chances of the candidates m as the old policy has them, the rest of every decision shared out as the new one does."""
    old, new = old.double(), new.double()
    rest = (1-together(old, own, n, m)).clamp(min=1e-12).log()-lse(new[~m], own[~m], n)
    out = torch.where(m, old, new+rest[own])
    return out-lse(out, own, n)[own]


def groups(b, q):
    """What the teacher changes: [(name, the candidates, the chance of them together, 'up' to at least that or 'down' to at most that)]."""
    base = data.base_of()
    step, who, field, bonds, _ = data.units(b)
    has = lambda k: (bonds == data.BOND[k]).any(1)
    inv, sw = has('invest'), has('swift')
    n_inv, n_two, n_on = (data.different(step[m], who[m], b.n) for m in (inv, sw, sw & field))
    key, some = step.astype(np.int64)*1000+who, np.isin
    copies = np.unique(key, return_counts=True)
    ca = b.ca[:, :3].cpu().numpy()
    kind, piece = ca[:, 0], base[ca[:, 1]]
    own = np.repeat(np.arange(b.n), b.kn)
    r, mine = b.rnd[own], own.astype(np.int64)*1000+piece
    there = np.searchsorted(copies[0], mine).clip(max=len(copies[0])-1)
    held = np.where(copies[0][there] == mine, copies[1][there], 0)
    fielded = some(mine, np.unique(key[field]))
    investor, swift, sira = (some(piece, kinds(k)) for k in ('investShip', 'swiftShip', gp.MAIN))
    lemuen = piece == read(data.VOCAB)['chess'].index('chess_char_6_18_a')+1
    cd = b.cd[:, [GRANT, NEW, COUNTS, WHICH+data.BOND['swift']-1]].float().cpu().numpy() > .5
    full = (b.tf[b.to, 16] > .999).cpu().numpy()[own]
    n_inv, n_two, n_on = n_inv[own], n_two[own], n_on[own]
    lone, pair = (held == 1) & (kind == SELL), (n_two >= 2) & (n_on < 2) & (r >= 12)
    if q['whole'] is not None:
        return whole(q['whole'], locals(), words())
    if q['ship'] is not None:
        return ship(q['ship'], locals(), words())
    want_inv = investor & (held == 0) & (n_inv < 3) & (r >= 5) & (r <= 13)
    want_sw = swift & (held == 0) & (r >= 9) & ((n_two < 2) | lemuen & (r >= 10))
    # first what is not to be done, all of it together: what was nearly certain leaves room for all the others in proportion, also for the next thing
    # that is not to be done; what is to be tried gets its own chance afterwards
    stay = lone & investor & (n_inv <= 3) & (r <= 14) | lone & swift & (n_two <= 2) & (r >= 7) | ((kind == BENCH) | (kind == SELL)) & swift & fielded & (n_two >= 2) & (n_on <= 2) & (r >= 12)
    return [('卖掉或撤下没凑齐的', stay, q['lose'], 'down'),
            ('买投资人', want_inv & (kind == BUY), q['buy'], 'up'), ('奖励选投资人', want_inv & (kind == OFFER), q['offer'], 'up'),
            ('买第二名迅捷', want_sw & (kind == BUY), q['buy'], 'up'), ('奖励选迅捷', want_sw & (kind == OFFER), q['offer'], 'up'),
            ('迅捷上场', pair & (kind == FIELD) & swift & ~fielded, q['field'], 'up'), ('给迅捷腾位', pair & full & (kind == BENCH) & ~swift & ~sira, q['room'], 'up'),
            ('转职成迅捷', (kind == EQUIP) & cd.all(1) & (r >= 10), q['give'], 'up')]


def words():
    return read(data.VOCAB)['chess']


# the whole way of playing at once, for a probe of what it is worth: the chances are near one, and what comes next depends on what is there
WHOLE = dict(invest=.6, keep=.001, layer=.7, second=.5, best=.8, field=.85, room=.6, give=.7, early=4, until=12, pair=10, show=13)


def whole(own_q, v, w):
    """The groups of a team that stacks 迅捷 from the start (D49): three different investors by R12 and kept; 忍冬 bought whenever she is shown from R7 on,
    her elite never sold; a second 迅捷 operator from `pair` on, 蕾缪安 before all others; from `show` on both on the field. Three different 精准 stay
    there all the while (the first probe, P1, broke them up: 75% with two, 94% with three): 忍冬 takes the place of a Siracusa operator of cost 4
    or less that is nothing else of use, the second one that of an operator that is neither, or of a seventh Siracusa one. `v`: what groups()
    has worked out, per candidate."""
    q = {**WHOLE, **own_q}
    kind, piece, r, held, fielded, swift, sira, investor, n_inv, n_two, n_on, own, b, ca, step, who, field, has, key, mine, some = (v[k] for k in (
        'kind', 'piece', 'r', 'held', 'fielded', 'swift', 'sira', 'investor', 'n_inv', 'n_two', 'n_on', 'own', 'b', 'ca', 'step', 'who', 'field', 'has', 'key', 'mine', 'some'))
    her_id, gold = w.index(data.LAYERER)+1, w.index(data.LAYERER[:-1]+'b')+1
    her, elite = piece == her_id, ca[:, 1] == gold

    def there(m):
        """Per candidate: whether its decision has a piece of the kind m."""
        out = np.zeros(b.n, bool)
        out[step[m]] = True
        return out[own]
    best = who == w.index('chess_char_6_18_a')+1
    here, any_her, best_waits = there((who == her_id) & field), there(who == her_id), there(best) & ~there(best & field)
    n_sira, n_pre = (data.different(step[m & field], who[m & field], b.n)[own] for m in (has('sira'), has('preci')))
    on = np.unique(key[field], return_counts=True)
    at = np.searchsorted(on[0], mine).clip(max=len(on[0])-1)
    once = (on[0][at] == mine) & (on[1][at] == 1)           # the only one of its kind on the field
    cost = np.array([0]+[(gp.CHESS.get(k) or {}).get('tier') or 0 for k in w])[piece]
    preci = some(piece, kinds('preciShip'))
    take, off, late = (kind == BUY) | (kind == OFFER), kind == BENCH, r >= q['show']
    out, plain = (kind == SELL) | off, ~preci & ~swift & (cost <= 4)
    weak = swift & fielded & ~her & ~v['lemuen'] & best_waits & late         # gives way to 蕾缪安
    stay = (kind == SELL) & ((held == 1) & investor & ((n_inv == 3) & (r <= 14) | (n_inv < 3) & (r <= 12)) | (held == 1) & swift & (n_two <= 2) & (r >= 5) | elite)
    stay |= out & late & ~weak & (swift & fielded & (n_on <= 2) | preci & fielded & once & (n_pre <= 3) & (n_two >= 1))
    return [('卖掉或撤下没凑齐的', stay, q['keep'], 'down'),
            ('拿投资人', take & investor & (held == 0) & (n_inv < 3) & (r >= q['early']) & (r <= q['until']) & ((r <= 10) | (n_inv == 2)), q['invest'], 'up'),
            ('买忍冬', (kind == BUY) & her & (r >= 7) & (r <= 14), q['layer'], 'up'),
            ('拿第二名迅捷', take & swift & ~her & (held == 0) & (n_two < 2) & (r >= q['pair']), q['second'], 'up'),
            ('拿蕾缪安', take & v['lemuen'] & (held == 0) & (r >= 9), q['best'], 'up'),
            ('转职成迅捷', (kind == EQUIP) & v['cd'].all(1) & (r >= q['pair']) & (n_two < 3), q['give'], 'up'),
            ('为忍冬腾位', late & v['full'] & any_her & ~here & off & sira & plain, q['room'], 'up'),
            ('为第二名腾位', late & v['full'] & here & (n_two >= 2) & (n_on < 2) & off & ~preci & ~swift & (~sira | plain & (n_sira >= 7)), q['room'], 'up'),
            ('换上蕾缪安', off & weak & here & (n_on >= 2), q['room'], 'up'),
            ('迅捷上场', late & (kind == FIELD) & swift & ~fielded & (n_on < 2) & (her | (n_two >= 2) & (v['lemuen'] | ~best_waits)), q['field'], 'up')]


# D52: three different investors, for a teacher that plays the rest already. Nothing depends on the round where a piece is to be sold or not: P2's
# students could not tell 'two, after R12' from 'three' and sold both
SHIP = dict(buy=.7, offer=.8, keep=.001, gain=.7, early=5, until=14, alone=11)


def ship(own_q, v, w):
    """The groups of a team that opens 投资人: every different one is taken until there are three, the only piece of one is not sold (but for a full
    bench late in a game that will not see three), and with three
    there 忍冬 and 奥斯塔 are bought whenever they are shown, also second and later copies: each gives twice what it gives."""
    q = {**SHIP, **own_q}
    kind, piece, r, held, investor, b = (v[k] for k in ('kind', 'piece', 'r', 'held', 'investor', 'b'))
    step, who, _, bonds, at = data.units(b)
    m = (bonds == data.BOND['invest']).any(1) & (b.ti[at, 11] < 3).cpu().numpy()         # what waits outside the bench does not count
    n_inv, full = data.different(step[m], who[m], b.n)[v['own']], (b.tf[b.to, 9] < .05).cpu().numpy()[v['own']]
    hopeless = full & ((n_inv < 2) & (r > q['alone']) | (n_inv < 3) & (r > q['until']))
    new = investor & (held == 0) & (n_inv < 3) & (r >= q['early']) & (r <= np.where(n_inv == 2, q['until'], q['alone']))
    gives = v['some'](piece, [w.index(k)+1 for k in (data.LAYERER, data.REFRESHER)])
    return [('卖掉唯一的投资人', (kind == SELL) & investor & (held == 1) & (n_inv <= 3) & ~hopeless, q['keep'], 'down'),
            ('买投资人', new & (kind == BUY), q['buy'], 'up'), ('奖励选投资人', new & (kind == OFFER), q['offer'], 'up'),
            ('开着时买忍冬、奥斯塔', (kind == BUY) & gives & (n_inv >= 3) & (r >= 7), q['gain'], 'up')]


def together(lp, own, n, m):
    """The chance that each decision gives the candidates m together."""
    return torch.zeros(n, dtype=torch.float64, device=lp.device).index_add_(0, own[m], lp[m].exp())


def lse(lp, own, n):
    """Per decision the logarithm of the sum of exp(lp): exact also where the sum is 1e-30."""
    top = torch.full((n,), -torch.inf, dtype=torch.float64, device=lp.device).scatter_reduce_(0, own, lp, 'amax')
    return top+torch.zeros_like(top).index_add_(0, own, (lp-top[own]).exp()).log()


def goal(lp, own, n, gs):
    """The teacher's log-probabilities: one number is added to a group's scores where its chance is not what it should be. The odds come from
    the sums on both sides: the old policy sells a new investor with a chance that a float calls 1. → them, the decisions touched"""
    lp, hit = lp.double().clone(), torch.zeros(n, dtype=torch.bool, device=lp.device)
    for _, m, q, way in gs:
        m = torch.from_numpy(m).to(lp.device)
        odds, want = lse(lp[m], own[m], n)-lse(lp[~m], own[~m], n), float(np.log(q/(1-q)))
        at = odds.isfinite() & ((odds < want) if way == 'up' else (odds > want))
        lp[m] += torch.where(at, want-odds, 0.)[own[m]]
        lp -= lse(lp, own, n)[own]
        hit |= at
    return lp, hit


def head_goal(b, head, q, since=8):
    """(features, mask, the teacher's log-probabilities) of 御守之力's decisions: from R8 (`since`) on an elite 忍冬 gets at least the chance q."""
    cn = np.concatenate([x[0] for x in b.com])
    x, mask = np.zeros((len(cn), int(cn.max()), gp.WIDTH), np.float32), np.arange(int(cn.max())) < cn[:, None]
    x[mask] = np.concatenate([y[5] for y in b.com])
    rnd = np.concatenate([y[3] for y in b.com])
    her = (x[..., 14+gp.KINDS.index(data.LAYERER)] == 1) & (x[..., 9] == 1) & (rnd >= since)[:, None]
    x, mask, her = (torch.from_numpy(v).to(b.dev) for v in (x, mask, her))
    with torch.no_grad():
        lp = head(x, mask)[0].double()
        p = (lp.exp()*her).sum(1)
        at = (p > 0) & (p < q)
        lp = lp+torch.where(at, np.log(q/(1-q))-(p/(1-p)).clamp(min=1e-30).log(), 0.)[:, None]*her
        return x, mask, lp.masked_fill(~mask, -1e9).log_softmax(1), at


def run(name, own_plan):
    q, folder = {**PLAN, **own_plan}, HOME/'kick'/name
    if (folder/'student.pt').exists():
        raise SystemExit('done before: '+str(folder))
    old = torch.load(OPS15/q['state'], map_location='cpu', weights_only=True)
    save(folder/'plan.json', dict(q, stateSha=c.digest(OPS15/q['state']), games0=old['games'], round=old['round'], started=stamp()))
    store = data.Store()
    inside.limit(2)
    torch.cuda.set_per_process_memory_fraction(min(.9, 15.5e9/torch.cuda.get_device_properties(0).total_memory))
    cpu = gp.model_for(old['config']['init'])
    cpu.load_state_dict(torch.load(OPS15/q['weights'], map_location='cpu', weights_only=True)['net'] if q['weights'] else old['net'])
    online.write_weights(cpu, folder/'teacher.pt')
    teacher = copy.deepcopy(cpu).cuda().train().requires_grad_(False)       # as the engine computes: eval() takes a shortcut that is 3e-4 off
    net = copy.deepcopy(cpu).cuda().train()
    other = gp.model_for({**LEND, **q['lend']}['weights']).cuda().train().requires_grad_(False) if q['lend'] is not None else None
    econ = [v for k, v in net.named_parameters() if not k.startswith('suzuran.')]
    opt = torch.optim.AdamW(econ, lr=q['lr'], eps=1e-5, weight_decay=0., fused=True)
    hopt = torch.optim.AdamW(net.suzuran.parameters(), lr=q['headlr'], eps=1e-5, weight_decay=0.)
    rng, log, total = np.random.default_rng(q['seed0']), [], q['rounds']*q['epochs']

    def alive(*_):
        why = c.halt() or c.playing()
        if why:
            raise SystemExit('stopped: '+why)
    with data.FlatArena(folder/'engine', exe=OPS15/q['engine'], threads=192, extra={k: v for k, v in (('OPS15_FRONT', q['front']), ('OPS15_DIY', q['diy'])) if v} or None) as a:
        for it in range(q['rounds']+1):          # the last time only to see what the student does
            t0 = time.monotonic()
            cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
            b = data.untold(data.sample(a, cpu, (0.,), c.seeds('train', q['games'], q['seed0']+it*q['games']), 1., alive=alive, store=store))
            assert not b.bias.any()
            t1 = time.monotonic()
            lp, value = b.forward(teacher, value=True)
            if not it:                          # the student is the teacher still, and the engine played it
                e = (lp[b.ko+b.actd]-b.lpd).abs()
                print('engine against net, log-probabilities: mean', e.mean().item(), 'largest', e.topk(5)[0].tolist(), 'of actions with', b.lpd[e.topk(5)[1]].tolist(), flush=True)
                assert e.max().item() < 1e-3, 'the engine plays another policy'
            own = torch.repeat_interleave(torch.arange(b.n, device=b.dev), b.knd)
            if other is None:
                gs = groups(b, q)
                want, hit = goal(lp, own, b.n, gs)
            else:
                gs, hit = [], torch.from_numpy(lent(b, q['lend'])).to(b.dev)
                new = b.forward(other)
                if q['lend'].get('swift'):
                    new = mixed(lp, new, own, b.n, torch.from_numpy(swifts(b)).to(b.dev))
                want = torch.where(hit[own], new.double(), lp.double())
            now = b.forward(net).double()
            seen = {}
            for k, m, *_ in gs:
                m = torch.from_numpy(m).to(b.dev)
                i = torch.unique(own[m])
                seen[k] = [len(i), *(round(100*together(z, own, b.n, m)[i].mean().item(), 2) if len(i) else None for z in (lp.double(), want, now))]
            x, mask, hwant, hhit = head_goal(b, teacher.suzuran, q['call'], q['call_from'])
            want, spread, logs = want.float(), float(value.std())+1e-6, []
            if it < q['rounds']:
                for ep in range(q['epochs']):
                    k = (it*q['epochs']+ep)/total
                    for g in opt.param_groups:
                        g['lr'] = q['lr']*min(1., (k*total+1)/2)*(1-.9*k)
                    for part in learn.minibatches(b.kn, q['mb'], 4, rng):
                        ids = torch.from_numpy(part).to(b.dev)
                        rows, cp, cm = b.rows(ids, (int(b.tn[part].max()), int(b.kn[part].max())))
                        lg, v = net(rows)
                        la, t = lg.masked_fill(~cm, -1e9).log_softmax(1), want[cp].masked_fill(~cm, -1e9)
                        kl = (t.exp()*(t-la).masked_fill(~cm, 0)).sum(1)
                        vl = ((v-value[ids])/spread).square().mean()
                        opt.zero_grad(set_to_none=True)
                        (kl.mean()+q['vf']*vl).backward()
                        torch.nn.utils.clip_grad_norm_(econ, 1., error_if_nonfinite=True)
                        opt.step()
                        h = hit[ids]
                        logs.append(torch.stack([(kl*h).sum()/h.sum().clamp(min=1), (kl*~h).sum()/(~h).sum().clamp(min=1), vl]).detach())
                learn.tie(net)
                for _ in range(60):
                    la = net.suzuran(x, mask)[0]
                    hkl = (hwant.exp()*(hwant-la).masked_fill(~mask, 0)).sum(1).mean()
                    hopt.zero_grad(set_to_none=True)
                    hkl.float().backward()
                    hopt.step()
                ls = torch.stack(logs)
                assert torch.isfinite(ls).all()
            t2 = time.monotonic()
            if other is not None:               # how far the student is from each teacher, where it is the teacher
                far = torch.zeros(b.n, dtype=torch.float64, device=b.dev).index_add_(0, own, want.exp()*(want-now).clamp(max=50.))
                seen = {'借来的局面 %': round(100*hit.float().mean().item(), 1), '有借的局 %': round(100*len(np.unique(b.game[hit.cpu().numpy()]))/len(b.z), 1), '离老师：借来的、其余': [round(far[hit].mean().item(), 4), round(far[~hit].mean().item(), 4)],
                        '有借的局胜 %': round(100*float(np.mean([data.steady(b.z[i]) for i in np.unique(b.game[hit.cpu().numpy()])])), 1)}
            row = dict(round=it, steady=round(100*sum(map(data.steady, b.z))/len(b.z), 1), cleared=round(100*sum(g['cleared'] for g in b.z)/len(b.z), 1), layers=float(np.median([g['layers'] for g in b.z])), touched=round(100*hit.float().mean().item(), 1),
                       kl=[[round(v, 4) for v in z.mean(0).tolist()] for z in (ls[:20], ls[-20:])], head=[round(100*hhit.float().mean().item(), 1), round(hkl.item(), 4)], groups=seen, swift=data.swift(b), sec=[round(t1-t0, 1), round(t2-t1, 1)])
            log.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            save(folder/'log.json', log)
            del b, own, want, hit, now, lp, value, x, mask, hwant
        online.write_weights(net, folder/'student.pt')
        if q['known']:
            shutil.copyfile(OPS15/q['known'], folder/'eval_teacher.jsonl.gz')
        for who in ('teacher', 'student')[bool(q['known']):]:      # greedily on the seeds that every run is followed by
            rows = evalr.games(a, gp.model_for(f'scale/kick/{name}/{who}.pt'), (0.,), [*c.seeds('track', q['evalgames']), *(c.seeds('train', *q['more']) if q['more'] else ())], each=lambda n: alive() if n % 256 == 0 else None)
            evalr.keep(folder/f'eval_{who}.jsonl.gz', rows)
            print(evalr.line(who, evalr.report(rows)), flush=True)
            if who == 'student':
                print('student against teacher, steady', evalr.paired(evalr.load(folder/'eval_teacher.jsonl.gz'), rows, evalr.steady), flush=True)
    save(folder/'result.json', dict(finished=stamp(), student=c.digest(folder/'student.pt')))


def fork(name, target):
    """runs/TARGET goes on from the plan's state with the student's weights, also as those that play its first round. Moments, means, reference,
    the critic's stack, round and games stay. Its config.json has to be there; it must agree with the old run in all that moves the clock."""
    import dataclasses
    folder, d = HOME/'kick'/name, HOME/'runs'/target
    q = read(folder/'plan.json')
    assert c.digest(OPS15/q['state']) == q['stateSha'], 'the old run has gone on since'
    assert read(folder/'result.json')['student'] == c.digest(folder/'student.pt') and not (d/'state.pt').exists()
    s = torch.load(OPS15/q['state'], map_location='cpu', weights_only=True)
    spec = json.loads(json.dumps(dataclasses.asdict(learn.Config(**read(d/'config.json')))))
    other = {k: (s['config'].get(k), v) for k, v in spec.items() if s['config'].get(k) != v}
    assert not other.keys()-{'reward', 'until', 'every', 'note'}, other
    net = torch.load(folder/'student.pt', map_location='cpu', weights_only=True)['net']
    assert net.keys() == s['net'].keys() and all(net[k].shape == v.shape and net[k].dtype == v.dtype for k, v in s['net'].items())
    moved = sum(not torch.equal(net[k], v) for k, v in s['net'].items())
    s.update(net=net, past={k: v.clone() for k, v in net.items()}, config=spec, at=stamp(), branch=dict(state=q['state'], stateSha=q['stateSha'], kick=name))
    tmp = d/'state.part'
    torch.save(s, tmp)
    tmp.replace(d/'state.pt')
    shutil.copyfile(d/'state.pt', d/'state_start.pt')
    print(stamp(), target, 'starts at round', s['round'], 'after', s['games'], 'games;', moved, 'of', len(net), 'tensors are the student\'s; differs from the old run in', sorted(other))


if __name__ == '__main__':
    why = c.halt() or c.playing()
    if why:
        raise SystemExit('not now: '+why)
    c.polite()
    c.check_seeds()
    if sys.argv[3:]:
        fork(sys.argv[1], sys.argv[4])
    else:
        run(sys.argv[1], read(sys.argv[2]))
