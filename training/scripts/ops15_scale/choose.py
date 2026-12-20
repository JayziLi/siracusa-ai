"""D68: does a policy choose its covenants by what it gets? A measurement only.

    python -B -X utf8 scripts/ops15_scale/choose.py NAME weights.pt [games]      results/ops15/scale/choose/NAME.json

Plays N fixed openings (training seeds that no run uses) nearly greedily with the switches of X11 and follows, for 精准, 奥术 and 迅捷, the operators
of the covenant that are not Siracusa's own: how many different ones were shown so that they could be had by the end of R8, how many were taken,
how many stood on the field, how many pieces were turned to it by 变形同构体, and whether the covenant was active with layers at R14. What was shown
is luck for the most part, what was taken is the policy's choice: so the rates are given by what was shown."""
import importlib.util, itertools, json, sys
from pathlib import Path
import numpy as np
import torch
import common as c
import data, learn, inside, blend
import gain_policy as gp
from common import HOME, OPS15, read, save, stamp

KEYS = dict(p='preciShip', a='arcaneShip', s='swiftShip')
BONDS = dict(p='preci', s='swift')
BUY, EQUIP, OFFER = 1, 8, 9


def own_kinds(key):
    words = read(data.VOCAB)['chess']
    return np.array([i+1 for i, w in enumerate(words) if w.endswith('_a') and key in (gp.CHESS.get(w) or {}).get('bonds', []) and gp.MAIN not in gp.CHESS[w]['bonds']])


def look(b, until=8):
    base, n = data.base_of(), len(b.z)
    own = np.repeat(np.arange(b.n), b.kn)
    ca = b.ca[:, :2].cpu().numpy()
    kind, piece, did = ca[:, 0], base[ca[:, 1]], np.zeros(len(own), bool)
    did[(b.ko+b.actd).cpu().numpy()] = True
    early, take, game = b.rnd[own] <= until, (kind == BUY) | (kind == OFFER), b.game[own]
    step, who, field, *_ = data.units(b)
    out = {}
    for k, key in KEYS.items():
        mine = own_kinds(key)
        m = take & early & np.isin(piece, mine)
        f = field & (b.rnd[step] <= until) & np.isin(who, mine)
        out[k] = dict(shown=data.different(game[m], piece[m], n), taken=data.different(game[m & did], piece[m & did], n), stood=data.different(b.game[step[f]], who[f], n))
    return out


def main(name, weights, games=2048):
    cfg = learn.Config(**read(HOME/'runs/X11/config.json'))
    inside.limit(2)
    torch.cuda.set_per_process_memory_fraction(min(.9, 15.5e9/torch.cuda.get_device_properties(0).total_memory))
    net, z, x = gp.model_for(weights), [], []
    learn.tie(net, start=True)
    with data.FlatArena(HOME/'choose'/f'engine_{name}', exe=OPS15/cfg.engine, threads=192, extra=blend.train.switches(cfg)) as a:
        for i in range(0, games, 512):
            why = c.halt() or c.playing()
            if why:
                raise SystemExit('stopped: '+why)
            b = data.sample(a, net, (0.,), c.seeds('train', 512, 1_400_000+i), .02)
            z, x = z+[dict(g) for g in b.z], x+[look(b)]
            del b
    x = {k: {m: np.concatenate([v[k][m] for v in x]) for m in x[0][k]} for k in KEYS}
    off = offs(games)
    open_ = [blend.open_at(g) for g in z]
    win = np.array([data.steady(g) for g in z])
    pc = lambda v: round(100*float(np.mean(v)), 1) if len(v) else None
    out = dict(name=name, weights=weights, games=games, win=pc(win), at=stamp(), groups=blend.groups(z), shown={}, bans={}, taken={})
    late = np.array([o is not None for o in open_])
    for k, key in KEYS.items():
        on = np.array([o is not None and k in o for o in open_])
        out['shown'][k] = {str(j)+('+' if j == 4 else ''): [int(m.sum()), pc(x[k]['taken'][m] >= 2), pc(x[k]['stood'][m] >= 1), pc(on[m & late]), pc(win[m])] for j in range(5) for m in [x[k]['shown'] >= 4 if j == 4 else x[k]['shown'] == j]}
        r = lambda u, v: round(float(np.corrcoef(u, v)[0, 1]), 3) if u.std() and v.std() else None
        out['taken'][k] = dict(shownToOpen=r(x[k]['shown'][late].astype(float), on[late].astype(float)), shownToTaken=r(x[k]['shown'].astype(float), x[k]['taken'].astype(float)))
    for ban in itertools.product((0, 1), repeat=3):
        m = np.array([tuple(int(key in o) for key in KEYS.values()) == ban for o in off])
        o = [v for v, q in zip(open_, m) if q and v is not None]
        out['bans'][''.join(t for t, q in zip('精奥迅', ban) if q) or '都没禁'] = [int(m.sum()), pc(win[m]), *(pc([k in v for v in o]) for k in KEYS), pc([len(v) >= 2 for v in o])]
    save(HOME/'choose'/f'{name}.json', out)
    print(name, '胜', out['win'], json.dumps(out['groups'], ensure_ascii=False))
    print('  R8 前见到几名：[局数, 拿了两名以上 %, 上过场 %, R14 有层激活 %, 胜 %]')
    for k, t in zip(KEYS, ('精准', '奥术', '迅捷')):
        print('  ', t, json.dumps(out['shown'][k], ensure_ascii=False), out['taken'][k])
    print('  禁位：[局数, 胜, 精, 奥, 迅, 两个以上]', json.dumps(out['bans'], ensure_ascii=False))


_off = []


def offs(n):
    return _off[:n]


if __name__ == '__main__':
    c.polite()
    c.check_seeds()
    plain = data.brief

    def brief(z):           # the trainer's record leaves the bans out
        _off.append(z['off'])
        return plain(z)
    data.brief = brief
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
