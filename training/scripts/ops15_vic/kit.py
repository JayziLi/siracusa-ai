"""OPS15 for 维多利亚 (D91): the large-scale route of scripts/ops15_scale with another seat, reward and standard. Import this first.

The modules of ops15_scale stay as they are; what they hold about 叙拉古 is replaced here, in this process only:
- the seat (rust_gain/vic/seat.py): covenant, strategy 变形者集群, assets, 莫菲丝 as the only 自选;
- HOME: results/ops15/vic, so runs, blends and evaluations of both seats never meet;
- what is kept of a game (brief, condense), the return (kind 'vic') and the standards (kept, steady, sixes);
- 御守之力: this strategy has no command, so its head is neither asked nor trained.

Nothing here says how 维多利亚 is played: no operator, item or round of levelling is named in the return."""
import json, statistics as st, sys, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts/ops15_vic'), str(ROOT/'scripts/ops15/rust_gain/vic'), str(ROOT/'scripts/ops15_scale')]
import seat
import common as c
c.HOME = HOME = c.OPS15/'vic'
sys.modules['board'] = types.SimpleNamespace(write=lambda: None)        # the page about 叙拉古's runs
import data, evalr, learn
import inside
import gain_policy as gp
import torch

MAIN, ENGINE = seat.MAIN, 'rust_gain/engine_v7/ops15_env.dll'
FOES = 'downloads/alpha-ark/training/econ/full/enemy_buffs_single20.json'
RULES = ROOT/'v042/Stronghold-Protocol/data/versions/act3autochess-v3_1_1'
CHESS, ITEMS = (json.loads((RULES/f).read_text(encoding='utf8')) for f in ('chess.json', 'items.json'))
CORES = {k for k, v in json.loads((RULES/'bonds.json').read_text(encoding='utf8')).items() if v.get('isCore')}
assert MAIN in CORES and len(CORES) > 8
SINCE = 8           # the round from which the covenant is to stay open (D91)


def bonds_of(piece):
    """The covenants of a piece of a record's board [id, tile, facing, items], those by 变形同构体 and another item included; whether it was converted."""
    own, worn = list(CHESS.get(piece[0], {}).get('bonds') or []), [ITEMS[i] for i in piece[3]]
    given = [i['giveBondId'] for i in worn if i.get('giveBondId') and not i.get('canGiveBond')] if any(i.get('canGiveBond') for i in worn) else []
    new = [b for b in given if b not in own]
    return own+new, new


def form(z):
    """Per round [r, active, layers, different members, pieces of the covenant with an item, pieces converted to it, pieces converted to another
    covenant, small covenants active with layers, their layers together, shop level]; the share of the core's life taken by members with an item."""
    out = []
    for x in z['roundLog']:
        if 'bonds' not in x:
            continue
        v, small = x['bonds'].get(MAIN, [0]*4), [y[2] for k, y in x['bonds'].items() if y[3] and y[2] > 0 and k not in CORES]
        b = [(bonds_of(p), p[3]) for p in x['board']]
        out.append([x['r'], bool(v[3]), v[2], v[0], sum(MAIN in k and bool(i) for (k, _), i in b), sum(MAIN in n for (_, n), _ in b), sum(bool(n) and MAIN not in n for (_, n), _ in b), len(small), sum(small), x['lvl']])
    by = (z.get('leaderBy') or [None, None])[1] or []
    total = sum(x[1] for x in by)
    return dict(form=out, dealt=round(sum(x[1] for x in by if x[2] and x[3])/total, 4) if total else None, own=any('_diy' in p[0] for x in z['roundLog'] for p in x.get('board', [])))


_brief, _condense = data.brief, evalr.condense
data.brief = lambda z: dict(_brief(z), **form(z))
evalr.condense = lambda z: dict(_condense(z), **form(z))


# ---- the standards, the same for a trainer's and an evaluation's record
def held(g):
    """In how many of the rounds from SINCE to R15 the covenant was active, 0 to 1"""
    return sum(v[1] for v in g['form'] if v[0] >= SINCE)/(16-SINCE)


def at(g, r):
    return next((v for v in g['form'] if v[0] == r), None)


def kept(g, since=None):
    """Open by R8 and to the end but for one round at most, and open as the core fight begins"""
    x = at(g, 15)
    return bool(x and x[1] and held(g) >= 1-1.01/(16-SINCE))


def steady(g):
    return bool(g['hidden'] and kept(g))


def sixes(g):
    """D91's whole standard: such a win with 200 layers at R14, at least half of the core's life taken by members with an item"""
    x = at(g, 14)
    return bool(steady(g) and x and x[2] >= 200 and (g['dealt'] or 0) >= .5)


def real(g):
    x = at(g, 15)
    return bool(g['hidden'] and x and x[1])


for f in (kept, steady, sixes, real):
    setattr(data, f.__name__, f)
evalr.steady, evalr.sixes, evalr.real, evalr.joint = steady, sixes, real, steady


# ---- the return. The core beaten is most of it; `hcOther` is what that is worth without the covenant. The covenant is paid for being open and
# for its layers, never for being above another one (the user: small covenants may have more), every small covenant alike.
VIC = dict(kind='vic', surv=.125, gate=.075, leader=.15, hcMain=2., hcOther=.3, whole=.5, bonus=.5, lose=0., pace=20., swift=.25, cap=40., limit=240.,
           main=.2, members=.05, layers=.2, layersFull=300., small=.0011, won=.04, most=3)
_reward, _steps = data.reward, data.steps


def reward(g, w):
    if w.get('kind') != 'vic':
        return _reward(g, w)
    s, share = min(13, g['rounds']), g['share'] or 0.
    r = w['surv']*s*(s+1)/182+w['gate']*g['reached']+w['leader']*(1. if g['cleared'] else share if s == 13 else 0.)
    if g['reached']:
        q = w['whole']*kept(g)+(1-w['whole'])*held(g)
        r += (w['hcOther']+(w['hcMain']-w['hcOther'])*q)*(1+w['bonus']*data.haste(g['time'], w) if g['hidden'] else w['lose']*share)
    return r


def steps(g, w):
    if w.get('kind') != 'vic':
        return _steps(g, w)
    out, had = data.np.zeros(16), 0.
    for r, on, layers, members, _, _, _, small, *_ in g['form']:
        has = w['layers']*min(1., on*layers/w['layersFull'])+w['members']*min(3, members)/3
        out[r] = has-had+w['main']*on*(r >= SINCE)/(16-SINCE)+w['small']*min(w['most'], small)*(r >= 4)
        had = has
    x = at(g, 14)
    if w['won'] and x and steady(g):
        out[15] += w['won']*min(w['most'], x[7])
    return out


data.reward, data.steps = reward, steps
learn.reward, learn.steps = reward, steps


# ---- the trainer's settings
def _settings(self):
    self.trust = tuple(self.trust)
    self.p, self.means, self.weigh = (tuple(float(x) for x in v) for v in (self.p, self.means, self.weigh))
    assert 'engine_v7' in self.engine and self.diy.startswith(seat.MORPHS+':') and not (self.tries or self.risk or self.rehearse or self.core_as or self.coremean)
    assert (c.ROOT/self.foes).is_file() and all(not x or x.endswith('.genrs') and (c.ROOT/x).is_file() for x in (self.place, self.lead)) and not (self.lead and not self.place)
    assert not self.refresh or self.means and self.kl
    assert len(self.weigh) in (0, 15) and self.known in ('', 'core')
    assert not self.reward.keys()-VIC.keys(), self.reward.keys()-VIC.keys()
    self.reward = {**VIC, **self.reward}


learn.Config.__post_init__ = _settings
_calls, _head, _rescale = learn.Learner.calls, learn.Learner.update_head, learn.Learner.rescale


def _no_calls(self, b, raw, rg, player):
    if any(len(x[0]) for x in b.com):
        return _calls(self, b, raw, rg, player)
    no = torch.zeros(0, device=b.dev)
    return torch.zeros((0, 1, gp.WIDTH), device=b.dev), torch.zeros((0, 1), dtype=torch.bool, device=b.dev), no.long(), no, no, no, 0.


learn.Learner.calls = _no_calls
learn.Learner.update_head = lambda self, calls, rng: _head(self, calls, rng) if len(calls[2]) else dict(calls=0)
learn.Learner.rescale = staticmethod(lambda last, value, y: _rescale(last, value, y) if len(y) else (1., 0.))


def switches(cfg):
    """What the engine is told, for a trainer and for an evaluation alike"""
    return dict(seat.extra(cfg.diy), OPS15_FRONT=cfg.front or '14', SH_ENEMY_BUFFS=str(c.ROOT/cfg.foes),
                **{k: str(c.ROOT/v) for k, v in (('ECON_GEN_RS_NORMAL', cfg.place), ('ECON_GEN_RS', cfg.lead)) if v})


def seat_of(diy=5, place='', lead=''):
    """The settings of an arena that belongs to no run"""
    return types.SimpleNamespace(diy=f'{seat.MORPHS}:{diy}', front='14', foes=FOES, place=place, lead=lead)


# ---- reports
_report = evalr.report


def told(rows):
    n, out = len(rows), {}
    pct = lambda f, x=None: round(100*sum(map(f, rows if x is None else x))/max(1, len(rows if x is None else x)), 1)
    for r in (6, 8, 10, 12, 14, 15):
        x = [v for v in (at(g, r) for g in rows) if v]
        if x:
            on = [v[2] for v in x if v[1]]
            out[f'R{r}'] = dict(n=len(x), open=pct(lambda v: v[1], x), layers=st.median(on) if on else 0, members=round(st.mean(v[3] for v in x), 2), six=pct(lambda v: v[1] and v[3] >= 6, x), worn=round(st.mean(v[4] for v in x), 2),
                                turned=pct(lambda v: v[5] > 0, x), other=pct(lambda v: v[6] > 0, x), small=round(st.mean(v[7] for v in x), 2), smallLayers=st.median(v[8] for v in x), lvl=round(st.mean(v[9] for v in x), 2))
    won = [g for g in rows if g['hidden']]
    dealt = [g['dealt'] for g in rows if g['dealt'] is not None and (at(g, 15) or [0, 0])[1]]
    return dict(rounds=out, won=evalr.rate(len(won), n), steady=evalr.rate(sum(map(steady, rows)), n), whole=evalr.rate(sum(map(sixes, rows)), n), kept=pct(kept), dealt=round(st.median(dealt), 3) if dealt else None, own=pct(lambda g: g['own']),
                wonOpen=[sum(g['hidden'] for g in rows if kept(g)), sum(map(kept, rows))], reached=pct(lambda g: g['rounds'] >= 13))


evalr.report = lambda rows: dict(_report(rows), vic=told(rows))


def line(name, m):
    v, r = m['vic'], m['vic']['rounds']
    x, y = r.get('R14', {}), r.get('R8', {})
    return (f"{name:20s} n={m['n']} 过隐秘 {v['won'][0]:5.1f}%±{v['won'][1]:.1f}  开着维过 {v['steady'][0]:5.1f}%  全部达标 {v['whole'][0]:5.1f}%  首领 {m['clearedRate'][0]:.1f}%  一直开着 {v['kept']}%（其中赢 {v['wonOpen'][0]}/{v['wonOpen'][1]}）"
            f"  R8 开 {y.get('open')}%  R14 开 {x.get('open')}% {x.get('layers')} 层 {x.get('members')} 人 带装备 {x.get('worn')} 转维 {x.get('turned')}% 转别的 {x.get('other')}% 小盟约 {x.get('small')} 个 {x.get('smallLayers')} 层"
            f"  核心战维占伤 {v['dealt']}  莫菲丝上过场 {v['own']}%"+''.join(f"  {t} {m['pace'][k][1]} 秒" for k, t in (('core', '核心'), ('leader', '首领')) if k in m['pace']))


evalr.line = line
evalr.swift = lambda rows: {}
