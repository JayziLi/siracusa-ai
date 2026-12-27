"""kit.py with 莫菲丝 in the return (D91, the user: she matters most and is to be 奥术). Import this in kit's place; kit.py stays as A1 had it.

Fields more in VIC, all 0 there: `her`, the covenant open with her on the field, and `arc`, the same with her made 奥术 (变形同构体 and
奥术法阵). Each is what R8 to R15 pay together. How she comes by the items, when, and who goes without is not said.
`pair` (the user, 12-26: 灵巧 and 奥术 are to have 200 layers and more) is paid as their layers grow while 维多利亚 is open, half for each, whole at
`pairFull` layers. How they are stacked is not said."""
import kit
import data, learn

kit.VIC.update(her=0., arc=0., pair=0., pairFull=250.)
PAIR = ('skillfulShip', 'arcaneShip')
_form, _steps = kit.form, kit.steps


def state(board):
    """0 not on the field, 1 there, 2 there and 奥术"""
    s = 0
    for p in board:
        if '_diy' in p[0]:
            worn = [kit.ITEMS[i] for i in p[3]]
            s = max(s, 2 if any(i.get('canGiveBond') for i in worn) and any(i.get('giveBondId') == 'arcaneShip' for i in worn) else 1)
    return s


def form(z):
    """kit.form with the layers of PAIR, where open, and her state (the last) at the end of every round's row"""
    out = _form(z)
    rows = [x for x in z['roundLog'] if 'bonds' in x]
    assert len(rows) == len(out['form'])
    for v, x in zip(out['form'], rows):
        v += [b[2] if b[3] else 0 for b in (x['bonds'].get(k, [0]*4) for k in PAIR)]+[state(x['board'])]
    return out


def steps(g, w):
    out = _steps(g, w)
    if w.get('kind') == 'vic' and (w['her'] or w['arc']):
        for v in g['form']:
            if v[0] >= kit.SINCE and v[1]:
                out[v[0]] += (w['her']*(v[-1] > 0)+w['arc']*(v[-1] > 1))/(16-kit.SINCE)
    if w.get('kind') == 'vic' and w['pair']:
        had = 0.
        for v in g['form']:
            has = w['pair']*v[1]*sum(min(1., n/w['pairFull']) for n in v[-3:-1])/2
            out[v[0]] += has-had
            had = has
    return out


kit.form = form                 # brief and condense look it up there
data.steps = learn.steps = kit.steps = steps


def told(rows):
    """percent of the games: she is there / 奥术, at R10 and R15 of those that came there; won with the covenant kept and her 奥术 at R15"""
    out = {}
    for r in (10, 15):
        x = [v[-1] for v in (kit.at(g, r) for g in rows) if v]
        out[f'R{r}'] = dict(n=len(x), there=round(100*sum(s > 0 for s in x)/max(1, len(x)), 1), arc=round(100*sum(s > 1 for s in x)/max(1, len(x)), 1))
    x = [v for v in (kit.at(g, 15) for g in rows) if v]
    out['pair'] = [round(kit.st.median(v[i] for v in x), 1) if x else 0 for i in (-3, -2)]+[round(100*sum(min(v[-3:-1]) >= 200 for v in x)/max(1, len(x)), 1)]
    out['wonArc'] = round(100*sum(kit.steady(g) and kit.at(g, 15)[-1] > 1 for g in rows)/len(rows), 1)
    return out


_line, _report = kit.evalr.line, kit.evalr.report
kit.evalr.report = lambda rows: dict(_report(rows), her=told(rows))
kit.evalr.line = lambda name, m: _line(name, m)+(f"  莫菲丝 R15 在场 {m['her']['R15']['there']}% 奥术 {m['her']['R15']['arc']}%（R10 {m['her']['R10']['arc']}%） 她是奥术且开着维赢 {m['her']['wonArc']}%  灵巧 {m['her']['pair'][0]} 层 奥术 {m['her']['pair'][1]} 层 都到 200 {m['her']['pair'][2]}%" if 'her' in m else '')
