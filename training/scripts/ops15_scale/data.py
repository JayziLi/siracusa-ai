"""Training games in the engine's own number formats: received, stacked and kept on the card (D34).

rust_env.unpack turns every game into float32 / int64 rows (5.8 MB a game); here a game stays i16 / f16 (about 2.6 MB) and
goes to the card in one piece, so that a thousand games of a round fit there and no minibatch is put together in Python."""
import contextlib, sys, types
from pathlib import Path
import numpy as np
import torch
import common as c
import rust_env
import gain_policy as gp
from arena import MAINS
from native import primary
from rust_env import RustArena, TI, TF, CA, CD

sys.path.append(str(c.ROOT/'scripts/ops15/rust_gain/engine_v3'))      # inside.py, for an engine that is a library (D42)

REHEARSING = c.ROOT/'results/ops15/rust_gain_v2/ops15_env.exe'       # the engine that can rehearse core fights; the same games otherwise
VOCAB = c.ROOT/'downloads/alpha-ark/training/econ/versions/v3_1_1/full/vocab.json'     # the numbers that the tokens have for operators (1 on)
CORE_COLUMN = 5      # of the global token: the hidden core from R15 on, 1 to 6, 0 before


class Flat:
    """One game's decisions as the engine sent them (views of its bytes)."""
    def __init__(self, **k):
        self.__dict__.update(k)

    def __len__(self):
        return len(self.act)


def unpack(h, b, z):
    """rust_env.unpack without the conversion: (Flat, the command list that its checks want)."""
    at = 0

    def take(kind, n, width=None):
        nonlocal at
        x = np.frombuffer(b, kind, n*(width or 1), at)
        at += x.nbytes
        return x.reshape(n, width) if width else x
    s, t, k, calls, rows = (h[x] for x in ('steps', 'tokens', 'cands', 'calls', 'rows'))
    tn, kn, rnd, act, lp, value, bias = (take(d, n) for d, n in (('<u4', s), ('<u4', s), ('<i4', s), ('<i4', s), ('<f4', s), ('<f4', s), ('<f4', k)))
    cn, ca, cl, cr, op = (take(d, calls) for d in ('<u4', '<i4', '<f4', '<i4', '<u4'))
    cx = take('<f4', rows, gp.WIDTH)
    ti, cand, tf, cd = take('<i2', t, TI), take('<i2', k, CA), take('<f2', t, TF), take('<f2', k, CD)
    if at != len(b) or tn.sum() != t or kn.sum() != k or cn.sum() != rows:
        raise RuntimeError(('a game of another size than announced', h))
    co = np.concatenate(([0], np.cumsum(cn, dtype=np.int64))).tolist()
    gain = [(r['r'], e['phase'], e.get('target')) for r in z['roundLog'] for e in r['gain']]
    if len(gain) != calls:
        raise RuntimeError(('command log', z['seed'], len(gain), calls))
    commands = [(cx[co[i]:co[i+1]], int(ca[i]), float(cl[i]), int(cr[i]), 'open' if op[i] else 'close', gain[i][2]) for i in range(calls)]
    for x, row, *_, who in commands:
        if (who is None) != (row == len(x)-1):
            raise RuntimeError(('command log', z['seed'], row, len(x), who))
    return Flat(tn=tn, kn=kn, rnd=rnd, act=act, lp=lp, value=value, bias=bias, ti=ti, tf=tf, ca=cand, cd=cd, cn=cn, cact=ca, clp=cl, crnd=cr, copen=op, cx=cx), commands


class Ear:
    """The arena as the thread that takes its answers in sees it: that thread waits for the lock a moment only. The one that sends holds
    the lock while it writes to the engine; with the answers' pipe full, the engine reads nothing more and all three waited for each
    other for good (X8, 19 December, round 315). What the lock guards there is one dict.pop, whole by itself."""
    def __init__(self, arena):
        self.__dict__['arena'] = arena

    def __getattr__(self, k):
        return self.moment() if k == 'lock' else getattr(self.arena, k)

    def __setattr__(self, k, v):
        setattr(self.arena, k, v)

    @contextlib.contextmanager
    def moment(self):
        got = self.arena.lock.acquire(timeout=.05)
        try:
            yield
        finally:
            if got:
                self.arena.lock.release()

class FlatArena(RustArena):
    """RustArena whose training games come as Flat. Only the decoding differs; its module is left as it is."""
    def listen(self):
        types.FunctionType(RustArena.listen.__code__, {**vars(rust_env), 'unpack': unpack}, 'listen')(Ear(self))

    def __init__(self, folder, rehearse='', exe=None, extra=None, **more):
        self.exe = Path(exe) if exe else REHEARSING if rehearse else rust_env.ENGINE
        super().__init__(folder, extra={**(extra or {}), **(dict(OPS15_REHEARSE=rehearse) if rehearse else {})}, **more)

    def start(self):
        if self.exe.suffix == '.dll':       # inside this process; Run prepares the card for it
            import inside
            return inside.start(self, self.exe)
        types.FunctionType(RustArena.start.__code__, {**vars(rust_env), 'ENGINE': self.exe}, 'start')(self)


def sample(arena, model, p, seeds, temp, dev='cuda', group=64, alive=None, scale=None, store=None):
    """A Batch of one training game per seed. `alive` is asked between groups and may raise (the user starts a game)."""
    seeds = list(seeds)
    return collect(arena.submit(seeds, model, p, temp), seeds, dev, group, alive, scale, store)


def collect(q, seeds, dev='cuda', group=64, alive=None, scale=None, store=None):
    """The Batch of games that were submitted for these seeds. `store`: the Store that its big arrays go into."""
    seeds = list(seeds)
    out = Batch(dev, store, len(seeds))
    for i in range(0, len(q), group):
        out.add([f.result() for f in q[i:i+group]])
        q[i:i+group] = [None]*len(q[i:i+group])
        if alive:
            alive()
    assert out.seeds == seeds
    return out.close(scale)


class Store:
    """Room on the card for the big arrays of one round, used again for a later one: nothing is joined, copied twice or left in pieces.
    A Batch in it is gone as soon as the next one is put there."""
    def __init__(self, dev='cuda'):
        self.dev, self.mem = dev, {}

    def put(self, k, at, x, share):
        """Rows `at` and on. `share`: how much of the round is there with these."""
        n, y = at+len(x), self.mem.get(k)
        if y is None or len(y) < n:
            # the old one moves out first: the card has no room for both (L1 ended on that after 83 rounds)
            kept, y = y[:at].cpu() if at else None, None
            self.mem.pop(k, None)
            y = torch.empty((int(1.12*n/min(1., share))+1024, *x.shape[1:]), dtype=x.dtype, device=self.dev)
            if at:
                y[:at] = kept
            self.mem[k] = y
        y[at:n] = x


class Batch:
    """The decisions of many games, flat on the card. Per decision on the processor: tokens, candidates, round, game."""
    BIG = ('ti', 'tf', 'ca', 'cd', 'bias')
    STEP = ('tn', 'kn', 'rnd', 'act', 'lp', 'value')

    def __init__(self, dev='cuda', store=None, games=0):
        self.store, self.games, self.rows_in = store, games, dict.fromkeys(self.BIG, 0)
        self.dev, self.parts, self.small, self.com, self.z, self.seeds, self.steps = dev, [], [], [], [], [], []

    def add(self, done):
        cat = lambda k: np.concatenate([getattr(f, k) for _, f in done])
        if self.store:
            for k in self.BIG:
                x = torch.from_numpy(cat(k))
                self.store.put(k, self.rows_in[k], x, (len(self.z)+len(done))/self.games)
                self.rows_in[k] += len(x)
        else:
            self.parts.append({k: torch.from_numpy(cat(k)).to(self.dev) for k in self.BIG})
        self.small.append({k: cat(k).astype(np.int64 if k not in ('lp', 'value') else np.float32) for k in self.STEP})
        for z, f in done:
            self.seeds.append(z['seed'])
            self.steps.append(len(f))
            self.com.append((f.cn.astype(np.int64), f.cact.astype(np.int64), f.clp.copy(), f.crnd.astype(np.int64), f.copen.astype(bool), f.cx.copy()))
            self.z.append(brief(z))

    def close(self, scale=None):
        for k in self.BIG:
            setattr(self, k, self.store.mem[k][:self.rows_in[k]] if self.store else torch.cat([x.pop(k) for x in self.parts]))
        self.parts = None
        for k in self.STEP:
            setattr(self, k, np.concatenate([x[k] for x in self.small]))
        self.small = None
        self.steps = np.array(self.steps)
        self.n = int(self.steps.sum())
        assert self.n == len(self.act) and self.tn.sum() == len(self.ti) and self.kn.sum() == len(self.ca)
        self.game = np.repeat(np.arange(len(self.steps)), self.steps)
        self.first = np.concatenate(([0], np.cumsum(self.steps)[:-1]))
        ends = lambda x: np.concatenate(([0], np.cumsum(x)[:-1]))
        put = lambda x, d=torch.int64: torch.as_tensor(x, dtype=d, device=self.dev)
        self.to, self.ko, self.tnd, self.knd, self.actd = put(ends(self.tn)), put(ends(self.kn)), put(self.tn), put(self.kn), put(self.act)
        self.lpd = put(self.lp, torch.float32)
        return self

    def bytes(self):
        return sum(getattr(self, k).nbytes for k in self.BIG)

    def rows(self, ids, size=None):
        """A padded minibatch of the decisions `ids` (a tensor on the card) as AttnNet takes it, with their places among the
        flat candidates. `size`: its (tokens, candidates), if the caller knows them."""
        tn, kn = self.tnd[ids], self.knd[ids]
        u, k = size or (int(tn.max()), int(kn.max()))
        at = torch.arange(max(u, k), device=self.dev)
        tm, cm = at[:u] < tn[:, None], at[:k] < kn[:, None]
        tp = torch.where(tm, self.to[ids][:, None]+at[:u], 0)
        cp = torch.where(cm, self.ko[ids][:, None]+at[:k], 0)
        ti = self.ti[tp].masked_fill_(~tm[..., None], 0).int()
        tf = self.tf[tp].masked_fill_(~tm[..., None], 0).float()
        ca = self.ca[cp].masked_fill_(~cm[..., None], 0).long()
        cd = self.cd[cp].masked_fill_(~cm[..., None], 0).float()
        b = dict(ti=ti, tf=tf, tmask=tm, ct=ca[..., 0], cA=ca[..., 1], cB=ca[..., 2], cI=ca[..., 3], cY=ca[..., 4], cp=ca[..., 5:], cd=cd, cmask=cm)
        return b, cp, cm

    def sorted_ids(self, size, which=None):
        """Groups of decisions of like size, for passes that need no random order: (ids on the card, (tokens, candidates))."""
        which = np.arange(self.n) if which is None else which
        order = which[np.lexsort((self.tn[which], self.kn[which]//8))]
        for i in range(0, len(order), size):
            x = order[i:i+size]
            yield torch.from_numpy(x).to(self.dev), (int(self.tn[x].max()), int(self.kn[x].max()))

    @torch.no_grad()
    def forward(self, net, size=4096, temp=1., bias=None, value=False):
        """(log-probabilities of every candidate, flat) or, with `value`, (those, values) of a net for all decisions."""
        lp, v = torch.empty(len(self.ca), device=self.dev), torch.empty(self.n, device=self.dev)
        for ids, s in self.sorted_ids(size):
            b, cp, cm = self.rows(ids, s)
            lg, val = net(b)
            if bias is not None:
                lg = lg+bias[cp]
            lg = (lg/temp).masked_fill(~cm, -1e9).log_softmax(1)
            lp[cp[cm]] = lg[cm]
            v[ids] = val
        return (lp, v) if value else lp

    @torch.no_grad()
    def core_mean(self, net):
        """Per game: the value of its first R15 decision, averaged over the six hidden cores; nan for a game without one.
        Which core came is luck that no earlier decision can influence (D34)."""
        out = np.full(len(self.steps), np.nan)
        late = np.flatnonzero(self.rnd == 15)
        if len(late):
            g, i = np.unique(self.game[late], return_index=True)
            ids = late[i]
            x = torch.from_numpy(ids).to(self.dev)
            b, *_ = self.rows(x)
            seen = b['ti'][:, 0, CORE_COLUMN].clone()
            assert bool(((seen >= 1) & (seen <= 6)).all()), 'a R15 decision without its core'
            total = 0.
            for core in range(1, 7):
                b['ti'][:, 0, CORE_COLUMN] = core
                total = total+net(b)[1].double()
            out[g] = (total/6).cpu().numpy()
        return out


def untold(b):
    """The decisions of R15 no longer say which hidden core it is, only that there is one (Config.blind)."""
    x = b.ti[b.to, CORE_COLUMN]
    b.ti[b.to, CORE_COLUMN] = (x > 0).to(x.dtype)
    return b


def brief(z):
    """What the trainer needs of a record: the result, the return's parts, the main covenant at some rounds."""
    r14 = next((x for x in z['roundLog'] if x['r'] == 14 and 'bonds' in x), None)
    s = r14['bonds'].get(gp.MAIN, [0]*4) if r14 else [0]*4
    act = {k: v[2] for k, v in r14['bonds'].items() if v[3]} if r14 else {}
    r15 = next((x for x in z['roundLog'] if x['r'] == 15 and 'bonds' in x), None)
    return dict(seed=z['seed'], rounds=z['rounds'], cleared=bool(z['cleared']), reached=z['hiddenCore'] is not None, hidden=bool(z['hiddenCore']), main=primary(z), main15=primary(z, 15),
                hp=z['hp'] or 0, btime=z.get('bossTime'), time=z['hiddenTime'], share=z.get('bossShare'), boss=z['boss'], core=z['hiddenBoss'], layers=s[2] if s[3] else 0, members=s[0],
                past=z.get('unitRows') or [], reh={x['r']: shown(x['rehearsal']) for x in z['roundLog'] if x.get('rehearsal')}, top=max(act, key=act.get, default=None), rival=max([v for k, v in act.items() if k in MAINS and k != gp.MAIN], default=0),
                over=max([v for k, v in act.items() if k != gp.MAIN], default=0), six=s[1] >= 2 and bool(s[3]), act15=bool(r15 and r15['bonds'].get(gp.MAIN, [0]*4)[3]),
                curve=[[x['r'], *(x['bonds'].get(gp.MAIN, [0]*4)[i] for i in (0, 2, 3))] for x in z['roundLog'] if 'bonds' in x],
                life=[(x['r'], x['lp']) for x in z['roundLog'] if 'lp' in x],
                way=[(x['r'], *way(x['bonds'])) for x in z['roundLog'] if 'bonds' in x], dash=[(x['r'], *dash(x['bonds'])) for x in z['roundLog'] if 'bonds' in x], mix=[(x['r'], *mix(x['bonds'])) for x in z['roundLog'] if 'bonds' in x])


def mix(bonds):
    """A round's (different operators on the field, layers, whether it is active) of 精准 and then of 奥术"""
    return tuple(x for b in ('preciShip', 'arcaneShip') for v in [bonds.get(b, [0]*4)] for x in (v[0], v[2], bool(v[3])))


def dash(bonds):
    """A round's (different 迅捷 operators on the field, 迅捷's layers, whether it is active, investors with those in hand, whether they are
    active). The record leaves out a covenant that is neither active nor has layers, so a 0 for the investors says no more than: not active."""
    s, v = bonds.get('swiftShip', [0]*4), bonds.get('investShip', [0]*4)
    return s[0], s[2], bool(s[3]), v[0], bool(v[3])


LAYERER, REFRESHER = 'chess_char_3_13_a', 'chess_char_2_08_a'       # 忍冬, whose gain is layers; 奥斯塔, whose gain is refreshes
BANDS = (('R1-6', 1, 6), ('R7-9', 7, 9), ('R10-14', 10, 14), ('R15', 15, 15))


def casts(b):
    """For the log only: what 铃兰's skill was used for, by stage (Codex, D45-02). {stage: [calls, those that could go to 忍冬, of these
    to 忍冬, to 奥斯塔, kept back, to others, of all calls to 奥斯塔, kept back, then for all calls where 忍冬 was in that round: on the
    field, only in hand, not there, no decision seen]}. Not there does not say sold."""
    words = c.read(VOCAB)['chess']
    ids = [words.index(LAYERER[:-1]+x)+1 for x in 'ab']
    unit = (b.ti[:, 0] == 1) & ((b.ti[:, 1] == ids[0]) | (b.ti[:, 1] == ids[1]))
    at = unit.nonzero()[:, 0]
    step = (torch.searchsorted(b.to, at, right=True)-1).cpu().numpy()
    field = (b.ti[at, 11] == 1).cpu().numpy()
    where = np.full((len(b.steps), 16), -1)
    where[b.game, b.rnd] = 0
    np.maximum.at(where, (b.game[step], b.rnd[step]), 1+field)
    n = np.concatenate([x[0] for x in b.com])
    act, rnd = (np.concatenate([x[i] for x in b.com]) for i in (1, 3))
    x, game = np.concatenate([x[5] for x in b.com]), np.repeat(np.arange(len(b.com)), [len(x[0]) for x in b.com])
    first = np.cumsum(n)-n
    is_layerer, is_refresher = (x[:, 14+gp.KINDS.index(k)] == 1 for k in (LAYERER, REFRESHER))
    legal = np.add.reduceat(is_layerer, first) > 0
    to, back, fresh = is_layerer[first+act], act == n-1, is_refresher[first+act]
    state, out = where[game, rnd], {}
    for name, lo, hi in BANDS:
        m = (rnd >= lo) & (rnd <= hi)
        q = m & legal
        out[name] = [int(v.sum()) for v in (m, q, q & to, q & fresh, q & back, q & ~to & ~fresh & ~back, m & fresh, m & back, m & (state == 2), m & (state == 1), m & (state == 0), m & (state < 0))]
    return out


def late(b, rounds=(12, 13, 14, 15)):
    """For the log only: the six-cost operators of the last rounds, chance by chance (Codex, D46-02). Counts of games by round:
    {R: [games that decided there, with six Siracusa operators at its end, one on the field as it began, shown in the shop, at a price
    that could be paid, with room for it too, bought, offered as a reward, taken from it, on the field at the end, held but not on the
    field, pieces on the field at the end, of these elite, their items]}, and for the two hard cores, by Siracusa's layers at R14 and by
    whether one was on the field as the fight began: {band: [without, won, with, won]}. Every count is over games of the batch."""
    words = c.read(VOCAB)['chess']
    top = torch.tensor([False]+[(gp.CHESS.get(k) or {}).get('tier') == 6 for k in words], device=b.dev)
    gold = np.array([False]+[bool((gp.CHESS.get(k) or {}).get('isGolden')) for k in words])
    n, last = len(b.steps), {}
    flag = lambda: np.zeros((n, 16), bool)

    def mark(step, out):
        out[b.game[step], b.rnd[step]] = True
        return out
    own = lambda start, at: (torch.searchsorted(start, at, right=True)-1).cpu().numpy()
    at = (b.ti[:, 0] == 2).nonzero()[:, 0]
    at = at[top[b.ti[at, 1].long()] & (b.tf[at, 5] == 0)]
    step, pay = own(b.to, at), (b.tf[at, 3] > 0).cpu().numpy()
    shown, cheap = mark(step, flag()), mark(step[pay], flag())
    at = ((b.ca[:, 0] == 1) | (b.ca[:, 0] == 9)).nonzero()[:, 0]
    at = at[top[b.ca[at, 1].long()]]
    step, offer = own(b.ko, at), (b.ca[at, 0] == 9).cpu().numpy()
    room, offered = mark(step[~offer], flag()), mark(step[offer], flag())
    did = b.ca[b.ko+b.actd][:, :2]
    high = top[did[:, 1].long()]
    bought, taken = (mark(((did[:, 0] == k) & high).nonzero()[:, 0].cpu().numpy(), flag()) for k in (1, 9))
    key = b.game*16+b.rnd
    ends, first = np.append(key[1:] != key[:-1], True), np.append(True, key[1:] != key[:-1])
    at = (b.ti[:, 0] == 1).nonzero()[:, 0]
    at = at[top[b.ti[at, 1].long()]]
    step, field = own(b.to, at), (b.ti[at, 11] == 1).cpu().numpy()
    piece, items = b.ti[at, 1].cpu().numpy(), (b.tf[at, 5].float()*2).cpu().numpy()
    began, closed, held = mark(step[field & first[step]], flag()), mark(step[field & ends[step]], flag()), mark(step[~field & ends[step]], flag())
    here, six = mark(np.arange(b.n), flag()), flag()
    for i, g in enumerate(b.z):
        for r, tier, *_ in g['way']:
            six[i, r] = tier >= 2
    out = {}
    for r in rounds:
        k = field & ends[step] & (b.rnd[step] == r)
        h = here[:, r]
        out[f'R{r}'] = [int(x[:, r][h].sum()) for x in (here, six, began, shown, cheap, room, bought, offered, taken, closed)]+[int((held & ~closed)[:, r].sum()), int(k.sum()), int(gold[piece[k]].sum()), int(round(items[k].sum()))]
    for name, lo, hi in (('<300', 0, 300), ('300-349', 300, 350), ('350-399', 350, 400), ('400+', 400, 10**9)):
        q = [(closed[i, 15], g['hidden']) for i, g in enumerate(b.z) if g['core'] in ('boss_15', 'boss_16') and lo <= g['layers'] < hi and here[i, 15]]
        last[name] = [sum(not x for x, _ in q), sum(w for x, w in q if not x), sum(bool(x) for x, _ in q), sum(w for x, w in q if x)]
    return dict(out, hard=last)


def way(bonds):
    """A round's (Siracusa's threshold reached: 2 with six, its layers, whether it is active, the layers of the highest other active covenant)"""
    s = bonds.get(gp.MAIN, [0]*4)
    return s[1] if s[3] else 0, s[2], bool(s[3]), max([v[2] for k, v in bonds.items() if k != gp.MAIN and v[3]], default=0)


BOND = dict(sira=6, preci=11, swift=12, invest=18)        # the numbers that a unit's token has for its covenants, those given by an item included (cands.rs BONDS)


def units(b):
    """Every operator that is on the field, in hand or waiting, at every decision: (decision, number of the operator without its rank, on the
    field, its four covenants, its token's place)."""
    at = (b.ti[:, 0] == 1).nonzero()[:, 0]
    x = b.ti[at][:, [1, 7, 8, 9, 10, 11]].cpu().numpy()
    return (torch.searchsorted(b.to, at, right=True)-1).cpu().numpy(), base_of()[x[:, 0]], x[:, 5] == 1, x[:, 1:5], at


def base_of():
    """The vocabulary's number of the operator below elite for every number."""
    words = c.read(VOCAB)['chess']
    place = {k: i+1 for i, k in enumerate(words)}
    return np.array([0]+[place.get(k[:-1]+'a', i+1) for i, k in enumerate(words)])


def different(step, what, n):
    """How many different operators (`what`) each of n decisions has in the rows of `step`."""
    return np.bincount(np.unique(step.astype(np.int64)*1000+what)//1000, minlength=n)


def swift(b):
    """For the log only (D49): what becomes of 迅捷 and of the investors, round by round, over the games that decided there. {R: [games, with two
    different 迅捷 operators on the field as it ends, with two at all, 迅捷 active in the record, the middle of its layers, investors: two, three or
    more different ones with those in hand, active in the record, 忍冬 at all, on the field]}, `buy`: {group: [decisions that could take one, took
    one, the same for a kind not owned yet]}, `call`: {stage: [calls that could go to 忍冬, went there]}, `fit`: percent of all games that keep the
    standard of D49."""
    n, at = len(b.steps), np.append(b.first[1:], b.n)-1
    ends = np.append((b.game*16+b.rnd)[1:] != (b.game*16+b.rnd)[:-1], True)
    step, who, field, bonds, _ = units(b)
    has = {k: (bonds == v).any(1) for k, v in BOND.items()}
    words = c.read(VOCAB)['chess']
    layerer = words.index(LAYERER)+1
    num = dict(pair=different(step[has['swift'] & field], who[has['swift'] & field], b.n), two=different(step[has['swift']], who[has['swift']], b.n), inv=different(step[has['invest']], who[has['invest']], b.n))
    her, on = np.zeros(b.n, bool), np.zeros(b.n, bool)
    her[step[who == layerer]] = True
    on[step[(who == layerer) & field]] = True
    rec = {(i, v[0]): v for i, g in enumerate(b.z) for v in g['dash']}
    out = {}
    for r in (6, 8, 10, 12, 13, 14, 15):
        i = np.flatnonzero(ends & (b.rnd == r))
        v = [rec.get((k, r), (r, 0, 0, False, 0, False)) for k in b.game[i]]
        out[f'R{r}'] = [len(i), *(int(x.sum()) for x in (num['pair'][i] >= 2, num['two'][i] >= 2)), sum(x[3] for x in v), float(np.median([x[2] for x in v])) if v else 0., *(int(x.sum()) for x in (num['inv'][i] >= 2, num['inv'][i] >= 3)), sum(x[5] for x in v), int(her[i].sum()), int(on[i].sum())]
    cand = ((b.ca[:, 0] == 1) | (b.ca[:, 0] == 9)).nonzero()[:, 0]
    own, piece = (torch.searchsorted(b.ko, cand, right=True)-1).cpu().numpy(), base_of()[b.ca[cand, 1].cpu().numpy()]
    taken = np.zeros(len(piece), bool)
    taken[:] = (cand == (b.ko+b.actd)[torch.from_numpy(own).to(b.dev)]).cpu().numpy()
    held = set((step.astype(np.int64)*1000+who).tolist())
    new = np.array([k not in held for k in (own.astype(np.int64)*1000+piece).tolist()], bool)
    buy = {}
    for k, key in (('invest', 'investShip'), ('swift', 'swiftShip')):
        kind = np.isin(piece, [i+1 for i, w in enumerate(words) if key in (gp.CHESS.get(w) or {}).get('bonds', []) and not (key == 'swiftShip' and i+1 == layerer)])
        buy[k] = [len(np.unique(own[kind])), int((taken & kind).sum()), len(np.unique(own[kind & new])), int((taken & kind & new).sum())]
    m, act, rnd = (np.concatenate([x[i] for x in b.com]) for i in (0, 1, 3))
    x, first = np.concatenate([x[5] for x in b.com])[:, 14+gp.KINDS.index(LAYERER)] == 1, np.cumsum(m)-m
    legal, to = np.add.reduceat(x, first) > 0, x[first+act]
    call = {k: [int((legal & (rnd >= lo) & (rnd <= hi)).sum()), int((to & (rnd >= lo) & (rnd <= hi)).sum())] for k, lo, hi in BANDS}
    return dict(out, buy=buy, call=call, fit=round(100*sum(map(dashed, b.z))/n, 2))


def shown(x):
    """A round's rehearsals: {core: [share of its life taken, beaten, seconds, share after 30 s, after 60 s]}"""
    return {e['core']: [e['share'], bool(e['win']), e['sec'], *e.get('at', [None]*3)[:2]] for e in x}


ONLINE_REWARD = dict(rounds=.35, cleared=.35, reached=.25, hidden=.7, main=.7, joint=1.55, main15=.25, hp=.12, speed=.2)

# Most lost games lose the hidden core on time with about half of its life left, so a lost fight is paid by the life it took and
# a won one by the time left (as AlphaArk's real_reward.py does; the recorded clock runs twice as fast as the game's countdown:
# 240 is the countdown's end, up to 280 the overtime). `hcMain` against `hcOther` is what the main covenant is worth beyond `main`.
# `swift` pays for the time left in the leader fight, at once (see paid): every game has that fight, whatever its core will be.
RACE = dict(kind='race', surv=.5, leader=.6, gate=.3, main=.6, hcMain=1.5, hcOther=.5, lose=.5, bonus=.2, cap=40., limit=240., layers=0., layersFull=300., past=0., swift=0.)

# D44, the user's standard: the team is to be a Siracusa team. What its form is worth comes round by round (see steps), the main
# covenant counts by its layers against the highest of all other active ones, and the core fight pays in full only for that, with
# Siracusa still active when it begins.
SIRA = dict(RACE, kind='sira', hcMain=2., hcOther=.3, layers=1., layersFull=400., members=.5)


def lead(g):
    """How far Siracusa is the team's main covenant at R14: its layers over the highest of all other active covenants, at most 1."""
    return min(1., g['layers']/max(1, g['over'])) if g['layers'] else 0.


# D45, the user: highest at R14 and stacking all the way, no small covenant ahead of it. So the lead is asked for in every round from `since`
# on, with room (`margin` times the highest other covenant), and it pays at once, as six operators do. The core fight pays `whole` of its
# full price for a team that kept the standard in every round (kept), the rest for the mean lead: the mean alone would pay nearly in full
# for five rounds far ahead and a last one behind (GPT's remark).
LEAD = dict(SIRA, kind='lead', members=.2, six=.8, margin=1.5, since=10, whole=.7)


# D49: help to find 迅捷, for a part of a run only. It asks for the form of D45 first: each part needs six and Siracusa strictly the highest in
# that round, R15's the whole of `kept`. Layers count from the round's record, whoever made them and with whatever operators. A fifth number is
# paid for a game that keeps the whole standard of D49, the core beaten (dashed); the other four are paid in lost games too.
DASH = dict(start=0, full=100, gone=150, parts=(.05, .05, .2, .3))


# D52: the same for 投资人 with three different ones there, `pay` for every round from `since` to `last` that ends with it active; from R10 on only
# for the form of D45 with six. A part of a run like DASH, with its own calendar.
SHIP = dict(start=0, full=150, gone=250, since=9, last=14, pay=.06)


# D68, the user: the model is to choose between 精准, 奥术 and 迅捷 by the bans and the cards that it gets, and opening more of them is never to pay
# less. Each is paid by itself, all alike: half of `pay` for being active with layers, half for the layers, all of that at 10 a round from R4 on.
# From R10 on only under six of a Siracusa strictly the highest. With a calendar like DASH's the whole part shrinks alike, however many are open.
# D69: `won` more for each that was active with layers at R14, only in a game that keeps the whole standard (sixes): opening more pays the most
# where the core is beaten.
MIX = dict(since=6, last=15, pay=.036, won=0., start=0, full=10**9, gone=2*10**9)


def chance(layers):
    """迅捷's chance to give skill points back (20% and 0.35% a layer)."""
    return min(1., .2+.0035*layers)


def faded(w, round):
    """The reward's weights in a round of training, counted from 0: D49's part is there in full for its first `full` rounds and gone with the
    round `gone`. Without such a part they are the same object."""
    if w.get('ship'):
        d, k = left_of({**SHIP, **w['ship']}, round)
        w = dict(w, ship=dict(d, pay=d['pay']*k))
    if w.get('mix') is not None:
        d, k = left_of({**MIX, **w['mix']}, round)
        w = dict(w, mix=dict(d, pay=d['pay']*k, won=d['won']*k))
    if not w.get('dash'):
        return w
    d, k = left_of({**DASH, **w['dash']}, round)
    return dict(w, dash=dict(d, parts=[x*k for x in d['parts']]))


def left_of(d, round):
    i = round-d['start']+1
    return d, min(1., max(d.get('keep', 0.), (d['gone']-i)/(d['gone']-d['full'])))        # `keep`: the share that stays for good (D56)


def ships(g, w):
    """What D52's part pays at the end of every round, [0] to [15]."""
    out, s, form = np.zeros(16), w['ship'], {v[0]: v for v in g['way']}
    for v in g['dash']:
        r = v[0]
        if s['since'] <= r <= s['last'] and v[5] and r in form and form[r][3] and (r < 10 or form[r][1] >= 2 and form[r][2] > form[r][4]):
            out[r] = s['pay']
    return out


def mixes(g, w):
    """What D68's part pays at the end of every round, [0] to [15]."""
    out, s, form, swift = np.zeros(16), {**MIX, **w['mix']}, {v[0]: v for v in g['way']}, {v[0]: v for v in g['dash']}
    for r, *v in g['mix']:
        if s['since'] <= r <= s['last'] and (r < 10 or r in form and form[r][1] >= 2 and form[r][3] and form[r][2] > form[r][4]):
            three = ((v[1], v[2]), (v[4], v[5]), (swift[r][2], swift[r][3]))        # (layers, active)
            out[r] = s['pay']*sum(.5+.5*min(1., n/(10*(r-4))) for n, on in three if on and n > 0)
    if s['won'] and sixes(g):
        out[15] += s['won']*len(open_at(g))
    return out


def open_at(g, r=14):
    """Which of 精准, 奥术 and 迅捷 are active with layers at the end of round r: 'p', 'a', 's' together, None for a game without that round."""
    m, d = (next((v for v in g[k] if v[0] == r), None) for k in ('mix', 'dash'))
    return None if m is None or d is None else ''.join(k for k, n, on in (('p', m[2], m[3]), ('a', m[5], m[6]), ('s', d[2], d[3])) if on and n > 0)


def opened(z, w):
    """For the log of a run with D68's part: the games that reached R14, those of them with 精准, 奥术, 迅捷, with two or more; [games, wins] of each
    way of playing; all games with 投资人 active at R12; the part's mean pay a game; [fights, wins] of each core."""
    late, kinds, cores = [(v, g) for v, g in ((open_at(g), g) for g in z) if v is not None], {}, {}
    for v, g in late:
        k = kinds.setdefault(v or '-', [0, 0])
        k[0] += 1
        k[1] += steady(g)
    for g in z:
        if g['reached']:
            k = cores.setdefault(str(g['core']), [0, 0])
            k[0] += 1
            k[1] += bool(g['hidden'])
    return dict(late=len(late), p=sum('p' in v for v, _ in late), a=sum('a' in v for v, _ in late), s=sum('s' in v for v, _ in late), many=sum(len(v) > 1 for v, _ in late), kinds=kinds,
                invest12=sum(v[0] == 12 and bool(v[5]) for g in z for v in g['dash']), pay=round(float(np.mean([mixes(g, w).sum() for g in z])), 4), cores=cores)


def dashes(g, w):
    """What D49's part pays at the end of every round, [0] to [15]."""
    out, at, form = np.zeros(16), {v[0]: v for v in g['dash']}, {v[0]: v for v in g['way']}
    stored, more, late, last, *won = w['dash']['parts']
    good = lambda r: r in at and r in form and form[r][1] >= 2 and form[r][3] and form[r][2] > form[r][4]
    for r, part, full in ((12, stored, 40), (13, more, 80)):
        if good(r):
            out[r] = part*min(1., at[r][2]/full)
    if good(14) and at[14][3] and at[14][2] >= 40:
        out[14] = late*chance(at[14][2])
        if good(15) and at[15][3] and kept(g, w['since']):
            out[15] = last*chance(at[15][2])
    if won and dashed(g):
        out[15] += won[0]
    return out


def leads(g, w):
    """[r, how far Siracusa leads] of the rounds from `since` to R15 that the game had: 1 with `margin` times the layers of the highest other covenant."""
    return [(r, on*min(1., layers/(w['margin']*max(1, over)))) for r, _, layers, on, over in g['way'] if r >= w['since']]


def kept(g, since=10):
    """Siracusa is active and above every other active covenant in every round from R10 to R15, and goes on stacking: from R9 to R14 its
    layers never fall and stand still at most once."""
    x = [v for v in g['way'] if v[0] >= since-1]
    late = [v for v in x if v[0] >= since]
    up = [b[2]-a[2] for a, b in zip(x, x[1:]) if b[0] <= 14]
    return len(late) == 16-since and all(on and layers > over for _, _, layers, on, over in late) and min(up, default=0) >= 0 and sum(v == 0 for v in up) <= 1


def steady(g):
    """The standard of D45: such a team beats the core."""
    return bool(g['hidden'] and kept(g))


def dashed(g):
    """The standard of D49: such a win with six at R14 and R15 (sixes) by a team that also has 迅捷 active, with at least 120 layers at R14
    and 150 at R15."""
    at = {v[0]: v for v in g['dash']}
    return sixes(g) and all(r in at and at[r][3] and at[r][2] >= least for r, least in ((14, 120), (15, 150)))


def sixes(g):
    """Such a win with six Siracusa operators at R14 and at R15."""
    return steady(g) and all(v[1] >= 2 for v in g['way'] if v[0] >= 14)


def real(g):
    """The standard of D44: the core beaten by a team whose highest covenant at R14 was Siracusa, active still as the fight began."""
    return g['hidden'] and g['act15'] and g['layers'] > 0 and g['layers'] >= g['over']


def left(t, cap, limit):
    """1 for a fight won within `cap` seconds, 0 at the countdown's end; the first seconds of it count the most."""
    u = min(1., max(0., (1-t/limit)/(1-cap/limit)))
    return 2*u/(1+u)


def haste(t, w):
    """What the speed of a won boss fight is worth. D83, the user: how fast the bosses fall, that is the whole team's DPS, counts as much as winning.
    With `pace` it is the logarithm of the team's DPS, 1 for a boss that falls within `pace` seconds and 0 for one at the countdown's end: so
    twice the DPS is worth the same at any level, and a boss with more life only shifts it. Without `pace` it is left."""
    if not w.get('pace'):
        return left(t, w['cap'], w['limit'])
    return min(1., max(0., float(np.log(w['limit']/max(t, 1.))/np.log(w['limit']/w['pace']))))


def reward(g, w):
    """The return of a game. `w`: RACE's weights, or ONLINE_REWARD's, which give online.reward."""
    ok, main = g['hidden'], g['main']
    if w.get('kind') == 'lead':
        s, share = min(13, g['rounds']), g['share'] or 0.
        r = w['surv']*s*(s+1)/182+w['gate']*g['reached']+w['leader']*(1. if g['cleared'] else share if s == 13 else 0.)     # `main` comes with the rounds
        if g['reached']:
            q = w['whole']*kept(g, w['since'])+(1-w['whole'])*sum(x for _, x in leads(g, w))/(16-w['since'])
            r += (w['hcOther']+(w['hcMain']-w['hcOther'])*q)*(1+w['bonus']*haste(g['time'], w) if ok else w['lose']*share)
        return r
    if w.get('kind') == 'sira':
        s, share, q = min(13, g['rounds']), g['share'] or 0., lead(g)
        r = w['surv']*s*(s+1)/182+w['main']*q+w['gate']*g['reached']+w['leader']*(1. if g['cleared'] else share if s == 13 else 0.)
        if g['reached']:
            r += (w['hcOther']+(w['hcMain']-w['hcOther'])*q*g['act15'])*(1+w['bonus']*left(g['time'], w['cap'], w['limit']) if ok else w['lose']*share)
        return r
    if w.get('kind') != 'race':
        return (w['rounds']*min(13, g['rounds'])/13+w['cleared']*g['cleared']+w['reached']*g['reached']+w['hidden']*ok+w['main']*main+w['joint']*(main and ok)
                + w['main15']*(g['main15'] and ok)+w['hp']*g['hp']/18+w['speed']*ok*max(0, 1-(g['time'] or 120)/120))
    s, share = min(13, g['rounds']), g['share'] or 0.
    r = w['surv']*s*(s+1)/182+w['main']*main+w['gate']*g['reached']+w['leader']*(1. if g['cleared'] else share if s == 13 else 0.)
    if g['reached']:
        hc = w['lose']*share
        if ok:
            hc = 1+w['bonus']*left(g['time'], w['cap'], w['limit'])
        r += (w['hcMain'] if main else w['hcOther'])*hc
    return r+w['layers']*min(1., g['layers']/w['layersFull'])-w['past']*bool(g.get('past'))


def paid(g, w):
    """What a game earns on the way, when R14's leader falls: it is no part of `reward`, the return at the end."""
    return w['swift']*haste(g['btime'], w) if w.get('swift') and g['cleared'] else 0.


def steps(g, w):
    """What the form of the team earns at the end of each round, [0] to [15]: the change of its worth since the round before, so that a
    game is paid for what it had last, and every decision hears soon what it did for it. None: this reward has no such part."""
    if w.get('kind') not in ('sira', 'lead'):
        return None
    out, had = np.zeros(16), 0.
    if w['kind'] == 'lead':
        for (r, members, _, _), (_, tier, layers, _, _) in zip(g['curve'], g['way']):
            has = w['layers']*min(1., layers/w['layersFull'])+w['members']*min(6, members)/6
            out[r], had = has-had+w['six']*(tier >= 2)*(r >= w['since'])/(16-w['since']), has
        for r, x in leads(g, w):
            out[r] += w['main']*x/(16-w['since'])
        if w.get('dash'):
            out = out+dashes(g, w)
        if w.get('mix') is not None:
            out = out+mixes(g, w)
        return out+ships(g, w) if w.get('ship') else out
    for r, members, layers, _ in g['curve']:
        has = w['layers']*min(1., layers/w['layersFull'])+w['members']*min(6, members)/6
        out[r], had = has-had, has
    return out


def gae(b, ret, lam, swap=None, across=None, value=None, pay=None, by=None, cut=None):
    """Raw advantages (γ = 1, the return comes at the end) of all decisions. `lam`: the decay from decision to decision, or, with
    `across`, that inside a round, `across` then being the one from each round to the next. `swap`: per game a value to take for
    its first R15 decision when it is the successor of the decision before (nan: none). `value`: the critic's, if not the engine's.
    `pay`: per game what comes in after its last decision before R15. `by`: per game and round what comes in after the round's last
    decision, or after the last one before it if the round had none (steps). `cut`: decisions (a mask) that the policy did not take itself
    (Config.tries): those before them hear what their position was worth, not what came of them."""
    n, m = len(b.steps), int(b.steps.max())
    col = np.arange(b.n)-b.first[b.game]
    v = np.zeros((n, m+1))
    v[b.game, col] = b.value if value is None else value
    v[np.arange(n), b.steps] = ret
    d = v[:, 1:]-v[:, :-1]
    live = np.arange(m) < b.steps[:, None]
    d[~live] = 0
    if pay is not None:
        early = np.zeros((n, m), bool)
        early[b.game, col] = b.rnd <= 14
        d[np.arange(n), early.sum(1)-1] += pay
    if by is not None:
        seen = np.zeros((n, 16), int)
        np.add.at(seen, (b.game, b.rnd), 1)
        ends = np.maximum(np.cumsum(seen, 1)-1, 0)
        np.add.at(d, (np.arange(n)[:, None], ends), by)
    if swap is not None:
        late = np.zeros((n, m), bool)
        late[b.game, col] = b.rnd == 15
        at = late.argmax(1)
        ok = late.any(1) & (at > 0) & np.isfinite(swap)
        i = np.flatnonzero(ok)
        d[i, at[i]-1] += swap[i]-v[i, at[i]]
    decay = np.full((n, m), float(lam))
    if across is not None:
        rnd = np.zeros((n, m+1), int)
        rnd[b.game, col] = b.rnd
        gap = np.maximum(rnd[:, 1:]-rnd[:, :-1], 0)
        decay[gap > 0] = float(across)**gap[gap > 0]
    if cut is not None:
        i = np.flatnonzero(cut & (col > 0))
        decay[b.game[i], col[i]-1] = 0.
    a, run = np.zeros((n, m)), np.zeros(n)
    for j in range(m-1, -1, -1):
        run = d[:, j]+decay[:, j]*run
        a[:, j] = run
    return a[b.game, col]
