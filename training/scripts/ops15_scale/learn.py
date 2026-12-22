"""One round's update: PPO for the economy net and for 御守之力's head, on a Batch that is already on the card (D34).

Differences from scripts/ops15/online.py, which stays as it is for the old line: the sampler's numbers are checked before the
first step, the reference policy is evaluated once a round, both networks use minibatches, and the head takes its advantage
from the economy critic, which sees the whole position, instead of its own."""
import dataclasses, importlib.util, math, time
import numpy as np
import torch
from torch import nn
import common as c
from data import faded, gae, paid, reward, steps, RACE, SIRA, LEAD, CORE_COLUMN
import gain_policy as gp
import stack

PROGRAMS = tuple(c.ROOT/'scripts/ops15/rust_gain'/x for x in ('update_v2', '.'))        # the update programs for the card, the newest first


@dataclasses.dataclass
class Config:
    init: str                       # weights to start from, relative to results/ops15
    opt: str = ''                   # a state.pt to take the optimizers' moments from at the start; '' = none, then warm should be a few rounds
    ref: str = ''                   # the policy that the KL term holds on to; '' = init
    refresh: int = 0                # rounds after which the first running mean takes its place, again and again; 0: never
    p: tuple = (0.,)                # the hand-made preference, (0.,) = none
    games: int = 1024               # training games a round
    total: int = 100_000            # training games of the run
    seed0: int = 0                  # first place in the training seed range
    temp: float = 1.
    lam: float = .988               # decay of the advantage estimate from decision to decision; with `across` only inside a round
    across: float | None = None     # … and from each round to the next
    mb: int = 1024
    epochs: int = 2
    lr: float = 2e-5
    warm: int = 0                   # rounds over which the rate rises to lr
    last: float = 1.                # share of lr that is left at the end of the run; it falls evenly from the round `flat` of the way on
    flat: float = 0.
    clip: float = .2
    kl: float = .002
    ent: float = .001
    vf: float = .5
    grad: float = .5
    stop: float = .02               # mean KL from the sampling policy after a pass that ends the update
    wd: float = 0.
    target: str = 'mc'              # what the critic learns: 'mc' the game's return, 'gae' advantage + value, the advantage with the decay …
    tlam: float | None = None       # … tlam (None: lam). Near 1 it is the game's return again, lower it has less of the game's later luck in it
    calibrate: bool = False         # bring the value heads' last layers to this run's return before the first update, for a start from a run with another reward
    coremean: bool = False          # average the first R15 value over the six cores
    known: str = ''                 # what the critic is told beyond the policy's position, see stack.py: 'core', 'core+rehearsal'
    blind: bool = False             # the policy is not told which hidden core comes: the six rows of that input are one. Can be turned on on the way
    rehearse: str = ''              # rehearsals of the core fight in training games, e.g. 'rounds=9-14;cores=own;limit=90'; needs data.REHEARSING
    weigh: tuple = ()               # factors of the advantage in each of the 15 rounds; () = all 1
    headlr: float = 3e-4
    headmb: int = 1024
    headepochs: int = 3
    headent: float = .003
    reward: dict = dataclasses.field(default_factory=dict)      # data.RACE with these changes, or data.SIRA if its kind is 'sira'
    classes: int = 4                # minibatches of like candidate counts are cut from this many at a time, then shuffled
    evalgames: int = 4096
    every: int = 25_000             # training games between two evaluations
    shadow: dict = dataclasses.field(default_factory=dict)      # critics that ride along and change nothing, see critic.py
    ahead: bool = False             # a round is played while the one before is learned from, so by weights that are one update older
    means: tuple = ()               # running means of the weights, kept beside the trained ones and evaluated too: below 1 the decay per round,
                                    # above 1 (k) a memory that grows with the run, its last 1/k or so
    threads: int = 0                # of the engine; 0: what suits. Changes no game
    engine: str = ''                # the engine's program, relative to results/ops15; '' = the installed one. A later one has to play the same games
    front: str = ''                 # D50, engine_v4 only: the last round whose placement is mended so that 铃兰 stands behind whom she should: '14'; '' = never
    diy: str = ''                   # D54, engine_v5: 'none' = nobody is brought in the 自选编队 (the user's rule since 2026-12-18); '' = v042's own choice for an AI seat
    foes: str = ''                  # D60, engine_v5: the enemies' buffs round by round (SH_ENEMY_BUFFS), a file relative to the project: the real game's; '' = v042's table, which is far weaker
    place: str = ''                 # D64: a second placement model (.genrs) for the normal rounds, relative to the project; leader and core keep the usual one; '' = the usual one everywhere
    lead: str = ''                  # D69: a placement model (.genrs) for the leader's and the core's round, relative to the project; '' = the usual one
    core_as: str = ''               # D65: the hidden core that R15's placement is told of in place of the real one, which nobody sees in the real game: 'boss_15'; '' = the real one
    backend: str = 'torch'          # or engine()'s name: the same steps by rust_gain/fast_update.py, in the very version that the name gives
    until: int = 0                  # training games after which the run ends although its clock (`total`) goes on: a branch of another run; 0: total
    tries: float = 0.               # D76, engine_v5_fork: the share of the training games with one decision taken at random: any type of candidate that is there, all alike,
                                    # and any one of it. As many more games are the control group: there the policy plays, and what the draw would have been is remembered (fork.tickets)
    trust: tuple = (0, 0, 1.)       # … what such a decision's advantage counts: nothing up to the first of these rounds, the third number from the second on
    far: float = 1.                 # … the decay of that advantage; 1 = the whole return that came after it
    risk: dict = dataclasses.field(default_factory=dict)    # D89: risk.Risk's settings (lr, mb, share); needs known 'core+risk'. {} = none
    note: str = ''

    def __post_init__(self):
        self.trust = tuple(self.trust)
        assert 0 <= self.tries <= .5 and (not self.tries or 'fork' in self.engine and self.ahead and self.target == 'gae' and not self.coremean and self.backend != 'torch')
        self.p, self.means, self.weigh = (tuple(float(x) for x in v) for v in (self.p, self.means, self.weigh))
        assert not self.refresh or self.means and self.kl
        assert not self.front or 'engine_v4' in self.engine or 'engine_v5' in self.engine       # an older engine would not know the switch, and say nothing
        assert self.diy in ('', 'none') and (not self.diy or 'engine_v5' in self.engine)
        assert not self.foes or 'engine_v5' in self.engine and (c.ROOT/self.foes).is_file()
        assert not self.place or self.place.endswith('.genrs') and (c.ROOT/self.place).is_file()
        assert not self.lead or self.lead.endswith('.genrs') and (c.ROOT/self.lead).is_file() and self.place     # alone it would serve the normal rounds too
        assert not self.core_as or 'blind' in self.engine       # another engine would not know the switch, and say nothing
        assert len(self.weigh) in (0, 15) and (self.known == 'core+rehearsal') == bool(self.rehearse) and not (self.coremean and self.known)
        assert (self.known == 'core+risk') == bool(self.risk)
        self.reward = {**dict(sira=SIRA, lead=LEAD).get(self.reward.get('kind'), RACE), **self.reward}

    def rate(self, round):
        """The economy net's learning rate in a round, counted from 1."""
        x = round*self.games/self.total
        return self.lr*min(1., round/max(1, self.warm))*(1-(1-self.last)*min(1., max(0., (x-self.flat)/max(1e-9, 1-self.flat))))


@torch.no_grad()
def tie(net, table=None, start=False):
    """Makes the six rows of the embedding that stand for the hidden cores one row, in a net or in a table of weights of its shape: the
    first, the only one that learns (data.untold), or at the start the mean of the six, if they differ."""
    first = int(net.off[0, CORE_COLUMN])+1      # row 0 of the table is padding, a section's value v has the row offset+v
    w = (net.emb.weight if table is None else table)[first:first+6]
    if not torch.equal(w, w[:1].expand_as(w)):
        w.copy_((w.mean(0, keepdim=True) if start else w[:1].clone()).expand_as(w).clone())


def engine(d=PROGRAMS[0]):
    """The name of an update program for the card (the engine session's) as it lies there now: Config.backend of runs that use it."""
    return 'cuda '+' '.join(c.digest(d/f)[:8] for f in ('fast_update.py', 'update.cu'))


def program(name):
    """The module of that name."""
    d = next((d for d in PROGRAMS if engine(d) == name), None)
    if d is None:
        raise RuntimeError(('no such version of the update program', name, [engine(d) for d in PROGRAMS]))
    spec = importlib.util.spec_from_file_location('fast_update', d/'fast_update.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def minibatches(size, mb, classes, rng):
    """One pass over all decisions in random minibatches of about mb. Each group of classes minibatches is sorted by size
    before it is cut, so that few rows are padding; then the minibatches are shuffled."""
    n = len(size)
    perm = rng.permutation(n)
    out = []
    for g in np.array_split(perm, max(1, round(n/(mb*classes)))):
        out += np.array_split(g[np.argsort(size[g], kind='stable')], max(1, round(len(g)/mb)))
    return [out[i] for i in rng.permutation(len(out))]


class Learner:
    def __init__(self, net, ref, cfg):
        """`net`: a gain_policy model on the card; `ref`: the reference policy on the card, or None."""
        self.net, self.ref, self.cfg = net, ref, cfg
        self.head = net.suzuran
        self.econ = [v for k, v in net.named_parameters() if not k.startswith('suzuran.')]
        kind = dict(eps=1e-5, weight_decay=cfg.wd, fused=True)
        self.opt = torch.optim.AdamW(self.econ, lr=cfg.lr, **kind)
        self.hopt = torch.optim.AdamW(self.head.parameters(), lr=cfg.headlr, **kind)
        self.round, self.up, self.stack = 0, None, stack.Stack(cfg.known) if cfg.known else None
        self.risk, self.twin = None, None
        if cfg.risk:            # D89, and beside it the baseline without its columns, to see what they add
            import risk
            self.risk, self.twin = risk.Risk(net, **cfg.risk), stack.Stack('core')
        if cfg.ahead and cfg.backend == 'torch':
            raise ValueError('ahead needs the update program for the card')
        if cfg.backend != 'torch':
            # room for somewhat more decisions than mb, so that every round's minibatches (2011 to 2084 for 2048) have one shape
            self.up = program(cfg.backend).Updater(net, self.opt, batch=-(-cfg.mb*17//4096)*256, clip=cfg.clip, vf=cfg.vf, kl=cfg.kl, ent=cfg.ent, grad=cfg.grad)

    def state(self):
        return dict(opt=self.opt.state_dict(), hopt=self.hopt.state_dict(), round=self.round, **(dict(stack=self.stack.state()) if self.stack else {}),
                    **(dict(risk=self.risk.state(), twin=self.twin.state()) if self.risk else {}))

    def load(self, s):
        self.opt.load_state_dict(s['opt'])
        self.hopt.load_state_dict(s['hopt'])
        self.round = s['round']
        if self.stack:
            self.stack.load(s.get('stack'))
        if self.risk:
            self.risk.load(s.get('risk'))
            self.twin.load(s.get('twin'))

    def logp(self, b, ids, size=None, net=None):
        """(log-probabilities, values, flat places, mask) of decisions under the present net or another, preference and temperature in."""
        x, cp, cm = b.rows(ids, size)
        lg, v = (net or self.net)(x)
        return ((lg+b.bias[cp])/self.cfg.temp).masked_fill(~cm, -1e9).log_softmax(1), v, cp, cm

    def check(self, b, rng, player=None):
        """The engine's probabilities against those of the net that played (None: the present one), before anything is changed."""
        e, dv = 0., 0.
        with torch.no_grad():
            for x in np.array_split(rng.choice(b.n, min(2048, b.n), replace=False), 8):     # in pieces: padded, they are large
                ids = torch.from_numpy(x).to(b.dev)
                la, v, *_ = self.logp(b, ids, net=player)
                e = max(e, (la.gather(1, b.actd[ids][:, None])[:, 0]-b.lpd[ids]).abs().max().item())
                dv = max(dv, float(np.abs(v.cpu().numpy()-b.value[x]).max()))
        if not e < .025:
            raise RuntimeError(('sampler mismatch', e))
        return e, dv

    def update(self, b, rng, player=None):
        """A round. `player`: the net on the card that played the games, if it is not the present one."""
        cfg = self.cfg
        t0 = time.monotonic()
        self.net.train()
        err = self.check(b, rng, player)
        rw = faded(cfg.reward, self.round)
        rg = np.array([reward(g, rw) for g in b.z])
        lp, value, w = b.lpd, b.value, None
        if player:                  # played by older weights: the clip and the KL limit count from the present ones, and so do the values
            lp, value, la = self.present(b)
            w = (lp-b.lpd).exp()
        pay = np.array([paid(g, rw) for g in b.z])
        mc = rg[b.game]+pay[b.game]*(b.rnd <= 14)           # what was still to come
        by = None if steps(b.z[0], rw) is None else np.array([steps(g, rw) for g in b.z])
        if by is not None:
            mc = mc+by[:, ::-1].cumsum(1)[:, ::-1][b.game, b.rnd]
            pay0, pay = pay, pay+by.sum(1)                  # in what follows only for the whole return of a game
        else:
            pay0 = pay
        first = cfg.calibrate and not self.round
        if first:
            k, n = self.rescale(self.net.vhead[2], value, mc)
            value = k*value+n
        alone, tried = value, getattr(b, 'tried', None)         # tried: decisions taken at random (Config.tries)
        if tried is not None:       # what came of them is neither the worth of the positions before, nor of their own under the policy
            mc = np.where(tried, alone, gae(b, rg, 1., value=alone, pay=pay0, by=by, cut=tried)+alone)
        plain = None
        if self.risk:
            b.risk = self.risk.expect(b)
            plain = self.twin.values(b, alone, mc)
            self.twin.learn(b, alone, mc)
        if self.stack:
            known = self.stack.rows(b, alone)
            value = self.stack.values(b, alone, mc, known)
            self.stack.learn(b, alone, mc, known)
        raw = gae(b, rg, cfg.lam, b.core_mean(self.net) if cfg.coremean else None, cfg.across, value, pay0, by, tried)
        calls = self.calls(b, raw, rg+pay, player.suzuran if player else self.head)
        if first:
            with torch.no_grad():
                self.rescale(self.head.value, self.head(*calls[:2])[1].cpu().numpy(), calls[5].cpu().numpy())
        # the net learns from its own values: what the stack knows beyond them would only be noise to it
        target = mc if cfg.target == 'mc' else gae(b, rg, cfg.lam if cfg.tlam is None else cfg.tlam, value=alone, pay=pay0, by=by, cut=tried)+alone
        if tried is not None:
            target = np.where(tried, alone, target)
        spread = float(mc.std())+1e-6
        put = lambda x: torch.as_tensor(x, dtype=torch.float32, device=b.dev)
        adv, ret = put((raw-raw.mean())/(raw.std()+1e-6)), put(target)
        if player:
            adv = adv*w.clamp(max=2.)
        if cfg.weigh:
            adv = adv*put(np.array(cfg.weigh)[b.rnd-1])
        if tried is not None:       # D76: E[what came | drawn and played] - E[what came | drawn, not played], whatever the critic says: its error is in both
            lo, hi, k = cfg.trust
            k *= min(1., max(0., (self.round-lo)/max(1, hi-lo)))
            own = (gae(b, rg, cfg.far, None, None, value, pay0, by, tried)-raw.mean())/(raw.std()+1e-6)
            at = np.flatnonzero(tried)
            adv[put(at).long()], adv[put(b.held).long()] = put(k*own[at]), put(-k*own[b.held])
            # the place was drawn before the game, so its own sample can be spared: the control group's decision stands for the draw's candidate
            act = b.actd.clone()
            act[put(b.held).long()] = put(b.heldact).long()
            lp = la[b.ko+act]
            extra = dict(n=[len(at), len(b.held)], came=[round(float(own[i].mean()), 4) if len(i) else None for i in (at, b.held)], noise=round(float(own[at].std()), 3) if len(at) else None, counts=round(k, 3))
        else:
            act, extra = b.actd, None
        hold, up, ref = self.ref is not None and cfg.kl, self.up, None
        if up:
            up.spread = spread
            up.use(b.tn, b.kn, b.ti, b.tf, b.ca, b.cd, b.bias, act, lp)
            up.begin(cfg.temp, adv, ret, up.evaluate(self.ref, cfg.temp, tanh=True)[0] if hold else None)
        elif hold:
            ref = b.forward(self.ref, temp=cfg.temp, bias=b.bias)
        self.round += 1
        for g in self.opt.param_groups:
            g['lr'] = cfg.rate(self.round)
        t1 = time.monotonic()
        logs, passes = [], 0
        for ep in range(cfg.epochs):
            parts = minibatches(b.kn, cfg.mb, cfg.classes, rng)
            if up:
                own = up.steps(parts)[:, [0, 1, 2, 3, 4, 7, 6]]       # its columns in step()'s order
            else:
                own = torch.stack([self.step(b, torch.from_numpy(x).to(b.dev), (int(b.tn[x].max()), int(b.kn[x].max())), adv, ret, ref, spread) for x in parts])
            logs.append(own)
            passes += 1
            last = own[:, 4].mean().item()
            if last > cfg.stop:
                break
        ls = torch.cat(logs)
        if not torch.isfinite(ls).all():
            raise RuntimeError('a loss that is no number')
        if up:
            up.end()            # only now do net and opt get the new weights
            memory = self.tidy()
        t2 = time.monotonic()
        head = self.update_head(calls, rng)
        var = lambda m, v=value: round(1-float((mc[m]-v[m]).var()/(mc[m].var()+1e-9)), 3) if m.any() else None
        told = lambda v: [var(np.ones(b.n, bool), v), *(var((b.rnd >= lo) & (b.rnd <= hi), v) for lo, hi in ((1, 5), (6, 10), (11, 14), (15, 15)))]
        risky = None
        if self.risk:
            t3 = time.monotonic()
            loss = self.risk.learn(b, rng)
            risky = dict(self.risk.judge(b, b.risk), loss=[round(x, 4) for x in loss], without=told(plain), sec=round(time.monotonic()-t3, 2))
        m = ls.mean(0).tolist()
        return dict(steps=b.n, passes=passes, batches=len(ls), error=round(err[0], 6), valueError=round(err[1], 5), ret=round(float((rg+pay).mean()), 4), spread=round(spread, 3),
                    explained=told(value), **(dict(alone=told(alone)) if self.stack else {}), noise=round(float(raw.std()), 4),
                    pl=round(m[0], 5), vl=round(m[1], 4), klref=round(m[2], 5), ent=round(m[3], 4), klold=round(last, 5), clipped=round(m[5], 4),
                    norm=round(m[6], 3), head=head, **(dict(stale=[round(float((b.lpd-lp).mean()), 5), round(float(w.std()), 3), round(float(w.max()), 1)]) if player else {}), **(dict(memory=memory) if up else {}), **(dict(draws=extra) if extra else {}), **(dict(risk=risky) if risky else {}), prepSec=round(t1-t0, 2), ppoSec=round(t2-t1, 2), headSec=round(time.monotonic()-t2, 2))

    @staticmethod
    @torch.no_grad()
    def rescale(last, value, y):
        """Brings a value head's last layer to another return by the line from what it says now to what came. → the line"""
        k, n = np.polyfit(value.astype(float), y.astype(float), 1)
        last.weight.mul_(k)
        last.bias.mul_(k).add_(n)
        return k, n

    def present(self, b):
        """(log-probability of the action taken, value) of every decision under the present weights."""
        self.up.use(b.tn, b.kn, b.ti, b.tf, b.ca, b.cd, b.bias, b.actd, b.lpd)
        la, v = self.up.evaluate(self.net, self.cfg.temp)
        return la[b.ko+b.actd], v.cpu().numpy(), la

    def tidy(self, most=12e9):
        """After an update on the card: the allocator gives back what it only keeps, and the recorded steps are dropped once they
        hold too much. Every shape of a minibatch has a recording with memory of its own, and new shapes keep coming; what is
        needed again is recorded again and computes the same. Returns (GB held now, recordings, GB held before)."""
        gb = lambda: round(torch.cuda.memory_reserved()/1e9, 2)
        before, n = gb(), len(self.up.graphs)
        torch.cuda.empty_cache()
        if torch.cuda.memory_reserved() > most:
            self.up.graphs.clear()
            torch.cuda.empty_cache()
        return gb(), n, before

    def step(self, b, ids, size, adv, ret, ref, spread):
        cfg = self.cfg
        la, v, cp, cm = self.logp(b, ids, size)
        p = la.exp()
        diff = la.gather(1, b.actd[ids][:, None])[:, 0]-b.lpd[ids]
        ratio = diff.exp()
        a = adv[ids]
        pl = -torch.minimum(ratio*a, ratio.clamp(1-cfg.clip, 1+cfg.clip)*a).mean()
        vl = ((v-ret[ids])/spread).square().mean()
        safe = la.masked_fill(~cm, 0)
        ent = -(p*safe).sum(1).mean()
        kl = (p*(safe-ref[cp].masked_fill(~cm, 0))).sum(1).mean() if ref is not None else ent*0
        loss = pl+cfg.vf*vl+cfg.kl*kl-cfg.ent*ent
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.econ, cfg.grad, error_if_nonfinite=False)
        if not torch.isfinite(norm):
            raise RuntimeError('a gradient that is no number')
        self.opt.step()
        with torch.no_grad():
            return torch.stack([pl, vl, kl, ent, (ratio-1-diff).mean(), ((ratio-1).abs() > cfg.clip).float().mean(), norm]).detach()

    def calls(self, b, raw, rg, player):
        """御守之力's decisions of all games: padded features, mask, action, old log-probability, advantage, return."""
        cn = np.concatenate([x[0] for x in b.com])
        n, k = len(cn), int(cn.max())
        x, mask = np.zeros((n, k, gp.WIDTH), np.float32), np.arange(k) < cn[:, None]
        x[mask] = np.concatenate([y[5] for y in b.com])
        act, lp = np.concatenate([y[1] for y in b.com]), np.concatenate([y[2] for y in b.com])
        adv, ret = [], []
        for g, (_, _, _, rnd, opened, _) in enumerate(b.com):
            lo, hi = b.first[g], b.first[g]+b.steps[g]
            r = b.rnd[lo:hi]
            # The last economy decision that is surely before the call, whose critic did not know it. A call of the round's
            # start may come later in the round, after the first piece that can be a target was bought (the engine does not
            # say when): the decisions in between then add noise to its advantage, no bias.
            j = np.where(opened, np.searchsorted(r, rnd, 'left'), np.searchsorted(r, rnd, 'right'))-1
            adv.append(np.where(j >= 0, raw[lo+np.maximum(j, 0)], np.nan))
            ret.append(np.full(len(rnd), rg[g]))
        adv, ret = np.concatenate(adv), np.concatenate(ret)
        adv = np.where(np.isnan(adv), ret-rg.mean(), adv)
        put = lambda v, d=torch.float32: torch.as_tensor(v, dtype=d, device=b.dev)
        x, mask, act, lp, adv, ret = put(x), put(mask, torch.bool), put(act, torch.int64), put(lp), put((adv-adv.mean())/(adv.std()+1e-6)), put(ret)
        with torch.no_grad():
            err = (player(x, mask)[0].gather(1, act[:, None])[:, 0]-lp).abs().max().item()
        if not err < .005:
            raise RuntimeError(('command mismatch', err))
        return x, mask, act, lp, adv, ret, err

    def update_head(self, calls, rng):
        cfg = self.cfg
        x, mask, act, lp, adv, ret, err = calls
        n = len(act)
        logs, per = [], math.ceil(n/cfg.headmb)
        for ep in range(cfg.headepochs):
            perm = torch.from_numpy(rng.permutation(n)).to(act.device)
            for i in range(0, n, cfg.headmb):
                j = perm[i:i+cfg.headmb]
                la, v = self.head(x[j], mask[j])
                diff = la.gather(1, act[j][:, None])[:, 0]-lp[j]
                ratio = diff.exp()
                ent = -(la.exp()*la.masked_fill(~mask[j], 0)).sum(1).mean()
                loss = (-torch.minimum(ratio*adv[j], ratio.clamp(1-cfg.clip, 1+cfg.clip)*adv[j]).mean()+.1*nn.functional.smooth_l1_loss(v, ret[j])-cfg.headent*ent)
                self.hopt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.head.parameters(), .8, error_if_nonfinite=True)
                self.hopt.step()
                logs.append(torch.stack([(ratio-1-diff).mean(), ent]).detach())
            if torch.stack(logs[-per:])[:, 0].mean().item() > cfg.stop:
                break
        m = torch.stack(logs[-per:]).mean(0).tolist()
        used = (act != mask.sum(1)-1).float().mean().item()
        return dict(calls=n, used=round(used, 4), error=round(err, 7), klold=round(m[0], 5), ent=round(m[1], 4))
