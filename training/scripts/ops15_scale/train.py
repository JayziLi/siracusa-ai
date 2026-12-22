"""The large-batch training loop (D34): Rust games, PPO, Rust evaluation on a fixed set of seeds.

    python -B -X utf8 scripts/ops15_scale/train.py NAME      runs/NAME/config.json: the fields of learn.Config

A round is committed by one atomic write of state.pt. What was cut off is played again with the same seeds and weights, so a
pause neither drops nor repeats anything. Ends with 0 when the games are played, 75 when it had to make room (a game of the
user's, a stop file): keep.py starts it again if that is allowed. A file runs/NAME/end.txt ends a run early: it is evaluated
where it is and counts as finished. Finished runs leave final.pt (the trained weights) and, if they keep means, mean.pt."""
import copy, dataclasses, json, msvcrt, os, sys, time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import numpy as np
import torch
import common as c
import data, learn, evalr, fork
import gain_policy as gp
from common import HOME, OPS15, read, save, stamp

ROOM = 75


class Room(Exception):
    """The card or the whole route is wanted elsewhere."""


LEAST = 1.5e9         # bytes of room left for all programs below which a run makes way: it holds about ten itself


def alive():
    why = c.halt() or c.playing() or (c.room() < LEAST and f'little memory left for the other programs ({c.room()/1e9:.1f} GB)')
    if why:
        raise Room(why)


def store(path, x):
    """Written whole and on the disk before it takes the old one's place: a power cut on 17 December left a state.pt with its end missing."""
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        torch.save(x, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def weights(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def summary(b):
    n = len(b.z)
    pct = lambda f: round(100*sum(map(f, b.z))/n, 1)
    late = [g for g in b.z if g['rounds'] >= 13]
    return dict(joint=pct(lambda g: g['hidden'] and g['main']), hidden=pct(lambda g: g['hidden']), main=pct(lambda g: g['main']), cleared=pct(lambda g: g['cleared']),
                layers=float(np.median([g['layers'] for g in late])) if late else 0., members=float(np.median([g['members'] for g in late])) if late else 0.,
                true=pct(lambda g: g['hidden'] and g['main'] and g['top'] == gp.MAIN), real=pct(data.real), steady=pct(data.steady), sixes=pct(data.sixes), six=round(100*sum(g['six'] for g in late)/max(1, len(late)), 1), over=float(np.median([g['over'] for g in late])) if late else 0., past=pct(lambda g: bool(g['past'])), power=power(b.z))


def power(z):
    """How many times the damage that the core fight needs, where it was fought: the countdown over the seconds taken, or the share of
    the core's life. (lower quarter, middle)"""
    x = [270/max(20, g['time']) if g['hidden'] else g['share'] or 0. for g in z if g['reached'] and g['time'] is not None]
    return np.percentile(x, [25, 50]).round(3).tolist() if x else None


def switches(cfg):
    """What the engine is told beyond its usual settings."""
    return {k: v for k, v in (('OPS15_FRONT', cfg.front), ('OPS15_DIY', cfg.diy), ('SH_ENEMY_BUFFS', str(c.ROOT/cfg.foes) if cfg.foes else ''), ('ECON_GEN_RS_NORMAL', str(c.ROOT/cfg.place) if cfg.place else ''), ('ECON_GEN_RS', str(c.ROOT/cfg.lead) if cfg.lead else ''), ('OPS15_CORE_AS', cfg.core_as)) if v} or None


class Run:
    def __init__(self, name):
        self.name, self.d = name, HOME/'runs'/name
        self.cfg = cfg = learn.Config(**read(self.d/'config.json'))
        if cfg.engine.endswith('.dll'):         # the engine inside this process, before the first use of the card (D42)
            import inside
            inside.limit(2)
        # the allocator would keep every block it ever made (17 GB, in pieces of all sizes); at the limit it gives them back
        # what it holds is also taken from the memory that Windows promises to all programs together, of which there is little
        torch.cuda.set_per_process_memory_fraction(min(.9, (12e9 if cfg.backend == 'torch' else 15.5e9)/torch.cuda.get_device_properties(0).total_memory))
        self.cpu = gp.model_for(cfg.init)
        self.net = copy.deepcopy(self.cpu).cuda()
        ref = gp.model_for(cfg.ref or cfg.init).cuda().eval().requires_grad_(False) if cfg.kl else None
        self.learner = learn.Learner(self.net, ref, cfg)
        self.games, self.round = 0, 0
        self.means = [weights(self.net) for _ in cfg.means]
        self.past = weights(self.net) if cfg.ahead else None        # what plays the next round: the weights before the last update
        self.player = copy.deepcopy(self.net).train().requires_grad_(False) if cfg.ahead else None
        if cfg.ahead:
            self.hand, self.side = ThreadPoolExecutor(1), torch.cuda.Stream()
        self.stores = [data.Store() for _ in range(1+cfg.ahead)]       # one round is learned from while the next comes in
        f = self.d/'state.pt'
        if cfg.opt and not f.exists():
            s = torch.load(OPS15/cfg.opt, map_location='cpu', weights_only=True)['learner']
            self.learner.load(dict(s, round=0))
        spec = json.loads(json.dumps(dataclasses.asdict(cfg)))
        if f.exists():
            s = torch.load(f, map_location='cpu', weights_only=True)
            changed = {k for k in spec if k in s['config'] and s['config'][k] != spec[k]} - {'total', 'every', 'note', 'shadow', 'ahead', 'stop', 'threads', 'engine', 'blind', 'until'}      # a field added since has its neutral default
            if changed:
                raise SystemExit(f'{name}: the configuration changed after the start: {sorted(changed)}')
            self.net.load_state_dict(s['net'])
            self.cpu.load_state_dict(s['net'])
            self.learner.load(s['learner'])
            self.games, self.round = s['games'], s['round']
            self.means = s.get('means') or self.means
            self.past = (s.get('past') or s['net']) if cfg.ahead else None
            if s.get('ref'):
                ref.load_state_dict(s['ref'])
        if cfg.blind:               # what is tied already stays as it is
            for m in (self.net, self.cpu, ref):
                if m is not None:
                    learn.tie(m, start=True)
            for w in (*self.means, *([self.past] if self.past else [])):
                learn.tie(self.cpu, w['emb.weight'], True)
        self.spec = spec
        self.riders = None
        if cfg.shadow:
            import critic
            self.riders = critic.Riders(cfg.shadow, self.net)

    def ride(self, b):
        """The shadow critics' round. Whatever goes wrong there is logged and ends them, not the run."""
        try:
            ret = np.array([data.reward(g, self.cfg.reward) for g in b.z])[b.game]
            return self.riders.round(b, ret, np.random.default_rng([7, self.round]))
        except Exception as e:
            self.riders = None
            torch.cuda.empty_cache()
            return dict(error=repr(e)[:300])

    def commit(self):
        s = dict(net=weights(self.net), means=self.means, **(dict(past=self.past) if self.past else {}), **(dict(ref=weights(self.learner.ref)) if self.cfg.refresh else {}), learner=self.learner.state(), games=self.games, round=self.round, config=self.spec, at=stamp())
        store(self.d/'state.pt', s)
        if self.round % 50 == 0:        # a second one, about every ten minutes, in case the first cannot be read: put it in its place by hand
            store(self.d/'state_spare.pt', s)

    def average(self):
        """The running means of the weights take in the round's. Early on they forget faster, so that the start does not linger. Every
        `refresh` rounds the first one becomes the reference policy."""
        for d, m in zip(self.cfg.means, self.means):
            if d > 1:
                d = 1-d/(self.round+d-1)
            elif not self.cfg.opt:      # a run that goes on from another one starts from weights that may well stay in its mean
                d = min(d, (1+self.round)/(10+self.round))
            for k, v in self.cpu.state_dict().items():
                if v.is_floating_point():
                    m[k].lerp_(v, 1-d)
        if self.cfg.refresh and self.round % self.cfg.refresh == 0:
            self.learner.ref.load_state_dict(self.means[0])

    def due(self):
        """Whether the present weights are to be evaluated: at the start, whenever `every` more games are played, at the end. Read from
        the files, so that an evaluation that was cut off is made up for after a restart."""
        f = self.d/'evals.json'
        last = read(f)[-1]['games'] if f.exists() else -1
        return last < self.games and (last < 0 or self.games//self.cfg.every > last//self.cfg.every or self.over())

    def over(self):
        return self.games >= (self.cfg.until or self.cfg.total) or (self.d/'end.txt').exists()

    def evaluate(self, arena):
        """Greedy games on the first `evalgames` of the track seeds, kept; compared with the start and with the last one."""
        alive()
        f = self.d/'evals.json'
        done = read(f) if f.exists() else []
        t = time.monotonic()
        tag = f'{self.games:07d}'
        store(self.d/f'w{tag}.pt', dict(net=weights(self.net)))
        rows = evalr.games(arena, self.cpu, self.cfg.p, c.seeds('track', self.cfg.evalgames), each=lambda n: alive() if n % 256 == 0 else None)
        evalr.keep(self.d/f'eval{tag}.jsonl.gz', rows)
        r = dict(evalr.report(rows), games=self.games, round=self.round, at=stamp(), engine=evalr.engine_of(arena))
        goal = dict(sira=evalr.real, lead=evalr.steady).get(self.cfg.reward['kind'], evalr.joint)        # what this run is for, and compared by
        for key, e in (('start', done[0] if done else None), ('last', done[-1] if done else None)):
            if e:
                r[key] = evalr.paired(evalr.load(self.d/f"eval{e['games']:07d}.jsonl.gz"), rows, goal)
        for i, w in enumerate(self.means if self.round else ()):        # the running means on the same seeds, against the trained weights
            alive()
            i = i or ''
            store(self.d/f'm{i}{tag}.pt' if not i else self.d/f'm{i}_{tag}.pt', dict(net=w))
            self.cpu.load_state_dict(w)
            try:
                mean = evalr.games(arena, self.cpu, self.cfg.p, c.seeds('track', self.cfg.evalgames), each=lambda n: alive() if n % 256 == 0 else None)
            finally:
                self.cpu.load_state_dict(weights(self.net))
            evalr.keep(self.d/(f'mean{tag}.jsonl.gz' if not i else f'mean{i}_{tag}.jsonl.gz'), mean)
            r[f'mean{i}'] = m = dict(evalr.report(mean), start=evalr.paired(evalr.load(self.d/f"eval{done[0]['games']:07d}.jsonl.gz") if done else rows, mean, goal), against=evalr.paired(rows, mean, goal))
            print(evalr.line(f'{self.name} @{self.games//1000}k 均值{i}', m), f"| 对本体 {m['against'][2]:+}±{m['against'][3]}", flush=True)
        r['sec'] = round(time.monotonic()-t, 1)
        save(f, done+[r])
        print(evalr.line(f'{self.name} @{self.games//1000}k', r), f"| 对起点 {r['start'][2]:+}±{r['start'][3]} 对上次 {r['last'][2]:+}±{r['last'][3]}" if done else '', flush=True)
        try:
            import board
            board.write()
        except Exception as e:      # a page for the reader; no reason to end a run
            print('board:', repr(e)[:300], flush=True)

    def start(self, arena, w, games):
        """The round that begins after `games`, played by the weights w: its Batch in the future, put together in a thread while the
        games come in; None when there is none. The thread copies to the card on a stream of its own, beside the update."""
        cfg = self.cfg
        if games >= (cfg.until or cfg.total):
            return None
        seeds = c.seeds('train', cfg.games, cfg.seed0+games)
        self.cpu.load_state_dict(w)         # the arena takes a copy
        q = fork.submit(arena, list(zip(seeds, fork.played(fork.tickets(cfg, games)))), self.cpu, cfg.p, cfg.temp) if cfg.tries else arena.submit(seeds, self.cpu, cfg.p, cfg.temp)
        self.cpu.load_state_dict(weights(self.net))

        def gather():
            with torch.cuda.stream(self.side):
                b = data.collect(q, seeds, store=self.stores[games//cfg.games % 2])
            self.side.synchronize()
            return b
        return self.hand.submit(gather)

    @staticmethod
    def wait(f):
        while True:
            try:
                return f.result(timeout=1)
            except TimeoutError:
                alive()

    def go(self):
        cfg, q = self.cfg, None             # q: games of the next round that are under way
        # beside an update the games wait longer for the card: more of them at a time keep the processor busy (the engine has 192 places)
        with data.FlatArena(self.d/'engine', cfg.rehearse, exe=OPS15/cfg.engine if cfg.engine else None, threads=cfg.threads or (192 if cfg.ahead else None), extra=switches(cfg)) as a, (self.d/'log.jsonl').open('a', encoding='utf8') as log:
            if cfg.ahead:
                c.brisk()
                sys.setswitchinterval(1e-4)     # the thread that takes the games in must not keep the update waiting for the interpreter
            while True:
                if self.due():
                    self.evaluate(a)
                if self.over():
                    if self.means:
                        store(self.d/'mean.pt', dict(net=self.means[0]))
                    store(self.d/'final.pt', dict(net=weights(self.net)))
                    break
                alive()
                if (self.d/'again.txt').exists():       # for a change of what changes no game, like the engine: the last round is on disk
                    (self.d/'again.txt').unlink()
                    raise Room('asked to start again')
                t = time.monotonic()
                if cfg.ahead:
                    q, now = q or self.start(a, self.past, self.games), weights(self.net)
                    after = self.start(a, now, self.games+cfg.games)        # they wait in the engine behind this round's
                    b = self.wait(q)
                    self.player.load_state_dict(self.past)
                else:
                    b = data.sample(a, self.cpu, cfg.p, c.seeds('train', cfg.games, cfg.seed0+self.games), cfg.temp, alive=alive, store=self.stores[0])
                if cfg.blind:
                    data.untold(b)
                if cfg.tries:
                    fork.mark(b, fork.tickets(cfg, self.games))
                t1 = time.monotonic()
                r = self.learner.update(b, np.random.default_rng([cfg.seed0, self.round]), self.player)
                if cfg.blind:
                    learn.tie(self.net)
                if cfg.ahead:
                    q, self.past = after, now
                if self.riders:
                    r['shadow'] = self.ride(b)
                self.cpu.load_state_dict({k: v.cpu() for k, v in self.net.state_dict().items()})
                self.games += len(b.z)
                self.round += 1
                self.average()
                self.commit()
                row = dict(round=self.round, games=self.games, **summary(b), **r, rollSec=round(t1-t, 2), sec=round(time.monotonic()-t, 2), at=stamp())
                if row['past']:
                    row['pastGames'] = [[g['seed'], g['past'][:5]] for g in b.z if g['past']][:20]       # which ones, for a look afterwards
                try:
                    row['casts'] = data.casts(b)
                    if cfg.tries:
                        row['tries'] = fork.tried(b, cfg.reward)
                    if cfg.reward.get('mix') is not None:
                        row['open'] = data.opened(b.z, data.faded(cfg.reward, self.round-1))
                    if self.round % 10 == 0:
                        row['late'] = data.late(b)
                    if cfg.reward.get('dash') or self.round % 10 == 0:
                        row['swift'] = data.swift(b)
                except Exception as e:      # a count for the reader; no reason to end a run
                    row['casts'] = dict(error=repr(e)[:300])
                log.write(json.dumps(row, ensure_ascii=False)+'\n')
                log.flush()
                del b
                if self.round <= 5 or self.round % 10 == 0:
                    print({k: row[k] for k in ('round', 'games', 'joint', 'hidden', 'main', 'cleared', 'layers', 'over', 'six', 'real', 'steady', 'sixes', 'ret', 'klold', 'klref', 'ent', 'clipped', 'norm', 'explained', 'rollSec', 'sec')}, flush=True)


def main(name):
    d = HOME/'runs'/name
    with (d/'lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit(name+' is running already')
        c.polite()
        c.check_seeds()
        try:
            alive()
            Run(name).go()
        except Room as e:
            print(stamp(), 'makes room:', e, flush=True)
            return ROOM
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
