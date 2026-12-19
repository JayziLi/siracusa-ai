"""The Rust environment as the sampler of the OPS15 trainer. Guide: docs/ops15/RUST_ENV.md.

    from rust_env import RustArena
    with RustArena(folder) as arena:                      # in place of gain_policy.Arena(folder, 12, 3)
        games, traces = arena.batch_train(model, p, first_seed, n, temp)   # what online.batch_train(arena, ...) returns
        rows = arena.evaluate(folder, ref, p, seeds)      # greedy games, as the JS arena's evaluate

One process (engine/src/ops15env.rs, `ops15_env serve`) keeps the rules, the battle data and its worker threads; it gets the
weights, the preference and the seeds, and answers with the record that the v042 chain gives for a game and, for a training
game, with every decision in the trainer's own format. `install()` makes a trainer written for the JS arena use this one.

A game that fails raises here with the engine's message; no game is dropped, repeated or replaced."""
import collections, json, os, subprocess, sys, threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import numpy as np
import gain_policy as gp
import online
from prepare import ASSETS, FULL, env, gpu as gpu_env, digest, read, save
from build import EXE

ENGINE = EXE.with_name('ops15_env.exe')
TI, TF, CA, CD = 12, 32, 7, 92


def flat(model):
    """(the spec attn/export.py writes, with 御守之力's layers; the weights as one float32 array) of a gain_policy model."""
    sd = model.state_dict()
    att = model.enc.layers[0].self_attn
    spec = dict(kind='attn', d=model.d, heads=att.num_heads, layers=len(model.enc.layers), ffn=model.enc.layers[0].linear1.out_features, dyn=model.dyn,
                off=model.off.tolist(), chess_off=model.sec_off['chess'], item_off=model.sec_off['item'], tensors=[[k, list(v.shape)] for k, v in sd.items()])
    x = np.concatenate([v.detach().cpu().numpy().ravel() for v in sd.values()])
    if x.dtype != np.float32:
        raise ValueError('the weights are no float32')
    return spec, x


def unpack(h, b, z):
    """The decisions of a training game: what Player.game appends to `traces`, and its command list (z['_commands'])."""
    at = 0

    def take(kind, n, width=None):
        nonlocal at
        x = np.frombuffer(b, kind, n*(width or 1), at)
        at += x.nbytes
        return x.reshape(n, width) if width else x
    s, t, k, calls, rows = (h[x] for x in ('steps', 'tokens', 'cands', 'calls', 'rows'))
    tn, kn, rnd, a, lp, value, bias = (take(d, n) for d, n in (('<u4', s), ('<u4', s), ('<i4', s), ('<i4', s), ('<f4', s), ('<f4', s), ('<f4', k)))
    cn, ca, cl, cr, op = (take(d, calls) for d in ('<u4', '<i4', '<f4', '<i4', '<u4'))
    cx = take('<f4', rows, gp.WIDTH)
    ti, c = take('<i2', t, TI).astype(np.int64), take('<i2', k, CA).astype(np.int64)
    tf, cd = take('<f2', t, TF).astype(np.float32), take('<f2', k, CD).astype(np.float32)
    if at != len(b) or tn.sum() != t or kn.sum() != k or cn.sum() != rows:
        raise RuntimeError(('a game of another size than announced', h))
    to, ko, co = (np.concatenate(([0], np.cumsum(x, dtype=np.int64))).tolist() for x in (tn, kn, cn))
    trace = [((ti[to[i]:to[i+1]], tf[to[i]:to[i+1]], c[ko[i]:ko[i+1]], cd[ko[i]:ko[i+1]]), bias[ko[i]:ko[i+1]], *x)
             for i, x in enumerate(zip(a.tolist(), lp.tolist(), value.tolist(), rnd.tolist()))]
    gain = [(r['r'], e['phase'], e.get('target')) for r in z['roundLog'] for e in r['gain']]
    if len(gain) != calls:
        raise RuntimeError(('command log', z['seed'], len(gain), calls))
    commands = [(cx[co[i]:co[i+1]], int(ca[i]), float(cl[i]), int(cr[i]), 'open' if op[i] else 'close', gain[i][2]) for i in range(calls)]
    for (x, row, *_, who) in commands:
        if (who is None) != (row == len(x)-1):
            raise RuntimeError(('command log', z['seed'], row, len(x), who))
    return trace, commands


def check(z, seed, steps=None, commands=None):
    """Player.game's assertions on a finished game."""
    assert (z['seed'], z['band'], z['focus']) == (seed, 'band_gain', gp.MAIN) and (steps is None or z['decisions'] == steps)
    assert gp.MAIN in z['groups'][z['group']] and not z['errors'] and not z['stuck']
    assert z['leaks12'][-1] == z['stats']['leaks'] and len(z['roundLog']) == len(z['leaks12'])
    if commands is not None:
        gp.GainPlayer.validate_commands(z, commands)


class Worker:
    """What online.batch_train calls in a JS arena: one game."""
    def __init__(self, arena):
        self.arena = arena

    def game(self, seed, model, p, train=None):
        z, trace = self.arena.submit([seed], model, p, None if train is None else train[1])[0].result()
        if train is not None:
            train[0].extend(trace)
        return z


class RustArena(gp.Arena):
    """`jobs` is how many games are handed over at once (they queue in the engine), `threads` how many run at a time. The
    process counts of the JS arena (its 2nd and 3rd argument) have no meaning here. `gpu`: both networks on the graphics card,
    about 1 GB of its memory and three times as fast; False plays the very same games, bit for bit, on the processor. A card
    that cannot be used raises. `torch_gen` > 0 asks that many of the reference's own placement services instead of the
    network in the engine: the parity tests, much slower."""

    def __init__(self, folder, workers=None, servers=None, threads=None, jobs=256, torch_gen=0, extra=None, gpu=True):
        super().__init__(folder, jobs, 0)
        self.gpu, self.torch_gen, self.extra = bool(gpu), torch_gen, extra or {}
        # on the card the threads mostly wait for it: two to a core keep both busy
        self.threads = threads or os.cpu_count()*(2 if self.gpu else 1)

    def start(self):
        dest = self.d
        dest.mkdir(parents=True, exist_ok=True)
        for k, h in read(ASSETS/'sha256.json').items():
            if digest(ASSETS/k) != h:
                raise RuntimeError('stale asset ' + k)
        e = env()
        # the seat plays for the core covenant that the Python side asks for and checks (arena.MAIN and gain_policy.MAIN, 叙拉古)
        e.update(OPS15_MAIN=gp.MAIN, SH_CORE_GROUP=gp.MAIN)
        ports = []
        for j in range(self.torch_gen):
            d = dest/f'gen{j}'
            d.mkdir(exist_ok=True)
            self.stack.enter_context(gp.paired.inference(d))
            ports.append(os.environ['OPS12_PORT'])
        if ports:
            e.pop('ECON_GEN_RS')
            e['ECON_GEN'] = ','.join(ports)
        if self.gpu:
            e.update(gpu_env())
        e.update(self.extra)
        save(dest/'env.json', dict(engine='rust', exe=digest(ENGINE), assets=read(ASSETS/'sha256.json'), level=20, threads=self.threads, gpu=self.gpu, torch_gen=self.torch_gen,
                                   rules={k: v for k, v in e.items() if k.startswith(('SH_', 'ECON_', 'OPS15_'))}, code=digest(__file__)))
        self.log = dest/'engine.log'
        err = self.stack.enter_context(self.log.open('w', encoding='utf8'))
        self.p = self.stack.enter_context(subprocess.Popen([str(ENGINE), 'serve', str(self.threads)], cwd=FULL, env=e,
                                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, bufsize=1 << 20))
        self.stack.callback(self.close)
        self.lock, self.next, self.waiting, self.nets, self.dead = threading.RLock(), 0, {}, collections.OrderedDict(), None
        self.ready = Future()
        threading.Thread(target=self.listen, name='rust_env', daemon=True).start()
        self.info = self.ready.result()
        if self.info['width'] != gp.WIDTH:
            raise RuntimeError(('command features', self.info['width'], gp.WIDTH))
        self.workers = [Worker(self) for _ in range(self.jobs)]
        self.pool = self.stack.enter_context(ThreadPoolExecutor(self.jobs))
        self.models = collections.OrderedDict()

    def close(self):
        if self.p.poll() is None:
            try:
                self.send(dict(op='quit'))
                self.p.stdin.close()
                self.p.wait(timeout=5)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()

    def __exit__(self, ty, exc, tb):
        self.stack.close()
        if not ty:
            for j in range(self.torch_gen):
                r = read(self.d/f'gen{j}/placement.json')
                assert not r['illegal'] and not r['fallback']

    # ---- the process
    def send(self, head, body=None):
        with self.lock:
            if self.dead:
                raise RuntimeError(self.dead)
            self.p.stdin.write(json.dumps(head).encode()+b'\n')
            if body is not None:
                self.p.stdin.write(memoryview(body).cast('B'))
            self.p.stdin.flush()

    def listen(self):
        why = None
        try:
            while True:
                line = self.p.stdout.readline()
                if not line:
                    break
                h = json.loads(line)
                b = self.p.stdout.read(h['bytes'])
                if h['op'] == 'ready':
                    self.ready.set_result(h)
                elif h['op'] == 'error':
                    why = h['why']
                elif h['op'] in ('game', 'fail'):
                    with self.lock:
                        f, train = self.waiting.pop(h['job'])
                    try:
                        if h['op'] == 'fail':
                            raise RuntimeError(f"seed {h['seed']}: {h['why']} (log {self.log})")
                        z = h['z']
                        trace = commands = None
                        if train:
                            trace, commands = unpack(h, b, z)
                        check(z, h['seed'], len(trace) if train else None, commands)
                        if train:
                            z['_commands'] = commands
                        f.set_result((z, trace))
                    except Exception as e:
                        f.set_exception(e)
        except Exception as e:
            why = repr(e)
        with self.lock:
            self.dead = f"the engine ended: {why or ''}\n{self.log.read_text('utf8', errors='replace')[-2000:]}"
            rest = [f for f, _ in self.waiting.values()] + [self.ready]
            self.waiting.clear()
        for f in rest:
            if not f.done():
                f.set_exception(RuntimeError(self.dead))

    # ---- games
    def net(self, model):
        """The engine's id of the model's present weights, sent if the engine does not have them."""
        spec, x = flat(model)
        with self.lock:
            for k, y in self.nets.items():
                if x.shape == y.shape and np.array_equal(x, y):
                    self.nets.move_to_end(k)
                    return k
            self.next += 1
            k = f'net{self.next}'
            self.send(dict(op='net', id=k, bytes=x.nbytes, **spec), x)
            self.nets[k] = x
            if len(self.nets) > 8:
                self.send(dict(op='drop', id=self.nets.popitem(last=False)[0]))
            return k

    def submit(self, seeds, model, p, temp=None):
        """Start a game per seed; futures of (record, trace). `temp` None: greedy, trace None. Else a training game."""
        with self.lock:
            k = self.net(model)
            jobs, fs = [], []
            for s in seeds:
                self.next += 1
                f = Future()
                self.waiting[self.next] = (f, temp is not None)
                jobs.append([self.next, int(s)])
                fs.append(f)
            self.send(dict(op='play', net=k, prior=[float(x) for x in p], temp=None if temp is None else float(temp), jobs=jobs))
            return fs

    def batch_train(self, model, p, start, n, temp):
        """online.batch_train: n training games from seed `start`; (records, traces), both in seed order."""
        r = [f.result() for f in self.submit(range(start, start+n), model, p, temp)]
        return [z for z, _ in r], [t for _, t in r]

    def batch(self, tasks):
        assert 0 < len(tasks) <= self.jobs
        q = []
        for seed, ref, p in tasks:
            if ref not in self.models:
                self.models[ref] = self.load_model(ref)
                if len(self.models) > 6:
                    self.models.popitem(last=False)
            q.append((seed, ref, p))
        groups = collections.OrderedDict()
        for i, (seed, ref, p) in enumerate(q):
            groups.setdefault((ref, tuple(p)), []).append((i, seed))
        out = [None]*len(q)
        for (ref, p), x in groups.items():
            for (i, _), f in zip(x, self.submit([s for _, s in x], self.models[ref], p)):
                out[i] = f
        return [f.result()[0] for f in out]


def batch_train(a, model, p, start, n, temp):
    """online.batch_train for either arena."""
    return a.batch_train(model, p, start, n, temp) if isinstance(a, RustArena) else JS_BATCH_TRAIN(a, model, p, start, n, temp)


JS_BATCH_TRAIN = online.batch_train


def install(on=True):
    """Switch a trainer that takes its arena from gain_policy and its rollouts from online.batch_train to this environment;
    install(False) undoes it. Formal evaluations stay with the JS chain: day.py decides those, and it must not be patched."""
    gp.Arena = RustArena if on else RustArena.__bases__[0]
    online.batch_train = batch_train if on else JS_BATCH_TRAIN
