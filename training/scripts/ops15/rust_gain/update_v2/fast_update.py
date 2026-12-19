"""The economy network's PPO step, written out for the graphics card. Guide: docs/ops15/RUST_ENV.md.

online.step launches some 900 kernels for a minibatch, pads every decision to the largest one and asks the frozen network again
each time. Here tokens and candidates are packed, forward and backward are written out (update.cu; the matrix products stay with
cuBLAS), and a step is a CUDA graph that is recorded once and replayed. Same formulas, single precision as before. A call gives
the same bits for the same inputs, whatever was computed before it, so a run that was stopped goes on as if it had not been.
Every shape of a minibatch has a recording of its own. They share one memory, at most `most` of them are kept, and forget() gives
back all that can be made again.
`net` and `opt` stay ordinary PyTorch objects: begin() reads them, end() writes them, and an update that fails in between leaves
them as they were.

In place of online.update(net, anchor, opt, games, traces, temp, rng):
    up = Updater(net, opt, anchor)
    result = up.update(games, traces, temp, rng)        # or, in pieces: up.add(games, traces) ...; up.run(temp, rng)

With a recipe of one's own:
    up = Updater(net, opt, batch=1024, clip=.2, vf=.5, spread=2.1, kl=.002, ent=.001, grad=.5)
    up.use(tn, kn, ti, tf, ca, cd, bias, act, lp)       # all decisions, flat; tensors on the card are read where they are
    ref, value = up.evaluate(some_net, temp)            # log-probability of every candidate, value of every decision
    up.begin(temp, adv, ret, ref)
    log = up.steps(order, lr)                           # a step for each `batch` decisions of `order`; a row a step, columns LOG
    log = up.steps([ids, ids, ...], lr)                 # or a step for each of these minibatches, which may differ in size
    up.end()"""
import ctypes, hashlib, math, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[3]/'results/ops15/rust_gain/target/gpu'
D, TOK, CND, VIN = 128, 168, 176, 264      # model width; rows of the three first layers, filled up
CHESS, ITEM = 313, 117
LAM = .988                                 # of online.advantage
LOG = ('pl', 'vl', 'kl', 'ent', 'klold', 'error', 'norm', 'clipped')      # error: largest |difference| to the old log-probability; norm: before clipping
IN = ('TYP', 'EID', 'TF', 'CI', 'CD', 'BI', 'REF', 'LPS', 'VAL', 'TO', 'CO', 'ACT', 'LP', 'ADV', 'RET', 'IDS', 'TOF', 'COF', 'CNT', 'HP', 'LOG')     # struct In of update.cu
ROWS = dict(ti=(torch.int16, 12), tf=(torch.float16, 32), ca=(torch.int16, 7), cd=(torch.float16, 92), bias=(torch.float32, 1))


class Kernels:
    """update.cu, compiled by the run-time compiler that PyTorch brings along, launched on the current stream."""
    def __init__(self, cache, **macros):
        src = (HERE/'update.cu').read_bytes()
        opts = [b'--gpu-architecture=sm_%d%d' % torch.cuda.get_device_capability(), b'-std=c++17', *(f'-D{k}={v}'.encode() for k, v in macros.items())]
        f = Path(cache)/f'update_{hashlib.sha256(src+b" ".join(opts)+torch.__version__.encode()).hexdigest()[:20]}.cubin'
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(f'.{time.time_ns()}')
            tmp.write_bytes(self.compile(src, opts))
            tmp.replace(f)
        self.cuda = ctypes.WinDLL('nvcuda.dll') if hasattr(ctypes, 'WinDLL') else ctypes.CDLL('libcuda.so.1')
        torch.zeros(1, device='cuda')
        self.mod = ctypes.c_void_p()
        self.ok(self.cuda.cuModuleLoadData(ctypes.byref(self.mod), f.read_bytes()))

    @staticmethod
    def compile(src, opts):
        v = torch.version.cuda.split('.')[0]
        rtc = ctypes.CDLL(str(Path(torch.__file__).parent/'lib'/f'nvrtc64_{v}0_0.dll') if hasattr(ctypes, 'WinDLL') else f'libnvrtc.so.{v}')
        p, n = ctypes.c_void_p(), ctypes.c_size_t()
        if rtc.nvrtcCreateProgram(ctypes.byref(p), src, b'update.cu', 0, None, None):
            raise RuntimeError('nvrtcCreateProgram')
        if rtc.nvrtcCompileProgram(p, len(opts), (ctypes.c_char_p*len(opts))(*opts)):
            rtc.nvrtcGetProgramLogSize(p, ctypes.byref(n))
            log = ctypes.create_string_buffer(n.value)
            rtc.nvrtcGetProgramLog(p, log)
            raise RuntimeError('update.cu: '+log.value.decode(errors='replace'))
        rtc.nvrtcGetCUBINSize(p, ctypes.byref(n))
        out = ctypes.create_string_buffer(n.value)
        rtc.nvrtcGetCUBIN(p, out)
        rtc.nvrtcDestroyProgram(ctypes.byref(p))
        return out.raw

    def ok(self, r):
        if r:
            s = ctypes.c_char_p()
            self.cuda.cuGetErrorString(r, ctypes.byref(s))
            raise RuntimeError(f'CUDA error {r}: {s.value.decode()}')

    def __getattr__(self, name):
        f = ctypes.c_void_p()
        self.ok(self.cuda.cuModuleGetFunction(ctypes.byref(f), self.mod, b'k_'+name.encode()))

        def launch(blocks, threads, *args, shared=0):
            if shared:
                self.ok(self.cuda.cuFuncSetAttribute(f, 8, shared))      # more than the usual 48 KB has to be asked for
            a = [ctypes.c_void_p(x.data_ptr()) if torch.is_tensor(x) else ctypes.c_void_p(None) if x is None else ctypes.c_int(x) if isinstance(x, int) else ctypes.c_float(x) for x in args]
            ps = (ctypes.c_void_p*len(a))(*(ctypes.cast(ctypes.pointer(x), ctypes.c_void_p) for x in a))
            self.ok(self.cuda.cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, shared, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ps, None))
        setattr(self, name, launch)
        return launch


class Layout:
    """All parameters of the economy network in one vector: matrices first, then what gets its gradient as a column sum (biases, gains)."""
    def __init__(self, net):
        have = dict(d=net.d, dyn=net.dyn, types=tuple(net.temb.weight.shape), features=tuple(net.fproj.weight.shape), layers=len(net.enc.layers), heads=net.enc.layers[0].self_attn.num_heads,
                    ffn=net.enc.layers[0].linear1.out_features, kinds=net.ctemb.num_embeddings, ys=net.yemb.num_embeddings, value=net.vhead[0].out_features, chess=net.sec_off['chess'])
        want = dict(d=128, dyn=92, types=(5, 128), features=(128, 160), layers=3, heads=4, ffn=512, kinds=16, ys=64, value=256, chess=0)
        if have != want:
            raise ValueError(('update.cu is written for another network', have, want))
        self.rows, self.items = net.emb.num_embeddings, net.sec_off['item']
        m = dict(E=(self.rows, D), TOK=(D, TOK), V0=(256, VIN), CND=(D, CND), la=(D, D), lb=(D, D), li=(D, D), Q0=(256, 512), Q2=(D, 256), xq=(D, D), xkv=(256, D), xo=(D, D), o1=(D, D))
        v = {}
        for i in range(3):
            m |= {f'win{i}': (384, D), f'wo{i}': (D, D), f'w1{i}': (512, D), f'w2{i}': (D, 512)}
            v |= {f'n1g{i}': D, f'n1b{i}': D, f'bin{i}': 384, f'bo{i}': D, f'n2g{i}': D, f'n2b{i}': D, f'b1{i}': 512, f'b2{i}': D}
        v |= dict(lng=D, lnb=D, vb0=256, vw=256, vb=4, qb0=256, qb2=D, qlng=D, qlnb=D, xbq=D, xbkv=256, xob=D, o0g=D, o0b=D, o1b=D, ow=D, ob=4)
        self.at, n, turn = {}, 0, []
        for k, s in (m | {k: (x,) for k, x in v.items()}).items():
            if k == 'n1g0':
                self.vec = n
            self.at[k] = (n, s)
            z = math.prod(s)
            at = torch.arange(n, n+z)
            turn.append(at.view(s).t().reshape(-1) if len(s) == 2 and k != 'E' else at)
            n += z
        self.used, self.n = n, -(-n//256)*256
        self.width = n-self.vec
        # for a second copy of the weights with every matrix turned: cuBLAS is 15 to 40 % faster at x @ V than at x @ W.T
        self.turn = torch.cat([*turn, torch.arange(n, self.n)]).to(torch.int32).cuda()
        a, s = slice(None), slice
        q = {'emb.weight': ('E', a, a, 0), 'temb.weight': ('TOK', a, s(160, 165), 1), 'fproj.weight': ('TOK', a, s(0, 160), 0), 'fproj.bias': ('TOK', a, 165, 0), 'ln.weight': ('lng',), 'ln.bias': ('lnb',),
             'vhead.0.weight': ('V0', a, s(0, 257), 0), 'vhead.0.bias': ('vb0',), 'vhead.2.weight': ('vw',), 'vhead.2.bias': ('vb', s(0, 1)), 'ctemb.weight': ('CND', a, s(92, 108), 1), 'yemb.weight': ('CND', a, s(108, 172), 1),
             'la.weight': ('la', a, a, 0), 'lb.weight': ('lb', a, a, 0), 'li.weight': ('li', a, a, 0), 'ldyn.weight': ('CND', a, s(0, 92), 0), 'ldyn.bias': ('CND', a, 172, 0), 'qmlp.0.weight': ('Q0', a, a, 0), 'qmlp.0.bias': ('qb0',),
             'qmlp.2.weight': ('Q2', a, a, 0), 'qmlp.2.bias': ('qb2',), 'qln.weight': ('qlng',), 'qln.bias': ('qlnb',), 'xattn.in_proj_weight': [('xq', a, a, 0), ('xkv', a, a, 0)], 'xattn.in_proj_bias': [('xbq',), ('xbkv',)],
             'xattn.out_proj.weight': ('xo', a, a, 0), 'xattn.out_proj.bias': ('xob',), 'out.0.weight': ('o0g',), 'out.0.bias': ('o0b',), 'out.1.weight': ('o1', a, a, 0), 'out.1.bias': ('o1b',), 'out.3.weight': ('ow',), 'out.3.bias': ('ob', s(0, 1))}
        for i in range(3):
            q |= {f'enc.layers.{i}.{k}': v for k, v in {'self_attn.in_proj_weight': (f'win{i}', a, a, 0), 'self_attn.in_proj_bias': (f'bin{i}',), 'self_attn.out_proj.weight': (f'wo{i}', a, a, 0), 'self_attn.out_proj.bias': (f'bo{i}',),
                  'linear1.weight': (f'w1{i}', a, a, 0), 'linear1.bias': (f'b1{i}',), 'linear2.weight': (f'w2{i}', a, a, 0), 'linear2.bias': (f'b2{i}',), 'norm1.weight': (f'n1g{i}',), 'norm1.bias': (f'n1b{i}',),
                  'norm2.weight': (f'n2g{i}',), 'norm2.bias': (f'n2b{i}',)}.items()}
        self.where = q

    def blocks(self, x, turned=False):
        return NS(flat=x, **{k: x[n:n+math.prod(s)].view(s[::-1] if turned and k != 'E' else s) for k, (n, s) in self.at.items()})

    def pairs(self, x, named):
        """(views into the vector x, the same views of PyTorch's tensors), to copy either way"""
        b, mine, theirs = self.blocks(x), [], []
        if named.keys() != self.where.keys():
            raise ValueError(('parameters', sorted(named.keys() ^ self.where.keys())))
        for k, t in named.items():
            w, at = self.where[k], 0
            for part in w if isinstance(w, list) else [w]:
                v = getattr(b, part[0])
                if len(part) > 1:
                    v = v[part[1:3] if len(part) == 4 else part[1]]
                if len(part) == 4 and part[3]:
                    v = v.t()
                u = t[at:at+len(v)] if isinstance(w, list) else t
                at += len(v)
                mine.append(v if v.shape == u.shape else v.view(u.shape))
                theirs.append(u)
        return mine, theirs


def economy(net):
    """the parameters that this engine trains: all but the skill head's"""
    return {k: p.detach() for k, p in net.named_parameters() if not k.startswith('suzuran.')}


def joined(cut):
    """A game's arrays in one piece: the array they were cut from, if they lie there one behind the other; else as they are."""
    b = cut[0].base
    if type(b) is np.ndarray and b.flags.c_contiguous and sum(map(len, cut)) == len(b) and all(x.base is b for x in cut):
        at, step = b.__array_interface__['data'][0], b.strides[0]
        for x in cut:
            if x.__array_interface__['data'][0] != at:
                return cut
            at += len(x)*step
        return [b]
    return cut


def grid(n, parts, least=512):
    """n rounded up by at most 1/parts, but to a multiple of `least`, so that few sizes come up"""
    u = max(least, (1 << n.bit_length()-1)//parts)
    return -(-n//u)*u


class Updater:
    """The defaults are online.update's. `batch`: the size of the minibatches; `clip`: of the probability ratio; `grad`: largest gradient norm; `vf`, `kl`, `ent`: weights of the value
    loss, of KL(policy, reference) and of the entropy; `spread`: None for the smooth L1 value loss, else the mean of ((value-return)/spread)^2.
    They may be changed between two updates. The learning rate, betas, eps and decay are the optimizer's. `least`: the programs are made for
    decisions of at least that many tokens and candidates, for more if a decision needs it."""
    def __init__(self, net, opt, anchor=None, batch=192, clip=.16, vf=.18, kl=.033, ent=.001, grad=.65, spread=None, least=(64, 256), cache=CACHE, most=256):
        if batch % 32:
            raise ValueError('batch: a multiple of 32')
        self.net, self.opt, self.anchor, self.batch, self.least, self.cache, self.most = net, opt, anchor, batch, least, cache, most
        self.clip, self.vf, self.kl, self.ent, self.grad, self.spread = clip, vf, kl, ent, grad, spread
        self.named = {k: p for k, p in net.named_parameters() if not k.startswith('suzuran.')}
        self.lay = L = Layout(net)
        mine = {id(p) for p in self.named.values()}
        self.which, = [i for i, g in enumerate(opt.param_groups) if any(id(p) in mine for p in g['params'])]
        if {id(p) for p in self.group['params']} != mine or type(opt) is not torch.optim.AdamW or self.group['amsgrad'] or self.group['maximize']:
            raise ValueError('the economy network needs a parameter group of its own in a plain AdamW')
        # weights, the same turned, moments, gradient; a second pair for evaluate(), whose first is the gradient's place
        self.p, self.pt, self.m, self.v, self.g, self.et = (self.zeros(L.n) for _ in range(6))
        i = torch.int32
        self.off = net.off.to(i).contiguous()
        self.s, self.tanh, self.cf, self.ce, self.norm = self.zeros(1, t=i), self.zeros(1, t=i), self.zeros(8), self.zeros(8), self.zeros(1)
        self.biases = torch.tensor([L.at[k+str(j)][0] for j in range(3) for k in ('bo', 'b2')], dtype=i, device='cuda')
        self.programs, self.k, self.tp, self.count = {}, None, 0, 0
        self.pool, self.cap, self.views, self.graphs, self.shape, self.b, self.side = [], (0, 0, 0, 0), {}, {}, None, None, torch.cuda.Stream()
        self.d, self.mem, self.pinned, self.inp = None, {}, {}, self.zeros(len(IN), t=torch.int64)
        self.clear()

    @property
    def group(self):
        return self.opt.param_groups[self.which]    # load_state_dict puts new ones there

    @staticmethod
    def zeros(*s, t=torch.float32):
        return torch.zeros(s, dtype=t, device='cuda')

    def room(self, name, n, width=1, t=torch.float32, keep=0):
        """an array of at least n rows on the card, kept for the next time"""
        x = self.mem.get(name)
        if x is None or len(x) < n:
            y = torch.empty((int(1.2*n)+64, width), dtype=t, device='cuda')
            if keep:
                y[:keep].copy_(x[:keep])
            x = self.mem[name] = y
        return x

    # ---- the decisions
    def use(self, tn, kn, ti, tf, ca, cd, bias, act, lp):
        """The decisions to learn from, one behind the other: numbers of tokens and candidates of each; the rows of all tokens (ti, tf) and of all
        candidates (ca, cd, bias) in the engine's formats, see ROWS; the action taken and its log-probability. Arrays or tensors. Tensors on the card
        are not copied: they have to stay as they are until end(), which lets go of them."""
        tn, kn = (np.asarray(x.cpu() if torch.is_tensor(x) else x).astype(np.int64) for x in (tn, kn))
        n, T, K = len(tn), int(tn.sum()), int(kn.sum())
        if not n or len(kn) != n or tn.min() < 1 or kn.min() < 1:
            raise ValueError('no decisions, or one without tokens or candidates')
        big = {}
        for (k, (t, w)), x in zip(ROWS.items(), (ti, tf, ca, cd, bias)):
            x = (x if torch.is_tensor(x) else torch.from_numpy(np.ascontiguousarray(x))).cuda()
            if x.dtype != t or x.numel() != w*(T if k in ('ti', 'tf') else K) or not x.is_contiguous():
                raise ValueError((k, x.dtype, tuple(x.shape), 'for', T, 'tokens', K, 'candidates'))
            big[k] = x.view(torch.int16) if t is torch.float16 else x
        self.kernels(int(tn.max()), int(kn.max()))
        r, i = self.room, torch.int32
        self.d = d = NS(TYP=r('TYP', T, 1, torch.uint8), EID=r('EID', T, 12, torch.int16), TF=big['tf'], CI=big['ca'], CD=big['cd'], BI=big['bias'], LPS=r('LPS', K), VAL=r('VAL', n), REF=r('REF', K),
                        TO=r('TO', n, 1, i), CO=r('CO', n, 1, i), ACT=r('ACT', n, 1, i), LP=r('LP', n), ADV=r('ADV', n), RET=r('RET', n))
        self.k.prep(-(-T//256), 256, big['ti'], self.off, d.TYP, d.EID, T)
        self.n, self.nc, self.tn, self.kn = n, K, tn, kn
        for dst, x in ((d.TO, np.cumsum(tn)-tn), (d.CO, np.cumsum(kn)-kn), (d.ACT, act), (d.LP, lp)):
            self.fill(dst, x, n)

    @staticmethod
    def fill(dst, x, n):
        x = (x if torch.is_tensor(x) else torch.from_numpy(np.ascontiguousarray(x))).reshape(-1)
        if len(x) != n:
            raise ValueError(('numbers', len(x), n))
        dst[:n, 0].copy_(x)

    def add(self, games, traces):
        """Training games as online.batch_train returns them. Afterwards their decisions are on the card and can be dropped here."""
        import online
        q = self.parts
        for z, trace in zip(games, traces, strict=True):
            r = online.reward(z)
            if len(trace) != z['decisions']:
                raise ValueError(('decisions', z['seed']))
            prev, nv, ra = 0., r, []                # online.advantage, normalized in run()
            for t in reversed(trace):
                prev = nv-t[4]+LAM*prev
                ra.append(prev)
                nv = t[4]
            q['adv'] += reversed(ra)
            q['ret'] += [r]*len(ra)
            q['act'] += [t[2] for t in trace]
            q['lp'] += [t[3] for t in trace]
        for j, (k, (t, w)) in enumerate(ROWS.items()):
            cut = [[x[0][j] if j < 4 else x[1] for x in trace] for trace in traces if trace]
            size = [len(x) for c in cut for x in c]
            if j in (0, 2):
                q['tn' if j == 0 else 'kn'] += size
                same = size
            elif size != same:
                raise ValueError(('rows', k))
            n, at, i = sum(size), self.filled[k], 0
            dst, pin = self.room(k, at+n, w, t, at), self.staging(k, n, w, t)
            for c in cut:
                for x in joined(c):
                    pin[i:i+len(x)].copy_(torch.from_numpy(x if x.flags.writeable else x.copy()).view(len(x), w))
                    i += len(x)
            dst[at:at+n].copy_(pin[:n], non_blocking=True)
            self.filled[k] = at+n
        torch.cuda.synchronize()                    # the staging memory is used again

    def staging(self, k, n, w, t):
        if k not in self.pinned or len(self.pinned[k]) < n:
            self.pinned[k] = torch.empty((int(1.2*n), w), dtype=t, pin_memory=True)
        return self.pinned[k]

    def clear(self):
        self.parts, self.filled = {k: [] for k in ('tn', 'kn', 'act', 'lp', 'adv', 'ret')}, dict.fromkeys(ROWS, 0)

    def kernels(self, t, k):
        """the programs for decisions of up to t tokens and k candidates"""
        tp, kp = max(self.least[0], -(-t//32)*32), max(self.least[1], -(-k//128)*128)
        if tp > 128 or kp > 1024:
            raise ValueError(('decision too large for update.cu', t, k))
        if (tp, kp) not in self.programs:
            self.programs[tp, kp] = Kernels(self.cache, TP=tp, MOST=kp//128)
        self.tp, self.k = tp, self.programs[tp, kp]

    # ---- one minibatch
    def buffers(self, B, N, C, tp, get):
        """a step's memory for that many decisions, tokens and candidates"""
        V, i32 = self.lay.rows, torch.int32
        z = lambda n, w=None, t=torch.float32: get((n,) if w is None else (n, w), t)
        f = lambda n, w=D: z(n, w)
        L = [NS(y1=f(N), n1=f(N), r1=z(N), qkv=f(N, 384), a=f(N), A=z(N*4*tp), y2=f(N), n2=f(N), r2=z(N), f=f(N, 512), d=f(N, 512)) for _ in range(3)]
        return NS(tg=z(N, t=i32), cg=z(C, t=i32), cr=z(C, t=i32), rid=z(B, t=i32), toff=z(B+1, t=i32), coff=z(B+1, t=i32), S=f(N, TOK), x=f(N), cb=f(7), L=L, h=f(N), nh=f(N), rh=z(N),
                  vin=f(B, VIN), v1=f(B, 256), dv=f(B, 256), v=z(B), LT=f(2*CHESS+ITEM), S2=f(C, CND), q0=f(C), Z=f(C, 384), GR=f(B, 256), z=f(C, 256), dz=f(C, 256), z2=f(C), q=f(C), nq=f(C), rq=z(C),
                  Q=f(C), KV=f(N, 256), ax=f(C), AX=z(C*4*tp), R=f(C), yo=f(C), no=f(C), ro=z(C), o1=f(C), do=f(C), lg=z(C),
                  gl=z(C), gv=z(B), go=f(C), gc=f(C), gR=f(C), gQ=f(C), gKV=f(N, 256), gz=f(C, 256), GS=f(B, 256), gh0=f(B), gZ=f(C, 384), gh=f(N), gv1=f(B, 256), gvin=f(B, VIN), gx=f(N), gf=f(N, 512), gy=f(N), gq=f(N, 384),
                  FX=z(V+2*CHESS+ITEM, D, t=torch.int64), gLT=f(2*CHESS+ITEM), PB=z(max(N//32, C//32, B), self.lay.width), tmp=z(max(N*128, C*192)), Qa=f(256, 384), Qb=f(256), lr=z(B, 8), pn=z(-(-self.lay.n//4096), t=torch.float64))

    def reserve(self, shapes):
        """one piece of memory for minibatches of all these shapes; each uses the front of its arrays"""
        B, N, C = map(max, zip(*shapes))
        if any(a > b for a, b in zip((B, N, C, self.tp), self.cap)):
            self.cap = tuple(map(max, (B, N+N//32, C+C//16, self.tp), self.cap))
            self.graphs, self.views, self.pool, self.b = {}, {}, [], None
            torch.cuda.empty_cache()
            self.buffers(*self.cap, lambda s, t: self.pool.append(self.zeros(*s, t=t)))

    def forget(self):
        """Gives the memory of a step and the recordings back to the card, between two updates or within one. Both are made again when they
        are needed, which takes a fraction of a second and changes no number."""
        self.cap, self.graphs, self.views, self.pool, self.b = (0, 0, 0, 0), {}, {}, [], None
        torch.cuda.empty_cache()

    def on(self, shape):
        """what comes next works on a minibatch of this shape: rows for decisions, tokens, candidates"""
        key = *shape, self.tp
        if key not in self.views:
            at = iter(self.pool)
            self.views[key] = self.buffers(*key, lambda s, t: next(at)[:s[0]])
        self.shape, self.b = shape, self.views[key]

    def forward(self, P, T, train):
        """P: the weights, T: the same with the matrices turned"""
        b, k, I, B, N, C, TP = self.b, self.k, self.inp, *self.shape, self.tp
        e = lambda n: -(-n//256)
        mm = lambda out, x, w: torch.mm(x, w, out=out)
        more = lambda out, x, w: torch.addmm(out, x, w, out=out)
        g, gt = (lambda name, i: getattr(P, name+str(i))), (lambda name, i: getattr(T, name+str(i)))
        lnf = lambda n, x, add, gain, bias, y, u, r: k.lnf(n//4, 128, x, add, gain, bias, y, u, r)
        k.index(B, 128, I, self.s, B, N, C, b.rid, b.toff, b.coff, b.tg, b.cg, b.cr)
        k.tokfeat(e(N*42), 256, I, b.tg, N, b.S)
        mm(b.x, b.S, T.TOK)
        k.embadd(e(N*32), 256, I, b.tg, P.E, b.x, N)
        k.cb(1, 128, P.flat, self.biases, 6, b.cb)
        for i, L in enumerate(b.L):
            lnf(N, b.x, b.cb[2*i], g('n1g', i), g('n1b', i), L.y1, L.n1, L.r1)
            mm(L.qkv, L.y1, gt('win', i))
            k.attf(4*B, 256, L.qkv, 384, g('bin', i), L.qkv[:, D:], 384, g('bin', i)[D:], b.toff, b.toff, L.A if train else None, L.a, B, N, shared=TP*72*4)
            more(b.x, L.a, gt('wo', i))
            lnf(N, b.x, b.cb[2*i+1], g('n2g', i), g('n2b', i), L.y2, L.n2, L.r2)
            mm(L.f, L.y2, gt('w1', i))
            k.gelu(e(N*128), 256, L.f, g('b1', i), None, None, L.d if train else None, N, 128, None if train else self.tanh)
            more(b.x, L.f, gt('w2', i))
        lnf(N, b.x, b.cb[6], P.lng, P.lnb, b.h, b.nh, b.rh)
        k.vin(B, 32, I, b.toff, b.tg, b.h, b.vin)
        mm(b.v1, b.vin, T.V0)
        k.outf2(B//4, 128, b.v1, P.vb0, P.vw, P.vb, b.v1, b.dv, b.v)
        c, o = CHESS, self.lay.items
        mm(b.LT[:c], P.E[:c], T.la)
        mm(b.LT[c:2*c], P.E[:c], T.lb)
        mm(b.LT[2*c:], P.E[o:o+ITEM], T.li)
        k.candfeat(e(C*44), 256, I, b.cg, C, b.S2)
        mm(b.q0, b.S2, T.CND)
        k.cand(e(C*96), 256, I, b.cg, b.cr, b.toff, b.q0, b.LT, c, 2*c, b.h, b.Z, C)
        mm(b.z, b.Z, T.Q0[:384])
        mm(b.GR, b.vin[:, :D], T.Q0[384:])
        k.gelu(e(C*64), 256, b.z, P.qb0, b.GR, b.cr, b.dz if train else None, C, 64, None)
        mm(b.z2, b.z, T.Q2)
        lnf(C, b.z2, P.qb2, P.qlng, P.qlnb, b.q, b.nq, b.rq)
        mm(b.Q, b.q, T.xq)
        mm(b.KV, b.h, T.xkv)
        k.attf(4*B, 256, b.Q, D, P.xbq, b.KV, 256, P.xbkv, b.coff, b.toff, b.AX if train else None, b.ax, B, C, shared=TP*72*4)
        torch.addmm(b.q, b.ax, T.xo, out=b.R)
        lnf(C, b.R, P.xob, P.o0g, P.o0b, b.yo, b.no, b.ro)
        mm(b.o1, b.yo, T.o1)
        k.outf1(C//4, 128, b.o1, P.o1b, P.ow, P.ob, b.o1 if train else None, b.do, b.lg)

    def weight(self, out, g, x):
        """a weight's gradient g.T @ x. In pieces of 512 rows: for some sizes of the whole cuBLAS takes up to 25 times as long"""
        n, o, i = len(g), *out.shape
        if n < 2048 or o*i <= D*D and n <= 24576:
            return torch.mm(g.t(), x, out=out)
        k, m = n//512, n//512*512
        t = self.b.tmp[:k*o*i].view(k, o, i)
        torch.bmm(g[:m].unflatten(0, (k, 512)).transpose(1, 2), x[:m].unflatten(0, (k, 512)), out=t)
        torch.sum(t, 0, out=out)
        if m < n:
            torch.addmm(out, g[m:].t(), x[m:], out=out)

    def backward(self, P, G):
        b, k, I, B, N, C, TP = self.b, self.k, self.inp, *self.shape, self.tp
        V, W, PB, ch = self.lay.rows, self.lay.width, b.PB, 32 if TP <= 64 else 16
        e, share = (lambda n: -(-n//256)), 4*(64*(TP+ch)+2*ch*TP+768)
        mm = lambda out, x, w: torch.mm(x, w, out=out)
        more = lambda out, x, w: torch.addmm(out, x, w, out=out)
        g, gg = (lambda name, i: getattr(P, name+str(i))), (lambda name, i: getattr(G, name+str(i)))
        col = lambda name: self.lay.at[name][0]-self.lay.vec
        PB.zero_()                                  # a kernel fills the rows that its part of the minibatch has; the sum takes them all
        k.loss(B, 128, I, b.rid, b.coff, b.cg, self.s, b.lg, b.v, self.cf, b.gl, b.gv, b.lr, B, C)
        # candidates
        k.outb1(C//32, 256, b.gl, P.ow, b.o1, b.do, b.go, PB, W, col('ow'), col('o1b'), col('ob'))
        self.weight(G.o1, b.go, b.yo)
        mm(b.gc, b.go, P.o1)
        k.lnb(C//32, 256, b.gc, b.no, b.ro, P.o0g, None, b.gR, PB, W, col('o0g'), col('o0b'), col('xob'))
        self.weight(G.xo, b.gR, b.ax)
        mm(b.gc, b.gR, P.xo)
        k.attb(4*B, 256, b.gc, b.Q, D, P.xbq, b.KV, 256, P.xbkv, b.coff, b.toff, b.AX, b.gQ, b.gKV, PB, W, col('xbq'), col('xbkv'), B, C, N, shared=share)
        self.weight(G.xq, b.gQ, b.q)
        more(b.gR, b.gQ, P.xq)
        k.lnb(C//32, 256, b.gR, b.nq, b.rq, P.qlng, None, b.gc, PB, W, col('qlng'), col('qlnb'), col('qb2'))
        self.weight(G.Q2, b.gc, b.z)
        mm(b.gz, b.gc, P.Q2)
        k.zb(B, 256, b.gz, b.dz, b.coff, b.GS, PB, W, col('qb0'), B, C)
        # two parts of one matrix: the candidate's own columns, and those of the record's global token
        self.weight(b.Qa, b.gz, b.Z)
        self.weight(b.Qb, b.GS, b.vin[:, :D])
        G.Q0[:, :384].copy_(b.Qa)
        G.Q0[:, 384:].copy_(b.Qb)
        mm(b.gh0, b.GS, P.Q0[:, 384:])
        mm(b.gZ, b.gz, P.Q0[:, :384])
        self.weight(G.CND, b.gZ[:, :D], b.S2)
        c, o = CHESS, self.lay.items
        k.fxcand(e(C*128), 256, I, b.cg, b.gZ, b.FX[V:], c, 2*c, C)
        k.fxout(e((2*c+ITEM)*D), 256, b.FX[V:], b.gLT, (2*c+ITEM)*D)
        # value head
        k.outb2(B//32, 256, b.gv, P.vw, b.v1, b.dv, b.gv1, PB, W, col('vw'), col('vb0'), col('vb'))
        self.weight(G.V0, b.gv1, b.vin)
        mm(b.gvin, b.gv1, P.V0)
        # tokens
        k.candb(4*B, 128, I, b.coff, b.cg, b.toff, b.tg, b.gZ, b.gh0, b.gvin, b.gh, B, N, shared=4*TP*32*4)
        self.weight(G.xkv, b.gKV, b.h)
        more(b.gh, b.gKV, P.xkv)
        k.lnb(N//32, 256, b.gh, b.nh, b.rh, P.lng, None, b.gx, PB, W, col('lng'), col('lnb'), col('b22'))
        for i, L in reversed(list(enumerate(b.L))):
            self.weight(gg('w2', i), b.gx, L.f)
            mm(b.gf, b.gx, g('w2', i))
            k.gelub(N//32, 1024, b.gf, L.d, PB, W, col(f'b1{i}'))
            self.weight(gg('w1', i), b.gf, L.y2)
            mm(b.gy, b.gf, g('w1', i))
            k.lnb(N//32, 256, b.gy, L.n2, L.r2, g('n2g', i), b.gx, b.gx, PB, W, col(f'n2g{i}'), col(f'n2b{i}'), col(f'bo{i}'))
            self.weight(gg('wo', i), b.gx, L.a)
            mm(b.gy, b.gx, g('wo', i))
            k.attb(4*B, 256, b.gy, L.qkv, 384, g('bin', i), L.qkv[:, D:], 384, g('bin', i)[D:], b.toff, b.toff, L.A, b.gq, b.gq[:, D:], PB, W, col(f'bin{i}'), col(f'bin{i}')+D, B, N, N, shared=share)
            self.weight(gg('win', i), b.gq, L.y1)
            mm(b.gy, b.gq, g('win', i))
            k.lnb(N//32, 256, b.gy, L.n1, L.r1, g('n1g', i), b.gx, b.gx, PB, W, col(f'n1g{i}'), col(f'n1b{i}'), col(f'b2{i-1}') if i else -1)
        self.weight(G.TOK, b.gx, b.S)
        k.fxtok(e(N*128), 256, I, b.tg, b.gx, b.FX, N)
        k.fxout(e(V*D), 256, b.FX, G.E, V*D)
        for x, y, w, s in ((G.la, P.la, b.gLT[:c], 0), (G.lb, P.lb, b.gLT[c:2*c], 0), (G.li, P.li, b.gLT[2*c:], o)):
            torch.mm(w.t(), P.E[s:s+len(w)], out=x)
            more(G.E[s:s+len(w)], w, y)
        torch.sum(PB, 0, out=G.flat[self.lay.vec:self.lay.vec+W])

    def gradient(self):
        """minibatch self.s: its gradient into self.g, the factor that clips it into self.norm, its row of the log"""
        L, n = self.lay, self.lay.used
        P = L.blocks(self.p)
        torch.index_select(self.p, 0, L.turn, out=self.pt)
        self.forward(P, L.blocks(self.pt, True), True)
        self.backward(P, L.blocks(self.g))
        self.k.norm(-(-n//4096), 256, self.g, n, self.b.pn)
        self.k.total(1, 256, self.inp, self.b.pn, len(self.b.pn), self.b.lr, self.shape[0], self.cf, self.s, self.norm)

    def train(self):
        self.gradient()
        self.k.adam(-(-self.lay.n//256), 256, self.inp, self.p, self.m, self.v, self.g, self.lay.n, self.norm, self.s)
        self.k.next(1, 1, self.s)

    def look(self):
        b, L = self.b, self.lay
        self.forward(L.blocks(self.g), L.blocks(self.et, True), False)
        self.k.eval(self.shape[0], 128, self.inp, b.rid, b.coff, b.cg, b.lg, b.v, self.ce)
        self.k.next(1, 1, self.s)

    # ---- many minibatches
    def tables(self, parts, rates):
        """each step's decisions, where their tokens and candidates go, and the optimizer's numbers. Returns the steps' shapes, rounded up a little:
        a step costs what its shape costs, and minibatches of like decisions (say, sorted by their number of candidates) differ a lot"""
        S, size = len(parts), np.array([len(x) for x in parts])
        B = self.batch if size.max() <= self.batch else grid(int(size.max()), 8, 32)
        live, x = np.arange(B) < size[:, None], np.zeros((S, B), np.int32)
        x[live] = np.concatenate(parts)
        run = lambda q: np.concatenate([np.zeros((S, 1), np.int64), np.cumsum(np.where(live, q[x], 0), 1)], 1)
        to, co = run(self.tn), run(self.kn)
        (b1, b2), wd, eps = self.group['betas'], self.group['weight_decay'], self.group['eps']
        hp = np.array([[lr/(1-b1**t), (1-b2**t)**.5, 1-lr*wd, 1-b1, 1-b2, eps, 0, 0] for t, lr in enumerate(rates, self.count+1)], np.float32)
        self.t = NS(LOG=self.room('LOG', S, len(LOG)))
        for k, v in dict(IDS=x.reshape(-1, 1), TOF=to.reshape(-1, 1), COF=co.reshape(-1, 1), CNT=size[:, None], HP=hp).items():
            v = torch.from_numpy(v if k == 'HP' else v.astype(np.int32))
            y = self.room(k, *v.shape, v.dtype)
            y[:len(v)].copy_(v)
            setattr(self.t, k, y)
        at = vars(self.d) | vars(self.t)
        self.inp.copy_(torch.tensor([at[k].data_ptr() for k in IN]))
        self.s.zero_()
        shapes = [(B, grid(n, 32), grid(c, 16)) for n, c in zip(to[:, -1].tolist(), co[:, -1].tolist())]
        self.reserve(shapes)
        return shapes

    def replay(self, f, shapes):
        """f for each minibatch. A shape's first step is launched kernel by kernel, and recorded if more of them follow"""
        left = Counter(shapes)
        for shape in shapes:
            key = f.__name__, self.k, shape
            left[shape] -= 1
            if key in self.graphs:
                self.graphs[key] = g = self.graphs.pop(key)         # the one that was used last is the last in line
                g.replay()
                continue
            self.on(shape)
            f()
            if left[shape] > 1:
                while len(self.graphs) >= self.most:
                    del self.graphs[next(iter(self.graphs))]
                if not self.graphs:
                    self.shared = torch.cuda.graph_pool_handle()    # a memory whose recordings are all gone cannot be used again
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(self.side):
                    # one after the other, and nothing in there is read after the step: they can all have the same memory
                    g.capture_begin(pool=self.shared, capture_error_mode='thread_local')
                    try:
                        f()
                    finally:
                        g.capture_end()
                self.graphs[key] = g

    def read(self, x, named):
        x.zero_()                                   # the places that fill up rows as well: a failed update can leave anything there
        torch._foreach_copy_(*self.lay.pairs(x, named))

    @torch.no_grad()
    def evaluate(self, net, temp, tanh=False):
        """(log-probability of every candidate, value of every decision) under a network of this shape, bias and temperature included; None: under
        the weights in training. `tanh`: with the encoder's GELU in its tanh approximation, as PyTorch computes a network in eval mode on the card
        without gradients"""
        self.g.copy_(self.p) if net is None else self.read(self.g, economy(net))
        torch.index_select(self.g, 0, self.lay.turn, out=self.et)
        self.ce[0] = temp
        self.tanh.fill_(int(tanh))
        parts = self.cut(np.random.default_rng(0).permutation(self.n))
        self.replay(self.look, self.tables(parts, [0.]*len(parts)))
        return self.d.LPS[:self.nc, 0].clone(), self.d.VAL[:self.n, 0].clone()

    @torch.no_grad()
    def begin(self, temp, adv, ret, ref=None):
        """Weights and moments from the PyTorch objects; advantage (as it enters the loss) and return of every decision; the reference policy's
        log-probability of every candidate, None: the anchor is asked, as online.step does it"""
        if ref is None and self.kl:
            if self.anchor is None:
                raise ValueError('a weight for the KL term, but no reference policy')
            ref, _ = self.evaluate(self.anchor, temp, tanh=True)
        self.fill(self.d.ADV, adv, self.n)
        self.fill(self.d.RET, ret, self.n)
        if ref is not None:
            self.fill(self.d.REF, ref, self.nc)
        self.cf.copy_(torch.tensor([temp, 1-self.clip, 1+self.clip, self.vf, self.kl if ref is not None else 0, self.ent, self.grad, 1/self.spread if self.spread else 0]))
        st = {k: self.opt.state.get(p, {}) for k, p in self.named.items()}
        self.read(self.p, economy(self.net))
        if all(st.values()):
            self.read(self.m, {k: z['exp_avg'] for k, z in st.items()})
            self.read(self.v, {k: z['exp_avg_sq'] for k, z in st.items()})
            count = set(torch.stack([z['step'].float() for z in st.values()]).tolist())
            if len(count) != 1:
                raise ValueError(('step counts', count))
            self.count = int(count.pop())
        elif any(st.values()):
            raise ValueError('optimizer state of some parameters only')
        else:
            self.m.zero_()
            self.v.zero_()
            self.count = 0

    def cut(self, order):
        return [order[i:i+self.batch] for i in range(0, len(order), self.batch)]

    @torch.no_grad()
    def steps(self, order, lr=None):
        """A training step for each `batch` decisions of this order (the last may get fewer), or for each minibatch of a list of them, of any sizes.
        `lr`: one rate or one a step, None: the optimizer's. Returns the log, a row a step, columns LOG, when the steps are done"""
        own = isinstance(order, (list, tuple))
        parts = [np.asarray(x.cpu() if torch.is_tensor(x) else x) for x in (order if own else [order])]
        if not parts or any(x.ndim != 1 or not len(x) or x.min() < 0 or x.max() >= self.n for x in parts):
            raise ValueError('order')
        if not own:
            parts = self.cut(parts[0])
        S = len(parts)
        rates = np.broadcast_to(np.asarray(self.group['lr'] if lr is None else lr, float), S).tolist()
        self.replay(self.train, self.tables(parts, rates))
        self.count += S
        log = self.t.LOG[:S].cpu()
        if not torch.isfinite(log).all():
            raise RuntimeError(('the update is not finite', dict(zip(LOG, log[~torch.isfinite(log).all(1)][0].tolist()))))
        return log

    @torch.no_grad()
    def end(self):
        """Weights, moments and step count into the PyTorch objects. The decisions are let go: use() comes before the next evaluate() or begin()"""
        L, st = self.lay, self.opt.state
        for p in self.named.values():
            if not st[p]:
                on = p.device if self.group['fused'] or self.group['capturable'] else 'cpu'
                st[p].update(step=torch.zeros((), device=on), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        for x, f in ((self.p, lambda p: p.detach()), (self.m, lambda p: st[p]['exp_avg']), (self.v, lambda p: st[p]['exp_avg_sq'])):
            mine, theirs = L.pairs(x, {k: f(p) for k, p in self.named.items()})
            torch._foreach_copy_(theirs, mine)
        for p in self.named.values():
            st[p]['step'].fill_(self.count)
        self.d = None

    # ---- online.update
    def run(self, temp, rng, epochs=2, stop=.012, mismatch=.025):
        """online.update on the games that were added; returns its dict"""
        q, n = self.parts, self.filled
        ad, ret = np.array(q['adv'], 'f'), np.array(q['ret'], 'f')
        self.use(q['tn'], q['kn'], *(self.mem[k][:n[k]] for k in ROWS), np.array(q['act']), np.array(q['lp'], 'f'))
        self.begin(temp, (ad-ad.mean())/(ad.std()+1e-6), ret)
        logs = []
        for _ in range(epochs):
            logs.append(self.steps(rng.permutation(self.n)))
            log = torch.cat(logs)
            assert log[0, 5] < mismatch, ('sampler mismatch', log[0].tolist())
            if log[:, 4].mean() > stop:
                break
        self.end()
        self.clear()
        return dict(steps=self.n, meanReward=float(ret.mean()), firstError=log[0, 5].item(), loss=log[:, :6].mean(0).tolist())

    def update(self, games, traces, temp, rng, **how):
        self.clear()
        self.add(games, traces)
        return self.run(temp, rng, **how)


KEPT = []


def online_update(policy, anchor, opt, games, traces, temp, rng, epochs=2):
    """online.update with its own signature, for a trainer that takes the function; the engine stays for the next round of the same objects"""
    if not KEPT or not (KEPT[0].net is policy and KEPT[0].anchor is anchor and KEPT[0].opt is opt):
        KEPT[:] = [Updater(policy, opt, anchor)]
    return KEPT[0].update(games, traces, temp, rng, epochs=epochs)
