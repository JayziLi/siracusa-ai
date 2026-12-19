"""Value networks of their own (D34). As `shadow` they only ride along with a training run: every round each one first says
what it expects of games it has not seen, which is logged, and then learns from them. The policy never sees them.

The return is learned as a distribution (cross-entropy against a narrow bell over bins), which copes better than a squared
error with returns that come in heaps: lost to the leader, lost to the core, won."""
import copy, math
import numpy as np
import torch
from torch import nn
from arena import web

LO, HI, BINS = -.5, 6., 66


class Critic(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, ffn=1024, warm=None):
        super().__init__()
        # the policy net's own class, for its token embeddings and encoder (its candidate half stays unused); `warm`: a copy of that net
        self.net = copy.deepcopy(warm) if warm is not None else web.Net(d=d, layers=layers, heads=heads, ffn=ffn)
        self.head = nn.Sequential(nn.Linear(6*self.net.d+1, 512), nn.GELU(), nn.Linear(512, BINS))
        nn.init.zeros_(self.head[-1].weight)
        self.register_buffer('mid', torch.linspace(LO, HI, BINS+1)[:-1]+(HI-LO)/BINS/2, persistent=False)

    def forward(self, ti, tf, mask):
        h, ty = self.net.encode(ti, tf, mask)
        pool = [h[:, 0]]
        for t in range(5):
            m = ((ty == t) & mask).to(h.dtype)
            pool.append((h*m[..., None]).sum(1)/m.sum(1, keepdim=True).clamp(min=1))
        n = ((ty == 1) & mask).sum(1, keepdim=True).to(h.dtype)/10
        return self.head(torch.cat([*pool, n], 1))

    def value(self, logits):
        return (logits.softmax(1)*self.mid).sum(1)

    def target(self, y, width=.75):
        edge = torch.linspace(LO, HI, BINS+1, device=y.device)
        s = width*(HI-LO)/BINS*math.sqrt(2)
        c = torch.erf((edge[None]-y[:, None].clamp(LO+.05, HI-.05))/s)
        p = (c[:, 1:]-c[:, :-1])/2
        return p/p.sum(1, keepdim=True)


def tokens(b, ids, u):
    """Padded tokens only: a critic has no use for the candidates."""
    n = b.tnd[ids]
    at = torch.arange(u, device=b.dev)
    m = at < n[:, None]
    p = torch.where(m, b.to[ids][:, None]+at, 0)
    return b.ti[p].masked_fill_(~m[..., None], 0).int(), b.tf[p].masked_fill_(~m[..., None], 0).float(), m


class Shadow:
    """One critic with its optimizer."""
    def __init__(self, name, net, lr, mb=1024, share=1., dev='cuda'):
        self.name, self.net, self.mb, self.share = name, net.to(dev), mb, share
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, eps=1e-6, weight_decay=.01, fused=True)
        self.lr, self.steps = lr, 0

    def order(self, b, rng, share=1.):
        ids = rng.permutation(b.n)[:int(b.n*share)]
        for i in range(0, len(ids), self.mb):
            x = ids[i:i+self.mb]
            yield torch.from_numpy(x).to(b.dev), int(b.tn[x].max())

    @torch.no_grad()
    def expect(self, b, size=4096):
        self.net.eval()
        out = torch.empty(b.n, device=b.dev)
        ids = np.argsort(b.tn, kind='stable')
        for i in range(0, b.n, size):
            x = ids[i:i+size]
            j = torch.from_numpy(x).to(b.dev)
            out[j] = self.net.value(self.net(*tokens(b, j, int(b.tn[x].max()))))
        self.net.train()
        return out.cpu().numpy()

    def learn(self, b, ret, rng):
        y = torch.as_tensor(ret, dtype=torch.float32, device=b.dev)
        logs = []
        for j, u in self.order(b, rng, self.share):
            self.steps += 1
            for g in self.opt.param_groups:
                g['lr'] = self.lr*min(1., self.steps/200)
            lg = self.net(*tokens(b, j, u))
            loss = -(self.net.target(y[j])*lg.log_softmax(1)).sum(1).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
            self.opt.step()
            logs.append(loss.detach())
        return torch.stack(logs).mean().item()


PHASES = ((1, 15), (1, 5), (6, 10), (11, 14), (15, 15))


def explained(b, value, ret):
    """1 − Var(return − value) / Var(return), all rounds and by phase."""
    out = []
    for lo, hi in PHASES:
        m = (b.rnd >= lo) & (b.rnd <= hi)
        out.append(round(1-float(np.var(ret[m]-value[m])/(np.var(ret[m])+1e-9)), 3) if m.any() else None)
    return out


class Riders:
    """The shadows of a run; a failure of theirs is logged and ends them, never the run."""
    def __init__(self, spec, policy):
        self.all = [Shadow(k, Critic(warm=policy) if v.get('warm') else Critic(**{x: v[x] for x in ('d', 'layers', 'heads', 'ffn') if x in v}), v['lr'], share=v.get('share', 1.)) for k, v in spec.items()]

    def round(self, b, ret, rng):
        out = {}
        for s in self.all:
            out[s.name] = dict(explained=explained(b, s.expect(b), ret), loss=round(s.learn(b, ret, rng), 4))
        return out
