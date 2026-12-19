"""Put a hand-made preference into the weights: a net that plays, without it, what net + preference plays (D34, step 2).

    python -B -X utf8 scripts/ops15_scale/distill.py NAME plan.json
    plan: {"teacher":"day/ppo0410.pt","p":[…],"temp":0.8,"rounds":24,"games":768,"own":0.75,"lr":2e-4,"epochs":2,"seed0":0}

The first rounds are the teacher's own games; from then on the share `own` of them is played by the student, so that it is
taught on the positions that it gets itself into. In those the preference is passed to the engine a thousand times weaker:
it moves nothing there, and what the engine reports of it times a thousand is what the teacher would have added (the strengths
enter the preference linearly; the two values that do not, its first round and its ramp, are passed unchanged).

The critic learns the games' returns at the same time. The head for 御守之力 is the teacher's and stays as it is."""
import copy, sys, time
import numpy as np
import torch
import common as c
import data, learn, evalr
import gain_policy as gp
import online
from common import HOME, OPS15, read, save, stamp

WEAK = 1e-3
NOT_STRENGTH = (6, 7)           # start, ramp


def weak(p):
    """The preference a thousand times weaker. The preferred levels of the per-round part are no strengths either."""
    q = [x if i in NOT_STRENGTH else x*WEAK for i, x in enumerate(p)]
    if len(p) > 22:             # its strengths are force and tempo alone; the rest are rates and levels
        q[24:] = p[24:]
    return q


def run(name, plan):
    folder = HOME/'distill'/name
    if (folder/'student.pt').exists():
        raise SystemExit('done before: '+str(folder))
    save(folder/'plan.json', dict(plan, teacherSha=c.digest(OPS15/plan['teacher']), started=stamp()))
    torch.backends.cuda.matmul.allow_tf32 = True
    p, tau = plan['p'], plan['temp']
    cpu = gp.model_for(plan['teacher'])
    teacher = copy.deepcopy(cpu).cuda().eval().requires_grad_(False)
    net = copy.deepcopy(cpu).cuda().train()
    econ = [v for k, v in net.named_parameters() if not k.startswith('suzuran.')]
    opt = torch.optim.AdamW(econ, lr=plan['lr'], eps=1e-5, weight_decay=0., fused=True)
    total, mb = plan['rounds']*plan['epochs'], plan.get('mb', 1024)
    rng = np.random.default_rng(plan['seed0']+5)
    rw = learn.Config(init='').reward
    at, log = plan['seed0'], []

    def alive():
        why = c.halt() or c.playing()
        if why:
            raise SystemExit('stopped: '+why)
    with data.FlatArena(folder/'engine') as a:
        for it in range(plan['rounds']):
            t0 = time.monotonic()
            own = it >= plan.get('lead', 4) and rng.random() < plan['own']
            seeds = c.seeds('train', plan['games'], at)
            at += plan['games']
            cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
            b = data.sample(a, cpu, weak(p), seeds, 1., alive=alive) if own else data.sample(a, gp_teacher(plan), p, seeds, plan.get('play', .9), alive=alive)
            bias = b.bias/WEAK if own else b.bias
            want = b.forward(teacher, temp=tau, bias=bias)
            rg = np.array([data.reward(g, rw) for g in b.z])
            ret = torch.as_tensor(rg[b.game], dtype=torch.float32, device=b.dev)
            spread = float(ret.std())
            t1 = time.monotonic()
            logs = []
            for ep in range(plan['epochs']):
                k = (it*plan['epochs']+ep)/total
                for g in opt.param_groups:
                    g['lr'] = plan['lr']*min(1., (k*total+1)/2)*(1-.9*k)
                perm = rng.permutation(b.n)
                pd = torch.from_numpy(perm).to(b.dev)
                for i in range(0, b.n-mb//2, mb):
                    x = perm[i:i+mb]
                    rows, cp, cm = b.rows(pd[i:i+mb], (int(b.tn[x].max()), int(b.kn[x].max())))
                    lg, v = net(rows)
                    la = lg.masked_fill(~cm, -1e9).log_softmax(1)
                    t = want[cp].masked_fill(~cm, -1e9)
                    q = t.exp()
                    kl = (q*(t-la).masked_fill(~cm, 0)).sum(1).mean()
                    vl = ((v-ret[pd[i:i+mb]])/spread).square().mean()
                    opt.zero_grad(set_to_none=True)
                    (kl+plan.get('vf', .1)*vl).backward()
                    torch.nn.utils.clip_grad_norm_(econ, 1.)
                    opt.step()
                    logs.append(torch.stack([kl, vl, (la.argmax(1) == t.argmax(1)).float().mean()]).detach())
            ls = torch.stack(logs)
            if not torch.isfinite(ls).all():
                raise RuntimeError('a loss that is no number')
            n = len(b.z)
            row = dict(round=it+1, own=own, games=at-plan['seed0'], kl=[round(x, 4) for x in (ls[:20, 0].mean().item(), ls[-20:, 0].mean().item())], vl=round(ls[-20:, 1].mean().item(), 3), same=round(ls[-20:, 2].mean().item(), 4),
                       joint=round(100*sum(g['hidden'] and g['main'] for g in b.z)/n, 1), hidden=round(100*sum(g['hidden'] for g in b.z)/n, 1), main=round(100*sum(g['main'] for g in b.z)/n, 1),
                       layers=float(np.median([g['layers'] for g in b.z])), members=float(np.median([g['members'] for g in b.z])), sec=[round(t1-t0, 1), round(time.monotonic()-t1, 1)])
            log.append(row)
            print(row, flush=True)
            save(folder/'log.json', log)
            del b, want, bias, ret
        online.write_weights(net, folder/'student.pt')
        ref = str((folder/'student.pt').relative_to(OPS15)).replace('\\', '/')
        arms = dict(teacher=dict(ref=plan['teacher'], p=p), student=dict(ref=ref, p=[0.]))
        out = evalr.compare('distill_'+name, dict(kind='track', n=plan.get('evalgames', 4096), arms=arms), a)
    save(folder/'result.json', dict(finished=stamp(), student=ref, evaluation=out))


_teacher = {}


def gp_teacher(plan):
    if plan['teacher'] not in _teacher:
        _teacher[plan['teacher']] = gp.model_for(plan['teacher'])
    return _teacher[plan['teacher']]


if __name__ == '__main__':
    why = c.halt() or c.playing()
    if why:
        raise SystemExit('not now: '+why)
    c.polite()
    c.check_seeds()
    run(sys.argv[1], read(c.ROOT/sys.argv[2]))
