"""Learn Suzuran targeting and timing together with the OPS15 economy policy."""
import collections
import copy
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn

import online as base
from arena import Arena as BaseArena, Player, MAIN, OUT, ROOT, get, paired, read, digest, resolve, web, summary
from gain_check import config, BRIDGE

ARCHIVE = OUT/'bonus_20261216/day'
WARM = ARCHIVE/'ppo0040.pt'
WARM_SHA = '382ebcfa7da34baf917f259e91823ac467013193df2aab402a3cdd12c820d692'
DATA = ROOT/'v042/Stronghold-Protocol/data/versions/act3autochess-v3_1_1'
CHESS = read(DATA/'chess.json')
TRAITS = read(DATA/'garrisons.json')
EFFECTS = sorted({g['effectKey'] for g in TRAITS.values() if g['eventType']=='SERVER_GAIN'})
KINDS = sorted({c['baseId'] for c in CHESS.values()
                if any(TRAITS[t]['eventType']=='SERVER_GAIN' for t in c.get('garrisonIds',[]))})
WIDTH = 14 + len(KINDS) + len(EFFECTS)


def features(o):
    """A row for each allowed target, then a row for waiting or skipping."""
    n = len(o['targets'])
    x = np.zeros((n+1, WIDTH), np.float32)
    active = set(o['active'])
    x[:, :7] = [o['r']/15, o['phase']=='open', o['level']/5, o['funds']/20,
                o['lp']/20, MAIN in active, o['layers'].get(MAIN,0)/150]
    x[-1, 7] = 1
    for i, t in enumerate(o['targets']):
        c = CHESS[t['id']]
        bonds = c['bonds']
        x[i, 8:14] = [t['field'], c['isGolden'], c['tier']/6, MAIN in bonds,
                       len(active.intersection(bonds))/3,
                       sum(o['layers'].get(k,0) for k in bonds)/300]
        x[i, 14+KINDS.index(c['baseId'])] = 1
        for g in map(TRAITS.get, c['garrisonIds']):
            if g['eventType']=='SERVER_GAIN':
                x[i, 14+len(KINDS)+EFFECTS.index(g['effectKey'])] = 1
    return x


class CommandPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(WIDTH,48), nn.Tanh(), nn.Linear(48,32), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(64,32), nn.Tanh(), nn.Linear(32,1))
        self.value = nn.Linear(32,1)
        # Uniform initial distribution. No operator-specific scores.
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,x,mask):
        h = self.encode(x)
        context = (h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        y = torch.cat((h,context[:,None,:].expand_as(h)),dim=-1)
        logits = self.actor(y).squeeze(-1).masked_fill(~mask,-1e9)
        return logits.log_softmax(1),self.value(context).squeeze(-1)


class GainPlayer(Player):
    band='band_gain'

    def __init__(self,dest,j,env,args,stack):
        self.p = stack.enter_context(subprocess.Popen(args, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stack.enter_context((dest/f'worker{j}.log').open('w',encoding='utf8')),
            bufsize=1<<18))
        stack.callback(self.close)

    @staticmethod
    def command(o,model,trace,rng):
        x = features(o)
        lp, _ = model.suzuran(torch.from_numpy(x)[None],torch.ones((1,len(x)),dtype=torch.bool))
        scores = lp[0].numpy()
        a = int(scores.argmax()) if rng is None else int((scores+rng.gumbel(size=len(x))).argmax())
        who = o['targets'][a]['id'] if a<len(x)-1 else None
        trace.append((x,a,float(scores[a]),o['r'],o['phase'],who))
        return a+1 if who else 0

    @staticmethod
    def validate_commands(z,trace):
        actual=[]
        for r in z['roundLog']:
            assert r['band']=='band_gain'
            if 'pick' not in r:
                assert not r['board'] and r['fielded']==0
            else:assert r['pick'][4]=='greedy' and not r['pick'][5]
            assert sum(e['used'] for e in r['gain'])<=1
            actual.extend((r['r'],e['phase'],e.get('target')) for e in r['gain'])
        assert actual == [entry[3:] for entry in trace]


def model_for(ref):
    model=web.Net()
    model.suzuran=CommandPolicy()
    model.load_state_dict(base.read_state(resolve(ref))['net'], strict=True)
    return model.eval()


class Arena(BaseArena):
    load_model=staticmethod(model_for)

    def start(self):
        dest=self.d
        dest.mkdir(parents=True,exist_ok=True)
        ports=[]
        for j in range(self.servers):
            d=dest/f'gen{j}'
            d.mkdir(exist_ok=True)
            self.stack.enter_context(paired.inference(d))
            ports.append(os.environ['OPS12_PORT'])
        args, env=config(dest,ports[0],demo=True)
        self.workers=[GainPlayer(dest,j,dict(env,OPS12_PORT=ports[j%len(ports)]),args,self.stack)
                      for j in range(self.jobs)]
        for j,w in enumerate(self.workers):
            try:
                assert get(w.p)==0
            except Exception:
                print((dest/f'worker{j}.log').read_text(encoding='utf8')[-1800:])
                raise
        self.pool=self.stack.enter_context(ThreadPoolExecutor(self.jobs))
        self.models=collections.OrderedDict()


def build(init,lr,dest):
    assert init=='base' and digest(WARM)==WARM_SHA
    assert torch.cuda.is_available()
    cpu=web.Net()
    cpu.load_state_dict(base.read_state(WARM)['net'])
    cpu.eval()
    anchor=copy.deepcopy(cpu).cuda().eval().requires_grad_(False)
    cpu.suzuran=CommandPolicy()
    net=copy.deepcopy(cpu).cuda()
    econ=[v for k,v in net.named_parameters() if not k.startswith('suzuran.')]
    opt=torch.optim.AdamW([dict(params=econ,lr=lr),dict(params=net.suzuran.parameters(),lr=.002)],
                          eps=1e-5,weight_decay=.01)
    it=0
    if (dest/'state.pt').exists():
        s=base.read_state(dest/'state.pt')
        it=s['iteration']
        net.load_state_dict(s['net'])
        cpu.load_state_dict(s['net'])
        opt.load_state_dict(s['opt'])
    return cpu.eval(),net,anchor,opt,it


def update_commands(head,opt,games):
    records=[]
    uses=collections.Counter()
    for g in games:
        for x,a,lp,r,phase,who in g.pop('_commands'):
            records.append((x,a,lp,base.reward(g)))
            if who:
                uses[(phase,CHESS[who]['name'])]+=1
    if not records:
        raise RuntimeError('no legal Suzuran decisions in this batch')
    dev=next(head.parameters()).device
    count=len(records)
    longest=max(len(row[0]) for row in records)
    x=np.zeros((count,longest,WIDTH),np.float32)
    mask=np.zeros((count,longest),bool)
    for i,(y,_,_,_) in enumerate(records):
        x[i,:len(y)]=y
        mask[i,:len(y)]=True
    x=torch.as_tensor(x,device=dev)
    mask=torch.as_tensor(mask,device=dev)
    ix=torch.arange(count,device=dev)
    acts=torch.tensor([row[1] for row in records],device=dev)
    old=torch.tensor([row[2] for row in records],device=dev)
    returns=torch.tensor([row[3] for row in records],device=dev,dtype=torch.float32)
    for epoch in range(5):
        lp,value=head(x,mask)
        diff=lp[ix,acts]-old
        if epoch==0:
            mismatch=diff.detach().abs().max().item()
            assert mismatch < .005, mismatch
            adv=returns-value.detach()
            adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        ratio=diff.exp()
        objective=torch.minimum(ratio*adv,ratio.clamp(.84,1.16)*adv).mean()
        loss=-objective+.1*nn.functional.smooth_l1_loss(value,returns)+.006*(lp.exp()*lp).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),.8,error_if_nonfinite=True)
        opt.step()
        if (ratio-1-diff).detach().mean().item()>.012:
            break
    return dict(decisions=count,used=sum(uses.values()),firstError=mismatch,
                targets={f'{k[0]} {k[1]}':v for k,v in uses.most_common()})


def train_round(a,state,p,seed,n,temp):
    cpu,net,anchor,opt,it=state
    start=time.monotonic()
    games,traces=base.batch_train(a,cpu,p,seed,n,temp)
    assert [z['seed'] for z in games]==list(range(seed,seed+n))
    end=time.monotonic()
    result=base.update(net,anchor,opt,games,traces,temp,np.random.default_rng(seed))
    result['gain']=update_commands(net.suzuran,opt,games)
    cpu.load_state_dict(net.state_dict())
    result.update(train=summary(games),seed=seed,iter=it+1,temp=temp,
                  rollSec=round(end-start,1),sec=round(time.monotonic()-start,1))
    result['games']=[dict(seed=z['seed'],off=z['off'],group=z['groups'][z['group']],
                          hidden=z['hiddenCore'],main=base.primary(z),boss=z['boss'],hc=z['hiddenBoss'],
                          cleared=z['cleared'],rounds=z['rounds'],bossShare=z.get('bossShare'),
                          milestones=[[r['r'],r['lp'],r['lvl'],r['endFunds'],
                                       r['bonds'].get(MAIN,[0]*4)[2],base.primary(z,r['r']),
                                       [b[0] for b in r['board']]] for r in z['roundLog']
                                      if r['r'] in (4,7,10,12,14,15)],
                          gain=[[r['r'],e['phase'],e.get('target')] for r in z['roundLog'] for e in r['gain']])
                     for z in games]
    return result
