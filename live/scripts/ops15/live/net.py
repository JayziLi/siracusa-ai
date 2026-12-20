"""The network of the buying decisions (AlphaArk's AttnNet) with the head for 铃兰's command, and what goes into both."""
import json
import runpy

import numpy as np
import torch
from torch import nn

from upstream import ROOT, aa

MAIN = "siracusaShip"
DATA = ROOT / "v042/Stronghold-Protocol/data/versions/act3autochess-v3_1_1"
read = lambda p: json.loads(p.read_text(encoding="utf8"))
Net = runpy.run_path(str(aa / "training/econ/full/attn/model.py"))["AttnNet"]
CHESS = read(DATA/'chess.json')
TRAITS = read(DATA/'garrisons.json')
EFFECTS = sorted({g['effectKey'] for g in TRAITS.values() if g['eventType']=='SERVER_GAIN'})
KINDS = sorted({c['baseId'] for c in CHESS.values()
                if any(TRAITS[t]['eventType']=='SERVER_GAIN' for t in c.get('garrisonIds',[]))})
WIDTH = 14 + len(KINDS) + len(EFFECTS)


def data(raw,n,k,goal=True):
    ti=np.frombuffer(raw,dtype='<i2',count=n*12).reshape(n,12)
    tf=np.frombuffer(raw,dtype='<f4',count=n*32,offset=n*24).reshape(n,32).astype(np.float16).astype(np.float32)
    if goal:
        tf[(ti[:,0]==3)&(ti[:,1]==10),11]=1.
    ca=np.frombuffer(raw,dtype='<i2',count=k*7,offset=n*152).reshape(k,7).astype(np.int64)
    cd=np.frombuffer(raw,dtype='<f4',count=k*92,offset=n*152+k*14).reshape(k,92).astype(np.float16).astype(np.float32)
    return ti.astype(np.int64),tf,ca,cd


def batch(x):
    i,f,c,d=(torch.from_numpy(a).unsqueeze(0) for a in x)
    return dict(ti=i,tf=f,tmask=torch.ones(i.shape[:2],dtype=torch.bool),
        ct=c[:,:,0],cA=c[:,:,1],cB=c[:,:,2],cI=c[:,:,3],cY=c[:,:,4],cp=c[:,:,5:],cd=d,
        cmask=torch.ones(c.shape[:2],dtype=torch.bool))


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
