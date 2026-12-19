"""PPO on v042 trajectories. No teacher actions, no scripted purchase or level schedule."""
from tune import *
import math,shutil,copy
os.environ.pop('CUDA_VISIBLE_DEVICES',None)
from torch.nn import functional as F
def reward(z):
    ok=bool(z['hiddenCore']);main=primary(z)
    # Terminal return. The policy never reads the combat result before choosing.
    return (0.35*min(13,z['rounds'])/13+.35*z['cleared']+.25*(z['hiddenCore'] is not None)
            +.7*ok+.7*main+1.55*(main and ok)+.25*(primary(z,15) and ok)
            +.12*(z['hp'] or 0)/18+.2*ok*max(0,1-(z['hiddenTime'] or 120)/120))
def advantage(games,traces,lam=.988):
    records=[];advs=[];returns=[]
    for z,trace in zip(games,traces):
        r=reward(z)
        assert len(trace)==z['decisions']
        prev=0.;nv=r;ra=[]
        for step in reversed(trace):
            v=step[4]
            prev=nv-v+lam*prev
            ra.append((prev,r))
            nv=v
        for a,b in reversed(ra):advs.append(a);returns.append(b)
        records.extend(trace)
    adv=np.array(advs,dtype='f')
    return records,(adv-adv.mean())/(adv.std()+1e-6),np.array(returns,dtype='f')
def pack(data,ad,ret,ids,device):
    ex=[data[i] for i in ids]
    n=len(ex);u=max(len(e[0][0]) for e in ex);k=max(len(e[0][2]) for e in ex)
    ti=np.zeros((n,u,12),np.int32);tf=np.zeros((n,u,32),'f');tm=np.zeros((n,u),bool)
    ca=np.zeros((n,k,7),np.int64);cd=np.zeros((n,k,92),'f');cm=np.zeros((n,k),bool)
    offset=np.zeros((n,k),'f');actions=np.zeros(n,np.int64);lp=np.zeros(n,'f')
    for i,((ix,fx,c,d),v,a,l,_,_) in enumerate(ex):
        t=len(ix);h=len(c)
        ti[i,:t]=ix;tf[i,:t]=fx;tm[i,:t]=True
        ca[i,:h]=c;cd[i,:h]=d;cm[i,:h]=True
        offset[i,:h]=v;actions[i]=a;lp[i]=l
    ti,tf,tm,c,cd,cm,offset,actions,lp,a,r=(torch.from_numpy(x).to(device,non_blocking=True) for x in (ti,tf,tm,ca,cd,cm,offset,actions,lp,ad[ids],ret[ids]))
    b=dict(ti=ti,tf=tf,tmask=tm,ct=c[:,:,0],cA=c[:,:,1],cB=c[:,:,2],cI=c[:,:,3],cY=c[:,:,4],cp=c[:,:,5:],cd=cd,cmask=cm)
    return b,offset,actions,lp,a,r
def step(net,anchor,opt,mb,temp):
    b,offset,actions,lp,adv,ret=mb
    lg,value=net(b)
    la=F.log_softmax((lg+offset)/temp,1)
    with torch.no_grad():
        ref=F.log_softmax((anchor(b)[0]+offset)/temp,1)
    prob=la.exp()
    diff=la.gather(1,actions[:,None])[:,0]-lp
    ratio=diff.exp()
    pl=-torch.minimum(ratio*adv,ratio.clamp(.84,1.16)*adv).mean()
    vl=F.smooth_l1_loss(value,ret)
    kl=(prob*(la-ref)).sum(1).mean()
    ent=-(prob*la).sum(1).mean()
    loss=pl+.18*vl+.033*kl-.001*ent
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),.65,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        return torch.stack([pl,vl,kl,ent,(ratio-1-diff).mean(),diff.abs().max()]).detach()
def update(policy,anchor,opt,games,traces,temp,rng,epochs=2):
    records,ad,ret=advantage(games,traces)
    policy.train()
    logs=[];n=len(records)
    for ep in range(epochs):
        ix=rng.permutation(n)
        for offset in range(0,n,192):
            ids=ix[offset:offset+192]
            mb=pack(records,ad,ret,ids,'cuda')
            logs.append(step(policy,anchor,opt,mb,temp))
            if len(logs)==1:
                assert logs[0][-1].item()<.025,('sampler mismatch',logs[0].tolist())
        if torch.stack(logs)[:,4].mean().item()>.012:break
    ls=torch.stack(logs)
    assert torch.isfinite(ls).all()
    return dict(steps=n,meanReward=float(ret.mean()),firstError=ls[0,-1].item(),loss=ls.mean(0).tolist())
def batch_train(a,model,p,start,n,temp):
    rows=[];traces=[[] for _ in range(n)]
    for j in range(0,n,a.jobs):
        q=[a.pool.submit(w.game,start+i,model,p,(traces[i],temp)) for i,w in enumerate(a.workers,j) if i<n]
        rows.extend(f.result() for f in q)
    return rows,traces
def write_weights(net,f,opt=None,iteration=None):
    data={'net':{k:v.detach().cpu() for k,v in net.state_dict().items()}}
    if opt is not None:data.update(opt=opt.state_dict(),iteration=iteration)
    tmp=f.with_suffix('.part')
    torch.save(data,tmp);tmp.replace(f)
def read_state(path):
    return torch.load(path,weights_only=True,map_location='cpu')
def build(init,lr,dest):
    assert torch.cuda.is_available()
    anchor=model_for('base').cuda().eval().requires_grad_(False)
    cpu=model_for(init)
    # This is a dedicated model for a single covenant, with a separate unused-input column at initialization.
    if init=='base':
        with torch.no_grad():
            cpu.fproj.weight[:,107].zero_();anchor.fproj.weight[:,107].zero_()
    net=copy.deepcopy(cpu).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=lr,eps=1e-5,weight_decay=.01)
    iteration=0
    if (dest/'state.pt').exists():
        st=read_state(dest/'state.pt');iteration=st['iteration']
        cpu.load_state_dict(st['net']);net.load_state_dict(st['net']);opt.load_state_dict(st['opt'])
    return cpu,net,anchor,opt,iteration
def train_round(a,state,p,seed,n,temp):
    cpu,net,anchor,opt,it=state
    tic=time.monotonic()
    games,traces=batch_train(a,cpu,p,seed,n,temp)
    t=time.monotonic()
    result=update(net,anchor,opt,games,traces,temp,np.random.default_rng(seed))
    cpu.load_state_dict(net.state_dict())
    result.update(train=summary(games),seed=seed,iter=it+1,temp=temp,rollSec=round(t-tic,1),sec=round(time.monotonic()-tic,1))
    return result
if __name__=='__main__':
    dest=OUT/sys.argv[1];dest.mkdir(exist_ok=False)
    with Arena(dest,4,1) as a:
        state=build('base',6e-6,dest)
        r=train_round(a,state,MID,15410001,4,.85)
        print(r,flush=True)
        write_weights(state[1],dest/'state.pt',state[3],1)
        assert build('base',6e-6,dest)[-1]==1
