"""v042 rollout with learned economy and a soft, state-dependent goal preference."""
from roll import *
from ppo import read,save,digest,table
import struct,numpy as np,threading,collections
from play import put
MEMBER=np.array(table(),dtype=np.float32)
COV=[set(v['covenants']) for v in SPEC['operators']]
RIVALS={i for i,x in enumerate(SPEC['covenants']) if x['id'] in MAINS and x['id']!=MAIN}
# buy, hold, field, bench, duplicate, spare, start, ramp, late, competition, slots, upgrade
INIT=[9.,12.,13.,5.,1.,1.,6.,5.,10.,6.,3.,0.]
def mentor_prior(o,s,p,rnd,owned,board):
    """Soft scores from round-wise deployment rates in training demonstrations."""
    if len(p)<=22:return
    assert len(p)==24+15*11 and 1<=rnd<=15
    force,tempo=p[22:24]
    start=24+(rnd-1)*11
    preferred=p[start]
    weights=dict(zip(sorted(FAMILY),p[start+1:start+11]))
    elite={u[0] for u in o['units'] if u[1]}
    for j,(k,i,_) in enumerate(o['acts']):
        if k==3 and round(o['g'][3]*6)<preferred:
            s[j]+=tempo
        if k not in (0,1,5,11,12):continue
        a=o['shop'][i] if k==0 else o['offer'][i] if k==5 else o['units'][i][0]
        w=force*weights.get(a,0.)
        if k in (0,5) and a not in elite:
            s[j]+=w*(1 if not owned[a] else .48 if owned[a]==2 else .22)
        elif k==11 and not board[a]:s[j]+=.82*w
        elif k==1 and owned[a]==1:s[j]-=.67*w
        elif k==12 and board[a]==1:s[j]-=.37*w

def preference(o,s,p):
    rnd=round(o['g'][0]*15)
    us=o['units'];board=collections.Counter(x[0] for x in us if x[6])
    owned=collections.Counter(x[0] for x in us)
    if len(p)>22:mentor_prior(o,s,p,rnd,owned,board)
    field=FAMILY & board.keys();have=FAMILY & owned.keys()
    b,h,f,free,dup,spare,start,ramp,late,rival,opening,upgrade=p[:12]
    strength=min(1,max(0,(rnd-start+1)/max(1,ramp)))
    if not strength:return int(np.argmax(s))
    # Value new distinct members more when the covenant is still incomplete.
    need=len(field)<3;short=len(have)<3
    pressure=max(0,(rnd-11)/3)*late
    counts=collections.Counter(k for a in board for k in COV[a] if k in RIVALS)
    threat={i for i,v in counts.items() if v>=2 and o['cov'][i][1]>=o['cov'][SIR][1]}
    competing={i for i in threat if counts[i]>=3 and o['cov'][i][1]>o['cov'][SIR][1]}
    # Limit bench pressure to prevent repeated swaps within a turn.
    full=sum(board.values())>=8+round(o['g'][5])
    reserve=field!=have and need and full
    elite={x[0] for x in us if x[1]}
    for j,(k,i,_) in enumerate(o['acts']):
        if k==3:
            s[j]+=upgrade*strength
            continue
        if k not in (0,1,5,11,12):continue
        a=o['shop'][i] if k==0 else o['offer'][i] if k==5 else us[i][0]
        w=0.
        if a in FAMILY:
            unit=p[12+sorted(FAMILY).index(a)] if len(p)>12 else 0.
            if k in (0,5):
                if a not in owned:w=(b+pressure+unit if short else spare+unit)
                elif a not in elite:w=dup+.33*unit
            elif k==11 and a not in field:
                w=f+pressure+unit if need else spare+unit
            elif k in (1,12):
                if (k==1 and owned[a]==1 and len(have)<=3) or (us[i][6] and board[a]==1 and len(field)<=3):
                    w=-(h+pressure+unit)
        elif k in (1,12) and us[i][6]:
            if reserve:w+=free+pressure*.4 if k==12 else opening
            if competing.intersection(COV[a]) and board[a]==1:w+=rival*(1 if k==12 else .76)
        elif k==11 and a not in board and threat.intersection(COV[a]):w-=rival
        elif k in (0,5) and a not in owned and threat.intersection(COV[a]):w-=.32*rival
        if a in FAMILY and k in (0,5,11) and a not in board and threat.intersection(COV[a]):w-=rival*.48
        s[j]+=strength*w
    return int(np.argmax(s))
def resolve(ref):
    return web.resolve('base') if ref=='base' else OUT/ref
def model_for(ref):
    net=web.Net()
    net.load_state_dict(torch.load(resolve(ref),map_location='cpu',weights_only=True)['net'])
    return net.eval()
class Player(Seat):
    band='band_bonus'
    @torch.inference_mode()
    def game(self,seed,model,p,train=None):
        proc=self.p;put(proc,seed);steps=0
        commands=[]
        if train is not None:
            traces,temp=train
            rng=np.random.default_rng(seed+1000000007)
            command_rng=np.random.default_rng(seed+2000000011)
        while True:
            flag=get(proc)
            if flag==4 and self.band=='band_gain':
                info=json.loads(proc.stdout.read(get(proc)))
                index=self.command(info,model,commands,command_rng if train is not None else None)
                put(proc,index)
                continue
            if flag==2:
                z=json.loads(proc.stdout.read(get(proc)))
                assert (z['seed'],z['band'],z['focus'],z['decisions'])==(seed,self.band,MAIN,steps)
                assert MAIN in z['groups'][z['group']] and not z['errors'] and not z['stuck']
                assert z['leaks12'][-1]==z['stats']['leaks'] and len(z['roundLog'])==len(z['leaks12'])
                if self.band=='band_gain':
                    self.validate_commands(z,commands)
                    if train is not None:z['_commands']=commands
                return z
            if flag!=3:raise RuntimeError((flag,seed,steps))
            raw=proc.stdout.read(get(proc))
            assert get(proc)==1
            n,k,rnd,idx=struct.unpack('<4I',proc.stdout.read(16))
            assert 0<n<500 and 1<k<3000 and idx==steps+1
            x=web.data(proc.stdout.read(n*152+k*382),n,k,False)
            ti,tf,c,_=x
            tf[(ti[:,0]==3)&(ti[:,1]==6),11]=1.
            logits,value=model(web.batch(x))
            scores=logits[0].numpy().copy()
            if len(p)==1:
                scores+=web.prior[c[:,0]]*MEMBER[c[:,1]]*p[0]
                a=int(np.argmax(scores))
            else:a=preference(json.loads(raw),scores,p)
            if train is not None:
                lp=(scores-scores.max())/temp
                lp-=np.log(np.exp(lp).sum())
                a=int((lp+rng.gumbel(size=k)).argmax())
                traces.append((x,scores-logits[0].numpy(),a,float(lp[a]),float(value[0]),rnd))
            put(proc,a);steps+=1
class Arena:
    load_model=staticmethod(model_for)
    def __init__(self,folder,workers=10,servers=3):
        self.d=folder;self.jobs=workers;self.servers=servers
    def __enter__(self):
        self.stack=ExitStack()
        try:
            self.start()
            return self
        except BaseException:
            self.stack.close()
            raise
    def start(self):
        dest=self.d;stack=self.stack;dest.mkdir(parents=True,exist_ok=True)
        args,_,w=config('bonus');_,cfg,_=eng.config(20,'bonus')
        cfg['SP_RHYTHM']=''
        env=dict(settings(),**cfg)
        env.update(OPS13_PLAN=str(dest/'env.json'),SP_REPO=str(ROOT/'v042/Stronghold-Protocol'),OPS14_DEMO='1',
            OPS13_NET='disabled',ECON_VERSION=eng.gym_client.SP_VERSION,OPS15_MAIN=MAIN)
        save(dest/'env.json',dict(weights=w,config=cfg,args=args,ops=digest(cfg['SP_OPS']),loadout=digest(cfg['SP_LOADOUT']),
            level=20,code=digest(__file__),bridge=digest(ROOT/'scripts/ops14/bridge.mjs')))
        ports=[]
        for j in range(self.servers):
            d=dest/f'gen{j}';d.mkdir(exist_ok=True)
            stack.enter_context(paired.inference(d));ports.append(os.environ['OPS12_PORT'])
        self.workers=[Player(dest,j,dict(env,OPS12_PORT=ports[j%self.servers]),args,stack,None,False,0) for j in range(self.jobs)]
        for j,w in enumerate(self.workers):
            try:assert get(w.p)==0
            except Exception:
                print((dest/f'worker{j}.log').read_text(encoding='utf8')[-1500:]);raise
        self.pool=stack.enter_context(ThreadPoolExecutor(self.jobs))
        self.models=collections.OrderedDict()
    def __exit__(self,ty,exc,tb):
        self.stack.close()
        if not ty:
            for j in range(self.servers):
                r=read(self.d/f'gen{j}/placement.json')
                assert not r['illegal'] and not r['fallback']
    def batch(self,tasks):
        assert 0<len(tasks)<=self.jobs
        q=[]
        for w,(seed,ref,p) in zip(self.workers,tasks):
            if ref not in self.models:
                self.models[ref]=self.load_model(ref)
                if len(self.models)>6:self.models.popitem(last=False)
            q.append(self.pool.submit(w.game,seed,self.models[ref],p))
        return [f.result() for f in q]
    def evaluate(self,folder,ref,p,seeds):
        folder.mkdir(exist_ok=True,parents=True)
        spec=dict(ref=ref,net=digest(resolve(ref)),params=p,seeds=seeds)
        if (folder/'plan.json').exists():assert read(folder/'plan.json')==spec
        else:save(folder/'plan.json',spec)
        rows=[]
        for j in range(0,len(seeds),self.jobs):
            m=seeds[j:j+self.jobs]
            missing=[s for s in m if not (folder/f'game_{s}.json').exists()]
            if missing:
                for z in self.batch([(i,ref,p) for i in missing]):save(folder/f"game_{z['seed']}.json",z)
            rows.extend(read(folder/f'game_{s}.json') for s in m)
            print(folder.name,summary(rows),flush=True)
        assert [z['seed'] for z in rows]==seeds
        result=summary(rows);save(folder/'metrics.json',result)
        return result
def summary(rows):
    return dict(metrics(rows),both=sum(bool(z['hiddenCore']) and primary(z) and primary(z,15) for z in rows),
        active=sum(any(x['r']==14 and x['bonds'].get(MAIN,[0]*4)[3] for x in z['roundLog']) for z in rows))
if __name__=='__main__':
    tag,ref,n,seed,jobs=sys.argv[1:6]
    assert tag.isidentifier()
    dest=OUT/tag;dest.mkdir(exist_ok=False)
    with Arena(dest,int(jobs)) as a:
        a.evaluate(dest,ref,json.loads(sys.argv[6]) if len(sys.argv)>6 else INIT,list(range(int(seed),int(seed)+int(n))))
