"""Local v042 level 20 evaluation. Real account, default DIY, natural bans, no discarded starts."""
import sys,os,time,struct,json,hashlib,subprocess,runpy,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts/ops12'))
import paired
from paired import eng,inference
from rust import settings,FULL,MODELS
import torch,numpy as np
OUT=ROOT/'results/ops13'
Net=runpy.run_path(str(FULL/'attn/model.py'))['AttnNet']
VOCAB=FULL.parent/'versions/v3_1_1/full/vocab.json'
CHESS=ROOT/'v042/Stronghold-Protocol/data/versions/act3autochess-v3_1_1/chess.json'
catalog=eng.load(CHESS)
member=np.array([False]+['lethaniaShip' in catalog.get(c,{}).get('bonds',[]) for c in eng.load(VOCAB)['chess']])
assert member.sum()>=6
# AlphaArk SH_CORE_BIAS diagnostic as a tunable, transparent action prior.
prior=np.zeros(16,np.float32)
prior[[1,2,6,9]]=[1.,-1.,0.5,1.]
def test_seeds(n,seed):
    if seed>=0:return list(range(seed,seed+n))
    return random.Random(-seed).sample(range(1200000000,1900000000),n)
def resolve(ref):
    if ref=='base':return MODELS/'econ-v0.3.0.pt'
    if ref=='pilot':return ROOT/'results/ops12/lethA/net_005.pt'
    return OUT/ref/'net.pt'
def policy(ref):
    model=Net()
    model.load_state_dict(torch.load(resolve(ref),map_location='cpu',weights_only=True)['net'])
    return model.eval()
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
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
def put(p,u):p.stdin.write(struct.pack('<I',u));p.stdin.flush()
def get(p):
    s=p.stdout.read(4)
    if len(s)!=4:raise RuntimeError('node ended, check worker log')
    return struct.unpack('<I',s)[0]
class Runner:
    def __init__(self,dest,idx,model,env,args,stack,goal=True,bias=0):
        self.model=model;self.goal=goal;self.bias=bias
        self.p=p=stack.enter_context(subprocess.Popen([eng.gym_client.SP_NODE,str(HERE/'web.mjs'),'--version',
            eng.gym_client.SP_VERSION,'--mode','规程等级20','--envs','1',*args],
            cwd=HERE,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=stack.enter_context((dest/f'worker{idx}.log').open('w',encoding='utf8')),bufsize=1<<18))
        stack.callback(self.close)
    def close(self):
        p=self.p
        if p.poll() is None:
            try:put(p,0);p.wait(timeout=2)
            except (OSError,subprocess.TimeoutExpired):p.kill();p.wait()
    @torch.inference_mode()
    def play(self,seed):
        p=self.p;put(p,seed);steps=0
        while True:
            flag=get(p)
            if flag==2:
                r=json.loads(p.stdout.read(get(p)))
                assert (r['seed'],r['band'],r['focus'],r['decisions'])==(seed,'band_bonus','lethaniaShip',steps)
                assert 'lethaniaShip' in r['groups'][r['group']] and not r['errors'] and r['leaks12'][-1]==r['stats']['leaks']
                return r
            assert flag==1
            n,k,rnd,idx=struct.unpack('<4I',p.stdout.read(16))
            assert 0<n<500 and 1<k<3000 and idx==steps+1
            raw=p.stdout.read(n*152+k*382)
            x=data(raw,n,k,self.goal)
            scores,v=self.model(batch(x))
            if self.bias:
                c=x[2]
                scores[0].add_(torch.from_numpy(prior[c[:,0]] * member[c[:,1]] * self.bias))
            a=int(scores[0].argmax())
            put(p,a);steps+=1
def run(tag,ref,n,seed,jobs=6,servers=2,bias=0):
    assert tag.isidentifier() and n>=jobs>=servers>=1
    dest=OUT/tag;dest.mkdir(parents=True,exist_ok=False)
    model=policy(ref);args,cfg,weights=eng.config(20,'bonus')
    env=dict(settings(),**cfg)
    env.update(OPS13_PLAN=str(dest/'plan.json'),SP_REPO=str(ROOT/'v042/Stronghold-Protocol'),
        OPS13_NET=str(MODELS/'econ-v0.3.0'),ECON_VERSION=eng.gym_client.SP_VERSION)
    seeds=test_seeds(n,seed)
    plan=dict(tag=tag,ref=ref,net=digest(resolve(ref)),n=n,seed=seed,seeds=seeds,bias=bias,jobs=jobs,servers=servers,weights=weights,
        config=cfg,args=args,ops=digest(cfg['SP_OPS']),loadout=digest(cfg['SP_LOADOUT']),level=20)
    eng.write(dest/'plan.json',plan)
    with ExitStack() as stack:
        ports=[]
        for j in range(servers):
            d=dest/f'gen{j}';d.mkdir()
            stack.enter_context(inference(d));ports.append(os.environ['OPS12_PORT'])
        workers=[Runner(dest,j,model,dict(env,OPS12_PORT=ports[j%servers]),args,stack,ref!='base',bias) for j in range(jobs)]
        for j,w in enumerate(workers):
            try:assert get(w.p)==0
            except Exception:
                print((dest/f'worker{j}.log').read_text(encoding='utf8')[-1700:]);raise
        start=time.monotonic()
        results=[]
        with ThreadPoolExecutor(jobs) as t:
            for startidx in range(0,n,jobs):
                q=[t.submit(w.play,seeds[startidx+j]) for j,w in enumerate(workers) if startidx+j<n]
                for f in q:
                    z=f.result()
                    eng.write(dest/f"game_{z['seed']}.json",z)
                    results.append(z)
                eng.log(tag,len(results),sum(z['cleared'] for z in results),sum(bool(z['hiddenCore']) for z in results),
                    'leth',sum(any(a[0]=='lethaniaShip' for a in z['bonds']) for z in results),'elapsed',round(time.monotonic()-start,1))
    for j in range(servers):
        g=eng.load(dest/f'gen{j}/placement.json')
        assert not g['illegal'] and not g['fallback']
    return results
if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))
