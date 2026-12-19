"""Create account-specific v042 assets and frozen, inference-only networks."""
import hashlib, json, os, subprocess, sys
from build import ROOT, HERE, OUT, EXE
sys.path.insert(0,str(HERE.parent))
from ppo import settings, read, digest, FULL, save
AA=ROOT/'downloads/alpha-ark'
SP=ROOT/'v042/Stronghold-Protocol'
ASSETS=OUT/'assets'
REF='rust_gain/preserved/ppo0240.pt'
BASE=190180000
V='act3autochess@V3_1_1'

def guard():
    root=OUT.parent
    if not (root/'stop.txt').exists() or any((root/p).exists() for p in ['day/verdict.json','day/delivery/locked.json','day/locked.json']):
        raise RuntimeError('Requires explicit training pause with no lock or verdict')
    for name,sha in read(OUT/'preserved/sha256.json').items():
        if digest(OUT/'preserved'/name)!=sha:
            raise ValueError('Preserved file changed: '+name)
    if digest(root/'day/state.pt')!=digest(OUT/'preserved/state.pt'):
        raise ValueError('Training checkpoint changed')

def env():
    e=settings()
    for k in list(e):
        # (OPS15_ECO, whether Windows may treat the engine as background work, is the caller's choice: engine/src/host.rs)
        if k.startswith(('OPS15_', 'NODE_OPTIONS')) and k!='OPS15_ECO' or k in ('ECON_POTENTIAL','ECON_CULTIVATE','SH_ENEMY_BUFFS','SH_LIVE_LAYERS','SH_REAL_FIXES','SH_HC_BRANCH','SH_CORE_BIAS','SH_OFFER_LOCK'):
            del e[k]
    # The settings ask for every upstream fix after 0.4.1. v042 is release 0.4.2, which has only some of them: the
    # preset v042 in engine/src/devfix.rs lists each with its source line. SH_COCOON_FIX=timed is the reference's
    # SP_EVADE_TIMED=1. SH_OFFER_LOCK (no shop action while a reward waits) is a rule of the real game's client that the
    # reference does not have.
    e['SH_DEV_FIXES']='v042'
    e['SH_COCOON_FIX']='timed'
    e.update({k:str(v) for k,v in dict(SP_REPO=SP, SH_DATA_DIR=SP/'data/versions/act3autochess-v3_1_1',
        ECON_SH_ENV=EXE,ECON_BAND='band_gain',SH_CORE_GROUP='siracusaShip',OPS12_GOAL='siracusaShip',
        ECON_DIY=1,ECON_DIY_POOL='all',ECON_DIY_TIERS='5,6',SH_DIY=ASSETS/'diy.json',OPS15_PRIOR=ASSETS/'prior.json',OPS15_GAIN=ASSETS/'gain.json',SH_SIMDATA=ASSETS/'simdata.json',SH_LOADOUT=ASSETS/'loadout.json',
        SH_TABLES=ASSETS/'tables.json',SH_DETAIL=1,SH_LITE=1,SH_TOK=0,ECON_EVAL_GREEDY=1).items()})
    return e

def gpu():
    """The networks on the graphics card (engine/src/gpu): the run-time compiler that comes with PyTorch, a folder for what it made."""
    e=dict(OPS15_GPU='1',OPS15_NVRTC=str(ROOT/'.venv/Lib/site-packages/torch/lib/nvrtc64_120_0.dll'),OPS15_GPU_CACHE=str(OUT/'target/gpu'))
    # for trying out: the cycles of the kernels' stages, another text of the kernels
    return {**e,**{k:os.environ[k] for k in ('OPS15_GPU_MARKS','OPS15_GPU_SOURCE') if k in os.environ}}

def once(s,old,new):
    if s.count(old)!=1:raise ValueError('changed generator: '+old)
    return s.replace(old,new)

def account():
    cfg=read(OUT.parent/'day/runtime/env.json')
    assert cfg['level']==20 and cfg['args'][1]=='band_gain'
    raw=cfg['config']
    assert digest(raw['SP_LOADOUT'])==cfg['loadout'] and digest(raw['SP_OPS'])==cfg['ops']
    data=SP/'data/versions/act3autochess-v3_1_1'
    chess=read(data/'chess.json')
    ids={x.get('charId') for x in chess.values()}
    actual={k:dict(potential=v.get('potential',6),cultivate=v.get('cultivate',3))
        for k,v in read(raw['SP_OPS'])['ops'].items() if k in ids}
    assert actual and all(1<=e['potential']<=6 and 0<=e['cultivate']<=3 for e in actual.values())
    load={}
    for k,item in read(raw['SP_LOADOUT']).items():
        assert k in chess
        item={'skill':item} if isinstance(item,int) else item
        load[k]={}
        if item.get('skill'):load[k]['skill']=item['skill']-1
        if item.get('module'):load[k]['module']=item['module']
    save(ASSETS/'ops.json',actual)
    save(ASSETS/'loadout.json',load)
    # v042's default bot brings the first valid skill per operator and no optional module.
    src=AA/'engine/tools/gen_diy.mjs'
    s=once(src.read_text('utf8'),"fileURLToPath(new URL('../../', import.meta.url))","process.env.OPS15_AA + '/'")
    s=once(s,"const ps = m.order[0];","const ps = m.order[0]; ps.ops=Object.freeze(JSON.parse(fs.readFileSync(process.env.OPS15_OPS,'utf8')));")
    s=once(s,"  for (const c of v.cands) {","""  const seen = new Set();
  for (const c of [...v.cands].sort((a,b)=>(a.pick.skillIndex??0)-(b.pick.skillIndex??0))) {
    if (seen.has(c.pick.charId)) continue;
    seen.add(c.pick.charId);
    if(!c.proto) { c.pick = {...c.pick, uniEquipId:null}; c.uniEquipId=null; }""")
    (ASSETS/'gen_diy.mjs').write_text(s,encoding='utf8')
    subprocess.run(['node',str(ASSETS/'gen_diy.mjs'),str(ASSETS/'diy.json'),'--version',V],
                   env=dict(env(),ECON_MORPHFEAT='0',OPS15_OPS=str(ASSETS/'ops.json'),OPS15_AA=AA.as_posix()),check=True,cwd=ASSETS)
    assert all(len(c['f'])==48 for t in read(ASSETS/'diy.json')['tiers'].values() for c in t['cands'])
    for gen in ['tables','simdata']:
        src=AA/f'engine/tools/gen_{gen}.mjs'
        s=once(src.read_text('utf8'),"fileURLToPath(new URL('../../', import.meta.url))","process.env.OPS15_AA + '/'")
        s=once(s,"econPath('loadout.json')","process.env.SH_LOADOUT")
        s=once(s,"if (res && res.ok) ps.loadout", """if (!res?.ok) throw Error(res?.detail || 'loadout rejected');
const account = JSON.parse(fs.readFileSync(process.env.OPS15_OPS,'utf8'));
ps.ops = Object.freeze(account);
ps.loadout""")
        cmd=['node',str(ASSETS/f'gen_{gen}.mjs'),str(ASSETS/(gen+'.json')),'--version',V]
        if gen=='simdata':
            s=once(s,"c.proto || POT == null ? 6 : POT","c.proto ? 6 : (account[k.charId]?.potential ?? 6)")
            cmd+=['--diy',str(ASSETS/'diy.json')]
        (ASSETS/f'gen_{gen}.mjs').write_text(s,encoding='utf8')
        subprocess.run(cmd,env=dict(env(),OPS15_OPS=str(ASSETS/'ops.json'),OPS15_AA=AA.as_posix()),check=True,cwd=ASSETS)
    sim=read(ASSETS/'simdata.json')
    assert sim['loadoutSha']==digest(ASSETS/'loadout.json')
    checked=0
    for k,cv in sim['cultivation'].items():
        ch=chess[k].get('charId')
        if ch in actual and cv is not None:
            a=actual[ch]
            assert cv==[a['potential'],a['cultivate']],(k,cv)
            checked+=1
    assert checked
    print('account',len(actual),'forms',checked,'loadouts',len(load),flush=True)
    save(ASSETS/'inputs.json',dict(ops=cfg['ops'],loadout=cfg['loadout'],forms=checked,operators=len(actual),loadouts=len(load)))

def networks():
    import torch
    import gain_policy as gp
    import arena
    save(ASSETS/'prior.json',dict(params=read(OUT.parent/'day/init.json')['p'],
        family=[arena.SPEC['operators'][i]['id'] for i in sorted(arena.FAMILY)],
        rivals=sorted(set(arena.MAINS)-{gp.MAIN})))
    model=gp.model_for(REF)
    pieces={}
    for k,c in gp.CHESS.items():
        effects=[gp.TRAITS[g]['effectKey'] for g in c.get('garrisonIds',[]) if gp.TRAITS[g]['eventType']=='SERVER_GAIN']
        if not effects:continue
        hot=[14+gp.KINDS.index(c['baseId'])]+[14+len(gp.KINDS)+gp.EFFECTS.index(t) for t in effects]
        pieces[k]=dict(hot=hot,tier=c['tier'],golden=c['isGolden'],bonds=c['bonds'])
    head=model.suzuran
    layers=[dict(w=x.weight.tolist(),b=x.bias.tolist()) for x in (head.encode[0],head.encode[2],head.actor[0],head.actor[2])]
    save(ASSETS/'gain.json',dict(width=gp.WIDTH,pieces=pieces,layers=layers))
    del model.suzuran
    torch.save(model.state_dict(),ASSETS/'econ.pt')
    subprocess.run([sys.executable,'-B','-X','utf8',str(FULL/'attn/export.py'),str(ASSETS/'econ.pt'),str(ASSETS/'econ')],
                   cwd=FULL,env=env(),check=True)
    print('gain policy',len(pieces),gp.WIDTH,flush=True)
if __name__=='__main__':
    guard()
    ASSETS.mkdir(parents=True,exist_ok=True)
    account()
    networks()
    save(ASSETS/'sha256.json',{p.name:digest(p) for p in ASSETS.iterdir() if p.is_file() and p.name!='sha256.json'})
