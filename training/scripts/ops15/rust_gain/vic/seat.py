"""The 维多利亚 seat (D91) for the Python side of OPS15, which is written for 叙拉古: import this before anything else of ops15.
Main covenant victoriaShip, strategy 变形者集群 (band_damaztic, no command), the assets of assets.py, 莫菲丝 as the only 自选."""
import inspect, os, shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
MAIN, BAND, MORPHS = 'victoriaShip', 'band_damaztic', 'char_4152_morphs'
assert not {'arena', 'gain_policy', 'rust_env', 'roll'} & sys.modules.keys(), 'import seat first'
import native, ppo
native.MAIN = ppo.MAIN = MAIN


def table():
    vocab = ppo.read(ppo.FULL.parent/'versions/v3_1_1/full/vocab.json')
    c = ppo.read(ppo.ROOT/'v042/Stronghold-Protocol/data/versions/act3autochess-v3_1_1/chess.json')
    assert [vocab['types'][i] for i in (1, 2, 6, 9)] == ['BUY', 'SELL', 'FIELD', 'OFFER'] and vocab['bonds'][2] == MAIN
    if os.environ.get('VIC_BIAS_ON') == 'diy':        # compare.py --on diy
        return [0]+[int('_diy' in k) for k in vocab['chess']]
    return [0]+[int(MAIN in c.get(k, {}).get('bonds', [])) for k in vocab['chess']]


ppo.table = table
import prepare
prepare.ASSETS = ASSETS = prepare.OUT/'assets_vic'
import arena
import gain_policy as gp
import rust_env
assert arena.MAIN == gp.MAIN == MAIN and rust_env.ASSETS == ASSETS
# the goal mark on the covenant's token (tokens.rs OPS12_GOAL): the JavaScript side's is written into Player.game
_src = inspect.cleandoc('\n'+inspect.getsource(arena.Player.game))
assert _src.count('ti[:,1]==6') == 1
_ns = {}
exec(_src.replace('ti[:,1]==6', 'ti[:,1]==3'), vars(arena), _ns)
gp.GainPlayer.game, gp.GainPlayer.band = _ns['game'], BAND


def extra(diy=MORPHS+':5', **k):
    """the engine's switches of this seat"""
    return dict(ECON_BAND=BAND, OPS12_GOAL=MAIN, SH_CORE_GROUP=MAIN, OPS15_MAIN=MAIN, OPS15_DIY=diy, **k)


def check(z, seed, steps=None, commands=None):
    assert (z['seed'], z['band'], z['focus']) == (seed, BAND, MAIN) and (steps is None or z['decisions'] == steps)
    assert MAIN in z['groups'][z['group']] and not z['errors'] and not z['stuck'] and not commands
    assert z['leaks12'][-1] == z['stats']['leaks'] and len(z['roundLog']) == len(z['leaks12'])


rust_env.check = check


def config(folder, port, demo=False):
    """gain_check.config for this seat"""
    cfg = ppo.read(ppo.OUT/'bonus_20261216/day/runtime/env.json')
    assert cfg['level'] == 20 and cfg['args'][:4] == ['--bands', 'band_bonus', '--focus', 'siracusaShip']
    assert ppo.digest(cfg['config']['SP_OPS']) == cfg['ops'] and ppo.digest(cfg['config']['SP_LOADOUT']) == cfg['loadout']
    cfg['args'][1], cfg['args'][3] = BAND, MAIN
    cfg['weights']['main'] = {k: {MAIN: 1.0} for k in cfg['weights']['main']}
    plan = folder/'env.json'
    ppo.save(plan, cfg)
    env = dict(ppo.settings(), **cfg['config'])
    env.update(OPS13_PLAN=str(plan), SP_REPO=str(ppo.ROOT/'v042/Stronghold-Protocol'), ECON_VERSION='act3autochess@V3_1_1', OPS14_DEMO=str(int(demo)),
               OPS13_NET='disabled', OPS15_MAIN=MAIN, OPS12_PORT=str(port))
    return [shutil.which('node'), str(HERE/'bridge.mjs'), '--version', env['ECON_VERSION'], '--mode', '规程等级20', '--envs', '1', *cfg['args']], env


def base_net():
    """the general model (econ-v0.3.0) in the form of the OPS15 nets: the command's layers are there and never asked"""
    f = ppo.OUT/'vic/base.pt'
    if not f.exists():
        import torch
        f.parent.mkdir(exist_ok=True)
        n = gp.web.Net()
        n.load_state_dict(torch.load(arena.web.resolve('base'), map_location='cpu', weights_only=True)['net'])
        torch.manual_seed(0)
        n.suzuran = gp.CommandPolicy()
        torch.save(dict(net=n.state_dict()), f)
    return 'vic/base.pt'
