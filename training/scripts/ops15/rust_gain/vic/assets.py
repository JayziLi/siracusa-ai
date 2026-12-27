"""The assets of the 维多利亚 seat (D91): those of the 叙拉古 seat (rust_gain/assets, not touched) with 莫菲丝 as the account has her, her third
skill and her module. The game's slots set the module's level themselves: none for a normal piece, 1 for an elite one of tier 5, 3 of tier 6.

    python assets.py          into results/ops15/rust_gain/assets_vic; about a minute"""
import json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
import prepare
from prepare import AA, ASSETS, OUT, V, digest, env, once, read, save

DEST = OUT/'assets_vic'
WHO, PICK = 'char_4152_morphs', dict(skillIndex=2, uniEquipId='uniequip_002_morphs')


def main():
    for k, h in read(ASSETS/'sha256.json').items():
        assert digest(ASSETS/k) == h, 'stale asset '+k
    if DEST.exists():
        raise SystemExit(f'{DEST} is there already: a new version gets a new folder')
    tmp = DEST.with_name('assets_vic.part')
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(ASSETS, tmp)
    e = dict(env(), ECON_MORPHFEAT='0', OPS15_OPS=str(tmp/'ops.json'), OPS15_AA=AA.as_posix(), SH_DIY=str(tmp/'diy.json'), SH_LOADOUT=str(tmp/'loadout.json'))
    s = (tmp/'gen_diy.mjs').read_text('utf8')
    s = once(s, '    if (seen.has(c.pick.charId)) continue;', f"    if (seen.has(c.pick.charId) || c.pick.charId === '{WHO}' && c.pick.skillIndex !== {PICK['skillIndex']}) continue;")
    s = once(s, 'c.pick = {...c.pick, uniEquipId:null}; c.uniEquipId=null;', f"const mod = c.pick.charId === '{WHO}' ? '{PICK['uniEquipId']}' : null; c.pick = {{...c.pick, uniEquipId:mod}}; c.uniEquipId=mod;")
    (tmp/'gen_diy.mjs').write_text(s, encoding='utf8')
    for cmd in (['gen_diy.mjs', 'diy.json'], ['gen_simdata.mjs', 'simdata.json', '--diy', str(tmp/'diy.json')]):
        subprocess.run(['node', str(tmp/cmd[0]), str(tmp/cmd[1]), '--version', V, *cmd[2:]], env=e, check=True, cwd=tmp)
    # nobody else may have changed, and she in both tiers
    a, b = (read(d/'diy.json') for d in (ASSETS, tmp))
    for t in a['tiers']:
        x, y = ({c['charId']: c for c in z['tiers'][t]['cands']} for z in (a, b))
        assert x.keys() == y.keys() and {k for k in x if x[k] != y[k]} == {WHO}
        assert {k: y[WHO][k] for k in PICK} == PICK
        print('tier', t, 'elite module', y[WHO]['forms'][1]['rec']['module'], 'potential and level', y[WHO]['forms'][1]['cult'])
    a, b = (read(d/'simdata.json') for d in (ASSETS, tmp))
    for k in a:
        if a[k] != b[k]:
            print('simdata', k, 'differs:', len(b[k]), 'entries,', sorted({x.split('|')[2] for x in a[k].keys() ^ b[k].keys()}) if k.startswith('diy') else '')
            assert k in ('diy', 'diyTokens') and all(a[k][x] == b[k][x] for x in a[k].keys() & b[k].keys())
    save(tmp/'sha256.json', {p.name: digest(p) for p in sorted(tmp.iterdir()) if p.is_file() and p.name != 'sha256.json'})
    tmp.rename(DEST)
    print(DEST)


if __name__ == '__main__':
    main()
