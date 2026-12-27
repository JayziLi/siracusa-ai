"""The training loop of ops15_scale for 维多利亚 (D91).

    python -B -X utf8 scripts/ops15_vic/train.py NAME      results/ops15/vic/runs/NAME/config.json: the fields of learn.Config, reward: kit.VIC with changes

Ends as the other one does: 0 when the games are played, 75 when it had to make room."""
import importlib.util, sys
import kit

spec = importlib.util.spec_from_file_location('scale_train', kit.ROOT/'scripts/ops15_scale/train.py')
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
assert train.HOME == kit.HOME
train.switches = kit.switches
_summary = train.summary


def summary(b):
    """The usual line with this seat's numbers: percent open at R8 and R14 of the games that came there, the middle of the layers where open, converted, 莫菲丝."""
    v = kit.told(b.z)
    x, y = (v['rounds'].get(k, {}) for k in ('R14', 'R8'))
    return dict(_summary(b), vic=dict(won=v['won'][0], steady=v['steady'][0], whole=v['whole'][0], kept=v['kept'], open8=y.get('open'), open14=x.get('open'), layers=x.get('layers'), members=x.get('members'), worn=x.get('worn'),
                                      turned=x.get('turned'), small=x.get('small'), dealt=v['dealt'], own=v['own'], reached=v['reached']))


train.summary = summary

if __name__ == '__main__':
    raise SystemExit(train.main(sys.argv[1]))
