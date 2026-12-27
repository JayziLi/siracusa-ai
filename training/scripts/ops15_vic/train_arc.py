"""train.py with arc.py's return: a branch that is to make 莫菲丝 奥术 (D91).

    python -B -X utf8 scripts/ops15_vic/train_arc.py NAME"""
import importlib.util, sys
import arc
spec = importlib.util.spec_from_file_location('vic_train', arc.kit.ROOT/'scripts/ops15_vic/train.py')      # ops15_scale has a train.py as well
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)

_summary = t.train.summary
t.train.summary = lambda b: dict(_summary(b), her=arc.told(b.z))

if __name__ == '__main__':
    raise SystemExit(t.train.main(sys.argv[1]))
