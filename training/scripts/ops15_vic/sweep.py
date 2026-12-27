"""Greedy games of several nets with several strengths of the one general leaning, more 维多利亚 (D91): what a policy that never learned the covenant
does with it, and where a teacher can come from.

    python -B -X utf8 scripts/ops15_vic/sweep.py TAG plan.json     {"n":1024,"diy":5,"place":"","lead":"","arms":{"name":{"ref":"vic/base.pt","p":[8]}}}"""
import sys
import kit
import common as c, data, evalr

if __name__ == '__main__':
    why = c.halt() or c.playing()
    if why:
        raise SystemExit('not now: '+why)
    c.polite()
    c.check_seeds()
    tag, plan = sys.argv[1], c.read(c.ROOT/sys.argv[2])
    s = kit.seat_of(plan.get('diy', 5), plan.get('place', ''), plan.get('lead', ''))
    kit.torch.cuda.set_per_process_memory_fraction(.2)
    dll = plan.get('dll') or c.OPS15/kit.ENGINE
    with data.FlatArena(kit.HOME/'eval'/tag/'engine', exe=dll, threads=plan.get('threads', 192), extra=kit.switches(s)) as a:
        evalr.compare(tag, dict(plan, kind='track', seat=vars(s)), a)
