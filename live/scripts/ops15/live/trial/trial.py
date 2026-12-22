"""Whole games of the live player against the make-believe client (client.py). No MuMu, no graphics card, no account.

    trial.py NAME [--games 20] [--workers 4] [--trouble none|real|hard] [--first 1]      plays (games already in NAME are kept) and reports
    trial.py read NAME                                                                    only reports

A game passes when it is played to its end without one stop, every fight begins with exactly the board that was planned, and the client has
been asked for nothing that was not decided. A stop is counted and the player is started again, as the user had to do by hand."""
import argparse
import collections
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time as real_time
import traceback
from unittest.mock import Mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import client as k                                                                                                         # noqa: E402
import memory_play                                                                                                         # noqa: E402
from offline import quiet, serve, shared                                                                                                   # noqa: E402

OUT = k.rt.RUN / "trial"
NOTES = "布阵✗", "顶替", "反复放不上", "屏蔽该动作", "两次都没有生效", "没有完成", "重看局面", "误判放行", "解围", "原来算反了", "没有证实", "没有做成", "没有结果", "出错，自动重来", "等你处理", "重新定位内存", "召唤物✗", "未生效"


def modules():
    """everything of the live player that looks at the clock"""
    import agent, live_agent, mem_state, mumu_io, summons, fast, hands                                                      # noqa: E401
    return [agent, live_agent, memory_play, mem_state, mumu_io, summons, fast, hands]


class Bench:
    """one process: a model, a layout bridge and a match process for all its games"""
    def __init__(self, folder):
        import agent as a
        self.a, folder = a, folder / f"run_{os.getpid()}"
        self.folder = folder
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        a.configure()
        a.live.STATE_FILE = str(folder / "live_state.json")
        a.live.ALERTS_FILE, a.live.LOG_DIR = str(folder / "alerts.jsonl"), str(folder / "logs")
        a.live.save_debug = lambda *q, **w: ""
        a.live.DecisionAuditor = lambda **q: Mock(run_dir=str(folder))
        a.summons.RecordingDecoder.folder = None
        mcat = k.mem_state.MemCatalogue()
        k.mem_state.MemCatalogue = lambda: mcat
        self.time = k.Time(None)
        for m in modules():
            m.time = self.time
        for m in modules():
            if hasattr(m, "RUN"):
                m.RUN = folder

    def player(self, client):
        """a fresh process of the live player"""
        a = self.a
        k.mem_state.MemStateSync = lambda log_fn=print, **q: k.Mem(client, log_fn)
        self.bridge._active_counters, self.bridge.last_front, self.bridge.game = {}, None, None
        c = a.Controller(k.Dev(client), k.Vis(client), self.bridge, self.cat, a.Focus(str(a.FOCUS), 20), a.Ops15Policy(self.hello, self.ask))
        c.predict_fight = lambda *q, **w: None
        c.foresees = not os.environ.get("TRIAL_BLIND")
        return c

    def watch(self, client, me, n):
        """The user: does what the player asks for, after some time. And nothing may be done on the server that was not being aimed at."""
        last = [None, 0]

        def did(q):
            aim = me().hands.aim or {}
            same = aim.get("do") == q["do"] and all(aim.get(x) == q.get(x) for x in ("idx", "item") if x in q) and ("uid" not in q or q["uid"] == aim.get("uid") or aim.get("summon"))
            if not same:
                client.strays.append(dict(round=client.view["round"], t=round(client.clock.t - 1000, 1), did=q, aim=aim))
            elif q["do"] in ("buy", "offer", "refresh", "level", "freeze", "command"):
                last[:] = [aim, last[1] + 1 if last[0] is aim else 1]
                if last[1] > 1:
                    client.strays.append(dict(round=client.view["round"], t=round(client.clock.t - 1000, 1), did=q, aim="done twice"))
        client.on_do = did

        def help():
            m = me()
            if m._held and client.clock.t - m._held_at > 20 and not client.dead:
                n["the user had to help: " + m._held[:40]] += 1
                client.remembers = True
                client.dialog, client.broken = False, True
                client.resync()
            client.clock.at(10, help)
        client.clock.at(10, help)

    def game(self, seed, trouble, opening):
        a, x = self.a, k.Trouble(**trouble)
        client = k.Client(self.world, seed, x, opening=opening)
        self.time.c, client.clock.limit, client.tell = client.clock, 1000. + 2 * 3600, lambda q: a.live.log(q)
        with contextlib.suppress(FileNotFoundError):
            os.remove(a.live.STATE_FILE)
        stops, wrong, n, t0, prep, cost = [], [], collections.Counter(), real_time.time(), [], collections.defaultdict(list)
        bad = [0, False]
        call, ask = self.raw_call, self.raw_ask

        def slow_call(req, *q, **w):
            client.clock.advance(.35 if req.get("cmd") == "layout" else .012)
            t = real_time.perf_counter()
            if req["cmd"] == "layout" and not w.get("peek") and bad[0] != client.view["round"]:
                bad[:] = [client.view["round"], client.p("no_layout")]
            if client.p("bridge") or req["cmd"] == "layout" and bad[1]:
                n["the bridge failed at " + req["cmd"]] += 1
                raise RuntimeError("AlphaArk 摆位未通过校验 (on purpose)")
            r = call(req, *q, **w)
            cost[req["cmd"]].append(real_time.perf_counter() - t)
            return r

        def slow_ask(req):
            client.clock.advance(.010)
            if client.p("model"):
                raise RuntimeError("模型进程已退出 (on purpose)")
            return ask(req)
        self.bridge.call, self.ask = slow_call, slow_ask
        me = self.player(client)
        self.watch(client, lambda: me, n)

        def start(by, view):
            n["fights"] += 1
            prep.append((view["round"], client.clock.t - client.round_at, client.touches))
            if by != "agent":
                n["fights begun by the human"] += 1
                return
            want = dict((me._plan or {}).get("want") or {})
            have = {u["uid"]: (u["row"] + 7, u["col"], k.DIRS[u["facing"]]) for u in view["units"] if u["on"]}
            shown = {u["uid"]: (u["row"] + 7, u["col"], k.DIRS[u["facing"]]) for u in client.seen["units"] if u["on"]}
            if want != have and want == shown and client.log[-1][2] == "human":        # somebody's finger in the very second of the start: memory did not show it yet
                n["a human moved something as the fight began"] += 1
            elif want != have:
                wrong.append(dict(round=view["round"], want={u: c for u, c in want.items() if have.get(u) != c}, have={u: c for u, c in have.items() if want.get(u) != c}))
        client.on_start = start
        why, res = None, None
        try:
            for _ in range(60):
                try:
                    res = me.play_match()
                except memory_play.Restart as e:
                    if "模型进程已退出 (on purpose)" in str(e):                  # what the console is there for
                        n["the model died, the console began a new process"] += 1
                    else:
                        stops.append((client.seen and client.seen["round"], "new process: " + str(e)[:200]))
                except a.StopRequested as e:
                    stops.append((client.seen and client.seen["round"], "stop: " + str(e)[:200]))
                except k.Killed:
                    n["killed"] += 1
                    client.dead, client.held, client.facing, client.finger = False, None, client.facing, None
                    client.quiet = True
                    self.wait(client)
                    client.quiet = False
                except (OSError, RuntimeError, AssertionError, KeyError, IndexError, TypeError, AttributeError, ValueError) as e:
                    stops.append((client.seen and client.seen["round"], "error: " + repr(e)[:200] + traceback.format_exc()[-700:]))
                else:
                    if res in ("win", "lose"):
                        break
                    stops.append((client.seen and client.seen["round"], f"play_match gave {res!r}"))
                client.clock.advance(5)
                client.finger = client.held = None
                me = self.player(client)
            else:
                why = "60 stops"
        except k.Endless as e:
            why = str(e)
        except Exception as e:                         # the trial itself
            why = repr(e)[:300] + traceback.format_exc()[-1500:]
        n.update(client.count)
        over = client.over
        if over is None:                               # the match process stands in the middle of a game
            self.world.close()
            self.world = k.World()
        n["touches"], n["wrong answers of the eyes"] = client.touches, getattr(client, "lied", 0)
        return dict(seed=seed, cost={x: [len(q), round(1000 * sum(q) / len(q))] for x, q in cost.items()}, did=[(r, q) for _, r, by, q, ok in client.log if ok and by == "agent"], strays=client.strays, whole=why is None, why=why, result=res, over=over, stops=stops, wrong=wrong, count=dict(n), prep=[(r, round(t, 1), q) for r, t, q in prep],
                    minutes=round((client.clock.t - 1000) / 60, 1), sec=round(real_time.time() - t0, 1))

    def wait(self, client):
        """the player is away; the human may play on alone"""
        client.clock.advance(client.u(5, 20))
        if not client.p("human_rounds"):
            return
        for _ in range(client.rng.choice((1, 1, 2, 3))):
            t = client.clock.t + 120
            while client.clock.t < t and client.screen not in ("prep", "draft", "result") or client.broken:
                if client.dialog:
                    client.resync()
                client.clock.advance(.5)
            if client.screen == "draft":
                client.sel = None
                client.tap(480, 520)
                client.tap(500, 731)
                client.clock.advance(5)
            if client.screen != "prep":
                continue
            client.facing = client.held = client.inspect = None
            client.asks = False
            for _ in range(4):
                client.quiet = False
                client.human(client.view["round"])
                client.clock.advance(1)
                client.quiet = True
            client.go("human")
            client.count["rounds played by the human alone"] = client.count.get("rounds played by the human alone", 0) + 1
            client.clock.advance(3)

    def run(self, seeds, trouble, opening):
        a = self.a
        quiet()
        self.world = k.World()
        with shared() as (hello, ask):
            bridge = a.Layout(str(a.REPO), focus_file=str(a.FOCUS))
            self.hello, self.raw_ask, self.bridge, self.raw_call = hello, ask, bridge, bridge.call
            self.cat = a.pb.Catalog(bridge.call({"cmd": "catalog"}))
            try:
                for s in seeds:
                    with open(self.folder.parent / f"log_{s}.txt", "w", encoding="utf8") as h:
                        book = open(self.folder / "logs/live.log", "w", encoding="utf8")

                        def log(*q):
                            for f in (h, book):
                                print(f"[{self.time.c.t - 1000:7.1f}]" if self.time.c else "", *q, file=f, flush=True)
                        a.live.log = log
                        t = trouble[s] if s in trouble else trouble
                        r = self.game(s, t, opening)
                        if t.get("lies"):
                            r["lies"] = t["lies"]
                        book.close()
                    (self.folder.parent / f"game_{s}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf8")
                    print(s, *r.get("lies", ()), r["result"] if r["whole"] else "NOT WHOLE " + str(r["why"])[:200], f"round {r['over'] and r['over']['round']}", f"stops {len(r['stops'])}", f"wrong boards {len(r['wrong'])}", f"strays {len(r['strays'])}",
                          f"{r['minutes']} min of game in {r['sec']} s", flush=True)
            finally:
                self.world.close()
                bridge.close()


SLOW = 300                  # s


def report(name):
    rs = [json.loads(f.read_text(encoding="utf8")) for f in sorted((OUT / name).glob("game_*.json"))]
    n, why = collections.Counter(), collections.Counter()
    for r in rs:
        n.update(r["count"])
        for _, w in r["stops"]:
            why["".join(" " if c.isdigit() else c for c in w[:90])] += 1
    print(f"{len(rs)} games: {sum(r['whole'] for r in rs)} played to the end, {sum(not r['stops'] and r['whole'] for r in rs)} of them without a stop; "
          f"{sum(len(r['stops']) for r in rs)} stops; {sum(len(r['wrong']) for r in rs)} of {n['fights']} fights with a board that was not the plan; {sum(len(r['strays']) for r in rs)} things done that were not meant; won {sum(r['result'] == 'win' for r in rs)}")
    for r in rs:
        if not r["whole"]:
            print("  NOT WHOLE", r["seed"], str(r["why"])[:400])
        for w in r["wrong"][:2]:
            print("  WRONG BOARD", r["seed"], json.dumps(w, ensure_ascii=False)[:300])
        for w in r["strays"][:2]:
            print("  NOT MEANT", r["seed"], json.dumps(w, ensure_ascii=False)[:300])
    notes, own = collections.Counter(), collections.Counter()
    for r in rs:
        text = (OUT / name / f"log_{r['seed']}.txt").read_text(encoding="utf8")
        own.update(x[:160] for x in re.findall(r"出错，自动重来 \d+\] (.*)", text) if "on purpose" not in x and "capture failed" not in x)
        for q in NOTES:
            notes[q] += text.count(q)
    print("  in the logs: " + ", ".join(f"{a} {b}" for a, b in notes.items() if b))
    for w, q in own.most_common(8):
        print(f"  !!! ERROR OF THE PLAYER ITSELF {q:4d} x {w}")          # the main loop outlives it, so nothing else shows it (12-20: one in every fight, and all games "whole")
    for w, q in why.most_common(25):
        print(f"  {q:4d} x {w}")
    p = sorted(t for r in rs for _, t, _ in r["prep"])
    if p:
        print(f"  a prep takes {sum(p) / len(p):.1f} s on average, the longest {p[-1]:.0f} s; touches a game {n['touches'] / len(rs):.0f}")
    print("  " + ", ".join(f"{a} {b}" for a, b in sorted(n.items())))
    slow = [(round(t), r["seed"], rnd) for r in rs for rnd, t, _ in r["prep"] if t > SLOW]
    for t, seed, rnd in sorted(slow, reverse=True):
        print(f"  !!! A PREP OF {t} s: seed {seed}, round {rnd}")                # as good as stuck, although the game is "whole" (12-21: 2082 s)
    return not own and not slow and all(r["whole"] for r in rs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("second", nargs="?")
    p.add_argument("--games", type=int, help="20, or as many as a sweep needs")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--trouble", default="real", help="none, real, hard, eyes (real, and one eye in twelve is wrong for a round), or a json object on top of real")
    p.add_argument("--sweep", action="store_true", help="one game for every one of client.LIES, each wrong for the whole game")
    p.add_argument("--pairs", action="store_true", help="every two of client.LIES at once, another two in every round")
    p.add_argument("--light", action="store_true", help="without the layout model, when memory is short: the hands are what is tried here")
    p.add_argument("--seeds")
    o = p.parse_args()
    if o.name == "read":
        report(o.second)
        raise SystemExit
    folder = OUT / o.name
    folder.mkdir(parents=True, exist_ok=True)
    if o.seeds:
        t = dict(k.Trouble.REAL, **json.loads(o.trouble)) if o.trouble.startswith("{") else dict(k.Trouble.REAL, eyes=.08) if o.trouble == "eyes" else getattr(k.Trouble, o.trouble.upper())
        each = {o.first + i: dict(t, lies=(q,), dialog=.006 if q == "dialog=0" else t["dialog"], bar_blind=0. if q == "bar=-1" else t["bar_blind"], confirm=.5 if q[:4] == "asks" else t["confirm"])
                for i, q in enumerate(k.LIES)} if o.sweep else {}
        t = dict(t, pairs=int(o.pairs), bar_blind=0. if o.pairs else t["bar_blind"])
        Bench(folder).run([int(x) for x in o.seeds.split(",")], each or t, bool(t["opening"]))
        raise SystemExit
    o.games = o.games or (len(k.LIES) if o.sweep else -(-len(k.PAIRS) // 15) if o.pairs else 20)
    if o.light:                                     # 3 GB less: three servers of the layout model are not started
        os.environ["OPS15_PLACES"] = "{}"
        k.rt.START = 9.
    todo = [s for s in range(o.first, o.first + o.games) if not (folder / f"game_{s}.json").exists()]
    import agent
    k.rt.enough()
    with agent.models() as (hello, ask), serve(hello, ask):
        bad = k.rt.look_after(lambda i: subprocess.Popen([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), o.name, "--trouble", o.trouble, "--first", str(o.first), *(["--sweep"] if o.sweep else []), *(["--pairs"] if o.pairs else []),
                                                          "--seeds", ",".join(map(str, todo[i::o.workers]))]), min(o.workers, len(todo)))
    for q in folder.glob("run_*"):                  # the working files of the processes; what is worth reading is in log_ and game_
        shutil.rmtree(q, ignore_errors=True)
    raise SystemExit(not report(o.name) or any(bad))
