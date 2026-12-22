"""A make-believe game client. The live player sees what it would see in MuMu: pictures, and the memory that mumu_bridge would decode. It
answers to touches by where they land and when, on a clock of its own (a 30 minute game passes in seconds). Behind it the real rules run a
whole match (world.mjs: v042). And it goes wrong on purpose: Trouble lists what the real client has done to us, and worse.

What is NOT here: whether the marks are recognised in real pictures (looks.py does that with the recordings)."""
import heapq
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time as real_time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import runtime as rt                                                                                                       # noqa: E402
import mem_state                                                                                                           # noqa: E402
import mumu_io                                                                                                             # noqa: E402
from fixed_ui import FixedUI, SyncTimeout                                                                                  # noqa: E402
from offline import load                                                                                                    # noqa: E402
from vision import (BENCH_SLOTS, CARD_X_ALL, DRAG_CX, DRAG_PITCH, DRAG_ROW_Y, FREEZE_BTN, GOLD_BOX, ITEM_ROW, LP_BOX, NORM_P, NORM_Y,    # noqa: E402
                    READY_BTN, REFRESH_BTN, ROUND_BOX)

DIRS = ("UP", "RIGHT", "DOWN", "LEFT")
UPX = {4: 580, 5: 336, 6: 94}


class Killed(BaseException):
    """the player's process is gone; nothing in the player can catch it"""


class Endless(BaseException):
    pass


# ------------------------------------------------------------------------------------------------ time
class Clock:
    def __init__(self):
        self.t, self.q, self.n, self.limit, self.zero = 1000.0, [], 0, float("inf"), real_time.time()

    def at(self, dt, f):
        self.n += 1
        heapq.heappush(self.q, (self.t + max(0.0, dt), self.n, f))

    def advance(self, dt):
        end = self.t + max(0.0, dt)
        while self.q and self.q[0][0] <= end:
            t, _, f = heapq.heappop(self.q)
            self.t = max(self.t, t)
            f()
        self.t = end
        if self.t > self.limit:
            raise Endless("the game does not come to an end")


class Time:
    """in the place of the module time"""
    def __init__(self, clock):
        self.c = clock
        self.localtime, self.strftime, self.gmtime = real_time.localtime, real_time.strftime, real_time.gmtime

    def time(self):
        return self.c.zero + self.c.t - 1000.0

    def perf_counter(self):
        return self.c.t

    monotonic = perf_counter

    def sleep(self, s):
        self.c.advance(s)


# ------------------------------------------------------------------------------------------------ the match
class World:
    def __init__(self):
        skills, ops = rt.training_account()
        env = dict(os.environ, **rt.bridge_env({}, rt.model_config()), WORLD_KIT=json.dumps(dict(skills=skills, ops=ops)))
        self.p = subprocess.Popen(["node", "--no-warnings", str(HERE / "world.mjs")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                  encoding="utf8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | 0x40)

    def ask(self, q):
        self.p.stdin.write(json.dumps(q) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("world.mjs has ended")
        return json.loads(line)

    def close(self):
        self.p.kill()
        self.p.wait()


# ------------------------------------------------------------------------------------------------ what goes wrong
# What the player's eyes can get wrong, and how: 0 the thing is there and is not recognised, 1 it is seen where it is not. -1: the other side.
# Left out is what nothing but the picture can tell: the pages before the first round, and that the page with the result has come.
LIES = {"shop=0": 1., "shop=1": 1., "down=0": 1., "down=1": 1., "holding=0": 1., "holding=1": 1., "panel=0": 1., "panel=1": 1., "ring=0": 1., "ring=1": 1., "busy=0": 1., "busy=1": 1.,
        "asks=0": 1., "asks=1": 1., "draft=0": 1., "draft=1": 1., "cancel=0": 1., "cancel=1": 1., "pick=0": 1., "pick=1": 1., "gold=0": 1., "gold=1": 1., "round=0": 1., "round=1": 1.,
        "bar=0": 1., "bar=-1": 1., "dialog=0": 1., "dialog=1": .001, "result=1": .003, "relogin=1": .003}


CANCEL = {9: (-237, -228), 10: (-228, -217), 11: (-220, -207), 12: (-196, -195)}          # 点击取消, from the tile: measured on eight real pictures (row 10 in between)
PAIRS = [(a, b) for i, a in enumerate(LIES) for b in list(LIES)[i + 1:] if a.split("=")[0] != b.split("=")[0]]


class Trouble(SimpleNamespace):
    """every number is a probability, per touch or per occasion. eyes: that one of LIES holds for a round; lies: those that hold for the whole game"""
    NONE = dict(lies=(), pairs=0, eyes=0., relink=0., lost=0., no_pick=0., swipe_lost=0., beside=0., late=0., dialog=0., collapse=0., draws_back=0., memory=0., forgets=0., half=0., confirm=0.,
                noisy_slot=0., gold_blind=0., inspect=0., shot=0., human=0., kill=0., human_rounds=0., no_swap=0., ring_blind=0., bar_blind=0., opening=0., bridge=0., no_layout=0., model=0.)
    REAL = dict(NONE, relink=.04, lost=.01, no_pick=.02, swipe_lost=.02, beside=.005, late=.02, dialog=.001, collapse=.005, memory=.001, forgets=.7, half=.2, confirm=.1,
                noisy_slot=.3, gold_blind=.02, inspect=.01, ring_blind=.05, bar_blind=.3)
    HARD = dict(NONE, relink=.08, lost=.05, no_pick=.08, swipe_lost=.08, beside=.04, late=.10, dialog=.004, collapse=.02, draws_back=.02, memory=.003, forgets=.8, half=.3, confirm=.3,
                noisy_slot=.5, gold_blind=.06, inspect=.03, shot=.0002, human=.5, kill=.25, human_rounds=.3, no_swap=.5, ring_blind=.1, bar_blind=.3, opening=1., bridge=.0005, no_layout=.01, model=.0002)


class Frame(np.ndarray):
    s = None


def _base(v):
    a = np.zeros((1080, 1920, 3), np.uint8)
    a[560:630, 600:1320] = v
    return a


BASES = [_base(0), _base(90)]
LIT = np.zeros((1080, 1920, 3), np.uint8)          # the chosen group on the briefing: cyan
LIT[..., 1] = 200


class Client:
    def __init__(self, world, seed, trouble, opening=False):
        self.world, self.rng, self.x, self.clock = world, random.Random(seed), trouble, Clock()
        self.seed, self.swap, self.usual = seed, self.rng.random() >= trouble.no_swap, (trouble.dialog, trouble.confirm)
        self.screen, self.view, self.seen, self.phase, self.version, self.epoch = "loading", None, None, 0, 0, 0
        self.shop_at, self.gold_at, self.collapsed, self.dialog, self.asks, self.inspect = 0., 0., False, False, False, False
        self.held = self.facing = self.finger = self.chosen = self.sel = self.armed = None
        self.draft, self.over, self.busy, self.broken = None, None, 0., False
        self.log, self.strays, self.count, self.boards, self.reg = [], [], {}, [], []
        self.side = self.rng.choice((1, 1, 1, -1))
        self.eye, self.lies = random.Random(seed * 7919 + 1), {}
        self._eyes()
        self.on_start = None                        # called with (origin, view) when a fight begins
        self.round_at = 0.
        self.quiet = False                          # no human, no kill: while the harness itself is at work
        if opening:
            self.screen, self.stage = "solo", 0
            self.group = self.rng.randrange(2)
        else:
            self._begin()

    # ---- small things
    def n(self, what):
        self.count[what] = self.count.get(what, 0) + 1
        if self.tell and what[:4] != "did ":
            self.tell(f"    ({what})")

    def p(self, what):
        return self.rng.random() < getattr(self.x, what)

    def u(self, a, b):
        return self.rng.uniform(a, b)

    # ---- the match goes on
    def _begin(self):
        self._next(self.world.ask({"run": self.seed}), 2.0)

    def _next(self, x, dt):
        """the next thing the match wants, dt seconds from now"""
        def show():
            self.held = self.facing = self.inspect = self.picked = None
            self.asks = self.collapsed = False
            self.sel = self.armed = None
            self.going = False
            if x["at"] == "done":
                self.over, self.screen = x, "result"
                return
            self.view = self.seen = x["view"]
            self.version += 1
            self.round_at = self.clock.t
            if x["at"] == "draft":
                self.draft, self.phase, self.screen = x, 2, "draft"
                self.firm = self.u(.35, 1.2)
            else:
                self.draft, self.phase, self.screen = None, 3, "prep"
                self.shop_at = self.clock.t + self.u(.4, .9)
                self.collapsed = self.p("collapse")
                if self.p("relink"):                        # the fight is over, and the memory of the match lies somewhere else (R15 of 12-20)
                    self.n("memory lost between two rounds")
                    self.broken_memory = True
                self._plan_round()
        self.clock.at(dt, show)

    def _eyes(self):
        """what the eyes get wrong from now on, until the next round: always, or every second or tenth time"""
        self.lies, always = {}, self.x.lies
        if self.x.pairs:                            # every round of every game another two of them at once
            r = self.view["round"] if self.view else 1
            always = PAIRS[((self.seed - 1) * 15 + r - 1) % len(PAIRS)]
            if self.tell:
                self.tell(f"    (R{r}: the eyes are wrong about {' and '.join(always)})")
            self.x.dialog, self.x.confirm = .006 if "dialog=0" in always else self.usual[0], .5 if any(q[:4] == "asks" for q in always) else self.usual[1]
        for q in (*always, *(k for k in LIES if self.eye.random() < self.x.eyes)):
            q, _, p = q.partition("@")
            what, value = q.split("=")
            self.lies[what] = int(value), float(p or (LIES[q] if q in always else LIES[q] * self.eye.choice((1., 1., .5, .1))))

    def _plan_round(self):
        """what will happen in this prep besides the player"""
        self._eyes()
        r = self.view["round"]
        if self.p("human") and self.rng.random() < .35:
            for _ in range(self.rng.choice((1, 1, 2, 4))):
                self.clock.at(self.u(1, 25), lambda: self.human(r))
        if self.p("human") and self.rng.random() < .08:
            self.clock.at(self.u(2, 25), lambda: self._prep(r) and self.go("human"))
        if self.p("kill") and self.rng.random() < .25:
            self.clock.at(self.u(.5, 25), self._kill)

    def _prep(self, r):
        return not self.quiet and self.screen == "prep" and self.view["round"] == r and not self.dialog and not self.broken and not self.going and self.phase == 3

    def _kill(self):
        self.dead = True

    dead, tell = False, None

    def human(self, r):
        """somebody else's finger: any legal thing"""
        if not self._prep(r) or self.held or self.facing:
            return
        v, do = self.view, self.rng.choice(("sell", "move", "move", "bench", "buy", "refresh", "collapse", "freeze", "turn"))
        on, off = [u for u in v["units"] if u["on"]], [u for u in v["units"] if not u["on"]]
        q = None
        if do == "sell" and off:
            q = dict(do="sell", uid=self.rng.choice(off)["uid"])
        elif do in ("move", "turn") and on:
            u = self.rng.choice(on)
            c = self.rng.choice(list(v["spots"])) if do == "move" else f"{u['row'] + 7},{u['col']}"
            q = dict(do="move", uid=u["uid"], to=dict(area="board", row=int(c.split(",")[0]), col=int(c.split(",")[1])), dir=self.rng.choice(DIRS))
        elif do == "bench" and on:
            q = dict(do="move", uid=self.rng.choice(on)["uid"], to=dict(area="hand", idx=self.rng.randrange(10)))
        elif do == "buy" and not v["offers"]:
            c = [s["i"] for s in v["shop"] if not s.get("sold") and s["price"] <= v["funds"]]
            q = dict(do="buy", idx=self.rng.choice(c)) if c else None
        elif do == "refresh" and v["funds"] > 3 and not v["offers"]:
            q = dict(do="refresh")
        elif do == "freeze" and not v["offers"]:
            q = dict(do="freeze")
        elif do == "collapse":
            self.collapsed = not self.collapsed
            self.n("human collapse")
        if q:
            self.n("human " + do)
            self.send(q, "human")

    # ---- to the server and back
    def send(self, q, by="agent"):
        """An action of the player or of the human. The rules answer at once, the client shows it later."""
        if self.going:                                             # the fight has begun on the server
            return
        if self.p("dialog") and by == "agent":                     # TIME_OUT: the action has been done or not, nobody knows
            self.n("TIME_OUT")
            if self.rng.random() < .5:
                r = self.world.ask(q)
                self.note(q, by, r["ok"])
                self.view = r["view"]
            self.clock.at(self.u(1., 3.), self._dialog)
            self.broken = True
            return
        if self.broken:
            return
        r = self.world.ask(q)
        self.note(q, by, r["ok"])
        if not r["ok"]:
            self.n(f"refused {q['do']} {r['why']}")
            return
        self.view = v = r["view"]
        dt = self.u(1.5, 3.0) if self.p("late") else self.u(.2, .8)
        self.busy = max(self.busy, self.clock.t + dt)

        def arrive():
            if self.broken or self.screen != "prep":
                return
            if self.seen["offers"] != v["offers"]:
                self.shop_at = max(self.shop_at, self.clock.t + .3)
            if self.seen["funds"] != v["funds"]:
                self.gold_at = self.clock.t + .25
            stood = {u["uid"] for u in self.seen["units"] if not u["on"] and u["slot"] < 0}
            self.seen = v
            if any(u["uid"] in stood and u["slot"] >= 0 and not u["on"] for u in v["units"]):      # a place has got free: seated a moment later (12-19)
                self.n("seated late")
                self.seen = part = dict(v, units=[dict(u, slot=-1) if u["uid"] in stood and not u["on"] else u for u in v["units"]])

                def sit():
                    if self.seen is part:
                        self.seen = v
                        self.version += 1
                self.clock.at(self.u(.3, .6), sit)
            self.version += 1
            if q["do"] in ("buy", "offer", "equip"):       # whatever is grasped in the next moment is not picked up (recording of 12-19)
                self.deaf = self.clock.t + self.u(.10, .25)
            if q["do"] not in ("refresh", "level", "freeze"):       # nor do the buttons answer, now and then (the next recording)
                self.numb = self.clock.t + self.u(.02, .30)
            if dt > .6:                                    # it has shown 正在提交反馈至神经…… in the meantime
                self.veil = self.clock.t + self.u(.10, .28)
        self.clock.at(self.busy - self.clock.t, arrive)

    def note(self, q, by, ok):
        self.log.append((round(self.clock.t, 1), self.view["round"] if self.view else 0, by, q, ok))
        if by == "agent" and ok:
            self.n("did " + q["do"])
            if self.on_do:
                self.on_do(q)

    on_do = None

    def _dialog(self):
        if self.screen in ("prep", "draft", "battle"):
            self.dialog = True
            self.held = self.facing = self.finger = None
        else:
            self.broken = False

    def resync(self):
        """the button of the TIME_OUT dialog: the client loads the match again, on a new connection"""
        self.dialog, back, self.screen = False, self.screen, "loading"
        self.epoch += 1

        def up():
            self.broken, self.seen, self.screen = False, self.view, back
            self.version += 1
            self.inspect = self.collapsed = False
            self.sel = self.armed = self.picked = None
            self.shop_at = self.clock.t + self.u(.4, .9)
        self.clock.at(self.u(1.5, 5.), up)

    def go(self, by="agent"):
        """the fight begins"""
        if self.phase != 3 or self.broken or self.going:
            return
        if self.on_start:
            self.on_start(by, self.view)
        self.asks, self.going = False, True
        x = self.world.ask({"do": "ready"})

        def fight():
            self.phase, self.screen = 4, "battle"
            self.held = self.facing = self.inspect = None
            self.version += 1
        dt = self.u(.2, .8)
        self.clock.at(dt, fight)
        self._next(x, dt + self.u(8., 25.))

    # ---- pictures
    def shop(self):
        if self.screen != "prep":
            return None
        if self.held or self.facing:
            return "away"
        if self.collapsed or self.going:                # the shop goes down as soon as 准备就绪 is taken
            return "down"
        if self.picked is not None and self.clock.t - self.picked > .08:           # an operator of the bench is selected, with 出售 over its head
            return "down"
        return "open" if self.clock.t >= self.shop_at else "moving"

    def cams(self):
        k = 56. * self.side if self.view and self.view["round"] >= 14 else 0.
        return k, k * .48

    def picture(self):
        if self.dead:
            raise Killed
        if self.p("shot"):
            self.n("no picture")
            raise RuntimeError("MuMu IPC capture failed (ret=1, 0x0)")
        shop, v, h = self.shop(), self.seen, self.held
        if shop == "open" and self.p("draws_back") and self.rng.random() < .02:
            self.collapsed, shop = True, "down"
            self.n("shop drew back")
        s = SimpleNamespace(
            kind=self.screen, shop=shop, dialog=self.dialog, asks=self.asks and not self.dialog, side=self.side, round=v and v["round"], lp=v and v["lp"],
            looks_down=shop == "down" or shop == "moving" and self.shop_at - self.clock.t < .2,
            holding=bool(self.facing or h and h["kind"] in ("unit", "token") and self.clock.t >= h["shown"]),
            item=bool(h and h["kind"] == "item" and self.clock.t >= h["shown"]),
            facing=self.facing and self.facing["cancel"], inspect=bool(self.inspect or self.screen == "prep" and (self.sel is not None or self.clock.t < self.panel_till)), sel=self.sel, win=bool(self.over and self.over["win"]),
            done=bool(self.over and self.over["round"] >= 15),
            gold=None if not v or shop != "open" or self.clock.t < self.gold_at or self.p("gold_blind") else v["funds"],
            ring=bool(v and v["command"] and shop in ("open", "down", "moving")) and not self.p("ring_blind"),
            bar=self.side if v and v["round"] >= 14 and not self.p("bar_blind") else None, cam=self.cams(),
            busy=self.clock.t < self.veil, green=self.green(), cards=self.row(), stage=self.stage, group=self.group, lit=self.lit)
        base = BASES[self.rng.randrange(2) if self.p("noisy_slot") else 0]
        if s.kind == "briefing" and s.lit is not None:
            base = LIT
        f = base.view(Frame)
        f.s = s
        return f

    def row(self):
        """slot -> is there a card"""
        v = self.seen
        if not v:
            return {}
        src = v["offers"][0]["slots"] if v["offers"] else v["shop"]
        return {s["i"]: not s.get("sold") for s in src}

    def green(self):
        h = self.held
        if not h or h["kind"] not in ("unit", "token") or self.clock.t < h["t"] + .2:
            return []
        return [self.drag_xy(*c) for c in self.cells_for(h)]

    # ---- where things are on the screen
    def drag_xy(self, r, c):
        return DRAG_CX[r] + (c - 5) * DRAG_PITCH[r] + self.cams()[1], DRAG_ROW_Y[r]

    def cell_at(self, x, y, zoomed):
        k = self.cams()[1 if zoomed else 0]
        best = None
        for r in (9, 10, 11, 12):
            y0, x0, p = (DRAG_ROW_Y[r], DRAG_CX[r] + k, DRAG_PITCH[r]) if zoomed else (NORM_Y[r] - 10, 960 + k - .5 * NORM_P[r], NORM_P[r])
            c = round((x - x0) / p) + 5
            dy = abs(y - y0)
            if dy < 46 and 1 <= c <= 11 and (best is None or dy < best[0]):
                best = dy, (r, c)
        return best and best[1]

    def slot_at(self, x, y, zoomed):
        k = self.cams()[1 if zoomed else 0]
        if zoomed:
            s = 9 - 5 - round((x - 960 - k) / 150)
            return s if y > 800 and 0 <= s < 10 and abs(960 + (4 - s) * 150 + k - x) < 70 and not (x > 1680 and y > 790) else None
        if not 648 <= y <= 752:
            return None
        s = round((BENCH_SLOTS[0][0] + k - x) / 117)
        return s if 0 <= s < 10 and abs(BENCH_SLOTS[s][0] + k - x) < 52 else None

    def who(self, x, y, zoomed=False):
        """the operator under a point: from what the client shows now"""
        s, c = self.slot_at(x, y, zoomed), self.cell_at(x, y, zoomed)
        for u in self.seen["units"]:
            if s is not None and not u["on"] and u["slot"] == s or s is None and c and u["on"] and (u["row"] + 7, u["col"]) == c:
                return dict(kind="unit", uid=u["uid"], u=u)
        for t in self.seen["tokens"]:
            if s is not None and not t["on"] and t["slot"] == s or s is None and c and t["on"] and (t["row"] + 7, t["col"]) == c:
                return dict(kind="token", uid=t["uid"], u=t)
        return None

    def cells_for(self, h):
        """the tiles that light up for what is held"""
        v, u = self.seen, h["u"]
        taken = {(q["row"] + 7, q["col"]): q for q in v["units"] + v["tokens"] if q["on"]}
        full = not u["on"] and h["kind"] == "unit" and sum(q["on"] for q in v["units"]) >= v["cap"]
        out = []
        for k, cls in v["spots"].items():
            c = tuple(map(int, k.split(",")))
            if not (cls == "melee" or u.get("place") != "melee"):
                continue
            q = taken.get(c)
            if q is None and full:
                continue
            if q is not None and q["uid"] != u["uid"]:
                if not self.swap or h["kind"] != "unit" or "owner" in q or not u["on"]:
                    continue
                if not (v["spots"].get(f"{u['row'] + 7},{u['col']}") == "melee" or q.get("place") != "melee"):
                    continue
            out.append(c)
        return out

    # ---- touches
    def down(self, x, y):
        if self.finger:
            self.up()
        self.finger = dict(x0=x, y0=y, x=x, y=y, t=self.clock.t, lost=self.p("lost"), far=0.)
        if self.finger["lost"]:
            self.n("touch lost")
        elif self.picked is not None:                   # this touch only ends the selection
            self.picked, self.shop_at = None, self.clock.t + self.u(.3, .45)
            self.finger.update(deaf=True, ended=True)
        elif self.clock.t < max(self.deaf, self.numb, self.veil):
            self.finger["deaf"] = True
            self.finger["numb"] = self.clock.t < max(self.numb, self.veil)

    def move(self, x, y):
        f = self.finger
        if not f:
            return
        f["x"], f["y"] = x, y
        f["far"] = max(f["far"], abs(x - f["x0"]) + abs(y - f["y0"]))
        if f["lost"] or f.get("picked") or f["far"] < 25 or self.dialog or self.facing or self.inspect or self.screen != "prep" or self.asks:
            return
        f["picked"] = True
        if f.get("deaf") and (f["t"] < max(self.deaf, self.veil) or f.get("ended")):
            return self.n("grasped too early")
        if self.shop() != "open":
            return
        x0, y0, k = f["x0"], f["y0"], self.cams()[0]
        if abs(x0 - 1840) < 70 and abs(y0 - 341) < 85:
            self.held = dict(kind="command", t=self.clock.t, shown=self.clock.t) if self.seen["command"] else None
            return
        slot = next((i for i, (ix, iy) in enumerate(ITEM_ROW[:5]) if abs(ix + k - x0) < 50 and abs(iy - y0) < 42), None)
        item = next((q for q in self.seen["items"] if q["slot"] == slot), None) if slot is not None else None
        hit = dict(kind="item", uid=item["uid"], id=item["id"]) if item else self.who(x0, y0)
        if not hit:
            self.n(f"grasped nothing")
            return
        if self.p("no_pick"):
            self.n("not picked up")
            if hit["kind"] == "unit" and self.rng.random() < .5:
                self.inspect = True
            return
        self.held = dict(hit, t=self.clock.t, shown=self.clock.t + self.u(.05, .15), steady=self.clock.t + self.u(.24, .31))

    def up(self):
        f, self.finger = self.finger, None
        if not f or f["lost"] or self.screen == "loading":
            return
        h, self.held = self.held, None
        if h:
            self.drop(h, f)
        elif self.facing:
            self.turn(f)
        elif f.get("deaf") and f["far"] < 25 and not f.get("numb") and not f.get("ended"):
            self.tap(f["x"], f["y"])
        elif f.get("numb") and f["far"] < 25 and f["y"] > 640:
            self.n("tapped too early")
        elif f.get("deaf"):                             # nothing was picked up: down and up over one operator of the bench is a click on it
            over = lambda x, y: 560 <= y <= 790 and self.screen == "prep" and self.who(x, min(740, max(690, y)))
            a, b = over(f["x0"], f["y0"]), over(f["x"], f["y"])
            if a and b and a["uid"] == b["uid"]:
                self.picked = self.clock.t
                self.n("selected an operator of the bench")
        elif f["far"] < 25:
            self.tap(f["x"], f["y"])

    def drop(self, h, f):
        x, y, v = f["x"], f["y"], self.seen
        self.shop_at = self.clock.t + self.u(.35, .5)
        if h["kind"] == "command":
            self.shop_at = self.clock.t
            q = self.who(x, y)
            if q and q["kind"] == "unit" and v["command"]:
                self.send(dict(do="command", uid=q["uid"]))
            return
        if self.clock.t < h["steady"]:                     # the camera still moves: it lands beside
            self.n("dropped before the camera stood still")
            x += self.rng.choice((-1, 1)) * self.u(40, 160)
        if h["kind"] == "item":
            q = self.who(x, y, True)
            if q and q["kind"] == "unit" and not self.p("swipe_lost"):
                self.send(dict(do="equip", item=h["uid"], uid=q["uid"]))
            return
        if x > 1680 and y > 790:
            if h["kind"] == "unit":
                self.send(dict(do="sell", uid=h["uid"]))
            return
        s, c = self.slot_at(x, y, True), self.cell_at(x, y, True)
        if s is not None:
            if h["kind"] == "token" or h["u"]["on"] or not any(q for q in v["units"] if not q["on"] and q["slot"] == s):
                self.send(dict(do="move", uid=h["uid"], to=dict(area="hand", idx=s)))
            return
        if self.tell and not (c and c in self.cells_for(h)):
            self.tell(f"    (no place for #{h['uid']} at {c}: {self.seen['spots'].get(c and f'{c[0]},{c[1]}')})")
        if c and self.p("beside"):
            self.n("landed beside")
            c = (c[0], c[1] + self.rng.choice((-1, 1)))
        if c and c in self.cells_for(h):
            if h["u"].get("id", "").endswith("vigil_wolf"):     # no diamond for a wolf (recording of 12-19)
                return self.send(dict(do="move", uid=h["uid"], to=dict(area="board", row=c[0], col=c[1]), dir="RIGHT"))
            xy = self.drag_xy(*c)
            self.facing = dict(uid=h["uid"], cell=c, xy=xy, cancel=(int(xy[0]) + CANCEL[c[0]][0], int(xy[1]) + CANCEL[c[0]][1]), u=h["u"])

    def turn(self, f):
        """a swipe in the diamond, or its 点击取消"""
        q = self.facing
        dx, dy = f["x"] - f["x0"], f["y"] - f["y0"]
        if f["far"] < 25:
            if abs(f["x"] - q["cancel"][0]) < 45 and abs(f["y"] - q["cancel"][1]) < 35:
                self.facing, self.shop_at = None, self.clock.t + self.u(.39, .51)
            return
        if abs(f["x0"] - q["xy"][0]) > 130 or abs(f["y0"] - q["xy"][1]) > 130 or abs(dx) + abs(dy) < 120:
            return
        if self.p("swipe_lost"):
            self.n("facing swipe lost")
            return
        d = ("RIGHT" if dx > 0 else "LEFT") if abs(dx) > abs(dy) else ("DOWN" if dy > 0 else "UP")
        self.facing, self.shop_at = None, self.clock.t + self.u(.39, .51)
        self.send(dict(do="move", uid=q["uid"], to=dict(area="board", row=q["cell"][0], col=q["cell"][1]), dir=d))

    def tap(self, x, y):
        near = lambda q, r=45: abs(x - q[0]) < r and abs(y - q[1]) < r
        if self.dialog:
            if near((960, 736), 70):
                self.resync()
            return
        if self.screen in ("solo", "difficulty", "briefing", "strategy_select", "diy_squad", "result"):
            return self.opening_tap(x, y, near)
        if self.screen == "draft":
            i = next((i for i, q in enumerate((480, 960, 1440)) if abs(q - x) < 150), None)
            if 400 < y < 640:
                if i != self.sel:
                    self.sel, self.sel_at = i, self.clock.t
            elif self.sel is not None and self.clock.t - self.sel_at < self.firm:
                self.n("card not ready for a touch")        # the button is drawn already, but the card is still on its way up (12-19)
            elif self.sel is not None and near(((480, 960, 1440)[self.sel] + 20, 731), 60) and not self.broken:
                card = self.sel
                if self.p("dialog"):
                    self.n("TIME_OUT")
                    self.broken = True
                    self.clock.at(self.u(1., 3.), self._dialog)
                    if self.rng.random() < .5:
                        return
                x, self.sel = self.world.ask({"card": card if card in self.draft["available"] else self.draft["available"][0]}), None
                self.n("did card")
                if self.broken:                            # done, and shown only after the client has loaded again
                    self.view, self.draft, self.phase = x["view"], None, 3

                    def after():
                        if self.broken or self.screen == "loading":
                            return self.clock.at(.3, after)
                        self.screen = "prep"
                        self._plan_round()
                    self.clock.at(.3, after)
                else:
                    self._next(x, self.u(.3, .9))
            return
        if self.screen != "prep":
            return
        if self.asks:
            if near((1410, 728), 60):
                self.go()
            elif near((510, 728), 60):
                self.asks = False
            return
        if self.inspect:
            if x > 1300 and y < 300:
                self.inspect = None
            return
        shop = self.shop()
        if near(READY_BTN, 60) and shop in ("open", "down"):
            if self.p("confirm"):
                self.clock.at(.2, lambda: setattr(self, "asks", self.screen == "prep" and not self.dialog))
            else:
                self.go()
            return
        if abs(x - 1790) < 90 and 900 <= y <= 1000 and shop in ("open", "down"):
            self.collapsed, self.shop_at = not self.collapsed, self.clock.t + self.u(.3, .5)
            self.n("the player opened the shop" if not self.collapsed else "the player CLOSED the shop")
            return
        if shop != "open":
            return
        v = self.seen
        armed, self.armed = self.armed, None
        chosen, self.sel = self.sel, None
        if near(REFRESH_BTN) and not v["offers"]:
            return self.send(dict(do="refresh"))
        if near(FREEZE_BTN) and not v["offers"]:
            return self.send(dict(do="freeze"))
        n = max({1: 4, 2: 5, 3: 5}.get(v["level"], 6), min(6, max(self.row(), default=0) + 1))
        if abs(x - UPX[n]) < 90 and 850 < y < 1000 and not v["offers"]:
            if armed:
                return self.send(dict(do="level"))
            self.armed = True
            return
        if 850 < y < 1060:
            i = next((i for i in range(6) if abs(CARD_X_ALL[5 - i] - x) < 100), None)
            if i is None or not self.row().get(i):
                return
            if y > 990 and chosen == i:
                self.panel_till = self.clock.t + self.u(.3, .8)         # the panel of the chosen card takes its time to go
                return self.send(dict(do="offer" if v["offers"] else "buy", idx=i))
            self.sel = i
            return
        if self.who(x, y):
            self.inspect = True
            self.n("opened the panel of an operator")

    def opening_tap(self, x, y, near):
        go = lambda s: self.clock.at(self.u(.5, 1.4), lambda: setattr(self, "screen", s))
        if self.screen == "result" and near((1673, 990), 70):
            go("solo")
            self.left = True
        elif self.screen == "solo" and near((1680, 1000), 70):
            go("difficulty")
        elif self.screen == "difficulty" and near((1718, 990), 70):
            go("briefing")
        elif self.screen == "briefing":
            if 450 < y < 700:
                self.lit = 0 if x < 680 else 1
            elif near((1685, 988), 70) and self.lit is not None:
                assert self.lit == self.group, "the wrong covenant group was taken"
                go("strategy_select")
        elif self.screen == "strategy_select":
            if near((1076, 368), 80):
                self.stage = 1
            elif near((700, 500), 60) and self.stage:
                self.stage = 2
            elif near((1680, 992), 70):
                assert self.stage == 2, "the wrong strategy was taken"
                go("diy_squad")
        elif self.screen == "diy_squad" and near((1685, 985), 70):
            self.screen = "loading"
            self._begin()

    left, lit, stage, group, going, touches, panel_till, sel_at, firm = False, None, 0, 0, False, 0, 0., 0., .4
    deaf, numb, veil, picked = 0., 0., 0., None


# ------------------------------------------------------------------------------------------------ what the live player holds in its hands
class Dev(mumu_io.FastDevice):
    """touches and pictures of the make-believe client"""
    def __init__(self, client, stop=None):
        c = self.c = client
        self.backend, self.width, self.height, self.move_interval, self.held, self.last_xy, self.package = "mumu_ipc", 1920, 1080, .01, False, None, "trial"
        self.stop = stop or SimpleNamespace(check=self.check, sleep=c.clock.advance)

    def check(self):
        if self.c.dead:
            raise Killed

    def close(self):
        pass

    def shot(self):
        self.c.clock.advance(.009)
        return self.c.picture()

    def touch_down(self, x, y, settle=.03):
        self.check()
        self.c.touches += 1
        self.held = True
        self.c.down(x, y)
        self.stop.sleep(settle)

    def touch_move(self, x, y):
        self.check()
        if not self.held:
            raise RuntimeError("touch_move called while finger is not down")
        self.c.move(x, y)

    away = None

    def touch_up(self):                     # as fast.Device
        if self.held:
            if self.away:
                self.c.move(*self.away)
            self.away = None
            self.held = False
            self.c.up()


class Digits:
    def read(self, img, box, dark=None):
        s = img.s
        return {tuple(ROUND_BOX): s.round if s.round != 15 else None, tuple(LP_BOX): s.lp, tuple(GOLD_BOX): s.gold}.get(tuple(box))


class Vis(FixedUI):
    """the marks are found where the make-believe client says they are; the geometry is the real one"""
    def __init__(self, client=None):
        self.c = client
        self.reset_cache()
        self.reset_camera()
        self.digits, self.upx, self.cards_x, self._last_up_info = Digits(), 100, list(CARD_X_ALL), (100, False, None)

    def say(self, what, truth, no=False, yes=True):
        """what is made of the truth"""
        c = self.c
        q = c and c.lies.get(what)
        if not q or c.eye.random() >= q[1]:
            return truth
        c.lied = getattr(c, "lied", 0) + 1
        return yes(truth) if q[0] and callable(yes) else yes if q[0] else no

    read_gold = lambda self, img: self.say("gold", img.s.gold, None, 7)
    numrec = lambda self, img, box, *a: self.digits.read(img, box)
    shop_key = lambda self, img: None if img.s.gold is None else (img.s.gold,)
    sync_timeout = lambda self, img: self.say("dialog", img.s.dialog)
    cancel_button = lambda self, img: self.say("cancel", None if img.s.dialog else img.s.facing, None, lambda q: q or (700, 400))       # where there is a real one it is the one that is found
    is_holding_unit = lambda self, img: self.say("holding", img.s.holding)
    has_green_tiles = staticmethod(lambda img: bool(img.s.green))
    has_blue_hp_bar = lambda self, img: self.say("panel", img.s.inspect)
    is_inspect_open = staticmethod(lambda img: img.s.inspect and not img.s.holding)
    has_band_command_ready = lambda self, img: self.say("ring", img.s.ring)
    holding_equipment = staticmethod(lambda img: img.s.item)
    submitting = lambda self, img: self.say("busy", img.s.busy)
    boss_bar_side = lambda self, img: self.say("bar", img.s.bar, None, lambda q: q and -img.s.side)
    green_tiles = staticmethod(lambda img: [(int(x), int(y)) for x, y in img.s.green])
    opening_enabled = staticmethod(lambda img: True)
    level20 = staticmethod(lambda img: True)
    squad_empty = staticmethod(lambda img: True)
    strategy_open = staticmethod(lambda img: img.s.stage >= 1)

    @staticmethod
    def greenish(img, pt, r=22, frac=.28):
        return any(abs(x - pt[0]) < 45 and abs(y - pt[1]) < 38 for x, y in img.s.green)

    @staticmethod
    def is_slot_dark_empty(img, x):
        return not img.s.cards.get(5 - CARD_X_ALL.index(x))

    def update_cam(self, img):
        return 0., 0.

    def is_shop_open(self, img):
        truth = img.s.kind == "prep" and img.s.shop == "open" and not img.s.dialog and not img.s.asks
        return self.say("shop", truth) if img.s.kind in ("prep", "draft", "battle") else truth

    def is_shop_collapsed(self, img):
        truth = img.s.kind == "prep" and img.s.looks_down and not img.s.dialog and not img.s.asks
        return self.say("down", truth) if img.s.kind in ("prep", "draft", "battle") else truth

    def choice_confirm(self, img, slot):
        at = (480, 960, 1440)[slot] + 21, 731
        return self.say("pick", at if img.s.kind == "draft" and img.s.sel == slot and not img.s.dialog else None, None, at)

    def group(self, img):
        x = (350, 995)[img.s.group]
        return img.s.group, x, 395

    def find_band_in_grid(self, img):
        return (700, 500) if img.s.stage >= 1 else None

    def band_selected(self, img):
        return img.s.stage == 2

    def detect_phase(self, img):
        """in the order of the real one"""
        s = img.s
        if self.sync_timeout(img):
            raise SyncTimeout
        shown = self.say("round", s.round if s.round != 15 else None, None, (s.round or 1) + 1)
        if self.is_shop_open(img) and self.read_gold(img) is not None:
            return "prep", dict(round=shown, shop_open=True)
        if self.is_shop_collapsed(img):
            return "prep", dict(round=shown, shop_open=False)
        on = s.kind in ("prep", "draft", "battle")
        if self.say("draft", s.kind == "draft" and not s.dialog) if on else False:
            return "tactical_choice", {}
        if self.say("asks", s.asks) if on else False:
            return "confirm_ready", {}
        if self.say("result", s.kind == "result", True, True) and (on or s.kind == "result"):
            return "result", dict(win=s.win, done=s.done)
        if on:
            return ("relogin", {}) if self.say("relogin", False) else ("unknown", {})
        return (s.kind, {}) if s.kind in ("solo", "difficulty", "briefing", "strategy_select", "diy_squad") else ("unknown", {})


class Tailer:
    """reads what the client shows into the live player's MatchState, as the real one does packet by packet"""
    def __init__(self, client, mem, static, half):
        self.c, self.mem, self.static, self.half, self.epoch, self.base_addr, self.have = client, mem, static, half, client.epoch, 1, None

    def check_alive(self, *a, **k):
        return self.epoch == self.c.epoch and not self.c.broken_memory

    def poll_packets(self):
        c = self.c
        if not self.check_alive() or c.broken or not c.seen or c.screen in ("loading", "result") or self.have == (c.version, c.phase):
            return []
        self.have, st = (c.version, c.phase), self.mem.dec.state
        keep = {k: getattr(st, k) for k in ("mode_id", "stage_id", "boss_id", "hidden_boss_id", "band_id", "banned_bonds", "active_bond_pool")}
        new = st.round_num != c.seen["round"]
        was = st.round_num, st.phase
        load(st, c.seen, phase=c.phase)
        if not self.static:
            for k, v in keep.items():
                setattr(st, k, v)
        if self.half is not None:                       # connected again, but no packet has told round and phase yet
            if c.seen["round"] == self.half:
                st.round_num, st.phase = was if was[0] else (0, 0)
            else:
                self.half = None
        if c.phase == 2:
            st.choice_ids = tuple(x["id"] for x in c.draft["cards"])
        st.last_hb_seq += 1
        return []


class Mem(mem_state.MemStateSync):
    def __init__(self, client, log_fn=print):
        self.c, self._due = client, None
        super().__init__(log_fn=log_fn)

    def _start_bg_attach(self, wait_live_sec=.8):
        if self._due is None:
            self._due = self.c.clock.t + self.c.u(1.5, 6.)

    def ensure_attached(self, force=False, wait_live_sec=.8):
        c = self.c
        if c.x.memory and c.screen == "prep" and self.tailer is not None and self.tailer.base_addr is not None and c.rng.random() < c.x.memory * .05:
            c.n("memory lost")
            c.broken_memory = True
        if self._due is not None and c.clock.t >= self._due:
            self._due = None
            if c.seen and not c.broken and c.screen not in ("loading", "result", "solo"):
                c.broken_memory = False
                r = c.seen["round"]
                gone = r >= 2 and c.p("forgets") and not c.remembers    # the packet that opened the match has been overwritten
                c.remembers = False
                half = r if not gone and r >= 2 and c.phase == 3 and (c.p("half") or r == 15 and c.x.half) else None
                c.n("attached" + (" without the opening" if gone else " without the round" if half else ""))
                t = Tailer(c, self, not gone, half)
                self._pending_attach = 4321, t, SimpleNamespace(addr=1, sbuf_addr=1, ring_start=None, ring_size=0, is_midmatch=gone), mem_state.ProtocolDecoder(self.mcat)
            else:
                self._start_bg_attach()
        return super().ensure_attached(force, wait_live_sec)


Client.broken_memory = Client.remembers = False
