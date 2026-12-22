"""Every touch of a prep goes through here, and all in the same way: look in memory, clear the screen, one gesture, look in memory again.

A gesture that did nothing is no reason to stop: memory says so and it is made again. Nothing is remembered about the screen between two
gestures and no coordinate is kept: where an operator stands is asked from memory right before it is touched.

The picture may delay a gesture, it can never forbid one. Whether it has worked, memory alone says. A picture that stands in the way and does
not change, whatever is done about it, is taken for a mistake of the eyes and let pass (12-20: an item in hand that was not recognised 30 times
on end, and good tiles that were shut because of it). trial.py tells every one of these eyes to lie, for whole games.

  Redo    what was being done no longer fits (the round is over, memory is gone, somebody else moved): back to the main loop, look again
  Hold    only the user can settle it; the main loop says so, waits and goes on by itself as soon as it is settled

The times in the gestures belong to the client's own animations (recording of 12-18): the camera stands still 240-310 ms after a pick-up,
the shop is back 390-510 ms after a facing swipe, and looks collapsed for 0.2-0.33 s of them (181 drags). A card that is chosen in the shop
opens the same panel as an operator that is touched; it goes by itself after the purchase. The server answers after 0.2-0.8 s, now and then
after 3 s. Memory has its answer before the client has dealt with it: for 0.1-0.3 s more the client takes no touch. What was grasped
within 0.17 s of the answer stayed where it was (11 of 11), later never; buttons that were tapped within 0.25 s of it now and then did
nothing (8 in three games). When the answer is slow a dark band, 正在提交反馈至神经……, lies over the shop until then (recordings of 12-19)."""
from collections import Counter, deque
import time

import cv2

from fixed_ui import SyncTimeout
from vision import CARD_CONFIRM_Y, CARD_X_ALL, CARD_Y, FREEZE_BTN, READY_BTN, REFRESH_BTN, SELL_ZONE, UPGRADE_Y

DIRS = ("UP", "RIGHT", "DOWN", "LEFT")
LATE = 3.2                  # s: a tap that may count twice (refresh, upgrade, freeze, purchase) is made again only after the latest answer
SOON = 1.8                  # s: a drag that can be made again without harm
REST = .40                  # s: no drag begins this soon after a purchase, an item put on, or a drag that picked up nothing
LAG = .35                   # s: no button is tapped this soon after the answer to anything but a button that only changes the shop
PORTRAIT = 1840, 341        # the strategy's portrait, from which its command is dragged
SHOP_HANDLE = 1790, 940     # opens the shop when it is down, and closes it when it is up
PANEL_AWAY = 1580, 220
NEUTRAL = 960, 600
CONFIRM_READY, CANCEL_READY = (1410, 728), (510, 728)
RESYNC = 960, 736               # the button of the TIME_OUT dialog
PATIENCE, OPENING = 6., 25.     # s: that the picture may hold up a gesture; when the shop of a round has not been seen yet (8-11 s, R14 and R15 12-13 s)
LOOKS = dict(busy="正在提交", panel="干员详情", diamond="朝向框", down="商店收起", holding="手里拿着干员", other="认不出的画面")


class Redo(Exception):
    pass


class Hold(Exception):
    pass


def cell_of(u):
    return (u.pos[0] + 7, u.pos[1], DIRS[u.facing & 3]) if u.on_board and u.pos is not None else None


class Hands:
    def __init__(self, dev, vis, mem, live, log, summons):
        self.dev, self.vis, self.mem, self.live, self.log = dev, vis, mem, live, log
        self.summons = summons                          # () -> the summons that memory lists
        self.rnd, self.last = 0, None                   # last: where a unit was let go
        self.ups = deque(maxlen=6)                      # where the finger last went up over the field: a diamond that is still out stands at one of these
        self.fooled, self.passed = {}, None             # looks that stood in the way of gestures that then worked; the one just let pass
        self.refused, self.fresh = 0, True              # how often in a row the page was wrong; the shop of this round has not been seen yet
        self.stuck, self.helped, self.swipes = 0, 0, False      # gestures in a row for nothing; at which of them free() helped; let_go() swipes although the shop looks open
        self.doubt = False                              # the picture did not show the last grasp in hand: only the waiting gets shorter by it
        self.off, self.proven = 0, False                # grasps in a leader round that missed; one has worked, so the side of the camera is right
        self.proving, self.tests = False, 0             # the side is being tried out now; how often it was in this prep
        self.good = -1e9                                # when a drag last worked
        self.missed, self.sent, self.seen = {}, False, None         # uid -> drags in a row without a result; the last one may still be answered; the last clean picture
        self.record = lambda *a, **k: None
        self.lifted = -1e9                              # when something was last picked up
        self.swiped = -1e9                              # when a direction was last given
        self.calm = -1e9                                # no drag before this
        self.told = -1e9                                # when memory last showed the answer to a purchase, a drag or the command
        self.aim = None                                 # what is being done: the trial compares it with what the server was asked for

    def begin(self, rnd, boss_camera):
        """a prep begins, or goes on after an interruption"""
        self.rnd, self.missed, self.sent, self.fresh = rnd, {}, False, True
        self.look()
        self.camera(rnd, boss_camera)

    # ---- memory
    def look(self):
        """memory as it is now"""
        if not self.live():
            raise Redo("内存断开")
        self.mem.poll()
        st = self.mem.state
        if st.phase != 3 or st.round_num != self.rnd:
            raise Redo(f"R{self.rnd} 休整已结束")
        return st

    def unit(self, uid):
        return next((u for u in self.mem.state.units if u.uid == uid), None)

    def item(self, uid):
        return next((q for q in self.mem.state.hand_items if q.uid == uid), None)

    def summon(self, uid, at=None):
        """the one on the bench, or else one on the board; at: the one on that tile"""
        mine = [q for q in self.summons() if q[0] == uid and (at is None or q[1] and (q[2] + 7, q[3]) == at)]
        return min(mine, key=lambda q: q[1], default=None)

    def free_bench(self):
        taken = {u.bench_slot for u in self.mem.state.units if not u.on_board} | {q[5] for q in self.summons() if not q[1]}
        return [s for s in range(10) if s not in taken]

    def settle(self, uid=None):
        """Before a drag: until the client takes one again. An operator that came while the bench was full has no place at first; the client
        seats it 0.44 s after one gets free (12-19)."""
        dt = self.calm - time.monotonic()
        if dt > 0:
            self.dev.stop.sleep(dt)
        seated = lambda: (u := self.unit(uid)) is None or u.on_board or 0 <= u.bench_slot < 10
        if uid is not None and not seated() and self.free_bench():
            self.wait(seated, 1.5)

    def wait(self, done, timeout):
        """until memory shows it. A TIME_OUT dialog in the meantime ends the waiting: nothing will come any more."""
        end = time.monotonic() + timeout
        picture = time.monotonic() + .35
        while True:
            self.mem.poll()
            if done():
                return True
            now = time.monotonic()
            if now >= end:
                return False
            if now >= picture:
                if self.vis.sync_timeout(self.dev.shot()):
                    raise SyncTimeout
                picture = now + .35
            self.dev.stop.sleep(.03)

    # ---- the screen
    def what(self, img):
        """what is on the screen, for clear(): looks.py asks the same of every real picture that there is"""
        v = self.vis
        if v.is_shop_open(img):
            return "panel" if v.has_blue_hp_bar(img) else "busy" if v.submitting(img) else "open"
        if v.cancel_button(img):
            return "diamond"
        if v.is_shop_collapsed(img):
            return "down"
        if v.is_holding_unit(img):
            return "holding"
        return "panel" if v.has_blue_hp_bar(img) else "other"

    def clear(self):
        """The screen from which every gesture starts: the shop is up, nothing is held, no diamond, no panel. One picture when all is well.
        What does not go away after three tries, or within PATIENCE, is let pass: the gesture is made, and memory tells."""
        if self.stuck >= 3 and self.stuck % 3 == 0 and self.stuck != self.helped:
            self.helped = self.stuck
            self.free()
        began, since, tries, blind, known = time.monotonic(), {}, Counter(), 0, None
        while True:
            img = self.dev.shot()
            if self.vis.sync_timeout(img):
                raise SyncTimeout
            now, what, tap = time.monotonic(), self.what(img), None
            since = {what: since.get(what, now)}                # since when the screen has looked like this
            stays, spent = now - since[what], now - began
            fooled = what in self.fooled or what == self.passed
            known = (now if known is None else known) if fooled else None       # since when there have been only known mistakes: two of them may take turns (offline, 12-21: 6 s before every gesture)
            if what == "open":
                return self._pass(img)
            if fooled and now - known >= (0. if what in ("busy", "panel") else .6) or spent > (OPENING if self.fresh else PATIENCE):
                return self._pass(img, what)
            if what == "busy":
                if stays > 4.:
                    return self._pass(img, what)
            elif what == "panel":
                tap = stays >= .5 and (PANEL_AWAY, "关掉干员详情")
            elif what == "diamond":
                tap = not fooled and stays >= .1 and (self.vis.cancel_button(img), "关掉残留的朝向框")
            elif what == "down":                                # on its way up it looks the same
                tap = stays >= .6 and (SHOP_HANDLE, "展开商店")
            elif what == "holding":
                # a diamond whose 点击取消 is not recognised: any direction ends it. Nothing has been picked up: a picture between
                # two rounds that only looks like it (隐秘核心已解锁, 12-19)
                tap = stays >= (1.2 if now - self.lifted < 10 else 6.) and (None, "画面停在选朝向，划一下结束")
            elif spent > 1.5:
                page = self.vis.detect_phase(img)[0]
                if page == "confirm_ready":
                    tap = CANCEL_READY, "关掉准备确认框"
                elif page not in ("unknown", "prep") and self.refused < 2:
                    self.refused += 1
                    raise Redo(f"画面不是休整界面（{page}）")
                elif spent > (16. if self.fresh else 2.5) + .9 * blind and blind < 3:     # something lies over the shop and is not recognised: each button that would end it
                    tap, blind = ((CANCEL_READY, RESYNC, PANEL_AWAY)[blind], "认不出的画面，试着点掉"), blind + 1
            if tap and tap[0]:
                if tries[what] >= (3 if what == "panel" else 4) and what != "other":
                    if what == "diamond":                   # where there is none, the last tap has opened the panel of whoever stands there (offline, 12-21: one prep took 35 minutes)
                        self.dev.tap(*PANEL_AWAY, wait=.22)
                    return self._pass(img, what)
                if tries[what] == 2 and what != "other":        # twice for nothing: a panel that is not recognised lies over it and takes every touch
                    tap = PANEL_AWAY, "关掉干员详情"
                self.log(f"[清屏] {tap[1]}")
                self.dev.tap(*tap[0], wait=.22)
                if what == "other":                             # where there was no such button it opened the panel of an operator, which would take every touch from now on
                    self.dev.tap(*PANEL_AWAY, wait=.22)
            elif tap:
                if tries[what] >= 2:
                    return self._pass(img, what)
                self.log(f"[清屏] {tap[1]}")
                self.swipe(*(self.last or NEUTRAL), "RIGHT")
            else:
                self.dev.stop.sleep(.03)
            if tap:
                tries[what] += 1
                since, known = {}, None
            self.look()

    def free(self):
        """Three gestures in a row were for nothing, so something is in the way, whatever the picture says. (Offline on 12-20 a TIME_OUT that was
        not recognised lay over a shop that was taken for open: all looked well, and the same button was tapped for hours.) So each button
        that would end something is pressed, seen or not: the dialog, the question of the start, the diamond, the panel. Where there is
        nothing they open a panel at most, and the last one closes it. Every other time the shop's handle too: it may be down and look open."""
        self.log(f"[解围] 连着 {self.stuck} 次在内存里没有结果，不管画面像什么，把可能挡着的都按一遍")
        twice = self.stuck % 6 == 0
        for at in (RESYNC, CANCEL_READY, *self.crosses(self.vis.cancel_button(self.dev.shot()), beside=twice), PANEL_AWAY):
            self.dev.tap(*at, wait=.25)
        if twice:
            self.dev.tap(*SHOP_HANDLE, wait=.6)
        self.look()

    def crosses(self, seen, beside):
        """Where the 点击取消 of a diamond may be: where the picture shows one (clear() does not ask as long as the shop looks open), and at every
        tile over which the finger went up lately. A swipe that met no diamond takes whoever stands there along, and leaves him with a diamond
        of his own at its other end (offline, 12-21: only the last tile was tried, and round 15 never began). beside: the tiles next to them too."""
        tiles = [(r, c) for r in (9, 10, 11, 12) for c in range(1, 12)]
        at = {q: self.vis.drag_xy(*q) for q in tiles}
        near = [min(tiles, key=lambda q: (at[q][0] - x) ** 2 + (at[q][1] - y) ** 2) for x, y in reversed(self.ups)]
        out = [seen] if seen else []
        for r, c in dict.fromkeys(near + [(r, c + k) for r, c in near for k in (-1, 1) if beside and (r, c + k) in at]):
            x, y = at[r, c]                                 # it stands to the upper left of the operator: (-196, -195) on the farthest row, (-237, -228) on the nearest
            far = min(1., max(0., (y - 352) / 309))
            out.append((max(20, int(x - 200 - 38 * far)), max(20, int(y - 195 - 33 * far))))
        return out

    def _pass(self, img, what=None):
        """the way is free. what: how the screen still looks, although nothing helps against it"""
        if what and what not in self.fooled:
            self.log(f"[清屏] 画面一直像“{LOOKS[what]}”，处理了也不变，按误判放行，成不成看内存")
        self.seen, self.fresh = img, False
        self.passed = what or self.passed                   # until the gesture is over: it clears the screen more than once
        return img

    def _learn(self, worked, drag=False):
        """memory has told whether the gesture worked: so was the picture right that stood in its way?"""
        if self.passed:
            self.fooled[self.passed] = n = 2 if worked else self.fooled.get(self.passed, 1) - 1
            if n <= 0:                                      # twice in a row for nothing: something does stand there
                del self.fooled[self.passed]
            if not worked:
                self.passed = None
        self.stuck = 0 if worked else self.stuck + 1
        if worked:
            self.refused = self.helped = 0
            if drag:
                self.good, self.proven, self.off = time.monotonic(), True, 0

    def _where(self):
        """where everything stands that can be grasped"""
        st = self.mem.state
        return {**{u.uid: (u.on_board, u.pos, u.bench_slot) for u in st.units}, **{("item", q.uid): q.bag_slot for q in st.hand_items}, **{("summon", q[0], i): tuple(q[1:]) for i, q in enumerate(self.summons())}}

    def _side(self, meant, before):
        """A grasp in a leader round was for nothing. When somebody else came along, or it happens again, prove() asks whether the camera
        stands on the other side. Once a drag has worked it does not: the camera does not move within a prep."""
        if self.rnd >= 14 and not self.proven and not self.proving:
            now = self._where()
            self.off += 2 if any(now.get(k, q) != q for k, q in before.items() if k != meant and (type(k) is int or k[:2] != meant)) else 1

    def still(self, timeout=1.5):
        """the shop up, and two pictures in a row with the same prices: now it takes a tap"""
        img, end = self.clear(), time.monotonic() + timeout
        while time.monotonic() < end:
            self.dev.stop.sleep(.06)
            now = self.dev.shot()
            if not self.vis.is_shop_open(now):
                img = self.clear()
            elif float(cv2.absdiff(img[778:824, 60:1700], now[778:824, 60:1700]).mean()) < 2.0:
                return now
            else:
                img = now
        return img

    def ripe(self):
        """before a button is tapped: until the client has dealt with the last answer"""
        self.still()
        dt = self.told + LAG - time.monotonic()
        if dt > 0:
            self.dev.stop.sleep(dt)

    def act(self, what, done, gesture, ok=lambda: True, tries=3, late=LATE, tap=False, uid=None, told=True, meant=None):
        """done(): what memory shows when it has worked. ok(): it still makes sense. gesture(k) -> False if the client has surely not taken it.
        tap: it is a button of the shop, which has to stand still. uid: the operator that it is about. told: its answer keeps the client busy.
        True: done, by memory. False: it was not possible or no longer made sense."""
        self.passed = None
        for k in range(tries):
            self.look()
            if not tap:
                self.prove(need=False)
                self.settle(uid)
            if done():
                return True
            if not ok():
                self.log(f"[{what}] 局面已变化，不做了")
                return False
            if k:                                           # whatever may lie over the shop without being recognised
                self.dev.tap(*PANEL_AWAY, wait=.12)
            self.ripe() if tap else self.clear()
            self.look()                                     # it may have come true while the screen was being cleared
            if done():
                return True
            if not ok():
                self.log(f"[{what}] 局面已变化，不做了")
                return False
            before, stood, self.doubt = self.seen, self._where(), False
            if gesture(k) is False:
                self.log(f"[{what}] 第 {k + 1} 次没有做成，重来")
                worked = False
            else:
                worked = self.wait(done, min(late, 1.) if self.doubt else late)
                if not worked:
                    self.log(f"[{what}] 第 {k + 1} 次在内存里没有结果，重来")
            self._learn(worked, drag=not tap)
            if not tap and not worked:
                self._side(meant or uid, stood)
            if worked and told:
                self.told = time.monotonic()
            self.record("action", what, worked, before, self.dev.shot())
            if worked:
                return True
        self.look()
        return done()

    # ---- taps
    def buy(self, what, slot, cid, price):
        """a card of the shop or of a reward (price 0): chosen, then confirmed"""
        def card():
            return next((s for s in self.mem.state.shop_slots if s.slot_idx == slot), None)

        def there():
            s = card()
            return s is not None and not s.sold and s.str_id == cid and s.price == price

        st = self.mem.state
        x, units = CARD_X_ALL[5 - slot], len(st.units)
        self.aim = dict(do="buy" if price else "offer", idx=slot)
        owned = lambda: ({u.uid for u in self.mem.state.units}, {q.uid for q in self.mem.state.hand_items})
        had = owned()
        # The next reward can show the same card in the same place: what has come in tells that this one was taken
        done = lambda: not there() or not price and owned() != had

        def gesture(k):
            if k:                                           # a card that is still chosen from the last time
                self.dev.tap(*NEUTRAL, wait=.15)
            self.dev.tap(x, CARD_Y, wait=.17)
            self.dev.tap(x, CARD_CONFIRM_Y)

        ok = self.act(f"购买 {what}" if price else f"领取 {what}", done, gesture, ok=lambda: self.mem.state.funds >= price, tap=True)
        if ok and not price:
            self.dev.stop.sleep(.45)                        # the three cards go away
        elif ok and len(self.mem.state.units) <= units:
            self.dev.stop.sleep(.10)                        # a merge on the bench
        self.calm = time.monotonic() + REST
        return ok

    def refresh(self):
        def shop():
            st = self.mem.state
            return st.free_refreshes, st.funds, [(s.slot_idx, s.num_id, s.price) for s in st.shop_slots]
        before = shop()
        self.aim = dict(do="refresh")
        return self.act("刷新", lambda: shop() != before, lambda k: self.dev.tap(*REFRESH_BTN), tap=True, told=False)

    def level(self, x):
        st = self.mem.state
        level = st.shop_level
        self.aim = dict(do="level")
        done = lambda: self.mem.state.shop_level > level

        def gesture(k):
            self.dev.tap(x, UPGRADE_Y, wait=.28)
            if k and self.wait(done, .9):                   # one of the two taps had got through last time: this was the second
                return
            self.dev.tap(x, UPGRADE_Y)
        return self.act("升级商店", done, gesture, ok=lambda: self.mem.state.funds >= self.mem.state.upgrade_price and level < self.mem.state.max_shop_level, tap=True, told=False)

    def freeze(self):
        def frozen():
            return [s.frozen for s in self.mem.state.shop_slots if not s.sold]
        before = frozen()
        self.aim = dict(do="freeze")
        return self.act("冻结", lambda: frozen() != before, lambda k: self.dev.tap(*FREEZE_BTN), ok=lambda: bool(before), tap=True, told=False)

    # ---- drags
    def spot(self, uid, k=0):
        """where to grasp it now, and how far up to pull (the upper rows are pulled down)"""
        u = self.unit(uid)
        if u.on_board and u.pos is not None:
            r, c = u.pos[0] + 7, u.pos[1]
            x, y = self.vis.normal_xy(r, c)
            return int(x), int(y) - 10 * k, -105 if r >= 11 else 130
        if not 0 <= u.bench_slot < 10:
            return None
        x, y = self.vis.bench_xy(u.bench_slot)
        return int(x), int(y) - 10 * k, 200

    def lift(self, x, y, dy, k=0):
        """Down on it, a pull, and the time until it is in hand and the camera stands still (240-310 ms). Whether it is in hand the picture is
        asked only to know how long to wait for memory afterwards: what is not in hand does not come along, and memory shows that nothing has
        happened."""""
        self.lifted = time.monotonic()
        self.dev.touch_down(x, y, settle=.04)
        self.dev.drag_path(x, y, x, y - dy, steps=7, interval=.012)
        self.dev.stop.sleep(.20 + .10 * k)
        self.doubt = not self.vis.is_holding_unit(self.dev.shot())
        if self.doubt:
            self.calm = time.monotonic() + REST + .3

    def swipe(self, x, y, d, k=0):
        vx, vy = {"RIGHT": (1, 0), "LEFT": (-1, 0), "UP": (0, -1), "DOWN": (0, 1)}[d]
        far, self.swiped = 260 + 60 * k, time.monotonic()
        ex, ey = max(20, min(1900, x + vx * far)), max(20, min(1060, y + vy * far))
        try:
            self.dev.touch_down(x, y, settle=.04)
            self.dev.drag_path(x, y, ex, ey, steps=8, interval=.012)
            self.dev.stop.sleep(.08)
        finally:
            self.dev.touch_up()
            self.ups.append((ex, ey))

    def let_go(self, px, py, d, done, summon=False):
        """The unit hangs over (px, py): drop it, give its direction. Returns whether memory shows done(). When the shop is back it flew home.
        When not, the diamond is out, whether its 点击取消 is recognised or not. summon: most of them get no diamond, and a swipe would take
        an operator along, so memory is waited for first."""
        self.dev.stop.sleep(.10)
        self.dev.touch_up()
        self.last, end = (px, py), time.monotonic() + .9
        self.ups.append(self.last)
        while time.monotonic() < end:
            img = self.dev.shot()
            if self.vis.sync_timeout(img):
                raise SyncTimeout
            if self.vis.cancel_button(img):
                break
            if self.vis.is_shop_open(img):
                if done() or not self.swipes and self.stuck < 3:
                    return done()
                if summon and self.wait(done, SOON):
                    return True
                self.swipes = True                          # nothing has worked for a while: the diamond may be out and the shop only look open
                break
            self.dev.stop.sleep(.03)
        for k in range(4):
            self.swipe(px, py, d, k)
            self.sent, at = True, time.monotonic()
            while True:
                self.mem.poll()
                if done():
                    return True
                img, t = self.dev.shot(), time.monotonic() - at
                if self.vis.sync_timeout(img):
                    raise SyncTimeout
                if self.vis.is_shop_open(img) or t > .75:   # the direction was taken: the answer is on its way
                    return self.wait(done, SOON)
                if t > .30 and self.vis.cancel_button(img):     # it was not
                    break
                self.dev.stop.sleep(.03)
        return False

    def board(self):
        """{uid: (row, col, dir)} of everybody on the field, read from memory now"""
        self.look()
        return {u.uid: cell_of(u) for u in self.mem.state.units if u.on_board and u.pos is not None}

    def pause(self):
        """after a drag without a result: the answer may still be on its way. Whatever moves ends the waiting."""
        if self.sent:
            seen = lambda: [(u.uid, u.on_board, u.pos, u.facing, u.bench_slot) for u in self.mem.state.units]
            before, self.sent = seen(), False
            self.wait(lambda: seen() != before, 1.3)

    def put(self, uid, r, c, d):
        """One try to bring an operator to (r, c), looking d: 'ok', 'miss' or 'gone'. Whether it stands there, memory says."""
        self.look()                                         # nothing is dragged in a round that is over
        self.prove(need=False)
        k = self.missed.get(uid, 0)
        self.seen, stood, self.passed = None, self._where(), None
        said = self._put(uid, r, c, d, k % 3)
        self.missed[uid] = 0 if said == "ok" else k + 1
        if self.seen is not None:                           # a drag was made
            self._learn(said == "ok", drag=True)
            if said == "miss":
                self._side(uid, stood)
        if said == "ok":
            self.told = time.monotonic()
        if self.seen is not None:
            self.record("place", f"#{uid} -> ({r},{c},{d})", said == "ok", self.seen, self.dev.shot())
        return said

    def _put(self, uid, r, c, d, k):
        there = lambda: (u := self.unit(uid)) is not None and cell_of(u) == (r, c, d)
        self.sent, self.aim = False, dict(do="move", uid=uid, to=(r, c), dir=d)
        if self.unit(uid) is None:
            return "gone"
        if there():
            return "ok"
        self.settle(uid)
        if self.missed.get(uid):                            # the last drag was for nothing: whatever may lie over the shop without being recognised
            self.dev.tap(*PANEL_AWAY, wait=.12)
        self.clear()
        self.look()
        if self.unit(uid) is None:
            return "gone"
        at = self.spot(uid, k)
        if at is None:
            return "gone"
        x, y, dy = at
        try:
            self.lift(x, y, dy, k)
            px, py = self.vis.drag_xy(r, c)
            py += (0, 12, -12)[k]
            self.dev.drag_path(x, y - dy, px, py, steps=11, interval=.014)
            return "ok" if self.let_go(px, py, d, there) else "miss"
        finally:
            self.dev.touch_up()

    def prove(self, need=True):
        """Is the camera of a leader round where it is thought to be? The health bar is a picture like the others; only a drag that memory
        has answered makes sure. So somebody on the field is turned round: on the side that is thought right to one direction, on the other
        side to another one. The direction that memory shows tells the side, however late its answer comes (12-20: the late answer of one
        side was taken for a proof of the other, and an operator was sold for his neighbour). Then back again.
        need: before a sale, an item or the command, which cannot be taken back. Other drags ask only after two that were for nothing."""
        if self.rnd < 14 or self.proven or self.proving or self.tests >= 3 or not need and self.off < 2:
            return
        self.look()
        on = {u.pos: u for u in self.mem.state.units if u.on_board and u.pos is not None}
        if not on:
            return
        u = min(on.values(), key=lambda u: sum((u.pos[0], u.pos[1] + k) in on for k in (-1, 1)))        # on the wrong side the finger meets a neighbour
        uid, home, v, aim = u.uid, cell_of(u), self.vis, self.aim
        i, cam, dcam = DIRS.index(home[2]), v.cam[0], v.dcam[0]
        turn = {1: DIRS[(i + 2) % 4], -1: DIRS[(i + 1) % 4]}
        self.proving, self.off, self.tests, found = True, 0, self.tests + 1, None
        try:
            for side in (1, 1, -1, -1, 1, -1):
                u = self.unit(uid)
                if u is None or not u.on_board or u.pos is None:
                    break
                v.cam[0], v.dcam[0] = side * cam, side * dcam
                if self.put(uid, *cell_of(u)[:2], turn[side]) != "ok":
                    self.pause()
                u = self.unit(uid)
                found = next((s for s, d in turn.items() if u is not None and cell_of(u) and cell_of(u)[2] == d), None)
                if found:
                    break
            v.cam[0], v.dcam[0] = (found or 1) * cam, (found or 1) * dcam
            self.proven = bool(found)
            self.log(f"[镜头] 首领回合先转身确认没有抓错人：{'内存证实了' if found else '没有证实'}（{v.cam[0]:+.0f}）{'，原来算反了' if found == -1 else ''}")
            for _ in range(4):
                if self.put(uid, *home) in ("ok", "gone"):
                    break
                self.pause()
        finally:
            self.proving, self.aim = False, aim
            if not self.proven:
                v.cam[0], v.dcam[0] = cam, dcam

    def to_bench(self, uid):
        """an operator of the field back to a free place"""
        tried = []

        def gesture(k):
            at, free = self.spot(uid, k), self.free_bench()
            if at is None or not free:
                return False
            x, y, dy = at
            slot = min(free, key=lambda s: (s in tried, abs(self.vis.bench_drag_xy(s)[0] - x)))
            tried.append(slot)
            return self.carry(x, y, dy, self.vis.bench_drag_xy(slot), 17, .19, k)
        there = lambda: (u := self.unit(uid)) is not None and not u.on_board
        self.aim = dict(do="move", uid=uid, to="hand")
        return self.act("下场", there, gesture, ok=lambda: self.unit(uid) is not None and bool(self.free_bench()), late=SOON, uid=uid)

    def sell(self, uid):
        def gesture(k):
            at = self.spot(uid, k)
            return at is not None and self.carry(*at, SELL_ZONE, 8, .08, k)
        self.prove()
        self.aim = dict(do="sell", uid=uid)
        return self.act("出售", lambda: self.unit(uid) is None, gesture, ok=lambda: self.unit(uid) is None or self.spot(uid) is not None, uid=uid)

    def carry(self, x, y, dy, to, steps, hold, k=0):
        """pick up, bring, let go"""
        try:
            self.lift(x, y, dy, k)
            self.dev.drag_path(x, y - dy, *to, steps=steps, interval=.015)
            self.dev.stop.sleep(hold)
        finally:
            self.dev.touch_up()
        return True

    def equip(self, what, item, uid):
        """An item of the shelf onto an operator, on the field or on the bench. Where both are, memory says, and whether it is worn as well.
        The picture is not asked whether the item is in hand: with five items on the shelf it said no 30 times on end, and every drag was
        given up half way (R13 and R14 of 12-20). A drag without the item in hand does nothing, or opens a panel that clear() closes."""
        def ok():
            u, q = self.unit(uid), self.item(item)
            return u is not None and q is not None and 0 <= q.bag_slot < 5 and (u.on_board or 0 <= u.bench_slot < 10)

        def gesture(k):
            x, y = self.vis.item_xy(self.item(item).bag_slot)
            x, y = x - 8 * k, y - 12 * k
            try:
                self.dev.away = PANEL_AWAY                  # F8, or the operator is gone: not onto somebody else
                self.dev.touch_down(x, y, settle=.08)
                self.dev.drag_path(x, y, x, y - 130, steps=8, interval=.014)
                self.dev.stop.sleep(.34 + .12 * k)          # it comes into the hand and the camera stops
                self.mem.poll()
                u = self.unit(uid)                          # it may have been moved while the item was being picked up
                if not ok():
                    return False
                tx, ty = self.vis.drag_xy(u.pos[0] + 7, u.pos[1]) if u.on_board else self.vis.bench_drag_xy(u.bench_slot)
                self.dev.drag_path(x, y - 130, tx, ty, steps=14 + 7 * min(k, 1), interval=.016)
                self.dev.stop.sleep(.18)
                self.dev.away = None
            finally:
                self.dev.touch_up()
            return True
        self.prove()
        self.aim = dict(do="equip", item=item, uid=uid)
        done = self.act(what, lambda: self.item(item) is None, gesture, ok=ok, uid=uid, late=SOON, meant=("item", item))
        if done:
            self.dev.stop.sleep(.20)                        # a button does not take a touch either (12-19: the refresh after it was lost)
            self.calm = time.monotonic() + REST - .20
        return done

    def ring_dark(self):
        """The ring around 铃兰's portrait is out for half a second on end. It is out with nobody on the field as well, so this alone proves nothing."""
        for _ in range(12):
            self.mem.poll()
            img = self.dev.shot()
            if self.vis.sync_timeout(img):
                raise SyncTimeout
            if self.vis.has_band_command_ready(img) or not self.mem.state.command_usable:
                return False
            self.dev.stop.sleep(.04)
        return True

    def command(self, uid, cid):
        """铃兰's command, from her portrait onto an operator. True: used now. "gone": it had been used already. False: not used.
        Memory says whether it can be used and whether it has been. The ring is asked only when memory shows no answer to the drag."""
        self.prove()
        self.aim = dict(do="command", uid=uid)
        self.passed = None
        for k in range(3):
            st = self.look()
            u = self.unit(uid)
            if not st.command_usable:
                return "gone" if not k else True
            if u is None or u.chess_id != cid:
                self.log("[铃兰指令] 目标已变化，不放了")
                return False
            self.settle(uid)
            if k:
                self.dev.tap(*PANEL_AWAY, wait=.12)
            before = self.clear()
            lit = self.vis.has_band_command_ready(before)
            self.look()
            at = self.spot(uid, k)
            if at is None:
                return False
            x, y = at[0], at[1] - (0 if u.on_board else 18)
            try:
                self.dev.away = PANEL_AWAY
                self.dev.touch_down(*PORTRAIT, settle=.14)
                self.dev.drag_path(*PORTRAIT, x, y, steps=18, interval=.020)
                self.dev.stop.sleep(.18)
                self.dev.away = None
            finally:
                self.dev.touch_up()
            worked = self.wait(lambda: not self.mem.state.command_usable, LATE if lit else SOON)
            self._learn(worked)
            self.told = time.monotonic()
            self.record("suzuran_cmd", f"铃兰 → #{uid} @({x},{y})", worked, before, self.dev.shot())
            if worked:
                return True
            if self.ring_dark():                            # used up, and memory does not say so: now by this drag, or before it
                if lit:
                    return True
                if k:
                    return "gone"
            self.log(f"[铃兰指令] 第 {k + 1} 次在内存里没有结果，重来")
        return False

    # ---- summons: listed under the uid of their owner
    def place_summon(self, uid, r, c, d):
        stands = lambda: self.summon(uid, (r, c)) is not None

        def gesture(k):
            q = self.summon(uid)
            x, y = self.vis.bench_xy(q[5])
            try:
                self.lift(int(x), int(y) - 8 * k, 200, k)
                px, py = self.vis.drag_xy(r, c)
                self.dev.drag_path(x, y - 8 * k - 200, px, py, steps=12 + 4 * k, interval=.015)
                self.let_go(px, py, d, stands, summon=True) # no diamond for a wolf: the shop is back at once, and memory a moment later
            finally:
                self.dev.touch_up()
        self.aim = dict(do="move", summon=uid, to=(r, c), dir=d)
        return self.act("召唤物", stands, gesture, ok=lambda: (q := self.summon(uid)) is not None and not q[1] and 0 <= q[5] < 10, late=SOON, meant=("summon", uid))

    def take_summon(self, uid, at):
        home = lambda: self.summon(uid, at) is None

        def gesture(k):
            q, free = self.summon(uid, at), self.free_bench()
            x, y = (int(v) for v in self.vis.normal_xy(q[2] + 7, q[3]))
            slot = min(free, key=lambda s: abs(self.vis.bench_drag_xy(s)[0] - x))
            return self.carry(x, y - 12 * k, -105 if q[2] + 7 >= 11 else 130, self.vis.bench_drag_xy(slot), 17, .18, k)
        self.aim = dict(do="move", summon=uid, to="hand")
        return self.act("收回召唤物", home, gesture, ok=lambda: bool(self.free_bench()), late=SOON, meant=("summon", uid))

    # ---- the camera of a leader round
    def camera(self, rnd, boss_camera):
        """R14 and R15 pan the view by 56 px to the leader's side. His health bar tells the side; two of the leaders have none, and then it is
        the right one, as it was in every game so far. On the wrong side every grasp takes the neighbour: memory sees it, and prove() turns
        it round. The green tiles are not asked any more: they told the wrong side in all three rounds in which they were (12-20)."""
        v = self.vis
        self.off, self.proven, self.tests = 0, False, 0
        if rnd < 14:
            if v.cam[0] or v.dcam[0]:
                v.reset_camera()
            return
        for _ in range(3):
            img = self.clear()
            if v.boss_bar_side(img) is not None:
                break
            self.dev.stop.sleep(.1)
        v.cam, v.dcam = [0., 0.], [0., 0.]
        boss_camera(img, rnd)

    # ---- the fight, and the three cards before a prep
    def ready(self, same):
        """Presses 准备就绪 until the fight begins. False: the board is no longer the one that was laid out."""
        for n in range(8):
            if n:                                           # CONFIRM_READY without a question opens the panel of an operator
                self.dev.tap(*PANEL_AWAY, wait=.15)
            self.ripe()
            # A swipe that met no diamond drags whoever stands there, and memory shows it up to a second later: with a wrong eye a fight
            # began on such a board (offline, 12-20). So the last look comes after the answer to the last swipe.
            self.dev.stop.sleep(max(0., self.swiped + 1.5 - time.monotonic()))
            self.look()
            if not same():
                return False
            self.dev.tap(*READY_BTN)
            at = time.monotonic()
            while time.monotonic() < at + 4:
                self.mem.poll()
                st = self.mem.state
                if self.mem.ready and (st.phase != 3 or st.round_num != self.rnd):
                    self._learn(True)
                    return True
                img = self.dev.shot()
                asks = self.vis.detect_phase(img)[0] == "confirm_ready"        # raises SyncTimeout
                if asks or n and time.monotonic() - at > 1.2 and not self.vis.is_shop_open(img):      # or it asks, and is not recognised
                    if not same():
                        return False
                    self.dev.tap(*CONFIRM_READY, wait=.35)
                self.dev.stop.sleep(.08)
            self._learn(False)
            self.record("action", "准备就绪", False, self.seen, img)
            self.log("[准备] 4 秒没有开战，再按一次")
        raise Redo("按了 8 次准备都没有开战")

    def choose(self, i, same, confirmed):
        """Card i of the three. confirmed() is called right before the touch that settles it. That there are three cards memory says; the
        picture is waited for, because they come in one after the other, but not for ever."""
        x, came = (480, 960, 1440)[i], time.monotonic()
        for _ in range(6):
            while same() and self.vis.detect_phase(self.dev.shot())[0] != "tactical_choice" and time.monotonic() - came < 3.:
                self.dev.stop.sleep(.15)
            if not same():
                return
            self.dev.tap(x, 520, wait=.3)
            self.dev.wait_until(lambda im: bool(self.vis.choice_confirm(im, i)), timeout=1.2, poll=.05)
            if not same():
                return
            self.dev.stop.sleep(.3)                         # the card is still on its way up and does not take a touch (both times on 12-19)
            confirmed()
            for _ in range(4):                              # once it is taken the button goes away, so a second touch cannot choose again
                self.dev.tap(*(self.vis.choice_confirm(self.dev.shot(), i) or (x + 21, 731)))        # it always comes up in the same place
                if self.wait(lambda: not same(), 1.2):
                    return
            self.log("[三选一] 没有结果，再选一次")
            self.dev.tap(*RESYNC, wait=.5)                  # a TIME_OUT that is not recognised; on the cards it meets nothing, or the button of the one that is chosen
        raise Redo("三选一没有选上")
