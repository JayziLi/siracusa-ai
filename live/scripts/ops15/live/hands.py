"""Every touch of a prep goes through here, and all in the same way: look in memory, clear the screen, one gesture, look in memory again.

A gesture that did nothing is no reason to stop: memory says so and it is made again. Nothing is remembered about the screen between two
gestures and no coordinate is kept: where an operator stands is asked from memory right before it is touched.

  Redo    what was being done no longer fits (the round is over, memory is gone, somebody else moved): back to the main loop, look again
  Hold    only the user can settle it; the main loop says so, waits and goes on by itself as soon as it is settled

The times in the gestures belong to the client's own animations (recording of 12-18): the camera stands still 240-310 ms after a pick-up,
the shop is back 390-510 ms after a facing swipe, and looks collapsed for 0.2-0.33 s of them (181 drags). A card that is chosen in the shop
opens the same panel as an operator that is touched; it goes by itself after the purchase. The server answers after 0.2-0.8 s, now and then
after 3 s. Memory has its answer before the client has dealt with it: for 0.1-0.3 s more the client takes no touch. What was grasped
within 0.17 s of the answer stayed where it was (11 of 11), later never; buttons that were tapped within 0.25 s of it now and then did
nothing (8 in three games). When the answer is slow a dark band, 正在提交反馈至神经……, lies over the shop until then (recordings of 12-19)."""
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


class Redo(Exception):
    pass


class Hold(Exception):
    pass


def cell_of(u):
    return (u.pos[0] + 7, u.pos[1], DIRS[u.facing & 3]) if u.on_board and u.pos is not None else None


class Hands:
    def __init__(self, dev, vis, mem, live, log, cells, summons):
        self.dev, self.vis, self.mem, self.live, self.log = dev, vis, mem, live, log
        self.cells, self.summons = cells, summons       # uid -> the tiles it may stand on; () -> the summons that memory lists
        self.rnd, self.last, self.sure = 0, None, True  # last: where a unit was let go; sure: the side of the camera is known
        self.missed, self.sent, self.seen = {}, False, None         # uid -> drags in a row without a result; the last one may still be answered; the last clean picture
        self.record = lambda *a, **k: None
        self.lifted = -1e9                              # when something was last picked up
        self.calm = -1e9                                # no drag before this
        self.told = -1e9                                # when memory last showed the answer to a purchase, a drag or the command
        self.aim = None                                 # what is being done: the trial compares it with what the server was asked for

    def begin(self, rnd, boss_camera):
        """a prep begins, or goes on after an interruption"""
        self.rnd, self.missed, self.sent = rnd, {}, False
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
            return "busy" if v.submitting(img) else "panel" if v.has_blue_hp_bar(img) else "open"
        if v.cancel_button(img):
            return "diamond"
        if v.is_shop_collapsed(img):
            return "down"
        if v.is_holding_unit(img):
            return "holding"
        return "panel" if v.has_blue_hp_bar(img) else "other"

    def clear(self):
        """The screen from which every gesture starts: the shop is up, nothing is held, no diamond, no panel. One picture when all is well."""
        began, since, taps, last, same = time.monotonic(), {}, 0, None, 0
        while True:
            img = self.dev.shot()
            if self.vis.sync_timeout(img):
                raise SyncTimeout
            now, what, tap = time.monotonic(), self.what(img), None
            since = {what: since.get(what, now)}                # since when the screen has looked like this
            if what == "panel" and last == "关掉干员详情" and same >= 3 and self.vis.is_shop_open(img):
                self.log("[清屏] 关了三次还像有干员详情，商店开着，按误判处理")
                what = "open"
            if what == "busy" and now - since[what] > 4.:
                self.log("[清屏] “正在提交”的遮罩 4 秒没有消失，按误判处理")
                what = "open"
            if what == "open":
                self.seen = img
                return img
            if what == "panel" and now - since[what] >= .5 or same >= 2 and last != "关掉干员详情":   # or the same thing twice for nothing: a panel that is not recognised
                tap = PANEL_AWAY, "关掉干员详情"
            elif what == "diamond":
                tap = self.vis.cancel_button(img), "关掉残留的朝向框"
            elif what == "down":
                if now - since[what] >= .6:                     # on its way up it looks the same
                    tap = SHOP_HANDLE, "展开商店"
            elif what == "holding":
                # a diamond whose 点击取消 is not recognised: any direction ends it. Nothing has been picked up: a picture between
                # two rounds that only looks like it (隐秘核心已解锁, 12-19)
                if now - since[what] >= (1.2 if now - self.lifted < 10 else 6.):
                    since = {}
                    self.log("[清屏] 画面停在选朝向，划一下结束")
                    self.swipe(*(self.last or NEUTRAL), "RIGHT")
                    continue
            elif now - began > 1.5:
                page = self.vis.detect_phase(img)[0]
                if page == "confirm_ready":
                    tap = CANCEL_READY, "关掉准备确认框"
                elif page not in ("unknown", "prep") or now - began > 12:       # the late rounds take 8-11 s to open
                    raise Redo(f"画面不是休整界面（{page}）")
            if tap:
                taps += 1
                if taps > 12:
                    raise Redo(f"画面清不干净：{tap[1]}")
                last, same, since = tap[1], same + 1 if tap[1] == last else 1, {}
                self.log(f"[清屏] {tap[1]}")
                self.dev.tap(*tap[0], wait=.22)
                continue
            self.look()
            if now - began > 15:
                raise Redo("商店 15 秒没有回来")
            self.dev.stop.sleep(.03)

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

    def act(self, what, done, gesture, ok=lambda: True, tries=3, late=LATE, tap=False, uid=None, told=True):
        """done(): what memory shows when it has worked. ok(): it still makes sense. gesture(k) -> False if the client has surely not taken it.
        tap: it is a button of the shop, which has to stand still. uid: the operator that it is about. told: its answer keeps the client busy.
        True: done, by memory. False: it was not possible or no longer made sense."""
        for k in range(tries):
            self.look()
            if not tap:
                self.settle(uid)
            if done():
                return True
            if not ok():
                self.log(f"[{what}] 局面已变化，不做了")
                return False
            self.ripe() if tap else self.clear()
            self.look()                                     # it may have come true while the screen was being cleared
            if done():
                return True
            if not ok():
                self.log(f"[{what}] 局面已变化，不做了")
                return False
            before = self.seen
            if gesture(k) is False:
                self.log(f"[{what}] 第 {k + 1} 次没有做成，重来")
                worked = False
            else:
                worked = self.wait(done, late)
                if not worked:
                    self.log(f"[{what}] 第 {k + 1} 次在内存里没有结果，重来")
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

    def lift(self, x, y, dy, cells=None):
        """the picture with the unit in hand, the camera standing still; None: nothing was picked up, and the finger is up again"""
        self.lifted = time.monotonic()
        self.dev.touch_down(x, y, settle=.04)
        self.dev.drag_path(x, y, x, y - dy, steps=7, interval=.012)
        ok, img = self.dev.wait_until(self.vis.is_holding_unit, timeout=.45, poll=.03)
        if not ok:
            self.dev.touch_up()
            self.calm = time.monotonic() + REST
            return None
        self.dev.stop.sleep(.10)
        img = self.dev.shot()
        if cells and self.vis.dcam_needs_fit:
            self.vis.fit_dcam(img, sorted(cells))
            seen, book = self.vis.dcam[0], self.vis.cam[0]
            self.sure = True
            if abs(seen) >= 12 and seen * book < 0:         # a leader round pans the other way than was thought: another one is in hand
                self.log(f"[镜头] 首领回合实际往另一侧平移（{seen:+.0f}），改正后重来")
                self.vis.cam[0] = -book
                self.last = x, y - dy
                self.dev.touch_up()
                self.dev.stop.sleep(.25)
                return None
        return img

    def tile(self, img, r, c):
        """the centre of a tile in the view with a unit in hand; moved to the middle of the green when that is a little beside"""
        px, py = self.vis.drag_xy(r, c)
        if not self.vis.greenish(img, (px, py)):
            near = [t for t in self.vis.green_tiles(img) if abs(t[0] - px) < 50 and abs(t[1] - py) < 40]
            if near:
                return min(near, key=lambda t: (t[0] - px) ** 2 + (t[1] - py) ** 2)
        return px, py

    def swipe(self, x, y, d, k=0):
        vx, vy = {"RIGHT": (1, 0), "LEFT": (-1, 0), "UP": (0, -1), "DOWN": (0, 1)}[d]
        far = 260 + 60 * k
        ex, ey = max(20, min(1900, x + vx * far)), max(20, min(1060, y + vy * far))
        try:
            self.dev.touch_down(x, y, settle=.04)
            self.dev.drag_path(x, y, ex, ey, steps=8, interval=.012)
            self.dev.stop.sleep(.08)
        finally:
            self.dev.touch_up()

    def let_go(self, px, py, d, done):
        """The unit hangs over (px, py): drop it, give its direction. Returns whether memory shows done()."""
        self.dev.stop.sleep(.10)
        self.dev.touch_up()
        self.last = px, py
        ok, img = self.dev.wait_until(lambda im: self.vis.in_facing_mode(im) or self.vis.is_shop_open(im), timeout=1.3, poll=.03)
        if not ok or not self.vis.in_facing_mode(img):      # it flew back, or the screen is something else: clear() sorts it out
            return False
        for k in range(4):
            self.swipe(px, py, d, k)
            self.sent = True
            end = time.monotonic() + .30
            while time.monotonic() < end:
                self.mem.poll()
                if done():
                    return True
                self.dev.stop.sleep(.03)
            img = self.dev.shot()
            if self.vis.sync_timeout(img):
                raise SyncTimeout
            if not self.vis.in_facing_mode(img):            # the direction was taken: the answer is on its way
                return self.wait(done, SOON)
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
        k = self.missed.get(uid, 0)
        self.seen = None
        said = self._put(uid, r, c, d, k % 3)
        self.missed[uid] = 0 if said == "ok" else k + 1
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
        self.clear()
        self.look()
        if self.unit(uid) is None:
            return "gone"
        at = self.spot(uid, k)
        if at is None:
            return "gone"
        x, y, dy = at
        try:
            img = self.lift(x, y, dy, self.cells(uid))
            if img is None:
                return "miss"
            px, py = self.tile(img, r, c)
            self.dev.drag_path(x, y - dy, px, py, steps=11, interval=.014)
            return "ok" if self.let_go(px, py, d, there) else "miss"
        finally:
            self.dev.touch_up()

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
            return self.carry(x, y, dy, self.vis.bench_drag_xy(slot), 17, .19, uid)
        there = lambda: (u := self.unit(uid)) is not None and not u.on_board
        self.aim = dict(do="move", uid=uid, to="hand")
        return self.act("下场", there, gesture, ok=lambda: self.unit(uid) is not None and bool(self.free_bench()), late=SOON)

    def sell(self, uid):
        def gesture(k):
            at = self.spot(uid, k)
            return at is not None and self.carry(*at, SELL_ZONE, 8, .08, uid)
        self.aim = dict(do="sell", uid=uid)
        return self.act("出售", lambda: self.unit(uid) is None, gesture, ok=lambda: self.unit(uid) is None or self.spot(uid) is not None, uid=uid)

    def carry(self, x, y, dy, to, steps, hold, uid=None):
        """pick up, bring, let go"""
        try:
            if self.lift(x, y, dy, uid is not None and self.cells(uid)) is None:
                return False
            self.dev.drag_path(x, y - dy, *to, steps=steps, interval=.015)
            self.dev.stop.sleep(hold)
        finally:
            self.dev.touch_up()
        return True

    def equip(self, what, item, uid):
        """an item of the shelf onto an operator, on the field or on the bench"""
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
                self.dev.stop.sleep(.20)
                held, _ = self.dev.wait_until(self.vis.holding_equipment, timeout=.5, poll=.04)
                if not held:
                    # Let go over nothing. Over the operator below it was a click on that one, and the next touch did no more than end it:
                    # six tries in a row failed that way (R14 and R15 of 12-19).
                    self.dev.drag_path(x, y - 130, *PANEL_AWAY, steps=9, interval=.014)
                    self.calm = time.monotonic() + REST + .15
                    return False
                self.dev.stop.sleep(.10)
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
        self.aim = dict(do="equip", item=item, uid=uid)
        done = self.act(what, lambda: self.item(item) is None, gesture, ok=ok, uid=uid)
        if done:
            self.dev.stop.sleep(.20)                        # a button does not take a touch either (12-19: the refresh after it was lost)
            self.calm = time.monotonic() + REST - .20
        return done

    def ring_out(self, timeout):
        """The ring around 铃兰's portrait is out for half a second on end: the command is used up, also when memory has not said so yet."""
        dark, end = 0, time.monotonic() + timeout
        while True:
            self.mem.poll()
            if not self.mem.state.command_usable:
                return True
            img = self.dev.shot()
            if self.vis.sync_timeout(img):
                raise SyncTimeout
            dark = dark + 1 if self.vis.is_shop_open(img) and not self.vis.has_band_command_ready(img) else 0
            if dark >= 12:
                return True
            if time.monotonic() >= end and not dark:
                return False
            self.dev.stop.sleep(.04)

    def command(self, uid, cid):
        """铃兰's command, from her portrait onto an operator. True: used now. "gone": it had been used already. False: not used."""
        self.aim = dict(do="command", uid=uid)
        for k in range(3):
            st = self.look()
            u = self.unit(uid)
            if not st.command_usable:
                return "gone" if not k else True
            if u is None or u.chess_id != cid:
                self.log("[铃兰指令] 目标已变化，不放了")
                return False
            self.settle(uid)
            before = self.clear()
            if not self.vis.has_band_command_ready(before) and self.ring_out(.5):
                return "gone" if not k else True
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
            worked = self.ring_out(LATE)
            self.told = time.monotonic()
            self.record("suzuran_cmd", f"铃兰 → #{uid} @({x},{y})", worked, before, self.dev.shot())
            if worked:
                return True
            self.log(f"[铃兰指令] 第 {k + 1} 次在内存里没有结果，重来")
        return False

    # ---- summons: listed under the uid of their owner
    def place_summon(self, uid, r, c, d):
        stands = lambda: self.summon(uid, (r, c)) is not None

        def gesture(k):
            q = self.summon(uid)
            x, y = self.vis.bench_xy(q[5])
            try:
                img = self.lift(int(x), int(y) - 8 * k, 200)
                if img is None:
                    return False
                px, py = self.vis.drag_xy(r, c)
                self.dev.drag_path(x, y - 8 * k - 200, px, py, steps=12 + 4 * k, interval=.015)
                self.let_go(px, py, d, stands)              # no diamond for a wolf: the shop is back at once, and memory a moment later
            finally:
                self.dev.touch_up()
        self.aim = dict(do="move", summon=uid, to=(r, c), dir=d)
        return self.act("召唤物", stands, gesture, ok=lambda: (q := self.summon(uid)) is not None and not q[1] and 0 <= q[5] < 10, late=SOON)

    def take_summon(self, uid, at):
        home = lambda: self.summon(uid, at) is None

        def gesture(k):
            q, free = self.summon(uid, at), self.free_bench()
            x, y = (int(v) for v in self.vis.normal_xy(q[2] + 7, q[3]))
            slot = min(free, key=lambda s: abs(self.vis.bench_drag_xy(s)[0] - x))
            return self.carry(x, y - 12 * k, -105 if q[2] + 7 >= 11 else 130, self.vis.bench_drag_xy(slot), 17, .18)
        self.aim = dict(do="move", summon=uid, to="hand")
        return self.act("收回召唤物", home, gesture, ok=lambda: bool(self.free_bench()), late=SOON)

    # ---- the camera of a leader round
    def camera(self, rnd, boss_camera):
        """R14 and R15 pan the view by 56 px to the leader's side. His health bar tells the side; when it is not seen, a unit is picked up
        once and the green tiles tell. On the wrong side every grasp would take the neighbour."""
        v = self.vis
        self.sure = True
        if rnd < 14:
            if v.cam[0] or v.dcam[0]:
                v.reset_camera()
            return
        for _ in range(8):
            img = self.clear()
            if v.boss_bar_side(img) is not None:
                break
            self.dev.stop.sleep(.1)
        else:
            self.sure = False
        v.cam, v.dcam = [0., 0.], [0., 0.]
        boss_camera(img, rnd)
        if self.sure:
            return
        for k in range(6):
            st = self.look()
            u = next((u for u in st.units if u.on_board and u.pos), None) or next((u for u in st.units if 0 <= u.bench_slot < 10), None)
            if u is None or self.sure:
                return
            self.clear()
            x, y, dy = self.spot(u.uid)
            try:
                if self.lift(x, y, dy, self.cells(u.uid)) is not None:
                    self.last = x, y - dy
                    self.dev.drag_path(x, y - dy, x, y, steps=6, interval=.012)
            finally:
                self.dev.touch_up()
            self.dev.stop.sleep(.25)

    # ---- the fight, and the three cards before a prep
    def ready(self, same):
        """Presses 准备就绪 until the fight begins. False: the board is no longer the one that was laid out."""
        for _ in range(8):
            self.clear()
            self.look()
            if not same():
                return False
            self.dev.tap(*READY_BTN)
            end = time.monotonic() + 4
            while time.monotonic() < end:
                self.mem.poll()
                st = self.mem.state
                if self.mem.ready and (st.phase != 3 or st.round_num != self.rnd):
                    return True
                if self.vis.detect_phase(self.dev.shot())[0] == "confirm_ready":        # raises SyncTimeout
                    if not same():
                        return False
                    self.dev.tap(*CONFIRM_READY, wait=.35)
                self.dev.stop.sleep(.08)
            self.log("[准备] 4 秒没有开战，再按一次")
        raise Redo("按了 8 次准备都没有开战")

    def choose(self, i, same, confirmed):
        """card i of the three. confirmed() is called right before the touch that settles it"""
        x = (480, 960, 1440)[i]
        for _ in range(6):
            if not same():
                return
            if self.vis.detect_phase(self.dev.shot())[0] != "tactical_choice":
                self.dev.stop.sleep(.25)
                continue
            self.dev.tap(x, 520, wait=.3)
            ok, img = self.dev.wait_until(lambda im: bool(self.vis.choice_confirm(im, i)), timeout=1.2, poll=.05)
            if not ok or not same():
                continue
            self.dev.stop.sleep(.3)                         # the card is still on its way up and does not take a touch (both times on 12-19)
            confirmed()
            for _ in range(4):                              # once it is taken the button goes away, so a second touch cannot choose again
                at = self.vis.choice_confirm(self.dev.shot(), i)
                if at:
                    self.dev.tap(*at)
                if self.wait(lambda: not same(), 1.2):
                    return
            self.log("[三选一] 没有结果，再选一次")
        raise Redo("三选一没有选上")
