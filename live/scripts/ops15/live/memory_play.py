"""One game from the opening to its result: which page is on the screen, what memory says, one thing to do, and round again.

Nothing that goes wrong ends the game. Whatever was under way is dropped, and the loop looks at the screen and at memory and goes on from what
it finds. Only F8 or the STOP file end it (StopRequested); a model process that is gone ends this process, and the console starts it again."""
import json
import time
import traceback

import live_agent as live
from mumu_io import StopRequested
from fixed_ui import SyncTimeout
from hands import Hold, Redo
from runtime import BAND, MAIN, RUN
from vision import LP_BOX, ROUND_BOX
import resume

OPENING = {"solo", "difficulty", "briefing", "strategy_select", "diy_squad", "reconnect"}
RESYNC = 960, 736               # the button of the TIME_OUT dialog
CONTINUE = 1673, 990            # the button of the result
NO_GAME = "内存里没有本局，画面也认不出来。正在战斗就等它打完；游戏没开就请打开游戏，停在个人模拟的界面，它会自己接着做"


class Restart(Exception):
    """this process cannot go on, a new one can"""


def check_match(st):
    if st.mode_id != "mode_single_20" or st.band_id != BAND:
        raise Hold(f"需要规程 20 铃兰(band_gain)，实际读到 {st.mode_id!r} / {st.band_id!r}，不操作")
    if MAIN not in st.active_bond_pool or MAIN in st.banned_bonds:
        raise Hold("本局叙拉古不可用，不操作")


class MemoryPlay:
    g = None                    # the book of this game
    _dec = None                 # the connection for which the book has been looked at
    _page, _page_at, _tapped, _searched = None, 0., 0., 0
    _down, _told, _rescan = None, False, 0.
    _linked = _fighting = False                 # a connection that is alive has been found; the last that memory told was a fight
    _solo = False               # this process itself has opened 个人模拟
    _unknown = _cards = None
    _argued = 0, 0, 0           # (round of memory, round on the screen, how often memory was looked for again because of it)
    _fails, _last_fail = 0, 0.
    _held, _held_at = None, 0.
    _knocks, _knocked = 0, 0.                   # how often, and when last, the button of a lost server was tapped while memory was gone
    _synced = _shown = ()                       # _shown: round, phase and since when memory has shown them

    # ------------------------------------------------------------------------------------------------ the loop
    def play_match(self):
        self.g = self._dec = self._page = self._unknown = self._held = self._cards = None
        self._fails, self._synced = 0, ()
        while True:
            try:
                self.dev.stop.check()
                out = self.step()
                if out:
                    return out
            except StopRequested:
                raise
            except SyncTimeout:
                self.resync()
            except Redo as e:
                self.again(str(e))
            except Hold as e:
                self.hold(str(e))
            except Restart:
                raise
            except Exception as e:
                self.mishap(e)

    def moved_on(self):
        """something has worked: what went wrong before does not count any more"""
        self._fails, self._held = 0, None

    def again(self, why):
        live.log(f"[重看局面] {why}")
        self._fail()
        self.dev.stop.sleep(min(5., .15 * 2 ** min(self._fails, 6)))
        if self._fails in (12, 40):
            self.alert("stuck", f"同一处反复重来 {self._fails} 次：{why}")

    def hold(self, why):
        """waits for the user: says it at once and every minute, and looks again every second"""
        now = time.monotonic()
        if self._held != why:
            self._held, self._held_at = why, now
            live.log(f"⏸ [等你处理] {why}。处理好会自动继续")
            self.alert("hold", why)
        elif now - self._held_at >= 60:
            self._held_at = now
            live.log(f"⏸ [还在等] {why}")
        self.dev.stop.sleep(1.)

    def mishap(self, e):
        self._fail()
        live.log(f"✖ [出错，自动重来 {self._fails}] {e!r}\n{traceback.format_exc()[-1500:]}")
        try:
            self.dev.touch_up()
            live.save_debug(self.dev.shot(), "mishap")
        except StopRequested:
            raise
        except Exception:
            pass
        if self._fails == 3:
            self.alert("mishap", f"连续出错 3 次，重启摆位桥：{e!r}"[:300])
            self.bridge.close()
        if self._fails >= 6 or "模型进程已退出" in str(e):
            self.alert("restart", f"连续出错 {self._fails} 次，换一个进程重来：{e!r}"[:300])
            raise Restart(repr(e)[:300])
        self.dev.stop.sleep(min(20., 2. ** self._fails / 2))

    def _fail(self):
        now = time.monotonic()
        self._fails = self._fails + 1 if now - self._last_fail < 120 else 1
        self._last_fail = now

    def resync(self):
        """TIME_OUT: the client has lost the server. Its own button loads the match again; what was under way is looked up afterwards."""
        now = time.monotonic()
        self._synced = (*(t for t in self._synced if now - t < 120), now)
        live.log(f"[网络恢复] 确认 TIME_OUT，点重新同步（两分钟内第 {len(self._synced)} 次），之后重新核对局面")
        if len(self._synced) == 4:
            self.alert("network", "两分钟内第 4 次 TIME_OUT，放慢重试")
        self.dev.stop.sleep(0. if len(self._synced) < 4 else 8.)
        self.dev.tap(*RESYNC, wait=1.)
        self.vis.reset_cache()
        self.mem.reset_match(start_bg=False)
        self._dec = None
        for _ in range(12):
            if not self.vis.sync_timeout(self.dev.shot()):
                return
            self.dev.stop.sleep(.5)

    # ------------------------------------------------------------------------------------------------ one step
    def step(self):
        img = self.dev.shot()
        page, info = self.vis.detect_phase(img)                  # raises SyncTimeout
        if page in ("result", "relogin"):                       # the end of the book hangs on it: one picture is not enough
            self.dev.stop.sleep(.25)
            img = self.dev.shot()
            again, info = self.vis.detect_phase(img)
            if again != page:
                return
        if page == "result":
            return self.result(img, info)
        if page == "relogin":
            raise Hold("游戏停在登录界面（可能在别处登录了），请你登录")
        if page in OPENING:
            return self.opening_page(page, img)
        self._page = None
        if not self.connected(img, page):
            self._knock(page)
            self.dev.stop.sleep(.3)
            return
        self._knocks = 0
        self.mem.poll()
        st = self.mem.state
        self._fighting = st.phase not in (2, 3)
        if self._fighting:
            self._unknown = None
            now = time.monotonic()
            if self._shown[:2] != (st.round_num, st.phase):
                self._shown = st.round_num, st.phase, now
            elif now - self._shown[2] > 300:                    # no fight is that long: the client has lost the server, and its dialog is not recognised
                self._shown = st.round_num, st.phase, now - 240
                live.log("[网络恢复] 内存停在战斗里超过 5 分钟，点一下重新同步的位置")
                self.dev.tap(*RESYNC, wait=1.)
            self.battle_frame(self.g, img)
            self.dev.stop.sleep(.25)
            return
        g = self.book()
        if self._odd(st.round_num, info.get("round"), page):
            self.dev.stop.sleep(.2)
            return
        self._settle_draft(g)
        if st.phase == 2:
            self._cards = self._cards or time.monotonic()
            if page == "tactical_choice" or time.monotonic() - self._cards > 12:         # memory says that the cards lie there
                self.handle_tactical_choice(g)
                self.moved_on()
                self._cards = None
            else:
                self.dev.stop.sleep(.1)
            return
        self._cards = None
        self.prep(g)
        self.moved_on()

    def _knock(self, page):
        """Memory was lost in the middle of a match of this very process, and the screen shows nothing that is known: it may be a TIME_OUT that
        is not recognised, and that one waits for a touch for ever. Three times at the most: somebody may have left the game instead. While a
        connection lives there is no such dialog, and a fight goes on without memory: on 12-21 the client had connected again by itself in the
        middle of round 14, and two touches went into the fight."""
        now = time.monotonic()
        if self._linked or self._down is None or now - self._down <= (60 if self._fighting else 12):
            return
        if page == "unknown" and self.g and not self.g.get("result") and now - self._knocked > 15 and self._knocks < 3:
            self._knocks, self._knocked = self._knocks + 1, now
            live.log(f"[网络恢复] 内存断开 {now - self._down:.0f} 秒，画面也认不出来，点一下重新同步的位置（{self._knocks}/3）")
            self.dev.tap(*RESYNC, wait=1.)

    def _odd(self, rnd, shown, page):
        """Memory is ahead of the screen while a round opens, and the rest of an old game can lie in it. True: wait."""
        now = time.monotonic()
        if page == "unknown" or page == "tactical_choice" and self.mem.state.phase == 3 or shown not in (None, rnd):
            self._unknown = self._unknown or now
            if shown not in (None, rnd) and now - self._unknown > 6:
                key = rnd, shown
                n = self._argued[2] if self._argued[:2] == key else 0
                if n >= 3:                                      # found three times over, and always the same: it is the number that is misread
                    return False
                self._argued = *key, n + 1
                live.log(f"[MEM] 内存是第 {rnd} 回合，画面是第 {shown} 回合，重新定位内存")
                self._unknown = None
                self.mem.reset_match(start_bg=True)
                self._dec = None
                return True
            return now - self._unknown < (1.2 if page == "unknown" else 15.)
        self._unknown = None
        return False

    # ------------------------------------------------------------------------------------------------ memory
    def connected(self, img, page):
        """Does memory tell this game from its opening to now? Nothing is touched before."""
        mem, now = self.mem, time.monotonic()
        self._linked = bool(mem.ensure_attached())
        if not self._linked:
            self._rescan = now                                  # the round gets its 15 s from the moment the connection is found, not from its loss
            if self.g and not self.g.get("result"):
                mem._scan_backoff = 0.                          # a match is waiting: look for it every 15 s, not ever more seldom
            return self._no_memory("内存未连接" if page != "unknown" else NO_GAME, now)
        if not mem.state.round_num:
            x = None
            if page == "prep":
                x = resume.prep_on_screen(mem.dec, self.vis.digits.read(img, ROUND_BOX, dark=True), self.vis.digits.read(img, LP_BOX), self.vis.read_gold(img))
                if x is None:
                    book = self.g or self.load_state() or {}
                    x = resume.prep_in_memory(mem.dec, self.vis.digits.read(img, LP_BOX), self.vis.read_gold(img), least=0 if book.get("result") else int(book.get("round_done", 0)))
            if x is None:
                if self._down is not None and now - max(self._down, self._rescan) > 15:
                    self._rescan = now
                    live.log("[续局] 仍缺回合同步，重新定位一次内存")
                    mem.reset_match(start_bg=True)
                return self._no_memory("内存已连接，缺回合同步（你随便买一张或拖一个干员，它就能接上）" if page == "prep" else "内存已连接，还没有本局的回合信息" if page != "unknown" else NO_GAME, now)
            mem.dec.state = x
            mem.dec.pending_sync.clear()
            live.log(f"[续局核对] 按画面确认 R{x.round_num} 休整，生命 {x.lp}，资金 {x.funds}，{len(x.units)} 人")
        st = mem.state
        if not st.mode_id and st.phase in (2, 3):
            if not resume.opening(st, self.g or self.load_state() or {}, mem.pid, self.cat.base_of):
                raise Hold("内存里已经没有本局的开局信息，存档也对不上这一局。请在游戏里退出再重新连接本局（或手动打完）")
            live.log(f"[续局核对] R{st.round_num} 开局信息已从存档恢复")
        if st.mode_id:
            check_match(st)
        if self._down is not None:
            live.log(f"[MEM] 内存已恢复（断开 {now - self._down:.0f}s），继续")
        self._down, self._told = None, False
        return True

    def _no_memory(self, why, now):
        if self._down is None:
            self._down, self._rescan = now, now
            live.log(f"[MEM] {why}：不操作，等它")
        elif not self._told and now - self._down > live.MEM_ALERT_S:
            self._told = True
            self.alert("mem_down", f"已经 {live.MEM_ALERT_S:.0f} 秒：{why}。期间不操作")
            live.log(f"[MEM] 已经 {live.MEM_ALERT_S:.0f} 秒：{why}，已写告警，继续等")
        return False

    def book(self):
        """The book of this very game: the one in hand, the one on the disk, or a new one"""
        st = self.mem.state
        if self.g is not None and self._dec is self.mem.dec and not self.g.get("result") and st.round_num >= self.g.get("round_done", 0):
            return self.g
        for g in (self.g, self.load_state()):
            if resume.same_game(st, g, self.cat.base_of):
                break
        else:
            g = self._game()
        self.g, self._dec = g, self.mem.dec
        g["pid"] = self.mem.pid
        if st.hidden_boss_id:                                   # for hidden_core() alone, should memory lose it on the way; never for anything else
            g["core15"] = st.hidden_boss_id
        return g

    def _game(self):
        st = self.mem.state
        active = [k for k, v in self.cat.bonds.items() if v.get("isCore") and k not in st.banned_bonds]
        main, second = self.focus.pick_main_and_second(st.boss_id, active, st.banned_bonds)
        game = self.new_state(st.boss_id, main, second, active, st.banned_bonds, band_id=BAND)
        if not self.mem.sync_match_info(game, self.cat, self.focus):
            raise Redo("本局内存信息还不完整")
        game["lp"] = game["start_lp"] = int(st.lp)
        game["shop_level"] = int(st.shop_level)
        game["hidden_boss"] = ""
        game["counters"] = {}
        game["seen_upgrade_uids"] = []
        game["invest_repeat"] = 1
        diy = [c for c in (st.squad_chess_ids or []) if "_diy" in c]
        if diy:
            live.log(f"[提示] 内存检测到自选干员 {diy}；训练时谁都不带，下次开局请清空")
        return game

    # ------------------------------------------------------------------------------------------------ the pages before the first round
    def opening_page(self, page, img):
        """One tap on a page, then the next page is waited for. A tap that got lost is made again after four seconds."""
        now = time.monotonic()
        if page != self._page:
            self._page, self._page_at, self._tapped, self._searched = page, now, 0., 0
        if now - self._page_at < .45 or now - self._tapped < 4 or (page != "strategy_select" and not self.vis.opening_enabled(img)):
            self.dev.stop.sleep(.15)
            return
        if page == "reconnect":
            self.dev.tap(1755, 968, wait=1.)
        else:
            self._opening(page, img)
        self._tapped = time.monotonic()
        self.moved_on()

    def _opening(self, phase, img):
        if phase == "solo":
            self._solo = True
            self.dev.tap(1680, 1000, wait=1.)
        elif phase == "difficulty":
            if not self._solo:
                raise Hold("不能确认这是个人的独立模拟，请退回个人模拟大厅")
            if not self.vis.level20(img):
                raise Hold("没有确认到规程 20，请把规程调到 20")
            self.dev.tap(1718, 990, wait=1.)
        elif phase == "briefing":
            target = self.vis.group(img)
            if not target:
                raise Hold("没有找到唯一的叙拉古组，请手动选含叙拉古的盟约组并确认")
            group, x, y = target
            self.dev.tap((350, 995)[group], 560, wait=.5)
            after = self.dev.shot()
            lit = after[y - 38:y + 38, x - 38:x + 38]
            if self.vis.detect_phase(after)[0] != phase or self.vis.group(after) != target or int(lit[..., 1].mean()) - int(lit[..., 2].mean()) < 35:
                raise Redo("叙拉古组没有高亮，再点一次")
            live.log(f"开局选择第 {group + 1} 组 · 叙拉古")
            self.dev.tap(1685, 988, wait=1.)
            self.mem.reset_match(start_bg=False)
            self.forget()
        elif phase == "strategy_select":
            self.handle_strategy_select()
        elif phase == "diy_squad":
            if not self.vis.squad_empty(img):
                raise Hold("自选编队不是 0/2 + 0/2，请取消自选干员（训练时谁都不带）")
            live.log("[D54] 自选编队核对通过 · 0/2 + 0/2")
            self._solo = False
            self.dev.tap(1685, 985, wait=1.)

    def forget(self):
        """a new match begins: the old book is of no use any more"""
        self.g = self._dec = None
        old = self.load_state()
        if old:
            self.save_state(dict(old, result="left"))

    def handle_strategy_select(self):
        img = self.dev.shot()
        if self.vis.detect_phase(img)[0] != "strategy_select":
            return
        if not self.vis.band_selected(img):
            if self._searched >= 2:                              # the user is at it now: only look
                raise Hold("选中的策略不是「铃兰（御守之力）」，请手动点选铃兰策略")
            self._searched += 1
            if not self.vis.strategy_open(img):                  # any icon opens the panel and moves the grid to where it is looked for
                self.dev.tap(1076, 368, wait=.9)
                img = self.dev.shot()
            for n in range(5):
                hit = self.vis.find_band_in_grid(img)
                if hit:
                    self.dev.tap(hit[0], hit[1], wait=.6)
                    img = self.dev.shot()
                    if self.vis.band_selected(img):
                        break
                if n < 4:
                    self.dev.swipe(700, 780, 700, 320, ms=260, wait=.55)
                    img = self.dev.shot()
            if not self.vis.band_selected(img):
                raise Redo("没有选上铃兰策略，再找一次")
        live.log("策略图标核对通过 · 铃兰（御守之力）")
        self.dev.tap(1680, 992, wait=1.)

    # ------------------------------------------------------------------------------------------------ the three cards
    def handle_tactical_choice(self, g):
        st = self.mem.state
        rnd, ids = st.round_num, tuple(st.choice_ids)
        if st.phase != 2 or len(ids) != 3:
            raise Redo("三选一的三张候选还没读全")
        known = {c["id"]: c for c in self.cat.raw["choiceCards"]}
        cards = [known.get(k) or (dict(kind="item", id=k, name=self.cat.items[k]["name"]) if k in self.cat.items else None) for k in ids]
        if None in cards:
            raise Hold(f"不认识的三选一候选 {ids[cards.index(None)]}，请手动选一张")
        # the whole state, as for a shop decision: v042's rule weighs a card against the board, the bench, the funds and the layers
        self.sync_mem_state(g)
        req, _ = self.build_bridge_state(g, {"cards": []}, {})
        req.update(cmd="draft", cards=[dict(kind=c["kind"], id=c["id"]) for c in cards])
        res = self.bridge.call(req)
        i = res.get("idx") if res.get("ok") else None
        if type(i) is not int or i not in range(3):
            raise RuntimeError(f"模拟器没有给出三选一的位置: {str(res)[:200]}")
        live.log(f"★ [MEM] 三选一 R{rnd} {' / '.join(c['name'] for c in cards)} → 第 {i + 1} 张 ({cards[i]['name']})")

        def same():
            if not self.mem_live():
                raise Redo("内存断开")
            self.mem.poll()
            cur = self.mem.state
            return (cur.phase, cur.round_num, tuple(cur.choice_ids)) == (2, rnd, ids)

        def confirmed():
            g["draft_try"] = {"round": rnd, "kind": cards[i]["kind"], "id": cards[i]["id"], "rounds": cards[i].get("rounds")}
            self.save_state(g)
        self.hands.choose(i, same, confirmed)
        self._settle_draft(g)
        return True

    def _settle_draft(self, g):
        """The card that was confirmed counts once memory has left the draft, also when a TIME_OUT came in between."""
        t, st = g.get("draft_try"), self.mem.state
        if not t or st.phase == 2 and st.round_num == t["round"]:
            return
        g["draft_try"] = None
        if t["kind"] == "bounty" and t["round"] == st.round_num:
            g.setdefault("bounties", []).append({"id": t["id"], "from": t["round"], "to": t["round"] + max(1, int(t.get("rounds") or 1)) - 1})
        self.save_state(g)

    # ------------------------------------------------------------------------------------------------ the end
    def result(self, img, info):
        g = self.g or self.load_state()
        if not g or g.get("result"):
            self.dev.tap(*CONTINUE, wait=1.4)                    # the result of a game that has been written down already
            return None
        done, end = info.get("done"), time.monotonic() + 1.5
        while done and not info["win"] and time.monotonic() < end:      # the marks may be drawn a moment after the title
            self.dev.stop.sleep(.2)
            now = self.dev.shot()
            page, more = self.vis.detect_phase(now)
            if page == "result":
                img, info = now, more
        return self._finish(g, img, info["win"], done)

    def _finish(self, g, img, win, done=False):
        """win: the hidden core is broken, which is what counts here and in training. done: the client calls it 模拟完成, which takes no
        more than round 14."""
        res = self.mem.read_match_result(dump_path=str(RUN / "logs/settle_pkts.jsonl"), vis_hint={"win": win, "done": done})
        if res.get("win") is not None:
            win = res["win"]
        else:
            res["source"] = "result_button"
        g["result"] = "win" if win else "lose"
        g["mem_result"] = {k: res.get(k) for k in ("source", "round_num", "lp", "unknown_cmds")}
        layers = g.get("layers", {})
        sira, swift = int(layers.get(MAIN, 0)), int(layers.get("swiftShip", 0))
        highlight = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "result": g["result"], "round": res.get("round_num"),
            "passed": 15 if win else 14 if done else max(0, int(res.get("round_num") or 1) - 1),
            "lp": res.get("lp") if win else None if done else 0,        # memory keeps the life from before the last fight
            "boss": g.get("boss"), "stage": g.get("stage_guess"), "siracusa_layers": sira, "swift_layers": swift, "layers": layers,
            "highlight_grade": "SSS_VIDEO" if (win and sira >= 450 and swift >= 150) else ("S_WIN" if win else "NO_CORE" if done else "LOSS"),
        }
        try:
            with (RUN / "logs/highlights.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(highlight, ensure_ascii=False) + "\n")
        except OSError:
            pass
        live.save_debug(img, "result")
        live.log(f"===== 本局结束: {'★★★ 通关 ★★★' if win else '前 14 回合通过，隐秘核心没有击破（游戏写“模拟完成”，不算通关）' if done else '失败'} | 叙拉古={sira}层 迅捷={swift}层 | 评级={highlight['highlight_grade']} ({res['source']}) =====")
        self.save_state(g)
        self.mem.reset_match(start_bg=False)
        self.dev.tap(*CONTINUE, wait=1.2)
        return g["result"]

