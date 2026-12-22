"""The console's window (desk.py, desk.html) without a window and without a game. Everything is written into a temporary folder. check.py runs it."""
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import console
import garrison_ui as ui
import desk

AGENT = """
import pathlib, sys, time
here = pathlib.Path(__file__).parent
n = len(list(here.glob("began*")))
(here / f"began{n}").write_text(" ".join(sys.argv[1:]), encoding="utf8")
print("[00:00:00] ========== 开始第 1/2 局 | 审计目录=x ==========", flush=True)
CODE
"""


def server_of(test, d):
    httpd, url = desk.serve(d)
    test.addCleanup(httpd.server_close)
    test.addCleanup(httpd.shutdown)
    return httpd, url


class BookTests(unittest.TestCase):
    def book(self, *lines):
        b = desk.Book()
        for x in lines:
            b.read(x)
        return b

    def test_rounds_and_core(self):
        b = self.book("[18:27:34] ★ [掉血核对] R8 模拟器预测掉血=平均 0.0（实机规则 16 次，0～0；训练规则平均 0.0） | 实际掉血=2 (HP 20→18)",
                      "[18:44:40] [隐秘核心] 场上是 假想敌：胄（boss_8），第 15 回合按它摆位")
        self.assertEqual((b.rounds, b.core), ({8: {"lost": 2, "lp": 18}}, "胄"))

    def test_hold_until_the_game_goes_on(self):
        hold = "[18:32:46] ⏸ [等你处理] 游戏停在登录界面（可能在别处登录了），请你登录。处理好会自动继续"
        for still in ("[18:33:46] ⏸ [还在等] 游戏停在登录界面", "[18:34:27] [网络恢复] 内存断开 105 秒，画面也认不出来，点一下重新同步的位置（1/3）"):
            self.assertEqual(self.book(hold, still).hold, "游戏停在登录界面（可能在别处登录了），请你登录")
        for on in ("[18:34:31] [MEM] 内存已恢复（断开 109s），继续", "[18:22:06] R5 资金10 Lv3 -> 买 驮兽储蓄罐 (100%, val=+4.15)", "[1] === R5 开战 ==="):
            self.assertEqual(self.book(hold, on).hold, "")

    def test_slow_until_the_game_goes_on(self):
        """12-22 01:01: the client hung before the first round, and the window said nothing about it"""
        why = "内存里没有本局，画面也认不出来。正在战斗就等它打完；游戏没开就请打开游戏，停在个人模拟的界面，它会自己接着做"
        slow = f"[01:01:03] [MEM] 已经 60 秒：{why}，已写告警，继续等"
        self.assertEqual(self.book(f"[01:00:03] [MEM] {why}：不操作，等它").slow, "")
        self.assertEqual(self.book(slow, "[01:02:00] ▶ 已恢复").slow, why)
        self.assertEqual(self.book(slow, "[01:04:57] [MEM] 内存已恢复（断开 294s），继续").slow, "")

    def test_ends(self):
        for text, kind in (("★★★ 通关 ★★★", "win"), ("前 14 回合通过，隐秘核心没有击破（游戏写“模拟完成”，不算通关）", "core"), ("失败", "lose")):
            b = desk.Book()
            b.at(13)
            b.read(f"[18:45:34] ===== 本局结束: {text} | 叙拉古=707层 迅捷=232层 | 评级=X (result_button) =====")
            self.assertEqual(b.over, {"kind": kind, "round": 13})
            b.read("[18:45:36] ========== 开始第 2/3 局 | 审计目录=x ==========")
            self.assertTrue(b.over)                    # still shown until the next game has something to show
            b.at(1)
            self.assertEqual((b.over, b.round), (None, 1))

    def test_a_round_that_goes_back_is_another_game(self):
        b = self.book("x [掉血核对] R3 实际掉血=1 (HP 20→19)")
        b.at(4), b.at(4), b.at(None)
        self.assertTrue(b.rounds)
        b.at(1)
        self.assertFalse(b.rounds)


class DeskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="desk_test_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        names = "AGENT_SCRIPT STOP_FILE PAUSE_FILE TELEMETRY_FILE SETTINGS_FILE LIVE_LOG MODELS FOCUSES".split()
        was = {n: getattr(ui, n) for n in names}
        self.addCleanup(lambda: [setattr(ui, n, v) for n, v in was.items()])
        for n, f in zip(names, ("agent.py", "STOP", "PAUSE", "ui_telemetry.json", "settings.json", "live.log")):
            setattr(ui, n, str(self.dir / f))
        ui.MODELS, ui.FOCUSES = [("m", "u")], [("f", "focus")]
        self.time, self.f8, self.refuse = 0., False, None

    def desk(self, code="", **more):
        (self.dir / "agent.py").write_text(AGENT.replace("CODE", code), encoding="utf8")

        def check():
            if self.refuse:
                raise self.refuse

        def f8():
            was, self.f8 = self.f8, False
            return was
        d = desk.Desk({"name": "OPS15 V23", "checkpoint": "x/m.pt"}, console.Keeper(), f8, check, now=lambda: self.time, **more)
        self.addCleanup(d.close)
        return d

    def until(self, d, ok, seconds=20.):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            d.tick()
            if ok():
                return
            time.sleep(.03)
        self.fail(f"did not happen: {d.view}")

    def began(self):
        return [(self.dir / f"began{i}").read_text(encoding="utf8") for i in range(len(list(self.dir.glob("began*"))))]

    def test_refused(self):
        d = self.desk()
        self.refuse = RuntimeError("没有")
        d.wanted.put({"do": "start"})
        d.tick()
        self.assertEqual((d.view["status"], d.view["note"][0], self.began()), ("idle", "没能开始", []))

    def test_start_pause_go_on_stop(self):
        d = self.desk("while not (here / 'STOP').exists(): time.sleep(.02)")
        d.wanted.put({"do": "set", "games": 3, "freeze": False, "fresh": True})
        d.wanted.put({"do": "start"})
        self.until(d, lambda: d.view["status"] == "running" and d.count and self.began())
        args = self.began()[0].split()
        self.assertEqual(args[args.index("--games") + 1], "3")
        self.assertTrue({"--mem", "--fresh"} <= set(args) and not {"--allow-freeze", "--second-look"} & set(args))
        for what, then in (("pause", "paused"), ("start", "running")):
            d.wanted.put({"do": what})
            d.tick()
            self.assertEqual(d.view["status"], then)
        d.wanted.put({"do": "stop"})
        self.until(d, lambda: d.view["status"] == "idle")
        self.time += 100
        d.tick()
        self.assertEqual((len(self.began()), d.view["note"]), (1, None))

    def test_a_crash_is_started_again_and_f8_ends_it(self):
        d = self.desk("sys.exit(3)", games=2)
        d.wanted.put({"do": "set", "fresh": True})
        d.wanted.put({"do": "start"})
        self.until(d, lambda: d.view["status"] == "waiting")
        self.assertEqual(d.view["wait"], 3)
        self.time += 4
        self.until(d, lambda: len(self.began()) == 2 and d.view["status"] == "waiting")
        self.assertIn("--fresh", self.began()[0])
        self.assertNotIn("--fresh", self.began()[1])                    # the same game goes on
        self.f8 = True
        d.tick()
        self.assertEqual(d.view["status"], "idle")
        self.time += 100
        d.tick()
        self.assertEqual(len(self.began()), 2)

    def test_refused_by_the_agent(self):
        d = self.desk("print('[未启动] 策略表不匹配', flush=True); sys.exit(2)")
        d.wanted.put({"do": "start"})
        self.until(d, lambda: d.view["note"])
        self.assertEqual((d.view["status"], d.view["note"][0]), ("idle", "停下来了"))

    def test_what_it_waited_for_goes_with_the_agent(self):
        d = self.desk("print('[MEM] 已经 60 秒：没有本局，已写告警，继续等', flush=True)\nwhile not (here / 'go').exists(): time.sleep(.02)")
        d.wanted.put({"do": "start"})
        self.until(d, lambda: d.view["slow"] == "没有本局")
        (self.dir / "go").touch()
        self.until(d, lambda: d.view["status"] != "running" and not d.view["slow"])

    def test_only_this_game_is_shown(self):
        (self.dir / "ui_telemetry.json").write_text('{"round": 9}', encoding="utf8")
        os.utime(self.dir / "ui_telemetry.json", (1, 1))
        d = self.desk()
        d.tick()
        self.assertIsNone(d.view["t"])
        (self.dir / "ui_telemetry.json").write_text('{"round": 1, "history": []}', encoding="utf8")
        d.tick()
        self.assertEqual(d.view["t"]["round"], 1)

    def test_settings_are_kept(self):
        d = self.desk()
        d.wanted.put({"do": "set", "title": "标题", "theme": "light", "games": 99})
        d.wanted.put({"do": "set", "games": "x"})
        d.tick()
        self.assertEqual((d.view["title"], d.view["theme"], d.view["games"], self.desk().view["title"]), ("标题", "light", 50, "标题"))

    def test_lines_come_once(self):
        d = self.desk()
        d.say("一")
        d.tick()
        n = d.answer(0)["count"]
        d.say("二")
        d.tick()
        self.assertEqual([x[11:] for x in d.answer(n)["lines"]], ["二"])
        self.assertEqual((d.answer(n + 1)["lines"], len(d.answer(10 ** 9)["lines"])), ([], n + 1))

    def test_only_the_page_is_answered(self):
        d = self.desk()
        httpd, url = server_of(self, d)
        base, key = url.split("/?k=")

        def ask(path, data=None, **head):
            try:
                with urllib.request.urlopen(urllib.request.Request(base + path, data, head), timeout=5) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, b""
        self.assertEqual(ask(f"/?k={key}")[0], 200)
        self.assertEqual(json.loads(ask(f"/state?after=0&k={key}")[1])["status"], "idle")
        for path, head in (("/", {}), ("/state", {}), ("/state?k=x", {}), (f"/state?k={key}", {"Host": "evil.example"})):
            self.assertEqual(ask(path, **head)[0], 403)
        self.assertEqual(ask(f"/face?id=..%2F..%2Fx&k={key}")[0], 404)
        self.assertEqual((ask("/do", b'{"do": "start"}')[0], d.wanted.empty()), (403, True))
        self.assertEqual((ask(f"/do?k={key}", b"[1]")[0], ask(f"/do?k={key}", b"{")[0], d.wanted.empty()), (400, 400, True))
        self.assertEqual((ask(f"/do?k={key}", b'{"do": "set", "games": 4}')[0], d.wanted.get_nowait()["games"]), (204, 4))

    def test_window(self):
        class Proc:
            code = None

            def poll(self):
                return self.code

        w = desk.Window.__new__(desk.Window)
        w.now, w.since, w.tries, w.proc = (lambda: self.time), 0., 1, Proc()
        again = []
        w._open = lambda: again.append(1)
        self.assertTrue(w.open(None, False))
        w.proc.code = 5
        self.assertTrue(w.open(None, False) and again)                  # crashed: shown again
        w.proc.code = 0
        self.assertFalse(w.open(None, True))                             # closed
        w.proc = None                                                    # a tab of some browser
        self.time = 40.
        self.assertEqual([w.open(20., False), w.open(5., False), w.open(5., True)], [True, False, True])


class PageTests(unittest.TestCase):
    page = desk.PAGE.read_text(encoding="utf8")

    def test_ids(self):
        ids = re.findall(r'\bid="(\w+)"', self.page)
        self.assertEqual(len(ids), len(set(ids)))
        used = set(re.findall(r"\$\('(\w+)'\)|\bput\('(\w+)'|\bshow\('(\w+)'", self.page))
        self.assertEqual({x for t in used for x in t if x} - set(ids), set())

    def test_nothing_from_outside(self):
        self.assertEqual(set(re.findall(r"https?://[\w.]+", self.page)) - {"http://www.w3.org"}, set())
        self.assertEqual(self.page.count("/*BOOT*/null"), 1)

    def test_boot(self):
        x = desk.boot({"name": "n", "checkpoint": "a/b.pt"})
        self.assertTrue(all(len(f) == 4 and {len(r) for r in f} == {9} for f in x["fields"].values()))
        self.assertIn("act3autochess_escaped_single", x["fields"])

