"""Offline end-to-end parity & safety verification for OPS15 Siracusa live stack (zero MuMu / zero GPU)."""
import base64
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import agent as a
import check_desk
import console
from fixed_ui import FixedUI, SyncTimeout
from hands import PANEL_AWAY, Hands, Hold, Redo, cell_of
import memory_play
import resume
from runtime import BAND, DATA, HERE, FOCUS, MAIN, REPO, RUN, model_config, models, read, training_account
import summons

BLACK = np.zeros((1080, 1920, 3), np.uint8)


class Clock:
    """a time module whose sleep() costs nothing"""
    def __init__(self):
        self.t = 1000.

    def monotonic(self):
        return self.t

    time = perf_counter = monotonic

    def sleep(self, s):
        self.t += s


def fake_hands(units=(), items=(), slots=(), **state):
    """Hands over a screen on which all is well and a memory that changes only when a test changes it. h.drags lists what was dragged where."""
    from mumu_bridge.protocol import MatchState
    clock, vis, dev = Clock(), Mock(), Mock()
    st = MatchState(**{**dict(mode_id="mode_single_20", band_id=BAND, active_bond_pool=[MAIN], banned_bonds=[], round_num=5, phase=3, funds=10), **state},
                    units=list(units), hand_items=list(items), shop_slots=list(slots))
    mem = SimpleNamespace(state=st, poll=lambda: None, ready=True)
    vis.sync_timeout.return_value = vis.has_blue_hp_bar.return_value = vis.in_facing_mode.return_value = vis.submitting.return_value = False
    vis.is_shop_open.return_value, vis.cancel_button.return_value = True, None
    vis.normal_xy.side_effect = lambda r, c: (1000 + c, 100 + r)
    vis.drag_xy.side_effect = lambda r, c: (2000 + c, 200 + r)
    vis.bench_xy.side_effect = lambda s: (3000 + s, 900)
    vis.bench_drag_xy.side_effect = lambda s: (4000 + s, 950)
    vis.item_xy.side_effect = lambda s: (5000 + s, 600)
    dev.shot.return_value = BLACK
    dev.wait_until.side_effect = lambda f, **k: (True, BLACK)
    dev.stop = SimpleNamespace(check=lambda: None, sleep=clock.sleep)
    h = Hands(dev, vis, mem, lambda: True, lambda *q: None, lambda: summons.listed(st))
    h.rnd, h.clock, h.drags, h.after = st.round_num, clock, [], lambda n: None      # after(n): what the client does when the finger goes up for the n-th time
    from_ = []
    dev.touch_down.side_effect = lambda x, y, **k: from_.append((x, y))
    dev.drag_path.side_effect = lambda x, y, tx, ty, **k: from_.append((tx, ty))

    def up():
        if from_:
            h.drags.append((from_[0], from_[-1]))
            from_.clear()
            h.after(len(h.drags))
    dev.touch_up.side_effect = up
    return h


def with_time(h):
    import hands
    return patch.object(hands, "time", h.clock)


class SpeedTests(unittest.TestCase):
    """fast.py and the deferred prediction (12-19): faster, and nothing else is different"""

    def device(self, w=2560, h=1440):
        d = a.fast.Device.__new__(a.fast.Device)
        taken = []

        def capture(_h, _d, size, _pw, _ph, buf):
            taken.append(1)
            np.ctypeslib.as_array(buf)[:] = np.random.default_rng(len(taken)).integers(0, 256, size, dtype=np.uint8)
            return 0

        d.backend, d.width, d.height, d.display, d._handle = "mumu_ipc", w, h, 0, 1
        d.stop, d._lock, d.held, d.last_xy = SimpleNamespace(check=lambda: None, sleep=lambda s: None), a.fast.threading.RLock(), False, None
        d._buf = (a.fast.ctypes.c_ubyte * (w * h * 4))()
        d._dll = SimpleNamespace(nemu_capture_display=capture, nemu_input_event_finger_touch_down=lambda *q: 0, nemu_input_event_finger_touch_up=lambda *q: 0)
        return d, taken

    def test_picture_is_byte_for_byte_the_old_one(self):
        for w, h in ((2560, 1440), (1920, 1080)):
            d, taken = self.device(w, h)
            new = d.shot()
            taken.clear()                                   # the same random picture again
            self.assertTrue(np.array_equal(new, a.mumu_io.FastDevice.shot(d)), (w, h))

    def test_picture_is_taken_again_after_a_touch_or_20_ms(self):
        d, taken = self.device()
        d.REUSE = 60.0
        first = d.shot()
        self.assertIs(d.shot(), first)
        for touch in (lambda: d.touch_down(5, 5, settle=0), lambda: d.touch_move(6, 6), d.touch_up, lambda: d.tap(7, 7)):
            n = len(taken)
            touch()
            d.shot()
            self.assertEqual(len(taken), n + 1)
        d.REUSE = 0.0
        d.shot()
        self.assertEqual(len(taken), 6)
        self.assertLessEqual(a.fast.Device.REUSE, 0.02)     # the shortest pause of a polling loop is 25 ms

    def test_a_finger_stopped_half_way_lets_go_over_nothing(self):
        for away, path in ((PANEL_AWAY, [(100, 600), (300, 500), PANEL_AWAY, "up"]), (None, [(100, 600), (300, 500), "up"])):
            (d, _), seen = self.device(1920, 1080), []
            d._dll.nemu_input_event_finger_touch_down = lambda _h, _d, _f, x, y: seen.append((x, y)) or 0
            d._dll.nemu_input_event_finger_touch_up = lambda *q: seen.append("up") or 0
            d.stop.sleep = lambda t: len(seen) > 1 and d.stop.check()
            d.stop.check = lambda: (_ for _ in ()).throw(a.StopRequested("F8")) if len(seen) > 1 else None
            d.away = away
            with self.assertRaises(a.StopRequested):
                try:
                    d.touch_down(100, 600, settle=0)
                    d.drag_path(100, 600, 500, 400, steps=2, interval=.01)
                finally:
                    d.touch_up()
            self.assertEqual((seen, d.held, d.away), (path, False, None))

    def test_pictures_of_the_audit_are_complete(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            x = a.fast.Auditor.__new__(a.fast.Auditor)
            x.enabled, x.run_dir = True, folder
            ims = [np.full((90, 160, 3), k, np.uint8) for k in range(40)]
            self.assertEqual([x._save_png(im, f"{k}.png") for k, im in enumerate(ims)], [f"{k}.png" for k in range(40)])
            self.assertIsNone(x._save_png(None, "none.png"))
            with patch.object(a.fast, "free_gb", lambda folder: 1.9):
                self.assertIsNone(x._save_png(ims[0], "full.png"))       # 12-20: the disk was full, and the result of a game was not written
            x._pool.submit(lambda: None).result(timeout=20)
            self.assertTrue(all(np.array_equal(cv2.imread(f"{folder}/{k}.png"), im) for k, im in enumerate(ims)))

    def test_shop_on_its_way_back_is_waited_for(self):
        h = fake_hands()
        seen = iter([*["moving"] * 3, *["collapsed"] * 12, *["panel"] * 12, "open"])      # on its way up it looks collapsed for 0.33 s; a purchase leaves its panel behind
        h.dev.shot.side_effect = lambda: next(seen)
        h.vis.is_shop_open.side_effect, h.vis.is_shop_collapsed.side_effect = lambda im: im in ("open", "panel"), lambda im: im == "collapsed"
        h.vis.has_blue_hp_bar.side_effect = lambda im: im == "panel"
        h.vis.is_holding_unit.return_value = False
        h.vis.detect_phase.return_value = "prep", {}
        with with_time(h):
            self.assertEqual(h.clear(), "open")
        h.dev.tap.assert_not_called()

    def test_prediction_waits_for_the_battle_and_stays_in_its_round(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            c = a.Controller.__new__(a.Controller)
            c.bridge, c.mem, c.dev, c.audit = Mock(), Mock(), Mock(), SimpleNamespace(run_dir=folder)
            c.bridge.call.return_value = dict(ok=True, lost=2)
            c.mem.state.round_num = 5
            c.account_ops, c.mode_id, c._bt = {}, "mode_single_20", float("inf")
            c.wave_req, c.enemy_effects = lambda g, r: {}, lambda: ["aceffect_enemy_7"]
            c.save_state, c._emit_ui_telemetry = Mock(), Mock()
            g = dict(pieces=[], stage_guess="m", boss="b", layers={"x": 1}, round_done=4)
            c.predict_fight(g, 5, 8)
            c.bridge.call.assert_not_called()
            g["round_done"], g["layers"]["x"] = 5, 99
            c.battle_frame(g, None)
            self.assertEqual(c.bridge.call.call_count, 32)
            asked = [q.args[0] for q in c.bridge.call.call_args_list]
            self.assertEqual([q["seed"] for q in asked], [*range(301, 317)] * 2)
            self.assertEqual([("late" in q, "enemyEffects" in q, q["layers"]["x"]) for q in asked], [(True, True, 1)] * 16 + [(False, False, 1)] * 16)
            self.assertEqual((g["pred"]["round"], g["pred"]["runs"]), (5, [2] * 16))
            c.battle_frame(g, None)
            self.assertEqual(c.bridge.call.call_count, 32)
            c.predict_fight(g, 6, 8)
            c.battle_frame(dict(g, round_done=1), None)     # a new game: the old question is dropped, its book stays as it is
            self.assertEqual((c.bridge.call.call_count, c._fight), (32, None))
            g["round_done"] = 6                             # the next prep begins while the battles are being calculated: it is not kept waiting
            c.predict_fight(g, 6, 8)
            c.mem.poll.side_effect = lambda: setattr(c.mem.state, "round_num", 7 if c.bridge.call.call_count >= 35 else 6)
            with patch.object(a.live, "log"):
                c.battle_frame(g, None)
            self.assertEqual((c.bridge.call.call_count, g["pred"]["round"]), (35, 5))


class ZeroOcrAndSafetyTests(unittest.TestCase):
    def test_fixed_ui_has_no_ocr_methods(self):
        vis = FixedUI()
        for forbidden in ("read_prep_screen", "read_drag_name", "read_tactical_choice", "ocr", "_ocr"):
            self.assertFalse(hasattr(vis, forbidden), f"FixedUI must not expose {forbidden}")
        self.assertIsNotNone(vis._load_bond_templates())
        self.assertGreater(len(vis._load_bond_templates()), 0)

    def test_match_guard_rejects_wrong_mode_band_or_banned_siracusa(self):
        st = SimpleNamespace(
            mode_id="mode_single_20",
            band_id=BAND,
            active_bond_pool=[MAIN],
            banned_bonds=["yanShip"],
        )
        memory_play.check_match(st)
        for bad in (
            dict(mode_id="mode_single_18"),
            dict(band_id="band_bonus"),
            dict(active_bond_pool=["lethaniaShip"]),
            dict(banned_bonds=[MAIN]),
        ):
            s2 = SimpleNamespace(**{**vars(st), **bad})
            with self.assertRaises(Hold):                   # says what is wrong, touches nothing and waits for the user
                memory_play.check_match(s2)

    def test_focus_disables_all_external_formula_rules(self):
        f = a.Focus(str(FOCUS), 20)
        self.assertIsNone(f.formula_cfg())
        self.assertIsNone(f.money_cfg())
        self.assertEqual(f.pick_covenant_group("boss_1", [["yanShip"], [MAIN]]), 1)
        with self.assertRaises(Hold):
            f.pick_covenant_group("boss_1", [["yanShip"], ["lethaniaShip"]])

    def test_facing_cancel_regression_on_real_r8_r9_audit_images(self):
        # Item 1 regression: 6 facing-diamond audit frames (复奏 at (12,4), button center ~(646,157)) + 1 negative frame.
        audit_dir = RUN / "runs/20261218_165307_g1_mumu_ipc"
        if not audit_dir.is_dir():
            self.skipTest(f"audit dir missing: {audit_dir}")
        vis = FixedUI()
        positives = (
            "r08_s001_direct_move_after.png",
            "r08_s003_direct_move_after.png",
            "r08_s005_direct_move_after.png",
            "r09_s010_direct_move_after.png",
            "r09_s012_direct_move_after.png",
            "r09_s014_direct_move_after.png",
        )
        for fn in positives:
            im = cv2.imread(str(audit_dir / fn))
            self.assertIsNotNone(im, fn)
            hit = vis.cancel_button(im)
            self.assertIsNotNone(hit, f"must detect facing cancel on {fn}")
            self.assertTrue(vis.in_facing_mode(im), f"in_facing_mode must be True on {fn}")
        neg = cv2.imread(str(audit_dir / "r09_s011_direct_move_after.png"))
        self.assertIsNotNone(neg)
        self.assertIsNone(vis.cancel_button(neg), "r09_s011 has no facing box")
        self.assertFalse(vis.in_facing_mode(neg), "in_facing_mode must be False on r09_s011")

    def test_a_game_is_won_only_when_the_hidden_core_is_broken(self):
        # 12-19 22:35: 模拟完成 with 通过回合 14 was written down as a win
        if not (RUN / "logs/result_1797634620.png").is_file():
            self.skipTest("our own screenshots are not published")
        for n, won, done in ((1797634620, False, None), (1797647468, True, True), (1797649425, False, None), (1797660797, False, None),
                             (1797716838, True, True), (1797725343, True, True), (1797741349, False, True)):
            page, info = FixedUI().detect_phase(cv2.imread(str(RUN / f"logs/result_{n}.png")))
            self.assertEqual((page, info["win"], info.get("done")), ("result", won, done), n)

    def test_the_band_of_a_slow_answer_is_seen_and_an_open_shop_is_none(self):
        vis, im = FixedUI(), BLACK.copy()
        im[902:923, 190:1640] = cv2.imread(str(HERE / "submitting.png"))
        self.assertTrue(vis.submitting(im))
        shops, run = 0, RUN / "runs/20261219_221413_g1_mumu_ipc"
        if not run.is_dir():
            self.skipTest("our own screenshots are not published")
        for f in ("r04_s023_action_before", "r09_s126_action_before", "r12_s197_action_before"):        # on its way out: the touch after it was lost
            self.assertTrue(vis.submitting(cv2.imread(str(run / f"{f}.png"))), f)
        for f in sorted((RUN / "runs/20261219_174854_g1_mumu_ipc").glob("r*_action_before.png"))[::9]:
            im = cv2.imread(str(f))
            if vis.is_shop_open(im):
                shops += 1
                self.assertFalse(vis.submitting(im), f.name)
        self.assertGreater(shops, 15)


class MemoryActionUnitTests(unittest.TestCase):
    def _mock_ctrl(self):
        ctrl = a.Controller.__new__(a.Controller)
        ctrl.cat = SimpleNamespace(
            name_of_item=lambda k: k,
            name_of_op=lambda k: k,
        )
        ctrl.pol = SimpleNamespace(
            items={
                "chess_item_1_01_e_a": {"kind": "equip", "baseId": "chess_item_1_01_e_a"},
                "chess_item_2_02_e_a": {"kind": "consume_on_equip", "baseId": "chess_item_2_02_e_a"},
            }
        )
        ctrl.equip_enabled = True
        ctrl.dev = Mock()
        ctrl.vis = Mock()
        ctrl.mem = Mock()
        ctrl.mem.ready = True
        ctrl.mem_live = Mock(return_value=True)
        ctrl.vis.sync_timeout.return_value = False
        return ctrl

    def _with_item(self, on_board=True, slot=1):
        from mumu_bridge.protocol import HandItem, UnitPiece
        unit = UnitPiece(uid=208, num_id=1, chess_id="chess_char_3_13_a", name="忍冬", on_board=on_board, pos=(4, 5) if on_board else None, bench_slot=-1 if on_board else 2)
        item = HandItem(uid=267, num_id=1, item_id="chess_item_1_01_e_a", name="动能加速器", bag_slot=slot)
        return fake_hands([unit], [item]), unit, item

    def _equip(self, h):
        with with_time(h):
            return h.equip("装备", 267, 208)

    def test_an_operator_moving_behind_a_slot_does_not_stop_the_game(self):
        for works, drags in ((1, 1), (2, 2), (0, 3)):       # the first drag, the second one, or none: then the item is left alone and the game goes on
            h, unit, item = self._with_item()
            n = [0]

            def shot():                                     # the picture behind the slot never comes to rest
                n[0] += 1
                im = BLACK.copy()
                im[568:622, 1113:1177] = 40 * (n[0] % 2)
                return im
            h.dev.shot.side_effect = shot
            h.after = lambda k: h.mem.state.hand_items.clear() if k == works else None
            self.assertEqual(self._equip(h), works > 0)
            self.assertEqual(len(h.drags), drags)
            self.assertEqual(h.drags[0], ((5001, 600), (2005, 211)))

    def test_memory_and_not_the_picture_tells_whether_an_item_is_put_on(self):
        for works, drags in ((1, 1), (3, 3), (0, 3)):                             # 12-20: the picture said no 30 times with the item in hand
            h, unit, item = self._with_item()
            h.dev.wait_until.side_effect = AssertionError("the picture was asked")
            h.vis.holding_equipment.side_effect = AssertionError("the picture was asked")
            h.after = lambda k: h.mem.state.hand_items.clear() if k == works else None
            self.assertEqual(self._equip(h), works > 0)
            self.assertEqual([to for _, to in h.drags], [(2005, 211)] * drags)

    def test_an_item_whose_operator_is_gone_is_not_let_go_over_another_one(self):
        for gone, want in ((True, PANEL_AWAY), (False, None)):
            h, unit, item = self._with_item()
            over, up = [], h.dev.touch_up.side_effect
            h.dev.touch_up.side_effect = lambda: (over.append(h.dev.away), up())
            path = h.dev.drag_path.side_effect
            h.dev.drag_path.side_effect = lambda *q, **k: (path(*q, **k), gone and h.mem.state.units.clear())
            h.after = lambda k: None if gone else h.mem.state.hand_items.clear()
            self.assertEqual(self._equip(h), not gone)
            self.assertEqual(over[0], want)

    def test_no_drag_begins_before_the_client_takes_one_again(self):
        from hands import REST
        from mumu_bridge.protocol import HandItem, ShopSlot
        h, unit, item = self._with_item()
        h.mem.state.hand_items.append(HandItem(uid=268, num_id=1, item_id="chess_item_1_01_e_a", name="动能加速器", bag_slot=0))
        h.mem.state.shop_slots.append(ShopSlot(0, 2, 1, "chess", "chess_char_1_01_a", ""))
        began, down = [], h.dev.touch_down.side_effect
        h.dev.touch_down.side_effect = lambda *q, **k: (began.append(h.clock.t), down(*q))
        h.after = lambda k: h.mem.state.hand_items.pop(0)
        h.dev.tap.side_effect = lambda x, y, wait=0.: setattr(h.mem.state.shop_slots[0], "sold", y > 1000)
        with with_time(h):
            self.assertTrue(h.equip("装备", 267, 208))
            worn = h.clock.t
            self.assertTrue(h.equip("装备", 268, 208))                            # one item after another
            self.assertGreaterEqual(began[1] - worn, REST - .21)
            self.assertTrue(h.buy("芬", 0, "chess_char_1_01_a", 2))
            bought = h.clock.t
            h.after = lambda k: h.mem.state.units.clear()
            self.assertTrue(h.sell(208))                                          # an operator after a purchase
            self.assertGreaterEqual(began[2] - bought, REST - .01)
        h, unit, item = self._with_item()                                         # and after a drag that picked up nothing
        began, down = [], h.dev.touch_down.side_effect
        h.dev.touch_down.side_effect = lambda *q, **k: (began.append(h.clock.t), down(*q))
        h.dev.wait_until.side_effect = lambda f, **k: (False, BLACK)
        ended = []
        h.after = lambda k: ended.append(h.clock.t)
        with with_time(h):
            self.assertFalse(h.sell(208))
        self.assertTrue(all(b - e >= REST - .01 for b, e in zip(began[1:], ended)), (began, ended))

    def test_an_operator_without_a_place_on_the_bench_is_waited_for(self):
        h, unit, item = self._with_item(on_board=False, slot=0)                   # R11 of 12-19: seated 0.44 s after a place got free
        unit.bench_slot, t0 = -1, h.clock.t
        h.mem.poll = lambda: setattr(unit, "bench_slot", 9) if h.clock.t - t0 > .44 else None
        h.after = lambda k: h.mem.state.hand_items.clear()
        self.assertTrue(self._equip(h))
        self.assertEqual(h.drags, [((5000, 600), (4009, 950))])
        h, unit, item = self._with_item(on_board=False, slot=0)                   # the bench is full: nobody can touch him, and no time is lost
        unit.bench_slot = -1
        from mumu_bridge.protocol import UnitPiece
        h.mem.state.units += [UnitPiece(uid=300 + s, num_id=1, chess_id="x", name="x", on_board=False, pos=None, bench_slot=s) for s in range(10)]
        t0 = h.clock.t
        self.assertFalse(self._equip(h))
        self.assertEqual((h.drags, round(h.clock.t - t0, 2)), ([], 0.))

    def test_the_life_lost_is_counted_from_the_beginning_of_the_fight(self):
        c = a.Controller.__new__(a.Controller)                                    # R8 of 12-19 went 20 -> 19 and was written down as 19 -> 19: the cards came first
        c.mem, c.hands, c.bridge, c.vis = Mock(), Mock(), Mock(), Mock()
        c.mem.state = SimpleNamespace(round_num=9, lp=19)
        c.sync_mem_state = Mock(side_effect=RuntimeError("far enough"))
        for fight, want in (([8, 20], 20), ([7, 20], 19), (None, 19)):            # a book of another round, or of an older version, is not used
            g, seen = dict(lp=19, round_done=8, info_seen=1, fight_lp=fight, pred=dict(round=8, lost=1)), []
            c.sync_mem_state = Mock()
            c._open_round = Mock(side_effect=InterruptedError)
            with patch.object(a.live, "log", lambda *q: seen.append(q[0])), self.assertRaises(InterruptedError):
                c.prep_round(g)
            self.assertIn(f"(HP {want}→19)", seen[0])
            self.assertEqual(g["lp_audit"][0]["actual"], want - 19)
        c.mem.state = SimpleNamespace(round_num=1, lp=20)                         # the first prep of a game has nothing behind it
        with patch.object(a.live, "log"), self.assertRaises(InterruptedError):
            c.prep_round(dict(info_seen=1))

    def test_an_item_goes_where_memory_shows_the_operator_at_that_moment(self):
        h, unit, item = self._with_item()
        path = h.dev.drag_path.side_effect
        h.dev.drag_path.side_effect = lambda *q, **k: (path(*q, **k), setattr(unit, "pos", (3, 5)))      # moved while the item is being picked up
        h.after = lambda k: h.mem.state.hand_items.clear()
        self.assertTrue(self._equip(h))
        self.assertEqual(h.drags, [((5001, 600), (2005, 210))])
        h, unit, item = self._with_item()
        h.dev.shot.side_effect = lambda: (setattr(item, "bag_slot", 3), BLACK)[1]                        # in another slot by the time the screen is clear
        h.after = lambda k: h.mem.state.hand_items.clear()
        self.assertTrue(self._equip(h))
        self.assertEqual(h.drags[0][0], (5003, 600))
        for gone in ("units", "hand_items"):                # sold, or already worn: nothing is dragged
            h, unit, item = self._with_item()
            getattr(h.mem.state, gone).clear()
            self.assertEqual(self._equip(h), gone == "hand_items")
            self.assertEqual(h.drags, [])
        h, unit, item = self._with_item()                   # the prep has ended
        h.mem.state.phase = 4
        with self.assertRaises(Redo):
            self._equip(h)
        self.assertEqual(h.drags, [])

    def test_equip_supports_both_board_and_bench(self):
        for on_board, to in ((True, (2005, 211)), (False, (4002, 950))):        # the bench is required by OPS15 AttnNet cands.mjs
            h, unit, item = self._with_item(on_board, slot=0)
            h.after = lambda k: h.mem.state.hand_items.clear()
            self.assertTrue(self._equip(h))
            self.assertEqual(h.drags, [((5000, 600), to)])

    def test_the_board_is_scored_before_the_command_adds_its_layers(self):
        import agent
        for dirty, asked, want in ((True, False, ["prep_score", "command"]), (False, False, ["command"]), (True, True, ["command"])):
            c, seen = agent.Controller.__new__(agent.Controller), []
            c.hands, c.mem, c.vis = Mock(), Mock(), Mock()
            c.sync_mem_state, c.save_state, c._save_prep_st = Mock(), Mock(), Mock()
            c.build_bridge_state = Mock(return_value=({}, {}))
            c.bridge = SimpleNamespace(call=lambda q: seen.append(q["cmd"]) or {"ok": True, "investRepeat": 1})
            c.cast_suzuran_from_memory = lambda *q, **k: seen.append("command") or True
            st = {"score_dirty": dirty, "command_asked": asked}
            self.assertTrue(c._decide({}, 11, st, False))
            self.assertEqual((seen, st["score_dirty"]), (want, dirty and asked))

    def test_suzuran_open_without_targets_never_marks_command_used(self):
        from mumu_bridge.protocol import MatchState

        ctrl = self._mock_ctrl()
        ctrl.mem.state = MatchState(
            mode_id="mode_single_20", band_id=BAND, active_bond_pool=[MAIN], banned_bonds=[],
            round_num=1, phase=3, funds=4, units=[], hand_items=[], command_usable=True,
        )
        ctrl.vis.has_band_command_ready.return_value = False
        ctrl.build_bridge_state = Mock(return_value=({"round": 1}, {}))
        ctrl.bridge = Mock()
        ctrl.bridge.call.return_value = {"ok": True, "usable": True, "info": {"targets": []}, "targetMeta": []}
        st_round = {"command_used": False}
        self.assertFalse(ctrl.cast_suzuran_from_memory({"pieces": []}, {}, "open", st_round, dry=False))
        self.assertFalse(st_round["command_used"])

    def test_sync_mem_state_updates_lp_counters_and_strips_hidden_boss(self):
        from mumu_bridge.protocol import MatchState, UnitPiece

        ctrl = self._mock_ctrl()
        ctrl.board_cell_xy = Mock(return_value=(1000, 500))
        ctrl.bridge = SimpleNamespace(_active_counters={})
        u_aosta = UnitPiece(uid=201, num_id=1, chess_id="chess_char_2_08_a", name="奥斯塔", on_board=True, pos=(4, 4), facing=2)
        ctrl.mem.state = MatchState(
            mode_id="mode_single_20", band_id=BAND, active_bond_pool=[MAIN], banned_bonds=[],
            round_num=8, phase=3, lp=13, shop_level=4, funds=6, hidden_boss_id="boss_7",
            units=[u_aosta], hand_items=[],
        )
        g = {"lp": 20, "hidden_boss": "boss_7", "wave": {"round": 8, "hidden": "boss_7"}, "pieces": [], "layers": {}}
        self.assertTrue(ctrl.sync_mem_state(g))
        self.assertEqual(g["lp"], 13)
        self.assertEqual(g["hidden_boss"], "")
        self.assertIsNone(g["wave"]["hidden"])
        k_aosta = a.UPGRADE_COUNTER_KEYS["chess_char_2_08_a"]
        self.assertEqual(g["counters"][k_aosta], 1)
        self.assertEqual(cell_of(u_aosta), (11, 4, "DOWN"))
        u_aosta.facing = 3
        self.assertEqual(cell_of(u_aosta), (11, 4, "LEFT"))


class HandsTests(unittest.TestCase):
    """What stopped the games of 12-18 and 12-19, each as a small case. Whole games with all of it at once: trial/trial.py."""

    def _shop(self, price=2):
        from mumu_bridge.protocol import ShopSlot
        return fake_hands(slots=[ShopSlot(0, price, 1, "chess", "chess_char_1_01_a", "")])

    def test_a_purchase_with_a_late_answer_is_not_made_twice(self):
        h = self._shop()
        late, taps = [None], []

        def tap(x, y, wait=0.):
            taps.append((x, y))
            h.clock.sleep(wait)
            if y > 1000:
                late[0] = h.clock.t + 3.0                   # the slowest answer that was ever seen
        h.dev.tap.side_effect = tap

        def poll():
            if late[0] and h.clock.t >= late[0]:
                h.mem.state.shop_slots[0].sold = True
        h.mem.poll = poll
        with with_time(h):
            self.assertTrue(h.buy("芬", 0, "chess_char_1_01_a", 2))
        self.assertEqual(sum(y > 1000 for _, y in taps), 1)

    def test_no_button_is_tapped_before_the_client_has_dealt_with_the_last_answer(self):
        # 12-19 22:14: 5 refreshes and a purchase were lost that way. Memory shows the purchase at once; the band stays for another 0.5 s
        for band in (0., .5):
            h, at, bought = self._shop(), [], [1e9]
            h.mem.state.funds = 9
            h.vis.submitting.side_effect = lambda im: 0 <= h.clock.t - bought[0] < band

            def tap(x, y, wait=0.):
                at.append((h.clock.t, y))
                if y > 1000:
                    h.mem.state.shop_slots[0].sold, bought[0] = True, h.clock.t
                elif y < 720:
                    h.mem.state.funds -= 1
                h.clock.sleep(wait)
            h.dev.tap.side_effect = tap
            with with_time(h):
                self.assertTrue(h.buy("芬", 0, "chess_char_1_01_a", 2) and h.refresh() and h.refresh())
            first, second = (t for t, y in at if y < 720)
            self.assertGreaterEqual(first - bought[0], max(.35, band))
            self.assertLess(first - bought[0], max(.35, band) + .25)
            self.assertLess(second - first, .25)            # after a refresh there is nothing to wait for

    def test_a_band_that_is_only_imagined_does_not_hold_the_game_up(self):
        h = self._shop()
        h.vis.submitting.return_value, h.vis.detect_phase.return_value, began = True, ("prep", {}), h.clock.t
        with with_time(h):
            h.clear()
        self.assertLess(h.clock.t - began, 5.)
        h.dev.tap.assert_not_called()

    def test_what_is_written_down_when_the_core_was_not_broken(self):
        import tempfile
        from pathlib import Path
        for seen, want in (((dict(win=False, done=True),) * 20, ("lose", 14, None, "NO_CORE")), ((dict(win=False, done=True), dict(win=True, done=True)), ("win", 15, 9, "S_WIN")),
                           ((dict(win=False),), ("lose", 14, 0, "LOSS"))):
            m, clock, looks = memory_play.MemoryPlay(), Clock(), iter(seen)
            m.mem, m.vis, m.dev, m.save_state = Mock(), Mock(), Mock(stop=SimpleNamespace(check=lambda: None, sleep=clock.sleep)), Mock()
            m.vis.detect_phase.side_effect = lambda im: ("result", next(looks))
            m.mem.read_match_result.return_value = dict(win=None, source="mem_inconclusive", round_num=15, lp=9)
            m.g = {"layers": {MAIN: 414, "swiftShip": 180}}
            with tempfile.TemporaryDirectory() as folder, patch.object(memory_play, "RUN", Path(folder)), patch.object(memory_play, "time", clock), \
                    patch.object(clock, "strftime", lambda *q: "", create=True), patch.object(a.live, "log"), patch.object(a.live, "save_debug"):
                (Path(folder) / "logs").mkdir()
                said = m.result(BLACK, next(looks))
                line = json.loads((Path(folder) / "logs/highlights.jsonl").read_text(encoding="utf8"))
            self.assertEqual((said, line["passed"], line["lp"], line["highlight_grade"]), want)
            self.assertEqual(line["result"], said)

    def test_what_the_client_does_not_take_is_tried_three_times_and_given_up_without_an_error(self):
        h = self._shop()
        with with_time(h):
            self.assertFalse(h.refresh())
        self.assertEqual(sum(q.args != PANEL_AWAY for q in h.dev.tap.call_args_list), 3)

    def test_what_lies_over_the_shop_goes_although_the_picture_shows_nothing(self):
        from hands import CANCEL_READY, REFRESH_BTN, RESYNC, SHOP_HANDLE
        for button, when in ((RESYNC, 3), (CANCEL_READY, 3), (SHOP_HANDLE, 6)):       # 12-20, offline: a TIME_OUT that was not recognised over a shop that was taken for open
            h, gone = self._shop(), []

            def tap(x, y, **k):
                if (x, y) == button:
                    gone.append(1)
                if (x, y) == REFRESH_BTN and gone:
                    h.mem.state.funds -= 1
            h.dev.tap.side_effect = tap
            with with_time(h):
                said = [h.refresh() for _ in range(3)]
            self.assertEqual(said, [False, when == 3, True])
            self.assertEqual(h.stuck, 0)

    def test_the_diamond_that_a_swipe_has_left_behind_is_cancelled(self):
        """12-21, offline: a swipe that met no diamond took an operator along, and the way out was sought at another tile until the game was given up"""
        from vision import DRAG_CX, DRAG_PITCH, DRAG_ROW_Y
        for shift, stuck in ((0, 3), (-116, 6)):                             # the second one has landed on the next tile
            h = self._shop()
            h.vis.drag_xy.side_effect = lambda r, c: (int(DRAG_CX[r] + (c - 5) * DRAG_PITCH[r]), DRAG_ROW_Y[r])
            x, y = h.vis.drag_xy(12, 8)
            with with_time(h):
                h.swipe(*h.vis.drag_xy(12, 6), "RIGHT")
                h.let_go(*h.vis.drag_xy(10, 4), "RIGHT", lambda: False)      # and since then something else was tried somewhere else
                h.stuck = stuck
                h.free()
            self.assertTrue(any(abs(q.args[0] - (x + shift - 196)) < 45 and abs(q.args[1] - (y - 195)) < 35 for q in h.dev.tap.call_args_list), (shift, h.dev.tap.call_args_list))
            self.assertLess(h.dev.tap.call_count, 16)
        h = self._shop()                                                     # and one that the picture shows, although the shop looks open
        h.vis.cancel_button.return_value, h.stuck = (1137, 157), 3
        with with_time(h):
            h.free()
        self.assertIn((1137, 157), [q.args for q in h.dev.tap.call_args_list])

    def test_two_known_mistakes_that_take_turns_do_not_hold_the_game_up(self):
        h, n = self._shop(), [0]                                             # 12-21, offline: 6 s before every gesture, for a whole prep
        h.vis.is_shop_open.return_value = h.vis.is_shop_collapsed.return_value = False
        h.vis.is_holding_unit.side_effect = lambda im: n.__setitem__(0, n[0] + 1) or n[0] % 3 == 0
        h.vis.detect_phase.return_value = "unknown", {}
        h.fresh, h.fooled = False, dict(holding=2, other=2)
        began = h.clock.t
        with with_time(h):
            h.clear()
        self.assertLess(h.clock.t - began, 1.)
        h.dev.tap.assert_not_called()
        h.fooled, h.passed, began = dict(holding=2), None, h.clock.t         # the other one is not known yet: it gets its time
        with with_time(h):
            h.clear()
        self.assertGreater(h.clock.t - began, 2.)

    def test_a_diamond_that_is_only_imagined_leaves_no_panel_behind(self):
        h, panel = self._shop(), [False]                                     # 12-21, offline: every gesture of a whole prep went into the panel
        h.vis.is_shop_open.return_value = h.vis.is_shop_collapsed.return_value = False
        h.vis.cancel_button.return_value = 700, 400
        h.dev.tap.side_effect = lambda x, y, **k: panel.__setitem__(0, not (x > 1300 and y < 300) if panel[0] else (x, y) == (700, 400))
        with with_time(h):
            h.clear()
        self.assertFalse(panel[0])
        self.assertLess(h.dev.tap.call_count, 6)

    def test_a_fight_that_does_not_end_gets_the_button_of_the_lost_server(self):
        m, clock = memory_play.MemoryPlay(), Clock()
        m.mem, m.vis, m.dev, m.battle_frame, m.connected = Mock(), Mock(), Mock(stop=SimpleNamespace(check=lambda: None, sleep=clock.sleep)), Mock(), lambda *q: True
        m.vis.detect_phase.return_value, m.g = ("battle", {}), {}
        m.mem.state = SimpleNamespace(phase=4, round_num=15)
        with patch.object(memory_play, "time", clock), patch.object(a.live, "log"):
            taps = []
            for _ in range(1500):
                m.step()
                taps.append(m.dev.tap.call_count)
            self.assertEqual((taps[1190], taps[1210], taps[-1]), (0, 1, 2))        # after 5 minutes, then once a minute
            m.mem.state.round_num = 1
            for _ in range(1000):
                m.step()
            self.assertEqual(m.dev.tap.call_count, 2)

    def test_a_lost_match_gets_three_touches_and_a_game_that_is_not_ours_none(self):
        for book, page, want in (({"round_done": 4}, "unknown", 3), ({"round_done": 4}, "prep", 0), ({"result": "win"}, "unknown", 0), (None, "unknown", 0)):
            m, clock = memory_play.MemoryPlay(), Clock()
            m.vis, m.dev, m.connected, m.g, m._down = Mock(), Mock(stop=SimpleNamespace(check=lambda: None, sleep=clock.sleep)), lambda *q: False, book, clock.t
            m.vis.detect_phase.return_value = page, {}
            with patch.object(memory_play, "time", clock), patch.object(a.live, "log"):
                for _ in range(400):
                    m.step()
                    if clock.t < 1012:
                        m.dev.tap.assert_not_called()
            self.assertEqual([q.args for q in m.dev.tap.call_args_list], [memory_play.RESYNC] * want)

    def test_a_fight_is_not_touched_while_the_client_connects_again(self):
        """12-21, round 14: connected again by itself, found after 17 s, told the round after 40 s; two touches went into the fight"""
        for fighting, linked_at, first in ((True, 17, None), (True, None, 60), (False, 5, None), (False, None, 12)):
            m, clock = memory_play.MemoryPlay(), Clock()
            t0, taps = clock.t, []
            m.vis, m.mem, m.alert, m.g, m._fighting = Mock(), Mock(), Mock(), {"round_done": 13}, fighting
            m.dev = Mock(stop=SimpleNamespace(check=lambda: None, sleep=clock.sleep))
            m.dev.tap.side_effect = lambda *q, **k: taps.append(clock.t - t0)
            m.vis.detect_phase.return_value, m.mem.state.round_num = ("unknown", {}), 0
            m.mem.ensure_attached.side_effect = lambda: linked_at is not None and clock.t - t0 >= linked_at
            with patch.object(memory_play, "time", clock), patch.object(a.live, "log"):
                while clock.t - t0 < 75:
                    m.step()
            if first is None:
                self.assertEqual(taps, [])
            else:
                self.assertTrue(first < taps[0] < first + 2, taps)

    def test_a_connection_just_found_is_not_thrown_away(self):
        """12-21: the lobby had taken more than 15 s, and so the connection of the new game was dropped at once and looked for again: 44 s"""
        m, clock = memory_play.MemoryPlay(), Clock()
        t0, dropped = clock.t, []
        m.mem, m.vis, m.alert = Mock(), Mock(), Mock()
        m.mem.state.round_num = 0
        m.mem.ensure_attached.side_effect = lambda: clock.t - t0 >= 16
        m.mem.reset_match.side_effect = lambda **k: dropped.append(clock.t - t0)
        with patch.object(memory_play, "time", clock), patch.object(a.live, "log"):
            while clock.t - t0 < 40:
                self.assertFalse(m.connected(None, "unknown"))
                clock.sleep(.3)
        self.assertTrue(31 <= dropped[0] < 32 and len(dropped) == 1, dropped)

    def test_the_fight_does_not_begin_before_the_answer_to_the_last_swipe(self):
        h = fake_hands()
        with with_time(h):
            h.swipe(500, 500, "RIGHT")
            t, looked = h.clock.t, []
            h.ready(lambda: looked.append(h.clock.t))
        self.assertGreaterEqual(looked[0] - t, 1.2)

    def test_nothing_is_tapped_once_the_round_is_over_or_memory_is_gone(self):
        for change in (lambda h: setattr(h.mem.state, "phase", 4), lambda h: setattr(h.mem.state, "round_num", 6), lambda h: setattr(h, "live", lambda: False)):
            h = self._shop()
            change(h)
            with with_time(h), self.assertRaises(Redo):
                h.refresh()
            h.dev.tap.assert_not_called()

    def test_a_time_out_dialog_ends_the_waiting(self):
        h = self._shop()
        h.dev.tap.side_effect = lambda *q, **k: setattr(h.vis.sync_timeout, "return_value", True)
        with with_time(h), self.assertRaises(SyncTimeout):
            h.refresh()
        self.assertEqual(h.dev.tap.call_count, 1)

    def test_a_card_that_does_not_take_the_touch_yet_gets_another_one_soon(self):
        h, chosen, said = fake_hands(phase=2), [], []
        h.vis.detect_phase.return_value = "tactical_choice", {}
        h.vis.choice_confirm.side_effect = lambda im, i: None if chosen else (981, 731)
        began = h.clock.t

        def tap(x, y, wait=0.):
            h.clock.sleep(wait)
            if y > 700 and h.clock.t - began > 1.:          # both times on 12-19 the first touch came too early and 4 s were lost
                chosen.append(x)
        h.dev.tap.side_effect = tap
        with with_time(h):
            h.choose(1, lambda: not chosen or h.clock.t - began < 3., lambda: said.append(1))
        self.assertEqual((chosen, said), ([981], [1]))      # the button is gone once it was taken: no second touch
        self.assertLess(h.clock.t - began, 4.)

    def test_a_picture_between_two_rounds_is_not_swiped_at(self):
        h, until = self._shop(), [0.]
        h.vis.is_shop_open.side_effect = lambda im: h.clock.t >= until[0]
        h.vis.is_shop_collapsed.return_value = False
        h.vis.is_holding_unit.side_effect = lambda im: h.clock.t < until[0]
        h.vis.detect_phase.return_value = "unknown", {}
        for lifted, swipes in ((False, 0), (True, 1)):      # 隐秘核心已解锁 looks like a unit in hand for a second or two
            h.drags.clear()
            h.lifted, until[0] = h.clock.t if lifted else -1e9, h.clock.t + 2.2
            with with_time(h):
                h.clear()
            self.assertEqual(len(h.drags), swipes)

    def test_a_panel_over_a_collapsed_shop_is_closed(self):
        h, taps = self._shop(), []
        panel, down = [True], [True]
        h.vis.is_shop_open.side_effect = lambda im: not down[0]
        h.vis.is_shop_collapsed.side_effect = lambda im: down[0]

        def tap(x, y, wait=0.):
            taps.append((x, y))
            if panel[0]:                                    # it takes every touch; only one on the empty side closes it
                panel[0] = not (x > 1300 and y < 300)
            elif (x, y) == (1790, 940):
                down[0] = False
        h.dev.tap.side_effect = tap
        with with_time(h):
            h.clear()
        self.assertFalse(down[0] or panel[0])
        self.assertLessEqual(len(taps), 4)

    def test_a_panel_that_is_only_imagined_does_not_hold_the_game_up(self):
        h = self._shop()
        h.vis.has_blue_hp_bar.return_value = True
        with with_time(h):
            h.clear()
        self.assertEqual(h.dev.tap.call_count, 3)

    def test_the_loop_outlives_whatever_goes_wrong(self):
        m = memory_play.MemoryPlay()
        clock, told = Clock(), []
        steps = iter([Redo("局面变了"), Hold("请登录"), Hold("请登录"), SyncTimeout(), RuntimeError("截图失败"), KeyError("x"), None, "win"])

        def step():
            x = next(steps)
            if isinstance(x, Exception):
                raise x
            return x
        m.step, m.alert, m.bridge, m.vis, m.mem = step, lambda *q: told.append(q), Mock(), Mock(), Mock()
        m.vis.sync_timeout.return_value = False
        m.dev = Mock(stop=SimpleNamespace(check=lambda: None, sleep=clock.sleep))
        with patch.object(memory_play, "time", clock), patch.object(a.live, "log"), patch.object(a.live, "save_debug"):
            self.assertEqual(m.play_match(), "win")
        self.assertEqual([q[0] for q in told if q[0] == "hold"], ["hold"])       # said once, not every second
        m.dev.tap.assert_called_once_with(960, 736, wait=1.)                     # the button of the TIME_OUT dialog
        steps = iter([RuntimeError("模型进程已退出")])
        with patch.object(memory_play, "time", clock), patch.object(a.live, "log"), patch.object(a.live, "save_debug"), self.assertRaises(memory_play.Restart):
            m.play_match()
        steps = iter([a.StopRequested("F8")])
        with self.assertRaises(a.StopRequested):
            m.play_match()

    def test_what_is_said_while_no_match_is_to_be_seen(self):
        for page, attached, word in (("unknown", False, "请打开游戏"), ("unknown", True, "请打开游戏"), ("prep", True, "随便买一张"), ("tactical_choice", True, "还没有本局"), ("prep", False, "未连接")):
            m = memory_play.MemoryPlay()
            m.mem, m.vis, m.alert, m.load_state, said = Mock(), Mock(), Mock(), lambda: None, []
            m.mem.ensure_attached.return_value, m.mem.state.round_num = attached, 0
            with patch.object(resume, "prep_on_screen", return_value=None), patch.object(resume, "prep_in_memory", return_value=None), patch.object(a.live, "log", said.append):
                self.assertFalse(m.connected(None, page))
            self.assertIn(word, said[0])

    def test_a_prep_is_found_in_memory_when_the_screen_shows_no_number(self):
        """round 15 shows ?? (12-20: the player waited there for ever)"""
        st = SimpleNamespace(player_round=0, lp=0, funds=0)
        bonds = bytes([0, 26]) + b"".join(bytes([0, 0, 0, 0, 0, k, 0]) for k in range(26))
        block = lambda rnd, lp, gold: bytes(40) + bytes([1, 0, lp, rnd, 5, gold]) + bytes(9) + bonds + bytes(30)
        dec = SimpleNamespace(state=st, cat=SimpleNamespace(num_to_bond=dict.fromkeys(range(26))), pending_sync=[(300, block(15, 13, 12))])
        with patch.object(resume, "prep_on_screen", side_effect=lambda d, rnd, lp, gold: SimpleNamespace(units=[1], got=(rnd, lp, gold)) if (rnd, lp, gold) == (15, 13, 12) else None):
            for q, want in ((dict(), True), (dict(lp=13, gold=12, least=14), True), (dict(lp=12), False), (dict(gold=11), False), (dict(least=16), False)):
                x = resume.prep_in_memory(dec, **q)
                self.assertEqual(x is not None and x.got == (15, 13, 12), want, q)
            st.player_round, st.lp, st.funds, dec.pending_sync = 15, 13, 12, []
            self.assertEqual(resume.prep_in_memory(dec, lp=13).got, (15, 13, 12))

    def test_the_core_is_still_known_after_a_new_connection_in_round_15(self):
        c = a.Controller.__new__(a.Controller)
        c.mem = SimpleNamespace(state=SimpleNamespace(round_num=15, hidden_boss_id="", next_enemies=[]))
        core = sorted(a.CORES)[0]
        with patch.object(a.live, "log"):
            for g, rnd, want in (({"core15": core}, 15, core), ({}, 15, None), ({"core15": core}, 14, None)):
                c.g, c.mem.state.round_num = g, rnd
                self.assertEqual(c.hidden_core(), want)

    def test_the_book_is_taken_up_only_for_its_own_game(self):
        from mumu_bridge.protocol import MatchState, UnitPiece
        base = lambda k: k[:-1] + "a"
        unit = lambda uid, cid: UnitPiece(uid=uid, num_id=1, chess_id=cid, name=cid, on_board=False, bench_slot=0)
        book = dict(info_seen=True, stage_seen=True, round_done=12, stage_guess="act3autochess_m04", boss="boss_4", band_id=BAND, focus=MAIN, pid=7, disabled_bonds=["docShip"],
                    active_cores=[MAIN], pieces=[dict(id=f"chess_char_{i}_01_a", mem_uid=i) for i in (1, 2, 3, 4)])
        # 12-19: the game after a restart. The packet that opened it is gone from memory, some operators are new, one is elite now
        st = MatchState(round_num=13, phase=3, units=[unit(1, "chess_char_1_01_a"), unit(2, "chess_char_2_01_b"), unit(3, "chess_char_3_01_a"), unit(99, "chess_char_5_12_a")])
        self.assertTrue(resume.opening(st, book, 7, base))
        self.assertEqual((st.mode_id, st.band_id, st.stage_id, st.banned_bonds), ("mode_single_20", BAND, "act3autochess_m04", ["docShip"]))
        memory_play.check_match(st)
        other = lambda: MatchState(round_num=13, phase=3, units=[unit(i, f"chess_char_6_0{i}_a") for i in (1, 2, 3)])       # the same numbers, other operators
        self.assertFalse(resume.opening(other(), book, 7, base))
        self.assertFalse(resume.opening(MatchState(round_num=3, phase=3, units=st.units), book, 7, base))                  # before what the book has seen
        self.assertFalse(resume.opening(MatchState(round_num=13, phase=3, units=[st.units[0], *other().units[1:]]), book, 8, base))     # another client process: one is not enough
        self.assertFalse(resume.same_game(st, dict(book, result="lose"), base))
        self.assertFalse(resume.same_game(st, dict(book, boss="boss_1"), base))

    def test_the_network_is_told_the_simulators_tile_of_a_fielded_operator(self):
        from mumu_bridge.protocol import MatchState, UnitPiece
        c = a.Controller.__new__(a.Controller)
        u = lambda uid, pos: UnitPiece(uid=uid, num_id=1, chess_id="x_a", name="x", on_board=True, pos=pos, facing=1)
        c.mem = SimpleNamespace(state=MatchState(round_num=5, phase=3, units=[u(1, (3, 5)), u(2, (4, 4))]))
        told = lambda g: {p["mem_uid"]: c.cell_req(p)[:2] for p in g["pieces"]}
        book = lambda at, rnd=5: dict(fielded=dict(round=rnd, at=at), pieces=[dict(mem_uid=x.uid, loc="board", cell=[x.pos[0] + 7, x.pos[1], "RIGHT"]) for x in c.mem.state.units])
        g = book({"1": [[10, 5, "RIGHT"], [9, 3, "RIGHT"]]})
        c.as_simulated(g)
        self.assertEqual(told(g), {1: [9, 3], 2: [11, 4]})
        for g in (book({"1": [[10, 6, "RIGHT"], [9, 3, "RIGHT"]]}),          # somebody has moved it: what memory shows
                  book({"1": [[10, 5, "RIGHT"], [11, 4, "RIGHT"]]}),         # two on one tile
                  book({"1": [[10, 5, "RIGHT"], [9, 3, "RIGHT"]]}, rnd=4)):  # of the last round
            c.as_simulated(g)
            self.assertEqual(told(g), {1: [10, 5], 2: [11, 4]})
        c.mem.state.summons = {2: (True, 2, 3, 1, -1)}                       # a summon that could not be taken back stands on that tile
        g = book({"1": [[10, 5, "RIGHT"], [9, 3, "RIGHT"]]})
        c.as_simulated(g)
        self.assertEqual(told(g), {1: [10, 5], 2: [11, 4]})
        c.mem.state.summons = {}
        g = book({"7": [[10, 5, "RIGHT"], [9, 3, "RIGHT"]]})                 # merged into another one, which stands there now
        c.as_simulated(g)
        self.assertEqual(told(g), {1: [9, 3], 2: [11, 4]})


class LeaderCameraTests(unittest.TestCase):
    def test_the_bar_tells_the_side_and_without_one_it_is_the_right(self):
        for bar in (1, -1, None):                           # 12-20: the green tiles were asked as well, and told the wrong side three times
            h = fake_hands([], [])
            v = h.vis
            v.cam, v.dcam, v.boss_bar_side.side_effect = [0., 0.], [0., 0.], lambda img: bar
            with with_time(h):
                h.camera(14, a.Controller.boss_camera.__get__(SimpleNamespace(vis=v)))
            self.assertEqual((v.cam[0], h.dev.touch_down.called), (56. * (bar or 1), False))
            self.assertEqual(v.dcam[0] > 0, v.cam[0] > 0)

    def _leader(self, truth, thought, late=False):
        """operators in a leader round whose camera stands on the side truth; the player thinks thought. late: every answer comes one drag later"""
        units = [SimpleNamespace(uid=k, on_board=True, pos=(3, c), facing=1, bench_slot=-1) for k, c in ((1, 4), (2, 5), (3, 8))]
        h = fake_hands(units, round_num=14)
        h.vis.cam, h.vis.dcam = [56. * thought, 0.], [27. * thought, 0.]
        h.proven, h.tests, h.off, waiting, h.made = False, 0, 0, [], []

        def put(uid, r, c, d, k):
            """the finger meets the operator that is meant only with the camera on the right side"""
            h.seen = BLACK
            h.made.append((uid, d))
            if h.vis.cam[0] * truth > 0:
                waiting.append((uid, d))
            if waiting and not (late and len(h.made) % 2):
                u, e = waiting.pop(0)
                h.unit(u).facing = ("UP", "RIGHT", "DOWN", "LEFT").index(e)
            return "ok" if cell_of(h.unit(uid))[2] == d else "miss"
        h._put = put
        return h

    def test_memory_tells_the_side_of_the_camera_however_late_its_answer_comes(self):
        for truth in (1, -1):
            for thought in (1, -1):
                for late in (False, True):
                    h = self._leader(truth, thought, late)
                    with with_time(h):
                        h.prove()
                    self.assertEqual((h.proven, h.vis.cam[0], h.vis.dcam[0]), (True, 56. * truth, 27. * truth), (truth, thought, late))
                    self.assertEqual({uid for uid, _ in h.made}, {3})                         # the one without a neighbour
                    if not late:
                        self.assertEqual(h.unit(3).facing, 1)                                 # and back again

    def test_a_proven_camera_is_not_turned_round_by_drags_that_fail(self):
        h = self._leader(1, 1)                              # 12-20, offline: it was turned 50 times in one prep, and an operator sold for his neighbour
        with with_time(h):
            h.prove()
            n = len(h.made)
            for _ in range(9):
                h._side(1, {2: None})
                h.prove(need=False)
        self.assertEqual((h.vis.cam[0], len(h.made)), (56., n))

    def test_the_bar_is_found_at_every_height(self):
        from fixed_ui import FixedUI
        for y in (400, 520, 538, 568):                      # the leaders of 12-18 to 12-20: 38%, 48%, 50% and 53% of the height
            for x, side in ((1355, 1), (300, -1)):
                img = np.full((1080, 1920, 3), 60, np.uint8)
                img[y:y + 8, x:x + 279] = 40, 40, 200
                self.assertEqual(FixedUI.boss_bar_side(img), side)
                img[y:y + 8, x + 100:x + 180] = 60          # too short: red hair, a banner
                self.assertIsNone(FixedUI.boss_bar_side(img))


class ConnectionTests(unittest.TestCase):
    """12-21: after the network had broken in round 12, two buffers of the match lay in memory, the dead one first"""

    def _attach(self, grows):
        from mumu_bridge import mem_reader as m
        found = [SimpleNamespace(addr=1010 + 100 * i, sbuf_addr=i, ring_start=1000 + 100 * i, ring_size=100, write_off=50, is_midmatch=False) for i in range(len(grows))]
        clock, looks = Clock(), []

        def sbuf(raw, addr):
            looks.append(addr)
            off = 50 + (grows[addr] is not None and clock.monotonic() - began >= grows[addr])
            return SimpleNamespace(sb_data=1000 + 100 * addr, sb_datalen=100, write_off=off)
        began = clock.monotonic()
        with patch.object(m, "scan_live_match_buffers", lambda pid: found), patch.object(m, "read_bytes", lambda *q: b""), patch.object(m, "_parse_valid_sbuf", sbuf), patch.object(resume, "time", clock):
            t = resume.LiveTailer(pid=1)
            return t.attach(wait_live_sec=.8), t, clock.monotonic() - began

    def test_the_buffer_that_still_receives_is_taken_and_not_the_first(self):
        c, t, took = self._attach([None, 2.9])
        self.assertEqual((c.sbuf_addr, t.base_addr, t.sbuf_addr, t.ring_start, t.ring_off), (1, 1110, 1, 1100, 10))
        self.assertLess(took, 3.2)

    def test_one_buffer_that_receives_nothing_is_no_match(self):
        c, t, took = self._attach([None])
        self.assertIsNone(c)
        self.assertIsNone(t.base_addr)
        self.assertLess(took, 9)
        self.assertIsNone(self._attach([])[0])

    def test_the_player_reads_memory_with_it(self):
        with patch.multiple(a, live=Mock(), pb=Mock(), audit=Mock(), mem_state=Mock()):
            a.configure()
            self.assertIs(a.mem_state.MuMuStreamTailer, resume.LiveTailer)


class RoomTests(unittest.TestCase):
    """12-19 22:49: four offline games took the last memory, and the training of another session crashed"""

    def _run(self, gb, n=2):
        import runtime, subprocess, sys, time                                                                              # noqa: E401
        ps, began = [], time.monotonic()

        def start(i):
            ps.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(.6 if %d else 30)" % (gb[-1] >= 6)], creationflags=0x08000000))
            return ps[-1]
        free = lambda: gb[min(len(gb) - 1, int((time.monotonic() - began) / .25))]
        try:
            return runtime.look_after(start, n, free=free, every=.05, apart=.1), ps
        except SystemExit as e:
            return str(e), ps

    def test_offline_games_do_not_begin_without_room(self):
        import runtime
        self.assertGreater(runtime.room(), 0)
        runtime.enough(lambda: 12.5)
        with self.assertRaises(SystemExit):
            runtime.enough(lambda: 11.9)

    def test_they_end_by_themselves_before_the_memory_does(self):
        said, ps = self._run([20.])
        self.assertEqual((said, len(ps)), ([0, 0], 2))
        said, ps = self._run([10., 5.])
        self.assertIn("停下", said)
        self.assertTrue(ps and all(q.wait(5) for q in ps))          # ended from outside, none is left


class KeeperTests(unittest.TestCase):
    """console.py: an agent that ends by itself is started again, one that the user stops is not"""

    def test_when_the_agent_is_started_again(self):
        k = console.Keeper()
        k.asked(3, True)
        k.running(0.)
        self.assertEqual(k.ended(3, 5.), 3)                     # before the first game has begun: the old book is still to be left out
        self.assertEqual((k.due, k.left(), k.fresh), (8., 3, True))
        self.assertIsNone(k.ended(3, 6.))                       # it is told only once
        k.running(8.)
        for line in ("[10:00:00] ========== 开始第 1/3 局 | 审计目录=x ==========", "[10:20:00] ========== 第 1/3 局结果: win | y ==========",
                     "[10:20:05] ========== 开始第 2/3 局 | 审计目录=z =========="):
            k.read(line)
        self.assertEqual(k.ended(0xC0000005, 1300.), 3)         # twenty minutes were played: the waiting begins anew
        self.assertEqual((k.left(), k.fresh), (2, False))
        waits = []
        for _ in range(5):
            k.running(0.)
            waits.append(k.ended(1, 20.))
        self.assertEqual(waits, [10, 30, 60, 60, 60])

    def test_a_stop_stays_a_stop_when_the_cleaning_up_fails(self):
        import contextlib

        for tripped, what, code in ((True, a.StopRequested("F8"), 0), (False, RuntimeError("x"), 3)):
            @contextlib.contextmanager
            def models(**q):
                try:
                    yield {}, None
                finally:
                    raise TimeoutError("the model does not end")
            dev = Mock(stop=SimpleNamespace(_tripped=tripped))
            with (patch.object(a, "models", models), patch.object(a, "configure"), patch.object(a, "check_device"), patch.object(a, "skills_to_set", return_value=[]),
                  patch.object(a.fast, "raise_priority"), patch.object(a.live, "FastDevice", return_value=dev), patch.object(a, "play", side_effect=what), patch.object(a.live, "log"),
                  patch.object(a.summons.RecordingDecoder, "folder", None), patch("builtins.print"), patch.object(a.sys, "argv", ["agent.py", "play", "--focus", str(FOCUS), "--games", "1"])):
                try:
                    a.main()
                    got = 0
                except SystemExit as e:
                    got = e.code
            self.assertEqual(got, code)
            dev.close.assert_called_once()

    def test_when_it_is_not(self):
        for code, line in ((0, ""), (console.REFUSED, ""), (3, "[1] ========== 第 1/1 局结果: lose | y ==========")):
            k = console.Keeper()
            k.asked(1, False)
            k.running(0.)
            k.read(line)
            self.assertIsNone(k.ended(code, 5.))
        k = console.Keeper()
        k.asked(1, False)
        k.running(0.)
        self.assertFalse(k.cancel())                            # F8 or the button, then the process is ended by force
        self.assertIsNone(k.ended(1, 5.))
        k.asked(1, False)
        k.running(0.)
        k.ended(3, 5.)
        self.assertTrue(k.cancel())                             # while the next start is waited for
        self.assertIsNone(k.due)


class LedgerAndSummonTests(unittest.TestCase):
    """what the parity driver (parity.py) has found, each as a small case; and the summons, which only exist by hand on the client"""

    OPS = {"chess_char_5_12_a": 11, "chess_char_3_14_b": 12, "chess_char_2_08_b": 13, "chess_char_3_13_a": 14}

    def _ctrl(self, *units, rnd=8, summons=None):
        from mumu_bridge.protocol import MatchState
        c = a.Controller.__new__(a.Controller)
        c.cat = SimpleNamespace(base_of=lambda k: k[:-1] + "a", name_of_op=lambda k: k,
                                raw={"gains": ["chess_char_2_08_a", "chess_char_2_08_b", "chess_char_3_13_a", "chess_char_3_13_b"]})
        c.mem, c.vis, c.dev, c.audit = Mock(), Mock(), Mock(), Mock()
        c.mem.ready, c.mem_live = True, Mock(return_value=True)
        c.mem.state = MatchState(mode_id="mode_single_20", band_id=BAND, active_bond_pool=[MAIN], round_num=rnd, phase=3, units=list(units))
        c.mem.state.summons = dict(summons or {})
        c.alert = Mock()
        return c

    @staticmethod
    def _unit(uid, cid, cell=None, slot=-1, facing=1):
        from mumu_bridge.protocol import UnitPiece
        return UnitPiece(uid=uid, num_id=1, chess_id=cid, name=cid, on_board=cell is not None, pos=cell, bench_slot=slot, facing=facing)

    def _book(self, c, g):
        g["pieces"] = [dict(id=u.chess_id, mem_uid=u.uid, loc="board" if u.on_board else "bench", slot=None if u.on_board else u.bench_slot,
                            cell=[u.pos[0] + 7, u.pos[1], "RIGHT"] if u.on_board else None) for u in c.mem.state.units]
        c._order_pieces(g)
        return {p["mem_uid"]: p for p in g["pieces"]}

    def test_merge_counts_as_bought_now_and_promotion_keeps_its_round_and_price(self):
        c, g = self._ctrl(*[self._unit(i, "chess_char_4_05_a", slot=i) for i in (1, 2, 3)], rnd=4), {}
        self._book(c, g)
        c.mem.state.units, c.mem.state.round_num = [self._unit(9, "chess_char_4_05_b", slot=1)], 6
        self.assertEqual(self._book(c, g)[9]["bought"], 6)             # three copies used up: a new operator of this round
        self.assertEqual(c.sell_req(g, {"mem_uid": 9}), {})
        c, g = self._ctrl(self._unit(5, "chess_char_4_05_a", slot=0), rnd=4), {}
        self._book(c, g)
        c.mem.state.units, c.mem.state.round_num = [self._unit(5, "chess_char_4_05_b", slot=0)], 6
        self.assertEqual(self._book(c, g)[5]["bought"], 4)             # 博士投影: the same operator
        self.assertEqual(c.sell_req(g, {"mem_uid": 5}), {"promoted": True})
        c, g = self._ctrl(rnd=4), {}
        self._book(c, g)
        c._acting, c.mem.state.units = {"id": "chess_char_4_05_a"}, [self._unit(7, "chess_char_4_05_b", slot=0)]
        self._book(c, g)                                               # 升华: bought as a normal card
        self.assertEqual(c.sell_req(g, {"mem_uid": 7}), {"promoted": True})

    def test_nothing_is_tapped_behind_a_reward_offer_and_the_shop_comes_back(self):
        from mumu_bridge.protocol import ShopSlot
        row = [ShopSlot(i, 2, 50 + i, "chess", f"chess_char_2_0{i + 1}_a", "") for i in range(3)]
        offer = [ShopSlot(i, 0, 60 + i, "chess", f"chess_char_3_0{i + 1}_a", "") for i in range(3)]
        c, g, st = self._ctrl(), dict(pieces=[]), dict(ban_refresh=False, ban_buy_slots={2})
        c.mode_id, c.allow_freeze, c.account_skills, c.account_ops = "mode_single_20", True, None, {}
        ban = lambda: c.build_bridge_state(g, {"cards": []}, st)[0]["ban"]
        c.mem.state.shop_slots = row
        self.assertFalse(c._behind_offer(dict(kind="refresh", desc=""), st))      # an open shop: everything goes through
        ban()
        c.mem.state.shop_slots = offer
        for act in (dict(kind="refresh"), dict(kind="level"), dict(kind="buy", slot_idx=1)):
            self.assertTrue(c._behind_offer(dict(act, desc=""), st))
        for kind in ("sell", "offer", "end", "field"):
            self.assertFalse(c._behind_offer(dict(kind=kind, desc="", slot_idx=0), st))
        x = ban()
        self.assertEqual([x["refresh"], x["upgrade"], x["freeze"], x["buySlots"]], [True, True, False, [1, 2]])
        c.mem.state.shop_slots = row                                              # the reward is taken
        x = ban()
        self.assertEqual([x["refresh"], x["upgrade"], x["freeze"], x["buySlots"]], [False, False, False, [2]])
        c.dev.tap.assert_not_called()

    def test_front_trigger_counts_by_her_tier_at_the_start_of_the_round(self):
        row = [self._unit(2, "chess_char_3_13_a", (3, 7)), self._unit(3, "chess_char_2_08_b", (4, 7)), self._unit(4, "chess_char_3_14_b", (2, 6))]
        for tier, hits in (("a", ["chess_char_3_13_a"]), ("b", ["chess_char_3_13_a", "chess_char_2_08_b"])):
            c = self._ctrl(self._unit(1, "chess_char_5_12_" + tier, (2, 7), facing=0), *row)
            self.assertEqual(c._front_hits(), hits)

    def test_decoder_keeps_summons_apart_from_their_owners(self):
        import struct
        from summons import RecordingDecoder, listed
        kinds = {v: k for k, v in self.OPS.items()}
        cat = SimpleNamespace(bonds={}, resolve_num=lambda n: ("chess", {"chessId": kinds[n]}) if n in kinds else ("none", None),
                              chess_name=lambda k: k, is_golden_chess=lambda k: k.endswith("_b"), item_name=lambda k: k)
        rec = lambda uid, r, c, d, b: struct.pack(">IhhBB", uid, r, c, d, b)
        place = [rec(71, 3, 6, 1, 0), rec(71, -1, -4, 0, 3), rec(72, 0, 0, 0, 0)]
        block = (bytes([0, 0, 18, 8, 4, 9, 5, 1, 0, 0, 0, 0, 0, 1]) + struct.pack(">H", 2)
                 + struct.pack(">IHHHB", 71, 0, 12, 0, 2) + struct.pack(">IHHHB", 72, 0, 14, 0, 1) + struct.pack(">HH", 0, 0)
                 + struct.pack(">H", len(place)) + b"".join(place))
        dec = RecordingDecoder(cat)
        dec.feed(0x0132, block)
        st = dec.state
        self.assertEqual([(u.uid, u.on_board, u.pos, u.bench_slot) for u in st.units], [(71, True, (3, 6), -1), (72, False, None, 0)])
        self.assertEqual(listed(st), [(71, False, -1, -4, 0, 4)])
        dec.feed(0x0148, bytes([0]) + struct.pack(">H", 1) + rec(71, 4, 7, 2, 3) + struct.pack(">H", 0))
        self.assertEqual(listed(st), [(71, True, 4, 7, 2, -1)])
        self.assertEqual(st.units[0].pos, (3, 6))
        st.units[0].on_board = False
        self.assertEqual(listed(st), [])                               # gone with its owner

    def test_the_answer_to_the_freeze_button_is_read(self):
        from mumu_bridge.protocol import ShopSlot
        from summons import RecordingDecoder
        d = RecordingDecoder(SimpleNamespace(bonds={}))
        d.state.shop_slots = [ShopSlot(0, 3, 1, "chess", "a", "a"), ShopSlot(1, 0, 0, "unknown", "id_0", "", False, True)]
        for flag in (1, 0, 1):
            d.feed(0x0140, bytes((1, flag)))
            self.assertEqual([s.frozen for s in d.state.shop_slots], [bool(flag), False])
            self.assertEqual(d.state.shop_frozen, bool(flag))

    def test_the_strength_of_the_enemies_outlives_the_packets_that_follow(self):
        from summons import RecordingDecoder
        d, c = RecordingDecoder(SimpleNamespace(bonds={})), self._ctrl(rnd=5)
        base = next(k for k in RecordingDecoder.__mro__[1:] if "feed" in vars(k))
        given = ["aceffect_enemy_7", "aceffect_enemy_7", "aceffect_enemy_2_3"]
        with patch.object(base, "feed", lambda s, cmd, payload: None):
            d.state.round_num = 5
            d.feed(0x012E, b"\x00\x05".join(e.encode() for e in [*given, "aceffect_band_97"]) + b"\x00")
            d.state.effects = []                                       # what the decoder makes of any later packet of the same prep
            d.feed(0x0132, b"\x00" * 8)
        c.mem.state = d.state
        self.assertEqual(c.enemy_effects(), given)
        d.state.round_num = 6                                          # the list of another round says nothing
        self.assertEqual(c.enemy_effects(), [])

    def test_summon_is_placed_and_taken_back_by_memory(self):
        owner = self._unit(71, "chess_char_3_14_b", (3, 6))
        c = self._ctrl()
        h = c.hands = fake_hands([owner, self._unit(72, "chess_char_3_13_a", slot=0)], round_num=8)
        c.mem = h.mem
        st = h.mem.state
        st.summons = {71: (False, -1, -4, 1, 4)}
        self.assertEqual(h.free_bench(), [1, 2, 3, 5, 6, 7, 8, 9])
        touched = []
        h.vis.in_facing_mode.side_effect = lambda im: len(touched) == 2 and not st.summons[71][0]

        def up(n):
            touched.append(h.drags[-1])
            if len(touched) == 3:                                      # the first one is lost, the second lands, the third is the swipe in the diamond
                st.summons = {71: (True, 2, 8, 1, -1)}
            if h.drags[-1][1][0] >= 4000:
                st.summons = {71: (False, 0, 0, 0, h.drags[-1][1][0] - 4000)}
        h.after = up
        plan = {"tokens": [dict(owner=71, id="token_10028_vigil_wolf", name="狼群", row=9, col=8, dir="RIGHT")]}
        g = {}
        with patch.object(a.live, "log"), with_time(h):
            c._summons_out(g, plan)
            self.assertEqual([(q["ok"], q["cell"]) for q in g["summon_audit"]], [(True, [9, 8, "RIGHT"])])
            self.assertEqual([q[1] for q in touched[:2]], [(2008, 209)] * 2)
            self.assertEqual(g["summons"], [{"id": "token_10028_vigil_wolf", "owner": 71, "cell": [9, 8, "RIGHT"]}])
            c.recall_summons()
            self.assertEqual(st.summons[71][0], False)
            h.after = lambda n: None                                   # nothing gets through: said aloud, and written down
            c._summons_out(g, plan)
        self.assertFalse(g["summon_audit"][-1]["ok"])
        self.assertEqual(g["summons"], [])
        c.alert.assert_called_once()

    def test_a_wolf_has_no_diamond_and_one_drag_is_enough(self):
        h = fake_hands([self._unit(71, "chess_char_3_14_b", (3, 6))], round_num=8)
        st, said = h.mem.state, []
        st.summons = {71: (False, -1, -4, 1, 4)}
        landed = [None]
        h.after = lambda n: landed.__setitem__(0, h.clock.t + .4)      # the shop is back before memory has it

        def poll():
            if landed[0] and h.clock.t >= landed[0]:
                st.summons = {71: (True, 2, 8, 1, -1)}
        h.mem.poll, h.log = poll, said.append
        with with_time(h):
            self.assertTrue(h.place_summon(71, 9, 8, "RIGHT"))
        self.assertEqual((len(h.drags), said), (1, []))

    def test_one_of_three_summons_stands_and_the_rest_wait(self):
        c = self._ctrl()                                               # 全自动造型仪: the record on the bench hid the one that stood already
        h = c.hands = fake_hands([self._unit(71, "chess_char_3_19_a", (3, 6))], round_num=8)
        c.mem, st = h.mem, h.mem.state
        rest = (False, -1, -4, 1, 4)
        st.summons = {71: [rest]}
        h.after = lambda n: setattr(st, "summons", {71: [(True, 2, 8, 1, -1), rest]})
        with patch.object(a.live, "log"), with_time(h):
            self.assertTrue(h.place_summon(71, 9, 8, "RIGHT"))
            self.assertEqual(([q[1] for q in summons.listed(st)], h.summon(71)[1], len(h.drags)), ([True, False], False, 1))
            h.after = lambda n: setattr(st, "summons", {71: [rest]})
            c.recall_summons()                                         # the one that stands goes back, and only that one is touched
            self.assertEqual((summons.listed(st), len(h.drags)), ([(71, *rest)], 2))

    def test_nothing_that_tells_the_hidden_core_is_read(self):
        c = self._ctrl(self._unit(71, "chess_char_3_14_b", (3, 6)))
        st = c.mem.state
        escort, core, common = (SimpleNamespace(enemy_key=k) for k in ("enemy_9040_accrit", "enemy_9035_acspider_2", "enemy_1422_lrsldr_2"))
        st.next_enemies = whole = [common, escort, core]
        seen = []
        c.bridge, c.mode_id = None, "mode_single_20"
        c.mem.sync_enemies = lambda g, rnd, *q: seen.append([e.enemy_key for e in st.next_enemies]) or True
        c.read_enemies({}, 14)
        c.read_enemies({}, 15)
        self.assertEqual(seen, [[e.enemy_key for e in whole], ["enemy_1422_lrsldr_2"]])
        self.assertIs(st.next_enemies, whole)

    def test_the_hidden_core_is_known_when_id_and_escorts_agree(self):
        comes = {"boss_8": "enemy_10027_vtsk", "boss_10": "enemy_9010_acpupp", "boss_15": "enemy_9040_accrit"}
        for core, (name, marks) in a.CORES.items():
            for e in marks:
                self.assertEqual(a.known_core(core, ["enemy_1043_zomsbr", e]), core, (name, e))
        for core, e in comes.items():
            self.assertEqual(a.known_core("", [e]), core)                       # the id is lost: these escorts come with one core only
            for other in a.CORES:
                self.assertEqual(a.known_core(other, [e]), other if other == core else None)      # an id of another match
        both = a.CORES["boss_9"][1] & a.CORES["boss_16"][1]
        self.assertEqual(len(both), 1)
        self.assertIsNone(a.known_core("", both))                               # 铳 and 鳍 bring the same
        self.assertEqual((a.known_core("boss_9", both), a.known_core("boss_16", both)), ("boss_9", "boss_16"))
        for told in ("", "boss_15", "boss_1"):
            self.assertIsNone(a.known_core(told, ["enemy_1043_zomsbr"]))        # nothing to compare it with

    def test_the_hidden_core_is_looked_at_in_round_15_and_goes_to_its_layout_only(self):
        c = self._ctrl(self._unit(71, "chess_char_3_14_b", (3, 6)))
        looked = []

        class State(SimpleNamespace):
            @property
            def hidden_boss_id(self):
                looked.append(self.round_num)
                return "boss_15"
        c.mem.state = State(round_num=1, next_enemies=[SimpleNamespace(enemy_key="enemy_9040_accrit")])
        for c.mem.state.round_num in range(1, 15):
            self.assertIsNone(c.hidden_core())
        self.assertEqual(looked, [])
        c.mem.state.round_num = 15
        self.assertEqual((c.hidden_core(), set(looked)), ("boss_15", {15}))
        sent = []
        with patch.object(a.pb.LayoutBridge, "call", lambda self, req: sent.append(req) or {"ok": True, "placement": [], "placed": []}):
            b = a.Layout.__new__(a.Layout)
            b._active_counters, b.game = {}, {"pieces": []}
            for cmd, rnd in (("layout", 14), ("econ_encode", 15), ("suzuran_obs", 15), ("draft", 15), ("wave", 15), ("fight", 15)):
                try:
                    b.call({"cmd": cmd, "round": rnd, "core": "boss_15", "pieces": []})
                except RuntimeError:
                    pass                # the empty answer is no layout; what was asked is what counts here
            with self.assertRaises(RuntimeError):
                b.call({"cmd": "layout", "round": 15, "core": "boss_15", "pieces": []})
        self.assertEqual([q.get("core") for q in sent], [None] * 6 + ["boss_15"])

    def test_round_15_is_laid_out_against_the_enemy_that_memory_names(self):
        c = self._ctrl(self._unit(71, "chess_char_3_14_b", (3, 6)))
        c.account_skills = None
        for rnd, match, want in ((15, .33, True), (14, .33, False), (14, .67, True), (15, 0, False)):
            g = {"wave": {"round": rnd, "match": match, "pick": {"key": "x"}}}
            self.assertEqual("pick" in c.wave_req(g, rnd), want, (rnd, match))
        self.assertNotIn("pick", c.wave_req({"wave": {"round": 14, "match": 1, "pick": {}}}, 15))


def test_bridge_and_model_parity(hello, ask, bridge, cat):
    from mumu_bridge.protocol import HandItem, MatchState, ShopSlot, UnitPiece

    # 0. Regression: R2 suzuran_obs BEFORE any leader round must still be usable (m.phase == 'PREP')!
    r2_suz = bridge.call({
        "cmd": "suzuran_obs", "phase": "close", "mode": "mode_single_20",
        "round": 2, "stage": "act3autochess_m09", "boss": "boss_4",
        "disabledBonds": ["swiftShip", "unyielding"], "bandId": BAND,
        "lp": 20, "funds": 0, "shopLevel": 2, "deployCap": 2,
        "layers": {MAIN: 3},
        "pieces": [
            {"id": "chess_char_1_10_a", "mem_uid": 30, "at": [10, 7, "UP"]},
            {"id": "chess_char_1_18_a", "mem_uid": 36, "at": [11, 7, "DOWN"]},
        ],
        "items": [], "shopSlots": [], "offers": [],
    })
    assert r2_suz.get("ok") and r2_suz.get("usable"), f"R2 suzuran_obs 不可用: {r2_suz}"
    r2_names = [t["name"] for t in r2_suz["targetMeta"]]
    assert "摆渡人" in r2_names and "拉普兰德" in r2_names, f"R2 铃兰目标缺失: {r2_names}"
    print(f"  [PASS] R2 铃兰指令 (非首领回合首调): targets={r2_names}")

    # 1. R1 economy encoding & AttnNet parity
    req_r1 = {
        "cmd": "econ_encode",
        "mode": "mode_single_20",
        "round": 1,
        "stage": "act3autochess_m10",
        "boss": "boss_1",
        "hiddenBoss": "",
        "disabledBonds": ["yanShip", "sargonShip", "victoriaShip", "kjeragShip", "egirShip", "kazimierzShip", "ursusShip", "iberiaShip", "lethaniaShip"],
        "bandId": BAND,
        "lp": 20,
        "funds": 4,
        "shopLevel": 1,
        "upgradePrice": 5,
        "refreshPrice": 1,
        "freeRefreshes": 0,
        "shopFrozen": False,
        "deployCap": 8,
        "layers": {},
        "bounties": [],
        "pieces": [],
        "items": [],
        "shopSlots": [
            {"slot_idx": 0, "x": 1600, "kind": "chess", "id": "chess_char_1_01_a", "price": 1, "frozen": False, "sold": False},
            {"slot_idx": 1, "x": 1350, "kind": "chess", "id": "chess_char_1_04_a", "price": 1, "frozen": False, "sold": False},
            {"slot_idx": 2, "x": 1100, "kind": "chess", "id": "chess_char_2_08_a", "price": 2, "frozen": False, "sold": False},
            {"slot_idx": 3, "x": 850, "kind": "chess", "id": "", "price": 3, "frozen": False, "sold": True},
            {"slot_idx": 4, "x": 600, "kind": "item", "id": "chess_item_1_01_e_a", "price": 1, "frozen": False, "sold": False},
        ],
        "offers": [],
        "st": {"refreshes": 0, "buys": 0, "sells": 0, "steps": 0},
        "frozeThisPrep": False,
        "fieldedUids": [],
        "benchedUids": [],
        "ban": {},
    }
    enc1 = bridge.call(req_r1)
    assert enc1.get("ok"), f"econ_encode failed: {enc1}"
    assert enc1["phase"] == "econ" and enc1["n"] > 20 and enc1["k"] >= 5
    raw1 = base64.b64decode(enc1["raw_b64"])
    assert len(raw1) == enc1["n"] * 152 + enc1["k"] * 382
    ti1 = np.frombuffer(raw1, dtype="<i2", count=enc1["n"] * 12).reshape(enc1["n"], 12)
    tf1 = np.frombuffer(raw1, dtype="<f4", count=enc1["n"] * 32, offset=enc1["n"] * 24).reshape(enc1["n"], 32)
    # Verify Siracusa goal bit = 1.0 on bond token #6
    sira_rows = tf1[(ti1[:, 0] == 3) & (ti1[:, 1] == 6)]
    assert len(sira_rows) == 1 and float(sira_rows[0, 11]) == 1.0, "Siracusa goal bit missing!"
    # Verify R1 hidden core column = 0
    assert int(ti1[0, 5]) == 0

    ans1 = ask({"cmd": "econ", "n": enc1["n"], "k": enc1["k"], "raw_b64": enc1["raw_b64"]})
    assert ans1.get("ok") and 0 <= ans1["action"] < enc1["k"]
    first_desc = enc1["acts"][ans1["action"]]["desc"]
    print(f"  [PASS] R1 AttnNet 决策: {first_desc} (p={ans1['top'][0][1]:.1%}, val={ans1['value']:+.3f}, {ans1['rtt_ms']}ms)")

    # 2. Verify blind hidden core masking on R15 (must be 1 regardless of hiddenBoss!)
    req_r15a = dict(req_r1, round=15, hiddenBoss="boss_8", funds=15, shopLevel=5)
    req_r15b = dict(req_r1, round=15, hiddenBoss="boss_16", funds=15, shopLevel=5)
    e15a, e15b = bridge.call(req_r15a), bridge.call(req_r15b)
    assert e15a["ok"] and e15b["ok"]
    raw15a = base64.b64decode(e15a["raw_b64"])
    raw15b = base64.b64decode(e15b["raw_b64"])
    ti15a = np.frombuffer(raw15a, dtype="<i2", count=e15a["n"] * 12).reshape(e15a["n"], 12)
    ti15b = np.frombuffer(raw15b, dtype="<i2", count=e15b["n"] * 12).reshape(e15b["n"], 12)
    assert int(ti15a[0, 5]) == 1 and int(ti15b[0, 5]) == 1, "R15 blind core masking failed!"
    assert raw15a == raw15b, "R15 blind encoding must not depend on hiddenBoss ID!"
    print("  [PASS] R15 盲核掩码逐字节一致 (ti[0,5]=1)")

    # 3. Verify offer phase + full-bench ECON_OFFER_WAIT fallback
    req_offer = dict(
        req_r1,
        round=8,
        offers=[{"slot_idx": 0, "x": 960, "kind": "chess", "id": "chess_char_3_13_a", "sold": False}],
    )
    e_off = bridge.call(req_offer)
    assert e_off["ok"] and e_off["phase"] == "offer" and all(x["kind"] == "offer" for x in e_off["acts"])
    # Fill all 10 bench slots -> must switch to 'econ' with tf[0,30] > 0 (ECON_OFFER_FEAT=1)
    full_bench = [
        {"id": "chess_char_1_01_a", "mem_uid": 200 + i, "slot": i, "item_ids": [], "bought": 1}
        for i in range(10)
    ]
    req_wait = dict(req_offer, pieces=full_bench)
    e_wait = bridge.call(req_wait)
    assert e_wait["ok"] and e_wait["phase"] == "econ"
    raw_w = base64.b64decode(e_wait["raw_b64"])
    tf_w = np.frombuffer(raw_w, dtype="<f4", count=e_wait["n"] * 32, offset=e_wait["n"] * 24).reshape(e_wait["n"], 32)
    assert float(tf_w[0, 30]) > 0.0, "ECON_OFFER_FEAT waiting-offer tier feature missing!"
    assert any(x["kind"] == "sell" for x in e_wait["acts"])
    print("  [PASS] 三连奖励 + 满备战区 ECON_OFFER_WAIT 腾位编码正常")

    # 4. Verify Suzuran CommandPolicy open/close observation & inference
    # Board: 忍冬 (chess_char_3_13_a, SERVER_GAIN) + 奥斯塔 (chess_char_2_08_a, SERVER_GAIN) + 铃兰 (chess_char_5_12_a)
    sira_board = [
        {"id": "chess_char_3_13_a", "mem_uid": 11, "at": [10, 5, "RIGHT"], "item_ids": [], "bought": 5},
        {"id": "chess_char_2_08_a", "mem_uid": 12, "at": [11, 5, "RIGHT"], "item_ids": [], "bought": 3},
        {"id": "chess_char_5_12_a", "mem_uid": 13, "at": [10, 4, "RIGHT"], "item_ids": [], "bought": 9},
        {"id": "chess_char_5_10_a", "mem_uid": 14, "at": [11, 6, "RIGHT"], "item_ids": [], "bought": 8},
        {"id": "chess_char_4_10_a", "mem_uid": 15, "at": [10, 6, "RIGHT"], "item_ids": [], "bought": 7},
        {"id": "chess_char_2_13_a", "mem_uid": 16, "at": [11, 4, "RIGHT"], "item_ids": [], "bought": 2},
    ]
    req_suz = dict(req_r1, cmd="suzuran_obs", round=10, phase="open", funds=12, shopLevel=4, pieces=sira_board, layers={"siracusaShip": 180, "swiftShip": 60})
    suz_obs = bridge.call(req_suz)
    assert suz_obs.get("ok") and suz_obs.get("usable") and len(suz_obs["info"]["targets"]) >= 2
    suz_ans = ask({"cmd": "suzuran", "info": suz_obs["info"]})
    assert suz_ans.get("ok") and 0 <= suz_ans["choice"] <= len(suz_obs["info"]["targets"])
    picked = suz_obs["targetMeta"][suz_ans["choice"] - 1]["name"] if suz_ans["choice"] > 0 else "保留"
    print(f"  [PASS] 铃兰指令 (open R10): targets={[t['name'] for t in suz_obs['targetMeta']]} → {picked} ({suz_ans['rtt_ms']}ms)")

    # 5. Verify AlphaArk greedy layout + engine_v4 Suzuran front-tile adjustment (R12 adjusts, R15 does not!)
    req_lay12 = dict(
        cmd="layout",
        mode="mode_single_20",
        stage="act3autochess_m10",
        round=12,
        boss="boss_1",
        deployCap=8,
        focus=MAIN,
        smalls=["swiftShip", "investShip"],
        bandId=BAND,
        shopLevel=4,
        lp=18,
        layers={"siracusaShip": 280, "swiftShip": 120},
        pieces=sira_board,
    )
    def lay(req):              # a layout request always lists the ledger's own pieces
        bridge.game = {"pieces": [dict(q, mem_uid=q.get("mem_uid", 900 + i)) for i, q in enumerate(req["pieces"])]}
        return bridge.call(req)

    lay12 = lay(req_lay12)
    assert lay12.get("ok") and lay12["placement"][5:] == ["greedy", None], f"layout R12 failed: {lay12}"
    assert lay12.get("front") is not None, "R12 Suzuran front summary missing!"
    f12 = lay12["front"]
    assert f12["worth"][1] >= f12["worth"][0], f"front adjustment lowered worth: {f12}"
    assert len(lay12["placed"]) == len(sira_board)
    assert len({(p["row"], p["col"]) for p in lay12["placed"]}) == len(sira_board)
    print(f"  [PASS] R12 AlphaArk+铃兰身前修正: steps={f12['steps']} worth={f12['worth']} by={f12['by']}")

    req_lay15 = dict(req_lay12, round=15, untilRound=15)
    lay15 = lay(req_lay15)
    assert lay15.get("ok") and lay15["placement"][5:] == ["greedy", None]
    assert lay15.get("front") is not None and lay15["front"]["moved"] == [], f"R15 must not move Suzuran front: {lay15['front']}"
    print(f"  [PASS] R15 隐秘核心不触发身前修正 (front=14 边界正确)")

    # 5a. The hidden core: told to the layout of round 15, refused everywhere else; without it nothing but the stand-in
    for core in a.CORES:
        got = bridge.call(dict(req_lay15, core=core))                           # bridge.game is still this board's
        assert got["ok"] and (got["wave"]["id"] or "").startswith("act3autochess_h08_0"), got
        assert a.CORES[core][1] & set(got["wave"]["enemies"]), (core, got["wave"])
    assert len({bridge.call(dict(req_lay15, core=c))["wave"]["id"] for c in a.CORES}) == 6
    raw = lambda req: a.pb.LayoutBridge.call(bridge, req)                       # past Layout.call, which takes it out
    for bad in (dict(req_r1, core="boss_15"), dict(req_r1, round=15, funds=15, shopLevel=5, core="boss_15"), dict(req_lay12, core="boss_15"),
                dict(req_lay12, round=14, core="boss_15"), dict(req_lay15, core="boss_1")):
        r = raw(bad)
        assert not r["ok"] and "only the layout of round 15" in r["error"], r
    assert bridge.call(req_lay15)["placed"] == lay15["placed"], "the core of an earlier question stays behind"
    print("  [PASS] 隐秘核心只告诉 R15 布阵，六种都认；R14 及以前、买卖模型一律拒收")

    # 5b. The operators fight with the skills, potentials and cultivation of training (the request as the Controller makes it)
    trained, ops = training_account()
    chess = read(DATA / "chess.json")
    team = ["chess_char_5_13_a", "chess_char_5_13_b", "chess_char_3_16_a", "chess_char_5_08_a", "chess_char_4_19_a", "chess_char_6_17_a", "chess_char_5_12_a"]
    kit = lay(dict(req_lay12, deployCap=7, ops=ops, pieces=[{"id": i, "at": [9 + n // 2, 4 + n % 2, "RIGHT"]} for n, i in enumerate(team)]))["after"]["kit"]
    for i, k in zip(team, kit):
        base = i[:-1] + "a"
        want = trained[base] - 1 if base in trained else [x["skillId"] for x in chess[base]["skills"]].index(chess[base]["skill"]["skillId"])
        mine = ops[chess[i]["charId"]]
        assert [k[0]["skillIndex"], k[1]] == [want, {q: mine[q] for q in ("potential", "cultivate")}], (i, k, want, mine)
    assert kit[0][0]["skillIndex"] == 0, "贝洛内 was trained with his first skill"
    print(f"  [PASS] 技能、潜能、练度与训练同源 ({len(team)} 名干员)")

    # 5b2. Somebody waits outside a full bench: the layout sells the weakest operator of the bench, as upeval_ai.mjs prepEnd does
    on_bench = [f"chess_char_1_{n:02d}_a" for n in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)]
    crowd = [*sira_board, *({"id": i, "slot": n} for n, i in enumerate(on_bench))]
    calm = lay(dict(req_lay12, ops=ops, pieces=crowd))
    assert calm["sold"] == [] and len(bridge.last_kit) == len(crowd), calm["sold"]
    full = lay(dict(req_lay12, ops=ops, pieces=[*crowd, {"id": "chess_char_5_13_a", "slot": None}]))
    assert len(full["sold"]) == 1 and len(sira_board) <= full["sold"][0] < len(crowd) and len(bridge.last_kit) == len(crowd), full["sold"]
    print(f"  [PASS] 备战区溢出: 卖掉备战区最弱的 {cat.name_of_op(crowd[full['sold'][0]]['id'])}，溢出的贝洛内留下")

    # 5b4. The prediction fights by the client's rules: round 5 of the live game of 12-18 20:43, where 8 LP were lost and training's rules say 0
    at = {"chess_char_1_18_b": [10, 4, "RIGHT"], "chess_char_1_17_a": [9, 8, "UP"], "chess_char_3_23_a": [9, 4, "UP"], "chess_char_3_14_a": [10, 3, "RIGHT"],
          "chess_char_2_07_a": [11, 5, "DOWN"]}
    r5 = dict(
        cmd="fight", noTactical=True, mode="mode_single_20", stage="act3autochess_m04", round=5, boss="boss_4", deployCap=8, focus=MAIN, lp=20, bandId=BAND, shopLevel=3,
        layers={MAIN: 21, "preciShip": 4}, ops=ops, refreshes=0,
        disabledBonds=["iberiaShip", "lethaniaShip", "kazimierzShip", "deputShip", "visiShip", "egirShip", "ursusShip", "docShip", "steadShip", "raidShip"],
        pick={"type": "INVISIBLE", "key": "enemy_10042_prtrop_2", "normal": "enemy_10043_sailor", "elite": "enemy_10042_prtrop", "fly": False},
        pieces=[{"id": "chess_char_2_08_a", "at": [11, 3, "DOWN"]}, {"id": "chess_char_2_08_a", "at": [11, 4, "DOWN"]}, *({"id": i, "at": c} for i, c in at.items())],
        tokens=[{"i": 5, "id": "token_10028_vigil_wolf", "row": 9, "col": 3, "dir": "RIGHT"}],
    )
    given = ["aceffect_enemy_7"] * 3 + ["aceffect_enemy_2_3"]
    fought = lambda **more: [bridge.call({**r5, **more, "seed": n}) for n in range(301, 305)]
    plain, client, after = fought(), fought(late=a.CLIENT_LATE, enemyEffects=given), fought()
    assert all(r["ok"] for r in plain + client), (plain[0], client[0])
    assert [r["lost"] for r in plain] == [r["lost"] for r in after], "the client's rules stay behind in the next request"
    assert max(r["lost"] for r in plain) == 0 and min(r["lost"] for r in client) >= 4, ([r["lost"] for r in plain], [r["lost"] for r in client])
    odd = bridge.call({**r5, "seed": 301, "enemyEffects": ["aceffect_enemy_999"]})
    assert not odd["ok"] and "aceffect_enemy_999" in odd["error"], odd
    print(f"  [PASS] 实机规则的战斗预测: 第二局 R5 训练规则掉 {[r['lost'] for r in plain]}，实机规则掉 {[r['lost'] for r in client]}（实际 8）")

    # 5b3. The client tells the round's enemies after the draft: the choice weighs every wave and never one left from an earlier game
    names = ("悬赏·特异III", "悬赏·飞行I", "悬赏·折射II")
    three = [next({"kind": c["kind"], "id": c["id"]} for c in cat.raw["choiceCards"] if c["name"] == n) for n in names]
    draft = dict(req_lay12, cmd="draft", round=11, ops=ops, cards=three, dice=[0.1, 0.2, 0.3])
    first = bridge.call(draft)
    assert first["ok"] and first["votes"][first["idx"]] == max(first["votes"]) and abs(sum(first["votes"]) - 1) < 0.01, first
    pick = {"type": "FLY", "key": "enemy_1005_yokai_3", "normal": "enemy_1005_yokai", "elite": "enemy_1005_yokai_2", "fly": True}
    known = bridge.call(dict(draft, pick=pick))                    # an earlier game had this wave in round 11
    assert known["ok"] and max(known["votes"]) == 1, known
    assert bridge.call(draft) == first, "the draft still sees the wave of another game"
    print(f"  [PASS] 三选一不受上一局残留波次影响 (各张得票 {first['votes']})")

    # 5c. Item 4 (score caching) + Item 5 (counters -> front.mjs 奥斯塔 upgrade) + Item 6 (investRepeat=3 at >=100)
    ps0 = bridge.call({**req_r1, "cmd": "prep_score"})
    assert ps0.get("ok")
    enc_cached = bridge.call({**req_r1, "cmd": "econ_encode", "scoreRecompute": False})
    assert enc_cached.get("ok") and enc_cached.get("scoreRecomputed") is False
    enc_recomp = bridge.call({**req_r1, "cmd": "econ_encode", "scoreRecompute": True})
    assert enc_recomp.get("ok") and enc_recomp.get("scoreRecomputed") is True
    # Item 5 & 6: 奥斯塔 with counters=4 gives 3 free refreshes (vs 1 at counters=0), and investShip >=100 gives 3x repeat!
    req_aosta_base = dict(
        cmd="layout", mode="mode_single_20", round=12, stage="act3autochess_m10", boss="boss_1",
        deployCap=6, focus=MAIN, smalls=["swiftShip"], lp=20, bandId=BAND, shopLevel=6,
        layers={MAIN: 120, "investShip": 100}, items=[],
        pieces=[
            {"id": "chess_char_5_12_a", "at": [10, 4, "LEFT"]},
            {"id": "chess_char_2_08_a", "at": [9, 6, "RIGHT"]},
            {"id": "chess_char_4_08_a", "at": [10, 5, "RIGHT"]},
            {"id": "chess_char_3_01_a", "at": [11, 4, "RIGHT"]},
            {"id": "chess_char_4_05_a", "at": [11, 5, "RIGHT"]},
            {"id": "chess_char_4_09_a", "at": [12, 4, "RIGHT"]},
        ],
    )
    k_aosta = a.UPGRADE_COUNTER_KEYS["chess_char_2_08_a"]
    lay_c0 = lay({**req_aosta_base, "counters": {k_aosta: 0}})
    lay_c4 = lay({**req_aosta_base, "counters": {k_aosta: 4}})
    assert lay_c4["front"]["next"]["refresh"] > lay_c0["front"]["next"]["refresh"], (
        f"counters=4 should yield more refreshes than counters=0: {lay_c0['front']['next']} vs {lay_c4['front']['next']}"
    )
    print(f"  [PASS] score 缓存时机 + ps.counters/front.mjs 核对通过 (奥斯塔 c=0:{lay_c0['front']['next']['refresh']}刷 vs c=4:{lay_c4['front']['next']['refresh']}刷)")

    # 6. Verify dry_run Controller.prep_round end-to-end with zero touches
    ctrl = a.Controller.__new__(a.Controller)
    ctrl.pol = a.Ops15Policy(hello, ask)
    ctrl.focus = a.Focus(str(FOCUS), 20)
    ctrl.cat = cat
    ctrl.bridge = bridge
    ctrl.mode_id = "mode_single_20"
    ctrl.allow_freeze = True
    ctrl.account_skills, ctrl.account_ops = None, training_account()[1]
    ctrl.dev, ctrl.vis, ctrl.mem, ctrl.audit, ctrl.hands = Mock(), Mock(), Mock(), Mock(), Mock()
    ctrl._emit_ui_telemetry = Mock()
    ctrl.mem.ready = True
    ctrl.mem_live = Mock(return_value=True)
    ctrl.mem.state = MatchState(
        mode_id="mode_single_20", stage_id="act3autochess_m10", boss_id="boss_1", band_id=BAND,
        active_bond_pool=[MAIN], banned_bonds=req_r1["disabledBonds"],
        round_num=1, phase=3, lp=20, shop_level=1, funds=4, upgrade_price=5, refresh_price=1,
        deploy_cap=8,
        shop_slots=[
            ShopSlot(0, 1, 1, "chess", "chess_char_1_01_a", "芬", False, False),
            ShopSlot(1, 1, 2, "chess", "chess_char_1_04_a", "香草", False, False),
            ShopSlot(2, 2, 3, "chess", "chess_char_2_08_a", "奥斯塔", False, False),
            ShopSlot(3, 1, 4, "item", "chess_item_1_01_e_a", "装备", False, False),
        ],
    )
    ctrl.mem.build_scr.return_value = {
        "gold": 4, "upx": 580, "up": 5, "maxed": False, "min_level": 1, "round": 1, "lp": 20,
        "refresh_cost": 1, "free_refreshes": 0, "left": 8, "frozen": False,
        "cards": [
            {"x": 850, "empty": False, "name": "装备", "cost": 1, "op": False, "slot_idx": 3, "mem_id": "chess_item_1_01_e_a"},
            {"x": 1100, "empty": False, "name": "奥斯塔", "cost": 2, "op": True, "slot_idx": 2, "mem_id": "chess_char_2_08_a"},
            {"x": 1350, "empty": False, "name": "香草", "cost": 1, "op": True, "slot_idx": 1, "mem_id": "chess_char_1_04_a"},
            {"x": 1600, "empty": False, "name": "芬", "cost": 1, "op": True, "slot_idx": 0, "mem_id": "chess_char_1_01_a"},
        ],
    }
    game = dict(
        focus=MAIN, second="swiftShip", boss="boss_1", band_id=BAND, shop_level=1,
        pieces=[], items=[], start_lp=20, stage_guess="act3autochess_m10",
        disabled_bonds=req_r1["disabledBonds"], layers={}, bounties=[],
    )
    ctrl.prep_round(game, dry=True)
    dec = ctrl._emit_ui_telemetry.call_args.args[2]
    assert dec["desc"] == first_desc, f"Controller dry mismatch: {dec['desc']} != {first_desc}"
    ctrl.dev.tap.assert_not_called()
    ctrl.dev.drag_path.assert_not_called()
    assert not ctrl.hands.mock_calls, ctrl.hands.mock_calls
    print(f"  [PASS] Controller.prep_round(dry=True) 零触控闭环通过 ({dec['desc']})")
    return dict(first=first_desc, r12_front=f12, suzuran_r10=picked)


def run():
    a.configure()
    a.live.LOG_DIR = str(RUN / "logs/offline")
    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromTestCase(SpeedTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(ZeroOcrAndSafetyTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(MemoryActionUnitTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(LedgerAndSummonTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(HandsTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(KeeperTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(RoomTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(LeaderCameraTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(ConnectionTests),
        unittest.defaultTestLoader.loadTestsFromModule(check_desk),
    ])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise AssertionError("OPS15 离线安全/内存单元测试失败")

    cfg = model_config()
    with models() as (hello, ask):
        bridge = a.Layout(str(REPO), focus_file=str(FOCUS))
        try:
            cat = a.pb.Catalog(bridge.call({"cmd": "catalog"}))
            parity = test_bridge_and_model_parity(hello, ask, bridge, cat)
        finally:
            bridge.close()

    report = dict(
        model=cfg["name"],
        checkpoint=hello["checkpoint"],
        sha256=hello["sha"],
        front=hello["front"],
        blind=hello["blind"],
        offline=True,
        gameInputs=0,
        unitTests=res.testsRun,
        parity=parity,
    )
    (RUN / "offline_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nPASS · OPS15 叙拉古零OCR联调自检全部通过 · {hello['name']} ({hello['sha'][:10]}) · 未连接游戏")


if __name__ == "__main__":
    run()
