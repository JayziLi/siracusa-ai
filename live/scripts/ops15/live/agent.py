"""OPS15 Siracusa on the real client: AttnNet + Suzuran CommandPolicy + AlphaArk greedy + front_adjust, by memory only (zero OCR).

  memory_play.py   the game from page to page; whatever goes wrong comes back to its loop and is looked at anew
  agent.py         one prep: what the network is asked, what it answers, the book that its questions need
  board.py         the board at the end of a prep
  hands.py         every touch
  resume.py        a game that is already under way"""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
import traceback

from runtime import BAND, DATA, FOCUS, HERE, LIVE, MAIN, PROFILE, REPO, RUN, check_device, model_config, models, read, training_account
import audit
import fast
import live_agent as live
import mem_state
import mumu_io
import policy_bridge as pb
from mumu_io import StopRequested
from fixed_ui import FixedUI
from board import BoardPlay
from hands import Hands, Hold, Redo
from memory_play import MemoryPlay
import resume
import summons

Old = live.LiveController       # only the few methods named below are taken from it


class Focus(pb.FocusConfig):
    def pick_covenant_group(self, boss_id, groups):
        for i, group in enumerate(groups):
            if MAIN in group:
                return i
        raise Hold("没有识别到含叙拉古的选组，请检查本局盟约")

    def pick_main_and_second(self, boss_id, active_cores, disabled_bonds):
        if MAIN not in active_cores or MAIN in disabled_bonds:
            raise Hold("本局叙拉古不可用，不操作")
        return super().pick_main_and_second(boss_id, active_cores, disabled_bonds)

    def formula_cfg(self):
        return None

    def money_cfg(self):
        return None


class Ops15Policy:
    """Thin client talking to the CPU-only OPS15 model_worker (AttnNet + CommandPolicy)."""

    def __init__(self, hello, ask):
        self.hello = hello
        self.url = f"{hello['name']} · {hello['sha'][:10]}"
        self.places = " / ".join(f"{r} {Path(x['file']).parent.name}/{Path(x['file']).stem} {x['sha'][:8]}" for r, x in hello.get("places", {}).items())
        self.ask = ask
        self.items = read(DATA / "items.json")
        self.chess = read(DATA / "chess.json")

    def check_spec(self, cat):
        return True, f"{self.url} | front={self.hello['front']} blind={self.hello['blind']} | 摆位 {self.places}"


HIDDEN_ROUND = live.BOSS_ROUND + 1
DIR_BY_FACING = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT"}
UPGRADE_COUNTER_KEYS = {
    "chess_char_2_08_a": "garrison:upgrade:chess_char_2_08_a:SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT",
    "chess_char_2_08_b": "garrison:upgrade:chess_char_2_08_a:SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT",
    "chess_char_1_06_a": "garrison:upgrade:chess_char_1_06_a:SERVER_ADD_BOND_UPGRADE_LAYER",
    "chess_char_1_06_b": "garrison:upgrade:chess_char_1_06_a:SERVER_ADD_BOND_UPGRADE_LAYER",
}
SCORE_RECOMPUTE_KINDS = frozenset({"field", "bench", "sell", "equip", "buy", "buy_item", "offer"})


class Layout(pb.LayoutBridge):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._active_counters = {}
        self.last_front = None
        self.game = None            # the Controller's ledger: whose pieces a layout request lists
        self.last_order = None
        self.last_sell, self.last_kit = {}, {}

    urgent = False                  # set by main(): the bridge of a real game goes before whatever else the computer calculates

    def _ensure(self):
        old = self._proc
        p = super()._ensure()
        if p is not old and self.urgent:
            fast.raise_priority(p._handle)
        return p

    def call(self, req, game=None, peek=False):
        """game: whose pieces a layout request lists. peek: only a look at what the layout would be, nothing is kept of it."""
        clean_req = dict(req)
        if clean_req.get("cmd") == "layout":
            if game is None:
                game = self.game
            elif not peek:
                self.game = game
            pcs = (game or {}).get("pieces") or []
            if [p["id"] for p in pcs] != [p["id"] for p in clean_req["pieces"]]:
                raise Redo("摆位请求与账本的人员不一致")
            clean_req["pieces"] = [
                {**q, "uid": p.get("mem_uid"), "slot": p.get("slot"), **Controller.sell_req(game, p)} for q, p in zip(clean_req["pieces"], pcs)
            ]
            clean_req["links"] = game.get("links") or []
        # The hidden core is for the layout of round 15 alone (Controller.hidden_core); the bridge refuses it anywhere else, too.
        clean_req.pop("hiddenBoss", None)
        if clean_req.get("cmd") != "layout" or clean_req.get("round") != HIDDEN_ROUND:
            clean_req.pop("core", None)
        if clean_req.get("cmd") == "layout" and "counters" not in clean_req and self._active_counters:
            clean_req["counters"] = dict(self._active_counters)
        result = super().call(clean_req)
        if clean_req.get("cmd") == "layout":
            ask = clean_req["pieces"]
            outside = {i for i, q in enumerate(ask) if not q.get("at") and q.get("slot") is None}
            gone = result.get("sold") or []
            if not result.get("ok") or not result.get("placement") or (gone and not outside) or any(ask[i].get("at") for i in gone):
                raise RuntimeError("AlphaArk 摆位未通过校验 " + str(result.get("error", ""))[-300:])
            if peek:
                return result
            # Somebody waits outside a full bench: the simulator sells the weakest operator of the bench (arrange does it on the client) or
            # the one outside (the client clears that one itself as the fight begins).
            result["sold"] = [i for i in gone if i not in outside]
            if gone:
                live.log("[备战区溢出] 按模拟器规则卖掉: " + "、".join(f"{ask[i]['id']}#{ask[i]['uid']}{'（备战区外，客户端开战时自动清掉）' if i in outside else ''}" for i in gone))
            front = result.get("front")
            self.last_front = front
            self.game["links"] = result["links"]
            self.last_wave = result["wave"]
            self.last_order = [clean_req["pieces"][x["i"]]["uid"] for x in result["placed"]]
            self.last_sell = {str(q["uid"]): x for q, x in zip(clean_req["pieces"], result["after"]["sell"]) if x}
            self.last_kit = {str(q["uid"]): x for i, (q, x) in enumerate(zip(ask, result["after"]["kit"])) if i not in gone}
            f_tag = ""
            if front and front.get("moved"):
                nxt = front.get("next") or {}
                f_tag = (
                    f" | 铃兰身前修正({front.get('steps')}) "
                    f"预计+{nxt.get('siracusa', 0)}叙/+{nxt.get('swift', 0)}迅/+{nxt.get('refresh', 0)}刷"
                )
            live.log(f"AlphaArk R{clean_req['round']} · {result['placement'][5]} · {len(result['placed'])} 人{f_tag}")
        return result


class NoBridge:
    available = False


FIGHTS = {False: 16, True: 4}       # battles per prediction: before the leaders, against a leader
CLIENT_LATE = 5.5                   # seconds between the landing of the operators and the wave's clock in the client (5.0 in round 1 to 7.0 in round 13); 0 in v042


def _core_marks():
    """the enemies by which a hidden core is known: itself, and escorts that not every hidden core has"""
    cores = [x for x in read(DATA / "bosses.json").values() if x.get("hidden")]
    escorts = [{e["key"] for q in x["escortsByTemplate"].values() for e in q} for x in cores]
    return {x["enemyKey"] for x in cores} | (set.union(*escorts) - set.intersection(*escorts))


CORE_MARKS = _core_marks()
CORES = {k: (x.get("name", k), CORE_MARKS & {x["enemyKey"], *(e["key"] for q in x["escortsByTemplate"].values() for e in q)})
         for k, x in read(DATA / "bosses.json").items() if x.get("hidden")}


def known_core(told, enemies):
    """Which hidden core stands on the field of round 15? told: its id in the packet that opened the match. enemies: the list of round 15.
    It does not name the core, only who comes with it: that must agree, or the id is of another match. Without the id the escorts may
    still tell (not 铳 from 鳍, who bring the same). None: not known."""
    seen = {k for e in enemies for k in (e, e.removesuffix("_2")) if k in CORE_MARKS}
    fits = [k for k, (_, marks) in CORES.items() if marks & seen]
    return (told if told in fits else None) if told else fits[0] if len(fits) == 1 else None


SETS = "ban_buy_slots", "ban_sell_uids", "field_failed", "withdraw_failed", "equip_failed", "fielded", "benched", "behind_offer"


def fresh_round():
    """the book of one prep; what has been counted and what is shut survives an interruption (prep_st)"""
    return {
        "stage": "shop",                        # then "close" (the last question of the command), then "board"
        "steps": 0, "buys": 0, "sells": 0, "refreshes": 0, "froze": False,
        "ban_refresh": False, "ban_freeze": False, "ban_upgrade": False,
        "command_used": False, "command_asked": False, "command_tries": 0,
        "row": {}, "shop_frozen": False, "offer_passed": None, "score_dirty": False, "total_fails": 0, "fail_desc": [], "acting": None,
        **{k: set() for k in SETS},
    }


class Controller(BoardPlay, MemoryPlay):
    allow_freeze, equip_enabled, rehearsal_normal, rehearsal_boss = True, True, 6, 6
    alert, new_state, boss_camera = Old.alert, Old.new_state, Old.boss_camera

    def __init__(self, dev, vis, bridge, catalog, focus, policy, mode_id="mode_single_20", allow_freeze=True):
        if live.HongxueVisionBridge is not NoBridge or not isinstance(vis, FixedUI) or dev.backend != "mumu_ipc":
            raise SystemExit("OPS15 只在 MuMu 上按内存操作，启动条件不符")
        self.dev, self.vis, self.bridge, self.cat, self.focus, self.pol = dev, vis, bridge, catalog, focus, policy
        self.mode_id, self.allow_freeze = mode_id, allow_freeze
        # Skills, potentials and cultivation as in training. A request without skills uses those of the focus table, which are training's
        # SP_LOADOUT (runtime.prepare); account_ops.json was a guess (everybody potential 1, cultivation 0).
        self.account_skills, self.account_ops = None, training_account()[1]
        self.audit = live.DecisionAuditor(enabled=True)
        self.mem = mem_state.MemStateSync(log_fn=live.log)
        self._ui_history, self._ui_telemetry_path = [], str(RUN / "ui_telemetry.json")
        self._preview_cache, self._hx_cell_centers = {}, {}
        self.hands = Hands(dev, vis, self.mem, self.mem_live, live.log, lambda: summons.listed(self.mem.state))
        self.hands.record = self._record

    @staticmethod
    def cell_req(p):
        """the tile of an operator of the field as the simulator is told it (board.py as_simulated)"""
        return list(p.get("sim") or p["cell"])

    def board_cell_xy(self, r, c):
        return self.vis.normal_xy(r, c)

    def mem_live(self):
        return self.mem.ensure_attached() and self.mem.ready

    def save_state(self, g):
        """written beside and put in place, so that a crash never leaves half a book"""
        try:
            tmp = live.STATE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False, indent=2)
            os.replace(tmp, live.STATE_FILE)
        except OSError as e:
            live.log(f"[存档] 没有写成: {e!r}")

    def load_state(self):
        try:
            g = read(live.STATE_FILE)
        except (OSError, ValueError):
            return None
        return g if isinstance(g, dict) and not g.get("result") else None

    def _emit_ui_telemetry(self, g, scr, decision=None, phase_label="prep"):
        if phase_label == "battle" and g.get("round_done") and not (scr or {}).get("round"):
            scr = dict(scr or {}, round=g["round_done"])
        return Old._emit_ui_telemetry(self, g, scr, decision, phase_label)

    def _record(self, phase, what, ok, before, after, **more):
        """Every touch is written down. The pictures only of those that memory did not answer: all of them were 2 GB a game, and filled the
        disk in the middle of the third one (12-20)."""
        self.audit.record_step(rnd=self.mem.state.round_num, phase=phase, action_name=what, model_output=more, expected={}, actual={}, verified=ok,
                               mismatch="" if ok else "内存里没有结果", recovery="none" if ok else "retry", before_img=None if ok else before, after_img=None if ok else after)

    # ---------------- What the simulator and the network are told ----------------
    def build_bridge_state(self, g, scr, st_round):
        ms = self.mem.state
        rnd = ms.round_num
        active_bounties = [
            b["id"]
            for b in g.get("bounties", [])
            if b.get("from", 0) <= rnd <= b.get("to", 99)
        ]
        # Map live cards from memory (scr["cards"]) into normal shop slots vs 0-cost reward offers
        card_by_slot = {
            c["slot_idx"]: c
            for c in (scr.get("cards") or [])
            if not c.get("empty") and "slot_idx" in c
        }
        offers = []
        ordered_slots = sorted(ms.shop_slots, key=lambda s: s.slot_idx)
        for s in ordered_slots:
            if not s.sold and s.price == 0 and s.kind in ("chess", "item"):
                card = card_by_slot.get(s.slot_idx)
                offers.append({"slot_idx": s.slot_idx, "x": card["x"] if card else None, "kind": s.kind, "id": s.str_id, "sold": False})
        # What the client shows of the shop, plus what it stops showing: the simulator's tokens keep a bought card's id and price
        # (sold=1) until the next refresh, and the whole row while a reward offer covers it. So the row is remembered as last seen.
        row = st_round.setdefault("row", {})
        if not offers:
            old, row = row, {}
            wider = len(ordered_slots) - len(old) if old else 0      # an upgrade puts its empty slots between operators and items
            bought = {int(k) + (wider if q["kind"] == "item" else 0): q for k, q in old.items() if q["sold"] and q["id"]}
            for s in ordered_slots:
                row[str(s.slot_idx)] = (
                    {"kind": s.kind, "id": s.str_id, "price": s.price, "frozen": s.frozen, "sold": False} if not s.sold
                    else bought.get(s.slot_idx) or {"kind": "chess", "id": "", "price": 0, "frozen": False, "sold": True}
                )
            st_round["row"] = row
            left = [s.frozen for s in ordered_slots if not s.sold]
            if left:                                                 # with nothing left to see, the last known state holds
                st_round["shop_frozen"] = all(left)
            st_round["behind_offer"] = set()
        behind = st_round.get("behind_offer") or set()
        shop_slots = [
            {"slot_idx": int(k), "x": (card_by_slot.get(int(k)) or {}).get("x"), **row[k]}
            for k in sorted(row, key=int)
        ]
        pieces_req = []
        for p in g.get("pieces", []):
            is_board = p.get("loc") == "board" and p.get("cell")
            pieces_req.append({
                "id": p["id"],
                "mem_uid": p.get("mem_uid"),
                "item_ids": list(p.get("item_ids", [])),
                "bought": p.get("bought", rnd),
                "slot": p.get("slot"),
                **({"at": self.cell_req(p)} if is_board else {}),
                **self.sell_req(g, p),
            })
        items_req = [
            {"id": it.item_id, "mem_uid": it.uid, "bag_slot": it.bag_slot}
            for it in ms.hand_items
        ]
        req = {
            **self.wave_req(g, rnd),
            "mode": self.mode_id,
            "round": rnd,
            "stage": g.get("stage_guess") or ms.stage_id,
            "boss": g.get("boss") or ms.boss_id,
            "disabledBonds": sorted(set(ms.banned_bonds or g.get("disabled_bonds", []))),
            "bandId": BAND,
            "lp": ms.lp,
            "funds": ms.funds,
            "shopLevel": ms.shop_level,
            "upgradePrice": ms.upgrade_price,
            "refreshPrice": ms.refresh_price,
            "freeRefreshes": ms.free_refreshes,
            "shopFrozen": bool(st_round.get("shop_frozen")),
            "deployCap": ms.deploy_cap,
            "ops": self.account_ops,
            "layers": dict(g.get("layers", {})),
            "counters": dict(g.get("counters", {})),
            "bounties": active_bounties,
            "pieces": pieces_req,
            "links": g.get("links") or [],
            "items": items_req,
            "shopSlots": shop_slots,
            "offers": [] if st_round.get("offer_passed") == [o["id"] for o in offers] else offers,
            # A summon (狼群) waits in a bench slot of its own: the record shares the owner's uid.
            "tokens": [
                {"owner": uid, **({"at": [r + 7, c, DIR_BY_FACING.get(d, "RIGHT")]} if on else {"slot": slot})}
                for uid, on, r, c, d, slot in summons.listed(ms)
            ],
            "st": {
                "refreshes": st_round.get("refreshes", 0),
                "buys": st_round.get("buys", 0),
                "sells": st_round.get("sells", 0),
                "steps": st_round.get("steps", 0),
            },
            "scoreRecompute": bool(st_round.get("score_dirty", False)),
            "frozeThisPrep": bool(st_round.get("froze")),
            "fieldedUids": sorted(st_round.get("fielded", set())),
            "benchedUids": sorted(st_round.get("benched", set())),
            "ban": {
                "refresh": bool(st_round.get("ban_refresh") or "refresh" in behind),
                "upgrade": bool(st_round.get("ban_upgrade") or "level" in behind),
                "freeze": bool(st_round.get("ban_freeze") or not self.allow_freeze or "freeze" in behind),
                "buySlots": sorted(st_round.get("ban_buy_slots", set()) | {q for q in behind if isinstance(q, int)}),
                "sellUids": sorted(st_round.get("ban_sell_uids", set())),
                "benchUids": sorted(st_round.get("withdraw_failed", set())),
                "fieldUids": sorted(st_round.get("field_failed", set())),
                "equipItemUids": sorted(st_round.get("equip_failed", set())),
            },
        }
        return req, card_by_slot

    def wave_req(self, g, rnd):
        """The round's enemies as the simulator is told them. Of round 15 read_enemies leaves one name, the ordinary enemy, of the three or more
        that the simulator shows: Old.wave_req took that for no match, and 9 of 10 boards were laid out against another enemy (until 12-19)."""
        req, w = Old.wave_req(self, g, rnd), g.get("wave") or {}
        if rnd == HIDDEN_ROUND and w.get("round") == rnd and w.get("match", 0) > 0:
            req["pick"] = w["pick"]
        return req

    _core_said = ""

    def _layout_req(self, g, pcs, shut):
        core = self.hidden_core()
        return {**super()._layout_req(g, pcs, shut), **({"core": core} if core else {})}

    def hidden_core(self):
        """The hidden core, for the layout of round 15 and for nothing else (the user, 12-19). It stands on the field from the first picture
        of that prep. Memory has its id from the first round on: it is not looked at before."""
        st = self.mem.state
        if st.round_num != HIDDEN_ROUND:
            self._core_said = ""
            return None
        told, enemies = (self.g or {}).get("core15"), [e.enemy_key for e in st.next_enemies]
        core = known_core(st.hidden_boss_id or told, enemies)
        if core is None and not enemies and told in CORES:      # connected again in this very prep: the book of this match still has the id (12-20)
            core = told
        if self._core_said != core:
            self._core_said = core
            live.log(f"[隐秘核心] 场上是 {CORES[core][0]}（{core}），第 15 回合按它摆位" if core else "[隐秘核心] 没认出是哪一个，第 15 回合按固定占位摆位")
        return core

    def read_enemies(self, g, rnd):
        """The round's enemies, from memory. What tells the hidden core of R15 is taken out before anything asks for them: the question of
        the round's wave is put to a simulator that does not know the core."""
        if (g.get("wave") or {}).get("round") == rnd:
            return
        for n in range(11):                     # the packet with the round's state may still be on its way
            st = self.mem.state
            seen = st.next_enemies
            kept = [e for e in seen if e.enemy_key.removesuffix("_2") not in CORE_MARKS and e.enemy_key not in CORE_MARKS] if rnd > live.BOSS_ROUND else seen
            st.next_enemies = kept
            try:
                if self.mem.sync_enemies(g, rnd, self.bridge, self.mode_id, self.wave_req):
                    return
            finally:
                if st.next_enemies is kept:
                    st.next_enemies = seen
            if n < 10:
                self.dev.stop.sleep(.15)
                self.hands.look()
        live.log(f"[MEM] R{rnd} 内存里没有本回合敌人，跳过（不开放大镜读字）")

    def enemy_effects(self):
        """what has made the enemies of this round stronger, from the packet that opened its prep; an effect given twice is listed twice"""
        rnd, found = getattr(self.mem.state, "enemy_effects", None) or (0, [])
        return list(found) if rnd == self.mem.state.round_num else []

    _fight = None           # the prediction still to be calculated

    def predict_fight(self, g, rnd, cap):
        """What the simulator expects of the board that now stands in the client, summons included, over FIGHTS[leader or not] seeds: once
        by the client's rules (the enemies as strong as the packet says, and CLIENT_LATE), once by those of training (v042's).
        The question is put together here, from the board as it stands. The battles take 1-4 s, for which the client used to wait: they
        are now calculated while the real one begins (battle_frame), long before its result is known."""
        self._fight = None
        try:
            at = {p.get("mem_uid"): i for i, p in enumerate(g["pieces"]) if p.get("loc") == "board" and p.get("cell")}
            req = {
                "cmd": "fight", "ops": self.account_ops, "noTactical": True, "mode": self.mode_id, "stage": g.get("stage_guess"), "round": rnd,
                "boss": g.get("boss"), "deployCap": cap, "focus": g.get("focus"), "layers": g.get("layers", {}), "lp": g.get("lp", 20),
                "bandId": g.get("band_id"), "shopLevel": int(g.get("shop_level", 1)), **self.wave_req(g, rnd),
                "pieces": [{"id": p["id"], "item_ids": p.get("item_ids", []), **({"at": self.cell_req(p)} if i in at.values() else {})}
                           for i, p in enumerate(g["pieces"])],
                "refreshes": int((g.get("prep_st") or {}).get("refreshes", 0)),
                "tokens": [{"i": at[t["owner"]], "id": t["id"], "row": t["cell"][0], "col": t["cell"][1], "dir": t["cell"][2]}
                           for t in g.get("summons", []) if t["owner"] in at],
            }
            self._fight = rnd, deepcopy(req), self.enemy_effects()
        except Exception as e:
            live.log("预测战斗跳过:", repr(e)[:160])

    def battle_frame(self, g, img):
        Old.battle_frame(self, g, img)
        self._run_prediction(g)

    def _run_prediction(self, g):
        if self._fight is None or not g:
            return
        (rnd, req, buffs), self._fight = self._fight, None
        if (g.get("round_done"), g.get("stage_guess"), g.get("boss")) != (rnd, req["stage"], req["boss"]):
            return                          # of another round or game

        def fight(more):
            self.dev.stop.check()
            self.mem.poll()                 # the battle's packets keep coming
            if self.mem.state.round_num != rnd:
                raise InterruptedError("下一回合已经开始")
            return self.bridge.call({**req, **more})

        try:
            seeds = range(301, 301 + FIGHTS[rnd >= live.BOSS_ROUND])
            rules = {"late": CLIENT_LATE, **({"enemyEffects": buffs} if buffs else {})}
            both = [[fight({"seed": s, **more}) for s in seeds] for more in (rules, {})]
            bad = next((r for x in both for r in x if not r.get("ok")), None)
            if bad:
                raise RuntimeError(bad.get("error"))
            runs = both[0]
            lost, trained = (sorted(int(r["lost"]) for r in x) for x in both)
            g["pred"] = {"round": rnd, "runs": lost, "runs_v042": trained, "lost": (
                f"平均 {sum(lost) / len(lost):.1f}（实机规则 {len(lost)} 次，{lost[0]}～{lost[-1]}；训练规则平均 {sum(trained) / len(trained):.1f}）"
                + ("" if buffs else "（本回合没读到敌方强化，按训练的敌人强度算）"))}
            won = f" | 击破 {sum(bool(r.get('win')) for r in runs)}/{len(runs)}，用时 {sum(r.get('secs') or 0 for r in runs) / len(runs):.0f}s" if runs[0].get("final") else ""
            won += "（隐秘核心按固定占位算，只作参考）" if rnd == HIDDEN_ROUND else ""
            live.log(f"★ 模拟器预计 R{rnd}: 掉血{g['pred']['lost']}{won}")
            with open(Path(self.audit.run_dir) / "fights.jsonl", "a", encoding="utf8") as f:
                f.write(json.dumps({"req": req, **rules, "lost": lost, "lost_v042": trained, "sim": runs[0]}, ensure_ascii=False) + "\n")
            self.save_state(g)
            self._emit_ui_telemetry(g, None, None, phase_label="battle")
        except StopRequested:
            raise
        except Exception as e:
            live.log("预测战斗跳过:", repr(e)[:160])

    # ---------------- Memory Sync, Facing Guard & Counter Tracking (Items 1, 2, 3, 5, 7) ----------------
    def _record_upgrade_trigger(self, g, chess_id, times=None):
        key = UPGRADE_COUNTER_KEYS.get(chess_id)
        if not key:
            return
        rep = int(times if times is not None else g.get("invest_repeat", 1))
        counters = g.setdefault("counters", {})
        counters[key] = int(counters.get(key, 0)) + max(1, rep)
        if hasattr(self, "bridge") and self.bridge is not None:
            self.bridge._active_counters = dict(counters)

    def _front_hits(self):
        """The operators with a gain trait that the Suzurans on the field have triggered at this prep's start: one tile ahead, two
        once she is elite. Her tier now counts, not the one of the layout: 博士投影 promotes her before the trigger."""
        on = {tuple(u.pos): u for u in self.mem.state.units if u.on_board and u.pos is not None}
        out = []
        for (r, c), u in sorted(on.items()):
            if not u.chess_id.startswith("chess_char_5_12_"):
                continue
            dr, dc = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[u.facing]
            for k in range(1, 3 if u.chess_id.endswith("_b") else 2):
                x = on.get((r + dr * k, c + dc * k))
                if x is not None and x.chess_id in self.cat.raw["gains"]:
                    out.append(x.chess_id)
        return out

    def sync_mem_state(self, g):
        """Sync pieces, items, layers, live LP (Item 3), strip hiddenBoss (Item 7), and track upgrade counters (Item 5)."""
        if not self.mem_live():
            raise Redo("内存断开")
        ms = self.mem.state
        g["lp"] = int(ms.lp)
        g["shop_level"] = int(ms.shop_level)
        g["hidden_boss"] = ""
        if isinstance(g.get("wave"), dict):
            g["wave"]["hidden"] = None
        if self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy):
            self._order_pieces(g)
            self.as_simulated(g)
        self.mem.sync_layers(g)
        seen = set(g.setdefault("seen_upgrade_uids", []))
        changed = False
        for u in ms.units:
            if u.chess_id in UPGRADE_COUNTER_KEYS and u.uid not in seen:
                seen.add(u.uid)
                self._record_upgrade_trigger(g, u.chess_id)
                changed = True
        if changed:
            g["seen_upgrade_uids"] = sorted(seen)
        if hasattr(self, "bridge") and self.bridge is not None:
            self.bridge._active_counters = dict(g.get("counters", {}))
        return True

    def _order_pieces(self, g):
        """The simulator lists a board in the order in which its tiles were taken (the last layout first, then who was fielded or
        merged since); candidates and equal operators follow that order. Memory lists units its own way, so it is kept here.
        It also counts a merged operator as bought in the round of the merge, not of its first copy, and hands on the best sell
        price of the copies (acquire.js carrySellPrice). An operator without a bench slot in memory keeps none (the bench is full)."""
        rnd, known = self.mem.state.round_num, g.setdefault("first_seen", {})
        sell, uids = g.setdefault("sell", {}), {str(p["mem_uid"]) for p in g["pieces"]}
        promoted = g["promoted"] = [k for k in g.get("promoted") or [] if k in uids]      # 升华, 博士投影: no gain, so no new fixed price
        gone = [k for k in known if k not in uids and not known[k][0].endswith("_b")]
        waiting = {u.uid for u in self.mem.state.units if not u.on_board and u.bench_slot < 0}
        on = {p["mem_uid"] for p in g["pieces"] if p["loc"] == "board"}
        order = [u for u in g.get("board_order") or [] if u in on]
        order += sorted(on - set(order))
        if not self._in_arrange:
            g["board_order"] = order
        for p in g["pieces"]:
            seen = known.get(str(p["mem_uid"]))
            if not seen or seen[0] != p["id"]:
                base = self.cat.base_of(p["id"])
                copies = [k for k in gone if self.cat.base_of(known[k][0]) == base]
                # the same uid, promoted without using up copies (an effect did it): it keeps its round
                deal = getattr(self, "_acting", None) or {}
                normal = str(seen[0] if seen else deal.get("id") or "")
                if p["id"].endswith("_b") and not copies and normal != p["id"] and self.cat.base_of(normal) == base:
                    promoted.append(str(p["mem_uid"]))
                known[str(p["mem_uid"])] = seen = [p["id"], seen[1] if seen and not copies else rnd]
                best = max((sell[k] for k in copies if k in sell), default=None)
                if best and p["id"].endswith("_b") and best[0] > 1:
                    sell[str(p["mem_uid"])] = list(best)
            p["bought"] = seen[1]
            if p["mem_uid"] in waiting:
                p["slot"] = None
        for k in [k for k in known if k not in uids]:
            del known[k]
            sell.pop(k, None)
        g["pieces"].sort(key=lambda p: (0, order.index(p["mem_uid"])) if p["loc"] == "board" else (1, p["slot"] if p["slot"] is not None else 99))

    @staticmethod
    def sell_req(g, p):
        uid = str(p.get("mem_uid"))
        x = (g.get("sell") or {}).get(uid)
        return {**({"sell": x[0], "sell_bonus": x[1]} if x else {}), **({"promoted": True} if uid in (g.get("promoted") or []) else {})}

    # ---------------- The command of 铃兰 ----------------
    def cast_suzuran_from_memory(self, g, scr, phase_name, st_round, dry=False):
        ms = self.mem.state
        if ms.band_id != BAND or st_round.get("command_used") or not ms.command_usable:
            return False
        # gain_bridge.mjs asks "open" before EVERY shop decision until one question has really been put to the model this round
        # (no targets yet = not asked). One answer, also "wait", ends the "open" questions; "close" is asked at the end in any case.
        if phase_name == "open" and st_round.get("command_asked"):
            return False
        req, _ = self.build_bridge_state(g, scr, st_round)
        req["cmd"] = "suzuran_obs"
        req["phase"] = phase_name
        obs = self.bridge.call(req)
        if not obs.get("ok") or not obs.get("usable") or not obs.get("info", {}).get("targets"):
            return False
        ans = self.pol.ask({"cmd": "suzuran", "info": obs["info"]})
        if not ans.get("ok"):
            raise RuntimeError(f"铃兰指令模型异常: {ans}")
        choice, probs = int(ans["choice"]), ans.get("probs") or []
        if choice == 0:
            st_round["command_asked"] = True
            live.log(f"[铃兰指令 {phase_name}] 模型选择保留/暂缓 ({probs[-1] if probs else 0.:.0%}, {ans['rtt_ms']:.0f}ms)")
            return False
        target = obs["targetMeta"][choice - 1]
        uid, p_pick = target["mem_uid"], probs[choice - 1] if choice - 1 < len(probs) else 0.
        live.log(f"★ [铃兰指令 {phase_name}] 模型选择 → {target['name']}#{uid} ({'场上' if target['field'] else '备战'}, {p_pick:.0%}, {ans['rtt_ms']:.0f}ms)")
        if dry:
            return False
        st_round["command_tries"] = st_round.get("command_tries", 0) + 1
        if st_round["command_tries"] >= 3:
            st_round["command_asked"] = True
        said = self.hands.command(uid, target["id"])
        if said == "gone":
            live.log("[铃兰指令] 画面上的指令已经用过了，本回合不再问")
            st_round["command_used"] = True
            return False
        if not said:
            live.log(f"⚠ 铃兰指令拖放到 {target['name']}#{uid} 未生效，下一步再看")
            return False
        st_round["command_used"] = st_round["command_asked"] = True
        self._record_upgrade_trigger(g, target["id"])           # Item 5: 奥斯塔 / 角峰 count how often they have been triggered
        self.sync_mem_state(g)
        live.log(f"★ [内存核对✓] 铃兰指令已生效 → {target['name']}#{uid}")
        return True

    # ---------------- What the network has chosen, done on the client ----------------
    def _exec_ops15_action(self, g, act, scr, card_by_slot, st_round):
        """True: memory shows it done"""
        kind, h, uid = act["kind"], self.hands, act.get("mem_uid")
        if kind == "refresh":
            return h.refresh()
        if kind == "level":
            return h.level(int(scr["upx"]))
        if kind == "freeze":
            return h.freeze()
        if kind in ("buy", "buy_item", "offer"):
            card = card_by_slot.get(act.get("slot_idx"))
            if card is None or card.get("mem_id") != act.get("id"):
                live.log(f"[购买暂缓] {act['desc']}：这一格现在不是这张牌（可能被三选一盖住），不点")
                return False
            return h.buy(card["name"], act["slot_idx"], act["id"], card["cost"])
        if kind == "skipOffer":
            return True
        if kind == "sell":
            u = h.unit(uid)
            if u is not None and not u.on_board and not 0 <= u.bench_slot < 10:
                return self.sell_waiting(u, st_round)
            return h.sell(uid)
        if kind == "field":
            return self.field(g, uid)
        if kind == "bench":
            return h.to_bench(uid)
        if kind == "equip":
            item, target = act["item_uid"], act["target_uid"]
            name = f"R{self.mem.state.round_num} {self.cat.name_of_item(act['item_id'])}#{item} → {self.cat.name_of_op(act['target_id'])}#{target}"
            q, u = h.item(item), h.unit(target)
            if not self.equip_enabled or q is None or q.item_id != act["item_id"] or u is None or u.chess_id != act["target_id"]:
                live.log(f"[穿戴] {name} 局面已变化，不拖")
                return False
            ok = h.equip(name, item, target)
            owner = next((x.uid for x in self.mem.state.units if item in x.item_uids), target)
            if owner != target:
                live.log(f"⚠ [穿戴] {name} 落到了 #{owner} 身上，按内存继续")
            return ok
        raise RuntimeError(f"不认识的动作 {kind}")

    def sell_waiting(self, u, st_round):
        """An operator gained over a full bench waits outside it. Where the client draws it has never been seen, so nothing is
        touched: keep the screen for the record, and let the model decide again without this one."""
        live.log(f"⚠ [溢出干员] {self.cat.name_of_op(u.chess_id)}#{u.uid} 在备战区之外，画面位置未知，本回合不点它")
        live.save_debug(self.dev.shot(), "overflow")
        st_round["ban_sell_uids"].add(u.uid)
        return False

    shop_behind_offer = False       # parity.py: the simulator lets the model use the shop behind a reward offer

    def _behind_offer(self, act, st_round):
        """A reward offer covers the shop on the client, so there is nothing to tap for a refresh, an upgrade, a freeze or a purchase. Such a
        choice touches nothing and is no failure: the model is asked again without it until the offer is gone."""
        if self.shop_behind_offer or act["kind"] not in ("refresh", "level", "freeze", "buy", "buy_item"):
            return False
        if not any(not s.sold and s.price == 0 and s.kind in ("chess", "item") for s in self.mem.state.shop_slots):
            return False
        st_round.setdefault("behind_offer", set()).add(int(act["slot_idx"]) if act["kind"] in ("buy", "buy_item") else act["kind"])
        live.log(f"[三选一挡住商店] 模型想「{act['desc']}」，客户端此时点不到，不点；领完奖励后恢复")
        return True

    def _seen_before(self, act):
        ms = self.mem.state
        return {
            "funds": ms.funds, "free": ms.free_refreshes, "level": ms.shop_level,
            "shop": [(s.slot_idx, s.num_id, s.price) for s in ms.shop_slots],
            "frozen": [s.frozen for s in ms.shop_slots if not s.sold],
        }

    def _took_effect(self, act, b):
        """What memory must show for this very action. "Something changed" is not enough: the counters that the network sees
        (refreshes, buys, sells) may only count what has really happened."""
        ms, kind = self.mem.state, act["kind"]
        if kind == "refresh":
            return ms.free_refreshes < b["free"] or ms.funds < b["funds"] or [(s.slot_idx, s.num_id, s.price) for s in ms.shop_slots] != b["shop"]
        if kind == "level":
            return ms.shop_level > b["level"]
        if kind == "freeze":
            now = [s.frozen for s in ms.shop_slots if not s.sold]
            return now != b["frozen"] and len(now) == len(b["frozen"])
        if kind in ("buy", "buy_item", "offer"):
            s = next((s for s in ms.shop_slots if s.slot_idx == act["slot_idx"]), None)
            return s is None or s.sold or s.str_id != act["id"] or [(s.slot_idx, s.num_id, s.price) for s in ms.shop_slots] != b["shop"]
        if kind == "sell":
            return not any(u.uid == act["mem_uid"] for u in ms.units)
        if kind in ("field", "bench"):
            u = next((u for u in ms.units if u.uid == act["mem_uid"]), None)
            return u is not None and u.on_board == (kind == "field")
        if kind == "equip":
            return not any(it.uid == act["item_uid"] for it in ms.hand_items)
        return True

    @staticmethod
    def _account(act, st_round):
        """The round's book for the next token row, as upeval_ai.mjs keeps it: only actions that took effect."""
        kind = act["kind"]
        if kind == "refresh":
            st_round["refreshes"] += 1
            st_round["row"], st_round["shop_frozen"] = {}, False     # a refresh also lifts the freeze; "froze" stays for the round
        elif kind == "freeze":
            st_round["froze"] = st_round["shop_frozen"] = True
        elif kind in ("buy", "buy_item"):
            st_round["buys"] += 1
            q = st_round["row"].get(str(act["slot_idx"]))
            if q:
                q["sold"] = True
        elif kind == "sell":
            st_round["sells"] += 1
        elif kind == "field":
            st_round["fielded"].add(act["mem_uid"])
        elif kind == "bench":
            st_round["benched"].add(act["mem_uid"])
        if kind in SCORE_RECOMPUTE_KINDS:
            st_round["score_dirty"] = True

    def _save_prep_st(self, g, rnd, st_round):
        g["prep_st"] = {"round": rnd, **{k: sorted(v, key=str) if isinstance(v, set) else v for k, v in st_round.items()}}

    def _open_round(self, g, rnd):
        """The book of this prep: a new one, or the one that was interrupted, with the action that was under way counted if memory shows it."""
        st_round, old = fresh_round(), g.get("prep_st")
        if not isinstance(old, dict) or old.get("round") != rnd:
            return st_round
        st_round.update({k: set(v or ()) if k in SETS else v for k, v in old.items() if k in st_round})
        act, st_round["acting"] = st_round["acting"], None
        if act:
            act, before = act
            before = dict(before, shop=[tuple(q) for q in before["shop"]])         # out of the file they come as lists
            if self._took_effect(act, before):
                self._account(act, st_round)
                live.log(f"[续接本回合] 中断前的「{act['desc']}」内存显示已生效，计入")
        if st_round["steps"]:
            live.log(f"[续接本回合] R{rnd} 计数: steps={st_round['steps']} refreshes={st_round['refreshes']} buys={st_round['buys']} sells={st_round['sells']} 进度={st_round['stage']}")
        return st_round

    def _ban(self, act, st_round):
        """what the client does not do twice in a row is not asked for again in this prep"""
        kind = act["kind"]
        live.log(f"⚠ 「{act['desc']}」两次都没有生效，本回合屏蔽该动作")
        if kind in ("level", "refresh", "freeze"):
            st_round[{"level": "ban_upgrade"}.get(kind, "ban_" + kind)] = True
        elif kind in ("buy", "buy_item", "offer"):
            st_round["ban_buy_slots"].add(act["slot_idx"])
        elif kind == "equip":
            st_round["equip_failed"].add(act["item_uid"])
        else:
            st_round[{"sell": "ban_sell_uids", "field": "field_failed", "bench": "withdraw_failed"}[kind]].add(act["mem_uid"])

    # ---------------- One prep ----------------
    def prep(self, g):
        """from wherever this prep stands to the beginning of the fight"""
        h, rnd = self.hands, self.mem.state.round_num
        if g.get("round_done", 0) < rnd:
            self.prep_round(g)
        else:                                   # laid out already, and then the player was started again or somebody moved something
            h.begin(rnd, self.boss_camera)
            self.sync_mem_state(g)
            self.arrange(g)
        for _ in range(6):
            if h.ready(self.stands):
                live.log(f"=== R{rnd} 开战 ===")
                return
            live.log("[准备] 站位和方案不同了，重新布阵")
            self.sync_mem_state(g)
            self.arrange(g)
            self.predict_fight(g, rnd, self.mem.state.deploy_cap)
        raise Redo("站位一直在变，没有开战")

    def prep_round(self, g, max_steps=160, dry=False):
        t_round = time.perf_counter()
        st, h = self.mem.state, self.hands
        rnd, cur_lp = st.round_num, int(st.lp)
        if not dry:
            h.begin(rnd, self.boss_camera)
        prev_done, prev_lp = int(g.get("round_done", 0)), g.get("lp")
        if (g.get("fight_lp") or [-1])[0] == rnd - 1:       # g["lp"] may be of after the fight already: the three cards come before the prep
            prev_lp = g["fight_lp"][1]
        if not g.get("info_seen"):
            self.mem.sync_match_info(g, self.cat, self.focus)
        self.sync_mem_state(g)
        g["tmp_blocked"] = []
        # Acceptance B: Round-by-round predicted vs actual LP loss check
        if prev_done == rnd - 1 and prev_lp is not None and g.get("hist_round", 0) < rnd - 1:
            actual_lost = max(0, int(prev_lp) - cur_lp)
            pr = g.get("pred") or {}
            pred_str = pr.get("lost") if pr.get("round") == rnd - 1 else "无"
            live.log(f"★ [掉血核对] R{rnd - 1} 模拟器预测掉血={pred_str} | 实际掉血={actual_lost} (HP {prev_lp}→{cur_lp})")
            g.setdefault("lp_audit", []).append({
                "round": rnd - 1,
                "pred_runs": pr.get("runs") if pr.get("round") == rnd - 1 else None,
                "actual": actual_lost,
                "hp_before": int(prev_lp),
                "hp_after": cur_lp,
            })
            g["hist_round"] = rnd - 1

        # Item 5 & Acceptance B: Verify previous round's Suzuran front-tile trigger and update upgrade counters
        fe = g.get("front_expect")
        if fe and fe.get("round") == rnd - 1:
            cur_layers = g.get("layers", {})
            prev_layers = fe.get("layers_before") or {}
            d_sira = int(cur_layers.get(MAIN, 0)) - int(prev_layers.get(MAIN, 0))
            d_swift = int(cur_layers.get("swiftShip", 0)) - int(prev_layers.get("swiftShip", 0))
            d_ref = int(self.mem.state.free_refreshes) - int(fe.get("free_refreshes_before", 0))
            exp_next = fe.get("next") or {}
            exp_targets = []
            for entry in fe.get("by") or []:
                for tid in (entry[2] if len(entry) >= 3 else []) or []:
                    if tid:
                        exp_targets.append(self.cat.name_of_op(tid))
            hit = self._front_hits()
            for tid in hit:
                self._record_upgrade_trigger(g, tid)
            hit = [self.cat.name_of_op(x) for x in hit]
            if sorted(hit) != sorted(exp_targets):
                live.log(f"[铃兰身前] 开局时身前实际是 {hit or '无'}，与布阵时预计的 {exp_targets or '无'} 不同（博士投影等在开局先生效）")
            live.log(
                f"★ [铃兰身前核对] R{rnd - 1}→R{rnd} 预计触发={exp_targets or '无'} "
                f"(+{exp_next.get('siracusa', 0)}叙/+{exp_next.get('swift', 0)}迅/+{exp_next.get('refresh', 0)}刷) | "
                f"实际开局增量=({d_sira:+d}叙/{d_swift:+d}迅/{d_ref:+d}刷)"
            )
            g.setdefault("front_audit", []).append({
                "from_round": rnd - 1,
                "to_round": rnd,
                "expected_targets": exp_targets,
                "front_targets": hit,
                "expected_next": exp_next,
                "actual_delta": {"siracusa": d_sira, "swift": d_swift, "free_refreshes": d_ref},
            })
            g["front_expect"] = None

        # Item 8: counters of a prep that was interrupted; rounds that the player did not see are said aloud.
        if not dry and rnd > 1 and prev_done < rnd - 1 and (g.get("prep_st") or {}).get("round") != rnd:
            g["invalid_restart"] = True
            live.log(f"⚠ [本局无效标记] R{rnd} 之前有回合不是它打的(round_done={prev_done})，本局不计入正式统计")
        st_round = self._open_round(g, rnd)
        if not dry:
            self._save_prep_st(g, rnd, st_round)
            self.save_state(g)
            self.read_enemies(g, rnd)
            if st_round["stage"] == "shop" and any(q[1] for q in summons.listed(self.mem.state)):
                self.recall_summons()
                self.sync_mem_state(g)

        scr = self.mem.build_scr(self.vis) or {"round": rnd, "gold": self.mem.state.funds, "cards": []}
        if st_round["stage"] == "shop":
            # Item 4: the score at the start of the round, once, BEFORE the first "open" question (upeval_ai.mjs:281).
            self._score(g, scr, st_round)
            while st_round["steps"] < max_steps and self._decide(g, rnd, st_round, dry):
                pass
            if dry:
                return g
            st_round["stage"] = "close"
            self._save_prep_st(g, rnd, st_round)
            self.save_state(g)
        if st_round["stage"] == "close":        # the last question of the command (gain_bridge.mjs 'close')
            self.sync_mem_state(g)
            self.cast_suzuran_from_memory(g, self.mem.build_scr(self.vis) or scr, "close", st_round)
            st_round["stage"] = "board"
            self._save_prep_st(g, rnd, st_round)
            self.sync_mem_state(g)
            self.save_state(g)

        # AlphaArk greedy layout + front_js/front.mjs, onto the client
        self.arrange(g)
        front = self.bridge.last_front
        g["front_expect"] = {
            "round": rnd, "by": front.get("by") or [], "next": front.get("next") or {}, "layers_before": dict(g.get("layers", {})),
            "free_refreshes_before": int(self.mem.state.free_refreshes),
        } if front else None
        if rnd <= live.BOSS_ROUND + 1:
            self.predict_fight(g, rnd, self.mem.state.deploy_cap)
        g["round_done"], g["prep_st"] = rnd, None
        g["fight_lp"] = [rnd, int(self.mem.state.lp)]
        g["sell"] = dict(self.bridge.last_sell)      # 海沫, 宴: the price after this prep's end
        self.save_state(g)
        self._emit_ui_telemetry(g, None, None, phase_label="battle")
        layers = g.get("layers", {})
        live.log(f"=== R{rnd} 休整完毕 ({time.perf_counter() - t_round:.2f}s) | HP={g.get('lp')} | 叙拉古={layers.get(MAIN, 0)}层 迅捷={layers.get('swiftShip', 0)}层 ===")
        return g

    def _score(self, g, scr, st_round):
        """The bridge works out the score of the board as it stands and keeps it for the questions that follow."""
        req, _ = self.build_bridge_state(g, scr, st_round)
        res = self.bridge.call({**req, "cmd": "prep_score"})
        if res.get("ok") and res.get("investRepeat"):
            g["invest_repeat"] = int(res["investRepeat"])
        st_round["score_dirty"] = False

    def _decide(self, g, rnd, st_round, dry):
        """One question to the network and its answer carried out. False: the shopping is over.
        Before every shop decision the "open" question of the command as in gain_bridge.mjs."""
        t_step = time.perf_counter()
        if not dry:
            self.hands.look()
        self.sync_mem_state(g)
        scr = self.mem.build_scr(self.vis)
        if scr is None:
            raise Redo("内存里没有商店")
        # The chain scores the board right after an action. Later is the same, except when the command comes in between: its layers do
        # not count yet (a reward offer at the start of a round, or no target for the command before the first purchase).
        if st_round["score_dirty"] and not st_round.get("command_asked"):
            self._score(g, scr, st_round)
        if self.cast_suzuran_from_memory(g, scr, "open", st_round, dry=dry):
            self._save_prep_st(g, rnd, st_round)
            self.save_state(g)
            return True
        t_sync = (time.perf_counter() - t_step) * 1000.

        enc_req, card_by_slot = self.build_bridge_state(g, scr, st_round)
        enc = self.bridge.call({**enc_req, "cmd": "econ_encode"})
        if not enc.get("ok"):
            raise RuntimeError(f"OPS15 特征编码失败: {enc.get('error')}")
        if enc.get("investRepeat"):
            g["invest_repeat"] = int(enc["investRepeat"])
        st_round["score_dirty"] = False
        ans = self.pol.ask({"cmd": "econ", "n": enc["n"], "k": enc["k"], "raw_b64": enc["raw_b64"]})
        if not ans.get("ok"):
            raise RuntimeError(f"OPS15 模型推理失败: {ans}")
        acts = enc["acts"]
        act = acts[int(ans["action"])]
        kind, desc = act["kind"], act["desc"]
        top = [{"desc": acts[i]["desc"], "prob": round(float(p), 4)} for i, p in (ans.get("top") or []) if 0 <= i < len(acts)]
        conf = top[0]["prob"] if top else 1.
        shown = {
            "ts": live.ts(), "round": rnd, "gold": scr.get("gold"), "lv": self.mem.state.shop_level, "desc": desc, "conf": conf, "value": round(float(ans["value"]), 3),
            "rtt_ms": float(ans["rtt_ms"]), "rule": ans.get("rule", "OPS15"), "top": top, "verified": None,
        }
        self._emit_ui_telemetry(g, scr, shown, phase_label="prep")
        said = f"({conf:.0%}, val={ans['value']:+.2f}"
        if dry:
            live.log(f"[DRY] R{rnd} 资金{scr['gold']} Lv{self.mem.state.shop_level} HP{scr['lp']} -> {desc} {said}) | Top3: " + " | ".join(f"{x['desc']}({x['prob']:.0%})" for x in top))
            return False
        if self._behind_offer(act, st_round):
            return True
        st_round["steps"] += 1
        if kind == "end":
            shown["verified"] = True
            self._emit_ui_telemetry(g, scr, None, phase_label="layout")
            live.log(f"R{rnd} 资金{scr['gold']} Lv{self.mem.state.shop_level} -> 结束采购 {said}, 同步{t_sync:.0f}ms 决策{ans['rtt_ms']:.0f}ms)")
            return False

        t0 = time.perf_counter()
        before = self._seen_before(act)
        st_round["acting"] = [act, before]
        self._save_prep_st(g, rnd, st_round)
        self.save_state(g)
        self._acting = act
        try:
            ok = self._exec_ops15_action(g, act, scr, card_by_slot, st_round) and self._took_effect(act, before)
            if kind == "skipOffer":
                st_round["offer_passed"] = [o["id"] for o in enc_req["offers"]]
            self.sync_mem_state(g)
        finally:
            self._acting = None
        st_round["acting"] = None
        if ok:
            self._account(act, st_round)
            self._fails = 0
            if kind == "refresh":
                st_round["ban_buy_slots"].clear()
        shown["verified"] = bool(ok)
        self._emit_ui_telemetry(g, scr, None, phase_label="prep")
        live.log(f"R{rnd} 资金{scr['gold']} Lv{self.mem.state.shop_level} -> {desc} {said}) "
                 f"[同步{t_sync:.0f}ms 决策{ans['rtt_ms']:.0f}ms 执行{(time.perf_counter() - t0) * 1000.:.0f}ms]{' [核对✓]' if ok else ' [核对✗]'}")
        if not ok:
            st_round["total_fails"] += 1
            if desc in st_round["fail_desc"]:
                self._ban(act, st_round)
            st_round["fail_desc"].append(desc)
        self._save_prep_st(g, rnd, st_round)
        self.save_state(g)
        if st_round["total_fails"] >= 8:
            live.log("本回合失败次数达上限(8)，转入布阵")
            return False
        return True


_live_log = live.log


def _ops15_log(*parts):
    _live_log(*(p.replace("视觉", "状态同步") if isinstance(p, str) and "ms 决策" in p else p for p in parts))


def configure():
    pb.HERE = str(HERE)
    audit.RUNS_DIR = str(RUN / "runs")
    live.LOG_DIR = str(RUN / "logs")
    live.STATE_FILE = str(RUN / "live_state.json")
    live.STRAT_CACHE_FILE = str(RUN / "strategy_cache.json")
    live.ALERTS_FILE = str(RUN / "night_watch/alerts.jsonl")
    live.STOP_FILE = str(RUN / "STOP")
    live.StopGuard = lambda: mumu_io.StopGuard(str(RUN / "STOP"), str(RUN / "PAUSE"))
    live.HongxueVisionBridge = NoBridge
    live.FastDevice, live.DecisionAuditor = fast.Device, fast.Auditor
    live.log = _ops15_log
    mem_state.ProtocolDecoder, mem_state.MuMuStreamTailer = summons.RecordingDecoder, resume.LiveTailer


def skills_to_set():
    """Operators whose skill in the client, as last read from its 调度手册, is not the one that the model was trained with."""
    had = {k: v for k, v in read(LIVE / "account_skills.json").items() if not k.startswith("_")}
    trained, out = training_account()[0], []
    for k, x in read(DATA / "chess.json").items():
        if x.get("isGolden") or x.get("isHidden") or x.get("isDiy") or x.get("visible") is False or not x.get("skill"):
            continue
        n = trained.get(k) or [s["skillId"] for s in x["skills"]].index(x["skill"]["skillId"]) + 1
        if had.get(x["name"]) != n:
            out.append(f"{x['name']} {n} 技能「{x['skills'][n - 1].get('name') or '?'}」（记录里是 {had.get(x['name'], '未知')}）")
    return out


def play(dev, games, fresh, hello, ask):
    """The games that were asked for; "stopped" ends with F8 or the STOP file only."""
    bridge = Layout(str(REPO), focus_file=str(FOCUS))
    try:
        cat = pb.Catalog(bridge.call({"cmd": "catalog"}))
        ctrl = Controller(dev, FixedUI(), bridge, cat, Focus(str(FOCUS), 20), Ops15Policy(hello, ask))
        live.log(f"已连接: {dev.backend} ({dev.width}x{dev.height}) | 模型={ctrl.pol.url} | 摆位={ctrl.pol.places} | 按 F8 随时急停")
        for i in range(games):
            if fresh:
                Path(live.STATE_FILE).unlink(missing_ok=True)
            ctrl.audit.start_new_game(run_tag=f"g{i + 1}_{dev.backend}")
            if (gb := fast.free_gb(RUN)) < 2 * fast.Auditor.LOW:
                live.log(f"⚠ 存档所在的盘只剩 {gb:.1f} GB：不到 {fast.Auditor.LOW:.0f} GB 就不再存截图，全满时这局的结果写不进存档")
            live.log(f"========== 开始第 {i + 1}/{games} 局 | 审计目录={ctrl.audit.run_dir} ==========")
            res = ctrl.play_match()
            live.log(f"========== 第 {i + 1}/{games} 局结果: {res} | {ctrl.audit.summary_str()} ==========")
    finally:
        bridge.close()


def refuse(why):
    print(f"[未启动] {why}", flush=True)
    raise SystemExit(2)


def main():
    """exit code 0: played, or stopped by the user. 2: started in a wrong way. 3 or any other: this process cannot go on, console.py starts a new one"""
    configure()
    if len(sys.argv) < 2 or sys.argv[1] != "play" or "--focus" not in sys.argv:
        refuse("请从 OPS15_live.cmd 启动")
    if sys.argv[sys.argv.index("--focus") + 1] != str(FOCUS):
        refuse("策略表不匹配")
    games = int(sys.argv[sys.argv.index("--games") + 1])
    if not 1 <= games <= 50:
        refuse("局数超出范围")
    try:
        check_device()
    except (OSError, RuntimeError) as exc:
        live.log(f"[未连接] {exc}")
        raise SystemExit(3)
    cfg = model_config()
    summons.RecordingDecoder.folder = RUN / "logs/frames"
    print("[OPS15] 纯只读内存 + 固定界面校验 · 彻底禁用 OCR 和红雪视觉桥")
    print(f"GarrisonLive · {PROFILE} · 模型={cfg['checkpoint']} · front={cfg['front']}")
    for x in skills_to_set():
        print("[技能核对] 训练用的是 " + x)
    Layout.urgent = fast.raise_priority()
    dev = None
    try:
        with models(urgent=True) as (hello, ask):
            print(f"[OPS15] 进程优先级：主程序{'已' if Layout.urgent else '未'}提高，推理{'已' if hello.get('urgent') else '未'}提高")
            dev = live.FastDevice(instance_index=0, stop_guard=live.StopGuard(), allow_adb_fallback=False, backend="mumu")
            play(dev, games, "--fresh" in sys.argv, hello, ask)
    except StopRequested as e:
        live.log("★ 急停触发:", e)
    except Exception as e:
        if dev is not None and dev.stop._tripped:            # the user has stopped it, and only the cleaning up went wrong: not to be started again
            live.log(f"★ 已按急停结束（收尾时出错: {e!r}）")
            return
        live.log(f"✖ 本进程不能继续，交给控制台重启: {e!r}\n{traceback.format_exc()[-1500:]}")
        raise SystemExit(3)
    finally:
        if dev is not None:
            dev.close()


if __name__ == "__main__":
    main()
