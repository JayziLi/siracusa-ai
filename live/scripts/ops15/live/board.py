"""The board at the end of a prep: the plan of the simulator's rules, and its way onto the client.

Every round of the loop looks in memory, does what is still missing, and looks again. It ends when memory shows exactly the plan: every
operator on its tile with its facing, nobody else on the field. A tile that the client will not take is left out and the plan is made again."""
import collections
import time

import live_agent as live
import placing
from hands import Hold, Redo, cell_of
from summons import listed

ROUNDS = 12


class BoardPlay:
    _plan = None            # want {uid: (row, col, dir)}, sold [uid], tokens, and for whom it was made
    _swap = True            # dragging one operator of the field onto another exchanges them (seen lit in green on 12-19, see placing.py)
    _bench_swap = True      # the same from the bench: tried only when bench and field are both full. Both are asked anew in every round
    _in_arrange = False
    _no_plan = 0, 0         # (round, how often no layout could be made)

    # ---- who may stand where
    def tiles(self, uid=None):
        """the tiles of this map that an operator may take; of all without uid"""
        st = self.mem.state
        stage = self.cat.stages.get((self.g or {}).get("stage_guess") or st.stage_id) or {}
        low, high = ({tuple(x) for x in stage.get(k, [])} for k in ("melee", "ranged"))
        u = self.hands.unit(uid)
        rec = self.pol.chess.get(u.chess_id, {}) if u else {}
        return low if rec.get("position") == "MELEE" and not rec.get("placeOnRanged") else low | high

    # ---- the plan
    def layout(self, g):
        """asked once for the same people; asked again when somebody has come or gone, or a tile has turned out to be shut"""
        st = self.mem.state
        rnd, shut = st.round_num, sorted(set(g.get("blocked", [])) | set(g.get("tmp_blocked", [])))
        people = {(u.uid, u.chess_id, tuple(u.items)) for u in st.units}
        stood_on = {f"{v[0]},{v[1]}" for v in self.hands.board().values()}
        shut = [k for k in shut if k not in stood_on]            # the simulator cannot put anybody onto a shut tile, and somebody stands there
        old = self._plan
        if old and old["round"] == rnd and old["shut"] == shut and {q for q in people if q[0] not in old["sold"]} == old["people"]:
            return old
        pcs = g["pieces"]
        try:
            res = self.bridge.call(self._layout_req(g, pcs, shut), g)
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            self._no_plan = (rnd, self._no_plan[1] + 1 if self._no_plan[0] == rnd else 1)
            if self._no_plan[1] < 5:
                raise
            msg = f"R{rnd} 摆位连续 {self._no_plan[1]} 次算不出来，按场上现在的站位开战：{e!r}"[:300]      # any fight is better than none
            live.log(f"⚠ [布阵] {msg}")
            self.alert("layout", msg)
            res = {"placed": [{"i": i, "row": p["cell"][0], "col": p["cell"][1], "dir": p["cell"][2]} for i, p in enumerate(pcs) if p.get("loc") == "board" and p.get("cell")]}
        uid = [p["mem_uid"] for p in pcs]
        want = {uid[x["i"]]: (x["row"], x["col"], x["dir"]) for x in res["placed"]}
        sold = [uid[i] for i in res.get("sold", [])]
        tokens = [{**t, "owner": uid[t["i"]]} for t in res.get("tokens", []) if 0 <= t["i"] < len(uid)]
        self._plan = {"round": rnd, "shut": shut, "people": {q for q in people if q[0] not in sold}, "want": want, "sold": sold, "tokens": tokens}
        name = {p["mem_uid"]: self.cat.name_of_op(p["id"]) for p in pcs}
        live.log(f"布阵规划 (R{rnd} 层数{g.get('layers', {}).get(g.get('focus') or '', 0)}): " + " ".join(f"{name[u]}@{r},{c}{d[0]}" for u, (r, c, d) in want.items())
                 + ("| 卖 " + ",".join(name[u] for u in sold) if sold else ""))
        return self._plan

    def _layout_req(self, g, pcs, shut):
        rnd, leader = self.mem.state.round_num, self.mem.state.round_num >= live.BOSS_ROUND
        smalls = self.focus.pick_smalls(g.get("focus"), g.get("second"), g.get("disabled_bonds", []), pcs, g.get("layers", {}), self.cat)
        req = {
            "cmd": "layout",
            "mode": self.mode_id,
            "stage": g.get("stage_guess"),
            "round": rnd,
            "boss": g.get("boss"),
            "deployCap": self.mem.state.deploy_cap,
            "focus": g.get("focus"),
            "smalls": smalls,
            "formula": self.focus.formula_cfg(),
            "money": self.focus.money_cfg(),
            "layers": g.get("layers", {}),
            "rehearsal": self.rehearsal_boss if leader else self.rehearsal_normal,
            "lp": g.get("lp", 20),
            "ops": self.account_ops,
            "bandId": g.get("band_id"),
            "shopLevel": int(g.get("shop_level", 1)),
            "items": [it["id"] for it in g.get("items", []) if not it.get("on")],
            "pieces": [{"id": p["id"], "item_ids": p.get("item_ids", []), **({"at": self.cell_req(p)} if p.get("loc") == "board" and p.get("cell") else {})} for p in pcs],
            **self.wave_req(g, rnd),
        }
        if shut:
            req["blocked"] = shut
        if leader:
            req["untilRound"] = rnd
        return req

    # ---- an operator that the model fields while it shops
    foresees = True         # parity.py and the trial of this very thing switch it off

    def field(self, g, uid):
        """The simulator puts it onto its first open tile, looking right, and the layout at the end of the prep moves it. Here it goes at
        once to where that layout would have it now, so that it mostly has to be dragged only once. What the network and the layout are
        told stays the simulator's tile (g["fielded"], as_simulated): not one decision changes by it."""
        h, bad = self.hands, set()
        onto = lambda: (u := h.unit(uid)) is not None and u.on_board
        st = h.look()
        if onto() or h.unit(uid) is None:
            return onto()
        self.sync_mem_state(g)
        pcs = g["pieces"]
        i = next(i for i, q in enumerate(pcs) if q["mem_uid"] == uid)
        res = self.bridge.call(dict(
            cmd="field", mode=self.mode_id, index=i, stage=g["stage_guess"], boss=g["boss"], round=st.round_num, deployCap=st.deploy_cap, bandId=g.get("band_id"), focus=g.get("focus"),
            layers=g.get("layers", {}), blocked=sorted({*g.get("blocked", []), *(f"{q[2] + 7},{q[3]}" for q in listed(st) if q[1])}),    # a summon that was not taken back
            pieces=[dict(id=q["id"], uid=q["mem_uid"], slot=q.get("slot"), item_ids=q.get("item_ids", []), at=self.cell_req(q) if q["loc"] == "board" else None) for q in pcs],
        ))
        if not res.get("ok") or not res.get("cell"):
            live.log("[上场] 没有可上场的空格" + (f": {res.get('error')}" if res.get("error") else ""))
            return False
        first = (*res["cell"], "RIGHT")
        best = self._foresee(g, i, first) if self.foresees else None
        for _ in range(4):
            h.look()
            if onto() or h.unit(uid) is None:
                break
            taken = {v[:2] for v in h.board().values()} | {(q[2] + 7, q[3]) for q in listed(self.mem.state) if q[1]}
            free, to = self.tiles(uid) - taken - bad, best or first
            if not free:
                live.log(f"[上场] #{uid} 没有能站的空格")
                return False
            cell = to[:2] if to[:2] in free else first[:2] if first[:2] in free else min(free, key=lambda c: (abs(c[0] - to[0]) + abs(c[1] - to[1]), c))
            for _ in range(2):
                if h.put(uid, *cell, to[2]) != "ok" and not onto():
                    h.pause()
                if onto():
                    break
            if onto():
                break
            bad.add(cell)
        if not onto():
            return False
        x = g.get("fielded") or {}
        at = x["at"] if x.get("round") == st.round_num else {}
        g["fielded"] = {"round": st.round_num, "at": {**at, str(uid): [list(cell_of(h.unit(uid))), list(first)]}}
        return True

    def _foresee(self, g, i, first):
        """the tile for piece i, were the layout made now"""
        pcs = [dict(p) for p in g["pieces"]]
        pcs[i].update(loc="board", slot=None, cell=list(first), sim=list(first))
        try:
            res = self.bridge.call(self._layout_req(g, pcs, sorted(g.get("blocked", []))), dict(g, pieces=pcs), peek=True)
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            live.log(f"[上场] 这次没有预计出最终的格子，先放第一个空格：{e!r}"[:200])
            return None
        uid = pcs[i]["mem_uid"]
        want = {pcs[x["i"]]["mem_uid"]: (x["row"], x["col"], x["dir"]) for x in res["placed"]}
        now = self.hands.board()
        return placing.landing(uid, now, want, can={u: self.tiles(u) for u in {*want, *now}}, fixed={(q[2] + 7, q[3]) for q in listed(self.mem.state) if q[1]})

    def as_simulated(self, g):
        """Marks in g["pieces"] where the simulator has those whom field() has put elsewhere (p["sim"], read by cell_req). As soon as memory
        shows one of them moved, or two would stand on one tile, what memory shows is the truth again."""
        x, st = g.get("fielded") or {}, self.mem.state
        on = {str(u.uid): list(cell_of(u)) for u in st.units if u.on_board and u.pos is not None}
        at = dict(x.get("at") or {}) if x.get("round") == st.round_num else {}
        for old in [k for k in at if k not in on]:              # sold, back on the bench, or merged into another one that stands there now
            seen = at.pop(old)
            new = next((k for k, c in on.items() if c == seen[0] and k not in at), None)
            if new:
                at[new] = seen
        told = [tuple((at[k][1] if k in at else c)[:2]) for k, c in on.items()] + [(q[2] + 7, q[3]) for q in listed(st) if q[1]]
        if any(on[k] != v[0] for k, v in at.items()) or len(set(told)) < len(told):
            at = {}
        g["fielded"] = {"round": st.round_num, "at": at} if at else None
        for p in g["pieces"]:
            p.pop("sim", None)
            if str(p["mem_uid"]) in at:
                p["sim"] = at[str(p["mem_uid"])][1]

    # ---- onto the client
    def arrange(self, g):
        st = self.hands.look()
        rnd = st.round_num
        self.sync_mem_state(g)
        if not st.units:
            raise Redo("一个干员都没有，等内存同步")
        self.bridge.last_order = None
        self.layout(g)                          # asked with the simulator's tiles for those who were fielded; from here on the client's count
        g["fielded"] = None
        self.sync_mem_state(g)
        self._in_arrange, self._refused, self._swap, self._bench_swap = True, {}, True, True
        try:
            for n in range(1, ROUNDS + 1):
                plan = self.layout(g)
                why = self.stand(g, plan)
                self.hands.look()
                self.sync_mem_state(g)
                if not why:
                    live.log(f"★ [布阵✓] R{rnd} 全部 {len(plan['want'])} 人的格子和朝向与内存一致")
                    return True
                live.log(f"[布阵] 第 {n} 轮还没到位: {why}")
        finally:
            self._in_arrange = False
            if self.bridge.last_order:
                g["board_order"] = list(self.bridge.last_order)
        # The right people stand, and only a tile or a facing will not come right: better than to wait for ever
        if set(self.hands.board()) == set(self._plan["want"]):
            msg = f"R{rnd} 试了 {ROUNDS} 轮，仍有干员不在方案的格子上，按现在的站位开战：{why}"
            self.alert("layout_mismatch", msg)
            live.log(f"⚠ [布阵✗] {msg}")
            self._plan["want"] = self.hands.board()
            return True
        self._plan = None
        raise RuntimeError(f"R{rnd} 布阵 {ROUNDS} 轮没有完成：{why}")

    def stands(self):
        """is the board, as memory shows it now, the plan of this round?"""
        st, plan = self.mem.state, self._plan
        return bool(plan and plan["round"] == st.round_num and {u.uid: cell_of(u) for u in st.units if u.on_board and u.pos is not None} == plan["want"])

    def stand(self, g, plan):
        """one pass; what is still wrong, or an empty string"""
        h, want = self.hands, plan["want"]
        for uid in plan["sold"]:
            if h.unit(uid) is not None and not h.sell(uid):
                return f"溢出的干员 #{uid} 没有卖掉"
        self._clear_summons(plan)
        why = self._people(g, want)
        if why:
            return why
        can = {uid: self.tiles(uid) for uid in want}
        fixed = {(q[2] + 7, q[3]) for q in listed(self.mem.state) if q[1]}
        res = placing.settle(h, want, can=can, fixed=fixed, swap=self._swap, pause=h.pause)
        self._swap = res.swap
        if not res.done:
            for uid in res.left:
                if uid in h.missed:
                    self._shut(g, uid, want[uid][:2])
            return res.why
        self._summons_out(g, plan)
        h.look()
        return "" if self.stands() else "核对时站位又变了"

    def _shut(self, g, uid, cell):
        """A tile that did not take this operator over and over is left out of the next plan: three in a round at the most. Only when other
        drags have worked in the meantime: when none does, it is not the tile (R14 of 12-20 shut three good ones)."""
        n, first = self._refused.get(cell, (0, time.monotonic()))
        self._refused[cell] = n + 1, first
        key = f"{cell[0]},{cell[1]}"
        if n + 1 >= (2 if self.hands.good > first else 4) and len(g["tmp_blocked"]) < 3 and key not in g["tmp_blocked"]:
            g["tmp_blocked"].append(key)
            live.log(f"[布阵] ({key}) 反复放不上 #{uid}，这回合不用这一格，重新问方案")

    def _people(self, g, want):
        """the right ones on the field, as far as possible already on their tiles"""
        h, fails, shy = self.hands, collections.Counter(), 0
        for _ in range(3 * len(want) + 16):
            on = h.board()
            st = self.mem.state
            off, out = [u for u in on if u not in want], [u for u in want if u not in on]
            if not off and not out:
                return ""
            lost = [u for u in out if h.unit(u) is None]
            if lost:
                return f"方案里的干员已经不在了: {lost}"
            if any(n >= 3 for n in fails.values()):
                return f"换人没有成功: {dict(fails)}"
            can = {u: self.tiles(u) for u in {*want, *on}}
            fixed = {(q[2] + 7, q[3]) for q in listed(st) if q[1]}
            taken = {v[:2] for v in on.values()} | fixed
            ready = sorted((u for u in out if 0 <= h.unit(u).bench_slot < 10), key=lambda u: want[u][:2] in taken)
            if off and h.free_bench():
                if not h.to_bench(off[0]):
                    fails[off[0]] += 1
            elif ready and len(on) < st.deploy_cap:
                uid = ready[0]
                shut = {tuple(map(int, k.split(","))) for k in g.get("tmp_blocked", [])}
                cell = placing.landing(uid, on, want, can=can, fixed=fixed)
                if cell is None:
                    free = sorted(can[uid] - taken - shut, key=lambda c: (c in {v[:2] for v in want.values()}, abs(c[0] - want[uid][0]) + abs(c[1] - want[uid][1]), c))
                    if not free:
                        return f"#{uid} 没有能站的空格"
                    cell = *free[0], want[uid][2]
                if h.put(uid, *cell) != "ok":
                    h.pause()
                    if uid not in h.board():
                        fails[uid] += 1
                        if fails[uid] >= 3:
                            self._shut(g, uid, cell[:2])
            elif off and ready and self._bench_swap:        # both full: onto the one that has to go
                uid, other = next(((a, b) for a in ready for b in off if on[b][:2] in can[a]), (None, None))
                if uid is None:
                    return self._stay(want, off, out, can)
                if h.put(uid, *on[other][:2], want[uid][2]) != "ok":
                    h.pause()
                    shy += uid not in h.board()
                    if shy >= 3:
                        self._bench_swap = False
                        live.log("[布阵] 场上和备战区都满，客户端不收备战区到场上的互换")
            elif off and out:
                return self._stay(want, off, out, can)
            else:
                return f"上不了场: {out}（场上 {len(on)}/{st.deploy_cap}）"
        return "换人的次数用完了"

    def _stay(self, want, off, out, can):
        """Bench and field are full and nobody can be exchanged: who stands there stays, on the tile of the one who cannot come."""
        uid, stays = next(((a, b) for a in out for b in off if want[a][:2] in can[b]), (out[0], off[0]))
        names = [self.cat.name_of_op(self.hands.unit(u).chess_id) for u in (uid, stays)]
        msg = f"场上和备战区都满，{names[0]}#{uid} 换不上来，{names[1]}#{stays} 顶替"
        live.log(f"⚠ [布阵] {msg}")
        self.alert("layout_mismatch", msg)
        cell = want.pop(uid)
        if cell[:2] not in can[stays]:
            free = can[stays] - {v[:2] for v in want.values()}
            if not free:
                raise Hold("场上站满，没有能站的格子，请手动腾一个备战位")
            cell = *min(free, key=lambda c: abs(c[0] - cell[0]) + abs(c[1] - cell[1])), cell[2]
        want[stays] = cell
        return msg

    # ---- summons: the simulator puts them down by itself when the fight begins, the client leaves them on the bench (summons.py)
    def recall_summons(self):
        """back to the bench, where the simulator has them while the model shops"""
        for q in listed(self.mem.state):
            if q[1]:
                ok = self.hands.take_summon(q[0], (q[2] + 7, q[3]))
                live.log(f"[召唤物] {self._who(q[0])} 的召唤物 ({q[2] + 7},{q[3]}) {'已收回备战区' if ok else '没有收回'}")

    def _who(self, uid):
        u = self.hands.unit(uid)
        return f"{self.cat.name_of_op(u.chess_id)}#{uid}" if u else f"#{uid}"

    def _clear_summons(self, plan):
        """a summon that still stands from before, on a tile that is not its own in this plan"""
        mine = {t["owner"]: (t["row"], t["col"]) for t in plan["tokens"]}
        for q in listed(self.mem.state):
            if q[1] and mine.get(q[0]) != (q[2] + 7, q[3]) and self.hands.free_bench():
                self.hands.take_summon(q[0], (q[2] + 7, q[3]))

    def _summons_out(self, g, plan):
        rnd, g["tokens"], g["summons"] = self.mem.state.round_num, [], []         # summons: what stands, for predict_fight
        for t in plan["tokens"]:
            cell = [t["row"], t["col"], t["dir"]]
            ok = self.hands.summon(t["owner"]) is not None and self.hands.place_summon(t["owner"], *cell)
            why = "" if ok else "内存里没有这个召唤物" if self.hands.summon(t["owner"]) is None else "拖放后内存里仍在备战区"
            g.setdefault("summon_audit", []).append({"round": rnd, "name": t["name"], "cell": cell, "ok": ok, "why": why})
            if ok:
                g["summons"].append({"id": t["id"], "owner": t["owner"], "cell": cell})
                live.log(f"★ [召唤物✓] R{rnd} {t['name']} -> ({cell[0]},{cell[1]},{cell[2]})，与模拟器自动放置的格子一致")
            else:
                msg = f"R{rnd} {t['name']} 没能放到 ({cell[0]},{cell[1]},{cell[2]}): {why}。本回合比模拟器少一个召唤物"
                live.log(f"★ [召唤物✗] {msg}")
                self.alert("summon", msg)
