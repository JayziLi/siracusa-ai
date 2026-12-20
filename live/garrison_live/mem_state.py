"""Read-only MuMu VM memory state adapter for GarrisonLive.

Imports mumu_bridge (strictly external read-only on MuMuNxDevice.exe,
handle closed after every read; never touches official PC client Arknights.exe)
and translates live binary protocol frames (0x012c / 0x012e / 0x0132 / 0x0148 / 0x0162)
into the exact `g` and `scr` structures expected by GarrisonLive's LiveController,
PolicyClient, LayoutBridge, FormulaEvaluator, and AuditLogger.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

_GAI_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _GAI_ROOT not in sys.path:
    sys.path.insert(0, _GAI_ROOT)

from mumu_bridge.game_data import Catalogue as MemCatalogue
from mumu_bridge.mem_reader import MuMuStreamTailer, find_mumu_pid
from mumu_bridge.protocol import MatchState, ProtocolDecoder

from vision import BENCH_SLOTS, CARD_X_ALL, ITEM_ROW

_DIR_STR = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT"}
_SLOTS_BY_LEVEL = {1: 4, 2: 5, 3: 5, 4: 6, 5: 6, 6: 6}
_UPX_BY_SLOTS = {4: 580, 5: 336, 6: 94}


class MemStateSync:
    """Sub-millisecond read-only MuMu memory sync for GarrisonLive."""

    def __init__(self, log_fn: Callable[..., None] = print, verbose: bool = False) -> None:
        self._log = log_fn
        self.verbose = verbose
        self.mcat = MemCatalogue()
        self.pid: Optional[int] = None
        self.tailer: Optional[MuMuStreamTailer] = None
        self.dec = ProtocolDecoder(self.mcat, verbose=verbose)
        self.attached_addr: Optional[int] = None
        self._last_attach_try: float = 0.0
        self._scan_lock = threading.Lock()
        self._scan_thread: Optional[threading.Thread] = None
        self._scan_backoff: float = 0.0
        self._scan_next_try: float = 0.0
        self._pending_attach: Optional[Tuple[int, MuMuStreamTailer, Any, ProtocolDecoder]] = None

    @property
    def state(self) -> MatchState:
        return self.dec.state

    @property
    def ready(self) -> bool:
        return self.tailer is not None and self.tailer.base_addr is not None and self.dec.state.round_num > 0

    def reset_match(self, start_bg: bool = False) -> None:
        """Invalidate previous match's ring buffer so a new match never reads stale R14/R15 state."""
        with self._scan_lock:
            self._pending_attach = None
            self._scan_backoff = 0.0
            self._scan_next_try = 0.0
        if self.tailer is not None:
            self.tailer.base_addr = None
        self.attached_addr = None
        self.dec = ProtocolDecoder(self.mcat, verbose=self.verbose)
        if start_bg:
            self._start_bg_attach()

    def _apply_attach(self, pid: int, tailer: MuMuStreamTailer, cand: Any, dec: ProtocolDecoder) -> bool:
        prev_st = self.dec.state
        self.pid = pid
        self.tailer = tailer
        self.dec = dec
        # If re-attaching mid-match after 0x012c was overwritten by ring wrap, preserve static match-init metadata
        if cand.is_midmatch and prev_st.stage_id:
            st0 = self.dec.state
            st0.mode_id = prev_st.mode_id
            st0.stage_id = prev_st.stage_id
            st0.boss_id = prev_st.boss_id
            st0.hidden_boss_id = prev_st.hidden_boss_id
            st0.band_id = prev_st.band_id
            st0.banned_bonds = list(prev_st.banned_bonds)
            st0.active_bond_pool = list(prev_st.active_bond_pool)
            st0.squad_chess_ids = list(prev_st.squad_chess_ids)
            st0.player_uid = prev_st.player_uid
        self.attached_addr = cand.addr
        self._scan_backoff = 0.0
        self._scan_next_try = 0.0
        self.poll()
        st = self.dec.state
        ring_info = (
            f" sbuf=0x{cand.sbuf_addr:x} ring=0x{cand.ring_start:x}({cand.ring_size}B)"
            if cand.ring_start is not None and cand.ring_size > 0
            else ""
        )
        mode_tag = "[局中续接]" if cand.is_midmatch else ""
        self._log(
            f"★ [MEM]{mode_tag} 已锁定 MuMu 只读内存缓冲区 @ 0x{cand.addr:x} (PID={self.pid}){ring_info} | "
            f"{st.mode_id or 'midmatch'} {st.stage_id or '-'} 首领={self.mcat.boss_name(st.boss_id) if st.boss_id else '-'} "
            f"策略={self.mcat.band_name(st.band_id) if st.band_id else '-'} R{st.round_num} phase={st.phase}"
        )
        return True

    def _start_bg_attach(self, wait_live_sec: float = 0.8) -> None:
        now = time.time()
        with self._scan_lock:
            if self._scan_thread is not None and self._scan_thread.is_alive():
                return
            if now < self._scan_next_try:
                return
            self._last_attach_try = now

            def _worker() -> None:
                try:
                    pid = find_mumu_pid()
                    tailer = MuMuStreamTailer(pid=pid)
                    cand = tailer.attach(wait_live_sec=wait_live_sec)
                    if cand is None:
                        with self._scan_lock:
                            self._scan_backoff = min(60.0, 15.0 if self._scan_backoff <= 0 else self._scan_backoff * 2.0)
                            self._scan_next_try = time.time() + self._scan_backoff
                        return
                    dec = ProtocolDecoder(self.mcat, verbose=self.verbose)
                    with self._scan_lock:
                        self._pending_attach = (pid, tailer, cand, dec)
                        self._scan_backoff = 0.0
                        self._scan_next_try = 0.0
                except Exception as e:
                    self._log(f"[MEM] 后台定位跳过: {repr(e)[:120]}")
                    with self._scan_lock:
                        self._scan_backoff = min(60.0, 15.0 if self._scan_backoff <= 0 else self._scan_backoff * 2.0)
                        self._scan_next_try = time.time() + self._scan_backoff

            self._scan_thread = threading.Thread(target=_worker, name="mem-rescan", daemon=True)
            self._scan_thread.start()

    def ensure_attached(self, force: bool = False, wait_live_sec: float = 0.8) -> bool:
        """Attach (or asynchronously re-attach after lock drop) to the live MuMuNxDevice receive buffer.

        Never blocks the decision loop on a 20-30s full memory scan after lock drop:
        rescanning runs in a background daemon thread with backoff (up to 60s); live_agent takes no action meanwhile
        (LiveController.wait_mem: memory or nothing, no OCR fallback).
        """
        # Pick up completed background attach immediately
        pending = None
        with self._scan_lock:
            if self._pending_attach is not None:
                pending = self._pending_attach
                self._pending_attach = None
        if pending is not None:
            return self._apply_attach(*pending)

        if not force and self.tailer is not None and self.tailer.base_addr is not None:
            # Drain newly arrived packets/heartbeats BEFORE checking liveness (prevents false timeout after pauses or wraps)
            self.poll()
            if self.tailer.check_alive():
                return True
            self._log("[MEM] 检测到对局切换或连接断开，转为后台重扫（期间暂停操作，不改用视觉）...")
            self.tailer.base_addr = None
            self.attached_addr = None
            self._start_bg_attach(wait_live_sec=wait_live_sec)
            return False

        if not force:
            self._start_bg_attach(wait_live_sec=wait_live_sec)
            return False

        # force=True: synchronous attach (only for explicit initial setup)
        self._last_attach_try = time.time()
        try:
            pid = find_mumu_pid()
            tailer = MuMuStreamTailer(pid=pid)
            cand = tailer.attach(wait_live_sec=wait_live_sec)
            if cand is None:
                return False
            dec = ProtocolDecoder(self.mcat, verbose=self.verbose)
            return self._apply_attach(pid, tailer, cand, dec)
        except Exception as e:
            self._log(f"[MEM] 定位跳过: {repr(e)[:120]}")
            return False

    def poll(self) -> int:
        """Drain all newly arrived packets from MuMu memory (<1ms)."""
        if self.tailer is None or self.tailer.base_addr is None:
            return 0
        pkts = self.tailer.poll_packets()
        for _, cmd, pay in pkts:
            self.dec.feed(cmd, pay)
        return len(pkts)

    def wait_update(self, prev_fp: Tuple[Any, ...], timeout: float = 1.6, poll_s: float = 0.05) -> bool:
        """Poll until memory state fingerprint changes (confirms an action took effect)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.poll()
            if self.dec.state.state_fingerprint() != prev_fp:
                return True
            time.sleep(poll_s)
        return False

    def sync_match_info(self, g: Dict[str, Any], cat: Any, focus: Any) -> bool:
        """Populate match-level fields (boss, stage, band, banned/active bonds, focus plan) from 0x012c."""
        if not self.ensure_attached():
            return False
        st = self.dec.state
        if not st.stage_id or not st.boss_id:
            return False
        g["boss"] = st.boss_id
        if st.hidden_boss_id:
            g["hidden_boss"] = st.hidden_boss_id
        g["stage_guess"] = st.stage_id
        g["stage_seen"] = True
        if st.band_id:
            g["band_id"] = st.band_id
        if st.banned_bonds:
            g["disabled_bonds"] = list(st.banned_bonds)
            banned_set = set(st.banned_bonds)
            active_cores = [bid for bid, rec in cat.bonds.items() if rec.get("isCore") and bid not in banned_set]
            g["active_cores"] = active_cores
            fm, fs = focus.pick_main_and_second(g["boss"], active_cores, g["disabled_bonds"])
            if fm:
                g["focus"] = fm
            if fs:
                g["second"] = fs
        g["info_seen"] = True
        self._log(
            f"★ [MEM] 本局信息(0ms): 地图={st.stage_id} 首领={cat.name_of_boss(g['boss']) if hasattr(cat, 'name_of_boss') else self.mcat.boss_name(g['boss'])} "
            f"策略={self.mcat.band_name(st.band_id)} 主盟约={cat.name_of_bond(g.get('focus') or '')} "
            f"禁用={[cat.name_of_bond(b) for b in g.get('disabled_bonds', [])]}"
        )
        return True

    def sync_enemies(self, g: Dict[str, Any], rnd: int, bridge: Any, mode_id: str, wave_req_fn: Callable) -> bool:
        """Populate g['wave'] directly from 0x012e enemy keys (no magnifier tap or OCR)."""
        if not self.ensure_attached():
            return False
        st = self.dec.state
        if not st.next_enemies or st.round_num != rnd:
            return False
        names: List[str] = []
        for e in st.next_enemies:
            rec = self.mcat.enemies.get(e.enemy_key) or {}
            nm = (rec.get("name") or "").strip()
            if nm and nm not in names:
                names.append(nm)
        if not names:
            return False
        res = bridge.call(
            {
                "cmd": "wave",
                "mode": mode_id,
                "round": rnd,
                "stage": g.get("stage_guess"),
                "boss": g.get("boss"),
                "names": names,
                **wave_req_fn(g, rnd),
            }
        )
        if res.get("ok"):
            g["wave"] = {
                "round": rnd,
                "names": names,
                "pick": res["pick"],
                "match": res["match"],
                "hidden": res.get("hiddenBoss"),
            }
            self._log(
                f"★ [MEM] R{rnd} 敌人(0ms): {'、'.join(names)} | 模拟器同波次吻合 {res['match']:.0%}"
            )
            return True
        return False

    def sync_layers(self, g: Dict[str, Any]) -> bool:
        """Write exact layers for all 26 bonds directly from memory (no bond-bar scrolling)."""
        if not self.ensure_attached():
            return False
        layers = g.setdefault("layers", {})
        for bid, bs in self.dec.state.bonds.items():
            layers[bid] = int(bs.layers)
        return True

    def sync_pieces_and_items(
        self,
        g: Dict[str, Any],
        vis: Any,
        board_cell_xy: Callable[[int, int], Tuple[int, int]],
    ) -> bool:
        """Reconcile g['pieces'] and g['items'] with exact memory ground truth (units, golden merges, equips, cells)."""
        if not self.ensure_attached():
            return False
        st = self.dec.state
        old_pieces: List[Dict[str, Any]] = list(g.get("pieces", []))
        used_old: set[int] = set()

        def _match_old(u_uid: int, cid: str, on_board: bool, sim_rc: Optional[Tuple[int, int]]) -> Optional[Dict[str, Any]]:
            # 1. Exact wire UID match
            for idx, op in enumerate(old_pieces):
                if idx not in used_old and op.get("mem_uid") == u_uid:
                    used_old.add(idx)
                    return op
            # 2. Same board cell match
            if on_board and sim_rc is not None:
                for idx, op in enumerate(old_pieces):
                    if idx not in used_old and op.get("loc") == "board" and op.get("cell") and tuple(op["cell"][:2]) == sim_rc:
                        used_old.add(idx)
                        return op
            # 3. Same base chessId + loc match
            base = self.mcat.base_chess_id(cid)
            for idx, op in enumerate(old_pieces):
                if idx not in used_old and self.mcat.base_chess_id(op.get("id", "")) == base and (op.get("loc") == ("board" if on_board else "bench")):
                    used_old.add(idx)
                    return op
            return None

        # Assign bench slots deterministically for units whose wire pos is (-1, -1)
        new_pieces: List[Dict[str, Any]] = []
        used_bench_slots: set[int] = set()
        pending_bench: List[Tuple[Dict[str, Any], int]] = []

        for u in st.units:
            sim_rc = (u.pos[0] + 7, u.pos[1]) if (u.on_board and u.pos is not None) else None
            old = _match_old(u.uid, u.chess_id, u.on_board, sim_rc)
            if u.on_board and sim_rc is not None:
                d_str = _DIR_STR.get(u.facing, "RIGHT")
                nx, ny = board_cell_xy(sim_rc[0], sim_rc[1])
                real_xy = [nx, ny]
                if (
                    old
                    and old.get("cell")
                    and tuple(old["cell"][:2]) == sim_rc
                    and old.get("real_xy")
                    and abs(int(old["real_xy"][0]) - nx) <= 32
                    and abs(int(old["real_xy"][1]) - ny) <= 32
                ):
                    real_xy = list(old["real_xy"])
                bought = old.get("bought", st.round_num) if old else st.round_num
                p = old if old is not None else {}
                p.update(
                    {
                        "id": u.chess_id,
                        "mem_uid": u.uid,
                        "loc": "board",
                        "cell": [sim_rc[0], sim_rc[1], d_str],
                        "xy": [nx, ny],
                        "real_xy": real_xy,
                        "slot": None,
                        "item_ids": list(u.items),
                        "bought": bought,
                    }
                )
                new_pieces.append(p)
            else:
                # The bench slot comes from memory (protocol bench_index: 0 = rightmost, as BENCH_SLOTS); the slot a
                # screen read once gave is only a last resort for a record without one. xy is recomputed from the slot
                # every time so the boss-round camera shift (+54px) is applied.
                wire_slot = u.bench_slot if 0 <= u.bench_slot < len(BENCH_SLOTS) else None
                prev_slot = old.get("slot") if (old and old.get("loc") == "bench") else None
                bought = old.get("bought", st.round_num) if old else st.round_num
                p = old if old is not None else {}
                p.update(
                    {
                        "id": u.chess_id,
                        "mem_uid": u.uid,
                        "loc": "bench",
                        "cell": None,
                        "xy": None,
                        "real_xy": None,
                        "slot": wire_slot,
                        "item_ids": list(u.items),
                        "bought": bought,
                    }
                )
                if wire_slot is not None and wire_slot not in used_bench_slots:
                    used_bench_slots.add(wire_slot)
                    p["xy"] = list(vis.bench_xy(wire_slot))
                else:
                    pending_bench.append((p, prev_slot))
                new_pieces.append(p)

        for p, prev_slot in pending_bench:
            chosen = prev_slot if (prev_slot is not None and 0 <= prev_slot < len(BENCH_SLOTS) and prev_slot not in used_bench_slots) else next(
                (k for k in range(len(BENCH_SLOTS)) if k not in used_bench_slots), 0
            )
            used_bench_slots.add(chosen)
            p["slot"] = chosen
            p["xy"] = list(vis.bench_xy(chosen))
            self._log(f"[MEM] 备战区槽位内存里没有: {self.mcat.chess.get(p['id'], {}).get('name', p['id'])} 暂记 {chosen} 号位")

        g["pieces"] = new_pieces

        # Reconcile unequipped hand items + equipped records
        eq_items: List[Dict[str, Any]] = []
        for p in new_pieces:
            for iid in p.get("item_ids", []):
                eq_items.append({"id": iid, "name": self.mcat.item_name(iid), "on": p["id"]})
        free_items: List[Dict[str, Any]] = []
        for idx, it in enumerate(st.hand_items):
            slot = min(max(0, it.bag_slot), len(ITEM_ROW) - 1)
            free_items.append(
                {
                    "id": it.item_id,
                    "mem_uid": it.uid,
                    "name": it.name,
                    "xy": list(vis.item_xy(slot)),
                    "on": None,
                }
            )
        g["items"] = eq_items + free_items
        g["shop_level"] = st.shop_level
        g["cap_seen"] = st.deploy_cap
        g["dirty"] = False
        return True

    def read_match_result(
        self,
        dump_path: Optional[str] = None,
        vis_hint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Drain trailing packets at match settlement, judge win/lose from memory where conclusive,
        and record unhandled settlement frames so the settlement opcode can be decoded to 100% pure memory."""
        if self.tailer is not None and self.tailer.base_addr is not None:
            for _ in range(5):
                self.poll()
                if self.dec.state.recent_unknown or (self.dec.state.round_num > 0 and self.dec.state.lp == 0):
                    break
                time.sleep(0.06)
        st = self.dec.state
        rnd = int(st.round_num)
        lp = int(st.lp)
        win: Optional[bool] = None
        passed_rounds: Optional[int] = None
        source = "mem_inconclusive"
        if rnd > 0 and rnd < 14:
            win = False
            passed_rounds = max(0, rnd - 1)
            source = "mem_round"
        elif rnd >= 14 and lp == 0:
            win = False
            passed_rounds = rnd - 1
            source = "mem_lp0"

        rec = {
            "ts": round(time.time(), 3),
            "mode_id": st.mode_id,
            "stage_id": st.stage_id,
            "boss_id": st.boss_id,
            "hidden_boss_id": st.hidden_boss_id,
            "round_num": rnd,
            "phase": int(st.phase),
            "lp": lp,
            "start_lp": int(st.start_lp),
            "win": win,
            "passed_rounds": passed_rounds,
            "source": source,
            "unknown_cmds": {f"0x{k:04x}": v for k, v in st.unknown_cmds.items()},
            "recent_unknown": [
                {"cmd": f"0x{c:04x}", "len": len(p), "hex": p.hex()}
                for c, p in st.recent_unknown
            ],
            "vis_hint": vis_hint or {},
        }
        if dump_path:
            try:
                os.makedirs(os.path.dirname(dump_path), exist_ok=True)
                with open(dump_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception as e:
                self._log(f"[MEM] 写入结算包记录跳过: {repr(e)[:120]}")
        return rec

    def build_scr(self, vis: Any) -> Optional[Dict[str, Any]]:
        """Build exact GarrisonLive `scr` dict in <1ms from memory (replaces OCR read_prep_screen)."""
        if not self.ensure_attached():
            return None
        self.poll()
        st = self.dec.state
        if st.round_num <= 0:
            return None

        # Exact official shop slot count per level from config.json (Lv1=4, Lv2=5, Lv3=5, Lv4-6=6)
        max_idx = max((s.slot_idx for s in st.shop_slots), default=3)
        base_slots = _SLOTS_BY_LEVEL.get(st.shop_level, 6)
        n_slots = max(base_slots, min(6, max_idx + 1))
        upx = _UPX_BY_SLOTS.get(n_slots, 94)
        maxed = st.shop_level >= st.max_shop_level

        # Sync VisionEngine layout cache so buy_card() / upgrade_shop() click exact pixels
        cards_x = CARD_X_ALL[6 - n_slots :]
        vis.upx = upx
        vis.cards_x = list(cards_x)
        vis._last_up_info = (upx, maxed, st.upgrade_price)

        by_idx = {s.slot_idx: s for s in st.shop_slots}
        cards: List[Dict[str, Any]] = []
        # Left-to-right order: slot_idx = n_slots-1 down to 0 -> matches CARD_X_ALL[6 - n_slots :]
        for k in range(n_slots - 1, -1, -1):
            x = CARD_X_ALL[5 - k]
            sl = by_idx.get(k)
            if sl is None or sl.sold:
                cards.append({"x": x, "empty": True, "name": "", "cost": None, "op": False, "tier": 0, "labels": []})
            else:
                if sl.kind == "chess":
                    rec = self.mcat.chess.get(sl.str_id) or {}
                    nm = rec.get("name", sl.name)
                    tier = int(rec.get("tier", 1))
                    is_op = True
                else:
                    rec = self.mcat.items.get(sl.str_id) or {}
                    nm = rec.get("name", sl.name)
                    tier = int(rec.get("tier", 1))
                    is_op = False
                cards.append(
                    {
                        "x": x,
                        "empty": False,
                        "name": nm,
                        "cost": sl.price,
                        "op": is_op,
                        "tier": tier,
                        "labels": [],
                        "slot_idx": sl.slot_idx,
                        "mem_id": sl.str_id,
                    }
                )

        on_board = sum(1 for u in st.units if u.on_board)
        return {
            "gold": st.funds,
            "upx": upx,
            "up": st.upgrade_price,
            "maxed": maxed,
            "min_level": st.shop_level,
            "round": st.round_num,
            "lp": st.lp,
            "refresh_cost": 0 if st.free_refreshes > 0 else st.refresh_price,
            "free_refreshes": st.free_refreshes,
            "left": max(0, st.deploy_cap - on_board),
            "cards": cards,
            "frozen": st.shop_frozen,
            "mem_phase": st.phase,
            "mem_cmd_usable": st.command_usable,
        }
