"""GarrisonLive — Low-latency real-game AI controller for Arknights Stronghold Protocol.

Designed for livestream speed:
  - MuMu 12 IPC shared-memory capture (~5-12 ms) + native finger touch
  - Targeted ROI OCR with frame-diff cache (~50-90 ms per shop refresh)
  - Direct HTTP keep-alive to policy_server.py (~20 ms)
  - Persistent Node V3_1_1 layout bridge with SP_POS_MORE=1 (~80 ms)
  - Visual-change polling instead of blind time.sleep() (5-10x faster than baseline)
  - F8 hotkey & STOP file instant emergency abort

Usage:
  python live_agent.py check                      # Benchmark MuMu IPC, OCR, layout bridge & policy server
  python live_agent.py dry                        # Read current live screen and print AI decision (no clicks)
  python live_agent.py prep                       # Play ONE prep round live (shop + deploy + equip, no Ready)
  python live_agent.py play [--games 1]           # Full autonomous gameplay (press F8 anytime to stop)
  python live_agent.py shot [out.png]             # Save current MuMu screenshot
  python live_agent.py ocr [x1 y1 x2 y2]          # Run OCR on current MuMu screen or ROI
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from audit import DecisionAuditor
from hongxue_vision import HongxueVisionBridge
from mumu_io import FastDevice, STOP_FILE, StopGuard, StopRequested
from policy_bridge import (
    DEFAULT_FOCUS_FILE,
    DEFAULT_SP_REPO,
    K,
    KINDS,
    Catalog,
    FocusConfig,
    LayoutBridge,
    PolicyClient,
)
from unit_ledger import piece_pos, place, reconcile, relabel, unit_pos
from vision import (
    BENCH_SLOTS,
    ROUND_BOX,
    SLOTS_LEFT_BOX,
    CARD_CONFIRM_Y,
    CARD_Y,
    CELLS,
    FREEZE_BTN,
    GENERIC_BUTTONS,
    GOLD_BOX,
    ITEM_ROW,
    READY_BTN,
    REFRESH_BTN,
    SELL_ZONE,
    STRAT_GRID_X,
    STRAT_GRID_Y,
    UPGRADE_Y,
    VisionEngine,
)

LOG_DIR = os.path.join(HERE, "logs")
STATE_FILE = os.path.join(HERE, "live_state.json")
STRAT_CACHE_FILE = os.path.join(HERE, "strategy_cache.json")
ALERTS_FILE = os.path.join(HERE, "night_watch", "alerts.jsonl")  # stream_watchdog.py's format; wait_alert.py wakes Claude on a new line
MEM_ALERT_S = 60.0  # memory down this long: alert (the agent is paused all along)
BOSS_ROUND = 14
BOSS_PAN = 56.0  # leader rounds pan the camera 0.029 x 1920 px toward the boss (Hongxue boss projection; measured 51-60 by row)


def ts() -> str:
    return time.strftime("%H:%M:%S")


def log(*args: Any) -> None:
    line = f"[{ts()}] " + " ".join(str(a) for a in args)
    print(line, flush=True)
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, "live.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def save_debug(img: np.ndarray, tag: str) -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"{tag}_{int(time.time())}.png")
    cv2.imwrite(path, img)
    return path


class LiveController:
    """Orchestrates perception, RL policy decisions, layout planning, and fast touch execution."""

    def __init__(
        self,
        dev: FastDevice,
        vis: VisionEngine,
        bridge: LayoutBridge,
        catalog: Catalog,
        focus: FocusConfig,
        policy: PolicyClient,
        mode_id: str = "mode_single_18",
        allow_freeze: bool = False,
        equip_enabled: bool = True,
        rehearsal_normal: int = 6,  # the simulator's default (Match.botRehearsal)
        rehearsal_boss: int = 6,
        use_mem: bool = False,
    ):
        self.dev = dev
        self.vis = vis
        self.bridge = bridge
        self.cat = catalog
        vis.known_name = catalog.known_name
        self.focus = focus
        self.pol = policy
        self.mode_id = mode_id
        self.allow_freeze = allow_freeze
        self._card_names: Dict[int, Dict[str, Any]] = {}
        self.second: Any = None  # SecondLook, set by the play command
        self.equip_enabled = equip_enabled
        self.rehearsal_normal = rehearsal_normal
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "account_ops.json"), encoding="utf-8") as f:
                self.account_ops = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        except Exception:
            self.account_ops = None
        try:  # the skill each operator takes into the mode (the client's 调度手册)
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "account_skills.json"), encoding="utf-8") as f:
                self.account_skills = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        except Exception:
            self.account_skills = None
        self.rehearsal_boss = rehearsal_boss
        self._preview_cache: Dict[Tuple[int, str, str], List[float]] = {}
        self._hx_cell_centers: Dict[str, List[int]] = {}
        self._plan: Optional[Dict[str, Any]] = None
        self._solo = False  # this process itself opened 个人模拟 -> 独立模拟
        self._occ_before: Optional[set] = None  # occupied places before the last purchase
        self.hx: Optional[HongxueVisionBridge] = None
        try:
            hx = HongxueVisionBridge()
            if hx.available:
                hx.ping()
                self.hx = hx
        except Exception as e:
            log("HongxueBridge 不可用，回退基础视觉:", repr(e)[:120])
        self.audit = DecisionAuditor(enabled=True)
        self._ui_history: List[Dict[str, Any]] = []
        self._ui_telemetry_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_telemetry.json")
        # 12-09 (the user): who stands where comes from memory only; the screen is read for the interface only;
        # memory down -> pause and alert, never play on OCR. use_mem is kept for old command lines and ignored.
        self.mem: Any = None
        self._mem_down_since: Optional[float] = None
        self._mem_alerted = False
        if dev.backend == "pc_win32":
            raise SystemExit("[MEM] 只支持 MuMu：规则禁止读取官方 PC 端内存，而认人已不再用 OCR")
        try:
            from mem_state import MemStateSync

            self.mem = MemStateSync(log_fn=log)
            log("[MEM] 内存同步已启用：认人和位置只看内存，内存断开就暂停并告警（不退回 OCR）")
        except Exception as e:
            self.alert("mem_down", f"live_agent 内存同步初始化失败，没有启动: {repr(e)[:120]}")
            raise SystemExit(f"[MEM] 内存同步初始化失败，不启动（不退回 OCR）: {e!r}")

    # ---------------- Memory: the only source for who stands where (12-09) ----------------
    def alert(self, kind: str, msg: str) -> None:
        """One line in night_watch/alerts.jsonl, the format stream_watchdog.py writes (wait_alert.py wakes Claude on it)."""
        try:
            t = time.time()
            rec = {"id": int(t * 1000), "ts": time.strftime("%m-%d %H:%M:%S", time.localtime(t)), "kind": kind, "msg": msg}
            with open(ALERTS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def mem_live(self) -> bool:
        return self.mem is not None and self.mem.ensure_attached() and self.mem.ready

    def wait_mem(self, why: str, max_wait: float = 40.0) -> bool:
        """Memory or nothing: no action on a guess. Waits for the background re-attach (2-12 s after a drop, ~30 s at a
        match start); an outage longer than MEM_ALERT_S is written to the alert file once. False: still down, act not."""
        if self.mem_live():
            self._mem_back()
            return True
        if self._mem_down_since is None:
            self._mem_down_since = time.time()
            log(f"[MEM] 内存未连接（{why}）：暂停操作，等它重新锁定，不退回 OCR")
        t_end = time.time() + max_wait
        while time.time() < t_end:
            self.dev.stop.sleep(0.5)
            if self.mem_live():
                self._mem_back()
                return True
            if not self._mem_alerted and time.time() - self._mem_down_since > MEM_ALERT_S:
                self._mem_alerted = True
                self.alert("mem_down", f"live_agent 读不到 MuMu 内存已超过 {MEM_ALERT_S:.0f} 秒（{why}），已暂停操作，不会用 OCR 硬打")
                log(f"[MEM] 内存断开超过 {MEM_ALERT_S:.0f} 秒，已写告警，继续暂停")
        return False

    def _mem_back(self) -> None:
        if self._mem_down_since is not None:
            log(f"[MEM] 内存已恢复（断开 {time.time() - self._mem_down_since:.0f}s），继续操作")
        self._mem_down_since, self._mem_alerted = None, False

    def mem_unit(self, p: Dict[str, Any]) -> Any:
        """The memory unit of a piece (by its wire uid), None if memory has no such unit."""
        uid = p.get("mem_uid")
        if uid is None or self.mem is None:
            return None
        return next((u for u in self.mem.state.units if u.uid == uid), None)

    def mem_on_cell(self, p: Dict[str, Any], r: int, c: int) -> bool:
        """Does memory have this piece on board cell (r, c)? By uid; a piece without one by its operator."""
        def at(x: Any) -> bool:
            return bool(x.on_board and x.pos is not None and (x.pos[0] + 7, x.pos[1]) == (r, c))

        u = self.mem_unit(p)
        if u is not None:
            return at(u)
        base = self.cat.base_of(p["id"])
        return any(at(x) and self.cat.base_of(x.chess_id) == base for x in self.mem.state.units)

    def mem_wait_for(self, pred: Any, timeout: float = 1.8) -> bool:
        """Poll memory until pred() holds: the server echoes a move in 0.2-0.8 s."""
        t_end = time.time() + timeout
        while True:
            self.mem.poll()
            if pred():
                return True
            if time.time() >= t_end:
                return False
            self.dev.stop.sleep(0.05)

    def mem_units(self) -> List[Dict[str, Any]]:
        """Units as the screen scan would give them, but from memory: loc/row/col or slot, name, foot."""
        out = []
        for u in self.mem.state.units:
            nm = self.cat.name_of_op(u.chess_id)
            if u.on_board and u.pos is not None:
                r, c = u.pos[0] + 7, u.pos[1]
                out.append({"loc": "board", "row": r, "col": c, "name": nm, "foot": list(self.board_cell_xy(r, c))})
            elif 0 <= u.bench_slot < len(BENCH_SLOTS):
                out.append({"loc": "bench", "slot": u.bench_slot, "name": nm, "foot": list(self.vis.bench_xy(u.bench_slot))})
        return out

    # ---------------- State Persistence ----------------
    def new_state(
        self,
        boss: str,
        focus_main: Optional[str],
        focus_second: Optional[str],
        active_cores: List[str],
        disabled_bonds: List[str],
        band_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.vis.reset_camera()
        self.vis.reset_cache()
        self._preview_cache.clear()
        return {
            "boss": boss,
            "focus": focus_main,
            "second": focus_second,
            "active_cores": list(active_cores),
            "disabled_bonds": list(disabled_bonds),
            "band_id": band_id,
            "stage_guess": self.cat.stage_order[0],
            "stage_seen": False,
            "shop_level": 1,
            "start_lp": 20,
            "lp": 20,
            "cap_seen": 8,
            "round_done": 0,
            "pieces": [],
            "items": [],
            "layers": {},
            "history": [],
            "blocked": [],
            "tmp_blocked": [],
            "proto": {},
            "dirty": False,
        }

    def _emit_ui_telemetry(
        self,
        g: Dict[str, Any],
        scr: Optional[Dict[str, Any]],
        decision: Optional[Dict[str, Any]] = None,
        phase_label: str = "prep",
    ) -> None:
        try:
            if decision is not None:
                self._ui_history.append(decision)
                if len(self._ui_history) > 60:
                    self._ui_history = self._ui_history[-60:]
            pieces = g.get("pieces", [])
            board = [
                {
                    "name": self.cat.name_of_op(p["id"]),
                    "golden": self.cat.is_golden(p["id"]),
                    "cell": p.get("cell"),
                    "items": [self.cat.name_of_item(i) for i in p.get("item_ids", [])],
                }
                for p in pieces
                if p.get("loc") == "board"
            ]
            bench = [
                {
                    "name": self.cat.name_of_op(p["id"]),
                    "golden": self.cat.is_golden(p["id"]),
                    "slot": p.get("slot"),
                }
                for p in pieces
                if p.get("loc") != "board"
            ]
            bonds = sorted(
                [
                    {"id": bid, "name": self.cat.name_of_bond(bid), "layers": int(lv)}
                    for bid, lv in (g.get("layers") or {}).items()
                    if int(lv) > 0
                ],
                key=lambda x: -x["layers"],
            )
            cards = []
            if scr and scr.get("cards"):
                for c in scr["cards"]:
                    cards.append(
                        {
                            "empty": bool(c.get("empty")),
                            "name": c.get("name") or "",
                            "cost": c.get("cost"),
                            "op": bool(c.get("op")),
                            "tier": c.get("tier") or 0,
                        }
                    )
            payload = {
                "ts": ts(),
                "phase": phase_label,
                "round": (scr.get("round") if scr else None) or (g.get("round_done", 0) + 1),
                "lp": (scr.get("lp") if scr and scr.get("lp") is not None else g.get("lp")),
                "gold": scr.get("gold") if scr else None,
                "shop_level": g.get("shop_level", 1),
                "upgrade_cost": scr.get("up") if scr else None,
                "frozen": bool(scr.get("frozen")) if scr else False,
                "boss": self.cat.bosses.get(g.get("boss") or "", {}).get("name") or g.get("boss") or "",
                "stage": g.get("stage_guess") or "",
                "band": self.cat.bands.get(g.get("band_id") or "", {}).get("name") or g.get("band_id") or "",
                "focus": self.cat.name_of_bond(g.get("focus") or "") if g.get("focus") else "",
                "second": self.cat.name_of_bond(g.get("second") or "") if g.get("second") else "",
                "mem_on": bool(self.mem is not None and self.mem.ready),
                "cards": cards,
                "board": board,
                "bench": bench,
                "hand_items": [it.get("name") or self.cat.name_of_item(it["id"]) for it in g.get("items", []) if not it.get("on")],
                "bonds": bonds,
                "latest": self._ui_history[-1] if self._ui_history else None,
                "history": list(reversed(self._ui_history[-30:])),
                "pred": g.get("pred"),
            }
            tmp = self._ui_telemetry_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, self._ui_telemetry_path)
        except Exception:
            pass

    def save_state(self, g: Dict[str, Any]) -> None:
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def load_state(self) -> Optional[Dict[str, Any]]:
        if not os.path.isfile(STATE_FILE):
            return None
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                st = json.load(f)
            # Never load a previously finished match state into a brand-new game!
            if isinstance(st, dict) and st.get("result"):
                return None
            return st
        except Exception:
            return None

    # ---------------- Helpers ----------------
    def free_bench_slot_idx(self, g: Dict[str, Any]) -> Optional[int]:
        used = {p.get("slot") for p in g["pieces"] if p.get("loc") == "bench" and p.get("slot") is not None}
        for k in range(len(BENCH_SLOTS)):
            if k not in used:
                return k
        return None

    def free_bench_xy(self, g: Dict[str, Any]) -> Optional[Tuple[int, Tuple[int, int]]]:
        used = [p["xy"] for p in g["pieces"] if p.get("loc") == "bench" and p.get("xy")]
        for k in range(len(BENCH_SLOTS)):
            pt = self.vis.bench_xy(k)
            if not any(abs(pt[0] - u[0]) < 55 for u in used):
                return k, pt
        return None

    def merge_after_buy(self, g: Dict[str, Any], cid: str) -> bool:
        base = self.cat.base_of(cid)
        need = int(self.cat.chess.get(cid, {}).get("mergeCount", 3))
        copies = [p for p in g["pieces"] if self.cat.base_of(p["id"]) == base and not self.cat.is_golden(p["id"])]
        if len(copies) < need:
            return False
        golden = self.cat.golden_of.get(base)
        board_copies = [p for p in copies if p.get("loc") == "board" and p.get("cell")]
        keep = board_copies[0] if board_copies else copies[0]
        # When >=2 copies are on the board, the game may merge onto ANY of those board tiles —
        # mark dirty so arrange() immediately resyncs the golden unit's true cell before deploying or Suzuran!
        if len(board_copies) >= 2:
            g["dirty"] = True
        merged_items: List[str] = []
        for p in copies:
            merged_items.extend(p.get("item_ids", []))
            g["pieces"].remove(p)
        if golden:
            g["pieces"].append(
                {
                    "id": golden,
                    "loc": keep["loc"],
                    "xy": keep.get("xy"),
                    "real_xy": keep.get("real_xy") if len(board_copies) == 1 else None,
                    "slot": keep.get("slot"),
                    "cell": keep.get("cell"),
                    "merge_cells": [p["cell"] for p in board_copies] if len(board_copies) >= 2 else None,
                    "item_ids": merged_items[:2],
                    "bought": keep.get("bought", 0),
                }
            )
        return True

    def get_preview(self, g: Dict[str, Any], rnd: int) -> List[float]:
        key = (rnd, g.get("stage_guess") or "", g.get("boss") or "")
        if key not in self._preview_cache:
            try:
                res = self.bridge.call(
                    {
                        "cmd": "preview",
                        "mode": self.mode_id,
                        "round": rnd,
                        "stage": g.get("stage_guess"),
                        "boss": g.get("boss"),
                        **self.wave_req(g, rnd),
                    }
                )
                self._preview_cache[key] = res.get("preview") or [0.0] * 12
            except Exception:
                self._preview_cache[key] = [0.0] * 12
        return self._preview_cache[key]

    def allowed_cells_of_stage(self, g: Dict[str, Any]) -> List[Tuple[int, int]]:
        st = self.cat.stages.get(g.get("stage_guess") or "")
        if not st:
            return list(CELLS)
        allowed = {tuple(x) for x in st.get("melee", [])} | {tuple(x) for x in st.get("ranged", [])}
        bl = {tuple(map(int, k.split(","))) for k in g.get("blocked", [])}
        occ = {tuple(p["cell"][:2]) for p in g["pieces"] if p.get("loc") == "board" and p.get("cell")}
        return sorted((allowed - bl) | occ) if allowed else list(CELLS)

    def board_cell_xy(self, r: int, c: int) -> Tuple[int, int]:
        """Exact normal-view pixel for board cell (r, c): prefers Hongxue 3D homography projection."""
        pt = self._hx_cell_centers.get(f"{r},{c}")
        if pt and len(pt) >= 2:
            return int(pt[0]), int(pt[1])
        return self.vis.normal_xy(r, c)

    def sync_state_zero_lift(
        self,
        g: Dict[str, Any],
        img: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """12-50ms ZERO-LIFT single-frame board + bench sync using HongxueCompanion.Core!

        Never drags, lifts, or clicks any operator. Updates map ID, homography cell centers,
        exact real pixel coordinates, and resolves golden-merge cell shifts automatically.
        """
        if self.hx is None:
            return self._mem_scan(g) if self.mem is not None else None
        frame = img if img is not None else self.dev.shot()
        known_names = [self.cat.name_of_op(p["id"]) for p in g.get("pieces", [])]
        try:
            res = self.hx.scan_image(
                frame,
                known_names=known_names,
                android=(self.dev.backend != "pc_win32"),
                force=True,
            )
        except Exception as e:
            if verbose:
                log("红雪视觉扫描异常:", repr(e)[:120])
            return None
        if not res.get("ok") or not res.get("found"):
            return self._mem_scan(g, res) if self.mem is not None else res

        # 1. Zero-lift map identification & exact 3D homography cell centers
        if res.get("stageId"):
            if not g.get("stage_seen") or g.get("stage_guess") != res["stageId"]:
                g["stage_guess"] = res["stageId"]
                g["stage_seen"] = True
                if verbose:
                    log(f"★ 红雪单帧识图 ({res.get('ms', 0)}ms): {res['mapId']} ({res.get('mapName')}) -> {res['stageId']} | 镜头={res.get('camera')} 首领侧={res.get('bossSide')}")
        if res.get("cellCenters"):
            if not self.centers_fit_camera(res["cellCenters"]):
                # A leader frame read with the normal (unpanned) projection: its cells and units are half a cell off.
                return {"ok": True, "found": False, "rejected": "boss_pan"}
            self._hx_cell_centers = res["cellCenters"]
            self.follow_camera(res["cellCenters"])

        if self.mem is not None:
            return self._mem_scan(g, res)

        raw_units = res.get("units") or []
        mine = {tuple(t["cell"][:2]) for t in g.get("tokens", [])} - {tuple(p["cell"][:2]) for p in g.get("pieces", []) if p.get("loc") == "board" and p.get("cell")}
        if mine:  # a summon on the board is no operator
            raw_units = res["units"] = [u for u in raw_units if not (u["loc"] == "board" and (int(u["row"]), int(u["col"])) in mine)]
        if not raw_units:
            return res

        # 2. One unit per piece, one piece per unit; nothing is invented or dropped here (unit_ledger.py)
        pcs = g.setdefault("pieces", [])
        before = self._occ_before if any(p.get("new") for p in pcs) else None
        waiting = [{"id": "token", "token": True, "loc": "bench", "slot": k} for k in g.get("bench_tokens", [])]
        pairs, unknown, missing = reconcile(pcs + waiting, raw_units, self.cat.name_of_op, self.tier_of, before)
        pairs, missing = [(u, p) for u, p in pairs if not p.get("token")], [p for p in missing if not p.get("token")]
        for u, p in pairs:
            place(p, u, self.board_cell_xy)
        res["unknown"], res["missing"] = unknown, missing

        if verbose:
            b_str = [(self.cat.name_of_op(p["id"]), p["cell"][:2]) for p in pcs if p.get("loc") == "board" and p.get("cell")]
            h_str = [(self.cat.name_of_op(p["id"]), p.get("slot")) for p in pcs if p.get("loc") == "bench"]
            extra = f" | 未知{[unit_pos(u) for u in unknown]}" if unknown else ""
            extra += f" | 没看到{[self.cat.name_of_op(p['id']) for p in missing]}" if missing else ""
            log(f"★ 零抓起核对 ({res.get('ms', 0)}ms, 画面{len(raw_units)}人 账本{len(pcs)}人): 场上{b_str} | 备战区{h_str}{extra}")
        return res

    def _mem_scan(self, g: Dict[str, Any], res: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Memory mode: the screen scan only names the map and calibrates the camera; the units are memory's."""
        if not self.mem_live():
            return {"ok": False, "found": False, "mem_down": True}
        self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
        out = dict(res or {"ok": True})
        out.update(found=True, units=self.mem_units(), unknown=[], missing=[])
        return out

    def centers_hx_offset(self, centers: Dict[str, Any]) -> Optional[float]:
        """Median x offset of the scan's row 9/10 cell centres from the unpanned layout."""
        v = self.vis
        off = sorted(xy[0] - v.normal_xy(*map(int, k.split(",")))[0] + v.cam[0] for k, xy in centers.items() if k.split(",")[0] in ("9", "10"))
        return float(off[len(off) // 2]) if off else None

    def centers_fit_camera(self, centers: Dict[str, Any]) -> bool:
        """While a leader-round pan is in force, accept Hongxue cell centres only if they are panned the same way.

        Hongxue reads leader frames only on desert/snow maps; elsewhere it may fall back to the normal projection,
        whose centres would undo the pan (follow_camera -> 0) and send every lift half a cell to the left.
        """
        a, b = centers.get("9,3"), centers.get("9,9")
        if a and b and b[0] <= a[0]:
            return False  # boss-on-left projection is mirrored (Hongxue boss-relative columns): keys point at the wrong cells
        cx = float(self.vis.cam[0])
        if abs(cx) < 20:
            return True
        v = self.vis
        offs = [xy[0] - v.normal_xy(*map(int, k.split(",")))[0] + cx for k, xy in centers.items() if k.split(",")[0] in ("9", "10")]
        dx = self.centers_hx_offset(centers)
        return dx is None or (abs(dx - cx) <= 25 and all(abs(o - dx) <= 25 for o in offs))

    def boss_camera(self, img: Optional[np.ndarray], rnd: int) -> None:
        """Leader rounds pan the camera about 56 px toward the boss.

        Hongxue cannot read palace leader frames, and after a mid-match restart the phase-correlation reference is
        itself a panned frame (measures 0). The boss's health bar gives the direction; a measured shift is kept only
        when it points the same way and is plausible.
        """
        if rnd < BOSS_ROUND:
            return
        v = self.vis
        cx = float(v.cam[0])
        side = v.boss_bar_side(img)
        if side is None:
            if abs(cx) >= 20:
                return  # measured pan, no bar to contradict it
            side = 1  # boss not visible yet: the usual right-hand pan
        if 30 <= cx * side <= 90:
            return
        v.cam = [BOSS_PAN * side, 0.0]
        v.dcam = [BOSS_PAN * side * 0.48, 0.0]
        v.dcam_needs_fit = True
        self._hx_cell_centers = {}
        log(f"★ 首领回合 R{rnd} 镜头补偿 {BOSS_PAN * side:+.0f}px（首领血条在{'右' if side > 0 else '左'}侧，测得 {cx:+.0f}）")

    def follow_camera(self, centers: Dict[str, Any]) -> None:
        """The leader rounds move the camera about 60 px to the right. The scan's cell centres say how far, also after a restart."""
        v = self.vis
        off = sorted(xy[0] - v.normal_xy(*map(int, k.split(",")))[0] + v.cam[0] for k, xy in centers.items() if k.split(",")[0] in ("9", "10"))
        if not off:
            return
        dx = off[len(off) // 2]
        dx = float(dx) if abs(dx) > 20 else 0.0
        if abs(dx - v.cam[0]) > 6:
            v.cam = [dx, 0.0]
            v.dcam = [dx * 0.48, 0.0]
            v.dcam_needs_fit = dx != 0.0
            log(f"镜头平移 {dx:.0f}（按扫描的格子坐标）")

    # ---------------- What the model must know about this match ----------------
    def read_layers(self, g: Dict[str, Any], img: np.ndarray) -> None:
        if self.mem is not None:  # memory only (12-09): the bar is not read off the screen
            self.mem.sync_layers(g)
            return
        crop = img[145:204, 430:1500]
        last = getattr(self, "_bar_crop", None)
        if last is not None and float(cv2.absdiff(crop, last).mean()) < 1.2 and g.get("layers"):
            return
        self._bar_crop = crop.copy()
        bar = self.vis.read_covenant_bar(img, self.cat.resolve_bond)
        g["bar"] = [[nm, n, lit] for nm, n, lit in bar]
        self.book_layers(g, bar)

    def book_layers(self, g: Dict[str, Any], bar: List[Any]) -> None:
        lay = g.setdefault("layers", {})
        for nm, n, _lit in bar:
            bid = self.cat.resolve_bond(nm)
            if not bid or n is None:
                continue
            old = int(lay.get(bid, 0))
            # layers only grow; a jump of more than 150 at once is a misread
            if n >= old and n - old <= 150:
                lay[bid] = n

    def read_all_layers(self, g: Dict[str, Any]) -> None:
        """More than 7 covenants: the row is cut off on the right (an unlit 叙拉古 stands last). Drag it to its end, read, drag it back."""
        if self.mem is not None:
            self.mem.sync_layers(g)
            return
        self._bar_crop = None
        self.read_layers(g, self.settled_shot(1.5))
        if len(g.get("bar") or []) < 6:
            return
        seen = {self.cat.resolve_bond(b[0]) for b in g["bar"]}
        for x0, x1 in ((1300, 700), (640, 1300)):
            self.dev.touch_down(x0, 130, settle=0.04)
            self.drop_at(x0, 130, x1, 130)
            self.dev.stop.sleep(0.35)
            if x0 > x1:
                bar = self.vis.read_covenant_bar(self.dev.shot(), self.cat.resolve_bond)
                self.book_layers(g, bar)
                more = {self.cat.resolve_bond(b[0]) for b in bar} - seen - {None}
        if more:
            log(f"盟约栏右侧: {[(self.cat.name_of_bond(b), g['layers'].get(b)) for b in more]}")
        self.dismiss_inspect()

    def read_match_info(self, g: Dict[str, Any]) -> bool:
        """Magnifier left of the round counter: boss, special enemies, covenants on / off."""
        if self.mem is not None:  # memory only (12-09): no magnifier, no reading
            if self.mem.sync_match_info(g, self.cat, self.focus):
                return True
            log("[MEM] 内存里还没有本局信息（首领/禁用盟约），先用开局情报的，不开放大镜读字")
            return False
        self.dev.tap(510, 50, wait=0.5)
        ok, img = self.dev.wait_until(lambda im: bool(self.vis.find(self.vis.ocr(im, (0, 480, 700, 600)), "附加盟约")), timeout=3.0, poll=0.1)
        if ok:
            self.dev.stop.sleep(0.4)
            img = self.dev.shot()
            on, off = [], []
            for x, y, t in self.vis.ocr(img, (10, 180, 1340, 975), scale=1.3):
                bid = self.cat.bond_by_name.get(t.strip())
                if not bid:
                    continue
                sub = img[int(y) - 100 : int(y) - 60, max(0, int(x) - 40) : int(x) + 40]
                hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
                lit = float(cv2.inRange(hsv, (70, 130, 90), (95, 255, 255)).mean() / 255.0)
                (on if lit > 0.25 else off).append(bid)
            right = "".join(t for _, _, t in self.vis.ocr(img, (1390, 480, 1900, 800)))
            boss = self.cat.resolve_boss(right)
            fac = [k for k, n in self.cat.faction_names.items() if n and n.split("·")[-1] in right.replace("特训敌人", "")]
            if len(on) + len(off) >= 20:
                g["disabled_bonds"] = off
                g["active_cores"] = [b for b in on if self.cat.bonds[b]["isCore"]]
                g["info_seen"] = True
            if boss:
                g["boss"] = boss
            else:
                log(f"本局信息没读到首领: {right[:60]!r}")
            if fac:
                g["factions"] = fac
            log(f"★ 本局信息: 首领={self.cat.bosses.get(g.get('boss'), {}).get('name')} 特训={[self.cat.faction_names[k] for k in fac]} "
                f"亮{len(on)} 灰{[self.cat.name_of_bond(b) for b in off]}")
            self.audit._save_png(img, "match_info.png")
        self.dev.tap(1804, 66, wait=0.5)
        self.dev.wait_until(lambda im: self.vis.detect_phase(im)[0] == "prep", timeout=2.5, poll=0.1)
        return ok

    def read_enemies(self, g: Dict[str, Any], rnd: int) -> None:
        """Yellow magnifier: the names of this round's enemies -> the same wave in the simulator."""
        if (g.get("wave") or {}).get("round") == rnd:
            return
        if self.mem is not None:  # memory only (12-09)
            ok = self.mem.sync_enemies(g, rnd, self.bridge, self.mode_id, self.wave_req)
            t_end = time.time() + 1.5  # the round's state packet may still be on its way
            while not ok and time.time() < t_end:
                self.dev.stop.sleep(0.15)
                self.mem.poll()
                ok = self.mem.sync_enemies(g, rnd, self.bridge, self.mode_id, self.wave_req)
            if ok:
                self._preview_cache.clear()
            else:
                log(f"[MEM] R{rnd} 内存里没有本回合敌人，跳过（不开放大镜读字）")
            return
        import difflib

        self.dev.tap(1418, 50, wait=0.5)
        box = (1280, 170, 1760, 1010)
        ok, img = self.dev.wait_until(lambda im: self.enemy_panel(im, (1100, 90, 1780, 1020)), timeout=3.0, poll=0.1)
        names: List[str] = []
        raw: List[str] = []
        if ok:
            for page in range(4):
                self.dev.stop.sleep(0.35)
                img = self.dev.shot()
                new = 0
                for _x, _y, t in self.vis.ocr(img, box):
                    t = {"深池方阵战士": "深池方阵步兵"}.get(t.strip(), t.strip()).replace("冑", "胄")  # the client and the simulator name it differently
                    if t.startswith("假想敌") and t not in self.cat.enemy_names:
                        raw.append(t)  # these names differ in one character: no guessing
                        continue
                    hit = t if t in self.cat.enemy_names else next(iter(difflib.get_close_matches(t, self.cat.enemy_names, n=1, cutoff=0.8)), None)
                    if hit and len(t) <= 14 and hit not in names:
                        names.append(hit)
                        new += 1
                    elif not hit:
                        raw.append(t)
                self.audit._save_png(img, f"r{rnd:02d}_enemies{page}.png")
                if rnd < BOSS_ROUND and (not new or len(names) < 3):
                    break
                # more than fits (a leader's text alone fills the panel): scroll the list
                self.dev.touch_down(1500, 460, settle=0.05)
                self.dev.drag_path(1500, 460, 1500, 200, steps=10, interval=0.02)
                self.dev.stop.sleep(0.15)
                self.dev.touch_up()
        else:
            self.audit._save_png(img, f"r{rnd:02d}_enemies_fail.png")
        self.close_enemies()
        if not names:
            log(f"R{rnd} 没读到敌人名单")
            return
        res = self.bridge.call({"cmd": "wave", "mode": self.mode_id, "round": rnd, "stage": g.get("stage_guess"), "boss": g.get("boss"),
                                "names": names, **self.wave_req(g, rnd)})
        if res.get("ok"):
            g["wave"] = {"round": rnd, "names": names, "pick": res["pick"], "match": res["match"], "hidden": res.get("hiddenBoss")}
            self._preview_cache.clear()
            log(f"★ R{rnd} 敌人: {'、'.join(names)} | 模拟器同波次吻合 {res['match']:.0%}" + ("" if res["match"] == 1 else f"（模拟器: {'、'.join(res['names'])}）"))
        else:
            log("敌人匹配失败:", str(res.get("error"))[:160])

    def enemy_panel(self, img: np.ndarray, box: Tuple[int, int, int, int]) -> bool:
        """The panel is open: its heading is 敌人, in the leader rounds 领袖; scrolled down, only its dark frame and text are left."""
        rows = self.vis.ocr(img, box)
        if self.vis.find(rows, "敌人") or self.vis.find(rows, "领袖"):
            return True
        return self.vis.detect_phase(img)[0] != "prep" and sum(1 for x, _y, t in rows if x > 1280 and len(t) >= 10) >= 3

    def close_enemies(self) -> bool:
        """The enemy panel moves the camera and hides the shop: tap until the prep screen is really back."""
        for _ in range(6):
            self.vis.reset_cache()
            img = self.dev.shot()
            if self.enemy_panel(img, (1130, 100, 1780, 420)):
                self.dev.tap(1418, 50, wait=0.7)
                continue
            if self.vis.detect_phase(img)[0] == "prep":
                return True
            self.dev.stop.sleep(0.5)
        log("敌人面板没能关掉")
        return False

    @staticmethod
    def cell_req(p: Dict[str, Any]) -> List[Any]:
        r, c, d = (list(p["cell"]) + ["?"])[:3]
        return [r, c, d if d in ("UP", "DOWN", "LEFT", "RIGHT") else "RIGHT"]

    def wave_req(self, g: Dict[str, Any], rnd: int) -> Dict[str, Any]:
        w = g.get("wave") or {}
        req: Dict[str, Any] = {**({"skills": self.account_skills} if self.account_skills else {}), "factions": g.get("factions", []), "disabledBonds": g.get("disabled_bonds", []),
                               "bounties": [b["id"] for b in g.get("bounties", []) if b["from"] <= rnd <= b["to"]]}
        if w.get("round") == rnd and w.get("match", 0) >= 0.5:
            req["pick"] = w["pick"]
            if w.get("hidden"):
                req["hiddenBoss"] = w["hidden"]
        return req

    def tier_of(self, cid: str) -> int:
        return int(self.cat.chess.get(cid, {}).get("tier", 0) or 0)

    def exact_op(self, g: Dict[str, Any], nm: str) -> Optional[str]:
        """Operator id of a name read while lifting; None when the text does not settle it."""
        if not nm:
            return None
        n = self.cat.norm_text(nm)
        zh = "".join(ch for ch in n if "\u4e00" <= ch <= "\u9fff")
        for t in (n, zh):
            t = self.cat.OCR_OP_ALIASES.get(t, t)
            if t in self.cat.op_by_name:
                return self.cat.op_by_name[t]
        for cid, v in g.get("proto", {}).items():
            if v.get("name") and v["name"] == self.cat.resolve_proto_name(n):
                return cid
        if zh:
            # part of a name ('兰', '折'): only if a single operator we own contains it
            own = {self.cat.base_of(p["id"]): p["id"] for p in g["pieces"] if zh in self.cat.name_of_op(p["id"])}
            if len(own) == 1:
                return next(iter(own.values()))
            # 1-char OCR confusion on 2-char operator names (e.g. '乐罪' -> '斥罪'), never overriding a summon
            if len(zh) == 2 and not self.is_token(g, zh):
                own2 = {
                    self.cat.base_of(p["id"]): p["id"]
                    for p in g["pieces"]
                    if len(self.cat.name_of_op(p["id"])) == 2
                    and (zh[0] == self.cat.name_of_op(p["id"])[0] or zh[1] == self.cat.name_of_op(p["id"])[1])
                }
                if len(own2) == 1:
                    return next(iter(own2.values()))
        return None

    def note_mismatch(self, g: Dict[str, Any], p: Dict[str, Any], nm: str) -> None:
        """The name read by lifting wins over the ledger."""
        if self.mem is not None:  # memory decides who stands where; nothing read off the screen relabels a piece
            return
        cid = self.exact_op(g, nm)
        if cid is None or self.cat.base_of(cid) == self.cat.base_of(p["id"]):
            return
        old, pos = self.cat.name_of_op(p["id"]), piece_pos(p)
        how = relabel(g["pieces"], p, cid, self.cat.base_of)
        g["relabelled"] = True
        log(f"★ 账本更正 {pos}: {old} -> {self.cat.name_of_op(cid)} ({'互换位置' if how == 'swap' else '补入账本'})")

    def elite_on_panel(self, img: np.ndarray, cid: str) -> Optional[bool]:
        """Elite (True) or normal (False) by the level on the detail panel; None when the number fits neither."""
        if self.cat.base_of(cid) not in self.cat.golden_of:
            return None
        normal, elite = {1: (55, 50), 2: (60, 55)}.get(self.tier_of(cid), (1, 60))
        lv = self.vis.read_panel_level(img)
        return True if lv == elite else False if lv == normal else None

    def note_level(self, g: Dict[str, Any], p: Dict[str, Any], img: np.ndarray) -> None:
        """A merge the ledger did not see (third copy as a gift): the level on the panel tells."""
        e = self.elite_on_panel(img, p["id"])
        if e is None or e == self.cat.is_golden(p["id"]):
            return
        base = self.cat.base_of(p["id"])
        p["id"] = self.cat.golden_of[base] if e else base
        g["relabelled"] = True
        log(f"★ 账本更正 {self.cat.name_of_op(base)}: 面板等级说明是{'精锐' if e else '普通'}")

    def read_by_lift(self, g: Dict[str, Any], loc: str, xy: Any, p: Optional[Dict[str, Any]] = None) -> Tuple[str, Optional[str]]:
        dy = 130 if loc == "board" else 200
        x, y = int(xy[0]), int(xy[1])
        img = self.lift(x, y, dy=dy)
        nm = self.vis.read_drag_name(img) if self.vis.is_holding_unit(img) else ""
        cid = self.exact_op(g, nm)
        if cid is not None:
            if p is not None and self.cat.base_of(cid) == self.cat.base_of(p["id"]):
                self.note_level(g, p, img)
            elif p is None and self.elite_on_panel(img, cid):
                cid = self.cat.golden_of[self.cat.base_of(cid)]
        self.put_back(x, y, dy=dy)
        return nm, cid

    def glowing(self, units: List[Tuple[Any, Any]], frames: int = 8, gap: float = 0.2) -> List[Any]:
        """Elite units send a warm pulse up behind them every 1-2 s. Candidates only: the level on the panel decides."""
        warm = []
        for k in range(frames):
            if k:
                self.dev.stop.sleep(gap)
            f = cv2.GaussianBlur(self.dev.shot().astype(np.float32), (0, 0), 9)
            warm.append(f[:, :, 2] - f[:, :, 0])
        r = np.max(warm, axis=0) - np.min(warm, axis=0)
        out = []
        for p, xy in units:
            x, y = int(xy[0]), int(xy[1])
            box = r[max(0, y - 130) : y, max(0, x - 50) : x + 50]
            if box.size and float(np.median(box)) > 4.5:
                out.append(p)
        return out

    def find_elites(self, g: Dict[str, Any]) -> None:
        """Once per round: a normal piece that glows is lifted and its level read."""
        if self.mem is not None:  # elite or not is in memory (the chess id); nothing is lifted
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            return
        units = [(p, p.get("real_xy") or p.get("xy")) for p in g["pieces"]
                 if not self.cat.is_golden(p["id"]) and self.cat.base_of(p["id"]) in self.cat.golden_of]
        for p in self.glowing([u for u in units if u[1]]):
            if p.get("lv_ok") or p not in g["pieces"]:
                continue
            self.read_by_lift(g, p.get("loc", "bench"), p.get("real_xy") or p.get("xy"), p)
            p["lv_ok"] = True  # normal by its level: its clothes move, do not lift it again every round

    def book_gifts(self, g: Dict[str, Any]) -> None:
        """After an action: a unit on the bench that the ledger does not know was a gift (玩偶, 获得时). The model must see it."""
        if self.mem is not None:  # gifts are units in memory like any other
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            return
        self.settled_shot(1.5)
        res = self.sync_state_zero_lift(g, verbose=False)
        if not res:
            return
        gone = sorted(p["id"] + str(piece_pos(p)) for p in res.get("missing") or [])
        fresh = gone != getattr(self, "_gone", []) and bool(gone)  # a unit the scan never sees is looked for once, not after every action
        self._gone = gone
        if fresh or any(u["loc"] == "bench" for u in res.get("unknown") or []):
            self.settle_ledger(g)

    def settle_ledger(self, g: Dict[str, Any]) -> None:
        """Scan, then lift only what the scan could not explain, so the ledger equals the screen."""
        if self.mem is not None:  # the ledger equals memory; nothing is lifted or read
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            self.save_state(g)
            return
        res = self.sync_state_zero_lift(g, verbose=True)
        if not res or not res.get("found") or "unknown" not in res:
            return
        if not res["unknown"] and not res["missing"]:
            return
        # an animation may hide or double a unit: believe only what a second look confirms
        self.dev.stop.sleep(0.45)
        res = self.sync_state_zero_lift(g, verbose=False)
        if not res or "unknown" not in res:
            return
        missing = list(res["missing"])
        for u in res["unknown"]:
            nm, cid = self.read_by_lift(g, u["loc"], u["foot"])
            if cid is None:
                if u["loc"] == "bench" and self.is_token(g, nm):
                    self.bench_token(g, int(u["slot"]), True)
                log(f"未知单位 {unit_pos(u)} 读到={nm or '空'}，暂不入账")
                continue
            p = next((q for q in missing if self.cat.base_of(q["id"]) == self.cat.base_of(cid)), None)
            if p is not None:
                missing.remove(p)
            else:
                p = {"id": cid, "item_ids": [], "bought": 0}
                g["pieces"].append(p)
            place(p, u, self.board_cell_xy)
            log(f"★ 认出 {self.cat.name_of_op(cid)} @{unit_pos(u)}")
        if missing:
            left = self.vis.numrec(self.dev.shot(), SLOTS_LEFT_BOX)
            on_board = sum(1 for p in g["pieces"] if p.get("loc") == "board")
            board_ok = left is not None and on_board == int(g.get("cap_seen", 8)) - left % 10
            for p in missing:
                # did it merge into another copy of the same operator?
                base = self.cat.base_of(p["id"])
                mates = [q for q in g["pieces"] if q not in missing and self.cat.base_of(q["id"]) == base]
                for q in mates:
                    xy = q.get("real_xy") or q.get("xy")
                    if xy and not self.cat.is_golden(p["id"]) and not self.cat.is_golden(q["id"]):
                        self.read_by_lift(g, q.get("loc", "bench"), xy, q)
                        if self.cat.is_golden(q["id"]):
                            q["item_ids"] = (q.get("item_ids", []) + p.get("item_ids", []))[:2]
                            p["merged"] = True
                            break
                if p.pop("merged", False):
                    g["pieces"].remove(p)
                    log(f"★ 账本移除 {self.cat.name_of_op(p['id'])}（已并入精锐）")
                    continue
                if p.get("loc") == "board" and board_ok:
                    continue  # the game's own counter agrees with the ledger: the scan just cannot see it
                xy = p.get("real_xy") or p.get("xy")
                nm, cid = self.read_by_lift(g, p.get("loc", "bench"), xy) if xy else ("", None)
                if cid is not None and self.cat.base_of(cid) == self.cat.base_of(p["id"]):
                    continue
                if p in g["pieces"]:
                    g["pieces"].remove(p)
                log(f"★ 账本移除 {self.cat.name_of_op(p['id'])}（画面上没有，原位读到={nm or '空'}）")
        self.save_state(g)

    # ---------------- Fast Economy Actions ----------------
    def buy_card(self, card: Dict[str, Any], g0: Optional[int], is_item: bool = False) -> Tuple[bool, np.ndarray, np.ndarray]:
        """High-speed 2-tap card purchase with visual-change polling (~250-350ms)."""
        x = int(card["x"])
        cost = card.get("cost")
        slot_box = (max(0, x - 90), 820, min(1920, x + 90), 1040)
        before = self.dev.shot()
        # Hard affordability guard: never tap or falsely confirm a priced card when gold < cost!
        if cost and g0 is not None and int(g0) < int(cost):
            return False, before, before

        # Tap 1: select card -> brief wait for confirm button to appear
        was_dark = self.vis.is_slot_dark_empty(before, x)
        self.dev.tap(x, CARD_Y, wait=0.17)
        # Tap 2: confirm purchase
        self.dev.tap(x, CARD_CONFIRM_Y, wait=0.0)

        # Poll for exact gold drop (want_g-1 <= g1 <= want_g rejects both mid-roll and bogus-g0 sparkle buys!)
        if cost and g0 is not None:
            want_g = max(0, int(g0) - int(cost))
            def purchased(im: np.ndarray) -> bool:
                g1 = self.vis.read_gold(im)
                if g1 is not None and (want_g - 1) <= g1 <= want_g:
                    return True
                if not was_dark and self.vis.is_slot_dark_empty(im, x):
                    return True
                return False
        else:
            # 0-cost promotion reward (TakeOffer): wait until reward slot empties or overlay closes cleanly!
            def purchased(im: np.ndarray) -> bool:
                if not was_dark and self.vis.is_slot_dark_empty(im, x):
                    return True
                # Check if overall shop strip transitioned back from 3-card offer to priced shop
                diff = float(
                    cv2.absdiff(
                        im[820:1035, 240:1620],
                        before[820:1035, 240:1620],
                    ).mean()
                )
                return diff > 24.0

        ok, after = self.dev.wait_until(purchased, timeout=1.60 if not cost else 1.45, poll=0.04)
        if not ok:
            self.dev.stop.sleep(0.12)
            after = self.dev.shot()
            g1 = self.vis.read_gold(after)
            slot_gone = (not was_dark) and self.vis.is_slot_dark_empty(after, x)
            if not slot_gone and cost and g0 is not None and (g1 is None or g1 >= g0):
                self.dev.tap(960, 600, wait=0.08)
                self.vis.reset_cache()
                return False, before, after

        # If gold counter is still rolling down to g0 - cost, wait briefly so next step reads settled gold!
        if cost and g0 is not None:
            want_g = max(0, int(g0) - int(cost))
            g1 = self.vis.read_gold(after)
            if g1 is not None and g1 > want_g:
                self.dev.wait_until(lambda im: (self.vis.read_gold(im) or 0) <= want_g, timeout=0.45, poll=0.04)
                after = self.dev.shot()

        # Settle longer after 0-cost TakeOffer so promotion reward popup fully closes before next read!
        if not cost:
            self.dev.stop.sleep(0.45)
            after = self.dev.shot()
        elif not is_item:
            self.dev.stop.sleep(0.10)
            after = self.dev.shot()
        self.vis.reset_cache()
        return True, before, after

    def sell_at(
        self,
        x: int,
        y: int,
        g: Optional[Dict[str, Any]] = None,
        p: Optional[Dict[str, Any]] = None,
        dy: int = 160,
    ) -> bool:
        """Fast drag to bottom-right sell zone with gold/memory verification (~450ms)."""
        before = self.dev.shot()
        g0 = self.vis.read_gold(before)
        mem_fp0 = self.mem.state.state_fingerprint() if (self.mem is not None and self.mem.ready) else None
        img = self.lift(x, y, dy=dy)
        if g is not None and p is not None:
            ok, nm = self.name_matches(img, p["id"], g)
            if not ok:
                self.put_back(x, y, dy=dy)
                log(f"出售取消: 读到={nm or '空'} 期望={self.cat.name_of_op(p['id'])} @{(x, y)}")
                self.note_mismatch(g, p, nm)
                return False
        try:
            self.dev.drag_path(x, y - dy, SELL_ZONE[0], SELL_ZONE[1], steps=8, interval=0.012)
            self.dev.stop.sleep(0.08)
        finally:
            self.dev.touch_up()

        def sold(im: np.ndarray) -> bool:
            if self.mem is not None and self.mem.ready and mem_fp0 is not None:
                self.mem.poll()
                if self.mem.state.state_fingerprint() != mem_fp0:
                    return True
            g1 = self.vis.read_gold(im)
            return g0 is not None and g1 is not None and g1 > g0

        ok, _ = self.dev.wait_until(sold, timeout=1.05, poll=0.035)
        self.vis.reset_cache()
        return ok

    def refresh_shop(self, scr: Dict[str, Any]) -> bool:
        """Shop refresh with memory + visual polling (waits for high-latency server RTT instead of double-tapping)."""
        before = self.dev.shot()
        shop_box = (200, 810, 1680, 1045)
        x0, y0, x1, y1 = shop_box
        before_roi = before[y0:y1, x0:x1]
        mem_fp0 = self.mem.state.state_fingerprint() if (self.mem is not None and self.mem.ready) else None

        def _refreshed(im: np.ndarray) -> bool:
            if self.mem is not None and self.mem.ready and mem_fp0 is not None:
                self.mem.poll()
                if self.mem.state.state_fingerprint() != mem_fp0:
                    return True
            return float(cv2.absdiff(im[y0:y1, x0:x1], before_roi).mean()) > 7.0

        # Wait up to 1.4s on first tap (handles 200-800ms network RTT without accidental double-refresh!)
        for attempt in range(2):
            self.dev.tap(REFRESH_BTN[0], REFRESH_BTN[1], wait=0.0)
            changed, _ = self.dev.wait_until(_refreshed, timeout=1.40 if attempt == 0 else 1.00, poll=0.03)
            if changed:
                self.dev.wait_roi_stable(shop_box, thresh=3.0, stable_ms=65, timeout=0.35, poll=0.025)
                self.vis.reset_cache()
                return True
            self.dev.stop.sleep(0.10)
        self.vis.reset_cache()
        return False

    def upgrade_shop(self, scr: Dict[str, Any], g: Dict[str, Any]) -> bool:
        """Fast 2-tap shop upgrade (Terminal theme UPGRADE_Y=920, rl_live.py verified) with visual polling."""
        ux = int(scr.get("upx", self.vis.upx))
        g0, up0 = scr.get("gold"), scr.get("up")
        before = self.dev.shot()
        self.dev.tap(ux, UPGRADE_Y, wait=0.28)
        self.dev.tap(ux, UPGRADE_Y, wait=0.0)

        def upgraded(im: np.ndarray) -> bool:
            g1 = self.vis.read_gold(im)
            if g0 is not None and g1 is not None and g1 < g0:
                return True
            diff = float(cv2.absdiff(im[780:1010, 0:680], before[780:1010, 0:680]).mean())
            return diff > 12.0

        ok, after = self.dev.wait_until(upgraded, timeout=1.35, poll=0.035)
        self.vis.reset_cache()
        if not ok:
            self.dev.tap(960, 600, wait=0.08)
            return False
        self.dev.stop.sleep(0.12)
        after = self.dev.shot()
        upx1, maxed, up1 = self.vis.read_upgrade_area(after, force=True)
        g1 = self.vis.read_gold(after)
        confirmed = (
            maxed
            or upx1 < ux - 100
            or (g0 is not None and g1 is not None and g1 < g0)
            or (up0 is not None and up1 is not None and up1 != up0)
        )
        if confirmed:
            min_lv = 6 if maxed else max(1, min(3, len(self.vis.cards_x) - 3))
            g["shop_level"] = min(6, max(int(g.get("shop_level", 1)) + 1, min_lv))
        return confirmed

    def freeze_shop(self) -> bool:
        if not self.allow_freeze:
            return False
        self.dev.tap(FREEZE_BTN[0], FREEZE_BTN[1], wait=0.14)
        self.vis.reset_cache()
        return True

    def execute_economy_action(
        self,
        g: Dict[str, Any],
        action: List[int],
        meta: Dict[str, Any],
        scr: Dict[str, Any],
        st: Dict[str, Any],
    ) -> bool:
        kind, idx = action[0], action[1]
        rnd = meta["round"]

        if kind == K["Refresh"]:
            ok = self.refresh_shop(scr)
            if not ok:
                log("刷新未生效")
                return False
            st["refreshes"] += 1
            st["froze"] = False
            return True

        if kind == K["Upgrade"]:
            return self.upgrade_shop(scr, g)

        if kind == K["Freeze"]:
            ok = self.freeze_shop()
            st["froze"] = ok
            if not ok:
                st["ban_freeze"] = True
            return True

        if kind == K["BuyItem"]:
            if idx >= len(meta["item_map"]):
                return False
            entry = meta["item_map"][idx]
            ok, _, _ = self.buy_card(entry["card"], scr.get("gold"), is_item=True)
            if ok and entry["iid"]:
                g.setdefault("items", []).append({"id": entry["iid"], "name": entry["card"]["name"], "on": None})
            return ok

        if kind == K["Buy"] or kind == K["TakeOffer"]:
            src = meta["shop_map"] if kind == K["Buy"] else meta["offer_map"]
            if idx >= len(src):
                return False
            entry = src[idx]
            card = entry["card"]
            cid = entry["cid"]
            ok, before, after = self.buy_card(card, scr.get("gold"), is_item=False)
            if not ok:
                return False
            if cid:
                self._occ_before = {piece_pos(p) for p in g["pieces"]}
                known = [tuple(p["xy"]) for p in g["pieces"] if p.get("loc") == "bench" and p.get("xy")]
                raw_xy = self.vis.bench_diff(before, after, known)
                used_slots = {p.get("slot") for p in g["pieces"] if p.get("loc") == "bench" and p.get("slot") is not None}
                slot = None
                if raw_xy is not None:
                    # Snap detected bench diff to nearest unoccupied canonical bench slot
                    cands = [
                        (abs(raw_xy[0] - self.vis.bench_xy(k)[0]), k)
                        for k in range(len(BENCH_SLOTS))
                        if k not in used_slots
                    ]
                    if cands and min(cands)[0] < 70:
                        slot = min(cands)[1]
                if slot is None:
                    slot = self.free_bench_slot_idx(g)
                xy = self.vis.bench_xy(slot) if slot is not None else raw_xy
                g["pieces"].append(
                    {
                        "id": cid,
                        "loc": "bench",
                        "xy": list(xy) if xy else None,
                        "slot": slot,
                        "cell": None,
                        "item_ids": [],
                        "bought": rnd,
                        "new": True,
                    }
                )
                if self.merge_after_buy(g, cid):
                    log("★ 合成精锐:", self.cat.name_of_op(cid))
            st["buys"] += 1
            return True

        if kind == K["Sell"]:
            if idx >= len(meta["pieces"]):
                return False
            p = meta["pieces"][idx]
            xy = p.get("xy")
            if not xy and p.get("cell"):
                xy = list(self.vis.normal_xy(p["cell"][0], p["cell"][1]))
            if not xy:
                return False
            ok = self.sell_at(int(xy[0]), int(xy[1]), g, p)
            if ok and p in g["pieces"]:
                g["pieces"].remove(p)
            return ok

        return True

    # ---------------- Fast Board Deployment & Facing (rl_live.py skeleton + MuMu IPC) ----------------
    def dismiss_inspect(self, img: Optional[np.ndarray] = None) -> bool:
        """Dismiss any accidentally opened operator Inspect Diamond so subsequent drags never get stolen."""
        cur = img if img is not None else self.dev.shot()
        if self.vis.is_inspect_open(cur):
            self.dev.tap(1580, 220, wait=0.18)
            return True
        return False

    def lift(self, x: int, y: int, dy: int = 200) -> np.ndarray:
        """Pick up an operator with crisp drag velocity (never triggers tap/Inspect Diamond)."""
        self.dismiss_inspect()
        for attempt in range(2):
            self.dev.touch_down(x, y, settle=0.04)
            self.dev.drag_path(x, y, x, y - dy, steps=7, interval=0.012)
            ok, img = self.dev.wait_until(self.vis.is_holding_unit, timeout=0.45, poll=0.03)
            if ok:
                # Brief settle so left detail panel text is fully faded in before OCR
                self.dev.stop.sleep(0.10)
                return self.dev.shot()
            # Failed to enter drag view: release IMMEDIATELY (do NOT drag back onto (x, y)!)
            self.dev.touch_up()
            self.dev.stop.sleep(0.14)
            img = self.dev.shot()
            if self.vis.is_inspect_open(img):
                # Inspect Diamond stole the touch -> dismiss it cleanly and retry once!
                self.dev.tap(1580, 220, wait=0.18)
                if attempt == 0:
                    continue
            return img
        return self.dev.shot()

    def put_back(self, x: int, y: int, dy: int = 180) -> None:
        # Only drag back if we are genuinely holding a unit; otherwise release & dismiss any inspect panel!
        cur = self.dev.shot()
        if not self.vis.is_holding_unit(cur):
            self.dev.touch_up()
            self.dev.stop.sleep(0.12)
            self.dismiss_inspect()
            return
        self.dev.drag_path(x, y - dy, x, y, steps=6, interval=0.012)
        self.dev.stop.sleep(0.04)
        self.dev.touch_up()
        self.dev.stop.sleep(0.22)
        img = self.dev.shot()
        if self.vis.in_facing_mode(img, (x, y)):
            hit = self.vis.find(self.vis.ocr(img, (260, 80, 1680, 820), scale=0.6), "点击取消")
            if hit:
                self.dev.tap(hit[0], hit[1], wait=0.20)
        else:
            self.dismiss_inspect(img)

    def name_matches(self, img: np.ndarray, cid: str, g: Dict[str, Any]) -> Tuple[bool, str]:
        if not self.vis.is_holding_unit(img):
            return False, ""
        if self.mem is not None:
            # Memory put this piece at this slot / cell (protocol bench_index, board pos): the finger holds a unit, and
            # that is the check. No name is read (12-09: 乌尔比安 -> 马尔, 夕 -> 月 cost two games); the action is
            # verified in memory afterwards.
            return True, self.cat.name_of_op(cid)
        nm = self.vis.read_drag_name(img)
        if not nm:
            return False, ""
        nm_norm = self.cat.norm_text(nm)
        want = self.cat.name_of_op(cid)
        if cid in g.get("proto", {}):
            pn = self.cat.resolve_proto_name(nm_norm)
            return pn == g["proto"][cid]["name"], nm
        if nm_norm in self.cat.op_by_name:
            return self.cat.base_of(self.cat.op_by_name[nm_norm]) == self.cat.base_of(cid), nm
        rid = self.cat.resolve_operator(nm_norm, g)
        if rid and self.cat.base_of(rid) == self.cat.base_of(cid):
            return True, nm
        if nm_norm in want or want in nm_norm:
            return True, nm
        zh = "".join(ch for ch in nm_norm if "\u4e00" <= ch <= "\u9fff")
        if zh and (zh in want or want in zh):
            return True, nm
        # Tolerate 1-char OCR confusion on 2-character Chinese names (e.g. 同夜 -> 伺夜)
        if len(zh) == len(want) == 2 and (zh[0] == want[0] or zh[1] == want[1]):
            return True, nm
        # Tolerate 1-char Traditional/OCR variant on 3+ char names (e.g. 奧斯塔 -> 奥斯塔)
        if len(zh) >= 3 and len(want) >= 3:
            if difflib.SequenceMatcher(None, zh, want).ratio() >= 0.65:
                return True, nm
        # Tolerate partial 2-char OCR truncation + 1-char confusion on 3+ char names (e.g. 马尔/物尔 -> 乌尔比安)
        # ONLY when OCR did not resolve to any other operator AND `want` is the unique owned operator sharing a char!
        if rid is None and len(zh) == 2 and len(want) >= 3 and any(ch in want for ch in zh):
            other_names = {
                self.cat.name_of_op(q["id"])
                for q in g.get("pieces", [])
                if self.cat.base_of(q["id"]) != self.cat.base_of(cid)
            }
            if not any(any(ch in onm for ch in zh) for onm in other_names):
                return True, nm
        return False, nm

    def tile_open(self, g: Dict[str, Any], img: np.ndarray, r: int, c: int, held: Optional[Dict[str, Any]] = None) -> bool:
        """May the held unit be dropped on the centre of (r, c)? The green fades in late and units in front hide it."""
        xy = self.vis.drag_xy(r, c)
        if self.vis.greenish(img, xy):
            return True
        ok, _ = self.dev.wait_until(lambda im: self.vis.greenish(im, xy), timeout=0.45, poll=0.04)
        if ok:
            return True
        st = self.cat.stages.get(g.get("stage_guess") or "", {})
        cells = {tuple(x) for x in st.get("melee", [])} | {tuple(x) for x in st.get("ranged", [])}
        taken = {tuple(q["cell"][:2]) for q in g["pieces"] if q is not held and q.get("loc") == "board" and q.get("cell")}
        # free on the map and in the ledger: drop it, the check after the drop decides (a refused unit flies back)
        return bool(g.get("stage_seen")) and (r, c) in cells and (r, c) not in taken and not self.vis.dcam_needs_fit

    def wait_facing(self, tx: int, ty: int) -> bool:
        ok, img = self.dev.wait_until(lambda im: self.vis.in_facing_mode(im, (tx, ty)), timeout=1.3, poll=0.03)
        if ok:
            return True
        # the finger is up and the shop is still hidden: the game waits for a direction although the text was not read
        # (green tiles and the sell box stay visible while it waits, so is_holding_unit cannot tell)
        return not self.vis.find(self.vis.ocr(self.dev.shot(), (1690, 620, 1900, 740)), "刷新")

    def set_dir(self, tx: int, ty: int, d: str) -> bool:
        """Reliable facing swipe with exit polling (~280-380ms)."""
        vx, vy = {"RIGHT": (1, 0), "LEFT": (-1, 0), "UP": (0, -1), "DOWN": (0, 1)}.get(d, (1, 0))
        for k in range(3):
            dist = 260 + 60 * k
            ex = max(20, min(1900, tx + vx * dist))
            ey = max(20, min(1060, ty + vy * dist))
            try:
                self.dev.touch_down(tx, ty, settle=0.04)
                self.dev.drag_path(tx, ty, ex, ey, steps=8, interval=0.012)
                self.dev.stop.sleep(0.08)
            finally:
                self.dev.touch_up()
            self.dev.stop.sleep(0.24)
            if not self.vis.in_facing_mode(self.dev.shot(), (tx, ty)):
                return True
        return False

    def identify_stage(self, img: np.ndarray, pos_kind: str = "ALL") -> Tuple[str, List[Tuple[int, int]], float]:
        green = {(r, c) for r, c in CELLS if self.vis.greenish(img, self.vis.drag_xy(r, c))}
        best_sid, best_sc = self.cat.stage_order[0], -1e9
        for sid, st in self.cat.stages.items():
            # Only match regulation battle maps (exclude tutorial/special escaped_single map)
            if not sid.startswith("act3autochess_m"):
                continue
            melee = {tuple(x) for x in st.get("melee", [])}
            ranged = {tuple(x) for x in st.get("ranged", [])}
            if pos_kind == "MELEE" and melee:
                allowed = melee
            elif pos_kind == "RANGED" and ranged:
                allowed = ranged
            else:
                allowed = melee | ranged
            if not allowed:
                continue
            sc = 2.0 * len(green & allowed) - 2.0 * len(green - allowed) - 0.5 * len(allowed - green)
            if sc > best_sc:
                best_sid, best_sc = sid, sc
        return best_sid, sorted(green), best_sc

    def probe_stage(self, g: Dict[str, Any]) -> None:
        # Try bench units until one actually lifts and illuminates green tiles
        for p in [q for q in g["pieces"] if q.get("loc") == "bench" and q.get("xy")]:
            bx, by = int(p["xy"][0]), int(p["xy"][1])
            pos_kind = self.cat.position_of(p["id"])
            img = self.lift(bx, by, dy=210)
            sid, green, sc = self.identify_stage(img, pos_kind=pos_kind)
            self.put_back(bx, by, dy=210)
            if len(green) < 4:
                log(f"探测地图跳过空位 {(bx, by)} (绿格 {len(green)})")
                continue
            g["stage_guess"] = sid
            g["stage_seen"] = True
            st = self.cat.stages.get(sid, {})
            ref_tiles = {tuple(x) for x in st.get("melee" if pos_kind == "MELEE" else "ranged", [])}
            occ = {tuple(q["cell"][:2]) for q in g["pieces"] if q.get("loc") == "board" and q.get("cell")}
            miss = sorted(ref_tiles - set(green) - occ) if ref_tiles else []
            if miss and len(miss) <= 4:
                g["blocked"] = sorted(set(g.get("blocked", [])) | {f"{r},{c}" for r, c in miss})
            log(f"识别地图: {sid} ({pos_kind}, 绿格 {len(green)}, 分 {sc:.0f}, 差异格 {miss})")
            return

    def look_for_unit(self, g: Dict[str, Any], img: np.ndarray, r: int, c: int, p: Dict[str, Any], before: Optional[np.ndarray]):
        """Is a unit on (r, c)? Up to four looks; the scan misses some sprites, so after a drop from the bench the game's
        counter 剩余可放置角色 settles it. A wrong "not there" closes the cell and throws the model's plan away."""
        if self.mem is not None:
            # memory says whether it stands there (the server echoes a move in 0.2-0.8 s)
            on = self.mem_wait_for(lambda: self.mem_on_cell(p, r, c), 1.8)
            res = {"ok": True, "found": True, "units": self.mem_units(), "unknown": [], "missing": []}
            return res, ({"name": self.cat.name_of_op(p["id"]), "foot": list(self.board_cell_xy(r, c))} if on else None), self.dev.shot()
        keep = {k: p.get(k) for k in ("loc", "cell", "xy", "real_xy", "slot")}
        res = landed = None
        for k in range(4):
            if k:
                self.dev.stop.sleep(0.25)
                img = self.dev.shot()
                p.update(keep, sure=True)
            res = self.sync_state_zero_lift(g, img=img, verbose=False)
            if not res or not res.get("found"):
                continue
            landed = next((u for u in res.get("units") or [] if u["loc"] == "board" and int(u["row"]) == r and int(u["col"]) == c), None)
            if landed is not None:
                return res, landed, img
            if before is not None and k:
                a, b = self.vis.digits.read(before, SLOTS_LEFT_BOX), self.vis.digits.read(img, SLOTS_LEFT_BOX)
                if a is not None and b is not None and b == a - 1:
                    p.update(keep, sure=True)
                    log(f"扫描没看到 ({r},{c})，但剩余可放置 {a}->{b}，已放上")
                    return res, {"name": None, "foot": list(self.board_cell_xy(r, c))}, img
        return res, landed, img

    def _is_board_full_screen(self, img: Optional[np.ndarray]) -> bool:
        """Check live screen indicators for full board ('剩余可放置角色: 0' or bottom toast '干员已满')."""
        if img is None:
            return False
        try:
            left = self.vis.digits.read(img, SLOTS_LEFT_BOX)
            if left == 0:
                return True
        except Exception:
            pass
        try:
            txt = "".join(t for _, _, t in self.vis.ocr(img, (668, 985, 1252, 1030)))
            if "已满" in txt or "无法继续调度" in txt:
                return True
        except Exception:
            pass
        return False

    def _sanity_check_ledger(self, g: Dict[str, Any], cap: int) -> bool:
        """Verify board ledger has no duplicate cells and does not exceed deploy cap; force visual resync if corrupt."""
        board_pcs = [p for p in g.get("pieces", []) if p.get("loc") == "board" and p.get("cell")]
        seen_cells: Dict[Tuple[int, int], int] = {}
        dups: List[Tuple[int, int]] = []
        for p in board_pcs:
            rc = (int(p["cell"][0]), int(p["cell"][1]))
            seen_cells[rc] = seen_cells.get(rc, 0) + 1
            if seen_cells[rc] == 2:
                dups.append(rc)
        if len(board_pcs) <= cap and not dups:
            return True
        if self.mem is not None:
            log(f"⚠ 账本自检异常: 场上记了 {len(board_pcs)} 人(上限{cap}), 重复格={dups} -> 按内存重同步")
            self.mem.poll()
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            return False
        log(f"⚠ 账本自检异常: 场上记了 {len(board_pcs)} 人(上限{cap}), 重复格={dups} -> 强制画面重同步")
        if self.hx is not None:
            hx_res = self.sync_state_zero_lift(g, verbose=False)
            if hx_res and hx_res.get("found"):
                # Deduplicate any remaining same-cell collisions by keeping the first match and moving extras to bench
                used_rc: set = set()
                for p in g.get("pieces", []):
                    if p.get("loc") == "board" and p.get("cell"):
                        rc = (int(p["cell"][0]), int(p["cell"][1]))
                        if rc in used_rc:
                            p["loc"] = "bench"
                            p["cell"] = None
                        else:
                            used_rc.add(rc)
        else:
            self.fast_board_scan(g)
        return False

    def deploy_to(
        self,
        g: Dict[str, Any],
        p: Dict[str, Any],
        r: int,
        c: int,
        d: str,
        plan_map: Optional[Dict[int, Tuple[int, int, str]]] = None,
    ) -> bool:
        before = self.dev.shot()
        bx, by = int(p["xy"][0]), int(p["xy"][1])
        img = self.lift(bx, by, dy=200)
        ok, nm = self.name_matches(img, p["id"], g)
        target_p = p
        if not ok and self.mem is not None:
            # nothing came up at the slot memory gives: no guessing at other slots, resync and let arrange retry
            self.put_back(bx, by, dy=200)
            log(f"拿起落空: {self.cat.name_of_op(p['id'])} 备战区 {p.get('slot')} 号位 {(bx, by)} 没拿起东西 -> 按内存重同步")
            self.mem.poll()
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            g["dirty"] = True
            return False
        if not ok:
            # Smart opportunistic deploy: if we lifted ANOTHER bench unit that is ALSO in plan, deploy it now!
            alt = None
            is_summon = bool(nm and any(tok in nm for tok in ("狼群", "召唤", "装置", "无人机")))
            rid = None if is_summon else (self.cat.resolve_operator(nm, g) if nm else None)
            if rid and plan_map:
                alt = next(
                    (
                        q
                        for q in g["pieces"]
                        if q is not p
                        and q.get("loc") == "bench"
                        and id(q) in plan_map
                        and self.cat.base_of(q["id"]) == self.cat.base_of(rid)
                    ),
                    None,
                )
            elif not is_summon and nm and plan_map:
                sub_hits = [
                    q
                    for q in g["pieces"]
                    if q is not p
                    and q.get("loc") == "bench"
                    and id(q) in plan_map
                    and nm in self.cat.name_of_op(q["id"])
                ]
                if len(sub_hits) == 1:
                    alt = sub_hits[0]
            if alt is not None:
                r, c, d = plan_map[id(alt)]
                # Fix #20: `alt` was physically at `p`'s bench slot -> move `p` to `alt`'s old slot so `p` won't grab empty air!
                if p.get("loc") == "bench" and alt.get("loc") == "bench" and alt.get("slot") is not None:
                    alt_slot = int(alt["slot"])
                    p["slot"] = alt_slot
                    p["xy"] = list(self.vis.bench_xy(alt_slot))
                target_p = alt
                log(f"顺手部署: 在 {(bx, by)} 抓到 {self.cat.name_of_op(alt['id'])} -> 直接上阵 {(r, c, d)}")
            else:
                self.put_back(bx, by, dy=200)
                log(f"拿起不匹配: 读到={nm or '空'} 期望={self.cat.name_of_op(p['id'])} @{(bx, by)}")
                if p.get("slot") is not None and self.is_token(g, nm):
                    self.bench_token(g, int(p["slot"]), True)
                self.note_mismatch(g, p, nm)
                # Fix #20: If bench slot was empty, move `p` off this proven-empty slot so retry checks other bench slots!
                if not nm and p.get("loc") == "bench" and p.get("slot") is not None:
                    empty_list = p.setdefault("_empty_slots", [])
                    cur_s = int(p["slot"])
                    if cur_s not in empty_list:
                        empty_list.append(cur_s)
                    taken = {int(q["slot"]) for q in g["pieces"] if q is not p and q.get("loc") == "bench" and q.get("slot") is not None}
                    cand_slots = [s for s in range(len(BENCH_SLOTS)) if s not in empty_list and s not in taken]
                    if not cand_slots:
                        cand_slots = [s for s in range(len(BENCH_SLOTS)) if s not in empty_list]
                    if cand_slots:
                        ns = cand_slots[0]
                        p["slot"] = ns
                        p["xy"] = list(self.vis.bench_xy(ns))
                        log(f"★ 备战区空槽改道: {self.cat.name_of_op(p['id'])} 改查槽位 {ns} @{tuple(p['xy'])}")
                return False
        if self.vis.dcam_needs_fit:
            self.vis.fit_dcam(img, self.allowed_cells_of_stage(g))
        if not g.get("stage_seen"):
            sid, green, sc = self.identify_stage(img, pos_kind=self.cat.position_of(target_p["id"]))
            if len(green) >= 4:
                g["stage_guess"], g["stage_seen"] = sid, True
                log(f"识别地图: {sid} (绿格 {len(green)}, 分 {sc:.0f})")

        # rl_live.py exact priority: ALWAYS use exact drag_xy(r, c) center first when greenish!
        # Only fall back to green_tiles() when drag_xy is off-center (prevents blur-edge snapping up 1 row!).
        px, py = self.vis.drag_xy(r, c)
        if self.tile_open(g, img, r, c):
            tx, ty = px, py
        else:
            all_green = self.vis.green_tiles(img)
            near = [t for t in all_green if abs(t[0] - px) < 50 and abs(t[1] - py) < 40]
            if near:
                tx, ty = min(near, key=lambda t: (t[0] - px) ** 2 + (t[1] - py) ** 2)
            else:
                self.put_back(bx, by, dy=200)
                if self._is_board_full_screen(img) or self._is_board_full_screen(before):
                    log(f"目标格不亮 {(r, c)} 但屏幕显示干员已满(剩余可放置=0) -> 不拉黑该格")
                else:
                    log(f"目标格不亮(可能已被占/禁放) {(r, c)} -> 放回并本回合避开")
                    bl = g.setdefault("tmp_blocked", [])
                    if f"{r},{c}" not in bl:
                        bl.append(f"{r},{c}")
                g["dirty"] = True
                return False

        try:
            self.dev.drag_path(bx, by - 200, tx, ty, steps=10, interval=0.014)
            self.dev.stop.sleep(0.10)
        finally:
            self.dev.touch_up()

        ok_face = self.wait_facing(tx, ty)
        if not ok_face:
            after_fail = self.dev.shot()
            board_full = self._is_board_full_screen(img) or self._is_board_full_screen(after_fail)
            self.audit.record_step(
                rnd=g.get("round_done", 0) + 1,
                phase="deploy",
                action_name=f"部署 {self.cat.name_of_op(target_p['id'])} -> ({r},{c},{d[0]})",
                model_output={"op": self.cat.name_of_op(target_p["id"]), "cell": [r, c, d]},
                expected={"loc": "board", "cell": [r, c]},
                actual={"in_facing_mode": False, "board_full": board_full},
                verified=False,
                mismatch="场上已满导致无法放置" if board_full else "放置未进入朝向选择",
                recovery="resync_full_board" if board_full else "block_cell_and_resync",
                before_img=before,
                after_img=after_fail,
            )
            if board_full:
                log(f"[核对✗ 回退] 放置未进入朝向选择 {(r, c)}，屏幕显示干员已满 -> 不拉黑该格，重同步账本")
            else:
                log(f"[核对✗ 回退] 放置未进入朝向选择 {(r, c)} -> 避开该格并零抓起重同步")
                bl = g.setdefault("tmp_blocked", [])
                if f"{r},{c}" not in bl:
                    bl.append(f"{r},{c}")
            self.sync_state_zero_lift(g, img=after_fail, verbose=False)
            g["dirty"] = True
            return False
        self.set_dir(tx, ty, d)
        self.dev.stop.sleep(0.20)
        after = self.dev.shot()
        nxy = self.board_cell_xy(r, c)
        # Strict post-deploy zero-lift visual verification!
        verified = True
        actual_info: Dict[str, Any] = {"cell": [r, c]}
        if self.hx is not None or self.mem is not None:
            target_p.update(loc="board", cell=[r, c, d], xy=list(nxy), real_xy=list(nxy), slot=None, sure=True)
            target_p.pop("new", None)
            hx_res, landed, after = self.look_for_unit(g, after, r, c, target_p, before)
            if hx_res and hx_res.get("found"):
                units = hx_res.get("units") or []
                if landed is not None:
                    actual_info = {"loc": "board", "cell": [r, c], "name": landed.get("name"), "foot": landed.get("foot")}
                    target_p.update(loc="board", cell=[r, c, d], xy=list(nxy), real_xy=list(landed["foot"]), slot=None)
                else:
                    verified = False
                    actual_info = {"loc": "missing_at_target", "board_cells": [[u["row"], u["col"], u.get("name")] for u in units if u["loc"] == "board"]}
        if verified:
            if target_p.get("loc") != "board":
                rxy = self.vis.board_diff(before, after, hint_xy=nxy)
                real_xy = list(rxy) if (rxy and abs(rxy[0] - nxy[0]) < 75 and abs(rxy[1] - nxy[1]) < 75) else list(nxy)
                target_p.update(loc="board", cell=[r, c, d], xy=list(nxy), real_xy=real_xy, slot=None)
            self.audit.record_step(
                rnd=g.get("round_done", 0) + 1,
                phase="deploy",
                action_name=f"部署 {self.cat.name_of_op(target_p['id'])} -> ({r},{c},{d[0]})",
                model_output={"op": self.cat.name_of_op(target_p["id"]), "cell": [r, c, d]},
                expected={"loc": "board", "cell": [r, c]},
                actual=actual_info,
                verified=True,
                before_img=before,
                after_img=after,
            )
            return True
        # Verification failed: do NOT mark piece at fake position; block cell and rollback!
        self.audit.record_step(
            rnd=g.get("round_done", 0) + 1,
            phase="deploy",
            action_name=f"部署 {self.cat.name_of_op(target_p['id'])} -> ({r},{c},{d[0]})",
            model_output={"op": self.cat.name_of_op(target_p["id"]), "cell": [r, c, d]},
            expected={"loc": "board", "cell": [r, c]},
            actual=actual_info,
            verified=False,
            mismatch=f"红雪视觉核对未在({r},{c})看到干员",
            recovery="rollback_and_block",
            before_img=before,
            after_img=after,
        )
        log(f"[核对✗ 回退] 部署后({r},{c})未检测到 {self.cat.name_of_op(target_p['id'])}，已按真实画面回退并避开该格")
        bl = g.setdefault("tmp_blocked", [])
        if f"{r},{c}" not in bl:
            bl.append(f"{r},{c}")
        g["dirty"] = True
        return False

    def direct_move(self, g: Dict[str, Any], p: Dict[str, Any], r: int, c: int, d: str) -> bool:
        if not p.get("cell"):
            return False
        before = self.dev.shot()
        rx, ry = p.get("real_xy") or self.board_cell_xy(p["cell"][0], p["cell"][1])
        x, y = int(rx), int(ry)
        img = self.lift(x, y, dy=130)
        ok, nm = self.name_matches(img, p["id"], g)
        if not ok and p.get("real_xy"):
            self.put_back(x, y, dy=130)
            x, y = self.board_cell_xy(p["cell"][0], p["cell"][1])
            img = self.lift(x, y, dy=130)
            ok, nm = self.name_matches(img, p["id"], g)
        if not ok:
            self.put_back(x, y, dy=130)
            log(f"挪动不匹配: 读到={nm or '空'} 期望={self.cat.name_of_op(p['id'])} @{p['cell'][:2]}")
            self.note_mismatch(g, p, nm)
            p["_skip_withdraw"] = True
            g["dirty"] = True
            return False
        if self.vis.dcam_needs_fit:
            self.vis.fit_dcam(img, self.allowed_cells_of_stage(g))
        px, py = self.vis.drag_xy(r, c)
        if not self.tile_open(g, img, r, c, held=p):
            all_green = self.vis.green_tiles(img)
            near = [t for t in all_green if abs(t[0] - px) < 50 and abs(t[1] - py) < 40]
            if near:
                px, py = min(near, key=lambda t: (t[0] - px) ** 2 + (t[1] - py) ** 2)
            else:
                self.put_back(x, y, dy=130)
                return False
        try:
            self.dev.drag_path(x, y - 130, px, py, steps=11, interval=0.014)
            self.dev.stop.sleep(0.10)
        finally:
            self.dev.touch_up()
        ok_face = self.wait_facing(px, py)
        if ok_face:
            self.set_dir(px, py, d)
        self.dev.stop.sleep(0.20)
        after = self.dev.shot()
        nxy = self.board_cell_xy(r, c)
        verified = True
        actual_info: Dict[str, Any] = {"cell": [r, c]}
        if self.hx is not None or self.mem is not None:
            p.update(cell=[r, c, d], xy=list(nxy), real_xy=list(nxy), sure=True)
            hx_res, landed, after = self.look_for_unit(g, after, r, c, p, None)
            if hx_res and hx_res.get("found"):
                units = hx_res.get("units") or []
                if landed is not None:
                    actual_info = {"loc": "board", "cell": [r, c], "name": landed.get("name"), "foot": landed.get("foot")}
                    p.update(cell=[r, c, d], xy=list(nxy), real_xy=list(landed["foot"]))
                else:
                    verified = False
                    actual_info = {"loc": "move_not_confirmed", "board_cells": [[u["row"], u["col"], u.get("name")] for u in units if u["loc"] == "board"]}
        if verified:
            if not p.get("cell") or tuple(p["cell"][:2]) != (r, c):
                rxy = self.vis.board_diff(before, after, hint_xy=nxy)
                real_xy = list(rxy) if (rxy and abs(rxy[0] - nxy[0]) < 75 and abs(rxy[1] - nxy[1]) < 75) else list(nxy)
                p.update(cell=[r, c, d], xy=list(nxy), real_xy=real_xy)
            self.audit.record_step(
                rnd=g.get("round_done", 0) + 1,
                phase="direct_move",
                action_name=f"挪动 {self.cat.name_of_op(p['id'])} -> ({r},{c},{d[0]})",
                model_output={"op": self.cat.name_of_op(p["id"]), "cell": [r, c, d]},
                expected={"loc": "board", "cell": [r, c]},
                actual=actual_info,
                verified=True,
                before_img=before,
                after_img=after,
            )
            log(f"[核对✓] 直接挪动: {self.cat.name_of_op(p['id'])} -> {(r, c, d)}")
            return True
        self.audit.record_step(
            rnd=g.get("round_done", 0) + 1,
            phase="direct_move",
            action_name=f"挪动 {self.cat.name_of_op(p['id'])} -> ({r},{c},{d[0]})",
            model_output={"op": self.cat.name_of_op(p["id"]), "cell": [r, c, d]},
            expected={"loc": "board", "cell": [r, c]},
            actual=actual_info,
            verified=False,
            mismatch=f"红雪核对未在目标格({r},{c})检测到干员",
            recovery="rollback_to_visual",
            before_img=before,
            after_img=after,
        )
        log(f"[核对✗ 回退] 挪动 {self.cat.name_of_op(p['id'])} -> {(r, c)} 未生效，已按红雪真实画面回退")
        g["dirty"] = True
        return False

    def withdraw(self, g: Dict[str, Any], p: Dict[str, Any]) -> bool:
        if not p.get("cell"):
            return False
        fs = self.free_bench_xy(g)
        if not fs:
            return False
        k, slot_xy = fs
        before = self.dev.shot()
        old_cell = list(p["cell"])
        rx, ry = p.get("real_xy") or self.board_cell_xy(p["cell"][0], p["cell"][1])
        x, y = int(rx), int(ry)
        img = self.lift(x, y, dy=130)
        ok, nm = self.name_matches(img, p["id"], g)
        if not ok and p.get("real_xy"):
            self.put_back(x, y, dy=130)
            x, y = self.board_cell_xy(p["cell"][0], p["cell"][1])
            img = self.lift(x, y, dy=130)
            ok, nm = self.name_matches(img, p["id"], g)
        if not ok:
            self.put_back(x, y, dy=130)
            log(f"撤回不匹配: 读到={nm or '空'} 期望={self.cat.name_of_op(p['id'])} @{p['cell'][:2]}")
            self.note_mismatch(g, p, nm)
            g["dirty"] = True
            return False
        dx, dy = self.vis.bench_drag_xy(k)
        try:
            self.dev.drag_path(x, y - 130, dx, dy, steps=12, interval=0.015)
            self.dev.stop.sleep(0.14)
        finally:
            self.dev.touch_up()
        self.dev.stop.sleep(0.32)
        after = self.dev.shot()
        verified = True
        actual_info: Dict[str, Any] = {"loc": "bench", "slot": k}
        if self.mem is not None:
            if self.mem_wait_for(lambda: not self.mem_on_cell(p, old_cell[0], old_cell[1]), 1.8):
                u = self.mem_unit(p)
                if u is not None and not u.on_board and 0 <= u.bench_slot < len(BENCH_SLOTS):
                    k, slot_xy = u.bench_slot, self.vis.bench_xy(u.bench_slot)  # where it really went
                    actual_info = {"loc": "bench", "slot": k}
            else:
                verified = False
                actual_info = {"loc": "still_on_board", "cell": old_cell[:2], "name": self.cat.name_of_op(p["id"])}
        elif self.hx is not None:
            hx_res = self.sync_state_zero_lift(g, img=after, verbose=False)
            if hx_res and hx_res.get("found"):
                still_there = next(
                    (
                        u
                        for u in (hx_res.get("units") or [])
                        if u["loc"] == "board" and int(u["row"]) == old_cell[0] and int(u["col"]) == old_cell[1]
                    ),
                    None,
                )
                if still_there is not None:
                    verified = False
                    actual_info = {"loc": "still_on_board", "cell": old_cell[:2], "name": still_there.get("name")}
        self.audit.record_step(
            rnd=g.get("round_done", 0) + 1,
            phase="withdraw",
            action_name=f"撤回 {self.cat.name_of_op(p['id'])} @{old_cell[:2]}",
            model_output={"op": self.cat.name_of_op(p["id"]), "from": old_cell[:2]},
            expected={"loc": "bench"},
            actual=actual_info,
            verified=verified,
            mismatch="" if verified else f"红雪核对原格{old_cell[:2]}仍有干员",
            recovery="none" if verified else "rollback_stay_on_board",
            before_img=before,
            after_img=after,
        )
        if not verified:
            log(f"[核对✗ 回退] 撤回 {self.cat.name_of_op(p['id'])} 未成功，仍在场上 {old_cell[:2]}")
            g["dirty"] = True
            return False
        if p.get("loc") != "bench":
            p.update(loc="bench", xy=list(slot_xy), real_xy=None, cell=None, slot=k, prev=old_cell)
        else:
            p["prev"] = old_cell
        return True

    def fast_board_scan(self, g: Dict[str, Any]) -> None:
        """MuMu-IPC self-healing board + bench resync (rl_live.py full_scan, ~8-12s!)."""
        if self.mem is not None:  # memory is the full scan: no tile is lifted, no name read
            self.mem.poll()
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            return
        t0 = time.perf_counter()
        self.dismiss_inspect()
        old = {(tuple(p["cell"][:2]) if p.get("cell") else None): p for p in g["pieces"] if p.get("loc") == "board"}
        cells = self.allowed_cells_of_stage(g)
        board_pieces: List[Dict[str, Any]] = []
        for r, c in cells:
            x, y = self.vis.normal_xy(r, c)
            self.dev.touch_down(x, y, settle=0.04)
            self.dev.drag_path(x, y, x, y - 110, steps=6, interval=0.012)
            # Fast check: empty tile does NOT enter drag view -> release immediately (~140ms/empty tile!)
            ok_hold, img = self.dev.wait_until(self.vis.is_holding_unit, timeout=0.22, poll=0.03)
            if not ok_hold:
                self.dev.touch_up()
                self.dev.stop.sleep(0.06)
                self.dismiss_inspect()
                continue
            self.dev.stop.sleep(0.08)
            img = self.dev.shot()
            nm = self.vis.read_drag_name(img)
            self.put_back(x, y, dy=110)
            cid = self.cat.resolve_operator(nm, g) if nm else None
            o = old.get((r, c))
            if not cid and o:
                # Tile genuinely holds an operator (drag view activated) and OCR glitched -> preserve known unit!
                cid = o["id"]
            if cid:
                if o and self.cat.base_of(o["id"]) == self.cat.base_of(cid):
                    cid = o["id"]  # Preserve golden tier
                d = o["cell"][2] if (o and o.get("cell")) else "RIGHT"
                board_pieces.append(
                    {
                        "id": cid,
                        "loc": "board",
                        "cell": [r, c, d],
                        "xy": [x, y],
                        "real_xy": o.get("real_xy") if o else [x, y],
                        "slot": None,
                        "item_ids": list(o.get("item_ids", [])) if o else [],
                        "bought": o.get("bought", 0) if o else 0,
                    }
                )
        g["pieces"] = board_pieces + [p for p in g["pieces"] if p.get("loc") == "bench"]
        self.rescan_bench(g)
        log(
            f"★ 全盘核对完成 ({time.perf_counter() - t0:.1f}s): 场上",
            [(self.cat.name_of_op(p["id"]), p["cell"][:2]) for p in g["pieces"] if p.get("loc") == "board"],
            "| 备战区",
            [(self.cat.name_of_op(p["id"]), p.get("slot")) for p in g["pieces"] if p.get("loc") == "bench"],
        )

    def rescan_bench(self, g: Dict[str, Any]) -> None:
        """Quickly scan occupied bench slots without deleting real units on OCR glitches."""
        if self.mem is not None:  # bench slots are in memory (protocol bench_index)
            self.mem.poll()
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            return
        self.dismiss_inspect()
        seen: List[Tuple[int, Optional[str], str]] = []
        empty_slots: set = set()
        empty_streak = 0
        max_known = max([int(p.get("slot") or 0) for p in g["pieces"] if p.get("loc") == "bench"], default=3)
        for k in range(len(BENCH_SLOTS)):
            x, y = self.vis.bench_xy(k)
            self.dev.touch_down(x, y, settle=0.04)
            self.dev.drag_path(x, y, x, y - 200, steps=7, interval=0.012)
            has_unit, img = self.dev.wait_until(self.vis.is_holding_unit, timeout=0.24, poll=0.03)
            if not has_unit:
                self.dev.touch_up()
                self.dev.stop.sleep(0.06)
                self.dismiss_inspect()
                empty_slots.add(k)
                empty_streak += 1
                if empty_streak >= 2 and k >= max(3, max_known + 1):
                    break
                continue
            self.dev.stop.sleep(0.08)
            img = self.dev.shot()
            nm = self.vis.read_drag_name(img)
            self.put_back(x, y, dy=200)
            is_summon = bool(nm and any(tok in nm for tok in ("狼群", "召唤", "装置", "无人机")))
            cid = None if is_summon else (self.cat.resolve_operator(nm, g) if nm else None)
            if is_summon:
                empty_streak = 0
                continue
            seen.append((k, cid, nm))
            empty_streak = 0
        bench = [p for p in g["pieces"] if p.get("loc") == "bench"]
        if not seen and bench:
            log("备战区校准未扫到干员，保留现有记录避免误删")
            return
        old_slots = {id(p): p.get("slot") for p in bench}
        for p in bench:
            p["xy"] = None
        # First pass: match resolved operator IDs
        for k, cid, _nm in seen:
            if not cid:
                continue
            cand = next((p for p in bench if p["xy"] is None and self.cat.base_of(p["id"]) == self.cat.base_of(cid)), None)
            if cand:
                cand["xy"] = list(self.vis.bench_xy(k))
                cand["slot"] = k
            else:
                # Only append if not already tracked in board with same base when total bench count wouldn't exceed real seen
                g["pieces"].append({"id": cid, "loc": "bench", "xy": list(self.vis.bench_xy(k)), "slot": k, "cell": None, "item_ids": [], "bought": 0})
        # Second pass: preserve existing bench pieces whose slot had green tiles (real unit, OCR glitch!)
        for k, cid, _nm in seen:
            if cid:
                continue
            cand = next((p for p in bench if p["xy"] is None and old_slots.get(id(p)) == k), None)
            if cand is None:
                cand = next((p for p in bench if p["xy"] is None), None)
            if cand:
                cand["xy"] = list(self.vis.bench_xy(k))
                cand["slot"] = k
        # Remove unmatched bench pieces if their slot was verified empty OR claimed by another scanned unit
        claimed_slots = {k for k, _c, _nm in seen}
        for p in [q for q in bench if q["xy"] is None]:
            if p.get("prev"):
                p.update(loc="board", cell=p["prev"], xy=list(self.vis.normal_xy(p["prev"][0], p["prev"][1])), slot=None)
            elif (old_slots.get(id(p)) in empty_slots or old_slots.get(id(p)) in claimed_slots or old_slots.get(id(p)) is None) and p in g["pieces"]:
                g["pieces"].remove(p)
            else:
                # Keep at old slot only if that slot was never scanned
                sk = old_slots.get(id(p))
                if sk is not None:
                    p["xy"] = list(self.vis.bench_xy(sk))
                    p["slot"] = sk
        for p in g["pieces"]:
            p.pop("prev", None)
        log("备战区校准:", [(k, self.cat.name_of_op(c) if c else f"?{nm}") for k, c, nm in seen])

    def _find_temp_board_cell(
        self,
        g: Dict[str, Any],
        p: Dict[str, Any],
        occ: Dict[Tuple[int, int], Dict[str, Any]],
        want: Dict[int, Tuple[int, int, str]],
    ) -> Optional[Tuple[int, int]]:
        """Find a free deployable board cell compatible with `p` to break permutation cycles without needing bench space."""
        st = self.cat.stages.get(g.get("stage_guess") or "")
        pos_kind = self.cat.position_of(p["id"])
        if st:
            if pos_kind == "MELEE":
                pool = [tuple(x) for x in st.get("melee", [])]
            elif pos_kind == "RANGED":
                pool = [tuple(x) for x in st.get("ranged", [])]
            else:
                pool = [tuple(x) for x in st.get("melee", [])] + [tuple(x) for x in st.get("ranged", [])]
        else:
            pool = list(CELLS)
        blocked = {tuple(map(int, k.split(","))) for k in set(g.get("blocked", [])) | set(g.get("tmp_blocked", []))}
        wanted_cells = {(r, c) for (r, c, _d) in want.values()}
        free = [rc for rc in pool if rc not in occ and rc not in blocked]
        if not free:
            return None
        # Prefer a free tile that no other planned operator needs
        uncontested = [rc for rc in free if rc not in wanted_cells]
        return uncontested[0] if uncontested else free[0]

    def arrange(
        self,
        g: Dict[str, Any],
        rnd: int,
        cap: int,
        smalls: List[str],
        retry: bool = True,
        tries: int = 3,
        keep_plan: bool = False,
    ) -> None:
        if self.mem is not None and not self.wait_mem("布阵前"):
            log("[MEM] 内存没恢复：本回合不动布阵（不凭画面猜）")
            return
        if self.hx is not None:
            g["cap_seen"] = cap or g.get("cap_seen", 8)
            if self.mem is not None:
                # Keep visual homography calibrated, then enforce exact server-authoritative memory state
                # so visual matching can never swap adjacent operators or mistake summons for operators.
                self.sync_state_zero_lift(g, verbose=False)
                self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
                self.mem.sync_layers(g)
                g["elite_round"] = rnd
            else:
                self.settle_ledger(g)
                if g.get("elite_round") != rnd:
                    g["elite_round"] = rnd
                    self.find_elites(g)
            self._sanity_check_ledger(g, cap)
            g["dirty"] = False
            if g.pop("relabelled", False):
                g["tmp_blocked"] = []
            self.save_state(g)
        else:
            if not g.get("stage_seen") and any(p.get("loc") == "bench" and p.get("xy") for p in g["pieces"]):
                self.probe_stage(g)
            if retry and (g.get("dirty") or rnd >= BOSS_ROUND):
                log("重排前全盘核对位置", "（领袖回合）" if rnd >= BOSS_ROUND else "（上回合有失败/异常）")
                self.fast_board_scan(g)
                g["dirty"] = False
                self.save_state(g)
            self._sanity_check_ledger(g, cap)
        pcs = g["pieces"]
        if not pcs:
            return
        t0 = time.perf_counter()
        req: Dict[str, Any] = {
            "cmd": "layout",
            "mode": self.mode_id,
            "stage": g.get("stage_guess") or self.cat.stage_order[0],
            "round": rnd,
            "boss": g.get("boss"),
            "deployCap": cap,
            "focus": g.get("focus"),
            "smalls": smalls,
            "formula": self.focus.formula_cfg(),
            "money": self.focus.money_cfg(),
            "layers": g.get("layers", {}),
            "rehearsal": self.rehearsal_boss if rnd >= BOSS_ROUND else self.rehearsal_normal,
            "lp": g.get("lp", 20),
            "ops": self.account_ops,
            "bandId": g.get("band_id"),
            "shopLevel": int(g.get("shop_level", 1)),
            "items": [it["id"] for it in g.get("items", []) if not it.get("on")],
            "pieces": [{"id": p["id"], "item_ids": p.get("item_ids", []), **({"at": self.cell_req(p)} if p.get("loc") == "board" and p.get("cell") else {})} for p in pcs],
            **self.wave_req(g, rnd),
        }
        if g.get("blocked") or g.get("tmp_blocked"):
            req["blocked"] = sorted(set(g.get("blocked", [])) | set(g.get("tmp_blocked", [])))
        if rnd >= BOSS_ROUND:
            req["untilRound"] = rnd

        key = (rnd, frozenset((id(p), p["id"]) for p in pcs))
        shut = {tuple(map(int, k.split(","))) for k in g.get("tmp_blocked", [])}
        old = self._plan if (keep_plan or tries < 3) else None
        reused = False
        if old and old["key"] == key:
            if not any((r, c) in shut for _p, (r, c, _d) in old["plan"]):
                plan, sold, ms, title = old["plan"], old["sold"], 0.0, "沿用原方案补位"
                reused = True
            else:
                # Patch ONLY the blocked slots locally instead of throwing away the whole board!
                patched_plan = []
                sim_occ: Dict[Tuple[int, int], Dict[str, Any]] = {
                    (r, c): p for p, (r, c, _d) in old["plan"] if (r, c) not in shut
                }
                sim_want = {id(p): (r, c, d) for p, (r, c, d) in old["plan"] if (r, c) not in shut}
                all_patched = True
                for p, (r, c, d) in old["plan"]:
                    if (r, c) not in shut:
                        patched_plan.append((p, (r, c, d)))
                    else:
                        alt_rc = self._find_temp_board_cell(g, p, sim_occ, sim_want)
                        if alt_rc is not None:
                            sim_occ[alt_rc] = p
                            sim_want[id(p)] = (alt_rc[0], alt_rc[1], d)
                            patched_plan.append((p, (alt_rc[0], alt_rc[1], d)))
                        else:
                            all_patched = False
                            break
                if all_patched and patched_plan:
                    plan, sold, ms, title = patched_plan, old["sold"], 0.0, "沿用原方案局部避让"
                    self._plan = {"key": key, "plan": plan, "sold": sold}
                    reused = True
        if not reused:
            res = self.bridge.call(req)
            ms = (time.perf_counter() - t0) * 1000.0
            if not res.get("ok"):
                log("布阵桥返回错误:", res.get("error", "")[:200])
                return
            res = self.review_layout(req, res, rnd)
            tgt = {x["i"]: (x["row"], x["col"], x["dir"]) for x in res.get("placed", [])}
            plan = [(pcs[i], t) for i, t in tgt.items() if i < len(pcs)]
            sold = [pcs[i] for i in res.get("sold", []) if i < len(pcs)]
            loose = [it for it in g.get("items", []) if not it.get("on")]
            self._equips = [(loose[e["item"]], pcs[e["piece"]]) for e in res.get("equips", []) if e["item"] < len(loose) and e["piece"] < len(pcs)]
            self._plan = {"key": key, "plan": plan, "sold": sold}
            self._tokens = [{**t, "piece": pcs[t["i"]]} for t in res.get("tokens", []) if 0 <= t["i"] < len(pcs)]
            title = "布阵规划"
        log(
            f"{title} ({ms:.0f}ms, R{rnd} 层数{g.get('layers', {}).get(g.get('focus') or '', 0)}):",
            " ".join(f"{self.cat.name_of_op(p['id'])}@{r},{c}{d[0]}" for p, (r, c, d) in plan),
            ("| 卖 " + ",".join(self.cat.name_of_op(p["id"]) for p in sold)) if sold else "",
        )

        want = {id(p): t for p, t in plan}
        still = all(p.get("loc") == "board" and p.get("cell") and tuple(p["cell"][:3]) == tuple(t) for p, t in plan) and sum(1 for p in pcs if p.get("loc") == "board") == len(plan)
        tokens_stand = still and sorted((t["name"], *t["cell"]) for t in g.get("tokens", [])) == sorted((t["name"], t["row"], t["col"], t["dir"]) for t in getattr(self, "_tokens", []))
        if not tokens_stand:
            self.recall_tokens(g)

        occ: Dict[Tuple[int, int], Dict[str, Any]] = {
            tuple(p["cell"][:2]): p for p in pcs if p.get("loc") == "board" and p.get("cell")
        }
        moved_to_bench = 0
        failed = False

        # Phase 1: Sell planned `sold` units FIRST (both bench AND board!).
        # Selling a bench unit frees a bench slot for withdrawals; selling a board unit directly frees
        # a board deploy slot even when the bench is 10/10 full.
        for p in sorted(sold, key=lambda q: 0 if q.get("loc") == "bench" else 1):
            if p.get("loc") == "bench" and p.get("xy"):
                if self.sell_at(int(p["xy"][0]), int(p["xy"][1]), g, p, dy=160):
                    p["loc"] = "sold"
            elif p.get("loc") == "board" and p.get("cell"):
                cur = tuple(p["cell"][:2])
                rx, ry = p.get("real_xy") or self.board_cell_xy(cur[0], cur[1])
                if self.sell_at(int(rx), int(ry), g, p, dy=130):
                    occ.pop(cur, None)
                    p["loc"] = "sold"
                    p["cell"] = None
                    log(f"[核对✓] 场上直卖: {self.cat.name_of_op(p['id'])} @{cur}")

        def _withdraw_unwanted() -> int:
            nonlocal moved_to_bench
            cnt = 0
            for q in list(pcs):
                if q.get("loc") == "board" and q.get("cell") and id(q) not in want:
                    cur_q = tuple(q["cell"][:2])
                    if self.withdraw(g, q):
                        moved_to_bench += 1
                        cnt += 1
                        occ.pop(cur_q, None)
            return cnt

        # Phase 2: Withdraw unwanted board units (that are not in `want`) into any free bench slots
        _withdraw_unwanted()

        # Phase 3: Board-to-board rearrangement with temporary-cell cycle breaking (works even with 10/10 full bench!)
        pending = [
            p
            for p in pcs
            if p.get("loc") == "board"
            and p.get("cell")
            and id(p) in want
            and tuple(want[id(p)]) != tuple(p["cell"][:3])
        ]

        def _run_greedy_moves() -> bool:
            any_moved = False
            for _ in range(len(pending) + 2):
                progress = False
                for p in list(pending):
                    if p.get("loc") != "board" or not p.get("cell"):
                        pending.remove(p)
                        continue
                    r, c, d = want[id(p)]
                    if occ.get((r, c), p) is not p:
                        continue
                    cur = tuple(p["cell"][:2])
                    if self.direct_move(g, p, r, c, d):
                        occ.pop(cur, None)
                        occ[(r, c)] = p
                        pending.remove(p)
                        progress = True
                        any_moved = True
                if not progress:
                    break
            return any_moved

        parked_once: set = set()
        for _ in range(len(pending) + 2):
            _run_greedy_moves()
            if not pending:
                break
            # Break a permutation cycle without requiring a bench slot: only park a pending piece if its
            # current cell is actually needed by another planned piece (board or bench); never park a lone
            # piece whose target failed, which would just ping-pong between two temp cells.
            wanted_by_pending = {want[id(q)][:2] for q in pending if id(q) in want}
            all_wanted_cells = {t[:2] for _p, t in plan}
            cycle_cand = next(
                (
                    q
                    for q in pending
                    if q.get("cell")
                    and tuple(q["cell"][:2]) in wanted_by_pending
                    and tuple(q["cell"][:2]) != tuple(want[id(q)][:2])
                    and not q.get("_skip_withdraw")
                    and id(q) not in parked_once
                ),
                None,
            )
            if cycle_cand is None:
                cycle_cand = next(
                    (
                        q
                        for q in pending
                        if q.get("cell")
                        and tuple(q["cell"][:2]) in all_wanted_cells
                        and tuple(q["cell"][:2]) != tuple(want[id(q)][:2])
                        and not q.get("_skip_withdraw")
                        and id(q) not in parked_once
                    ),
                    None,
                )
            if cycle_cand is None:
                break
            tmp_rc = self._find_temp_board_cell(g, cycle_cand, occ, want)
            cur_c = tuple(cycle_cand["cell"][:2])
            if tmp_rc is not None and self.direct_move(g, cycle_cand, tmp_rc[0], tmp_rc[1], want[id(cycle_cand)][2]):
                occ.pop(cur_c, None)
                occ[tmp_rc] = cycle_cand
                parked_once.add(id(cycle_cand))
                continue
            # Fallback: if no compatible board tile is free, withdraw cycle member to bench (if bench has space)
            if self.withdraw(g, cycle_cand):
                moved_to_bench += 1
                occ.pop(cur_c, None)
                pending.remove(cycle_cand)
                continue
            break

        for p in pending:
            if p.get("cell") and tuple(want[id(p)][:2]) == tuple(p["cell"][:2]):
                g["dirty"] = True  # right cell, facing not set yet
            elif p.get("_skip_withdraw"):
                p.pop("_skip_withdraw", None)
            else:
                failed = True

        if moved_to_bench > 0:
            if self.mem is not None and self.mem.ensure_attached():
                self.sync_state_zero_lift(g, verbose=False)
                self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            elif self.hx is not None:
                self.sync_state_zero_lift(g, verbose=False)
            else:
                self.rescan_bench(g)

        # Phase 4: Deploy planned bench units, respecting deploy cap & occupancy preconditions
        # (never call deploy_to on a full board or friendly-occupied cell, so valid cells are never falsely blacklisted!)
        alive = {id(p) for p in g["pieces"] if p.get("loc") != "sold"}
        bench_plan = [(p, t) for p, t in plan if id(p) in alive and p.get("loc") == "bench" and p.get("xy")]
        for _ in range(len(bench_plan) + 2):
            if not bench_plan:
                break
            progressed = False
            for item in list(bench_plan):
                p, (r, c, d) = item
                screen_left = None
                try:
                    screen_left = self.vis.digits.read(self.dev.shot(), SLOTS_LEFT_BOX)
                except Exception:
                    pass
                if len(occ) >= cap or screen_left == 0:
                    _withdraw_unwanted()
                    try:
                        screen_left = self.vis.digits.read(self.dev.shot(), SLOTS_LEFT_BOX)
                    except Exception:
                        pass
                if len(occ) >= cap or screen_left == 0 or (r, c) in occ:
                    continue
                if self.deploy_to(g, p, r, c, d, plan_map=want):
                    occ[(r, c)] = p
                    bench_plan.remove(item)
                    progressed = True
                    # Deploying freed a bench slot -> retry withdrawing any remaining unwanted board unit & unblock moves
                    if _withdraw_unwanted() > 0:
                        _run_greedy_moves()
                else:
                    bench_plan.remove(item)
                    failed = True
                    g["dirty"] = True
            if not progressed:
                break
        if bench_plan:
            failed = True
            g["dirty"] = True

        g["pieces"] = [p for p in g["pieces"] if p.get("loc") != "sold"]
        for p in g["pieces"]:
            p.pop("_skip_withdraw", None)
        if retry and (failed or g.get("dirty") or g.get("relabelled")):
            log(f"布阵有偏差，核对账本后重排（还可重试 {tries - 1} 次）")
            self.arrange(g, rnd, cap, smalls, retry=tries > 1, tries=tries - 1)
            return
        if not retry:
            # Final safety net: if deploy slots are still empty and we have planned bench units, sweep them onto open green tiles
            self.fill_empty_deploy_slots(g, cap=cap, planned_ids={id(p) for p, _ in plan})
        if not tokens_stand:
            self.place_tokens(g, rnd)
        # Final layout audit: verify real board matches model layout plan (authoritative memory when --mem is active)
        if self.mem is not None and self.mem.ensure_attached():
            self.dev.stop.sleep(0.25)
            self.mem.poll()
            self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            final_img = self.dev.shot()
            expected_cells = {(r, c): self.cat.name_of_op(p["id"]) for p, (r, c, _d) in plan}
            actual_cells = {
                (int(p["cell"][0]), int(p["cell"][1])): self.cat.name_of_op(p["id"])
                for p in g["pieces"]
                if p.get("loc") == "board" and p.get("cell")
            }
            matched = sum(
                1
                for p, t in plan
                if any(
                    q.get("loc") == "board"
                    and q.get("cell")
                    and tuple(q["cell"][:3]) == tuple(t)
                    and self.cat.base_of(q["id"]) == self.cat.base_of(p["id"])
                    for q in g["pieces"]
                )
            )
            all_ok = matched == len(expected_cells) and len(actual_cells) == len(expected_cells)
            self._layout_ok = all_ok
            log(f"[布阵终检{'✓' if all_ok else '△'}] {matched}/{len(expected_cells)} 格与摆位模型一致")
            self.audit.record_step(
                rnd=rnd,
                phase="arrange_verify",
                action_name=f"布阵终检 {matched}/{len(expected_cells)}",
                model_output={"plan": [[r, c, d, self.cat.name_of_op(p["id"])] for p, (r, c, d) in plan]},
                expected={f"{r},{c}": nm for (r, c), nm in expected_cells.items()},
                actual={f"{r},{c}": nm for (r, c), nm in actual_cells.items()},
                verified=all_ok,
                mismatch="" if all_ok else f"仅{matched}/{len(expected_cells)}格就位",
                after_img=final_img,
            )
        elif self.hx is not None:
            final_img = self.settled_shot(2.0)
            hx_final = self.sync_state_zero_lift(g, img=final_img, verbose=False)
            if hx_final and hx_final.get("found"):
                actual_cells = {(int(u["row"]), int(u["col"])): u.get("name") for u in (hx_final.get("units") or []) if u["loc"] == "board"}
                expected_cells = {(r, c): self.cat.name_of_op(p["id"]) for p, (r, c, _d) in plan}
                matched = sum(1 for p, t in plan if p.get("loc") == "board" and p.get("cell") and tuple(p["cell"][:3]) == tuple(t))
                left = self.vis.numrec(final_img, SLOTS_LEFT_BOX)
                counted = left is not None and int(cap) - left % 10 == len(expected_cells)
                all_ok = matched == len(expected_cells) and (counted or not hx_final.get("unknown"))
                self._layout_ok = all_ok
                log(f"[布阵终检{'✓' if all_ok else '△'}] {matched}/{len(expected_cells)} 格与摆位模型一致")
                self.audit.record_step(
                    rnd=rnd,
                    phase="arrange_verify",
                    action_name=f"布阵终检 {matched}/{len(expected_cells)}",
                    model_output={"plan": [[r, c, d, self.cat.name_of_op(p["id"])] for p, (r, c, d) in plan]},
                    expected={f"{r},{c}": nm for (r, c), nm in expected_cells.items()},
                    actual={f"{r},{c}": nm for (r, c), nm in actual_cells.items()},
                    verified=all_ok,
                    mismatch="" if all_ok else f"仅{matched}/{len(expected_cells)}格就位",
                    after_img=final_img,
                )
        self.save_state(g)

    # ---------------- Summons (狼群, 指挥中心 ...): the player puts them down by hand, they take no deploy slot ----------------
    @staticmethod
    def token_like(nm: str, want: str) -> bool:
        return bool(nm) and (nm == want or difflib.SequenceMatcher(None, nm, want).ratio() >= 0.6)

    def is_token(self, g: Dict[str, Any], nm: str) -> bool:
        return any(self.token_like(nm, t) for t in {"狼群", "铁钳号·原型机", "指挥中心", *g.get("token_names", [])})

    @staticmethod
    def bench_token(g: Dict[str, Any], slot: int, there: bool) -> None:
        g["bench_tokens"] = sorted((set(g.get("bench_tokens", [])) | {slot}) if there else (set(g.get("bench_tokens", [])) - {slot}))

    def lift_token(self, x: int, y: int, dy: int) -> Tuple[np.ndarray, str]:
        """Pick up what stands at (x, y); the finger stays down. Summons cannot be sold, so is_holding_unit does not know them."""
        self.dismiss_inspect()
        self.dev.touch_down(x, y, settle=0.04)
        self.dev.drag_path(x, y, x, y - dy, steps=7, interval=0.012)
        self.dev.stop.sleep(0.45)
        img = self.dev.shot()
        return img, self.vis.read_drag_name(img) if self.vis.has_blue_hp_bar(img) else ""

    def drop_at(self, x0: int, y0: int, x1: int, y1: int) -> None:
        try:
            self.dev.drag_path(x0, y0, x1, y1, steps=12, interval=0.015)
            self.dev.stop.sleep(0.14)
        finally:
            self.dev.touch_up()
        self.dev.stop.sleep(0.35)

    def token_slots(self, g: Dict[str, Any]) -> List[int]:
        """Bench slots without an operator of ours: a summon or nothing."""
        used_slots = {int(p["slot"]) for p in g["pieces"] if p.get("loc") == "bench" and p.get("slot") is not None}
        used = [p["xy"][0] for p in g["pieces"] if p.get("loc") == "bench" and p.get("xy")]
        return [
            k for k in range(len(BENCH_SLOTS))
            if k not in used_slots and not any(abs(self.vis.bench_xy(k)[0] - u) < 55 for u in used)
        ]

    def recall_tokens(self, g: Dict[str, Any]) -> None:
        """Back to the bench before the operators move: a summon may stand where an operator has to go."""
        taken = set()
        for t in g.pop("tokens", []):
            r, c = t["cell"][:2]
            x, y = self.board_cell_xy(r, c)
            img, nm = self.lift_token(x, y, 130)
            slots = [k for k in self.token_slots(g) if k not in taken]
            if slots and self.token_like(nm, t["name"]):
                taken.add(slots[0])
                self.bench_token(g, slots[0], True)
                self.drop_at(x, y - 130, *self.vis.bench_drag_xy(slots[0]))
                log(f"召唤物 {t['name']} 收回")
                continue
            # something else: back to its own cell as the moved camera shows it
            if nm:
                self.drop_at(x, y - 130, *self.vis.drag_xy(r, c))
                hit = self.vis.find(self.vis.ocr(self.dev.shot(), (260, 80, 1680, 820), scale=0.6), "点击取消")
                if hit:
                    self.dev.tap(hit[0], hit[1], wait=0.20)
            else:
                self.dev.touch_up()
                self.dev.stop.sleep(0.25)
            self.dismiss_inspect()
            log(f"召唤物 {t['name']} 已不在 {t['cell'][:2]}（读到={nm or '空'}）")

    def place_tokens(self, g: Dict[str, Any], rnd: int) -> None:
        todo = [t for t in getattr(self, "_tokens", []) if t["piece"] in g["pieces"] and t["piece"].get("loc") == "board"]
        g["tokens"] = []
        g["token_names"] = sorted({*g.get("token_names", []), *(t["name"] for t in todo)})
        slots = self.token_slots(g) if todo else []
        visited_slots: set = set()
        for k in slots:  # grows when the ledger had an operator and a summon mixed up
            if k in visited_slots:
                continue
            visited_slots.add(k)
            for _again in range(4):  # a stack leaves its next copy in the same slot
                if not todo:
                    break
                bx, by = (int(v) for v in self.vis.bench_xy(k))
                before = self.settled_shot(1.2)
                img, nm = self.lift_token(bx, by, 200)
                if not nm:  # empty slot
                    self.bench_token(g, k, False)
                    self.dev.touch_up()
                    self.dev.stop.sleep(0.25)
                    self.dismiss_inspect()
                    break
                same = [q for q in todo if self.token_like(nm, q["name"])]
                # two owners of the same summon: each one only goes into its own owner's range, the green tiles tell which
                same.sort(key=lambda q: not self.vis.greenish(img, self.vis.drag_xy(q["row"], q["col"])))
                t = same[0] if same else None
                if t is None or not self.tile_open(g, img, t["row"], t["col"]):
                    # home = the bench slot as the moved camera shows it (the plain slot position is a board tile there)
                    self.drop_at(bx, by - 200, *self.vis.bench_drag_xy(k))
                    self.dismiss_inspect()
                    # memory knows every operator's slot (token_slots skips them): what stands here is no operator of ours
                    cid = None if self.mem is not None else self.exact_op(g, nm)
                    self.bench_token(g, k, cid is None)
                    already_here = bool(cid and any(
                        q.get("loc") == "bench" and q.get("slot") == k and self.cat.base_of(q["id"]) == self.cat.base_of(cid)
                        for q in g["pieces"]
                    ))
                    p = None if already_here else next((
                        q for q in g["pieces"]
                        if cid and q.get("loc") == "bench" and q.get("slot") not in (None, k)
                        and int(q["slot"]) not in visited_slots
                        and self.cat.base_of(q["id"]) == self.cat.base_of(cid)
                    ), None)
                    if p:  # our own operator: the ledger has it in the slot where the summon waits
                        j = int(p["slot"])
                        p.update(slot=k, xy=[bx, by], real_xy=[bx, by], sure=True)
                        self.bench_token(g, j, True)
                        if j not in visited_slots and j not in slots:
                            slots.append(j)
                        log(f"★ 账本更正 {nm}: 备战区 {j} -> {k}，{j} 号位是召唤物")
                        break
                    log(f"[核对✗] 召唤物 {nm} 放回备战区" + (f"：目标格 ({t['row']},{t['col']}) 不能放" if t else "：不在方案里"))
                    if t:
                        self.audit.record_step(rnd=rnd, phase="token", action_name=f"召唤物 {t['name']}", model_output={"cell": [t["row"], t["col"], t["dir"]]}, expected={}, actual={}, verified=False, mismatch="目标格不能放", before_img=before, after_img=img)
                        todo.remove(t)
                    break
                px, py = (int(v) for v in self.vis.drag_xy(t["row"], t["col"]))
                self.drop_at(bx, by - 200, px, py)
                if self.vis.in_facing_mode(self.dev.shot(), (px, py)):
                    self.set_dir(px, py, t["dir"])
                after = self.settled_shot(2.0)
                sl = (slice(by - 60, by + 30), slice(max(0, bx - 45), bx + 45))
                gone = float(cv2.absdiff(before[sl], after[sl]).mean())
                # a stack (two 铁钳号) hardly changes its slot, so the target cell decides: refused drops change nothing there (0), placed ones 8 and more
                cx, cy = (int(v) for v in self.vis.normal_xy(t["row"], t["col"]))
                tl = (slice(cy - 60, cy), slice(cx - 26, cx + 26))
                came = float(cv2.absdiff(before[tl], after[tl]).mean())
                ok = came > 6.0 or gone > 15.0
                twin = None if ok else next((q for q in g["tokens"] if q["id"] == t["id"]), None)
                if twin:  # the one that stands there belongs to this tile: change places
                    x, y = self.board_cell_xy(*twin["cell"][:2])
                    _img, nm2 = self.lift_token(x, y, 130)
                    home = list(twin["cell"])
                    if self.token_like(nm2, t["name"]):
                        self.drop_at(x, y - 130, px, py)
                        self.settled_shot(1.5)
                        _img, nm2 = self.lift_token(bx, by, 200)
                        if self.token_like(nm2, t["name"]):
                            self.drop_at(bx, by - 200, *(int(v) for v in self.vis.drag_xy(home[0], home[1])))
                        else:
                            self.dev.touch_up()
                        after = self.settled_shot(2.0)
                        gone = float(cv2.absdiff(before[sl], after[sl]).mean())
                        ok = gone > 15.0
                        log(f"召唤物 {t['name']} 两只交换目标格")
                    else:
                        self.dev.touch_up()
                        self.dev.stop.sleep(0.25)
                        self.dismiss_inspect()
                todo.remove(t)
                self.bench_token(g, k, gone <= 15.0)
                if ok:
                    g["tokens"].append({"id": t["id"], "name": t["name"], "cell": [t["row"], t["col"], t["dir"]], "owner": t["piece"]["id"]})
                log(f"[核对{'✓' if ok else '✗'}] 召唤物 {t['name']} -> ({t['row']},{t['col']}) 槽位变化{gone:.0f} 目标格变化{came:.0f}")
                self.audit.record_step(rnd=rnd, phase="token", action_name=f"召唤物 {t['name']} -> ({t['row']},{t['col']},{t['dir'][0]})", model_output={"token": t["name"], "cell": [t["row"], t["col"], t["dir"]]},
                                       expected={"cell": [t["row"], t["col"]]}, actual={"slot_change": gone, "cell_change": came}, verified=ok, before_img=before, after_img=after)
                if not ok:
                    break
        for t in todo:
            log(f"[核对✗] 备战区没找到召唤物 {t['name']}")

    def fill_empty_deploy_slots(self, g: Dict[str, Any], cap: int = 8, planned_ids: Optional[set] = None) -> None:
        """Guarantee we never enter battle under-deployed when planned bench units exist."""
        img = self.dev.shot()
        left = self.vis.numrec(img, (1868, 564, 1914, 608))
        if left is None:
            on_board = sum(1 for p in g["pieces"] if p.get("loc") == "board")
            rem = max(0, int(cap) - on_board)
        else:
            rem = left % 10
        if rem <= 0:
            return
        bench = [
            p
            for p in g["pieces"]
            if p.get("loc") == "bench" and p.get("xy") and (planned_ids is None or id(p) in planned_ids)
        ]
        if not bench:
            return
        bench.sort(
            key=lambda p: -(self.cat.chess.get(p["id"], {}).get("tier", 1) + (3 if self.cat.is_golden(p["id"]) else 0))
        )
        for p in bench:
            if rem <= 0:
                break
            bx, by = int(p["xy"][0]), int(p["xy"][1])
            for tile_try in range(2):
                im = self.lift(bx, by, dy=200)
                tiles = self.vis.green_tiles(im)
                if not tiles:
                    self.put_back(bx, by, dy=200)
                    break
                tx, ty = tiles[min(tile_try, len(tiles) - 1)]
                try:
                    self.dev.drag_path(bx, by - 200, tx, ty, steps=10, interval=0.014)
                    self.dev.stop.sleep(0.10)
                finally:
                    self.dev.touch_up()
                ok_face = self.wait_facing(tx, ty)
                if ok_face:
                    self.set_dir(tx, ty, "RIGHT")
                    occ_cells = {tuple(q["cell"][:2]) for q in g["pieces"] if q is not p and q.get("loc") == "board" and q.get("cell")}
                    free_cells = [rc0 for rc0 in CELLS if rc0 not in occ_cells] or list(CELLS)
                    rc = min(
                        free_cells,
                        key=lambda rc0: (self.vis.drag_xy(rc0[0], rc0[1])[0] - tx) ** 2 + (self.vis.drag_xy(rc0[0], rc0[1])[1] - ty) ** 2,
                    )
                    nxy = self.vis.normal_xy(rc[0], rc[1])
                    p.update(loc="board", cell=[rc[0], rc[1], "RIGHT"], xy=list(nxy), real_xy=list(nxy), slot=None)
                    rem -= 1
                    log(f"兜底部署: {self.cat.name_of_op(p['id'])} -> {rc}R")
                    break

    def equip_all(self, g: Dict[str, Any]) -> None:
        if not self.equip_enabled:
            return
        # Only scan item row if we actually hold unequipped items
        free = [it for it in g.get("items", []) if not it.get("on")]
        if not free:
            return
        owned_ids = {it["id"] for it in free}
        scanned = []
        for k in range(len(ITEM_ROW)):
            x, y = self.vis.item_xy(k)
            img = self.lift(x, y, dy=115)
            has_hold = self.vis.is_holding_unit(img)
            nm = self.vis.read_drag_name(img) if has_hold else ""
            self.put_back(x, y, dy=115)
            if not has_hold or not nm:
                break
            iid = self.cat.resolve_item(nm)
            # Strict owned-item filter: prevent OCR noise from hallucinating unowned items like 维式重锤!
            if iid and iid in owned_ids:
                scanned.append({"id": iid, "name": self.cat.name_of_item(iid), "xy": [x, y], "on": None})
            else:
                # Check direct substring match against our owned unequipped items
                sub_hit = next(
                    (it["id"] for it in free if nm in self.cat.name_of_item(it["id"]) or self.cat.name_of_item(it["id"]) in nm),
                    None,
                )
                if sub_hit:
                    scanned.append({"id": sub_hit, "name": self.cat.name_of_item(sub_hit), "xy": [x, y], "on": None})
        if not scanned:
            return
        jobs = []
        for want, p in getattr(self, "_equips", []):
            it = next((q for q in scanned if q["id"] == want["id"] and not q.get("job")), None)
            if it and p in g["pieces"] and p.get("loc") == "board" and p.get("cell"):
                it["job"] = True
                jobs.append((it, p))
        self._equips = []
        for it, p in sorted(jobs, key=lambda j: -j[0]["xy"][0]):
            if it.get("on"):
                continue
            x, y = int(it["xy"][0]), int(it["xy"][1])
            img = self.lift(x, y, dy=115)
            nm = self.vis.read_drag_name(img)
            rid = self.cat.resolve_item(nm) if nm else None
            if rid != it["id"] and not (nm and (nm in it["name"] or it["name"] in nm)):
                self.put_back(x, y, dy=115)
                continue
            tx, ty = self.vis.drag_xy(p["cell"][0], p["cell"][1])
            try:
                self.dev.drag_path(x, y - 115, tx, ty, steps=10, interval=0.014)
                self.dev.stop.sleep(0.10)
            finally:
                self.dev.touch_up()
            self.dev.stop.sleep(0.24)
            if self.vis.in_facing_mode(self.dev.shot(), (tx, ty)):
                self.set_dir(tx, ty, p["cell"][2])
            it["on"] = p["id"]
            p.setdefault("item_ids", []).append(it["id"])
            log(f"穿戴装备: {it['name']} -> {self.cat.name_of_op(p['id'])}")
        g["items"] = [it for it in g.get("items", []) if it.get("on")] + [it for it in scanned if not it.get("on")]
        self.save_state(g)

    # ---------------- Formula Rules (garrisonFormula.js) & Suzuran Strategy Command ----------------
    def eval_formula(
        self,
        g: Dict[str, Any],
        scr: Dict[str, Any],
        st: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        f_cfg = self.focus.formula_cfg()
        m_cfg = self.focus.money_cfg()
        if not f_cfg and not m_cfg:
            return None

        cards = sorted(scr.get("cards", []), key=lambda c: c["x"])
        non_empty = [c for c in cards if not c.get("empty")]
        offer_cards = [c for c in non_empty if c.get("op") and c.get("cost") == 0]
        is_offer_mode = len(offer_cards) >= 2 or (len(offer_cards) == len(non_empty) and len(offer_cards) > 0)
        shop_slots: List[Optional[Dict[str, Any]]] = []
        shop_slot_cards: List[Optional[Dict[str, Any]]] = []
        offer_slots: List[Optional[Dict[str, Any]]] = []
        offer_slot_cards: List[Optional[Dict[str, Any]]] = []

        if is_offer_mode:
            for c in offer_cards[:3]:
                cid = self.cat.resolve_operator(c["name"], g, c.get("tier") or None, c.get("labels"))
                offer_slots.append({"kind": "chess", "id": cid, "price": 0} if cid else None)
                offer_slot_cards.append({"card": c, "cid": cid})
        else:
            for c in cards:
                if c.get("empty") or c["x"] in st.get("ban_buy_x", set()):
                    shop_slots.append(None)
                    shop_slot_cards.append(None)
                    continue
                if c.get("op"):
                    cid = self.cat.resolve_operator(c["name"], g, c.get("tier") or None, c.get("labels"))
                    if cid:
                        true_p = int(self.cat.chess[cid]["price"]) if cid in self.cat.chess else 3
                        ocr_p = c.get("cost")
                        price = true_p if (ocr_p is None or ocr_p < 1 or ocr_p > 8) else int(ocr_p)
                        c_eff = dict(c, cost=price)
                        shop_slots.append({"kind": "chess", "id": cid, "price": price})
                        shop_slot_cards.append({"card": c_eff, "cid": cid, "kind": "chess"})
                    else:
                        shop_slots.append(None)
                        shop_slot_cards.append(None)
                else:
                    iid = self.cat.resolve_item(c["name"])
                    if iid:
                        true_p = int(self.cat.items[iid]["price"]) if iid in self.cat.items else 2
                        ocr_p = c.get("cost")
                        price = true_p if (ocr_p is None or ocr_p < 1 or ocr_p > 6) else int(ocr_p)
                        c_eff = dict(c, cost=price)
                        shop_slots.append({"kind": "item", "id": iid, "price": price})
                        shop_slot_cards.append({"card": c_eff, "iid": iid, "kind": "item"})
                    else:
                        shop_slots.append(None)
                        shop_slot_cards.append(None)

        free_items = [it for it in g.get("items", []) if not it.get("on")]
        rnd = int(scr["round"]) if scr.get("round") is not None else int(g.get("round_done", 0) + 1)
        req = {
            "cmd": "formula_eval",
            "mode": self.mode_id,
            "round": rnd,
            "boss": g.get("boss"),
            "lp": int(scr["lp"]) if scr.get("lp") is not None else int(g.get("lp", 20)),
            "funds": int(scr["gold"]) if scr.get("gold") is not None else 0,
            "shopLevel": int(g.get("shop_level", 1)),
            "freeRefreshes": int(scr.get("free_refreshes") or (1 if scr.get("refresh_cost") == 0 else 0)),
            "bandId": g.get("band_id"),
            "focus": g.get("focus"),
            "disabledBonds": g.get("disabled_bonds", []),
            "layers": g.get("layers", {}),
            "formula": f_cfg,
            "money": m_cfg,
            "commandUsable": bool(g.get("band_id") == "band_gain" and not st.get("command_used")),
            "pieces": [
                {
                    "id": p["id"],
                    "at": self.cell_req(p) if p.get("loc") == "board" and p.get("cell") else None,
                    "item_ids": p.get("item_ids", []),
                }
                for p in g.get("pieces", [])
            ],
            "items": [it["id"] for it in free_items],
            "shopSlots": shop_slots,
            "offerSlots": offer_slots,
        }
        try:
            res = self.bridge.call(req)
            if not res.get("ok"):
                return None
            res["_shop_slot_cards"] = shop_slot_cards
            res["_offer_slot_cards"] = offer_slot_cards
            res["_free_items"] = free_items
            return res
        except Exception as e:
            log("formula_eval 异常:", repr(e)[:120])
            return None

    def use_band_command(self, g: Dict[str, Any], targets: Any, st: Dict[str, Any]) -> bool:
        """Drag Suzuran's portrait (1845, 360) onto live Hongxue-verified pixel of <获得时> target until cyan ring clears."""
        cand_list = targets if isinstance(targets, list) else ([targets] if targets else [])
        pieces = g.get("pieces", [])
        if not cand_list:
            return False
        img0 = self.dev.shot()
        if not self.vis.has_band_command_ready(img0):
            st["command_used"] = True
            return False

        # 12ms zero-lift live sync right before casting Suzuran -> immune to golden-merge cell shifts!
        if self.hx is not None:
            self.sync_state_zero_lift(g, img=img0, verbose=False)

        sx, sy = 1845, 360
        for target_info in cand_list:
            idx = int(target_info.get("pieceIdx", -1))
            if idx < 0 or idx >= len(pieces):
                continue
            p = pieces[idx]
            if p.get("loc") == "board" and p.get("cell"):
                nxy = self.board_cell_xy(p["cell"][0], p["cell"][1])
                rxy = p.get("real_xy")
                raw_pts: List[Tuple[int, int]] = []
                if rxy:
                    raw_pts.append((int(rxy[0]), int(rxy[1])))
                    raw_pts.append((int(rxy[0]), max(180, int(rxy[1]) - 26)))
                raw_pts.append((int(nxy[0]), int(nxy[1])))
                raw_pts.append((int(nxy[0]), max(180, int(nxy[1]) - 26)))
                for mc in p.get("merge_cells") or []:
                    if isinstance(mc, list) and len(mc) >= 2:
                        mxy = self.board_cell_xy(mc[0], mc[1])
                        raw_pts.append((int(mxy[0]), int(mxy[1])))
                pts = []
                for pt in raw_pts:
                    if all(abs(pt[0] - q[0]) > 14 or abs(pt[1] - q[1]) > 14 for q in pts):
                        pts.append(pt)
                tx, ty = pts[0]
            elif p.get("xy"):
                tx, ty = int(p["xy"][0]), int(p["xy"][1]) - 18
                pts = [(tx, ty), (tx, ty - 24)]
            else:
                continue

            for px, py in pts:
                try:
                    self.dev.touch_down(sx, sy, settle=0.10)
                    self.dev.drag_path(sx, sy, px, py, steps=14, interval=0.015)
                    self.dev.stop.sleep(0.14)
                finally:
                    self.dev.touch_up()

                consumed, after_im = self.dev.wait_until(lambda im: not self.vis.has_band_command_ready(im), timeout=1.20, poll=0.08)
                self.vis.reset_cache()
                if consumed:
                    st["command_used"] = True
                    p.pop("merge_cells", None)
                    self.audit.record_step(
                        rnd=g.get("round_done", 0) + 1,
                        phase="suzuran_cmd",
                        action_name=f"铃兰指令 -> {target_info.get('name')} @({px},{py})",
                        model_output=target_info,
                        expected={"cyan_ring_ready": False},
                        actual={"cyan_ring_ready": False, "xy": [px, py]},
                        verified=True,
                        before_img=img0,
                        after_img=after_im,
                    )
                    log(
                        f"★ [核对✓] 铃兰指令(已消环) -> {target_info.get('name')} @{(px, py)} "
                        f"({'刷免费刷新' if target_info.get('refresh') else '叠层'})"
                    )
                    self._emit_ui_telemetry(
                        g,
                        None,
                        {
                            "ts": ts(),
                            "round": g.get("round_done", 0) + 1,
                            "gold": None,
                            "lv": g.get("shop_level", 1),
                            "desc": f"策略·铃兰指令 -> {target_info.get('name')}",
                            "conf": 1.0,
                            "value": None,
                            "rtt_ms": 0.0,
                            "rule": "strategy",
                            "top": [{"desc": f"铃兰 -> {target_info.get('name')}", "prob": 1.0}],
                            "verified": True,
                        },
                        phase_label="prep",
                    )
                    return True
            log(f"铃兰指令尝试 {target_info.get('name')} @{(tx, ty)} 未消环，尝试下一个<获得时>候选")
            # Cancel any lingering command target-selection overlay before next attempt or economy click
            self.dev.tap(1580, 220, wait=0.15)
        after_miss = self.dev.shot()
        self.dev.tap(1580, 220, wait=0.15)
        self.dismiss_inspect()
        self.audit.record_step(
            rnd=g.get("round_done", 0) + 1,
            phase="suzuran_cmd",
            action_name="铃兰指令未消环",
            model_output={"candidates": cand_list},
            expected={"cyan_ring_ready": False},
            actual={"cyan_ring_ready": True},
            verified=False,
            mismatch="全部<获得时>候选均未消环",
            recovery="mark_dirty_for_resync",
            before_img=img0,
            after_img=after_miss,
        )
        g["dirty"] = True
        return False

    def exec_formula_intent(
        self,
        g: Dict[str, Any],
        f_act: Dict[str, Any],
        f_res: Dict[str, Any],
        scr: Dict[str, Any],
        st: Dict[str, Any],
    ) -> bool:
        t = f_act.get("t")
        why = f_act.get("why", "")
        rnd = int(scr["round"]) if scr.get("round") is not None else int(g.get("round_done", 0) + 1)

        if t == "g.buy":
            slot = int(f_act.get("slot", -1))
            entries = f_res.get("_shop_slot_cards", [])
            if slot < 0 or slot >= len(entries) or not entries[slot]:
                return False
            entry = entries[slot]
            card = entry["card"]
            is_item = entry.get("kind") == "item"
            c_cost = card.get("cost")
            if c_cost and scr.get("gold") is not None and int(scr["gold"]) < int(c_cost):
                return False
            ok, before, after = self.buy_card(card, scr.get("gold"), is_item=is_item)
            if not ok:
                st["ban_buy_x"].add(card["x"])
                log(f"公式动作失败 [{why}]，本轮屏蔽该槽位")
                return False
            if is_item:
                if entry.get("iid"):
                    g.setdefault("items", []).append({"id": entry["iid"], "name": card["name"], "on": None})
            else:
                cid = entry.get("cid")
                if cid:
                    self._occ_before = {piece_pos(p) for p in g["pieces"]}
                    known = [tuple(p["xy"]) for p in g["pieces"] if p.get("loc") == "bench" and p.get("xy")]
                    raw_xy = self.vis.bench_diff(before, after, known)
                    used_slots = {p.get("slot") for p in g["pieces"] if p.get("loc") == "bench" and p.get("slot") is not None}
                    bslot = None
                    if raw_xy is not None:
                        cands = [(abs(raw_xy[0] - self.vis.bench_xy(k)[0]), k) for k in range(len(BENCH_SLOTS)) if k not in used_slots]
                        if cands and min(cands)[0] < 70:
                            bslot = min(cands)[1]
                    if bslot is None:
                        bslot = self.free_bench_slot_idx(g)
                    xy = self.vis.bench_xy(bslot) if bslot is not None else raw_xy
                    g["pieces"].append({"id": cid, "loc": "bench", "xy": list(xy) if xy else None, "slot": bslot, "cell": None, "item_ids": [], "bought": rnd, "new": True})
                    if self.merge_after_buy(g, cid):
                        log("★ 合成精锐:", self.cat.name_of_op(cid))
            st["buys"] += 1
            log(f"R{rnd} 资金{scr['gold']} Lv{g['shop_level']} -> 公式：{why}")
            return True

        if t == "g.reward":
            idx = int(f_act.get("idx", -1))
            entries = f_res.get("_offer_slot_cards", [])
            if idx < 0 or idx >= len(entries) or not entries[idx]:
                return False
            entry = entries[idx]
            card = entry["card"]
            ok, before, after = self.buy_card(card, scr.get("gold"), is_item=False)
            if not ok:
                st["ban_buy_x"].add(card["x"])
                return False
            cid = entry.get("cid")
            if cid:
                self._occ_before = {piece_pos(p) for p in g["pieces"]}
                bslot = self.free_bench_slot_idx(g)
                xy = self.vis.bench_xy(bslot) if bslot is not None else None
                g["pieces"].append({"id": cid, "loc": "bench", "xy": list(xy) if xy else None, "slot": bslot, "cell": None, "item_ids": [], "bought": rnd, "new": True})
                self.merge_after_buy(g, cid)
            log(f"R{rnd} 公式三选一：{why}")
            return True

        if t == "g.sell":
            pidx = int(f_act.get("pieceIdx", -1))
            pieces = g.get("pieces", [])
            if pidx < 0 or pidx >= len(pieces):
                return False
            p = pieces[pidx]
            xy = p.get("xy") or (list(self.vis.normal_xy(p["cell"][0], p["cell"][1])) if p.get("cell") else None)
            if not xy:
                return False
            ok = self.sell_at(int(xy[0]), int(xy[1]), g, p)
            if ok and p in g["pieces"]:
                g["pieces"].remove(p)
                log(f"R{rnd} 公式出售：{why}")
            else:
                st["ban_sell_ids"].add(id(p))
                if p.get("mem_uid") is not None:
                    st["ban_sell_ids"].add(("uid", p["mem_uid"]))
                st["ban_sell_ids"].add(
                    ("pos", p["id"], p.get("loc"), p.get("slot"), tuple(p["cell"][:2]) if p.get("cell") else None)
                )
            return ok

        if t == "g.equip":
            # Use consumable item (玩偶 / 存折 / 通讯机 / 寻呼模块) during prep from stone shelf ITEM_ROW!
            iidx = int(f_act.get("itemIdx", -1))
            tidx = int(f_act.get("targetIdx", -1))
            free_items = f_res.get("_free_items", [])
            pieces = g.get("pieces", [])
            if iidx < 0 or iidx >= len(free_items) or tidx < 0 or tidx >= len(pieces):
                return False
            it = free_items[iidx]
            item_key = ("uid", it["mem_uid"]) if it.get("mem_uid") is not None else ("id", it["id"])
            item_miss = st.setdefault("item_miss", {})
            if item_miss.get(item_key, 0) >= 3:
                return False
            target = pieces[tidx]
            want_item_name = self.cat.name_of_item(it["id"])
            if target.get("loc") == "board" and target.get("cell"):
                tx, ty = self.vis.drag_xy(target["cell"][0], target["cell"][1])
            elif target.get("loc") == "bench" and target.get("slot") is not None:
                tx, ty = self.vis.bench_drag_xy(int(target["slot"]))
            elif target.get("xy"):
                tx, ty = int(target["xy"][0]), int(target["xy"][1])
            else:
                tx, ty = 960, 440
            # Scan stone shelf slots (ITEM_ROW, right-to-left); don't stop on a single empty gap (e.g. item in slot 1!)
            mem_fp_it = self.mem.state.state_fingerprint() if (self.mem is not None and self.mem.ready) else None
            found_slot = False
            empty_run = 0
            for k in range(len(ITEM_ROW)):
                ix, iy = self.vis.item_xy(k)
                self.dev.touch_down(ix, iy, settle=0.09)
                self.dev.drag_path(ix, iy, ix, iy - 130, steps=7, interval=0.013)
                self.dev.stop.sleep(0.18)
                im_lift = self.dev.shot()
                nm = self.vis.read_drag_name(im_lift)
                iid_read = self.cat.resolve_item(nm) if nm else None
                if iid_read == it["id"] or (nm and (want_item_name in nm or nm in want_item_name)) or (k == 0 and nm):
                    # Found item! Verify green target or nearest green tile if target is on board
                    if target.get("loc") == "board" and not self.vis.greenish(im_lift, (tx, ty)):
                        gt = self.vis.green_tiles(im_lift)
                        if gt:
                            tx, ty = min(gt, key=lambda pt: (pt[0] - tx) ** 2 + (pt[1] - ty) ** 2)
                    try:
                        self.dev.drag_path(ix, iy - 130, tx, ty, steps=9, interval=0.012)
                        self.dev.stop.sleep(0.06)
                    finally:
                        self.dev.touch_up()
                    found_slot = True
                    break
                # Not this slot -> put back cleanly
                self.dev.drag_path(ix, iy - 130, ix, iy, steps=4, interval=0.010)
                self.dev.touch_up()
                self.dev.stop.sleep(0.15)
                if not nm:
                    empty_run += 1
                    if empty_run >= 2 and k >= 2:
                        break
                else:
                    empty_run = 0
            self.dev.stop.sleep(0.25)
            self.vis.reset_cache()
            if not found_slot:
                item_miss[item_key] = item_miss.get(item_key, 0) + 1
                it["miss"] = item_miss[item_key]
                log(f"R{rnd} 未在石砖装备栏找到道具 {want_item_name}，暂缓装备（{it['miss']}/3）")
                if it["miss"] >= 3 and it in g.get("items", []):
                    g["items"].remove(it)
                    log(f"★ 本回合暂停尝试道具 {want_item_name}（石砖上未找到）")
                return False
            if self.mem is not None and self.mem.ready and mem_fp_it is not None:
                if not self.mem.wait_update(mem_fp_it, timeout=0.9, poll_s=0.05):
                    item_miss[item_key] = item_miss.get(item_key, 0) + 1
                    log(f"R{rnd} 道具 {want_item_name} 拖放到 {self.cat.name_of_op(target['id'])} @{(tx, ty)} 未生效（{item_miss[item_key]}/3）")
                    return False
                if want_item_name == "人事部记录":
                    # 人事部记录 refreshes the entire shop; wait briefly so 0x0132 new Siracusa cards settle
                    self.dev.stop.sleep(0.25)
                    self.vis.reset_cache()
            it["on"] = target["id"]
            target.setdefault("item_ids", []).append(it["id"])
            if want_item_name == "见钱眼开玩偶":
                st["pending"] = st.get("pending", 0) + 2
            log(f"R{rnd} 公式使用道具：{why} -> {self.cat.name_of_op(target['id'])} @{(tx, ty)}")
            return True

        return False

    def settled_shot(self, timeout: float = 2.5) -> np.ndarray:
        """A frame of a shop that stands still: two frames 90 ms apart with the same numbers at the same places."""
        t0 = time.perf_counter()
        img = self.dev.shot()
        key = self.vis.shop_key(img)
        while time.perf_counter() - t0 < timeout:
            self.dev.stop.sleep(0.09)
            img2 = self.dev.shot()
            k2 = self.vis.shop_key(img2)
            moved = float(cv2.absdiff(img[778:824, 60:1700], img2[778:824, 60:1700]).mean())
            if key is not None and k2 == key and moved < 2.0:
                return img2
            img, key = img2, k2
        return img

    # ---------------- Prep Round Loop ----------------
    def prep_round(self, g: Dict[str, Any], max_steps: int = 40, dry: bool = False) -> Dict[str, Any]:
        t_round = time.perf_counter()
        st: Dict[str, Any] = {
            "steps": 0,
            "buys": 0,
            "refreshes": 0,
            "ban_refresh": False,
            "ban_freeze": False,
            "ban_upgrade": False,
            "ban_buy_x": set(),
            "ban_sell_ids": set(),
            "command_usable": bool(g.get("band_id") == "band_gain"),
            "command_used": False,
            "total_fails": 0,
        }
        g["tmp_blocked"] = []
        for _p in g.get("pieces", []):
            _p.pop("_empty_slots", None)
        self.vis.reset_cache()

        # Wait up to 1.5s for shop panel slide-in animation so gold & cards are visible
        ok_gold, img0 = self.dev.wait_until(lambda im: self.vis.read_gold(im) is not None, timeout=1.5, poll=0.06)
        if ok_gold:
            self.dev.stop.sleep(0.08)
            img0 = self.dev.shot()
        if g.get("round_done", 0) == 0 and g.get("band_id") == "band_gain":
            save_debug(img0, "suzuran_r1")
        try:
            dx, dy = self.vis.update_cam(img0)
            if abs(dx) >= 4 or abs(dy) >= 4:
                self._hx_cell_centers = {}
                log(f"检测到镜头平移 ({dx:.0f}, {dy:.0f})，已清空旧帧格心缓存")
        except Exception:
            pass

        if self.mem is not None:
            # memory or nothing (12-09): wait for it; a buffer left over from the last match is dropped and re-found
            synced = False
            for _try in range(2):
                if not self.wait_mem("回合开始"):
                    break
                vis_rnd0 = self.vis.numrec(img0, ROUND_BOX)
                rnd_mem = self.mem.state.round_num
                if vis_rnd0 is not None and 1 <= vis_rnd0 <= 13 and rnd_mem > 0 and abs(rnd_mem - vis_rnd0) >= 2:
                    log(f"[MEM] 检测到旧局残留缓冲 (内存 R{rnd_mem} != 画面 R{vis_rnd0})，立即清空并后台重扫")
                    self.mem.reset_match(start_bg=True)
                    continue
                self.mem.sync_match_info(g, self.cat, self.focus)
                if rnd_mem >= BOSS_ROUND:
                    self.boss_camera(img0, rnd_mem)
                elif 0 < rnd_mem < BOSS_ROUND and abs(self.vis.cam[0]) > 20:
                    self.vis.cam = [0.0, 0.0]
                    self.vis.dcam = [0.0, 0.0]
                    self.vis._cam_ref_gray = None
                    self._hx_cell_centers = {}
                self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
                self.mem.sync_layers(g)
                synced = True
                break
            if not synced:
                log("[MEM] 内存没连上：这一轮休整不操作，暂停等它（不退回 OCR）")
                return {"mem_down": True}

        if not dry:
            rnd0 = (self.mem.state.round_num if (self.mem is not None and self.mem.ready) else None) or self.vis.numrec(img0, ROUND_BOX) or (g.get("round_done", 0) + 1)
            img_sync = self.dev.shot()
            self.boss_camera(img_sync, rnd0)
            self.sync_state_zero_lift(g, img=img_sync, verbose=False)  # names the map & homography cellCenters
            if self.mem is not None and self.mem.ready:
                self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
            if not g.get("info_seen"):
                self.read_match_info(g)
            self.read_enemies(g, rnd0)
            self.read_all_layers(g)
            self.vis.reset_cache()
        last_meta: Optional[Dict[str, Any]] = None
        last_formula: Optional[Dict[str, Any]] = None
        last_gold: Optional[int] = None
        rule_acts = blind = unread = 0
        owed: Optional[int] = None  # the policy's Refresh / EndRound that waits for the closing rules (v2n "late")
        for _ in range(max_steps + 24):
            self.dev.stop.check()
            t_step = time.perf_counter()
            img = self.settled_shot()
            mem_scr = None
            if self.mem is not None:
                if not self.mem_live() and not self.wait_mem("休整期"):
                    log("[MEM] 内存没恢复：这一轮休整不再操作（不退回 OCR）")
                    return {"mem_down": True}
                self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
                self.mem.sync_layers(g)
                # Ensure shop is visible (gold badge visible) before using mem_scr; promotion offer overlays hide gold!
                if self.vis.read_gold(img) is not None:
                    mem_scr = self.mem.build_scr(self.vis)
            if mem_scr is not None:
                scr = mem_scr
            elif self.mem is not None:
                scr = {"gold": None, "cards": [], "round": None}  # the shop is covered: wait below, read nothing off the screen
            else:
                scr = self.vis.read_prep_screen(img)
                self.read_layers(g, img)
            if st.get("froze"):
                scr["frozen"] = True
            t_vis = (time.perf_counter() - t_step) * 1000.0

            # Anti-interference: retry if gold briefly reads None during post-sell coin-roll animation
            if scr.get("gold") is None:
                self.dev.stop.sleep(0.16)
                g_retry = self.vis.read_gold(self.dev.shot())
                if g_retry is not None and self.mem is not None:
                    continue  # the shop is back on the screen: it is read from memory on the next pass
                if g_retry is not None:
                    scr["gold"] = g_retry
                else:
                    # no funds on the screen: this is not the shop. Never decide or end the round on it
                    ph_now, _ = self.vis.detect_phase(img)
                    if ph_now == "relogin":
                        save_debug(img, "relogin")
                        log("休整期检测到登录/唤醒界面，不自动重登，立即停止")
                        return {"relogin": True}
                    blind += 1
                    if blind > 12:
                        save_debug(img, "no_gold")
                        raise RuntimeError("休整期读不到资金，停止")
                    log(f"读不到资金，等商店画面（{blind}）")
                    self.close_enemies()
                    self.dev.stop.sleep(0.4)
                    continue

            # the frost over a frozen shop hides the names: they are still the ones read before
            if st.get("froze"):
                for c in scr["cards"]:
                    old = self._card_names.get(c["x"])
                    if old and not c["empty"]:
                        c.update(name=old["name"], labels=old["labels"], tier=old["tier"], op=old["op"])
            # every card for sale must have a name: the model cannot choose a card that it is not shown
            lost = [c for c in scr["cards"] if not c["empty"] and (c["op"] or c["cost"] is not None)
                    and not self.vis.is_slot_dark_empty(img, c["x"])
                    and not (self.cat.resolve_operator(c["name"], g, c.get("tier") or None, c.get("labels")) if c["op"] else self.cat.resolve_item(c["name"]))]
            if lost:
                unread += 1
                log(f"卡名认不出 {[(c['name'], c['cost']) for c in lost]}，重读（{unread}）")
                if unread >= 8:
                    save_debug(img, "card_unread")
                    raise RuntimeError("商店有认不出的卡，停在休整期")
                self.vis.reset_cache()
                self.dev.stop.sleep(0.3)
                continue
            unread = 0
            self._card_names = {c["x"]: dict(c) for c in scr["cards"] if not c["empty"]}

            # Anti-interference: re-verify sudden gold sparkle jumps (e.g. 1->10 or 7->70 right after sell)
            rnd_est = scr["round"] or (g.get("round_done", 0) + 1)
            g_cur = scr.get("gold")
            if mem_scr is None and g_cur is not None and (  # memory's funds are exact: never "corrected" from the screen
                (last_gold is not None and g_cur >= last_gold + 5) or (rnd_est <= 3 and g_cur > 12)
            ):
                self.dev.stop.sleep(0.14)
                g_re = self.vis.read_gold(self.dev.shot())
                if g_re is not None and g_re < g_cur:
                    log(f"金币闪烁纠偏: {g_cur} -> {g_re}")
                    scr["gold"] = g_re
            if scr.get("gold") is not None:
                last_gold = scr["gold"]

            # Always sync shop_level upward from actual visible shop slot count / maxed indicator
            if scr.get("min_level"):
                g["shop_level"] = max(int(g.get("shop_level", 1)), int(scr["min_level"]))

            rnd = scr["round"] or (g.get("round_done", 0) + 1)
            if scr.get("lp") is not None:
                if g.get("round_done", 0) == 0:
                    g["start_lp"] = max(1, scr["lp"])
                    g["lp"] = scr["lp"]
                elif rnd > g.get("round_done", 0) and g.get("hist_round", 0) < rnd - 1:
                    g["hist_round"] = rnd - 1
                    real = max(0, g.get("lp", scr["lp"]) - scr["lp"])
                    pr = g.get("pred") or {}
                    log(f"★ R{rnd - 1} 实际掉血 {real} | 模拟器预计 {pr.get('lost') if pr.get('round') == rnd - 1 else '无'}")
                    lost = max(0, g.get("lp", scr["lp"]) - scr["lp"]) / float(max(1, g.get("start_lp", 20)))
                    g.setdefault("history", []).append({"lost": lost, "leaks": max(0, g.get("lp", scr["lp"]) - scr["lp"])})
                    g["lp"] = scr["lp"]

            # 1. Evaluate Claude's garrisonFormula.js rules (if focus table has formula/money)
            f_res = self.eval_formula(g, scr, st)
            last_formula = f_res

            # 1a. Suzuran start-of-prep command on 奥斯塔 (gives free refreshes for THIS round!)
            if not dry and f_res and (f_res.get("cmdTargets") or f_res.get("cmdTarget")) and not st["command_used"]:
                if self.use_band_command(g, f_res.get("cmdTargets") or f_res.get("cmdTarget"), st):
                    continue

            # 1b. Immediate formula/money actions (玩偶 / 忍冬 / 贝洛内 / 通讯机 etc.)
            if not dry and owed is None and rule_acts < 24 and f_res and f_res.get("action"):
                if self.exec_formula_intent(g, f_res["action"], f_res, scr, st):
                    rule_acts += 1
                    self.book_gifts(g)
                    self.save_state(g)
                    continue

            prev = self.get_preview(g, rnd)
            obs, meta = self.pol.build_obs(
                g,
                scr,
                st,
                self.cat,
                self.focus,
                preview_vec=prev,
                ban_refresh=st["ban_refresh"],
                ban_freeze=st["ban_freeze"] or not self.allow_freeze,
                ban_upgrade=st["ban_upgrade"],
                ban_buy_x=st["ban_buy_x"],
                ban_sell_ids=st["ban_sell_ids"],
                formula_res=f_res,
            )
            last_meta = meta
            ans = self.pol.act(obs)
            act_idx = int(ans["action"])
            action = meta["acts"][act_idx] if act_idx < len(meta["acts"]) else meta["acts"][-1]
            desc = self.pol.describe_action(action, meta, self.cat)
            conf = ans.get("top", [[0, 0]])[0][1]
            if owed is not None:
                # the policy is not asked again after the closing rules: its Refresh / EndRound stands
                action = next((x for x in meta["acts"] if x[0] == owed), None)
                if action is None:
                    owed, rule_acts = None, 0
                    st["steps"] += 1
                    continue
                desc = self.pol.describe_action(action, meta, self.cat)
            rule_tag = f" [{ans['rule']}]" if ans.get("rule") else ""
            top_list = [
                {
                    "desc": self.pol.describe_action(meta["acts"][i], meta, self.cat),
                    "prob": round(float(p), 4),
                }
                for i, p in (ans.get("top") or [])
                if 0 <= i < len(meta["acts"])
            ]
            cur_decision = {
                "ts": ts(),
                "round": rnd,
                "gold": scr.get("gold"),
                "lv": g.get("shop_level", 1),
                "desc": desc,
                "conf": round(float(conf), 4),
                "value": round(float(ans.get("value", 0.0)), 3) if ans.get("value") is not None else None,
                "rtt_ms": round(float(ans.get("rtt_ms", 0.0)), 1),
                "rule": ans.get("rule") or ("formula" if owed is not None else "policy"),
                "top": top_list,
                "verified": None,
            }
            self._emit_ui_telemetry(g, scr, cur_decision, phase_label="prep")

            if dry:
                top_str = " | ".join(
                    f"{self.pol.describe_action(meta['acts'][i], meta, self.cat)}({p:.0%})"
                    for i, p in ans.get("top", [])
                    if i < len(meta["acts"])
                )
                f_hint = f" | 公式优先: {f_res['action']['why']}" if (f_res and f_res.get("action")) else ""
                log(
                    f"[DRY] R{rnd} 资金{scr['gold']} Lv{g['shop_level']} 升级{scr['up']} HP{scr['lp']} "
                    f"| 视觉{t_vis:.0f}ms 决策{ans['rtt_ms']:.0f}ms -> {desc} ({conf:.0%}{rule_tag}){f_hint} | Top3: {top_str}"
                )
                log(
                    "      商店:",
                    [(c["name"], c["cost"], "干员" if c["op"] else "装备") for c in scr["cards"] if not c["empty"]],
                )
                return g

            # 2. v2n late-rule hook: policy finished with this shop (Refresh or EndRound) -> buy 投资人 from refresh funds!
            if rule_acts < 24 and f_res and f_res.get("late") and f_res.get("lateAction") and action[0] in (K["Refresh"], K["EndRound"]):
                late_act = f_res["lateAction"]
                if self.exec_formula_intent(g, late_act, f_res, scr, st):
                    rule_acts += 1
                    # 人事部记录 refreshes the whole shop into the carrier's bond: clear stale `owed` (Refresh/EndRound)
                    # so formula_eval + policy evaluate the brand-new shop instead of immediately wiping it!
                    if late_act.get("t") == "g.equip" and "人事部记录" in str(late_act.get("why", "")):
                        owed, rule_acts = None, 0
                        st["ban_buy_x"].clear()
                        log("★ 人事部记录已刷新全店，取消挂起刷新并重新评估新商店")
                    else:
                        owed = action[0]
                    self.book_gifts(g)
                    self.save_state(g)
                    continue

            owed, rule_acts = None, 0
            st["steps"] += 1
            if action[0] == K["EndRound"]:
                cur_decision["verified"] = True
                self._emit_ui_telemetry(g, scr, None, phase_label="layout")
                log(f"R{rnd} 资金{scr['gold']} Lv{g['shop_level']} -> 结束采购 ({conf:.0%}, 视觉{t_vis:.0f}ms 决策{ans['rtt_ms']:.0f}ms)")
                break

            t_exec0 = time.perf_counter()
            pieces_backup = json.loads(json.dumps(g.get("pieces", [])))
            gold_before = scr.get("gold")
            lv_before = g.get("shop_level")
            mem_fp_before = self.mem.state.state_fingerprint() if (self.mem is not None and self.mem.ready) else None
            ok = self.execute_economy_action(g, action, meta, scr, st)
            t_exec = (time.perf_counter() - t_exec0) * 1000.0
            after_econ = self.dev.shot()
            if self.mem is not None and self.mem.ready and mem_fp_before is not None:
                mem_changed = self.mem.wait_update(mem_fp_before, timeout=1.2, poll_s=0.05)
                self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
                self.mem.sync_layers(g)
                gold_after = self.mem.state.funds
                if mem_changed:
                    ok = True
            else:
                gold_after = self.vis.read_gold(after_econ)
            if action[0] == K["Refresh"] and ok:
                st["ban_buy_x"].clear()
            if not ok:
                # Strict rollback: restore pieces snapshot & resync real visual state so we NEVER march on fake state!
                if self.mem is not None:  # the state is memory's, which already has the outcome
                    self.mem.sync_pieces_and_items(g, self.vis, self.board_cell_xy)
                else:
                    if not g.get("relabelled"):
                        g["pieces"] = pieces_backup
                    if self.hx is not None:
                        self.sync_state_zero_lift(g, img=after_econ, verbose=False)
            elif action[0] in (K["Buy"], K["TakeOffer"], K["Sell"]) and self.hx is not None:
                # Fast 12ms sync after buy/merge/sell so exact bench/merged cell is known immediately!
                self.book_gifts(g)
            self.audit.record_step(
                rnd=rnd,
                phase=f"econ_{KINDS[action[0]] if 0 <= action[0] < len(KINDS) else action[0]}",
                action_name=desc,
                model_output={"action": action, "desc": desc, "conf": round(float(conf), 3), "rule": ans.get("rule")},
                expected={"ok": True, "gold_before": gold_before, "lv_before": lv_before},
                actual={"ok": bool(ok), "gold_after": gold_after, "lv_after": g.get("shop_level")},
                verified=bool(ok),
                mismatch="" if ok else f"动作执行未生效: {desc}",
                recovery="none" if ok else "rollback_and_ban_slot",
                before_img=img,
                after_img=after_econ,
                obs_summary={"round": rnd, "gold": gold_before, "lv": lv_before, "lp": scr.get("lp")},
            )
            cur_decision["verified"] = bool(ok)
            self._emit_ui_telemetry(g, scr, None, phase_label="prep")
            log(
                f"R{rnd} 资金{scr['gold']} Lv{g['shop_level']} -> {desc} ({conf:.0%}{rule_tag}) "
                f"[视觉{t_vis:.0f}ms 决策{ans['rtt_ms']:.0f}ms 执行{t_exec:.0f}ms]{' [核对✓]' if ok else ' [核对✗ 已回退]'}"
            )
            self.save_state(g)
            if not ok:
                st["total_fails"] += 1
                # the same state goes back to the model, which asks for the same step again. A ban would change its mind
                st["fail_desc"] = st.get("fail_desc", []) + [desc]
                if st["fail_desc"].count(desc) < 3:
                    self.dev.stop.sleep(0.4)
                    self.vis.reset_cache()
                    continue
                save_debug(self.dev.shot(), "action_failed")
                log(f"⚠ 「{desc}」连续 3 次未生效，本回合屏蔽该动作并继续")
                # Ban ONLY the specific failing action instead of crashing or prematurely aborting the whole round!
                if action[0] == K["Upgrade"]:
                    st["ban_upgrade"] = True
                elif action[0] == K["Refresh"]:
                    st["ban_refresh"] = True
                elif action[0] == K["Buy"] and action[1] < len(meta["shop_map"]):
                    st["ban_buy_x"].add(meta["shop_map"][action[1]]["card"]["x"])
                elif action[0] == K["BuyItem"] and action[1] < len(meta["item_map"]):
                    st["ban_buy_x"].add(meta["item_map"][action[1]]["card"]["x"])
                elif action[0] == K["TakeOffer"] and action[1] < len(meta["offer_map"]):
                    st["ban_buy_x"].add(meta["offer_map"][action[1]]["card"]["x"])
                elif action[0] == K["Sell"] and action[1] < len(meta["pieces"]):
                    sp = meta["pieces"][action[1]]
                    st["ban_sell_ids"].add(id(sp))
                    if sp.get("mem_uid") is not None:
                        st["ban_sell_ids"].add(("uid", sp["mem_uid"]))
                    st["ban_sell_ids"].add(
                        ("pos", sp["id"], sp.get("loc"), sp.get("slot"), tuple(sp["cell"][:2]) if sp.get("cell") else None)
                    )
                elif action[0] == K["Freeze"]:
                    st["ban_freeze"] = True
                st["fail_desc"] = [d for d in st.get("fail_desc", []) if d != desc]
                if st["total_fails"] >= 6:
                    log("本回合失败次数达上限(6)，转入布阵")
                    break
                self.dev.stop.sleep(0.3)
                self.vis.reset_cache()
                continue

        if not dry and last_meta is not None:
            def end_command() -> None:
                if g.get("band_id") != "band_gain" or st["command_used"]:
                    return
                f_end = self.eval_formula(g, {"round": last_meta["round"], "gold": 0, "lp": last_meta["lp"], "cards": []}, st)
                if f_end and (f_end.get("cmdTargetsEnd") or f_end.get("cmdTargetEnd")):
                    if self.use_band_command(g, f_end.get("cmdTargetsEnd") or f_end.get("cmdTargetEnd"), st):
                        self.dev.stop.sleep(1.2)  # the new number flashes first
                        self.vis.reset_cache()
                        self.read_layers(g, self.dev.shot())

            end_command()
            self.read_all_layers(g)
            for attempt in range(2):
                self._layout_ok = not g["pieces"]
                self.arrange(
                    g,
                    last_meta["round"],
                    last_meta["deploy_cap"],
                    last_meta["smalls"],
                    keep_plan=(attempt > 0),
                )
                if self._layout_ok or self.hx is None:
                    break
                log(f"终检与摆位模型不一致，沿用原方案补齐未到位格（第 {attempt + 1} 次）")
                self.dev.stop.sleep(0.5)
            else:
                save_debug(self.dev.shot(), "layout_mismatch")
                self.save_state(g)
                log("⚠ 布阵终检仍有偏差，已保存截图并按当前最佳阵型开战（不中断对局）")
            try:
                self.equip_all(g)
            except Exception as e:
                log("装备步骤跳过:", repr(e)[:160])
            end_command()  # only if the first try did not take
            if last_meta["round"] <= BOSS_ROUND + 1:
                self.predict_fight(g, last_meta["round"], last_meta["deploy_cap"])
            g["round_done"] = last_meta["round"]
            self.save_state(g)
            self._emit_ui_telemetry(g, None, None, phase_label="battle")
            log(f"=== R{last_meta['round']} 休整完毕，总耗时 {time.perf_counter() - t_round:.2f}s ===")
        return g

    def review_layout(self, req: Dict[str, Any], res: Dict[str, Any], rnd: int) -> Dict[str, Any]:
        """The model's layout fought 32 times; when it leaks, other places and the bench are tried (second_look.py)."""
        if self.second is None or rnd < 4 or not res.get("placed") or (rnd < BOSS_ROUND and "pick" not in req):
            return res
        t0 = time.perf_counter()
        try:
            v = self.second.review(req, res)
        except Exception as e:
            log("多种子复核跳过:", repr(e)[:160])
            return res
        if v["base"] is None:
            log("多种子复核跳过: 模拟没有结果")
            return res
        name = lambda i: self.cat.name_of_op(req["pieces"][i]["id"])
        done = "保留模型的阵" if v["swap"] is None else ("同样的人换站位" if v["swap"][0] == v["swap"][1] else f"{name(v['swap'][1])} 换下 {name(v['swap'][0])}")
        line = lambda x: " ".join(f"{name(q['i'])}@{q['row']},{q['col']}{q['dir'][0]}" for q in x["placed"])
        log(f"★ 多种子复核 R{rnd}: 模型的阵{'平均漏' if rnd < BOSS_ROUND else '代价(掉血+击杀秒数/30+输10)'} {v['base']:.2f} -> {v['best']:.2f}，{done} ({time.perf_counter() - t0:.0f}s)", f"| 模型原阵: {line(res)}" if v["swap"] else "")
        return v["res"]

    def predict_fight(self, g: Dict[str, Any], rnd: int, cap: int) -> None:
        """What the simulator expects of the board that now stands in the client. Compared with the real loss a round later."""
        try:
            req = {
                "cmd": "fight", "ops": self.account_ops, "noTactical": True, "mode": self.mode_id, "stage": g.get("stage_guess"), "round": rnd, "boss": g.get("boss"), "deployCap": cap,
                "focus": g.get("focus"), "layers": g.get("layers", {}), "lp": g.get("lp", 20), "bandId": g.get("band_id"),
                "shopLevel": int(g.get("shop_level", 1)), **self.wave_req(g, rnd),
                "pieces": [{"id": p["id"], "item_ids": p.get("item_ids", []), **({"at": self.cell_req(p)} if p.get("loc") == "board" and p.get("cell") else {})} for p in g["pieces"]],
            }
            req["tokens"] = [{"i": i, "id": t["id"], "row": t["cell"][0], "col": t["cell"][1], "dir": t["cell"][2]}
                             for t in g.get("tokens", []) for i in [next((k for k, p in enumerate(g["pieces"]) if p["id"] == t["owner"] and p.get("loc") == "board"), -1)] if i >= 0]
            r = self.bridge.call(req)
            g["pred"] = {"round": rnd, "lost": r.get("lost"), "leaks": r.get("leaks"), "deaths": r.get("deaths")}
            many = self.second.leaks(req, range(301, 317)) if self.second is not None and rnd < BOSS_ROUND else []
            if rnd >= BOSS_ROUND:
                f16 = self.second.fights(req, range(301, 317)) if self.second is not None else [r]
                n = max(1, len(f16))
                g["pred"]["lost"] = f"{sum(x['lost'] for x in f16) / n:.1f}"
                log(f"★ 模拟器预计 R{rnd} 首领战: 赢 {sum(bool(x.get('win')) for x in f16)}/{len(f16)} 掉血 {g['pred']['lost']} 击杀用时 {sum(x.get('secs') or 0 for x in f16) / n:.0f}s（上限 240s，实机输出偏低）")
            if many:
                g["pred"]["lost"] = f"{sum(many) / len(many):.1f}（16 次: {' '.join(map(str, sorted(many)))}）"
            log(f"★ 模拟器预计 R{rnd}: 平均漏 {g['pred']['lost']} | 单次: 漏 {r.get('leaks')} 倒下 {r.get('deaths')} 击杀 {r.get('killed')}/{r.get('total')}")
            with open(os.path.join(self.audit.run_dir, "fights.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"req": req, "sim": r}, ensure_ascii=False) + "\n")
        except Exception as e:
            log("预测战斗跳过:", repr(e)[:160])

    def battle_frame(self, g: Optional[Dict[str, Any]], img: np.ndarray) -> None:
        if self.mem is not None and self.mem.ready:
            try:
                self.mem.poll()
            except Exception:
                pass
        now = time.perf_counter()
        if now - getattr(self, "_bt", 0.0) >= 1.5:
            self._bt, self._bn = now, getattr(self, "_bn", 0) + 1
            cv2.imwrite(os.path.join(self.audit.run_dir, f"r{(g or {}).get('round_done', 0):02d}_battle{self._bn:04d}.jpg"),
                        cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])

    # ---------------- Opening: Briefing & Strategy Selection ----------------
    def handle_briefing(self) -> Dict[str, Any]:
        """Parse 确认本局信息: Boss + 2 core groups -> click optimal group + confirm."""
        boss, boss_read, boss_txt = "boss_1", False, ""
        groups: List[List[str]] = [[], []]
        # Wait up to 4.5s for fade-in so both core groups and boss name are clearly readable
        for attempt in range(10):
            self.dev.stop.sleep(0.45 if attempt == 0 else 0.40)
            img = self.dev.shot()
            boss_txt = "".join(t for _, _, t in self.vis.ocr(img, (1330, 480, 1900, 690)))
            b = self.cat.resolve_boss(boss_txt)
            if b:
                boss, boss_read = b, True
            g_cur: List[List[str]] = []
            for x0, x1 in ((40, 680), (700, 1330)):
                names = [t.strip() for _, _, t in self.vis.ocr(img, (x0, 420, x1, 760))]
                grp = [bid for n in names if (bid := self.cat.resolve_bond(n)) and self.cat.bonds[bid]["isCore"]]
                # Deduplicate preserving order
                grp = list(dict.fromkeys(grp))
                g_cur.append(grp)
            if len(g_cur[0]) >= 3 or len(g_cur[1]) >= 3:
                groups = g_cur
                if boss_read:
                    break
        if not boss_read:
            log(f"开局情报没读到首领（{boss_txt[:30]!r}），先按 {boss}，R1 从本局信息再读")

        k = self.focus.pick_covenant_group(boss, groups)
        if not groups[0] and not groups[1]:
            save_debug(self.dev.shot(), "briefing_empty")
        active_cores = groups[k] if (k < len(groups) and groups[k]) else [b for b, r in self.cat.bonds.items() if r["isCore"]]
        disabled = [b for b, r in self.cat.bonds.items() if r["isCore"] and b not in active_cores]
        focus_main, focus_second = self.focus.pick_main_and_second(boss, active_cores, disabled)
        band_id, band_name = self.focus.pick_band(boss, self.cat)

        log(
            f"开局情报: 首领={self.cat.bosses.get(boss, {}).get('name', boss)} | "
            f"两组={[ [self.cat.name_of_bond(b) for b in grp] for grp in groups ]} | "
            f"选第{k + 1}组 | 主盟约={self.cat.name_of_bond(focus_main or '')} | 目标策略={band_name or '默认'}"
        )
        self.dev.tap((350, 995)[k], 560, wait=0.45)
        self.dev.tap(1685, 988, wait=1.5)
        if self.mem is not None:
            self.mem.reset_match(start_bg=False)
        g = self.new_state(boss, focus_main, focus_second, active_cores, disabled, band_id=band_id)
        self.save_state(g)
        return g

    def _load_strat_cache(self) -> Dict[str, Any]:
        try:
            with open(STRAT_CACHE_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_strat_cache(self, cache: Dict[str, Any]) -> None:
        try:
            with open(STRAT_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _read_strategy_panel_info(self, img: np.ndarray) -> Tuple[str, str, str]:
        """Read (name, effect_name, full_text) from the right strategy detail panel."""
        panel = sorted(self.vis.ocr(img, (1440, 420, 1920, 760)), key=lambda it: (it[1], it[0]))
        if not panel:
            return "", "", ""
        full_text = " ".join(t for _x, _y, t in panel)

        # Effect name appears inside 【...】 around y≈650..740
        effect = ""
        for _x, y, t in panel:
            m = re.search(r"【([^】]+)】", t)
            if m:
                effect = m.group(1).strip()
                break

        # Strategy name sits between TEAM ID (y≈536) and INTRO (y≈627), centered at y≈576.
        # Support both Chinese names (e.g. 杰西卡, “变形者集群”) and English names (Touch, Pith, Misery, Mechanist).
        def _is_noise(txt: str) -> bool:
            up = txt.upper().replace(" ", "")
            if not up or up.isdigit():
                return True
            if any(k in txt for k in ("生命", "初始", "通过", "【", "】", "被动", "拖拽", "效果")):
                return True
            if up in ("TEAMID", "TEAM", "INTRO", "INIIRO", "INTBO", "INTAO", "INFO", "STRATEGY"):
                return True
            return False

        name_cands: List[Tuple[float, str]] = []
        for _x, y, t in panel:
            if 510 < y < 645 and not _is_noise(t):
                # Prefer text closest to the canonical name y=576
                name_cands.append((abs(y - 576.0), t.strip()))
        if not name_cands:
            # Wider fallback inside 480..650 (Chinese text only)
            for _x, y, t in panel:
                if 480 < y < 650 and any("\u4e00" <= ch <= "\u9fff" for ch in t) and not _is_noise(t):
                    name_cands.append((abs(y - 576.0), t.strip()))
        name_cands.sort(key=lambda it: it[0])
        name = name_cands[0][1] if name_cands else ""
        return name, effect, full_text

    def _read_strategy_panel_name(self, img: np.ndarray) -> str:
        name, _effect, _full = self._read_strategy_panel_info(img)
        return name

    def _matches_strategy(
        self,
        info: Tuple[str, str, str],
        target_name: str,
        target_effect: str = "",
    ) -> bool:
        norm = lambda s: re.sub(r"[\s“”\"'·・\-—_【】\[\]()（）]", "", s or "").lower()
        tn = norm(target_name)
        te = norm(target_effect)
        nm_raw, eff_raw, full_raw = info
        nm = norm(nm_raw)
        eff = norm(eff_raw)
        full = norm(full_raw)

        # 1. Direct name match
        if tn and nm:
            if tn == nm or (len(tn) >= 2 and tn in nm) or (len(nm) >= 2 and nm in tn):
                return True
        # 2. Direct effectName match (e.g. 集结指示 for 杰西卡) — double insurance if name OCR garbles
        if te and len(te) >= 3:
            if (eff and (te in eff or eff in te)) or (te in full):
                return True
        # 3. Fuzzy name match (handles 1-char OCR typo like 杰西卡 -> 杰西下) if no other band matches better
        if tn and nm and len(tn) >= 3:
            ratio = difflib.SequenceMatcher(None, tn, nm, autojunk=False).ratio()
            if ratio >= 0.66:
                best_other = max(
                    (
                        difflib.SequenceMatcher(None, norm(b.get("name", "")), nm, autojunk=False).ratio()
                        for b in self.cat.bands.values()
                        if norm(b.get("name", "")) != tn
                    ),
                    default=0.0,
                )
                if ratio > best_other + 0.05:
                    return True
        return False

    def handle_strategy_select(self, g: Optional[Dict[str, Any]]) -> None:
        boss = (g or {}).get("boss") or "boss_1"
        band_id, target_name = self.focus.pick_band(boss, self.cat)
        target_effect = str((self.cat.bands.get(band_id or "") or {}).get("effectName") or "")
        if not target_name:
            self.dev.tap(1075, 370, wait=0.4)
            self.dev.tap(1680, 992, wait=1.0)
            return

        # Wait briefly for strategy screen fade-in
        self.dev.stop.sleep(0.50)

        # Check if right detail panel is already open (e.g. from previous tap)
        info_now = self._read_strategy_panel_info(self.dev.shot())
        if self._matches_strategy(info_now, target_name, target_effect):
            log(f"已选中目标策略: {info_now[0] or info_now[1]}，直接确认")
            self.dev.tap(1680, 992, wait=1.2)
            return

        # Open right detail panel first so grid is always in canonical shifted coordinates [680, 890, 1100, 1310].
        # Retry up to 3 times in case screen fade-in swallowed the first tap.
        for _attempt in range(3):
            if info_now[0] or info_now[1]:
                break
            self.dev.tap(1075, 356, wait=0.45)
            info_now = self._read_strategy_panel_info(self.dev.shot())
            if self._matches_strategy(info_now, target_name, target_effect):
                log(f"首格命中目标策略: {info_now[0] or info_now[1]}")
                self.dev.tap(1680, 992, wait=1.2)
                return

        def _scroll_down() -> None:
            # Slower drag with hold_end=0.12 kills Unity ScrollRect fling inertia (~2.3 rows/page, guaranteed overlap)
            self.dev.swipe(1000, 860, 1000, 380, ms=420, wait=0.35, hold_start=0.05, hold_end=0.12)

        def _scroll_up(n: int) -> None:
            for _ in range(max(1, n)):
                self.dev.swipe(1000, 340, 1000, 880, ms=360, wait=0.25, hold_start=0.04, hold_end=0.10)

        # Fast path: check cached (page, gx, gy) on shifted grid
        cache = self._load_strat_cache()
        if target_name in cache:
            page_c, gx, gy = cache[target_name]
            for _ in range(int(page_c)):
                _scroll_down()
            self.dev.tap(gx, gy, wait=0.45)
            info = self._read_strategy_panel_info(self.dev.shot())
            if self._matches_strategy(info, target_name, target_effect):
                log(f"快速命中缓存策略: {info[0] or info[1]} @page={page_c} ({gx},{gy})")
                self.dev.tap(1680, 992, wait=1.2)
                return
            log(f"缓存策略未命中 (读到={info[0] or '空'}/{info[1] or '空'})，转入网格扫描")
            # Scroll back up to the very top before full scan
            _scroll_up(int(page_c) + 2)

        shifted_x = [680, 890, 1100, 1310]
        seen_all: List[str] = []
        prev_page_sig: Tuple[str, ...] = ()
        for page in range(10):
            page_names: List[str] = []
            for gy in STRAT_GRID_Y:
                for gx in shifted_x:
                    self.dev.stop.check()
                    self.dev.tap(gx, gy, wait=0.30)
                    info = self._read_strategy_panel_info(self.dev.shot())
                    nm_lbl = info[0] or info[1]
                    if nm_lbl:
                        page_names.append(nm_lbl)
                        if nm_lbl not in seen_all:
                            seen_all.append(nm_lbl)
                    if self._matches_strategy(info, target_name, target_effect):
                        cache[target_name] = [page, gx, gy]
                        self._save_strat_cache(cache)
                        log(f"找到目标策略: {nm_lbl} @page={page} ({gx},{gy}) [已缓存]")
                        self.dev.tap(1680, 992, wait=1.2)
                        return
            page_sig = tuple(page_names)
            if page >= 2 and page_sig and page_sig == prev_page_sig:
                break
            prev_page_sig = page_sig
            _scroll_down()

        save_debug(self.dev.shot(), "strat_not_found")
        log(f"未在列表中找到策略 {target_name}({target_effect or '-'}) [已扫到 {len(seen_all)} 个: {seen_all[:20]}]，确认当前选中项")
        self.dev.tap(1680, 992, wait=1.2)

    def card_of_text(self, text: str) -> Tuple[Optional[Dict[str, Any]], float]:
        """The draft card (bounty / tactic / item) a column of screen text belongs to, and how sure that is."""
        import difflib

        zh = lambda t: "".join(ch for ch in t if "\u4e00" <= ch <= "\u9fff")
        txt, best, top = zh(text), None, 0.0
        for c in self.cat.raw.get("choiceCards") or []:
            if not c.get("draft"):
                continue
            sc = difflib.SequenceMatcher(None, zh(c.get("desc", "")), txt, autojunk=False).ratio()
            if c.get("enemy"):
                sc += 1.5 if zh(c["enemy"]) and zh(c["enemy"]) in txt else 0.0
                sc += 0.2 if zh(c["name"]) in txt else 0.0
            elif zh(c["name"]) in txt:
                sc += 1.0
            if sc > top:
                best, top = {"kind": c["kind"], "id": c["id"], "name": c["name"], "enemy": c.get("enemy", ""), "rounds": c.get("rounds", 0)}, sc
        for nm, iid in self.cat.item_by_name.items():
            if len(zh(nm)) >= 2 and zh(nm) in txt and 1.0 + 0.1 * len(zh(nm)) > top:
                best, top = {"kind": "item", "id": iid, "name": nm}, 1.0 + 0.1 * len(zh(nm))
        return best, top

    def handle_tactical_choice(self, g: Dict[str, Any], items: List[Tuple[float, float, str]]) -> bool:
        """Three cards, one pick: the simulator's own card rule (botPickCard) decides, as it did in training."""
        cols = [480, 960, 1440]
        cards: List[Optional[Dict[str, Any]]] = [None] * 3
        texts = [""] * 3
        img = None
        for _ in range(4):
            self.dev.stop.sleep(0.45)
            img = self.dev.shot()
            texts = [""] * 3
            for x, y, t in sorted(self.vis.ocr(img, (200, 250, 1720, 860)), key=lambda q: q[1]):
                texts[min(range(3), key=lambda i: abs(cols[i] - x))] += t
            found = [self.card_of_text(t) for t in texts]
            cards = [c if sc >= 0.9 else None for c, sc in found]
            if all(cards):
                break
        rnd = int(g.get("round_done", 0)) + 1
        n = self._choice_shots = getattr(self, "_choice_shots", 0) + 1
        self.audit._save_png(img, f"r{rnd:02d}_choice{n}.png")
        if not any(cards):
            log("三选一没有一张卡能识别:", texts)
            g["choice_fail"] = g.get("choice_fail", 0) + 1
            return False
        res = self.bridge.call({
            "cmd": "pick_card", "mode": self.mode_id, "round": rnd, "stage": g.get("stage_guess"), "boss": g.get("boss"),
            "focus": g.get("focus"), "smalls": g.get("smalls", []), "formula": self.focus.formula_cfg(), "lp": g.get("lp", 20), "layers": g.get("layers", {}),
            "pieces": [{"id": p["id"], **({"at": self.cell_req(p)} if p.get("loc") == "board" and p.get("cell") else {})} for p in g["pieces"]],
            "cards": [c and {"kind": c["kind"], "id": c["id"]} for c in cards], **self.wave_req(g, rnd),
        })
        i = int(res.get("idx", -1)) if res.get("ok") else -1
        if i < 0:
            log("选牌规则没有给出结果:", str(res)[:200])
            i = next(k for k, c in enumerate(cards) if c)
        show = [(c["name"] + (f"({c['enemy']})" if c.get("enemy") else "")) if c else f"?{t[:12]}" for c, t in zip(cards, texts)]
        log(f"★ 三选一 R{rnd}: {' / '.join(show)} -> 模拟器规则选第 {i + 1} 张")
        cx = cols[i]
        self.dev.tap(cx, 520, wait=0.5)
        self.audit._save_png(self.dev.shot(), f"r{rnd:02d}_choice{n}_tap.png")
        self.dev.tap(cx, 740, wait=0.8)
        gone, img = self.dev.wait_until(lambda im: self.vis.detect_phase(im)[0] not in ("tactical_choice", "unknown"), timeout=4.0, poll=0.15)
        if not gone:
            self.audit._save_png(img, f"r{rnd:02d}_choice{n}_stuck.png")
            return False
        c = cards[i]
        if c and c["kind"] == "bounty":
            g.setdefault("bounties", []).append({"id": c["id"], "from": rnd, "to": rnd + max(1, int(c.get("rounds") or 1)) - 1})
        g["choice_fail"] = 0
        self.save_state(g)
        return True

    # ---------------- Full Match Autonomous Loop ----------------
    def play_match(self, g: Optional[Dict[str, Any]] = None, stall_sec: float = 900.0) -> str:
        last_progress = time.perf_counter()
        if g is None:
            g = self.load_state()

        while True:
            self.dev.stop.check()
            if time.perf_counter() - last_progress > stall_sec:
                save_debug(self.dev.shot(), "stalled")
                log("长时间无进展，停止")
                return "stalled"

            img = self.dev.shot()
            phase, info = self.vis.detect_phase(img)

            if phase == "prep":
                rnd = info.get("round")
                if g is None or (rnd == 1 and g.get("round_done", 0) >= 1):
                    # New match (or mid-match attach): ensure we NEVER skip R1 due to stale previous state!
                    boss = "boss_12"
                    active_cores = [b for b, r in self.cat.bonds.items() if r["isCore"]]
                    fm, fs = self.focus.pick_main_and_second(boss, active_cores, [])
                    bid, _ = self.focus.pick_band(boss, self.cat)
                    g = self.new_state(boss, fm, fs, active_cores, [], band_id=bid)
                if rnd is None or rnd > g.get("round_done", 0):
                    res_prep = self.prep_round(g, dry=False)
                    if isinstance(res_prep, dict) and res_prep.get("relogin"):
                        return "relogin"
                    if isinstance(res_prep, dict) and res_prep.get("mem_down"):
                        # paused: no Ready, nothing played on a guess; the next pass waits for memory again
                        # (the stall guard stops the agent after stall_sec without progress; the alert went out at 60 s)
                        continue
                    self.dev.tap(READY_BTN[0], READY_BTN[1], wait=0.35)
                    last_progress = time.perf_counter()
                else:
                    self.dev.tap(READY_BTN[0], READY_BTN[1], wait=0.35)
                continue

            if phase == "confirm_ready":
                # Confirm ready dialog (even with leftover funds)
                self.dev.tap(860, 602, wait=0.12)
                self.dev.tap(1410, 728, wait=0.35)
                continue

            if phase == "relogin":
                save_debug(img, "relogin")
                log("登录认证已失效（账号可能在别处登录），不自动重登，停止")
                return "relogin"

            if phase == "tactical_choice":
                if g is None:
                    g = self.new_state("boss_12", "siracusaShip", "swiftShip", [], [])
                if self.handle_tactical_choice(g, info.get("items", [])):
                    last_progress = time.perf_counter()
                elif g.get("choice_fail", 0) >= 3:
                    return "choice_unknown"
                continue

            if phase == "briefing":
                g = self.handle_briefing()
                last_progress = time.perf_counter()
                continue

            if phase == "strategy_select":
                if g is not None and g.get("round_done", 0) > 0:
                    g = None
                self.handle_strategy_select(g)
                last_progress = time.perf_counter()
                continue

            if phase == "diy_squad":
                self.dev.tap(1685, 985, wait=0.6)
                last_progress = time.perf_counter()
                continue

            if phase == "facing":
                # Cancel stale facing mode
                hit = self.vis.find(self.vis.ocr(img, (260, 80, 1680, 820), scale=0.6), "点击取消")
                if hit:
                    self.dev.tap(hit[0], hit[1], wait=0.2)
                continue

            if phase == "holding":
                self.dev.touch_up()
                self.dev.stop.sleep(0.2)
                continue

            if phase == "result":
                hit = self.vis.find(info.get("items", []), "返回主页")
                if g is None:
                    # Leftover result screen from a previous run -> dismiss and start our new game!
                    log("检测到上一局残留结算页，点击返回主页后开始新局")
                    self.dev.tap(hit[0] if hit else 1673, hit[1] if hit else 990, wait=1.4)
                    last_progress = time.perf_counter()
                    continue
                win = bool(info.get("win"))
                res_src = "vis"
                mem_res: Optional[Dict[str, Any]] = None
                if self.mem is not None:
                    mem_res = self.mem.read_match_result(
                        dump_path=os.path.join(LOG_DIR, "settle_pkts.jsonl"),
                        vis_hint={"win": win, "banner": info.get("banner", "")},
                    )
                    if mem_res.get("win") is not None:
                        win = bool(mem_res["win"])
                        res_src = str(mem_res.get("source") or "mem")
                save_debug(img, "result")
                rnd_tag = f"R{mem_res['round_num']} LP={mem_res['lp']} " if (mem_res and mem_res.get("round_num")) else ""
                log("===== 本局结束:", "★★★ 通关 ★★★" if win else "失败", f"({rnd_tag}src={res_src}) =====")
                g["result"] = "win" if win else "lose"
                if mem_res is not None:
                    g["mem_result"] = {
                        "source": res_src,
                        "round_num": mem_res.get("round_num"),
                        "lp": mem_res.get("lp"),
                        "unknown_cmds": mem_res.get("unknown_cmds"),
                    }
                self.save_state(g)
                if self.mem is not None:
                    self.mem.reset_match(start_bg=False)
                if hit:
                    self.dev.tap(hit[0], hit[1], wait=1.2)
                return "win" if win else "lose"

            if phase == "battle":
                # Fast poll during battle so next prep starts within ~0.3s
                self.battle_frame(g, img)
                self.dev.stop.sleep(0.25)
                continue

            if phase == "lobby":
                hit = self.vis.find(info.get("items", []), "开始模拟", "独立模拟", "断线重连")
                page = "".join(t for _, _, t in self.vis.ocr(img)) if hit else ""
                if hit and "开始模拟" in hit[2]:
                    lv = "".join(ch for _, _, t in self.vis.ocr(img, (10, 1000, 220, 1060)) for ch in t if ch.isdigit())
                    if not lv:
                        lv = next(("".join(ch for ch in t if ch.isdigit()) for _, y, t in self.vis.ocr(img, (1130, 380, 1900, 700)) if "规程" in t and 440 < y < 560), "")
                    want_lv = self.mode_id.rsplit("_", 1)[-1]
                    if not self._solo:
                        log("难度页不是本程序从“独立模拟”进来的，先退回大厅")
                        self.dev.tap(75, 58, wait=1.2)
                        continue
                    if want_lv not in lv:
                        log(f"当前难度读到 {lv or '空'}，不是规程 {want_lv}，停止")
                        return "wrong_level"
                    self._solo = False
                elif hit and "独立模拟" in hit[2]:
                    if "个人模拟" not in page:
                        log("大厅不是“个人模拟”，不点击，停止（只打单人）")
                        return "not_solo"
                    self._solo = True
                if hit:
                    log(f"大厅点击: {hit[2]}")
                    if "开始模拟" in hit[2] or "独立模拟" in hit[2]:
                        g = None
                    self.dev.tap(hit[0], hit[1], wait=0.60)
                    # Wait until a real next screen loads (ignore transient 'unknown' fade frames!) so Briefing is NEVER skipped!
                    if "开始模拟" in hit[2]:
                        for _ in range(16):
                            self.dev.stop.sleep(0.35)
                            ph2, _ = self.vis.detect_phase(self.dev.shot())
                            if ph2 in ("briefing", "strategy_select", "diy_squad", "prep"):
                                break
                    else:
                        self.dev.stop.sleep(0.85)
                    last_progress = time.perf_counter()
                else:
                    self.dev.stop.sleep(0.5)
                continue

            # Generic popups / unknown
            hit = self.vis.find(info.get("items", []), *GENERIC_BUTTONS)
            if hit:
                page = "".join(t for _, _, t in self.vis.ocr(img))
                if any(w in page for w in ("源石", "理智", "合成玉", "购买", "支付", "充值", "寻访", "采购中心", "协同", "匹配", "邀请")):
                    save_debug(img, "refused_popup")
                    log(f"界面含消费/联机字样，不点击“{hit[2]}”，停止")
                    return "refused_popup"
            if hit:
                log(f"通用弹窗点击: {hit[2]}")
                self.dev.tap(hit[0], hit[1], wait=0.35)
                last_progress = time.perf_counter()
            else:
                if (g or {}).get("round_done", 0) >= BOSS_ROUND:
                    self.battle_frame(g, img)  # the leader's HP bar replaces the round counter: the phase is not read as battle
                self.dev.stop.sleep(0.35)


# ---------------- CLI & Diagnostics ----------------
def run_check(args: argparse.Namespace) -> None:
    log("=== GarrisonLive 系统自检与延迟基准 ===")
    # 1. Node layout bridge + V3_1_1 catalog (loads focus env -> place_net1.json!)
    t0 = time.perf_counter()
    bridge = LayoutBridge(sp_repo=args.sp_repo, focus_file=args.focus)
    cat_raw = bridge.call({"cmd": "catalog"})
    cat = Catalog(cat_raw)
    log(
        f"[OK] Node V3_1_1 布阵桥: {(time.perf_counter() - t0) * 1000:.0f}ms | "
        f"{len(cat.chess_order)} 干员, {len(cat.bond_order)} 盟约, {len(cat.stage_order)} 地图 | "
        f"摆位小模型={cat_raw.get('placeNet') or 'off'} | 公式={cat_raw.get('hasFormula')}"
    )

    # 2. Policy server check
    focus = FocusConfig(args.focus, level=args.level)
    pol_url = focus.policy_url(args.policy_url)
    pol = PolicyClient(pol_url)
    ok, msg = pol.check_spec(cat)
    log(f"[{'OK' if ok else 'ERR'}] 推理服务 ({pol_url}): {msg}")
    b_id, b_name = focus.pick_band("boss_12", cat)
    log(f"[OK] 开局配置 ({args.focus}): 目标策略={b_name} ({b_id})")

    # 3. OCR & Hongxue zero-lift vision init
    t0 = time.perf_counter()
    vis = VisionEngine()
    log(f"[OK] OCR 引擎初始化: {(time.perf_counter() - t0) * 1000:.0f}ms | 模型={vis.model_source}")
    try:
        hx = HongxueVisionBridge()
        p_hx = hx.ping()
        log(f"[OK] 红雪零抓起视觉桥 (Scheme A): init={p_hx.get('initMs')}ms | 地图={p_hx.get('maps')} | 数据={p_hx.get('dataDir')}")
        hx.close()
    except Exception as e:
        log(f"[WARN] 红雪视觉桥不可用: {e}")

    # 4. Device capture & OCR latency benchmark
    try:
        dev = FastDevice(instance_index=args.instance, allow_adb_fallback=True, backend=args.backend)
        times = []
        img = None
        for _ in range(5):
            t0 = time.perf_counter()
            img = dev.shot()
            times.append((time.perf_counter() - t0) * 1000.0)
        log(f"[OK] 设备连接: backend={dev.backend} pkg={dev.package} size={dev.width}x{dev.height} | 截图耗时 min={min(times):.1f}ms avg={sum(times)/len(times):.1f}ms")

        if img is not None:
            t0 = time.perf_counter()
            phase, info = vis.detect_phase(img)
            log(f"[OK] 画面阶段识别: phase={phase} ({(time.perf_counter() - t0) * 1000:.1f}ms) info_keys={list(info.keys())}")
            t0 = time.perf_counter()
            scr = vis.read_prep_screen(img, force=True)
            log(
                f"[OK] 休整期全量 HUD+商店 OCR: {(time.perf_counter() - t0) * 1000:.1f}ms | "
                f"R{scr['round']} 金币={scr['gold']} 升级={scr['up']} HP={scr['lp']} 刷新费={scr['refresh_cost']} 冻结={scr['frozen']}"
            )
            t0 = time.perf_counter()
            vis.read_prep_screen(img, force=False)
            log(f"[OK] 帧缓存命中时 HUD+商店耗时: {(time.perf_counter() - t0) * 1000:.1f}ms")
        dev.close()
    except Exception as e:
        log(f"[WARN] MuMu 未就绪或未打开游戏: {e}")

    bridge.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="GarrisonLive — High-speed real-game AI bridge")
    ap.add_argument("cmd", choices=["check", "dry", "prep", "play", "shot", "ocr"], help="Command to run")
    ap.add_argument("extra", nargs="*", help="Extra args for shot/ocr")
    ap.add_argument("--backend", choices=["auto", "mumu", "pc"], default="auto", help="Device backend: auto/mumu or pc (official PC client)")
    ap.add_argument("--instance", type=int, default=0, help="MuMu instance index (default 0)")
    ap.add_argument("--level", type=int, default=18, help="Regulation level (default 18)")
    ap.add_argument("--focus", default=DEFAULT_FOCUS_FILE, help="Focus table JSON path")
    ap.add_argument("--policy-url", default=None, help="Override policy_server.py URL")
    ap.add_argument("--sp-repo", default=DEFAULT_SP_REPO, help="Stronghold-Protocol repo path")
    ap.add_argument("--games", type=int, default=1, help="Number of matches for play command")
    ap.add_argument("--allow-freeze", action="store_true", help="Enable Freeze button clicks")
    ap.add_argument("--second-look", action="store_true", help="Fight the model's layout 32 times and try other places / the bench when it leaks")
    ap.add_argument("--no-equip", action="store_true", help="Skip equipment drag step")
    ap.add_argument("--fresh", action="store_true", help="Clear saved state before starting play")
    ap.add_argument("--mem", action="store_true", help="Kept for old command lines: memory sync is always on now (12-09: who stands where from memory only, no OCR fallback)")
    args = ap.parse_args()

    if args.cmd == "check":
        run_check(args)
        return

    stop = StopGuard()
    dev = FastDevice(instance_index=args.instance, stop_guard=stop, allow_adb_fallback=True, backend=args.backend)

    try:
        if args.cmd == "shot":
            out = args.extra[0] if args.extra else os.path.join(LOG_DIR, "shot.png")
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            img = dev.shot()
            cv2.imwrite(out, img)
            log(f"已保存截图 ({dev.backend}): {out}")
            return

        vis = VisionEngine()

        if args.cmd == "ocr":
            img = dev.shot()
            box = tuple(map(int, args.extra[:4])) if len(args.extra) >= 4 else None
            t0 = time.perf_counter()
            items = vis.ocr(img, box)
            log(f"OCR 耗时 {(time.perf_counter() - t0) * 1000:.1f}ms，共 {len(items)} 条:")
            for x, y, t in items:
                print(f"  ({int(x):4d}, {int(y):4d})  {t}")
            return

        bridge = LayoutBridge(sp_repo=args.sp_repo, focus_file=args.focus)
        cat_raw = bridge.call({"cmd": "catalog"})
        cat = Catalog(cat_raw)
        focus = FocusConfig(args.focus, level=args.level)
        pol = PolicyClient(focus.policy_url(args.policy_url))
        ok, msg = pol.check_spec(cat)
        if not ok:
            raise SystemExit(f"推理服务校验失败: {msg}")
        log(
            f"已连接: {dev.backend} ({dev.width}x{dev.height}) | 推理={pol.url} | 策略表={os.path.basename(args.focus)} "
            f"| 摆位小模型={os.path.basename(cat_raw.get('placeNet') or '') or 'off'} | 公式={'ON' if focus.formula_cfg() else 'OFF'} | 按 F8 随时急停"
        )

        ctrl = LiveController(
            dev=dev,
            vis=vis,
            bridge=bridge,
            catalog=cat,
            focus=focus,
            policy=pol,
            mode_id=f"mode_single_{args.level}",
            allow_freeze=args.allow_freeze,
            equip_enabled=not args.no_equip,
            use_mem=args.mem,
        )
        if args.second_look:
            from second_look import SecondLook

            ctrl.second = SecondLook(args.focus)

        if args.cmd in ("dry", "prep"):
            g = ctrl.load_state()
            if g is None:
                active_cores = [b for b, r in cat.bonds.items() if r["isCore"]]
                fm, fs = focus.pick_main_and_second("boss_12", active_cores, [])
                bid, _ = focus.pick_band("boss_12", cat)
                g = ctrl.new_state("boss_12", fm, fs, active_cores, [], band_id=bid)
            ctrl.prep_round(g, dry=(args.cmd == "dry"))
            return

        if args.cmd == "play":
            for i in range(args.games):
                if os.path.isfile(STATE_FILE) and args.fresh:
                    os.remove(STATE_FILE)
                ctrl.audit.start_new_game(run_tag=f"g{i + 1}_{dev.backend}")
                log(f"========== 开始第 {i + 1}/{args.games} 局 | 审计目录={ctrl.audit.run_dir} ==========")
                res = ctrl.play_match()
                log(f"========== 第 {i + 1}/{args.games} 局结果: {res} | {ctrl.audit.summary_str()} ==========")
                if res not in ("win", "lose"):
                    break
    except StopRequested as e:
        log("★ 急停触发:", e)
    except Exception as e:
        try:
            err_shot = save_debug(dev.shot(), "unhandled_error") if "dev" in locals() else ""
        except Exception:
            err_shot = ""
        log(f"✖ 未捕获异常: {e!r} (截图={err_shot})\n{traceback.format_exc()}")
        raise
    finally:
        if "ctrl" in locals() and getattr(ctrl, "hx", None) is not None:
            ctrl.hx.close()
        dev.close()


if __name__ == "__main__":
    main()
