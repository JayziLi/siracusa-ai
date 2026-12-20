"""多种子复核: the layout the model gives is fought several times; only when it leaks, operators from the bench are tried.

The planner rehearses few battles, so a board that happened to hold once is kept although it leaks in a third of the
fights (match 3, R13: 贝洛内 on the bench, 1.8 leaks on average; in for 安洁莉娜 0.2).
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from policy_bridge import LayoutBridge

SCREEN = tuple(range(101, 109))    # seeds that pick the candidates
CHECK = tuple(range(1, 33))       # other seeds that judge them
BASE_OK = 0.25                    # mean leaks the model's own layout may have
BOSS_OK_SECS = 100.0              # boss kill time (sim) with enough safety margin for ~1.5x slower real client
MAX_REVIEW_SEC = 28.0             # hard per-round wall-clock budget so livestream never stalls 2+ minutes
FIXED_KINDS = 3                   # leader rounds: the strongest bench kinds tried in a fielded operator's own place
FIXED_SEEDS = SCREEN[:4]          # their screening seeds (the winners still get CHECK)
TOP = 6                           # candidates that get the second test
REPLAN = (1, 2, 3, 4, 5, 6)       # the same operators, planned again with other rehearsal seeds
GAIN = 0.5                        # a change must save this many leaks on average
FIGHT_KEYS = ("mode", "stage", "round", "boss", "deployCap", "focus", "layers", "lp", "bandId", "shopLevel", "factions", "disabledBonds", "bounties", "pick", "ops", "skills", "hiddenBoss")


class SecondLook:
    def __init__(self, focus_file: str, workers: int = 4, budget_sec: float = MAX_REVIEW_SEC):
        self.focus_file = focus_file
        self.budget_sec = float(budget_sec)
        self.pool = ThreadPoolExecutor(workers)
        self.local = threading.local()
        self._cache: Dict[Any, Dict[str, Any]] = {}

    def call(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if not hasattr(self.local, "bridge"):
            self.local.bridge = LayoutBridge(focus_file=self.focus_file)
        try:
            return self.local.bridge.call(req)
        except Exception as e:  # a lost worker must not stop the match
            return {"ok": False, "error": repr(e)[:160]}

    @staticmethod
    def fight_req(req: Dict[str, Any], res: Dict[str, Any]) -> Dict[str, Any]:
        """The battle of a layout answer: only what stands on the board fights."""
        at = {x["i"]: [x["row"], x["col"], x["dir"]] for x in res["placed"]}
        worn: Dict[int, List[str]] = {}
        for e in res.get("equips", []):
            worn.setdefault(e["piece"], []).append(req["items"][e["item"]])
        pcs = [{"id": p["id"], "item_ids": list(p.get("item_ids", [])) + worn.get(i, []), **({"at": at[i]} if i in at else {})} for i, p in enumerate(req["pieces"])]
        return {**{k: req[k] for k in FIGHT_KEYS if k in req}, "cmd": "fight", "noTactical": True, "pieces": pcs,
                "tokens": [{k: t[k] for k in ("i", "id", "row", "col", "dir")} for t in res.get("tokens", [])]}

    @staticmethod
    def cost(r: Dict[str, Any]) -> float:
        """Leaks; in a leader battle the life lost, the time the leader takes to kill (30 s = 1) and 10 for a defeat.

        The real client kills the leader slower than the simulator (match 4: 9 % against 15-17 % after 21 s), so time is margin."""
        if r.get("final"):
            return float(r["lost"]) + float(r.get("secs") or 0) / 30.0 + (0 if r.get("win") else 10)
        return float(r["leaks"])

    def fights(self, fight: Dict[str, Any], seeds) -> List[Dict[str, Any]]:
        out = list(self.pool.map(lambda s: self.call(dict(fight, seed=s)), seeds))
        return [r for r in out if r.get("ok") and r.get("leaks") is not None]

    def leaks(self, fight: Dict[str, Any], seeds) -> List[float]:
        return [self.cost(r) for r in self.fights(fight, seeds)]

    def _swap(self, job: Tuple[Dict[str, Any], Dict[str, Any], int, int, Optional[int], float]) -> Optional[Tuple[float, int, int, Dict[str, Any]]]:
        req, res, out_i, in_i, seed, deadline = job  # out_i == in_i: the same operators in other places
        if time.monotonic() >= deadline:
            return None
        idx = [x["i"] for x in res["placed"] if x["i"] != out_i] + [in_i]
        r = self.call({**req, **({"seed": seed} if seed else {}), "pieces": [req["pieces"][i] for i in idx]})
        if not r.get("ok") or len(r.get("placed", [])) != len(res["placed"]):
            return None
        new = {**res, "placed": [{**x, "i": idx[x["i"]]} for x in r["placed"]],
               "tokens": [{**t, "i": idx[t["i"]]} for t in r.get("tokens", []) if t["i"] >= 0],
               "equips": [{**e, "piece": idx[e["piece"]]} for e in r.get("equips", [])],
               "sold": [i for i in res.get("sold", []) if i != in_i]}
        f = self.fight_req(req, new)
        k: List[float] = []
        for s in SCREEN:
            if time.monotonic() >= deadline:
                return None
            q = self.call(dict(f, seed=s))
            if q.get("ok") and q.get("leaks") is not None:
                k.append(self.cost(q))
        return (sum(k) / len(k), out_i, in_i, new) if len(k) == len(SCREEN) else None

    @staticmethod
    def _tier(cid: str) -> int:
        try:
            return int(str(cid).split("_")[2]) + (1 if str(cid).endswith("_b") else 0)
        except (IndexError, ValueError):
            return 0

    def _fixed(self, job: Tuple[Dict[str, Any], Dict[str, Any], int, int, str, int, float]) -> Optional[Tuple[float, int, int, Dict[str, Any]]]:
        """A bench operator in a fielded one's cell (that one to the bench), everyone else where the model put them.

        The planner re-plans a swap from scratch and can park a melee striker where nothing walks (12-09 R14: 贝洛内 at
        (9,3) facing right, 0 damage, so she was benched); in the cell of an operator who fights she was the top dealer.
        """
        req, res, out_i, in_i, d, on_board, deadline = job
        if time.monotonic() >= deadline:
            return None
        cell = next(x for x in res["placed"] if x["i"] == out_i)
        new = {**res,
               "placed": [x for x in res["placed"] if x["i"] != out_i] + [{"i": in_i, "id": req["pieces"][in_i]["id"], "row": cell["row"], "col": cell["col"], "dir": d}],
               "tokens": [t for t in res.get("tokens", []) if t.get("i") != out_i],
               "sold": [i for i in res.get("sold", []) if i != in_i]}
        want = on_board - (len(res.get("tokens", [])) - len(new["tokens"]))
        f = self.fight_req(req, new)
        k: List[float] = []
        for s in FIXED_SEEDS:
            if time.monotonic() >= deadline:
                return None
            q = self.call(dict(f, seed=s))
            if not q.get("ok") or q.get("leaks") is None:
                return None
            if q.get("onBoard") is not None and int(q["onBoard"]) < want:
                return None  # the cell does not take this operator (a melee one on a ranged tile): it never stood there
            k.append(self.cost(q))
        return (sum(k) / len(k), out_i, in_i, new)

    def fixed_jobs(self, req: Dict[str, Any], res: Dict[str, Any], on_board: int, deadline: float) -> List[Any]:
        on = [x["i"] for x in res["placed"]]
        seen, bench = set(), []
        for i, p in sorted(enumerate(req["pieces"]), key=lambda t: -self._tier(t[1]["id"])):
            if i in on or p["id"] in seen or self._tier(p["id"]) < 3:
                continue
            seen.add(p["id"])
            bench.append(i)
        jobs = []
        for i in bench[:FIXED_KINDS]:
            for x in res["placed"]:
                if req["pieces"][x["i"]]["id"] == req["pieces"][i]["id"]:
                    continue
                for d in dict.fromkeys((x.get("dir") or "RIGHT", "RIGHT")):
                    jobs.append((req, res, x["i"], i, d, on_board, deadline))
        return jobs

    @staticmethod
    def _cache_key(req: Dict[str, Any]) -> Any:
        pcs = tuple((p.get("id"), tuple(sorted(p.get("item_ids", [])))) for p in req.get("pieces", []))
        blk = tuple(sorted(req.get("blocked", [])))
        return (req.get("round"), req.get("stage"), req.get("boss"), req.get("hiddenBoss"), pcs, blk)

    def review(self, req: Dict[str, Any], res: Dict[str, Any]) -> Dict[str, Any]:
        """{"res": layout to use, "base": mean leaks of the model's, "best": of the one used, "swap": (out, in) or None}"""
        ck = self._cache_key(req)
        cached = self._cache.get(ck)
        if cached is not None:
            return cached

        deadline = time.monotonic() + self.budget_sec
        base_fights = self.fights(self.fight_req(req, res), CHECK)
        if len(base_fights) < len(CHECK) // 2:
            return {"res": res, "base": None, "best": None, "swap": None}
        base = [self.cost(r) for r in base_fights]
        b = sum(base) / len(base)
        keep = {"res": res, "base": b, "best": b, "swap": None, "leaks": base}

        is_final = any(r.get("final") for r in base_fights)
        if is_final:
            all_win = all(bool(r.get("win")) for r in base_fights)
            mean_lost = sum(float(r.get("lost") or 0) for r in base_fights) / len(base_fights)
            mean_secs = sum(float(r.get("secs") or 0) for r in base_fights) / len(base_fights)
            if all_win and mean_lost <= BASE_OK and mean_secs <= BOSS_OK_SECS:
                self._store_cache(ck, keep)
                return keep
        elif b <= BASE_OK:
            self._store_cache(ck, keep)
            return keep

        if time.monotonic() >= deadline:
            self._store_cache(ck, keep)
            return keep

        on = [x["i"] for x in res["placed"]]
        kinds = set()
        # Reserve ~40% of remaining time for final CHECK verification so screening never eats 100% of the budget
        screen_deadline = min(deadline, time.monotonic() + max(5.0, (deadline - time.monotonic()) * 0.65))
        fixed: List[Any] = []
        if is_final:  # cheap first: no re-planning, 4 fights a candidate
            on_board = min(int(r.get("onBoard") or 0) for r in base_fights)
            fixed = [t for t in self.pool.map(self._fixed, self.fixed_jobs(req, res, on_board, screen_deadline)) if t]
        jobs: List[Any] = [(req, res, on[0], on[0], s, screen_deadline) for s in REPLAN]
        for i, p in enumerate(req["pieces"]):
            if i in on or p["id"] in kinds:
                continue
            kinds.add(p["id"])
            jobs += [(req, res, o, i, None, screen_deadline) for o in on if req["pieces"][o]["id"] != p["id"]]
        tried = sorted([t for t in self.pool.map(self._swap, jobs) if t] + fixed, key=lambda t: t[0])[:TOP]
        best = keep
        for _m, o, i, new in tried:
            if time.monotonic() >= deadline:
                break
            k = self.leaks(self.fight_req(req, new), CHECK)
            if len(k) == len(CHECK) and sum(k) / len(k) <= b - GAIN and sum(k) / len(k) < best["best"]:
                best = {"res": new, "base": b, "best": sum(k) / len(k), "swap": (o, i), "leaks": k}
        self._store_cache(ck, best)
        return best

    def _store_cache(self, key: Any, val: Dict[str, Any]) -> None:
        if len(self._cache) >= 6:
            self._cache.clear()
        self._cache[key] = val