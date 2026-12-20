"""Count-conserving unit ledger: who stands where, without inventing or losing operators.

The screen scan (Hongxue) knows very well THAT a cell or bench slot is occupied, and the tier on the badge,
but not always WHO it is: operators wearing skins get no name or a wrong one. So:
  - pieces enter and leave the ledger only by buying / selling / merging, or by a name read while lifting;
  - a scan only moves pieces: one unit per piece, one piece per unit (Hungarian assignment);
  - what stays unmatched is reported (`unknown` units, `missing` pieces), never guessed.
Pure functions, no device access, so saved frames can be replayed (see test_unit_ledger.py).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

Pos = Tuple[Any, ...]  # ("board", row, col) or ("bench", slot)
UNMATCHED = 40.0  # a pairing dearer than this is refused


def unit_pos(u: Dict[str, Any]) -> Pos:
    return ("board", int(u["row"]), int(u["col"])) if u["loc"] == "board" else ("bench", int(u["slot"]))


def piece_pos(p: Dict[str, Any]) -> Optional[Pos]:
    if p.get("loc") == "board" and p.get("cell"):
        return ("board", int(p["cell"][0]), int(p["cell"][1]))
    if p.get("loc") == "bench" and p.get("slot") is not None:
        return ("bench", int(p["slot"]))
    return None


def pair_cost(
    u: Dict[str, Any],
    p: Dict[str, Any],
    name: str,
    tier: int,
    owned: Set[str],
    before: Optional[Set[Pos]],
) -> float:
    if p.get("token"):  # a summon waiting on the bench (an elite's has a badge, so the scan reports it): only ever its own slot
        return 18.0 if piece_pos(p) == unit_pos(u) else 99.0
    if p.get("sure") and piece_pos(p) == unit_pos(u):
        return -60.0  # its name was read while we held it and a unit still stands there: no sprite guess beats that
    cost = 0.0
    if u.get("tier") and tier and int(u["tier"]) != tier:
        cost += 45.0
    up = unit_pos(u)
    if p.get("new"):
        # just bought: it stands on a bench slot that was empty before the purchase. Only a merge can end on the board;
        # anything else there is no operator of ours (a 铁钳号 the ledger did not know was taken for the new 山)
        cost += 3.0 if up[0] == "bench" else 16.0 if p.get("merge_cells") else 60.0
        if before is not None and up in before:
            cost += 20.0
    else:
        pp = piece_pos(p)
        if pp != up:
            cost += 14.0 + (4.0 if pp is None or pp[0] != up[0] else 0.0)
    errs = {c["name"]: float(c["err"]) for c in u.get("candidates") or []}
    sprite = u.get("spriteName")
    if sprite == name:
        cost -= 12.0
    elif name in errs:
        cost += min(12.0, errs[name] - min(errs.values()))
    else:
        cost += 12.0
    if sprite and sprite != name and sprite in owned:
        cost += 10.0
    return cost


def hungarian(a: List[List[float]]) -> List[int]:
    """Minimum-cost assignment of a square matrix; returns the column of every row."""
    n = len(a)
    inf = float("inf")
    u, v, way, match = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv, used = [inf] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    res = [0] * n
    for j in range(1, n + 1):
        res[match[j] - 1] = j - 1
    return res


def reconcile(
    pieces: Sequence[Dict[str, Any]],
    units: Sequence[Dict[str, Any]],
    name_of: Callable[[str], str],
    tier_of: Callable[[str], int],
    before: Optional[Set[Pos]] = None,
) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Pair ledger pieces with visible units. Returns (pairs, unknown units, missing pieces)."""
    nu, np_ = len(units), len(pieces)
    if not nu or not np_:
        return [], list(units), list(pieces)
    names = [name_of(p["id"]) for p in pieces]
    owned = set(names)
    n = nu + np_
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i < nu and j < np_:
                m[i][j] = pair_cost(units[i], pieces[j], names[j], tier_of(pieces[j]["id"]), owned, before)
            elif i < nu or j < np_:
                m[i][j] = UNMATCHED / 2.0
    cols = hungarian(m)
    pairs, unknown, hit = [], [], set()
    for i in range(nu):
        j = cols[i]
        if j < np_:
            pairs.append((units[i], pieces[j]))
            hit.add(j)
        else:
            unknown.append(units[i])
    return pairs, unknown, [pieces[j] for j in range(np_) if j not in hit]


def place(p: Dict[str, Any], u: Dict[str, Any], cell_xy: Callable[[int, int], Tuple[int, int]]) -> None:
    """Write the seen position of unit `u` into piece `p` (the facing is kept)."""
    foot = [int(u["foot"][0]), int(u["foot"][1])]
    if piece_pos(p) != unit_pos(u):
        p.pop("sure", None)
    if u["loc"] == "board":
        r, c = int(u["row"]), int(u["col"])
        d = p["cell"][2] if p.get("cell") and len(p["cell"]) >= 3 else "?"
        p.update(loc="board", cell=[r, c, d], xy=list(cell_xy(r, c)), real_xy=foot, slot=None)
    else:
        p.update(loc="bench", slot=int(u["slot"]), xy=foot, real_xy=foot, cell=None)
    for k in ("new", "merge_cells", "lost"):
        p.pop(k, None)


def relabel(
    pieces: List[Dict[str, Any]],
    p: Dict[str, Any],
    cid: str,
    base_of: Callable[[str], str],
) -> str:
    """The name read while lifting at p's position says `cid`. Swap with the piece of that name, or add it."""
    keys = ("loc", "cell", "xy", "real_xy", "slot")
    here = {k: p.get(k) for k in keys}
    other = next((q for q in pieces if q is not p and base_of(q["id"]) == base_of(cid)), None)
    if other is not None:
        there = {k: other.get(k) for k in keys}
        other.update(here, sure=True)
        p.update(there)
        p.pop("sure", None)
        return "swap"
    pieces.append({"id": cid, "item_ids": [], "bought": 0, "sure": True, **here})
    # where p really stands is open: the next scan pairs it with a free unit, or it is reported as missing
    p.update(loc="bench", cell=None, slot=None, xy=None, real_xy=None, lost=True)
    p.pop("sure", None)
    return "add"
