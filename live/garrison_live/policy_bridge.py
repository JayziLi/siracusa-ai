"""Bridge to the project's V3_1_1 policy_server.py and persistent Node layout_bridge.mjs.

Zero modification to the project: only reads catalog/focus tables and calls HTTP /spec + /act.
"""
from __future__ import annotations

import atexit
import difflib
import json
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SP_REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v042", "Stronghold-Protocol")
DEFAULT_FOCUS_FILE = ""
DEFAULT_POLICY_URL = "http://127.0.0.1:8766"

KINDS = [
    "Buy",
    "Sell",
    "Refresh",
    "Upgrade",
    "EndRound",
    "TakeOffer",
    "SkipOffer",
    "BuyItem",
    "UseItem",
    "Equip",
    "Freeze",
]
K = {k: i for i, k in enumerate(KINDS)}
MAX_ACTIONS = 40
MAX_UNITS = 20
OFFER_SLOTS = 3
HAND_ITEMS = 5

# Prototype operators that fill DIY slots when no custom DIY squad is configured
PROTO = {
    "预备干员-近卫": "WARRIOR",
    "预备干员-重装": "TANK",
    "预备干员-术师": "CASTER",
    "郁金香": "PIONEER",
    "Sharp": "WARRIOR",
    "Mechanist": "TANK",
    "Stormeye": "SNIPER",
    "Pith": "CASTER",
    "Touch": "MEDIC",
    "Raidian": "SUPPORT",
    "Misery": "SPECIAL",
    "领主·Sharp": "WARRIOR",
}


class LayoutBridge:
    """Persistent Node.js worker running Stronghold-Protocol V3_1_1 bot.js + place_net1 + garrisonFormula.js."""

    def __init__(self, sp_repo: str = DEFAULT_SP_REPO, version: str = "act3autochess@V3_1_1", focus_file: str = ""):
        self.sp_repo = sp_repo
        self.version = version
        self.focus_file = focus_file
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        atexit.register(self.close)

    def _ensure(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            env = os.environ.copy()
            env["SP_REPO"] = self.sp_repo
            env["ASP_SP_VERSION"] = self.version
            if self.focus_file:
                env["SP_FOCUS_FILE"] = self.focus_file
            env.setdefault("SP_POS_MORE", "1")
            env.setdefault("SP_POS_TOL", "0.12")
            env.setdefault("SP_EVADE_TIMED", "1")
            self._proc = subprocess.Popen(
                ["node", os.path.join(HERE, "layout_bridge.mjs")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        return self._proc

    def call(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self._ensure()
            assert p.stdin is not None and p.stdout is not None
            p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                self.close()
                raise RuntimeError("layout_bridge.mjs exited unexpectedly")
            return json.loads(line)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None


class Catalog:
    """Exact V3_1_1 operator / covenant / item / band / boss / stage catalogue."""

    def __init__(self, raw: Dict[str, Any]):
        self.raw = raw
        self.chess_order: List[str] = raw["chessOrder"]
        self.bond_order: List[str] = raw["bondOrder"]
        self.item_order: List[str] = raw["itemOrder"]
        self.band_order: List[str] = raw["bandOrder"]
        self.boss_order: List[str] = raw["bossOrder"]
        self.stage_order: List[str] = raw["stageOrder"]

        self.op_idx = {cid: i for i, cid in enumerate(self.chess_order)}
        self.cov_idx = {bid: i for i, bid in enumerate(self.bond_order)}
        self.item_idx = {iid: i for i, iid in enumerate(self.item_order)}

        self.chess: Dict[str, Dict[str, Any]] = raw["chess"]
        self.bonds: Dict[str, Dict[str, Any]] = raw["bonds"]
        self.items: Dict[str, Dict[str, Any]] = raw["items"]
        self.bands: Dict[str, Dict[str, Any]] = raw["bands"]
        self.bosses: Dict[str, Dict[str, Any]] = raw["bosses"]
        self.stages: Dict[str, Dict[str, Any]] = raw["stages"]

        # Name lookup maps (base non-golden entries)
        self.op_by_name: Dict[str, str] = {}
        for cid, r in self.chess.items():
            if not r["isGolden"] and r["name"] and r["name"] != "甄选干员":
                self.op_by_name.setdefault(r["name"], cid)
        self.golden_of: Dict[str, str] = {}
        for cid, r in self.chess.items():
            if r["isGolden"]:
                self.golden_of[r["baseId"]] = cid

        self.item_by_name: Dict[str, str] = {}
        for iid, r in self.items.items():
            if not r["isGolden"] and r["name"]:
                self.item_by_name.setdefault(r["name"], iid)

        self.bond_by_name: Dict[str, str] = {r["name"]: bid for bid, r in self.bonds.items()}
        self.boss_by_name: Dict[str, str] = {r["name"]: bid for bid, r in self.bosses.items()}
        self.band_by_name: Dict[str, str] = {r["name"]: bid for bid, r in self.bands.items()}

        self._op_names = list(self.op_by_name.keys())
        self.enemy_names: List[str] = list(raw.get("enemyNames") or [])
        self.faction_names: Dict[str, str] = dict(raw.get("factionNames") or {})
        self._item_names = list(self.item_by_name.keys())
        self._proto_names = list(PROTO.keys())

    def op_of(self, cid: str) -> int:
        r = self.chess.get(cid)
        if not r:
            return -1
        return self.op_idx.get(r["baseId"], -1)

    def item_of(self, iid: str) -> int:
        r = self.items.get(iid)
        if not r:
            return -1
        return self.item_idx.get(r["baseId"], -1)

    def base_of(self, cid: str) -> str:
        r = self.chess.get(cid)
        return r["baseId"] if r else cid

    def is_golden(self, cid: str) -> bool:
        return bool(self.chess.get(cid, {}).get("isGolden", False))

    def name_of_op(self, cid: str) -> str:
        return self.chess.get(cid, {}).get("name", cid)

    def name_of_item(self, iid: str) -> str:
        return self.items.get(iid, {}).get("name", iid)

    def name_of_bond(self, bid: str) -> str:
        return self.bonds.get(bid, {}).get("name", bid)

    def resolve_proto_name(self, name: str) -> Optional[str]:
        if not name:
            return None
        if name in PROTO:
            return name
        m = difflib.get_close_matches(name, self._proto_names, n=1, cutoff=0.7)
        return m[0] if m else None

    OCR_OP_ALIASES = {
        "标": "夏栎",
        "夏标": "夏栎",
        "夏乐": "夏栎",
        "夏砾": "夏栎",
        "同夜": "伺夜",
        "词夜": "伺夜",
        "伺液": "伺夜",
        "折极": "折桠",
        "折亚": "折桠", "折来": "折桠",
        "折哑": "折桠",
        "锡入": "锡人",
        "锅人": "锡人",
        "月": "夕",
        "歹": "夕",
        "乐罪": "斥罪",
        "贝洛肉": "贝洛内",
        "贝洛丙": "贝洛内",
        "复秦": "复奏",
        "忍东": "忍冬",
        "青积": "青枳",
        "蛇居箱": "蛇屠箱",
        "奥斯培": "奥斯塔",
        "老里": "老鲤",
        "霜时": "霜叶",
        "镜工": "镜匠",
        "深定": "深靛",
        "斥非": "斥罪",
        "伺": "伺夜",
        "栎": "夏栎",
        "桠": "折桠",
        "列": "烈夏",
        "啾": "乌啾",
        "理": "真理",
        "甲": "野鬃",
        "小": "艾丝黛尔",
        "开": "伊桑",
        "手": "忍冬",
        "l兰": "拉普兰德",
        "兰": "拉普兰德",
        "幽灵鲨入": "幽灵鲨",
        "折": "折桠",
        "拉普兰": "拉普兰德",
        "铜": "锏",
    }

    TRAD_TO_SIMP = str.maketrans(
        "奧蘭爾瑪麗亞凱傑萬與無靈銀風雲龍華薩維潔鈴點葉鐵劍槍雙紅藍曉輝熾燼凜嵐蒼審羅愛夢極聖聽斬業豐結御驚蟄陳張黃澤東門開見錢貝內復鏡偵遊俠實戰術專備鎖",
        "奥兰尔玛丽亚凯杰万与无灵银风云龙华萨维洁铃点叶铁剑枪双红蓝晓辉炽烬凛岚苍审罗爱梦极圣听斩业丰结御惊蛰陈张黄泽东门开见钱贝内复镜侦游侠实战术专备锁",
    )

    @classmethod
    def norm_text(cls, name: str) -> str:
        return name.strip().replace(" ", "").translate(cls.TRAD_TO_SIMP)

    def position_of(self, cid: str) -> str:
        """Return 'MELEE', 'RANGED', or 'ALL' from operator profession."""
        prof = str(self.chess.get(cid, {}).get("profession") or "").upper()
        if prof in ("PIONEER", "WARRIOR", "TANK"):
            return "MELEE"
        if prof in ("SNIPER", "CASTER", "MEDIC", "SUPPORT"):
            return "RANGED"
        return "ALL"

    def resolve_operator(
        self,
        name: str,
        game_state: Optional[Dict[str, Any]] = None,
        tier: Optional[int] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> Optional[str]:
        if not name:
            return None
        n = self.norm_text(name)
        n = self.OCR_OP_ALIASES.get(n, n)
        if n in self.op_by_name:
            return self.op_by_name[n]
        # Strip ASCII bracket/letter OCR noise (e.g. '[l兰' -> '兰', '[折e' -> '折')
        zh = "".join(ch for ch in n if "\u4e00" <= ch <= "\u9fff")
        if zh and zh != n:
            zh_alias = self.OCR_OP_ALIASES.get(zh, zh)
            if zh_alias in self.op_by_name:
                return self.op_by_name[zh_alias]
            n = zh_alias
        # Substring / fuzzy match against catalogue names
        m = difflib.get_close_matches(n, self._op_names, n=1, cutoff=0.65)
        if m:
            return self.op_by_name[m[0]]
        for k, cid in self.op_by_name.items():
            if len(n) >= 2 and (n in k or k in n):
                return cid
        # Prototype / DIY slot mapping
        pn = self.resolve_proto_name(n)
        if pn and game_state is not None:
            ps = game_state.setdefault("proto", {})
            for cid, v in ps.items():
                if v["name"] == pn and (tier is None or v["tier"] == tier):
                    return cid
            if tier in (5, 6):
                used = [k for k, v in ps.items() if v["tier"] == tier]
                cid = f"chess_char_{tier}_diy{min(len(used) + 1, 6)}_a"
                if cid in self.chess:
                    bonds = [self.bond_by_name[l] for l in (labels or []) if l in self.bond_by_name]
                    ps[cid] = {"name": pn, "tier": tier, "bonds": bonds}
                    return cid
        # a misread one-character name (锏 as 铜): the covenants on the card decide when no other operator has the same ones.
        # The tier is not used, it is often misread.
        want = {self.bond_by_name[l] for l in (labels or []) if l in self.bond_by_name}
        if len(n) == 1 and len(want) >= 2 and len(want) == len(labels or []):
            hit = [k for k, cid in self.op_by_name.items() if set(self.chess[cid]["bonds"]) == want]
            if len(hit) == 1 and len(hit[0]) == 1:
                return self.op_by_name[hit[0]]
        return None

    def known_name(self, text: str) -> Optional[str]:
        """The catalogue name the text spells exactly (known OCR slips allowed), else None. Never a fuzzy guess."""
        n = self.norm_text(text or "")
        n = self.OCR_OP_ALIASES.get(n, n) if len(n) >= 2 else n
        if n in self.op_by_name:
            return n
        raw = (text or "").strip().strip("“”\"「」『』' ")
        return raw if raw in self.item_by_name else None

    def resolve_item(self, name: str) -> Optional[str]:
        if not name:
            return None
        n = name.strip().strip("“”\"「」『』' ")
        if n in self.item_by_name:
            return self.item_by_name[n]
        m = difflib.get_close_matches(n, self._item_names, n=1, cutoff=0.65)
        return self.item_by_name[m[0]] if m else None

    def resolve_bond(self, name: str) -> Optional[str]:
        if not name:
            return None
        n = name.strip()
        if n in self.bond_by_name:
            return self.bond_by_name[n]
        m = difflib.get_close_matches(n, list(self.bond_by_name.keys()), n=1, cutoff=0.7)
        return self.bond_by_name[m[0]] if m else None

    def resolve_boss(self, text: str) -> Optional[str]:
        if not text:
            return None
        text = text.replace("冑", "胄")  # the OCR gives the variant character
        boss_fam = {
            "boss_8": "boss_1",
            "boss_9": "boss_2",
            "boss_10": "boss_3",
            "boss_14": "boss_11",
            "boss_15": "boss_12",
            "boss_16": "boss_13",
        }
        for key, bid in (
            ("胄", "boss_1"),
            ("铳", "boss_2"),
            ("管", "boss_3"),
            ("昆图斯", "boss_4"),
            ("阿利斯泰尔", "boss_6"),
            ("萨米", "boss_7"),
            ("械", "boss_11"),
            ("茧", "boss_12"),
            ("鳍", "boss_13"),
            ("矩兽", "boss_17"),
        ):
            if key in text:
                return bid
        for bname, bid in self.boss_by_name.items():
            if bname in text:
                return boss_fam.get(bid, bid)
        return None


class FocusConfig:
    """Hot-reloading opening & covenant focus table (compatible with our focus JSONs)."""

    def __init__(self, path: str = DEFAULT_FOCUS_FILE, level: int = 18):
        self.path = path
        self.level = level
        self._mtime = -1.0
        self._data: Dict[str, Any] = {}

    def data(self) -> Dict[str, Any]:
        if not self.path or not os.path.isfile(self.path):
            return self._data
        try:
            mt = os.path.getmtime(self.path)
            if mt != self._mtime:
                with open(self.path, encoding="utf-8") as f:
                    self._data = json.load(f)
                self._mtime = mt
        except Exception:
            pass
        return self._data

    def policy_url(self, override: Optional[str] = None) -> str:
        if override:
            return override.rstrip("/")
        return str(self.data().get("url") or DEFAULT_POLICY_URL).rstrip("/")

    def formula_cfg(self) -> Optional[Dict[str, Any]]:
        f = self.data().get("formula")
        return f if isinstance(f, dict) else None

    def money_cfg(self) -> Optional[Dict[str, Any]]:
        m = self.data().get("money")
        return m if isinstance(m, dict) else None

    def _tier(self) -> Dict[str, Any]:
        t = self.data()
        own = t.get("hi") if self.level >= 16 else t.get("lo")
        other = t.get("lo") if self.level >= 16 else t.get("hi")
        if own and own.get("main"):
            return own
        return other or own or {}

    @staticmethod
    def _best_of(cands: Sequence[str], weights: Dict[str, Dict[str, float]], boss_id: str) -> Optional[str]:
        w = (weights or {}).get(boss_id)
        if not w:
            return cands[0] if cands else None
        best, bw = None, -1.0
        for bid in cands:
            v = float(w.get(bid, 0.0))
            if v > bw:
                bw, best = v, bid
        return best

    def pick_covenant_group(self, boss_id: str, groups: Sequence[Sequence[str]]) -> int:
        tier = self._tier()
        w = (tier.get("main") or {}).get(boss_id, {})
        if not groups:
            return 0
        scores = [max((float(w.get(b, 0.0)) for b in grp), default=0.0) for grp in groups]
        return int(max(range(len(scores)), key=lambda i: scores[i]))

    def pick_main_and_second(self, boss_id: str, active_cores: Sequence[str], disabled_bonds: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
        t = self.data()
        tier = self._tier()
        off = set(disabled_bonds)
        mains = [b for b in (t.get("mains") or active_cores) if b in active_cores and b not in off]
        if not mains:
            mains = [b for b in active_cores if b not in off]
        main = self._best_of(mains, tier.get("main", {}), boss_id) or (mains[0] if mains else None)
        seconds = [b for b in (t.get("seconds") or []) if b not in off and b != main]
        second = self._best_of(seconds, tier.get("second", {}), boss_id) or (seconds[0] if seconds else None)
        return main, second

    def pick_smalls(
        self,
        main: Optional[str],
        second: Optional[str],
        disabled_bonds: Sequence[str],
        pieces: Sequence[Dict[str, Any]],
        layers: Dict[str, int],
        catalog: Catalog,
    ) -> List[str]:
        pack = self.data().get("pack")
        if not isinstance(pack, dict) or not main:
            return [second] if second else []
        n_max = max(0, int(pack.get("n", 3)))
        n_min = max(0, min(n_max, int(pack.get("min", n_max))))
        off = set(disabled_bonds)
        raw = (pack.get("packs") or {}).get(main) or (pack.get("packs") or {}).get("*") or []
        entries = []
        for i, e in enumerate(raw):
            if isinstance(e, list) and len(e) >= 2:
                bid, w = str(e[0]), float(e[1])
            else:
                bid, w = str(e), float(len(raw) - i)
            binfo = catalog.bonds.get(bid)
            if binfo and not binfo["isCore"] and bid != main and bid not in off:
                entries.append((bid, w))
        if not entries:
            return [second] if second else []
        held_w: Dict[str, float] = {}
        count: Dict[str, int] = {}
        seen = set()
        for p in pieces:
            base = catalog.base_of(p["id"])
            if base in seen:
                continue
            seen.add(base)
            bs = catalog.chess.get(p["id"], {}).get("bonds", [])
            in_main = main in bs
            for b in bs:
                held_w[b] = held_w.get(b, 0.0) + (3.0 if in_main else 2.0)
                count[b] = count.get(b, 0) + 1
        ranked = sorted(
            [(bid, w + held_w.get(bid, 0.0) + layers.get(bid, 0) / 25.0, idx) for idx, (bid, w) in enumerate(entries)],
            key=lambda x: (-x[1], x[2]),
        )
        picked: List[str] = []
        for bid, _score, _idx in ranked:
            if len(picked) >= n_max:
                break
            need = (catalog.bonds[bid].get("thresholds") or [2])[0]
            if len(picked) < n_min or count.get(bid, 0) >= need or layers.get(bid, 0) > 0:
                picked.append(bid)
        return picked

    def pick_band(self, boss_id: str, catalog: Catalog) -> Tuple[Optional[str], Optional[str]]:
        b = self.data().get("band")
        if not b:
            return None, None
        bid = b if isinstance(b, str) else (b.get(boss_id) or b.get("*"))
        if not bid:
            return None, None
        return bid, catalog.bands.get(bid, {}).get("name", bid)


def compute_bonds_status(
    pieces: Sequence[Dict[str, Any]],
    layers: Dict[str, int],
    disabled_bonds: Sequence[str],
    catalog: Catalog,
    proto_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute bond counts, active status, tier, and layers from current pieces."""
    off = set(disabled_bonds)
    by_bond: Dict[str, set] = {}
    for p in pieces:
        cid = p["id"]
        base = catalog.base_of(cid)
        bs = catalog.chess.get(cid, {}).get("bonds", [])
        if not bs and proto_map and cid in proto_map:
            bs = proto_map[cid].get("bonds", [])
        for b in bs:
            by_bond.setdefault(b, set()).add(base)
    out: Dict[str, Dict[str, Any]] = {}
    for bid, rec in catalog.bonds.items():
        cnt = len(by_bond.get(bid, ()))
        th = rec.get("thresholds") or [2]
        tier = sum(1 for t in th if cnt >= t)
        active = tier > 0 and bid not in off
        out[bid] = {
            "count": cnt,
            "tier": tier,
            "active": active,
            "layers": int(layers.get(bid, 0)),
            "off": bid in off,
        }
    return out


class PolicyClient:
    """Persistent HTTP keep-alive client for policy_server.py."""

    def __init__(self, url: str = DEFAULT_POLICY_URL, timeout: float = 12.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.sess = requests.Session()

    def check_spec(self, catalog: Catalog) -> Tuple[bool, str]:
        try:
            r = self.sess.get(f"{self.url}/spec", timeout=self.timeout)
            r.raise_for_status()
            s = r.json()
            ops_ok = s.get("operators") == catalog.chess_order
            cov_ok = s.get("covenants") == catalog.bond_order
            if ops_ok and cov_ok:
                return True, f"OK ({len(catalog.chess_order)} ops, {len(catalog.bond_order)} covs)"
            return False, f"catalogue mismatch: ops_ok={ops_ok}, cov_ok={cov_ok}"
        except Exception as e:
            return False, f"unreachable ({self.url}): {e}"

    def build_obs(
        self,
        g: Dict[str, Any],
        scr: Dict[str, Any],
        st: Dict[str, Any],
        catalog: Catalog,
        focus_cfg: FocusConfig,
        preview_vec: Optional[Sequence[float]] = None,
        ban_refresh: bool = False,
        ban_freeze: bool = False,
        ban_upgrade: bool = False,
        ban_buy_x: Optional[set] = None,
        ban_sell_ids: Optional[set] = None,
        formula_res: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Build exact botGarrisonRL.js obs dict + action mapping metadata (supports formula hide/keeps/want)."""
        all_pieces = g.get("pieces", [])
        hidden_idx = set((formula_res or {}).get("hiddenIndices", []))
        kept_idx = set((formula_res or {}).get("keptIndices", []))
        kept_ids = {id(all_pieces[i]) for i in kept_idx if 0 <= i < len(all_pieces)}
        pieces = [p for i, p in enumerate(all_pieces) if i not in hidden_idx][:MAX_UNITS]
        base_count: Dict[str, int] = {}
        held_main: Dict[str, bool] = {}
        for p in pieces:
            base = catalog.base_of(p["id"])
            base_count[base] = base_count.get(base, 0) + 1
            if catalog.is_golden(p["id"]):
                held_main[base] = True
            else:
                held_main.setdefault(base, False)

        units = []
        for p in pieces:
            its = [catalog.item_of(x) for x in p.get("item_ids", [])]
            units.append(
                [
                    catalog.op_of(p["id"]),
                    1 if catalog.is_golden(p["id"]) else 0,
                    len(its),
                    its[0] if len(its) > 0 else -1,
                    its[1] if len(its) > 1 else -1,
                    base_count.get(catalog.base_of(p["id"]), 1),
                    1 if p.get("loc") == "board" else 0,
                ]
            )

        free_items = [it for it in g.get("items", []) if not it.get("on")][:HAND_ITEMS]
        funds = int(scr["gold"]) if scr.get("gold") is not None else 0
        bench_cnt = sum(1 for p in all_pieces if p.get("loc") == "bench")
        hand_full_chess = bench_cnt >= 10
        hand_full_item = len(free_items) >= HAND_ITEMS
        capped = st.get("steps", 0) >= MAX_ACTIONS
        banned_x = ban_buy_x or set()
        banned_sell = ban_sell_ids or set()

        # Separate 0-cost promotion reward cards (TakeOffer) vs normal shop operators & items
        cards = sorted(scr.get("cards", []), key=lambda c: c["x"])
        non_empty = [c for c in cards if not c.get("empty")]
        offer_cards = [c for c in non_empty if c.get("op") and c.get("cost") == 0]
        # True 3-choose-1 promotion offer has >=2 zero-cost cards (or all visible cards are 0-cost)
        is_offer_mode = len(offer_cards) >= 2 or (len(offer_cards) == len(non_empty) and len(offer_cards) > 0)

        shop_ops: List[int] = []
        shop_items: List[int] = []
        shop_map: List[Dict[str, Any]] = []
        item_map: List[Dict[str, Any]] = []
        offer_ops: List[int] = []
        offer_map: List[Dict[str, Any]] = []
        acts: List[List[int]] = []

        if is_offer_mode:
            shop_items = list(st.get("last_shop_items", []))
            shop_ops = list(st.get("last_shop_ops", []))  # the shop behind the offer is still part of the model's view
            for i, c in enumerate(offer_cards[:OFFER_SLOTS]):
                cid = catalog.resolve_operator(c["name"], g, c.get("tier") or None, c.get("labels"))
                op_i = catalog.op_of(cid) if cid else -1
                offer_ops.append(op_i)
                offer_map.append({"card": c, "cid": cid})
                if not capped and op_i >= 0 and not hand_full_chess and c["x"] not in banned_x:
                    acts.append([K["TakeOffer"], i, 0])
        else:
            for k, c in enumerate(cards):
                if c.get("empty"):
                    # a sold slot stays in the simulator's lists as -1 (the first card is the item)
                    if k == 0:
                        shop_items.append(-1)
                        item_map.append({"card": c, "iid": None})
                    else:
                        shop_ops.append(-1)
                        shop_map.append({"card": c, "cid": None})
                    continue
                if c.get("op"):
                    cid = catalog.resolve_operator(c["name"], g, c.get("tier") or None, c.get("labels"))
                    op_i = catalog.op_of(cid) if cid else -1
                    # Always anchor operator price to true catalog price when OCR misses or misreads <2
                    true_p = int(catalog.chess[cid]["price"]) if cid and cid in catalog.chess else None
                    ocr_p = c.get("cost")
                    price = true_p if (true_p is not None and (ocr_p is None or ocr_p < 1 or ocr_p > 8)) else ocr_p
                    c_eff = dict(c, cost=price)
                    j = len(shop_ops)
                    shop_ops.append(op_i)
                    shop_map.append({"card": c_eff, "cid": cid})
                    if not capped and op_i >= 0 and price is not None and funds >= price and not hand_full_chess and c["x"] not in banned_x:
                        acts.append([K["Buy"], j, 0])
                elif len(shop_items) < 1:
                    iid = catalog.resolve_item(c["name"])
                    it_i = catalog.item_of(iid) if iid else -1
                    true_p = int(catalog.items[iid]["price"]) if iid and iid in catalog.items else None
                    ocr_p = c.get("cost")
                    price = true_p if (true_p is not None and (ocr_p is None or ocr_p < 1 or ocr_p > 6)) else ocr_p
                    c_eff = dict(c, cost=price)
                    shop_items.append(it_i)
                    item_map.append({"card": c_eff, "iid": iid})
                    if not capped and it_i >= 0 and price is not None and funds >= price and not hand_full_item and c["x"] not in banned_x:
                        acts.append([K["BuyItem"], 0, 0])

        if not is_offer_mode:
            st["last_shop_ops"] = list(shop_ops)
            st["last_shop_items"] = list(shop_items)
        if not capped and not is_offer_mode:
            for i, p in enumerate(pieces):
                sell_uid = ("uid", p["mem_uid"]) if p.get("mem_uid") is not None else None
                sell_pos = ("pos", p["id"], p.get("loc"), p.get("slot"), tuple(p["cell"][:2]) if p.get("cell") else None)
                if (
                    (p.get("xy") or p.get("cell"))
                    and id(p) not in kept_ids
                    and id(p) not in banned_sell
                    and sell_uid not in banned_sell
                    and sell_pos not in banned_sell
                ):
                    acts.append([K["Sell"], i, 0])
            free_ref = int(scr.get("free_refreshes") or (1 if scr.get("refresh_cost") == 0 else 0))
            ref_price = scr["refresh_cost"] if scr.get("refresh_cost") is not None else 1
            if not ban_refresh and (free_ref > 0 or funds >= ref_price):
                acts.append([K["Refresh"], 0, 0])
            shop_lvl = int(g.get("shop_level", 1))
            up_price = scr.get("up")
            if not ban_upgrade and not scr.get("maxed") and shop_lvl < 6 and up_price is not None and funds >= max(0, up_price):
                acts.append([K["Upgrade"], 0, 0])
            if not ban_freeze and not scr.get("frozen") and any(i >= 0 for i in shop_ops + shop_items):
                acts.append([K["Freeze"], 0, 0])

        acts.append([K["EndRound"], 0, 0])

        # Covenants status (from ALL held pieces including hidden investors, matching botGarrisonRL.js)
        layers = g.get("layers", {})
        disabled = g.get("disabled_bonds", [])
        bonds_status = compute_bonds_status(all_pieces, layers, disabled, catalog, g.get("proto"))
        sim_bonds = (formula_res or {}).get("bonds")
        if isinstance(sim_bonds, list):
            # the simulator's own count: the field, plus the bench where a covenant counts it
            seen = {b["id"]: b for b in sim_bonds}
            off = set(disabled)
            for bid, b in bonds_status.items():
                v = seen.get(bid)
                b.update(count=v["count"] if v else 0, tier=v["tier"] if v else 0, active=bool(v and v["active"]),
                         off=bid in off or bool(v and v["off"]))
        active_layers = 0
        cov_vec = []
        for bid in catalog.bond_order:
            b = bonds_status[bid]
            rec = catalog.bonds[bid]
            need = (rec.get("thresholds") or [1])[0] or 1
            tiers = len(rec.get("thresholds") or [1]) or 1
            if b["active"]:
                active_layers += b["layers"]
            cov_vec.append(
                [
                    min(3.0, b["count"] / need),
                    b["layers"] / 100.0,
                    1.0 if b["active"] else 0.0,
                    b["tier"] / tiers,
                    1.0 if b["off"] else 0.0,
                ]
            )

        # Target plan (main + smalls / formulaWant)
        focus_main = g.get("focus")
        focus_second = g.get("second")
        ruled = bool((formula_res or {}).get("ruled"))
        want_ops_set = set((formula_res or {}).get("wantOps", []))
        if ruled:
            smalls = ["investShip", "swiftShip", "miraShip"]
        else:
            smalls = focus_cfg.pick_smalls(focus_main, focus_second, disabled, all_pieces, layers, catalog)
        plan_cov = [0.0] * len(catalog.bond_order)
        plan_want = []
        if focus_main and focus_main in catalog.cov_idx:
            plan_cov[catalog.cov_idx[focus_main]] = 1.0
        for sb in smalls:
            if sb in catalog.cov_idx and sb != focus_main:
                plan_cov[catalog.cov_idx[sb]] = 0.5
        have_main = 0
        elite_main = 0
        if focus_main:
            for cid in catalog.chess_order:
                bs = catalog.chess[cid]["bonds"]
                in_f = focus_main in bs
                if ruled:
                    n_s = 1 if (not in_f and cid in want_ops_set) else 0
                else:
                    n_s = sum(1 for sb in smalls if sb in bs)
                if not in_f and n_s == 0:
                    continue
                plan_want.append([catalog.op_idx[cid], 1.0 if in_f else (0.75 if n_s > 1 else 0.5), 1 if in_f else 0])
                if in_f and cid in held_main:
                    have_main += 1
                    if held_main[cid]:
                        elite_main += 1
            th = catalog.bonds[focus_main].get("thresholds") or [1]
            top = th[-1] or 1
            plan_g = [1.0, min(1.0, have_main / top), min(1.0, elite_main / top), min(3.0, layers.get(focus_main, 0) / 300.0)]
        else:
            plan_g = [0.0, 0.0, 0.0, 0.0]

        # Run vector
        band_id = g.get("band_id")
        boss_id = g.get("boss")
        stage_id = g.get("stage_guess") or catalog.stage_order[0]
        run_vec: List[float] = (
            [1.0 if b == band_id else 0.0 for b in catalog.band_order]
            + [1.0 if b == boss_id else 0.0 for b in catalog.boss_order]
            + [1.0 if s == stage_id else 0.0 for s in catalog.stage_order]
        )
        hist = g.get("history", [])
        for k in (1, 2, 3):
            h = hist[-k] if len(hist) >= k else None
            run_vec.extend([float(h["lost"]) if h else 0.0, min(1.0, (h.get("leaks", 0) / 20.0)) if h else 0.0])
        golden_cnt = sum(1 for p in pieces if catalog.is_golden(p["id"]))
        start_lp = max(1, int(g.get("start_lp", 20)))
        run_vec.extend([golden_cnt / 8.0, min(2.0, active_layers / 500.0), start_lp / 45.0, min(2.0, active_layers / 350.0)])

        # Global g[17]
        rnd = int(scr["round"]) if scr.get("round") is not None else int(g.get("round_done", 0) + 1)
        lp = int(scr["lp"]) if scr.get("lp") is not None else int(g.get("lp", start_lp))
        board_cells = {tuple(p["cell"][:2]) for p in all_pieces if p.get("loc") == "board" and p.get("cell")}
        on_board = len(board_cells) if board_cells else sum(1 for p in all_pieces if p.get("loc") == "board")
        left = scr.get("left")
        inferred_cap = (on_board + left) if (left is not None and 0 <= left <= 9) else 8
        deploy_cap = max(8, min(12, inferred_cap))
        g["cap_seen"] = deploy_cap
        up_price_val = 0 if scr.get("maxed") else (int(scr["up"]) if scr.get("up") is not None else 10)
        free_ref_val = int(scr.get("free_refreshes") or (1 if scr.get("refresh_cost") == 0 else 0))

        g_vec = [
            rnd / 15.0,
            max(0, lp) / float(start_lp),
            funds / 10.0,
            int(g.get("shop_level", 1)) / 6.0,
            max(0, up_price_val) / 10.0,
            float(deploy_cap - 8),
            len(pieces) / 18.0,
            len(free_items) / 5.0,
            st.get("steps", 0) / 20.0,
            st.get("buys", 0) / 5.0,
            st.get("refreshes", 0) / 5.0,
            min(3, free_ref_val) / 3.0,
            on_board / 8.0,
            min(10, int(st.get("pending", 0))) / 5.0,  # pendingFunds
            1.0 if st.get("command_usable") and not st.get("command_used") else 0.0,
            1.0 if is_offer_mode else 0.0,
            1.0 if scr.get("frozen") else 0.0,
        ]

        obs = {
            "g": g_vec,
            "run": run_vec,
            "preview": list(preview_vec) if preview_vec and len(preview_vec) == 12 else [0.0] * 12,
            "units": units,
            "shop": shop_ops,
            "offer": offer_ops,
            "hand": [[catalog.item_of(it["id"]), 0] for it in free_items],
            "itemShop": shop_items,
            "cov": cov_vec,
            "acts": acts,
            "expert": -1,
            "plan": {"want": plan_want, "g": plan_g, "cov": plan_cov},
        }
        meta = {
            "acts": acts,
            "pieces": pieces,
            "shop_map": shop_map,
            "item_map": item_map,
            "offer_map": offer_map,
            "deploy_cap": deploy_cap,
            "round": rnd,
            "lp": lp,
            "smalls": smalls,
        }
        return obs, meta

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                r = self.sess.post(f"{self.url}/act", json={"obs": obs}, timeout=self.timeout)
                r.raise_for_status()
                ans = r.json()
                ans["rtt_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return ans
            except Exception as e:
                last_err = e
                time.sleep(0.25 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    @staticmethod
    def describe_action(action: List[int], meta: Dict[str, Any], catalog: Catalog) -> str:
        kind, idx = action[0], action[1]
        if kind == K["Buy"] and idx < len(meta["shop_map"]):
            e = meta["shop_map"][idx]
            return f"买 {catalog.name_of_op(e['cid'] or '')}({e['card'].get('cost')})"
        if kind == K["BuyItem"] and idx < len(meta["item_map"]):
            e = meta["item_map"][idx]
            return f"买装备 {e['card'].get('name')}({e['card'].get('cost')})"
        if kind == K["TakeOffer"] and idx < len(meta["offer_map"]):
            e = meta["offer_map"][idx]
            return f"拿奖励 {catalog.name_of_op(e['cid'] or '')}"
        if kind == K["Sell"] and idx < len(meta["pieces"]):
            p = meta["pieces"][idx]
            return f"卖 {catalog.name_of_op(p['id'])}"
        return {
            K["Refresh"]: "刷新",
            K["Upgrade"]: "升级",
            K["Freeze"]: "冻结",
            K["EndRound"]: "结束采购",
        }.get(kind, KINDS[kind])
