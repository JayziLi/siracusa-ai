"""Fast ROI-based OCR and pixel vision engine for Arknights Stronghold Protocol (1920x1080).

Speed design for livestreaming:
  - Uses local MAA PaddleOCR ONNX models (fallback: Hongxue / RapidOCR bundled)
  - Zero full-screen OCR during prep shopping loop: only tiny rec-only HUD badges (~3ms)
    and a single cropped bottom shop strip (~50-80ms) with frame-diff caching
  - Sub-millisecond HSV/pixel detectors for green deploy tiles, frozen shop, drag view,
    camera shift (boss round), and bench diffs
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from digits import DigitReader

# ---------------- 1920x1080 UI Coordinates (Terminal Theme — aligned with GarrisonFarm/rl_live.py) ----------------
CARD_X_ALL = [304, 550, 790, 1034, 1274, 1520]  # Right-aligned shop card centers (Terminal theme)
CARD_Y = 920
CARD_CONFIRM_Y = 1026  # CARD_Y + 106
UPGRADE_Y = 920  # Terminal theme Upgrade card center (rl_live.py verified)

GOLD_BOX = (1768, 764, 1854, 820)  # wide enough for two digits
ROUND_BOX = (728, 32, 778, 68)
LP_BOX = (1180, 30, 1245, 72)
REFRESH_COST_BOX = (1772, 630, 1812, 668)
SLOTS_LEFT_BOX = (1868, 564, 1914, 608)

REFRESH_BTN = (1786, 686)
FREEZE_BTN = (1560, 686)  # Freeze button left of Refresh
READY_BTN = (1780, 170)
SELL_ZONE = (1760, 900)

# Board & bench geometry (1920x1080, exact Hongxue 3D homography calibrated values)
DRAG_ROW_Y = {9: 661, 10: 551, 11: 448, 12: 352}
DRAG_PITCH = {9: 129.3, 10: 124.7, 11: 120.3, 12: 116.2}
DRAG_CX = {9: 960, 10: 960, 11: 959, 12: 958}
NORM_P = {12: 98.2, 11: 101.5, 10: 105.3, 9: 109.2}
NORM_Y = {12: 278, 11: 357, 10: 442, 9: 534}
CELLS = [(r, c) for r in (9, 10, 11, 12) for c in range(3, 10)]
BENCH_SLOTS = [(1376 - 117 * k, 700) for k in range(10)]  # Right-to-left 10 bench slots (exact 117px pitch)
ITEM_ROW = [(1260 - 115 * k, 600) for k in range(6)]  # Held equipment row (6 slots, right-to-left, 115px pitch)

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
BOSS_KEYS = {
    "胄": "boss_1",
    "铳": "boss_2",
    "管": "boss_3",
    "昆图斯": "boss_4",
    "阿利斯泰尔": "boss_6",
    "萨米": "boss_7",
    "械": "boss_11",
    "茧": "boss_12",
    "鳍": "boss_13",
    "矩兽": "boss_17",
}
GENERIC_BUTTONS = ("点击任意", "继续", "返回", "确认", "确定", "领取", "下一步")

# Strategy grid layout (1920x1080, 4 columns x 4 rows on right panel before shift)
STRAT_GRID_X = [1075, 1285, 1495, 1705]
STRAT_GRID_Y = [356, 564, 772, 975]


def find_ocr_models() -> Dict[str, str]:
    """Prefer Hongxue mobile PP-OCRv4 (smaller/faster), fallback to MAA PaddleOCR."""
    candidates = [
        (
            "models/ocr/det.onnx",
            "models/ocr/rec.onnx",
            "models/ocr/keys.txt",
        ),
        (
            "models/PaddleOCR/det/inference.onnx",
            "models/PaddleOCR/rec/inference.onnx",
            "models/PaddleOCR/rec/keys.txt",
        ),
    ]
    for det, rec, keys in candidates:
        if os.path.isfile(det) and os.path.isfile(rec) and os.path.isfile(keys):
            return {"det_model_path": det, "rec_model_path": rec, "rec_keys_path": keys}
    return {}


class VisionEngine:
    """Fast ROI OCR + pixel detector with per-frame caching."""

    def __init__(self, ocr_kwargs: Optional[Dict[str, Any]] = None):
        from rapidocr_onnxruntime import RapidOCR

        kw = find_ocr_models()
        if ocr_kwargs:
            kw.update(ocr_kwargs)
        kw.setdefault("use_cls", False)
        kw.setdefault("intra_op_num_threads", 4)
        kw.setdefault("inter_op_num_threads", 1)
        try:
            import onnxruntime as ort

            if "DmlExecutionProvider" in ort.get_available_providers():
                kw.setdefault("det_use_dml", True)
                kw.setdefault("rec_use_dml", True)
        except Exception:
            pass
        self.ocr_engine = RapidOCR(**kw)
        self.model_source = kw.get("det_model_path", "rapidocr_bundled")

        self.digits = DigitReader()
        self.known_name: Any = None  # Catalog.known_name, set by the agent

        # Cached bottom-left upgrade layout & shop cards to avoid redundant OCR
        self.upx: int = 100
        self.cards_x: List[int] = [x for x in CARD_X_ALL if x > self.upx + 150]
        self._last_up_crop: Optional[np.ndarray] = None
        self._last_up_info: Tuple[int, bool, Optional[int]] = (100, False, None)
        self._last_shop_crop: Optional[np.ndarray] = None
        self._last_shop_cards: Optional[List[Dict[str, Any]]] = None

        # Camera shift tracking (boss round shifts camera right ~54px)
        self.cam: List[float] = [0.0, 0.0]
        self.dcam: List[float] = [0.0, 0.0]
        self.dcam_needs_fit: bool = False
        self._cam_ref_gray: Optional[np.ndarray] = None

    def reset_cache(self) -> None:
        self._last_up_crop = None
        self._last_shop_crop = None
        self._last_shop_cards = None

    def reset_camera(self) -> None:
        self.cam = [0.0, 0.0]
        self.dcam = [0.0, 0.0]
        self.dcam_needs_fit = False
        self._cam_ref_gray = None

    # ---------------- Core OCR Primitives ----------------
    def ocr(
        self,
        img: np.ndarray,
        box: Optional[Tuple[int, int, int, int]] = None,
        scale: float = 1.0,
    ) -> List[Tuple[float, float, str]]:
        """Run OCR on optional box (x1,y1,x2,y2), returning [(cx, cy, text)] in 1920x1080 coords."""
        ox, oy = (box[0], box[1]) if box else (0, 0)
        sub = img[box[1] : box[3], box[0] : box[2]] if box else img
        if sub.size == 0:
            return []
        if scale != 1.0:
            sub = cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        res, _ = self.ocr_engine(sub)
        out: List[Tuple[float, float, str]] = []
        if not res:
            return out
        inv = 1.0 / scale
        for pts, txt, score in res:
            if score is not None and score < 0.45:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx = ox + (min(xs) + max(xs)) * 0.5 * inv
            cy = oy + (min(ys) + max(ys)) * 0.5 * inv
            out.append((cx, cy, str(txt).strip()))
        return out

    @staticmethod
    def find(items: Sequence[Tuple[float, float, str]], *keywords: str) -> Optional[Tuple[float, float, str]]:
        for kw in keywords:
            for x, y, t in items:
                if kw in t:
                    return (x, y, t)
        return None

    def numrec(self, img: np.ndarray, box: Tuple[int, int, int, int], fallback_det: bool = False) -> Optional[int]:
        """Ultra-fast rec-only integer OCR (~3-5ms) on a tight badge crop."""
        x1, y1, x2, y2 = box
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img.shape[1], x2)
        y2 = min(img.shape[0], y2)
        sub = img[y1:y2, x1:x2]
        if sub.size == 0 or float(sub.std()) < 4.0:
            return None
        n = self.digits.read(img, box, dark=tuple(box) == ROUND_BOX)  # the game's own digits; OCR only where they fail
        if n is not None:
            return n
        try:
            res, _ = self.ocr_engine(sub, use_det=False, use_cls=False, use_rec=True)
            if res:
                raw = str(res[0][0])
                digits = re.findall(r"\d+", raw.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1"))
                if digits:
                    return int(digits[0])
        except Exception:
            pass
        if fallback_det:
            items = self.ocr(img, box)
            for _, _, t in items:
                digits = re.findall(r"\d+", t)
                if digits:
                    return int(digits[0])
        return None

    # ---------------- Fast Shop & HUD Reading ----------------
    @staticmethod
    def yellow_ratio(img: np.ndarray, box: Tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = box
        sub = img[max(0, y1) : min(img.shape[0], y2), max(0, x1) : min(img.shape[1], x2)]
        if sub.size == 0:
            return 0.0
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (15, 80, 100), (35, 255, 255))
        return float(mask.mean() / 255.0)

    @staticmethod
    def is_shop_frozen(img: np.ndarray, cards_x: Sequence[int]) -> bool:
        """Detect icy blue freeze tint on active shop cards (zero OCR, <0.5ms)."""
        if not cards_x:
            return False
        blue_hits = 0
        for x in cards_x:
            patch = img[830:910, max(0, x - 60) : min(img.shape[1], x + 60)]
            if patch.size == 0:
                continue
            b = patch[:, :, 0].astype(np.float32)
            g = patch[:, :, 1].astype(np.float32)
            r = patch[:, :, 2].astype(np.float32)
            # Frost veil makes B & G significantly higher than R
            icy = ((b - r > 35) & (g - r > 15) & (b > 110)).mean()
            if icy > 0.25:
                blue_hits += 1
        return blue_hits >= max(2, len(cards_x) // 2)

    def read_upgrade_area(self, img: np.ndarray, force: bool = False) -> Tuple[int, bool, Optional[int]]:
        """Read (upx, maxed, up_cost) with pixel-diff caching."""
        crop = img[775:1010, 0:760]
        if not force and self._last_up_crop is not None:
            if float(cv2.absdiff(crop, self._last_up_crop).mean()) < 2.0:
                return self._last_up_info
        bottom = self.ocr(img, (0, 820, 760, 1010))
        hit = self.find(bottom, "满级", "升级")
        upx = int(hit[0]) if hit else self.upx
        maxed = bool(self.find(bottom, "满级"))
        up_cost = None if maxed else self.numrec(img, (upx - 24, 780, upx + 24, 822))
        self.upx = upx
        self.cards_x = [x for x in CARD_X_ALL if x > upx + 150]
        self._last_up_crop = crop.copy()
        self._last_up_info = (upx, maxed, up_cost)
        return self._last_up_info

    def read_shop_cards(self, img: np.ndarray, force: bool = False) -> List[Dict[str, Any]]:
        """Single combined cropped OCR pass over bottom shop + upgrade strip with frame-diff cache."""
        crop = img[770:1060, 0:1700]
        if not force and self._last_shop_crop is not None and self._last_shop_cards is not None:
            if float(cv2.absdiff(crop, self._last_shop_crop).mean()) < 2.2:
                return [dict(c) for c in self._last_shop_cards]

        items = self.ocr(img, (0, 770, 1700, 1060))
        # Update upgrade button position & maxed state from the SAME OCR pass (zero extra det call!)
        up_hit = self.find([(cx, cy, t) for cx, cy, t in items if cx < 760 and cy >= 820], "满级", "升级")
        if up_hit is not None:
            upx = int(up_hit[0])
            maxed = "满级" in up_hit[2]
            up_cost: Optional[int] = None
            if not maxed:
                for cx, cy, t in items:
                    st = t.strip()
                    if abs(cx - upx) < 42 and 770 <= cy <= 828 and st.isdigit():
                        up_cost = int(st)
                        break
                if up_cost is None:
                    up_cost = self.numrec(img, (upx - 22, 780, upx + 22, 822))
            self.upx = upx
            self.cards_x = [x for x in CARD_X_ALL if x > upx + 150]
            self._last_up_info = (upx, maxed, up_cost)
            self._last_up_crop = img[775:1010, 0:760].copy()

        out: List[Dict[str, Any]] = []
        for i, x in enumerate(self.cards_x):
            mine = [(cx, cy, t) for cx, cy, t in items if abs(cx - x) < 115]
            empty = any("INFO" in t.upper() for _, _, t in mine)
            cost: Optional[int] = None
            # Terminal theme: price centered at abs(cx - x) < 45, cy < 830
            for cx, cy, t in mine:
                st = t.strip()
                if cy < 830 and abs(cx - x) < 45 and st.isdigit():
                    cost = int(st)
                    break
            if cost is None and not empty:
                cost = self.numrec(img, (x - 22, 780, x + 22, 822))
            # Operators have covenant tag labels between portrait and name (930 < cy < 1000)
            op = any(930 < cy < 1000 and any("\u4e00" <= ch <= "\u9fff" for ch in t) for _, cy, t in mine)
            tier = 0
            for cx, cy, t in mine:
                tt = t.strip().upper().replace("1", "I").replace("L", "I")
                if cy < 840 and cx < x - 50 and tt in ROMAN:
                    tier = ROMAN[tt]
                    break
            # Terminal theme: operator/item name cleanly at cy >= 1000
            names = [
                t
                for _, cy, t in mine
                if cy >= 996 and any("\u4e00" <= ch <= "\u9fff" or ch.isalpha() for ch in t)
            ]
            name = names[-1].strip() if names else ""
            # Only retry single-slot rec if card looks non-empty (has cost or labels)
            if not name and not empty and (cost is not None or op):
                sub_nm = img[998:1048, max(0, x - 95) : min(img.shape[1], x + 108)]
                if sub_nm.size > 0 and float(sub_nm.std()) >= 8.0:
                    try:
                        res_nm, _ = self.ocr_engine(sub_nm, use_det=False, use_cls=False, use_rec=True)
                        if res_nm and res_nm[0][1] >= 0.45:
                            name = str(res_nm[0][0]).strip()
                    except Exception:
                        pass
            if not empty and not self.is_slot_dark_empty(img, x):
                name = self.read_card_name(img, x, name)
            labels = [t.strip() for _, cy, t in mine if 908 < cy < 996 and t.strip()]  # a card with three covenants starts at 924
            hi = tier >= 5 if tier else self.yellow_ratio(img, (x - 104, 800, x - 78, 826)) > 0.1
            out.append(
                {
                    "i": i,
                    "x": x,
                    "empty": empty,
                    "cost": cost,
                    "hi": hi,
                    "op": op and not empty,
                    "name": name,
                    "tier": tier,
                    "labels": labels,
                }
            )
        self._last_shop_crop = crop.copy()
        self._last_shop_cards = [dict(c) for c in out]
        return out

    def read_card_name(self, img: np.ndarray, x: int, first: str) -> str:
        """The name on a card without the class icon left of it, checked against the catalogue.

        The text detector takes the icon for a character (入, 乡, △) and once cut 忍冬 down to "二".
        """
        ok = self.known_name
        if ok is None or ok(first):
            return ok(first) if ok else first
        for x0, y0, y1, f in ((x - 72, 1004, 1048, 2.0), (x - 76, 1000, 1050, 1.5), (x - 68, 1006, 1046, 2.5)):
            sub = img[y0:y1, max(0, x0) : x + 112]
            for norm in (False, True):
                im = cv2.normalize(sub, None, 0, 255, cv2.NORM_MINMAX) if norm else sub
                try:
                    res, _ = self.ocr_engine(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), use_det=False, use_cls=False, use_rec=True)
                except Exception:
                    continue
                n = ok(str(res[0][0])) if res else None
                if n:
                    return n
        return first

    def read_prep_screen(self, img: np.ndarray, force: bool = False) -> Dict[str, Any]:
        """Read full prep HUD + shop cards in a single GPU-accelerated det pass (~150-200ms; ~12ms cached)."""
        cards = self.read_shop_cards(img, force=force)
        upx, maxed, up_cost = self._last_up_info
        # prices are read on every frame: a cached card strip must not hide a price that changed
        for c in cards:
            n = self.digits.read(img, (c["x"] - 36, 778, c["x"] + 36, 824)) if not c["empty"] else None
            if n is not None:
                c["cost"] = n
        if not maxed:
            n = self.digits.read(img, (upx - 36, 778, upx + 36, 824))
            if n is not None:
                up_cost = n
            elif up_cost is None:
                up_cost = self.numrec(img, (upx - 24, 780, upx + 24, 822))
        gold = self.read_gold(img)
        rnd = self.numrec(img, ROUND_BOX)
        lp = self.numrec(img, LP_BOX)
        rc, free = self.read_refresh(img)
        left = self.numrec(img, SLOTS_LEFT_BOX)
        if left is not None:
            left = left % 10
        frozen = self.is_shop_frozen(img, self.cards_x)
        # Exact minimum shop level inferred from visible card slot count (Lv1=4, Lv2=5, Lv3+=6, Max=6)
        min_level = 6 if maxed else max(1, min(3, len(self.cards_x) - 3))
        return {
            "gold": gold,
            "upx": upx,
            "up": up_cost,
            "maxed": maxed,
            "min_level": min_level,
            "round": rnd,
            "lp": lp,
            "refresh_cost": rc,
            "free_refreshes": free,
            "left": left,
            "cards": cards,
            "frozen": frozen,
        }

    def read_refresh(self, img: np.ndarray) -> Tuple[Optional[int], int]:
        """(price, free refreshes) of the badge on the refresh button: a number, or 'FREE x3'."""
        sub = img[628:670, 1722:1866]
        # only the FREE badge is wide and black with a green rim
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        green = float(cv2.inRange(hsv, (70, 90, 60), (95, 255, 255)).mean() / 255.0)
        if green > 0.06:
            try:
                res, _ = self.ocr_engine(cv2.resize(sub, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), use_det=False, use_cls=False, use_rec=True)
                txt = str(res[0][0]) if res else ""
            except Exception:
                txt = ""
            m = re.search(r"[xX×]\s*(\d+)", txt) or re.search(r"(\d+)\s*$", txt)
            return 0, max(1, int(m.group(1))) if m else 1
        return self.numrec(img, REFRESH_COST_BOX), 0

    @staticmethod
    def is_slot_dark_empty(img: np.ndarray, x: int) -> bool:
        """Fast pixel check whether shop card slot at center x is empty/sold (dark NO INFO backdrop)."""
        sub = img[830:960, max(0, x - 75) : min(img.shape[1], x + 75)]
        if sub.size == 0:
            return False
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        # Sold slot has very low brightness (V < 75) and low contrast compared to portrait cards
        return float(hsv[:, :, 2].mean()) < 62.0 and float(sub.std()) < 26.0

    def read_gold(self, img: np.ndarray) -> Optional[int]:
        """Funds by digit shape only. General OCR read "9" as "2" here, so an unclear frame gives None, never a guess."""
        g = self.digits.read(img, GOLD_BOX)
        return g if g is not None and g <= 99 else None

    def shop_key(self, img: np.ndarray) -> Optional[Tuple[Any, ...]]:
        """Everything that must stand still before a decision: funds, upgrade price, card prices at their places."""
        g = self.read_gold(img)
        if g is None:
            return None
        return (g, self.digits.read(img, (self.upx - 36, 778, self.upx + 36, 824)),
                *[self.digits.read(img, (x - 36, 778, x + 36, 824)) for x in CARD_X_ALL])

    def read_covenant_bar(self, img: np.ndarray, known=None) -> List[Tuple[str, Optional[int], bool]]:
        """[(covenant name, layers or None when the icon shows no number, lit)] of the bar at the top of the prep screen.

        n icons sit 120 px apart, centred on x=960, so there are only two possible grids. `known(text)` tells whether a
        text is a covenant name; without it any Chinese text counts.
        """
        ok = known or (lambda t: any("\u4e00" <= ch <= "\u9fff" for ch in t))

        def rec(im: np.ndarray) -> str:
            try:
                res, _ = self.ocr_engine(im, use_det=False, use_cls=False, use_rec=True)
                return str(res[0][0]).strip() if res else ""
            except Exception:
                return ""

        seen = [int(round(cx)) for cx, _cy, _t in self.ocr(img, (430, 170, 1500, 204), scale=1.5)]
        if not seen:
            return []
        # the icons stand 120 px apart, but where the row starts depends on their number (up to seven are centred, more start
        # at x=570 and run out on the right), so the labels themselves give the grid
        full = [x for x in seen if x < 1380] or seen
        res = [((x - full[0] + 60) % 120) - 60 for x in full]
        fit = full[0] + int(round(float(np.median(res))))
        fit = 960 + ((fit - 960 + 60) % 120) - 60
        best: List[Tuple[str, Optional[int], bool]] = []
        near = sorted((960, 900, 930), key=lambda b: abs(((b - fit + 60) % 120) - 60))
        grids = near if abs(((near[0] - fit + 60) % 120) - 60) <= 10 else [fit] + near
        score = (-1, -1)
        for start in grids:
            out: List[Tuple[str, Optional[int], bool]] = []
            for x in range(start - 480, start + 541, 120):
                if x < 490 or x > 1425:
                    continue
                if not any(abs(x - q) <= 75 for q in seen):
                    continue
                nm = rec(cv2.resize(img[171:204, x - 57 : x + 57], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
                if not ok(nm):
                    continue
                icon = cv2.cvtColor(img[112:150, x - 20 : x + 20], cv2.COLOR_BGR2HSV)
                lit = float(cv2.inRange(icon, (70, 130, 120), (95, 255, 255)).mean() / 255.0) > 0.25
                up = cv2.resize(img[148:173, x - 30 : x + 30], None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
                # the digits are white on a lit icon and light grey on an unlit one, always the brightest colourless thing
                mid = hsv[8:-8, 35:-35]
                v = mid[..., 2][mid[..., 1] < 70]
                top = float(np.percentile(v, 99)) if v.size > 40 else 0.0
                n: Optional[int] = None
                if top >= 150:
                    mask = cv2.inRange(hsv, (0, 0, int(max(140.0, 0.78 * top))), (180, 75, 255))
                    im = cv2.copyMakeBorder(cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR), 12, 12, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    d = re.sub(r"[OoQD]", "0", rec(im)).replace("l", "1").replace("I", "1").replace("|", "1").replace("Z", "2").replace("S", "5").replace("B", "8")
                    if re.fullmatch(r"\d{1,4}", d):
                        n = int(d)
                out.append((nm, n, lit))
            sc = (sum(n is not None for _, n, _ in out), len(out))
            if sc > score:
                best, score = out, sc
            if start == grids[0] and sc[1] >= len(seen) and sc[0] >= len(seen) - 2:
                break
        return best

    def read_panel_level(self, img: np.ndarray) -> Optional[int]:
        """'LV nn' of the left detail panel. Elite and normal copies of one operator have different levels."""
        up = cv2.resize(img[322:370, 164:262], None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        try:
            res, _ = self.ocr_engine(up, use_det=False, use_cls=False, use_rec=True)
        except Exception:
            return None
        t = "".join(ch for ch in str(res[0][0]) if ch.isdigit()) if res else ""
        return int(t) if t and len(t) <= 2 else None

    def read_drag_name(self, img: np.ndarray) -> str:
        """Read operator or item name from the left detail panel while lifting/holding."""
        # Strict name band y=248..316 (fits both operator & item names while excluding [I] | LV 55 at y=320+!)
        items = self.ocr(img, (12, 248, 340, 316))
        cands = []
        for cx, _cy, t in items:
            t = t.strip()
            if t and any("\u4e00" <= ch <= "\u9fff" for ch in t) and "LV" not in t.upper():
                cands.append((len(t), -cx, t))
        if cands:
            cands.sort(reverse=True)
            best = cands[0][2]
            if len(best) >= 2:
                return best
        # 2x upscaled bright-white-text mask rec-only fallback (handles bright artwork behind operator name!)
        sub = img[250:314, 14:300]
        if sub.size > 0:
            up = cv2.resize(sub, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            # Operator/item names are pure bright white text; isolating high-luminance low-saturation pixels strips artwork
            hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (0, 0, 195), (180, 60, 255))
            if int(cv2.countNonZero(mask)) >= 40:
                mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                try:
                    res, _ = self.ocr_engine(mask3, use_det=False, use_cls=False, use_rec=True)
                    if res and res[0][1] >= 0.45:
                        t = str(res[0][0]).strip()
                        if t and any("\u4e00" <= ch <= "\u9fff" for ch in t) and "LV" not in t.upper():
                            return t
                except Exception:
                    pass
            # Raw rec-only fallback
            try:
                res, _ = self.ocr_engine(sub, use_det=False, use_cls=False, use_rec=True)
                if res and res[0][1] >= 0.45:
                    t = str(res[0][0]).strip()
                    if t and any("\u4e00" <= ch <= "\u9fff" for ch in t) and "LV" not in t.upper():
                        return t
            except Exception:
                pass
        return cands[0][2] if cands else ""

    # ---------------- Fast Phase Detection (Targeted ROIs, No Full-1080p OCR) ----------------
    def detect_phase(self, img: np.ndarray) -> Tuple[str, Dict[str, Any]]:
        """Fast phase classifier using small targeted ROIs (~30-70ms instead of 500ms)."""
        # 1. Top-right Ready button area (present in prep, facing, holding)
        tr = self.ocr(img, (1640, 110, 1910, 240))
        has_ready = bool(self.find(tr, "准备就绪", "就绪"))

        if has_ready:
            # Check bottom-right shop controls (刷新 / 冻结) or bottom-left (升级 / 满级)
            br = self.ocr(img, (1690, 620, 1900, 740))
            if self.find(br, "刷新"):
                rnd = self.numrec(img, ROUND_BOX)
                return "prep", {"round": rnd}
            # Check facing mode ("点击取消")
            if self.in_facing_mode(img):
                return "facing", {}
            # Check if still holding a unit ("拖拽至此售出" at bottom-right)
            sell_txt = self.ocr(img, (1560, 820, 1910, 1020))
            if self.find(sell_txt, "售出", "拖拽"):
                return "holding", {}
            # Fallback check bottom-left for 升级 / 满级 (in case refresh button covered)
            bl = self.ocr(img, (0, 820, 420, 1010))
            if self.find(bl, "升级", "满级"):
                rnd = self.numrec(img, ROUND_BOX)
                return "prep", {"round": rnd}
            return "prep_other", {}

        # 2. Check center dialogs: Tactical choice / Confirm ready / Result / Relogin
        center = self.ocr(img, (420, 160, 1520, 820), scale=0.6)
        ctxt = "".join(t for _, _, t in center)
        if "战术决策" in ctxt or "选定后将无法更改" in ctxt:
            return "tactical_choice", {"items": center}
        if "确认准备" in ctxt or "资金将在" in ctxt:
            return "confirm_ready", {"items": center}
        if "登录认证已失效" in ctxt or "数据已更新" in ctxt or "开始唤醒" in ctxt:
            return "relogin", {"items": center}

        # 3. Check bottom-right for result / briefing / strategy / diy
        br_full = self.ocr(img, (1350, 860, 1915, 1060))
        br_txt = "".join(t for _, _, t in br_full)
        if "返回主页" in br_txt or "模拟完成" in ctxt or "模拟结束" in ctxt or "返回主页" in ctxt:
            # Fix #21: "模拟完成 / 模拟中断" sits at x=240..590 on the left of the result screen, outside `center` (x>=420)!
            res_left = self.ocr(img, (0, 220, 760, 620), scale=0.7)
            ltxt = "".join(t for _, _, t in res_left)
            is_win = ("模拟完成" in ltxt) or ("模拟完成" in ctxt) or ("通关" in ltxt) or ("通关" in ctxt)
            return "result", {"win": is_win, "banner": ltxt, "items": center + br_full + res_left}

        # 4. Check top bar for battle vs briefing vs strategy vs diy vs bounty/tactical choice
        top = self.ocr(img, (0, 0, 1400, 145), scale=0.75)
        ttxt = "".join(t for _, _, t in top)
        if "悬赏决策" in ttxt or "战术决策" in ttxt or "选定后将无法更改" in ttxt:
            return "tactical_choice", {"items": center + top}
        if "确认本局信息" in ttxt or "确认本局信息" in ctxt:
            return "briefing", {}
        if "选择策略" in ttxt or "选择策略" in ctxt:
            return "strategy_select", {}
        if "自选编队" in ttxt or "确定自选编队" in br_txt:
            return "diy_squad", {}
        if "回合" in ttxt or "COUNTDOWN" in ttxt.upper():
            return "battle", {}

        # 5. Check lobby / reconnect
        if "开始模拟" in br_txt or "独立模拟" in br_txt or "独立模拟" in ctxt or "断线重连" in br_txt:
            return "lobby", {"items": center + br_full}

        return "unknown", {"items": center + br_full + top}

    # ---------------- Board / Tile / Drag / Facing Geometry ----------------
    @staticmethod
    def has_green_tiles(img: np.ndarray) -> bool:
        """Sub-millisecond check for bright neon deploy green tiles (immune to dark green garden foliage!)."""
        sub = img[180:720:4, 240:1620:4]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (42, 150, 150), (78, 255, 255))
        return int(cv2.countNonZero(m)) >= 80

    @staticmethod
    def is_holding_unit(img: np.ndarray) -> bool:
        """True iff drag-zoom view is active (neon deploy tiles OR bottom-right sell box)."""
        if VisionEngine.has_green_tiles(img):
            return True
        sub = img[790:1020, 1680:1890]
        if sub.size == 0:
            return False
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        sell_y = float(cv2.inRange(hsv, (16, 130, 140), (34, 255, 255)).mean() / 255.0)
        return sell_y > 0.08

    @staticmethod
    def has_blue_hp_bar(img: np.ndarray) -> bool:
        """Sub-millisecond detector for the left operator detail panel's solid blue HP bar (y=492..501)."""
        sub = img[490:504, 20:460]
        if sub.size == 0:
            return False
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (85, 120, 120), (118, 255, 255))
        return float((m.mean(axis=1) / 255.0).max()) > 0.65

    @staticmethod
    def is_inspect_open(img: np.ndarray) -> bool:
        """True iff a board operator's Inspect Diamond/panel is accidentally open (blocks drags!)."""
        return VisionEngine.has_blue_hp_bar(img) and not VisionEngine.is_holding_unit(img)

    @staticmethod
    def has_band_command_ready(img: np.ndarray) -> bool:
        """Sub-millisecond check whether active strategy portrait (1845, 360) has its glowing cyan ring."""
        sub = img[285:435, 1770:1918]
        if sub.size == 0:
            return False
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        cyan = float(cv2.inRange(hsv, (78, 120, 160), (98, 255, 255)).mean() / 255.0)
        return cyan > 0.025

    @staticmethod
    def greenish(img: np.ndarray, pt: Tuple[int, int], r: int = 22, frac: float = 0.28) -> bool:
        x, y = int(pt[0]), int(pt[1])
        y0, y1 = max(0, y - r), min(img.shape[0], y + r)
        x0, x1 = max(0, x - r), min(img.shape[1], x + r)
        sub = img[y0:y1, x0:x1]
        if sub.size == 0:
            return False
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        return float(cv2.inRange(hsv, (32, 45, 30), (95, 255, 255)).mean() / 255.0) > frac

    @staticmethod
    def green_tiles(img: np.ndarray) -> List[Tuple[int, int]]:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (35, 100, 100), (85, 255, 255)).astype(np.float32) / 255.0
        m[:120] = 0
        m[760:] = 0
        m[:, :180] = 0
        m[:, 1650:] = 0
        f = cv2.blur(m, (61, 61))
        ys, xs = np.where(f > 0.90)
        order = np.argsort(-xs)
        pts: List[Tuple[int, int]] = []
        for k in order:
            x, y = int(xs[k]), int(ys[k])
            if all(abs(x - px) > 105 or abs(y - py) > 75 for px, py in pts):
                pts.append((x, y))
            if len(pts) >= 40:
                break
        return pts

    def in_facing_mode(self, img: np.ndarray, hint_xy: Optional[Tuple[int, int]] = None) -> bool:
        """Fast facing-mode check: checks small ROI around tile first, then wider band."""
        if hint_xy is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            box = (max(0, hx - 260), max(0, hy - 220), min(1920, hx + 260), min(900, hy + 220))
            if self.find(self.ocr(img, box, scale=0.75), "点击取消", "取消"):
                return True
        return bool(self.find(self.ocr(img, (260, 80, 1680, 820), scale=0.6), "点击取消"))

    @staticmethod
    def _cam_gray(im: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(im[120:760, 200:1700], cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g * np.hanning(g.shape[0])[:, None] * np.hanning(g.shape[1])[None, :]

    def update_cam(self, img: np.ndarray) -> Tuple[float, float]:
        gray = self._cam_gray(img)
        if self._cam_ref_gray is None:
            self._cam_ref_gray = gray
            self.cam = [0.0, 0.0]
            self.dcam = [0.0, 0.0]
            self.dcam_needs_fit = False
            return (0.0, 0.0)
        (dx, dy), resp = cv2.phaseCorrelate(self._cam_ref_gray, gray)
        # Guard against bogus phaseCorrelate spikes on Boss map background change (real Boss shift is ~54px, <=85px)
        if resp < 0.18 or abs(dx) > 90 or abs(dy) > 40:
            dx, dy = 0.0, 0.0
        elif abs(dx) < 4 and abs(dy) < 4:
            dx, dy = 0.0, 0.0
        self.cam = [float(dx), float(dy)]
        self.dcam = [float(dx * 0.48), float(dy * 0.48)]
        self.dcam_needs_fit = abs(dx) >= 4 or abs(dy) >= 4
        return (self.cam[0], self.cam[1])

    @staticmethod
    def boss_bar_side(img: Optional[np.ndarray]) -> Optional[int]:
        """Which way a leader round pans the camera, from the boss's red health bar (Hongxue BoardRecognizer.FindBossSide).

        +1: bar on the right, the camera pans right and every cell moves about +56 px; -1: bar on the left, -56 px;
        None: no bar (not a leader frame) or both. About 1 ms.
        """
        if img is None:
            return None
        h, w = img.shape[:2]
        step = max(1, w // 640)
        need = w * 12 // 100

        def has_bar(first: int, last: int) -> bool:
            xs = np.arange(w * first // 100, w * last // 100, step)
            matched = 0
            for y in range(h * 34 // 100, h * 49 // 100, max(1, h // 360)):
                px = img[y, xs].astype(np.int32)
                b, g, r = px[:, 0], px[:, 1], px[:, 2]
                m = (r >= 150) & (r * 5 >= g * 8) & (r * 5 >= b * 8)
                best = run = 0
                for v in m:
                    run = run + step if v else 0
                    if run > best:
                        best = run
                        if best >= need:
                            break
                matched = matched + 1 if best >= need else 0
                if matched == 2:
                    return True
            return False

        right, left = has_bar(65, 89), has_bar(11, 35)
        if right == left:
            return None
        return 1 if right else -1

    def fit_dcam(self, img: np.ndarray, allowed_cells: Sequence[Tuple[int, int]]) -> float:
        allowed = set(allowed_cells)
        m = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (35, 100, 100), (85, 255, 255))
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        best_dx, best_sc = None, -1e9
        cy_off = self.dcam[1]
        for dx in range(-200, 201, 2):
            sc = 0.0
            for r, c in CELLS:
                x = int(960 + (c - 5) * DRAG_PITCH[r] + dx)
                y = int(DRAG_ROW_Y[r] + cy_off)
                if not (0 < x < 1920 and 0 < y < 1080):
                    continue
                v = min(float(dt[y, x]), 30.0)
                sc += v if (r, c) in allowed else -v
            sc -= abs(dx - self.dcam[0]) * 0.05
            if sc > best_sc:
                best_dx, best_sc = dx, sc
        if best_dx is not None and best_sc > 60:
            self.dcam[0] = float(best_dx)
        self.dcam_needs_fit = False
        return self.dcam[0]

    def normal_xy(self, r: int, c: int) -> Tuple[int, int]:
        return int(960 + (c - 5.5) * NORM_P[r] + self.cam[0]), int(NORM_Y[r] - 10 + self.cam[1])

    def drag_xy(self, r: int, c: int) -> Tuple[int, int]:
        return int(round(DRAG_CX[r] + (c - 5) * DRAG_PITCH[r] + self.dcam[0])), int(round(DRAG_ROW_Y[r] + self.dcam[1]))

    def bench_xy(self, k: int) -> Tuple[int, int]:
        x, y = BENCH_SLOTS[k]
        return int(x + self.cam[0]), int(y + self.cam[1])

    def bench_drag_xy(self, k: int) -> Tuple[int, int]:
        return int(960 + (9 - k - 5) * 150 + self.dcam[0]), 885

    def item_xy(self, k: int) -> Tuple[int, int]:
        x, y = ITEM_ROW[k]
        return int(x + self.cam[0]), int(y + self.cam[1])

    @staticmethod
    def bench_diff(
        before: np.ndarray,
        after: np.ndarray,
        known: Sequence[Tuple[int, int]] = (),
    ) -> Optional[Tuple[int, int]]:
        d = cv2.cvtColor(cv2.absdiff(before[560:780, 200:1500], after[560:780, 200:1500]), cv2.COLOR_BGR2GRAY)
        for kx, _ky in known:
            x0 = max(0, int(kx) - 200 - 58)
            x1 = max(x0, min(d.shape[1], int(kx) - 200 + 58))
            d[:, x0:x1] = 0
        _, m = cv2.threshold(d, 38, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, _, stt, cen = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return None
        k = 1 + int(np.argmax(stt[1:, 4]))
        if stt[k, 4] < 1400:
            return None
        return int(cen[k][0]) + 200, int(cen[k][1]) + 560 + 10

    @staticmethod
    def board_diff(
        before: np.ndarray,
        after: np.ndarray,
        hint_xy: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """Measure actual newly-placed operator pixel center in normal view (local ROI when hint_xy given)."""
        if hint_xy is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            x0, x1 = max(320, hx - 88), min(1680, hx + 88)
            y0, y1 = max(190, hy - 88), min(610, hy + 88)
        else:
            y0, y1, x0, x1 = 210, 600, 380, 1650
        if x1 <= x0 + 20 or y1 <= y0 + 20:
            return None
        d = cv2.cvtColor(cv2.absdiff(before[y0:y1, x0:x1], after[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(d, 40, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, _, stt, cen = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return None
        k = 1 + int(np.argmax(stt[1:, 4]))
        if stt[k, 4] < 900:
            return None
        return int(cen[k][0]) + x0, int(cen[k][1]) + y0
