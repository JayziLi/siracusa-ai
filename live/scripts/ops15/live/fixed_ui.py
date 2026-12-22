"""Fixed, non-learning UI checks for 1920x1080 MuMu touch coordinates (OPS15 Siracusa, zero OCR)."""
from base64 import b64decode
from zlib import decompress

import cv2
import numpy as np

from runtime import BAND, HERE, MAIN, ROOT, read
from digits import DigitReader
from vision import CARD_X_ALL, ROUND_BOX, VisionEngine


class SyncTimeout(Exception):
    """The known TIME_OUT dialog interrupted a pending action."""


def _marks():
    # Reuse the verified 1920x1080 fixed button masks from OPS14 (no OCR).
    src = ROOT / "scripts/ops14/live/ui_marks.json"
    output = {}
    for key, (box, channel, bits) in read(src).items():
        x, y, x2, y2 = box
        step = 1 if key == "level20" else 2
        w, h = (x2 - x) // step, (y2 - y) // step
        packed = np.frombuffer(decompress(b64decode(bits)), dtype=np.uint8)
        output[key] = box, channel, np.unpackbits(packed, count=h * w).reshape(h, w)
    return output


MARKS = _marks()


def locate(img, key, region=None, threshold=0.77):
    """Compare one known button in its fixed region. Zero text decoding / zero OCR."""
    box, channel, pattern = MARKS[key]
    x, y, right, bottom = region or box
    patch = img[y:bottom, x:right, channel]
    if patch.size == 0 or int(patch.max()) - int(patch.min()) < 24:
        return None
    small = cv2.resize(patch, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    if small.shape[0] < pattern.shape[0] or small.shape[1] < pattern.shape[1]:
        return None
    scores = cv2.matchTemplate(small, pattern, cv2.TM_CCOEFF_NORMED)
    _, high, _, (dx, dy) = cv2.minMaxLoc(scores)
    if high < threshold:
        return None
    return x + 2 * dx + pattern.shape[1], y + 2 * dy + pattern.shape[0]


class FixedUI:
    """Strictly whitelisted geometry, raw color checks, and fixed templates. Never calls OCR."""

    reset_cache = VisionEngine.reset_cache
    reset_camera = VisionEngine.reset_camera
    read_gold = VisionEngine.read_gold
    shop_key = VisionEngine.shop_key
    normal_xy = VisionEngine.normal_xy
    drag_xy = VisionEngine.drag_xy
    bench_xy = VisionEngine.bench_xy
    bench_drag_xy = VisionEngine.bench_drag_xy
    item_xy = VisionEngine.item_xy
    update_cam = VisionEngine.update_cam
    _cam_gray = staticmethod(VisionEngine._cam_gray)
    bench_diff = staticmethod(VisionEngine.bench_diff)
    board_diff = staticmethod(VisionEngine.board_diff)
    is_holding_unit = staticmethod(VisionEngine.is_holding_unit)
    has_green_tiles = staticmethod(VisionEngine.has_green_tiles)
    has_blue_hp_bar = staticmethod(VisionEngine.has_blue_hp_bar)
    has_band_command_ready = staticmethod(VisionEngine.has_band_command_ready)
    is_inspect_open = staticmethod(VisionEngine.is_inspect_open)
    is_slot_dark_empty = staticmethod(VisionEngine.is_slot_dark_empty)
    greenish = staticmethod(VisionEngine.greenish)
    green_tiles = staticmethod(VisionEngine.green_tiles)

    def __init__(self):
        self.reset_cache()
        self.reset_camera()
        self.digits = DigitReader()
        self.upx = 100
        self.cards_x = list(CARD_X_ALL)
        self._last_up_info = (100, False, None)
        self._badge = None
        self._bond_templates = None

    def numrec(self, img, box, fallback_det=False):
        return self.digits.read(img, box, dark=tuple(box) == ROUND_BOX)

    @staticmethod
    def boss_bar_side(img):
        """+1: the red health bar of the leader is on the right of the picture, -1: on the left, None: there is none (two leaders have none), or on
        both. VisionEngine looks down to 49% of the height, but the bars end at 36% to 53%, depending on the leader: it missed three of eight (12-20)."""
        h, w = img.shape[:2]
        need = w * 12 // 100 // 3

        def bar(first, last):
            b, g, r = np.moveaxis(img[h * 34 // 100:h * 57 // 100:3, w * first // 100:w * last // 100:3].astype(np.int32), 2, 0)
            red = np.cumsum((r >= 150) & (r * 5 >= g * 8) & (r * 5 >= b * 8), axis=1)
            rows = (red[:, need:] - red[:, :-need] == need).any(axis=1)
            return bool((rows[1:] & rows[:-1]).any())
        right, left = bar(65, 89), bar(11, 35)
        return None if right == left else 1 if right else -1

    @staticmethod
    def sync_timeout(img):
        if img.shape[:2] != (1080, 1920):
            return False
        if (
            any(img[y, x].min() < 215 for x, y in ((960, 715), (979, 736), (960, 758)))
            or any(img[y, x].max() > 75 for x, y in ((960, 700), (960, 743), (928, 737), (994, 736)))
        ):
            return False
        return locate(img, "timeout", threshold=0.89) is not None

    @staticmethod
    def cancel_button(img):
        if locate(img, "refresh") or locate(img, "alt_refresh"):
            return None
        hit = locate(img, "cancel", (190, 40, 1770, 856), threshold=0.50)
        if not hit:
            return None
        cx, cy = int(hit[0]), int(hit[1])
        patch = img[max(0, cy - 20) : min(img.shape[0], cy + 20), max(0, cx - 20) : min(img.shape[1], cx + 20)]
        if patch.size == 0:
            return None
        # Red cancel box always has strong R > G dominance even over bright snow/ice tiles.
        if float(patch[:, :, 2].mean()) <= float(patch[:, :, 1].mean()) + 20.0:
            return None
        return hit

    def in_facing_mode(self, img, hint_xy=None):
        return bool(self.cancel_button(img))

    @staticmethod
    def opening_enabled(img):
        button = img[962:1024:3, 1534:1810:3]
        active = cv2.inRange(button, (75, 115, 0), (255, 255, 105))
        return cv2.countNonZero(active) > active.size * 0.35

    def _load_bond_templates(self):
        if self._bond_templates is not None:
            return self._bond_templates
        path = ROOT / "downloads/icons/bond" / (MAIN + ".png")
        rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            self._bond_templates = []
            return self._bond_templates
        if rgba.ndim == 3 and rgba.shape[2] == 4:
            alpha = rgba[:, :, 3]
            ys, xs = np.where(alpha > 24)
            tmpl = alpha[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if len(xs) and len(ys) else alpha
        else:
            tmpl = cv2.cvtColor(rgba, cv2.COLOR_BGR2GRAY) if rgba.ndim == 3 else rgba
        # Multi-scale polarity-invariant templates around the briefing icon size (~56-72 px).
        self._bond_templates = [cv2.resize(tmpl, (sz, sz), interpolation=cv2.INTER_AREA) for sz in (48, 56, 64, 72)]
        return self._bond_templates

    def group(self, img):
        """Locate the unique briefing group containing Siracusa (siracusaShip) using its fixed icon."""
        templates = self._load_bond_templates()
        if not templates or img.shape[:2] != (1080, 1920):
            return None
        best_per_group = []
        for grp, offset in enumerate((0, 645)):
            best_score = -1.0
            best_xy = None
            for row, xvals in enumerate(((200, 350, 500), (275, 425))):
                for x in xvals:
                    cx, cy = x + offset, 395 + 195 * row
                    patch = cv2.cvtColor(img[cy - 60 : cy + 60, cx - 60 : cx + 60], cv2.COLOR_BGR2GRAY)
                    if patch.size == 0 or int(patch.max()) - int(patch.min()) < 24:
                        continue
                    for tmpl in templates:
                        if patch.shape[0] < tmpl.shape[0] or patch.shape[1] < tmpl.shape[1]:
                            continue
                        res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
                        # Selected group renders dark-on-cyan; unselected renders white-on-dark -> use abs().
                        sc = float(np.abs(res).max())
                        if np.isfinite(sc) and sc > best_score:
                            best_score = sc
                            best_xy = (cx, cy)
            best_per_group.append((best_score, grp, best_xy))
        best_per_group.sort(reverse=True)
        top_sc, top_grp, top_xy = best_per_group[0]
        sec_sc = best_per_group[1][0]
        # Require both a strong absolute match and a clear margin over the rival group.
        if top_xy is not None and top_sc >= 0.58 and (top_sc - sec_sc) >= 0.18:
            return (top_grp, top_xy[0], top_xy[1])
        return None

    def find_band_in_grid(self, img):
        """Locate Suzuran (band_gain) card center in the left strategy grid (x=0..1500, y=150..960)."""
        if img.shape[:2] != (1080, 1920):
            return None
        path = ROOT / "downloads/icons/band" / (BAND + ".png")
        icon = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if icon is None:
            return None
        roi = cv2.cvtColor(img[150:960, 0:1500], cv2.COLOR_BGR2GRAY)
        best_sc, best_xy = -1.0, None
        for sz in (130, 150, 170, 190):
            t = cv2.resize(icon, (sz, sz), interpolation=cv2.INTER_AREA)
            crop = t[int(sz * 0.2) : int(sz * 0.8), int(sz * 0.2) : int(sz * 0.8)]
            res = cv2.matchTemplate(roi, crop, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best_sc:
                best_sc = float(mx)
                best_xy = (int(loc[0] + crop.shape[1] // 2), int(150 + loc[1] + crop.shape[0] // 2))
        if best_xy is not None and best_sc >= 0.58:
            return best_xy
        return None

    def band_selected(self, img):
        """Verify Suzuran (band_gain) icon is currently selected on the strategy detail panel."""
        if not locate(img, "selected"):
            return False
        if self._badge is None:
            path = ROOT / "downloads/icons/band" / (BAND + ".png")
            icon = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if icon is None:
                return False
            self._badge = cv2.resize(icon, (270, 270))[68:202, 68:202]
        panel = cv2.cvtColor(img[285:445, 1612:1772], cv2.COLOR_BGR2GRAY)
        return float(cv2.matchTemplate(panel, self._badge, cv2.TM_CCOEFF_NORMED).max()) > 0.78

    @staticmethod
    def level20(img):
        _, _, badge = MARKS["level20"]
        patch = img[1008:1064, 20:200, 2]
        for width in (162, 166, 170, 158):
            pattern = cv2.resize(badge, (width, 36), interpolation=cv2.INTER_NEAREST)
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(patch, pattern, cv2.TM_CCOEFF_NORMED))
            if score < 0.69:
                continue
            digits = patch[y : y + 36, x + width - 40 : x + width + 2]
            if cv2.matchTemplate(digits, pattern[:, -38:], cv2.TM_CCOEFF_NORMED).max() >= 0.77:
                return True
        return False

    @staticmethod
    def strategy_open(img):
        """The panel of one strategy stands beside the grid, with its 确认选择 button; the grid is found only then."""
        return bool(locate(img, "selected"))

    @staticmethod
    def squad_empty(img):
        """自选编队: both counters read 0/2."""
        zero = cv2.imread(str(HERE / "squad_zero.png"))
        if zero is None:
            raise FileNotFoundError("squad_zero.png")
        return all(float(cv2.matchTemplate(img[y:y + 66, 1776:1916, 1], zero[..., 1], cv2.TM_CCOEFF_NORMED).max()) > 0.88 for y in (322, 706))

    @staticmethod
    def choice_confirm(img, slot):
        x = (480, 960, 1440)[slot]
        return locate(img, "pick", (x - 150, 686, x + 192, 776))

    def equipment_ready(self, img, funds):
        if self.sync_timeout(img):
            raise SyncTimeout
        return self.read_gold(img) == funds and not self.has_blue_hp_bar(img) and not self.holding_equipment(img)

    @staticmethod
    def holding_equipment(img):
        if img.shape[:2] != (1080, 1920):
            return False
        icon = cv2.cvtColor(img[840:949, 1738:1826], cv2.COLOR_BGR2HSV)
        red = (
            cv2.inRange(icon, (0, 110, 120), (10, 255, 255))
            | cv2.inRange(icon, (170, 110, 120), (179, 255, 255))
        )
        if cv2.countNonZero(red) < red.size * 0.30:
            return False
        shelf = cv2.cvtColor(img[712:768, 780:1350], cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(shelf, (75, 45, 130), (99, 255, 255))
        return cv2.countNonZero(cyan) >= cyan.size * 0.45

    @staticmethod
    def submitting(img):
        """正在提交反馈至神经……: a dark band over the lower half of the shop (from y 912) while the client waits for the server. It eats every
        touch, and it stays 0.2-0.3 s longer than memory needs to show the answer (12-19: 4 of 6 lost taps). The brightness right below
        its edge against that right above: 0.26-0.67 with it, 0.72 and more without (5,000 pictures of three games)."""
        if img.shape[:2] != (1080, 1920):
            return False
        band = cv2.cvtColor(img[902:923, 190:1640], cv2.COLOR_BGR2GRAY)
        return float(band[14:].mean()) < .70 * max(1., float(band[:7].mean()))

    @staticmethod
    def core_broken(img):
        """The result says 模拟完成 as soon as round 14 is passed. Only the second, red check mark tells that the hidden core was broken."""
        b, g, r = cv2.split(img[414:456, 544:588])
        return int(((r > 170) & (g < 110) & (b < 110)).sum()) > 200         # 501 in the three games that were won, 0 in the four others

    def is_shop_open(self, img):
        if img.shape[:2] != (1080, 1920):
            return False
        return bool(
            (locate(img, "refresh") and locate(img, "ready"))
            or (locate(img, "alt_refresh") and locate(img, "alt_ready"))
        )

    def is_shop_collapsed(self, img):
        if img.shape[:2] != (1080, 1920):
            return False
        has_ready = bool(locate(img, "ready") or locate(img, "alt_ready"))
        has_refresh = bool(locate(img, "refresh") or locate(img, "alt_refresh"))
        return has_ready and not has_refresh and not self.in_facing_mode(img) and not self.is_holding_unit(img)

    def detect_phase(self, img):
        if img.shape[:2] != (1080, 1920):
            return "unknown", {}
        if self.sync_timeout(img):
            raise SyncTimeout
        if self.is_shop_open(img) and self.read_gold(img) is not None:
            return "prep", {"round": self.numrec(img, ROUND_BOX), "shop_open": True}
        if self.is_shop_collapsed(img):
            return "prep", {"round": self.numrec(img, ROUND_BOX), "shop_open": False}
        if locate(img, "draft"):
            return "tactical_choice", {}
        if locate(img, "confirm", (780, 330, 1140, 500), 0.70) and int(img[730, 1180, 2]) > int(img[730, 1180, 1]) + 40:
            return "confirm_ready", {}
        if locate(img, "result"):
            if locate(img, "win"):
                return "result", {"win": self.core_broken(img), "done": True}
            if locate(img, "lose"):
                return "result", {"win": False}
        if locate(img, "briefing") and locate(img, "proceed"):
            return "briefing", {}
        if locate(img, "strategy"):
            return "strategy_select", {}
        if locate(img, "squad") and self.opening_enabled(img):
            return "diy_squad", {}
        if locate(img, "solo", (1410, 816, 1576, 894), 0.71) and img[860, 1380].min() > 125:
            if locate(img, "single", (1640, 950, 1880, 1076)):      # the hall of 12-18 has it 20 px higher than that of OPS14
                return "solo", {}
            if locate(img, "reconnect", (1660, 916, 1890, 1024)):
                return "reconnect", {}
        if locate(img, "start"):
            return "difficulty", {}
        if locate(img, "login") or locate(img, "title"):
            return "relogin", {}
        return "unknown", {}
