"""Reads the HUD numbers by the shape of the game's own digits.

General OCR is not reliable on a lone digit: on 2026-12-08 it read the funds "9" as "2" on every frame. All numbers on the
prep screen use one typeface, so a few templates settle them in well under a millisecond. Returns None rather than a guess.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digit_templates.npz")
H, W = 28, 28


def norm(mask: np.ndarray) -> np.ndarray:
    """A glyph scaled to height H with its proportions kept, centred on H x W, zero mean, unit length."""
    h, w = mask.shape
    nw = max(1, min(W, int(round(w * H / h))))
    g = cv2.resize(mask, (nw, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = np.zeros((H, W), np.float32)
    x = (W - nw) // 2
    out[:, x : x + nw] = g
    out = cv2.GaussianBlur(out, (3, 3), 0)
    out -= out.mean()
    return out / (float(np.linalg.norm(out)) + 1e-6)


def glyphs(gray: np.ndarray, hmin: int, hmax: int, level: Optional[float] = None) -> List[Tuple[int, int, int, int, np.ndarray]]:
    """Bright blobs of digit size that do not touch the top or the bottom of the crop."""
    if level is None:
        level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (gray > level).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (hmin <= h <= hmax and 4 <= w <= h * 1.05 and a >= 0.15 * w * h) or y <= 0 or y + h >= gray.shape[0]:
            continue
        soft = np.where(lab[y : y + h, x : x + w] == i, 255, 0).astype(np.uint8)
        out.append((int(x), int(y), int(w), int(h), soft))
    return sorted(out, key=lambda q: q[0])


class DigitReader:
    def __init__(self, path: str = TEMPLATES):
        z = np.load(path)
        self.t = z["t"].reshape(len(z["d"]), -1)
        self.d = z["d"]

    def classify(self, mask: np.ndarray) -> Tuple[int, float, float]:
        """(digit, similarity, lead over the next digit)"""
        s = self.t @ norm(mask).reshape(-1)
        best = {int(d): float(s[self.d == d].max()) for d in set(self.d.tolist())}
        o = sorted(best.items(), key=lambda kv: -kv[1])
        return o[0][0], o[0][1], o[0][1] - o[1][1]

    def read(self, img: np.ndarray, box: Tuple[int, int, int, int], dark: bool = False, hmin: int = 17, hmax: int = 30,
             need: float = 0.86, lead: float = 0.05) -> Optional[int]:
        """The number in the box, or None. The digits must stand in one line, be of one height and be all clear."""
        x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(img.shape[1], box[2]), min(img.shape[0], box[3])
        sub = img[y1:y2, x1:x2]
        if sub.size == 0 or float(sub.std()) < 4.0:
            return None
        hi, lo = sub.max(axis=2), sub.min(axis=2)
        tries = [255 - hi] if dark else [hi, lo, sub[..., 1]]
        best: Optional[Tuple[float, int]] = None
        for g in tries:
            otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            top = float(np.percentile(g, 98))
            for lv in (otsu, 0.5 * (otsu + top), 0.75 * top):
                row, odd = [], []
                for x, y, w, h, m in glyphs(g, hmin, hmax, lv):
                    d, sc, ld = self.classify(m)
                    if sc >= need and ld >= lead:
                        row.append((x, y, w, h, d, sc))
                    else:
                        odd.append((x, y, w, h))
                if not row:
                    continue
                r0 = max(row, key=lambda q: q[5])
                row = [q for q in row if abs(q[1] - r0[1]) <= 2 and abs(q[3] - r0[3]) <= 2]
                i = row.index(r0)
                a = b = i
                while a > 0 and row[a][0] - (row[a - 1][0] + row[a - 1][2]) <= 9:
                    a -= 1
                while b + 1 < len(row) and row[b + 1][0] - (row[b][0] + row[b][2]) <= 9:
                    b += 1
                row = row[a : b + 1]
                if len(row) > 3 or row[0][0] <= 0 or row[-1][0] + row[-1][2] >= sub.shape[1]:
                    continue  # cut off at the side: part of a number
                lx, rx = row[0][0], row[-1][0] + row[-1][2]
                if any(abs(y - r0[1]) <= 3 and abs(h - r0[3]) <= 3 and (0 <= lx - (x + w) <= 7 or 0 <= x - rx <= 7) for x, y, w, h in odd):
                    continue  # a neighbour of digit size that is not clear
                sc = min(q[5] for q in row) + 0.02 * len(row)
                v = int("".join(str(q[4]) for q in row))
                if best is None or sc > best[0]:
                    best = (sc, v)
        return best[1] if best else None
