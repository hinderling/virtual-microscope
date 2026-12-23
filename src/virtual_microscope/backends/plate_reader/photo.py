"""Photograph of the plate: what a camera above the light pad sees.

``optics.py`` has worked out where the light of every pixel went.  Here the pixel gets its colour:
Beer-Lambert absorption by the dyes on its path, streaks and crystals, bubbles, the marker pen and
the dirt that any used plate and light pad carry, and finally the camera's tone curve and noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.plate_reader import optics
from virtual_microscope.backends.plate_reader.assay import (
    GRID,
    HALF,
    N_COLS,
    N_ROWS,
    PROTOCOLS,
    Protocol,
    smooth,
)

N_WELLS = N_ROWS * N_COLS
LN10 = 2.302585
WELL_AREA = np.pi * (0.5 * (optics.R_FLOOR + optics.R_TOP)) ** 2
WELL_X = np.tile((np.arange(N_COLS) - 5.5) * optics.PITCH, N_ROWS)
WELL_Y = np.repeat((np.arange(N_ROWS) - 3.5) * optics.PITCH, N_COLS)
DETAIL = 90                      # texture samples across a well floor
_BUMP_PX = 12.0                  # samples per mm of the plate surface maps
_PAD_PX = 7.0                    # samples per mm of the light pad (240 x 180 mm)

# Ceiling lights seen from the plate: (direction x/z, y/z, half length, half width, angle, power).
# They only show as small glints where the curved liquid mirrors them.
ROOM_LAMPS = np.array([
    [0.52, -0.50, 0.20, 0.030, 0.35, 7.0],
    [0.66, -0.36, 0.20, 0.030, 0.35, 7.0],
    [-0.75, 0.25, 0.10, 0.22, 0.1, 1.2],
])


@dataclass
class WellState:
    """All that the camera needs to know about the wells at one moment."""

    od: np.ndarray            # absorbance of dye in the finished well, blank subtracted (8, 12)
    reaction: np.ndarray      # share of it formed so far
    stopped: np.ndarray       # share of the formed dye turned into its final colour
    level: np.ndarray         # filling state
    pattern: np.ndarray       # streaks, relative concentration (96, GRID, GRID)
    glow: np.ndarray | None = None       # emission of glowing assays (0 to ~1)
    time: float = 0.0                    # protocol time, moves bubbles
    dispenser_x: float | None = None


# ── Things on the plate and on the pad ───────────────────────────────────────


def _curve(rng, start, length, bend, n=40):
    """A loosely bent line: lint, scratches and handwriting are never straight."""
    ang = rng.uniform(0, 2 * np.pi)
    turn = np.cumsum(rng.normal(0, bend, n)) / np.sqrt(n)
    a = ang + cv2.GaussianBlur(turn.reshape(1, -1), (0, 0), 3.0).ravel() * 3.0
    step = length / n
    return np.column_stack([start[0] + np.cumsum(np.cos(a)) * step,
                            start[1] + np.cumsum(np.sin(a)) * step])


def _stroke(img, pts, value, width):
    """Anti-aliased polyline in sub-pixel coordinates."""
    q = np.round(np.asarray(pts) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [q], False, value, max(1, int(round(width))), cv2.LINE_AA, 4)


def _dirt(rng, shape, ppmm, n_specks, n_lint):
    """Transmission map with dust specks and lint."""
    h, w = shape
    dark = np.zeros((h, w), np.float32)
    for _ in range(n_specks):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = min(0.32, 0.05 * np.exp(rng.normal(0.4, 0.55))) * ppmm
        ax = (max(1, int(16 * r)), max(1, int(16 * r * rng.uniform(0.5, 1.0))))
        cv2.ellipse(dark, (int(16 * x), int(16 * y)), ax, rng.uniform(0, 180), 0, 360,
                    float(rng.uniform(0.25, 0.75)), -1, cv2.LINE_AA, 4)
    for _ in range(n_lint):
        pts = _curve(rng, (rng.uniform(0, w), rng.uniform(0, h)), rng.uniform(1.2, 5.0) * ppmm, 1.6)
        _stroke(dark, pts, float(rng.uniform(0.25, 0.55)), 0.09 * ppmm)
    return dark


def _handwriting(rng, text, height_mm):
    """Strokes of a hastily written word (mm), built from a script-like stroke font."""
    canvas = np.zeros((90, 60 + 46 * len(text)), np.uint8)
    x = 12.0
    out = np.zeros_like(canvas)
    for ch in text:
        glyph = np.zeros_like(canvas)
        size = 1.55 * rng.uniform(0.9, 1.1)
        cv2.putText(glyph, ch, (int(x), 62), cv2.FONT_HERSHEY_SIMPLEX, size, 255, 5, cv2.LINE_AA)
        (gw, _), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, size, 5)
        slant, rot = rng.uniform(-0.28, -0.12), rng.normal(0, 0.05)
        m = np.array([[1, slant + rot, -slant * 62], [-rot, 1, rng.normal(0, 2.2) + rot * x]],
                     np.float32)
        out = np.maximum(out, cv2.warpAffine(glyph, m, (canvas.shape[1], canvas.shape[0])))
        x += gw * rng.uniform(0.82, 0.98)
    # the hand wobbles: smooth random displacement
    h, w = out.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = [cv2.resize(rng.normal(0, 1, (4, max(4, w // 22))).astype(np.float32), (w, h),
                    interpolation=cv2.INTER_CUBIC) * 1.7 for _ in range(2)]
    out = cv2.remap(out, xx + n[0], yy + n[1], cv2.INTER_LINEAR)
    k = height_mm * _BUMP_PX / 46.0
    out = out[:, : int(x + 14)]
    return cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _paste_max(img, patch, x, y):
    """Merge a patch by maximum, clipped at the border."""
    h, w = img.shape
    ph, pw = patch.shape
    x, y = int(x), int(y)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + pw, w), min(y + ph, h)
    if x1 > x0 and y1 > y0:
        s = patch[y0 - y : y1 - y, x0 - x : x1 - x]
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], s)


def plate_surface(seed: int, protocol: Protocol, row_groups, dye_rgb):
    """Relief of the top face (mm) and its transmission: lettering, pen, droplets, wear."""
    rng = np.random.default_rng(seed + 870)
    s = _BUMP_PX
    w, h = int(round(optics.PLATE_W * s)), int(round(optics.PLATE_H * s))
    relief = np.zeros((h, w), np.float32)
    dark = np.zeros((h, w), np.float32)
    tint = np.ones((3, h, w), np.float32)

    def at(x, y):
        return (x + optics.PLATE_W / 2) * s, (y + optics.PLATE_H / 2) * s

    # moulded letters and numbers
    letters = np.zeros((h, w), np.uint8)

    def mould(text, x, y, size_mm):
        scale = size_mm * s / 21.0
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 4)
        px, py = at(x, y)
        cv2.putText(letters, text, (int(px - tw / 2), int(py + th / 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, 255, 4, cv2.LINE_AA)

    for r in range(N_ROWS):
        mould("ABCDEFGH"[r], -56.6, (r - 3.5) * optics.PITCH, 2.4)
    for c in range(N_COLS):
        mould(str(c + 1), (c - 5.5) * optics.PITCH, -37.5, 1.8)
    relief += cv2.GaussianBlur(letters, (0, 0), 0.9).astype(np.float32) / 255 * 0.16
    # sink marks and slight waviness of moulded plastic
    wave = cv2.resize(rng.normal(0, 1, (18, 26)).astype(np.float32), (w, h),
                      interpolation=cv2.INTER_CUBIC)
    relief += wave * 0.012
    for _ in range(int(rng.integers(16, 30))):   # hair scratches
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        pts = _curve(rng, (x, y), rng.uniform(3, 22) * s, 0.12)
        _stroke(relief, pts, float(rng.uniform(-0.03, -0.012)), 1)

    # marker pen: assay name, date and a line between the compounds, as people do
    ink = np.zeros((h, w), np.float32)
    words = f"{protocol.note} {int(rng.integers(1, 29))}.{int(rng.integers(1, 13))}."
    word = _handwriting(rng, words, 2.9)
    px, py = at(rng.uniform(-50, 8), 34.7)
    _paste_max(ink, word, px, py)
    for y in row_groups:
        # nobody draws 11 cm in one go: the hand is set down again, a little off
        stops = np.concatenate([[rng.uniform(-58, -55)], np.sort(rng.uniform(-35, 35, 2)),
                                [rng.uniform(52, 57)]])
        drift = y + rng.normal(0, 0.2)
        for x0, x1 in zip(stops[:-1] - rng.uniform(0, 2.5, 3), stops[1:]):
            n = max(8, int(x1 - x0))
            dy = cv2.GaussianBlur(rng.normal(0, 1, (1, n)).astype(np.float32), (0, 0), 5).ravel()
            slope = np.linspace(0, rng.normal(0, 0.45), n)
            px, py = at(np.linspace(x0, x1, n), np.clip(drift + 0.9 * dy + slope, y - 0.9, y + 0.9))
            _stroke(ink, np.column_stack([px, py]), 1.0, rng.uniform(0.42, 0.6) * s)
            drift += slope[-1] + rng.normal(0, 0.22)
    # the felt tip skips on polystyrene
    patchy = cv2.GaussianBlur(rng.normal(0, 1, (h // 2, w // 2)).astype(np.float32), (0, 0), 1.6)
    patchy = cv2.resize(patchy, (w, h)) * 2.2
    ink = cv2.GaussianBlur(ink, (0, 0), 1.1) * np.clip(0.86 + 0.16 * patchy, 0.35, 1.0)
    pen = np.array([[0.05, 0.05, 0.06], [0.04, 0.07, 0.30], [0.35, 0.03, 0.05]])[
        int(rng.choice(3, p=[0.55, 0.35, 0.10]))]
    tint *= 1.0 - ink[None] * (1.0 - pen[:, None, None].astype(np.float32))

    # droplets that missed the well: lenses of reagent on the deck and on the rims
    for _ in range(int(rng.integers(5, 12))):
        c, r = rng.integers(0, N_COLS), rng.integers(0, N_ROWS)
        a = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(4.6, 6.0)
        x, y = at((c - 5.5) * 9 + d * np.cos(a), (r - 3.5) * 9 + d * np.sin(a))
        rad = float(np.clip(np.exp(rng.normal(-0.75, 0.45)), 0.2, 1.1)) * s
        n = int(rad * 1.6) + 3
        yy, xx = np.mgrid[-n : n + 1, -n : n + 1].astype(np.float32)
        ang = np.arctan2(yy, xx)
        wob = 1 + 0.10 * np.cos(2 * ang + rng.uniform(0, 6)) + 0.06 * np.cos(3 * ang + rng.uniform(0, 6))
        u = np.hypot(xx, yy) / (rad * wob)
        cap = np.sqrt(np.clip(1 - u * u, 0, 1)) * rad / s * 0.45
        _paste_max(relief, cap.astype(np.float32), x - n, y - n)
        if rng.random() < 0.65:   # carries dye
            deep = np.clip(1 - u**4, 0, 1) * rng.uniform(0.15, 0.8)
            x0, y0 = int(x - n), int(y - n)
            if x0 >= 0 and y0 >= 0 and x0 + 2 * n + 1 < w and y0 + 2 * n + 1 < h:
                for k in range(3):
                    tint[k, y0 : y0 + 2 * n + 1, x0 : x0 + 2 * n + 1] *= np.exp(
                        -deep * LN10 * dye_rgb[k]).astype(np.float32)

    # a greasy fingerprint near one short side: ridges scatter a little light
    fx, fy = at(rng.choice([-1, 1]) * rng.uniform(54, 60), rng.uniform(-24, 24))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ex, ey = (xx - fx) / (7.0 * s), (yy - fy) / (9.5 * s)
    inside = np.clip(1.3 - (ex * ex + ey * ey), 0, 1)
    ridge = np.sin(2 * np.pi * np.hypot((xx - fx) * 1.25, yy - fy + 3.5 * s + 2.0 * np.sin(xx / 21))
                   / (0.52 * s))
    dark += (0.045 * inside * np.clip(0.4 + ridge + 0.5 * patchy, 0, 1)).astype(np.float32)
    dark += _dirt(rng, (h, w), s, 90, 9)
    tint *= 1.0 - np.clip(dark, 0, 0.9)[None]
    return relief, np.ascontiguousarray(tint, np.float32)


def light_pad(seed: int, lit: bool = True) -> np.ndarray:
    """Brightness of the light pad under the plate, 240 x 180 mm: uneven, dusty, scratched.

    Glowing plates are photographed with the pad off (``lit=False``).
    """
    rng = np.random.default_rng(seed + 880)
    w, h = int(240 * _PAD_PX), int(180 * _PAD_PX)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * rng.uniform(0.44, 0.56), h * rng.uniform(0.44, 0.56)
    pad = 1.0 - 0.13 * ((xx - cx) / w * 2) ** 2 - 0.10 * ((yy - cy) / h * 2) ** 2
    pad *= 1.0 + 0.012 * cv2.resize(rng.normal(0, 1, (7, 9)).astype(np.float32), (w, h),
                                    interpolation=cv2.INTER_CUBIC)
    dark = _dirt(rng, (h, w), _PAD_PX, 150, 16)
    for _ in range(12):
        pts = _curve(rng, (rng.uniform(0, w), rng.uniform(0, h)), rng.uniform(8, 60) * _PAD_PX, 0.10)
        _stroke(dark, pts, float(rng.uniform(0.05, 0.16)), 1)
    # dried rings where something wet once stood
    for _ in range(int(rng.integers(2, 5))):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(1.5, 7) * _PAD_PX
        ang = np.arctan2(yy - y, xx - x)
        rr = np.hypot(xx - x, yy - y) / (r * (1 + 0.07 * np.cos(2 * ang + r) + 0.05 * np.cos(5 * ang)))
        dark += 0.10 * np.exp(-(((rr - 1) / 0.06) ** 2)) + 0.03 * (rr < 1)
    dark = cv2.GaussianBlur(dark, (0, 0), 0.7)
    pad = (pad * (1.0 - np.clip(dark, 0, 0.85))).astype(np.float32)
    return _nest(rng, pad, 0.05) if lit else _nest(rng, 0.03 * pad, 0.0)


def _nest(rng, pad, glare):
    """Lay the plate holder over the pad: black anodised aluminium with a window for the plate."""
    h, w = pad.shape
    k = _PAD_PX
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (xx - w / 2) / k, (yy - h / 2) / k
    turn = rng.normal(0, 0.003)              # the plate never sits quite square in it
    x, y = x + turn * y, y - turn * x
    qx, qy = np.abs(x) - 67.2 + 5.0, np.abs(y) - 46.6 + 5.0
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - 5.0
    # stops that the plate is pushed against, and a sprung finger on the other side
    for cx, cy, ax, ay in ((-65.6, -24, 1.9, 3.2), (-65.6, 25, 1.9, 3.2), (-31, 44.7, 3.4, 2.1),
                           (65.7, 8, 1.9, 5.5)):
        px, py = np.abs(x - cx) - ax + 1.0, np.abs(y - cy) - ay + 1.0
        stop = np.hypot(np.maximum(px, 0), np.maximum(py, 0)) + np.minimum(np.maximum(px, py), 0) - 1.0
        d = np.maximum(d, -stop)
    blasted = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8) * 0.5
    cloudy = cv2.resize(rng.normal(0, 1, (12, 16)).astype(np.float32), (w, h),
                        interpolation=cv2.INTER_CUBIC)
    metal = 0.050 * (1.0 + 0.24 * blasted + 0.05 * cloudy) * (1.0 - 0.0022 * (x + y))
    metal += glare * np.exp(-np.maximum(d, 0) / 3.0)            # glare of the pad next to it
    # the milled edge catches light; its coat is worn off here and there
    wear = cv2.resize(rng.normal(0, 1, (h // 9, w // 9)).astype(np.float32), (w, h),
                      interpolation=cv2.INTER_CUBIC)
    gy, gx = np.gradient(cv2.GaussianBlur(d, (0, 0), 2.0), 1.0 / k)
    facing = np.clip(0.42 + 0.75 * (gy - gx), 0.08, 1.2)        # the room light comes from one side
    bright = 0.13 if glare > 0 else 0.055
    metal += np.exp(-(((d - 0.35) / 0.28) ** 2)) * facing * bright * (1 + 0.4 * np.clip(wear, -1, 3))
    marks = np.zeros((h, w), np.float32)
    for _ in range(38):                      # scratches down to the bare metal
        pts = _curve(rng, (rng.uniform(0, w), rng.uniform(0, h)), rng.uniform(2, 24) * k, 0.10)
        _stroke(marks, pts, float(rng.uniform(0.03, 0.12)), 1)
    for _ in range(110):                     # dust
        c = (int(16 * rng.uniform(0, w)), int(16 * rng.uniform(0, h)))
        cv2.circle(marks, c, int(16 * k * rng.uniform(0.05, 0.16)), float(rng.uniform(0.05, 0.22)),
                   -1, cv2.LINE_AA, 4)
    # engraved corner mark: well A1 belongs here
    sx, sy = int(w / 2 - 62.5 * k), int(h / 2 - 48.4 * k)
    cv2.putText(marks, "A1", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.112 * k, 0.26, 2, cv2.LINE_AA)
    metal += cv2.GaussianBlur(marks, (0, 0), 0.6)
    for cx, cy in ((-74, -55), (74, -55), (-74, 55), (74, 55), (0, -56.5), (0, 56.5)):   # screws
        r = np.hypot(x - cx, y - cy)
        ang = np.arctan2(y - cy, x - cx)
        head = np.clip((3.0 - r) * k / 1.5, 0, 1)
        shine = 0.075 + 0.05 * np.cos(ang + 2.2) * np.exp(-(((r - 2.6) / 0.35) ** 2))
        socket = np.clip((1.35 - r * np.cos(np.mod(ang + cx, np.pi / 3) - np.pi / 6)) * k / 1.5, 0, 1)
        metal = metal * (1 - head) + head * shine * (1 - 0.8 * socket)
        metal *= 1 - 0.7 * np.exp(-(((r - 3.15) / 0.18) ** 2))
    over = np.clip(d * k / 1.6 + 0.5, 0, 1)
    pad = pad * (1.0 - 0.10 * np.exp(-np.maximum(-d, 0) / 1.2))  # the gap is a little darker
    return (pad * (1 - over) + np.maximum(metal, 0.01) * over).astype(np.float32)


def _disc_coords(n):
    c = ((np.arange(n) + 0.5) / n - 0.5) * 2 * HALF
    return np.meshgrid(c.astype(np.float32), c.astype(np.float32))


def crystal_field(seed: int) -> np.ndarray:
    """Formazan on the well floor before it dissolves: needles and clumps where cells grew.

    Values are the amount below which a spot is still free of crystals (0 = first to be covered).
    """
    rng = np.random.default_rng(seed + 890)
    n = N_WELLS
    x, y = _disc_coords(DETAIL)
    u = np.hypot(x, y) / 3.2
    out = np.empty((n, DETAIL, DETAIL), np.float32)
    big = rng.normal(0, 1, (n, 7, 7)).astype(np.float32)
    mid = rng.normal(0, 1, (n, 26, 26)).astype(np.float32)
    fine = rng.normal(0, 1, (n, DETAIL, DETAIL)).astype(np.float32)
    needles = np.zeros((4, DETAIL * 2, DETAIL * 2), np.float32)
    for img in needles:                      # crystals grow as fine needles in little fans
        for _ in range(420):
            c, a = rng.uniform(0, 2 * DETAIL, 2), rng.uniform(0, np.pi)
            for _ in range(3):
                q, l = a + rng.normal(0, 0.4), rng.uniform(2, 6)
                _stroke(img, [c, c + l * np.array([np.cos(q), np.sin(q)])],
                        float(rng.uniform(0.4, 1.0)), 1)
    swirl = rng.uniform(0, 6.28, n)
    for w in range(n):
        f = 0.55 * cv2.resize(big[w], (DETAIL, DETAIL), interpolation=cv2.INTER_CUBIC)
        f += 0.55 * cv2.resize(mid[w], (DETAIL, DETAIL), interpolation=cv2.INTER_CUBIC)
        # every well shows another piece of the needle field
        o = rng.integers(0, DETAIL, 2)
        part = needles[w % 4][o[0] : o[0] + DETAIL, o[1] : o[1] + DETAIL]
        part = part[:: 1 if w % 3 else -1, :: 1 if w % 2 else -1]
        f += 1.9 * (part - 0.3) + 0.9 * cv2.GaussianBlur(fine[w], (0, 0), 0.8)
        # shaking on the way to the reader swept cells to one side and to the rim
        f += 0.7 * u**3 + 0.35 * (x * np.cos(swirl[w]) + y * np.sin(swirl[w])) / 3.2
        out[w] = f
    rank = (out - out.min()) / (out.max() - out.min())
    return 1.0 - rank


def debris_field(seed: int, contaminated) -> np.ndarray:
    """Absorbance of lint and specks that fell into some wells."""
    rng = np.random.default_rng(seed + 891)
    out = np.zeros((N_WELLS, DETAIL, DETAIL), np.float32)
    k = DETAIL / (2 * HALF)
    for w in range(N_WELLS):
        img = np.zeros((DETAIL, DETAIL), np.float32)
        for _ in range(int(rng.poisson(0.5))):
            a, r = rng.uniform(0, 6.28), 3.0 * np.sqrt(rng.uniform())
            c = (int(16 * (DETAIL / 2 + r * k * np.cos(a))), int(16 * (DETAIL / 2 + r * k * np.sin(a))))
            cv2.circle(img, c, int(16 * rng.uniform(0.4, 1.0)), float(rng.uniform(0.2, 0.7)), -1,
                       cv2.LINE_AA, 4)
        if w in contaminated or rng.random() < 0.025:
            pts = _curve(rng, DETAIL / 2 + rng.uniform(-16, 16, 2), rng.uniform(1.5, 4.5) * k, 0.7)
            _stroke(img, pts, float(rng.uniform(0.3, 0.7)), 1)
        out[w] = LN10 * cv2.GaussianBlur(img, (0, 0), 0.75)
    return out


# ── Colour of the wells ──────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def _tex(a, w, x, y):
    n = a.shape[1]
    u = (x + HALF) / (2 * HALF) * n - 0.5
    v = (y + HALF) / (2 * HALF) * n - 0.5
    u = min(max(u, 0.0), n - 1.001)
    v = min(max(v, 0.0), n - 1.001)
    j = int(u)
    i = int(v)
    fu = u - j
    fv = v - i
    return (a[w, i, j] * (1 - fu) + a[w, i, j + 1] * fu) * (1 - fv) + (
        a[w, i + 1, j] * (1 - fu) + a[w, i + 1, j + 1] * fu) * fv


@njit(cache=True, nogil=True, fastmath=True)
def _relight(layers, own, ink, state, pattern, crystals, debris, ka, kb, light, lamp, out):
    """Clear plate: light through every liquid pixel for the current colours."""
    cr_rgb = (2.0, 3.1, 1.9)
    for n in range(own.shape[0]):
        w = own[n]
        s = state[w]
        l0 = int(s[0])
        f = s[0] - l0
        r = g = b = 0.0
        wsum = 0.0
        for q in range(2):
            k = l0 + q
            fw = f if q else 1.0 - f
            if fw < 1e-3:
                continue
            p = layers[k, n]
            wsum += fw * p[3]
            if p[1] < 2e-3:
                r += fw * p[0]
                g += fw * p[0]
                b += fw * p[0]
                continue
            m = _tex(pattern, w, p[4], p[5])
            conv = 1.0
            if s[5] < 0.9995:
                conv = 1.0 - np.exp(m * np.log(1.0 - s[5]))
            rel = p[2] * s[1 + k]
            a = rel * s[4] * (1.0 - conv) * (1.0 + s[6] * (m - 1.0))
            c = rel * s[7] * conv * (1.0 + s[8] * (m - 1.0))
            solid = 0.0
            if s[9] > 0.002:
                t = (s[9] - _tex(crystals, w, p[6], p[7])) * 4.0
                if t > 0.0:
                    solid = min(t, 1.0) * s[10]
            if s[11] > 0.0:
                grey = _tex(debris, w, p[6], p[7])
                a0 = grey + solid * cr_rgb[0]
                a1 = grey + solid * cr_rgb[1]
                a2 = grey + solid * cr_rgb[2]
            else:
                a0, a1, a2 = solid * cr_rgb[0], solid * cr_rgb[1], solid * cr_rgb[2]
            r += fw * (p[0] + p[1] * np.exp(np.float32(-(a * ka[0] + c * kb[0] + a0))))
            g += fw * (p[0] + p[1] * np.exp(np.float32(-(a * ka[1] + c * kb[1] + a1))))
            b += fw * (p[0] + p[1] * np.exp(np.float32(-(a * ka[2] + c * kb[2] + a2))))
        out[n, 0] = r * light[0] * ink[n, 0] + wsum * lamp[0]
        out[n, 1] = g * light[1] * ink[n, 1] + wsum * lamp[1]
        out[n, 2] = b * light[2] * ink[n, 2] + wsum * lamp[2]


@njit(cache=True, nogil=True, fastmath=True)
def _glow(layers, own, state, pattern, debris, colour, ambient, lamp, wall, out, shine):
    """Black or white plate: light made in the liquid, seen directly and on the wall above it."""
    for n in range(own.shape[0]):
        w = own[n]
        s = state[w]
        l0 = int(s[0])
        f = s[0] - l0
        e = 0.0
        amb = 0.0
        spec = 0.0
        for q in range(2):
            fw = f if q else 1.0 - f
            if fw < 1e-3:
                continue
            p = layers[l0 + q, n]
            amb += fw * p[0]
            spec += fw * p[3]
            if p[1] > 2e-3:
                m = _tex(pattern, w, p[4], p[5])
                conv = m
                if s[5] < 0.9995:
                    conv = (1.0 - np.exp(m * np.log(1.0 - s[5]))) / (s[5] + 1e-6)
                grey = np.exp(-0.9 * _tex(debris, w, p[4], p[5])) if s[11] > 0.0 else 1.0
                # the lamp comes in from one side and the curved surface gathers its light
                side = 1.0 + 0.045 * (0.8 * p[4] - 0.6 * p[5]) + 0.012 * (p[4] * p[4] + p[5] * p[5])
                e += fw * p[1] * grey * (0.25 + 0.75 * p[2] * s[1 + l0 + q]) * side * (
                    1.0 + s[8] * (conv - 1.0))
            e += fw * p[6] * wall
        e *= s[7]
        shine[n] = e
        for c in range(3):
            out[n, c] = e * colour[c] + amb * ambient[c] + spec * lamp[c]


@njit(cache=True, nogil=True, fastmath=True)
def _develop(lin, tone, spread, grain, starts, gain, out):
    """Camera: tone curve, then photon and read noise (``spread`` per tone)."""
    h, w = lin.shape[:2]
    top = tone.shape[0] - 1
    k_gain = np.float32(gain * TONE_STEPS)
    half = np.float32(0.5)
    for i in range(h):
        o = starts[i]
        for j in range(w):
            for c in range(3):
                k = int(lin[i, j, c] * k_gain + half)
                k = 0 if k < 0 else (top if k > top else k)
                x = tone[k] + grain[o] * spread[k] + half
                o += 1
                out[i, j, c] = np.uint8(min(max(x, np.float32(0.0)), np.float32(255.0)))


TONE_STEPS = 4096


def _tone_curve(contrast, read_noise, shot_noise):
    """Brightness (0-255) and its noise for linear light in steps of 1/TONE_STEPS."""
    v = np.arange(2 * TONE_STEPS) / TONE_STEPS
    v = np.where(v > 0.8, 0.8 + 0.2 * (1 - np.exp(-(v - 0.8) / 0.2)), v)   # highlight roll-off
    s = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)
    s = s + contrast * (s - 0.5) * s * (1 - s) * 2
    tone = np.clip(s, 0, 1) * 255.0
    return tone.astype(np.float32), (read_noise + shot_noise * np.sqrt(tone)).astype(np.float32)


@njit(cache=True, nogil=True, fastmath=True)
def _cover(lin, cover, body, sx, sy, dim):
    """Put the dispensing head, shifted by (sx, sy) pixels, in front of the picture."""
    h, w = cover.shape
    fx = np.float32(sx - np.floor(sx))
    fy = np.float32(sy - np.floor(sy))
    ix = int(np.floor(sx)) + 1
    iy = int(np.floor(sy)) + 1
    one = np.float32(1.0)
    for i in range(h):
        i0 = i - iy
        i1 = i0 + 1
        if i0 < 0:
            i0 = 0
        if i1 < 0:
            i1 = 0
        if i0 > h - 1:
            i0 = h - 1
        if i1 > h - 1:
            i1 = h - 1
        for j in range(w):
            j0 = j - ix
            if j0 < 0 or j0 > w - 2:
                continue
            a = (cover[i0, j0] * fx + cover[i0, j0 + 1] * (one - fx)) * fy + (
                cover[i1, j0] * fx + cover[i1, j0 + 1] * (one - fx)) * (one - fy)
            if a < 0.002:
                continue
            for c in range(3):
                b = (body[i0, j0, c] * fx + body[i0, j0 + 1, c] * (one - fx)) * fy + (
                    body[i1, j0, c] * fx + body[i1, j0 + 1, c] * (one - fx)) * (one - fy)
                lin[i, j, c] = lin[i, j, c] * (one - a) + b * dim


@njit(cache=True, nogil=True, fastmath=True)
def _bubble(lin, x, y, r, rim_x, rim_y, rim_r, strength, lamp):
    """One bubble on the surface: a thin dome in a collar of climbing liquid.

    The rim of the well (a circle in the picture) hides what lies behind it.
    """
    h, w = lin.shape[:2]
    m = 1.5 * r + 1.5
    soft = 0.55 / r
    for i in range(max(0, int(y - m)), min(h, int(y + m) + 2)):
        for j in range(max(0, int(x - m)), min(w, int(x + m) + 2)):
            dx = (j + 0.5 - x) / r
            dy = (i + 0.5 - y) / r
            d = np.sqrt(dx * dx + dy * dy)
            if d > 1.0 + 1.5 / r + 0.5:
                continue
            free = rim_r - np.sqrt((j + 0.5 - rim_x) ** 2 + (i + 0.5 - rim_y) ** 2)
            if free <= 0.0:
                continue
            seen = strength * min(1.0, 0.6 * free)
            ring = np.exp(-(((d - 0.93) / (0.085 + soft)) ** 2)) * 0.085 / (0.085 + soft) * 1.5
            collar = np.exp(-(((d - 1.13) / (0.12 + soft)) ** 2)) * 0.12 / (0.12 + soft)
            inner = np.exp(-(((d - 0.74) / (0.10 + soft)) ** 2)) * 0.10 / (0.10 + soft)
            t = 1.0 - seen * min(0.85, 0.80 * ring + 0.26 * collar) + seen * 0.13 * inner
            # the dome mirrors the lamp once outside and, upside down, once inside
            g1 = np.exp(-(((dx - 0.46) ** 2 + (dy + 0.44) ** 2) / (0.016 + soft * soft)))
            g2 = np.exp(-(((dx + 0.50) ** 2 + (dy - 0.47) ** 2) / (0.010 + soft * soft)))
            a = seen * lamp * (g1 * 0.016 / (0.016 + soft * soft)
                                   + 0.45 * g2 * 0.010 / (0.010 + soft * soft))
            for c in range(3):
                lin[i, j, c] = lin[i, j, c] * t + a


class Bubbles:
    """Bubbles from pipetting: they ride on the surface, gather at the wall, and shrink away."""

    def __init__(self, seed: int, course, n_levels: int, special):
        rng = np.random.default_rng(seed + 895)
        items = []
        wells = rng.choice(N_WELLS, int(rng.integers(17, 27)), replace=False)
        for w in list(wells) + list(special):
            k = int(rng.integers(1, 5)) if rng.random() < 0.7 else int(rng.integers(4, 9))
            a = rng.uniform(0, 2 * np.pi)
            last = None
            lasting = w in special or rng.random() < 0.5
            pass_ = int(rng.integers(0, n_levels - 1))
            for _ in range(k):
                r = float(np.clip(np.exp(rng.normal(-1.0, 0.55)), 0.13, 1.15))
                rest = 3.25 - r * rng.uniform(1.0, 1.25)
                if last is not None:
                    # rafts: the next one leans on the last
                    a += rng.choice([1, 1, 1, -1]) * (r + last) * 0.97 / max(rest, 0.8)
                last = r
                life = rng.uniform(300, 4000) if lasting else rng.uniform(3, 38)
                items.append((w, pass_, a, rng.uniform(0.3, 0.9) * rest, rest, r, life,
                              rng.uniform(-0.012, 0.012), rng.uniform(0, 6.28), rng.uniform(0, 0.3)))
        self.items = np.array(items, np.float64).reshape(-1, 10)

    def now(self, course, t: float):
        """Yield (well, x, y, radius, visibility) in mm from the well centre."""
        ages = [course.since(t, k).ravel() for k in range(len(course.protocol.passes))]
        for w, p, a, r0, rest, r, life, spin, ph, late in self.items:
            age = ages[int(p)][int(w)] - 0.15 - late
            if age <= 0.0:
                continue
            old = age > 1.0e4       # a plate developed long ago keeps only the lasting ones
            if old:
                if life < 300.0:
                    continue
                age = (t % 1.0e4) * 1.0
                left = 1.0
            else:
                left = float(smooth((life - age) / 0.6))
            if left <= 0.0:
                continue
            grow = float(smooth(age / 0.35)) if not old else 1.0
            d = rest + (r0 - rest) * np.exp(-age / 4.0) if not old else rest
            ang = a + spin * min(age, 200.0) + 0.05 * np.sin(0.21 * t + ph)
            d += 0.04 * np.sin(0.33 * t + 2 * ph)
            yield int(w), d * np.cos(ang), d * np.sin(ang), r * (0.55 + 0.45 * grow * left), grow * left


# ── The camera ───────────────────────────────────────────────────────────────


class PlateCamera:
    """Takes photographs of one particular plate. Tracing happens on the first picture."""

    def __init__(self, style: str, seed: int, view: optics.View | None = None, row_groups=(),
                 volume_factor=None, unfilled=(), contaminated=(), course=None):
        self.protocol = PROTOCOLS.get(style, PROTOCOLS["viability"])
        self.seed = int(seed)
        self.course = course
        self._row_groups = row_groups
        self._volume_factor = np.ones(N_WELLS) if volume_factor is None else volume_factor
        self._unfilled = set(unfilled)
        self._contaminated = set(contaminated)
        rng = np.random.default_rng(self.seed + 865)
        self.view = view or default_view(self.seed)
        self._noise_rng = np.random.default_rng(self.seed + 866)
        # uneven wetting: no two menisci are alike
        self._climb = self.protocol.climb * rng.uniform(0.82, 1.16, N_WELLS)
        self._tilt = rng.normal(0, 0.012, (N_WELLS, 2)) + rng.normal(0, 0.008, 2)
        self._waves = rng.normal(0, 0.075, (N_WELLS, 3))
        self._pipetting = rng.normal(1.0, 0.03, N_WELLS)
        self._ready = False
        self._head = None
        self._crystals = None

    def dissolving_from(self) -> np.ndarray | None:
        """Where in each well the dye comes from (None: from the walls and floor all over)."""
        if self.protocol.note != "MTT":
            return None
        cover = np.clip((0.78 - self._crystal_map()) * 6.0, 0.0, 1.0)
        return np.stack([cv2.resize(c, (GRID, GRID), interpolation=cv2.INTER_AREA) for c in cover])

    def _crystal_map(self):
        if self._crystals is None:
            self._crystals = crystal_field(self.seed)
        return self._crystals

    # -- preparation ---------------------------------------------------------

    def _volumes(self, level: int) -> np.ndarray:
        v = self.protocol.volumes
        vol = np.full(N_WELLS, float(v[level]))
        if level > 0:
            gained = v[level] - v[0]
            vol = v[0] + gained * self._pipetting * self._volume_factor
            for w in self._unfilled:
                vol[w] = v[0]
        return vol

    def prepare(self):
        """Trace the plate at every filling state."""
        if self._ready:
            return
        p = self.protocol
        clear = p.plate == "clear"
        # splashes keep the colour of what was pipetted: no acid reaches a drop of blue TMB
        # beside the well, and Bradford reagent without protein stays brown
        dye = (0.05, 0.05, 0.05)
        if clear:
            dye = p.before if p.note in ("TNFa", "Bradford") else p.product
        relief, ink = plate_surface(self.seed, p, self._row_groups, dye)
        pad = light_pad(self.seed, lit=clear)
        lamps = ROOM_LAMPS
        layers, owners, inks = [], [], []
        self.surfaces = []
        for lv in range(len(p.volumes)):
            vol = self._volumes(lv)
            climb = self._climb * min(1.0, 0.35 + 0.65 * p.volumes[lv] / 90.0)
            surf = np.array([
                optics.fill_surface(vol[w], climb[w], self._tilt[w], self._waves[w])
                for w in range(N_WELLS)
            ])
            last = lv == len(p.volumes) - 1
            layer, rgb, own = optics.bake(
                self.view, surf, np.ones(N_WELLS, np.uint8), p.refraction, relief, ink, pad, lamps,
                opaque=not clear, albedo={"clear": 0.0, "black": 0.045, "white": 0.82}[p.plate],
                spp=6 if last else 3, only_wells=not last,
            )
            layers.append(layer)
            owners.append(own)
            inks.append(rgb)
            self.surfaces.append(surf)

        # beside the wells nothing changes with the filling
        gx, gy = self._plate_coordinates()
        beside = (np.abs(gx) > 55.0) | (np.abs(gy) > 37.0)
        own = owners[-1]
        for k in range(len(layers) - 1):
            layers[k][beside] = layers[-1][beside]
            own = np.where((own >= 0) | beside, own, owners[k])
        # keep a frame of the array only: outside it nothing changes with the filling
        self._index = np.flatnonzero(own.ravel() >= 0)
        self._own = own.ravel()[self._index].astype(np.int64)
        flat = [la.reshape(-1, la.shape[2])[self._index] for la in layers]
        self._layers = np.ascontiguousarray(np.stack(flat), np.float32)
        # entry points relative to their well
        for a, b in ((4, 5), (6, 7)) if clear else ((4, 5),):
            self._layers[..., a] -= WELL_X[self._own].astype(np.float32)
            self._layers[..., b] -= WELL_Y[self._own].astype(np.float32)
        self._ink = np.ascontiguousarray(inks[-1].reshape(-1, 3)[self._index], np.float32)
        self._volume = np.stack([self._volumes(lv) for lv in range(len(p.volumes))])
        self._crystal_map()
        self._debris = debris_field(self.seed, self._contaminated)
        self._has_debris = self._debris.max(axis=(1, 2)) > 0.01
        self.bubbles = (Bubbles(self.seed, self.course, len(p.volumes), self._contaminated)
                        if self.course is not None else None)

        h, w = self.view.height, self.view.width
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (0.25 * (w * w + h * h))
        vig = 1.0 - 0.10 * d2
        base = layers[-1]
        if clear:
            self._light = np.array([0.795, 0.825, 0.840]) * 0.95
            self._lamp = np.array([0.80, 0.78, 0.70])
            still = base[..., :1] * self._light * inks[-1] + base[..., 3:4] * self._lamp
            self._tone, self._spread = _tone_curve(0.10, 0.55, 0.085)
        else:
            white = p.plate == "white"
            self._ambient = np.array([0.9, 1.0, 1.15]) * (0.007 if white else 0.16)
            self._lamp = np.array([0.9, 1.0, 1.1]) * (0.006 if white else 0.05)
            still = base[..., :1] * self._ambient + base[..., 3:4] * self._lamp
            self._tone, self._spread = _tone_curve(0.0, 1.5, 0.11)
        self._shade = base[..., 0].copy()
        self._still = (still * vig[..., None]).astype(np.float32)
        self._vig = vig.ravel()[self._index][:, None]
        self._lin = self._still.copy()
        self._out = np.empty((self._index.size, 3), np.float32)
        grain = self._noise_rng.normal(0, 1, (700_001, 3)).astype(np.float32)
        # demosaicing smears noise a little and couples the colours
        grain = 0.75 * grain + 0.45 * np.roll(grain, 1, axis=0) + 0.45 * grain.mean(1, keepdims=True)
        self._grain = grain.ravel()
        self._ready = True

    def _plate_coordinates(self):
        """Plate position (mm, at deck height) of every pixel."""
        v = self.view
        ppmm, c, s, ox, oy = v.packed()[:5]
        yy, xx = np.mgrid[0 : v.height, 0 : v.width].astype(np.float32)
        bx = (xx + 0.5 - 0.5 * v.width) / ppmm + ox
        by = (yy + 0.5 - 0.5 * v.height) / ppmm + oy
        return c * bx + s * by, -s * bx + c * by

    # -- pictures ------------------------------------------------------------

    def _state_table(self, s: WellState) -> np.ndarray:
        """Per-well numbers used by the pixel loops."""
        p = self.protocol
        n_lv = len(p.volumes)
        t = np.zeros((N_WELLS, 12))
        t[:, 0] = np.clip(s.level.ravel(), 0, n_lv - 1 - 1e-6)
        t[list(self._unfilled), 0] = 0.0      # the tip was blocked: this well got nothing
        depth = np.maximum(self._volume / WELL_AREA, 0.25)
        for k in range(n_lv):
            t[:, 1 + k] = 1.0 / depth[k]
        od = np.maximum(s.od.ravel(), 0.0)
        made = s.reaction.ravel().copy()
        made[list(self._unfilled)] = 0.0
        stop = s.stopped.ravel()
        name = p.note
        if n_lv == 3:      # ELISA: blue until the acid comes, then yellow
            t[:, 4] = 0.55 * od * made
            t[:, 5] = np.clip(stop, 0, 1)
            # until the acid comes the streaks are blue dye, afterwards they are acid
            t[:, 6] = np.exp(-np.maximum(self.course.since(s.time, 1).ravel(), 0.0) / 0.12)
            t[:, 7] = od * made
        elif p.before_od > 0.3:   # Bradford: the brown dye itself turns blue
            bound = np.minimum(od / 1.75, 0.97)
            t[:, 4] = p.before_od * np.clip(t[:, 0] * 1.0, 0, 1)
            t[:, 5] = np.clip(bound * made, 0, 1)
            t[:, 7] = od / np.maximum(bound, 1e-6)
        else:
            t[:, 4] = p.before_od * (1 - np.clip(t[:, 0], 0, 1))
            t[:, 5] = np.clip(made, 0, 1)
            t[:, 7] = od
        t[:, 8] = 0.35 * t[:, 5] ** 4
        if name == "MTT":
            # living cells made the crystals: many where the finished well is dark
            t[:, 9] = np.clip(0.30 + 0.33 * od, 0, 0.95) * (od > 0.02) * np.clip(1 - 1.06 * made, 0, 1)
            left = np.random.default_rng(self.seed + 867).random(N_WELLS)
            t[:, 9] = np.maximum(t[:, 9], np.where(left < 0.10, 0.25 + 0.5 * left, 0) * (od > 0.25))
            t[:, 10] = np.clip(0.35 + 0.5 * od, 0, 1.0)
        t[:, 11] = self._has_debris
        if s.glow is not None:
            t[:, 7] = s.glow.ravel()
        return t

    def photograph(self, s: WellState, noise_seed: int | None = None,
                   exposure: float = 1.0) -> np.ndarray:
        """Return a fresh (H, W, 3) uint8 RGB picture."""
        self.prepare()
        p = self.protocol
        table = self._state_table(s)
        flat = self._lin.reshape(-1, 3)
        rng = self._noise_rng if noise_seed is None else np.random.default_rng(int(noise_seed))
        if p.plate == "clear":
            _relight(self._layers, self._own, self._ink, table, s.pattern, self._crystals,
                     self._debris, LN10 * np.asarray(p.before), LN10 * np.asarray(p.product),
                     self._light,
                     self._lamp, self._out)
            self._lin[:] = self._still
            flat[self._index] = self._out * self._vig
        else:
            self._glowing(s, table, flat)
        self._draw_bubbles(s)
        if s.dispenser_x is not None:
            self._draw_dispenser(s.dispenser_x)
        starts = rng.integers(0, self._grain.size - 3 * self.view.width, self.view.height)
        frame = np.empty((self.view.height, self.view.width, 3), np.uint8)
        _develop(self._lin, self._tone, self._spread, self._grain, starts, min(exposure, 16.0), frame)
        return frame

    def _glowing(self, s, table, flat):
        p = self.protocol
        white = p.plate == "white"
        colour = np.asarray(p.glow)
        shine = np.empty(self._index.size, np.float32)
        _glow(self._layers, self._own, table, s.pattern, self._debris, colour, self._ambient,
              self._lamp, 0.9 if white else 0.10, self._out, shine)
        self._lin[:] = self._still
        flat[self._index] = self._out * self._vig
        # glare in the lens and, on white plates, light wandering through the plastic
        h, w = self._shade.shape
        img = np.zeros(h * w, np.float32)
        img[self._index] = shine
        small = cv2.resize(img.reshape(h, w), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        near = cv2.GaussianBlur(small, (0, 0), 2.6)
        wide = cv2.GaussianBlur(small, (0, 0), 11.0)
        veil = cv2.resize(0.045 * near + 0.02 * wide, (w, h))
        if white:
            through = cv2.resize(0.32 * near + 0.18 * wide, (w, h))
            veil += through * self._shade * 1.2
        self._lin += veil[..., None] * colour.astype(np.float32)

    def _draw_bubbles(self, s):
        if self.bubbles is None:
            return
        clear = self.protocol.plate == "clear"
        lamp = 0.5 if clear else 0.02
        for w, x, y, r, vis in self.bubbles.now(self.course, s.time):
            if w in self._unfilled:
                continue
            lv = float(s.level.ravel()[w])
            k = min(int(lv), len(self.surfaces) - 2)
            z = [optics.surface_height(x, y, self.surfaces[i][w]) for i in (k, k + 1)]
            z = z[0] + (z[1] - z[0]) * (lv - k)
            px, py = self.view.to_pixels(WELL_X[w] + x, WELL_Y[w] + y, z)
            rx, ry = self.view.to_pixels(WELL_X[w], WELL_Y[w], optics.Z_RIM)
            _bubble(self._lin, float(px), float(py), r * self.view.px_per_mm, float(rx), float(ry),
                    (optics.R_TOP + 0.05) * self.view.px_per_mm, vis, lamp)

    def _draw_dispenser(self, x_mm):
        """The eight-channel head passes between camera and plate, out of focus and dark."""
        v = self.view
        if self._head is None:
            self._head = self._make_head()
            a = np.array(v.to_pixels(0.0, 0.0, 48.0))
            self._head_step = (np.array(v.to_pixels(10.0, 0.0, 48.0)) - a) / 10.0
        sx, sy = self._head_step * x_mm
        _cover(self._lin, self._head[0], self._head[1], sx, sy,
               np.float32(1.0 if self.protocol.plate == "clear" else 0.05))

    def _make_head(self):
        """Cover and brightness of the dispensing head at the plate centre: a milled block with
        eight silicone tubes that run off to the pump, on an arm that leaves the picture."""
        v = self.view
        rng = np.random.default_rng(self.seed + 869)
        h, w, k = v.height, v.width, v.px_per_mm
        z = 48.0

        def px(x, y, dz=0.0):
            q = v.to_pixels(x, y, z + dz)
            return float(q[0]), float(q[1])

        def poly(img, corners, value):
            q = np.array([px(*c) for c in corners])
            cv2.fillPoly(img, [np.round(q * 16).astype(np.int32)], value, cv2.LINE_AA, 4)

        cover = np.zeros((h, w), np.float32)
        body = np.zeros((h, w), np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x0, y0 = px(0.0, 0.0)
        x1, _ = px(1.0, 0.0)
        mx, my = (xx - x0) / (x1 - x0), (yy - y0) / (x1 - x0)      # mm on the head
        cloudy = cv2.resize(rng.normal(0, 1, (9, 12)).astype(np.float32), (w, h),
                            interpolation=cv2.INTER_CUBIC)

        def part(corners, brightness):
            """A solid piece of the head with its own shading."""
            mask = np.zeros((h, w), np.float32)
            poly(mask, corners, 1.0)
            cover[:] = np.maximum(cover, mask)
            body[:] = body * (1 - mask) + mask * brightness

        # extruded rail with its slots, held by a bracket
        slot = np.exp(-(((mx - 7.2) / 0.75) ** 2)) + 0.5 * np.exp(-(((mx - 4.4) / 0.3) ** 2))
        rail = 0.066 + 0.05 * np.exp(-(((mx - 9.7) / 0.6) ** 2)) + 0.022 * cloudy * 0.4
        part([(3.7, -170), (10.8, -170), (10.8, -25.0), (10.2, -24.2), (4.3, -24.2), (3.7, -25.0)],
             rail * (1 - 0.72 * np.clip(slot, 0, 1)) * (1 + 0.004 * (my + 30)))
        part([(3.0, -36.6), (11.6, -36.6), (12.2, -36.0), (12.2, -29.6), (11.6, -29.0), (3.0, -29.0)],
             0.125 + 0.05 * np.exp(-(((my + 36.0) / 0.6) ** 2)) + 0.012 * cloudy)
        # block: the room lamp lies as a long soft sheen on its rounded shoulder
        sheen = np.exp(-(((mx - 2.7) / 0.95) ** 2)) * (0.17 + 0.09 * np.sin(0.055 * my + 1.0))
        block = [(-4.6, -37.3), (-4.2, -38.2), (-3.4, -38.6), (3.4, -38.6), (4.2, -38.2), (4.6, -37.3),
                 (4.6, 37.3), (4.2, 38.2), (3.4, 38.6), (-3.4, 38.6), (-4.2, 38.2), (-4.6, 37.3)]
        part(block, (0.105 + sheen - 0.045 * np.clip((-2.6 - mx) / 1.6, 0, 1)
                     + 0.035 * np.exp(-(((my + 37.8) / 0.7) ** 2))
                     - 0.05 * np.exp(-(((mx - 0.95) / 0.22) ** 2)) + 0.010 * cloudy))
        # maker's plate and screws
        part([(1.2, 9.0), (3.8, 9.0), (3.8, 24.0), (1.2, 24.0)],
             0.36 - 0.17 * (np.abs(mx - 2.0) < 0.28) * (np.mod(my, 2.1) < 1.6)
             - 0.12 * (np.abs(mx - 3.0) < 0.2) * (np.mod(my + 0.7, 3.4) < 2.3))
        for sx, sy in ((2.3, -34.5), (2.3, 0.0), (2.3, 34.5), (5.6, -32.8), (9.6, -32.8)):
            r = np.hypot(mx - sx, my - sy)
            ang = np.arctan2(my - sy, mx - sx)
            m = np.clip((1.45 - r) * k * 0.7 + 0.5, 0, 1)
            screw = np.where(r < 0.75, 0.018, 0.15 + 0.10 * np.cos(ang + 0.9))
            body[:] = body * (1 - m) + m * screw
        body = cv2.GaussianBlur(body, (0, 0), 0.25 * k)
        # tubes: milky silicone, brighter where the pad shines through
        for r in range(N_ROWS):
            y0 = (r - 3.5) * optics.PITCH
            t = np.linspace(0, 1, 40)
            bend = rng.uniform(0.85, 1.15)
            xs = -1.6 - 15.0 * bend * np.sin(np.pi * np.minimum(t * 1.15, 1)) * (0.45 + 0.07 * r)
            ys = y0 - (y0 + 175.0) * t**1.5
            q = np.array([px(a, b, 6.0) for a, b in zip(xs + 9.0 * t, ys)])
            # clear silicone: its walls bend the light away, the bore lets it through
            _stroke(cover, q, 0.80, 2.1 * k)
            _stroke(body, q, 0.24, 2.1 * k)
            _stroke(cover, q, 0.62, 1.1 * k)
            _stroke(body, q, 0.50, 1.1 * k)
            c = px(-1.6, y0)
            cv2.circle(cover, (int(c[0] * 16), int(c[1] * 16)), int(16 * 1.7 * k), 1.0, -1,
                       cv2.LINE_AA, 4)
            cv2.circle(body, (int(c[0] * 16), int(c[1] * 16)), int(16 * 1.7 * k), 0.30, -1,
                       cv2.LINE_AA, 4)
        blur = 0.42 * k      # far above the plane of focus
        cover = np.clip(cv2.GaussianBlur(cover, (0, 0), blur), 0, 1)
        tint = np.array([0.97, 1.0, 1.04], np.float32)
        light = cv2.GaussianBlur(body, (0, 0), blur) * cover
        return cover, np.ascontiguousarray(light[..., None] * tint, np.float32)


def default_view(seed: int, **kw) -> optics.View:
    """A camera on a stand: nearly, but never quite, square to the plate."""
    rng = np.random.default_rng(seed + 868)
    args = dict(
        px_per_mm=7.25, centre=(rng.uniform(-2.0, 2.0), rng.uniform(-1.5, 1.5)), turn=rng.normal(0, 0.007),
        eye=(rng.uniform(-9, 9), rng.uniform(-9, 9), 330.0),
    )
    args.update(kw)
    return optics.View(**args)
