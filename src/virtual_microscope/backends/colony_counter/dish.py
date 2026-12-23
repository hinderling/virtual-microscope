"""The things in the picture that are not bacteria: bench, dish, agar, dirt.

Everything is built once per plate at twice the camera resolution and then
averaged down.  The camera hangs over the plate, slightly off-centre, so the
wall of the dish is seen in perspective: its upper rim is larger than the agar
disc and shifted against it.  Two ceiling lamps are mirrored by every wet
surface - the agar meniscus here, the colonies in ``render.py`` - through the
same :func:`lamps` environment, so highlights sit where they should.
"""

from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np
from numba import njit

from .growth import smooth_noise

SIZE = 512
S = 2                              # supersampling of the static scene
CAM_H = 1450.0                     # camera height in px (about 29 cm)
KEY = np.array([-0.52, -0.60])     # where the lamps are mirrored (slope units)
WINDOW = (0.062, -0.078)           # where the window is mirrored


@njit(cache=True, nogil=True)
def _strip(x, half, soft):
    """Part of a window of width ``soft`` around x that lies within +-half."""
    return max(0.0, min(x + 0.5 * soft, half) - max(x - 0.5 * soft, -half)) / soft


@njit(cache=True, nogil=True)
def lamps(u, v, ku, kv, soft):
    """Brightness of the mirrored ceiling in direction (u, v).

    Returns (lamp, window).  The lamp is a fluorescent fitting with two tubes,
    tilted against the picture; it only shows on slopes.  The window is a tall,
    dim, out-of-focus pane with a crossbar that even flat agar mirrors, plus the
    pale wall of the room on the other side.  ``soft`` is the range of
    directions one sample sees: surface roughness plus curvature within it.
    """
    c, s = 0.883, 0.469
    a = (u - ku) * c + (v - kv) * s
    b = -(u - ku) * s + (v - kv) * c
    tubes = _strip(a, 0.21, soft) * (_strip(b - 0.052, 0.030, soft) + _strip(b + 0.052, 0.030, soft))
    glow = np.exp(-(a * a / 0.10 + b * b / 0.05))
    wu, wv = u - 0.62, v - 0.30
    win = np.exp(-(wu * wu / 0.030 + wv * wv / 0.055))
    pu = (u - WINDOW[0]) * 0.94 + (v - WINDOW[1]) * 0.34
    pv = (v - WINDOW[1]) * 0.94 - (u - WINDOW[0]) * 0.34
    pane = min(max((0.034 - abs(pu)) / 0.030 + 0.5, 0.0), 1.0) * min(max((0.050 - abs(pv)) / 0.030 + 0.5, 0.0), 1.0)
    win += 0.62 * pane * (1.0 - 0.45 * np.exp(-(pv - 0.012) ** 2 / 0.00006))
    return tubes + 0.10 * glow, win


@njit(cache=True, nogil=True)
def _mirror(gx, gy, half, soft, ku, kv, lamp, win):
    h, w = gx.shape
    for r in range(h):
        for c in range(w):
            u = ((c + 0.5) / S - half) / CAM_H - 2.0 * gx[r, c]
            v = ((r + 0.5) / S - half) / CAM_H - 2.0 * gy[r, c]
            lamp[r, c], win[r, c] = lamps(u, v, ku, kv, soft)


# ── Handwriting ──────────────────────────────────────────────────────────────
# Pen strokes in a unit box (y down, baseline at 1); drawn as rounded, shaky lines.
_GLYPH = {
    "L": [[(.1, 0), (.08, .5), (.1, .98), (.6, .96)]],
    "B": [[(.12, 0), (.1, 1)], [(.1, .04), (.5, .08), (.52, .38), (.14, .48), (.6, .56), (.6, .9), (.1, .98)]],
    "A": [[(.02, 1), (.32, 0), (.64, 1)], [(.14, .64), (.54, .6)]],
    "K": [[(.1, 0), (.1, 1)], [(.6, .02), (.12, .54), (.62, 1)]],
    "X": [[(.05, 0), (.6, 1)], [(.6, .02), (.03, .98)]],
    "G": [[(.62, .16), (.36, 0), (.06, .4), (.2, .94), (.6, .86), (.6, .56), (.38, .56)]],
    "F": [[(.12, 0), (.1, 1)], [(.1, .03), (.6, 0)], [(.1, .48), (.48, .46)]],
    "P": [[(.12, 0), (.1, 1)], [(.1, .03), (.56, .1), (.54, .46), (.12, .54)]],
    "D": [[(.12, 0), (.1, .98)], [(.1, .02), (.62, .22), (.58, .76), (.1, .98)]],
    "H": [[(.1, 0), (.1, 1)], [(.6, 0), (.6, 1)], [(.1, .52), (.6, .48)]],
    "U": [[(.08, 0), (.1, .8), (.34, 1), (.58, .8), (.6, 0)]],
    "C": [[(.6, .14), (.34, 0), (.06, .45), (.24, .96), (.62, .88)]],
    "a": [[(.5, .46), (.2, .42), (.06, .74), (.24, 1), (.48, .8), (.5, .46), (.52, .98)]],
    "m": [[(.06, .44), (.08, 1)], [(.08, .6), (.24, .42), (.34, .56), (.34, 1)],
          [(.34, .6), (.52, .42), (.64, .56), (.64, 1)]],
    "n": [[(.08, .44), (.1, 1)], [(.1, .62), (.34, .42), (.5, .58), (.5, 1)]],
    "p": [[(.08, .46), (.08, 1.42)], [(.08, .58), (.32, .42), (.54, .64), (.36, .98), (.08, .9)]],
    "g": [[(.5, .5), (.22, .42), (.06, .7), (.26, .96), (.5, .76), (.5, .48), (.48, 1.3), (.1, 1.34)]],
    "l": [[(.12, 0), (.1, .9), (.24, 1)]],
    "c": [[(.48, .52), (.24, .42), (.06, .72), (.24, 1), (.5, .92)]],
    "t": [[(.22, .1), (.2, .9), (.4, 1)], [(.02, .42), (.42, .4)]],
    "0": [[(.32, 0), (.05, .4), (.22, .98), (.52, .8), (.5, .2), (.3, 0)]],
    "1": [[(.1, .22), (.28, 0), (.26, 1)]],
    "2": [[(.08, .2), (.34, 0), (.52, .26), (.06, .98), (.6, .94)]],
    "3": [[(.08, .08), (.5, .06), (.22, .42), (.56, .7), (.28, 1), (.04, .88)]],
    "4": [[(.4, 0), (.04, .64), (.62, .62)], [(.44, .34), (.42, 1)]],
    "5": [[(.54, .02), (.14, .02), (.1, .42), (.46, .46), (.5, .86), (.08, .98)]],
    "6": [[(.48, .02), (.12, .46), (.14, .94), (.5, .9), (.46, .54), (.12, .62)]],
    "7": [[(.04, .04), (.56, .02), (.2, 1)]],
    "8": [[(.48, .14), (.16, .06), (.14, .4), (.5, .62), (.42, .98), (.1, .9), (.16, .56), (.5, .3), (.48, .12)]],
    "9": [[(.5, .2), (.2, .04), (.08, .36), (.42, .46), (.5, .16), (.42, 1)]],
    "/": [[(.44, -.04), (.06, 1.06)]],
    "-": [[(.08, .55), (.46, .53)]],
    "+": [[(.06, .56), (.5, .54)], [(.28, .3), (.28, .8)]],
    ".": [[(.12, .95), (.16, .99)]],
}


def _spline(pts, n=14):
    """Catmull-Rom curve through the pen points."""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        # tension > 0: corners stay corners, as with a felt pen
        m1, m2 = 0.36 * (c - a), 0.36 * (d - b)
        out.append((2 * t**3 - 3 * t**2 + 1) * b + (t**3 - 2 * t**2 + t) * m1
                   + (-2 * t**3 + 3 * t**2) * c + (t**3 - t**2) * m2)
    return np.vstack(out + [p[-2:-1]])


def _write(ink, rng, text, radius, angle, height, pen):
    """Felt pen on the underside of the dish, following its edge, seen mirrored."""
    x = 0.0
    n = ink.shape[0]
    slant = rng.uniform(-0.05, 0.16)
    for ch in text:
        if ch == " ":
            x += 0.42
            continue
        size = rng.normal(1.0, 0.05)
        drop = rng.normal(0, 0.035)
        for stroke in _GLYPH.get(ch, []):
            q = _spline(np.asarray(stroke, float) + rng.normal(0, 0.022, (len(stroke), 2)))
            px = (x + q[:, 0] * size + slant * (1 - q[:, 1])) * height
            py = (q[:, 1] * size - 0.5 + drop) * height
            th = angle + px / radius                      # runs along the rim ...
            rr = radius + py                              # ... with the feet pointing outwards
            pts = np.stack([rr * np.cos(th), rr * np.sin(th)], 1)
            pts = np.round((pts + SIZE / 2) * S * 16).astype(np.int32)
            w = max(1, int(round(pen * S * rng.normal(1.0, 0.06))))
            cv2.polylines(ink, [pts[:, None]], False, 1.0, w, cv2.LINE_AA, 4)
        x += (0.78 if ch != "m" else 0.86) * size
        if ch in "1l/.-":
            x -= 0.22
    return n


def _dots(shape, rng, n, r_lo, r_hi, where, power=2.0):
    """Small irregular specks; ``where(rng)`` returns a position in px."""
    img = np.zeros(shape, np.float32)
    for _ in range(n):
        px, py = where(rng)
        r = r_lo + (r_hi - r_lo) * rng.random() ** power
        c = (int(px * S * 16), int(py * S * 16))
        axes = (max(4, int(r * S * 16)), max(4, int(r * S * 16 * rng.uniform(0.5, 1.0))))
        cv2.ellipse(img, c, axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.35, 1.0)), -1,
                    cv2.LINE_AA, 4)
    return img


def _fibre(img, rng, px, py, length, thick, value):
    """A curled lint fibre."""
    m = 40
    th = rng.uniform(0, 2 * np.pi)
    curl = np.cumsum(rng.normal(0, 0.055, m)) + np.linspace(0, rng.uniform(-2.2, 2.2), m)
    step = length / m
    x = px + np.cumsum(np.cos(th + curl)) * step
    y = py + np.cumsum(np.sin(th + curl)) * step
    pts = np.round(np.stack([x, y], 1) * S * 16).astype(np.int32)
    cv2.polylines(img, [pts[:, None]], False, float(value), max(1, int(round(thick * S))), cv2.LINE_AA, 4)


def _down(img):
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class Dish:
    """Static layers of one plate, as float32 RGB images at camera resolution.

    ``white``   the empty plate under white light
    ``drops``   what condensation droplets add to it (they dry up slowly)
    ``blue``    the empty plate under blue light behind the GFP emission filter
    """

    def __init__(self, seed, R, light_bench, streaks=(), discs=(), spread=True, label=None):
        rng = np.random.default_rng(seed * 7919 + 11)
        self.R = float(R)
        self.key = KEY + rng.normal(0, 0.035, 2)
        n = SIZE * S
        self.n = n
        c = (np.arange(n, dtype=np.float32) + 0.5) / S - SIZE / 2
        self.X, self.Y = np.meshgrid(c, c)
        self.r = np.hypot(self.X, self.Y)
        self.th = np.arctan2(self.Y, self.X)
        self.off = rng.uniform(2.0, 4.6) * np.array([np.cos(a := rng.uniform(0, 6.283)), np.sin(a)])
        self.light_bench = light_bench
        self.discs = discs
        self._ink(rng, label)
        self._litter(rng, streaks, spread)
        # uneven room light: brighter towards the lamps, falling off in the corners
        g = (self.X * self.key[0] + self.Y * self.key[1]) / 256.0
        blob = smooth_noise(rng, (n, n), 2, 0.018)
        self.light = (1.0 + 0.085 * g - 0.055 * (self.r / 256.0) ** 2 + blob).astype(np.float32)
        self.white, self.drops = self._white(rng)
        self._blue_seed = int(rng.integers(1 << 30))
        # what sits on the lens or the sensor never moves and is never sharp
        lens = np.zeros((SIZE, SIZE), np.float32)
        for _ in range(3):
            q = rng.uniform(30, SIZE - 30, 2)
            cv2.circle(lens, (int(q[0]), int(q[1])), int(rng.uniform(5, 11)), float(rng.uniform(0.010, 0.022)), -1)
        self.lens = 1.0 - cv2.GaussianBlur(lens, (0, 0), 2.6)

    # ── what lies on, in and under the agar ──────────────────────────────────

    def _ink(self, rng, label):
        n = self.n
        self.ink = np.zeros((n, n), np.float32)
        if label is None:
            day, month = rng.integers(1, 29), rng.integers(1, 13)
            medium = ["LB+Amp", "LB Kan", "LB+Cm", "LB"][rng.integers(4)] if not self.light_bench else \
                     ["Xgal Amp", "LB Xgal"][rng.integers(2)]
            label = (medium, f"{day}/{month}", ["10-6", "D2", "pUC19", "3", "10-5"][rng.integers(5)])
        a = rng.uniform(0.0, 6.283)
        for k, word in enumerate(label):
            h = rng.uniform(15.0, 18.0)
            _write(self.ink, rng, word, self.R * 0.915, a, h, 1.45)
            a += len(word) * 0.8 * h / (self.R * 0.915) + rng.uniform(0.12, 0.3)
        # the pen skips a little on polystyrene; 4 mm of agar blur it
        skip = np.clip(0.9 + smooth_noise(rng, (n, n), 90, 0.10), 0.4, 1.0)
        self.ink = cv2.GaussianBlur(self.ink * skip, (0, 0), 0.75 * S)

    def _litter(self, rng, streaks, spread):
        n, R = self.n, self.R

        def on_agar(rg, f=0.96):
            r, a = R * f * np.sqrt(rg.random()), rg.uniform(0, 6.283)
            return SIZE / 2 + r * np.cos(a), SIZE / 2 + r * np.sin(a)

        def anywhere(rg):
            return rg.uniform(0, SIZE, 2)

        self.specks = _dots((n, n), rng, 34, 0.18, 0.62, on_agar, 3.0)       # undissolved agar, dust
        self.dust = _dots((n, n), rng, 11, 0.2, 0.55, on_agar, 2.5)          # pale dust on the surface
        self.bench_dust = _dots((n, n), rng, 90, 0.2, 0.7, anywhere, 3.0)
        self.fibres = np.zeros((n, n), np.float32)
        for _ in range(rng.integers(1, 4)):
            px, py = on_agar(rng)
            _fibre(self.fibres, rng, px, py, rng.uniform(10, 26), 0.5, rng.uniform(0.5, 1.0))
        self.bench_fibres = np.zeros((n, n), np.float32)
        for _ in range(5):
            px, py = anywhere(rng)
            _fibre(self.bench_fibres, rng, px, py, rng.uniform(12, 34), 0.5, rng.uniform(0.4, 0.9))
        # surface relief of the agar (px): pour ripples, spreader or loop marks, bubbles
        z = smooth_noise(rng, (n, n), 7, 0.16) + smooth_noise(rng, (n, n), 26, 0.016)
        marks = np.zeros((n, n), np.float32)
        if spread:
            for _ in range(rng.integers(7, 13)):
                q = rng.uniform(-60, 60, 2) + SIZE / 2
                rad = rng.uniform(60, 190)
                a0, da = rng.uniform(0, 360), rng.uniform(14, 70)
                cv2.ellipse(marks, (int(q[0] * S * 16), int(q[1] * S * 16)),
                            (int(rad * S * 16), int(rad * rng.uniform(0.86, 1) * S * 16)), rng.uniform(0, 180),
                            a0, a0 + da, float(rng.uniform(0.25, 1.0)), 1, cv2.LINE_AA, 4)
        for p in streaks:
            pts = np.round((p + SIZE / 2) * S * 16).astype(np.int32)
            cv2.polylines(marks, [pts[:, None]], False, 0.8, 2, cv2.LINE_AA, 4)
        marks *= np.clip(0.55 + smooth_noise(rng, (n, n), 24, 0.5), 0.0, 1.2)
        self.marks = cv2.GaussianBlur(marks, (0, 0), 0.55 * S)
        self.relief = z - 0.22 * self.marks
        self.bubbles = []
        for _ in range(rng.integers(2, 6)):
            a, f = rng.uniform(0, 6.283), rng.uniform(0.3, 0.97)
            self.bubbles.append((R * f * np.cos(a), R * f * np.sin(a), rng.uniform(0.7, 2.0)))
        # droplets that fell from the lid: mostly near the wall
        self.droplets = []
        a0 = rng.uniform(0, 6.283)
        for _ in range(rng.integers(9, 18)):
            a, f = a0 + rng.normal(0, 0.55), min(0.965, 0.97 - abs(rng.normal(0, 0.07)))
            self.droplets.append((R * f * np.cos(a), R * f * np.sin(a), 0.8 + 2.4 * rng.random() ** 2.5,
                                  rng.uniform(0, 6.283), rng.uniform(0.75, 1.0)))

    # ── white light ──────────────────────────────────────────────────────────

    def _bench(self, rng):
        n = self.n
        X, Y, r = self.X, self.Y, self.r
        if self.light_bench:                        # white bench paper
            col = np.array([196.0, 196.0, 193.0])
            tex = smooth_noise(rng, (n, n), 5, 2.0) + smooth_noise(rng, (n, n), 170, 1.4)
            tex += cv2.GaussianBlur(rng.normal(0, 7.0, (n, n)).astype(np.float32), (0, 0), 1.0)
            tex -= 26.0 * self.bench_dust + 34.0 * self.bench_fibres
            img = col[None, None] + tex[..., None]
            shade = np.array([0.66, 0.66, 0.66])
        else:                                       # black epoxy bench top
            col = np.array([41.0, 43.0, 46.0])
            tex = smooth_noise(rng, (n, n), 4, 2.6) + smooth_noise(rng, (n, n), 40, 0.8)
            tex += cv2.GaussianBlur(rng.normal(0, 5.5, (n, n)).astype(np.float32), (0, 0), 0.9)
            tex += 44.0 * self.bench_dust + 50.0 * self.bench_fibres
            scr = np.zeros((n, n), np.float32)
            for _ in range(16):                     # wiped a thousand times
                q, t, ln = rng.uniform(0, n, 2), rng.normal(0.5, 0.5), rng.uniform(60, 420)
                e = q + ln * np.array([np.cos(t), np.sin(t)])
                cv2.line(scr, (int(q[0]), int(q[1])), (int(e[0]), int(e[1])), float(rng.uniform(1, 6)), 1, cv2.LINE_AA)
            tex += cv2.GaussianBlur(scr, (0, 0), 0.8)
            sheen = np.exp(-(((X * 0.88 + Y * 0.47 + 170) / 190) ** 2 + ((Y * 0.88 - X * 0.47 + 150) / 120) ** 2))
            tex += 15.0 * sheen
            img = col[None, None] + tex[..., None]
            shade = np.array([0.42, 0.42, 0.45])
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8 * S)     # it lies below the focal plane
        # two lamps, so two soft shadows of the dish; the plastic also focuses a bright rim of light
        sh = 0.0
        for k, (ox, oy, wt, soft) in enumerate(((9.0, 10.5, 0.62, 5.5), (-5.0, 7.0, 0.38, 9.0))):
            d = np.hypot(X - ox, Y - oy) - (self.R + 12.0)
            sh = sh + wt / (1.0 + np.exp(np.clip(d / soft, -30, 30)))
        img *= 1.0 - sh[..., None] * (1.0 - shade)
        d = np.hypot(X - 7.0, Y - 8.5) - (self.R + 15.0)
        ca = np.clip(np.cos(self.th - 0.86), 0, 1) ** 5
        caus = np.exp(-(d / 1.7) ** 2) * ca * (0.6 + smooth_noise(rng, (n, n), 22, 0.25))
        img += np.clip(caus, 0, None)[..., None] * np.array([1.0, 0.95, 0.82]) * (34.0 if self.light_bench else 20.0)
        return img.astype(np.float32)

    def _relief_with(self, drops):
        """Height map of the wet agar surface, optionally with droplets on it."""
        z = self.relief + 2.6 * np.exp(-np.clip(self.R + 1.0 - self.r, 0, 60) / 2.7)
        body = np.zeros_like(z)
        for x, y, rad, ph, asp in self.droplets if drops else ():
            x0, x1, y0, y1 = self._box(x, y, rad * 1.5)
            dx, dy = self.X[y0:y1, x0:x1] - x, self.Y[y0:y1, x0:x1] - y
            a = np.arctan2(dy, dx)
            rr = rad * (1 + 0.10 * np.cos(2 * a + ph) + 0.06 * np.cos(3 * a + 2 * ph)) * (1 - (1 - asp) * np.cos(a - ph) ** 2)
            q = np.clip(1 - (np.hypot(dx, dy) / rr) ** 2, 0, 1)
            body[y0:y1, x0:x1] = np.maximum(body[y0:y1, x0:x1], 0.42 * rad * q ** 0.8)
        return z + body, body

    def _box(self, x, y, rad):
        h = SIZE / 2
        x0, x1 = int((x - rad + h) * S) - 2, int((x + rad + h) * S) + 3
        y0, y1 = int((y - rad + h) * S) - 2, int((y + rad + h) * S) + 3
        return max(0, x0), min(self.n, x1), max(0, y0), min(self.n, y1)

    def _agar(self, rng, drops):
        n, R, r = self.n, self.R, self.r
        rng = np.random.default_rng(rng)
        base = np.array([213.0, 199.0, 158.0]) if self.light_bench else np.array([164.0, 131.0, 74.0])
        deep = np.array([0.80, 0.72, 0.52])                      # colour of twice the depth
        tilt = rng.normal(0, 0.16, 2)                            # the plate was poured on a bench that is not level
        # deeper agar is darker and more saturated
        depth = 1.0 + (self.X * tilt[0] + self.Y * tilt[1]) / R + smooth_noise(rng, (n, n), 5, 0.035)
        depth = depth + 0.75 * np.exp(-np.clip(R + 1.0 - r, 0, 60) / 3.4) + 0.16 * (r / R) ** 4
        img = base * deep ** (depth[..., None] - 1.0)
        haze = smooth_noise(rng, (n, n), 9, 1.3) + smooth_noise(rng, (n, n), 40, 0.35)
        sheen = np.exp(-((self.X + 0.30 * R) ** 2 + (self.Y + 0.42 * R) ** 2) / (0.42 * R) ** 2)
        img += haze[..., None] + (8.5 * sheen)[..., None] * np.array([0.8, 0.95, 1.1])
        # the bottom of the dish shines through: moulding rings, the sprue, felt pen
        for rad, w, amp in ((0.30 * R, 0.8, -1.4), (0.945 * R, 1.1, -5.0)):
            img += (amp * np.exp(-((r - rad) / w) ** 2))[..., None]
        sx, sy = rng.normal(0, 1.5, 2)
        d = np.hypot(self.X - sx, self.Y - sy)
        img += (-7.0 * np.exp(-((d - 3.4) / 0.9) ** 2) + 4.0 * np.exp(-(d / 1.8) ** 2))[..., None]
        img *= 1.0 - self.ink[..., None] * np.array([0.66, 0.62, 0.52])
        # in and on the agar
        img *= 1.0 - self.specks[..., None] * np.array([0.30, 0.34, 0.40])
        soft = cv2.GaussianBlur(self.fibres, (0, 0), 1.6)
        img *= 1.0 - 0.22 * np.roll(soft, (3, 3), (0, 1))[..., None]
        img += (self.fibres * 46.0 + self.dust * 40.0)[..., None]
        for x, y, rad in self.bubbles:
            x0, x1, y0, y1 = self._box(x, y, rad * 2)
            dx, dy = self.X[y0:y1, x0:x1] - x, self.Y[y0:y1, x0:x1] - y
            q = np.hypot(dx, dy) / rad
            ring = -34.0 * np.exp(-((q - 0.9) / 0.22) ** 2) + 26.0 * np.exp(-(((dx - 0.3 * rad) ** 2 + (dy - 0.35 * rad) ** 2)
                                                                             / (0.3 * rad) ** 2))
            img[y0:y1, x0:x1] += ring[..., None]
        z, body = self._relief_with(drops)
        gx, gy = np.gradient(z, axis=1) * S, np.gradient(z, axis=0) * S
        if drops:                                                # droplets are lenses: bright on the far side
            lens = np.clip(gx * self.key[0] + gy * self.key[1], -0.5, 0.5) * (body > 0)
            img *= 1.0 + 0.34 * lens[..., None] - 0.05 * (body > 0)[..., None]
            for x, y, rad, *_ in self.droplets:                  # ... with the lamp mirrored on the near side
                x0, x1, y0, y1 = self._box(x, y, rad)
                gl = np.hypot(self.X[y0:y1, x0:x1] - x - 0.45 * rad * self.key[0],
                              self.Y[y0:y1, x0:x1] - y - 0.45 * rad * self.key[1])
                img[y0:y1, x0:x1] += (105.0 * np.exp(-(gl / (0.16 * rad + 0.22)) ** 2))[..., None]
        # the wall towards the lamps throws a soft shadow and a wavy line of focused light on the agar
        lee = np.clip(np.cos(self.th - np.arctan2(self.key[1], self.key[0])), 0, 1)
        inset = R - r - 15.0 * lee + 1.6 * smooth_noise(rng, (n, n), 10, 0.6)
        img *= 1.0 - (0.11 * lee / (1.0 + np.exp(np.clip(inset / 2.2, -30, 30))))[..., None]
        line = np.exp(-(inset / 1.5) ** 2) * lee ** 2 * np.clip(0.7 + smooth_noise(rng, (n, n), 14, 0.35), 0, 2)
        img += (15.0 * line)[..., None] * np.array([1.0, 0.92, 0.66])
        lamp, win = np.zeros((n, n)), np.zeros((n, n))
        _mirror(gx.astype(np.float64), gy.astype(np.float64), SIZE / 2, 0.06, *self.key, lamp, win)
        img = img * self.light[..., None]
        img += (np.minimum(lamp * 420.0, 230.0))[..., None] * np.array([1.0, 1.0, 0.97]) + (win * 34.0)[..., None] * np.array([.92, .97, 1.0])
        # grooves catch the light a little even where no lamp is mirrored
        img += (np.clip(-(gx + gy), -0.15, 0.15) * 34.0)[..., None] * (r < R - 8)[..., None]
        return img

    def _wall(self, rng, bench, agar_rgb):
        """Clear polystyrene wall seen in perspective, and its rounded lip."""
        n, R = self.n, self.R
        db = self.r - (R + 1.0)
        rt = np.hypot(self.X - self.off[0], self.Y - self.off[1])
        dt = rt - (R + 10.0)
        q = np.clip(db / np.maximum(db - dt, 0.5), 0, 1)         # 0 at the agar, 1 at the upper edge
        rim = (self.th / (2 * np.pi) + 0.5)
        streak = np.interp(rim, np.linspace(0, 1, 181), _ring_noise(rng, 180, 2.0))
        fine = np.interp(rim, np.linspace(0, 1, 721), _ring_noise(rng, 720, 1.5))
        toward = np.cos(self.th - np.arctan2(self.key[1], self.key[0]))
        glow = np.exp(-q / 0.30)[..., None] * agar_rgb * (0.42 + 0.05 * streak[..., None])
        wall = bench * (0.84 - 0.022 * fine[..., None]) + glow
        # lamps mirrored in the inner wall opposite of them, window glow on the other side
        for ang, wid, amp in ((np.pi - 0.16, 0.10, 95.0), (np.pi + 0.10, 0.07, 80.0), (0.35, 0.30, 22.0), (2.0, 0.22, 15.0)):
            da = np.angle(np.exp(1j * (self.th - np.arctan2(self.key[1], self.key[0]) - ang)))
            lit = np.exp(-(da / wid) ** 2) * np.exp(-((q - 0.55 - 0.8 * da) / 0.30) ** 2)
            wall += (amp * lit * (1.0 + 0.25 * fine))[..., None]
        wall += (np.clip(streak, 0, 3) * 5.0 * np.exp(-((q - 0.7) / 0.2) ** 2))[..., None]
        # tiny condensation beads on the inside of the wall
        mist = cv2.GaussianBlur((rng.random((n, n)) > 0.994).astype(np.float32), (0, 0), 0.8)
        wall += (mist * 90.0 * np.clip(0.4 + streak * 0.5, 0, 1.3))[..., None] * (0.25 + 0.75 * (bench > 90))
        lip_w = 3.1
        e = (dt - lip_w / 2) / (lip_w / 2)                       # -1 .. 1 across the lip
        tilt = -0.45 * toward                                    # where on the round lip the lamp is mirrored
        spec = np.exp(-((e - tilt) / 0.30) ** 2) * (34.0 + 120.0 * np.clip(toward, 0, 1) ** 3
                                                    + 66.0 * np.clip(-toward, 0, 1) ** 6 + 16.0 * streak)
        dark = np.exp(-((e + 0.95) / 0.25) ** 2) * 0.35 + np.exp(-((e - 0.95) / 0.25) ** 2) * 0.40
        lip = bench * 0.74 * (1 - dark)[..., None] + agar_rgb * 0.07 + np.clip(spec, 0, None)[..., None]
        return wall, lip, db, dt, lip_w

    def _compose(self, rng, bench, agar, agar_rgb):
        wall, lip, db, dt, lip_w = self._wall(rng, bench, agar_rgb)
        edge = lambda d: np.clip(0.5 - d * S / 1.6, 0, 1)[..., None]
        img = bench + (lip - bench) * edge(dt - lip_w)
        img += (wall - img) * edge(dt)
        a = edge(db)
        return (img, a) if agar is None else img + (agar - img) * a

    def _white(self, rng):
        bench = self._bench(rng)
        key = int(rng.integers(1 << 30))
        dry = self._agar(key, False)
        wet = self._agar(key, True)
        for d in self.discs:
            for im in (dry, wet):
                self._paper(im, d)
        agar_rgb = dry[self.r < self.R * 0.9].mean(axis=0)
        around, a = self._compose(rng, bench * self.light[..., None], None, agar_rgb)
        img = around + (dry - around) * a
        drops = (wet - dry) * a
        # the lens is not perfectly sharp
        out = cv2.GaussianBlur(_down(img.astype(np.float32)), (0, 0), 0.45)
        return out, _down(drops.astype(np.float32))

    def _paper(self, img, d):
        """Filter-paper antibiotic disc with its printed code."""
        x, y = d["x"] - SIZE / 2, d["y"] - SIZE / 2
        rad = d["disc_radius"]
        rg = np.random.default_rng(int(d["x"] * 131 + d["y"] * 17))
        x0, x1, y0, y1 = self._box(x, y, rad + 8)
        dx, dy = self.X[y0:y1, x0:x1] - x, self.Y[y0:y1, x0:x1] - y
        roi = img[y0:y1, x0:x1]
        sd = np.hypot(dx - 1.8, dy - 2.1)
        roi *= (1 - 0.34 / (1 + np.exp((sd - rad) / 0.9)))[..., None]
        fuzz = np.interp(np.arctan2(dy, dx), np.linspace(-np.pi, np.pi, 61), _ring_noise(rg, 60, 0.8)) * 0.10
        dist = np.hypot(dx, dy)
        tex = cv2.GaussianBlur(rg.normal(0, 9.0, dist.shape).astype(np.float32), (0, 0), 1.1)
        paper = np.array([226.0, 223.0, 212.0]) + tex[..., None]
        paper *= (1 - 0.10 * (dx * 0.6 + dy * 0.7) / rad - 0.16 * np.exp(-((dist - rad + 0.4) / 0.7) ** 2))[..., None]
        code = np.zeros(dist.shape, np.float32)
        text = str(d.get("antibiotic", "")).upper()[:3]
        if rad >= 9 and text:
            fs = rad / 34.0 * S
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, fs, 1)
            cv2.putText(code, text, (int(dist.shape[1] / 2 - tw / 2), int(dist.shape[0] / 2 + th / 2)),
                        cv2.FONT_HERSHEY_DUPLEX, fs, 1.0, 1, cv2.LINE_AA)
            code = cv2.warpAffine(code, cv2.getRotationMatrix2D((code.shape[1] / 2, code.shape[0] / 2),
                                                                float(rg.uniform(0, 360)), 1.0), code.shape[::-1])
        paper *= (1 - 0.62 * code)[..., None]
        a = np.clip(0.5 + (rad + fuzz - dist) * S / 1.5, 0, 1)[..., None]
        roi += (paper - roi) * a

    # ── blue light, GFP emission filter ──────────────────────────────────────

    @cached_property
    def blue(self):
        rng = np.random.default_rng(self._blue_seed)
        n, R, r = self.n, self.R, self.r
        ex = 1.0 + 0.22 * (self.X * self.key[0] + self.Y * self.key[1]) / 256 - 0.16 * (r / 256) ** 2
        dirt = 0.8 * self.fibres + 0.55 * self.dust
        agar = np.array([15.0, 34.0, 13.0]) * (ex + 0.5 * np.exp(-np.clip(R - r, 0, 60) / 5.0))[..., None]
        agar += smooth_noise(rng, (n, n), 9, 0.7)[..., None] * np.array([0.5, 1.0, 0.45])
        agar *= 1 - 0.55 * self.ink[..., None]
        agar += np.clip(self.marks, 0, 1)[..., None] * np.array([1.6, 3.4, 1.4])
        agar += dirt[..., None] * np.array([30.0, 62.0, 44.0])            # paper and cotton lint glows
        for d in self.discs:
            dist = np.hypot(self.X - d["x"] + SIZE / 2, self.Y - d["y"] + SIZE / 2)
            agar += (np.array([34.0, 58.0, 44.0]) - agar) * np.clip(0.5 + d["disc_radius"] - dist, 0, 1)[..., None]
        bench = np.array([3.5, 5.0, 4.0]) * ex[..., None] + (12.0 * self.bench_dust + 16.0 * self.bench_fibres)[..., None] \
            * np.array([0.5, 1.0, 0.8])
        db = r - (R + 1.0)
        dt = np.hypot(self.X - self.off[0], self.Y - self.off[1]) - (R + 10.0)
        q = np.clip(db / np.maximum(db - dt, 0.5), 0, 1)
        rim = np.interp(self.th / (2 * np.pi) + 0.5, np.linspace(0, 1, 181), _ring_noise(rng, 180, 3.0))
        ang = np.clip(0.65 + 0.3 * np.cos(self.th - 2.2) + 0.25 * rim, 0.1, 2)
        wall = bench + (np.exp(-q / 0.35) * 0.7 + 0.10)[..., None] * np.array([14.0, 32.0, 12.0]) * ang[..., None]
        lip = bench + (np.exp(-((dt - 1.4) / 0.9) ** 2) * ang)[..., None] * np.array([13.0, 30.0, 13.0])
        edge = lambda d: np.clip(0.5 - d * S / 1.6, 0, 1)[..., None]
        img = bench + (lip - bench) * edge(dt - 3.1)
        img += (wall - img) * edge(dt)
        img += (agar - img) * edge(db)
        return cv2.GaussianBlur(_down(img.astype(np.float32)), (0, 0), 0.5)


def _ring_noise(rng, n, sigma):
    """Periodic smooth noise around the rim, n+1 samples, unit variance."""
    v = rng.normal(0, 1, n)
    k = np.exp(-0.5 * (np.fft.fftfreq(n) * n / sigma) ** 2)
    v = np.real(np.fft.ifft(np.fft.fft(v) * np.fft.fft(k / k.sum())))
    v = (v - v.mean()) / max(1e-9, v.std())
    return np.append(v, v[0])
