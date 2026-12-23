"""The agar surface: bacterial lawn, tracks pressed into it, dirt and scratches.

Worms write their history into the plate.  Each body presses a groove whose
walls are smeared bacteria; the groove slowly relaxes.  The grooves live in a
world-sized raster that the moving worms stamp, so a track is exactly the path
the body took - including slips, reversals and omega loops - and the renderer
only looks at the part under the objective.

Relaxation is exact for any time step: the raster holds ``value * exp(t/tau)``,
so decay is one global factor and stamping stays a simple maximum.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.celegans.body import N_NODES

TAU_TRACK = 210.0           # s until a groove has relaxed to 1/e
_TILE = 1024                # texture tiles, in camera pixels of their objective


def periodic_noise(rng: np.random.Generator, size: int, sigma: float, sigma_y: float | None = None) -> np.ndarray:
    """Seamless Gaussian-filtered noise with unit variance."""
    raw = rng.standard_normal((size, size), dtype=np.float32)
    sy = sigma if sigma_y is None else sigma_y
    out = cv2.GaussianBlur(
        np.pad(raw, int(4 * max(sigma, sy)) + 2, mode="wrap"), (0, 0), sigma, sigmaY=sy)
    p = int(4 * max(sigma, sy)) + 2
    out = out[p:-p, p:-p]
    return out / max(1e-6, float(out.std()))


def large_noise(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    """Seamless smooth noise for long correlation lengths (made small, enlarged)."""
    k = max(1, int(sigma / 3.0))
    n = max(16, size // k)
    small = periodic_noise(rng, n, sigma * n / size)
    pad = 4
    big = cv2.resize(np.pad(small, pad, mode="wrap"), None, fx=size / n, fy=size / n, interpolation=cv2.INTER_CUBIC)
    o = int(round(pad * size / n))
    return big[o:o + size, o:o + size]


@njit(cache=True, nogil=True)
def _stamp(trench, gain, X, Y, R, i0, i1, depth):
    """Press the body between nodes i0..i1 into the agar."""
    h, w = trench.shape
    for i in range(i0, i1):
        ax = X[i]; ay = Y[i]; bx = X[i + 1]; by = Y[i + 1]
        ra = R[i]; rb = R[i + 1]
        pad = 1.12 * max(ra + 0.4, rb + 0.4, 2.3) + 1.0
        x0 = max(0, int(min(ax, bx) - pad)); x1 = min(w - 1, int(max(ax, bx) + pad) + 1)
        y0 = max(0, int(min(ay, by) - pad)); y1 = min(h - 1, int(max(ay, by) + pad) + 1)
        ex = bx - ax; ey = by - ay
        l2 = ex * ex + ey * ey + 1e-9
        top = depth * gain
        for yy in range(y0, y1 + 1):
            for xx in range(x0, x1 + 1):
                if trench[yy, xx] >= top:
                    continue
                gx = xx + 0.5 - ax; gy = yy + 0.5 - ay
                t = (gx * ex + gy * ey) / l2
                t = 0.0 if t < 0 else (1.0 if t > 1 else t)
                dx = gx - t * ex; dy = gy - t * ey
                r = 1.12 * max(ra + (rb - ra) * t + 0.4, 2.3)    # the raster cannot hold less
                v = 1.0 - (dx * dx + dy * dy) / (r * r)
                if v > 0.0:
                    v = top * v * (2.0 - v)
                    if v > trench[yy, xx]:
                        trench[yy, xx] = v


def _rim(trench: np.ndarray) -> np.ndarray:
    """Agar and bacteria pushed out of a groove pile up along its edge.

    Taken from the groove itself, so the wall is there wherever the groove ends -
    also after a body slid sideways or a later track cut through an older one.
    """
    return np.maximum(cv2.GaussianBlur(trench, (0, 0), 2.4) - trench, 0.0) * 2.5


def _rods_tile(rng: np.random.Generator, size: int, length: float, width: float, cover: float) -> np.ndarray:
    """A close-packed film of rod-shaped bacteria, locally aligned (seamless)."""
    img = np.zeros((size + 64, size + 64), np.float32)
    n = int(cover * size * size / (length * width))
    ang = large_noise(rng, size, 60.0) * 1.3
    x = rng.uniform(0, size, n)
    y = rng.uniform(0, size, n)
    a = ang[y.astype(int) % size, x.astype(int) % size] + rng.normal(0, 0.45, n)
    ln = length * rng.uniform(0.65, 1.35, n) * 0.5
    amp = rng.uniform(0.55, 1.0, n)
    th = max(1, int(round(width)))
    f = 16
    for k in range(n):
        dx, dy = math.cos(a[k]) * ln[k], math.sin(a[k]) * ln[k]
        p0 = (int((x[k] + 32 - dx) * f), int((y[k] + 32 - dy) * f))
        p1 = (int((x[k] + 32 + dx) * f), int((y[k] + 32 + dy) * f))
        cv2.line(img, p0, p1, float(amp[k]), th, cv2.LINE_AA, 4)
    out = img[32:-32, 32:-32].copy()
    out[:32] = np.maximum(out[:32], img[-32:, 32:-32])
    out[-32:] = np.maximum(out[-32:], img[:32, 32:-32])
    out[:, :32] = np.maximum(out[:, :32], img[32:-32, -32:])
    out[:, -32:] = np.maximum(out[:, -32:], img[32:-32, :32])
    out = cv2.GaussianBlur(out, (0, 0), 0.85)
    return (out - out.mean()) / max(1e-6, float(out.std()))


class Substrate:
    """Surface relief and dirt of one plate (all lengths in world pixels)."""

    def __init__(self, width: int, height: int, seed: int, lawn_radius: float):
        self.w, self.h = int(width), int(height)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed + 611)
        self.trench = np.zeros((self.h, self.w), np.float32)
        self._log_gain = 0.0
        self._tiles: dict[int, dict[str, np.ndarray]] = {}
        self.lawn_radius = float(lawn_radius)
        self._build_lawn(rng)
        self._build_dirt(rng)
        self._old_tracks(rng)

    # ── lawn ─────────────────────────────────────────────────────────────

    def _build_lawn(self, rng: np.random.Generator) -> None:
        """Thickness of the OP50 lawn at 1/4 resolution: a spread drop with a
        thick rim, patchy inside, thin outliers where worms carried cells."""
        n = max(self.w, self.h) // 4
        big = large_noise(rng, n, n / 9.0)
        mid = large_noise(rng, n, 18.0)
        fine = large_noise(rng, n, 5.0)
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) * 4.0
        off = rng.uniform(0, 2 * math.pi)
        # the spot is off-centre so that its border crosses the first field of view
        d = self.lawn_radius * 0.80
        r = np.hypot(xx - self.w / 2 - d * math.cos(off), yy - self.h / 2 - d * math.sin(off))
        e = (self.lawn_radius + 60.0 * big + 16.0 * mid + 4.0 * fine - r)          # px inside border
        body = 1.0 / (1.0 + np.exp(-np.clip(e / 7.0, -30.0, 30.0)))
        rim = np.exp(-0.5 * ((e - 16.0) / 13.0) ** 2)
        patch = np.clip(0.62 + 0.20 * big + 0.15 * mid + 0.07 * fine, 0.12, 1.3)
        lawn = body * patch + 0.55 * rim * np.clip(0.9 + 0.35 * mid, 0.2, 1.6)
        outlier = np.clip(mid * 0.7 + fine * 0.5 - 1.55, 0.0, 1.0) * (1.0 - body)
        self.lawn = np.clip(lawn + 0.7 * outlier, 0.0, 1.8).astype(np.float32)[: self.h // 4, : self.w // 4]

    def lawn_at(self, x: float, y: float) -> float:
        iy = min(self.lawn.shape[0] - 1, max(0, int(y / 4)))
        ix = min(self.lawn.shape[1] - 1, max(0, int(x / 4)))
        return float(self.lawn[iy, ix])

    # ── dirt: rows of (x, y, kind, size, angle, seed, depth) ─────────────

    def _build_dirt(self, rng: np.random.Generator) -> None:
        area = min(self.w, 2600) * min(self.h, 2600) / 512.0 ** 2
        cx, cy = self.w / 2, self.h / 2
        hx, hy = min(self.w, 2600) / 2, min(self.h, 2600) / 2
        rows = []
        # kind 0 grain/crystal in the agar, 1 bubble, 2 bacterial clump, 3 fibre, 4 fine speck
        for kind, dens, smin, smax in ((0, 2.6, 0.9, 2.6), (1, 0.5, 2.0, 6.0), (2, 4.0, 1.5, 4.5),
                                       (3, 0.35, 16.0, 46.0), (4, 16.0, 0.4, 0.95)):
            n = rng.poisson(dens * area)
            size = smin * (smax / smin) ** (rng.random(n) ** 1.7)
            for k in range(n):
                depth = rng.uniform(-14, -2) if kind in (0, 1) else rng.uniform(-3.0, 1.5)
                rows.append((rng.uniform(cx - hx, cx + hx), rng.uniform(cy - hy, cy + hy), kind,
                             size[k], rng.uniform(0, 6.28), rng.uniform(0, 100), depth))
        self.dirt = np.array(rows, np.float64).reshape(-1, 7)

        # scratches of the spreading rod: long, slightly bent, interrupted
        self.scratches = []
        for _ in range(int(rng.poisson(1.1 * area)) + 1):
            a = rng.normal(rng.choice([0.5, 1.9]), 0.18)
            x, y = rng.uniform(cx - hx, cx + hx), rng.uniform(cy - hy, cy + hy)
            n = int(rng.integers(8, 34))
            bend = rng.normal(0, 0.012)
            pts = []
            for _k in range(n):
                pts.append((x, y))
                a += bend + rng.normal(0, 0.02)
                x += 8 * math.cos(a)
                y += 8 * math.sin(a)
            p = np.array(pts)
            strength = rng.uniform(0.25, 1.0) * np.clip(
                np.convolve(rng.normal(0.6, 0.8, n + 4), np.ones(5) / 5, "valid"), 0.0, 1.0)
            strength[[0, -1]] = 0.0
            self.scratches.append((p, strength.astype(np.float32), float(rng.uniform(0.35, 1.0))))

    def _old_tracks(self, rng: np.random.Generator) -> None:
        """Grooves of animals that passed before the plate came to the microscope."""
        area = min(self.w, 2600) * min(self.h, 2600) / 512.0 ** 2
        cx, cy = self.w / 2, self.h / 2
        hx, hy = min(self.w, 2600) / 2, min(self.h, 2600) / 2
        for _ in range(int(3.2 * area)):
            k = float(rng.choice([1.0, 1.0, 0.9, 0.6, 0.4, 0.28, 0.2]))
            L, r = 250.0 * k, 9.0 * k ** 1.08
            n = int(rng.uniform(1.2, 5.0) * 46)
            ds = L / 46.0
            q = np.arange(n) / 46.0
            curv = 7.4 * np.sin(2 * math.pi * q / 0.64 + rng.uniform(0, 6)) \
                + 1.4 * np.interp(q, np.arange(0, 8), rng.normal(0, 1, 8))
            if rng.random() < 0.35:                          # some turned sharply
                q0 = rng.uniform(0.3, q[-1])
                curv += rng.choice([-1, 1]) * 13.0 * np.exp(-((q - q0) / 0.16) ** 2)
            th = rng.uniform(0, 6.28) + np.cumsum(curv) / 46.0
            x = rng.uniform(cx - hx, cx + hx) + np.cumsum(np.cos(th)) * ds
            y = rng.uniform(cy - hy, cy + hy) + np.cumsum(np.sin(th)) * ds
            age = float(rng.uniform(0.18, 0.85)) ** 1.3
            _stamp(self.trench, 1.0, x, y, np.full(n, r * 0.94), 0, n - 1,
                   age * min(1.0, 0.25 + 0.75 * r / 9.0))

    # ── time ─────────────────────────────────────────────────────────────

    def relax(self, dt: float) -> None:
        self._log_gain += dt / TAU_TRACK
        if self._log_gain > 30.0:                            # keep float32 in range
            f = np.float32(math.exp(-self._log_gain))
            self.trench *= f
            self._log_gain = 0.0

    def press(self, X: np.ndarray, Y: np.ndarray, R: np.ndarray, depth: float, whole: bool = False) -> None:
        """Stamp a body.  Its middle is widest and passes everywhere, so that part
        is enough while crawling; ``whole`` is for bodies placed on the plate."""
        i0, i1 = (1, N_NODES - 2) if whole else (10, 37)
        _stamp(self.trench, math.exp(self._log_gain), X, Y, R, i0, i1, depth)

    def press_past(self, X: np.ndarray, Y: np.ndarray, radius: float, depth: float, pace: float) -> None:
        """Groove of a body that crawled in along (X, Y), newest point first, ``pace`` s per node."""
        R = np.full(len(X), radius)
        for i in range(0, len(X) - 1, 8):
            fade = math.exp(-(i + 24) * pace / TAU_TRACK)
            _stamp(self.trench, math.exp(self._log_gain), X, Y, R, i, min(i + 8, len(X) - 1), depth * fade)

    # ── textures ─────────────────────────────────────────────────────────

    def tiles(self, scale: float) -> dict[str, np.ndarray]:
        """Fine relief at the sampling of one objective (made on first use)."""
        key = int(round(scale * 8))
        t = self._tiles.get(key)
        if t is None:
            rng = np.random.default_rng(self.seed + 1200 + key)
            agar = (0.55 * periodic_noise(rng, _TILE, 1.1) + 0.55 * periodic_noise(rng, _TILE, 2.6 * scale ** 0.6)
                    + 0.9 * large_noise(rng, _TILE, 9.0 * scale ** 0.8))
            if scale >= 3.0:                                 # single bacteria resolved
                rods = _rods_tile(rng, _TILE, 0.52 * scale, 0.20 * scale, 0.62)
                lumps = large_noise(rng, _TILE, 1.6 * scale)
                lawn = 0.80 * rods + 0.75 * lumps
            else:
                lawn = (0.70 * periodic_noise(rng, _TILE, 0.95) + 0.65 * periodic_noise(rng, _TILE, 1.7 * scale)
                        + 0.70 * large_noise(rng, _TILE, 4.2 * scale))
            t = {"agar": agar.astype(np.float32), "lawn": lawn.astype(np.float32),
                 "clump": np.clip(large_noise(rng, _TILE, 7.0 * scale) * 0.5 + 0.55, 0.0, 1.6).astype(np.float32)}
            self._tiles[key] = t
        return t

    @staticmethod
    def _shift(tile: np.ndarray, ox: float, oy: float, w: int, h: int) -> np.ndarray:
        """Periodic tile seen through the camera at sub-pixel offset (ox, oy)."""
        n = tile.shape[0]
        ix, iy = int(math.floor(ox)), int(math.floor(oy))
        fx, fy = ox - ix, oy - iy
        rows = np.arange(iy, iy + h + 1) % n
        x0 = ix % n
        if x0 + w + 1 <= n:
            crop = tile[rows, x0:x0 + w + 1]
        else:
            crop = tile[rows][:, np.arange(ix, ix + w + 1) % n]
        if fx < 1e-3 and fy < 1e-3:
            return crop[:h, :w]
        M = np.array([[1, 0, fx], [0, 1, fy]], np.float32)
        return cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _crop(img: np.ndarray, k: float, x0: float, y0: float, scale: float, w: int, h: int):
        """Part of a raster (``k`` px per world px) under the viewport, and where it starts."""
        s = scale / k                                         # viewport px per raster px
        m = 10                                                # room for blurring
        X0, Y0 = max(0, int(math.floor(x0 * k)) - m), max(0, int(math.floor(y0 * k)) - m)
        X1, Y1 = int(math.floor(x0 * k) + math.ceil(w / s)) + m, int(math.floor(y0 * k) + math.ceil(h / s)) + m
        return img[Y0:max(Y0, Y1), X0:max(X0, X1)], X0, Y0

    @staticmethod
    def _zoom(crop, X0: int, Y0: int, k: float, x0: float, y0: float, scale: float, w: int, h: int) -> np.ndarray:
        """Resample such a part into the viewport."""
        if crop.size == 0:
            return np.zeros((h, w), np.float32)
        s = scale / k
        M = np.array([[1 / s, 0, x0 * k - X0 + 0.5 / s - 0.5], [0, 1 / s, y0 * k - Y0 + 0.5 / s - 0.5]], np.float32)
        inter = cv2.INTER_LINEAR if s <= 1.01 else cv2.INTER_CUBIC
        return cv2.warpAffine(crop, M, (w, h), flags=inter | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def view_lawn(self, x0: float, y0: float, scale: float, w: int, h: int) -> np.ndarray:
        """Bacterial film left in the viewport (its faint glow in fluorescence)."""
        at = (x0, y0, scale, w, h)
        trench = self._zoom(*self._crop(self.trench, 1.0, *at), 1.0, *at) * math.exp(-self._log_gain)
        return self._zoom(*self._crop(self.lawn, 0.25, *at), 0.25, *at) * (1.0 - 0.8 * np.clip(trench, 0.0, 1.0))

    def view(self, x0: float, y0: float, scale: float, w: int, h: int):
        """Relief of the surface in the viewport: ``(opd, lawn, trench)``."""
        t = self.tiles(scale)
        at = (x0, y0, scale, w, h)
        raw, X0, Y0 = self._crop(self.trench, 1.0, *at)
        raw = raw * np.float32(math.exp(-self._log_gain))
        trench = self._zoom(raw, X0, Y0, 1.0, *at)
        rim = self._zoom(_rim(raw), X0, Y0, 1.0, *at) if raw.size else trench
        lawn = self._zoom(*self._crop(self.lawn, 0.25, *at), 0.25, *at)
        if scale > 1.5:                                      # hide the raster's pixels
            trench = cv2.GaussianBlur(trench, (0, 0), 0.45 * scale)
        ox, oy = x0 * scale, y0 * scale
        agar = self._shift(t["agar"], ox, oy, w, h)
        grain = self._shift(t["lawn"], ox, oy, w, h)
        clump = self._shift(t["clump"], ox, oy, w, h)
        return _relief(lawn, trench, rim, agar, grain, clump, float(scale)), lawn, trench


@njit(cache=True, nogil=True, fastmath=True)
def _relief(lawn, trench, rim, agar, grain, clump, scale):
    """Combine layers: worms clear the lawn in their track and heap it at the sides."""
    h, w = lawn.shape
    out = np.empty((h, w), np.float32)
    a_agar = 0.011 / scale ** 0.35
    a_lawn = 0.034 / scale ** 0.25
    for y in range(h):
        for x in range(w):
            t = trench[y, x]
            t = 0.0 if t < 0 else (1.0 if t > 1 else t)
            r = rim[y, x]
            r = 0.0 if r < 0 else r
            l = lawn[y, x]
            c = clump[y, x]
            # smears of bacteria stay behind on the floor of the track
            left = 1.0 - t * (0.50 + 0.30 * min(1.0, c))
            lw = l * left + 0.55 * r * c * min(1.0, 0.25 + l)
            out[y, x] = (a_agar * agar[y, x] + a_lawn * grain[y, x] * lw + 0.22 * lw
                         - 0.17 * t + 0.085 * r * (0.25 + 0.75 * c))
    return out
