"""What else is on a real slide: particles, dead cells, floating debris, and dust in the optics.

Dirt in the sample has world coordinates and moves with the stage.  Dust and scratches on
camera window and field lens are fixed in the image and do not.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _blob(out: np.ndarray, px: float, py: float, r: float, profile) -> None:
    """Add ``profile(distance / r, angle)`` around (px, py); all in output px."""
    h, w = out.shape
    m = 2.6 * r + 2.0
    i0, i1 = max(int(px - m), 0), min(int(px + m) + 2, w)
    j0, j1 = max(int(py - m), 0), min(int(py + m) + 2, h)
    if i0 >= i1 or j0 >= j1:
        return
    y, x = np.ogrid[j0:j1, i0:i1]
    dx, dy = (x - px).astype(np.float32), (y - py).astype(np.float32)
    d = np.sqrt(dx * dx + dy * dy) / np.float32(r)
    out[j0:j1, i0:i1] += profile(d, np.arctan2(dy, dx))


class Dirt:
    """Debris of one dish."""

    def __init__(self, width: float, height: float, seed: int):
        r = np.random.default_rng(int(seed) * 7 + 90001)
        self.W, self.H = float(width), float(height)
        area = width * height / 512.0 ** 2
        box = (self.W, self.H)

        # Precipitates and cell fragments stuck to the glass: often in small groups
        n = max(int(30 * area), 4)
        seeds = r.uniform(0.0, 1.0, (max(n // 3, 1), 2)) * box
        self.speck = np.zeros((n, 8))
        self.speck[:, :2] = seeds[r.integers(0, len(seeds), n)] + r.normal(0.0, 5.0, (n, 2)) * (r.random((n, 1)) < 0.6)
        lone = r.random(n) < 0.45
        self.speck[lone, :2] = r.uniform(0.0, 1.0, (int(lone.sum()), 2)) * box
        self.speck[:, 2] = np.clip(np.exp(r.normal(-0.75, 0.45, n)), 0.2, 1.5)       # radius
        self.speck[:, 3] = np.where(r.random(n) < 0.7, 1.0, -0.8) * r.uniform(0.4, 1.0, n)
        self.speck[:, 4] = r.random(n) ** 4                                           # autofluorescence
        self.speck[:, 5] = r.uniform(0.0, 0.35, n)
        self.speck[:, 6] = r.uniform(0.0, 2 * np.pi, n)
        # ... on a fine dusting of residue that only high magnification resolves
        m = int(260 * area)
        fine = np.zeros((m, 8))
        fine[:, :2] = r.uniform(0.0, 1.0, (m, 2)) * box
        fine[:, 2], fine[:, 3] = r.uniform(0.10, 0.30, m), r.uniform(0.25, 0.8, m) * r.choice([-1.0, 1.0], m)
        fine[:, 4] = 0.35 * r.random(m) ** 3
        self.speck = np.vstack([self.speck, fine])

        # A patchy film of serum protein on the glass, 2 px per um and periodic like the dish
        shape = (int(round(2 * self.H)), int(round(2 * self.W)))
        fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]
        f2 = -2.0 * np.pi ** 2 * (fx * fx + fy * fy)

        def cloud(sigma):
            c = np.fft.irfft2(np.fft.rfft2(r.standard_normal(shape)) * np.exp(f2 * sigma ** 2), s=shape)
            return c / c.std()

        film = (0.55 * cloud(1.0) + 0.45 * cloud(3.0)) * np.exp(0.7 * cloud(24.0) - 0.25) + 0.7 * cloud(36.0)
        self.film = np.clip(film, -4.0, 4.0).astype(np.float32)

        # Dead, shrunken cells: loosely attached, rocking in the medium
        n = max(int(round(2.4 * area)), 1)
        self.dead = np.zeros((n, 8))
        self.dead[:, :2] = r.uniform(0.0, 1.0, (n, 2)) * box
        self.dead[:, 2] = r.uniform(3.6, 5.6, n)
        self.dead[:, 6] = r.uniform(0.0, 2 * np.pi, n)
        self.lobes = np.column_stack([r.uniform(0, 2 * np.pi, (n, 5)), r.uniform(0.18, 0.5, (n, 5)), r.uniform(0.7, 1.25, (n, 5))])

        # Fragments drifting through the medium, far out of focus
        n = max(int(5 * area), 2)
        self.float = np.zeros((n, 6))
        self.float[:, :2] = r.uniform(0.0, 1.0, (n, 2)) * box
        self.float[:, 2:4] = r.normal(0.0, 0.5, (n, 2))
        self.float[:, 4] = r.uniform(7.0, 20.0, n)                                    # blur radius
        self.float[:, 5] = r.uniform(0.35, 1.0, n) * r.choice([-1.0, 1.0], n)
        self.flow = np.array([0.35, 0.18]) * r.choice([-1.0, 1.0], 2)
        self.rng = r
        self._optics: dict = {}
        self._optics_seed = int(seed) * 13 + 5

    def step(self, dt: float, agitation: float = 1.0) -> None:
        """Loose things move smoothly: floating debris drifts, dead cells rock on the spot."""
        a = math.exp(-dt / 6.0)
        b = math.sqrt(1.0 - a * a)
        f = self.float
        f[:, 2:4] = a * f[:, 2:4] + b * 0.45 * self.rng.standard_normal((len(f), 2))
        f[:, :2] = (f[:, :2] + dt * agitation * (f[:, 2:4] + self.flow)) % (self.W, self.H)
        a = math.exp(-dt / 2.5)
        b = math.sqrt(1.0 - a * a)
        d = self.dead
        d[:, 3:6] = a * d[:, 3:6] + b * np.array([0.55, 0.55, 0.10]) * self.rng.standard_normal((len(d), 3))

    def _place(self, x, y, x0, y0, sc, w, h, margin):
        """Pixel positions of all periodic images of (x, y) that touch the view."""
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                px, py = (x + i * self.W - x0) * sc - 0.5, (y + j * self.H - y0) * sc - 0.5
                if -margin < px < w + margin and -margin < py < h + margin:
                    yield px, py

    def _film(self, x0, y0, sc, w, h) -> np.ndarray:
        """The protein film in view."""
        k = 2.0 / sc
        m = np.array([[k, 0.0, 2.0 * (x0 + 0.5 / sc) - 0.5], [0.0, k, 2.0 * (y0 + 0.5 / sc) - 0.5]])
        m[:, 2] %= (self.film.shape[1], self.film.shape[0])
        return cv2.warpAffine(self.film, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_WRAP)

    def optical_path(self, out: np.ndarray, x0, y0, sc) -> None:
        h, w = out.shape
        out += 0.011 * self._film(x0, y0, sc, w, h)
        for x, y, r, amp, _, ell, ang, _ in self.speck[self.speck[:, 2] * sc > 0.32]:
            R = math.hypot(r, 0.4 / sc) * sc
            for px, py in self._place(x, y, x0, y0, sc, w, h, 4 * R):
                _blob(out, px, py, R, lambda d, t: 0.85 * amp * min(r / 0.6, 1.0) * np.exp(
                    -(d * (1.0 + ell * np.cos(2 * (t - ang)))) ** 2 * 1.4))
        for k, (x, y, r, jx, jy, jr, ang, _) in enumerate(self.dead):
            for px, py in self._place(x + jx, y + jy, x0, y0, sc, w, h, 3 * r * sc):
                lob = self.lobes[k]
                for m in range(5):
                    t, q, s = lob[m] + jr + ang, lob[5 + m], lob[10 + m]
                    _blob(out, px + q * r * sc * math.cos(t), py + q * r * sc * math.sin(t), 0.62 * s * r * sc,
                          lambda d, t: 0.95 * np.sqrt(np.maximum(1.0 - d * d, 0.0)))
        for x, y, _, _, R, amp in self.float:
            for px, py in self._place(x, y, x0, y0, sc, w, h, 3 * R * sc):
                _blob(out, px, py, R * sc, lambda d, t: 0.055 * amp * (np.exp(-1.2 * d * d) - 1.1 * np.exp(-((d - 1.15) / 0.28) ** 2)))

    def glow(self, out: np.ndarray, x0, y0, sc, channel: str) -> None:
        """Autofluorescence: dead cells and some particles light up in every channel."""
        h, w = out.shape
        amp = {"gfp": 1.0, "dapi": 0.7, "membrane": 0.6}[channel]
        out += 0.28 * amp * (self._film(x0, y0, sc, w, h) + 1.0)
        for x, y, r, _, fl, ell, ang, _ in self.speck:
            if fl < 0.12:
                continue
            R = math.hypot(r, 0.45 / sc) * sc
            for px, py in self._place(x, y, x0, y0, sc, w, h, 4 * R):
                _blob(out, px, py, R, lambda d, t: 70.0 * amp * fl * min(r / 0.6, 1.0) ** 2 * np.exp(-1.3 * d * d))
        for k, (x, y, r, jx, jy, jr, ang, _) in enumerate(self.dead):
            for px, py in self._place(x + jx, y + jy, x0, y0, sc, w, h, 3 * r * sc):
                lob = self.lobes[k]
                for m in range(5):
                    t, q, s = lob[m] + jr + ang, lob[5 + m], lob[10 + m]
                    size, peak = (0.60, 26.0) if channel != "dapi" else (0.34, 85.0)
                    _blob(out, px + q * r * sc * math.cos(t), py + q * r * sc * math.sin(t), size * s * r * sc,
                          lambda d, t: peak * amp * np.exp(-1.6 * d ** 3))
        for x, y, _, _, R, a in self.float:
            for px, py in self._place(x, y, x0, y0, sc, w, h, 3 * R * sc):
                _blob(out, px, py, R * sc, lambda d, t: 2.2 * amp * abs(a) * np.exp(-1.5 * d * d))

    def optics(self, shape: tuple[int, int], transmitted: bool) -> np.ndarray:
        """Fixed illumination profile with dust rings (multiplies the image)."""
        key = (shape, transmitted)
        if key not in self._optics:
            h, w = shape
            r = np.random.default_rng(self._optics_seed + int(transmitted))
            y, x = np.mgrid[:h, :w].astype(np.float32)
            u, v = (x - w * r.uniform(0.44, 0.56)) / (0.5 * w), (y - h * r.uniform(0.44, 0.56)) / (0.5 * h)
            m = 1.0 - (0.055 if transmitted else 0.12) * (u * u + v * v)
            slow = cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), h / 9.0)
            m += slow / slow.std() * (0.010 if transmitted else 0.014)
            dust = np.zeros((h, w), np.float32)
            for _ in range(9 if transmitted else 4):
                R = r.uniform(7.0, 24.0)
                a = r.uniform(0.010, 0.030) * (1.0 if transmitted else 0.6)
                e, t0 = r.uniform(0.0, 0.25), r.uniform(0, np.pi)
                _blob(dust, r.uniform(0, w), r.uniform(0, h), R, lambda d, t: -a * (
                    np.exp(-((d * (1 + e * np.cos(2 * (t - t0))) - 0.9) / 0.20) ** 2) - 0.55 * np.exp(-((d - 1.3) / 0.22) ** 2)
                    + 0.30 * np.exp(-2.0 * d * d)))
            if transmitted:                          # one lint fibre on the field lens
                p = np.cumsum(r.normal(0.0, 0.22, 40))
                pts = np.cumsum(np.column_stack([np.cos(p + 1.0), np.sin(p + 1.0)]) * 2.6, axis=0) + r.uniform(0.15, 0.75, 2) * (w, h)
                line = np.zeros((h, w), np.float32)
                cv2.polylines(line, [np.rint(pts * 8).astype(np.int32)], False, 1.0, 2, cv2.LINE_AA, 3)
                dust -= 0.10 * cv2.GaussianBlur(line, (0, 0), 3.2)
            self._optics[key] = np.maximum(m + dust, 0.05).astype(np.float32)
        return self._optics[key]
