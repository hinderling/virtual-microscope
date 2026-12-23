"""What else lies in the light path: debris on the glass, things afloat in the medium, dirty optics.

Specks, crumbs and lint stick to the coverslip and move with the stage.  Dead cells and flakes
drift through the medium far above the focal plane and show up as soft shadows.  Dust and grease
on lenses and camera stay where they are when the stage moves.  All of it is sparse and faint
enough for a threshold to ignore.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import render

DIC, DAPI, ACTIN = 0, 1, 2
MARGIN = 70.0            # floating things leave and return beyond the border of the dish (um)
DRIFT = 1.1              # typical speed in the medium (um per step) ...
DRIFT_MEMORY = 25.0      # ... which changes slowly
FILM_UM = 4.0            # grid of the film of adsorbed dye


class Surroundings:
    def __init__(self, width: float, height: float, seed: int):
        self.size = np.array([float(width), float(height)])
        rng = np.random.default_rng(seed * 31 + 5077)
        self._rng = np.random.default_rng(seed * 131 + 977)
        area = width * height / 512.0 ** 2
        self.crumbs = self._crumbs(rng, area)
        self.lint = self._lint(rng, area)
        # Floating: x, y, height, radius, vx, vy, optical path, DAPI, actin
        n = max(3, int(round(5 * area)))
        self.afloat = np.column_stack([
            rng.uniform(-MARGIN, width + MARGIN, n), rng.uniform(-MARGIN, height + MARGIN, n), rng.uniform(26.0, 75.0, n),
            rng.uniform(2.5, 8.0, n), rng.normal(0.0, DRIFT, n), rng.normal(0.0, DRIFT, n), rng.uniform(1.2, 2.6, n),
            rng.uniform(0.0, 60.0, n) * (rng.random(n) < 0.5), rng.uniform(5.0, 40.0, n)])
        self.film = self._film(rng)
        self.optics = self._optics(rng)
        self.shade = self._shade(rng)

    # -- making -----------------------------------------------------------------

    def _crumbs(self, rng: np.random.Generator, area: float) -> np.ndarray:
        """Specks, alone or in clumps: x, y, two radii, angle, optical path, DAPI, actin."""
        out = []
        for _ in range(int(rng.poisson(58 * area))):
            x, y = rng.uniform(-10.0, self.size + 10.0)
            many = 1 if rng.random() < 0.72 else int(rng.integers(2, 9))
            size = 0.20 + 0.80 * rng.random() ** 3.5
            dapi = rng.uniform(15.0, 80.0) if rng.random() < 0.12 else 0.0
            actin = rng.uniform(12.0, 90.0) if rng.random() < 0.45 else 0.0
            for _ in range(many):
                dx, dy = rng.normal(0.0, 0.9 * size * many ** 0.5, 2) if many > 1 else (0.0, 0.0)
                r = size * rng.uniform(0.6, 1.3)
                out.append((x + dx, y + dy, r, r * rng.uniform(0.45, 1.0), rng.uniform(0, math.pi), rng.uniform(0.10, 0.50), dapi, actin))
        return np.array(out).reshape(-1, 8)

    def _lint(self, rng: np.random.Generator, area: float) -> list:
        """Faint fibrils of matrix and scratches in the glass, and now and then a curly textile fibre."""
        out = []
        for k in range(int(rng.poisson(9 * area)) + 1):
            hair = k == 0
            n = 26 if hair else 10
            bend = rng.normal(0.0, 0.22 if hair else 0.05, n).cumsum() * 0.6 + rng.uniform(0, 2 * math.pi)
            step = rng.uniform(1.6, 2.4) if hair else rng.uniform(1.0, 5.0)
            q = np.cumsum(np.stack([np.cos(bend), np.sin(bend)], 1) * step, 0) + rng.uniform(0.0, self.size)
            out.append((q, 0.55 if hair else 0.16, 0.16 if hair else rng.uniform(0.012, 0.035), 7.0 if hair else 0.0))
        return out

    def _film(self, rng: np.random.Generator) -> np.ndarray:
        """Dye and protein that stick to the glass: a faint, blotchy glow between the cells."""
        w, h = (np.ceil((self.size + 40.0) / FILM_UM)).astype(int) + 1
        noise = [cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), q) for q in (1.2, 5.0, 16.0)]
        out = sum(k * n / max(float(n.std()), 1e-6) for k, n in zip((0.25, 0.45, 0.6), noise))
        return np.maximum(2.4 + out, 0.4).astype(np.float32)

    def _optics(self, rng: np.random.Generator) -> np.ndarray:
        """Grey-level offsets of dust on the optics: soft rings and grease, 512 px wide."""
        img = np.zeros((512, 512), np.float32)
        yy, xx = np.mgrid[:512, :512].astype(np.float32)
        for _ in range(int(rng.integers(5, 9))):
            x, y, r = rng.uniform(0, 512), rng.uniform(0, 512), rng.uniform(4.0, 13.0)
            d = np.hypot(xx - x, yy - y) / r
            tilt = ((xx - x) + (yy - y)) / (r * 1.41)       # sheared like everything else in DIC
            img += rng.uniform(1.0, 3.2) * (np.exp(-((d - 1.0) / 0.28) ** 2) * 0.6 * tilt - 0.7 * np.exp(-(d / 0.8) ** 4))
        for _ in range(3):
            x, y, r = rng.uniform(-50, 560), rng.uniform(-50, 560), rng.uniform(45.0, 120.0)
            img += rng.uniform(-1.8, 1.8) * np.exp(-((xx - x) ** 2 + (0.6 * (yy - y)) ** 2) / r ** 2)
        return img

    def _shade(self, rng: np.random.Generator) -> np.ndarray:
        """Uneven illumination of the transmitted light, in grey levels."""
        yy, xx = np.mgrid[-1:1:512j, -1:1:512j].astype(np.float32)
        a = rng.uniform(0.0, 2.0 * math.pi)
        slope = rng.uniform(4.0, 7.0)
        return (slope * (math.cos(a) * xx + math.sin(a) * yy) - 3.5 * (xx - 0.2 * math.sin(a)) ** 2 - 3.5 * (yy + 0.15) ** 2 + 2.0).astype(np.float32)

    # -- time -------------------------------------------------------------------

    def step(self, dt: float) -> None:
        """Slow, smooth drift; whatever leaves on one side comes back far outside on the other."""
        q = self.afloat
        a = math.exp(-dt / DRIFT_MEMORY)
        q[:, 4:6] = q[:, 4:6] * a + DRIFT * math.sqrt(1.0 - a * a) * self._rng.standard_normal((len(q), 2))
        q[:, :2] += q[:, 4:6] * dt
        span = self.size + 2.0 * MARGIN
        q[:, :2] = np.mod(q[:, :2] + MARGIN, span) - MARGIN

    # -- drawing ------------------------------------------------------------------

    def draw(self, img: np.ndarray, channel: int, x0: float, y0: float, scale: float, focus: float) -> None:
        """Add the signal of one channel (optical path, or fluorescence) to a frame."""
        gain = {DIC: 5, DAPI: 6, ACTIN: 7}[channel]
        h, w = img.shape
        if channel != DIC:
            k = 1.0 / (scale * FILM_UM)
            aff = np.array([[k, 0.0, (x0 + 20.0) / FILM_UM], [0.0, k, (y0 + 20.0) / FILM_UM]])
            film = cv2.warpAffine(self.film, aff, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            img += np.float32(1.0 if channel == ACTIN else 0.5) * film
        q = self.crumbs
        if len(q):
            blur = 0.22 * abs(focus)
            ra, rb = np.sqrt((q[:, 2] ** 2 + blur ** 2) * scale ** 2 + 0.7), np.sqrt((q[:, 3] ** 2 + blur ** 2) * scale ** 2 + 0.7)
            amp = q[:, gain] * q[:, 2] * q[:, 3] * scale ** 2 / (ra * rb)
            render.bumps(img, (q[:, 0] - x0) * scale, (q[:, 1] - y0) * scale, 1.3 * ra, 1.3 * rb, np.cos(q[:, 4]), np.sin(q[:, 4]),
                         amp, np.full(len(q), 1.2))
        for line, wide, opd, glow in self.lint:
            level = opd if channel == DIC else (glow if channel == DAPI else 0.6 * glow)
            if level > 0.0:
                x, y = (line[:, 0] - x0) * scale, (line[:, 1] - y0) * scale
                if x.max() > -20 and y.max() > -20 and x.min() < w + 20 and y.min() < h + 20:
                    s = math.sqrt((wide * scale) ** 2 + 0.3)
                    ends = np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]).clip(0, 2) / 2.0
                    render.ribbon(img, x, y, level * wide * scale / s * ends, np.full(len(x), s), np.full(len(x), s), np.zeros(len(x)), 0.0, 0.0)
        q = self.afloat
        soft = np.sqrt(q[:, 3] ** 2 + (0.16 * np.abs(q[:, 2] - focus)) ** 2)
        amp = q[:, {DIC: 6, DAPI: 7, ACTIN: 8}[channel]] * (q[:, 3] / soft) ** 2
        r = 2.0 * soft * scale
        render.bumps(img, (q[:, 0] - x0) * scale, (q[:, 1] - y0) * scale, r, r, np.ones(len(q)), np.zeros(len(q)), amp, np.full(len(q), 3.0))

    def on_camera(self, shape: tuple[int, int]) -> np.ndarray:
        """Dust and shading that stay put when the stage moves."""
        out = self.shade + self.optics
        return out if shape == out.shape else cv2.resize(out, shape[::-1], interpolation=cv2.INTER_LINEAR)
