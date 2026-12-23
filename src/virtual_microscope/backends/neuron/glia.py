"""Astrocyte carpet underneath the neurons.

Protoplasmic astrocytes in a mixed culture are large, extremely flat and hardly visible in
phase contrast: what one sees is a mottled grey layer, pale oval nuclei with a few nucleoli,
granules and thread-like mitochondria around them, bundles of filaments, and here and there
a stretch of cell margin.  Borders are deliberately *not* outlined all the way round.

The sheet itself lies a little below the neurites and is therefore stored as a smooth map;
its organelles are vectors, drawn every frame, and they move.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from .raster import TILE, _tile, noise_tiles

PAD = 24.0              # the map extends beyond the world, so it can be pulled sideways


@njit(cache=True, fastmath=True, nogil=True)
def _sheet(thick, lipo, cell, cx, cy, ca, sa, asp, size, wx, wy, hole, tiles, res):
    """Thickness of the sheet (world px) and distance-to-nucleus weight."""
    H, W = thick.shape
    n = cx.shape[0]
    for y in range(H):
        for x in range(W):
            px = (x + 0.5) / res - PAD
            py = (y + 0.5) / res - PAD
            qx, qy = px + wx[y, x], py + wy[y, x]
            d1 = d2 = 1e9
            k = 0
            for i in range(n):
                dx, dy = qx - cx[i], qy - cy[i]
                u, v = (dx * ca[i] + dy * sa[i]) / asp[i], (dy * ca[i] - dx * sa[i]) * asp[i]
                d = math.sqrt(u * u + v * v) / size[i]
                if d < d1:
                    d2 = d1
                    d1, k = d, i
                elif d < d2:
                    d2 = d
            e = 0.5 * (d2 - d1) * 58.0                       # distance to the border
            # Filaments run along the cell and bend with it
            u = (px * ca[k] + py * sa[k]) * 0.13 + k * 31.0
            v = (py * ca[k] - px * sa[k]) * 1.25 + 1.15 * wx[y, x] - 0.5 * wy[y, x]
            fib = _tile(tiles, 1.0, 0.0, u, v)
            patch = _tile(tiles, 0.0, 1.0, px * 0.16 + 50.0, py * 0.16)
            mott = 0.75 * _tile(tiles, 0.7, 0.7, px * 0.9, py * 0.9 + 77.0) + 0.65 * _tile(tiles, 0.7, -0.7, py * 2.3, px * 2.3)
            body = math.exp(-(d1 / 0.42) ** 2)
            t = 0.42 + 1.25 * body + 0.10 * patch + (0.10 + 0.10 * body) * mott
            t += 0.12 * fib * min(1.0, max(0.0, 0.55 + 0.6 * patch)) * (1.0 - 0.6 * body)
            # Ragged margin: a step over the neighbour's lamella, only partly in evidence
            vis = min(1.0, max(0.15, 0.62 + 0.70 * patch))
            t += vis * (0.52 * math.exp(-0.5 * (e / 1.0) ** 2) - 0.36 * math.exp(-0.5 * ((e - 3.4) / 1.7) ** 2))
            if hole[y, x] < 0.0:                             # bare glass
                h = -hole[y, x]
                f = max(0.0, 1.0 - h / 9.0)
                t = t * f * f * (3.0 - 2.0 * f) + 0.10 * math.exp(-0.5 * ((h - 6.0) / 1.2) ** 2)
                body *= f
            thick[y, x] = max(0.0, t)
            lipo[y, x] = body
            cell[y, x] = k


class AstrocyteCarpet:
    """Static relief plus the moving organelles of the glial layer."""

    def __init__(self, size: float, seed: int):
        rng = np.random.default_rng(seed + 7103)
        self.size = size
        self.res = 2.0 if size <= 640 else 1.4
        n = max(6, int(round(17 * (size / 512.0) ** 2)))
        ext = size + 2 * PAD
        # Loose blue-noise layout
        pts: list = []
        for _ in range(n):
            c = rng.uniform(-PAD, size + PAD, (14, 2))
            if pts:
                d = np.min(np.hypot(c[:, None, 0] - np.array(pts)[None, :, 0],
                                    c[:, None, 1] - np.array(pts)[None, :, 1]), axis=1)
                c = c[[int(np.argmax(d * rng.uniform(0.7, 1.0, len(c))))]]
            pts.append(tuple(c[0]))
        p = np.array(pts)
        ang = rng.uniform(0, math.pi, n)
        asp = np.sqrt(rng.uniform(1.0, 2.0, n))
        rel = rng.uniform(0.8, 1.25, n)
        m = int(round(ext * self.res))

        def field(cell_px: float, amp: float) -> np.ndarray:
            g = max(4, int(ext / cell_px))
            return cv2.resize(rng.normal(0.0, amp, (g, g)).astype(np.float32), (m, m), interpolation=cv2.INTER_CUBIC)

        wx = field(44.0, 13.0) + field(15.0, 3.2) + field(5.0, 0.7)
        wy = field(44.0, 13.0) + field(15.0, 3.2) + field(5.0, 0.7)
        # Holes in the sheet, tens of micrometres wide, with a curled margin
        h = field(120.0, 1.0) + field(40.0, 0.25)
        # Cells retract unevenly: bays and pointed tongues at every scale
        ragged = field(26.0, 3.4) + field(11.0, 2.6) + field(4.5, 1.1)
        hole = (h - np.quantile(h, 0.07)) * 34.0 + ragged + 1.2 * np.abs(ragged)
        tiles = noise_tiles(seed + 41, 1.5)
        thick = np.zeros((m, m), np.float32)
        lipo = np.zeros((m, m), np.float32)
        cell = np.zeros((m, m), np.int32)
        spacing = ext / math.sqrt(n)
        _sheet(thick, lipo, cell, p[:, 0], p[:, 1], np.cos(ang), np.sin(ang), asp, rel * spacing,
               wx, wy, hole.astype(np.float32), tiles, self.res)
        self._nuclei(rng, thick, p, ang, hole)
        self.relief = cv2.GaussianBlur(thick, (0, 0), 0.33 * self.res)
        self.autofluor = cv2.GaussianBlur(lipo, (0, 0), 2.0 * self.res)
        self._organelles(rng, spacing)

    def _nuclei(self, rng, thick, p, ang, hole) -> None:
        """Flat, pale nuclei; outline slightly irregular, a few compact nucleoli."""
        m = thick.shape[0]
        self.nuclei = []
        for i, (x, y) in enumerate(p):
            ix, iy = int((x + PAD) * self.res), int((y + PAD) * self.res)
            if not (0 <= ix < m and 0 <= iy < m) or hole[iy, ix] < 6.0:
                continue
            a = rng.uniform(8.5, 12.0)
            b = a * rng.uniform(0.62, 0.86)
            th = ang[i] + rng.normal(0.0, 0.3)
            self.nuclei.append((x, y, a, b, th))
            w = int((a + 4) * self.res)
            x0, x1, y0, y1 = max(0, ix - w), min(m, ix + w), max(0, iy - w), min(m, iy + w)
            gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            dx, dy = (gx + 0.5) / self.res - PAD - x, (gy + 0.5) / self.res - PAD - y
            u, v = dx * math.cos(th) + dy * math.sin(th), dy * math.cos(th) - dx * math.sin(th)
            f = np.arctan2(v, u)
            ph = rng.uniform(0, 6.28, 2)
            wob = 1.0 + 0.045 * np.cos(2 * f + ph[0]) + 0.035 * np.cos(3 * f + ph[1])
            q = np.sqrt((u / a) ** 2 + (v / b) ** 2) / wob
            inside = np.clip((1.0 - q) * 5.0, 0.0, 1.0)
            add = -0.42 * inside + 0.55 * np.exp(-0.5 * ((q - 1.0) * b / 0.75) ** 2)
            for _ in range(int(rng.integers(2, 5))):
                e, g = rng.uniform(0.1, 0.62), rng.uniform(0, 6.28)
                nx, ny = e * a * math.cos(g), e * b * math.sin(g)
                s = rng.uniform(0.75, 1.35)
                add = add + rng.uniform(0.7, 1.3) * np.exp(-0.5 * ((u - nx) ** 2 + 1.4 * (v - ny) ** 2) / s**2)
            thick[y0:y1, x0:x1] += add.astype(np.float32)
        self.nuclei = np.array(self.nuclei).reshape(-1, 5)

    def _organelles(self, rng, spacing) -> None:
        """Thread-like mitochondria (short chains) and granules, denser around the nucleus."""
        mx, my, c0, gx, gy = [], [], [], [], []
        n = 0
        for x, y, a, b, th in self.nuclei:
            for _ in range(int(rng.integers(55, 95))):
                f = rng.uniform(0, 2 * math.pi)
                d = b * 1.05 + abs(rng.normal(0.0, 0.26)) * spacing
                px, py = x + d * math.cos(f), y + d * math.sin(f)
                if self._sheet_at(px, py) < 0.35:
                    continue
                k = int(rng.integers(5, 13))
                h = 0.5 * f + 0.5 * th + rng.normal(0.0, 0.5) + (math.pi if rng.random() < 0.5 else 0.0)
                bend = rng.normal(0.0, 0.10)
                xs, ys = [px], [py]
                for _ in range(k - 1):
                    h += bend + rng.normal(0.0, 0.16)
                    xs.append(xs[-1] + 1.9 * math.cos(h))
                    ys.append(ys[-1] + 1.9 * math.sin(h))
                mx += xs
                my += ys
                c0.append(n)
                n += k
            for _ in range(int(rng.integers(18, 42))):
                f, d = rng.uniform(0, 2 * math.pi), b * 1.1 + abs(rng.normal(0.0, 0.17)) * spacing
                gx.append(x + d * math.cos(f))
                gy.append(y + d * math.sin(f))
        self.mx, self.my = np.array(mx), np.array(my)
        self.m0 = np.array(c0, np.int64)
        self.m1 = np.append(self.m0[1:], n).astype(np.int64)[: len(c0)]
        self.gx, self.gy = np.array(gx), np.array(gy)
        self.gr = 0.42 * np.exp(rng.normal(0.0, 0.28, len(gx)))
        # Pointed ends
        pos = np.arange(len(self.mx))
        self.mr = np.zeros(len(self.mx))
        for a, b in zip(self.m0, self.m1):
            q = np.minimum(pos[a:b] - a, b - 1 - pos[a:b])
            self.mr[a:b] = 0.27 * np.minimum(1.0, 0.35 + 0.35 * q) * rng.uniform(0.8, 1.25)
        k = len(self.mx)
        chain = np.repeat(np.arange(len(c0)), self.m1 - self.m0) if len(c0) else np.zeros(0, int)
        self._mph = rng.uniform(0, 2 * math.pi, (4, len(c0)))[:, chain] if k else np.zeros((4, 0))
        self._mpos = (np.arange(k) - self.m0[chain]) if k else np.zeros(0)
        self._gph = rng.uniform(0, 2 * math.pi, (4, len(gx)))
        self._gw = rng.uniform(0.18, 0.5, (2, len(gx)))

    def _sheet_at(self, x: float, y: float) -> float:
        m = self.relief.shape[0]
        i, j = int((x + PAD) * self.res), int((y + PAD) * self.res)
        return float(self.relief[j, i]) if 0 <= i < m and 0 <= j < m else 0.0

    def mitochondria(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Node positions at time ``t``: the threads drift to and fro and undulate."""
        p, u = self._mph, self._mpos
        x = self.mx + 1.1 * np.sin(0.13 * t + p[0]) + 0.45 * np.sin(0.41 * t + 0.8 * u + p[2])
        y = self.my + 1.1 * np.sin(0.11 * t + p[1]) + 0.45 * np.sin(0.37 * t + 0.8 * u + p[3])
        return x, y

    def granules(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p, w = self._gph, self._gw
        x = self.gx + 1.3 * np.sin(w[0] * t + p[0]) + 0.35 * np.sin(2.7 * w[1] * t + p[2])
        y = self.gy + 1.3 * np.sin(w[1] * t + p[1]) + 0.35 * np.sin(2.3 * w[0] * t + p[3])
        return x, y


__all__ = ["AstrocyteCarpet", "PAD", "TILE"]
