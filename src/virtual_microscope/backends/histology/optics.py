"""From stain density to a camera picture: colour of the dyes, focus, dirt on slide and optics, lamp and sensor."""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit

from .noise import BLOB, rnd, smp, sstep

# Optical density per unit of dye in the camera's R, G, B channels.
HE_I0 = np.array([246.0, 243.0, 245.0], dtype=np.float32)       # empty glass, camera white balanced on it
HE_VEC_H = np.array([0.600, 0.720, 0.350], dtype=np.float32)    # hematoxylin: blue-violet
HE_VEC_E = np.array([0.130, 0.860, 0.460], dtype=np.float32)    # eosin: rose
HE_VEC_R = np.array([0.170, 0.500, 0.620], dtype=np.float32)    # haemoglobin, eosinophil granules: brick red

_EXP_MAX = 6.0
_EXP_N = 6144
_EXP = np.exp(-np.arange(_EXP_N, dtype=np.float32) * (_EXP_MAX / _EXP_N)).astype(np.float32)


@njit(cache=True, nogil=True, fastmath=True)
def add_blend(out, near, far, w):
    """``out += near + (far - near) * w`` for pictures ``(h, w, 3)`` and a weight map ``(h, w)``."""
    n, m = w.shape
    for y in range(n):
        for x in range(m):
            for k in range(3):
                out[y, x, k] += near[y, x, k] + (far[y, x, k] - near[y, x, k]) * w[y, x]


def shifted(img: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """Picture moved left and up by a fraction (0 .. 1) of a pixel, cubic interpolation."""
    if max(fx, fy) < 0.01:
        return img
    k = []
    for t in (fx, fy):
        a = -0.75
        u = 1.0 - t
        w = [((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a, ((a + 2) * t - (a + 3)) * t * t + 1,
             ((a + 2) * u - (a + 3)) * u * u + 1]
        k.append(np.float32([*w, 1.0 - sum(w)]))
    return cv2.sepFilter2D(img, -1, k[0], k[1], anchor=(1, 1), borderType=cv2.BORDER_REPLICATE)


@njit(cache=True, nogil=True, fastmath=True)
def develop(od, grey, vec, i0, flat, lut, out):
    """Beer-Lambert: ``od (h, w, 3 dyes)`` with ``vec (3 dyes, rgb)`` to 8-bit RGB, times the flat field.

    grey: ``(h, w)`` colourless density of dirt and bubbles, the same in every channel.
    """
    h, w = od.shape[0], od.shape[1]
    s = lut.shape[0] / 6.0
    top = lut.shape[0] - 1
    for y in range(h):
        for x in range(w):
            a, b, c, g = od[y, x, 0], od[y, x, 1], od[y, x, 2], grey[y, x]
            for k in range(3):
                t = int((a * vec[0, k] + b * vec[1, k] + c * vec[2, k] + g) * s)
                t = 0 if t < 0 else (top if t > top else t)
                v = i0[k] * lut[t] * flat[y, x, k] + 0.5
                out[y, x, k] = 255 if v > 255.0 else int(v)


def stain_matrix(rng: np.random.Generator) -> np.ndarray:
    """Dye vectors ``(3 dyes, rgb)`` of one staining batch: no two runs of the stainer look exactly alike."""
    h = HE_VEC_H + rng.normal(0, 1, 3).astype(np.float32) * np.float32([0.022, 0.012, 0.022])
    e = HE_VEC_E + rng.normal(0, 1, 3).astype(np.float32) * np.float32([0.018, 0.020, 0.030])
    m = np.stack([h * np.float32(rng.uniform(0.95, 1.10)), e * np.float32(rng.uniform(0.92, 1.10)), HE_VEC_R])
    return m.astype(np.float32)


def flat_field(h: int, w: int, seed: int) -> np.ndarray:
    """Lamp and optics, fixed to the camera: a slightly off-centre glow and blurred dust in the light path."""
    rng = np.random.default_rng(seed + 9091)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = min(h, w) / 512.0
    cx, cy = w * (0.5 + rng.uniform(-0.05, 0.05)), h * (0.5 + rng.uniform(-0.05, 0.05))
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.25 * (h * h + w * w))
    f = 1.012 - 0.085 * r2 - 0.030 * r2 * r2
    for _ in range(5):
        # a speck far from the image plane shows up as a faint ring or disc
        r = s * rng.uniform(7, 20)
        d = np.hypot(xx - rng.uniform(0, w), yy - rng.uniform(0, h))
        a = rng.uniform(0.008, 0.020)
        f -= a * np.clip((r - d) / (0.22 * r) + 0.5, 0, 1) - 0.7 * a * np.exp(-((d - 1.06 * r) / (0.13 * r)) ** 2)
    tint = np.float32([1.0, 1.0, 1.0])[None, None] - r2[..., None] * np.float32([0.0, 0.006, 0.016])
    return (f[..., None] * tint).astype(np.float32)


def noise_tiles(h: int, w: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sensor noise split in a positive and a negative 8-bit part (colour camera: channels only partly alike)."""
    n = rng.normal(0.0, 1.0, (2 * h, 2 * w, 3)).astype(np.float32)
    n = 0.72 * n + 0.62 * cv2.GaussianBlur(n, (0, 0), 0.8) / 0.36          # demosaicing correlates neighbours
    n = 1.05 * n + 0.65 * rng.normal(0.0, 1.0, (2 * h, 2 * w, 1)).astype(np.float32)
    return np.clip(np.round(n), 0, 255).astype(np.uint8), np.clip(np.round(-n), 0, 255).astype(np.uint8)


@njit(cache=True, nogil=True, fastmath=True)
def surface_height(x, y, tex):
    """How far the section stands off the glass (um): it is never perfectly flat; 0 at the parking position."""
    f = 16.0 / 520.0
    a = 0.55 * smp(tex, BLOB, x * f + 13, y * f + 57) + 0.22 * smp(tex, BLOB, x * 4 * f, y * 4 * f)
    b = 0.55 * smp(tex, BLOB, 13.0, 57.0) + 0.22 * smp(tex, BLOB, 0.0, 0.0)
    return a - b


@njit(cache=True, nogil=True, fastmath=True)
def draw_dirt(od, grey, x0, y0, q, focus, spread, seed, tex):
    """Add specks that lie on or in the preparation: they move with the stage and have their own focus.

    od: ``(h, w, 3)`` stain density of the view with corner (x0, y0) and pixel size q um; grey: colourless density.
    focus: height of the focal plane (um); spread: blur radius (um) per um of defocus.
    Returns the number of specks drawn.
    """
    h, w = od.shape[0], od.shape[1]
    S = 310.0
    n = 0
    for j in range(int(np.floor((y0 - 60) / S)), int(np.floor((y0 + h * q + 60) / S)) + 1):
        for i in range(int(np.floor((x0 - 60) / S)), int(np.floor((x0 + w * q + 60) / S)) + 1):
            for k in range(3):
                if rnd(i, j, seed + 40 + 10 * k) > (0.75, 0.55, 0.30)[k]:
                    continue
                r1, r2 = rnd(i, j, seed + 41 + 10 * k), rnd(i, j, seed + 42 + 10 * k)
                r3, r4 = rnd(i, j, seed + 43 + 10 * k), rnd(i, j, seed + 44 + 10 * k)
                cx, cy = (i + r1) * S, (j + r2) * S
                # 0: stain precipitate on the section; 1: dust under the cover slip; 2: lint on top of it
                r = (1.3 + 2.2 * r3 * r3, 2.5 + 5.0 * r3 * r3, 1.1 + 0.8 * r3)[k]
                z = (2.6, 5.0 + 5.0 * r4, 13.0 + 6.0 * r4)[k]
                half = r if k < 2 else 26.0 + 34.0 * r4
                s = 0.25 + spread * abs(focus - z)
                R = half * 1.4 + 2.2 * s + 2
                i0, i1 = max(0, int((cx - R - x0) / q)), min(w, int((cx + R - x0) / q) + 1)
                j0, j1 = max(0, int((cy - R - y0) / q)), min(h, int((cy + R - y0) / q) + 1)
                if i0 >= i1 or j0 >= j1:
                    continue
                n += 1
                c, sn = np.cos(6.28 * r4), np.sin(6.28 * r4)
                fw = 16.0 / (2.4 * r)
                for jj in range(j0, j1):
                    dy = y0 + (jj + 0.5) * q - cy
                    for ii in range(i0, i1):
                        dx = x0 + (ii + 0.5) * q - cx
                        if k < 2:
                            wob = smp(tex, BLOB, dx * fw + 400 * r1, dy * fw + 400 * r2)
                            d = np.sqrt(dx * dx + dy * dy) * (1.0 + 0.30 * wob * r / (r + s)) - r
                        else:
                            p, t = dx * c + dy * sn, -dx * sn + dy * c
                            t += 0.010 * (r3 - 0.3) * p * p + 2.0 * np.sin(p * 0.09 + 6 * r1)
                            e = abs(p) - half
                            e = 0.0 if e < 0 else e
                            d = np.sqrt(t * t + e * e) - r
                        a = 1.0 - sstep(-s, s, d)
                        rim = np.exp(-((d + 0.2 * r) / (0.35 * r + 0.8 * s)) ** 2)
                        # light lost is conserved while the speck blurs out
                        g = (r / (r + s)) ** (2 if k < 2 else 1)
                        if k == 0:
                            od[jj, ii, 0] += 1.5 * a * g
                            od[jj, ii, 1] += 0.35 * a * g
                        elif k == 1:
                            grey[jj, ii] += (0.10 * a + 0.38 * rim) * g
                        else:
                            grey[jj, ii] += (0.03 * a + 0.17 * rim) * g
    return n


@njit(cache=True, nogil=True, fastmath=True)
def draw_bubble(grey, x0, y0, q, bx, by, br, focus, tex):
    """Air bubble trapped in the mounting medium: a lens with a thick dark rim and a bright, dry-looking middle."""
    h, w = grey.shape
    for j in range(h):
        dy = y0 + (j + 0.5) * q - by
        if abs(dy) > br * 1.3:
            continue
        for i in range(w):
            dx = x0 + (i + 0.5) * q - bx
            if abs(dx) > br * 1.3:
                continue
            d = np.sqrt(dx * dx + dy * dy) + 3.5 * smp(tex, BLOB, dx * 0.10 + 5, dy * 0.10) - br
            if d > 14.0:
                continue
            e = 5.0 + 0.4 * abs(focus)
            rim = np.exp(-((d + 7.0) / e) ** 2) + 0.30 * np.exp(-((d + 21.0) / (0.8 * e)) ** 2)
            glow = np.exp(-((d - 3.5) / 3.0) ** 2) - 0.6 * np.exp(-((d + 14.0) / 3.0) ** 2) * -1.0
            grey[j, i] += 1.5 * rim - 0.04 * glow
