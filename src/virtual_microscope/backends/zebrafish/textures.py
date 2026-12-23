"""Tileable noise and small painting primitives shared by the zebrafish anatomy and optics.

Everything organic in the larva (cell borders, muscle fibres, granular yolk, pigment
edges) is built from a handful of periodic tiles that are looked up with bilinear
interpolation, so painting and rendering stay cheap and free of visible repeats
(callers combine lookups at unrelated scales and offsets).
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from numba import njit

N = 512  # tile edge (power of two, so wrapping is a bit mask)
_MASK = N - 1


def _periodic_blur(img: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Gaussian blur with wrap-around borders, normalised to zero mean, unit variance."""
    pad = int(min(N, 4 * max(sx, sy) + 2))
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_WRAP)
    big = cv2.GaussianBlur(big, (0, 0), sigmaX=sx, sigmaY=sy)
    out = big[pad:pad + N, pad:pad + N]
    return ((out - out.mean()) / out.std()).astype(np.float32)


@njit(cache=True, nogil=True, error_model="numpy")
def _worley(jx, jy, rnd, edge, cell, near):
    """Periodic jittered-grid Voronoi tile: border distance, per-cell value, centre distance."""
    g = jx.shape[0]
    size = N / g
    for iy in range(N):
        for ix in range(N):
            gx = int(ix / size)
            gy = int(iy / size)
            f1 = 1e9
            f2 = 1e9
            val = 0.0
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    cx = (gx + ox) % g
                    cy = (gy + oy) % g
                    dx = (gx + ox + jx[cy, cx]) * size - ix
                    dy = (gy + oy + jy[cy, cx]) * size - iy
                    d = np.sqrt(dx * dx + dy * dy)
                    if d < f1:
                        f2 = f1
                        f1 = d
                        val = rnd[cy, cx]
                    elif d < f2:
                        f2 = d
            edge[iy, ix] = (f2 - f1) / size
            near[iy, ix] = f1 / size
            cell[iy, ix] = val


@lru_cache(maxsize=1)
def tiles() -> dict[str, np.ndarray]:
    """The shared periodic tiles (built once per process, independent of the seed)."""
    rng = np.random.default_rng(90210)
    white = lambda: rng.standard_normal((N, N)).astype(np.float32)
    fine = _periodic_blur(white(), 1.1, 1.1)
    mid = _periodic_blur(white(), 4.0, 4.0)
    cloud = _periodic_blur(white(), 26.0, 26.0) + 0.55 * _periodic_blur(white(), 11.0, 11.0) + 0.3 * mid
    # Muscle fibres: long in x, a few pixels wide in y
    fibre = _periodic_blur(white(), 60.0, 2.2) + 0.45 * _periodic_blur(white(), 26.0, 1.0)
    g = 24
    edge, cell, near = (np.empty((N, N), np.float32) for _ in range(3))
    _worley(rng.uniform(0.06, 0.94, (g, g)), rng.uniform(0.06, 0.94, (g, g)), rng.random((g, g)), edge, cell, near)
    return {
        "fine": fine,
        "mid": mid,
        "cloud": (cloud / cloud.std()).astype(np.float32),
        "fibre": (fibre / fibre.std()).astype(np.float32),
        "edge": edge,
        "cell": cell,
        "near": near,
    }


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def tex(tile, x, y):
    """Bilinear lookup in a periodic tile."""
    fx = np.floor(x)
    fy = np.floor(y)
    ix = int(fx)
    iy = int(fy)
    tx = x - fx
    ty = y - fy
    x0 = ix & _MASK
    x1 = (ix + 1) & _MASK
    y0 = iy & _MASK
    y1 = (iy + 1) & _MASK
    a = tile[y0, x0] * (1.0 - tx) + tile[y0, x1] * tx
    b = tile[y1, x0] * (1.0 - tx) + tile[y1, x1] * tx
    return a * (1.0 - ty) + b * ty


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def sstep(a, b, x):
    """Smoothstep from 0 at ``a`` to 1 at ``b`` (either order)."""
    t = (x - a) / (b - a)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True, error_model="numpy")
def tube_distance(q, along, pts, ox, oy, s):
    """Distance to a polyline, divided by its local radius, into ``q`` (1 = tube wall).

    ``pts`` is (n, 3): x, y, radius in world units. ``along`` receives the arc-length
    fraction of the closest point. Only pixels closer than 1.0 radius are touched.
    Returns the pixel bounding box that was visited.
    """
    h, w = q.shape
    n = pts.shape[0]
    total = 1e-9
    for k in range(n - 1):
        total += np.hypot(pts[k + 1, 0] - pts[k, 0], pts[k + 1, 1] - pts[k, 1])
    bx0, by0, bx1, by1 = w, h, 0, 0
    acc = 0.0
    for k in range(n - 1):
        ax, ay, ar = pts[k, 0], pts[k, 1], pts[k, 2]
        dx, dy, dr = pts[k + 1, 0] - ax, pts[k + 1, 1] - ay, pts[k + 1, 2] - ar
        seg = np.hypot(dx, dy)
        l2 = max(dx * dx + dy * dy, 1e-12)
        rm = max(ar, pts[k + 1, 2]) + 1.0 / s
        x0 = max(0, int((min(ax, ax + dx) - rm - ox) * s))
        x1 = min(w, int((max(ax, ax + dx) + rm - ox) * s) + 2)
        y0 = max(0, int((min(ay, ay + dy) - rm - oy) * s))
        y1 = min(h, int((max(ay, ay + dy) + rm - oy) * s) + 2)
        bx0, by0, bx1, by1 = min(bx0, x0), min(by0, y0), max(bx1, x1), max(by1, y1)
        for iy in range(y0, y1):
            wy = oy + iy / s - ay
            for ix in range(x0, x1):
                wx = ox + ix / s - ax
                t = (wx * dx + wy * dy) / l2
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                ex = wx - t * dx
                ey = wy - t * dy
                d = np.sqrt(ex * ex + ey * ey) / max(ar + t * dr, 1e-3)
                if d < q[iy, ix]:
                    q[iy, ix] = d
                    along[iy, ix] = (acc + t * seg) / total
        acc += seg
    return bx0, by0, bx1, by1


def catmull_rom(pts, per_seg: int = 10, closed: bool = False) -> np.ndarray:
    """Smooth spline through control points of any dimension."""
    p = np.asarray(pts, dtype=np.float64)
    if closed:
        q = np.vstack([p[-1:], p, p[:2]])
        n_seg = len(p)
    else:
        q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
        n_seg = len(p) - 1
    t = np.linspace(0.0, 1.0, per_seg, endpoint=False)[:, None]
    w = (
        -0.5 * t**3 + t**2 - 0.5 * t,
        1.5 * t**3 - 2.5 * t**2 + 1.0,
        -1.5 * t**3 + 2.0 * t**2 + 0.5 * t,
        0.5 * t**3 - 0.5 * t**2,
    )
    seg = [sum(w[k] * q[i + k] for k in range(4)) for i in range(n_seg)]
    if not closed:
        seg.append(p[-1:])
    return np.vstack(seg)
