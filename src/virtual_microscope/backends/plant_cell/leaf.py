"""Leaf architecture: the cell walls of a two-layered Elodea leaf.

An Elodea leaf blade is only two cells thick.  Each layer is laid out like a
brick wall: long files of cells, cross walls staggered between neighbouring
files.  The layout starts as such a brick pattern and is then relaxed under wall
tension and turgor pressure, so cross walls tug the long walls towards them,
every cell bulges a little into softer neighbours, and no wall stays straight.

Walls are shared: one wall line belongs to both neighbours.  The *lumen* (the
space the living protoplast fills) is that line moved inwards by half the local
wall thickness, with rounded corners, which is why real corners look thicker.

World units are the pixels of the 10x image (about 0.45 um each).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit

# Vertices of every lumen / protoplast contour
N_CONTOUR = 120
# Wall distance maps are only exact inside this band around a wall
SDF_BAND = 16.0


# ── Smooth random functions ──────────────────────────────────────────────────


class SmoothNoise2D:
    """Sum of random plane waves: an endless, infinitely smooth random field."""

    def __init__(self, rng: np.random.Generator, wavelengths: tuple[float, float], n: int = 14):
        lam = np.exp(rng.uniform(np.log(wavelengths[0]), np.log(wavelengths[1]), n))
        ang = rng.uniform(0.0, 2.0 * np.pi, n)
        self._k = 2.0 * np.pi / lam[:, None] * np.column_stack((np.cos(ang), np.sin(ang)))
        self._ph = rng.uniform(0.0, 2.0 * np.pi, n)
        self._amp = (lam / lam.max()) ** 0.8
        self._amp *= np.sqrt(2.0 / np.sum(self._amp ** 2))

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        arg = np.multiply.outer(x, self._k[:, 0]) + np.multiply.outer(y, self._k[:, 1]) + self._ph
        return np.einsum("...k,k->...", np.sin(arg), self._amp)


def smooth_loop(values: np.ndarray, sigma: float) -> np.ndarray:
    """Periodic Gaussian smoothing along axis 0 (``sigma`` in samples)."""
    n = len(values)
    k = np.fft.rfftfreq(n)
    g = np.exp(-2.0 * (np.pi * sigma * k) ** 2)
    spec = np.fft.rfft(values, axis=0)
    return np.fft.irfft(spec * (g if values.ndim == 1 else g[:, None]), n, axis=0)


def resample_loop(pts: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polyline to ``n`` equally spaced vertices."""
    closed = np.vstack((pts, pts[:1]))
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))))
    t = np.arange(n) * (s[-1] / n)
    return np.column_stack((np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])))


def loop_area(p: np.ndarray) -> float:
    """Signed shoelace area."""
    q = np.roll(p, -1, axis=0)
    return float(0.5 * np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def inward_normals(p: np.ndarray) -> np.ndarray:
    """Unit normals pointing into a counter-clockwise (positive area) loop."""
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    return np.column_stack((-t[:, 1], t[:, 0]))


# ── Numba kernels ────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _relax_walls(p, seg, loop_idx, loop_off, area0, dp, anchor, n_iter):
    """Overdamped relaxation of the wall network under tension and turgor.

    ``dp`` is each cell's extra turgor: a cell with more pressure than its
    neighbour bends the shared wall into it.
    """
    n = p.shape[0]
    home = p.copy()
    f = np.zeros_like(p)
    for _ in range(n_iter):
        f[:] = 0.0
        for k in range(seg.shape[0]):
            i, j = seg[k, 0], seg[k, 1]
            dx = p[j, 0] - p[i, 0]
            dy = p[j, 1] - p[i, 1]
            f[i, 0] += dx
            f[i, 1] += dy
            f[j, 0] -= dx
            f[j, 1] -= dy
        for c in range(loop_off.shape[0] - 1):
            a, b = loop_off[c], loop_off[c + 1]
            ar = 0.0
            for k in range(a, b):
                i = loop_idx[k]
                j = loop_idx[k + 1] if k + 1 < b else loop_idx[a]
                ar += p[i, 0] * p[j, 1] - p[j, 0] * p[i, 1]
            ar *= 0.5
            pr = 1.6 * (area0[c] / ar - 1.0) + dp[c]
            for k in range(a, b):
                i = loop_idx[k]
                j = loop_idx[k + 1] if k + 1 < b else loop_idx[a]
                nx = 0.5 * pr * (p[j, 1] - p[i, 1])
                ny = -0.5 * pr * (p[j, 0] - p[i, 0])
                f[i, 0] += nx
                f[i, 1] += ny
                f[j, 0] += nx
                f[j, 1] += ny
        for i in range(n):
            p[i, 0] += 0.18 * (f[i, 0] + anchor * (home[i, 0] - p[i, 0]))
            p[i, 1] += 0.18 * (f[i, 1] + anchor * (home[i, 1] - p[i, 1]))


@njit(cache=True, nogil=True)
def _splat_signed_distance(out, a, b, res, band):
    """Lower ``|out|`` to the distance to segments a->b; positive = left (inside)."""
    h, w = out.shape
    r = band * res
    for k in range(a.shape[0]):
        ax, ay = a[k, 0] * res - 0.5, a[k, 1] * res - 0.5
        bx, by = b[k, 0] * res - 0.5, b[k, 1] * res - 0.5
        x0 = max(0, int(min(ax, bx) - r))
        x1 = min(w - 1, int(max(ax, bx) + r) + 1)
        y0 = max(0, int(min(ay, by) - r))
        y1 = min(h - 1, int(max(ay, by) + r) + 1)
        ex, ey = bx - ax, by - ay
        ll = ex * ex + ey * ey + 1e-12
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x - ax, y - ay
                t = (px * ex + py * ey) / ll
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                dx, dy = px - t * ex, py - t * ey
                d = np.sqrt(dx * dx + dy * dy) / res
                if d < abs(out[y, x]):
                    out[y, x] = d if ex * py - ey * px >= 0.0 else -d


# ── Layer ────────────────────────────────────────────────────────────────────


@dataclass
class LeafLayer:
    """One sheet of cells: geometry only, no living contents."""

    lumen: np.ndarray        # (C, N_CONTOUR, 2) inner wall contours, counter-clockwise
    normal: np.ndarray       # (C, N_CONTOUR, 2) inward unit normals
    corner: np.ndarray       # (C, N_CONTOUR) 0 on flat wall .. 1 in a sharp corner
    area: np.ndarray         # (C,)
    centre: np.ndarray       # (C, 2)
    length: np.ndarray       # (C,) extent along the file
    width: np.ndarray        # (C,) extent across the file
    wall_lines: list         # polylines of the shared middle lamella
    junctions: np.ndarray    # (J, 2) three-way corners
    angle: float             # file direction (rad)

    @property
    def n_cells(self) -> int:
        return len(self.lumen)


def build_layer(
    rng: np.random.Generator,
    world: float,
    angle: float,
    length_range: tuple[float, float],
    width_range: tuple[float, float],
    wall_thickness: float,
    margin: float = 24.0,
) -> LeafLayer:
    """Lay out, relax and round one cell layer covering ``[0, world]^2``."""
    half = 0.72 * world + max(length_range)
    step = 9.0

    # 1. Brick layout in file coordinates (u along the files, v across them)
    v_lines = [-half + rng.uniform(-0.5, 0.5) * width_range[1]]
    drift = rng.uniform(0.0, 2.0 * np.pi)
    while v_lines[-1] < half:
        # Neighbouring files have similar widths: cells narrow towards the midrib
        slow = 0.5 + 0.5 * np.sin(drift + v_lines[-1] / (0.42 * world))
        mix = np.clip(0.55 * slow + 0.45 * rng.random(), 0.0, 1.0)
        v_lines.append(v_lines[-1] + width_range[0] + mix * (width_range[1] - width_range[0]))
    n_files = len(v_lines) - 1

    cuts: list[list[tuple[float, float]]] = []
    prev: list[float] = []
    for _ in range(n_files):
        us = [-half - rng.uniform(0.0, length_range[1])]
        while us[-1] < half:
            for _try in range(12):
                u = us[-1] + rng.uniform(*length_range)
                # Cross walls of adjacent files avoid each other (no four-way corners)
                if not prev or min(abs(u - p) for p in prev) > 0.13 * length_range[0]:
                    break
            us.append(u)
        slant = rng.normal(0.0, 0.10, len(us)) * np.mean(width_range)
        cuts.append([(u - 0.5 * s, u + 0.5 * s) for u, s in zip(us, slant)])
        prev = [c[1] for c in cuts[-1]]

    pts: list[tuple[float, float]] = []
    segs: list[tuple[int, int]] = []

    def add(u: float, v: float) -> int:
        pts.append((u, v))
        return len(pts) - 1

    # Long walls carry the ends of the cross walls of both adjacent files
    line_nodes: list[list[int]] = []
    node_of: dict[tuple[int, int, int], int] = {}
    for k in range(n_files + 1):
        marks = []
        if k < n_files:
            marks += [(c[0], (k, j, 0)) for j, c in enumerate(cuts[k])]
        if k > 0:
            marks += [(c[1], (k - 1, j, 1)) for j, c in enumerate(cuts[k - 1])]
        marks.sort()
        ids: list[int] = []
        last_u = None
        for u, key in marks:
            if last_u is not None:
                m = max(1, int(round((u - last_u) / step)))
                for i in range(1, m):
                    ids.append(add(last_u + (u - last_u) * i / m, v_lines[k]))
            node_of[key] = add(u, v_lines[k])
            ids.append(node_of[key])
            last_u = u
        line_nodes.append(ids)
        segs += list(zip(ids[:-1], ids[1:]))

    cross: dict[tuple[int, int], list[int]] = {}
    for k in range(n_files):
        for j, (ua, ub) in enumerate(cuts[k]):
            i0, i1 = node_of[(k, j, 0)], node_of[(k, j, 1)]
            m = max(2, int(round((v_lines[k + 1] - v_lines[k]) / step)))
            ids = [i0] + [
                add(ua + (ub - ua) * i / m, v_lines[k] + (v_lines[k + 1] - v_lines[k]) * i / m)
                for i in range(1, m)
            ] + [i1]
            cross[(k, j)] = ids
            segs += list(zip(ids[:-1], ids[1:]))

    loops: list[list[int]] = []
    for k in range(n_files):
        lo, hi = line_nodes[k], line_nodes[k + 1]
        pos_lo = {i: n for n, i in enumerate(lo)}
        pos_hi = {i: n for n, i in enumerate(hi)}
        for j in range(len(cuts[k]) - 1):
            a, b = pos_lo[node_of[(k, j, 0)]], pos_lo[node_of[(k, j + 1, 0)]]
            c, d = pos_hi[node_of[(k, j, 1)]], pos_hi[node_of[(k, j + 1, 1)]]
            loops.append(
                lo[a:b] + cross[(k, j + 1)][:-1] + hi[c + 1:d + 1][::-1] + cross[(k, j)][1:][::-1]
            )

    p = np.array(pts, dtype=np.float64)
    seg = np.array(segs, dtype=np.int64)

    # 2. Growth irregularities, then mechanical relaxation
    wob_u, wob_v = SmoothNoise2D(rng, (45.0, 210.0)), SmoothNoise2D(rng, (45.0, 210.0))
    p = p + np.column_stack((3.2 * wob_u(p[:, 0], p[:, 1]), 3.6 * wob_v(p[:, 0], p[:, 1])))
    off = np.concatenate(([0], np.cumsum([len(lp) for lp in loops]))).astype(np.int64)
    idx = np.concatenate([np.array(lp) for lp in loops]).astype(np.int64)
    area0 = np.array([abs(loop_area(p[lp])) for lp in loops]) * rng.uniform(0.95, 1.07, len(loops))
    turgor = rng.normal(0.0, 0.085, len(loops))
    _relax_walls(p, seg, idx, off, area0, turgor, 0.042, 260)

    # 3. The whole blade undulates gently
    lam = (0.6 * world, 1.8 * world)
    big_u, big_v = SmoothNoise2D(rng, lam, 6), SmoothNoise2D(rng, lam, 6)
    p = p + np.column_stack((5.0 * big_u(p[:, 0], p[:, 1]), 0.018 * world * big_v(p[:, 0], p[:, 1])))
    ca, sa = np.cos(angle), np.sin(angle)
    q = np.column_stack((ca * p[:, 0] - sa * p[:, 1], sa * p[:, 0] + ca * p[:, 1])) + 0.5 * world

    # 4. Wall thickness varies between walls and along each wall
    thick = SmoothNoise2D(rng, (28.0, 160.0))
    half_w = 0.31 * wall_thickness * np.clip(1.0 + 0.22 * thick(q[:, 0], q[:, 1]), 0.55, 1.6)
    on_cross = np.zeros(len(q), dtype=bool)
    for ids in cross.values():
        on_cross[ids[1:-1]] = True
    half_w[on_cross] *= 0.82

    lumen, corner, length, width = [], [], [], []
    round_var = SmoothNoise2D(rng, (60.0, 200.0))
    for lp in loops:
        poly = q[lp]
        if poly[:, 0].max() < -margin or poly[:, 0].min() > world + margin:
            continue
        if poly[:, 1].max() < -margin or poly[:, 1].min() > world + margin:
            continue
        if loop_area(poly) < 0.0:
            poly, hw = poly[::-1], half_w[lp][::-1]
        else:
            hw = half_w[lp]
        n_d = 400
        d3 = resample_loop(np.column_stack((poly, hw))[:, :2], n_d)
        s_src = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(np.vstack((poly, poly[:1])), axis=0).T))))
        hw_d = np.interp(np.arange(n_d) * s_src[-1] / n_d, s_src, np.append(hw, hw[0]))
        ds = s_src[-1] / n_d
        inner = d3 + inward_normals(smooth_loop(d3, 1.2 / ds)) * smooth_loop(hw_d, 6.0 / ds)[:, None]
        # Corners are rounded, some more than others
        tight, loose = smooth_loop(inner, 3.2 / ds), smooth_loop(inner, 7.5 / ds)
        w = np.clip(0.5 + 0.55 * round_var(d3[:, 0], d3[:, 1]), 0.0, 1.0)
        w = smooth_loop(w, 20.0 / ds)[:, None]
        cont = resample_loop((1.0 - w) * tight + w * loose, N_CONTOUR)
        lumen.append(cont)
        nrm = inward_normals(cont)
        turn = np.linalg.norm(np.roll(nrm, -2, axis=0) - np.roll(nrm, 2, axis=0), axis=1)
        corner.append(np.clip(smooth_loop(turn, 1.5) / 0.9, 0.0, 1.0))
        loc = np.einsum("ij,jk->ik", cont - cont.mean(axis=0), np.array([[ca, -sa], [sa, ca]]))
        length.append(np.ptp(loc[:, 0]))
        width.append(np.ptp(loc[:, 1]))

    lum = np.stack(lumen)
    lines = [q[ids] for ids in line_nodes] + [q[ids] for ids in cross.values()]
    junc = q[sorted(node_of.values())]
    keep = np.all((junc > -margin) & (junc < world + margin), axis=1)
    return LeafLayer(
        lumen=lum,
        normal=np.stack([inward_normals(c) for c in lum]),
        corner=np.stack(corner),
        area=np.array([loop_area(c) for c in lum]),
        centre=lum.mean(axis=1),
        length=np.array(length),
        width=np.array(width),
        wall_lines=lines,
        junctions=junc[keep],
        angle=float(angle),
    )


def distance_maps(
    layer: LeafLayer, world: float, res: float, pad: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maps of ``[-pad, world + pad]^2`` at ``res`` px/unit: lumen signed distance
    (>0 inside a cell), distance to the middle lamella, and the cell label (0 = wall)."""
    n = int(round((world + 2.0 * pad) * res))
    sdf = np.full((n, n), SDF_BAND, dtype=np.float32)
    dense = np.concatenate([smooth_dense(c, 3) for c in layer.lumen]) + pad
    m = 3 * N_CONTOUR
    nxt = dense.reshape(layer.n_cells, m, 2)
    nxt = np.roll(nxt, -1, axis=1).reshape(-1, 2)
    _splat_signed_distance(sdf, dense, nxt, res, SDF_BAND)
    lam = np.full((n, n), SDF_BAND, dtype=np.float32)
    a = np.concatenate([ln[:-1] for ln in layer.wall_lines]) + pad
    b = np.concatenate([ln[1:] for ln in layer.wall_lines]) + pad
    near = np.all((a > -30.0) & (a < world + 2.0 * pad + 30.0), axis=1)
    _splat_signed_distance(lam, a[near], b[near], res, 0.5 * SDF_BAND)
    label = np.zeros((n, n), dtype=np.int16)
    for c in range(layer.n_cells):
        poly = np.round(((layer.lumen[c] + pad) * res - 0.5) * 16.0).astype(np.int32)
        cv2.fillPoly(label, [poly], c + 1, cv2.LINE_8, 4)
    # Rounds the crease in the middle of thin walls, which would show as beads at 100x
    sdf = cv2.GaussianBlur(sdf, (0, 0), 0.7)
    # Squared, the lamella distance has no crease and can be enlarged smoothly
    return sdf, lam * lam, label


def smooth_dense(p: np.ndarray, k: int) -> np.ndarray:
    """Insert ``k-1`` Catmull-Rom points per edge of closed outlines ``(..., n, 2)``."""
    a, b, c, d = np.roll(p, 1, axis=-2), p, np.roll(p, -1, axis=-2), np.roll(p, -2, axis=-2)
    out = np.empty((*p.shape[:-2], p.shape[-2] * k, 2), dtype=np.float64)
    for i in range(k):
        t = i / k
        out[..., i::k, :] = 0.5 * (
            2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
            + (3.0 * b - a - 3.0 * c + d) * t ** 3
        )
    return out
