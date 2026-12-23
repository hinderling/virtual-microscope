"""Draws the pond as the camera sees it: one state, every contrast.

The scene is projected cell by cell.  Every visible somatic cell, blastomere and grain becomes a row
``x, y, height above focus, axis, size, amplitude, variant`` (:func:`place_cells`), and the rows
are stamped with the through-focus sprites of :mod:`optics`.  What is not a cell is added on top: the
glassy outline of the matrix, the flagella, and in the pherophorin channel the walls of the
matrix compartments.

* transmitted light: everything adds in ``log(I/I0)``;
* chlorophyll: chloroplasts, gonidia, embryos and the green part of the debris;
* pherophorin: compartment walls (bubble-like, touching their neighbours halfway and leaving
  gaps at the corners), the boundary zone and the envelopes of the gonidia;
* optical path / absorption maps for the condensers of the modular rig.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.volvox import pond as life
from virtual_microscope.backends.volvox.lattice import inversion_profile
from virtual_microscope.backends.volvox.optics import (
    CELL_RADIUS, LEVELS, OBJECTIVES, _blend, collapse, get_bank, new_accumulators, stamp_cells,
)

GEL = life.GEL
YOUNG_GONIDIA = 1.6             # gonidia of juveniles are small but densely packed with chloroplast
HALO = 0.23                     # log(I/I0) of the brightest possible halo
N_SIL = 256                     # angular samples of an outline
WALL_SIGMA = np.array([0.0, 1.1, 2.2, 4.4, 8.8, 17.6, 40.0], np.float32)   # blur bins, viewport px


# -- Surface of a spheroid ------------------------------------------------------------------


@njit(cache=True, nogil=True, fastmath=True)
def _surface(ux, uy, uz, R, harm, frame, holes, dents, out):
    """World offset from the centre of the surface point with body direction u."""
    for k in range(len(holes)):
        hx, hy, hz, rad = holes[k, 0], holes[k, 1], holes[k, 2], holes[k, 3]
        c = ux * hx + uy * hy + uz * hz
        if c < 0.0 or rad <= 0.0:
            continue
        # cells are pushed aside around an opening
        s = np.sqrt(max(1.0 - c * c, 1e-12))
        th = np.arctan2(s, c)
        a = min(rad / R, 1.2)
        t2 = np.sqrt(th * th + a * a * np.exp(-((th / (2.6 * a)) ** 2)))
        g, f = np.sin(t2) / s, np.cos(t2) - np.sin(t2) * c / s
        ux, uy, uz = g * ux + f * hx, g * uy + f * hy, g * uz + f * hz
    x2, y2, z2 = ux * ux, uy * uy, uz * uz
    r = 1.0 + harm[0] * ux * uy * 1.7 + harm[1] * uy * uz * 1.7 + harm[2] * (1.5 * z2 - 0.5) + harm[3] * ux * uz * 1.7
    r += harm[4] * (x2 - y2) + harm[5] * uz * (2.5 * z2 - 1.5) + harm[6] * ux * (5 * z2 - 1) + harm[7] * uy * (5 * z2 - 1)
    r += 2.0 * harm[8] * uz * (x2 - y2) + 4.0 * harm[9] * ux * uy * uz + harm[10] * ux * (x2 - 3 * y2) + harm[11] * uy * (3 * x2 - y2)
    r *= R
    wx = r * (frame[0, 0] * ux + frame[0, 1] * uy + frame[0, 2] * uz)
    wy = r * (frame[1, 0] * ux + frame[1, 1] * uy + frame[1, 2] * uz)
    wz = r * (frame[2, 0] * ux + frame[2, 1] * uy + frame[2, 2] * uz)
    for k in range(len(dents)):
        # flattened where a neighbour presses, with a slight bulge around the facet
        nx, ny, nz, depth = dents[k, 0], dents[k, 1], dents[k, 2], dents[k, 3]
        s = wx * nx + wy * ny + wz * nz
        over = s - (R - depth)
        width = 0.6 + 0.45 * depth
        cut = width * np.log1p(np.exp(min(over / width, 30.0)))
        cut = (cut - width * np.log1p(np.exp(-(R - depth) / width))) * (1.0 - np.exp(-depth / 0.5))
        g = 0.35 * depth / R
        wx, wy, wz = wx + g * (wx - s * nx) - cut * nx, wy + g * (wy - s * ny) - cut * ny, wz + g * (wz - s * nz) - cut * nz
    out[0], out[1], out[2] = wx, wy, wz


@njit(cache=True, nogil=True, fastmath=True)
def place_cells(rows, n0, u, size, tone, depth, tilt, scatter, R, harm, frame, holes, dents,
                cx, cy, cz, scale, csize, amp, loose, thin, vw, vh, margin):
    """Append the somatic cells of one spheroid to ``rows``; returns the new row count.

    ``cx, cy`` is the centre in viewport pixels, ``cz`` its height above focus (um); ``loose``
    (um) lets the cells of a dissolving spheroid drift apart.  Where neighbouring cells blur into each
    other, ``thin`` -> 1 lets every fourth cell stand in for its neighbours (far out of focus).
    """
    p = np.empty(3)
    for i in range(len(u)):
        share = 1.0 + 3.0 * thin if i % 4 == 0 else 1.0 - thin
        if share < 0.004:
            continue
        _surface(u[i, 0], u[i, 1], u[i, 2], R, harm, frame, holes, dents, p)
        g = 1.0 + depth[i] * csize / R
        x = cx + (p[0] * g + loose * scatter[i, 0]) * scale
        y = cy + (p[1] * g + loose * scatter[i, 1]) * scale
        if x < -margin or y < -margin or x > vw + margin or y > vh + margin:
            continue
        a0, a1, a2 = u[i, 0] + tilt[i, 0], u[i, 1] + tilt[i, 1], u[i, 2] + tilt[i, 2]
        s = 1.0 / np.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
        rows[n0, 0], rows[n0, 1] = x, y
        rows[n0, 2] = cz + p[2] * g + loose * (scatter[i, 2] - 0.8)
        for k in range(3):
            rows[n0, 3 + k] = s * (frame[k, 0] * a0 + frame[k, 1] * a1 + frame[k, 2] * a2)
        rows[n0, 6] = csize * size[i]
        rows[n0, 7] = amp * tone[i] * share
        rows[n0, 8] = i
        n0 += 1
    return n0


@njit(cache=True, nogil=True, fastmath=True)
def silhouette(R, harm, frame, dents, gel, out):
    """Outline radius (um) of a spheroid in the image plane for equally spaced angles."""
    n = len(out)
    p = np.empty(3)
    none = np.zeros((0, 4))
    for i in range(n):
        a = 2 * np.pi * i / n
        c, s = np.cos(a), np.sin(a)
        _surface(c * frame[0, 0] + s * frame[1, 0], c * frame[0, 1] + s * frame[1, 1],
                 c * frame[0, 2] + s * frame[1, 2], R + gel, harm, frame, none, dents, p)
        out[i] = np.sqrt(p[0] ** 2 + p[1] ** 2)


@njit(cache=True, nogil=True, fastmath=True)
def draw_outline(buf, cx, cy, scale, sil, dz, gain, spread, gap, mode):
    """Edge of the clear matrix.

    mode 0 (transmitted light): the jelly is only slightly denser than water, so its edge is a faint
    refraction line that splits into a bright and a dark fringe out of focus, and it dims the interior
    by a few percent.  mode 1 (fluorescence): a thin glowing shell, brightest where the line of
    sight grazes it.  ``gap`` (N_SIL) fades the line where a daughter is breaking through.
    """
    h, w = buf.shape
    n = len(sil)
    rmax = sil.max() * scale
    sig = np.sqrt((0.55 * scale) ** 2 + 0.6 + (spread * dz * scale) ** 2)     # px
    pad = 5.0 * sig + 2.0
    x0, x1 = max(0, int(cx - rmax - pad)), min(w, int(cx + rmax + pad) + 2)
    y0, y1 = max(0, int(cy - rmax - pad)), min(h, int(cy + rmax + pad) + 2)
    r_in = sil.min() * scale - pad
    flip = np.tanh(dz / 9.0)
    mean = sil.mean() * scale
    for j in range(y0, y1):
        dy = j - cy
        for i in range(x0, x1):
            dx = i - cx
            r2 = dx * dx + dy * dy
            if r2 >= (rmax + pad) ** 2:
                continue
            r = np.sqrt(r2)
            inner = r < r_in or r_in < 0 and r < 0.2 * rmax
            if inner:
                q = r / mean
                chord = np.sqrt(max(1.0 - q * q, 0.0))
                buf[j, i] += gain * ((-0.016 - 0.020 * chord) if mode == 0 else 0.42 / max(chord, 0.16))
                continue
            a = np.arctan2(dy, dx) / (2 * np.pi) * n
            if a < 0:
                a += n
            k = int(a)
            f = a - k
            k0, k1 = k % n, (k + 1) % n
            edge = (sil[k0] + f * (sil[k1] - sil[k0])) * scale
            fade = gap[k0] + f * (gap[k1] - gap[k0])
            d = (r - edge) / sig
            q = min(r / edge, 1.0)
            chord = np.sqrt(max(1.0 - q * q, 0.0))
            inside = 1.0 / (1.0 + np.exp(min(max(2.5 * d, -40.0), 40.0)))
            if mode == 0:
                g0 = np.exp(-0.5 * d * d)
                g1 = np.exp(-0.5 * (d - 1.7) ** 2)
                g2 = np.exp(-0.5 * (d + 1.7) ** 2)
                line = -(0.13 - 0.04 * abs(flip)) * g0 + (0.060 + 0.06 * flip) * g1 + (0.035 - 0.06 * flip) * g2
                line *= np.sqrt(1.3 * scale / max(sig, 1.3 * scale))
                buf[j, i] += gain * (fade * line - inside * (0.016 + 0.020 * chord))
            else:
                # shell of finite thickness, softened by the blur
                graze = np.sqrt(max(sig, 0.8 * scale) / edge)
                buf[j, i] += gain * inside * fade * 0.42 / np.sqrt(chord * chord + 1.1 * graze * graze)


@njit(cache=True, nogil=True, fastmath=True)
def _splat(buf, x, y, a):
    h, w = buf.shape
    if x <= -1 or y <= -1 or x >= w or y >= h:
        return
    i, j = int(np.floor(x)), int(np.floor(y))
    f, g = x - i, y - j
    if i < 0 or j < 0 or i >= w - 1 or j >= h - 1:        # partly outside: keep what falls into the image
        for dj, wj in ((0, 1 - g), (1, g)):
            for di, wi in ((0, 1 - f), (1, f)):
                if 0 <= i + di < w and 0 <= j + dj < h:
                    buf[j + dj, i + di] += a * wi * wj
        return
    buf[j, i] += a * (1 - f) * (1 - g)
    buf[j, i + 1] += a * f * (1 - g)
    buf[j + 1, i] += a * (1 - f) * g
    buf[j + 1, i + 1] += a * f * g


@njit(cache=True, nogil=True, fastmath=True)
def draw_flagella(buf, rows, n0, n1, scale, phase, reach_z, amp, body_axis):
    """Two flagella per cell for the cells seen from the side near the focal plane.

    They beat far too fast for the camera, so every flagellum is a faint fan: the exposure adds up
    neighbouring phases of the stroke.  A slow wave of the beat phase (metachronal wave) runs from
    the front of the spheroid to its rear.
    """
    for m in range(n0, n1):
        nx, ny, nz = rows[m, 3], rows[m, 4], rows[m, 5]
        s = np.sqrt(nx * nx + ny * ny)
        dz = rows[m, 2]
        vis = (1.0 - min(1.0, (dz / reach_z) ** 2)) * min(1.0, max(0.0, (s - 0.72) / 0.2)) * rows[m, 7] * amp
        if vis <= 0.02:
            continue
        nx, ny = nx / s, ny / s
        # the power stroke sweeps towards the rear
        tx, ty = -ny, nx
        back = -(tx * body_axis[0] + ty * body_axis[1])
        lat = nx * body_axis[0] + ny * body_axis[1] + nz * body_axis[2]
        length = 13.0 * rows[m, 6] ** 0.5 * scale
        x0 = rows[m, 0] + nx * 2.9 * rows[m, 6] * scale
        y0 = rows[m, 1] + ny * 2.9 * rows[m, 6] * scale
        n = max(10, int(length * 1.1))
        ds = length / n
        for side in range(2):
            for sub in range(4):
                ph = phase - 5.5 * lat + 0.5 * side + 0.38 * sub + 0.35 * np.sin(12.9898 * rows[m, 8])
                lean = 0.25 * back + 0.75 * np.cos(ph)
                curl = 0.9 * np.sin(ph) * back
                x, y = x0 + (side - 0.5) * tx * 1.2 * scale, y0 + (side - 0.5) * ty * 1.2 * scale
                for k in range(n):
                    a = lean * min(1.0, 2.5 * k / n) + curl * (k / n) ** 1.5
                    c, q = np.cos(a), np.sin(a)
                    x += ds * (c * nx + q * tx)
                    y += ds * (c * ny + q * ty)
                    _splat(buf, x, y, 0.25 * vis * ds * (1.0 - 0.45 * k / n))


@njit(cache=True, nogil=True, fastmath=True)
def draw_walls(b0, b1, b2, b3, b4, b5, b6, u, start, corner, vertices, tone, R, harm, frame, holes, dents, cx, cy, cz,
               scale, spread, wall, bubble, dash, amp, loose, thin, grain, scatter, vw, vh):
    """Matrix compartments: each cell sits in its own closed, rounded chamber.

    The chamber outline is the quadratic B-spline of the Voronoi polygon.  It touches the outlines of
    the neighbours in the middle of every edge and leaves small gaps at the corners, as the PhII:YFP
    walls of an expanding spheroid do.  ``bubble`` < 1 pulls it back towards the polygon.
    Points ``grain`` px apart are collected in buffers by the amount of defocus; ``thin`` as in
    :func:`place_cells`.
    """
    nv = len(vertices)
    P = np.empty((nv, 3), np.float32)
    p = np.empty(3)
    for i in range(nv):
        _surface(vertices[i, 0], vertices[i, 1], vertices[i, 2], R, harm, frame, holes, dents, p)
        P[i, 0], P[i, 1], P[i, 2] = p[0], p[1], p[2]
    nb = len(WALL_SIGMA)
    for i in range(len(u)):
        m = start[i + 1] - start[i]
        if m < 3:
            continue
        q0 = P[corner[start[i]]]
        x, y = cx + q0[0] * scale, cy + q0[1] * scale
        lim = 24.0 * scale
        if x < -lim or y < -lim or x > vw + lim or y > vh + lim:
            continue
        lx, ly, lz = loose * scatter[i, 0], loose * scatter[i, 1], loose * scatter[i, 2]
        share = 1.0 + 3.0 * thin if i % 4 == 0 else 1.0 - thin
        if share < 0.004:
            continue
        a = amp * share * (0.62 + 0.38 * tone[i])
        for k in range(len(holes)):                      # torn away where a daughter broke through
            c = u[i, 0] * holes[k, 0] + u[i, 1] * holes[k, 1] + u[i, 2] * holes[k, 2]
            wide = 1.2 * holes[k, 3] / R + 1e-4
            a *= 1.0 - np.exp(-2.0 * (1.0 - c) / (wide * wide))
        for e in range(m):
            v0 = P[corner[start[i] + e]]
            v1 = P[corner[start[i] + (e + 1) % m]]
            v2 = P[corner[start[i] + (e + 2) % m]]
            ex, ey = v2[0] - v0[0], v2[1] - v0[1]
            len_ = 0.5 * np.sqrt(ex * ex + ey * ey + (v2[2] - v0[2]) ** 2)
            z = cz + v1[2] + lz
            sig = min(max(abs(z) * spread * scale * 0.62, 0.0), WALL_SIGMA[nb - 1] * 0.999)
            b = 0
            while b < nb - 2 and sig >= WALL_SIGMA[b + 1]:
                b += 1
            f = _blend((sig - WALL_SIGMA[b]) / (WALL_SIGMA[b + 1] - WALL_SIGMA[b]))
            step = max(grain, min(0.8 * WALL_SIGMA[b] + 0.4, 6.0))
            n = max(1, int(len_ * scale / step + 0.5))
            # the wall is a sheet reaching inwards; seen from the side it becomes a radial line
            side = wall / R * np.sqrt(v1[0] ** 2 + v1[1] ** 2) * scale
            n_deep = 1 + int(side / max(1.2 * grain, 0.8 * WALL_SIGMA[b]))
            w = a * len_ / n / n_deep
            for k in range(n):
                t = (k + 0.5) / n
                c0, c1, c2 = 0.5 * (1 - t) ** 2, 0.5 + t * (1 - t), 0.5 * t * t
                c1b = c1 + (1 - bubble) * (c0 + c2) * 0.8
                k0 = (1.0 - c1b) / max(c0 + c2, 1e-6)
                c0b, c2b = c0 * k0, c2 * k0
                wx = c0b * v0[0] + c1b * v1[0] + c2b * v2[0]
                wy = c0b * v0[1] + c1b * v1[1] + c2b * v2[1]
                # patchy secretion along the wall
                ww = w * (1.0 + dash * np.sin(7.0 * i + 2.3 * e + 5.0 * t))
                for d in range(n_deep):
                    g = 1.0 - wall * (d + 0.5) / n_deep / R
                    x, y = cx + (wx * g + lx) * scale, cy + (wy * g + ly) * scale
                    for ib, wb in ((b, 1.0 - f), (b + 1, f)):
                        if wb < 1e-3:
                            continue
                        if ib == 0:
                            _splat(b0, x, y, ww * wb)
                        elif ib == 1:
                            _splat(b1, x, y, ww * wb)
                        elif ib == 2:
                            _splat(b2, x, y, ww * wb)
                        elif ib == 3:
                            _splat(b3, (x + 0.5) / 2 - 0.5, (y + 0.5) / 2 - 0.5, ww * wb * 0.25)
                        elif ib == 4:
                            _splat(b4, (x + 0.5) / 4 - 0.5, (y + 0.5) / 4 - 0.5, ww * wb / 16)
                        elif ib == 5:
                            _splat(b5, (x + 0.5) / 8 - 0.5, (y + 0.5) / 8 - 0.5, ww * wb / 64)
                        else:
                            _splat(b6, (x + 0.5) / 8 - 0.5, (y + 0.5) / 8 - 0.5, ww * wb / 64)


# -- Scene assembly -------------------------------------------------------------------------


class VolvoxRenderer:
    """Turns a :class:`~pond.Pond` into viewport-sized float images."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed + 777)
        self._rows = np.zeros((4096, 9))
        self._balls = np.zeros((1024, 9))
        # grains on the glass of a gonidium or early embryo: unit positions
        g = rng.normal(size=(3, 44, 3))
        self._granules = g / np.linalg.norm(g, axis=2, keepdims=True) * rng.uniform(0.55, 0.96, (3, 44, 1))
        self._granule_size = rng.uniform(0.18, 0.55, (3, 44))
        self._granule_tone = np.where(rng.random((3, 44)) < 0.4, -0.9, 1.0) * rng.uniform(0.5, 1.2, (3, 44))
        self._sil = np.zeros(N_SIL)
        self._rng = rng
        self._field_cache: dict = {}

    # .. list building ..................................................................

    def _add_balls(self, xyz, radius, amp, view) -> None:
        """Queue homogeneous spheres given in world um."""
        n = len(xyz)
        if self._nb + n > len(self._balls):
            self._balls = np.vstack([self._balls, np.zeros((max(n, len(self._balls)), 9))])
        r = self._balls[self._nb: self._nb + n]
        r[:, 0] = (xyz[:, 0] - view.cx) * view.scale + view.w * 0.5
        r[:, 1] = (xyz[:, 1] - view.cy) * view.scale + view.h * 0.5
        r[:, 2] = xyz[:, 2] - view.focus
        r[:, 6] = np.asarray(radius) / CELL_RADIUS
        r[:, 7] = amp
        self._nb += n

    def _reserve(self, n: int) -> None:
        if self._n + n > len(self._rows):
            self._rows = np.vstack([self._rows, np.zeros((max(n, len(self._rows)), 9))])

    @staticmethod
    def _merged(dz: float, radius: float, spacing: float, spread: float) -> float:
        """0 while single cells can be told apart, 1 once the whole layer blurs into a haze."""
        return life.smooth((abs(dz) - radius) * spread / (radius * spacing) - 1.3)

    def _add_cells(self, s, center, frame, radius, csize, amp, view, dents, loose=0.0, rough=1.0) -> tuple[int, int]:
        """Queue the somatic cells of a spheroid; ``rough`` 0..1 fades in its individual irregularities."""
        t = s.template
        self._reserve(len(t.cells))
        n0 = self._n
        x = (center[0] - view.cx) * view.scale + view.w * 0.5
        y = (center[1] - view.cy) * view.scale + view.h * 0.5
        thin = self._merged(center[2] - view.focus, radius, t.spacing, OBJECTIVES[view.objective][2] / 1.33)
        self._n = place_cells(
            self._rows, n0, t.cells, s.cell_size, s.cell_tone, s.cell_depth * np.float32(rough), s.cell_axis * np.float32(rough),
            s.cell_drift, radius, s.harm * rough, frame, s.holes[:, :4], dents, x, y, center[2] - view.focus, view.scale, csize, amp, loose, thin,
            float(view.w), float(view.h), view.margin)
        return n0, self._n

    @staticmethod
    def _squash(child) -> np.ndarray:
        """Embryos are never perfectly round."""
        return 1.0 + 4.0 * child.harm_rest[[0, 1, 3]]

    def _embryo(self, mother, i, center, frame, radius, amp, free, view, kind) -> None:
        """A gonidium, an embryo in cleavage or an embryo in inversion."""
        phase = mother.age + mother.brood.lag[i]
        child = mother.brood.child[i]
        k = i % 3
        if phase < life.T_CLEAVE or child is None:
            self._add_balls(center[None], [radius], amp * (YOUNG_GONIDIA + (1.0 - YOUNG_GONIDIA) * free), view)
            grain = amp * free * life.smooth(radius / 5.0)
        elif phase < life.T_INVERT:
            t = child.template
            last = len(t.tree_radius) - 1
            x = (phase - life.T_CLEAVE) / (life.T_INVERT - life.T_CLEAVE) * last
            g = min(int(x), last - 1)
            f = life.smooth((x - g) / 0.75)          # a quick division, then a pause
            a, b = t.tree_offset[g + 1], t.tree_offset[g + 2]
            par = t.tree_parent[a:b]
            p = (1 - f) * t.tree_pos[par] + f * t.tree_pos[a:b]
            p = p * [1.0, 1.0, -1.0] * self._squash(child)      # still inside out
            r = radius * ((1 - f) * t.tree_radius[g] + f * t.tree_radius[g + 1])
            share = np.bincount(par - t.tree_offset[g], minlength=t.tree_offset[g + 1] - t.tree_offset[g])[par - t.tree_offset[g]]
            weight = (1 - f) / share + f
            tone = amp * weight
            as_cells = life.smooth((x - 5.2) / 1.6)
            world = center + life.to_world(frame, p * radius)
            if as_cells < 1.0:
                self._add_balls(world, np.full(len(p), r), tone * (1 - as_cells), view)
            if as_cells > 0.0:
                self._free_cells(world, life.to_world(frame, p), np.full(len(p), r / CELL_RADIUS), tone * as_cells * 1.3, view)
            grain = amp * (1.0 - life.smooth(x / 5.0))
        else:
            t = child.template
            tau = (phase - life.T_INVERT) / (life.T_EXPAND - life.T_INVERT) * (len(inversion_profile()) - 1)
            prof = inversion_profile()
            j = min(int(tau), len(prof) - 2)
            curve = prof[j] + (tau - j) * (prof[j + 1] - prof[j])
            u = t.cells
            arc = np.arccos(np.clip(u[:, 2], -1, 1)) / np.pi * (len(curve) - 1)
            r = np.interp(arc, np.arange(len(curve)), curve[:, 0])
            z = np.interp(arc, np.arange(len(curve)), curve[:, 1])
            rho = np.hypot(u[:, 0], u[:, 1]) + 1e-9
            p = np.column_stack([u[:, 0] / rho * r, u[:, 1] / rho * r, z]) * (1.0 - t.tree_radius[-1])
            p *= 1.0 + (self._squash(child) - 1.0) * max(0.0, 1.0 - tau / 24.0)
            size = np.minimum(t.tree_radius[-1] * radius / CELL_RADIUS, child.cell_scale(radius)) * (
                1 + (child.cell_size - 1) * tau / 32)
            tone = amp * 1.3 * (1 + (child.cell_tone - 1) * tau / 32)
            self._free_cells(center + life.to_world(frame, p * radius), life.to_world(frame, u), size, tone, view)
            return
        if grain > 0.02 and kind != "path":
            g = self._granules[k] * radius
            self._add_balls(center + life.to_world(frame, g), self._granule_size[k] * (0.5 + radius / 12.0),
                            0.9 * grain * self._granule_tone[k], view)

    def _free_cells(self, world, axis, size, tone, view) -> None:
        n = len(world)
        self._reserve(n)
        r = self._rows[self._n: self._n + n]
        r[:, 0] = (world[:, 0] - view.cx) * view.scale + view.w * 0.5
        r[:, 1] = (world[:, 1] - view.cy) * view.scale + view.h * 0.5
        r[:, 2] = world[:, 2] - view.focus
        r[:, 3:6] = axis
        r[:, 6], r[:, 7], r[:, 8] = size, tone, np.arange(n)
        self._n += n

    def _scene(self, sim, view, kind: str):
        """Fill the cell and ball lists; yields one record per visible (juvenile or free) spheroid."""
        self._n = self._nb = 0
        self._envelopes = []
        shells = []
        for s in sim.pond.spheroids:
            vis = s.visibility
            if vis <= 0.003:
                continue
            for cx, cy in view.images(s.pos, s.radius + 30.0, sim.pond.period):
                center = np.array([cx, cy, s.pos[2] * view.z_sign])
                frame = view.rotate(s.frame)
                dents = s.contacts.copy()
                if len(dents):
                    dents[:, :3] = view.rotate(dents[:, :3].T).T
                green = 0.12 + 0.88 * s.vitality if kind == "chl" else 0.35 + 0.65 * s.vitality
                loose = 11.0 * s.lysis
                free = s.freedom
                if kind == "chl":
                    green *= 0.85 + 0.15 * free
                rng = self._add_cells(s, center, frame, s.radius, s.cell_scale(), vis * green, view, dents, loose, s.roughness)
                shells.append((s, center, frame, s.radius, vis, dents, rng, loose, free, 0.4 + 0.6 * free))
                if free < 1.0:
                    self._envelopes.append((center, s.radius + 1.4, vis * (1.0 - free)))
                self._brood(s, center, frame, vis, free, view, kind, shells)
        self._dirt(sim.pond, view, kind)
        return shells

    def _brood(self, s, center, frame, vis, free, view, kind, shells) -> None:
        b = s.brood
        if not b.n:
            return
        radii = s.embryo_radius()
        amp = (1.0 if kind != "chl" else 0.85) * vis
        for i in np.flatnonzero(b.inside):
            c = center + life.to_world(frame, b.pos[i])
            r = float(radii[i])
            x = (c[0] - view.cx) * view.scale + view.w * 0.5
            y = (c[1] - view.cy) * view.scale + view.h * 0.5
            lim = r * view.scale + view.margin
            if x < -lim or y < -lim or x > view.w + lim or y > view.h + lim:
                continue
            f = life.compose(frame, b.frame[i])
            phase = s.age + b.lag[i]
            turning = max(0.0, 1.0 - ((phase - 0.5 * (life.T_INVERT + life.T_EXPAND)) / 0.05) ** 2)
            self._envelopes.append((c, r * (1.0 + 0.16 * turning) + 1.4, vis * free))
            if phase < life.T_EXPAND or b.child[i] is None:
                self._embryo(s, i, c, f, r, amp, free, view, kind)
                continue
            child = b.child[i]
            swell = life.smooth((phase - life.T_EXPAND) / 0.06)
            t = child.template
            size = (1 - swell) * min(t.tree_radius[-1] * r / CELL_RADIUS, child.cell_scale(r)) + swell * child.cell_scale(r)
            tone = amp * ((1 - swell) * 1.3 + swell)
            rng = self._add_cells(child, c, f, r * ((1 - swell) * (1.0 - t.tree_radius[-1]) + swell), size, tone, view, np.zeros((0, 4)), rough=1.6 * swell)
            shells.append((child, c, f, r, vis * swell, np.zeros((0, 4)), rng, 0.0, 0.0, 0.4 * life.smooth((phase - 0.70) / 0.15)))
            grown = life.smooth((phase - 0.70) / 0.28)
            if grown > 0.0 and child.brood.n:            # the next generation is already there
                g = child.brood
                q = r / child.radius
                self._add_balls(c + life.to_world(f, g.pos * q), child.embryo_radius() * q * (0.35 + 0.65 * grown),
                                YOUNG_GONIDIA * amp * grown, view)

    def _dirt(self, pond, view, kind: str) -> None:
        xyz = pond.dirt_xyz
        d = xyz[:, :2] - [view.cx, view.cy]
        if pond.period:
            d -= pond.period * np.round(d / pond.period)
        half = 0.5 * view.w / view.scale + 45.0
        near = np.flatnonzero((np.abs(d[:, 0]) < half) & (np.abs(d[:, 1]) < half))
        for i in near:
            what = pond.dirt_kind[i]
            p = np.array([[view.cx + d[i, 0], view.cy + d[i, 1], xyz[i, 2] * view.z_sign]])
            if what == 0:
                if kind != "chl":
                    self._add_balls(p, [pond.dirt_size[i] * CELL_RADIUS * 0.8], pond.dirt_tone[i] * 3.6, view)
            elif what == 1:
                if kind != "chl":
                    self._add_balls(p + np.outer([-0.62, 0, 0.62], pond.dirt_axis[i]), np.full(3, 0.42), pond.dirt_tone[i] * 2.2, view)
            elif what == 2:
                self._free_cells(p, pond.dirt_axis[i:i + 1], pond.dirt_size[i], pond.dirt_tone[i], view)
            else:
                j = i - (len(pond.dirt_kind) - len(pond.flocs))
                pts, rad, tone, green = pond.flocs[j]
                a = pond.dirt_angle[i]
                turn = life.rotation(np.array([0.35 * math.sin(0.7 * a), 0.3 * math.cos(0.9 * a), a]))
                self._add_balls(p + life.to_world(turn, pts), rad, (1.9 * green if kind == "chl" else 2.4 * tone) * pond.dirt_tone[i], view)

    def _stamp(self, view, kind: str) -> list[np.ndarray]:
        acc = new_accumulators(view.h, view.w)
        for rows, n, shape in ((self._rows, self._n, "cell"), (self._balls, self._nb, "ball")):
            if n:
                bank = get_bank(view.objective, shape, kind)
                stamp_cells(*acc, bank.data, bank.meta, bank.pitch, LEVELS, bank.sizes, rows, n)
        return acc

    # .. channels .......................................................................

    def transmitted(self, sim, view) -> np.ndarray:
        """log(I / I0) of the sample in transmitted light."""
        shells = self._scene(sim, view, "light")
        acc = self._stamp(view, "light")
        spread = OBJECTIVES[view.objective][2] / 1.33 * 0.75
        hair = np.zeros((view.h, view.w), np.float32) if view.scale >= 2 else None
        for s, c, frame, r, vis, dents, (n0, n1), loose, free, hairy in shells:
            strength = vis * (0.5 + 0.5 * free) * (1.0 - life.smooth(1.4 * s.lysis))
            strength *= 1.0 - life.smooth(abs(c[2] - view.focus) * spread / (0.35 * r) - 1.0)     # blurred away
            if strength < 0.01:
                continue
            gap = self._gap(s, frame, r)
            silhouette(r, s.outline_harm, frame, dents, 0.8 + (GEL - 0.8) * free, self._sil)
            self._outline(acc, c, view, strength, spread, gap, 0)
            if hair is not None and s.lysis <= 0 and hairy > 0:
                draw_flagella(hair, self._rows, n0, n1, view.scale, sim.pond.beat, 7.0 if view.scale < 4 else 5.0,
                              s.vitality * hairy, frame[:, 2])
        log = collapse(acc)
        if hair is not None:
            log -= cv2.GaussianBlur(hair, (0, 0), 0.55 + 0.13 * view.scale) * (0.16 if view.scale < 4 else 0.20)
        # Light refracted into a halo is limited: overlapping halos do not add up without end
        return np.minimum(log, HALO * (1.0 - np.exp(-np.maximum(log, 0.0) / HALO)))

    def _outline(self, acc, center, view, gain, spread, gap, mode) -> None:
        """Draw the outline in ``self._sil``, blurred ones into a coarser buffer."""
        dz = center[2] - view.focus
        blur = math.hypot(0.55, spread * dz) * view.scale
        k = 0 if blur < 3.5 else 1 if blur < 8.0 else 2
        f = 1 << k
        x, y = (center[0] - view.cx) * view.scale + view.w * 0.5, (center[1] - view.cy) * view.scale + view.h * 0.5
        draw_outline(acc[k], (x + 0.5) / f - 0.5, (y + 0.5) / f - 0.5, view.scale / f, self._sil, dz, gain, spread, gap, mode)

    @staticmethod
    def _gap(s, frame, r) -> np.ndarray:
        """Fade of the outline where the wall is open, per outline angle."""
        gap = np.ones(N_SIL)
        a = np.arange(N_SIL) * 2 * np.pi / N_SIL
        for hx, hy, hz, rad, _ in s.holes:
            d = life.to_world(frame, np.array([hx, hy, hz]))
            c = np.clip(np.cos(a) * d[0] + np.sin(a) * d[1], -1, 1)
            gap *= 1.0 - np.exp(-((np.arccos(c) / max(rad / r, 1e-3)) ** 4))
        return gap

    def chlorophyll(self, sim, view) -> np.ndarray:
        self._scene(sim, view, "chl")
        return collapse(self._stamp(view, "chl"))

    def pherophorin(self, sim, view) -> np.ndarray:
        shells = self._scene(sim, view, "chl")
        h, w = view.h, view.w
        half, quarter, eighth = [(-(-h // f), -(-w // f)) for f in (2, 4, 8)]
        buf = [np.zeros(sh, np.float32) for sh in ((h, w),) * 3 + (half, quarter, eighth, eighth)]
        shell = new_accumulators(h, w)
        spread = OBJECTIVES[view.objective][3]
        lum = (0.5 * view.scale) ** 1.5              # a wall of 1 um covers more pixels at high power
        for s, c, frame, r, vis, dents, _, loose, free, _ in shells:
            t = s.template
            cx, cy = (c[0] - view.cx) * view.scale + w * 0.5, (c[1] - view.cy) * view.scale + h * 0.5
            amp = vis * (0.45 + 0.55 * s.vitality)
            mature = free * life.smooth(s.age / 0.8)
            depth = 1.2 + 0.8 * free + 2.5 * mature
            draw_walls(*buf, t.cells, t.comp_start, t.comp_vertex, t.vertices, s.cell_tone, r + (0.3 + (GEL - 0.3) * free) * 0.6, s.outline_harm,
                       frame, s.holes[:, :4], dents, cx, cy, c[2] - view.focus, view.scale, spread, depth,
                       0.45 + 0.55 * mature, 0.30, lum * amp * (0.20 + 0.55 * free), 0.8 * loose,
                       self._merged(c[2] - view.focus, r, t.spacing, 0.6 * spread), max(0.75, 0.25 * view.scale), s.cell_drift, float(w), float(h))
            silhouette(r, s.outline_harm, frame, dents, 0.6 + (GEL - 0.6) * free, self._sil)
            self._outline(shell, c, view, amp * (0.07 + 0.13 * free) * (1 - life.smooth(1.4 * s.lysis)), 0.6 * spread,
                          self._gap(s, frame, r), 1)
        # every gonidium, embryo and juvenile sits in a glowing envelope of its own
        for c, r, amp in self._envelopes:
            self._sil[:] = r
            self._outline(shell, c, view, 0.07 * amp, 0.6 * spread, np.ones(N_SIL), 1)
        fine = 0.42 * view.scale                     # half width of a wall
        out = collapse(shell)
        for k, b in enumerate(buf):
            f = 1 if k < 3 else (2, 4, 8, 8)[k - 3]
            b = cv2.GaussianBlur(b, (0, 0), float(math.hypot(fine, WALL_SIGMA[k], 0.55)) / f)
            out += cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR) if f > 1 else b
        return out

    def paths(self, sim, view) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(optical path, absorption, scatter) for the rig's condensers."""
        shells = self._scene(sim, view, "path")
        opd = collapse(self._stamp(view, "path"))
        absorb = collapse(self._stamp(view, "chl"))
        spread = OBJECTIVES[view.objective][2] / 1.33
        yy, xx = np.mgrid[:view.h, :view.w].astype(np.float32)
        for s, c, frame, r, vis, dents, _, loose, free, _ in shells:
            cx, cy = (c[0] - view.cx) * view.scale + view.w * 0.5, (c[1] - view.cy) * view.scale + view.h * 0.5
            silhouette(r, s.outline_harm, frame, dents, 0.8 + (GEL - 0.8) * free, self._sil)
            R = self._sil.mean() * view.scale
            pad = 6 + spread * abs(c[2] - view.focus) * view.scale
            x0, x1 = max(0, int(cx - 1.1 * R - pad)), min(view.w, int(cx + 1.1 * R + pad) + 1)
            y0, y1 = max(0, int(cy - 1.1 * R - pad)), min(view.h, int(cy + 1.1 * R + pad) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            dx, dy = xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy
            ang = np.arctan2(dy, dx) / (2 * np.pi) * N_SIL
            edge = np.interp(ang.ravel() % N_SIL, np.arange(N_SIL + 1), np.r_[self._sil, self._sil[0]]).reshape(ang.shape) * view.scale
            q = np.hypot(dx, dy) / edge
            soft = 1.0 / (1.0 + np.exp(np.clip((q - 1.0) * edge / (0.6 * view.scale + 0.3 * pad), -40, 40)))
            jelly = soft * (0.25 + 0.75 * np.sqrt(np.maximum(1.0 - q * q, 0.0)))
            opd[y0:y1, x0:x1] += (vis * (0.2 + 0.1 * free) * jelly).astype(np.float32)
        return opd * 0.60, np.maximum(absorb, 0.0) * 0.9, np.maximum(absorb, 0.0) * 0.09


class View:
    """Where the camera looks: viewport geometry in world um."""

    def __init__(self, cx, cy, scale, h, w, objective, focus, stage_rotation=None):
        self.cx, self.cy, self.scale = float(cx), float(cy), float(scale)
        self.h, self.w, self.objective, self.focus = int(h), int(w), int(objective), float(focus)
        self.z_sign = 1.0
        self._stage = stage_rotation
        self.margin = 14.0 * self.scale + 24.0

    def rotate(self, m: np.ndarray) -> np.ndarray:
        return m if self._stage is None else life.compose(self._stage, m)

    def images(self, pos, reach: float, period: float):
        """Positions of a spheroid (and its periodic copies) that touch the field of view."""
        hx, hy = 0.5 * self.w / self.scale + reach, 0.5 * self.h / self.scale + reach
        x, y = float(pos[0]), float(pos[1])
        if period:
            x -= period * round((x - self.cx) / period)
            y -= period * round((y - self.cy) / period)
        if abs(x - self.cx) < hx and abs(y - self.cy) < hy:
            yield x, y
