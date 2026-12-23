"""Image formation: from nodes, outlines and nuclei to what the camera sees.

Tubules are painted by moving a ball along the drawn curve and depositing the light its volume emits.
A tubule therefore looks like a filled cylinder, its ends are round, a ball of matrix is a ball, a
stretched tubule is thin *and* dim, and brightness changes continuously whatever the topology does.
Every ball is blurred according to its own distance from the focal plane.

All lengths are world px (6 px are about 1 um) unless a name ends in ``_v`` (viewport px).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.image_utils import fast_blur

from .cells import CELL, F_H, F_NUC, PAD, Cells, fill, smooth_noise
from .network import (C, CALIBER, CELLID, DROPLET, FADE, KIND, MITO, NK, P, PB, R, SIZE, TEX, X, Y, Z,
                      Network, tangent)

FOCUS = 4.0             # height of the focal plane when the stage says 0: the flat periphery is sharp
UM = 6.0                # px per um
PSF = 0.50              # sigma of the in-focus image of a point
SPREAD = 0.52           # growth of the blur radius per px of defocus
TILE = 256


class View:
    """The rectangle of the world that is being imaged."""

    __slots__ = ("x0", "y0", "s", "h", "w")

    def __init__(self, x0, y0, s, h, w):
        self.x0, self.y0, self.s, self.h, self.w = float(x0), float(y0), float(s), int(h), int(w)

    @property
    def key(self):
        return round(self.x0, 2), round(self.y0, 2), round(self.s, 4), self.h, self.w

    def from_grid(self, grid: np.ndarray) -> np.ndarray:
        """Coarse field of :class:`.cells.Cells` resampled to viewport pixels."""
        a = 1.0 / (self.s * CELL)
        m = np.array([[a, 0, (self.x0 + 0.5 / self.s + PAD) / CELL - 0.5], [0, a, (self.y0 + 0.5 / self.s + PAD) / CELL - 0.5]])
        flags = (cv2.INTER_CUBIC if self.s >= 1.0 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(grid, m, (self.w, self.h), flags=flags, borderMode=cv2.BORDER_REPLICATE)

    def tile(self, tile: np.ndarray, zoom: float, ox: float, oy: float, ang: float = 0.0, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
        """Periodic texture fixed to the world (or to a frame at ``cx, cy, ang``); ``zoom`` tile px per world px."""
        c, s, a = math.cos(ang) * zoom, math.sin(ang) * zoom, 1.0 / self.s
        wx, wy = self.x0 + 0.5 * a - cx, self.y0 + 0.5 * a - cy
        # Bring the start into the tile, then let the warp wrap around
        bx, by = (c * wx + s * wy + ox) % tile.shape[1], (-s * wx + c * wy + oy) % tile.shape[0]
        m = np.array([[c * a, s * a, bx], [-s * a, c * a, by]])
        return cv2.warpAffine(tile, m, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP)


# ---------------------------------------------------------------------------------------------
# Painting
# ---------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True, fastmath=True)
def _ball(a, b, x, y, rho2, soft, wa, wb):
    """Deposit a ball: ``wa`` (and ``wb``) at its centre, falling to 0 at radius sqrt(rho2)."""
    h, w = a.shape
    rho = math.sqrt(rho2)
    u0, u1 = max(int(math.ceil(x - rho)), 0), min(int(math.floor(x + rho)), w - 1)
    v0, v1 = max(int(math.ceil(y - rho)), 0), min(int(math.floor(y + rho)), h - 1)
    if u1 < u0 or v1 < v0:
        return
    inv, hard, smooth = 1.0 / rho2, 1.0 - soft, 1.5 * soft
    for v in range(v0, v1 + 1):
        dy = (v - y) * (v - y) * inv
        for u in range(u0, u1 + 1):
            q = 1.0 - dy - (u - x) * (u - x) * inv
            if q > 0.0:
                # Smooth at the rim as well as at the centre: no object has a cut edge
                q *= q * (3.0 - 2.0 * q) * (hard + smooth * q)
                a[v, u] += wa * q
                b[v, u] += wb * q


@njit(cache=True, nogil=True, fastmath=True)
def paint_tubules(a, b, f, g, nb, ew, n, x0, y0, s, focus, spread, section, wide, power, dim, level):
    """Emission of all mitochondria: ``a`` for the matrix dye, ``b`` for the potential dye.

    ``wide`` enlarges the radius (optical path image), ``power`` is the exponent that relates potential to
    accumulated dye, ``dim`` scales it with the global potential, ``level`` lifts the texture contrast.
    """
    h, w = a.shape
    for i in range(n):
        if g[i, KIND] != MITO:
            continue
        px, py = f[i, X], f[i, Y]
        reach = 14.0 + spread * abs(f[i, Z] - focus)
        if not (x0 - reach < px < x0 + w / s + reach and y0 - reach < py < y0 + h / s + reach):
            continue
        pot_i = max(f[i, P], 0.0) ** power * dim
        fat = f[i, R] / CALIBER - 1.2
        # A swollen piece of one or two nodes reads as a single body, not as a chain of balls
        blob = fat > 0.05 and g[i, SIZE] < 3
        cap = 1.0
        for k in range(3):
            j = nb[i, k]
            if j < 0 or blob:
                continue
            open_ = ew[i, k]
            cap -= 0.5 * open_
            if j < i:
                continue
            # The drawn curve is a cubic B-spline whose control points are the nodes: it is
            # smooth across every node, so no bend of the chain shows up as a kink.
            tx, ty = tangent(f, nb, ew, i, j)
            sx, sy = tangent(f, nb, ew, j, i)
            dx, dy = f[j, X] - px, f[j, Y] - py
            length = math.sqrt(dx * dx + dy * dy)
            r_lo = max(min(f[i, R], f[j, R]), 0.35)
            m = min(max(int(math.ceil(length / (0.42 * math.sqrt(r_lo * r_lo + (0.45 / s) ** 2)))), 2), 48)
            ds = length / m
            pinch = max(0.62 * 0.5 * (f[i, PB] + f[j, PB]), 0.85 * (1.0 - open_))
            sharp = 1.0 + 3.0 * abs(f[i, NK] - f[j, NK])
            pot_j = max(f[j, P], 0.0) ** power * dim
            phase = f[i, TEX] + f[j, TEX]
            fade = min(f[i, FADE], f[j, FADE]) * level
            # Virtual control points before i and after j (a tip mirrors itself, so a tip stays put)
            ax_, ay_ = dx - 2.0 * tx, dy - 2.0 * ty
            bx_, by_ = -2.0 * sx, -2.0 * sy
            tex_i, tex_d = f[i, TEX], f[j, TEX] - f[i, TEX]
            for q in range(m):
                t = (q + 0.5) / m
                t2, t3 = t * t, t * t * t
                c0 = (1.0 - t) * (1.0 - t) * (1.0 - t)
                c2 = 3.0 * t2 + 3.0 * t - 3.0 * t3 + 1.0
                x = px + (c0 * ax_ + c2 * dx + t3 * bx_) * 0.16666667
                y = py + (c0 * ay_ + c2 * dy + t3 * by_) * 0.16666667
                e = t ** sharp if f[j, NK] > f[i, NK] else 1.0 - (1.0 - t) ** sharp
                bell = 4.0 * t * (1.0 - t)
                # The phase runs along the tubule, so caliber and matrix density swell and thin
                # over a micron or two: no tubule has one width or one brightness
                ph = tex_i + tex_d * t
                r = ((f[i, R] + (f[j, R] - f[i, R]) * e) * (1.0 - pinch * bell * bell)
                     * (1.0 + 0.17 * math.sin(3.0 * ph + 0.7)))
                # Cristae are far below the diffraction limit; all that is left of them is a ripple
                grain = (1.0 + 0.24 * math.sin(2.1 * ph) + 0.12 * math.sin(5.1 * ph + 2.0)
                         + fade * (0.55 + 0.45 * bell)
                         * (0.22 * math.sin(phase + 9.0 * t) + 0.16 * math.sin(1.7 * phase - 17.0 * t)))
                dz = f[i, Z] + (f[j, Z] - f[i, Z]) * t - focus
                blur = spread * dz
                rho2 = (r * wide) ** 2 + blur * blur + (0.35 / s) ** 2
                soft = min(1.0, blur * blur / (r * r + 0.05))
                amp = open_ * grain * 2.0 * r * r * ds / rho2 / (1.0 + (dz / section) ** 2)
                _ball(a, b, (x - x0) * s - 0.5, (y - y0) * s - 0.5, rho2 * s * s, soft,
                      amp * (f[i, C] + (f[j, C] - f[i, C]) * t), amp * (pot_i + (pot_j - pot_i) * t))
        if cap > 0.0:
            r, zc, cx, cy = f[i, R], f[i, Z], px, py
            if blob:
                # The pair is one body: both halves share a centre, so they share one lumen
                jj = -1
                for k in range(3):
                    if nb[i, k] >= 0:
                        jj = nb[i, k]
                if jj >= 0:
                    if jj < i:
                        continue
                    dxb, dyb = f[jj, X] - px, f[jj, Y] - py
                    cx, cy = px + 0.5 * dxb, py + 0.5 * dyb
                    zc = 0.5 * (zc + f[jj, Z])
                    r = 0.5 * (r + f[jj, R]) + 0.30 * math.sqrt(dxb * dxb + dyb * dyb)
                    pot_i = 0.5 * (pot_i + max(f[jj, P], 0.0) ** power * dim)
            dz = zc - focus
            blur = spread * dz
            rho2 = (r * wide) ** 2 + blur * blur + (0.35 / s) ** 2
            soft = min(1.0, blur * blur / (r * r + 0.05))
            amp = cap * 2.6667 * r * r * r / rho2 / (1.0 + (dz / section) ** 2)
            u, v = (cx - x0) * s - 0.5, (cy - y0) * s - 0.5
            if fat > 0.05 and g[i, SIZE] < 5:
                # Only some of them clear their matrix out into a true ring; the rest are
                # merely dented, so the swollen population is never a row of identical discs
                ph = f[i, TEX]
                ring = 0.26 + 0.74 * max(math.sin(2.7 * ph + 1.3), 0.0) ** 0.55
                swell = min(fat, 1.0)
                hollow = ((0.34 + 0.26 * ring) * r * wide) ** 2 + blur * blur + (0.35 / s) ** 2
                wl = -(0.10 + 0.72 * ring) * swell * amp
                bud = (0.52 * r * wide) ** 2 + blur * blur + (0.35 / s) ** 2
                wb = 0.26 * swell * amp
                # Whatever leaves the middle lights up the rim: the blob keeps its signal
                k = amp - (wl * hollow + wb * bud) / rho2
                _ball(a, b, u, v, rho2 * s * s, soft, k * f[i, C], k * pot_i)
                _ball(a, b, u + 0.46 * r * math.cos(ph) * s, v + 0.46 * r * math.sin(ph) * s,
                      bud * s * s, soft, wb * f[i, C], wb * pot_i)
                _ball(a, b, u - 0.10 * r * math.cos(ph) * s, v - 0.10 * r * math.sin(ph) * s,
                      hollow * s * s, soft, wl * f[i, C], wl * pot_i)
            else:
                _ball(a, b, u, v, rho2 * s * s, soft, amp * f[i, C], amp * pot_i)


@njit(cache=True, nogil=True, fastmath=True)
def paint_vesicles(dark, bright, f, g, n, x0, y0, s, focus, spread):
    """Optical path of vesicles (``dark``) and of refractile lipid droplets (``bright``)."""
    h, w = dark.shape
    for i in range(n):
        if g[i, KIND] <= MITO:
            continue
        px, py, r = f[i, X], f[i, Y], f[i, R]
        if not (x0 - 12 < px < x0 + w / s + 12 and y0 - 12 < py < y0 + h / s + 12):
            continue
        blur = 0.6 * spread * (f[i, Z] - focus)
        rho2 = 1.2 * r * r + blur * blur + (0.35 / s) ** 2
        amp = r * r * r / rho2 * f[i, C]
        u, v = (px - x0) * s - 0.5, (py - y0) * s - 0.5
        if g[i, KIND] == DROPLET:
            _ball(bright, dark, u, v, rho2 * s * s, min(1.0, blur * blur / (r * r)), amp, 0.0)
        else:
            _ball(dark, bright, u, v, rho2 * s * s, min(1.0, blur * blur / (r * r)), amp, 0.0)


@njit(cache=True, nogil=True, fastmath=True)
def paint_spots(img, spots, x0, y0, s):
    """Round soft spots ``(x, y, radius, strength)``."""
    for q in range(len(spots)):
        r2 = spots[q, 2] ** 2 + (0.45 / s) ** 2
        amp = spots[q, 3] * spots[q, 2] ** 2 / r2
        _ball(img, img, (spots[q, 0] - x0) * s - 0.5, (spots[q, 1] - y0) * s - 0.5, r2 * s * s, 0.5, amp, 0.0)


class Painter:
    """Turns the state of the culture into photon fields and optical path maps."""

    def __init__(self, cells: Cells, net: Network, seed: int):
        self.cells, self.net = cells, net
        rng = np.random.default_rng([seed, 37])
        self.fine, self.mid = smooth_noise(TILE, 1.3, rng), smooth_noise(TILE, 3.6, rng)
        # One combined chromatin tile; every nucleus reads it at its own offset and angle
        self.chrom = (0.15 * self.mid + 0.10 * self.fine + 0.10 * smooth_noise(TILE, 13.0, rng)).astype(np.float32)
        self.offsets = rng.uniform(0, TILE, (len(cells.bodies), 4))
        self.nucleoli = [self._nucleoli(b, rng) for b in cells.bodies]
        self._debris(cells, rng)
        self._grid_cache: tuple | None = None

    @staticmethod
    def _nucleoli(body, rng) -> np.ndarray:
        """Each nucleolus is a cluster of merged lobes: (u, v, radius, height, wander phase, group)."""
        out, placed = [], []
        for q in range(int(rng.choice([1, 2, 2, 3, 3, 4]))):
            for _ in range(30):
                u, v = rng.uniform(-0.60, 0.60), rng.uniform(-0.55, 0.55)
                if all((u - a) ** 2 + (v - b) ** 2 > 0.16 for a, b in placed):
                    break
            placed.append((u, v))
            size, z = rng.uniform(3.0, 6.2), rng.uniform(5.0, 20.0)
            for _ in range(int(rng.integers(2, 5))):
                a, d = rng.uniform(0, 6.28), rng.uniform(0.2, 0.8) * size
                out.append((u * body.nuc_a + d * math.cos(a), v * body.nuc_b + d * math.sin(a),
                            size * rng.uniform(0.55, 0.95), z, rng.uniform(0, 6.28), q))
        return np.array(out)

    def _debris(self, cells, rng) -> None:
        """Specks on the glass and shed membrane; a few of them take up dye."""
        n = max(4, int(cells.size ** 2 / 24000))
        xy = rng.uniform(0, cells.size, (n, 2))
        self.specks = np.column_stack([xy, np.clip(rng.lognormal(0.0, 0.5, n), 0.5, 3.4), rng.uniform(0.25, 1.0, n)])
        self.glow = self.specks[rng.random(n) < 0.35] * (1, 1, 1.1, 1.0)

    # -- shared parts --------------------------------------------------------------------------

    def grids(self, v: View) -> tuple[np.ndarray, np.ndarray]:
        """Cell height and the height that is free of nucleus, in viewport pixels (cached)."""
        key = (v.key, self.cells.grid_version)
        if self._grid_cache is None or self._grid_cache[0] != key:
            f = self.cells.fields
            pair = np.stack([f[..., F_H].sum(0),
                             np.clip(f[..., F_H] * (1.0 - 0.82 * f[..., F_NUC]), 0.0, 26.0).sum(0)], axis=-1)
            got = v.from_grid(pair)
            self._grid_cache = (key, got[..., 0].copy(), got[..., 1].copy())
        return self._grid_cache[1], self._grid_cache[2]

    def _bodies(self, v: View) -> np.ndarray:
        """Number of cells above every pixel, with exact anti-aliased edges."""
        total = np.zeros((v.h, v.w), np.float32)
        for b in self.cells.bodies:
            if b.outline is None or not self._visible(b.outline, v):
                continue
            m = np.zeros((v.h, v.w), np.uint8)
            fill(m, b.outline, v.x0, v.y0, v.s)
            cv2.accumulate(m, total)
        total *= np.float32(1.0 / 255.0)
        return total

    @staticmethod
    def _visible(poly, v: View, margin=4.0) -> bool:
        lo, hi = poly.min(0) - margin, poly.max(0) + margin
        return hi[0] > v.x0 and hi[1] > v.y0 and lo[0] < v.x0 + v.w / v.s and lo[1] < v.y0 + v.h / v.s

    def _nuclei(self, v: View):
        """Every nucleus in sight, as a mask over the rectangle it occupies.

        Yields ``(index, body, y0, x0, sub_view, mask)``; drawing a nucleus costs its own area
        rather than the whole field, which matters at low magnification where seven are in view.
        """
        for k, b in enumerate(self.cells.bodies):
            if not self._visible(b.nucleus, v):
                continue
            margin = 7.0 * v.s + 4.0
            lo = (b.nucleus.min(0) - (v.x0, v.y0)) * v.s - margin
            hi = (b.nucleus.max(0) - (v.x0, v.y0)) * v.s + margin
            x0, y0 = int(max(lo[0], 0)), int(max(lo[1], 0))
            x1, y1 = int(min(math.ceil(hi[0]), v.w)), int(min(math.ceil(hi[1]), v.h))
            if x1 <= x0 or y1 <= y0:
                continue
            sub = View(v.x0 + x0 / v.s, v.y0 + y0 / v.s, v.s, y1 - y0, x1 - x0)
            m = np.zeros((sub.h, sub.w), np.uint8)
            fill(m, b.nucleus, sub.x0, sub.y0, sub.s)
            yield k, b, y0, x0, sub, m.astype(np.float32) * np.float32(1.0 / 255.0)

    def _lobes(self, k, b, focus) -> np.ndarray:
        """Nucleolar lobes in world coordinates, drifting a little within the nucleus."""
        q, (cx, cy, a) = self.nucleoli[k], b.nuc_pose
        t = float(self.net.clock[0])
        u = q[:, 0] + 0.7 * np.sin(0.021 * t + q[:, 4])
        w = q[:, 1] + 0.7 * np.sin(0.017 * t + 2.3 * q[:, 4])
        r = np.hypot(q[:, 2], 0.16 * np.abs(q[:, 3] - 11.0 - focus))
        return np.column_stack([cx + u * math.cos(a) - w * math.sin(a),
                                cy + u * math.sin(a) + w * math.cos(a), r, (q[:, 2] / r) ** 2])

    # -- fluorescence --------------------------------------------------------------------------

    def mitochondria(self, v: View, focus_um: float, leak: float, optics: dict) -> tuple[np.ndarray, np.ndarray]:
        """Photon fields of the matrix dye (MitoTracker Green) and of TMRM."""
        net, focus = self.net, FOCUS + focus_um * UM
        a, b = np.zeros((v.h, v.w), np.float32), np.zeros((v.h, v.w), np.float32)
        paint_tubules(a, b, net.f, net.g, net.nb, net.ew, net.n, v.x0, v.y0, v.s, focus,
                      SPREAD * optics["spread"], optics["section"], 1.0, 1.7, 1.0, 1.0)
        # Dye that never made it into a mitochondrion stays in the cytosol: thicker cell, more of it
        t = float(net.clock[0])
        free = fast_blur(self.grids(v)[1], 2.2 * v.s)
        cytosol = free * (1.0 + 0.30 * v.tile(self.mid, 0.75, 0.17 * t, -0.13 * t))
        glow = np.zeros((v.h, v.w), np.float32)
        paint_spots(glow, self.glow, v.x0, v.y0, v.s)
        # ``leak`` is how much TMRM is in the cytosol compared with a resting cell: a depolarized
        # mitochondrion lets its dye go, it glows briefly in the cytosol, then leaves the cell
        out = []
        for img, cyto, spark in ((a, 0.042, 1.3), (b, 0.030 * leak, 0.6)):
            sharp = fast_blur(img, optics["psf"])
            haze = 0.55 * fast_blur(img, 5.0 * v.s) + fast_blur(img, 17.0 * v.s)
            out.append(sharp + optics["haze"] * haze + cyto * (0.5 + 3.0 * optics["haze"]) * cytosol + spark * glow)
        return out[0], out[1]

    def dapi(self, v: View, focus_um: float) -> np.ndarray:
        """Chromatin of every nucleus, with its dark nucleoli and a soft rim."""
        out = np.zeros((v.h, v.w), np.float32)
        focus = focus_um * UM
        soft = max(0.9, 0.10 * abs(focus)) * v.s
        for k, b, y0, x0, sub, m in self._nuclei(v):
            cx, cy, ang = b.nuc_pose
            o = self.offsets[k]
            dome = np.clip(fast_blur(m, 5.0 * v.s) * 1.9 - 0.62, 0.0, 1.0)
            tex = sub.tile(self.chrom, 1.1, o[0], o[1], ang, cx, cy) / (1.0 + 0.10 * abs(focus))
            hole = np.zeros((sub.h, sub.w), np.float32)
            paint_spots(hole, self._lobes(k, b, focus) * (1, 1, 1.15, 0.8), sub.x0, sub.y0, sub.s)
            out[y0:y0 + sub.h, x0:x0 + sub.w] += (
                fast_blur(m, soft) * (0.42 + 0.58 * np.sqrt(dome)) * np.maximum(1.0 + tex, 0.3)
                * (1.0 - 0.62 * np.minimum(hole, 1.0)) * (0.92 + 0.16 * math.sin(o[0])))
        return out + 0.07 * fast_blur(out, 15.0 * v.s)

    # -- transmitted light ---------------------------------------------------------------------

    def optical_path(self, v: View, focus_um: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Optical path, absorption and scatter of everything in the field."""
        net, focus = self.net, FOCUS + focus_um * UM
        t = float(net.clock[0])
        shape = (v.h, v.w)
        body = self._bodies(v)
        height = self.grids(v)[0]
        opd = 0.045 * fast_blur(body, 0.35 * v.s) + 0.0150 * height
        # Cytoplasm: endoplasmic reticulum and fine granules, stirred all the time
        thick = 0.35 + 0.65 * np.minimum(height / 16.0, 1.0)
        grain = (v.tile(self.fine, 0.9, 0.35 * t, 0.11 * t) + 0.8 * v.tile(self.mid, 0.8, -0.24 * t, 0.27 * t)
                 + 0.40 * v.tile(self.fine, 2.2, -0.13 * t, -0.31 * t))
        inside = np.minimum(body, 1.0)
        nuc = np.zeros(shape, np.float32)
        lobes = np.zeros(shape, np.float32)
        for k, b, y0, x0, sub, m in self._nuclei(v):
            dome = np.clip(fast_blur(m, 5.0 * v.s) * 1.9 - 0.62, 0.0, 1.0)
            nuc[y0:y0 + sub.h, x0:x0 + sub.w] += fast_blur(m, 0.7 * v.s) * (0.45 + 0.55 * np.sqrt(dome))
            paint_spots(lobes[y0:y0 + sub.h, x0:x0 + sub.w], self._lobes(k, b, focus - FOCUS), sub.x0, sub.y0, sub.s)
        opd += (0.009 + 0.020 * thick) * grain * inside * (1.0 - 0.75 * np.minimum(nuc, 1.0))
        opd += 0.060 * nuc + 0.17 * np.minimum(lobes, 1.2)
        mito, spare = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        paint_tubules(mito, spare, net.f, net.g, net.nb, net.ew, net.n, v.x0, v.y0, v.s, focus, 0.30, 1e3, 1.05, 1.0, 0.0, 0.5)
        dark, bright = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        paint_vesicles(dark, bright, net.f, net.g, net.n, v.x0, v.y0, v.s, focus, 0.35)
        specks = np.zeros(shape, np.float32)
        paint_spots(specks, self.specks, v.x0, v.y0, v.s)
        opd += 0.018 * mito + 0.16 * dark - 0.30 * bright + 0.22 * specks
        absorb = 0.008 * mito + 0.10 * dark + 0.10 * specks
        scatter = 0.022 * mito + 0.25 * dark + 0.5 * bright + 0.4 * specks
        return opd, absorb, scatter
