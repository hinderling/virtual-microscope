"""Raster kernels: from the state of cells and granules to light in the image plane.

Fluorescence follows from thickness.  A widefield image integrates along z, so the cytosolic
G3BP1 signal at a point is (dissolved concentration) x (cell height - excluded volume), where
nucleus, mitochondria and vesicles exclude the reporter, and a granule adds its projected chord.
The same height field gives the optical path for phase contrast and the slopes at which the
membrane is seen edge-on, so all channels agree by construction.

All kernels draw into a view: top-left corner ``(x0, y0)`` in world px and ``sc`` output px per
world px.  Cells sit on a torus and are drawn once per periodic image that touches the view.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.stress_granule.cells import (
    F_BOW, F_G, F_NODE, F_ON, F_X, F_Y, GRID, MTX, MTY, N_MITO, NANG, NRX, NRY, NX, NY,
    O_AMP, O_ANG, O_CURV, O_SIZE, O_X, O_Y, O_Z, U_A, U_E, U_R, U_X, U_Y, U_Z, WIN, insert_crossing,
)
from virtual_microscope.backends.stress_granule.granules import (
    G_C2, G_ON, G_R, G_X, G_Y, G_Z,
)

GFP, MEMBRANE, PHASE = 0, 1, 2
BAND = 3.0          # distance from the membrane within which it is resolved (world px)
NUC_H = 2.7         # nuclear thickness (um)
LAMELLA = 0.42      # thickness of the outermost cell margin (um)
BLUR_Z = 0.34       # growth of an object's blur (world px) per um out of focus


# ── Evolving textures ────────────────────────────────────────────────────────

class Churn:
    """Cytoplasmic texture that is renewed in place instead of being carried around.

    Every step the periodic tiles decay a little and receive a randomly shifted copy of
    themselves.  The statistics stay constant while every spot does its own random walk.
    """

    N = 512
    TAU = 7.0, 22.0             # renewal times of the fine and coarse pattern (s)
    RES = 4.0, 1.0              # tile px per world px
    _base: tuple | None = None

    def __init__(self, seed: int):
        cls = type(self)
        if cls._base is None:
            rng = np.random.default_rng(20260711)
            k = np.fft.fftfreq(self.N)
            k2 = k[:, None] ** 2 + k[None, :] ** 2

            def noise(s0, s1):
                f = np.exp(-2.0 * (np.pi * s0) ** 2 * k2) - (np.exp(-2.0 * (np.pi * s1) ** 2 * k2) if s1 else 0.0)
                t = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((self.N, self.N))) * f))
                return ((t - t.mean()) / t.std()).astype(np.float32)

            cls._base = (0.8 * noise(2.2, 9.0) + 0.6 * noise(5.0, 18.0), 0.75 * noise(4.0, 14.0) + 0.66 * noise(9.0, 30.0))
        self.now = list(cls._base)
        self.rng = np.random.default_rng(int(seed) * 6007 + 31)

    def step(self, dt: float) -> None:
        for i in range(2):
            a = math.exp(-dt / self.TAU[i])
            dy, dx = self.rng.integers(0, self.N, 2)
            kick = np.roll(self._base[i], (int(dy), int(dx)), (0, 1))
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            self.now[i] = cv2.addWeighted(self.now[i], a, kick, sign * math.sqrt(1.0 - a * a), 0.0)

    def view(self, i: int, x0: float, y0: float, sc: float, w: int, h: int) -> np.ndarray:
        """The part of tile ``i`` that covers the view, resampled to output pixels."""
        res = self.RES[i]
        gx = (x0 + (np.arange(w, dtype=np.float32) + 0.5) / sc) * res - 0.5
        gy = (y0 + (np.arange(h, dtype=np.float32) + 0.5) / sc) * res - 0.5
        tile = self.now[i]
        if res > 1.5 * sc:                       # coarser output than tile: average first
            f = int(res / sc)
            tile = cv2.resize(tile, (self.N // f, self.N // f), interpolation=cv2.INTER_AREA)
            gx, gy = (gx + 0.5) / f - 0.5, (gy + 0.5) / f - 0.5
        n = tile.shape[0]
        ix, iy = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
        kx, ky = int(ix[0]), int(iy[0])
        nx, ny = int(ix[-1]) - kx + 2, int(iy[-1]) - ky + 2
        part = np.take(np.take(tile, np.arange(ky, ky + ny) % n, axis=0), np.arange(kx, kx + nx) % n, axis=1)
        step = float(gx[1] - gx[0])
        m = np.array([[step, 0.0, gx[0] - kx], [0.0, step, gy[0] - ky]], np.float32)
        return cv2.warpAffine(part, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)


def _sphere_table() -> np.ndarray:
    """Profiles of a unit sphere's projection blurred by a Gaussian.

    ``table[i, j]``: blur ``i * 0.1`` radii, distance ``j / 127 * (1 + 3 * blur)`` radii.
    """
    R, n = 14.0, 256
    y, x = np.mgrid[:n, :n] - n / 2.0
    r2 = (x * x + y * y) / R ** 2
    base = np.zeros_like(r2)
    for dx in (-0.33, 0.0, 0.33):               # anti-aliased chord length
        for dy in (-0.33, 0.0, 0.33):
            base += np.sqrt(np.maximum(1.0 - ((x + dx) ** 2 + (y + dy) ** 2) / R ** 2, 0.0)) / 9.0
    f = np.fft.fft2(np.fft.ifftshift(base))
    k = np.fft.fftfreq(n)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    out = np.zeros((26, 128), np.float32)
    for i in range(26):
        s = 0.1 * i * R
        img = np.fft.fftshift(np.real(np.fft.ifft2(f * np.exp(-2.0 * (np.pi * s) ** 2 * k2))))
        row = np.maximum(img[n // 2, n // 2:], 0.0)
        out[i] = np.interp(np.arange(128) / 127.0 * (1.0 + 0.3 * i) * R, np.arange(len(row)), row, right=0.0)
        out[i, -1] = 0.0
    return out


SPHERE = _sphere_table()


# ── Coarse height maps ───────────────────────────────────────────────────────

@njit(cache=True, fastmath=True)
def compose_heights(ids, inside, wide, nuc, ox, oy, scale, swell, height, slope):
    """Cell height (um) and membrane slope of the listed cells on their coarse windows.

    A flat lamella rises towards a perinuclear mound that leans to the centrosome side.
    """
    f = np.float32
    for q in range(ids.shape[0]):
        c = ids[q]
        ca, sa = math.cos(nuc[c, NANG]), math.sin(nuc[c, NANG])
        md = math.hypot(nuc[c, MTX], nuc[c, MTY]) + 1e-6
        mx, my = nuc[c, MTX] / md, nuc[c, MTY] / md
        reach = 11.5 * scale[c]
        rn = 0.5 * (nuc[c, NRX] + nuc[c, NRY])
        for j in range(WIN):
            y = oy[c] + j * GRID - nuc[c, NY]
            for i in range(WIN):
                e = inside[c, j, i]
                if e <= f(0.0):
                    height[q, j, i] = f(LAMELLA)
                    continue
                x = ox[c] + i * GRID - nuc[c, NX]
                u, v = (x * ca + y * sa) / nuc[c, NRX], (-x * sa + y * ca) / nuc[c, NRY]
                rho = math.sqrt(u * u + v * v) + 1e-6
                out = max(rho - 0.8, 0.0) * rn
                lean = (x * mx + y * my) / (rho * rn)
                d = out / (reach * (1.0 + 0.38 * lean))
                mound = math.exp(-d ** 1.5)
                height[q, j, i] = (LAMELLA + 0.55 * e * e + 0.75 * wide[c, j, i] * e
                                   + (2.55 * mound) * min(1.6 * e, 1.0)) * swell[c]
        for j in range(WIN):
            for i in range(WIN):
                i0, i1 = max(i - 1, 0), min(i + 1, WIN - 1)
                j0, j1 = max(j - 1, 0), min(j + 1, WIN - 1)
                a = height[q, j, i1] - height[q, j, i0]
                b = height[q, j1, i] - height[q, j0, i]
                slope[q, j, i] = math.sqrt(a * a + b * b) / f(2.0 * GRID)


# ── Outlines ─────────────────────────────────────────────────────────────────

@njit(cache=True)
def smooth_outline(p, a, sub):
    """Catmull-Rom refinement of a contour, with the edge activity ``a`` carried along.

    Negative activity marks membrane that lies folded over the cell: there is no edge to be seen.
    """
    K = p.shape[0]
    q = np.empty((K * sub, 2))
    b = np.empty(K * sub)
    for k in range(K):
        i, j, m = (k - 1) % K, (k + 1) % K, (k + 2) % K
        for s in range(sub):
            t = s / sub
            for d in range(2):
                p0, p1, p2, p3 = p[i, d], p[k, d], p[j, d], p[m, d]
                q[k * sub + s, d] = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                                           + (3 * p1 - p0 - 3 * p2 + p3) * t * t * t)
            b[k * sub + s] = -1.0 if a[k] < 0.0 or a[j] < 0.0 else a[k] * (1.0 - t) + a[j] * t
    return q, b


@njit(cache=True, fastmath=True)
def raster_outline(q, b, x0, y0, sc, sd, act, box):
    """Signed distance to the outline (world px, positive inside, clipped to +-BAND)."""
    f = np.float32
    h, w = sd.shape
    M = q.shape[0]
    pad = BAND * sc
    px = (q[:, 0] - x0) * sc - 0.5
    py = (q[:, 1] - y0) * sc - 0.5
    i0, i1 = max(int(px.min() - pad), 0), min(int(px.max() + pad) + 2, w)
    j0, j1 = max(int(py.min() - pad), 0), min(int(py.max() + pad) + 2, h)
    box[0], box[1], box[2], box[3] = i0, i1, j0, j1
    if i0 >= i1 or j0 >= j1:
        return
    xs = np.empty(128)
    turn = np.empty(128)
    for j in range(j0, j1):
        for i in range(i0, i1):
            sd[j, i] = f(-BAND)
            act[j, i] = f(0.0)
        m = 0
        for k in range(M):
            n = k + 1 if k + 1 < M else 0
            if (py[k] <= j) != (py[n] <= j) and m < 128:
                insert_crossing(xs, turn, m, px[k] + (j - py[k]) / (py[n] - py[k]) * (px[n] - px[k]), py[k] > py[n])
                m += 1
        wind = 0.0
        for r in range(m - 1):
            wind += turn[r]
            if wind < 0.5:
                continue
            for i in range(max(int(math.ceil(xs[r])), i0), min(int(math.floor(xs[r + 1])) + 1, i1)):
                sd[j, i] = f(BAND)
    for k in range(M):
        n = k + 1 if k + 1 < M else 0
        if b[k] < 0.0 or b[n] < 0.0:
            continue
        ax, ay, bx, by = px[k], py[k], px[n], py[n]
        ii0, ii1 = max(int(min(ax, bx) - pad), i0), min(int(max(ax, bx) + pad) + 2, i1)
        jj0, jj1 = max(int(min(ay, by) - pad), j0), min(int(max(ay, by) + pad) + 2, j1)
        if ii0 >= ii1 or jj0 >= jj1:
            continue
        ex, ey = bx - ax, by - ay
        inv = 1.0 / (ex * ex + ey * ey + 1e-12)
        for j in range(jj0, jj1):
            for i in range(ii0, ii1):
                t = ((i - ax) * ex + (j - ay) * ey) * inv
                t = min(max(t, 0.0), 1.0)
                dx, dy = i - ax - t * ex, j - ay - t * ey
                d2 = dx * dx + dy * dy
                old = sd[j, i] * sc
                if d2 < old * old:
                    d = math.sqrt(d2) / sc
                    sd[j, i] = f(d) if old > 0.0 else f(-d)
                    act[j, i] = f(b[k] * (1.0 - t) + b[n] * t)


@njit(cache=True, fastmath=True, inline="always")
def _nuclear_radius(u, v, form):
    """Outline modulation (harmonics 2..5) in the unit direction (u, v)."""
    c2, s2 = u * u - v * v, 2.0 * u * v
    c3, s3 = c2 * u - s2 * v, s2 * u + c2 * v
    c4, s4 = c2 * c2 - s2 * s2, 2.0 * c2 * s2
    c5, s5 = c4 * u - s4 * v, s4 * u + c4 * v
    return 1.0 + (form[0] * c2 + form[1] * s2 + form[2] * c3 + form[3] * s3
                  + form[4] * c4 + form[5] * s4 + form[6] * c5 + form[7] * s5)


def nuclear_outline(nuc, form, m: int = 64) -> np.ndarray:
    """Points on the edge of a nucleus (world px)."""
    t = 2.0 * np.pi * np.arange(m) / m
    r = 1.0 + sum(form[2 * k] * np.cos((k + 2) * t) + form[2 * k + 1] * np.sin((k + 2) * t) for k in range(4))
    u, v = r * np.cos(t) * nuc[NRX], r * np.sin(t) * nuc[NRY]
    ca, sa = math.cos(nuc[NANG]), math.sin(nuc[NANG])
    return np.column_stack([nuc[NX] + u * ca - v * sa, nuc[NY] + u * sa + v * ca])


@njit(cache=True, fastmath=True)
def shade_cell(kind, out, sd, act, box, height, slope, ox, oy, x0, y0, sc, lump, fine, nuc, form, gain):
    """Add one cell body.  ``gain`` is the dissolved reporter (GFP) or label density (membrane)."""
    f = np.float32
    i0, i1, j0, j1 = box[0], box[1], box[2], box[3]
    ca, sa = math.cos(nuc[NANG]), math.sin(nuc[NANG])
    rows_h = np.empty(WIN, np.float32)
    rows_s = np.empty(WIN, np.float32)
    soft = max(0.42, 0.75 / sc)
    edge = max(0.42, 0.62 / sc)
    glow = min(0.42 / edge, 1.0)
    rmax = 1.25 * max(nuc[NRX], nuc[NRY])
    for j in range(j0, j1):
        wy = y0 + (j + 0.5) / sc
        gy = min(max((wy - oy) / GRID, 1.0), WIN - 2.001)
        r = int(gy)
        t = gy - r
        w0, w3 = f((1 - t) ** 3 / 6.0), f(t ** 3 / 6.0)
        w1 = f((3 * t ** 3 - 6 * t * t + 4) / 6.0)
        w2 = f(1.0) - w0 - w1 - w3
        r3 = min(r + 2, WIN - 1)
        for g in range(WIN):
            rows_h[g] = w0 * height[r - 1, g] + w1 * height[r, g] + w2 * height[r + 1, g] + w3 * height[r3, g]
        if kind == MEMBRANE:
            for g in range(WIN):
                rows_s[g] = w0 * slope[r - 1, g] + w1 * slope[r, g] + w2 * slope[r + 1, g] + w3 * slope[r3, g]
        for i in range(i0, i1):
            d = sd[j, i]
            if d <= f(-BAND):
                continue
            wx = x0 + (i + 0.5) / sc
            a = act[j, i]
            if d < f(BAND):
                # The margin is ragged where it is active
                d += (f(0.16) + f(0.50) * a) * lump[j, i] + (f(0.05) + f(0.22) * a) * fine[j, i]
            cov = f(0.5) + d / f(2.0 * soft)
            if cov <= f(0.0) and kind == GFP:
                continue
            cov = f(1.0) if cov >= f(1.0) else (f(0.0) if cov <= f(0.0) else cov * cov * (f(3.0) - f(2.0) * cov))
            gx = min(max((wx - ox) / GRID, 1.0), WIN - 2.001)
            g = int(gx)
            t = f(gx - g)
            o = f(1.0) - t
            b0, b3 = o * o * o / f(6.0), t * t * t / f(6.0)
            b1 = (f(3.0) * t * t * t - f(6.0) * t * t + f(4.0)) / f(6.0)
            b2 = f(1.0) - b0 - b1 - b3
            g3 = min(g + 2, WIN - 1)
            z = b0 * rows_h[g - 1] + b1 * rows_h[g] + b2 * rows_h[g + 1] + b3 * rows_h[g3]
            z *= f(1.0) + f(0.075) * lump[j, i] + f(0.030) * fine[j, i]
            if d < f(BAND) and a > f(0.02):
                q = (d - f(1.1)) / f(0.85)
                z += f(0.55) * a * math.exp(-q * q)      # ruffling front
            rho = f(9.0)
            nx, ny = wx - nuc[NX], wy - nuc[NY]
            if abs(nx) < rmax and abs(ny) < rmax:
                u, v = (nx * ca + ny * sa) / nuc[NRX], (-nx * sa + ny * ca) / nuc[NRY]
                rho = math.sqrt(u * u + v * v) + 1e-6
                if rho < 1.4:
                    rho /= _nuclear_radius(u / rho, v / rho, form)
            if kind == GFP:
                if rho < f(1.0):
                    z -= f(NUC_H * 0.93) * (f(1.0) - rho * rho) ** f(0.62)
                    z = max(z, f(0.35))
                out[j, i] += gain * cov * z
            elif kind == MEMBRANE:
                s = b0 * rows_s[g - 1] + b1 * rows_s[g] + b2 * rows_s[g + 1] + b3 * rows_s[g3]
                q = d / f(edge)
                out[j, i] += gain * (cov * (f(0.62) + f(2.2) * s + f(0.09) * lump[j, i] + f(0.05) * fine[j, i])
                                     + f(1.75) * glow * math.exp(-q * q) * (f(1.0) + f(0.25) * lump[j, i])
                                     + (f(0.0) if d >= f(BAND) else f(0.9) * a * math.exp(-((d - f(1.0)) / f(0.9)) ** 2)))
            else:
                # Organelle-rich cytoplasm is grainy at the limit of resolution, nucleoplasm is not
                grain = f(0.004) + f(0.0055) * z
                if rho < f(1.0):
                    grain *= f(0.25)
                p = (f(0.235) * z + grain * fine[j, i]) * cov
                if d < f(BAND):
                    q = (d - f(0.15)) / f(max(0.36, 0.55 / sc))
                    p += f(0.085) * math.exp(-q * q)
                if rho < f(1.12):
                    # Nucleoplasm is less dense than the organelle-rich cytoplasm around it
                    if rho < f(1.0):
                        p -= f(0.20) * (f(1.0) - rho * rho) ** f(0.6)
                    q = (rho - f(0.99)) * f(0.5 * (nuc[NRX] + nuc[NRY])) / f(max(0.40, 0.6 / sc))
                    p += f(0.055) * math.exp(-q * q)
                out[j, i] += p


# ── Objects inside the cells ─────────────────────────────────────────────────

@njit(cache=True, fastmath=True)
def _spot(out, px, py, w, amp):
    """Gaussian spot of radius ``w`` (output px)."""
    f = np.float32
    r = 2.4 * w + 1.0
    h, n = out.shape
    i0, i1 = max(int(px - r), 0), min(int(px + r) + 2, n)
    j0, j1 = max(int(py - r), 0), min(int(py + r) + 2, h)
    k = f(1.0 / (w * w))
    for j in range(j0, j1):
        for i in range(i0, i1):
            q = f((i - px) ** 2 + (j - py) ** 2) * k
            if q < f(6.0):
                out[j, i] += f(amp) * math.exp(-q)


@njit(cache=True, fastmath=True)
def _thread(out, px, py, ang, curv, ln, w, amp, bead):
    """Curved thread of length ``ln`` and radius ``w`` (output px).

    ``curv`` is its bend (rad), ``bead`` how much its thickness varies along the way.
    """
    f = np.float32
    h, n = out.shape
    n_seg = 1 if abs(curv) * ln < 2.5 else 4         # a bend below a third of a pixel does not show
    xs = np.empty(5)
    ys = np.empty(5)
    x = y = 0.0
    st = ln / n_seg
    for k in range(n_seg + 1):
        xs[k], ys[k] = x, y
        a = ang + curv * ((k + 0.5) / n_seg - 0.5) * 2.0
        x += st * math.cos(a)
        y += st * math.sin(a)
    mx, my = 0.5 * xs[n_seg], 0.5 * ys[n_seg]
    if n_seg == 4:
        mx, my = xs[2], ys[2]
    x0 = x1 = px
    y0 = y1 = py
    for k in range(n_seg + 1):
        xs[k] += px - mx
        ys[k] += py - my
        x0, x1 = min(x0, xs[k]), max(x1, xs[k])
        y0, y1 = min(y0, ys[k]), max(y1, ys[k])
    r = 2.3 * w + 1.0
    i0, i1 = max(int(x0 - r), 0), min(int(x1 + r) + 2, n)
    j0, j1 = max(int(y0 - r), 0), min(int(y1 + r) + 2, h)
    if i0 >= i1 or j0 >= j1:
        return
    k2 = f(1.0 / (w * w))
    inv = f(1.0 / (st * st + 1e-9))
    for j in range(j0, j1):
        for i in range(i0, i1):
            best, at = f(1e9), f(0.0)
            for k in range(n_seg):
                ex, ey = f(xs[k + 1] - xs[k]), f(ys[k + 1] - ys[k])
                dx, dy = f(i - xs[k]), f(j - ys[k])
                t = min(max((dx * ex + dy * ey) * inv, f(0.0)), f(1.0))
                q = (dx - t * ex) ** 2 + (dy - t * ey) ** 2
                if q < best:
                    best, at = q, (f(k) + t) / f(n_seg)
            best *= k2
            if best < f(9.0):
                if bead > 0.0:
                    best *= f(1.0) + f(bead) * math.cos(f(9.2) * at + f(9.0 * curv))
                out[j, i] += f(amp) * math.exp(-best)


@njit(cache=True, fastmath=True)
def draw_organelles(kind, out, org, dx, dy, x0, y0, sc, focus, gain):
    """Mitochondria and vesicles of one cell: dark in the GFP channel, mixed in phase contrast."""
    h, w = out.shape
    m = 14.0 * sc
    base = max(0.12, 0.42 / sc)
    for k in range(org.shape[0]):
        px = (org[k, O_X] + dx - x0) * sc - 0.5
        py = (org[k, O_Y] + dy - y0) * sc - 0.5
        if px < -m or py < -m or px > w + m or py > h + m:
            continue
        blur = math.hypot(base, BLUR_Z * abs(org[k, O_Z] - focus))
        if k < N_MITO:
            r = 0.42
            wd = math.hypot(r, blur)
            amp = org[k, O_AMP] * r / wd
            amp *= -0.40 * gain if kind == GFP else 0.088
            _thread(out, px, py, org[k, O_ANG], org[k, O_CURV] * org[k, O_SIZE], org[k, O_SIZE] * sc, wd * sc, amp, 0.45)
        else:
            r = org[k, O_SIZE]
            wd = math.hypot(0.85 * r, blur)
            amp = org[k, O_AMP] * (0.85 * r / wd) ** 2
            if kind == GFP:
                _spot(out, px, py, wd * sc, -1.75 * r * gain * amp)
            elif k % 5 == 0:
                # Vacuole: lighter than its surroundings, with a dark rim
                _spot(out, px, py, wd * sc, -0.40 * r ** 0.5 * amp)
                _spot(out, px, py, 1.35 * wd * sc, 0.17 * r ** 0.5 * amp)
            else:
                _spot(out, px, py, wd * sc, 0.62 * r ** 0.6 * amp)


@njit(cache=True, fastmath=True)
def draw_endosomes(out, org, dx, dy, x0, y0, sc, focus, gain):
    """Internalised membrane marker: the vesicles light up in the membrane channel."""
    h, w = out.shape
    m = 6.0 * sc
    base = max(0.12, 0.42 / sc)
    for k in range(N_MITO, org.shape[0]):
        px = (org[k, O_X] + dx - x0) * sc - 0.5
        py = (org[k, O_Y] + dy - y0) * sc - 0.5
        if px < -m or py < -m or px > w + m or py > h + m:
            continue
        r = min(org[k, O_SIZE], 0.7)
        wd = math.hypot(0.7 * r, math.hypot(base, BLUR_Z * abs(org[k, O_Z] - focus)))
        _spot(out, px, py, wd * sc, gain * 1.5 * org[k, O_AMP] * (0.7 * r / wd) ** 2)


@njit(cache=True, fastmath=True)
def draw_granules(acc, g, dx, dy, x0, y0, sc, focus, gain, table, box):
    """Add the cubed projected thickness of one cell's granules to ``acc``.

    Summing cubes and taking the cube root afterwards acts as a smooth maximum: two droplets in
    contact share a neck instead of doubling up.  ``box`` grows to enclose what was drawn.
    """
    f = np.float32
    h, w = acc.shape
    base = max(0.13, 0.42 / sc)
    for k in range(g.shape[0]):
        if g[k, G_ON] == 0.0:
            continue
        R = g[k, G_R]
        px = (g[k, G_X] + dx - x0) * sc - 0.5
        py = (g[k, G_Y] + dy - y0) * sc - 0.5
        blur = math.hypot(base, BLUR_Z * abs(g[k, G_Z] - focus))
        s = max(blur / R, 0.1)         # the surface of a condensate is diffuse
        amp = 2.0 * R * gain
        if s > 2.5:                    # smaller than its blur: only the total light matters
            amp *= (2.5 / s) ** 2
            R = blur / 2.5
            s = 2.5
        ext = R * (1.0 + 3.0 * s)
        m = 1.45 * ext * sc + 1.0
        i0, i1 = max(int(px - m), 0), min(int(px + m) + 2, w)
        j0, j1 = max(int(py - m), 0), min(int(py + m) + 2, h)
        if i0 >= i1 or j0 >= j1 or amp < 0.05:
            continue
        box[0], box[1] = min(box[0], i0), max(box[1], i1)
        box[2], box[3] = min(box[2], j0), max(box[3], j1)
        si = min(s * 10.0, 24.999)
        q0 = int(si)
        qt = f(si - q0)
        c2, s2, c3, s3, c4, s4 = g[k, G_C2], g[k, G_C2 + 1], g[k, G_C2 + 2], g[k, G_C2 + 3], g[k, G_C2 + 4], g[k, G_C2 + 5]
        solid = 1.0 / (1.0 + 1.2 * s * s)       # blur hides the shape of small granules
        to = 127.0 / (ext * sc)
        for j in range(j0, j1):
            for i in range(i0, i1):
                ax, ay = i - px, j - py
                r = math.sqrt(ax * ax + ay * ay) + 1e-9
                u, v = ax / r, ay / r
                a2, b2 = u * u - v * v, 2.0 * u * v
                a3, b3 = a2 * u - b2 * v, b2 * u + a2 * v
                a4, b4 = a2 * a2 - b2 * b2, 2.0 * a2 * b2
                form = 1.0 + solid * (c2 * a2 + s2 * b2 + c3 * a3 + s3 * b3 + c4 * a4 + s4 * b4)
                t = r * to / max(form, 0.5)
                if t >= 126.0:
                    continue
                n = int(t)
                t = f(t - n)
                val = ((table[q0, n] * (1 - t) + table[q0, n + 1] * t) * (1 - qt)
                       + (table[q0 + 1, n] * (1 - t) + table[q0 + 1, n + 1] * t) * qt) * f(amp)
                acc[j, i] += val * val * val


@njit(cache=True, fastmath=True)
def add_granules(out, acc, box, gain):
    f = np.float32
    for j in range(box[2], box[3]):
        for i in range(box[0], box[1]):
            if acc[j, i] > f(1e-9):
                out[j, i] += f(gain) * acc[j, i] ** f(1.0 / 3.0)


@njit(cache=True, fastmath=True)
def draw_fibres(out, fib, p, dx, dy, x0, y0, sc, amp):
    """Retraction fibres: thin strands from the withdrawn edge to where it used to hold on."""
    wd = math.hypot(0.16, 0.42 / sc)
    for m in range(fib.shape[0]):
        if fib[m, F_ON] == 0.0 or fib[m, F_G] < 0.01:
            continue
        k = int(fib[m, F_NODE])
        ax, ay = p[k, 0], p[k, 1]
        ex, ey = fib[m, F_X] - ax, fib[m, F_Y] - ay
        ln = math.hypot(ex, ey)
        px = (ax + 0.5 * ex - 0.12 * fib[m, F_BOW] * ey + dx - x0) * sc - 0.5
        py = (ay + 0.5 * ey + 0.12 * fib[m, F_BOW] * ex + dy - y0) * sc - 0.5
        a = amp * fib[m, F_G] * 0.16 / wd
        _thread(out, px, py, math.atan2(ey, ex), fib[m, F_BOW], ln * sc, wd * sc, a, 0.0)
        _spot(out, (fib[m, F_X] + dx - x0) * sc - 0.5, (fib[m, F_Y] + dy - y0) * sc - 0.5, 1.8 * wd * sc, 0.6 * a)


@njit(cache=True, fastmath=True)
def draw_nucleus(kind, out, nuc, form, nucl, dx, dy, x0, y0, sc, focus, gain, tile, coarse, shift):
    """DAPI-stained nucleus, or (``kind`` PHASE) only its nucleoli.

    Chromatin pattern and nucleoli are attached to the nucleus.  Nucleoli lie at individual
    depths, so some are crisp and others a mere shadow.
    """
    f = np.float32
    h, w = out.shape
    N = tile.shape[0]
    ca, sa = math.cos(nuc[NANG]), math.sin(nuc[NANG])
    cx, cy = nuc[NX] + dx, nuc[NY] + dy
    rx, ry = nuc[NRX], nuc[NRY]
    m = 1.2 * max(rx, ry)
    i0, i1 = max(int((cx - m - x0) * sc), 0), min(int((cx + m - x0) * sc) + 2, w)
    j0, j1 = max(int((cy - m - y0) * sc), 0), min(int((cy + m - y0) * sc) + 2, h)
    if i0 >= i1 or j0 >= j1:
        return
    rm = 0.5 * (rx + ry)
    n_nucl = 0
    while n_nucl < nucl.shape[0] and nucl[n_nucl, U_R] > 0.0:
        n_nucl += 1
    for j in range(j0, j1):
        for i in range(i0, i1):
            X, Y = x0 + (i + 0.5) / sc - cx, y0 + (j + 0.5) / sc - cy
            a, b = X * ca + Y * sa, -X * sa + Y * ca
            u, v = a / rx, b / ry
            rho = math.sqrt(u * u + v * v) + 1e-6
            if rho > 1.3:
                continue
            q = rho / _nuclear_radius(u / rho, v / rho, form)
            if q >= 1.0:
                continue
            holes = 0.0
            for k in range(n_nucl):
                R = nucl[k, U_R] * rm
                ex, ey = a - nucl[k, U_X] * rx, b - nucl[k, U_Y] * ry
                e2 = ex * ex + ey * ey
                if e2 > 9.0 * R * R:
                    continue
                th = math.atan2(ey, ex) - nucl[k, U_A]
                Rk = R * (1.0 + nucl[k, U_E] * math.cos(2.0 * th) + 0.10 * math.cos(3.0 * th + 5.0 * nucl[k, U_A]))
                s = 0.16 * R + 0.20 + BLUR_Z * abs(nucl[k, U_Z] - focus)
                t = (Rk - math.sqrt(e2)) / s
                e = 1.0 / (1.0 + math.exp(-2.2 * t)) * min(1.0, 1.5 * R / (R + s))
                holes = max(holes, e)
            if kind == PHASE:
                out[j, i] += f(0.40 * holes)
                continue
            # Bilinear chromatin texture in the frame of the nucleus
            tu, tv = a * 4.0 + shift * 131.0, b * 4.0 + shift * 57.0
            fu, fv = math.floor(tu), math.floor(tv)
            au, av = f(tu - fu), f(tv - fv)
            iu, iv = int(fu) % N, int(fv) % N
            iu1, iv1 = (iu + 1) % N, (iv + 1) % N
            tex = ((tile[iv, iu] * (1 - au) + tile[iv, iu1] * au) * (1 - av)
                   + (tile[iv1, iu] * (1 - au) + tile[iv1, iu1] * au) * av)
            body = (1.0 - q * q) ** 0.36
            rim = math.exp(-((q - 0.90) / 0.09) ** 2)
            broad = coarse[int(b * 1.6 + shift * 311.0) % N, int(a * 1.6 + shift * 89.0) % N]
            val = body * (1.0 + 0.085 * tex + 0.05 * broad + 0.07 * rim)
            val *= 1.0 - 0.50 * holes
            out[j, i] += f(gain * val)


# ── Optics ───────────────────────────────────────────────────────────────────

def phase_contrast(opd: np.ndarray, sc: float, defocus: float, blur) -> np.ndarray:
    """Positive phase contrast of an optical path map (rad): relative intensity around 1.

    The phase ring also catches light diffracted at small angles, which subtracts a blurred
    copy of the object.  That is what makes halos around thick objects and lets the middle of
    extended ones fade back to grey (shade-off).
    """
    s = math.hypot(0.55, 0.30 * abs(defocus) * sc ** 0.5)
    phi = cv2.GaussianBlur(opd, (0, 0), s)
    near = blur(phi, 2.6 * sc)
    far = blur(near, 9.0 * sc)
    d = phi - 0.50 * near - 0.36 * far
    np.multiply(d, np.float32(-1.6), out=d)
    # Bright halos grow without limit, dark detail saturates
    return np.where(d < 0.0, np.tanh(d * np.float32(1.35)) * np.float32(0.72), d) + np.float32(1.0)
