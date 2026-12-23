"""Images of the hepatocyte culture: phase contrast, brightfield, DAPI, membrane, BODIPY.

All channels are drawn from one :class:`~.culture.Culture` state, directly at camera
resolution for the current field of view.  A single geometry pass assigns every pixel
to a cell and measures its distance to the border; nuclei, mitochondria and droplets are
then stamped at their own sub-pixel positions and depths.  Because every object is blurred
according to *its* distance from the focal plane, the focus knob sections the layer.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.lipid_droplet import culture as cu
from virtual_microscope.backends.lipid_droplet import optics
from virtual_microscope.pipeline.image_utils import fast_blur

F32 = np.float32
FOCUS_HEIGHT = 0.42 * cu.HEIGHT     # focal plane (px above the glass) at Z = 0
FAR = 1e3
DEEP = 20.0         # px; further inside a cell its height no longer depends on the border
# px beyond its own surface in which the distance to a cell is evaluated.  Must cover 2 DEEP plus
# the slack of the smooth minimum and of the warp, else the height field steps along a straight line.
REACH = 2.0 * DEEP + 32.0


# ── Geometry kernels ─────────────────────────────────────────────────────────

@njit(cache=True, nogil=True, fastmath=True)
def raster_cells(ox, oy, scale, ex, ey, skin, kind, warp, WW, HH, step, b1, b2, bg, own):
    """Assign pixels to cells.

    ``b1``/``own`` is the soft distance to and index of the closest cell, ``b2`` the
    distance to the second closest, ``bg`` that of the closest gap in the layer.  The
    smooth distance functions are evaluated on a coarse lattice of pitch ``step`` (world
    px) and interpolated, so the borders themselves stay sharp at any magnification.
    """
    H, W = b1.shape
    f32 = np.float32
    nx = int(math.ceil(W / scale / step)) + 2
    ny = int(math.ceil(H / scale / step)) + 2
    gx = np.empty((ny, nx), np.float32)
    gy = np.empty((ny, nx), np.float32)
    for j in range(ny):
        for i in range(nx):
            x = ox + i * step
            y = oy + j * step
            a, b = cu._sample_warp(warp, x, y, WW, HH)
            gx[j, i] = x + a
            gy[j, i] = y + b
    b1[:] = FAR
    b2[:] = FAR
    bg[:] = FAR
    own[:] = -1
    phi = np.empty((ny, nx), np.float32)
    best = np.full((ny, nx), f32(FAR))
    px = np.empty(cu.K, np.float32)
    py = np.empty(cu.K, np.float32)
    inv = f32(1.0 / (step * scale))
    kap = f32(cu.KAPPA)
    k256 = f32(1.0 / (256.0 * cu.KAPPA))
    acc = np.empty(nx, np.float32)
    slack = f32(2.0 * DEEP + 4.0)
    for c in range(ex.shape[0]):
        reach = REACH + skin[c]
        cx = 0.0
        cy = 0.0
        for k in range(cu.K):
            cx += ex[c, k] / cu.K
            cy += ey[c, k] / cu.K
        # The world is a torus: draw every periodic image that touches the view
        s0 = int(math.floor((ox - cx) / WW)) - 1
        t0 = int(math.floor((oy - cy) / HH)) - 1
        for s in range(s0, s0 + int(W / scale / WW) + 4):
            for t in range(t0, t0 + int(H / scale / HH) + 4):
                x0 = 1e9
                x1 = -1e9
                y0 = 1e9
                y1 = -1e9
                for k in range(cu.K):
                    px[k] = ex[c, k] + s * WW
                    py[k] = ey[c, k] + t * HH
                    x0 = min(x0, px[k])
                    x1 = max(x1, px[k])
                    y0 = min(y0, py[k])
                    y1 = max(y1, py[k])
                i0 = max(0, int((x0 - reach - ox) / step))
                i1 = min(nx - 1, int((x1 + reach - ox) / step) + 1)
                j0 = max(0, int((y0 - reach - oy) / step))
                j1 = min(ny - 1, int((y1 + reach - oy) / step) + 1)
                if i0 >= i1 or j0 >= j1:
                    continue
                for j in range(j0, j1 + 1):
                    for i in range(i0, i1 + 1):
                        acc[i] = f32(0.0)
                    for k in range(cu.K):
                        qx = px[k]
                        qy = py[k]
                        for i in range(i0, i1 + 1):
                            dx = gx[j, i] - qx
                            dy = gy[j, i] - qy
                            # exp(-d / kappa) as (1 - d / 256 kappa)^256, which the compiler can vectorise
                            e = f32(1.0) - math.sqrt(dx * dx + dy * dy) * k256
                            e = e * e
                            e = e * e
                            e = e * e
                            e = e * e
                            e = e * e
                            e = e * e
                            e = e * e
                            acc[i] += e * e
                    for i in range(i0, i1 + 1):
                        f = -kap * math.log(acc[i] + f32(1e-30)) - f32(skin[c])
                        phi[j, i] = f
                        if f < best[j, i]:
                            best[j, i] = f
                gap = kind[c] == cu.GAP
                for j in range(j0, j1):
                    for i in range(i0, i1):
                        f00 = phi[j, i]
                        f01 = phi[j, i + 1]
                        f10 = phi[j + 1, i]
                        f11 = phi[j + 1, i + 1]
                        if min(min(f00, f01), min(f10, f11)) > best[j, i] + slack:
                            continue
                        # Pixels of this lattice square
                        xa = max(0, int(math.ceil(i * step * scale - 0.5)))
                        xb = min(W, int(math.ceil((i + 1) * step * scale - 0.5)))
                        ya = max(0, int(math.ceil(j * step * scale - 0.5)))
                        yb = min(H, int(math.ceil((j + 1) * step * scale - 0.5)))
                        for y in range(ya, yb):
                            v = f32(y + 0.5) * inv - f32(j)
                            l = f00 + (f10 - f00) * v
                            r = f01 + (f11 - f01) * v
                            for x in range(xa, xb):
                                f = l + (r - l) * (f32(x + 0.5) * inv - f32(i))
                                if gap:
                                    if f < bg[y, x]:
                                        bg[y, x] = f
                                elif f < b1[y, x]:
                                    b2[y, x] = b1[y, x]
                                    b1[y, x] = f
                                    own[y, x] = c
                                elif f < b2[y, x]:
                                    b2[y, x] = f


@njit(cache=True, nogil=True, fastmath=True)
def shape_layer(b1, b2, bg, own, top, lumen, patchy, thick, edge, free, tube):
    """Turn soft distances into the relief of the monolayer.

    ``thick``: height of the cell (1 = average cell), ``edge``: distance to the nearest
    neighbour, ``free``: distance to a bare gap (negative on glass), ``tube``: half width
    of the bile canaliculus that opens between two cells along parts of their contact.
    """
    f32 = np.float32
    H, W = b1.shape
    one = f32(1.0)
    half = f32(0.5)
    for y in range(H):
        for x in range(W):
            e = min(half * (b2[y, x] - b1[y, x]), f32(DEEP))
            f = min(half * (bg[y, x] - b1[y, x]), f32(DEEP))
            edge[y, x] = e
            free[y, x] = f
            if f <= f32(0.0) or own[y, x] < 0:
                thick[y, x] = f32(0.0)
                tube[y, x] = f32(0.0)
                continue
            h = f32(top[own[y, x]] / cu.HEIGHT)
            u = one - math.exp(-e * f32(1.0 / 14.0))
            t = f32(0.60) + f32(0.40) * u
            # Free margins are drawn out into a thin lamella
            g = one - math.exp(-f * f32(1.0 / 9.0))
            t *= g * (f32(0.35) + f32(0.65) * g)
            thick[y, x] = h * t * (one + f32(0.05) * patchy[y, x])
            # Lumen of a bile canaliculus; it closes near free margins
            w = min(max((lumen[y, x] - f32(0.95)) * f32(1.1), f32(0.0)), one)
            w *= min(max((f - f32(12.0)) * f32(0.1), f32(0.0)), one)
            tube[y, x] = f32(2.6) * w * w * (f32(3.0) - f32(2.0) * w)


@njit(cache=True, nogil=True, fastmath=True)
def raster_nuclei(px, py, rad, ang, tex, texoff, scale, body, rim, chro):
    """Body (normalised thickness), envelope and chromatin texture of the nuclei."""
    f32 = np.float32
    H, W = body.shape
    n_t = tex.shape[0]
    na = rad.shape[1]
    inv = f32(1.0 / scale)
    k_a = f32(na / (2.0 * math.pi))
    one = f32(1.0)
    for i in range(px.shape[0]):
        rmax = 0.0
        mean = 0.0
        for a in range(na):
            rmax = max(rmax, rad[i, a])
            mean += rad[i, a] / na
        rp = (rmax * 1.12 + 1.0) * scale
        x0 = max(0, int(px[i] - rp))
        x1 = min(W - 1, int(px[i] + rp) + 1)
        y0 = max(0, int(py[i] - rp))
        y1 = min(H - 1, int(py[i] + rp) + 1)
        c = f32(math.cos(ang[i]))
        s = f32(math.sin(ang[i]))
        # Six texture samples per px; coordinates follow the deformed outline
        tk = f32(mean * 6.0)
        ou = f32(texoff[i, 0] * n_t)
        ov = f32(texoff[i, 1] * n_t)
        for y in range(y0, y1 + 1):
            dy = f32(y - py[i]) * inv
            for x in range(x0, x1 + 1):
                dx = f32(x - px[i]) * inv
                d = math.sqrt(dx * dx + dy * dy) + f32(1e-4)
                t = math.atan2(dy, dx)
                if t < f32(0.0):
                    t += f32(2.0 * math.pi)
                t *= k_a
                a = int(t)
                fr = t - f32(a)
                a %= na
                # Smooth interpolation hides the angular nodes
                fr = fr * fr * (f32(3.0) - f32(2.0) * fr) * f32(0.5) + fr * f32(0.5)
                R = f32(rad[i, a]) * (one - fr) + f32(rad[i, (a + 1) % na]) * fr
                q = d / R
                if q > f32(1.12):
                    continue
                g = q - f32(0.965)
                rim[y, x] = max(rim[y, x], math.exp(-g * g * f32(420.0)))
                if q >= one:
                    continue
                b = math.sqrt(one - q * q)
                if b > body[y, x]:
                    body[y, x] = b
                u = (dx * c + dy * s) / R * tk + ou
                v = (dy * c - dx * s) / R * tk + ov
                fu = math.floor(u)
                fv = math.floor(v)
                au = u - fu
                av = v - fv
                i0 = int(fu) % n_t
                j0 = int(fv) % n_t
                i1 = (i0 + 1) % n_t
                j1 = (j0 + 1) % n_t
                chro[y, x] = ((tex[j0, i0] * (one - au) + tex[j0, i1] * au) * (one - av)
                              + (tex[j1, i0] * (one - au) + tex[j1, i1] * au) * av)


@njit(cache=True, nogil=True, fastmath=True)
def compose_phase(own, edge, free, thick, tube, body, rim, chro, nucl, mito, grain, patchy, dens, sharp, opd):
    """Optical path of everything but the droplets (arbitrary units, about 1 per cell)."""
    f32 = np.float32
    H, W = own.shape
    one = f32(1.0)
    s2 = f32(1.0 / (sharp * sharp))
    for y in range(H):
        for x in range(W):
            t = thick[y, x]
            if t <= f32(0.0):
                # Bare glass: protein film and the patchy footprints of the cell that was there
                foot = max(patchy[y, x] + f32(0.7) * grain[y, x] - f32(0.3), f32(0.0))
                opd[y, x] = f32(0.020) * grain[y, x] + f32(0.034) * patchy[y, x] + f32(0.075) * min(foot, f32(2.0))
                continue
            b = body[y, x]
            cyt = one - f32(0.9) * min(b * f32(2.0), one)
            g = f32(dens[own[y, x]])
            e = edge[y, x]
            w = tube[y, x]
            # Cleft between neighbours; it opens into a canaliculus where w > 0
            d = e - w
            # neighbours overlap obliquely here and meet edge to edge there, so the line
            # changes its strength and width, frays and nearly vanishes in places
            j = min(max(f32(0.75) + f32(0.30) * patchy[y, x] + f32(0.22) * grain[y, x], f32(0.12)), f32(1.9))
            line = j * (f32(0.15) * math.exp(-e * e * s2) + f32(0.07) * math.exp(-e * f32(0.45)))
            line -= f32(0.06) * math.exp(-(e - f32(3.4)) ** 2 * f32(0.35)) * max(patchy[y, x], f32(0.0))
            if w > f32(0.05):
                k = min(w, one)
                lum = one / (one + math.exp(min(max(d * f32(3.2), f32(-30.0)), f32(30.0))))
                wall = math.exp(-(d - f32(0.8)) ** 2 * f32(0.9))
                line += k * (f32(0.62) * lum - f32(0.16) * wall)
            f = free[y, x]
            hem = f32(0.10) * math.exp(-(f - f32(1.8)) ** 2 * f32(0.25))
            v = t * (f32(0.80) * g + cyt * (f32(0.060) * grain[y, x] + f32(0.075) * patchy[y, x]))
            v += cyt * mito[y, x] * f32(0.26) * g + hem - line * min(t * f32(2.0), one)
            v += -f32(0.17) * min(b * f32(1.6), one) + f32(0.065) * rim[y, x] + f32(0.055) * chro[y, x] * b
            v += f32(0.34) * nucl[y, x] * min(b * f32(3.0), one)
            opd[y, x] = v


@njit(cache=True, nogil=True, fastmath=True)
def compose_membrane(own, edge, free, thick, tube, body, grain, patchy, lumen, blur, out):
    """Membrane marker: lateral walls seen edge-on, canalicular microvilli, faint cell surface."""
    f32 = np.float32
    H, W = own.shape
    one = f32(1.0)
    s2 = f32(0.5 / (0.55 ** 2 + blur * blur))
    amp = f32(0.55 / math.sqrt(0.55 ** 2 + blur * blur))
    for y in range(H):
        for x in range(W):
            t = thick[y, x]
            f = free[y, x]
            if t <= f32(0.0):
                # Bare glass; the margin of the next cell still glows through its blur
                d = f - f32(0.9)
                v = f32(46.0) * amp * math.exp(-d * d * s2 * f32(0.6)) if f > f32(-12.0) else f32(0.0)
                # Footprints: membrane left behind by the cell that detached
                out[y, x] = v + f32(4.5) * max(patchy[y, x] + f32(0.6) * grain[y, x], f32(0.0))
                continue
            e = edge[y, x]
            w = tube[y, x]
            # Junctional density varies along a contact, and the wall may be slanted
            j = min(max(f32(0.72) + f32(0.26) * patchy[y, x] + f32(0.16) * lumen[y, x] + f32(0.10) * grain[y, x], f32(0.30)), f32(1.7))
            lean = f32(2.6) + f32(1.5) * min(max(f32(0.8) * lumen[y, x] - f32(0.5) * patchy[y, x], f32(-1.0)), f32(2.0))
            v = f32(0.0)
            if e < f32(26.0):
                d = e - w
                v = j * (amp * f32(150.0) * math.exp(-d * d * s2) + f32(30.0) * math.exp(-e / lean))
                if w > f32(0.05):
                    v += min(w, one) * f32(62.0) * math.exp(-max(d, f32(0.0)) * f32(0.8))
            if f < f32(20.0):
                d = f - f32(0.9)
                v += (one + f32(0.35) * patchy[y, x]) * f32(46.0) * amp * math.exp(-d * d * s2 * f32(0.6))
            v += t * (f32(14.0) + f32(5.0) * grain[y, x] + f32(3.6) * patchy[y, x]) * (one - f32(0.42) * min(f32(1.5) * body[y, x], one))
            out[y, x] = max(v, f32(0.0))


@njit(cache=True, nogil=True, fastmath=True)
def compose_cytosol(own, edge, free, thick, body, rim, mito, grain, patchy, level, out):
    """Diffuse BODIPY: internal membranes (ER) take up a little dye, the nucleus hardly any."""
    f32 = np.float32
    H, W = own.shape
    one = f32(1.0)
    for y in range(H):
        for x in range(W):
            t = thick[y, x]
            if t <= f32(0.0):
                out[y, x] = f32(0.0)
                continue
            b = min(body[y, x] * f32(1.5), one)
            v = level[own[y, x]] * t * (one + f32(0.16) * grain[y, x] + f32(0.15) * patchy[y, x])
            v *= one - f32(0.58) * b
            v += level[own[y, x]] * (f32(0.20) * rim[y, x] + f32(0.12) * mito[y, x] * (one - b))
            v += level[own[y, x]] * f32(0.16) * math.exp(-edge[y, x] * f32(0.7))
            out[y, x] = max(v, f32(0.0))


@njit(cache=True, nogil=True, fastmath=True)
def expose(img, gain, offset, shot, read, noise, pattern, out):
    """Camera: photon noise (variance ``shot`` x signal), read noise and fixed pattern."""
    f32 = np.float32
    H, W = img.shape
    for y in range(H):
        for x in range(W):
            v = max(img[y, x], f32(0.0)) * f32(gain)
            v += offset + pattern[y, x] + math.sqrt(v * shot + read * read) * noise[y, x]
            out[y, x] = min(max(v, f32(0.0)), f32(255.0))


def shoulder(img: np.ndarray, knee: float, width: float) -> np.ndarray:
    """Compress highlights above ``knee`` smoothly towards ``knee + width``."""
    return np.where(img > knee, F32(knee) + F32(width) * np.tanh((img - F32(knee)) / F32(width)), img)


# ── Scene ────────────────────────────────────────────────────────────────────

class Dirt:
    """What does not belong there: dust on the optics and residues in the dish."""

    def __init__(self, W: float, H: float, seed: int, culture: cu.Culture):
        rng = np.random.default_rng(int(seed) * 104729 + 71)
        self.rng, self.W, self.H = rng, W, H
        k = max(1.0, W * H / 512.0 ** 2)
        # Small residues lying on the cells: x, y, height, radius, strength
        n = int(20 * k)
        specks = np.column_stack([
            rng.uniform(0, W, n), rng.uniform(0, H, n), culture.top0.mean() * rng.uniform(0.7, 1.25, n),
            np.exp(rng.normal(-0.35, 0.45, n)), rng.uniform(0.25, 0.8, n)])
        clumps = []
        for _ in range(int(round(3 * k))):          # fragments of dead cells
            c = rng.uniform((0, 0), (W, H))
            if culture.n_gap and rng.random() < 0.6:
                g = culture.n_cells + int(rng.integers(culture.n_gap))
                c = np.array(culture._centre(g)) + rng.normal(0.0, 5.0, 2)
            m = int(rng.integers(4, 10))
            p = np.cumsum(rng.normal(0.0, 1.5, (m, 2)), axis=0)
            clumps.append(np.column_stack([
                c + p, np.full(m, 7.0) + rng.normal(0.0, 2.0, m), np.exp(rng.normal(0.25, 0.45, m)), rng.uniform(0.35, 0.8, m)]))
        # Crumbs of the detached cells stick to the bare glass
        for g in range(culture.n_cells, culture.n_cells + culture.n_gap):
            m = int(rng.integers(6, 13))
            p = np.array(culture._centre(g)) + rng.normal(0.0, 0.42 * math.sqrt(culture.area[g] / math.pi), (m, 2))
            clumps.append(np.column_stack([p, rng.uniform(1.0, 9.0, m), np.exp(rng.normal(-0.55, 0.45, m)), rng.uniform(0.3, 0.8, m)]))
        self.fixed = np.vstack([specks, *clumps])
        self.glow = rng.random(len(self.fixed)) < 0.35      # some of it takes up dye
        # Particles floating in the medium, far above the focal plane
        n = int(round(4 * k))
        self.float = np.column_stack([
            rng.uniform(0, W, n), rng.uniform(0, H, n), rng.uniform(42.0, 60.0, n), rng.uniform(1.6, 3.6, n), rng.uniform(0.25, 0.5, n)])
        self.drift = np.zeros((n, 2))
        self.wind = np.zeros(2)
        # One rounded-up dead cell stuck to the layer, preferably where it came from
        if culture.n_gap:
            c = np.array(culture._centre(culture.n_cells)) + rng.normal(0.0, 4.0, 2)
        else:
            c = rng.uniform((0, 0), (W, H))
        self.corpse_at = c
        self.corpse_v = np.zeros(3)
        self.corpse_tilt = np.zeros(3)
        self._draw_corpse(rng)

    CORPSE_PX, CORPSE_RES = 72, 4       # size of its picture (world px), samples per px
    CORPSE_Z = 12.0

    def _draw_corpse(self, rng: np.random.Generator) -> None:
        """Pictures of the dead cell: thickness, phase contrast and brightfield (relative to 1).

        The body has shrunk and blebbed, its content has clotted into coarse granules.
        """
        n = self.CORPSE_PX * self.CORPSE_RES
        ax = (np.arange(n) + 0.5) / self.CORPSE_RES - 0.5 * self.CORPSE_PX
        x, y = np.meshgrid(ax, ax)
        wob = [cu.noise_tile(rng, (n, n), 4.0 * self.CORPSE_RES) for _ in range(2)]
        x, y = x + 0.9 * wob[0], y + 0.9 * wob[1]
        t = rng.uniform(0, 2 * np.pi, 6)
        lobes = [(0.0, 0.0, 11.5), *zip(rng.uniform(8, 12, 6) * np.cos(t), rng.uniform(8, 12, 6) * np.sin(t), rng.uniform(2.6, 5.5, 6))]
        q = sum(np.exp(-(np.hypot(x - a, y - b) - r) / 1.1) for a, b, r in lobes)
        d = -1.1 * np.log(q + 1e-12)                                    # distance from the outline, < 0 inside
        inside = 1.0 / (1.0 + np.exp(np.clip(d / 0.45, -40, 40)))
        thick = np.sqrt(np.clip(-d, 0.0, 11.5) / 11.5)
        clot = np.tanh(0.8 * cu.noise_tile(rng, (n, n), 1.5 * self.CORPSE_RES) + 0.7 * cu.noise_tile(rng, (n, n), 0.7 * self.CORPSE_RES))
        halo = np.where(d > 0.0, np.exp(-d / 4.0), 0.0)
        rim = np.exp(-0.5 * ((d + 0.5) / 0.7) ** 2)
        phase = 0.62 * halo + inside * (0.42 + 0.42 * clot - 0.10 * thick) - 0.55 * rim
        bright = 0.10 * halo * np.exp(-d / 6.0) + inside * (-0.20 + 0.20 * clot) - 0.42 * rim
        self.corpse = {
            "thick": (thick * (1.0 + 0.35 * clot) * inside).astype(F32),
            "phase": phase.astype(F32), "brightfield": bright.astype(F32), "inside": inside.astype(F32),
            "dna": (inside * np.clip(cu.noise_tile(rng, (n, n), 2.4 * self.CORPSE_RES) - 0.9, 0.0, 1.2) * (d < -2.5)).astype(F32),
        }

    def step(self, dt: float) -> None:
        rng = self.rng
        a = math.exp(-dt / 9.0)
        s = math.sqrt(1 - a * a)
        self.wind = self.wind * a + s * 0.8 * rng.standard_normal(2)
        self.drift = self.drift * a + s * 0.7 * rng.standard_normal(self.drift.shape)
        self.float[:, :2] += dt * (self.drift + self.wind)
        # The dead cell hangs on by a few threads and rocks in the convection of the medium
        b = math.exp(-dt / 2.5)
        self.corpse_v = self.corpse_v * b + math.sqrt(1 - b * b) * np.array([0.5, 0.5, 0.03]) * rng.standard_normal(3)
        self.corpse_tilt += dt * (self.corpse_v - 0.25 * self.corpse_tilt)

    def corpse_pictures(self, view, sigma: float, *kinds: str):
        """Yield ``(window, picture, ...)`` for every place where the dead cell is in view.

        ``window`` indexes the part of the image it covers; ``sigma`` is the blur (world px).
        """
        ox, oy, scale, H, W = view
        c, s = math.cos(self.corpse_tilt[2]), math.sin(self.corpse_tilt[2])
        k = self.CORPSE_RES / scale
        n = self.CORPSE_PX * self.CORPSE_RES
        half = 0.71 * self.CORPSE_PX * scale
        x, y = self.corpse_at + self.corpse_tilt[:2]
        u, v = (x - ox) % self.W, (y - oy) % self.H
        pics = None
        for i in range(-1, int(W / scale / self.W) + 2):
            for j in range(-1, int(H / scale / self.H) + 2):
                px, py = (u + i * self.W) * scale - 0.5, (v + j * self.H) * scale - 0.5
                x0, x1 = max(0, int(px - half)), min(W, int(px + half) + 1)
                y0, y1 = max(0, int(py - half)), min(H, int(py + half) + 1)
                if x0 >= x1 or y0 >= y1:
                    continue
                if pics is None:
                    blur = self.CORPSE_RES * math.hypot(sigma, 0.4 / scale)
                    pics = [fast_blur(self.corpse[kind], blur) for kind in kinds]
                qx, qy = px - x0, py - y0
                M = np.array([[k * c, k * s, 0.5 * n - k * (c * qx + s * qy)], [-k * s, k * c, 0.5 * n + k * (s * qx - c * qy)]])
                yield (slice(y0, y1), slice(x0, x1)), *(
                    cv2.warpAffine(p, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for p in pics)


class Scene:
    """Draws one field of view of a culture; caches what the channels share."""

    def __init__(self, culture: cu.Culture, seed: int):
        self.c = culture
        self.seed = int(seed)
        rng = np.random.default_rng(int(seed) * 15485863 + 5)
        self.dirt = Dirt(culture.W, culture.H, seed, culture)
        # Fine cytoplasmic grain (ribosomes, ER, vesicles) and chromatin: small periodic tiles
        self.grain_period = culture.W / max(1, round(culture.W / 128.0)), culture.H / max(1, round(culture.H / 128.0))
        n = 384
        g = 0.75 * cu.noise_tile(rng, (n, n), 1.9) + 0.65 * cu.noise_tile(rng, (n, n), 4.2)
        self.grain = cu.Churn(g / g.std(), 5.0, rng)
        c = 0.55 * cu.noise_tile(rng, (n, n), 2.8) + 0.85 * cu.noise_tile(rng, (n, n), 7.0)
        c = np.tanh(c / c.std() * 0.9)
        self.chromatin = cu.Churn((c / c.std()).astype(F32), 90.0, rng)
        self.level = 19.0 * np.exp(rng.normal(0.0, 0.22, len(culture.kind)))
        self.tilt = rng.normal(0.0, 0.16, 2)
        self._light(rng)
        self._geo: tuple | None = None
        self.version = 0
        self.psf_mult = 1.0         # < 1 for confocal and STED
        self.sectioning = 0.0       # how much out-of-focus light is rejected

    def step(self, dt: float, alive: float | None = None) -> None:
        """``dt`` seconds pass; ``alive`` of them count for processes that need living cells."""
        alive = dt if alive is None else alive
        self.grain.step(alive)
        self.chromatin.step(alive)
        self.dirt.step(dt)
        self.version += 1

    # ── Things that belong to the microscope and not to the sample ───────────

    def _light(self, rng: np.random.Generator) -> None:
        n = 512
        ax = np.linspace(-1.0, 1.0, n, dtype=F32)
        x, y = np.meshgrid(ax, ax)
        cx, cy = rng.normal(0.0, 0.16, 2)
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        slow = cv2.resize(rng.normal(0.0, 1.0, (5, 5)).astype(F32), (n, n), interpolation=cv2.INTER_CUBIC)
        gx, gy = rng.normal(0.0, 0.035, 2)
        phase = 1.0 - 0.085 * r2 + gx * x + gy * y + 0.010 * slow
        # Dust close to an image plane: soft discs and rings that stay put when the stage moves
        dust = np.zeros((n, n), dtype=F32)
        for _ in range(int(rng.integers(5, 9))):
            u, v = rng.uniform(0, n, 2)
            r = rng.uniform(4.0, 17.0)
            d = np.hypot((x + 1) * n / 2 - u, (y + 1) * n / 2 - v)
            disc = 1.0 / (1.0 + np.exp((d - r) / (0.16 * r + 0.8)))
            ring = np.exp(-0.5 * ((d - r) / (0.14 * r + 0.8)) ** 2)
            dust += rng.uniform(0.020, 0.055) * (0.9 * ring - 0.45 * disc)
        hair = np.zeros((n, n), dtype=F32)
        p = rng.uniform(60, n - 60, 2)
        a = rng.uniform(0, 2 * np.pi)
        pts = [p]
        for _ in range(26):
            a += rng.normal(0.0, 0.16)
            pts.append(pts[-1] + 3.5 * np.array([math.cos(a), math.sin(a)]))
        cv2.polylines(hair, [np.rint(np.array(pts) * 16).astype(np.int32)], False, 1.0, 2, cv2.LINE_AA, 4)
        phase *= 1.0 - dust - 0.070 * cv2.GaussianBlur(hair, (0, 0), 2.6)
        self.light_tx = phase.astype(F32)
        cx, cy = rng.normal(0.0, 0.18, 2)
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        self.light_epi = (np.exp(-0.13 * r2) * (1.0 + 0.010 * slow)).astype(F32)

    @staticmethod
    def fit(field: np.ndarray, H: int, W: int) -> np.ndarray:
        return field if field.shape == (H, W) else cv2.resize(field, (W, H), interpolation=cv2.INTER_LINEAR)

    def psf(self, mag: int) -> float:
        return self.psf_mult * optics.psf_sigma(mag)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _tile(self, tile: np.ndarray, period: tuple[float, float], ox, oy, scale, H, W) -> np.ndarray:
        """Resample a periodic tile of world size ``period`` to the field of view."""
        ny, nx = tile.shape
        f = int(nx / period[0] / scale + 0.5)
        if f > 1:                   # minified: average first, otherwise the grain aliases
            nx, ny = nx // f, ny // f
            tile = cv2.resize(tile, (nx, ny), interpolation=cv2.INTER_AREA)
        kx, ky = nx / period[0], ny / period[1]        # samples per world px
        i0, j0 = int(math.floor(ox * kx)) - 2, int(math.floor(oy * ky)) - 2
        cols = np.arange(i0, i0 + int(math.ceil(W / scale * kx)) + 6) % nx
        rows = np.arange(j0, j0 + int(math.ceil(H / scale * ky)) + 6) % ny
        crop = tile.take(rows, axis=0).take(cols, axis=1)
        M = np.array([[kx / scale, 0.0, ox * kx - i0 + 0.5 * kx / scale - 0.5],
                      [0.0, ky / scale, oy * ky - j0 + 0.5 * ky / scale - 0.5]])
        flags = (cv2.INTER_LINEAR if kx / scale > 0.45 else cv2.INTER_CUBIC) | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(crop, M, (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE)

    def _visible(self, x, y, reach, view):
        """Pixel positions of all periodic images inside the view: ``(index, px, py)``."""
        ox, oy, scale, H, W = view
        c = self.c
        reach = np.broadcast_to(np.asarray(reach, float), np.shape(x))
        idx, px, py = [], [], []
        u = (np.asarray(x) - ox) % c.W
        v = (np.asarray(y) - oy) % c.H
        for s in range(-1, int(W / scale / c.W) + 2):
            for t in range(-1, int(H / scale / c.H) + 2):
                a, b = u + s * c.W, v + t * c.H
                m = np.flatnonzero((a > -reach) & (a < W / scale + reach) & (b > -reach) & (b < H / scale + reach))
                if len(m):
                    idx.append(m)
                    px.append(a[m] * scale - 0.5)
                    py.append(b[m] * scale - 0.5)
        if not idx:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        return np.concatenate(idx), np.concatenate(px), np.concatenate(py)

    # ── Shared geometry ──────────────────────────────────────────────────────

    def geometry(self, view, focus: float, mag: int) -> dict:
        """Everything the channels have in common for this view, time and focus."""
        key = (self.version, focus, mag, *view)
        if self._geo is not None and self._geo[0] == key:
            return self._geo[1]
        c = self.c
        ox, oy, scale, H, W = view
        z = lambda: np.zeros((H, W), dtype=F32)
        b1, b2, bg = (np.empty((H, W), dtype=F32) for _ in range(3))
        own = np.empty((H, W), dtype=np.int32)
        step = 3.0 if scale < 1.5 else 2.4 if scale < 3.0 else 1.5
        raster_cells(ox, oy, scale, c.ex, c.ey, c.skin, c.kind, c.warp, c.W, c.H, step, b1, b2, bg, own)
        world = (c.W, c.H)
        patchy = self._tile(c.patchy.now, world, ox, oy, scale, H, W)
        lumen = self._tile(c.lumen.now, world, ox, oy, scale, H, W)
        grain = self._tile(self.grain.now, self.grain_period, ox, oy, scale, H, W)
        thick, edge, free, tube = (np.empty((H, W), dtype=F32) for _ in range(4))
        shape_layer(b1, b2, bg, own, c.top, lumen, patchy, thick, edge, free, tube)

        body, rim, chro, nucl = z(), z(), z(), z()
        i, px, py = self._visible(c.nx, c.ny, 1.3 * c.nr + 2.0, view)
        raster_nuclei(px, py, c.nrad[i], c.nang[i], self.chromatin.now, c.ntex[i], scale, body, rim, chro)
        blur = optics.blur_per_px(mag)
        s0 = self.psf(mag)
        q = c.nucleoli[i]
        co, si = np.cos(c.nang[i])[:, None], np.sin(c.nang[i])[:, None]
        nr = c.nr[i][:, None]
        qx = px[:, None] + scale * nr * (co * q[..., 0] - si * q[..., 1])
        qy = py[:, None] + scale * nr * (si * q[..., 0] + co * q[..., 1])
        m = q[..., 3] > 0.0
        dz = (c.nz[i][:, None] + 0.42 * nr * q[..., 2] - focus)[m]
        rad = q[..., 3][m]
        sig = np.hypot(s0 + 0.35, 0.6 * blur * dz)
        # Two or three lobes each: nucleoli are lumpy, not round
        turn = (c.nang[i][:, None] + 9.0 * q[..., 0] + 5.0 * q[..., 2])[m]
        for grow, off, a in ((1.0, 0.0, 0.0), (0.72, 0.75, 0.0), (0.55, 0.95, 2.2)):
            optics.stamp_balls(nucl, qx[m] + scale * off * rad * np.cos(turn + a), qy[m] + scale * off * rad * np.sin(turn + a),
                               grow * rad, sig, np.full(len(rad), 0.46), scale, optics.ball_table())

        mito = z()
        j, mx, my = self._visible(c.mx, c.my, 8.0, view)
        dz = c.mz[j] * 0.75 * c.top[c.mcell[j]] - focus
        sig = np.sqrt((0.85 * c.mhalf[j, 1]) ** 2 + s0 ** 2 + (0.5 * blur * dz) ** 2)
        amp = c.mdark[j] * (c.mhalf[j, 1] / sig) ** 1.3
        optics.stamp_rods(mito, own, mx, my, c.mang[j] + c.mspin[j], c.mhalf[j, 0], sig, c.mbend[j], amp, c.mcell[j], scale)

        geo = dict(own=own, thick=thick, edge=edge, free=free, tube=tube, patchy=patchy, lumen=lumen, grain=grain,
                   body=body, rim=rim, chro=chro, nucl=nucl, mito=mito, nuclei=(i, px, py))
        self._geo = (key, geo)
        return geo

    # ── Transmitted light ────────────────────────────────────────────────────

    def optical_path(self, view, focus: float, mag: int) -> np.ndarray:
        g = self.geometry(view, focus, mag)
        opd = np.empty(g["own"].shape, dtype=F32)
        compose_phase(g["own"], g["edge"], g["free"], g["thick"], g["tube"], g["body"], g["rim"], g["chro"], g["nucl"],
                      g["mito"], g["grain"], g["patchy"], self.c.density, 0.85, opd)
        return opd

    def beads(self, view, focus: float, mag: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
        """Transmitted image (relative intensity) and coverage of droplets, debris and dead cells."""
        c = self.c
        _, _, scale, H, W = view
        prod = np.ones((H, W), dtype=F32)
        cover = np.zeros((H, W), dtype=F32)
        table = optics.bead_table(mag, mode)
        i, px, py = self._visible(c.x, c.y, optics.extent(c.r), view)
        order = np.argsort(c.z[i], kind="stable")
        i, px, py = i[order], px[order], py[order]
        one = np.ones(len(i))
        optics.stamp_beads(prod, cover, px, py, c.r[i], c.z[i] - focus, one, one, *self.tilt, scale, table)
        none = np.zeros_like(cover)
        d = self.dirt
        for part, stretch in ((d.fixed, 1.0), (d.float, 2.2)):
            j, qx, qy = self._visible(part[:, 0], part[:, 1], stretch * optics.extent(part[:, 3]), view)
            optics.stamp_beads(prod, none, qx, qy, part[j, 3], part[j, 2] - focus, part[j, 4],
                               np.full(len(j), stretch), *self.tilt, scale, table)
        blur = 0.5 + 0.35 * optics.blur_per_px(mag) * abs(d.CORPSE_Z - focus)
        for at, dead, hide in d.corpse_pictures(view, blur, mode, "inside"):
            cover[at] = np.maximum(cover[at], hide)
            prod[at] *= F32(1.0) + dead
        return prod, cover

    def relief(self, view, focus: float, mag: int) -> tuple[np.ndarray, np.ndarray]:
        """Optical path and scattering of the whole layer including droplets."""
        c = self.c
        _, _, scale, H, W = view
        opd = self.optical_path(view, focus, mag)
        lens = np.zeros((H, W), dtype=F32)
        i, px, py = self._visible(c.x, c.y, c.r + 8.0, view)
        sig = np.hypot(0.45, 0.5 * optics.blur_per_px(mag) * (c.z[i] - focus))
        optics.stamp_balls(lens, px, py, c.r[i], sig, 0.17 * c.r[i], scale, optics.ball_table())
        d = self.dirt
        j, qx, qy = self._visible(d.fixed[:, 0], d.fixed[:, 1], d.fixed[:, 3] + 8.0, view)
        optics.stamp_balls(lens, qx, qy, d.fixed[j, 3], np.full(len(j), 0.8), 0.4 * d.fixed[j, 4], scale, optics.ball_table())
        for at, dead in d.corpse_pictures(view, 0.4, "thick"):
            lens[at] += F32(1.1) * dead
        return opd + lens, lens

    def labels(self, view, mag: int, r_min: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Label images of cells, nuclei and droplets larger than ``r_min`` for one view."""
        c = self.c
        _, _, scale, H, W = view
        g = self.geometry(view, FOCUS_HEIGHT, mag)
        cells = np.where(g["free"] > 0.0, g["own"] + 1, 0).astype(np.int32)
        cells[cells > c.n_cells] = 0
        nuclei = np.zeros((H, W), dtype=np.int32)
        ang = 2 * np.pi * np.arange(cu.N_ANG) / cu.N_ANG
        for k, u, v in zip(*g["nuclei"]):
            pts = np.column_stack([u + scale * c.nrad[k] * np.cos(ang), v + scale * c.nrad[k] * np.sin(ang)])
            cv2.fillPoly(nuclei, [np.rint(pts * 16).astype(np.int32)], int(k) + 1, cv2.LINE_8, 4)
        droplets = np.zeros((H, W), dtype=np.int32)
        i, px, py = self._visible(c.x, c.y, c.r, view)
        for k in np.argsort(c.z[i], kind="stable"):
            if c.r[i[k]] >= r_min:
                cv2.circle(droplets, (int(round(px[k] * 16)), int(round(py[k] * 16))), int(round(c.r[i[k]] * scale * 16)),
                           int(i[k]) + 1, -1, cv2.LINE_8, 4)
        return cells, nuclei, droplets

    def phase_contrast(self, view, focus: float, mag: int, background: float = 124.0) -> np.ndarray:
        _, _, scale, H, W = view
        opd = self.optical_path(view, focus, mag)
        prod, cover = self.beads(view, focus, mag, "phase")
        dz = abs(focus - FOCUS_HEIGHT)
        s = scale * math.hypot(1.15 * self.psf(mag), 0.55 * optics.blur_per_px(mag) * max(dz - 3.0, 0.0))
        near = fast_blur(opd, s)
        # The phase ring is not a point: slowly varying path differences are lost and
        # reappear as a halo around everything thick
        halo = 0.55 * fast_blur(opd, 5.0 * scale) + 0.45 * fast_blur(opd, 15.0 * scale)
        d = (near - F32(0.86) * halo) * F32(1.55)
        detail = np.where(d > 0.0, -F32(0.80) * np.tanh(d * F32(1.05)), F32(1.05) * np.tanh(-d * F32(0.95)))
        # A lens in the light path hides the structures behind it
        detail *= F32(1.0) - F32(0.9) * cover
        return shoulder(F32(background) * (F32(1.0) + detail) * prod, 175.0, 72.0)

    def brightfield(self, view, focus: float, mag: int, background: float = 190.0) -> np.ndarray:
        _, _, scale, H, W = view
        opd = self.optical_path(view, focus, mag)
        prod, cover = self.beads(view, focus, mag, "brightfield")
        dz = focus - FOCUS_HEIGHT
        s = scale * math.hypot(1.1 * self.psf(mag), 0.5 * optics.blur_per_px(mag) * max(abs(dz) - 2.0, 0.0))
        near = fast_blur(opd, s)
        # Weak phase objects are nearly invisible in focus and gain contrast, of opposite
        # sign, on either side of it (transport of intensity)
        lap = near - fast_blur(near, 1.6 * scale * (1.0 + 0.05 * abs(dz)))
        detail = lap * F32(0.10 - 0.085 * dz) - F32(0.05) * (near - F32(0.8)) * F32(0.35)
        detail = np.clip(detail, -0.35, 0.35) * (F32(1.0) - F32(0.9) * cover)
        return shoulder(F32(background) * (F32(1.0) + detail) * prod, 205.0, 44.0)

    # ── Fluorescence ─────────────────────────────────────────────────────────

    def _droplet_light(self, view, focus: float, mag: int) -> np.ndarray:
        c = self.c
        _, _, scale, H, W = view
        img = np.zeros((H, W), dtype=F32)
        dz = c.z - focus
        sig = np.hypot(1.15 * self.psf(mag), optics.blur_per_px(mag) * np.maximum(np.abs(dz) - 0.35 * c.r, 0.0) * 0.62)
        i, px, py = self._visible(c.x, c.y, c.r + 3.2 * sig, view)
        reject = 1.0 / (1.0 + self.sectioning * 0.12 * np.maximum(np.abs(dz) - 0.5 * c.r, 0.0) ** 2)
        # Thickness makes big droplets brighter, reabsorption keeps that in check
        amp = 52.0 * c.stain * c.r ** 0.30 * np.minimum(c.r / 0.7, 1.0) ** 0.6 * reject
        optics.stamp_balls(img, px, py, c.r[i], sig[i], amp[i], scale, optics.ball_table())
        return img

    def bodipy(self, view, focus: float, mag: int) -> np.ndarray:
        g = self.geometry(view, focus, mag)
        c = self.c
        _, _, scale, H, W = view
        cyt = np.empty((H, W), dtype=F32)
        compose_cytosol(g["own"], g["edge"], g["free"], g["thick"], g["body"], g["rim"], g["mito"], g["grain"], g["patchy"],
                        self.level.astype(F32), cyt)
        dz = abs(focus - FOCUS_HEIGHT)
        cyt = fast_blur(cyt, scale * math.hypot(0.9, 0.5 * optics.blur_per_px(mag) * dz))
        img = self._droplet_light(view, focus, mag)
        d = self.dirt
        table = optics.ball_table()
        f = d.fixed[d.glow]
        j, px, py = self._visible(f[:, 0], f[:, 1], f[:, 3] + 14.0, view)
        optics.stamp_balls(img, px, py, f[j, 3], np.hypot(self.psf(mag), 0.6 * optics.blur_per_px(mag) * (f[j, 2] - focus)),
                           55.0 * f[j, 4], scale, table)
        for at, dead in d.corpse_pictures(view, 0.5 + 0.45 * optics.blur_per_px(mag) * abs(d.CORPSE_Z - focus), "thick"):
            img[at] += F32(52.0) * dead
        # Widefield: light from above and below the focal plane spreads over the neighbourhood
        haze = F32(1.0 - self.sectioning) * (F32(0.075) * fast_blur(img, 6.0 * scale) + F32(0.085) * fast_blur(img, 22.0 * scale))
        img = img + cyt + haze + F32(2.0)
        # Soft shoulder instead of a clipped highlight
        return shoulder(img, 165.0, 78.0)

    def dapi(self, view, focus: float, mag: int) -> np.ndarray:
        g = self.geometry(view, focus, mag)
        c = self.c
        _, _, scale, H, W = view
        i, px, py = g["nuclei"]
        level = np.zeros((H, W), dtype=F32)
        disc = g["body"] > 0.0
        # Per-nucleus DNA content, painted into the discs
        for k, u, v in zip(i, px, py):
            r = 1.2 * c.nr[k] * scale + 2
            x0, x1, y0, y1 = max(0, int(u - r)), min(W, int(u + r) + 1), max(0, int(v - r)), min(H, int(v + r) + 1)
            if x1 > x0 and y1 > y0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                near = (xx - u) ** 2 + (yy - v) ** 2 < r * r
                level[y0:y1, x0:x1][near & disc[y0:y1, x0:x1]] = c.ndna[k]
        b = g["body"]
        img = level * (F32(0.30) * np.minimum(b * F32(2.2), F32(1.0)) + F32(0.70) * b)
        img *= F32(1.0) + F32(0.21) * g["chro"] + F32(0.05) * g["patchy"]
        img += level * F32(0.10) * g["rim"] * (b > 0.0)
        img *= F32(1.0) - F32(0.72) * np.minimum(g["nucl"], F32(1.0))
        s0, k = self.psf(mag), optics.blur_per_px(mag)
        dz = abs(focus - 0.46 * cu.HEIGHT)
        sharp = fast_blur(img, scale * math.hypot(1.0 * s0 + 0.12, 0.7 * k * max(dz - 1.5, 0.0)))
        soft = fast_blur(img, scale * (2.2 + 0.6 * k * dz))
        w = F32(0.34 * (1.0 - self.sectioning))
        out = F32(155.0) * ((F32(1.0) - w) * sharp + w * soft) + F32(9.0 * (1.0 - self.sectioning)) * fast_blur(img, 11.0 * scale)
        # Faint autofluorescence of the cytoplasm and of the lipid (retinoids)
        auto = F32(2.6) * g["thick"] * (F32(1.0) + F32(0.25) * g["patchy"]) + F32(0.028) * self._droplet_light(view, focus, mag)
        d = self.dirt
        extra = np.zeros((H, W), dtype=F32)
        table = optics.ball_table()
        f = d.fixed[~d.glow][::2]
        j, qx, qy = self._visible(f[:, 0], f[:, 1], f[:, 3] + 14.0, view)
        optics.stamp_balls(extra, qx, qy, f[j, 3], np.hypot(s0, 0.6 * k * (f[j, 2] - focus)), 14.0 * f[j, 4], scale, table)
        # Clumps of condensed chromatin in the dead cell
        for at, dead in d.corpse_pictures(view, 0.6 + 0.5 * k * abs(d.CORPSE_Z - focus), "dna"):
            extra[at] += F32(150.0) * dead
        return out + auto + extra + F32(1.6)

    def membrane(self, view, focus: float, mag: int) -> np.ndarray:
        g = self.geometry(view, focus, mag)
        c = self.c
        _, _, scale, H, W = view
        dz = abs(focus - FOCUS_HEIGHT)
        s = math.hypot(self.psf(mag), 0.45 * optics.blur_per_px(mag) * max(dz - 4.0, 0.0))
        img = np.empty((H, W), dtype=F32)
        compose_membrane(g["own"], g["edge"], g["free"], g["thick"], g["tube"], g["body"], g["grain"], g["patchy"], g["lumen"], s, img)
        # Lipid excludes the marker: droplets are holes in the haze of the surface membrane
        hole = np.zeros((H, W), dtype=F32)
        i, px, py = self._visible(c.x, c.y, c.r + 6.0, view)
        sig = np.hypot(self.psf(mag) + 0.3, 0.5 * optics.blur_per_px(mag) * (c.z[i] - focus))
        optics.stamp_balls(hole, px, py, c.r[i], sig, 0.030 * c.r[i], scale, optics.ball_table())
        inside = np.minimum(np.maximum(g["edge"] - F32(1.5), 0.0) * F32(0.4), F32(1.0))
        img *= F32(1.0) - np.minimum(hole, F32(0.6)) * inside
        # Endocytic vesicles and lysosomes carry some of the marker
        ves = np.zeros((H, W), dtype=F32)
        k = np.flatnonzero(c.mhalf[:, 0] < 0.5)
        j, px, py = self._visible(c.mx[k], c.my[k], 6.0, view)
        k = k[j]
        z = c.mz[k] * 0.75 * c.top[c.mcell[k]] - focus
        sig = np.sqrt((0.6 * c.mhalf[k, 1]) ** 2 + self.psf(mag) ** 2 + (0.5 * optics.blur_per_px(mag) * z) ** 2)
        optics.stamp_rods(ves, g["own"], px, py, c.mang[k], c.mhalf[k, 0], sig, c.mbend[k],
                          26.0 * c.mdark[k] ** 2 * (0.6 * c.mhalf[k, 1] / sig) ** 1.5, c.mcell[k], scale)
        img += ves
        d = self.dirt
        for at, dead in d.corpse_pictures(view, 0.5 + 0.45 * optics.blur_per_px(mag) * abs(d.CORPSE_Z - focus), "thick"):
            img[at] += F32(38.0) * dead
        img = fast_blur(img, max(0.35, 0.35 * s * scale))
        return img + F32(0.17 * (1.0 - self.sectioning)) * fast_blur(img, 9.0 * scale) + F32(2.0)
