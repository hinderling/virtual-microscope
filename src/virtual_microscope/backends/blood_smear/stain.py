"""Wright-Giemsa stain: bodies on the slide -> optical density of the dried film.

Everything is drawn as *amount of dye* into an array ``(H, W, 6)``:
``0-2`` optical density in R, G, B (adds up where bodies overlap, Beer-Lambert),
``3`` optical path difference (makes edges and granules refractile out of focus),
``4`` membrane dye, ``5`` DNA dye. All three channels of the backend and the
transmitted-light modalities of the modular rig read this one description.

Coordinates are world units; ``scale`` is pixels per unit.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .smear import (
    L_ASYM, L_ASYMANG, L_EDGE, L_MOTTLE, L_OPD, L_OX, L_OY, L_PALLOR, L_PANG, L_PASP,
    L_PIN, L_POUT, L_RIM, L_TARGET, L_THICK, L_TU, L_TV, L_WET, fast_atan2, outline_radius,
)

TEX = 512  # texture size; periodic
TEX_PER_UNIT = 8.0  # texture pixels per world unit at natural size


def make_textures(seed: int) -> np.ndarray:
    """Three periodic, isotropic noise fields: clouds, grain and fine dust."""
    rng = np.random.default_rng([seed, 5150])
    f = np.hypot(np.fft.fftfreq(TEX)[:, None], np.fft.rfftfreq(TEX)[None])
    out = np.empty((TEX, TEX, 3), np.float32)
    for c, (longest, shortest) in enumerate(((64, 15), (11, 4.2), (5.5, 2.6))):
        band = np.exp(-(1.0 / longest / np.maximum(f, 1e-9)) ** 4) * np.exp(-(f * shortest) ** 4)
        n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((TEX, TEX))) * band / np.sqrt(np.maximum(f, 1e-4)), (TEX, TEX))
        out[..., c] = (n - n.mean()) / n.std()
    return out


@njit(cache=True, nogil=True, inline="always")
def tex3(T, u, v):
    """Bilinear fetch of the three noise fields at texture pixel (u, v)."""
    n = T.shape[0]
    fu, fv = np.floor(u), np.floor(v)
    a, b = np.float32(u - fu), np.float32(v - fv)
    i, j = int(fu) % n, int(fv) % n
    i1, j1 = (i + 1) % n, (j + 1) % n
    w00, w01 = (1 - a) * (1 - b), a * (1 - b)
    w10, w11 = (1 - a) * b, a * b
    return (T[j, i, 0] * w00 + T[j, i1, 0] * w01 + T[j1, i, 0] * w10 + T[j1, i1, 0] * w11,
            T[j, i, 1] * w00 + T[j, i1, 1] * w01 + T[j1, i, 1] * w10 + T[j1, i1, 1] * w11,
            T[j, i, 2] * w00 + T[j, i1, 2] * w01 + T[j1, i, 2] * w10 + T[j1, i1, 2] * w11)


@njit(cache=True, nogil=True, inline="always")
def sstep(a, b, x):
    t = (x - a) / (b - a)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True, inline="always")
def bump(x):
    """Bell curve of unit height and half-width ~0.64, cheaper than exp."""
    q = 1.0 + x * x
    return 1.0 / (q * q)


@njit(cache=True, nogil=True)
def raster_film(out, x0, y0, scale, coarse, gx0, gy0, step, tint, T):
    """Dried plasma: a barely tinted, faintly grainy film on the glass."""
    H, W = out.shape[:2]
    ch, cw = coarse.shape
    for iy in range(H):
        wy = y0 + (iy + 0.5) / scale
        gy = (wy - gy0) / step
        j = min(max(int(gy), 0), ch - 2)
        fy = gy - j
        for ix in range(W):
            wx = x0 + (ix + 0.5) / scale
            gx = (wx - gx0) / step
            i = min(max(int(gx), 0), cw - 2)
            fx = gx - i
            film = ((coarse[j, i] * (1 - fx) + coarse[j, i + 1] * fx) * (1 - fy)
                    + (coarse[j + 1, i] * (1 - fx) + coarse[j + 1, i + 1] * fx) * fy)
            a, b, _ = tex3(T, wx * 5.3 + wy * 1.1, wy * 5.3 - wx * 1.1)
            film *= 1.0 + 0.16 * a + 0.13 * b
            if film < 0.0:
                film = 0.0
            out[iy, ix, 0] += film * tint[0]
            out[iy, ix, 1] += film * tint[1]
            out[iy, ix, 2] += film * tint[2]
            out[iy, ix, 3] += 0.10 * film


@njit(cache=True, nogil=True)
def raster_red(out, x0, y0, scale, x, y, R, look, dye, T):
    """Red cells: biconcave discs whose haemoglobin dried a little unevenly."""
    H, W = out.shape[:2]
    aa = 0.5 / scale
    for c in range(len(x)):
        L = look[c]
        rmax = 0.0
        for k in range(R.shape[1]):
            rmax = max(rmax, R[c, k])
        rmax += 2 * aa
        ix0, ix1 = max(0, int((x[c] - rmax - x0) * scale)), min(W, int((x[c] + rmax - x0) * scale) + 1)
        iy0, iy1 = max(0, int((y[c] - rmax - y0) * scale)), min(H, int((y[c] + rmax - y0) * scale) + 1)
        cp, sp = np.cos(L[L_PANG]), np.sin(L[L_PANG])
        ca, sa = np.cos(L[L_ASYMANG]) * L[L_ASYM], np.sin(L[L_ASYMANG]) * L[L_ASYM]
        tu, tv = L[L_TU] * TEX, L[L_TV] * TEX
        w = L[L_EDGE] + aa
        wet = L[L_WET]
        stick = 0.78 + 0.44 * L[L_TV]  # how much membrane dye this cell took up
        for iy in range(iy0, iy1):
            dy = y0 + (iy + 0.5) / scale - y[c]
            for ix in range(ix0, ix1):
                dx = x0 + (ix + 0.5) / scale - x[c]
                r = np.sqrt(dx * dx + dy * dy)
                if r > rmax:
                    continue
                Rt = outline_radius(R, c, fast_atan2(dy, dx))
                s = Rt - r
                if s <= -aa:
                    continue
                cloud, grain, fine = tex3(T, tu + dx * TEX_PER_UNIT, tv + dy * TEX_PER_UNIT)
                e = sstep(0.0, 1.0, (s + aa) / w)
                rho = r / Rt
                h = e * (0.84 + 0.16 * sstep(0.0, 0.32, 1.0 - rho))
                u, v = dx / Rt, dy / Rt
                pu, pv = u - L[L_OX], v - L[L_OY]
                qa, qb = pu * cp + pv * sp, (pv * cp - pu * sp) * L[L_PASP]
                q = np.sqrt(qa * qa + qb * qb) * (1.0 + 0.030 * cloud)
                lean = 1.5 * (ca * u + sa * v) / max(rho, 0.1)  # the window has a sharper side
                core = 1.0 - sstep(min(L[L_PIN] + max(lean, 0.0), 0.9 * L[L_POUT]), L[L_POUT], q)
                h *= 1.0 - L[L_PALLOR] * core
                if L[L_TARGET] > 0.0:
                    h += e * L[L_TARGET] * (1.0 - sstep(0.2 * L[L_PIN], 0.86 * L[L_PIN], q))
                h *= 1.0 + ca * u + sa * v
                h += e * L[L_RIM] * bump((s - 0.55) / 0.55)
                h *= 1.0 + L[L_MOTTLE] * (0.75 * cloud + 0.45 * grain + 0.25 * fine)
                path = h
                if wet > 0.0:  # water trapped while drying: a hard-edged refractile hole
                    lump, bead, _ = tex3(T, tv + dx * 3.2, tu + dy * 3.2)
                    qe = q * (1.0 + 0.24 * lump + 0.05 * bead)
                    lim = L[L_POUT] * 0.72
                    hole = 1.0 - sstep(lim, lim + 0.07 + 0.18 * aa, qe)
                    h *= 1.0 - 0.80 * wet * hole
                    h += 0.34 * wet * bump((qe - lim - 0.05) / 0.06)
                    path = h + wet * hole * (1.0 + 0.30 * bead)
                h *= L[L_THICK]
                out[iy, ix, 0] += h * dye[c, 0]
                out[iy, ix, 1] += h * dye[c, 1]
                out[iy, ix, 2] += h * dye[c, 2]
                out[iy, ix, 3] += 0.62 * path * L[L_OPD]
                out[iy, ix, 4] += stick * (e * (0.11 + 0.05 * h) * (1.0 + 0.25 * cloud)
                                           + 0.60 * bump((s - 0.42) / 0.55) * max(0.3, 1.0 + 0.20 * cloud + 0.10 * grain))


@njit(cache=True, nogil=True)
def raster_spindles(out, x0, y0, scale, x, y, discs, look, dye, T):
    """Sickled cells: a bent spindle of polymerised haemoglobin, dense, no pallor."""
    H, W = out.shape[:2]
    aa = 0.5 / scale
    m = discs.shape[1]
    for c in range(len(x)):
        lo_x = lo_y = 1e9
        hi_x = hi_y = -1e9
        wide = 0.0
        for k in range(m):
            a, b, r = x[c] + discs[c, k, 0], y[c] + discs[c, k, 1], discs[c, k, 2] + 1.0 + aa
            lo_x, hi_x = min(lo_x, a - r), max(hi_x, a + r)
            lo_y, hi_y = min(lo_y, b - r), max(hi_y, b + r)
            wide = max(wide, discs[c, k, 2])
        ix0, ix1 = max(0, int((lo_x - x0) * scale)), min(W, int((hi_x - x0) * scale) + 1)
        iy0, iy1 = max(0, int((lo_y - y0) * scale)), min(H, int((hi_y - y0) * scale) + 1)
        tu, tv = look[c, L_TU] * TEX, look[c, L_TV] * TEX
        ew = 0.8 * look[c, L_EDGE] + aa
        for iy in range(iy0, iy1):
            dy = y0 + (iy + 0.5) / scale - y[c]
            for ix in range(ix0, ix1):
                dx = x0 + (ix + 0.5) / scale - x[c]
                s = -1e9
                for k in range(m):
                    a, b = dx - discs[c, k, 0], dy - discs[c, k, 1]
                    s = max(s, discs[c, k, 2] - np.sqrt(a * a + b * b))
                if s <= -aa:
                    continue
                cloud, grain, fine = tex3(T, tu + dx * TEX_PER_UNIT, tv + dy * TEX_PER_UNIT)
                e = sstep(0.0, 1.0, (s + aa) / ew)
                h = e * (0.90 + 0.22 * sstep(0.0, 1.0, s / wide))
                h += e * look[c, L_RIM] * bump((s - 0.5) / 0.5)
                h *= 1.0 + 0.06 * cloud + 0.04 * grain + 0.02 * fine
                h *= look[c, L_THICK]
                for q in range(3):
                    out[iy, ix, q] += h * dye[c, q]
                out[iy, ix, 3] += 0.75 * h
                out[iy, ix, 4] += e * 0.14 + 0.62 * bump((s - 0.40) / 0.52)


@njit(cache=True, nogil=True)
def raster_dots(out, x0, y0, scale, dots):
    """Inclusions in red cells. dots: x, y, radius, OD r, g, b, DNA."""
    H, W = out.shape[:2]
    aa = 0.5 / scale
    for c in range(len(dots)):
        x, y, r = dots[c, 0], dots[c, 1], dots[c, 2]
        m = r + aa
        for iy in range(max(0, int((y - m - y0) * scale)), min(H, int((y + m - y0) * scale) + 1)):
            dy = y0 + (iy + 0.5) / scale - y
            for ix in range(max(0, int((x - m - x0) * scale)), min(W, int((x + m - x0) * scale) + 1)):
                dx = x0 + (ix + 0.5) / scale - x
                e = sstep(0.0, 1.0, (r - np.sqrt(dx * dx + dy * dy) + aa) / (0.6 * r + aa))
                if e > 0.0:
                    for q in range(3):
                        out[iy, ix, q] += e * dots[c, 3 + q]
                    out[iy, ix, 3] += 0.2 * e
                    out[iy, ix, 5] += e * dots[c, 6]


@njit(cache=True, nogil=True)
def raster_blobs(out, x0, y0, scale, x, y, R, body, grain_od, look, T):
    """Platelets (pale matrix, purple granules in the middle), stain grains, dust."""
    H, W = out.shape[:2]
    aa = 0.5 / scale
    for c in range(len(x)):
        rmax = 0.0
        for k in range(R.shape[1]):
            rmax = max(rmax, R[c, k])
        halo = look[c, 2]
        ew = look[c, 4]
        ew = min(ew, 0.8 * rmax) + aa
        reach = rmax * (1.55 if halo > 0 else 1.0) + 2 * aa
        tu, tv = look[c, 0] * TEX, look[c, 1] * TEX
        granular = grain_od[c, 1] > 0.0
        for iy in range(max(0, int((y[c] - reach - y0) * scale)), min(H, int((y[c] + reach - y0) * scale) + 1)):
            dy = y0 + (iy + 0.5) / scale - y[c]
            for ix in range(max(0, int((x[c] - reach - x0) * scale)), min(W, int((x[c] + reach - x0) * scale) + 1)):
                dx = x0 + (ix + 0.5) / scale - x[c]
                r = np.sqrt(dx * dx + dy * dy)
                if r > reach:
                    continue
                Rt = outline_radius(R, c, fast_atan2(dy, dx))
                s = Rt - r
                if halo > 0.0:  # a platelet on a red cell keeps the stain off around it
                    k = 1.0 - halo * (1.0 - sstep(1.02, 1.5, r / Rt))
                    for q in range(3):
                        out[iy, ix, q] *= k
                if s <= -aa:
                    continue
                cloud, grain, fine = tex3(T, tu + dx * 5.0, tv + dy * 5.0)
                e = sstep(0.0, 1.0, (s + aa) / ew)
                b = e * (1.0 + 0.20 * cloud + 0.10 * grain)
                g = 0.0
                if granular:
                    g = e * sstep(-0.7, 1.4, 0.32 * grain + 0.70 * cloud + 2.0 * (0.62 - r / Rt))
                for q in range(3):
                    out[iy, ix, q] += b * body[c, q] + g * grain_od[c, q]
                out[iy, ix, 3] += look[c, 3] * (e + 0.6 * g)
                if granular:
                    out[iy, ix, 4] += 0.55 * e
