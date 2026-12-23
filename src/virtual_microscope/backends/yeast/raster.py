"""Turns colony state into optical fields, pixel by pixel.

Every cell is a pair of slightly irregular ellipsoids (body and bud) joined by a
smooth neck. For each pixel we need the length of the light path through wall,
cytoplasm, vacuole and nucleus; everything any channel shows follows from those
lengths. ``Q`` below is the squared half-height of the cell above/below its
mid-plane: positive inside the outline, zero on it, so it doubles as an implicit
outline and as thickness.

Neighbours pressed against each other share a contact face: the pixel belongs to
whichever cell is thicker there, so two cells never show through one another
unless one really lies above the other.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .colony import M_BUD, NG, NP, NV, _axes, _ss, septum

NGEO = 40            # floats of cached geometry per cell
WALL = 0.17          # cell wall thickness (um)
K0 = 2.0 * math.pi / 0.55
# refractive index above that of the medium
DN_CYT, DN_VAC, DN_NUC, DN_WALL, DN_LIPID, DN_POLYP = 0.042, 0.013, 0.034, 0.085, 0.105, 0.085

_LUT_N = 4096
_PH = np.linspace(0.0, 2.0 * np.pi, _LUT_N, endpoint=False)
_COS = np.cos(_PH).astype(np.float32)
_SIN = np.sin(_PH).astype(np.float32)


# ── geometry ─────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def geometry(S, idx, m, T, geo):
    """Cache what every pixel of a cell needs: transforms, outline irregularity, neck."""
    for n in range(m):
        i = idx[n]
        g = geo[n]
        for L in range(2):
            o = 14 * L
            if S.r[i, L] <= 0.0:
                g[o + 4] = 0.0
                continue
            a, b, c = _axes(S, i, L)
            g[o], g[o + 1] = S.pos[i, L, 0], S.pos[i, L, 1]
            g[o + 2], g[o + 3] = math.cos(S.th[i, L]), math.sin(S.th[i, L])
            g[o + 4], g[o + 5], g[o + 6] = 1.0 / a, 1.0 / b, c * c
            g[o + 7] = S.shape[i, L, 0]
            crumple = 1.0 + 1.6 * S.dying[i]
            a2, a3 = 2.0 * S.shape[i, L, 1] * crumple, 2.0 * S.shape[i, L, 3] * crumple
            g[o + 8], g[o + 9] = a2 * math.cos(S.shape[i, L, 2]), a2 * math.sin(S.shape[i, L, 2])
            g[o + 10], g[o + 11] = a3 * math.cos(S.shape[i, L, 4]), a3 * math.sin(S.shape[i, L, 4])
            g[o + 12] = S.pos[i, L, 2]
            g[o + 13] = 2.0 * c * WALL * (0.55 + 0.45 * S.wall[i, L])
        g[28] = S.shmoo[i]
        g[29] = 1.7 * (1.0 - 0.85 * septum(S, i, T)) * min(1.0, S.r[i, 1]) if S.r[i, 1] > 0 else 0.0
        # bounding box
        ra = 1.10 * max(1.0 / g[4], 1.0 / g[5]) + 0.3 + 1.6 * S.shmoo[i]
        g[30], g[31], g[32], g[33] = g[0] - ra, g[1] - ra, g[0] + ra, g[1] + ra
        if g[18] > 0.0:
            rb = 1.10 * max(1.0 / g[18], 1.0 / g[19]) + 0.3
            g[30], g[31] = min(g[30], g[14] - rb), min(g[31], g[15] - rb)
            g[32], g[33] = max(g[32], g[14] + rb), max(g[33], g[15] + rb)


@njit(cache=True, nogil=True, inline="always")
def _lobe_q(g, o, x, y, shmoo):
    if g[o + 4] <= 0.0:
        return -1e3
    dx, dy = x - g[o], y - g[o + 1]
    u = (dx * g[o + 2] + dy * g[o + 3]) * g[o + 4]
    v = (-dx * g[o + 3] + dy * g[o + 2]) * g[o + 5]
    if shmoo > 0.01 and u > 0.0:
        t = v * v / 0.20                    # blunt-tipped projection
        u /= 1.0 + 0.42 * shmoo * math.exp(-t * t)
    v *= 1.0 + g[o + 7] * u
    r2 = u * u + v * v
    if r2 > 2.0:
        return g[o + 6] * (1.0 - r2)
    r2 *= 1.0 - (g[o + 8] * (u * u - v * v) - g[o + 9] * 2.0 * u * v
                 + g[o + 10] * (u * u * u - 3.0 * u * v * v) - g[o + 11] * (3.0 * u * u * v - v * v * v))
    return g[o + 6] * (1.0 - r2)


@njit(cache=True, nogil=True, inline="always")
def _cell_q(g, x, y):
    """(Q of the whole cell, share of the bud lobe 0..1)."""
    q0 = _lobe_q(g, 0, x, y, g[28])
    if g[18] <= 0.0:
        return q0, 0.0
    q1 = _lobe_q(g, 14, x, y, 0.0)
    k = g[29] + 1e-3
    d = abs(q0 - q1)
    h = 1.0 - d / k if d < k else 0.0
    q = (q0 if q0 > q1 else q1) + 0.25 * h * h * k
    w = 0.5 + 0.5 * (q1 - q0) / 2.6        # wide, so body and bud blend in height and content
    return q, (0.0 if w < 0.0 else (1.0 if w > 1.0 else w))


@njit(cache=True, nogil=True, inline="always")
def _box(g, x0, y0, s, W, H, grow):
    ix0 = max(0, int((g[30] - grow - x0) * s))
    iy0 = max(0, int((g[31] - grow - y0) * s))
    ix1 = min(W, int((g[32] + grow - x0) * s) + 2)
    iy1 = min(H, int((g[33] + grow - y0) * s) + 2)
    return ix0, iy0, ix1, iy1


@njit(cache=True, nogil=True)
def owners(geo, m, x0, y0, s, q1, q2, id1, id2):
    """The two thickest cells at every pixel (buffers must be reset by the caller)."""
    H, W = q1.shape
    for n in range(m):
        g = geo[n]
        ix0, iy0, ix1, iy1 = _box(g, x0, y0, s, W, H, 0.0)
        for iy in range(iy0, iy1):
            y = y0 + (iy + 0.5) / s
            for ix in range(ix0, ix1):
                q, _ = _cell_q(g, x0 + (ix + 0.5) / s, y)
                if q > q1[iy, ix]:
                    q2[iy, ix], id2[iy, ix] = q1[iy, ix], id1[iy, ix]
                    q1[iy, ix], id1[iy, ix] = q, n
                elif q > q2[iy, ix]:
                    q2[iy, ix], id2[iy, ix] = q, n


@njit(cache=True, nogil=True)
def reset(geo, m, x0, y0, s, q1, q2, id1, id2):
    """Clear the owner buffers under the cells of the last frame."""
    H, W = q1.shape
    for n in range(m):
        ix0, iy0, ix1, iy1 = _box(geo[n], x0, y0, s, W, H, 0.0)
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                q1[iy, ix] = 0.0
                q2[iy, ix] = 0.0
                id1[iy, ix] = -1
                id2[iy, ix] = -1


@njit(cache=True, nogil=True, inline="always")
def _shared(geo, n, q, w, q1, q2, id1, id2, iy, ix):
    """(fraction of this cell's column that is its own, strength of a contact face here).

    Two columns that share a height range belong to cells pressed together: that range is
    counted once, mostly for the thicker one. Cells at different heights keep their full columns and overlap in
    projection, as they do under the microscope.
    """
    o, qo = id1[iy, ix], q1[iy, ix]
    if o == n:
        o, qo = id2[iy, ix], q2[iy, ix]
    if o < 0 or qo <= 0.0:
        return 1.0, 0.0
    go = geo[o]
    zi = geo[n, 12] * (1.0 - w) + (geo[n, 26] * w if geo[n, 18] > 0.0 else 0.0)
    zo = go[12]
    if go[18] > 0.0 and abs(go[26] - zi) < abs(zo - zi):
        zo = go[26]
    h, ho = math.sqrt(q), math.sqrt(qo)
    both = min(zi + h, zo + ho) - max(zi - h, zo - ho)
    if both <= 0.0:
        return 1.0, 0.0
    f = both / (2.0 * min(h, ho))
    face = math.exp(-((q - qo) * 0.85) ** 2) * f * f
    # hand over gradually, or the switch between two heights would show up as a line
    lose = 1.0 - _ss(-1.3, 1.3, q - qo)
    return max(0.0, 1.0 - lose * both / (2.0 * h)), face


# ── interior of a cell ───────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _organelle_table(S, i, T, tab):
    """World positions of vacuole lobes (rows 0..2*NV) and nuclei (2 rows) of a cell."""
    for L in range(2):
        c, s = math.cos(S.th[i, L]), math.sin(S.th[i, L])
        ok = S.r[i, L] > 0.0
        for m in range(NV + 1):
            p = S.vac[i, L, m] if m < NV else S.nuc[i, L]
            o = L * (NV + 1) + m
            tab[o, 0] = S.pos[i, L, 0] + p[0] * c - p[1] * s
            tab[o, 1] = S.pos[i, L, 1] + p[0] * s + p[1] * c
            tab[o, 2] = p[2]
            tab[o, 3] = p[3] if ok else 0.0
    if S.phase[i] != M_BUD:
        tab[2 * NV + 1, 3] = 0.0
    ana = 0.0
    if S.phase[i] == M_BUD:
        ana = 1.0 - S.timer[i] / (0.15 * T)
    a, b = tab[NV], tab[2 * NV + 1]
    # the nuclear envelope stays one piece, a thinning bridge through the neck, until late
    return 0.75 * min(a[3], b[3]) * (1.0 - _ss(0.10, 0.80, ana)) if b[3] > 0.0 else 0.0


@njit(cache=True, nogil=True, inline="always")
def _vac_q(tab, L, x, y):
    best = -1.0
    o = L * (NV + 1)
    for m in range(o, o + NV):
        r = tab[m, 3]
        if r < 0.12:
            continue
        dx, dy = x - tab[m, 0], y - tab[m, 1]
        q = r * r - dx * dx - dy * dy
        k = 0.45
        d = abs(best - q)
        h = 1.0 - d / k if d < k else 0.0
        best = (best if best > q else q) + 0.25 * h * h * k
    return best


@njit(cache=True, nogil=True, inline="always")
def _nuc_q(tab, bridge, x, y):
    a, b = tab[NV], tab[2 * NV + 1]
    dx, dy = x - a[0], y - a[1]
    q = a[3] * a[3] - dx * dx - dy * dy
    if b[3] > 0.0:
        ex, ey = x - b[0], y - b[1]
        q = max(q, b[3] * b[3] - ex * ex - ey * ey)
        if bridge > 0.02:
            lx, ly = b[0] - a[0], b[1] - a[1]
            t = (dx * lx + dy * ly) / (lx * lx + ly * ly + 1e-6)
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            fx, fy = dx - t * lx, dy - t * ly
            q = max(q, bridge * bridge - fx * fx - fy * fy)
    return q


@njit(cache=True, nogil=True, inline="always")
def _tile(tile, u, v):
    n = tile.shape[0]
    fu, fv = math.floor(u), math.floor(v)
    a, b = u - fu, v - fv
    i, j = int(fu) % n, int(fv) % n
    i1, j1 = (i + 1) % n, (j + 1) % n
    return ((tile[j, i] * (1 - a) + tile[j, i1] * a) * (1 - b)
            + (tile[j1, i] * (1 - a) + tile[j1, i1] * a) * b)


# ── transmitted light ────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def phase_map(S, idx, m, geo, amp, x0, y0, s, sub, T, tile, q1, q2, id1, id2, buf, zlev, field, opd):
    """Accumulate each cell's scattered wave exp(i phi) - 1 into the z-level it sits in.

    ``field`` is complex64 (levels, H, W); ``opd`` collects the plain phase (radians) for
    the shared rig optics. ``sub`` x ``sub`` samples per pixel keep small cells smooth.
    ``amp`` (0..1) fades a cell out here while it is taken over by its out-of-focus ghost.
    """
    J, H, W = field.shape
    tab = np.zeros((2 * NV + 2, 4))
    per = _LUT_N / (2.0 * math.pi)
    for n in range(m):
        i, g = idx[n], geo[n]
        ix0, iy0, ix1, iy1 = _box(g, x0, y0, s, W, H, 0.0)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        bridge = _organelle_table(S, i, T, tab)
        if amp[n] <= 0.0:
            continue
        dy_ = S.dying[i]
        cyt = DN_CYT * S.dens[i] * (1.0 - 0.45 * dy_)
        grain = 0.055 + 0.13 * dy_
        fine = sub == 1
        # 1. phase of the cell body
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                acc = 0.0
                for k in range(sub * sub):
                    x = x0 + (ix + ((k % sub) + 0.5) / sub) / s
                    y = y0 + (iy + ((k // sub) + 0.5) / sub) / s
                    q, w = _cell_q(g, x, y)
                    if q <= 0.0:
                        continue
                    vis, face = _shared(geo, n, q, w, q1, q2, id1, id2, iy, ix)
                    if vis <= 0.0:
                        continue
                    h = math.sqrt(q)
                    qi = q - (g[13] * (1.0 - w) + (g[27] * w if g[18] > 0.0 else 0.0))
                    hi = math.sqrt(qi) if qi > 0.0 else 0.0
                    L = 1 if w > 0.5 else 0
                    qv = _vac_q(tab, L, x, y)
                    hv = min(math.sqrt(qv), hi) if qv > 0.0 else 0.0
                    qn = _nuc_q(tab, bridge, x, y)
                    hn = min(math.sqrt(qn), hi - hv) if qn > 0.0 else 0.0
                    p = (h - hi) * DN_WALL * (1.0 - 0.25 * dy_)
                    p += 0.10 * h * DN_WALL * face       # walls seen edge-on where cells press
                    c = cyt
                    if fine:
                        t = _tile(tile, (x - g[14 * L]) * 5.0 + 9.0 * S.tex[i, L, 0],
                                  (y - g[14 * L + 1]) * 5.0 + 9.0 * S.tex[i, L, 1])
                        c *= 1.0 + grain * t
                    p += (hi - hv - hn) * c + hv * DN_VAC + hn * DN_NUC * S.dens[i]
                    acc += 2.0 * K0 * p * vis
                buf[iy - iy0, ix - ix0] = acc / (sub * sub)
        # 2. granules: small dense spheres, blurrier the further they are from mid-plane
        if s > 1.5:
            for L in range(2):
                if S.r[i, L] < 0.4:
                    continue
                cth, sth = math.cos(S.th[i, L]), math.sin(S.th[i, L])
                young = min(1.0, S.r[i, L] / 1.7)
                for k in range(NG):
                    r = S.gra[i, L, k, 3] * young
                    if r < 0.05:
                        continue
                    px, py, pz = S.gra[i, L, k, 0], S.gra[i, L, k, 1], S.gra[i, L, k, 2]
                    x = S.pos[i, L, 0] + px * cth - py * sth
                    y = S.pos[i, L, 1] + px * sth + py * cth
                    w2 = 0.55 * r * r + (0.16 * pz) ** 2 + (0.30 / s) ** 2
                    dn = DN_POLYP if k >= NG - NP else DN_LIPID
                    peak = K0 * dn * 1.6 * r * (0.55 * r * r) / w2
                    R = 2.6 * math.sqrt(w2)
                    jx0, jx1 = max(ix0, int((x - R - x0) * s)), min(ix1, int((x + R - x0) * s) + 2)
                    jy0, jy1 = max(iy0, int((y - R - y0) * s)), min(iy1, int((y + R - y0) * s) + 2)
                    for iy in range(jy0, jy1):
                        yy = y0 + (iy + 0.5) / s - y
                        for ix in range(jx0, jx1):
                            xx = x0 + (ix + 0.5) / s - x
                            if buf[iy - iy0, ix - ix0] > 0.0:
                                buf[iy - iy0, ix - ix0] += peak * math.exp(-(xx * xx + yy * yy) / (2 * w2))
        # 3. scattered wave, shared between the two z-levels next to the cell
        z = S.pos[i, 0, 2]
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                p = buf[iy - iy0, ix - ix0]
                if p == 0.0:
                    continue
                opd[iy, ix] += p
                k = int(p * per) % _LUT_N
                re, im = amp[n] * (_COS[k] - 1.0), amp[n] * _SIN[k]
                zz = z
                if g[18] > 0.0:
                    _, w = _cell_q(g, x0 + (ix + 0.5) / s, y0 + (iy + 0.5) / s)
                    zz = z * (1.0 - w) + g[26] * w
                if J == 1 or zz <= zlev[0]:
                    field[0, iy, ix] += np.complex64(complex(re, im))
                elif zz >= zlev[J - 1]:
                    field[J - 1, iy, ix] += np.complex64(complex(re, im))
                else:
                    j = 0
                    while zz > zlev[j + 1]:
                        j += 1
                    f = (zz - zlev[j]) / (zlev[j + 1] - zlev[j])
                    field[j, iy, ix] += np.complex64(complex(re * (1 - f), im * (1 - f)))
                    field[j + 1, iy, ix] += np.complex64(complex(re * f, im * f))


# ── fluorescence ─────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, inline="always")
def _put(layers, iy, ix, v, d, inv_s, sig):
    """Deposit light ``v`` emitted ``d`` um from focus into the two nearest blur layers."""
    b = d * inv_s                      # blur radius in um
    n = len(sig)
    if b >= sig[n - 1]:                # wider than the widest layer: dilute instead
        layers[n - 1, iy, ix] += v * (sig[n - 1] / b) ** 2
        return
    j = 0
    while b > sig[j + 1]:
        j += 1
    f = (b - sig[j]) / (sig[j + 1] - sig[j])
    layers[j, iy, ix] += v * (1.0 - f)
    layers[j + 1, iy, ix] += v * f


@njit(cache=True, nogil=True)
def wall_light(S, idx, m, geo, amp, x0, y0, s, sub, T, zf, spread, sig, tile, q1, q2, id1, id2, layers):
    """Calcofluor-White: chitin shell, bud scars, birth scar and septum of every cell."""
    _, H, W = layers.shape
    A = 1.0 / (sub * sub)
    for n in range(m):
        i, g = idx[n], geo[n]
        ix0, iy0, ix1, iy1 = _box(g, x0, y0, s, W, H, 0.0)
        zc0, zc1 = g[12] - zf, (g[26] - zf if g[18] > 0.0 else 0.0)
        d = S.dying[i]
        base = 105.0 * amp[n]
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                for k in range(sub * sub):
                    x = x0 + (ix + ((k % sub) + 0.5) / sub) / s
                    y = y0 + (iy + ((k // sub) + 0.5) / sub) / s
                    q, w = _cell_q(g, x, y)
                    if q <= 0.0:
                        continue
                    vis, face = _shared(geo, n, q, w, q1, q2, id1, id2, iy, ix)
                    if vis <= 0.0:
                        continue
                    h = math.sqrt(q)
                    qi = q - (g[13] * (1.0 - w) + (g[27] * w if g[18] > 0.0 else 0.0))
                    hi = math.sqrt(qi) if qi > 0.0 else 0.0
                    L = 1 if w > 0.5 else 0
                    # chitin is patchy, and young walls (buds) hold little of it
                    t = _tile(tile, (x - g[14 * L]) * 1.7 + 9.0 * S.tex[i, L, 1],
                              (y - g[14 * L + 1]) * 1.7 + 9.0 * S.tex[i, L, 0])
                    e = base * vis * A * (1.0 + 0.16 * t) * (S.wall[i, 0] * (1.0 - w) + S.wall[i, 1] * w)
                    zc = zc0 * (1.0 - w) + zc1 * w
                    half = 0.5 * (h + hi)
                    v = e * (h - hi)
                    _put(layers, iy, ix, v, abs(zc + half), spread, sig)
                    _put(layers, iy, ix, v, abs(zc - half), spread, sig)
                    if face > 0.02:                  # two walls seen edge-on where cells press
                        _put(layers, iy, ix, 0.22 * e * h * face, abs(zc), spread, sig)
                    if d > 0.0:                      # dead cells let the dye in
                        _put(layers, iy, ix, 0.26 * e * d * hi * (1.0 + 0.5 * t), abs(zc), spread, sig)
        _scars(S, i, g, amp[n], x0, y0, s, T, zc0, spread, sig, layers)


@njit(cache=True, nogil=True)
def _scars(S, i, g, amp, x0, y0, s, T, zc, spread, sig, layers):
    """Chitin rings on the mother surface; also the ring in the open neck and the septum."""
    _, H, W = layers.shape
    a, b, c = 1.0 / g[4], 1.0 / g[5], math.sqrt(g[6])
    cth, sth = g[2], g[3]
    ns = S.nscar[i]
    sept = septum(S, i, T)
    area = 1.0 / (s * s)
    for k in range(ns + 1):
        sc = S.birth[i] if k == ns else S.scar[i, k]
        amt = sc[3]
        if amt < 0.02:
            continue
        birth = k == ns
        live = (k == ns - 1) and S.r[i, 1] > 0.0
        nx, ny, nz = sc[0], sc[1], sc[2]
        R = 1.0 / math.sqrt((nx / a) ** 2 + (ny / b) ** 2 + (nz / c) ** 2)
        # local frame of the ring: centre on the surface, axis = scar direction
        px, py, pz = nx * R, ny * R, nz * R
        tx, ty = -ny, nx
        lt = math.sqrt(tx * tx + ty * ty)
        if lt < 1e-3:
            tx, ty, lt = 1.0, 0.0, 1.0
        tx, ty = tx / lt, ty / lt
        bx, by, bz = -nz * ty, nz * tx, nx * ty - ny * tx
        rr = 0.62 if birth else (0.50 if not live else min(0.50, 0.95 * S.r[i, 1]))
        # sample ring (and septum disc) as points; each is splatted with sub-pixel weights
        ring = 8.5 * amt * (0.55 if birth else 1.0)
        npt = 40
        for q in range(npt + (26 if (live and sept > 0.0) or not live else 0)):
            if q < npt:
                f, w = 2.0 * math.pi * q / npt, ring / npt
                rad = rr
            else:                                   # plug inside the ring
                u = (q - npt + 0.5) / 26.0
                f, rad = 2.399963 * (q - npt), rr * math.sqrt(u) * 0.95
                w = ring / 26.0 * (1.1 * sept if live else 0.30) * (0.6 if birth else 1.0)
            cf, sf = rad * math.cos(f), rad * math.sin(f)
            lift = 0.05 if q < npt else 0.0
            ux = px + tx * cf + bx * sf + nx * lift
            uy = py + ty * cf + by * sf + ny * lift
            uz = pz + bz * sf + nz * lift
            wx = (g[0] + ux * cth - uy * sth - x0) * s - 0.5
            wy = (g[1] + ux * sth + uy * cth - y0) * s - 0.5
            fx, fy = math.floor(wx), math.floor(wy)
            ix, iy = int(fx), int(fy)
            if ix < 0 or iy < 0 or ix + 1 >= W or iy + 1 >= H:
                continue
            fx, fy = wx - fx, wy - fy
            v = amp * w / area * 22.0
            dz = abs(zc + uz)
            _put(layers, iy, ix, v * (1 - fx) * (1 - fy), dz, spread, sig)
            _put(layers, iy, ix + 1, v * fx * (1 - fy), dz, spread, sig)
            _put(layers, iy + 1, ix, v * (1 - fx) * fy, dz, spread, sig)
            _put(layers, iy + 1, ix + 1, v * fx * fy, dz, spread, sig)


@njit(cache=True, nogil=True, inline="always")
def _slab(layers, iy, ix, e, zc, h, spread, sig):
    """Spread a light-emitting column of half height h, centred at zc, over the blur layers."""
    if h <= 0.0:
        return
    for k in range(5):
        z = zc + h * (-0.8 + 0.4 * k)
        _put(layers, iy, ix, 0.4 * e * h, abs(z), spread, sig)


@njit(cache=True, nogil=True)
def cytosol_light(S, idx, m, geo, amp, x0, y0, s, sub, T, zf, spread, sig, tile, q1, q2, id1, id2, layers):
    """GFP reporter: fills the cytosol, enriched in the nucleus, kept out of the vacuole."""
    _, H, W = layers.shape
    tab = np.zeros((2 * NV + 2, 4))
    A = 1.0 / (sub * sub)
    for n in range(m):
        i, g = idx[n], geo[n]
        ix0, iy0, ix1, iy1 = _box(g, x0, y0, s, W, H, 0.0)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        bridge = _organelle_table(S, i, T, tab)
        zc0, zc1 = g[12] - zf, (g[26] - zf if g[18] > 0.0 else 0.0)
        gain = S.gfp[i] * 0.33 * A * amp[n]
        keep = 1.0 - S.dying[i]
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                for k in range(sub * sub):
                    x = x0 + (ix + ((k % sub) + 0.5) / sub) / s
                    y = y0 + (iy + ((k // sub) + 0.5) / sub) / s
                    q, w = _cell_q(g, x, y)
                    qi = q - (g[13] * (1.0 - w) + (g[27] * w if g[18] > 0.0 else 0.0))
                    if qi <= 0.0:
                        continue
                    vis, face = _shared(geo, n, q, w, q1, q2, id1, id2, iy, ix)
                    if vis <= 0.0:
                        continue
                    L = 1 if w > 0.5 else 0
                    t = _tile(tile, (x - g[14 * L]) * 4.0 + 9.0 * S.tex[i, L, 0],
                              (y - g[14 * L + 1]) * 4.0 + 9.0 * S.tex[i, L, 1])
                    e = gain * vis * (1.0 + 0.10 * t)
                    e *= 1.0 - 0.8 * face
                    zc = zc0 * (1.0 - w) + zc1 * w
                    _slab(layers, iy, ix, e, zc, math.sqrt(qi), spread, sig)
                    o = L * (NV + 1)
                    qv = _vac_q(tab, L, x, y)
                    if qv > 0.0:
                        zv = zc
                        for r in range(o, o + NV):   # height of the lobe in this pixel
                            dx, dy = x - tab[r, 0], y - tab[r, 1]
                            if tab[r, 3] ** 2 - dx * dx - dy * dy > 0.6 * qv:
                                zv = zc + tab[r, 2]
                        _slab(layers, iy, ix, -0.90 * e * keep, zv, math.sqrt(qv), spread, sig)
                    qn = _nuc_q(tab, bridge, x, y)
                    if qn > 0.0:
                        _slab(layers, iy, ix, 0.85 * e * keep, zc + tab[o + NV, 2],
                              math.sqrt(qn), spread, sig)
