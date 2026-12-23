"""Turns colony state into optical fields, pixel by pixel.

Every cell is one or two slightly irregular ellipsoids, its *lobes*: body and bud. For
each pixel we need the length of the light path through wall, cytoplasm, vacuole and
nucleus; everything any channel shows follows from those lengths. ``Q`` below is the
squared half-height of a lobe above/below its mid-plane: positive inside the outline,
zero on it, so it doubles as an implicit outline and as thickness.

Lobes pressed against each other share a contact face: a height range that two of them
claim is counted once, so nothing shows through anything else unless one really lies
above the other. Mother and bud are joined the same way, plus a neck that closes while
the septum grows. When the two become separate cells there is nothing left to change,
which is why a division never flickers.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .colony import BIRTH_SCAR, M_BUD, NG, NP, NV, _axes, _ss, septum

NGEO = 24            # floats of cached geometry per lobe
WALL = 0.17          # cell wall thickness (um)
K0 = 2.0 * math.pi / 0.55
# refractive index above that of the medium
DN_CYT, DN_VAC, DN_NUC, DN_WALL, DN_LIPID, DN_POLYP = 0.042, 0.013, 0.034, 0.085, 0.105, 0.085

_LUT_N = 4096
_PH = np.linspace(0.0, 2.0 * np.pi, _LUT_N, endpoint=False)
_COS = np.cos(_PH).astype(np.float32)
_SIN = np.sin(_PH).astype(np.float32)


# ── geometry ─────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
def geometry(S, idx, m, T, geo):
    """Cache what every pixel of a lobe needs. Returns the number of lobes.

    Per lobe: x, y, cos, sin, 1/a, 1/b, c^2 | 7 egg shape, 8-11 irregularity | 12 z |
    13 wall | 14 mating projection | 15 neck fillet, 16 septum, 17 partner lobe |
    18-21 bounding box | 22 slot in ``idx``, 23 lobe number.
    """
    e = 0
    for n in range(m):
        i = idx[n]
        two = S.r[i, 1] > 0.0
        for L in range(2 if two else 1):
            g = geo[e]
            a, b, c = _axes(S, i, L)
            g[0], g[1], g[12] = S.pos[i, L, 0], S.pos[i, L, 1], S.pos[i, L, 2]
            g[2], g[3] = math.cos(S.th[i, L]), math.sin(S.th[i, L])
            g[4], g[5], g[6] = 1.0 / a, 1.0 / b, c * c
            g[7] = S.shape[i, L, 0]
            crumple = 1.0 + 1.6 * S.dying[i]
            a2, a3 = 2.0 * S.shape[i, L, 1] * crumple, 2.0 * S.shape[i, L, 3] * crumple
            g[8], g[9] = a2 * math.cos(S.shape[i, L, 2]), a2 * math.sin(S.shape[i, L, 2])
            g[10], g[11] = a3 * math.cos(S.shape[i, L, 4]), a3 * math.sin(S.shape[i, L, 4])
            g[13] = 2.0 * c * WALL * (0.55 + 0.45 * S.wall[i, L])
            g[14] = S.shmoo[i] if L == 0 else 0.0
            g[15] = g[16] = 0.0
            g[17] = -1.0
            if two:
                g[16] = septum(S, i, T)
                g[15] = 1.7 * (1.0 - g[16]) * min(1.0, S.r[i, 1])
                g[17] = e + 1 - 2 * L
            R = 1.10 * max(a, b) + 0.3 + 1.6 * g[14]
            g[18], g[19], g[20], g[21] = g[0] - R, g[1] - R, g[0] + R, g[1] + R
            g[22], g[23] = n, L
            e += 1
    return e


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _lone_q(g, x, y):
    dx, dy = x - g[0], y - g[1]
    u = (dx * g[2] + dy * g[3]) * g[4]
    v = (-dx * g[3] + dy * g[2]) * g[5]
    if g[14] > 0.01 and u > 0.0:
        t = v * v / 0.20                    # blunt-tipped projection
        u /= 1.0 + 0.42 * g[14] * math.exp(-t * t)
    v *= 1.0 + g[7] * u
    r2 = u * u + v * v
    if r2 > 2.0:
        return g[6] * (1.0 - r2)
    r2 *= 1.0 - (g[8] * (u * u - v * v) - g[9] * 2.0 * u * v
                 + g[10] * (u * u * u - 3.0 * u * v * v) - g[11] * (3.0 * u * u * v - v * v * v))
    return g[6] * (1.0 - r2)


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _lobe_q(geo, e, x, y):
    """Q of lobe ``e``, including its half of the open neck to its partner."""
    g = geo[e]
    q = _lone_q(g, x, y)
    k = g[15]
    if k > 1e-3 and q > -k:
        d = abs(q - _lone_q(geo[int(g[17])], x, y))
        if d < k:
            q += 0.25 * k * (1.0 - d / k) ** 2
    return q


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _box(g, x0, y0, s, W, H):
    return (max(0, int((g[18] - x0) * s)), max(0, int((g[19] - y0) * s)),
            min(W, int((g[20] - x0) * s) + 2), min(H, int((g[21] - y0) * s) + 2))


@njit(cache=True, nogil=True, error_model="numpy")
def owners(geo, m, x0, y0, s, top, own):
    """The two thickest lobes at every pixel: ``top`` = Q, z, Q, z and ``own`` = who.

    The caller has to clear the buffers.
    """
    H, W, _ = own.shape
    for n in range(m):
        z = geo[n, 12]
        ix0, iy0, ix1, iy1 = _box(geo[n], x0, y0, s, W, H)
        for iy in range(iy0, iy1):
            y = y0 + (iy + 0.5) / s
            for ix in range(ix0, ix1):
                q = _lobe_q(geo, n, x0 + (ix + 0.5) / s, y)
                p, o = top[iy, ix], own[iy, ix]
                if q <= p[2]:
                    continue
                if q > p[0]:
                    p[2], p[3], o[1] = p[0], p[1], o[0]
                    p[0], p[1], o[0] = q, z, n
                else:
                    p[2], p[3], o[1] = q, z, n


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _shared(geo, n, q, p, o):
    """(fraction of this lobe's column that is its own, strength of a contact face here).

    Two columns that share a height range belong to bodies pressed together: that range is
    counted once, mostly for the thicker one. Cells at different heights keep their full
    columns and overlap in projection, as they do under the microscope.
    """
    k = 1 if o[0] == n else 0
    qo, zo, who = p[2 * k], p[2 * k + 1], o[k]
    if qo <= 0.0:
        return 1.0, 0.0
    zi = geo[n, 12]
    h, ho = math.sqrt(q), math.sqrt(qo)
    both = min(zi + h, zo + ho) - max(zi - h, zo - ho)
    if both <= 0.0:
        return 1.0, 0.0
    f = both / (2.0 * min(h, ho))
    face = math.exp(-((q - qo) * 0.85) ** 2) * f * f
    if who == geo[n, 17]:
        face *= geo[n, 16]                 # no wall between mother and bud before the septum
    # hand over gradually, or the switch between two heights would show up as a line
    lose = 1.0 - _ss(-1.3, 1.3, q - qo)
    return max(0.0, 1.0 - lose * both / (2.0 * h)), face


# ── interior of a cell ───────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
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


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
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


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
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


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _tile(tile, u, v):
    n = tile.shape[0]
    fu, fv = math.floor(u), math.floor(v)
    a, b = u - fu, v - fv
    i, j = int(fu) % n, int(fv) % n
    i1, j1 = (i + 1) % n, (j + 1) % n
    return ((tile[j, i] * (1 - a) + tile[j, i1] * a) * (1 - b)
            + (tile[j1, i] * (1 - a) + tile[j1, i1] * a) * b)


# ── transmitted light ────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
def phase_map(S, idx, m, geo, amp, x0, y0, s, sub, T, tile, top, own, buf, zlev, field, opd):
    """Accumulate each lobe's scattered wave exp(i phi) - 1 into the z-levels it sits in.

    ``field`` is complex64 (levels, H, W); ``opd`` collects the plain phase (radians) for
    the shared rig optics. ``sub`` x ``sub`` samples per pixel keep small cells smooth.
    ``amp`` (0..1) fades a cell out here while it is taken over by its out-of-focus ghost.
    """
    J, H, W = field.shape
    tab = np.zeros((2 * NV + 2, 4))
    per = _LUT_N / (2.0 * math.pi)
    fine = sub == 1
    for n in np.argsort(geo[:m, 12]):          # light meets the lowest cell first
        g = geo[n]
        i, L, A = idx[int(g[22])], int(g[23]), amp[int(g[22])]
        ix0, iy0, ix1, iy1 = _box(g, x0, y0, s, W, H)
        if ix1 <= ix0 or iy1 <= iy0 or A <= 0.0:
            continue
        bridge = _organelle_table(S, i, T, tab)
        dy_ = S.dying[i]
        cyt = DN_CYT * S.dens[i] * (1.0 - 0.45 * dy_)
        grain = 0.055 + 0.13 * dy_
        # 1. phase of the cell body
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                acc = 0.0
                for k in range(sub * sub):
                    x = x0 + (ix + ((k % sub) + 0.5) / sub) / s
                    y = y0 + (iy + ((k // sub) + 0.5) / sub) / s
                    q = _lobe_q(geo, n, x, y)
                    if q <= 0.0:
                        continue
                    vis, face = _shared(geo, n, q, top[iy, ix], own[iy, ix])
                    if vis <= 0.0:
                        continue
                    h = math.sqrt(q)
                    qi = q - g[13]
                    hi = math.sqrt(qi) if qi > 0.0 else 0.0
                    qv = _vac_q(tab, L, x, y)
                    hv = min(math.sqrt(qv), hi) if qv > 0.0 else 0.0
                    qn = _nuc_q(tab, bridge, x, y)
                    hn = min(math.sqrt(qn), hi - hv) if qn > 0.0 else 0.0
                    p = (h - hi) * DN_WALL * (1.0 - 0.25 * dy_)
                    p += 0.10 * h * DN_WALL * face       # walls seen edge-on where cells press
                    c = cyt
                    if fine:
                        c *= 1.0 + grain * _tile(tile, (x - g[0]) * 5.0 + 9.0 * S.tex[i, L, 0],
                                                 (y - g[1]) * 5.0 + 9.0 * S.tex[i, L, 1])
                    p += (hi - hv - hn) * c + hv * DN_VAC + hn * DN_NUC * S.dens[i]
                    acc += 2.0 * K0 * p * vis
                buf[iy - iy0, ix - ix0] = acc / (sub * sub)
        # 2. granules: small dense spheres, blurrier the further they are from mid-plane
        if s > 1.5 and S.r[i, L] >= 0.4:
            young = min(1.0, S.r[i, L] / 1.7)
            for k in range(NG):
                r = S.gra[i, L, k, 3] * young
                if r < 0.05:
                    continue
                px, py, pz = S.gra[i, L, k, 0], S.gra[i, L, k, 1], S.gra[i, L, k, 2]
                x = g[0] + px * g[2] - py * g[3]
                y = g[1] + px * g[3] + py * g[2]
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
        # 3. scattered wave, split between the two z-levels next to the lobe
        j, f = 0, 0.0
        if J > 1 and g[12] > zlev[0]:
            while j < J - 2 and g[12] > zlev[j + 1]:
                j += 1
            f = min(1.0, (g[12] - zlev[j]) / (zlev[j + 1] - zlev[j]))
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                p = buf[iy - iy0, ix - ix0]
                if p == 0.0:
                    continue
                k = int(p * per) % _LUT_N
                re, im = A * (_COS[k] - 1.0), A * _SIN[k]
                # this light has already been retarded by whatever else is in the column
                k = int((opd[iy, ix] + 6.0 * math.pi) * per) % _LUT_N
                re, im = re * _COS[k] - im * _SIN[k], re * _SIN[k] + im * _COS[k]
                opd[iy, ix] += A * p
                field[j, iy, ix] += np.complex64(complex(re * (1.0 - f), im * (1.0 - f)))
                if f > 0.0:
                    field[j + 1, iy, ix] += np.complex64(complex(re * f, im * f))


# ── fluorescence ─────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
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


@njit(cache=True, nogil=True, error_model="numpy")
def wall_light(S, idx, m, geo, amp, x0, y0, s, sub, zf, spread, sig, tile, top, own, layers):
    """Calcofluor-White: chitin shell, bud scars, birth scar and septum of every cell."""
    _, H, W = layers.shape
    for n in range(m):
        g = geo[n]
        i, L, A = idx[int(g[22])], int(g[23]), amp[int(g[22])]
        ix0, iy0, ix1, iy1 = _box(g, x0, y0, s, W, H)
        zc, d = g[12] - zf, S.dying[i]
        base = 105.0 * A * S.wall[i, L] / (sub * sub)      # young walls (buds) hold little chitin
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                for k in range(sub * sub):
                    x = x0 + (ix + ((k % sub) + 0.5) / sub) / s
                    y = y0 + (iy + ((k // sub) + 0.5) / sub) / s
                    q = _lobe_q(geo, n, x, y)
                    if q <= 0.0:
                        continue
                    vis, face = _shared(geo, n, q, top[iy, ix], own[iy, ix])
                    if vis <= 0.0:
                        continue
                    h = math.sqrt(q)
                    qi = q - g[13]
                    hi = math.sqrt(qi) if qi > 0.0 else 0.0
                    t = _tile(tile, (x - g[0]) * 1.7 + 9.0 * S.tex[i, L, 1],      # patchy
                              (y - g[1]) * 1.7 + 9.0 * S.tex[i, L, 0])
                    e = base * vis * (1.0 + 0.16 * t)
                    half = 0.5 * (h + hi)
                    v = e * (h - hi)
                    _put(layers, iy, ix, v, abs(zc + half), spread, sig)
                    _put(layers, iy, ix, v, abs(zc - half), spread, sig)
                    if face > 0.02:                  # two walls seen edge-on where cells press
                        _put(layers, iy, ix, 0.22 * e * h * face, abs(zc), spread, sig)
                    if d > 0.0:                      # dead cells let the dye in
                        _put(layers, iy, ix, 0.26 * e * d * hi * (1.0 + 0.5 * t), abs(zc), spread, sig)
        _scars(S, i, L, g, A, x0, y0, s, zf, spread, sig, layers)


@njit(cache=True, nogil=True, error_model="numpy")
def _scars(S, i, L, g, amp, x0, y0, s, zf, spread, sig, layers):
    """Chitin rings of a lobe: bud scars, the ring in the open neck with its septum, birth scar."""
    _, H, W = layers.shape
    a, b, c = 1.0 / g[4], 1.0 / g[5], math.sqrt(g[6])
    ns = S.nscar[i] if L == 0 else 0
    area = 1.0 / (s * s)
    for k in range(ns + 1):
        birth = k == ns
        live = not birth and k == ns - 1 and S.r[i, 1] > 0.0
        plug = 0.30 + 0.80 * S.plug[i] if (birth and ns == 0) or k == ns - 1 else 0.30
        if live:
            plug = 1.1 * g[16]
        if L == 1:                                  # the future birth scar of the bud
            nx, ny, nz, amt, plug = -1.0, 0.0, 0.0, BIRTH_SCAR * g[16], 0.30 + 0.80 * g[16]
        else:
            nx, ny, nz, amt = S.birth[i] if birth else S.scar[i, k]
        if amt < 0.02:
            continue
        R = 1.0 / math.sqrt((nx / a) ** 2 + (ny / b) ** 2 + (nz / c) ** 2)
        # local frame of the ring: centre on the surface, axis = scar direction
        px, py, pz = nx * R, ny * R, nz * R
        tx, ty = -ny, nx
        lt = math.sqrt(tx * tx + ty * ty)
        if lt < 1e-3:
            tx, ty, lt = 1.0, 0.0, 1.0
        tx, ty = tx / lt, ty / lt
        bx, by, bz = -nz * ty, nz * tx, nx * ty - ny * tx
        rr = min(0.62 if birth else 0.50, 0.9 * b)
        if live:
            rr = min(rr, 0.95 * S.r[i, 1])
        # sample ring and the plug inside it as points; each is splatted with sub-pixel weights
        ring = 8.5 * amt * (0.55 if birth else 1.0)
        npt = 40
        for q in range(npt + (26 if plug > 0.0 else 0)):
            if q < npt:
                f, w, lift = 2.0 * math.pi * q / npt, ring / npt, 0.05
                rad = rr
            else:
                u = (q - npt + 0.5) / 26.0
                f, rad, lift = 2.399963 * (q - npt), rr * math.sqrt(u) * 0.95, 0.0
                w = ring / 26.0 * plug * (0.6 if birth else 1.0)
            cf, sf = rad * math.cos(f), rad * math.sin(f)
            ux = px + tx * cf + bx * sf + nx * lift
            uy = py + ty * cf + by * sf + ny * lift
            uz = pz + bz * sf + nz * lift
            wx = (g[0] + ux * g[2] - uy * g[3] - x0) * s - 0.5
            wy = (g[1] + ux * g[3] + uy * g[2] - y0) * s - 0.5
            fx, fy = math.floor(wx), math.floor(wy)
            ix, iy = int(fx), int(fy)
            if ix < 0 or iy < 0 or ix + 1 >= W or iy + 1 >= H:
                continue
            fx, fy = wx - fx, wy - fy
            v = amp * w / area * 17.0
            dz = abs(g[12] - zf + uz)
            _put(layers, iy, ix, v * (1 - fx) * (1 - fy), dz, spread, sig)
            _put(layers, iy, ix + 1, v * fx * (1 - fy), dz, spread, sig)
            _put(layers, iy + 1, ix, v * (1 - fx) * fy, dz, spread, sig)
            _put(layers, iy + 1, ix + 1, v * fx * fy, dz, spread, sig)


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _slab(layers, iy, ix, e, zc, h, spread, sig):
    """Spread a light-emitting column of half height h, centred at zc, over the blur layers."""
    if h <= 0.0:
        return
    for k in range(5):
        z = zc + h * (-0.8 + 0.4 * k)
        _put(layers, iy, ix, 0.4 * e * h, abs(z), spread, sig)


@njit(cache=True, nogil=True, error_model="numpy")
def cytosol_light(S, idx, m, geo, amp, x0, y0, s, sub, T, zf, spread, sig, tile, top, own, layers):
    """GFP reporter: fills the cytosol, enriched in the nucleus, kept out of the vacuole."""
    _, H, W = layers.shape
    tab = np.zeros((2 * NV + 2, 4))
    for n in range(m):
        g = geo[n]
        i, L, A = idx[int(g[22])], int(g[23]), amp[int(g[22])]
        ix0, iy0, ix1, iy1 = _box(g, x0, y0, s, W, H)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        bridge = _organelle_table(S, i, T, tab)
        zc = g[12] - zf
        gain = S.gfp[i] * 0.33 * A / (sub * sub)
        keep = 1.0 - S.dying[i]
        o = L * (NV + 1)
        for iy in range(iy0, iy1):
            for ix in range(ix0, ix1):
                for k in range(sub * sub):
                    x = x0 + (ix + ((k % sub) + 0.5) / sub) / s
                    y = y0 + (iy + ((k // sub) + 0.5) / sub) / s
                    q = _lobe_q(geo, n, x, y)
                    qi = q - g[13]
                    if qi <= 0.0:
                        continue
                    vis, face = _shared(geo, n, q, top[iy, ix], own[iy, ix])
                    if vis <= 0.0:
                        continue
                    t = _tile(tile, (x - g[0]) * 4.0 + 9.0 * S.tex[i, L, 0],
                              (y - g[1]) * 4.0 + 9.0 * S.tex[i, L, 1])
                    e = gain * vis * (1.0 + 0.10 * t) * (1.0 - 0.8 * face)
                    hi = math.sqrt(qi)
                    _slab(layers, iy, ix, e, zc, hi, spread, sig)
                    qv = _vac_q(tab, L, x, y)
                    if qv > 0.0:
                        zv = wt = 0.0                # mean height of the vacuole lobes here
                        for r in range(o, o + NV):
                            dx, dy = x - tab[r, 0], y - tab[r, 1]
                            u = max(tab[r, 3] ** 2 - dx * dx - dy * dy, 0.0) + 1e-6
                            zv += u * tab[r, 2]
                            wt += u
                        # it can only take away light that is there: keep it inside the cell
                        hv = min(math.sqrt(qv), 0.95 * hi)
                        zv = min(hi - hv, max(hv - hi, zv / wt))
                        _slab(layers, iy, ix, -0.90 * e * keep, zc + zv, hv, spread, sig)
                    qn = _nuc_q(tab, bridge, x, y)
                    if qn > 0.0:
                        _slab(layers, iy, ix, 0.85 * e * keep, zc + tab[o + NV, 2],
                              min(math.sqrt(qn), hi), spread, sig)
