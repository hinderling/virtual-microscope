"""Raster kernels for the flat part of the monolayer: territories, junctions, nuclei.

A flat cell is a *capsule*: a soft particle stretched along a short segment, so cells come
out elongated, bent and unequal.  Territories are the additively weighted Voronoi partition
of these capsules.  Every pixel also learns how far it is from each neighbour's border,
which is all that is needed to draw junctions that differ from place to place: a groove, a
ridge where the junctional actin bulges, or a thin lamella that slips over the neighbour
(the cell with the higher ``RANK`` lies on top) and ends in a faint line beside the border.

Bodies that stand up from the glass (mitotic, respreading, dying cells) are drawn by
:mod:`.bodies` on top of this layer.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import (
    CLING,
    EDGE_MAX,
    LOOSE,
    PEEL_SKIRT,
    _outline,
    _tile_pair,
)
from virtual_microscope.pipeline.threading_utils import parallel_ranges

# Columns of the per-cell parameter table (float32)
(PX, PY, UX, UY, HALF, W, R, CUT, MH, BULGE, WOB, HV, PEEL, SDX, SDY, FACE, RANK,
 NX, NY, TOX, TOY, LOBE, N_COL) = range(23)

# Optical path of the flat cell
EDGE_OPD = 0.085      # margin of a spread cell
LAMELLA_OPD = 0.075   # plateau of the thin periphery above the margin
BODY_OPD = 0.27       # perinuclear body
OVERLAP = 6.5         # how far a lamella can slip over a lower neighbour (world px)
RIDGE_OPD = 0.040     # junctional ridge
RUFFLE_OPD = 0.075    # upturned rim of a free edge

# Nucleus
NUC_OPD, NUC_DOME, NUC_RIM = 0.060, 0.055, 0.022

TILE = 16


@njit(cache=True, fastmath=True, inline="always")
def _toward(x, y, c, i):
    """Offset of ``(x, y)`` from the nearest point of capsule ``i``."""
    dx = x - c[i, PX]
    dy = y - c[i, PY]
    a = c[i, HALF]
    if a > np.float32(0.05):
        t = dx * c[i, UX] + dy * c[i, UY]
        t = min(max(t, -a), a)
        dx -= t * c[i, UX]
        dy -= t * c[i, UY]
    return dx, dy


@njit(cache=True, fastmath=True, inline="always")
def _step3(x):
    x = min(max(x, np.float32(0.0)), np.float32(1.0))
    return x * x * (np.float32(3.0) - np.float32(2.0) * x)


@njit(cache=True, fastmath=True, nogil=True)
def _sheet_rows(row0, row1, ox, oy, scale, c, shape, warp_x, warp_y, tile_f, tile_c, tile_scale,
                opd, env, own, edge, tex_f, tex_c):
    """Rasterise the flat layer.

    ``own`` is the index of the owning cell (-1: bare glass or a raised body), ``edge`` the
    distance to its nearest border (world px, capped at ``EDGE_MAX``), ``env`` the density of
    the cytoplasm and ``tex_f`` / ``tex_c`` its fine and coarse texture.
    """
    f32 = np.float32
    H, W_ = opd.shape
    n = c.shape[0]
    inv = 1.0 / scale
    cand = np.empty(48, np.int64)
    ph = np.empty(48, f32)
    ux = np.empty(48, f32)
    uy = np.empty(48, f32)
    dist = np.empty(48, f32)
    reach = np.empty(48, f32)
    lower = np.empty(n)
    hd = 0.7072 * TILE * inv
    slack = 2.0 * EDGE_MAX + 9.0
    one, zero, half = f32(1.0), f32(0.0), f32(0.5)
    cling = f32(CLING)
    emax = f32(EDGE_MAX)

    for ty in range(row0, row1, TILE):
        for tx in range(0, W_, TILE):
            cxw = f32(ox + (tx + 0.5 * TILE) * inv)
            cyw = f32(oy + (ty + 0.5 * TILE) * inv)
            best = 1e9
            steep = 0.0
            for i in range(n):
                dx, dy = _toward(cxw, cyw, c, i)
                dc = math.sqrt(dx * dx + dy * dy)
                bul, pee, wob = c[i, BULGE], c[i, PEEL], c[i, WOB]
                out = dc + hd + wob
                v = out - c[i, W] + CLING * (bul * (out - c[i, R]) + pee * max(0.0, out - c[i, FACE]))
                if v < best:
                    best = v
                inn = max(dc - hd - wob, 0.0)      # lower bound over the tile
                lower[i] = inn - c[i, W] + CLING * (
                    bul * (inn - c[i, R] - LOOSE * wob) + pee * min(0.0, inn - c[i, FACE]))
                if max(bul, pee) > steep and dc - hd - c[i, R] < 2.0 * EDGE_MAX:
                    steep = max(bul, pee)
            m_t = 0
            for i in range(n):
                if lower[i] < best + slack * (1.0 + 0.5 * CLING * steep) and m_t < 48:
                    cand[m_t] = i
                    m_t += 1

            for y in range(ty, min(row1, ty + TILE)):
                yw = f32(oy + (y + 0.5) * inv)
                for x in range(tx, min(W_, tx + TILE)):
                    xw = f32(ox + (x + 0.5) * inv)
                    wxp = warp_x[y, x]
                    wyp = warp_y[y, x]
                    b = 0
                    pb = f32(1e9)
                    for k in range(m_t):
                        i = cand[k]
                        soft = one - c[i, MH]
                        dx, dy = _toward(xw + soft * wxp, yw + soft * wyp, c, i)
                        d = math.sqrt(dx * dx + dy * dy) + f32(1e-4)
                        ex = dx / d
                        ey = dy / d
                        loose = zero
                        if c[i, WOB] > f32(0.02):
                            # Raised cells are not perfect spheres, and the collar of
                            # neighbours follows them only loosely
                            q = min(d / c[i, R], one)
                            q *= q * c[i, R]
                            loose = max(f32(LOOSE) * q * _outline(-ey, ex, shape, i), f32(-0.7))
                            d = max(d - q * _outline(ex, ey, shape, i), f32(1e-3))
                        pull = c[i, BULGE]
                        p = d - c[i, W] + cling * pull * (d - c[i, R] - loose)
                        rch = c[i, CUT]
                        if c[i, PEEL] > f32(0.01):
                            # Contracting trailing edge towards the sister cell
                            q = _step3((ex * c[i, SDX] + ey * c[i, SDY]) * f32(1.25)) * c[i, PEEL]
                            p += cling * q * (d - c[i, FACE])
                            pull += q
                            rch -= q * max(c[i, CUT] - c[i, FACE] - f32(PEEL_SKIRT), zero)
                        slope = one + cling * pull
                        ux[k] = ex * slope
                        uy[k] = ey * slope
                        dist[k] = d
                        reach[k] = rch
                        ph[k] = p
                        if p < pb:
                            pb = p
                            b = k
                    i = cand[b]
                    own[y, x] = -1
                    edge[y, x] = zero
                    env[y, x] = zero
                    opd[y, x] = zero
                    # Free edges are ragged on a finer scale than junctions
                    free = reach[b] - dist[b]
                    if free < f32(5.0):
                        free += f32(0.45) * (tile_noise(tile_c, xw, yw, tile_scale))
                    if c[i, LOBE] > half or free * f32(scale) < f32(-0.5):
                        continue

                    # First-order distance to the border shared with each rival, smooth-min'ed
                    # so that corners are rounded
                    e = emax
                    ne = emax
                    rival = zero
                    lap = f32(-9.0)          # how deep the pixel lies under a neighbour's lamella
                    under = zero
                    for k in range(m_t):
                        if k == b:
                            continue
                        dp = ph[k] - pb
                        gx = ux[k] - ux[b]
                        gy = uy[k] - uy[b]
                        ej = dp / max(math.sqrt(gx * gx + gy * gy), f32(0.35))
                        if ej > f32(EDGE_MAX + 2.5):
                            continue
                        j = cand[k]
                        if ej < ne:
                            ne = ej
                            rival = c[j, MH]
                        rk = (c[j, RANK] - c[i, RANK]) * (one - c[j, MH]) * (one - c[i, MH])
                        if rk > f32(0.05):
                            wid = f32(OVERLAP) * rk * (one + f32(0.28) * wyp)
                            lap = max(lap, wid - ej)
                            under = max(under, _step3((wid - f32(0.4)) * f32(0.7)) * _step3(one - ej * f32(0.12)))
                        h = max(f32(2.5) - abs(e - ej), zero) * f32(0.4)
                        e = min(e, ej) - h * h * f32(0.625)
                    h = max(f32(2.5) - abs(e - free), zero) * f32(0.4)
                    e = max(min(e, free) - h * h * f32(0.625), zero)

                    m = c[i, MH]
                    cov = min(max(free * f32(scale) + half, zero), one)
                    # Flat cells end just before a raised neighbour instead of touching it
                    cc = min(max(ne * f32(scale), zero), one)
                    rr = rival * rival
                    cov *= one - rr * rr * (one - m) * (one - cc)
                    if cov <= f32(0.002):
                        continue

                    te = one - e / emax
                    te = one - te * te * te
                    qx = xw - c[i, NX]
                    qy = yw - c[i, NY]
                    bump = math.exp(f32(-2.9) * (qx * qx + qy * qy) / (c[i, R] * c[i, R] + one))
                    # The margin is nowhere equally thick, and thins out towards glass
                    tip = min(free, ne + emax * (one - max(rival, m)))
                    rim = f32(EDGE_OPD) * min(max(one + f32(0.22) * wxp, f32(0.35)), f32(1.9))
                    rim *= f32(0.45) + f32(0.55) * min(one, max(tip, zero) * f32(0.45))
                    if under > zero:
                        # The neighbour's lamella on top of this cell's own tapering edge
                        rim *= one + under * (_step3(lap * f32(0.8) + half) + _step3(ne * f32(0.7)) - one)
                    body = c[i, HV] * te * (f32(LAMELLA_OPD) * (one + f32(0.16) * wyp) + f32(BODY_OPD) * bump)
                    # Actin-rich ridge along some stretches of a junction
                    r1 = ne * f32(0.9)
                    act = min(max(half + f32(0.22) * wyp - f32(0.10) * wxp, zero), f32(1.6))
                    body += f32(RIDGE_OPD) * act * math.exp(-r1 * r1) * (one - rival)
                    if free < f32(4.0):
                        r1 = (free - f32(1.3)) * f32(1.1)
                        body += f32(RUFFLE_OPD) * min(max(half + f32(0.30) * wxp, zero), f32(1.6)) * math.exp(-r1 * r1)
                    thick = (one - m) * (rim + body)

                    ut = (xw - c[i, PX] + wxp) * tile_scale + c[i, TOX]
                    vt = (yw - c[i, PY] + wyp) * tile_scale + c[i, TOY]
                    tf, tc = _tile_pair(tile_f, tile_c, ut, vt)
                    own[y, x] = i
                    edge[y, x] = e
                    env[y, x] = (one - m) * cov * te * (f32(0.22) + f32(0.78) * bump)
                    tex_f[y, x] = tf
                    tex_c[y, x] = tc
                    opd[y, x] = cov * thick


@njit(cache=True, fastmath=True, inline="always")
def tile_noise(tile, x, y, tile_scale):
    """Nearest-pixel lookup of periodic noise at a world position."""
    n = tile.shape[0]
    return tile[int(math.floor(y * tile_scale)) % n, int(math.floor(x * tile_scale)) % n]


def raster_sheet(*args, height: int) -> None:
    """Run :func:`_sheet_rows` on aligned horizontal strips in parallel (GIL released)."""
    parallel_ranges(height, _sheet_rows, *args, min_per_worker=16, align=TILE)


@njit(cache=True, fastmath=True)
def territory_radii(c, shape, n_dir):
    """Distance from every cell's centre to its border in ``n_dir`` directions (bisection)."""
    n = c.shape[0]
    out = np.empty((n, n_dir), np.float32)
    near = np.empty(n, np.int64)
    for i in range(n):
        top = c[i, CUT] + c[i, HALF]
        m = 0
        for j in range(n):
            if j != i:
                dx, dy = c[j, PX] - c[i, PX], c[j, PY] - c[i, PY]
                lim = top + c[j, CUT] + c[j, HALF]
                if dx * dx + dy * dy < lim * lim:
                    near[m] = j
                    m += 1
        for k in range(n_dir):
            th = 2.0 * math.pi * k / n_dir
            ex, ey = np.float32(math.cos(th)), np.float32(math.sin(th))
            # The reach of a capsule is direction dependent
            lo, hi = 0.0, float(top)
            for _ in range(8):
                t = 0.5 * (lo + hi)
                x, y = c[i, PX] + np.float32(t) * ex, c[i, PY] + np.float32(t) * ey
                dx, dy = _toward(x, y, c, i)
                d = math.sqrt(dx * dx + dy * dy)
                inside = d < c[i, CUT]
                if inside:
                    p = d - c[i, W] + CLING * c[i, BULGE] * (d - c[i, R])
                    for q in range(m):
                        j = near[q]
                        dx, dy = _toward(x, y, c, j)
                        d = math.sqrt(dx * dx + dy * dy)
                        if d - c[j, W] + CLING * c[j, BULGE] * (d - c[j, R]) < p:
                            inside = False
                            break
                if inside:
                    lo = t
                else:
                    hi = t
            out[i, k] = 0.5 * (lo + hi)
    return out


@njit(cache=True, fastmath=True)
def radii_about(ext, dx, dy, out):
    """Re-express star-shaped outlines ``ext`` about points shifted by ``(dx, dy)``."""
    n, m = ext.shape
    for i in range(n):
        for k in range(m):
            th = 2.0 * math.pi * k / m
            ex, ey = math.cos(th), math.sin(th)
            best = 0.0
            for a in range(m):
                b = a + 1 if a + 1 < m else 0
                ta, tb = 2.0 * math.pi * a / m, 2.0 * math.pi * b / m
                ax, ay = ext[i, a] * math.cos(ta) - dx[i], ext[i, a] * math.sin(ta) - dy[i]
                bx, by = ext[i, b] * math.cos(tb) - dx[i], ext[i, b] * math.sin(tb) - dy[i]
                sa, sb = ex * ay - ey * ax, ex * by - ey * bx      # sides of the ray
                if (sa <= 0.0) != (sb <= 0.0):
                    u = sa / (sa - sb)
                    t = (ax + u * (bx - ax)) * ex + (ay + u * (by - ay)) * ey
                    if t > best:
                        best = t
            out[i, k] = max(best, 0.5)


# Columns of the nucleus table (float32)
(N_X, N_Y, N_C, N_S, N_RX, N_RY, N_VIS, N_GID, N_COARSE, N_SEED, N_NCOL) = range(11)


@njit(cache=True, fastmath=True)
def stamp_nuclei(opd, mask, own, ox, oy, scale, nuc, form, tile_f, tile_c, tile_scale):
    """Add nuclei to the optical path and record where they displace cytoplasm (``mask``).

    A nucleus is a smooth, slightly denser lens: in DIC one flank is bright and the other
    dark.  The envelope itself is only visible in places.  ``N_COARSE`` turns the fine
    interphase chromatin into the coarse threads of prophase.
    """
    f32 = np.float32
    H, W_ = opd.shape
    inv = f32(1.0 / scale)
    one, zero = f32(1.0), f32(0.0)
    for k in range(nuc.shape[0]):
        vis = nuc[k, N_VIS]
        if vis <= f32(0.01):
            continue
        rx, ry = nuc[k, N_RX], nuc[k, N_RY]
        cx, cy, c, s = nuc[k, N_X], nuc[k, N_Y], nuc[k, N_C], nuc[k, N_S]
        rad = max(rx, ry) * f32(1.3) + f32(1.5)
        mean = f32(0.5) * (rx + ry)
        x0, x1 = max(0, int((cx - rad - ox) * scale)), min(W_, int((cx + rad - ox) * scale) + 2)
        y0, y1 = max(0, int((cy - rad - oy) * scale)), min(H, int((cy + rad - oy) * scale) + 2)
        gid = int(nuc[k, N_GID])
        coarse = nuc[k, N_COARSE]
        for y in range(y0, y1):
            dy = f32(oy) + (f32(y) + f32(0.5)) * inv - cy
            for x in range(x0, x1):
                if own[y, x] != gid:
                    continue
                dx = f32(ox) + (f32(x) + f32(0.5)) * inv - cx
                a = dx * c + dy * s
                b = dy * c - dx * s
                u, v = a / rx, b / ry
                rn = math.sqrt(u * u + v * v) + f32(1e-4)
                if rn > f32(1.45):
                    continue
                ang = _outline(u / rn, v / rn, form, k)
                rn /= one + ang
                depth = (one - rn) * mean
                if depth < f32(-1.4):
                    continue
                body = _step3((depth + f32(0.9)) * f32(0.42))
                q = max(zero, one - rn * rn)
                r1 = (depth - f32(0.2)) * f32(1.25)
                rim = math.exp(-r1 * r1) * min(max(f32(0.8) + f32(7.0) * _outline(v / rn, -u / rn, form, k), zero), f32(1.8))
                tf, tc = _tile_pair(tile_f, tile_c, a * tile_scale + nuc[k, N_SEED], b * tile_scale - nuc[k, N_SEED])
                chro = (f32(0.012) + f32(0.030) * coarse) * tf + (f32(0.014) + f32(0.075) * coarse) * tc
                opd[y, x] += vis * (f32(NUC_OPD) * body + f32(NUC_DOME) * math.sqrt(q) + f32(NUC_RIM) * rim + chro * body)
                m = body * vis
                if m > mask[y, x]:
                    mask[y, x] = m
