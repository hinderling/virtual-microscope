"""Raster kernels: from phase fields, nuclei and organelles to layers of the current view.

World positions are um, periodic with ``(ww, wh)``; pixel ``(x, y)`` of a view lies at
``(ox + (x + 0.5) / s, oy + (y + 0.5) / s)``.  ``ell`` is the half width of an outline in um.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

FAR = np.float32(-1e3)

# Columns of the per-cell table used by the shading kernels
(CX, CY, ROUND, HEIGHT, BALL_R, BALL_H, BX, BY, SISTER, RING, AXC, AXS, MIDX, MIDY, TX, TY,
 ECAD, SPLAY0, SPLAY1, SPLAY2, SPLAY3, CYTO, FURROW, DYING) = range(24)
N_COL = 24


@njit(cache=True, nogil=True)
def distances(phi, slots, box, out, ell, top):
    """Signed distance to the outline (um, clipped at ``top``) from the fields of some cells."""
    lo = np.float32(1.0 / (1.0 + math.exp(top / ell)))
    e = np.float32(ell)
    for q in range(slots.shape[0]):
        k = slots[q]
        out[q] = -np.float32(top)
        for j in range(box[k, 0], box[k, 1]):
            for i in range(box[k, 2], box[k, 3]):
                c = min(max(phi[k, j, i], lo), np.float32(1.0) - lo)
                out[q, j, i] = e * math.log(c / (np.float32(1.0) - c))


@njit(cache=True, fastmath=True, nogil=True)
def territories(psi, which, slots, u0, v0, step, box, id1, id2, id3, d1, d2, d3, d4):
    """Find the cell under every pixel and its three closest rivals.

    ``psi`` is interpolated with cubic B-splines, so outlines are smooth at any magnification.
    Image ``q`` shows cell ``slots[which[q]]``; pixel x lies at node ``u0[q] + x * step``.
    """
    h, w = id1.shape
    p = psi.shape[1]
    f32 = np.float32
    id1[:] = -1
    id2[:] = -1
    id3[:] = -1
    d1[:] = FAR
    d2[:] = FAR
    d3[:] = FAR
    d4[:] = FAR
    line = np.empty(p, np.float32)
    kx = np.empty(w, np.int64)
    wx = np.empty((w, 4), np.float32)
    for q in range(which.shape[0]):
        a = which[q]
        k = slots[a]
        j0, j1, i0, i1 = max(box[k, 0], 1), min(box[k, 1], p - 2), max(box[k, 2], 1), min(box[k, 3], p - 2)
        x0 = max(int(math.ceil((i0 - u0[q]) / step)), 0)
        x1 = min(int(math.floor((i1 - 1 - u0[q]) / step)) + 1, w)
        y0 = max(int(math.ceil((j0 - v0[q]) / step)), 0)
        y1 = min(int(math.floor((j1 - 1 - v0[q]) / step)) + 1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        for x in range(x0, x1):
            u = u0[q] + x * step
            i = int(u)
            t = u - i
            kx[x] = i - 1
            wx[x, 0] = (1 - t) ** 3 / 6.0
            wx[x, 1] = (3 * t ** 3 - 6 * t * t + 4) / 6.0
            wx[x, 2] = (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6.0
            wx[x, 3] = t ** 3 / 6.0
        for y in range(y0, y1):
            v = v0[q] + y * step
            j = int(v)
            t = v - j
            w0, w1, w2, w3 = (f32((1 - t) ** 3 / 6.0), f32((3 * t ** 3 - 6 * t * t + 4) / 6.0),
                              f32((-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6.0), f32(t ** 3 / 6.0))
            r0, r1, r2, r3 = psi[a, j - 1], psi[a, j], psi[a, j + 1], psi[a, j + 2]
            for i in range(i0 - 1, i1 + 2):
                line[i] = w0 * r0[i] + w1 * r1[i] + w2 * r2[i] + w3 * r3[i]
            for x in range(x0, x1):
                i = kx[x]
                c = wx[x, 0] * line[i] + wx[x, 1] * line[i + 1] + wx[x, 2] * line[i + 2] + wx[x, 3] * line[i + 3]
                if c <= d4[y, x]:
                    continue
                if c <= d3[y, x]:
                    d4[y, x] = c
                    continue
                d4[y, x] = d3[y, x]
                if c > d2[y, x]:
                    d3[y, x] = d2[y, x]
                    id3[y, x] = id2[y, x]
                    if c > d1[y, x]:
                        d2[y, x] = d1[y, x]
                        id2[y, x] = id1[y, x]
                        d1[y, x] = c
                        id1[y, x] = k
                    else:
                        d2[y, x] = c
                        id2[y, x] = k
                else:
                    d3[y, x] = c
                    id3[y, x] = k


@njit(cache=True, fastmath=True, nogil=True)
def borders(id1, id2, id3, d1, d2, d3, d4, table, ox, oy, s, ww, wh, ell, edge, near, cover):
    """Distance ``edge`` of every pixel to the border of its cell (um, < 0 on bare substrate).

    Two sisters share one body until the contractile ring has passed: their border appears
    from both ends inwards (``RING`` runs from beyond the cell's edge to -1.3).  Up to then
    they count as one cell, and ``id2`` becomes the closest true neighbour of the pair.
    ``near`` is the distance to the closest corner of three cells,
    ``cover`` falls to 0 on bare substrate only: two cells in contact leave no gap.
    """
    h, w = id1.shape
    f32 = np.float32
    half = f32(0.5)
    slack = f32(0.8 * ell)
    for y in range(h):
        wy = oy + (y + 0.5) / s
        for x in range(w):
            k = id1[y, x]
            if k < 0:
                edge[y, x] = f32(-9.0)
                near[y, x] = f32(9.0)
                cover[y, x] = f32(0.0)
                continue
            a, b, c = d1[y, x], d2[y, x], d3[y, x]
            d = half * (a - b)
            t = half * (a - c)
            free = a + slack
            i, j = id2[y, x], id3[y, x]
            p = -1                                            # one of two sisters among the closest three
            if i >= 0 and table[k, RING] > f32(-1.3) and (int(table[k, SISTER]) == i or int(table[k, SISTER]) == j):
                p = k
            elif j >= 0 and table[i, RING] > f32(-1.3) and int(table[i, SISTER]) == j:
                p = i
            if p >= 0:
                dx = f32(ox + (x + 0.5) / s) - table[p, MIDX]
                dy = f32(wy) - table[p, MIDY]
                dx -= f32(ww) * f32(math.floor(dx / f32(ww) + half))
                dy -= f32(wh) * f32(math.floor(dy / f32(wh) + half))
                off = abs(dy * table[p, AXC] - dx * table[p, AXS])
                v = min(max((off - table[p, RING]) / f32(2.4) + half, f32(0.0)), f32(1.0))
                v = v * v * (f32(3.0) - f32(2.0) * v)
                u = half * (a - d4[y, x])
                t = u + v * (t - u)
                if p == k and int(table[k, SISTER]) == i:
                    u = half * (a - c)                        # both fields show the common body here
                    d = u + v * (d - u)
                    if v < half:
                        id2[y, x] = j
            v = min(max(free * f32(0.7) + f32(0.1), f32(0.0)), f32(1.0))
            cover[y, x] = v * v * (f32(3.0) - f32(2.0) * v)
            # Smooth minimum of the distances to the neighbour and to bare substrate
            q = max(f32(1.5) - abs(d - free), f32(0.0))
            edge[y, x] = min(d, free) - q * q * f32(1.0 / 6.0)
            near[y, x] = t


@njit(cache=True, fastmath=True, nogil=True, inline="always")
def _bilinear(tile, u, v):
    """Sample a periodic texture whose side is a power of two."""
    mask = np.int32(tile.shape[0] - 1)
    fu, fv = math.floor(u), math.floor(v)
    a, b = np.float32(u - fu), np.float32(v - fv)
    i, j = np.int32(fu) & mask, np.int32(fv) & mask
    i1, j1 = (i + np.int32(1)) & mask, (j + np.int32(1)) & mask
    one = np.float32(1.0)
    return ((tile[j, i] * (one - a) + tile[j, i1] * a) * (one - b) + (tile[j1, i] * (one - a) + tile[j1, i1] * a) * b)


@njit(cache=True, fastmath=True, nogil=True, inline="always")
def _ball(px, py, r_px, d, table, k):
    """Height profile (0..1) of a rounded cell; ``d`` is the distance to its border."""
    f32 = np.float32
    big = table[k, BALL_R]
    q = min(max(d / f32(5.0), f32(0.0)), f32(1.0))
    reach = r_px + max(d, f32(0.0))
    reach += q * q * (f32(3.0) - f32(2.0) * q) * max(big - reach, f32(0.0))
    u = r_px / max(reach, f32(0.5))
    return math.sqrt(max(f32(1.0) - u * u, f32(0.0)))


@njit(cache=True, fastmath=True, nogil=True)
def shade_phase(id1, id2, edge, near, cover, table, ox, oy, s, ww, wh, fine, coarse, dish, tile_px, nuc, opd, scat, gleam):
    """Optical path (rad) of cell bodies and their borders.

    ``gleam`` is the extra light that a rounded cell, a small ball lens, throws into the image.
    """
    h, w = id1.shape
    f32 = np.float32
    half, one = f32(0.5), f32(1.0)
    fw, fh = f32(ww), f32(wh)
    for y in range(h):
        for x in range(w):
            k = id1[y, x]
            d = edge[y, x]
            scat[y, x] = f32(0.0)
            gleam[y, x] = f32(0.0)
            if k < 0 or cover[y, x] < one:                            # matrix and serum protein on the bare dish
                u, v = f32(ox + (x + 0.5) / s) * f32(256.0 / ww), f32(oy + (y + 0.5) / s) * f32(256.0 / wh)
                bare = f32(0.020) * _bilinear(dish, f32(5.0) * u, f32(5.0) * v) + f32(0.014) * _bilinear(dish, u, v)
            else:
                bare = f32(0.0)
            opd[y, x] = bare
            if k < 0 or cover[y, x] <= f32(0.0):
                continue
            d = max(d, f32(0.0))
            wx, wy = f32(ox + (x + 0.5) / s), f32(oy + (y + 0.5) / s)
            dx = wx - table[k, CX]
            dy = wy - table[k, CY]
            dx -= fw * f32(math.floor(dx / fw + half))
            dy -= fh * f32(math.floor(dy / fh + half))
            m = table[k, ROUND]
            tf = _bilinear(fine, (dx + table[k, TX]) * tile_px, (dy + table[k, TY]) * tile_px)
            tc = _bilinear(coarse, (dx + table[k, TX]) * tile_px, (dy + table[k, TY]) * tile_px)
            # Apical surface: falls off towards the border, bulges over the nucleus
            t = one - min(max(d, f32(0.0)) / f32(5.0), one)
            t = one - t * t * t
            r2 = (dx * dx + dy * dy) / (table[k, BALL_R] * table[k, BALL_R])
            bump = math.exp(f32(-1.5) * r2)
            flat = table[k, HEIGHT] * (f32(0.50) + f32(0.10) * t + f32(0.30) * bump)
            # The cleft between two cells is where the light path is shortest; how clearly it
            # shows depends on how steeply the lateral membranes stand
            seam = vary = f32(0.0)
            if d < f32(6.5):
                j = id2[y, x]
                vary = f32(0.6)
                if j >= 0:
                    ex = wx - table[j, CX]
                    ey = wy - table[j, CY]
                    ex -= fw * f32(math.floor(ex / fw + half))
                    ey -= fh * f32(math.floor(ey / fh + half))
                    vary = _bilinear(coarse, (dx + ex + table[k, TX] + table[j, TX]) * tile_px * f32(0.18),
                                     (dy + ey + table[k, TY] + table[j, TY]) * tile_px * f32(0.18))
                    vary = min(max(f32(0.55) + f32(0.60) * vary, f32(-0.45)), f32(1.7))
                    m2 = max(m, table[j, ROUND])
                    vary *= one - f32(0.7) * m2
                    sure = min(max((near[y, x] - edge[y, x]) / f32(1.1), f32(0.0)), one)
                    vary = f32(0.55) + sure * (vary - f32(0.55))      # see shade_junctions
                # Upright membranes give a fine line, slanting ones a broad one
                seam = d / (f32(0.44) + f32(0.20) * abs(vary))
                seam = math.exp(-seam * seam)
                flat -= table[k, HEIGHT] * f32(0.38) * seam * vary
                wide = d / f32(1.9) - one
                flat += f32(0.05) * vary * math.exp(-wide * wide)    # cortical ridge next to the cleft
            grain = (f32(0.060) * tf + f32(0.055) * tc) * t * (f32(0.55) + f32(0.6) * bump) * (one - f32(0.80) * nuc[y, x])
            body = (one - m) * flat + (one - f32(0.55) * m) * grain
            if m > f32(0.002):
                bx = wx - table[k, BX]
                by = wy - table[k, BY]
                bx -= fw * f32(math.floor(bx / fw + half))
                by -= fh * f32(math.floor(by / fh + half))
                z = _ball(bx, by, math.sqrt(bx * bx + by * by), d, table, k)
                body += m * (f32(0.35) * table[k, HEIGHT] + table[k, BALL_H] * z * (one + f32(0.035) * tc + f32(0.02) * tf))
                gleam[y, x] = cover[y, x] * m * (f32(2.0) - m) * table[k, BALL_H] * z * z * z * (one + f32(0.10) * tc + f32(0.06) * tf)
            opd[y, x] = body * cover[y, x] + bare * (one - cover[y, x])
            scat[y, x] = cover[y, x] * (f32(0.05) * seam * abs(vary) + f32(0.15) * m)


@njit(cache=True, fastmath=True, nogil=True)
def shade_junctions(id1, id2, edge, near, cover, table, ox, oy, s, ww, wh, fine, coarse, tile_px, nuc, width, focus, out):
    """E-cadherin: the apical belt, the leaning lateral walls below it and a cytoplasmic pool."""
    h, w = id1.shape
    f32 = np.float32
    half, one = f32(0.5), f32(1.0)
    fw, fh = f32(ww), f32(wh)
    sharp = f32(1.0 / width)
    gain = f32(0.62 / width)
    lift = f32(focus)
    for y in range(h):
        for x in range(w):
            k = id1[y, x]
            d = edge[y, x]
            if k < 0 or cover[y, x] <= f32(0.0):
                out[y, x] = f32(0.0)
                continue
            wx, wy = f32(ox + (x + 0.5) / s), f32(oy + (y + 0.5) / s)
            dx = wx - table[k, CX]
            dy = wy - table[k, CY]
            dx -= fw * f32(math.floor(dx / fw + half))
            dy -= fh * f32(math.floor(dy / fh + half))
            m = table[k, ROUND]
            own = table[k, ECAD]
            tc = _bilinear(coarse, (dx + table[k, TX]) * tile_px, (dy + table[k, TY]) * tile_px)
            tf = _bilinear(fine, (dx + table[k, TX]) * tile_px, (dy + table[k, TY]) * tile_px)
            sig = f32(0.0)
            j = id2[y, x]
            if d < f32(7.0):
                other = own
                lean = f32(0.0)
                bead = f32(0.0)
                mm = m
                r = math.sqrt(dx * dx + dy * dy) + f32(1e-3)
                # Next to a corner two neighbours are equally close: what depends on the neighbour
                # fades out there, or the corner would flicker whenever the two swap places
                sure = min(max((near[y, x] - edge[y, x]) / f32(1.1), f32(0.0)), one)
                if j >= 0:
                    other = table[j, ECAD]
                    ex = wx - table[j, CX]
                    ey = wy - table[j, CY]
                    ex -= fw * f32(math.floor(ex / fw + half))
                    ey -= fh * f32(math.floor(ey / fh + half))
                    q = math.sqrt(ex * ex + ey * ey) + f32(1e-3)
                    mm = max(m, table[j, ROUND])
                    # Lateral walls lean towards the cell that spreads less at its base
                    lean = (table[k, SPLAY0] + table[k, SPLAY1] * (dx * table[k, SPLAY2] + dy * table[k, SPLAY3]) / r
                            - table[j, SPLAY0] - table[j, SPLAY1] * (ex * table[j, SPLAY2] + ey * table[j, SPLAY3]) / q)
                    # Moves with the material of both cells
                    u = half * (dx + ex + table[k, TX] + table[j, TX]) * tile_px
                    v = half * (dy + ey + table[k, TY] + table[j, TY]) * tile_px
                    bead = f32(0.75) * _bilinear(coarse, u * f32(0.55), v * f32(0.55)) + f32(0.45) * _bilinear(fine, u * f32(0.8), v * f32(0.8))
                    other = own + sure * (other - own)
                    mm = m + sure * (mm - m)
                    lean *= sure
                    bead *= sure
                amount = half * (own + other) * (one + f32(0.35) * mm)
                a = d * sharp
                corner = near[y, x] / f32(1.5)
                belt = math.exp(-half * a * a) * gain * min(max(f32(0.92) + f32(0.40) * bead, f32(0.18)), f32(2.4))
                belt *= one + f32(0.30) * math.exp(-corner * corner)
                # Below the belt the membrane continues as a slanted sheet
                run = abs(lean) * f32(1.15) + f32(0.5)
                q = min(max((run - d) / f32(0.8) + half, f32(0.0)), one)
                wall = q * f32(0.62) / (run + f32(0.8)) * (f32(0.85) + f32(0.35) * tf)
                q = d / f32(0.7)
                mine = min(max(lean / f32(0.8) + half, f32(0.0)), one)      # on whose side it lies
                wall = mine * wall + (one - mine) * f32(0.25) * math.exp(-q * q)
                sig = amount * (belt * (one - f32(0.35) * min(abs(lift) * f32(0.2), one)) + wall)
            pool = f32(0.050) * (one + f32(0.30) * tc + f32(0.22) * tf) * (one - f32(0.55) * nuc[y, x]) * (one + f32(1.6) * m)
            r2 = (dx * dx + dy * dy) / (table[k, BALL_R] * table[k, BALL_R])
            pool *= f32(0.55) + f32(0.9) * math.exp(f32(-2.0) * r2)
            out[y, x] = (sig + pool * own * table[k, CYTO]) * cover[y, x]


@njit(cache=True, fastmath=True, nogil=True)
def shade_cytoplasm(id1, edge, table, ox, oy, s, ww, wh, coarse, tile_px, nuc, level, out):
    """A soluble reporter: follows the thickness of the cell, dimmer in the nucleus."""
    h, w = id1.shape
    f32 = np.float32
    half, one = f32(0.5), f32(1.0)
    fw, fh = f32(ww), f32(wh)
    for y in range(h):
        for x in range(w):
            k = id1[y, x]
            d = edge[y, x]
            if k < 0 or d <= f32(-0.3) or level[k] <= f32(0.0):
                out[y, x] = f32(0.0)
                continue
            dx = f32(ox + (x + 0.5) / s) - table[k, CX]
            dy = f32(oy + (y + 0.5) / s) - table[k, CY]
            dx -= fw * f32(math.floor(dx / fw + half))
            dy -= fh * f32(math.floor(dy / fh + half))
            tc = _bilinear(coarse, (dx + table[k, TX]) * tile_px, (dy + table[k, TY]) * tile_px)
            t = one - min(max(d, f32(0.0)) / f32(6.0), one)
            t = one - t * t * t
            out[y, x] = level[k] * (f32(0.45) + f32(0.55) * t) * (one + f32(0.10) * tc) * (one - f32(0.85) * nuc[y, x])


@njit(cache=True, fastmath=True, nogil=True)
def stamp_nuclei(px, py, radii, cs, sn, amp, soft, level, contrast, spin, toff, tile, tile_px, s, body, glow, chroma):
    """Draw nuclei given in polar form.

    ``radii`` holds the outline (um) at equal steps of the diamond angle, which needs no
    arctangent.  ``body`` receives the coverage, ``glow`` the stained chromatin and ``chroma``
    the bare chromatin texture.  ``soft`` is the width of the rim (um): nuclei off the focal
    plane have softer outlines.
    """
    h, w = body.shape
    n = radii.shape[1]
    f32 = np.float32
    one = f32(1.0)
    inv = f32(1.0 / s)
    for q in range(px.shape[0]):
        if amp[q] <= f32(0.004):
            continue
        big = f32(0.0)
        for a in range(n):
            big = max(big, radii[q, a])
        r = (big + f32(2.5) * soft[q]) * f32(s)
        x0, x1 = max(int(px[q] - r), 0), min(int(px[q] + r) + 2, w)
        y0, y1 = max(int(py[q] - r), 0), min(int(py[q] + r) + 2, h)
        for y in range(y0, y1):
            dy = (f32(y) + f32(0.5) - py[q]) * inv
            for x in range(x0, x1):
                dx = (f32(x) + f32(0.5) - px[q]) * inv
                l1 = abs(dx) + abs(dy) + f32(1e-5)
                p = dy / l1
                p = (f32(2.0) - p) if dx < f32(0.0) else p           # -1 .. 3 around the circle
                p = (p + one) * f32(0.25 * n)
                i = int(p)
                b = p - f32(i)
                i = i % n
                rad = radii[q, i] + b * (radii[q, i + 1 if i + 1 < n else 0] - radii[q, i])
                d = math.sqrt(dx * dx + dy * dy)
                e = (rad - d) / soft[q]
                if e < f32(-2.0):
                    continue
                c = min(max(f32(0.5) + f32(0.25) * e, f32(0.0)), one)
                c = c * c * (f32(3.0) - f32(2.0) * c)
                u = min(d / rad, one)
                dome = math.sqrt(math.sqrt(max(one - u * u, f32(0.0))) * f32(0.45) + f32(0.55))
                a = dx * cs[q] + dy * sn[q]
                b = dy * cs[q] - dx * sn[q]
                t = _bilinear(tile, (a + toff[q]) * tile_px, (b + f32(1.7) * toff[q]) * tile_px)
                body[y, x] = max(body[y, x], c * amp[q])
                chroma[y, x] += c * amp[q] * t
                # A slightly brighter rim: heterochromatin lines the envelope
                rim = math.exp(-(u - f32(0.93)) ** 2 * f32(90.0)) * f32(0.07)
                glow[y, x] += amp[q] * level[q] * c * dome * max(one + contrast[q] * t + rim, f32(0.25))


@njit(cache=True, fastmath=True, nogil=True)
def stamp_ellipses(out, gx, gy, ga, gb, gc, gs, amp, soft, owner, who):
    """Add ellipses at pixel positions; ``who[q] >= 0`` confines a spot to one cell.

    ``soft`` = 0 draws a solid bead (the path through a sphere), 1 a blurred spot.
    """
    h, w = out.shape
    f32 = np.float32
    one = f32(1.0)
    for q in range(gx.shape[0]):
        if abs(amp[q]) < f32(1e-4):
            continue
        a, b = ga[q] + f32(0.45), gb[q] + f32(0.45)
        gain = amp[q] * min(one, ga[q] * gb[q] / (a * b) * f32(1.25))
        r = max(a, b)
        x0, x1 = max(int(math.floor(gx[q] - r)), 0), min(int(math.ceil(gx[q] + r)) + 1, w)
        y0, y1 = max(int(math.floor(gy[q] - r)), 0), min(int(math.ceil(gy[q] + r)) + 1, h)
        for y in range(y0, y1):
            dy = f32(y) + f32(0.5) - gy[q]
            for x in range(x0, x1):
                if who[q] >= 0 and owner[y, x] != who[q]:
                    continue
                dx = f32(x) + f32(0.5) - gx[q]
                u = (dx * gc[q] + dy * gs[q]) / a
                v = (dy * gc[q] - dx * gs[q]) / b
                z = one - u * u - v * v
                if z <= f32(0.0):
                    continue
                out[y, x] += gain * (soft[q] * z * z + (one - soft[q]) * math.sqrt(z))


@njit(cache=True, fastmath=True, nogil=True)
def stamp_rods(out, rx, ry, ra, rl, rw, amp, bend):
    """Chromosomes: short bent rods with soft flanks (all in pixels); overlaps saturate."""
    h, w = out.shape
    f32 = np.float32
    one = f32(1.0)
    for q in range(rx.shape[0]):
        if amp[q] < f32(0.003):
            continue
        c, s = f32(math.cos(ra[q])), f32(math.sin(ra[q]))
        width = max(rw[q], f32(0.55))
        gain = amp[q] * rw[q] / width
        r = rl[q] + f32(2.6) * width
        x0, x1 = max(int(rx[q] - r), 0), min(int(rx[q] + r) + 2, w)
        y0, y1 = max(int(ry[q] - r), 0), min(int(ry[q] + r) + 2, h)
        for y in range(y0, y1):
            dy = f32(y) + f32(0.5) - ry[q]
            for x in range(x0, x1):
                dx = f32(x) + f32(0.5) - rx[q]
                u = dx * c + dy * s
                v = dy * c - dx * s - bend[q] * u * u / max(rl[q], one)
                u = max(abs(u) - rl[q], f32(0.0))
                d = (u * u + v * v) / (width * width)
                if d < f32(6.0):
                    out[y, x] += gain * math.exp(-f32(0.8) * d)


@njit(cache=True, fastmath=True, nogil=True)
def interfere(re, im, dre, dim, t, out):
    """Zernike phase contrast: the direct wave is dimmed to ``t`` and shifted by a quarter period."""
    h, w = out.shape
    f32 = np.float32
    q = f32(t)
    norm = f32(1.0 / (t * t))
    for y in range(h):
        for x in range(w):
            a = re[y, x] - dre[y, x] + q * dim[y, x]
            b = im[y, x] - dim[y, x] - q * dre[y, x]
            out[y, x] = (a * a + b * b) * norm


@njit(cache=True, fastmath=True, nogil=True)
def wave(opd, loss, re, im):
    """Complex amplitude behind the sample.

    Sine and cosine from their series at a quarter of the angle, doubled twice: the compiler can
    vectorise that, and it is exact to 1e-4 for the few radians a cell is thick.
    """
    h, w = opd.shape
    f32 = np.float32
    one, two = f32(1.0), f32(2.0)
    for y in range(h):
        for x in range(w):
            a = one - loss[y, x]
            q = f32(0.25) * opd[y, x]
            q2 = q * q
            s = q * (one - q2 * f32(1 / 6) * (one - q2 * f32(1 / 20) * (one - q2 * f32(1 / 42))))
            c = one - q2 * f32(0.5) * (one - q2 * f32(1 / 12) * (one - q2 * f32(1 / 30) * (one - q2 * f32(1 / 56))))
            s, c = two * s * c, one - two * s * s
            re[y, x] = a * (one - two * s * s)
            im[y, x] = a * two * s * c


@njit(cache=True, fastmath=True, nogil=True)
def expose(sig, flat, gain, offset, shot, read, pool, start, out):
    """Camera: illumination profile, photon and read noise, 8-bit conversion.

    ``start`` gives every row its own place in the ``pool`` of normal deviates: with a single
    offset the noise of two frames would be shifted copies of each other.
    """
    h, w = sig.shape
    f32 = np.float32
    g, o, a, b = f32(gain), f32(offset), f32(shot), f32(read * read)
    for y in range(h):
        row = pool[start[y]:start[y] + w]
        for x in range(w):
            c = sig[y, x] * flat[y, x] * g
            c += math.sqrt(max(c, f32(0.0)) * a + b) * row[x] + o + f32(0.5)
            out[y, x] = np.uint8(min(max(c, f32(0.0)), f32(255.0)))
