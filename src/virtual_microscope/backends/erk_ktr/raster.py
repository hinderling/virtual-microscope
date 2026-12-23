"""Numba kernels that draw cells, nuclei and small structures."""
from __future__ import annotations

import numpy as np
from numba import njit

from virtual_microscope.backends.erk_ktr.cells import fast_atan2, seam

_TWO_PI = 2.0 * np.pi
N_OUT = 192                     # outline samples for drawing
F = np.float32

# optical path (radians at 550 nm)
RAD_PER_UM = 0.21               # cytoplasm against medium
NUCLEUS_RAD = -0.19             # nucleoplasm is less dense than the organelle-rich cytoplasm
ENVELOPE_RAD = 0.21
NUCLEOLUS_RAD = 0.40
RUFFLE_RAD = 0.24
WEB_RAD = 0.125                 # mitochondria, vesicles, granules

# cell shape (um)
LAMELLA_H = 0.32                # height of a lamella
SLAB_H = 1.05                   # height of the cell body away from the nucleus

# columns of ``shape``, one row per cell
(S_MOUND, S_WIDTH, S_AXIS, S_ELONG, S_SPREAD, S_NUC_ANG, S_ROUND_R, S_SOFT, S_ENVELOPE, S_AMOUNT, S_WEB, S_GLARE,
 S_PLATE, S_CLEAVE, S_SPINDLE, S_SEP1, S_SEP2, S_LOBE1, S_LOBE2, S_SKEW, S_FILL, S_CLOSE, S_LEAN, S_TILT, S_FRESH) = range(25)
N_SHAPE = 25


@njit(cache=True, nogil=True, fastmath=True)
def _sample(tile, x, y):
    """Periodic bilinear lookup (the tiles repeat their first row and column at the end)."""
    n = tile.shape[0] - 1
    x -= F(n) * np.floor(x / F(n))
    y -= F(n) * np.floor(y / F(n))
    i, j = min(int(x), n - 1), min(int(y), n - 1)
    fx, fy = x - F(i), y - F(j)
    a = tile[j, i] + fx * (tile[j, i + 1] - tile[j, i])
    return a + fy * (tile[j + 1, i] + fx * (tile[j + 1, i + 1] - tile[j + 1, i]) - a)


@njit(cache=True, nogil=True, fastmath=True)
def _fade(x):
    """exp(-x) for x >= 0, to about 0.01 and several times faster."""
    x = max(F(1.0) - F(x) * F(0.03125), F(0.0))
    x *= x
    x *= x
    x *= x
    x *= x
    return x * x


@njit(cache=True, nogil=True)
def upsample(r, k, out):
    """Periodic Catmull-Rom interpolation of the rows of ``r`` to ``k`` times as many samples."""
    n = r.shape[1]
    for i in range(r.shape[0]):
        for v in range(n):
            p0, p1 = r[i, v - 1 if v > 0 else n - 1], r[i, v]
            p2, p3 = r[i, v + 1 if v + 1 < n else 0], r[i, (v + 2) % n]
            a, b, c = p2 - p0, 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3, 3.0 * p1 - p0 - 3.0 * p2 + p3
            for m in range(k):
                u = m / k
                out[i, v * k + m] = p1 + 0.5 * u * (a + u * (b + u * c))


@njit(cache=True, nogil=True, fastmath=True)
def _ease(x):
    x = min(max(F(x), F(0.0)), F(1.0))
    return x * x * (F(3.0) - F(2.0) * x)


@njit(cache=True, nogil=True, fastmath=True)
def _soft_limit(x):
    """tanh(x), to about 0.02."""
    x = min(max(x, F(-3.0)), F(3.0))
    return x * (F(27.0) + x * x) / (F(27.0) + F(9.0) * x * x)


@njit(cache=True, nogil=True, fastmath=True)
def _nucleolus(o, px, py, wob, blur):
    """Density of nucleolus ``o`` at ``px, py`` (in nuclear radii); ``wob`` makes its outline irregular."""
    if o[2] <= F(0.0) or o[5] <= F(0.0):
        return F(0.0)
    ex, ey = px - o[0], py - o[1]
    a, b = (ex * o[6] + ey * o[7]) / o[2], (ey * o[6] - ex * o[7]) / o[3]
    soft = max(o[8], F(0.5) * blur / o[3])
    return o[5] * _ease((F(1.0) - np.sqrt(a * a + b * b) - wob) / (F(2.0) * soft) + F(0.5))


@njit(cache=True, nogil=True)
def pack_rim(r, sheet, lamel, joined, rim):
    """Collect what the drawing needs along the outline: radius, slope factor, sheet, lamellipod, junction.

    The first sample is repeated at the end.  The slope factor turns the distance to the edge along
    the ray into the distance at right angles to the edge.
    """
    n = r.shape[1]
    per_a = n / _TWO_PI
    for i in range(r.shape[0]):
        for k in range(n + 1):
            m = k if k < n else 0
            slope = 0.5 * (r[i, m + 1 if m + 1 < n else 0] - r[i, m - 1 if m > 0 else n - 1]) * per_a / r[i, m]
            rim[i, k, 0], rim[i, k, 1], rim[i, k, 2] = r[i, m], 1.0 / np.sqrt(1.0 + slope * slope), sheet[i, m]
            rim[i, k, 3], rim[i, k, 4] = lamel[i, m], joined[i, m]


@njit(cache=True, nogil=True, fastmath=True)
def _spans(rim, cx, cy, y0, y1, w, left, right):
    """Pixels ``left[y]:right[y]`` of rows ``y0:y1`` that a cell can touch.  ``cx, cy``: its centre, all in px.

    ``rim``: outline points relative to the centre (px)."""
    for y in range(y0, y1):
        left[y - y0], right[y - y0] = w, 0
    n = rim.shape[0]
    for k in range(n):
        m = k + 1 if k + 1 < n else 0
        xa, xb = cx + rim[k, 0], cx + rim[m, 0]
        ya, yb = cy + rim[k, 1], cy + rim[m, 1]
        lo, hi = int(np.floor(min(xa, xb))), int(np.floor(max(xa, xb))) + 2
        for y in range(max(y0, int(np.floor(min(ya, yb)))), min(y1, int(np.floor(max(ya, yb))) + 2)):
            left[y - y0] = min(left[y - y0], max(lo, 0))
            right[y - y0] = max(right[y - y0], min(hi, w))


@njit(cache=True, nogil=True, fastmath=True)
def _grain(tile, n, tx, ty, step, out):
    """``n`` samples of a periodic tile along a row, ``step`` tile pixels apart."""
    size = tile.shape[0] - 1                # (the tiles repeat their first row and column at the end)
    tx -= size * np.floor(tx / size)
    ty -= size * np.floor(ty / size)
    j = min(int(ty), size - 1)
    fy = F(ty - j)
    if abs(step - 1.0) < 1e-9:              # one tile pixel per image pixel: the weights are the same everywhere
        i = min(int(tx), size - 1)
        fx = F(tx - i)
        a, b, c, d = (F(1.0) - fx) * (F(1.0) - fy), fx * (F(1.0) - fy), (F(1.0) - fx) * fy, fx * fy
        m = 0
        while m < n:
            run = min(n - m, size - i)
            for q in range(run):
                out[m + q] = a * tile[j, i + q] + b * tile[j, i + q + 1] + c * tile[j + 1, i + q] + d * tile[j + 1, i + q + 1]
            m += run
            i = 0
        return
    for m in range(n):
        i = min(int(tx), size - 1)
        fx = F(tx - i)
        a = tile[j, i] + fx * (tile[j, i + 1] - tile[j, i])
        out[m] = a + fy * (tile[j + 1, i] + fx * (tile[j + 1, i + 1] - tile[j + 1, i]) - a)
        tx += step
        if tx >= size:
            tx -= size


@njit(cache=True, nogil=True, fastmath=True)
def draw_cells(y_lo, y_hi, mode, out, aux, base, lens, scale, origin, cen, rim, dist, dist_org, dist_scale, dist_shape,
               nuc, nuc_r, nucleoli, shape, level, tex, web_at, fine, coarse, chroma, ridges, web, tex_scale, time):
    """Add every cell to rows ``y_lo:y_hi``.

    Modes: 0 optical path (``base``: the smooth body alone, ``aux``: scatter, ``lens``: light focused by round
    cells), 2 membrane, 4 cytosolic reporter.  ``level[i] = (signal, second signal)``: expression, or cytoplasmic
    and nuclear reporter.  ``dist[i]`` is the distance to the cell edge on a coarse grid (um).

    A cell is drawn row by row.  Each quantity is computed for a whole row before the next one, in short loops
    that the compiler can vectorise.  This is several times faster than finishing one pixel after the other.
    """
    w = out.shape[1]
    n_rim = rim.shape[1] - 1
    per_a = F(n_rim / _TWO_PI)
    um = F(1.0 / scale)
    fscale, zero, one = F(scale), F(0.0), F(1.0)
    turn = F(n_rim)
    step = tex_scale / scale
    fstep, fine_scale = F(step), F(tex_scale)
    size = fine.shape[0] - 1
    o1, o2 = 0.37 * size, 0.61 * size
    RHO, TH, RAY, SH, ACT, JN = np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F)
    D, G1, G2, G3 = np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F)
    RISE, H, DOME, BLUR, DEEP, CORE = np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F)
    COV, ORG, CLEAR, RUF, V = np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F), np.empty(w, F)
    IN, ND, NL = np.empty(w, F), np.empty(w, F), np.empty(w, F)
    left, right = np.empty(y_hi - y_lo, np.int64), np.empty(y_hi - y_lo, np.int64)
    points = np.empty((n_rim, 2))
    for i in range(cen.shape[0]):
        amount = F(shape[i, S_AMOUNT])
        if amount < 1e-3:
            continue
        cx, cy = (cen[i, 0] - origin[0]) * scale, (cen[i, 1] - origin[1]) * scale
        rmax = (rim[i, :, 0].max() + 1.0) * scale + 2.0
        y0, y1 = max(y_lo, int(cy - rmax)), min(y_hi, int(cy + rmax) + 2)
        if y0 >= y1 or cx + rmax < 0.0 or cx - rmax > w:
            continue
        for k in range(n_rim):
            points[k, 0], points[k, 1] = rim[i, k, 0] * scale * np.cos(k * _TWO_PI / n_rim), rim[i, k, 0] * scale * np.sin(k * _TWO_PI / n_rim)
        _spans(points, cx, cy, y0, y1, w, left, right)

        hm, spread = F(shape[i, S_MOUND]), F(shape[i, S_SPREAD])
        lm, elong = F(shape[i, S_WIDTH]), F(shape[i, S_ELONG])
        ca, sa = F(np.cos(shape[i, S_AXIS])) / (lm * elong), F(np.sin(shape[i, S_AXIS])) / (lm * elong)
        cb, sb = ca * elong * elong, sa * elong * elong
        cn, sn = F(np.cos(shape[i, S_NUC_ANG])), F(np.sin(shape[i, S_NUC_ANG]))
        envelope, webby = F(shape[i, S_ENVELOPE]), F(shape[i, S_WEB])
        nmax = F(nuc_r[i].max()) + um
        nmean = F(nuc_r[i].mean())
        around = one / (F(0.75) * lm)
        flat = one - spread
        cleave, plate = F(shape[i, S_CLEAVE]), F(shape[i, S_PLATE])
        cs, ss = F(np.cos(shape[i, S_SPINDLE])), F(np.sin(shape[i, S_SPINDLE]))
        sep1, sep2, lobe1, lobe2 = F(shape[i, S_SEP1]), F(shape[i, S_SEP2]), F(shape[i, S_LOBE1]), F(shape[i, S_LOBE2])
        skew, fill, close = F(shape[i, S_SKEW]), F(shape[i, S_FILL]) + F(1e-3), F(shape[i, S_CLOSE])
        glare, soft_edge, ball_r = F(shape[i, S_GLARE]), F(shape[i, S_SOFT]), F(shape[i, S_ROUND_R])
        inwards = F(tex[i, 1] - 0.75 * time)
        lone, tilt = shape[i, S_LEAN], shape[i, S_TILT]
        deep = max(F(dist[i].max()), one) if flat > zero else one       # the dome peaks where the edge is furthest away
        deep += (lobe1 - deep) * F(shape[i, S_FRESH])                   # a newborn is still as thick as her mother was
        cell_x, cell_y = cen[i, 0], cen[i, 1]
        gs = F(dist_scale)
        g_lim = F(dist_shape[i, 1]) - F(1.01)
        trust = one / max(F(1.6) + F(5.0) * flat, F(2.2) / gs)
        for y in range(y0, y1):
            x0 = left[y - y0]
            n = right[y - y0] - x0
            if n <= 0:
                continue
            wx0, wy = x0 / scale + origin[0], y / scale + origin[1]
            dx0, dy = F(wx0 - cell_x), F(wy - cell_y)
            ady, dy2 = abs(dy), dy * dy

            # polar coordinates
            for m in range(n):
                dx = dx0 + F(m) * um
                RHO[m] = np.sqrt(dx * dx + dy2)
            for m in range(n):
                dx = dx0 + F(m) * um
                adx = abs(dx)
                a = min(adx, ady) / max(max(adx, ady), F(1e-9))
                s = a * a
                t = ((F(-0.0464964749) * s + F(0.15931422)) * s - F(0.327622764)) * s * a + a
                t = F(1.57079637) - t if ady > adx else t
                t = F(3.14159274) - t if dx < zero else t
                t = -t if dy < zero else t
                t *= per_a
                TH[m] = t + turn if t < zero else t
            # distance to the edge along the ray, state of the edge in that direction
            for m in range(n):
                k = min(int(TH[m]), n_rim - 1)
                f = TH[m] - F(k)
                e = one - f
                RAY[m] = (rim[i, k, 0] * e + rim[i, k + 1, 0] * f - RHO[m]) * (rim[i, k, 1] * e + rim[i, k + 1, 1] * f)
                SH[m] = (rim[i, k, 2] * e + rim[i, k + 1, 2] * f) * spread
                ACT[m] = rim[i, k, 3] * e + rim[i, k + 1, 3] * f
                JN[m] = rim[i, k, 4] * e + rim[i, k + 1, 4] * f
            # distance to the edge: exact ray formula at the rim, grid inside
            gx0 = F((wx0 - dist_org[i, 0]) * dist_scale)
            gy = min(max((wy - dist_org[i, 1]) * dist_scale, 0.0), dist_shape[i, 0] - 1.01)
            iy = int(gy)
            fy = F(gy - iy)
            for m in range(n):
                gx = min(max(gx0 + F(m) * um * gs, zero), g_lim)
                ix = int(gx)
                fx = gx - F(ix)
                a = dist[i, iy, ix] + fx * (dist[i, iy, ix + 1] - dist[i, iy, ix])
                D[m] = a + fy * (dist[i, iy + 1, ix] + fx * (dist[i, iy + 1, ix + 1] - dist[i, iy + 1, ix]) - a)
            for m in range(n):
                b = min(max(D[m] * trust, zero), one)
                b = b * b * (F(3.0) - F(2.0) * b)
                ray = max(RAY[m], zero)
                D[m] = min(ray, D[m] + F(0.8)) * (one - b) + D[m] * b
            if flat > zero:
                for m in range(n):
                    DEEP[m], CORE[m] = deep, min(deep, ball_r)
            if cleave > zero:                    # two discs that melt into each other, parted by new membrane in the end
                mean = F(0.5) * (lobe1 + lobe2)
                width = np.sqrt(max(mean * mean - F(0.25) * (sep1 + sep2) ** 2, F(0.01)))
                for m in range(n):
                    dx = dx0 + F(m) * um
                    a, b = dx * cs + dy * ss, dy * cs - dx * ss
                    e1 = lobe1 - np.sqrt((a - sep1) ** 2 + (b - skew) ** 2)
                    e2 = lobe2 - np.sqrt((a + sep2) ** 2 + (b - skew) ** 2)
                    e = max(e1, e2) + F(0.25) * fill * max(zero, one - abs(e1 - e2) / fill) ** 2
                    ray = max(RAY[m], zero)
                    near = _ease(0.1 - 1.15 * (a - sep1) / lobe1 if a > zero else 0.1 + 1.15 * (a + sep2) / lobe2)
                    e = min(ray, max(e, zero) * F(near) + ray * F(1.0 - near))
                    # it grows inwards from the furrow
                    if close > zero:
                        shut = _ease(2.0 * close - min(max(1.0 - (b - skew) * (b - skew) / (width * width), 0.0), 1.0))
                        if shut > 0.0:
                            e = min(e, F(abs(a - seam(b, mean, lone, tilt)) + (1.0 - shut) * 0.5 * mean))
                    D[m] += (e - D[m]) * cleave
                    one_side = lobe2 + (lobe1 - lobe2) * F(_ease(0.5 + 0.7 * a / mean))
                    DEEP[m] += (one_side - DEEP[m]) * cleave
                    CORE[m] = min(DEEP[m], ball_r + (one_side - ball_r) * cleave)

            # texture, attached to the nucleus but renewed and warped all the time
            ndx0, ndy = F(wx0 - nuc[i, 0]), F(wy - nuc[i, 1])
            web_x, web_y = F(wx0 - nuc[i, 0] + tex[i, 0]), F(wy - nuc[i, 1] + tex[i, 1])
            tx, ty = (wx0 - nuc[i, 0] + tex[i, 0]) * tex_scale, (wy - nuc[i, 1] + tex[i, 1]) * tex_scale
            _grain(fine, n, tx, ty, step, G1)
            _grain(coarse, n, tx, ty, step, G2)
            _grain(coarse, n, tx + o1, ty + o2, step, G3)

            # height: a thin margin, a soft flank, a body that is highest over the nucleus
            for m in range(n):
                a = D[m] / ((F(1.7) + F(5.2) * SH[m]) * (one + F(0.16) * G3[m]))
                RISE[m] = one - _fade(a * a)
            for m in range(n):
                ndx = ndx0 + F(m) * um
                u, v = ndx * ca + ndy * sa, ndy * cb - ndx * sb
                m2 = u * u + v * v
                H[m] = (F(LAMELLA_H) * (one - _fade(D[m] * F(1.0 / 0.45))) * (one + F(0.18) * G2[m])
                        + (F(SLAB_H) * (one - F(0.45) * SH[m]) + hm * _fade(m2 * (F(0.75) + F(0.25) * m2))) * RISE[m])
            if flat > zero:                      # a ball in the middle of a thin margin (a fried egg)
                if deep > ball_r + F(0.05):      # the margin is wide here and missing there
                    for m in range(n):
                        g4 = _sample(coarse, F(0.30) * (F(tx) + F(m) * fstep) + F(0.23) * size, F(0.30 * ty))
                        gap = (DEEP[m] - CORE[m]) * min(max(F(0.75) + F(0.85) * g4 + F(0.30) * G3[m], zero), F(2.2))
                        DEEP[m] = CORE[m] + gap
                for m in range(n):
                    dd = min(max(D[m] - (DEEP[m] - CORE[m]), zero), CORE[m])
                    a = dd * F(1.0 / 1.5)
                    BLUR[m] = one - _fade(a * a)            # the widest part of a ball is above the focal plane
                    DOME[m] = np.sqrt(dd * (F(2.0) * CORE[m] - dd)) / CORE[m]
                    DEEP[m] = dd
                for m in range(n):
                    ball = F(1.7) * DOME[m] * CORE[m] + F(4.0) * min(one - _fade(D[m] / soft_edge), F(0.22) + BLUR[m])
                    H[m] = H[m] * spread + ball * flat

            for m in range(n):
                COV[m] = min(one, max(zero, RAY[m] * fscale + F(0.5))) * amount

            # organelles crowd around the nucleus and stay out of the margin; in a round cell they are
            # everywhere but in the spindle
            for m in range(n):
                ndx = ndx0 + F(m) * um
                rn = np.sqrt(ndx * ndx + ndy * ndy)
                ORG[m] = _fade(max(rn - nmean, zero) * around) * (F(0.25) + F(0.75) * RISE[m]) * RISE[m] * webby
            # nucleus
            first = last = 0
            if envelope > zero and abs(ndy) < nmax:
                half = np.sqrt(nmax * nmax - ndy * ndy)
                first = min(max(int((-half - ndx0) * fscale), 0), n)
                last = min(max(int((half - ndx0) * fscale) + 2, first), n)
            for m in range(first, last):
                ndx = ndx0 + F(m) * um
                tn = fast_atan2(ndy, ndx) * per_a
                if tn < zero:
                    tn += turn
                kn = min(int(tn), n_rim - 1)
                fn = F(tn - kn)
                nd = nuc_r[i, kn] * (one - fn) + nuc_r[i, kn + 1] * fn - np.sqrt(ndx * ndx + ndy * ndy)
                inside = min(one, max(zero, nd * fscale + F(0.5))) * envelope
                nl = zero
                if inside > zero:
                    px, py = (ndx * cn + ndy * sn) / nmean, (ndy * cn - ndx * sn) / nmean
                    wob = F(0.13) * G2[m] + F(0.05) * G1[m]
                    for q in range(nucleoli.shape[1]):
                        nl = max(nl, _nucleolus(nucleoli[i, q], px, py, wob, um / nmean))
                    ORG[m] *= one - F(0.85) * inside
                IN[m], ND[m], NL[m] = inside, nd, nl
            if flat > zero:
                for m in range(n):
                    ndx = ndx0 + F(m) * um
                    a, b = (ndx * cs + ndy * ss) / (F(0.62) * ball_r), (ndy * cs - ndx * ss) / (F(0.72) * ball_r)
                    a = a * a + b * b
                    CLEAR[m] = plate * _fade(a * a)
                    ORG[m] += flat * BLUR[m] * (F(1.5) - F(1.2) * CLEAR[m])
            for m in range(n):
                near = ORG[m]
                if near > F(0.02) and COV[m] > zero:
                    ox, oy = web_x + F(m) * um + F(0.55) * G2[m], web_y + F(0.55) * G3[m]
                    a = (web_at[i, 0, 0] * _sample(web, (ox + web_at[i, 0, 1]) * fine_scale, (oy + web_at[i, 0, 2]) * fine_scale)
                         + web_at[i, 1, 0] * _sample(web, (ox + web_at[i, 1, 1]) * fine_scale, (oy + web_at[i, 1, 2]) * fine_scale))
                    ORG[m] = near * a / (one + F(0.28) * max(a, zero))         # crowded, not stacked
                else:
                    ORG[m] = zero

            # membrane ruffles: ridges parallel to the edge that travel inwards
            for m in range(n):
                d, act = D[m], ACT[m]
                RUF[m] = zero
                if act > F(0.02) and d < F(12.0) and COV[m] > zero:
                    # one tile period around the cell, so the pattern closes on itself
                    a = _sample(ridges, TH[m] / turn * F(size) + F(tex[i, 0] * tex_scale),
                                (d + F(0.8) * G2[m] + F(0.5) * G3[m] + inwards) * fine_scale)
                    if a > F(0.35):
                        b = (d - F(1.8)) * F(1.0 / 3.2)
                        RUF[m] = act * spread * _fade(b * b) * (a - F(0.35)) * (one - _fade(d * F(1.5))) * _ease(F(0.55) + F(0.5) * G3[m])

            if mode == 0:
                for m in range(n):
                    body = F(RAD_PER_UM) * H[m]
                    V[m] = body + (F(0.013) * G1[m] + F(0.018) * G2[m]) * min(one, F(0.4) + F(0.3) * H[m])
                for m in range(n):
                    # the rim of a lamella is dense with actin, a little unevenly
                    a = (D[m] - F(0.35)) * F(2.0)
                    V[m] += (F(WEB_RAD) * ORG[m] + F(RUFFLE_RAD) * RUF[m]
                             + spread * (F(0.02) + F(0.10) * ACT[m]) * _fade(a * a) * max(zero, one + F(0.45) * G2[m]))
                for m in range(n):
                    base[y, x0 + m] += COV[m] * F(RAD_PER_UM) * H[m]
                for m in range(n):
                    aux[y, x0 + m] += COV[m] * (F(0.05) * H[m] + F(0.25) * RUF[m] + F(0.12) * max(ORG[m], zero))
                for m in range(first, last):
                    if IN[m] > zero:
                        ch = _sample(chroma, F(tx) + F(m) * fstep, F(ty))
                        a = ND[m] * F(1.0 / 0.45)
                        V[m] += IN[m] * spread * (F(NUCLEUS_RAD) + F(0.045) * ch + F(NUCLEOLUS_RAD) * NL[m] + F(ENVELOPE_RAD) * _fade(a * a))
                        aux[y, x0 + m] += COV[m] * F(0.2) * NL[m] * IN[m]
                if flat > zero:
                    for m in range(n):           # the crowded interior of a round cell, seen through its bulge
                        V[m] += flat * (F(0.035) * G1[m] + F(0.075) * G3[m]) * RISE[m] * (one - F(0.6) * CLEAR[m])
                    for m in range(n):
                        if COV[m] > zero:        # round cells focus the light like a lens, but not a polished one
                            g4 = _sample(coarse, F(0.37) * (F(tx) + F(m) * fstep), F(0.37 * ty))
                            shine = (_ease(DEEP[m] * F(1.0 / 1.6) + F(0.12) + F(0.16) * G3[m] + F(0.30) * g4)
                                     * (F(0.76) + F(0.14) * DOME[m] + F(0.30) * g4 + F(0.13) * G3[m] + F(0.11) * G2[m]))
                            lens[y, x0 + m] += COV[m] * flat * glare * max(shine, zero)
                for m in range(n):
                    out[y, x0 + m] += COV[m] * V[m]
            elif mode == 2:
                signal = F(level[i, 0])
                for m in range(n):
                    V[m] = F(0.27) * (one + F(0.085) * G1[m] + F(0.055) * G2[m] + F(0.16) * ORG[m] * spread) * (one + F(0.16) * min(H[m], F(8.0)))
                for m in range(n):
                    # seen from above, the walls between cells and steep flanks hold more membrane per pixel
                    a, b = D[m] * F(1.0 / 0.75), (D[m] - F(0.3)) * F(1.0 / 0.6)
                    V[m] += (max(zero, (one - SH[m]) * _fade(a * a) * (F(0.13) + F(0.16) * G2[m] + F(0.45) * flat + F(0.42) * JN[m]))
                             + max(zero, ACT[m] * _fade(b * b) * (F(0.22) + F(0.18) * G2[m]))
                             + F(0.80) * RUF[m] * (one + F(0.35) * G1[m]))
                if flat > zero:                  # a sphere seen from above: its wall is a soft bright ring
                    for m in range(n):
                        a = (DEEP[m] - F(0.9)) * F(1.0 / 1.1)
                        V[m] += flat * ((F(0.56) + F(0.15) * G2[m] + F(0.12) * G3[m]) * _fade(a * a) * min(one, DEEP[m])
                                        - F(0.20) * DOME[m] + F(0.030) * G3[m] + F(0.025) * G2[m])
                    for m in range(n):
                        V[m] *= one - flat * (one - F(0.75) * BLUR[m] - F(0.25) * min(one, D[m] * F(1.0 / 0.8)))
                for m in range(first, last):
                    V[m] *= one - F(0.20) * IN[m] * spread
                for m in range(n):
                    out[y, x0 + m] += COV[m] * signal * V[m]
            else:
                # widefield: signal ~ concentration x thickness, saturating with depth of field
                signal, second = F(level[i, 0]), F(level[i, 1])
                for m in range(n):
                    V[m] = F(6.5) * (one - _fade(H[m] * F(1.0 / 6.5))) * spread
                if flat > zero:
                    for m in range(n):
                        V[m] += (F(7.6) * (F(0.12) + F(0.88) * DOME[m]) * BLUR[m] + F(0.7) * min(one, D[m])) * flat
                for m in range(n):
                    V[m] *= signal * (one + (one - F(0.45) * flat) * (F(0.07) * G1[m] + F(0.08) * G2[m]) + F(0.05) * flat * G3[m]
                                      - F(0.15) * ORG[m] * (one - F(0.6) * flat))
                for m in range(first, last):
                    if IN[m] > zero:
                        ch = _sample(chroma, F(tx) + F(m) * fstep, F(ty))
                        a = one - min(one, max(zero, ND[m]) / (F(0.6) * nmean))
                        cap = np.sqrt(max(zero, one - a * a))
                        nucl = second * (F(0.55) + F(0.45) * cap) * (one + F(0.07) * ch) * (one - F(0.55) * NL[m])
                        V[m] = V[m] * (one - IN[m] * (F(0.55) + F(0.33) * cap)) + IN[m] * nucl
                for m in range(n):
                    out[y, x0 + m] += COV[m] * max(V[m], zero)


@njit(cache=True, nogil=True, fastmath=True)
def edge_distance(lo, hi, r, org, dims, s, dist):
    """Distance to the edge (um) on a grid of ``s`` points per um around every cell ``lo:hi``.

    ``org``: grid origin relative to the reference point of the cell.  The distance is a continuous
    function of the outline: next to the edge it follows from where the outline crosses the grid lines,
    further in from the eikonal equation.  (Counting pixels of a mask would make it jump whenever the
    edge passes over one, and everything that depends on the depth in a cell would flicker.)
    """
    n = r.shape[1]
    per_a, turn = F(n / _TWO_PI), F(n)
    zero, one, far, step = F(0.0), F(1.0), F(1e6), F(1.0 / s)
    f = np.empty((dist.shape[1], dist.shape[2]), F)
    u = np.empty_like(f)
    for i in range(lo, hi):
        h, w = dims[i, 0], dims[i, 1]
        inner, outer = F(max(r[i].min() - 1.6 / s, 0.0) ** 2), F((r[i].max() + 1.6 / s) ** 2)
        for y in range(h):
            py = F(org[i, 1]) + F(y) * step
            for x in range(w):
                px = F(org[i, 0]) + F(x) * step
                rho2 = px * px + py * py
                if rho2 < inner or rho2 > outer:           # no edge near by
                    f[y, x] = one if rho2 < inner else -one
                    continue
                t = fast_atan2(py, px) * per_a
                if t < zero:
                    t += turn
                k = min(int(t), n - 1)
                a = F(t - k)
                f[y, x] = F(r[i, k]) * (one - a) + F(r[i, k + 1 if k + 1 < n else 0]) * a - np.sqrt(rho2)
        for y in range(h):
            for x in range(w):
                c = f[y, x]
                if c <= zero or y == 0 or x == 0 or y == h - 1 or x == w - 1:
                    u[y, x] = zero
                    continue
                # where the outline crosses the grid lines through this point
                a = min(f[y, x - 1], f[y, x + 1])
                b = min(f[y - 1, x], f[y + 1, x])
                if a >= zero and b >= zero:
                    u[y, x] = far
                    continue
                inv = zero
                if a < zero:
                    inv += ((c - a) / c) ** 2
                if b < zero:
                    inv += ((c - b) / c) ** 2
                u[y, x] = -one / np.sqrt(inv)              # (negative: known)
        for sweep in range(4):
            for yy in range(1, h - 1):
                y = yy if sweep < 2 else h - 1 - yy
                for xx in range(1, w - 1):
                    x = xx if sweep % 2 == 0 else w - 1 - xx
                    c = u[y, x]
                    if c <= zero:
                        continue
                    a = min(abs(u[y, x - 1]), abs(u[y, x + 1]))
                    b = min(abs(u[y - 1, x]), abs(u[y + 1, x]))
                    d = abs(a - b)
                    v = min(a, b) + one if d >= one else F(0.5) * (a + b + np.sqrt(F(2.0) - d * d))
                    if v < c:
                        u[y, x] = v
        # round off the crest (binomial filter in both directions)
        for y in range(h):
            for x in range(w):
                u[y, x] = abs(u[y, x])
        for y in range(h):
            f[y, 0] = f[y, 1] = f[y, w - 1] = f[y, w - 2] = zero
            for x in range(2, w - 2):
                f[y, x] = F(0.24) * (u[y, x - 1] + u[y, x + 1]) + F(0.09) * (u[y, x - 2] + u[y, x + 2]) + F(0.34) * u[y, x]
        for y in range(2, h - 2):
            for x in range(w):
                dist[i, y, x] = (F(0.24) * (f[y - 1, x] + f[y + 1, x]) + F(0.09) * (f[y - 2, x] + f[y + 2, x]) + F(0.34) * f[y, x]) * step


@njit(cache=True, nogil=True, fastmath=True)
def draw_nuclei(y_lo, y_hi, out, scale, origin, pos, outline, nucleoli, angle, level, texture, dome, tex, coarse, chroma,
                tex_scale):
    """Add interphase chromatin.

    ``texture`` is the contrast of its grain, ``dome`` 0..1 how much the signal falls off towards the nuclear edge.
    """
    w = out.shape[1]
    n_rim = outline.shape[1] - 1
    per_a = F(n_rim / _TWO_PI)
    um, zero, one = F(1.0 / scale), F(0.0), F(1.0)
    for i in range(pos.shape[0]):
        if level[i] <= 0.0:
            continue
        rmax, mean = outline[i].max() + um, F(outline[i].mean())
        soft = one / (F(0.8) * outline[i].min())
        x0 = max(0, int((pos[i, 0] - rmax - origin[0]) * scale))
        x1 = min(w, int((pos[i, 0] + rmax - origin[0]) * scale) + 2)
        y0 = max(y_lo, int((pos[i, 1] - rmax - origin[1]) * scale))
        y1 = min(y_hi, int((pos[i, 1] + rmax - origin[1]) * scale) + 2)
        cn, sn = F(np.cos(angle[i])), F(np.sin(angle[i]))
        for y in range(y0, y1):
            dy = F(y / scale + origin[1] - pos[i, 1])
            for x in range(x0, x1):
                dx = F(x / scale + origin[0] - pos[i, 0])
                r2 = dx * dx + dy * dy
                if r2 > rmax * rmax:
                    continue
                t = fast_atan2(dy, dx) * per_a
                if t < zero:
                    t += F(n_rim)
                k = min(int(t), n_rim - 1)
                f = F(t - k)
                ra, rb = outline[i, k], outline[i, k + 1]
                edge = ra * (one - f) + rb * f
                q = (rb - ra) * per_a / edge
                d = (edge - np.sqrt(r2)) / np.sqrt(one + q * q)
                cover = min(one, max(zero, d * F(scale) + F(0.5)))
                if cover <= zero:
                    continue
                tx, ty = F((dx + tex[i, 0]) * tex_scale), F((dy + tex[i, 1]) * tex_scale)
                ch = _sample(chroma, tx, ty)
                g2 = _sample(coarse, tx, ty)
                a = one - min(one, max(zero, d) * soft)
                val = (one - F(dome[i]) * (one - np.sqrt(max(zero, one - a * a)))) * max(zero, one + F(texture[i]) * (ch + F(0.35) * g2))
                val += F(0.09) * _fade((d * F(1.0 / 0.45)) ** 2)
                nl = zero
                px, py = (dx * cn + dy * sn) / mean, (dy * cn - dx * sn) / mean
                for m in range(nucleoli.shape[1]):
                    nl = max(nl, _nucleolus(nucleoli[i, m], px, py, F(0.13) * g2, um / mean))
                out[y, x] += cover * F(level[i]) * val * (one - F(0.70) * nl)


@njit(cache=True, nogil=True, fastmath=True)
def stamp_chromosomes(out, seg, wide, start, amp, origin, scale, psf):
    """Add mitotic figures: ``seg[start[i]:start[i + 1]]`` are the arms (x0, y0, x1, y1) of figure ``i`` in um and
    ``wide`` their half widths.  Arms that touch melt into one dense body."""
    h, w = out.shape
    one, zero = F(1.0), F(0.0)
    for i in range(len(amp)):
        a, b = start[i], start[i + 1]
        if b <= a or amp[i] == 0.0:
            continue
        pad = (wide[a:b].max() * 1.12 + psf) * scale + 2.0
        x0 = max(0, int((min(seg[a:b, 0].min(), seg[a:b, 2].min()) - origin[0]) * scale - pad))
        x1 = min(w, int((max(seg[a:b, 0].max(), seg[a:b, 2].max()) - origin[0]) * scale + pad) + 2)
        y0 = max(0, int((min(seg[a:b, 1].min(), seg[a:b, 3].min()) - origin[1]) * scale - pad))
        y1 = min(h, int((max(seg[a:b, 1].max(), seg[a:b, 3].max()) - origin[1]) * scale + pad) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        mass = np.zeros((y1 - y0, x1 - x0), F)
        for k in range(a, b):
            ax, ay = F((seg[k, 0] - origin[0]) * scale - x0), F((seg[k, 1] - origin[1]) * scale - y0)
            bx, by = F((seg[k, 2] - origin[0]) * scale - x0), F((seg[k, 3] - origin[1]) * scale - y0)
            r0 = F(wide[k] * scale)
            r = F(1.12) * r0 + F(psf * scale) + F(0.45)
            peak = min(one, F(1.6) * r0 / r)
            ex, ey = bx - ax, by - ay
            l2 = one / (ex * ex + ey * ey + F(1e-3))
            ir2 = one / (r * r)
            for y in range(max(0, int(min(ay, by) - r)), min(mass.shape[0], int(max(ay, by) + r) + 2)):
                dy = F(y) - ay
                for x in range(max(0, int(min(ax, bx) - r)), min(mass.shape[1], int(max(ax, bx) + r) + 2)):
                    dx = F(x) - ax
                    u = min(max((dx * ex + dy * ey) * l2, zero), one)
                    px, py = dx - u * ex, dy - u * ey
                    q = one - (px * px + py * py) * ir2
                    if q > zero:
                        mass[y, x] += peak * q * q
        for y in range(mass.shape[0]):
            for x in range(mass.shape[1]):
                if mass[y, x] > zero:
                    out[y0 + y, x0 + x] += F(amp[i]) * (one - _fade(F(0.8) * mass[y, x]))


@njit(cache=True, nogil=True, fastmath=True)
def saturate(phi, body, lenses, limit):
    """Optical path with a saturating smooth part ``body``, and where that part is thick enough for a halo."""
    out, steep = np.empty_like(phi), np.empty_like(phi)
    inv, limit = F(1.0 / limit), F(limit)
    for y in range(phi.shape[0]):
        for x in range(phi.shape[1]):
            b = max(body[y, x], F(0.0))
            out[y, x] = phi[y, x] - F(0.91) * b + limit * _soft_limit(b * inv)
        for x in range(phi.shape[1]):
            ln = min(lenses[y, x], F(1.4))         # the halo of a round cell is as uneven as its shine
            steep[y, x] = min(max(body[y, x] - F(0.45), F(0.0)), F(0.9)) * (F(1.0) + F(0.9) * ln * (ln - F(0.75)))
    return out, steep


@njit(cache=True, nogil=True, fastmath=True)
def compose_phase(re, im, re0, im0, ring, inner, body, glow, lenses, dark, scat, halo, shade, gain):
    """Phase-contrast image: interference behind the ring, halo, focused light, scatter and stray light.

    ``re, im``: the wave behind the sample; ``re0, im0``: the part of it that passes the phase ring, which
    transmits the amplitude ``ring``.
    """
    h, w = re.shape
    out, v = np.empty((h, w), F), np.empty(w, F)
    halo, shade, gain, ring, norm = F(halo), F(shade), F(gain), F(ring), F(1.0 / (ring * ring))
    zero, one = F(0.0), F(1.0)
    for y in range(h):
        for x in range(w):
            # E = (u - u0) - i t u0
            a, b = re[y, x] - re0[y, x] + ring * im0[y, x], im[y, x] - im0[y, x] - ring * re0[y, x]
            v[x] = (a * a + b * b) * norm
        for x in range(w):
            v[x] += (halo * _fade(max(body[y, x], zero) * F(1.0 / 0.16)) + shade) * glow[y, x]
        for x in range(w):
            # round cells focus the light and hide what the ring makes of their edges
            ln = lenses[y, x]
            core = F(0.88) * _ease((ln - F(0.03)) * F(1.0 / 0.36))
            v[x] = v[x] * (one - core) + core * (F(0.86) + gain * ln - F(1.05) * min(max(inner[y, x], F(-0.55)), F(0.55)))
        for x in range(w):
            v[x] *= one - F(0.50) * min(dark[y, x], one)
        for x in range(w):
            u = min(v[x], one) + F(0.95) * _soft_limit(max(v[x] - one, zero) * F(1.0 / 1.15))
            out[y, x] = F(0.16) + F(0.84) * u * _fade(F(0.05) * max(scat[y, x], zero))
    return out


@njit(cache=True, nogil=True, fastmath=True)
def splat(out, xy, sigma, amp):
    """Add small gaussians (px)."""
    h, w = out.shape
    row = np.empty(w, F)
    floor = F(np.exp(-4.5))
    for n in range(xy.shape[0]):
        s, a = sigma[n], F(amp[n])
        cx, cy = xy[n, 0], xy[n, 1]
        rad = int(3.0 * s) + 1
        if a == 0.0 or not (-rad <= cx <= w + rad and -rad <= cy <= h + rad):
            continue
        x0, x1 = max(0, int(cx) - rad), min(w, int(cx) + rad + 2)
        y0, y1 = max(0, int(cy) - rad), min(h, int(cy) + rad + 2)
        c = 0.5 / (s * s)
        for x in range(x0, x1):
            row[x] = np.exp(-c * (x - cx) ** 2)
        # cut at 3 sigma, where the gaussian has dropped to the floor that is subtracted here
        for y in range(y0, y1):
            ey = F(np.exp(-c * (y - cy) ** 2))
            for x in range(x0, x1):
                out[y, x] += a * max(ey * row[x] - floor, F(0.0))


@njit(cache=True, nogil=True)
def lookup(r, ang, out):
    """``out[i, m]``: value of the periodic row ``r[i]`` at the angle ``ang[i, m]``."""
    n = r.shape[1]
    for i in range(ang.shape[0]):
        for m in range(ang.shape[1]):
            t = ang[i, m] * (n / _TWO_PI)
            t -= n * np.floor(t / n)
            k = min(int(t), n - 1)
            f = t - k
            out[i, m] = r[i, k] * (1.0 - f) + r[i, k + 1 if k + 1 < n else 0] * f


@njit(cache=True, nogil=True)
def draw_threads(out, lines, origin, scale):
    """Add thin, slightly bent threads: rows of (x, y, way x, way y, sag, strength, foot, knot) in um."""
    sig = np.sqrt((0.16 * scale) ** 2 + 0.45 ** 2)
    for x, y, dx, dy, sag, strength, foot, knot in lines:
        if strength < 0.004:
            continue
        ln = np.sqrt(dx * dx + dy * dy)
        m = max(3, int(ln * min(scale, 3.0) * 1.2))
        xy, amp = np.empty((m + 1, 2)), np.empty(m + 1)
        per = strength * 0.34 * scale * ln * scale / m / (2.5 * sig * sig)
        for k in range(m):
            u = (k + 0.5) / m
            bend = sag * np.sin(np.pi * u)
            xy[k, 0], xy[k, 1] = (x + u * dx - bend * dy - origin[0]) * scale, (y + u * dy + bend * dx - origin[1]) * scale
            amp[k] = per * (0.7 + 0.5 * (1.0 - u) * foot)
        # an old adhesion, or the midbody
        at = 0.0 if foot > 0.0 else 0.5
        xy[m, 0], xy[m, 1] = (x + at * dx - origin[0]) * scale, (y + at * dy - origin[1]) * scale
        amp[m] = 0.8 * strength * knot * min(1.0, scale)
        size = np.full(m + 1, sig)
        size[m] = max(0.4 * scale, 0.5)
        splat(out, xy, size, amp)
