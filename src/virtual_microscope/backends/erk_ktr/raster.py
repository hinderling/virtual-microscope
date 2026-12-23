"""Numba kernels that draw cells, nuclei and small structures."""
from __future__ import annotations

import numpy as np
from numba import njit

from virtual_microscope.backends.erk_ktr.cells import fast_atan2

_TWO_PI = 2.0 * np.pi
N_OUT = 384                     # outline samples for drawing (smooth at 100x)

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
(S_MOUND, S_WIDTH, S_AXIS, S_ELONG, S_SPREAD, S_NUC_ANG, S_ROUND_R, S_SOFT, S_ENVELOPE, S_AMOUNT, S_WEB,
 S_CLEAVE, S_SPINDLE, S_SEP, S_LOBE, S_NECK) = range(16)
N_SHAPE = 16


@njit(cache=True, nogil=True)
def _sample(tile, x, y):
    """Periodic bilinear lookup."""
    n = tile.shape[0]
    x -= n * np.floor(x / n)
    y -= n * np.floor(y / n)
    i, j = int(x), int(y)
    fx, fy = x - i, y - j
    if i >= n:                  # (rounding)
        i = 0
    if j >= n:
        j = 0
    i1, j1 = i + 1, j + 1
    if i1 == n:
        i1 = 0
    if j1 == n:
        j1 = 0
    return ((tile[j, i] * (1 - fx) + tile[j, i1] * fx) * (1 - fy)
            + (tile[j1, i] * (1 - fx) + tile[j1, i1] * fx) * fy)


@njit(cache=True, nogil=True)
def _fade(x):
    """exp(-x) for x >= 0, to about 0.01 and several times faster."""
    x = 1.0 - x * 0.03125
    if x <= 0.0:
        return 0.0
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


@njit(cache=True, nogil=True)
def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True, fastmath=True)
def draw_cells(y_lo, y_hi, mode, out, aux, base, scale, origin, cen, outline, sheet, lamel, joined, dist, dist_org,
               dist_scale, dist_shape, nuc, nuc_r, nucleoli, shape, level, tex, web_at, fine, coarse, chroma, ridges,
               web, tex_scale, time):
    """Add every cell to rows ``y_lo:y_hi``.

    Modes: 0 optical path (``base``: the smooth body alone, ``aux``: scatter), 2 membrane,
    4 cytosolic reporter.  ``level[i] = (signal, second signal)``: expression, or cytoplasmic and
    nuclear reporter.  ``dist[i]`` is the distance to the cell edge on a coarse grid (um).
    """
    w = out.shape[1]
    per_a = N_OUT / _TWO_PI
    um = 1.0 / scale
    n_fine = fine.shape[0]
    for i in range(cen.shape[0]):
        amount = shape[i, S_AMOUNT]
        if amount < 1e-3:
            continue
        rmax = outline[i].max() + um
        x0 = max(0, int((cen[i, 0] - rmax - origin[0]) * scale))
        x1 = min(w, int((cen[i, 0] + rmax - origin[0]) * scale) + 2)
        y0 = max(y_lo, int((cen[i, 1] - rmax - origin[1]) * scale))
        y1 = min(y_hi, int((cen[i, 1] + rmax - origin[1]) * scale) + 2)
        hm, lm, elong, spread = shape[i, S_MOUND], shape[i, S_WIDTH], shape[i, S_ELONG], shape[i, S_SPREAD]
        ca, sa = np.cos(shape[i, S_AXIS]), np.sin(shape[i, S_AXIS])
        cn, sn = np.cos(shape[i, S_NUC_ANG]), np.sin(shape[i, S_NUC_ANG])
        envelope, webby = shape[i, S_ENVELOPE], shape[i, S_WEB]
        nmax = nuc_r[i].max() + um
        nmean = nuc_r[i].mean()
        flat = 1.0 - spread
        cleave, sep, lobe, neck = shape[i, S_CLEAVE], shape[i, S_SEP], shape[i, S_LOBE], shape[i, S_NECK]
        cs, ss = np.cos(shape[i, S_SPINDLE]), np.sin(shape[i, S_SPINDLE])
        deep = core = 1.0
        if flat > 0.0:
            # a cell that rounds up or respreads is a ball in the middle of a thin margin (a fried egg)
            deep = max(dist[i].max(), 1.0)        # the dome peaks where the edge is furthest away
            core = min(deep, shape[i, S_ROUND_R])
        texx = tex[i, 0] - 96.0 * np.floor(tex[i, 0] / 96.0)      # (the tiles repeat every 96 um)
        texy = tex[i, 1] - 96.0 * np.floor(tex[i, 1] / 96.0)
        o1, o2 = int(0.37 * n_fine), int(0.61 * n_fine)
        for y in range(y0, y1):
            wy = y * um + origin[1]
            dy = wy - cen[i, 1]
            half = np.sqrt(max(rmax * rmax - dy * dy, 0.0))
            for x in range(max(x0, int((cen[i, 0] - half - origin[0]) * scale)), min(x1, int((cen[i, 0] + half - origin[0]) * scale) + 2)):
                wx = x * um + origin[0]
                dx = wx - cen[i, 0]
                rho2 = dx * dx + dy * dy
                if rho2 > rmax * rmax:
                    continue
                rho = np.sqrt(rho2)
                t = fast_atan2(dy, dx) * per_a
                if t < 0.0:
                    t += N_OUT
                k = int(t)
                f = t - k
                if k >= N_OUT:
                    k -= N_OUT
                k1 = k + 1 if k + 1 < N_OUT else 0
                ra, rb = outline[i, k], outline[i, k1]
                redge = ra * (1.0 - f) + rb * f
                if rho > redge + um:
                    continue
                q = (rb - ra) * per_a / redge
                d_edge = (redge - rho) / np.sqrt(1.0 + q * q)
                cover = min(1.0, max(0.0, d_edge * scale + 0.5)) * amount
                if cover <= 0.0:
                    continue
                # distance to the edge: exact ray formula at the rim, grid inside
                gx = (wx - dist_org[i, 0]) * dist_scale
                gy = (wy - dist_org[i, 1]) * dist_scale
                ix, iy = int(gx), int(gy)
                d = max(d_edge, 0.0)
                if gx >= 0.0 and gy >= 0.0 and ix < dist_shape[i, 1] - 1 and iy < dist_shape[i, 0] - 1:
                    fx, fy = gx - ix, gy - iy
                    dg = ((dist[i, iy, ix] * (1 - fx) + dist[i, iy, ix + 1] * fx) * (1 - fy)
                          + (dist[i, iy + 1, ix] * (1 - fx) + dist[i, iy + 1, ix + 1] * fx) * fy)
                    b = _ease(dg / (1.6 + 5.0 * flat))
                    d = min(d, dg + 0.8) * (1.0 - b) + dg * b
                if cleave > 0.0:                 # two discs and a neck; on the outer side the ray formula is exact
                    a = abs(dx * cs + dy * ss)
                    b = abs(-dx * ss + dy * cs)
                    da = max(lobe - np.sqrt((a - sep) ** 2 + b * b), neck - b if a < sep else 0.0, 0.0)
                    near = _ease(0.5 - (a - sep) / lobe)
                    da = min(max(d_edge, 0.0), da * near + max(d_edge, 0.0) * (1.0 - near))
                    d += (da - d) * cleave
                sh = (sheet[i, k] * (1.0 - f) + sheet[i, k1] * f) * spread

                # texture, attached to the nucleus but renewed and warped all the time
                ndx, ndy = wx - nuc[i, 0], wy - nuc[i, 1]
                tx = (ndx + texx) * tex_scale
                ty = (ndy + texy) * tex_scale
                while tx < 0.0:
                    tx += n_fine
                while tx >= n_fine:
                    tx -= n_fine
                while ty < 0.0:
                    ty += n_fine
                while ty >= n_fine:
                    ty -= n_fine
                i0, j0 = int(tx), int(ty)
                fx, fy = tx - i0, ty - j0
                i1, j1 = i0 + 1, j0 + 1
                w00, w01, w10, w11 = (1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy
                if i1 == n_fine:
                    i1 = 0
                if j1 == n_fine:
                    j1 = 0
                g1 = fine[j0, i0] * w00 + fine[j0, i1] * w01 + fine[j1, i0] * w10 + fine[j1, i1] * w11
                g2 = coarse[j0, i0] * w00 + coarse[j0, i1] * w01 + coarse[j1, i0] * w10 + coarse[j1, i1] * w11
                # the same tile once more, transposed and shifted
                i0, i1, j0, j1 = i0 + o2, i1 + o2, j0 + o1, j1 + o1
                if i0 >= n_fine:
                    i0 -= n_fine
                if i1 >= n_fine:
                    i1 -= n_fine
                if j0 >= n_fine:
                    j0 -= n_fine
                if j1 >= n_fine:
                    j1 -= n_fine
                g3 = coarse[i0, j0] * w00 + coarse[i1, j0] * w01 + coarse[i0, j1] * w10 + coarse[i1, j1] * w11

                # height: a thin margin, a soft flank, a body that is highest over the nucleus
                u = (ndx * ca + ndy * sa) / (lm * elong)
                v = (-ndx * sa + ndy * ca) / (lm / elong)
                m2 = u * u + v * v
                wf = (1.7 + 5.2 * sh) * (1.0 + 0.16 * g3)
                rise = 1.0 - _fade((d / wf) ** 2)
                h = (LAMELLA_H * (1.0 - _fade(d / 0.45)) * (1.0 + 0.18 * g2)
                     + (SLAB_H * (1.0 - 0.45 * sh) + hm * _fade(m2 * (0.75 + 0.25 * m2))) * rise)
                dome = blurred = dd = 0.0
                if flat > 0.0:
                    dd = min(max(d - (deep - core), 0.0), core)
                    blurred = 1.0 - _fade((dd / 1.5) ** 2)     # the widest part of a ball is above the focal plane
                    dome = np.sqrt(dd * (2.0 * core - dd)) / core
                    margin = 1.0 - _fade(d / shape[i, S_SOFT])
                    ball = 1.7 * dome * core + 4.0 * min(margin, 0.22 + blurred)
                    h = h * spread + ball * flat

                # nucleus
                inside = rim = nl = 0.0
                nd = -1.0
                rn2 = ndx * ndx + ndy * ndy
                rn = np.sqrt(rn2)
                out_n = rn - nmean                 # distance from the nuclear edge, roughly
                if envelope > 0.0 and rn2 < nmax * nmax:
                    tn = fast_atan2(ndy, ndx) * per_a
                    if tn < 0.0:
                        tn += N_OUT
                    kn = int(tn)
                    fn = tn - kn
                    if kn >= N_OUT:
                        kn -= N_OUT
                    nd = nuc_r[i, kn] * (1.0 - fn) + nuc_r[i, kn + 1 if kn + 1 < N_OUT else 0] * fn - rn
                    inside = min(1.0, max(0.0, nd * scale + 0.5)) * envelope
                    if inside > 0.0:
                        rim = _fade((nd / 0.45) ** 2)
                        px = (ndx * cn + ndy * sn) / nmean
                        py = (-ndx * sn + ndy * cn) / nmean
                        wob = 0.13 * g2 + 0.05 * g1
                        for m in range(nucleoli.shape[1]):
                            o = nucleoli[i, m]
                            if o[2] <= 0.0:
                                continue
                            ex, ey = px - o[0], py - o[1]
                            a1 = (ex * o[6] + ey * o[7]) / o[2]
                            a2 = (-ex * o[7] + ey * o[6]) / o[3]
                            e = np.sqrt(a1 * a1 + a2 * a2) + wob
                            soft = max(o[8], 0.5 * um / (o[3] * nmean))
                            nl = max(nl, o[5] * _ease((1.0 - e) / (2.0 * soft) + 0.5))

                # organelles crowd around the nucleus and stay out of the margin
                org = 0.0
                if webby > 0.0:
                    near = _fade(max(out_n, 0.0) / (0.75 * lm)) * (0.25 + 0.75 * rise) * rise
                    near *= (1.0 - 0.85 * inside) * webby
                    if near > 0.02:
                        ox, oy = ndx + 0.55 * g2, ndy + 0.55 * g3
                        org = (web_at[i, 0, 0] * _sample(web, (ox + web_at[i, 0, 1]) * tex_scale, (oy + web_at[i, 0, 2]) * tex_scale)
                                      + web_at[i, 1, 0] * _sample(web, (ox + web_at[i, 1, 1]) * tex_scale, (oy + web_at[i, 1, 2]) * tex_scale))
                        org = near * org / (1.0 + 0.28 * max(org, 0.0))         # crowded, not stacked

                # membrane ruffles: ridges parallel to the edge that travel inwards
                ruf = 0.0
                act = lamel[i, k] * (1.0 - f) + lamel[i, k1] * f
                if act > 0.02 and d < 12.0:
                    # one tile period around the cell, so the pattern closes on itself
                    a = _sample(ridges, (t / N_OUT) * ridges.shape[0] + tex[i, 0] * tex_scale,
                                (d + 0.8 * g2 + 0.5 * g3 - 0.75 * time + tex[i, 1]) * tex_scale)
                    ruf = (act * spread * _fade(((d - 1.8) / 3.2) ** 2) * max(0.0, a - 0.35) * (1.0 - _fade(d * 1.5))
                           * _ease(0.55 + 0.5 * g3))

                if mode == 0:
                    body = RAD_PER_UM * h
                    base[y, x] += cover * body
                    phi = body + (0.013 * g1 + 0.018 * g2) * min(1.0, 0.4 + 0.3 * h)
                    if flat > 0.0:               # the crowded interior of a round cell, seen through its bulge
                        phi += flat * (0.075 * g1 + 0.06 * g3 + 0.05 * _sample(chroma, ty, tx)) * rise
                    phi += WEB_RAD * org + RUFFLE_RAD * ruf
                    # the rim of a lamella is dense with actin, a little unevenly
                    phi += spread * (0.02 + 0.10 * act) * _fade(((d - 0.35) / 0.5) ** 2) * max(0.0, 1.0 + 0.45 * g2)
                    if inside > 0.0:
                        ch = _sample(chroma, tx, ty)
                        phi += inside * spread * (NUCLEUS_RAD + 0.045 * ch + NUCLEOLUS_RAD * nl + ENVELOPE_RAD * rim)
                    out[y, x] += cover * phi
                    aux[y, x] += cover * (0.05 * h + 0.25 * ruf + 0.2 * nl * inside + 0.12 * max(org, 0.0))
                elif mode == 2:
                    fold = 0.27 * (1.0 + 0.085 * g1 + 0.055 * g2 + 0.16 * org) * (1.0 + 0.16 * min(h, 8.0))
                    jn = joined[i, k] * (1.0 - f) + joined[i, k1] * f
                    # seen from above, the walls between cells and steep flanks hold more membrane per pixel
                    side = (1.0 - sh) * _fade((d / 0.75) ** 2) * (0.13 + 0.16 * g2 + 0.45 * flat + 0.42 * jn)
                    tip = act * _fade(((d - 0.3) / 0.6) ** 2) * (0.22 + 0.18 * g2)
                    val = fold + max(0.0, side) + max(0.0, tip) + 0.80 * ruf * (1.0 + 0.35 * g1)
                    if flat > 0.0:               # a sphere seen from above: its wall is a soft bright ring
                        val += flat * ((0.42 + 0.10 * g2) * _fade(((dd - 0.9) / 0.95) ** 2) * min(1.0, dd) - 0.10 * dome + 0.05 * g3)
                    val *= 1.0 - 0.20 * inside * spread
                    out[y, x] += cover * level[i, 0] * val * (1.0 - flat * (1.0 - 0.75 * blurred - 0.25 * min(1.0, d / 0.8)))
                else:
                    # widefield: signal ~ concentration x thickness, saturating with depth of field
                    hc = 6.5 * (1.0 - _fade(h / 6.5)) * spread + (7.6 * (0.12 + 0.88 * dome) * blurred + 0.7 * min(1.0, d)) * flat
                    cyt = level[i, 0] * hc * (1.0 + (1.0 - 0.55 * flat) * (0.07 * g1 + 0.08 * g2) - 0.15 * org)
                    if inside > 0.0:
                        ch = _sample(chroma, tx, ty)
                        lens = np.sqrt(max(0.0, 1.0 - (1.0 - min(1.0, max(0.0, nd) / (0.6 * nmean))) ** 2.0))
                        nucl = level[i, 1] * (0.55 + 0.45 * lens) * (1.0 + 0.07 * ch) * (1.0 - 0.55 * nl)
                        cyt = cyt * (1.0 - inside * (0.55 + 0.33 * lens)) + inside * nucl
                    out[y, x] += cover * max(cyt, 0.0)


@njit(cache=True, nogil=True, fastmath=True)
def edge_distance(lo, hi, r, org, dims, s, dist):
    """Distance to the edge (um) on a grid of ``s`` points per um around every cell ``lo:hi``.

    ``org``: grid origin relative to the reference point of the cell.  The distance is a continuous
    function of the outline: next to the edge it follows from where the outline crosses the grid lines,
    further in from the eikonal equation.  (Counting pixels of a mask would make it jump whenever the
    edge passes over one, and everything that depends on the depth in a cell would flicker.)
    """
    per_a = N_OUT / _TWO_PI
    far = 1e6
    f = np.empty((dist.shape[1], dist.shape[2]), np.float32)
    u = np.empty_like(f)
    for i in range(lo, hi):
        h, w = dims[i, 0], dims[i, 1]
        inner, outer = max(r[i].min() - 1.6 / s, 0.0) ** 2, (r[i].max() + 1.6 / s) ** 2
        for y in range(h):
            py = org[i, 1] + y / s
            for x in range(w):
                px = org[i, 0] + x / s
                rho2 = px * px + py * py
                if rho2 < inner or rho2 > outer:           # no edge near by
                    f[y, x] = 1.0 if rho2 < inner else -1.0
                    continue
                t = fast_atan2(py, px) * per_a
                if t < 0.0:
                    t += N_OUT
                k = int(t)
                a = t - k
                if k >= N_OUT:
                    k -= N_OUT
                f[y, x] = r[i, k] * (1.0 - a) + r[i, k + 1 if k + 1 < N_OUT else 0] * a - np.sqrt(rho2)
        for y in range(h):
            for x in range(w):
                c = f[y, x]
                if c <= 0.0 or y == 0 or x == 0 or y == h - 1 or x == w - 1:
                    u[y, x] = 0.0
                    continue
                # where the outline crosses the grid lines through this point
                m = min(f[y, x - 1], f[y, x + 1])
                n = min(f[y - 1, x], f[y + 1, x])
                inv = 0.0
                if m < 0.0:
                    inv += ((c - m) / c) ** 2
                if n < 0.0:
                    inv += ((c - n) / c) ** 2
                u[y, x] = -1.0 / np.sqrt(inv) if inv > 0.0 else far        # (negative: known)
        for sweep in range(4):
            for yy in range(1, h - 1):
                y = yy if sweep < 2 else h - 1 - yy
                for xx in range(1, w - 1):
                    x = xx if sweep % 2 == 0 else w - 1 - xx
                    c = u[y, x]
                    if c <= 0.0:
                        continue
                    a = min(abs(u[y, x - 1]), abs(u[y, x + 1]))
                    b = min(abs(u[y - 1, x]), abs(u[y + 1, x]))
                    d = a - b
                    v = min(a, b) + 1.0 if abs(d) >= 1.0 else 0.5 * (a + b + np.sqrt(2.0 - d * d))
                    if v < c:
                        u[y, x] = v
        # round off the crest (binomial filter in both directions)
        for y in range(h):
            for x in range(w):
                x1, x2, x3, x4 = max(x - 1, 0), max(x - 2, 0), min(x + 1, w - 1), min(x + 2, w - 1)
                f[y, x] = (0.24 * (abs(u[y, x1]) + abs(u[y, x3])) + 0.09 * (abs(u[y, x2]) + abs(u[y, x4])) + 0.34 * abs(u[y, x]))
        for y in range(h):
            y1, y2, y3, y4 = max(y - 1, 0), max(y - 2, 0), min(y + 1, h - 1), min(y + 2, h - 1)
            for x in range(w):
                dist[i, y, x] = (0.24 * (f[y1, x] + f[y3, x]) + 0.09 * (f[y2, x] + f[y4, x]) + 0.34 * f[y, x]) / s


@njit(cache=True, nogil=True, fastmath=True)
def draw_nuclei(y_lo, y_hi, out, scale, origin, pos, outline, nucleoli, angle, level, texture, dome, tex, coarse, chroma,
                tex_scale):
    """Add chromatin: interphase nuclei, metaphase plates, separating chromatids.

    ``texture`` is the contrast of the chromatin grain, ``dome`` 0..1 how much the signal falls off
    towards the nuclear edge.
    """
    w = out.shape[1]
    per_a = N_OUT / _TWO_PI
    um = 1.0 / scale
    for i in range(pos.shape[0]):
        if level[i] <= 0.0:
            continue
        rmax, mean = outline[i].max() + um, outline[i].mean()
        least = outline[i].min()
        x0 = max(0, int((pos[i, 0] - rmax - origin[0]) * scale))
        x1 = min(w, int((pos[i, 0] + rmax - origin[0]) * scale) + 2)
        y0 = max(y_lo, int((pos[i, 1] - rmax - origin[1]) * scale))
        y1 = min(y_hi, int((pos[i, 1] + rmax - origin[1]) * scale) + 2)
        cn, sn = np.cos(angle[i]), np.sin(angle[i])
        for y in range(y0, y1):
            dy = y * um + origin[1] - pos[i, 1]
            for x in range(x0, x1):
                dx = x * um + origin[0] - pos[i, 0]
                r2 = dx * dx + dy * dy
                if r2 > rmax * rmax:
                    continue
                t = fast_atan2(dy, dx) * per_a
                if t < 0.0:
                    t += N_OUT
                k = int(t)
                f = t - k
                if k >= N_OUT:
                    k -= N_OUT
                ra, rb = outline[i, k], outline[i, k + 1 if k + 1 < N_OUT else 0]
                edge = ra * (1.0 - f) + rb * f
                q = (rb - ra) * per_a / edge
                d = (edge - np.sqrt(r2)) / np.sqrt(1.0 + q * q)
                cover = min(1.0, max(0.0, d * scale + 0.5))
                if cover <= 0.0:
                    continue
                tx, ty = (dx + tex[i, 0]) * tex_scale, (dy + tex[i, 1]) * tex_scale
                ch = _sample(chroma, tx, ty)
                g2 = _sample(coarse, tx, ty)
                lens = np.sqrt(max(0.0, 1.0 - (1.0 - min(1.0, max(0.0, d) / (0.8 * least))) ** 2))
                val = (1.0 - dome[i] * (1.0 - lens)) * max(0.0, 1.0 + texture[i] * (ch + 0.35 * g2))
                val += 0.09 * np.exp(-(d / 0.45) ** 2)
                nl = 0.0
                px, py = (dx * cn + dy * sn) / mean, (-dx * sn + dy * cn) / mean
                for m in range(nucleoli.shape[1]):
                    o = nucleoli[i, m]
                    if o[2] <= 0.0 or o[5] <= 0.0:
                        continue
                    ex, ey = px - o[0], py - o[1]
                    a1 = (ex * o[6] + ey * o[7]) / o[2]
                    a2 = (-ex * o[7] + ey * o[6]) / o[3]
                    e = np.sqrt(a1 * a1 + a2 * a2) + 0.13 * g2
                    soft = max(o[8], 0.5 * um / (o[3] * mean))
                    nl = max(nl, o[5] * _ease((1.0 - e) / (2.0 * soft) + 0.5))
                out[y, x] += cover * level[i] * val * (1.0 - 0.70 * nl)


@njit(cache=True, nogil=True, fastmath=True)
def saturate(phi, body, limit):
    """Optical path with a saturating smooth part ``body``, and where that part is thick."""
    out, steep = np.empty_like(phi), np.empty_like(phi)
    for y in range(phi.shape[0]):
        for x in range(phi.shape[1]):
            b = body[y, x]
            out[y, x] = phi[y, x] - 0.91 * b + limit * np.tanh(b / limit) if b > 0.0 else phi[y, x]
            steep[y, x] = min(max(b - 0.45, 0.0), 0.9)
    return out, steep


@njit(cache=True, nogil=True, fastmath=True)
def compose_phase(rel, inner, body, glow, lenses, scat, halo, shade, gain):
    """Halo, focused light, scatter and stray light on top of the interference image ``rel``."""
    out = np.empty_like(rel)
    for y in range(rel.shape[0]):
        for x in range(rel.shape[1]):
            v, ln = rel[y, x], lenses[y, x]
            v += (halo * _fade(body[y, x] / 0.16) + shade) * glow[y, x]
            if ln > 0.0:
                # round cells focus the light: brightest in the middle, falling off towards the edge
                core = 0.72 * _ease((ln - 0.10) / 0.42)
                v = v * (1.0 - core) + core * (0.55 + gain * ln * ln - 0.8 * min(max(inner[y, x], -0.4), 0.4)) + 0.75 * ln
            if v > 1.0:
                v = 1.0 + 0.95 * np.tanh((v - 1.0) / 1.15)
            out[y, x] = 0.16 + 0.84 * v * _fade(0.05 * scat[y, x])
    return out


@njit(cache=True, nogil=True, fastmath=True)
def splat(out, xy, sigma, amp):
    """Add small gaussians (px)."""
    h, w = out.shape
    for n in range(xy.shape[0]):
        s = sigma[n]
        a = amp[n]
        cx, cy = xy[n, 0], xy[n, 1]
        rad = int(3.0 * s) + 1
        if a == 0.0 or cx < -rad or cy < -rad or cx > w + rad or cy > h + rad:
            continue
        x0, x1 = max(0, int(cx) - rad), min(w, int(cx) + rad + 2)
        y0, y1 = max(0, int(cy) - rad), min(h, int(cy) + rad + 2)
        c = 0.5 / (s * s)
        # cut at 3 sigma, where the gaussian has dropped to the floor that is subtracted here
        floor = np.exp(-4.5)
        for y in range(y0, y1):
            ey = np.exp(-c * (y - cy) ** 2)
            for x in range(x0, x1):
                g = ey * np.exp(-c * (x - cx) ** 2) - floor
                if g > 0.0:
                    out[y, x] += a * g
