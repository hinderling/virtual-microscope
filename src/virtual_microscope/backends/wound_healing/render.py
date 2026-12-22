"""Rasterising the epithelial sheet and forming its phase-contrast image.

One pass over the viewport yields every layer (optical path, nuclei, junctions, ...), so
all channels show the same cells.  Optical path is given in radians of phase delay.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import (
    N_DIR,
    _nucleus,
    _outline,
    _tile_pair,
    granule_args,
    nucleoli_args,
    stamp_granules,
)
from virtual_microscope.backends.wound_healing.sheet import (
    DRIFT_SD,
    GRID,
    M_APART,
    M_ROUND,
    M_SPLIT,
    NUC_SD,
    SHAPE_SD,
    Sheet,
    centroid,
    smooth,
)
from virtual_microscope.pipeline.image_utils import fast_blur

# Optical path (rad)
OPD_LAMELLA = 0.11       # lamellipodium, ~0.2 um thin
OPD_FLAT = 0.42           # peripheral cytoplasm
OPD_BUMP = 0.36           # extra height above the nucleus
OPD_DOME = 1.05           # mitotic sphere (beyond ~1.2 rad the image of a phase plate wraps)
LENS = 0.35               # a sphere focuses light: gain (log) at its centre ...
SPARKLE = 1.10            # ... and bright refracted light that bypasses the phase plate
OPD_LIP = 0.42            # thick rolled margin of a freshly wounded cell
OPD_FOLD = 0.60           # stretch of sheet that was folded over by the scratch
OPD_RIM = 0.24            # ruffling leading edge
OPD_CURL = 0.30           # thick, retracting margin
OPD_RUFFLE = 0.20         # ruffles travelling rearwards
OPD_GRANULE = 0.48
OPD_NUCLEOLUS = 0.50
OPD_SPIKE = 0.16          # filopodia
OPD_PLATE = 0.45          # condensed chromosomes

RUFFLE_GAP, RUFFLE_TIME = 13.0, 10.0   # distance (px) and steps between successive ruffles
STEEP = 5.0               # how sharply a round cell keeps its neighbours off
ROW_REACH = 90.0          # farthest that a cell extends beyond its radius, plus its neighbours' reach
BEND = 3.4                # undulation of long borders (SD, px)
EDGE_MAX = 9.0            # width over which cytoplasm rises from a border

# Zernike phase contrast
RING_AMPLITUDE = 0.55     # sqrt(transmission) of the phase ring
GLARE, GLARE_FROM = 1.7, 0.12     # stray light from strongly scattering objects
RING_LEAK = 0.10          # share of the background not affected by the local halo

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wound-raster")


@njit(cache=True, fastmath=True, nogil=True)
def _raster_rows(
    row0, row1, ox, oy, scale,
    px, py, r, mh, shape, wob, tall, spread, lip, fold, sister, fused,
    nx, ny, nc, ns, nrx, nry, nform, cond, slim, glow, tox, toy, ecad,
    free, mature, warp_x, warp_y, gate, phase, border, broad, ruffle, rough, tile_f, tile_c, tile_n,
    opd, absorb, scatter, edge, dna, junction, cyto, own,
):
    """Draw all cells of one horizontal strip."""
    W = opd.shape[1]
    n = px.shape[0]
    T = 8
    f32 = np.float32
    inv = 1.0 / scale
    hd = 0.7072 * T * inv
    cand = np.empty(40, np.int64)
    ph = np.empty(40, np.float32)
    ux = np.empty(40, np.float32)
    uy = np.empty(40, np.float32)
    one = f32(1.0)
    zero = f32(0.0)
    soft_px = f32(1.0 / scale)
    near = np.empty(n, np.int64)
    # Mitotic cells keep their shape, and small cells have tauter borders than stretched ones
    give = np.empty(n, np.float32)
    for i in range(n):
        give[i] = (one - f32(0.75) * mh[i]) * min(max(f32(0.052) * r[i] - f32(0.2), f32(0.45)), f32(1.5))
    for ty in range(row0, row1, T):
        # Only cells that can reach this row of tiles
        nn = 0
        for i in range(n):
            if abs(py[i] - (oy + (ty + 0.5 * T) * inv)) < r[i] + wob[i] + hd + ROW_REACH:
                near[nn] = i
                nn += 1
        for tx in range(0, W, T):
            cxw = ox + (tx + 0.5 * T) * inv
            cyw = oy + (ty + 0.5 * T) * inv
            jm, im = min(ty + T // 2, free.shape[0] - 1), min(tx + T // 2, free.shape[1] - 1)
            wx, wy = warp_x[jm, im], warp_y[jm, im]
            best = 1e9
            for i in near[:nn]:
                v = math.sqrt((px[i] - cxw - give[i] * wx) ** 2 + (py[i] - cyw - give[i] * wy) ** 2) + hd + wob[i] + 3.0 - r[i]
                v *= 1.0 + STEEP * mh[i] if v > 0.0 else 1.0
                if v < best:
                    best = v
            lim = best + 2.0 * EDGE_MAX + 4.0
            m = 0
            for i in near[:nn]:
                v = math.sqrt((px[i] - cxw - give[i] * wx) ** 2 + (py[i] - cyw - give[i] * wy) ** 2) - hd - wob[i] - 3.0 - r[i]
                if v < lim and m < 40:
                    cand[m] = i
                    m += 1
            for y in range(ty, min(row1, ty + T)):
                yw = oy + (y + 0.5) * inv
                for x in range(tx, min(W, tx + T)):
                    own[y, x] = -1
                    D = free[y, x]
                    if D < f32(8.0):
                        D += rough[y, x]
                    if D <= -soft_px:
                        continue
                    xw = ox + (x + 0.5) * inv
                    b = -1
                    pb = f32(1e9)
                    for k in range(m):
                        i = cand[k]
                        w = give[i]
                        dx = f32(xw - px[i]) + w * warp_x[y, x]
                        dy = f32(yw - py[i]) + w * warp_y[y, x]
                        d = math.sqrt(dx * dx + dy * dy) + f32(1e-3)
                        ex = dx / d
                        ey = dy / d
                        q = min(d / r[i], f32(1.3))
                        e = d - r[i] * (one + q * q * _outline(ex, ey, shape, i))
                        s = one + f32(STEEP) * mh[i]
                        ph[k] = e * s
                        ux[k] = ex * s
                        uy[k] = ey * s
                        if ph[k] < pb:
                            pb = ph[k]
                            b = k
                    if b < 0:
                        continue
                    i = cand[b]
                    # Distance to the closest borders, smooth-min'ed so that corners are round
                    e = f32(EDGE_MAX)
                    ne = f32(1e3)
                    rv = -1
                    for k in range(m):
                        if k == b:
                            continue
                        g = math.sqrt((ux[k] - ux[b]) ** 2 + (uy[k] - uy[b]) ** 2)
                        ej = (ph[k] - pb) / max(g, f32(0.35))
                        if sister[i] == cand[k]:
                            ej += f32(30.0) * fused[i]
                        if ej < ne:
                            ne = ej
                            rv = cand[k]
                        if ej < f32(EDGE_MAX + 2.5):
                            h = max(f32(2.5) - abs(e - ej), zero) * f32(0.4)
                            e = min(e, ej) - h * h * f32(0.625)
                    e = max(e, zero)
                    M = mh[i]
                    cov = min(max(D * f32(scale) + f32(0.5), zero), one)

                    # Properties of neighbours blend across their common border
                    mix = f32(0.5) + f32(0.5) * min(ne / f32(7.0), one)
                    j = rv if rv >= 0 else i
                    sp = mix * spread[i] + (one - mix) * spread[j]
                    lp = mix * lip[i] + (one - mix) * lip[j]
                    tl = mix * tall[i] + (one - mix) * tall[j]
                    tl *= one + f32(0.13) * broad[y, x]
                    tl += (f32(0.8) - tl) * M

                    # Height profile from the free edge inwards
                    ramp = min(max((D - f32(1.0) - f32(8.0) * sp) / (f32(5.0) + f32(21.0) * sp), zero), one)
                    ramp *= ramp * (f32(3.0) - f32(2.0) * ramp)
                    # Borders differ: steep ones have a bright halo, overlapping ones hardly show
                    bo = min(max(border[y, x], f32(-1.3)), f32(1.8))
                    te = one - min(e * (one + f32(0.38) * bo), f32(EDGE_MAX)) * f32(1.0 / EDGE_MAX)
                    te = one - te * te * te * te
                    dip = min(max(f32(0.50) + f32(0.27) * bo + f32(0.12) * gate[y, x] - f32(0.10) * broad[y, x], zero), f32(0.96))
                    te = dip + (one - dip) * te
                    ddx = f32(xw - nx[i])
                    ddy = f32(yw - ny[i])
                    q2 = (ddx * ddx + ddy * ddy) / (r[i] * r[i])
                    bump = math.exp(f32(-2.3) * q2)
                    body = ramp * te * (f32(OPD_FLAT) + f32(OPD_BUMP) * bump) * tl
                    # A lamella that lies flat thins out towards its margin, elsewhere it ends abruptly
                    g = gate[y, x]
                    calm = min(max(one - f32(0.9) * abs(g + f32(0.1)), zero), one) * sp
                    thick = min(one, max(D, zero) / (f32(1.2) + f32(9.0) * calm)) * f32(OPD_LAMELLA) + body
                    w = (D - f32(5.5)) * f32(0.22)
                    thick += lp * f32(OPD_LIP) * math.exp(-w * w)
                    glint = zero
                    fo = mix * fold[i] + (one - mix) * fold[j]
                    if fo > f32(0.02) and D < f32(45.0):
                        w = (D - f32(4.0) - f32(5.0) * fo - f32(2.0) * warp_y[y, x]) / (f32(3.0) + f32(3.5) * fo)
                        w = math.exp(-w * w)
                        thick += f32(OPD_FOLD) * min(fo, one) * w
                        glint += f32(0.34) * fo * w * min(max(f32(0.5) + f32(0.6) * phase[y, x], zero), f32(1.6))

                    # Ruffles: a dancing margin and waves that run back towards the cell body
                    if D < f32(20.0) and sp > f32(0.01):
                        act = sp * (one - lp)
                        w = (D - f32(1.5)) * f32(0.85)
                        thick += f32(OPD_RIM) * act * math.exp(-w * w) * min(max(f32(1.1) * g - f32(0.15), zero), f32(1.8))
                        # Margins that retract curl up: thick, and bright at their crest
                        curl = act * min(max(-g - f32(0.65), zero), f32(1.2))
                        w = (D - f32(3.0)) * f32(0.38)
                        w = math.exp(-w * w)
                        thick += f32(OPD_CURL) * curl * w
                        glint += f32(0.40) * curl * w
                        u = D * f32(1.0 / RUFFLE_GAP) - ruffle + f32(0.22) * phase[y, x] + f32(0.30) * warp_x[y, x]
                        u = (u - math.floor(u) - f32(0.5)) * f32(3.8)
                        w = min(max(D - f32(1.0), zero) * f32(0.35), one) * min(max((f32(18.0) - D) * f32(0.11), zero), one)
                        thick += f32(OPD_RUFFLE) * act * w * math.exp(-u * u) * min(max(g - f32(0.5), zero), f32(1.4))

                    # Mitotic sphere
                    # Height: a rounding cell rises late, daughters sink before they spread
                    raised = min(max(f32(1.8) * M - f32(0.8), zero), one)
                    raised *= raised * (f32(3.0) - f32(2.0) * raised)
                    dome = zero
                    lens = zero
                    spark = zero
                    if M > f32(0.01):
                        q = max(one + pb / ((one + f32(STEEP) * M) * r[i]), zero)
                        q = max(one - q * q, zero)
                        # Flanks are steep on one side and slope on another, in each cell differently
                        u = f32(xw - px[i]) / r[i]
                        w = f32(yw - py[i]) / r[i]
                        a = f32(0.13) * tox[i]
                        g = u * math.cos(a) + w * math.sin(a)
                        a = f32(0.11) * toy[i]
                        a = (u * u - w * w) * math.cos(a) + f32(2.0) * u * w * math.sin(a)
                        g = f32(0.42) + f32(0.42) * glow[i] + f32(0.36) * g + f32(0.30) * a + f32(0.10) * phase[y, x]
                        dome = q ** min(max(g, f32(0.45)), f32(1.7)) * raised
                        lens = f32(LENS) * q * M
                        spark = glow[i] * raised * q ** f32(1.35)
                    opdv = (one - raised) * thick + raised * f32(0.12) + f32(OPD_DOME) * dome

                    # Interphase nucleus or chromosome plate
                    nuc, rim, chro = _nucleus(ddx, ddy, nc[i], ns[i], nrx[i], nry[i], nform, i, tile_n, f32(scale))
                    C = cond[i]
                    if slim[i] > f32(0.01):
                        # Chromosome plate: an uneven, slightly bent bar with ragged ends
                        a = (ddx * nc[i] + ddy * ns[i]) / nrx[i]
                        w = (-ddx * ns[i] + ddy * nc[i]) / nry[i] + f32(3.0) * nform[i, 2] * (a * a - f32(0.4))
                        u = tox[i] * f32(0.37)
                        q = f32(0.95) + f32(0.13) * math.sin(f32(4.3) * a + u) + f32(0.10) * math.sin(f32(9.1) * a + f32(1.7) * u)
                        g = f32(0.95) + f32(0.09) * math.sin(f32(2.6) * w + u) + f32(0.05) * math.sin(f32(5.2) * w - u)
                        q = min(max((q - abs(w)) * f32(1.4), zero), one) * min(max((g - abs(a)) * f32(3.2), zero), one)
                        q *= f32(0.72) + f32(0.16) * math.sin(f32(7.7) * a - u)
                        nuc += slim[i] * (q - nuc)
                        chro *= one - slim[i]
                    spark *= one - f32(0.62) * C * min(one, f32(1.5) * nuc)
                    clear = one - f32(0.9) * min(one, f32(2.2) * nuc)
                    tf, tc = _tile_pair(tile_f, tile_c, (xw - px[i]) * scale + tox[i], (yw - py[i]) * scale + toy[i])
                    grain = (f32(0.6) * tf + f32(0.4) * tc) * (ramp * (f32(0.35) + f32(0.65) * bump) * te * clear + f32(0.12))
                    opdv += (one - C) * (f32(-0.10) * nuc + f32(0.11) * rim + f32(0.045) * chro) + C * f32(OPD_PLATE) * nuc
                    opdv += f32(0.095) * grain * (one - f32(0.6) * M)

                    # Junctions exist where membranes have been in contact for a while
                    ma = mature[y, x]
                    a = ne / f32(1.05)
                    seam = math.exp(-a * a) * ma
                    if sister[i] == rv:
                        seam *= one - fused[i]
                    opdv += f32(0.10) * seam * (one - M)
                    a = ne / f32(2.8)
                    lateral = f32(0.20) * math.exp(-a * a) * ma
                    patch = f32(0.95) + f32(0.42) * tile_f[int(yw * scale) % tile_f.shape[0], int(xw * scale) % tile_f.shape[0]] * (f32(1.5) - ma)
                    patch += f32(0.24) * gate[y, x]
                    pair = math.sqrt(ecad[i] * ecad[j])
                    junction[y, x] = cov * pair * (seam * max(patch, f32(0.12)) + (lateral if rv >= 0 else zero))
                    cyto[y, x] = cov * ecad[i] * (ramp * (f32(0.45) + f32(0.8) * bump) * (one + f32(0.35) * tc) + f32(0.03) + f32(0.22) * ramp + M * dome)
                    dna[y, x] = cov * ((one - C) * min(one, f32(1.9) * nuc) * (f32(0.80) + f32(0.20) * nuc + f32(0.17) * chro)
                                       + C * min(one, f32(1.6) * nuc) * (f32(1.75) + f32(0.15) * chro))
                    own[y, x] = i
                    edge[y, x] = min(e, max(D, zero))
                    opd[y, x] = cov * opdv
                    absorb[y, x] = cov * (f32(0.03) * ramp * te + f32(0.03) * rim - lens)
                    scatter[y, x] = cov * (f32(0.05) + f32(0.10) * seam + f32(0.08) * rim + f32(0.08) * M + glint
                                         + f32(SPARKLE) * spark * (one + f32(0.22) * tf))


@njit(cache=True, fastmath=True)
def _stamp_spikes(opd, x0, y0, x1, y1, amp, width):
    """Filopodia: straight thin rods, tapering towards the tip."""
    H, W = opd.shape
    for k in range(x0.shape[0]):
        dx, dy = x1[k] - x0[k], y1[k] - y0[k]
        L2 = dx * dx + dy * dy
        if L2 < 1e-3:
            continue
        for y in range(max(0, int(min(y0[k], y1[k]) - 3 * width)), min(H, int(max(y0[k], y1[k]) + 3 * width) + 2)):
            for x in range(max(0, int(min(x0[k], x1[k]) - 3 * width)), min(W, int(max(x0[k], x1[k]) + 3 * width) + 2)):
                ax, ay = x + 0.5 - x0[k], y + 0.5 - y0[k]
                t = min(max((ax * dx + ay * dy) / L2, 0.0), 1.0)
                q = ((ax - t * dx) ** 2 + (ay - t * dy) ** 2) / (width * width)
                if q < 6.0:
                    opd[y, x] += amp[k] * (1.0 - 0.45 * t) * math.exp(-q)


def _pose(sheet: Sheet, ids: np.ndarray) -> dict:
    """Momentary geometry of the given cells."""
    r, mh = sheet.r[ids], sheet.rounding(ids)
    x, y, r0 = sheet.x[ids], sheet.y[ids], sheet.r0[ids]
    ext = sheet.outlines(ids)
    area = np.sum(ext ** 2, axis=1) * (math.pi / N_DIR) + 1.0
    sx, sy = centroid(ext)
    size = 0.72 + 0.28 * smooth(sheet.age[ids] / 90.0)
    # Constant volume: squeezed cells are tall, stretched ones thin
    # ... until, long after closure, they have regained their height
    low = 1.0 - 0.45 * sheet.thin[ids]
    tall = np.clip(math.pi * (r0 * size) ** 2 / area, low, 1.4) * (0.86 + 0.28 * sheet.tex_off[ids, 1])

    # Condensed chromosomes: plate in metaphase, two sets in anaphase, a nucleus again later
    t = sheet.mit[ids]
    cond = np.where(t < 0.0, 0.0, smooth(t / (0.8 * M_ROUND)) * (1.0 - smooth((t - M_APART + 4.0) / 14.0)))
    slim = np.where(t < 0.0, 0.0, smooth((t - 0.6 * M_ROUND) / (0.55 * M_ROUND)) * (1.0 - smooth((t - M_APART + 2.0) / 16.0)))
    ax = sheet.nuc_axes[ids]
    grown = 0.80 + 0.20 * smooth((sheet.age[ids]) / 60.0)
    soft = 1.0 - mh
    fit = np.clip(ext.min(axis=1) / (1.12 * ax[:, 0] * r0), 0.6, 1.0) * soft + mh
    nrx = r0 * fit * ((1.0 - slim) * ax[:, 0] * grown + slim * 0.44)
    nry = r0 * fit * ((1.0 - slim) * ax[:, 1] * grown + slim * 0.165)
    off = sheet.nuc_off[ids] + DRIFT_SD * sheet.nuc_drift[ids]
    lead = sheet.spread[ids]
    nx = x + soft * ((0.45 - 0.30 * lead) * sx + off[:, 0] * r0)
    ny = y + soft * ((0.45 - 0.30 * lead) * sy + off[:, 1] * r0)
    # Sister chromatids move towards the far poles
    sis = sheet.sister[ids]
    has = sis >= 0
    apart = np.where(has, sheet.apart(ids), 0.0)
    pole = 0.16 * r0 * apart * mh
    dx, dy = np.where(has, x - sheet.x[sis], 0.0), np.where(has, y - sheet.y[sis], 0.0)
    norm = np.maximum(np.hypot(dx, dy), 1e-6)
    nx, ny = nx + pole * dx / norm, ny + pole * dy / norm

    shape = (sheet.shape[ids] * SHAPE_SD * (1.0 - 0.35 * mh)[:, None]).astype(np.float32)
    form = (NUC_SD * (sheet.nuc_form[ids] + 0.35 * sheet.nuc_wave[ids]) * (1.0 + 1.2 * cond)[:, None]).astype(np.float32)
    return {
        "ids": ids, "x": x, "y": y, "r": r, "mh": mh, "ext": ext, "shape": shape, "tall": tall, "cond": cond,
        "nx": nx, "ny": ny, "rot": sheet.rot[ids], "nrx": nrx, "nry": nry, "form": form, "apart": apart,
        "area": area, "slim": slim,
    }


def raster(sheet: Sheet, cytosol, marks: dict, ox: float, oy: float, scale: float, H: int, W: int, focus: float) -> dict:
    """All sample layers for the viewport whose upper left corner is ``(ox, oy)``."""
    f32 = np.float32
    m = 3.0 * sheet.r_mean + 12.0
    vis = sheet.alive & (sheet.x > ox - m) & (sheet.x < ox + W / scale + m) & (sheet.y > oy - m) & (sheet.y < oy + H / scale + m)
    ids = np.flatnonzero(vis)
    v = _pose(sheet, ids)

    def _f(a):
        return np.ascontiguousarray(a, dtype=f32)

    to_grid = np.array([
        [1.0 / (scale * GRID), 0.0, (ox + 0.5 / scale + sheet.pad) / GRID],
        [0.0, 1.0 / (scale * GRID), (oy + 0.5 / scale + sheet.pad) / GRID]])
    if sheet.healing:
        flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        free = cv2.warpAffine(sheet.phi, to_grid, (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        mature = cv2.warpAffine(sheet.mature, to_grid, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
    else:
        free, mature = np.full((H, W), 60.0, f32), np.ones((H, W), f32)
    gate, phase, wavy = sheet.activity.view(ox, oy, scale, H, W)
    border, broad = sheet.packing.view(ox, oy, scale, H, W)
    warp_x = 1.55 * wavy + 0.35 * phase
    warp_y = 1.35 * phase - 0.45 * gate
    # Long borders undulate, so that they do not meet in one point like spokes
    bend = sheet.packing.view(ox + 171.0, oy + 263.0, scale, H, W)[1], sheet.packing.view(ox + 331.0, oy + 97.0, scale, H, W)[1]
    warp_x += BEND * np.clip(bend[0], -1.6, 1.6)
    warp_y += BEND * np.clip(bend[1], -1.6, 1.6)
    rough = 0.55 * phase + 0.45 * gate

    n = len(ids)
    fields = np.zeros((3, H, W), f32)
    out = dict(zip(("opd", "absorb", "scatter"), fields), fields=fields)
    out.update((k, np.zeros((H, W), f32)) for k in ("edge", "dna", "junction", "cyto"))
    out["free"] = free
    own = np.full((H, W), -1, np.int32)
    where = np.full(sheet.cap + 1, -1)
    where[ids] = np.arange(n)
    if n:
        tf, tc = cytosol.at(scale)
        off = sheet.tex_off[ids] * tf.shape[0]
        shock = np.minimum(sheet.shock[ids], 1.0)
        args = (
            float(ox), float(oy), float(scale), v["x"], v["y"], _f(v["r"]), _f(v["mh"]), v["shape"],
            _f(v["r"] * np.abs(v["shape"]).sum(1) * 1.3), _f(v["tall"]), _f(sheet.spread[ids]),
            _f(smooth(shock / 0.9) * smooth(sheet.edge[ids] / 0.6)), _f(sheet.fold[ids] * smooth(sheet.edge[ids] / 0.6)), where[sheet.sister[ids]], _f(1.0 - v["apart"]),
            v["nx"], v["ny"], _f(np.cos(v["rot"])), _f(np.sin(v["rot"])), _f(v["nrx"]), _f(v["nry"]), v["form"],
            _f(v["cond"]), _f(v["slim"]), _f(0.6 + 0.8 * sheet.tex_off[ids, 0]), off[:, 0].copy(), off[:, 1].copy(), _f(marks["ecad"][ids]),
            free, mature, warp_x, warp_y, gate, phase, border, broad, f32((sheet.ruffle_phase / RUFFLE_TIME) % 1.0), rough,
            tf, tc, cytosol.chromatin(scale),
            out["opd"], out["absorb"], out["scatter"], out["edge"], out["dna"], out["junction"], out["cyto"], own,
        )
        rows = [8 * round(H * k / 32) for k in range(4)] + [H]
        for job in [_POOL.submit(_raster_rows, a, b, *args) for a, b in zip(rows[:-1], rows[1:]) if b > a]:
            job.result()
        _nucleoli(sheet, v, out, own, ox, oy, scale, focus)
    s = sheet.filopodia_rods()
    if len(s):
        _stamp_spikes(out["opd"], *(((s[:, k] - (ox, oy)[k % 2]) * scale) for k in range(4)), OPD_SPIKE * s[:, 4],
                      max(0.42 * scale, 0.6))
    out["own"], out["ids"], out["pose"] = own, ids, v
    # Leaving cells lift off with a condensed nucleus
    out["dna"] *= np.append(marks["dna"][ids] * (1.0 + 0.7 * smooth(sheet.leave[ids] / 25.0)), 0.0).astype(f32)[own]
    return out


def add_granules(sheet, out, ox, oy, scale, focus) -> None:
    """Add granules, each at its own depth; only transmitted light shows them."""
    v, own = out["pose"], out["own"]
    ids = v["ids"]
    if len(ids) == 0:
        return
    g, q = sheet.granules[ids], sheet.gran_walk[ids]
    u = (g[..., 0] % (2.0 * math.pi)) * (N_DIR / (2.0 * math.pi))
    k0 = np.floor(u).astype(np.int64) % N_DIR
    f = u - np.floor(u)
    rows = np.arange(len(ids))[:, None]
    # Organelles stay with the cell body and do not enter the lamellipodium
    ext = np.minimum(v["ext"], 1.12 * v["r"][:, None])
    rad = g[..., 1] * (ext[rows, k0] * (1.0 - f) + ext[rows, (k0 + 1) % N_DIR] * f)
    cage = 0.26 * np.where(g[..., 2] > g[..., 3], 0.45, 1.0)
    cx = v["nx"][:, None] + rad * np.cos(g[..., 0]) + cage * q[..., 0] + 1.4 * q[..., 2]
    cy = v["ny"][:, None] + rad * np.sin(g[..., 0]) + cage * q[..., 1] + 1.4 * q[..., 3]
    dx, dy = cx - v["nx"][:, None], cy - v["ny"][:, None]
    c, s = np.cos(v["rot"])[:, None], np.sin(v["rot"])[:, None]
    rn = np.sqrt(((dx * c + dy * s) / v["nrx"][:, None]) ** 2 + ((-dx * s + dy * c) / v["nry"][:, None]) ** 2)
    amp = g[..., 4] * np.clip((rn - 1.0) * 5.0, 0.0, 1.0)
    gid = np.broadcast_to(np.arange(len(ids))[:, None], amp.shape)
    gran = np.zeros_like(out["opd"])
    args = granule_args(cx, cy, g, g[..., 6] + 0.35 * q[..., 4], amp, gid, ox, oy, scale, focus)
    stamp_granules(gran, own, out["edge"], float(scale), *args)
    for k, amount in (("opd", OPD_GRANULE), ("absorb", 0.06), ("scatter", 0.35)):
        out[k] += np.float32(amount) * gran


def _nucleoli(sheet, v, out, own, ox, oy, scale, focus) -> None:
    """Nucleoli, each at its own depth; they exclude DNA."""
    ids = v["ids"]
    nucl = np.zeros_like(out["opd"])
    pose = sheet.nucleoli[ids].copy()
    pose[..., :2] += 0.05 * sheet.nucl_walk[ids][..., :2]
    pose[..., 3] = np.clip(pose[..., 3] + 0.25 * sheet.nucl_walk[ids][..., 2], -1.2, 1.2)
    args = nucleoli_args(pose, v["nx"], v["ny"], v["rot"], v["nrx"], v["nry"], 1.0 - smooth(v["cond"] / 0.6),
                         np.arange(len(ids)), ox, oy, scale, focus)
    stamp_granules(nucl, own, out["edge"], float(scale), *args)
    out["opd"] += np.float32(OPD_NUCLEOLUS) * nucl
    out["absorb"] += np.float32(0.05) * nucl
    out["scatter"] += np.float32(0.15) * nucl
    out["dna"] *= np.float32(1.0) - np.minimum(np.float32(0.62) * nucl, np.float32(0.75))


def phase_contrast(opd: np.ndarray, absorb: np.ndarray, scatter: np.ndarray, scale: float, blur: float) -> np.ndarray:
    """Relative intensity behind a Zernike phase plate (empty field = 1).

    The ring covers a finite band around zero order, so it also treats light diffracted by
    coarse structures as background.  This gives the bright halo around thick edges and the
    shading-off inside broad objects, while a lamellipodium of 0.1 rad has next to none.
    Light scattered by round cells and debris bypasses the plate and fills their dark phase.
    """
    f32 = np.float32
    phi = cv2.GaussianBlur(opd, (0, 0), blur)
    re, im = np.cos(phi), np.sin(phi)
    wide = 5.5 * scale ** 0.62      # halos are narrower in the sample at high magnification
    keep = f32(1.0 - RING_LEAK)
    halo = []
    for a, bg in ((re, 1.0), (im, 0.0)):
        near = fast_blur(a, 0.36 * wide)
        halo.append(keep * (f32(0.42) * near + f32(0.58) * fast_blur(near, wide)) + f32(RING_LEAK * bg))
    a = f32(RING_AMPLITUDE)
    u = re - halo[0] + a * halo[1]
    w = im - halo[1] - a * halo[0]
    out = (u * u + w * w) * f32(1.0 / RING_AMPLITUDE ** 2)
    out *= np.exp(-cv2.GaussianBlur(absorb, (0, 0), blur))
    out += f32(GLARE) * cv2.GaussianBlur(np.maximum(scatter - f32(GLARE_FROM), f32(0.0)), (0, 0), blur)
    return out


def warm_up(sheet: Sheet, cytosol) -> None:
    """Load or compile the raster kernels before the first image is taken."""
    marks = {"dna": np.ones(sheet.cap), "ecad": np.ones(sheet.cap)}
    out = raster(sheet, cytosol, marks, 0.0, 0.0, 0.25, 16, 16, 0.0)
    add_granules(sheet, out, 0.0, 0.0, 0.25, 0.0)
