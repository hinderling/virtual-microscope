"""Drawing the sheet: which cell covers a pixel, how thick it is there, and what glows.

:class:`Scene` holds one field of view.  The expensive question, who covers what, is answered
once by interpolating the distance to the border of every cell; all channels build on it, so
they show the same cells:

* transmitted light: optical path (radians of phase delay), absorption and scatter, turned
  into an image by :func:`phase_contrast`;
* DAPI: nuclei, condensed chromosomes and their fine structure;
* E-cadherin: junctions, from fresh punctate ones to mature belts.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import _outline, _tile_pair
from virtual_microscope.backends.wound_healing.bodies import GRID, XI
from virtual_microscope.backends.wound_healing.sheet import (
    DRIFT_SD,
    GROWTH_DUR,
    M_APART,
    M_ROUND,
    N_VES,
    NUC_SD,
    Sheet,
    smooth,
)
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.threading_utils import parallel_ranges

# Optical path (rad)
LAMELLA_OPD = 0.085      # lamellipodium, ~0.2 um thin
FLAT_OPD = 0.27          # peripheral cytoplasm of an average cell
BUMP_OPD = 0.24          # extra height above the nucleus
OVERLAP_OPD = 0.075      # margin of a cell that has slipped over its neighbour
RUFFLE_OPD = 0.17
GRAIN_OPD = 0.105        # endomembranes
NUCLEUS_OPD, ENVELOPE_OPD, CHROMATIN_OPD = -0.075, 0.075, 0.030
NUCLEOLUS_OPD = 0.40
VESICLE_OPD = 0.30
LIP_OPD = 0.27           # thick rolled margin of a freshly wounded cell
DOME_OPD = 1.05          # mitotic sphere
PLATE_OPD = 0.45         # condensed chromosomes
SPARKLE = 0.95           # refracted light of round cells, which bypasses the phase plate

BORDER_ROUGH = 0.85      # fine irregularity of all borders (world px)
LUT = 4096
_LOGIT = None

# Columns of the per-cell table
(X, Y, R, MIT, LIFT, TALL, MASS, GRAIN, SPREAD, LIP, NX, NY, NC, NS, NRX, NRY, COND, SLIM, GLOW, TOX, TOY, ECAD, DNA,
 FUSED, RANK, MX, MY, WAVE_C, WAVE_S, GROOVE, N_COL) = range(31)

f32 = np.float32


def _logit() -> np.ndarray:
    """Distance to the border (px) as a function of the coverage, tabulated."""
    global _LOGIT
    if _LOGIT is None:
        f = np.clip(np.arange(LUT) / (LUT - 1.0), 0.003, 0.997)
        _LOGIT = (XI * np.log(f / (1.0 - f))).astype(np.float32)
    return _LOGIT


@njit(cache=True, fastmath=True, nogil=True)
def _distances(phi, ids, box, lut, out):
    for k in range(ids.shape[0]):
        c = ids[k]
        for b in range(max(box[c, 2] - 2, 0), min(box[c, 3] + 2, phi.shape[1])):
            for a in range(max(box[c, 0] - 2, 0), min(box[c, 1] + 2, phi.shape[2])):
                out[k, b, a] = lut[0]
        for b in range(box[c, 2], box[c, 3]):
            for a in range(box[c, 0], box[c, 1]):
                out[k, b, a] = lut[int(phi[c, b, a] * np.float32(LUT - 1) + np.float32(0.5))]


@njit(cache=True, fastmath=True, nogil=True)
def _best_two(line, ix, w, rough1, rough2, c, s, k, one, two, who, nxt, m):
    """Insert the distances of cell ``k`` along one pixel row into the two best so far."""
    for x in range(m):
        i = ix[x]
        v = w[0, x] * line[i] + w[1, x] * line[i + 1] + w[2, x] * line[i + 2] + w[3, x] * line[i + 3]
        v += c * rough1[x] + s * rough2[x]
        if v > one[x]:
            two[x] = one[x]
            nxt[x] = who[x]
            one[x] = v
            who[x] = k
        elif v > two[x]:
            two[x] = v
            nxt[x] = k


@njit(cache=True, fastmath=True, nogil=True)
def _occupy(row0, row1, ox, oy, scale, dist, org, box, tab, rough1, rough2, one, two, who, nxt):
    """For every pixel the two cells that reach farthest across it (cubic B-spline interpolation)."""
    H, W = one.shape
    size = dist.shape[1]
    f = np.float32
    ix = np.empty(W, np.int64)
    w = np.empty((4, W), f)
    line = np.empty(size + 6, f)
    one[row0:row1] = f(-11.0)
    two[row0:row1] = f(-11.0)
    who[row0:row1] = -1
    nxt[row0:row1] = -1
    step = 1.0 / (scale * GRID)
    for k in range(dist.shape[0]):
        # World -> node coordinates of this patch: u = u0 + x * step
        u0 = (ox + 0.5 / scale) / GRID - org[k, 0]
        v0 = (oy + 0.5 / scale) / GRID - org[k, 1]
        x0, x1 = max(0, int(math.ceil((box[k, 0] - u0) / step))), min(W, int((box[k, 1] - 1 - u0) / step) + 1)
        y0, y1 = max(row0, int(math.ceil((box[k, 2] - v0) / step))), min(row1, int((box[k, 3] - 1 - v0) / step) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        for x in range(x0, x1):
            u = u0 + x * step
            i = int(math.floor(u))
            t = f(u - i)
            ix[x] = i + 2               # ``line`` is padded by three nodes on either side
            q = f(1.0) - t
            w[0, x] = q * q * q / f(6.0)
            w[1, x] = (f(3.0) * t * t * t - f(6.0) * t * t + f(4.0)) / f(6.0)
            w[2, x] = (f(3.0) * q * q * q - f(6.0) * q * q + f(4.0)) / f(6.0)
            w[3, x] = t * t * t / f(6.0)
        line[:] = f(-11.0)
        i0, i1 = max(box[k, 0] - 1, 0), min(box[k, 1] + 1, size)
        for y in range(y0, y1):
            v = v0 + y * step
            j = int(math.floor(v))
            t = f(v - j)
            q = f(1.0) - t
            a, b = q * q * q / f(6.0), (f(3.0) * t * t * t - f(6.0) * t * t + f(4.0)) / f(6.0)
            c, d = (f(3.0) * q * q * q - f(6.0) * q * q + f(4.0)) / f(6.0), t * t * t / f(6.0)
            r0, r1 = dist[k, max(j - 1, 0)], dist[k, j]
            r2, r3 = dist[k, min(j + 1, size - 1)], dist[k, min(j + 2, size - 1)]
            for i in range(i0, i1):
                line[i + 3] = a * r0[i] + b * r1[i] + c * r2[i] + d * r3[i]
            _best_two(line, ix[x0:x1], w[:, x0:x1], rough1[y, x0:x1], rough2[y, x0:x1], tab[k, WAVE_C], tab[k, WAVE_S],
                      k, one[y, x0:x1], two[y, x0:x1], who[y, x0:x1], nxt[y, x0:x1], x1 - x0)


@njit(cache=True, fastmath=True, inline="always")
def _bell(u2):
    """Close to exp(-u2), but cheap and with compact support."""
    t = max(np.float32(1.0) - np.float32(0.25) * u2, np.float32(0.0))
    t *= t
    return t * t


@njit(cache=True, fastmath=True, inline="always")
def _step3(x):
    x = min(max(x, np.float32(0.0)), np.float32(1.0))
    return x * x * (np.float32(3.0) - np.float32(2.0) * x)


@njit(cache=True, fastmath=True, inline="always")
def _nucleus(dx, dy, t, form, i):
    """(depth inside 0..1, distance to the envelope relative to the radius, u, v) of an irregular nucleus."""
    f = np.float32
    a = dx * t[i, NC] + dy * t[i, NS]
    b = -dx * t[i, NS] + dy * t[i, NC]
    u, v = a / t[i, NRX], b / t[i, NRY]
    rn = math.sqrt(u * u + v * v) + f(1e-4)
    if rn > f(1.7):
        return f(0.0), f(1.0), f(0.0), f(0.0)
    c, s = u / rn, v / rn
    rn /= f(1.0) + _outline(c, s, form, i)
    return max(f(1.0) - rn * rn, f(0.0)), rn - f(1.0), c, s


@njit(cache=True, fastmath=True, inline="always")
def _plate(dx, dy, t, i, form):
    """Condensed chromosomes: an uneven, slightly bent bar with ragged ends."""
    f = np.float32
    a = (dx * t[i, NC] + dy * t[i, NS]) / t[i, NRX]
    w = (-dx * t[i, NS] + dy * t[i, NC]) / t[i, NRY] + f(3.0) * form[i, 2] * (a * a - f(0.4))
    u = t[i, TOX] * f(0.37)
    side = f(1.0) if w > f(0.0) else f(-1.0)          # both faces are frayed, each in its own way
    q = f(1.02) + f(0.10) * math.sin(f(5.3) * a + u + side) + f(0.07) * math.sin(f(11.0) * a + f(1.7) * u - f(2.0) * side)
    g = f(1.0) + f(0.08) * math.sin(f(2.6) * w + u) + f(0.05) * math.sin(f(5.2) * w - u)
    q = min(max((q - abs(w)) * f(1.25), f(0.0)), f(1.0)) * min(max((g - abs(a)) * f(2.6), f(0.0)), f(1.0))
    return q * (f(0.88) + f(0.12) * math.sin(f(6.1) * a - u))


@njit(cache=True, fastmath=True, nogil=True)
def _shade_light(
    row0, row1, ox, oy, scale, t, sister, form, one, two, who, nxt, free, fill, gate, phase, border, broad, ruffle, fine, coarse, res,
    opd, absorb, scatter,
):
    """Optical path, absorption and scatter of all cells in some pixel rows."""
    f = np.float32
    H, W = opd.shape
    zero, one_, half = f(0.0), f(1.0), f(0.5)
    inv = 1.0 / scale
    soft = f(scale)
    for y in range(row0, row1):
        yw = oy + (y + 0.5) * inv
        for x in range(W):
            i = who[y, x]
            D = free[y, x]
            if i < 0 or D * soft <= f(-0.5):
                opd[y, x] = zero
                absorb[y, x] = zero
                scatter[y, x] = zero
                continue
            xw = ox + (x + 0.5) * inv
            j = nxt[y, x]
            g, p, bo, br = gate[y, x], phase[y, x], border[y, x], broad[y, x]
            e = f(30.0)
            if j >= 0:
                e = max(half * (one[y, x] - two[y, x]), zero)
                if sister[i] == j:
                    e += f(12.0) * t[i, FUSED]
            else:
                j = i
            cov = min(D * soft + half, one_)

            # Properties of neighbours blend across their common border
            mix = half + half * min(e / f(6.0), one_)
            nim = one_ - mix
            sp = mix * t[i, SPREAD] + nim * t[j, SPREAD]
            lp = mix * t[i, LIP] + nim * t[j, LIP]
            M = t[i, MIT]
            tl = mix * t[i, TALL] + nim * t[j, TALL] * (one_ - t[j, MIT]) + nim * t[j, MIT] * f(0.8)
            tl *= one_ + f(0.10) * br

            # Height profile from the free edge inwards
            ramp = _step3((fill[y, x] - f(0.55)) * f(2.6)) * min(max(D, zero) * f(0.30), one_)
            ddx, ddy = f(xw - t[i, NX]), f(yw - t[i, NY])
            q2 = (ddx * ddx + ddy * ddy) / (t[i, R] * t[i, R])
            bump = one_ / (one_ + f(2.1) * q2 + f(3.2) * q2 * q2)
            # Tall cells are separated by clefts, which show as bright lines; flat ones hardly
            groove = min(max(f(0.10) + f(0.95) * (tl - f(0.92)) + f(0.20) * bo + f(0.10) * g + half * (t[i, GROOVE] + t[j, GROOVE]),
                             f(0.0)), f(0.92))
            a = e * f(0.62)
            te = one_ - groove * _bell(a * a) - f(0.30) * groove / (one_ + f(0.16) * e * e)
            thick = min(one_, max(D, zero) / (f(0.8) + f(5.0) * sp)) * f(LAMELLA_OPD)
            thick += ramp * te * (f(FLAT_OPD) + f(BUMP_OPD) * bump) * tl * t[i, MASS]
            # Flat margins slip over the neighbour and end in a faint line beside the border
            if t[j, RANK] > t[i, RANK]:
                a = (f(2.2) + f(2.6) * bo - f(1.2) * g) * min(max(f(1.6) - tl, zero), one_)
                thick += f(OVERLAP_OPD) * min(max((a - e) * f(1.1), zero), one_) * ramp

            glint = zero
            if lp > f(0.01) and D < f(17.0):
                # Rolled up in some places, torn thin in others
                a = (D - f(4.2) - f(1.8) * p - f(1.2) * bo) / (f(3.4) + f(1.3) * g + f(0.8) * br)
                thick += lp * f(LIP_OPD) * _bell(a * a) * min(max(f(0.75) + f(0.60) * g + f(0.40) * p + f(0.12) * tl, f(0.06)), f(1.7))
            # Ruffles: a dancing margin and folds that travel back towards the cell body
            if sp > f(0.01) and D < f(21.0):
                act = sp * (one_ - lp)
                a = (D - f(1.3)) * f(0.80)
                thick += f(RUFFLE_OPD) * act * _bell(a * a) * min(max(f(0.95) * g + f(0.25), zero), f(1.7))
                curl = act * min(max(-g - f(0.75), zero), f(1.2))      # retracting margins curl up
                a = (D - f(2.8)) * f(0.42)
                a = _bell(a * a)
                thick += f(0.24) * curl * a
                glint += f(0.32) * curl * a
                a = D * f(1.0 / 12.0) - ruffle + f(0.30) * p + f(0.20) * br
                a = (a - math.floor(a) - half) * f(4.2)
                fade = min(max(D - f(2.0), zero) * f(0.3), one_) * min(max((f(20.0) - D) * f(0.10), zero), one_)
                thick += f(RUFFLE_OPD) * act * fade * _bell(a * a) * min(max(f(1.1) * g - f(0.35), zero), f(1.4))

            # Round cells: a dome, a bright refractile body and a dark rim
            raised = t[i, LIFT]
            dome = spark = lens = zero
            if raised > f(0.003):
                dx, dy = f(xw - t[i, MX]), f(yw - t[i, MY])
                d1 = max(one[y, x], zero)
                if sister[i] == nxt[y, x] and t[i, FUSED] > f(0.01):
                    a, b = math.exp(one[y, x] / f(XI)), math.exp(two[y, x] / f(XI))
                    a = a / (one_ + a) + b / (one_ + b)
                    a = min(max(a, f(0.003)), f(0.997))
                    d1 += t[i, FUSED] * (max(f(XI) * math.log(a / (one_ - a)), zero) - d1)
                d = math.sqrt(dx * dx + dy * dy)
                a = d / (d + d1 + f(0.05))
                q = one_ - a * a
                ca, sa = f(0.7), f(0.7)
                u, v = dx / t[i, R], dy / t[i, R]
                lean = f(0.55) + f(0.28) * (u * math.cos(t[i, TOX]) + v * math.sin(t[i, TOX])) + f(0.10) * p
                dome = raised * q ** min(max(lean, f(0.40)), f(1.3))
                spark = t[i, GLOW] * raised * q ** f(1.3)
                lens = f(0.30) * q * raised
            opdv = (one_ - raised) * thick + raised * f(0.10) + f(DOME_OPD) * dome

            # Nucleus or chromosomes
            n0, rim, cu, cv = _nucleus(ddx, ddy, t, form, i)
            C = t[i, COND]
            body = min(one_, f(2.6) * n0)
            plate = zero
            if C > f(0.01):
                q = min(one_, f(1.8) * n0)
                plate = C * q
            u, v = (xw - t[i, X]) * res + t[i, TOX] * 57.0, (yw - t[i, Y]) * res + t[i, TOY] * 57.0
            tf, tc = _tile_pair(fine, coarse, u, v)
            if C > f(0.01):       # threads in prophase, later a plate
                q = plate * min(max(f(0.34) + f(0.26) * tc + f(0.10) * tf, f(0.05)), one_)
                if t[i, SLIM] > f(0.01):
                    q += t[i, SLIM] * (C * _plate(ddx, ddy, t, i, form) - q)
                plate = q
            env = f(0.16) + f(1.05) * bump * bump
            grain = (f(0.74) * tf + f(0.40) * tc) * env * ramp * te * (one_ - f(0.86) * body) * t[i, GRAIN]
            a = rim * f(9.0)
            shell = _bell(a * a) * min(max(f(0.75) + f(3.5) * _outline(-cv, cu, form, i), f(0.15)), f(1.4))
            calm = (one_ - C) * (one_ - f(0.7) * raised)
            opdv += calm * (f(NUCLEUS_OPD) * body + f(ENVELOPE_OPD) * shell + f(CHROMATIN_OPD) * tc * body) * min(ramp + f(0.2), one_)
            opdv += f(GRAIN_OPD) * grain * (one_ - f(0.45) * raised) + f(PLATE_OPD) * plate
            spark *= one_ - f(0.70) * plate + f(0.20) * tf + f(0.12) * tc

            opd[y, x] = cov * opdv
            absorb[y, x] = cov * (f(0.035) * ramp * te + f(0.03) * shell - lens + f(0.10) * plate)
            scatter[y, x] = cov * (f(0.05) + f(0.05) * shell + glint + f(SPARKLE) * max(spark, zero))


@njit(cache=True, fastmath=True, nogil=True)
def _shade_dna(row0, row1, ox, oy, scale, t, form, who, coarse, res, out):
    """DAPI: soft-edged nuclei with patchy chromatin, or condensed chromosomes."""
    f = np.float32
    W = out.shape[1]
    zero, one_ = f(0.0), f(1.0)
    inv = 1.0 / scale
    for y in range(row0, row1):
        yw = oy + (y + 0.5) * inv
        for x in range(W):
            out[y, x] = zero
            i = who[y, x]
            if i < 0:
                continue
            xw = ox + (x + 0.5) * inv
            dx, dy = f(xw - t[i, NX]), f(yw - t[i, NY])
            q = f(1.45) * t[i, NRX]
            if dx * dx + dy * dy > q * q:
                continue
            n0, _, cu, cv = _nucleus(dx, dy, t, form, i)
            C = t[i, COND]
            a, b = (dx * t[i, NC] + dy * t[i, NS]) * res, (-dx * t[i, NS] + dy * t[i, NC]) * res
            tc, _ = _tile_pair(coarse, coarse, a * f(1.5) + t[i, TOX] * f(31.0), b * f(1.5) + t[i, TOY] * f(31.0))
            v = zero
            if n0 > zero:
                v = math.sqrt(n0)
                v = min(f(2.2) * v, one_) * (f(0.66) + f(0.34) * v) * (one_ + f(0.17) * tc + f(0.10) * max(tc - f(0.9), zero))
            if C > f(0.01):
                q = min(one_, f(1.7) * n0)
                if t[i, SLIM] > f(0.01):
                    q += t[i, SLIM] * (_plate(dx, dy, t, i, form) - q)
                v += C * (f(2.1) * q * (one_ + f(0.10) * tc) - v)
            out[y, x] = v * t[i, DNA]


@njit(cache=True, fastmath=True, nogil=True)
def _shade_junctions(row0, row1, ox, oy, scale, t, sister, one, two, who, nxt, free, fill, mature, gate, phase, border, fine, coarse, res, out):
    """E-cadherin: lines where cells touch, patchy, in places tilted; plus the pool inside the cells."""
    f = np.float32
    W = out.shape[1]
    zero, one_, half = f(0.0), f(1.0), f(0.5)
    inv = 1.0 / scale
    soft = f(scale)
    n = fine.shape[0]
    for y in range(row0, row1):
        yw = oy + (y + 0.5) * inv
        jw = int(yw * res) % n
        for x in range(W):
            out[y, x] = zero
            i = who[y, x]
            D = free[y, x]
            if i < 0 or D * soft <= f(-0.5):
                continue
            xw = ox + (x + 0.5) * inv
            j = nxt[y, x]
            cov = min(D * soft + half, one_)
            v = zero
            if j >= 0:
                e = max(half * (one[y, x] - two[y, x]), zero)
                if e < f(7.0):
                    ma = mature[y, x]
                    if sister[i] == j:
                        ma *= one_ - t[i, FUSED]
                    spot = fine[jw, int(xw * res) % n]
                    # Young junctions are rows of separate dots, mature ones a nearly even belt.
                    # How much cadherin a border holds differs from one pair of neighbours to the next
                    pair = t[i, RANK] + t[j, RANK]
                    pair = f(0.52) + f(0.86) * abs(f(2.0) * (f(3.7) * pair - math.floor(f(3.7) * pair)) - one_)
                    patch = pair * (f(0.88) + f(0.30) * border[y, x] + spot * (f(0.58) - f(0.28) * ma) + f(0.20) * gate[y, x])
                    a = e * f(1.05)
                    belt = _bell(a * a) * max(patch, f(0.10))
                    # Lateral membranes lean to one side and appear as a dim veil there
                    side = one_ if t[i, RANK] > t[j, RANK] else -one_
                    lean = max(side * (f(0.8) * phase[y, x] + f(0.7) * border[y, x]), zero)
                    a = e / (f(1.2) + f(2.2) * lean)
                    veil = f(0.20) * _bell(a * a) * (f(0.6) + half * lean)
                    raised = max(t[i, LIFT], t[j, LIFT])
                    v = math.sqrt(t[i, ECAD] * t[j, ECAD]) * ma * (belt + veil) * (one_ - f(0.45) * raised)
            dx, dy = f(xw - t[i, NX]), f(yw - t[i, NY])
            q2 = (dx * dx + dy * dy) / (t[i, R] * t[i, R])
            tf, tc = _tile_pair(fine, coarse, (xw - t[i, X]) * res + t[i, TOX] * 57.0, (yw - t[i, Y]) * res + t[i, TOY] * 57.0)
            ramp = _step3((fill[y, x] - f(0.55)) * f(2.6))
            pool = (f(0.3) + f(0.7) * ramp) * (f(0.085) + f(0.115) / (one_ + f(5.0) * q2)) * (one_ + f(0.30) * tc + f(0.10) * tf)
            # Vesicles on their way from the Golgi apparatus
            pool += f(0.075) * max(tf - f(1.3), zero) * ramp
            pool += f(0.12) * t[i, LIFT]
            out[y, x] = cov * (v + pool * t[i, ECAD])


@njit(cache=True, fastmath=True, nogil=True)
def _stamp_dots(out, who, cx, cy, a, b, c, s, amp, soft, own):
    """Small ellipsoids; those of a cell (``own`` >= 0) are drawn only where that cell is."""
    f = np.float32
    H, W = out.shape[1:]
    n_out = out.shape[0]
    for k in range(cx.shape[0]):
        if abs(amp[k, 0]) + abs(amp[k, n_out - 1]) < f(0.002):
            continue
        r = max(a[k], b[k]) * f(1.5) + f(1.0)
        x0, x1 = max(0, int(cx[k] - r)), min(W, int(cx[k] + r) + 2)
        y0, y1 = max(0, int(cy[k] - r)), min(H, int(cy[k] + r) + 2)
        ia, ib = f(1.0) / a[k], f(1.0) / b[k]
        for y in range(y0, y1):
            dy = f(y + 0.5) - cy[k]
            for x in range(x0, x1):
                if own[k] >= 0 and who[y, x] != own[k]:
                    continue
                dx = f(x + 0.5) - cx[k]
                u, v = (dx * c[k] + dy * s[k]) * ia, (-dx * s[k] + dy * c[k]) * ib
                u += f(0.16) * (v * v - f(0.3))        # nothing in a cell is an exact ellipse
                q = f(1.0) - f(0.44) * (u * u + v * v)
                if q <= f(0.0):
                    continue
                # From a firm-edged body to a soft blob
                z = (f(1.0) - soft[k]) * min(q * f(1.9), f(1.0)) * math.sqrt(q) + soft[k] * q * q
                for m in range(n_out):
                    out[m, y, x] += amp[k, m] * z


class Scene:
    """One field of view: ``H x W`` output pixels, upper left corner at world ``(ox, oy)``."""

    def __init__(self, sheet: Sheet, churn, marks: dict, ox: float, oy: float, scale: float, H: int, W: int, focus: float):
        self.sheet, self.scale, self.focus = sheet, float(scale), float(focus)
        self.ox, self.oy, self.H, self.W = float(ox), float(oy), int(H), int(W)
        self.churn = churn
        self._light = self._dna = self._junction = None
        s = sheet
        live = s._ids()
        b = s.box[live]
        x0, x1 = ((s.org[live, 0] + b[:, k]) * GRID - s.pad for k in (0, 1))
        y0, y1 = ((s.org[live, 1] + b[:, k]) * GRID - s.pad for k in (2, 3))
        self.ids = ids = live[(x1 > ox) & (x0 < ox + W / scale) & (y1 > oy) & (y0 < oy + H / scale)]
        self.tab, self.form = self._table(marks)
        where = np.full(s.cap + 1, -1)
        where[ids] = np.arange(len(ids))
        self.sister = np.where(self.tab[:, FUSED] > 0.0, where[s.sister[ids]], -7)

        self.one, self.two = np.empty((H, W), f32), np.empty((H, W), f32)
        self.who, self.nxt = np.empty((H, W), np.int32), np.empty((H, W), np.int32)
        dist = np.empty((len(ids), s.patch, s.patch), f32)
        _distances(s.phi, ids, s.box, _logit(), dist)
        self.gate, self.phase, self.border = s.texture.view(ox, oy, scale, H, W)
        rough = s.rough.view(ox, oy, scale, H, W)
        self.broad = s.packing.view(ox, oy, scale, H, W, (1,))[0]
        parallel_ranges(H, _occupy, ox + s.pad, oy + s.pad, scale, dist, s.org[ids], s.box[ids], self.tab, *rough,
                        self.one, self.two, self.who, self.nxt, min_per_worker=64)
        if s.healing:
            self.free = self._from_grid(s.signed(), cv2.INTER_CUBIC) + f32(0.6 * BORDER_ROUGH) * rough[0]
            self.fill = self._from_grid(s.fill)
            self.mature = self._from_grid(s.mature)
        else:
            self.free = np.full((H, W), 9.0, f32)
            self.fill = self.mature = np.ones((H, W), f32)

    def _from_grid(self, a: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
        k, s = 1.0 / (self.scale * GRID), self.sheet
        m = np.array([[k, 0.0, (self.ox + 0.5 / self.scale + s.pad) / GRID], [0.0, k, (self.oy + 0.5 / self.scale + s.pad) / GRID]])
        return cv2.warpAffine(a, m, (self.W, self.H), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def _table(self, marks: dict) -> tuple[np.ndarray, np.ndarray]:
        """Momentary geometry and look of the cells in view."""
        s, ids = self.sheet, self.ids
        t = np.zeros((len(ids), N_COL))
        mh, r0 = s.rounding(ids), s.r0[ids]
        leave = smooth(s.leave[ids] / 12.0)
        gone = smooth((s.leave[ids] - 14.0) / 22.0)         # its remains are drawn as debris by then
        look = s.look[ids]
        t[:, X], t[:, Y], t[:, R] = s.x[ids], s.y[ids], np.maximum(s.r[ids], 5.0)
        t[:, MIT] = np.maximum(mh, leave)
        t[:, LIFT] = smooth(1.7 * t[:, MIT] - 0.7) * s.compact(ids) * (1.0 - gone)
        # Constant volume: squeezed cells are tall, stretched ones thin until they have recovered
        size = 0.55 + 0.45 * smooth(s.age[ids] / GROWTH_DUR)
        low = 1.0 - 0.45 * s.thin[ids]
        t[:, TALL] = np.clip(math.pi * r0 ** 2 * size / s.area[ids], low, 1.6) * (0.86 + 0.28 * look[:, 0])
        t[:, MASS] = 0.84 + 0.32 * look[:, 1]
        t[:, GRAIN] = 0.68 + 0.95 * look[:, 2] ** 1.5
        t[:, GROOVE] = 0.40 * (look[:, 3] - 0.5)
        t[:, SPREAD] = s.spread[ids]
        t[:, LIP] = smooth(np.minimum(s.shock[ids], 1.0) / 0.9) * smooth(s.edge[ids] / 0.6)
        t[:, RANK] = look[:, 4]
        t[:, GLOW] = 0.55 + 0.75 * look[:, 5]
        t[:, TOX], t[:, TOY] = 7.0 * look[:, 6], 7.0 * look[:, 7]
        ang = 2.0 * math.pi * look[:, 6]
        t[:, WAVE_C], t[:, WAVE_S] = BORDER_ROUGH * np.cos(ang) * (1.0 - 0.6 * mh), BORDER_ROUGH * np.sin(ang) * (1.0 - 0.6 * mh)
        t[:, ECAD], t[:, DNA] = marks["ecad"][ids], marks["dna"][ids] * (1.0 + 0.7 * leave) * (1.0 - gone)

        # Condensed chromosomes: plate in metaphase, two sets in anaphase, a nucleus again later
        m = s.mit[ids]
        cond = np.where(m < 0.0, 0.0, smooth(m / (0.8 * M_ROUND)) * (1.0 - smooth((m - M_APART + 4.0) / 14.0)))
        slim = np.where(m < 0.0, 0.0, smooth((m - 0.6 * M_ROUND) / (0.55 * M_ROUND)) * (1.0 - smooth((m - M_APART + 2.0) / 16.0)))
        t[:, COND], t[:, SLIM] = np.maximum(cond, leave * (1.0 - gone)), slim
        has = s.sister[ids] >= 0
        apart = np.where(has, s.apart(ids), 1.0)
        t[:, FUSED] = np.where(has, 1.0 - apart, 0.0)
        ax = s.nuc_axes[ids]
        grown = 0.80 + 0.20 * smooth(s.age[ids] / 60.0)
        soft = (1.0 - mh) * (1.0 - leave)
        fit = np.clip(s.r[ids] / (1.55 * ax[:, 0] * r0), 0.7, 1.0) * soft + (1.0 - soft) * (1.0 - 0.45 * leave)
        t[:, NRX] = r0 * fit * ((1.0 - slim) * ax[:, 0] * grown + slim * 0.44)
        t[:, NRY] = r0 * fit * ((1.0 - slim) * ax[:, 1] * grown + slim * 0.165)
        off = s.nuc_off[ids] + DRIFT_SD * s.nuc_drift[ids]
        t[:, NC], t[:, NS] = np.cos(s.rot[ids]), np.sin(s.rot[ids])
        # Round cells: the two halves move apart along the spindle axis, chromosomes ahead of them
        gap = s.pole_offset(ids)
        t[:, MX], t[:, MY] = t[:, X] + gap[:, 0], t[:, Y] + gap[:, 1]
        t[:, NX] = t[:, X] + soft * off[:, 0] * r0 + 1.25 * gap[:, 0]
        t[:, NY] = t[:, Y] + soft * off[:, 1] * r0 + 1.25 * gap[:, 1]
        form = NUC_SD * (s.nuc_form[ids] + 0.35 * s.nuc_wave[ids]) * (1.0 + 1.2 * cond)[:, None]
        return t.astype(f32), form.astype(f32)

    def covered(self) -> np.ndarray:
        """Share of each pixel below cells."""
        return np.where(self.who < 0, f32(0.0), np.clip(self.free * f32(self.scale) + f32(0.5), f32(0.0), f32(1.0)))

    # ── Channels ──

    def light(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Optical path, absorption and scatter of the living cells."""
        if self._light is None:
            out = np.empty((3, self.H, self.W), f32)
            fine, coarse, res = self.churn.at(self.scale)
            parallel_ranges(
                self.H, _shade_light, self.ox, self.oy, self.scale, self.tab, self.sister, self.form, self.one, self.two, self.who,
                self.nxt, self.free, self.fill, self.gate, self.phase, self.border, self.broad, f32(self.sheet.ruffle_phase % 1.0),
                fine, coarse, float(res), out[0], out[1], out[2], min_per_worker=64)
            _stamp_dots(out, self.who, *self._nucleoli((NUCLEOLUS_OPD, 0.05, 0.06)))
            _stamp_dots(out, self.who, *self._vesicles())
            self._light = out
        return self._light

    def dna(self) -> np.ndarray:
        if self._dna is None:
            out = np.empty((1, self.H, self.W), f32)
            _, coarse, res = self.churn.still(self.scale)
            parallel_ranges(self.H, _shade_dna, self.ox, self.oy, self.scale, self.tab, self.form, self.who, coarse, f32(res),
                            out[0], min_per_worker=64)
            hole = np.zeros_like(out)
            _stamp_dots(hole, self.who, *self._nucleoli((0.52,)))
            out[0] *= f32(1.0) - np.minimum(hole[0], f32(0.62))
            self._dna = out[0]
        return self._dna

    def junctions(self) -> np.ndarray:
        if self._junction is None:
            out = np.empty((self.H, self.W), f32)
            fine, coarse, res = self.churn.at(self.scale)
            parallel_ranges(
                self.H, _shade_junctions, self.ox, self.oy, self.scale, self.tab, self.sister, self.one, self.two, self.who, self.nxt,
                self.free, self.fill, self.mature, self.gate, self.phase, self.border, fine, coarse, float(res), out, min_per_worker=64)
            self._junction = out
        return self._junction

    def _dots(self, x, y, a, b, ang, amp, soft, own) -> tuple:
        """Arguments of :func:`_stamp_dots` for bodies given in world units."""
        z = self.scale
        # Bodies smaller than a pixel keep their integrated optical path
        ap, bp = np.maximum(a * z, 0.62), np.maximum(b * z, 0.62)
        gain = (a * z * b * z) / (ap * bp)
        cols = ((x - self.ox) * z, (y - self.oy) * z, ap, bp, np.cos(ang), np.sin(ang))
        amp = (np.asarray(amp) * gain[..., None]).reshape(-1, np.shape(amp)[-1]).astype(f32)
        return (*(np.ascontiguousarray(c, f32).ravel() for c in cols), amp, np.ascontiguousarray(soft, f32).ravel(),
                np.ascontiguousarray(own, np.int32).ravel())

    def _nucleoli(self, amp) -> tuple:
        """Nucleoli, each at its own depth in the nucleus."""
        s, t = self.sheet, self.tab.astype(float)
        nu = s.nucleoli[self.ids]
        walk = s.nucl_walk[self.ids]
        u, v = (nu[..., 0] + 0.05 * walk[..., 0]) * t[:, NRX, None], (nu[..., 1] + 0.05 * walk[..., 1]) * t[:, NRY, None]
        x = t[:, NX, None] + u * t[:, NC, None] - v * t[:, NS, None]
        y = t[:, NY, None] + u * t[:, NS, None] + v * t[:, NC, None]
        off = np.abs(2.0 * np.clip(nu[..., 3] + 0.2 * walk[..., 2], -1.2, 1.2) - self.focus)
        wide = 1.0 + 0.22 * np.clip(off - 0.5, 0.0, 6.0)
        rad = nu[..., 2] * (t[:, NRX, None] / 0.40) * wide
        seen = (nu[..., 2] > 0.0) * (1.0 - smooth(t[:, COND, None] / 0.6)) / wide ** 2
        own = np.broadcast_to(np.arange(len(self.ids))[:, None], x.shape)
        return self._dots(x, y, rad, rad * nu[..., 4], np.arctan2(t[:, NS], t[:, NC])[:, None] + nu[..., 5],
                          seen[..., None] * np.asarray(amp), np.clip(0.30 * off, 0.0, 1.0), own)

    def _vesicles(self) -> tuple:
        """Vesicles and droplets: they wander through the cytoplasm at different depths."""
        s, t = self.sheet, self.tab.astype(float)
        g, w = s.vesicles[self.ids], s.ves_walk[self.ids]
        ang = g[..., 0] + 0.30 * w[..., 0]
        far = np.clip(g[..., 1] + 0.10 * w[..., 1], 0.02, 1.0)
        x, y = s.inside(self.ids, ang, far)
        x, y = x + t[:, MX, None] - t[:, X, None], y + t[:, MY, None] - t[:, Y, None]
        off = np.abs(2.2 * g[..., 4] + 0.5 * w[..., 2] - self.focus)
        wide = 1.0 + 0.30 * np.clip(off - 0.6, 0.0, 6.0)
        rad = g[..., 2] * wide
        dx, dy = x - t[:, NX, None], y - t[:, NY, None]
        a, b = dx * t[:, NC, None] + dy * t[:, NS, None], -dx * t[:, NS, None] + dy * t[:, NC, None]
        rn = np.hypot(a / t[:, NRX, None], b / t[:, NRY, None])
        amp = g[..., 3] * np.clip((rn - 0.92) * 5.0, 0.0, 1.0) / wide ** 2 * (1.0 - 0.6 * t[:, LIFT, None])
        bright = g[..., 5]
        cols = np.stack([VESICLE_OPD * amp * (1.0 + 0.8 * bright), 0.06 * amp, 0.55 * amp * bright], -1)
        own = np.broadcast_to(np.arange(len(self.ids))[:, None], x.shape)
        # Every third one is a mitochondrion: a short thread, mostly pointing away from the nucleus
        thread = (np.arange(N_VES) % 3 == 0) * (1.0 - bright)
        long, slim = rad * (1.0 + 1.3 * thread), rad * (0.55 + 0.45 * bright) * (1.0 - 0.25 * thread)
        turn = np.where(thread > 0.0, ang + 0.7 * w[..., 2], ang * 2.3 + w[..., 2])
        return self._dots(x, y, long, slim, turn, cols, np.clip(0.25 + 0.3 * off, 0.0, 1.0), own)


# ── Image formation ──────────────────────────────────────────────────────────

RING_AMPLITUDE = 0.55     # sqrt(transmission) of the phase ring
GLARE, GLARE_FROM = 1.7, 0.12     # stray light from strongly scattering objects
RING_LEAK = 0.10          # share of the background not affected by the local halo


def phase_contrast(opd: np.ndarray, absorb: np.ndarray, scatter: np.ndarray, scale: float, blur: float) -> np.ndarray:
    """Relative intensity behind a Zernike phase plate (empty field = 1).

    The ring covers a finite band around zero order, so it also treats light diffracted by
    coarse structures as background.  This gives the bright halo around thick edges and the
    shading-off inside broad objects, while a lamellipodium of 0.1 rad has next to none.
    Light scattered by round cells and debris bypasses the plate and fills their dark phase.
    """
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
