"""Optics of the crawling cells: phase contrast, DAPI and actin from one and the same state.

**Phase contrast is computed, not painted.**  Everything transparent in the sample adds to
one map of optical path (radians).  From it the transmitted wave ``exp(i * path)`` is
formed, split into the part that passes the phase ring (its surroundings, blurred) and the
part diffracted past it, and recombined with the ring's quarter-wave shift.  Halos, shade-off
of flat sheets, dark cell bodies and the brilliant look of rounded cells follow by themselves.

**Fluorescence** is drawn from the same outlines, nuclei, chromosomes, adhesions and
ruffles, so all channels show the same cell.

All drawing happens in viewport pixels plus a margin, at sub-pixel positions, so that a slow
movement never advances in pixel steps at any magnification.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.sims.cell import motility as mo
from virtual_microscope.sims.cell.motility import (
    B_BEND, B_I, B_J, B_S, B_W, F_S, F_X, F_Y, KSTEEP, S_AREA, S_CX, S_CY, S_FURROW,
    S_NR, S_NX, S_NY, S_PHASE, S_ROUND, S_TX, S_TY,
)
from virtual_microscope.sims.cell.population import (
    ANAPHASE, DYING, MIDBODY, R_AGE, R_BEND, R_CELL, R_KIND, R_PEER, R_S, R_X, R_Y, SPREADING, Population,
    edge_towards,
)

MARGIN = 24             # viewport px drawn around the image, so that halos enter smoothly
TILE_RES = 4            # texture samples per world px

# ── optical path (radians) ────────────────────────────────────────────
PATH_LAMELLA = 0.13     # thin sheet at an active edge
PATH_EDGE = 0.34        # steep flank of a quiet edge
PATH_BODY = 0.62        # cytoplasm piled up around the nucleus
PATH_ROUND = 0.92       # middle of a rounded cell, beyond which refraction takes over
PATH_RUFFLE = 0.30
RING_LEAK = 0.55        # amplitude transmitted by the phase ring
HALO_NEAR, HALO_FAR, HALO_MIX = 3.6, 15.0, 0.42      # px: how far the surround wave reaches
TONE_DARK, TONE_BRIGHT = 0.68, 0.92  # stray light lifts the blacks, the condenser softens the glare
CONTRAST = 0.80         # partial coherence of a real condenser


@njit(cache=True, nogil=True, inline="always")
def _tile(t, x, y):
    """Periodic bilinear lookup; ``x, y`` in world px."""
    n = t.shape[0]
    x, y = x * TILE_RES, y * TILE_RES
    fx, fy = math.floor(x), math.floor(y)
    ix, iy = int(fx) % n, int(fy) % n
    fx, fy = x - fx, y - fy
    jx, jy = (ix + 1) % n, (iy + 1) % n
    return (t[iy, ix] * (1 - fx) + t[iy, jx] * fx) * (1 - fy) + (t[jy, ix] * (1 - fx) + t[jy, jx] * fx) * fy


@njit(cache=True, nogil=True, inline="always")
def _step(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True)
def cell_fields(phi, rac, lam, occ, wide, x0, y0, beat, out):
    """Per grid point: signed distance to the outline, lamella weight, edge activity and
    how much the outline is hollowed out there (the mean of ``phi`` around the point).

    Where a neighbour is close, the thin rim of the cell reaches over or under it, here more
    and there less, so that two touching cells never share a line of even width.

    The distance comes from the profile of ``phi`` itself next to the edge (hence with
    sub-pixel accuracy) and from two sweeps further inside."""
    H, W = phi.shape
    OH, OW = occ.shape
    c1, c2 = math.cos(beat), math.sin(beat)
    for y in range(H):
        for x in range(W):
            p = phi[y, x]
            if p < 0.008:
                d = -3.9
            elif p > 0.95:
                d = 99.0
            else:
                d = math.log(p / (1.0 - p)) / KSTEEP
            out[y, x, 0] = d
            a, l = rac[y, x], lam[y, x]
            out[y, x, 2] = l * l / (l * l + 0.30)
            out[y, x, 3] = a * a / (a * a + 0.72)
    for y in range(2, H - 2):
        for x in range(2, W - 2):
            if -3.0 < out[y, x, 0] < 4.0:
                out[y, x, 1] = (phi[y - 2, x - 2] + phi[y - 2, x] + phi[y - 2, x + 2] + phi[y, x - 2] + phi[y, x]
                                + phi[y, x + 2] + phi[y + 2, x - 2] + phi[y + 2, x] + phi[y + 2, x + 2]) / 9.0
    for y in range(1, H):
        for x in range(1, W - 1):
            d = min(out[y, x, 0], out[y - 1, x, 0] + 1.0, out[y, x - 1, 0] + 1.0,
                    out[y - 1, x - 1, 0] + 1.414, out[y - 1, x + 1, 0] + 1.414)
            out[y, x, 0] = d
    for y in range(H - 2, -1, -1):
        for x in range(W - 2, 0, -1):
            d = min(out[y, x, 0], out[y + 1, x, 0] + 1.0, out[y, x + 1, 0] + 1.0,
                    out[y + 1, x + 1, 0] + 1.414, out[y + 1, x - 1, 0] + 1.414)
            out[y, x, 0] = d
    for y in range(H):
        wy = (y + y0) % OH
        for x in range(W):
            d = out[y, x, 0]
            if -3.5 < d < 3.0:
                other = occ[wy, (x + x0) % OW] - phi[y, x]
                if other > 0.03:
                    u, v = 1.8 * (x + x0), 1.8 * (y + y0)       # shorter waves than elsewhere
                    n = c1 * _tile(wide, u, v) + c2 * _tile(wide, v + 31.0, u)
                    reach = min(max(0.75 + 1.1 * n, -0.6), 2.6)
                    out[y, x, 0] = d + _step((other - 0.03) / 0.13) * _step((3.0 - d) / 3.0) * reach


@njit(cache=True, nogil=True)
def nuclear_radius(h, aspect, nr, out):
    """Radius of the nuclear outline in 64 directions of its own frame."""
    n = out.shape[0] - 1
    for k in range(n + 1):
        t = 2.0 * math.pi * k / n
        c, s = math.cos(t), math.sin(t)
        e = 1.0 / math.sqrt(c * c / aspect + s * s * aspect)
        m = 1.0
        for j in range(3):
            m += h[2 * j] * math.cos((j + 2) * t) + h[2 * j + 1] * math.sin((j + 2) * t)
        out[k] = nr * e * m


@njit(cache=True, nogil=True)
def compose(mode, img, scat, glare, F, fx0, fy0, vx0, vy0, scale, st, nuc, nrad, ncl, chroc, cond, nebd, ruf, arc,
            tiles, look, rc, flatten, tilt, amount):
    """Paint one cell into ``img``: optical path (mode 0), DAPI (1) or actin (2).

    A cell that bulges acts as a lens and sends light past the phase ring.  That part does not
    interfere; it goes to ``glare`` (0..1).  A cell that rounds up thickens from its edge
    inwards; one that spreads again (``flatten``) grows a flat rim around a shrinking dome.

    ``F`` holds the cell's fields already resampled to viewport px, its corner at viewport
    position ``(fx0, fy0)``; ``(vx0, vy0)`` is the world position of viewport px (0, 0)."""
    H, W = img.shape
    h, w = F.shape[:2]
    nx, ny, nr = st[S_NX], st[S_NY], st[S_NR]
    ca, sa = math.cos(nuc[0]), math.sin(nuc[0])
    rnd = st[S_ROUND]
    # round cells sit a little askew
    ta, tb = tilt * math.cos(6.28 * look[2]), tilt * math.sin(6.28 * look[2])
    ph = st[S_PHASE]
    # two texture layers take turns; each is at rest while it is visible
    c1, c2 = math.cos(ph), math.sin(ph)
    c3, c4 = math.cos(1.7 * ph + 1.0), math.sin(1.7 * ph + 1.0)
    e1, e2 = math.cos(2.3 * ph), math.sin(2.3 * ph)
    k1, k2 = 40.0 * look[2], 40.0 * look[3]
    fine, mid, wide = tiles[0], tiles[1], tiles[2]
    keep = 1.0 - nebd
    nk = nrad.shape[0] - 1
    rmax = 0.0
    for k in range(nk):
        rmax = max(rmax, nrad[k])
    inv = 1.0 / scale
    soft = max(0.5 * inv, 0.22)
    for y in range(max(0, -fy0), min(h, H - fy0)):
        wy = vy0 + (y + fy0) * inv
        for x in range(max(0, -fx0), min(w, W - fx0)):
            d = F[y, x, 0]
            if d < -2.6:
                continue
            wx = vx0 + (x + fx0) * inv
            lam, act = min(max(F[y, x, 1], 0.0), 1.0), min(max(F[y, x, 2], 0.0), 1.0)
            # the edge is never perfectly smooth, least of all where it advances
            if d < 7.0:
                rough = (0.22 + 0.38 * act) * (1.0 - 0.70 * rnd)
                d += rough * (e1 * _tile(mid, wx + k1, wy) + e2 * _tile(mid, wx, wy + k2))
                d += 0.16 * rough * (e2 * _tile(fine, wx, wy + k1) + e1 * _tile(fine, wx + k2, wy))
            if d <= -soft:
                continue
            cover = _step((d + soft) / (2.0 * soft))
            dx, dy = wx - nx, wy - ny
            gx, gy = dx + st[S_TX], dy + st[S_TY]
            r2 = dx * dx + dy * dy
            near = math.exp(-0.5 * r2 / (2.05 * nr) ** 2)
            dp = max(d, 0.0)

            # nucleus: distance inside its envelope (negative outside)
            dn = -9.0
            u = v = 0.0
            if r2 < (rmax + 2.0) ** 2 and keep > 0.0:
                u, v = dx * ca + dy * sa, -dx * sa + dy * ca
                t = (math.atan2(v, u) / (2.0 * math.pi)) % 1.0 * nk
                k = int(t)
                t -= k
                r = math.sqrt(r2)
                dn = nrad[k] * (1 - t) + nrad[min(k + 1, nk)] * t - r
            inside = _step((dn + soft) / (2.0 * soft)) * keep

            if mode == 0:
                flat = PATH_LAMELLA * (1.0 - math.exp(-(dp + 0.25) / 0.8))
                steep = PATH_EDGE * (1.0 - math.exp(-(dp + 0.1) / 2.6))
                path = lam * flat + (1.0 - lam) * steep
                path += PATH_BODY * near * (1.0 - math.exp(-dp / 4.5))
                tex = c1 * _tile(mid, gx + k1, gy + k2) + c2 * _tile(mid, gx + k2, gy + k1)
                gr = c3 * _tile(fine, gx + k2, gy + k1) + c4 * _tile(fine, gx + k1, gy + k2)
                w_ = 0.25 + 0.75 * near
                path += w_ * (1.0 - 0.8 * inside) * (0.075 * tex + 0.050 * gr) * min(dp / 2.0, 1.0) * (1.0 - 0.6 * lam)
                for k in range(ruf.shape[0]):
                    if ruf[k, 5] > 0.0:
                        path += PATH_RUFFLE * _ruffle(ruf[k], wx, wy, d, wide, k1)
                path *= 0.84 + 0.32 * look[1]       # some cells are simply thicker than others
                if rnd > 0.0:
                    q = min(dp / rc, 1.0)
                    cap = PATH_ROUND * math.sqrt(q * (2.0 - q))
                    if flatten:         # the new rim starts out as a very thin sheet
                        path *= 1.0 - 0.45 * math.sqrt(rnd)
                    path = path * (1.0 - rnd) + rnd * (cap + min(3.0 * q, 1.0) * (0.10 * tex + 0.12 * gr))
                    askew = ((wx - st[S_CX]) * ta + (wy - st[S_CY]) * tb) / rc
                    wave = _tile(wide, gx + k1, gy + k2)
                    lens = _step((q + 0.13 + 0.07 * wave + 0.08 * askew) / 0.36)
                    if flatten:
                        lens *= _step((q + 0.5 - 1.6 * (1.0 - rnd)) / 0.5) * rnd ** 0.7
                    else:
                        lens *= _step(2.0 * rnd - q + 0.10 * wave * (1.0 - rnd)) * rnd ** 0.7
                    lens *= 0.80 + 0.13 * askew + 0.07 * wave
                    glare[y + fy0, x + fx0] += amount * cover * min(max(lens, 0.0), 1.0)
                if inside > 0.0:
                    path -= 0.10 * inside * (1.0 - rnd)
                    path += 0.13 * keep * math.exp(-0.5 * (dn / max(0.45, 0.6 * inv)) ** 2) * (1.0 - 0.7 * rnd)
                    path += 0.035 * inside * _tile(fine, u + k1, v + k2)
                    for k in range(ncl.shape[0]):
                        if ncl[k, 4] > 0.0:
                            path += 0.42 * inside * _nucleolus(ncl[k], u, v, nr, soft)
                img[y + fy0, x + fx0] += path * cover * amount
                scat[y + fy0, x + fx0] += cover * amount * (0.05 + 0.25 * near * (1.0 - inside))
            elif mode == 1:
                val = 0.020 * cover * (0.4 + near)
                if inside > 0.0:
                    dome = min(1.0, 0.62 + 0.38 * _step(dn / (0.45 * nr)))
                    ro = c1 * 0.30
                    tx = 0.16 * _tile(fine, u + k1, v + k2) + 0.13 * _tile(mid, u + k2 + ro, v + k1)
                    tx *= 1.0 + 1.6 * cond
                    q = 1.0 + tx
                    for k in range(chroc.shape[0]):
                        ex, ey = u / nr - chroc[k, 0], v / nr - chroc[k, 1]
                        rr = max(chroc[k, 2], 0.45 * inv / nr)
                        g = (ex * ex + ey * ey) / (rr * rr)
                        if g < 9.0:
                            q += 0.62 * chroc[k, 3] * (chroc[k, 2] / rr) ** 2 * math.exp(-0.5 * g)
                    for k in range(ncl.shape[0]):
                        if ncl[k, 4] > 0.0:
                            q -= 0.55 * _nucleolus(ncl[k], u, v, nr, soft)
                    val += inside * dome * max(q, 0.1) * (1.0 - 0.75 * cond) * (0.62 + 0.45 * look[4])
                img[y + fy0, x + fx0] += val * amount
            else:
                mesh = e1 * _tile(fine, wx + k1, wy + k2) + e2 * _tile(fine, wx + k2, wy + k1)
                tex = c1 * _tile(mid, wx + k1, wy + k2) + c2 * _tile(mid, wx + k2, wy + k1)
                val = 0.070 * (1.0 - math.exp(-(dp + 0.3) / 1.0)) * (1.0 + 0.34 * tex + 0.16 * mesh)
                # thick cell body: haze from above the focal plane, shaded by the nucleus
                val += 0.125 * near * (1.0 - math.exp(-dp / 4.0)) * (1.0 - 0.62 * inside) * (1.0 + 0.16 * tex)
                front = act * (math.exp(-dp / 1.3) + 0.42 * math.exp(-dp / 4.5))
                val += 0.56 * front * max(1.0 + 0.24 * mesh + 0.42 * tex, 0.1)
                for k in range(arc.shape[0]):
                    if arc[k, 5] > 0.0:
                        val += 0.21 * _ruffle(arc[k], wx, wy, d, wide, k2) * max(1.0 + 0.4 * tex, 0.2)
                # cortical cables where the edge is slack and pulled in between adhesions
                if dp < 3.5:
                    hollow = _step((F[y, x, 3] - 0.5 - 0.17 * min(d, 2.4)) / 0.10)
                    cable = (0.10 + 0.50 * hollow) * max(0.8 + 0.35 * _tile(wide, wx + k2, wy), 0.15)
                    val += (1.0 - 0.8 * act) * (1.0 - 0.7 * rnd) * cable * math.exp(-0.5 * ((dp - 0.7) / 0.65) ** 2)
                for k in range(ruf.shape[0]):
                    if ruf[k, 5] > 0.0:
                        val += 0.42 * _ruffle(ruf[k], wx, wy, d, wide, k1) * (1.0 + 0.25 * mesh)
                if rnd > 0.0:
                    q = min(dp / rc, 1.0)
                    wave = _tile(wide, gx + k1, gy + k2)
                    ball = 0.24 + max(0.50 + 0.20 * wave, 0.1) * math.exp(-dp / 1.5) + 0.20 * math.sqrt(q * (2.0 - q))
                    val = val * (1.0 - rnd) + rnd * ball * (1.0 + 0.20 * tex + 0.12 * mesh)
                img[y + fy0, x + fx0] += val * cover * amount * (0.7 + 0.6 * look[5])


@njit(cache=True, nogil=True, inline="always")
def _ruffle(r, wx, wy, d, wide, k1):
    """Height of one membrane fold: a wobbly line parallel to the edge, moving inwards."""
    if d > 18.0:
        return 0.0
    g = ((wx - r[0]) ** 2 + (wy - r[1]) ** 2) / (r[6] * r[6] + (r[4] * r[2]) ** 2)
    if g > 7.0:
        return 0.0
    at = 0.4 + r[4] * r[2] * (1.0 - 0.35 * r[2] / max(r[3], 1e-6))
    e = d + 1.5 * _tile(wide, wx + k1, wy) - at
    e /= r[7]
    if e * e > 12.0:
        return 0.0
    life = r[2] / max(r[3], 1e-6)
    env = _step(life / 0.18) * _step((1.0 - life) / 0.55)
    return r[5] * env * math.exp(-0.5 * (e * e + g))


@njit(cache=True, nogil=True, inline="always")
def _nucleolus(n, u, v, nr, soft):
    """Irregular dense body; those above or below the focal plane look softer."""
    ex, ey = u - n[0] * nr, v - n[1] * nr
    r = n[2] * nr
    d2 = ex * ex + ey * ey
    if d2 > (2.0 * r + 2.0) ** 2:
        return 0.0
    t = math.atan2(ey, ex)
    lim = r * (1.0 + 0.20 * math.cos(2.0 * (t - n[5])) + 0.10 * math.cos(3.0 * t + 5.0 * n[5]))
    s = soft + 0.35 + 0.45 * abs(n[3])
    return n[4] * _step((lim - math.sqrt(d2) + s) / (2.0 * s)) / (1.0 + 0.4 * abs(n[3]))


@njit(cache=True, nogil=True)
def draw_line(img, x0, y0, x1, y1, sigma, amp, bend):
    """Add a soft, slightly bent line (viewport px).  ``amp`` is its peak brightness."""
    H, W = img.shape
    dx, dy = x1 - x0, y1 - y0
    length = math.sqrt(dx * dx + dy * dy)
    if length < 1e-3:
        return
    dx, dy = dx / length, dy / length
    pad = 3.0 * sigma + abs(bend) * length * 0.5 + 1.0
    xa, xb = max(0, int(min(x0, x1) - pad)), min(W, int(max(x0, x1) + pad) + 2)
    ya, yb = max(0, int(min(y0, y1) - pad)), min(H, int(max(y0, y1) + pad) + 2)
    k = 1.0 / (sigma * 1.4142)
    for y in range(ya, yb):
        # columns the line can reach in this row
        if abs(dy) > 0.05:
            xc = x0 + (y - y0) * dx / dy
            half = pad / abs(dy)
            a, b = max(xa, int(xc - half)), min(xb, int(xc + half) + 2)
        else:
            a, b = xa, xb
        for x in range(a, b):
            ex, ey = x - x0, y - y0
            s = ex * dx + ey * dy
            if s < -3.0 * sigma or s > length + 3.0 * sigma:
                continue
            t = min(max(s / length, 0.0), 1.0)
            q = (-ex * dy + ey * dx - bend * length * 2.0 * t * (1.0 - t)) * k
            q *= q
            if q > 6.0:
                continue
            ends = 0.5 * (math.tanh(1.2 * s * k) + math.tanh(1.2 * (length - s) * k))
            img[y, x] += amp * ends * math.exp(-q)


@njit(cache=True, nogil=True)
def draw_spot(img, x, y, sigma, amp):
    H, W = img.shape
    r = int(3.0 * sigma) + 1
    ix, iy = int(math.floor(x)), int(math.floor(y))
    k = 0.5 / (sigma * sigma)
    for j in range(max(0, iy - r), min(H, iy + r + 2)):
        for i in range(max(0, ix - r), min(W, ix + r + 2)):
            d2 = (i - x) ** 2 + (j - y) ** 2
            img[j, i] += amp * math.exp(-k * d2)


@njit(cache=True, nogil=True)
def draw_organelles(img, scat, gran, mito, mamp, ramp, vx0, vy0, sx, sy, scale, psf, blur, amount):
    """Vesicles and mitochondria as small bumps of optical path."""
    for k in range(gran.shape[0]):
        x, y = (gran[k, 0] + sx - vx0) * scale, (gran[k, 1] + sy - vy0) * scale
        a = gran[k, 4]
        if a < 0.0:
            a = -a * ramp
        r = gran[k, 3] * scale
        s = math.sqrt(r * r + psf * psf + (blur * gran[k, 2]) ** 2)
        a *= amount * r * r / (s * s)
        draw_spot(img, x, y, s, a)
        if scat.shape[0] > 1:
            draw_spot(scat, x, y, s, 0.8 * a)
    r = 0.30 * scale
    s = math.sqrt(r * r + psf * psf)
    for k in range(mito.shape[0]):
        a = mamp[k]
        if a < 0.0:
            a = -a * ramp
        a *= 0.21 * amount * r / s
        for b in range(mito.shape[1] - 1):
            draw_line(img, (mito[k, b, 0] + sx - vx0) * scale, (mito[k, b, 1] + sy - vy0) * scale,
                      (mito[k, b + 1, 0] + sx - vx0) * scale, (mito[k, b + 1, 1] + sy - vy0) * scale, s, a, 0.0)


@njit(cache=True, nogil=True)
def draw_fibres(img, sf, fa, phi, org, nx, ny, nr, vx0, vy0, scale, sigma, amp):
    """Contractile actin: bundles between two adhesions on the glass, and short dorsal
    fibres that rise from an adhesion under the front towards the arcs."""
    P = phi.shape[0]
    thin = 0.24 * scale / sigma
    for k in range(fa.shape[0]):
        if fa[k, F_S] < 0.15:
            continue
        x, y = fa[k, F_X], fa[k, F_Y]
        ix, iy = min(max(int(round(x - org[0])), 0), P - 1), min(max(int(round(y - org[1])), 0), P - 1)
        s = amp * fa[k, F_S] * _step((phi[iy, ix] - 0.4) / 0.5)
        if s < 0.004:
            continue
        dx, dy = nx - x, ny - y
        r = math.sqrt(dx * dx + dy * dy) + 1e-6
        dx, dy = dx / r, dy / r
        px, py = (x - vx0) * scale, (y - vy0) * scale
        # the adhesion plaque itself: a short dash pointing along the pull
        draw_line(img, px, py, px + 1.9 * dx * scale, py + 1.9 * dy * scale, 1.25 * sigma, 1.15 * s * thin, 0.0)
        far = _step((r / nr - 1.5) / 0.8)
        if far > 0.0:
            own = 0.5 + 0.5 * math.sin(2.7 * x + 1.9 * y)       # fixed by where it sits
            l = (3.5 + 5.0 * own) * min(fa[k, F_S], 1.0)
            for j in range(3):          # tapers off as it rises out of focus
                draw_line(img, px, py, px + l * (j + 1) / 3 * dx * scale, py + l * (j + 1) / 3 * dy * scale, sigma,
                          0.20 * s * far * (0.4 + own) * thin, 0.05 * (own - 0.5))
    for k in range(sf.shape[0]):
        if sf[k, B_S] <= 0.0:
            continue
        a, b = int(sf[k, B_I]), int(sf[k, B_J])
        xa, ya, xb, yb = fa[a, F_X], fa[a, F_Y], fa[b, F_X], fa[b, F_Y]
        # nothing where the cell body does not cover the line (concave outlines)
        low = 1.0
        for j in range(1, 10):
            t = 0.1 * j
            ix = min(max(int(round(xa + t * (xb - xa) - org[0])), 0), P - 1)
            iy = min(max(int(round(ya + t * (yb - ya) - org[1])), 0), P - 1)
            low = min(low, phi[iy, ix])
        s = amp * sf[k, B_S] * sf[k, B_W] * min(max((low - 0.3) / 0.6, 0.0), 1.0) * thin
        if s < 0.003:
            continue
        length = math.sqrt((xb - xa) ** 2 + (yb - ya) ** 2)
        ux, uy = -(yb - ya) / length, (xb - xa) / length
        bend = sf[k, B_BEND]
        for f in range(6):
            # filaments with fixed offsets derived from the bundle's own numbers: they join, part
            # and end at different places along the bundle
            g = math.sin(889.7 * bend + 2.4 * f)
            q = math.sin(311.7 * sf[k, B_W] + 1.7 * f)
            o1, o2 = 1.7 * g, 1.7 * q
            side = 1.0 if f > 0 else 0.0
            cut1, cut2 = side * 0.20 * (1.0 + q), side * 0.20 * (1.0 + g)
            x0, y0 = xa + cut1 * (xb - xa) + side * o1 * ux, ya + cut1 * (yb - ya) + side * o1 * uy
            x1, y1 = xb - cut2 * (xb - xa) + side * o2 * ux, yb - cut2 * (yb - ya) + side * o2 * uy
            draw_line(img, (x0 - vx0) * scale, (y0 - vy0) * scale, (x1 - vx0) * scale, (y1 - vy0) * scale, sigma,
                      s * (0.75 if f == 0 else 0.42 + 0.30 * g * q), bend + 0.05 * g)


@njit(cache=True, nogil=True)
def draw_chromosomes(img, chrom, cx, cy, scale, psf, amp):
    r = 0.52 * scale
    s = math.sqrt(r * r + psf * psf)
    for k in range(chrom.shape[0]):
        a = amp * chrom[k, 4] * r / s
        if a <= 0.0:
            continue
        x, y = cx + chrom[k, 0] * scale, cy + chrom[k, 1] * scale
        l = 0.5 * chrom[k, 3] * scale
        c, t = math.cos(chrom[k, 2]) * l, math.sin(chrom[k, 2]) * l
        draw_line(img, x - c, y - t, x + c, y + t, s, a, 0.0)


@njit(cache=True, nogil=True)
def split_wave(path, c, s):
    for y in range(path.shape[0]):
        for x in range(path.shape[1]):
            p = path[y, x]
            if -1e-5 < p < 1e-5:
                c[y, x], s[y, x] = 1.0, 0.0
            else:
                c[y, x], s[y, x] = math.cos(p), math.sin(p)


@njit(cache=True, nogil=True)
def interfere(path, c, s, c1, s1, c2, s2, glare, halo, out):
    """Intensity behind a positive phase ring, relative to the empty field."""
    a, m = RING_LEAK, HALO_MIX
    lit = halo.shape[0] > 1
    for y in range(c.shape[0]):
        for x in range(c.shape[1]):
            cb = m * c1[y, x] + (1.0 - m) * c2[y, x]
            sb = m * s1[y, x] + (1.0 - m) * s2[y, x]
            re = a * sb + CONTRAST * (c[y, x] - cb)
            im = -a * cb + CONTRAST * (s[y, x] - sb)
            i = (re * re + im * im) / (a * a) - 1.0
            t = TONE_DARK if i < 0.0 else TONE_BRIGHT
            v = 1.0 + t * math.tanh(i / t)
            if lit:
                g = min(glare[y, x], 1.0)
                # denser things inside a bright cell (granules, chromosomes) look darker, its thinner flank brighter
                v += g * (max(1.60 - 0.80 * (path[y, x] - 0.95), 0.7) - v)
                v += 0.62 * halo[y, x] * (1.0 - 0.8 * g)      # light thrown out around the cell
            out[y, x] = v


def _blur_small(img: np.ndarray, sigma: float) -> np.ndarray:
    """Wide Gaussian blur at reduced resolution (much cheaper, visually identical)."""
    f = 1
    while sigma / (2 * f) >= 1.3 and f < 16:
        f *= 2
    if f == 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape
    small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


class View:
    """Which part of the world the camera sees, at which scale."""

    __slots__ = ("x0", "y0", "scale", "W", "H")

    def __init__(self, x0: float, y0: float, scale: float, W: int, H: int):
        # world position of the centre of px (0, 0) of the padded image
        self.scale = float(scale)
        self.x0 = x0 + (0.5 / scale - 0.5) - MARGIN / scale
        self.y0 = y0 + (0.5 / scale - 0.5) - MARGIN / scale
        self.W, self.H = W + 2 * MARGIN, H + 2 * MARGIN

    def key(self):
        return round(self.x0, 4), round(self.y0, 4), self.scale, self.W, self.H


class CellRenderer:
    """Draws a :class:`Population` (and the dirt around it) into viewport images."""

    def __init__(self, pop: Population, dirt, seed: int):
        self.pop, self.dirt = pop, dirt
        n = 128 * TILE_RES
        k = pop.base / 20.0
        self.tiles = np.stack([
            mo.cloud_tile(n, 1.0 * TILE_RES, 4.0 * TILE_RES, 0.8, 21),           # grain
            mo.cloud_tile(n, 1.8 * TILE_RES, 18.0 * TILE_RES * k, 1.35, 22),     # cloudy cytoplasm
            mo.smooth_tiles(n, (11.0 * TILE_RES * k,), 23)[0],                   # gentle waves
        ])
        self.none = np.zeros((1, 1), np.float32)
        # residue of medium and protein on the glass
        self.film = mo.cloud_tile(1024, 2.2, 40.0, 0.9, seed + 31)

    # ── geometry ──────────────────────────────────────────────────────

    def _visible(self, view: View):
        """Cells (with their periodic images) that reach into the view."""
        p = self.pop
        w, h = view.W / view.scale, view.H / view.scale
        for i in np.flatnonzero(p.alive):
            x0, x1, y0, y1 = p.box[i]
            fx, fy = p.float[i]
            pad = 6.0 + p.lift[i]
            ax, bx = x0 + p.org[i, 0] + fx - pad, x1 + p.org[i, 0] + fx + pad
            ay, by = y0 + p.org[i, 1] + fy - pad, y1 + p.org[i, 1] + fy + pad
            for sx in range(math.ceil((view.x0 - bx) / p.W), math.floor((view.x0 + w - ax) / p.W) + 1):
                for sy in range(math.ceil((view.y0 - by) / p.H), math.floor((view.y0 + h - ay) / p.H) + 1):
                    yield int(i), sx * p.W + fx, sy * p.H + fy

    def _fields(self, i: int, sx: float, sy: float, view: View):
        """Fields of cell ``i`` on viewport px: array and its corner."""
        p, s = self.pop, view.scale
        P = p.P
        x0, x1, y0, y1 = p.box[i]
        x0, x1 = max(0, x0 - 4), min(P, x1 + 4)
        y0, y1 = max(0, y0 - 4), min(P, y1 + 4)
        f = np.empty((y1 - y0, x1 - x0, 4), np.float32)
        f[:, :, 1] = 0.0
        cell_fields(p.phi[i, y0:y1, x0:x1], p.rac[i, y0:y1, x0:x1], p.lam[i, y0:y1, x0:x1],
                    p.occ if p.weight[i] >= 1.0 else self.none, self.tiles[2], x0 + p.org[i, 0], y0 + p.org[i, 1],
                    p.st[i, S_PHASE], f)
        hollow = cv2.blur(f[:, :, 1], (3, 3))
        f[:, :, 0] = cv2.blur(f[:, :, 0], (3, 3))
        f[:, :, 1:3] = f[:, :, 2:4]
        f[:, :, 3] = hollow
        # corner of the patch in viewport px
        ox = (x0 + p.org[i, 0] + sx - view.x0) * s
        oy = (y0 + p.org[i, 1] + sy - view.y0) * s
        # only what lies inside the view
        ax, ay = max(0, math.floor(ox)), max(0, math.floor(oy))
        bx = min(view.W, math.ceil(ox + (x1 - x0) * s))
        by = min(view.H, math.ceil(oy + (y1 - y0) * s))
        if bx <= ax or by <= ay:
            return None, 0, 0
        m = np.array([[1.0 / s, 0.0, (ax - ox) / s], [0.0, 1.0 / s, (ay - oy) / s]])
        g = cv2.warpAffine(f, m, (bx - ax, by - ay), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
        return g, ax, ay

    def _paint(self, mode: int, img: np.ndarray, scat: np.ndarray, glare: np.ndarray, i: int, sx: float, sy: float,
               view: View, amount: float = 1.0) -> None:
        p = self.pop
        F, ax, ay = self._fields(i, sx, sy, view)
        if F is None:
            return
        rad = np.empty(65)
        nuclear_radius(p.nuc_h[i], p.nuc[i, 1], p.st[i, S_NR], rad)
        compose(mode, img, scat, glare, F, ax, ay, view.x0 - sx, view.y0 - sy, view.scale, p.st[i], p.nuc[i], rad,
                p.nucleoli[i], p.chroc[i], float(p.cond[i]), float(p.nebd[i]), p.ruffle[i], p.arc[i],
                self.tiles, p.look[i], *self._ball(i), amount)

    def _ball(self, i: int) -> tuple[float, bool, float]:
        """Radius over which a round cell curves, whether it is flattening, and how askew it sits (0..1).

        While the furrow cuts in, one ball gradually becomes two smaller ones, so nothing
        changes at the moment they separate."""
        p, st = self.pop, self.pop.st[i]
        r = math.sqrt(max(st[S_AREA], 1.0) / math.pi)
        if p.mode[i] == ANAPHASE:
            g = min(st[S_FURROW], 1.0)
            return r * (1.0 - 0.293 * g), False, 1.0 - g
        if p.mode[i] == SPREADING:
            return r, True, min(p.clock[i] / 5.0, 1.0)
        return r, False, 1.0

    def _tethers(self, img, view: View, amp: float, dot: float, psf: float) -> None:
        """Retraction fibres and midbodies."""
        p, s = self.pop, view.scale
        sig = math.hypot(0.24 * s, psf)
        amp *= 0.24 * s / sig
        for k in np.flatnonzero(p.tether[:, R_S] > 0.0):
            t = p.tether[k]
            i = int(t[R_CELL])
            if t[R_KIND] == MIDBODY:
                j = int(t[R_PEER])
                a, b = p.st[i, [S_CX, S_CY]], p.st[j, [S_CX, S_CY]]
                xa, ya, _ = edge_towards(p.phi, p.org, i, b[0], b[1], a[0], a[1])
                xb, yb, _ = edge_towards(p.phi, p.org, j, a[0], a[1], b[0], b[1])
                width, strength = 1.9, 1.5
            else:
                xa, ya = t[R_X], t[R_Y]
                xb, yb, length = edge_towards(p.phi, p.org, i, xa, ya, p.st[i, S_NX], p.st[i, S_NY])
                if length <= 0.2:
                    continue
                width, strength = 1.0, min(length / 3.0, 1.0)
            for sx, sy in self._images(xa, ya, view):
                u = [(xa + sx - view.x0) * s, (ya + sy - view.y0) * s, (xb + sx - view.x0) * s, (yb + sy - view.y0) * s]
                draw_line(img, *u, sig * width, amp * strength * t[R_S], t[R_BEND])
                if t[R_KIND] == MIDBODY:
                    # the dense knot in the middle condenses while the bridge thins out
                    knot = min(t[R_AGE] / 3.0, 1.0)
                    draw_spot(img, 0.5 * (u[0] + u[2]), 0.5 * (u[1] + u[3]), max(1.0 * s, psf),
                              2.0 * amp * t[R_S] * knot * knot * (3.0 - 2.0 * knot))
                else:
                    draw_spot(img, u[0], u[1], math.hypot(0.4 * s, psf), dot * t[R_S] * strength)

    def _film(self, path: np.ndarray, view: View) -> None:
        """Faint unevenness of the coated glass; it travels with the stage."""
        n = len(self.film)
        s = view.scale
        w, h = math.ceil(view.W / s) + 3, math.ceil(view.H / s) + 3
        ix, iy = math.floor(view.x0), math.floor(view.y0)
        part = self.film[np.ix_(np.arange(iy, iy + h) % n, np.arange(ix, ix + w) % n)]
        m = np.array([[1.0 / s, 0.0, view.x0 - ix], [0.0, 1.0 / s, view.y0 - iy]])
        path += 0.0075 * cv2.warpAffine(part, m, (view.W, view.H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _trail(self, img: np.ndarray, view: View, amp: float) -> None:
        s = view.scale
        for x, y, a, r in self.pop.trail:
            if a < 0.03:
                continue
            for sx, sy in self._images(x, y, view, 2.0):
                sig = math.hypot(r * s, 0.35)
                draw_spot(img, (x + sx - view.x0) * s, (y + sy - view.y0) * s, sig, amp * a * (r * s / sig) ** 2)

    def _images(self, x: float, y: float, view: View, pad: float = 45.0):
        p = self.pop
        w, h = view.W / view.scale, view.H / view.scale
        for sx in range(math.ceil((view.x0 - pad - x) / p.W), math.floor((view.x0 + w + pad - x) / p.W) + 1):
            for sy in range(math.ceil((view.y0 - pad - y) / p.H), math.floor((view.y0 + h + pad - y) / p.H) + 1):
                yield sx * p.W, sy * p.H

    @staticmethod
    def psf(scale: float) -> float:
        """Diffraction blur (sigma, viewport px) of the usual objective at this scale."""
        return {1.0: 0.55, 2.0: 0.75, 4.0: 1.05, 8.0: 1.35}.get(round(scale, 3), 0.55 * scale ** 0.45)

    def label_images(self, view: View, cells) -> tuple[np.ndarray, np.ndarray]:
        """Ground truth on the image grid: cell and nucleus labels (values are cell ids)."""
        p = self.pop
        labels = np.zeros((view.H, view.W), np.int32)
        nuclei = np.zeros_like(labels)
        depth = np.zeros((view.H, view.W), np.float32)
        yy, xx = np.mgrid[:view.H, :view.W]
        wanted = set(int(k) for k in cells)
        for i, sx, sy in self._visible(view):
            if i not in wanted:
                continue
            F, ax, ay = self._fields(i, sx, sy, view)
            if F is None:
                continue
            box = np.s_[ay:ay + F.shape[0], ax:ax + F.shape[1]]
            mine = F[:, :, 0] > np.maximum(depth[box], 0.0)
            labels[box][mine] = p.born[i]
            depth[box][mine] = F[:, :, 0][mine]
            rad = np.empty(65)
            nuclear_radius(p.nuc_h[i], p.nuc[i, 1], p.st[i, S_NR], rad)
            dx = view.x0 + xx[box] / view.scale - p.st[i, S_NX] - sx
            dy = view.y0 + yy[box] / view.scale - p.st[i, S_NY] - sy
            t = (np.arctan2(dy, dx) - p.nuc[i, 0]) % (2 * math.pi)
            r = np.interp(t, np.linspace(0, 2 * math.pi, 65), rad)
            nuclei[box][np.hypot(dx, dy) < r] = p.born[i]
        m = MARGIN
        return labels[m:-m, m:-m], nuclei[m:-m, m:-m]

    # ── transmitted light ─────────────────────────────────────────────

    def optical_path(self, view: View, blur_per_um: float = 0.0, defocus: float = 0.0):
        """Optical path (rad), scatter and refractive glare of everything in the light path."""
        p, s = self.pop, view.scale
        path = np.zeros((view.H, view.W), np.float32)
        scat, glare = np.zeros_like(path), np.zeros_like(path)
        psf = self.psf(s)
        cells = list(self._visible(view))
        self._film(path, view)
        self.dirt.draw_settled(path, scat, view)
        self._trail(path, view, 0.34)
        lifted = []
        for i, sx, sy in cells:
            if p.lift[i] > 0.0:
                lifted.append((i, sx, sy))
                continue
            self._paint(0, path, scat, glare, i, sx, sy, view)
            draw_organelles(path, scat, p.gran[i], p.mito[i], p.mamp[i], float(p.ramp[i]), view.x0, view.y0,
                            sx, sy, s, 0.6 * psf, 0.22 * s ** 0.7, 1.0 - 0.45 * p.st[i, S_ROUND])
            if p.cond[i] > 0.0:
                self._chromosomes(path, i, sx, sy, view, 0.52 * p.cond[i], 0.6 * psf)
        self._tethers(path, view, 0.34, 0.16, 0.6 * psf)
        layers = [(path, glare, defocus)]
        for i, sx, sy in lifted:
            a = np.zeros_like(path)
            g = np.zeros_like(path)
            self._paint(0, a, scat, g, i, sx, sy, view, p.fade[i])
            draw_organelles(a, self.none, p.gran[i], p.mito[i], p.mamp[i], 1.0, view.x0, view.y0, sx, sy, s, psf, 0.2,
                            p.fade[i])
            layers.append((a, g, defocus - p.lift[i]))
        out, shine = np.zeros_like(path), np.zeros_like(path)
        for a, g, dz in layers:
            sig = math.hypot(psf, self._defocus(dz, blur_per_um))
            blur = _blur_small if sig >= 2.6 else (lambda im, sd: cv2.GaussianBlur(im, (0, 0), sd))
            out += blur(a, sig)
            if g.any():
                # out of focus the bright spot shrinks into a dark blob
                shine += blur(g, sig) * (1.0 - 0.6 * min(abs(dz) / 45.0, 1.0))
        self.dirt.draw_floating(out, view, blur_per_um, defocus)
        return out, scat, shine

    @staticmethod
    def _defocus(dz: float, blur_per_um: float) -> float:
        return min(max(abs(dz), 0.0) * blur_per_um, 40.0)

    def phase(self, view: View, blur_per_um: float, defocus: float) -> np.ndarray:
        """Phase-contrast intensity relative to the empty field."""
        path, _, glare = self.optical_path(view, blur_per_um, defocus)
        s = view.scale
        c, q = np.empty_like(path), np.empty_like(path)
        split_wave(path, c, q)
        near, far = HALO_NEAR * s, HALO_FAR * s
        out = np.empty_like(path)
        halo = self.none
        if glare.any():
            halo = 0.6 * _blur_small(glare, 1.5 * s) + 0.4 * _blur_small(glare, 5.0 * s)
        interfere(path, c, q, _blur_small(c, near), _blur_small(q, near), _blur_small(c, far), _blur_small(q, far),
                  glare, halo, out)
        return out[MARGIN:-MARGIN, MARGIN:-MARGIN]

    # ── fluorescence ──────────────────────────────────────────────────

    def _chromosomes(self, img, i, sx, sy, view: View, amp, psf) -> None:
        p, s = self.pop, view.scale
        # they start in the nucleus; as its envelope dissolves they are handed over to the spindle,
        # which sits in the middle of the cell; daughters carry them in their new nuclei
        g = 0.0 if p.mode[i] == SPREADING else p.nebd[i]
        x = p.st[i, S_NX] + g * (p.st[i, S_CX] - p.st[i, S_NX])
        y = p.st[i, S_NY] + g * (p.st[i, S_CY] - p.st[i, S_NY])
        draw_chromosomes(img, p.chrom[i], (x + sx - view.x0) * s, (y + sy - view.y0) * s, s, psf, amp)

    def dapi(self, view: View, blur_per_um: float, defocus: float) -> np.ndarray:
        p, s = self.pop, view.scale
        img = np.zeros((view.H, view.W), np.float32)
        psf = self.psf(s)
        extra = None
        self.dirt.draw_glow(img, view, 0.22, 1)
        for i, sx, sy in self._visible(view):
            target = np.zeros_like(img) if p.lift[i] > 0.0 else img
            # shrinking (pyknotic) nuclei get denser
            bright = p.fade[i] * (p.nuc_r[i] / max(p.st[i, S_NR], 1e-6)) ** 1.5 if p.mode[i] >= DYING else 1.0
            self._paint(1, target, self.none, self.none, i, sx, sy, view, bright)
            if p.cond[i] > 0.0:
                self._chromosomes(target, i, sx, sy, view, 1.35 * p.cond[i], 0.7 * psf)
            if target is not img:
                target = _blur_small(target, math.hypot(psf, self._defocus(defocus - p.lift[i], blur_per_um)) + 0.01)
                extra = target if extra is None else extra + target
        return self._widefield(img, extra, psf, blur_per_um, defocus, s, 0.12)

    def actin(self, view: View, blur_per_um: float, defocus: float) -> np.ndarray:
        p, s = self.pop, view.scale
        img = np.zeros((view.H, view.W), np.float32)
        psf = self.psf(s)
        extra = None
        self.dirt.draw_glow(img, view, 0.35, 2)
        self._trail(img, view, 0.16)
        for i, sx, sy in self._visible(view):
            if p.lift[i] > 0.0:
                a = np.zeros_like(img)
                self._paint(2, a, self.none, self.none, i, sx, sy, view, p.fade[i])
                a = _blur_small(a, math.hypot(psf, self._defocus(defocus - p.lift[i], blur_per_um)) + 0.01)
                extra = a if extra is None else extra + a
                continue
            self._paint(2, img, self.none, self.none, i, sx, sy, view)
            draw_fibres(img, p.sf[i], p.fa[i], p.phi[i], p.org[i], p.st[i, S_NX], p.st[i, S_NY],
                        p.st[i, S_NR], view.x0 - sx, view.y0 - sy, s, math.hypot(0.24 * s, 0.7 * psf),
                        0.40 * (1.0 - p.st[i, S_ROUND]))
        self._tethers(img, view, 0.30, 0.16, 0.7 * psf)
        return self._widefield(img, extra, psf, blur_per_um, defocus, s, 0.16)

    def _widefield(self, img, extra, psf, blur_per_um, defocus, s, haze) -> np.ndarray:
        """Diffraction blur plus the out-of-focus glow of a widefield microscope."""
        sig = math.hypot(psf, self._defocus(defocus, blur_per_um))
        sharp = cv2.GaussianBlur(img, (0, 0), sig) if sig < 2.6 else _blur_small(img, sig)
        out = (1.0 - haze) * sharp + haze * _blur_small(img, max(5.0 * s, sig))
        if extra is not None:
            out += extra
        return out[MARGIN:-MARGIN, MARGIN:-MARGIN]
