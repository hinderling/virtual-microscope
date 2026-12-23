"""Projects cells into thin horizontal sheets of the specimen.

A cell is a round rod around a bent axis. For every image sample the nearest point of
the axis is found; the chord through the rod there is the thickness of glassy cytoplasm
(phase contrast) or the amount of dye (fluorescence) that the light meets. Septum, poles
and tilt come out of the geometry. Everything inside a cell is placed in body
coordinates, so it travels, turns and bends with the cell while its granules churn.
"""

from __future__ import annotations

import numpy as np
from numba import njit

FINE = 3                    # sub-segments per chain segment
LOBES = 8                   # nucleoid lobes that can be told apart in a filament

# Columns of the per-cell table
(G_RADIUS, G_AXIS, G_PINCH, G_LEVEL, G_TEX_SHIFT, G_TEX_PHASE, G_WOBBLE,
 G_DNA, G_LOBE_LEN, G_LOBE_WID, G_ROUGH, G_INC_U, G_INC_V, G_INC_R, G_INC_AMP, G_MOTTLE) = range(16)
N_COLUMNS = 16

PHASE, CYTOPLASM, DNA = 0, 1, 2


@njit(cache=True, nogil=True, inline="always")
def _tile(tile, u, v):
    """Bilinear sample of a square periodic tile whose side is a power of two."""
    n = tile.shape[0] - 1
    iu = int(np.floor(u))
    iv = int(np.floor(v))
    fu = u - iu
    fv = v - iv
    a = tile[iv & n, iu & n] * (1.0 - fu) + tile[iv & n, (iu + 1) & n] * fu
    b = tile[(iv + 1) & n, iu & n] * (1.0 - fu) + tile[(iv + 1) & n, (iu + 1) & n] * fu
    return a * (1.0 - fv) + b * fv


@njit(cache=True, nogil=True)
def smooth_axes(P, out):
    """Catmull-Rom curve through every chain; columns x, y, z, length along the axis."""
    K = P.shape[1]
    for i in range(P.shape[0]):
        s = 0.0
        q = 0
        for m in range(K - 1):
            a = max(m - 1, 0)
            b = min(m + 2, K - 1)
            for r in range(FINE if m < K - 2 else FINE + 1):
                f = r / FINE
                for d in range(3):
                    p0, p1, p2, p3 = P[i, a, d], P[i, m, d], P[i, m + 1, d], P[i, b, d]
                    if a == m:
                        p0 = 2.0 * p1 - p2
                    if b == m + 1:
                        p3 = 2.0 * p2 - p1
                    out[i, q, d] = p1 + 0.5 * f * (
                        p2 - p0 + f * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
                                       + f * (3.0 * (p1 - p2) + p3 - p0)))
                if q > 0:
                    dx = out[i, q, 0] - out[i, q - 1, 0]
                    dy = out[i, q, 1] - out[i, q - 1, 1]
                    dz = out[i, q, 2] - out[i, q - 1, 2]
                    s += np.sqrt(dx * dx + dy * dy + dz * dz)
                out[i, q, 3] = s
                q += 1


@njit(cache=True, nogil=True, inline="always")
def _sheet(z, heights):
    """Lower sheet and share of the upper one for height ``z``."""
    n = heights.shape[0]
    if z <= heights[0]:
        return 0, 0.0
    if z >= heights[n - 1]:
        return n - 2, 1.0
    j = 0
    while z > heights[j + 1]:
        j += 1
    return j, (z - heights[j]) / (heights[j + 1] - heights[j])


@njit(cache=True, nogil=True)
def used_sheets(axes, vis_level, heights, used):
    for i in range(axes.shape[0]):
        if vis_level[i] <= 0.0:
            continue
        for q in range(axes.shape[1]):
            j, f = _sheet(axes[i, q, 2], heights)
            if f < 1.0:
                used[j] = 1
            if f > 0.0:
                used[j + 1] = 1


@njit(cache=True, nogil=True, fastmath=True)
def paint(sheets, slot, heights, axes, geom, lobes, ox, oy, scale, ss, what, tile_a, tile_b, tile_per_um):
    """Add all cells to ``sheets``. ``slot[j]`` is the array index of sheet height ``j``.

    ``ox, oy`` is the world position of the corner of the image, ``ss`` the number of
    samples per pixel and direction: small images of cells must not shimmer when the
    cells move by a fraction of a pixel.
    """
    H, W = sheets.shape[1], sheets.shape[2]
    fine = scale * ss
    share = 1.0 / (ss * ss)
    M = axes.shape[1]
    big = 0
    for c in range(axes.shape[0]):
        big = max(big, int((axes[c, :, 0].max() - axes[c, :, 0].min() + 3.5) * fine) + 4)
        big = max(big, int((axes[c, :, 1].max() - axes[c, :, 1].min() + 3.5) * fine) + 4)
    if axes.shape[0] == 0:
        return
    dist = np.empty((big, big), np.float32)
    pos = np.empty((big, big), np.float32)
    side = np.empty((big, big), np.float32)
    height = np.empty((big, big), np.float32)
    for c in range(axes.shape[0]):
        r0 = geom[c, G_RADIUS]
        level = geom[c, G_LEVEL]
        axis = geom[c, G_AXIS]
        if level <= 0.0 and what != DNA:
            continue
        rm = r0 * 1.06 + 0.3 / fine
        x0 = int(np.floor((axes[c, :, 0].min() - rm - ox) * fine))
        x1 = int(np.ceil((axes[c, :, 0].max() + rm - ox) * fine)) + 1
        y0 = int(np.floor((axes[c, :, 1].min() - rm - oy) * fine))
        y1 = int(np.ceil((axes[c, :, 1].max() + rm - oy) * fine)) + 1
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W * ss), min(y1, H * ss)
        nx, ny = x1 - x0, y1 - y0
        if nx <= 0 or ny <= 0:
            continue
        for y in range(ny):
            for x in range(nx):
                dist[y, x] = 1e9
        # nearest axis point, one sub-segment at a time around itself
        for m in range(M - 1):
            ax = (axes[c, m, 0] - ox) * fine - x0 - 0.5
            ay = (axes[c, m, 1] - oy) * fine - y0 - 0.5
            bx = (axes[c, m + 1, 0] - ox) * fine - x0 - 0.5
            by = (axes[c, m + 1, 1] - oy) * fine - y0 - 0.5
            ex, ey = bx - ax, by - ay
            e2 = ex * ex + ey * ey + 1e-12
            en = np.sqrt(e2)
            s0 = axes[c, m, 3]
            ds = axes[c, m + 1, 3] - s0
            z0 = axes[c, m, 2]
            dz = axes[c, m + 1, 2] - z0
            w = rm * fine
            for y in range(max(int(min(ay, by) - w), 0), min(int(max(ay, by) + w) + 2, ny)):
                for x in range(max(int(min(ax, bx) - w), 0), min(int(max(ax, bx) + w) + 2, nx)):
                    px, py = x - ax, y - ay
                    along = (px * ex + py * ey) / e2
                    t = min(max(along, 0.0), 1.0)
                    qx, qy = px - t * ex, py - t * ey
                    d2 = qx * qx + qy * qy
                    if d2 < dist[y, x]:
                        dist[y, x] = d2
                        # In the round poles the position runs on beyond the axis; held at its
                        # end, whatever lies there would be drawn out into streaks
                        pole = (m == 0 and along < 0.0) or (m == M - 2 and along > 1.0)
                        pos[y, x] = s0 + (along if pole else t) * ds
                        side[y, x] = (ex * py - ey * px) / en
                        height[y, x] = z0 + t * dz
        mid = 0.5 * axis
        pinch = geom[c, G_PINCH]
        mix_a = np.cos(geom[c, G_TEX_PHASE])
        mix_b = np.sin(geom[c, G_TEX_PHASE])
        wob = geom[c, G_WOBBLE]
        dna = geom[c, G_DNA]
        ll, lw = geom[c, G_LOBE_LEN], geom[c, G_LOBE_WID]
        rough = geom[c, G_ROUGH]
        mottle = geom[c, G_MOTTLE]
        inv = 1.0 / (fine * fine)
        soft = 0.29 / fine
        for y in range(ny):
            for x in range(nx):
                d2 = dist[y, x] * inv
                if d2 >= rm * rm:
                    continue
                s = pos[y, x]
                e = abs(s - mid)
                # Cell walls are never perfectly even
                r = r0 * (1.0 + 0.035 * np.sin(2.1 * (s - mid) + wob) * min(1.0, 2.0 * max(min(s, axis - s), 0.0) + 0.2))
                if pinch > 0.0 and e < r:
                    # Two daughter poles facing each other at the middle
                    r += pinch * (np.sqrt(max(r * r - (r - e) ** 2, 0.0)) - r)
                # Mean over the width of the sample (two Gauss points): edges stay smooth
                # at any position, although the chord ends with a vertical slope
                d = np.sqrt(d2)
                h2 = r * r - (d - soft) ** 2
                if h2 <= 0.0:
                    continue
                chord = np.sqrt(h2) + np.sqrt(max(r * r - (d + soft) ** 2, 0.0))
                v = side[y, x] / fine
                u = s - mid
                tu = (u + geom[c, G_TEX_SHIFT]) * tile_per_um
                tv = v * tile_per_um
                tex = mix_a * _tile(tile_a, tu, tv) + mix_b * _tile(tile_b, tu, tv)
                # Nucleoid: a ragged, lobed body that keeps away from wall and poles
                nuc = 0.0
                if dna > 0.0:
                    vv = v + 0.10 * tex * rough
                    for q in range(LOBES):
                        a = (u - lobes[c, q, 0]) / ll
                        if abs(a) >= 1.0:
                            continue
                        b = (vv - lobes[c, q, 1]) / lw
                        g = 1.0 - abs(a) ** 2.5 - b * b
                        if g > 0.0:
                            nuc = max(nuc, np.sqrt(g))
                if what == PHASE:
                    # Cytoplasm packed with ribosomes is denser than the nucleoid
                    val = level * chord * (1.0 + mottle * tex - 0.16 * nuc * min(dna, 1.0))
                elif what == CYTOPLASM:
                    val = level * chord * (1.0 + 0.7 * mottle * tex - 0.10 * nuc * min(dna, 1.0))
                else:
                    val = dna * 2.0 * lw * nuc * (1.0 + 0.22 * tex) + level * chord
                if geom[c, G_INC_AMP] != 0.0 and what != DNA:
                    du = u - geom[c, G_INC_U]
                    dv = v - geom[c, G_INC_V]
                    g = geom[c, G_INC_R] ** 2 - du * du - dv * dv
                    if g > 0.0:
                        amp = geom[c, G_INC_AMP]
                        val += level * 2.0 * np.sqrt(g) * (amp if what == PHASE else -0.6)
                if val <= 0.0:
                    continue
                j, f = _sheet(height[y, x], heights)
                val *= share
                iy, ix = (y + y0) // ss, (x + x0) // ss
                if f < 1.0:
                    sheets[slot[j], iy, ix] += val * (1.0 - f)
                if f > 0.0:
                    sheets[slot[j + 1], iy, ix] += val * f


@njit(cache=True, nogil=True)
def paint_grains(sheets, slot, heights, x, y, z, radius, squash, angle, amount, ox, oy, scale, ss):
    """Add small particles: ellipsoids of given thickness ``amount`` (µm, may be negative)."""
    H, W = sheets.shape[1], sheets.shape[2]
    fine = scale * ss
    share = 1.0 / (ss * ss)
    for c in range(x.shape[0]):
        if amount[c] == 0.0:
            continue
        r = radius[c]
        x0 = max(int(np.floor((x[c] - r - ox) * fine)), 0)
        x1 = min(int(np.ceil((x[c] + r - ox) * fine)) + 1, W * ss)
        y0 = max(int(np.floor((y[c] - r - oy) * fine)), 0)
        y1 = min(int(np.ceil((y[c] + r - oy) * fine)) + 1, H * ss)
        if x0 >= x1 or y0 >= y1:
            continue
        j, f = _sheet(z[c], heights)
        ca, sa = np.cos(angle[c]), np.sin(angle[c])
        for iy in range(y0, y1):
            dy = (iy + 0.5) / fine + oy - y[c]
            for ix in range(x0, x1):
                dx = (ix + 0.5) / fine + ox - x[c]
                a = (dx * ca + dy * sa) / r
                b = (-dx * sa + dy * ca) / (r * squash[c])
                g = 1.0 - a * a - b * b
                if g <= 0.0:
                    continue
                val = amount[c] * np.sqrt(g) * share
                if f < 1.0:
                    sheets[slot[j], iy // ss, ix // ss] += val * (1.0 - f)
                if f > 0.0:
                    sheets[slot[j + 1], iy // ss, ix // ss] += val * f
