"""Deformable cell bodies: every cell is a soft drop on a common grid.

Each cell ``c`` owns a small patch ``phi[c]`` that says how much of every grid node it covers
(1 inside, 0 outside, a logistic profile of width ``XI`` across its border).  Borders move with
a velocity that is the sum of what the cells on both sides do there:

* **pressure**: a cell that is squeezed below its preferred area pushes outwards, a stretched
  one gives way, so a pull at the wound edge travels backwards through the sheet;
* **protrusion**: borders fluctuate, and where a cell faces bare plastic it pushes out a
  lamellipodium that advances, stalls and retracts;
* **contact**: cells neither overlap nor leave gaps.  Where two borders come close they zip up;
* **crawling**: bodies are carried along by the mean velocity of the cells around them;
* **line tension** keeps outlines smooth, and an actin cable shortens concave free edges.

Nothing here knows about "the wound edge" as an object: it is simply where no cell is.  Cell
shapes, fingers, holes and new contacts all follow from these rules.

Lengths are world px (1 um), times are simulation steps, velocities px / step.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

GRID = 2.0          # node spacing (world px)
XI = 1.9            # width of the logistic border profile
TENSION = 2.2       # line tension, which also keeps the profile in shape (px^2 / step)
ZIP = 3.4           # speed at which gaps between close borders fill and overlaps resolve
V_MAX = 3.2         # fastest border
NOISE = 256         # period of the noise maps (nodes)
FAINT = 3e-3        # coverage that is treated as none

# Columns of the per-cell parameter table
(CX, CY, PRESSURE, UX, UY, SHAPE_XX, SHAPE_XY, SHAPE_YY, CORE, BALL, RADIUS, RUFFLED, REACH, WOBBLE,
 PUSH, SPAN, OFF_X, OFF_Y, N_PAR) = range(19)


# The loops below run over single rows of nodes and avoid branches, so that they are vectorised.
_row = njit(cache=True, fastmath=True, nogil=True, error_model="numpy")


@_row
def _row_drive(f, s, wob, act, out, m, x0, dy, q, push, act_on):
    """What one cell does along one row of nodes: its pressure, protrusion and shape."""
    f32 = np.float32
    zero, one = f32(0.0), f32(1.0)
    xx, xy, yy, core, ball, radius, span, edge, reach, drive, wobble = (
        q[SHAPE_XX], q[SHAPE_XY], q[SHAPE_YY], q[CORE], q[BALL], q[RADIUS], q[SPAN], q[RUFFLED], q[REACH], q[PUSH], q[WOBBLE])
    dy2 = dy * dy
    for a in range(m):
        dx = x0 + f32(a) * f32(GRID)
        d = np.sqrt(dx * dx + dy2)
        p = push + wobble * wob[a]
        # Borders do not cut into the nucleus ...
        p += core * max(one - xx * dx * dx - f32(2.0) * xy * dx * dy - yy * dy2, zero)
        # ... a rounded cell is a taut sphere, and far-flung parts are reeled in
        p += ball * min(max(f32(0.55) * (radius - d), f32(-2.6)), f32(2.6))
        out[a] = p - f32(0.10) * max(d - span, zero)
    if act_on:
        for a in range(m):
            dx = x0 + f32(a) * f32(GRID)
            free = max(one - f32(1.3) * (s[a] - f[a]) / (f32(1.03) - f[a]), zero)      # nobody else covers the rest
            far = max(np.sqrt(dx * dx + dy2) - reach, zero)
            out[a] += free * edge * max(drive * (f32(0.62) + act[a]) - f32(0.16) * far, f32(-2.6))


@_row
def _row_add(out, f, p, m):
    for a in range(m):
        out[a] += f[a] * p[a]


@_row
def _row_add2(out, f, p, m):
    for a in range(m):
        out[a] += f[a] * p


@_row
def _row_speed(f, s, mean, bend, p, out, m, cable):
    """Normal velocity of the border (> 0 outwards)."""
    f32 = np.float32
    zero, one, vmax = f32(0.0), f32(1.0), f32(V_MAX)
    for a in range(m):
        o = max(s[a] - f[a], zero)
        near = o / (o + f32(0.14))
        v = p[a] - mean[a] + f32(ZIP) * near * (one - s[a]) + cable * bend[a] * (one - near)
        out[a] = min(max(v, -vmax), vmax)


@_row
def _row_update(f, up, down, vx, vy, v, out, m, tau):
    """New coverage; ``f``, ``up`` and ``down`` start one node before the row."""
    f32 = np.float32
    zero, one, two = f32(0.0), f32(1.0), f32(2.0)
    inv_h2, half_h = f32(1.0 / (GRID * GRID)), f32(0.5 / GRID)
    inv_xi, inv_xi2, ten = f32(1.0 / XI), f32(1.0 / (XI * XI)), f32(TENSION)
    for a in range(m):
        c, l, r, u, d = f[a + 1], f[a], f[a + 2], up[a + 1], down[a + 1]
        g = c * (one - c)
        lap = (l + r + u + d - f32(4.0) * c) * inv_h2
        flow = (vx[a] * (r - l) + vy[a] * (d - u)) * half_h
        n = c + tau * (ten * (lap - g * (one - two * c) * inv_xi2) + v[a] * g * inv_xi - flow)
        out[a] = min(max(n, zero), one)


@_row
def _row_bend(s, up, down, out, m):
    """Curvature of the free edge, > 0 where it is concave; the rows start one node early."""
    f32 = np.float32
    for a in range(m):
        c, l, r, u, d = s[a + 1], s[a], s[a + 2], up[a + 1], down[a + 1]
        gx, gy = f32(0.5) * (r - l), f32(0.5) * (d - u)
        g2 = gx * gx + gy * gy + f32(2.0e-3)
        gxy = f32(0.25) * (down[a + 2] - down[a] - up[a + 2] + up[a])
        k = ((r - f32(2.0) * c + l) * gy * gy - f32(2.0) * gx * gy * gxy + (d - f32(2.0) * c + u) * gx * gx) / (g2 * np.sqrt(g2) * f32(GRID))
        k = min(max(k, f32(-0.12)), f32(0.25))
        on = min(max((c - f32(0.05)) * f32(20.0), f32(0.0)), f32(1.0)) * min(max((f32(0.95) - c) * f32(20.0), f32(0.0)), f32(1.0))
        out[a] = k * on


@_row
def _row_mean(q, vx, vy, s, m):
    for a in range(m):
        w = np.float32(1.0) / max(s[a], np.float32(1.0))
        q[a] *= w
        vx[a] *= w
        vy[a] *= w


@njit(cache=True, fastmath=True, nogil=True)
def cover(phi, org, box, ids, S):
    """Add the coverage by the given cells to ``S``."""
    one = np.float32(1.0)
    for c in ids:
        i = org[c, 0] + box[c, 0]
        m = box[c, 1] - box[c, 0]
        for b in range(box[c, 2], box[c, 3]):
            _row_add2(S[org[c, 1] + b, i:i + m], phi[c, b, box[c, 0]:box[c, 1]], one, m)


@njit(cache=True, fastmath=True, nogil=True)
def _extent(phi, box, c, a0, a1, b0, b1):
    """Clear negligible coverage and find the extent; returns the covered area (nodes)."""
    f32 = np.float32
    total = f32(0.0)
    lo_a, hi_a, lo_b, hi_b = a1, a0, b1, b0
    for b in range(b0, b1):
        row = phi[c, b]
        first, last = a1, a0 - 1
        for a in range(a0, a1):
            if row[a] >= f32(FAINT):
                first = a
                break
            row[a] = f32(0.0)
        if first == a1:
            continue
        for a in range(a1 - 1, first - 1, -1):
            if row[a] >= f32(FAINT):
                last = a
                break
            row[a] = f32(0.0)
        for a in range(first, last + 1):
            total += row[a]
        lo_a, hi_a = min(lo_a, first), max(hi_a, last + 1)
        lo_b, hi_b = min(lo_b, b), b + 1
    if hi_b > lo_b and hi_a > lo_a:
        box[c, 0], box[c, 1], box[c, 2], box[c, 3] = lo_a, hi_a, lo_b, hi_b
    return total


@njit(cache=True, fastmath=True, nogil=True)
def advance(phi, org, box, ids, par, area0, area, S, rim, wob, act, stiffness, cable, dt, n_sub, work, Q, VX, VY, K):
    """Move all borders by ``dt`` in ``n_sub`` explicit sub-steps, in place.

    ``S`` is the coverage of the grid; it must be up to date and stays so.  ``rim`` is the
    frame around the grid that stands for the tissue beyond it.  ``wob`` is noise in the frame
    of each cell (restless borders), ``act`` noise fixed to the substrate (activity of the free
    edge); both are periodic and extended to the right by one patch.  ``work, Q, VX, VY, K``
    are scratch arrays.
    """
    f32 = np.float32
    ny, nx = S.shape
    size = phi.shape[1]
    tau = f32(dt / n_sub)
    cable = f32(cable)
    wrap = NOISE - 1
    v = np.empty(size, f32)
    for _ in range(n_sub):
        Q[:] = f32(0.0)
        VX[:] = f32(0.0)
        VY[:] = f32(0.0)
        # What every cell does at its border.  Boxes are widened by the node that a border can reach
        for c in ids:
            i0, j0 = org[c, 0], org[c, 1]
            a0, a1 = max(box[c, 0] - 1, 1, 1 - i0), min(box[c, 1] + 1, size - 1, nx - 1 - i0)
            b0, b1 = max(box[c, 2] - 1, 1, 1 - j0), min(box[c, 3] + 1, size - 1, ny - 1 - j0)
            box[c, 0], box[c, 1], box[c, 2], box[c, 3] = a0, a1, b0, b1
            m = a1 - a0
            i = i0 + a0
            push = f32(stiffness * (area0[c] - area[c]) / area0[c])
            push = min(max(push, f32(-1.6)), f32(2.4)) + par[c, PRESSURE]
            oi, oj = int(par[c, OFF_X]), int(par[c, OFF_Y])
            wi, ai = (i + oi) & wrap, i & wrap
            x0 = f32(i * GRID) - par[c, CX]
            on = par[c, RUFFLED] > f32(0.01)
            for b in range(b0, b1):
                j = j0 + b
                f, p = phi[c, b, a0:a1], work[c, b, a0:a1]
                _row_drive(f, S[j, i:i + m], wob[(j + oj) & wrap, wi:wi + m], act[j & wrap, ai:ai + m], p, m, x0,
                           f32(j * GRID) - par[c, CY], par[c], push, on)
                _row_add(Q[j, i:i + m], f, p, m)
                _row_add2(VX[j, i:i + m], f, par[c, UX], m)
                _row_add2(VY[j, i:i + m], f, par[c, UY], m)
        for j in range(1, ny - 1):
            _row_mean(Q[j], VX[j], VY[j], S[j], nx)
            _row_bend(S[j], S[j - 1], S[j + 1], K[j, 1:], nx - 2)
        for c in ids:
            i0, j0 = org[c, 0], org[c, 1]
            a0, a1, b0, b1 = box[c, 0], box[c, 1], box[c, 2], box[c, 3]
            m = a1 - a0
            i = i0 + a0
            for b in range(b0, b1):
                j = j0 + b
                p = work[c, b, a0:a1]
                _row_speed(phi[c, b, a0:a1], S[j, i:i + m], Q[j, i:i + m], K[j, i:i + m], p, v, m, cable)
                _row_update(phi[c, b, a0 - 1:a1 + 1], phi[c, b - 1, a0 - 1:a1 + 1], phi[c, b + 1, a0 - 1:a1 + 1],
                            VX[j, i:i + m], VY[j, i:i + m], v, p, m, tau)
        S[:] = rim
        for c in ids:
            a0, a1, b0, b1 = box[c, 0], box[c, 1], box[c, 2], box[c, 3]
            for b in range(b0, b1):
                phi[c, b, a0:a1] = work[c, b, a0:a1]
            area[c] = max(_extent(phi, box, c, a0, a1, b0, b1) * GRID * GRID, 1.0)
        cover(phi, org, box, ids, S)


@njit(cache=True, fastmath=True, nogil=True)
def recentre(phi, org, box, ids, spare):
    """Shift patches whose cell approaches their margin by whole nodes (the cell itself stays put)."""
    n = phi.shape[1]
    for c in ids:
        a0, a1, b0, b1 = box[c, 0], box[c, 1], box[c, 2], box[c, 3]
        if a0 > 4 and b0 > 4 and a1 < n - 4 and b1 < n - 4:
            continue
        da, db = (a0 + a1 - n) // 2, (b0 + b1 - n) // 2
        if da == 0 and db == 0:
            continue
        spare[:] = np.float32(0.0)
        for b in range(max(b0, db), min(b1, n + db)):
            for a in range(max(a0, da), min(a1, n + da)):
                spare[b - db, a - da] = phi[c, b, a]
        phi[c] = spare
        org[c, 0] += da
        org[c, 1] += db
        box[c, 0], box[c, 1] = max(a0 - da, 0), min(a1 - da, n)
        box[c, 2], box[c, 3] = max(b0 - db, 0), min(b1 - db, n)


@njit(cache=True, fastmath=True, nogil=True)
def measure(phi, org, box, ids, S, out):
    """Per cell: centroid x, y; second moments xx, xy, yy; outward pull x, y and length of the free edge."""
    f32 = np.float32
    ny, nx = S.shape
    size = phi.shape[1]
    for c in ids:
        i0, j0 = org[c, 0], org[c, 1]
        m = 0.0
        mx = my = xx = xy = yy = 0.0
        tx = ty = arc = 0.0
        for b in range(box[c, 2], box[c, 3]):
            j = j0 + b
            for a in range(box[c, 0], box[c, 1]):
                f = phi[c, b, a]
                if f < f32(1e-3):
                    continue
                i = i0 + a
                m += f
                mx += f * i
                my += f * j
                xx += f * i * i
                xy += f * i * j
                yy += f * j * j
                if f < f32(0.99) and 0 < a < size - 1 and 0 < b < size - 1:
                    free = f32(1.0) - f32(1.3) * (S[j, i] - f) / (f32(1.03) - f)
                    if free > f32(0.0):
                        free *= free
                        tx -= free * f32(0.5) * (phi[c, b, a + 1] - phi[c, b, a - 1])
                        ty -= free * f32(0.5) * (phi[c, b + 1, a] - phi[c, b - 1, a])
                        arc += free * f * (f32(1.0) - f)
        m = max(m, 1e-3)
        mx /= m
        my /= m
        out[c, 0], out[c, 1] = mx * GRID, my * GRID
        h2 = GRID * GRID
        out[c, 2], out[c, 3], out[c, 4] = (xx / m - mx * mx) * h2, (xy / m - mx * my) * h2, (yy / m - my * my) * h2
        out[c, 5], out[c, 6] = tx * GRID, ty * GRID
        out[c, 7] = arc * h2 / XI
