"""Mechanics of a confluent epithelial sheet as a multi-phase field.

Every cell owns a smooth field ``phi`` (1 inside, 0 outside) on a small patch of a periodic
grid that is fixed to the substrate.  Nothing in here knows about polygons or edges:

* surface tension (Allen-Cahn dynamics) keeps every outline smooth and pulls junctions taut,
* each cell pushes outwards while it is smaller than it wants to be,
* neighbours may neither overlap nor leave a gap: ``sum(phi)`` is driven towards one,
* cells crawl, and small protrusions poke at their neighbours all along the junctions.

Curved junctions, 120 degree corners, neighbour exchanges, wrapping around a rounding cell,
rosettes around a dying one: all of it follows from these four rules, continuously in time.

With ``phi = 1 / (1 + exp(-s / ELL))`` the logit of the field is the signed distance ``s`` to
the outline, which is what the renderer draws.  Lengths in here are grid nodes, times seconds.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

PATCH = 84            # nodes along the side of a cell's patch: must hold the largest, most stretched cell
ELL = 1.25            # half width of an outline (nodes)
RATE = 0.27           # relaxation rate of the field (1/s); curvature flow has mobility RATE * ELL**2
FILL = 0.9            # speed at which overlaps are resolved (nodes/s) ...
HEAL = 1.5            # ... and at which neighbours spread into a gap
CUT = 8e-3            # the field is negligible below this value
NOISE = 256           # period of the protrusion noise (nodes)


@njit(cache=True, fastmath=True, nogil=True)
def field_sum(phi, live, px0, py0, box, total):
    """``total = sum(phi)`` on the periodic grid, continued by one patch beyond its end."""
    p = phi.shape[1]
    ny, nx = total.shape[0] - p, total.shape[1] - p
    total[:] = 0.0
    for q in range(live.shape[0]):
        k = live[q]
        o = px0[k]
        a, b = box[k, 2], box[k, 3]
        for j in range(box[k, 0], box[k, 1]):
            row = total[py0[k] + j, o + a:o + b]
            src = phi[k, j, a:b]
            for i in range(b - a):
                row[i] += src[i]
    for j in range(p):
        for i in range(nx + p):
            total[j, i] += total[ny + j, i]
    for j in range(ny):
        for i in range(p):
            total[j, i] += total[j, nx + i]
            total[j, nx + i] = total[j, i]
    for j in range(p):
        total[ny + j] = total[j]


@njit(cache=True, fastmath=True, nogil=True)
def evolve(phi, buf, live, px0, py0, box, total, noise, nox, noy, tension, push, rough, vx, vy, grip, ball, soft, mx, my, area, dt):
    """One explicit step of all fields.

    ``push`` is the outward speed caused by a cell's pressure, ``rough`` the speed of its
    protrusions, ``(vx, vy)`` its crawling velocity.  ``grip`` = 1: cells spread into gaps
    (cadherin contacts hold), 0: they only avoid overlap.  ``ball`` is the outward speed with
    which the stiff cortex of a mitotic cell presses its outline into a circle.  ``soft`` is
    how much a cell yields to an overlapping neighbour (stiff round cells hardly do).
    """
    p = phi.shape[1]
    f32 = np.float32
    one, two, four, six = f32(1.0), f32(2.0), f32(4.0), f32(1.0 / 6.0)
    for q in range(live.shape[0]):
        k = live[q]
        diff = f32(dt * RATE * tension[k] * ELL * ELL)
        well = f32(dt * RATE * tension[k])
        press = f32(dt * push[k] / ELL)
        poke = f32(dt * rough[k] / ELL)
        fill = f32(dt * FILL / ELL * soft[k])
        hold = f32(dt * HEAL / ELL * grip[k])
        ax = f32(0.5 * dt * vx[k])
        ay = f32(0.5 * dt * vy[k])
        ax = min(max(ax, f32(-0.2)), f32(0.2))
        ay = min(max(ay, f32(-0.2)), f32(0.2))
        i0, i1 = max(box[k, 2], 1), min(box[k, 3], p - 1)
        stiff = f32(dt * ball[k] / ELL)
        curve = f32(math.pi / max(area[k], 1.0))
        cx, cy = f32(mx[k]), f32(my[k])
        for j in range(max(box[k, 0], 1), min(box[k, 1], p - 1)):
            dy = (f32(j) - cy) * (f32(j) - cy)
            # Slices that start at zero let the compiler vectorise the loop
            c0, cw, ce = phi[k, j, i0:i1], phi[k, j, i0 - 1:i1 - 1], phi[k, j, i0 + 1:i1 + 1]
            n0, nw, ne = phi[k, j - 1, i0:i1], phi[k, j - 1, i0 - 1:i1 - 1], phi[k, j - 1, i0 + 1:i1 + 1]
            s0, sw, se = phi[k, j + 1, i0:i1], phi[k, j + 1, i0 - 1:i1 - 1], phi[k, j + 1, i0 + 1:i1 + 1]
            out = buf[k, j, i0:i1]
            tot = total[py0[k] + j, px0[k] + i0:px0[k] + i1]
            onx = ((px0[k] + nox[k]) & (NOISE - 1)) + i0
            bump = noise[((py0[k] + noy[k]) & (NOISE - 1)) + j, onx:onx + i1 - i0]
            for i in range(i1 - i0):
                c = c0[i]
                lap = (four * (cw[i] + ce[i] + n0[i] + s0[i]) + nw[i] + ne[i] + sw[i] + se[i] - f32(20.0) * c) * six
                g = c * (one - c)
                dx = f32(i + i0) - cx
                hoop = stiff * max(one - (dx * dx + dy) * curve, f32(-1.0))
                room = one - tot[i]
                room *= hold if room > f32(0.0) else fill
                c += (diff * lap - well * g * (one - two * c) + g * (press + poke * bump[i] + room + hoop)
                      - ax * (ce[i] - cw[i]) - ay * (s0[i] - n0[i]))
                out[i] = min(max(c, f32(0.0)), one)
        for j in range(max(box[k, 0], 1), min(box[k, 1], p - 1)):
            phi[k, j, i0:i1] = buf[k, j, i0:i1]


@njit(cache=True, fastmath=True, nogil=True)
def measure(phi, live, box, area, mx, my, sxx, syy, sxy):
    """Area, centroid (in patch nodes) and second moments; refreshes the bounding boxes."""
    p = phi.shape[1]
    for q in range(live.shape[0]):
        k = live[q]
        a = 0.0
        x = 0.0
        y = 0.0
        xx = 0.0
        yy = 0.0
        xy = 0.0
        jl, jh, il, ih = p, 0, p, 0
        for j in range(box[k, 0], box[k, 1]):
            row = phi[k, j]
            ra = 0.0
            rx = 0.0
            rxx = 0.0
            lo, hi = p, 0
            for i in range(box[k, 2], box[k, 3]):
                c = row[i]
                if c > CUT:
                    if i < lo:
                        lo = i
                    hi = i + 1
                    ra += c
                    rx += c * i
                    rxx += c * i * i
                else:
                    row[i] = 0.0
            if hi > 0:
                if j < jl:
                    jl = j
                jh = j + 1
                il = min(il, lo)
                ih = max(ih, hi)
            a += ra
            x += rx
            y += ra * j
            xx += rxx
            yy += ra * j * j
            xy += rx * j
        area[k] = a
        if a > 1e-3:
            x /= a
            y /= a
            mx[k], my[k] = x, y
            sxx[k] = xx / a - x * x
            syy[k] = yy / a - y * y
            sxy[k] = xy / a - x * y
            box[k, 0], box[k, 1] = max(jl - 2, 0), min(jh + 2, p)
            box[k, 2], box[k, 3] = max(il - 2, 0), min(ih + 2, p)


@njit(cache=True, nogil=True)
def recentre(phi, buf, live, px0, py0, box, mx, my, nx, ny):
    """Move a patch by whole nodes once the outline of its cell is off the middle.

    The outline counts, not the centroid: a cell with a long tail must not be cut off at the patch edge.
    """
    p = phi.shape[1]
    for q in range(live.shape[0]):
        k = live[q]
        di = (box[k, 2] + box[k, 3] - p) // 2
        dj = (box[k, 0] + box[k, 1] - p) // 2
        if abs(di) < 2 and abs(dj) < 2:
            continue
        buf[k] = 0.0
        for j in range(max(box[k, 0], dj), min(box[k, 1], p + dj)):
            for i in range(max(box[k, 2], di), min(box[k, 3], p + di)):
                buf[k, j - dj, i - di] = phi[k, j, i]
        phi[k] = buf[k]
        box[k, 0], box[k, 1] = max(box[k, 0] - dj, 0), min(box[k, 1] - dj, p)
        box[k, 2], box[k, 3] = max(box[k, 2] - di, 0), min(box[k, 3] - di, p)
        mx[k] -= di
        my[k] -= dj
        px0[k] = (px0[k] + di) % nx
        py0[k] = (py0[k] + dj) % ny


@njit(cache=True, nogil=True)
def contacts(phi, live, px0, py0, box, owner, best, length):
    """Territories (``owner``, -1 on bare substrate) and the contact length of every pair."""
    ny, nx = owner.shape
    owner[:] = -1
    best[:] = 0.35
    length[:] = 0.0
    for q in range(live.shape[0]):
        k = live[q]
        for j in range(box[k, 0], box[k, 1]):
            y = (py0[k] + j) % ny
            for i in range(box[k, 2], box[k, 3]):
                c = phi[k, j, i]
                if c > 0.2:
                    x = (px0[k] + i) % nx
                    if c > best[y, x]:
                        best[y, x] = c
                        owner[y, x] = k
    for y in range(ny):
        yn = y + 1 if y + 1 < ny else 0
        for x in range(nx):
            a = owner[y, x]
            if a < 0:
                continue
            xn = x + 1 if x + 1 < nx else 0
            for b in (owner[y, xn], owner[yn, x]):
                if b >= 0 and b != a:
                    # pi / 4 corrects the length of a random staircase
                    length[a, b] += np.float32(0.785)
                    length[b, a] += np.float32(0.785)


@njit(cache=True, nogil=True)
def sample(phi_k, u, v):
    """Bilinear value of one patch at node position ``(u, v)``."""
    p = phi_k.shape[0]
    if not (0.0 <= u < p - 1 and 0.0 <= v < p - 1):
        return 0.0
    i, j = int(u), int(v)
    a, b = u - i, v - j
    return ((phi_k[j, i] * (1 - a) + phi_k[j, i + 1] * a) * (1 - b)
            + (phi_k[j + 1, i] * (1 - a) + phi_k[j + 1, i + 1] * a) * b)


@njit(cache=True, nogil=True)
def squeeze_nuclei(phi, live, mx, my, nx, ny, nr, rest, stiff, margin, dt):
    """Nuclei are soft bags: they fill out to their rest shape and yield to the cell outline.

    ``(nx, ny)`` is the nuclear centre relative to the patch, ``nr`` the outline in polar form.
    Where the plasma membrane comes closer than ``margin`` the outline is dented and the
    whole nucleus pushed away; the displaced volume bulges out elsewhere.
    """
    m = nr.shape[1]
    lim = 1.0 / (1.0 + math.exp(-margin / ELL))
    fresh = np.empty(m)
    n_sub = max(1, int(math.ceil(dt / 0.25)))
    h = dt / n_sub
    cs = np.empty(m)
    sn = np.empty(m)
    for a in range(m):
        cs[a] = math.cos(2.0 * math.pi * a / m)
        sn[a] = math.sin(2.0 * math.pi * a / m)
    for q in range(live.shape[0]):
        k = live[q]
        for _ in range(n_sub):
            have = 0.0
            want = 0.0
            for a in range(m):
                have += nr[k, a] ** 2
                want += rest[k, a] ** 2
            swell = min(max(math.sqrt(want / (have + 1e-9)), 0.8), 1.25)
            fx = 0.0
            fy = 0.0
            for a in range(m):
                r = nr[k, a]
                c = sample(phi[k], nx[k] + r * cs[a], ny[k] + r * sn[a])
                press = max(lim - c, 0.0) / lim
                fx -= press * cs[a]
                fy -= press * sn[a]
                left, right = nr[k, a - 1], nr[k, a + 1 if a + 1 < m else 0]
                fresh[a] = r + h * (stiff * (rest[k, a] * swell - r) + 0.8 * (0.5 * (left + right) - r) - 2.2 * press)
            for a in range(m):
                nr[k, a] = max(fresh[a], 0.3 * rest[k, a])
            g = 1.6 * h
            nx[k] += min(max(g * fx * 0.35, -0.3), 0.3)
            ny[k] += min(max(g * fy * 0.35, -0.3), 0.3)
