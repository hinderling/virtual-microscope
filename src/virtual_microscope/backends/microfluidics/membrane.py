"""Geometry of closed membrane contours and sampling of the fields around them."""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def bilinear(field, gx, gy):
    ny, nx = field.shape
    gx = min(max(gx, 0.0), nx - 1.001)
    gy = min(max(gy, 0.0), ny - 1.001)
    i = int(gx)
    j = int(gy)
    fx = gx - i
    fy = gy - j
    return (
        (field[j, i] * (1.0 - fx) + field[j, i + 1] * fx) * (1.0 - fy)
        + (field[j + 1, i] * (1.0 - fx) + field[j + 1, i + 1] * fx) * fy
    )


@njit(cache=True, nogil=True)
def bilinear_fluid(field, fluid, gx, gy, fallback):
    """Bilinear sample over fluid grid cells only; ``fallback`` inside the PDMS."""
    ny, nx = field.shape
    gx = min(max(gx, 0.0), nx - 1.001)
    gy = min(max(gy, 0.0), ny - 1.001)
    i = int(gx)
    j = int(gy)
    fx = gx - i
    fy = gy - j
    acc = 0.0
    wsum = 0.0
    for dj in range(2):
        for di in range(2):
            if fluid[j + dj, i + di]:
                w = (fx if di else 1.0 - fx) * (fy if dj else 1.0 - fy)
                acc += w * field[j + dj, i + di]
                wsum += w
    if wsum > 1e-6:
        return acc / wsum
    return fallback


@njit(cache=True, nogil=True)
def area_centroid(px, py):
    a = 0.0
    cx = 0.0
    cy = 0.0
    n = px.shape[0]
    x0 = px[0]
    y0 = py[0]
    for k in range(n):
        m = k + 1 if k + 1 < n else 0
        ax = px[k] - x0
        ay = py[k] - y0
        bx = px[m] - x0
        by = py[m] - y0
        cr = ax * by - bx * ay
        a += cr
        cx += (ax + bx) * cr
        cy += (ay + by) * cr
    a *= 0.5
    if abs(a) < 1e-6:
        return 0.0, x0, y0
    return a, x0 + cx / (6.0 * a), y0 + cy / (6.0 * a)


@njit(cache=True, nogil=True)
def respace(sx, sy, px, py, arc, riders):
    """Write contour ``s`` to ``p`` with evenly spaced nodes (cubic along the arc).

    The outline itself does not change. ``riders`` are node positions of things that sit
    on the membrane (pseudopods, retraction fibres); they keep their place on it.
    """
    m = sx.shape[0]
    arc[0] = 0.0
    for k in range(m):
        kp = k + 1 if k + 1 < m else 0
        arc[k + 1] = arc[k] + math.hypot(sx[kp] - sx[k], sy[kp] - sy[k])
    per = arc[m]
    seg = 0
    for k in range(m):
        want = per * k / m
        while seg < m - 1 and arc[seg + 1] < want:
            seg += 1
        t = (want - arc[seg]) / max(arc[seg + 1] - arc[seg], 1e-9)
        a = (seg - 1) % m
        c = (seg + 1) % m
        d = (seg + 2) % m
        w0 = t * (-0.5 + t * (1.0 - 0.5 * t))
        w1 = 1.0 + t * t * (-2.5 + 1.5 * t)
        w2 = t * (0.5 + t * (2.0 - 1.5 * t))
        w3 = t * t * (-0.5 + 0.5 * t)
        px[k] = w0 * sx[a] + w1 * sx[seg] + w2 * sx[c] + w3 * sx[d]
        py[k] = w0 * sy[a] + w1 * sy[seg] + w2 * sy[c] + w3 * sy[d]
    for s in range(riders.shape[0]):
        u = riders[s] % m
        k = min(int(u), m - 1)
        riders[s] = ((arc[k] + (u - k) * (arc[k + 1] - arc[k])) / per * m) % m


@njit(cache=True, nogil=True)
def untangle(px, py):
    """Last resort: cut a loop off a contour that has crossed itself.

    The smaller loop is dropped, like the membrane fragments that migrating cells leave
    behind. Returns True if the contour was changed.
    """
    m = px.shape[0]
    turn = 0.0
    for k in range(m):
        a = (k + 1) % m
        b = (k + 2) % m
        ux = px[a] - px[k]
        uy = py[a] - py[k]
        vx = px[b] - px[a]
        vy = py[b] - py[a]
        turn += math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
    if abs(turn - 2.0 * math.pi) < 0.5:
        return False
    for i in range(m):
        i1 = (i + 1) % m
        for j in range(i + 2, m):
            j1 = (j + 1) % m
            if j1 == i:
                continue
            rx = px[i1] - px[i]
            ry = py[i1] - py[i]
            qx = px[j1] - px[j]
            qy = py[j1] - py[j]
            den = rx * qy - ry * qx
            if abs(den) < 1e-12:
                continue
            t = ((px[j] - px[i]) * qy - (py[j] - py[i]) * qx) / den
            u = ((px[j] - px[i]) * ry - (py[j] - py[i]) * rx) / den
            if t < 0.0 or t > 1.0 or u < 0.0 or u > 1.0:
                continue
            # Loop A holds nodes i+1..j, loop B the others: keep the one with more area
            area = 0.0
            for k in range(i + 1, j):
                area += (px[k] - px[i]) * (py[k + 1] - py[i]) - (px[k + 1] - px[i]) * (py[k] - py[i])
            total = 0.0
            for k in range(m):
                a = (k + 1) % m
                total += (px[k] - px[i]) * (py[a] - py[i]) - (px[a] - px[i]) * (py[k] - py[i])
            cx = px[i] + t * rx
            cy = py[i] + t * ry
            keep_a = area > total - area
            n = j - i if keep_a else m - (j - i)
            first = i + 1 if keep_a else j + 1
            lx = np.empty(n + 1)
            ly = np.empty(n + 1)
            lx[0] = cx
            ly[0] = cy
            for k in range(n):
                lx[k + 1] = px[(first + k) % m]
                ly[k + 1] = py[(first + k) % m]
            arc = np.zeros(n + 2)
            for k in range(n + 1):
                a = (k + 1) % (n + 1)
                arc[k + 1] = arc[k] + math.hypot(lx[a] - lx[k], ly[a] - ly[k])
            seg = 0
            for k in range(m):
                want = arc[n + 1] * k / m
                while seg < n and arc[seg + 1] < want:
                    seg += 1
                f = (want - arc[seg]) / max(arc[seg + 1] - arc[seg], 1e-9)
                a = (seg + 1) % (n + 1)
                px[k] = lx[seg] + f * (lx[a] - lx[seg])
                py[k] = ly[seg] + f * (ly[a] - ly[seg])
            return True
    return False


@njit(cache=True, nogil=True)
def node_in_direction(px, py, cx, cy, dx, dy):
    best = 0
    bv = -1e18
    for k in range(px.shape[0]):
        v = (px[k] - cx) * dx + (py[k] - cy) * dy
        if v > bv:
            bv = v
            best = k
    return best


@njit(cache=True, nogil=True)
def depth_inside(x, y, px, py, nx, ny):
    """Depth of a point below the membrane (negative outside) and the nearest node."""
    best = 1e18
    b = 0
    for k in range(px.shape[0]):
        e = (px[k] - x) ** 2 + (py[k] - y) ** 2
        if e < best:
            best = e
            b = k
    return (px[b] - x) * nx[b] + (py[b] - y) * ny[b], b
