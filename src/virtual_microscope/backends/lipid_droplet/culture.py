"""Living hepatocyte monolayer: cells, nuclei, lipid droplets and mitochondria.

This module holds the specimen and its physics.  It knows nothing about light;
``render.py`` turns the state into images.

* **Cells** are clusters of ``K`` soft elements (sub-cellular element model).
  A point of the plane belongs to the cell whose elements are closest in a
  soft-minimum sense, so neighbours always share one curved border, press on each
  other and give way.  A few *gaps*, places where a cell has died and detached, take
  part in the packing like small empty cells and show bare glass.
* **Lipid droplets** are spheres in 3-D.  They tremble in a cytoskeletal cage, now
  and then make a directed run along a microtubule, collide, stick together in
  grape-like clusters and are confined by the cell border, the coverslip, the
  apical membrane and the nucleus.  Lipid moves between droplets the way CIDE
  proteins do it: two droplets dock and the smaller one drains into the larger.
* **Nuclei** are soft discs with a radial outline.  Large droplets dent them and
  push them aside; the dent heals when the droplet leaves or is burnt.
* **Mitochondria** are short rods that wobble around their place in the cytoplasm
  and are squeezed into the space the droplets leave.

The world is a torus, so the stage can travel for ever without a seam.  Distances
are world pixels, times seconds.  Every process is integrated in sub-steps of at
most ``H_MAX`` seconds with exact relaxation factors, so the behaviour per second
does not depend on how the caller chops up time.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

K = 10                # elements per cell
KAPPA = 7.0           # softness (px) with which the elements of a cell melt together
GAP = 1               # ``kind`` of a gap; ordinary cells are 0
N_ANG = 32            # angular nodes of a nuclear outline
N_NEIGH = 14          # neighbouring cells considered for the border
H_MAX = 0.12          # longest physical sub-step (s)
MAX_NUCLEOLI = 5

# Cells
SHAPE_RATE = 0.30     # 1/s, elastic return of an element to its place in the cell
PLASTIC_TAU = 160.0   # s, the cell forgets its old shape
RUFFLE_SD, RUFFLE_TAU = 3.6, 22.0    # px, s: active wandering of the elements
HEIGHT = 19.0         # px, apical height of an average cell

# Droplets
JIGGLE_TAU = 0.55     # s, persistence of the thermal/active velocity (smooth at 10-20 fps)
JIGGLE_V = 3.1        # px/s for a vanishing radius; falls off as 1 / (r + 0.9)
CAGE_RATE = 0.42      # 1/s, elastic pull of the cytoskeletal cage
CAGE_TAU = 14.0       # s, the cage itself is remodelled
RUN_RATE = 0.010      # 1/s, chance of a small droplet to hitch a motor
RUN_V = (3.0, 7.5)    # px/s
RUN_T = (1.8, 5.5)    # s
CONTACT_TAU = 0.10    # s, relaxation of an overlap
FLAT = 0.55           # weight of height in droplet contacts: a thin cell offers little room to pile up
STICK = 1.8           # px, reach of the adhesion between droplets
R_BORN = 0.18         # px, droplets appear and vanish far below the resolution limit
TRANSFER_RATE = 0.0042  # 1/s per touching pair

MITO_PER_CELL = 190


# ── Geometry of the monolayer ────────────────────────────────────────────────

@njit(cache=True, nogil=True, fastmath=True)
def _wrap(d, L):
    """Shortest periodic image of a coordinate difference."""
    return d - L * math.floor(d / L + 0.5)


@njit(cache=True, nogil=True, fastmath=True)
def cell_phi(x, y, i, ex, ey, W, H):
    """Soft distance of ``(x, y)`` from cell ``i`` and its gradient."""
    s = 0.0
    gx = 0.0
    gy = 0.0
    for k in range(K):
        dx = _wrap(x - ex[i, k], W)
        dy = _wrap(y - ey[i, k], H)
        d = math.sqrt(dx * dx + dy * dy) + 1e-6
        w = math.exp(-d / KAPPA)
        s += w
        gx += w * dx / d
        gy += w * dy / d
    s = max(s, 1e-30)
    return -KAPPA * math.log(s), gx / s, gy / s


@njit(cache=True, nogil=True, fastmath=True)
def relax_elements(ex, ey, vx, vy, qx, qy, off, spacing, scale, h, W, H, stiff, rate, plastic):
    """One overdamped step of all elements; ``vx, vy`` receive their velocities.

    ``qx, qy`` is the remembered shape (relative to the cell centre) and ``off`` the
    slowly wandering active displacement of every element.
    """
    n = ex.shape[0]
    cx = np.empty(n)
    cy = np.empty(n)
    for i in range(n):
        sx = 0.0
        sy = 0.0
        for k in range(K):
            sx += ex[i, k]
            sy += ey[i, k]
        cx[i] = sx / K
        cy[i] = sy / K
        for k in range(K):
            vx[i, k] = rate * (cx[i] + scale[i] * qx[i, k] + off[i, k, 0] - ex[i, k])
            vy[i, k] = rate * (cy[i] + scale[i] * qy[i, k] + off[i, k, 1] - ey[i, k])
    for i in range(n):
        for j in range(i + 1, n):
            reach = 3.2 * (spacing[i] + spacing[j])
            if abs(_wrap(cx[j] - cx[i], W)) > reach or abs(_wrap(cy[j] - cy[i], H)) > reach:
                continue
            d0 = 0.5 * (spacing[i] * scale[i] + spacing[j] * scale[j])
            for a in range(K):
                for b in range(K):
                    dx = _wrap(ex[j, b] - ex[i, a], W)
                    dy = _wrap(ey[j, b] - ey[i, a], H)
                    d2 = dx * dx + dy * dy
                    if d2 < d0 * d0:
                        d = math.sqrt(d2) + 1e-6
                        f = stiff * (d0 - d) / d
                        vx[i, a] -= f * dx
                        vy[i, a] -= f * dy
                        vx[j, b] += f * dx
                        vy[j, b] += f * dy
    back = 1.0 - math.exp(-h * plastic)
    for i in range(n):
        for k in range(K):
            ex[i, k] += h * vx[i, k]
            ey[i, k] += h * vy[i, k]
            qx[i, k] += back * ((ex[i, k] - cx[i]) / scale[i] - qx[i, k])
            qy[i, k] += back * ((ey[i, k] - cy[i]) / scale[i] - qy[i, k])


@njit(cache=True, nogil=True, fastmath=True)
def cell_neighbours(ex, ey, W, H, out):
    """Closest ``N_NEIGH`` cells of every cell, by smallest element distance."""
    n = ex.shape[0]
    dist = np.empty(n)
    for i in range(n):
        for j in range(n):
            best = 1e9
            if j != i:
                for a in range(K):
                    for b in range(K):
                        dx = _wrap(ex[j, b] - ex[i, a], W)
                        dy = _wrap(ey[j, b] - ey[i, a], H)
                        best = min(best, dx * dx + dy * dy)
            dist[j] = best
        order = np.argsort(dist)
        for m in range(N_NEIGH):
            out[i, m] = order[m] if m < n - 1 else -1


@njit(cache=True, nogil=True, fastmath=True)
def _sample_warp(warp, x, y, W, H):
    """Bilinear, periodic sample of the two border-warp maps."""
    ny, nx = warp.shape[1], warp.shape[2]
    u = x * nx / W
    v = y * ny / H
    fu = math.floor(u)
    fv = math.floor(v)
    a = u - fu
    b = v - fv
    i0 = int(fu) % nx
    j0 = int(fv) % ny
    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    w00 = (1 - a) * (1 - b)
    w01 = a * (1 - b)
    w10 = (1 - a) * b
    w11 = a * b
    return (warp[0, j0, i0] * w00 + warp[0, j0, i1] * w01 + warp[0, j1, i0] * w10 + warp[0, j1, i1] * w11,
            warp[1, j0, i0] * w00 + warp[1, j0, i1] * w01 + warp[1, j1, i0] * w10 + warp[1, j1, i1] * w11)


@njit(cache=True, nogil=True, fastmath=True)
def border_planes(n, x, y, cell, ex, ey, vx, vy, skin, neigh, warp, W, H, out):
    """Local border of the own cell for ``n`` points, as a plane.

    ``out[i] = (distance, nx, ny, advection x, advection y)``: the distance to the border
    (positive inside), the inward normal and the velocity of the cytoplasm.
    """
    for i in range(n):
        c = cell[i]
        wx, wy = _sample_warp(warp, x[i], y[i], W, H)
        px = x[i] + wx
        py = y[i] + wy
        f0, g0x, g0y = cell_phi(px, py, c, ex, ey, W, H)
        f0 -= skin[c]
        f1 = 1e9
        g1x = 0.0
        g1y = 0.0
        for m in range(N_NEIGH):
            j = neigh[c, m]
            if j < 0:
                break
            f, a, b = cell_phi(px, py, j, ex, ey, W, H)
            f -= skin[j]
            if f < f1:
                f1 = f
                g1x = a
                g1y = b
        gx = 0.5 * (g1x - g0x)
        gy = 0.5 * (g1y - g0y)
        g = math.sqrt(gx * gx + gy * gy)
        e = 0.5 * (f1 - f0)
        if g < 0.25:        # far from any border the two gradients may cancel
            g0 = math.sqrt(g0x * g0x + g0y * g0y) + 1e-6
            k = g / 0.25
            gx = k * gx / (g + 1e-6) - (1.0 - k) * g0x / g0
            gy = k * gy / (g + 1e-6) - (1.0 - k) * g0y / g0
            g = math.sqrt(gx * gx + gy * gy) + 1e-6
            gx /= g
            gy /= g
        else:
            e /= max(g, 0.5)
            gx /= g
            gy /= g
        out[i, 0] = e
        out[i, 1] = gx
        out[i, 2] = gy
        s = 0.0
        ax = 0.0
        ay = 0.0
        for k in range(K):
            dx = _wrap(px - ex[c, k], W)
            dy = _wrap(py - ey[c, k], H)
            w = math.exp(-math.sqrt(dx * dx + dy * dy) / (2.5 * KAPPA))
            s += w
            ax += w * vx[c, k]
            ay += w * vy[c, k]
        s = max(s, 1e-30)
        out[i, 3] = ax / s
        out[i, 4] = ay / s


@njit(cache=True, nogil=True)
def cell_height(e, top):
    """Height of the apical membrane at distance ``e`` from the border."""
    if e <= 0.0:
        return 0.55 * top
    return top * (0.55 + 0.45 * (1.0 - math.exp(-e / 14.0)))


# ── Droplets and nuclei ──────────────────────────────────────────────────────

@njit(cache=True, nogil=True, fastmath=True)
def droplet_pairs(first, order, x, y, r, skin, W, H, ia, ib):
    """Neighbouring droplets of the same cell (``first``/``order`` list them by cell)."""
    m = 0
    for c in range(first.shape[0] - 1):
        for p in range(first[c], first[c + 1]):
            i = order[p]
            for q in range(p + 1, first[c + 1]):
                j = order[q]
                dx = _wrap(x[j] - x[i], W)
                reach = r[i] + r[j] + skin
                if abs(dx) > reach:
                    continue
                dy = _wrap(y[j] - y[i], H)
                if dx * dx + dy * dy < reach * reach and m < ia.shape[0]:
                    ia[m] = i
                    ib[m] = j
                    m += 1
    return m


@njit(cache=True, nogil=True, fastmath=True)
def _nucleus_radius(rad, k, ang):
    """Interpolated outline radius of nucleus ``k`` in direction ``ang``."""
    u = ang / (2.0 * math.pi) * N_ANG
    f = math.floor(u)
    a = u - f
    i = int(f) % N_ANG
    return rad[k, i] * (1.0 - a) + rad[k, (i + 1) % N_ANG] * a


@njit(cache=True, nogil=True, fastmath=True)
def advance_droplets(
    h, n, x, y, z, r, vx, vy, vz, ax, ay, cell, rate,
    run_t, run_len, run_v, run_x, run_y, mate, mate_r0, mate_len, mate_t,
    border, bx0, by0, top, swirl, hub, npair, ia, ib,
    nfirst, nx, ny, nz, nvx, nvy, nrad, nfree, nhalf, noise, uni, transfer, W, H,
):
    """One physical sub-step of ``h`` seconds.  Returns the number of finished transfers."""
    decay = math.exp(-h / JIGGLE_TAU)
    kick = math.sqrt(1.0 - decay * decay)
    yield_ = 1.0 - math.exp(-h / CONTACT_TAU)
    follow = 1.0 - math.exp(-h / CAGE_TAU)
    finished = 0

    for i in range(n):
        c = cell[i]
        sv = JIGGLE_V / (r[i] + 0.9)
        vx[i] = vx[i] * decay + kick * sv * noise[i, 0]
        vy[i] = vy[i] * decay + kick * sv * noise[i, 1]
        vz[i] = vz[i] * decay + kick * 0.5 * sv * noise[i, 2]
        dx = _wrap(x[i] - hub[c, 0], W)
        dy = _wrap(y[i] - hub[c, 1], H)
        fx = border[i, 3] - swirl[c, 0] * dy + swirl[c, 1]
        fy = border[i, 4] + swirl[c, 0] * dx + swirl[c, 2]
        ux = vx[i] + fx
        uy = vy[i] + fy
        if run_len[i] > 0.0:
            run_t[i] += h
            s = run_t[i] / run_len[i]
            if s >= 1.0:
                run_len[i] = 0.0
            else:
                e = math.sin(math.pi * s)
                # Microtubules are gently curved: the heading turns while running
                run_x[i], run_y[i] = (run_x[i] - 0.10 * h * run_y[i] * noise[i, 2] * 3.0,
                                      run_y[i] + 0.10 * h * run_x[i] * noise[i, 2] * 3.0)
                ux += run_v[i] * e * e * run_x[i]
                uy += run_v[i] * e * e * run_y[i]
                ax[i] = x[i]
                ay[i] = y[i]
        elif r[i] < 3.6 and mate[i] < 0 and uni[i, 0] < h * RUN_RATE * (1.0 if r[i] < 2.2 else 0.4):
            d = math.sqrt(dx * dx + dy * dy) + 1e-6
            turn = 1.1 * (uni[i, 1] - 0.5)
            sgn = 1.0 if uni[i, 2] < 0.5 else -1.0
            run_x[i] = sgn * (dx / d * math.cos(turn) - dy / d * math.sin(turn))
            run_y[i] = sgn * (dy / d * math.cos(turn) + dx / d * math.sin(turn))
            run_v[i] = RUN_V[0] + (RUN_V[1] - RUN_V[0]) * uni[i, 3]
            run_len[i] = RUN_T[0] + (RUN_T[1] - RUN_T[0]) * uni[i, 1]
            run_t[i] = 0.0
        ex = _wrap(ax[i] - x[i], W)
        ey = _wrap(ay[i] - y[i], H)
        ux += CAGE_RATE * ex
        uy += CAGE_RATE * ey
        ax[i] += h * fx - follow * ex
        ay[i] += h * fy - follow * ey
        x[i] += h * ux
        y[i] += h * uy
        z[i] += h * vz[i]
        r[i] = max(r[i] + h * rate[i], 0.0)

    # Lipid flows from the smaller to the larger partner (CIDE-mediated transfer)
    for i in range(n):
        j = mate[i]
        if j < 0:
            continue
        mate_t[i] += h
        s = min(mate_t[i] / 1.5, 1.0)
        old = r[i]
        r[i] = max(old - h * s * mate_r0[i] / mate_len[i], 0.0)
        r[j] = (r[j] ** 3 + old ** 3 - r[i] ** 3) ** (1.0 / 3.0)
        if r[i] <= R_BORN:
            finished += 1
            mate[i] = -1

    # Collisions: overlap is relaxed, never inverted, so nothing jumps
    for p in range(npair):
        i = ia[p]
        j = ib[p]
        dx = _wrap(x[j] - x[i], W)
        dy = _wrap(y[j] - y[i], H)
        dz = FLAT * (z[j] - z[i])
        d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
        rest = r[i] + r[j]
        gap = d - rest
        if gap > STICK and mate[i] != j and mate[j] != i:
            continue
        mi = r[i] ** 2 + 0.3
        mj = r[j] ** 2 + 0.3
        if mate[i] == j or mate[j] == i:
            move = yield_ * (gap + 0.10 * min(r[i], r[j]))
            if move > 0.0:      # docked partners are reeled in gently
                move = min(move, 2.5 * h)
        elif gap < 0.0:
            move = yield_ * gap
            if (transfer > 0.0 and mate[i] < 0 and mate[j] < 0 and gap > -0.6 and min(r[i], r[j]) > 0.8
                    and uni[p % n, 4] * 1.0 < h * TRANSFER_RATE * transfer and uni[(p * 7) % n, 5] < 0.5):
                a, b = (i, j) if r[i] <= r[j] else (j, i)
                if run_len[a] <= 0.0:
                    mate[a] = b
                    mate_t[a] = 0.0
                    mate_r0[a] = r[a]
                    mate_len[a] = 5.0 + 1.6 * r[a]
        else:
            move = h * 0.30 * (1.0 - gap / STICK)       # loose adhesion: droplets cluster like grapes
        f = move / d / (mi + mj)
        x[i] += f * mj * dx
        y[i] += f * mj * dy
        z[i] += f * mj * dz * 0.8
        x[j] -= f * mi * dx
        y[j] -= f * mi * dy
        z[j] -= f * mi * dz * 0.8

    # Nuclei give way elastically and are dented
    for k in range(nx.shape[0]):
        for a in range(N_ANG):
            nfree[k, a, 1] = nfree[k, a, 0]
    for i in range(n):
        c = cell[i]
        for k in range(nfirst[c], nfirst[c + 1]):
            dx = _wrap(x[i] - nx[k], W)
            dy = _wrap(y[i] - ny[k], H)
            d = math.sqrt(dx * dx + dy * dy) + 1e-6
            if d > 1.6 * nhalf[k, 1] + r[i]:
                continue
            ang = math.atan2(dy, dx)
            if ang < 0.0:
                ang += 2.0 * math.pi
            dz = z[i] - nz[k]
            R = _nucleus_radius(nrad, k, ang) + r[i]
            C = nhalf[k, 0] + r[i]
            q = math.sqrt((d / R) ** 2 + (dz / C) ** 2)
            if q < 1.0:
                push = yield_ * 0.7 * (1.0 - q)
                heavy = (r[i] / nhalf[k, 1]) ** 2
                share = 1.0 / (1.0 + 1.5 * heavy)
                x[i] += share * push * R * dx / d
                y[i] += share * push * R * dy / d
                z[i] += push * C * (dz / C)
                nvx[k] -= (1.0 - share) * push * R * dx / d / h * 0.35
                nvy[k] -= (1.0 - share) * push * R * dy / d / h * 0.35
            # Dent: the outline may not reach into the droplet
            rr = r[i] * r[i] - dz * dz
            if r[i] > 1.6 and rr > 0.0 and d < 1.3 * nhalf[k, 1] + r[i]:
                rr = math.sqrt(rr) + 0.6
                span = math.asin(min(rr / d, 1.0))
                m = int(span / (2.0 * math.pi) * N_ANG) + 1
                a0 = int(ang / (2.0 * math.pi) * N_ANG + 0.5)
                for b in range(a0 - m, a0 + m + 1):
                    t = b * 2.0 * math.pi / N_ANG - ang
                    s = d * math.sin(t)
                    if abs(s) < rr and math.cos(t) > 0.0:
                        lim = d * math.cos(t) - math.sqrt(rr * rr - s * s)
                        free = nfree[k, b % N_ANG, 0]
                        lim = max(free + 0.85 * (lim - free), 0.55 * free)
                        if lim < nfree[k, b % N_ANG, 1]:
                            nfree[k, b % N_ANG, 1] = lim

    # Cell border, coverslip and apical membrane
    for i in range(n):
        e = border[i, 0] + border[i, 1] * _wrap(x[i] - bx0[i], W) + border[i, 2] * _wrap(y[i] - by0[i], H)
        lack = r[i] + 1.2 - e
        if lack > 0.0:
            x[i] += yield_ * lack * border[i, 1]
            y[i] += yield_ * lack * border[i, 2]
        roof = max(cell_height(e, top[cell[i]]) - 0.6, 2.0 * r[i] + 0.8)
        if z[i] > roof - r[i]:
            z[i] += yield_ * (roof - r[i] - z[i])
        elif z[i] < r[i] + 0.6:
            z[i] += yield_ * (r[i] + 0.6 - z[i])
    return finished


@njit(cache=True, nogil=True, fastmath=True)
def relax_outlines(h, rad, nfree, nhalf):
    """Nuclear outlines follow their contacts; membrane tension spreads each dent."""
    a = 1.0 - math.exp(-h / 1.4)
    tmp = np.empty(N_ANG)
    for k in range(rad.shape[0]):
        s0 = 0.0
        s1 = 0.0
        for b in range(N_ANG):
            s0 += nfree[k, b, 0] ** 2
            s1 += nfree[k, b, 1] ** 2
        # Volume displaced by the dents bulges out elsewhere
        grow = min(math.sqrt(s0 / s1), 1.07)
        for b in range(N_ANG):
            t = nfree[k, b, 1]
            tmp[b] = t * grow if t >= nfree[k, b, 0] - 1e-9 else t
        for b in range(N_ANG):
            t = 0.5 * tmp[b] + 0.25 * (tmp[b - 1] + tmp[(b + 1) % N_ANG])
            rad[k, b] += a * (t - rad[k, b])


@njit(cache=True, nogil=True, fastmath=True)
def advance_mitochondria(
    decay, kick, yield_, mx, my, home, weight, wob, wobv, shove, spin, spinv, ang, half, cell,
    ex, ey, first, order, x, y, r, z, nfirst, nx, ny, nrad, noise, W, H,
):
    """Mitochondria wobble around a place fixed in their cell and dodge droplets."""
    for m in range(mx.shape[0]):
        c = cell[m]
        px = home[m, 0]
        py = home[m, 1]
        for k in range(K):
            px += weight[m, k] * ex[c, k]
            py += weight[m, k] * ey[c, k]
        # Two cascaded relaxations make a smooth, bounded random path
        for d in range(2):
            wobv[m, d] = wobv[m, d] * decay + kick * 2.6 * noise[m, d]
            wob[m, d] += (1.0 - decay) * (wobv[m, d] - wob[m, d])
        spinv[m] = spinv[m] * decay + kick * 0.6 * noise[m, 2]
        spin[m] += (1.0 - decay) * (spinv[m] - spin[m])
        px += wob[m, 0]
        py += wob[m, 1]
        qx = px + shove[m, 0]
        qy = py + shove[m, 1]
        tx = 0.0
        ty = 0.0
        for p in range(first[c], first[c + 1]):
            i = order[p]
            if r[i] < 1.5:
                continue
            dx = _wrap(qx - x[i], W)
            dy = _wrap(qy - y[i], H)
            lim = r[i] + 1.0
            d2 = dx * dx + dy * dy
            if d2 < lim * lim:
                d = math.sqrt(d2) + 1e-3
                tx += (lim - d) * dx / d
                ty += (lim - d) * dy / d
        for k in range(nfirst[c], nfirst[c + 1]):
            dx = _wrap(qx - nx[k], W)
            dy = _wrap(qy - ny[k], H)
            d = math.sqrt(dx * dx + dy * dy) + 1e-3
            a = math.atan2(dy, dx)
            lim = _nucleus_radius(nrad, k, a if a >= 0.0 else a + 2.0 * math.pi) + 1.4
            if d < lim:
                tx += (lim - d) * dx / d
                ty += (lim - d) * dy / d
        shove[m, 0] += yield_ * tx - 0.12 * yield_ * shove[m, 0]
        shove[m, 1] += yield_ * ty - 0.12 * yield_ * shove[m, 1]
        mx[m] = px + shove[m, 0]
        my[m] = py + shove[m, 1]


def noise_tile(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Periodic, zero-mean, unit-variance Gaussian noise with correlation ``sigma`` (samples)."""
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.rfftfreq(shape[1])[None, :]
    f = np.fft.rfft2(rng.standard_normal(shape)) * np.exp(-2.0 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
    t = np.fft.irfft2(f, s=shape)
    return ((t - t.mean()) / t.std()).astype(np.float32)


class Churn:
    """Periodic texture that is renewed in place instead of being carried around.

    Three randomly shifted copies of one tile fade in and out one after the other; a copy
    gets a new shift while it is invisible.  The variance stays constant, every spot changes
    smoothly at its own pace (no flicker at any frame rate), and the state depends only on
    the elapsed time.  ``tau`` is the time after which the pattern is no longer recognisable.
    """

    def __init__(self, tile: np.ndarray, tau: float, rng: np.random.Generator):
        self.base, self.period, self.rng = tile, 3.0 * float(tau), rng
        self.phase = np.arange(3) / 3.0 + rng.random() / 3.0
        self.copies = [self._shifted() for _ in range(3)]
        self._mix()

    def _shifted(self) -> np.ndarray:
        shift = tuple(int(self.rng.integers(n)) for n in self.base.shape)
        return np.roll(self.base, shift, axis=(0, 1)) * (1.0 if self.rng.random() < 0.5 else -1.0)

    def _mix(self) -> None:
        # sin^2 envelopes a third of a period apart: the sum of their squares is 9/8
        w = np.sin(np.pi * self.phase) ** 2 / math.sqrt(1.125)
        self.now = cv2.addWeighted(cv2.addWeighted(self.copies[0], w[0], self.copies[1], w[1], 0.0), 1.0, self.copies[2], w[2], 0.0)

    def step(self, dt: float) -> None:
        if dt <= 0.0:
            return
        self.phase = self.phase + dt / self.period
        for k in np.flatnonzero(self.phase >= 1.0):
            self.phase[k] %= 1.0
            self.copies[k] = self._shifted().astype(np.float32)
        self._mix()


class Culture:
    """State of the hepatocyte culture and its dynamics."""

    def __init__(self, n_cells: int, width: int, height: int, seed: int):
        self.W, self.H = float(width), float(height)
        self.rng = np.random.default_rng(int(seed) * 7919 + 17)
        self.n_cells = int(n_cells)
        self.time = 0.0
        self.lipogenic = 0.0        # 0..1, smoothed drug effects
        self.lipolytic = 0.0
        self.transfers = 0
        self._build_cells()
        self._build_textures()
        self._build_nuclei()
        self._clear_droplets()
        self._build_mitochondria()

    # ── Construction ─────────────────────────────────────────────────────────

    def _build_cells(self) -> None:
        rng, W, H = self.rng, self.W, self.H
        nc = self.n_cells
        self.n_gap = int(round(nc / 16.0)) if nc >= 8 else 0
        n = nc + self.n_gap
        self.kind = np.zeros(n, dtype=np.int64)
        self.kind[nc:] = GAP
        size = np.exp(rng.normal(0.0, 0.24, n))
        size[nc:] = rng.uniform(0.07, 0.20, self.n_gap)
        self.area = size / size.sum() * W * H * 1.02

        # Blue-noise centres: Lloyd-like repulsion on the torus
        c = rng.uniform((0.0, 0.0), (W, H), (n, 2))
        rad = np.sqrt(self.area / np.pi)
        for _ in range(160):
            d = c[None] - c[:, None]
            d -= np.array([W, H]) * np.round(d / np.array([W, H]))
            dist = np.hypot(d[..., 0], d[..., 1]) + np.eye(n) * 1e6
            over = np.maximum(0.0, 1.05 * (rad[:, None] + rad[None]) - dist)
            c -= 0.28 * np.sum(d / dist[..., None] * over[..., None], axis=1)

        # Elements: sunflower pattern, stretched and turned per cell
        g = np.arange(K) + 0.6
        rho, phi = np.sqrt(g / K), g * 2.399963
        self.ex, self.ey = np.empty((n, K)), np.empty((n, K))
        for i in range(n):
            a = rad[i] * 0.86 * rho
            t = phi + rng.uniform(0, 2 * np.pi)
            s = math.exp(rng.normal(0.0, 0.13))
            u, v = a * np.cos(t) * s, a * np.sin(t) / s
            w = rng.uniform(0, np.pi)
            self.ex[i] = c[i, 0] + u * math.cos(w) - v * math.sin(w)
            self.ey[i] = c[i, 1] + u * math.sin(w) + v * math.cos(w)
        self.vx, self.vy = np.zeros((n, K)), np.zeros((n, K))
        self.qx = self.ex - self.ex.mean(1, keepdims=True)
        self.qy = self.ey - self.ey.mean(1, keepdims=True)
        self.spacing = 1.12 * np.sqrt(self.area / K)
        # Level of the soft distance at the cell's own surface.  Without it a small cell,
        # whose elements sit closer together, would claim more than its share.
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        self.skin = np.empty(n)
        for i in range(n):
            d = np.hypot(rad[i] * np.cos(t)[:, None] - 0.86 * rad[i] * (rho * np.cos(phi))[None],
                         rad[i] * np.sin(t)[:, None] - 0.86 * rad[i] * (rho * np.sin(phi))[None])
            self.skin[i] = np.mean(-KAPPA * np.log(np.exp(-d / KAPPA).sum(1)))
        self.swell = np.ones(n)
        # Small cells in a crowded dish ruffle less, or the waves would pinch pieces off them
        self.waviness = min(1.0, math.sqrt(self.area.mean() / 7200.0))
        self.ruffle = rng.normal(0.0, RUFFLE_SD * self.waviness, (n, K, 2)) * 0.5
        # The cells grow from compact seeds until they fill the dish.  Placing them at full
        # size would trap elements behind a neighbour and tear pieces off a cell.
        self.ex = c[:, :1] + 0.3 * self.qx
        self.ey = c[:, 1:] + 0.3 * self.qy
        for i in range(480):
            size = np.full(n, 0.3 + 0.7 * min(1.0, i / 300.0))
            relax_elements(self.ex, self.ey, self.vx, self.vy, self.qx, self.qy, self.ruffle * size[:, None, None],
                           self.spacing, size, 0.25, W, H, 0.55, 0.7, 0.02)
        self.vx[:] = 0.0
        self.vy[:] = 0.0
        self.neigh = np.empty((n, N_NEIGH), dtype=np.int64)
        cell_neighbours(self.ex, self.ey, W, H, self.neigh)
        self.top = HEIGHT * np.exp(rng.normal(0.0, 0.10, n))
        self.top0 = self.top.copy()
        self.density = np.exp(rng.normal(0.0, 0.14, n))         # granularity / protein content
        self.swirl = np.zeros((n, 3))
        self.hub = np.zeros((n, 2))
        # Own metabolism: some cells store lipid, others burn it, and this drifts
        self.appetite = np.exp(rng.normal(0.0, 0.35, n))
        self.mood = rng.normal(0.0, 1.0, n)

    def _build_nuclei(self) -> None:
        rng = self.rng
        cell, off, r0 = [], [], []
        for i in range(self.n_cells):
            r = float(np.clip(0.268 * math.sqrt(self.area[i] / np.pi) * math.exp(rng.normal(0.0, 0.07)), 6.0, 22.0))
            if rng.random() < 0.24:             # a quarter of all hepatocytes are binucleate
                t = rng.uniform(0, np.pi)
                for s in (-1.0, 1.0):
                    cell.append(i)
                    off.append((1.18 * s * r * math.cos(t), 1.18 * s * r * math.sin(t)))
                    r0.append(0.90 * r * math.exp(rng.normal(0.0, 0.04)))
            else:
                cell.append(i)
                off.append(tuple(rng.normal(0.0, 0.22 * r, 2)))
                r0.append(r)
        m = len(cell)
        self.ncell = np.array(cell, dtype=np.int64)
        self.nfirst = np.searchsorted(self.ncell, np.arange(len(self.kind) + 1)).astype(np.int64)
        off = np.array(off).reshape(m, 2)
        self.nx = self.ex.mean(1)[self.ncell] + off[:, 0]
        self.ny = self.ey.mean(1)[self.ncell] + off[:, 1]
        self.nr = np.array(r0)
        self.nvx, self.nvy = np.zeros(m), np.zeros(m)
        self.nwander = np.zeros((m, 2))
        # Find a place inside the cell; a nucleus that does not fit is smaller
        for i in range(120):
            vx, vy = self._nuclear_velocity(0.3)
            self.nx += 0.3 * vx
            self.ny += 0.3 * vy
            if i >= 60:
                room = self.planes(self.nx, self.ny, self.ncell)[:, 0] - 2.0
                self.nr -= 0.05 * np.clip(self.nr - room, 0.0, None) * (self.nr > 7.5)
        # Outline: a circle with a few low harmonics; ``nfree`` = (relaxed, after contacts)
        th = 2 * np.pi * np.arange(N_ANG) / N_ANG
        form = np.ones((m, N_ANG))
        for k, sd in ((2, 0.050), (3, 0.020), (4, 0.012), (5, 0.008)):
            a, b = rng.normal(0.0, sd, (2, m, 1))
            form += a * np.cos(k * th) + b * np.sin(k * th)
        self.nform = form
        self.nfree = np.repeat((self.nr[:, None] * form)[..., None], 2, axis=2)
        self.nrad = self.nfree[..., 0].copy()
        self.nhalf = np.column_stack([0.42 * self.nr, self.nr])     # half height, nominal radius
        self.nz = 0.46 * self.top[self.ncell] + rng.normal(0.0, 0.8, m)
        self.nang = rng.uniform(0, 2 * np.pi, m)
        self.nspin = np.zeros(m)
        self.ntex = rng.random((m, 2))
        self.ndna = np.exp(rng.normal(0.0, 0.10, m)) * np.where(rng.random(m) < 0.18, 1.35, 1.0)
        # Nucleoli: (x, y, z) in units of the nuclear radius, radius in px
        cnt = rng.integers(1, MAX_NUCLEOLI, m)
        self.nucleoli = np.zeros((m, MAX_NUCLEOLI, 4))
        for i in range(m):
            for j in range(cnt[i]):
                for _ in range(30):
                    p = rng.uniform(-0.62, 0.62, 2)
                    if np.hypot(*p) < 0.62 and all(np.hypot(*(p - self.nucleoli[i, q, :2])) > 0.34 for q in range(j)):
                        break
                size = self.nr[i] * rng.uniform(0.11, 0.21) * (1.0 if j else 1.15) / math.sqrt(1.0 + 0.10 * cnt[i])
                self.nucleoli[i, j] = p[0], p[1], rng.uniform(-0.6, 0.6), size
        self.nucleoli_home = self.nucleoli[..., :3].copy()

    def _build_textures(self) -> None:
        rng = self.rng
        ny, nx = max(32, int(self.H) // 2), max(32, int(self.W) // 2)
        # Border warp (px): slow undulation plus fine interdigitation
        self._warps = [
            Churn((2.3 * noise_tile(rng, (ny, nx), 5.5) + 0.55 * noise_tile(rng, (ny, nx), 1.9)).astype(np.float32), 55.0, rng)
            for _ in range(2)]
        self.warp = self.waviness ** 2 * np.stack([w.now for w in self._warps])
        # Slow lateral variation of junctions, lumina and cytoplasm; world resolution / 2
        self.patchy = Churn(noise_tile(rng, (ny, nx), 4.5), 40.0, rng)
        self.lumen = Churn(noise_tile(rng, (ny, nx), 9.0), 70.0, rng)

    def _build_mitochondria(self) -> None:
        rng = self.rng
        per = np.round(MITO_PER_CELL * self.density[: self.n_cells]
                       * self.area[: self.n_cells] / self.area[: self.n_cells].mean()).astype(int)
        cell = np.repeat(np.arange(self.n_cells), per)
        x, y = self.random_points(cell, 1.5, peri=0.6)
        m = len(cell)
        self.mcell = cell
        d = np.hypot(self._dx(x[:, None] - self.ex[cell]), self._dy(y[:, None] - self.ey[cell]))
        w = np.exp(-d / (2.0 * KAPPA))
        self.mweight = w / w.sum(1, keepdims=True)
        self.mhome = np.column_stack([
            x - np.sum(self.mweight * self.ex[cell], 1), y - np.sum(self.mweight * self.ey[cell], 1)])
        self.mx, self.my = x.copy(), y.copy()
        self.mwob, self.mwobv = np.zeros((m, 2)), np.zeros((m, 2))
        self.mshove = np.zeros((m, 2))
        self.mspin, self.mspinv = np.zeros(m), np.zeros(m)
        # Mitochondria radiate loosely from the nucleus
        c = np.array([self._centre(i) for i in range(self.n_cells)])
        self.mang = np.arctan2(self._dy(y - c[cell, 1]), self._dx(x - c[cell, 0])) + rng.normal(0.0, 0.7, m)
        self.mhalf = np.column_stack([rng.gamma(3.5, 0.75, m) + 0.6, rng.uniform(0.55, 0.85, m)])
        self.mbend = rng.normal(0.0, 0.055, m)                  # curvature (1/px)
        self.mz = rng.uniform(0.2, 0.8, m)
        self.mdark = rng.uniform(0.35, 1.1, m)
        # Some are compact and dense: lysosomes, peroxisomes, residual bodies
        dense = rng.random(m) < 0.30
        self.mhalf[dense, 0] = rng.uniform(0.0, 0.5, dense.sum())
        self.mhalf[dense, 1] = rng.uniform(0.50, 0.95, dense.sum())
        self.mdark[dense] = rng.uniform(0.6, 1.7, dense.sum())

    # ── Small helpers ────────────────────────────────────────────────────────

    def _dx(self, d):
        return d - self.W * np.round(d / self.W)

    def _dy(self, d):
        return d - self.H * np.round(d / self.H)

    def _centre(self, i: int) -> tuple[float, float]:
        return float(self.ex[i].mean()), float(self.ey[i].mean())

    def planes(self, x, y, cell) -> np.ndarray:
        """Border distance, inward normal and cytoplasmic velocity at points of given cells."""
        out = np.empty((len(x), 5))
        border_planes(len(x), np.asarray(x, float), np.asarray(y, float), np.asarray(cell, np.int64),
                      self.ex, self.ey, self.vx, self.vy, self.skin, self.neigh, self.warp, self.W, self.H, out)
        return out

    def nuclear_clearance(self, x, y, cell) -> np.ndarray:
        """Distance of points from the closest nucleus of their cell (negative inside)."""
        out = np.full(len(x), 1e3)
        for k in range(len(self.nx)):
            m = np.flatnonzero(cell == self.ncell[k])
            dx, dy = self._dx(x[m] - self.nx[k]), self._dy(y[m] - self.ny[k])
            ang = np.arctan2(dy, dx) % (2 * np.pi)
            rad = np.interp(ang, 2 * np.pi * np.arange(N_ANG + 1) / N_ANG, np.append(self.nrad[k], self.nrad[k, 0]))
            out[m] = np.minimum(out[m], np.hypot(dx, dy) - rad)
        return out

    def random_points(self, cell: np.ndarray, r, peri: float = 0.0, hubs: np.ndarray | None = None):
        """Random cytoplasmic positions with room for radius ``r``; ``peri`` favours the nucleus."""
        rng = self.rng
        cell = np.asarray(cell, np.int64)
        r = np.broadcast_to(np.asarray(r, float), cell.shape)
        x, y = np.empty(len(cell)), np.empty(len(cell))
        best = np.full(len(cell), -1e9)
        todo = np.arange(len(cell))
        for trial in range(24):
            c, rr = cell[todo], r[todo]
            k = rng.integers(0, K, len(todo))
            spread = 0.62 * self.spacing[c]
            px = self.ex[c, k] + rng.normal(0.0, 1.0, len(todo)) * spread
            py = self.ey[c, k] + rng.normal(0.0, 1.0, len(todo)) * spread
            if hubs is not None:
                near = rng.random(len(todo)) < 0.6
                h = hubs[c, rng.integers(0, hubs.shape[1], len(todo))]
                px = np.where(near, h[:, 0] + rng.normal(0.0, 9.0, len(todo)), px)
                py = np.where(near, h[:, 1] + rng.normal(0.0, 9.0, len(todo)), py)
            room = np.minimum(self.planes(px, py, c)[:, 0], self.nuclear_clearance(px, py, c)) - rr
            want = 1.0 if trial < 16 else -0.5
            if peri > 0.0:
                far = np.maximum(self.nuclear_clearance(px, py, c), 0.0)
                room = np.where(rng.random(len(todo)) < 1.0 - peri + peri * np.exp(-far / 14.0), room, -1e9)
            take = room > best[todo]
            sel = todo[take]
            x[sel], y[sel], best[sel] = px[take], py[take], room[take]
            todo = todo[best[todo] < want]
            if len(todo) == 0:
                break
        lost = np.flatnonzero(best < -1e8)
        if len(lost):
            x[lost], y[lost] = self.ex[cell[lost], 0], self.ey[cell[lost], 0]
        return x, y

    # ── Droplet bookkeeping ──────────────────────────────────────────────────

    _FLOATS = ("x", "y", "z", "r", "dvx", "dvy", "dvz", "ax", "ay", "run_t", "run_len", "run_v",
               "run_x", "run_y", "mate_r0", "mate_len", "mate_t", "goal", "taste", "stain", "tint")

    def _clear_droplets(self) -> None:
        for name in self._FLOATS:
            setattr(self, name, np.zeros(0))
        self.cell = np.zeros(0, dtype=np.int64)
        self.mate = np.zeros(0, dtype=np.int64)
        self.uid = np.zeros(0, dtype=np.int64)
        self._next_uid = 1
        self._births = np.zeros(len(self.kind))

    def add_droplets(self, cell, x, y, r, goal=None) -> None:
        """Insert droplets of radius ``r``; ``goal`` > r lets newborn ones grow up quickly."""
        rng = self.rng
        m = len(x)
        if m == 0:
            return
        cell = np.asarray(cell, np.int64)
        r = np.broadcast_to(np.asarray(r, float), (m,)).copy()
        top = np.maximum(0.8 * self.top[cell], 2 * r + 1.4)
        new = dict.fromkeys(self._FLOATS)
        for k in new:
            new[k] = np.zeros(m)
        new.update(
            x=np.asarray(x, float).copy(), y=np.asarray(y, float).copy(), r=r,
            z=r + 0.7 + rng.random(m) * np.maximum(top - 2 * r - 1.4, 0.0),
            ax=np.asarray(x, float).copy(), ay=np.asarray(y, float).copy(),
            goal=np.zeros(m) if goal is None else np.asarray(goal, float),
            taste=np.exp(rng.normal(0.0, 0.45, m)),         # how eagerly it takes up or loses lipid
            stain=np.exp(rng.normal(0.0, 0.13, m)),         # dye loading
            tint=rng.normal(0.0, 1.0, m),
        )
        for k, v in new.items():
            setattr(self, k, np.concatenate([getattr(self, k), v]))
        self.cell = np.concatenate([self.cell, cell])
        self.mate = np.concatenate([self.mate, np.full(m, -1, dtype=np.int64)])
        self.uid = np.concatenate([self.uid, np.arange(self._next_uid, self._next_uid + m)])
        self._next_uid += m

    def populate(self, normal_n=(1, 5), steatotic_n=(15, 40), steatotic_fraction=0.4,
                 radius=(3.0, 8.0), macro_fraction=0.15) -> None:
        """Fill the cells with droplets, each cell according to its own phenotype.

        Lean cells hold a few small droplets, steatotic ones many; ``macro_fraction`` of
        the latter are macrovesicular: one to three giant droplets and few others.  On top
        of these counted droplets every cell carries a dusting of tiny ones near the
        diffraction limit, as real hepatocytes do.
        """
        rng = self.rng
        self._clear_droplets()
        nc = self.n_cells
        lo, hi = map(float, radius)
        self.fatty = np.zeros(len(self.kind), dtype=bool)
        self.fatty[rng.permutation(nc)[: int(round(float(steatotic_fraction) * nc))]] = True
        rel = np.sqrt(self.area / self.area[:nc].mean())
        cells, radii = [], []
        for c in range(nc):
            if self.fatty[c]:
                n = int(rng.integers(steatotic_n[0], steatotic_n[1] + 1))
                if rng.random() < macro_fraction:
                    big = rng.uniform(1.25, 1.75, int(rng.integers(1, 4))) * hi
                    rest = lo * np.exp(rng.normal(-0.25, 0.35, max(n // 3 - len(big), 0)))
                    r = np.concatenate([big, rest])
                else:
                    # Every cell has its own typical droplet size
                    mid = lo * (hi / lo) ** rng.beta(1.3, 2.4)
                    r = np.clip(mid * np.exp(rng.normal(-0.08, 0.38, n)), 0.35 * lo, 1.15 * hi)
                tiny = int(rng.integers(28, 70))
            else:
                n = int(rng.integers(normal_n[0], normal_n[1] + 1))
                r = np.clip(lo * np.exp(rng.normal(-0.55, 0.32, n)), 0.3 * lo, hi)
                tiny = int(rng.integers(8, 28))
            r = r * min(float(rel[c]), 1.15)
            # A cell can hold only so much fat before it bursts
            v = np.sum(4.19 * r ** 3) / (self.area[c] * 0.8 * self.top0[c])
            r *= min(1.0, (0.36 / max(v, 1e-9)) ** (1.0 / 3.0))
            r = np.concatenate([r, np.clip(np.exp(rng.normal(-0.10, 0.38, tiny)), 0.45, 2.2)])
            radii.append(r)
            cells.append(np.full(len(r), c, dtype=np.int64))
        cell, r = np.concatenate(cells), np.concatenate(radii)
        order = np.argsort(-r, kind="stable")       # large ones choose their place first
        cell, r = cell[order], r[order]
        # Two or three gathering places per cell, near the nucleus: droplets cluster
        hubs = np.empty((len(self.kind), 3, 2))
        for h in range(3):
            hubs[:, h, 0], hubs[:, h, 1] = self.ex.mean(1), self.ey.mean(1)
            hubs[:nc, h, 0], hubs[:nc, h, 1] = self.random_points(np.arange(nc), 5.0, peri=0.8)
        x, y = self.random_points(cell, r, hubs=hubs)
        self.add_droplets(cell, x, y, r)
        fat = self.lipid_volume()
        self.top = self.top0 * np.minimum(1.0 + 1.2 * fat, 1.45)
        self.swell = np.minimum(1.0 + 0.30 * fat, 1.12)
        self.settle()

    def _drop(self, gone: np.ndarray) -> None:
        keep = np.flatnonzero(~gone)
        new_index = np.full(len(gone) + 1, -1, dtype=np.int64)
        new_index[keep] = np.arange(len(keep))
        mate = new_index[self.mate[keep]]       # mate -1 maps to the extra last entry
        for name in self._FLOATS + ("cell", "uid"):
            setattr(self, name, getattr(self, name)[keep])
        self.mate = mate

    def _by_cell(self) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(self.cell, kind="stable")
        first = np.searchsorted(self.cell[order], np.arange(len(self.kind) + 1))
        return first.astype(np.int64), order.astype(np.int64)

    def lipid_volume(self) -> np.ndarray:
        """Lipid per cell in units of the cell's own volume."""
        v = np.bincount(self.cell, weights=4.19 * self.r ** 3, minlength=len(self.kind))
        return v / (self.area * 0.8 * self.top0)

    def settle(self, seconds: float = 6.0) -> None:
        """Let freshly placed droplets push each other apart before the first image."""
        keep = self.transfers
        self._move_droplets(seconds, np.zeros(len(self.x)), transfer=0.0, calm=True)
        self.transfers = keep
        self.dvx[:] = self.dvy[:] = self.dvz[:] = 0.0
        self.ax[:], self.ay[:] = self.x, self.y
        self._move_mitochondria(4.0)

    # ── Dynamics ─────────────────────────────────────────────────────────────

    def step(self, dt: float, lipogenic: float, lipolytic: float, metabolism: float = 1.0) -> None:
        """Advance by ``dt`` seconds of biological time.

        ``lipogenic`` / ``lipolytic`` (0..1) are the drug levels in the medium and
        ``metabolism`` scales how fast enzymes and motors work.
        """
        if dt <= 0.0:
            return
        rng = self.rng
        # The drug needs a few seconds to act and to wash out again
        a = 1.0 - math.exp(-dt / 4.0)
        self.lipogenic += a * (lipogenic - self.lipogenic)
        self.lipolytic += a * (lipolytic - self.lipolytic)

        left = dt
        while left > 1e-9:
            h = min(left, 1.0)
            self._move_cells(h)
            self._move_droplets(h, self._growth(h, metabolism), transfer=metabolism * (1.0 - 0.8 * self.lipolytic))
            self._move_mitochondria(h)
            left -= h
        for t in (*self._warps, self.patchy, self.lumen):
            t.step(dt)
        self.warp = self.waviness ** 2 * np.stack([w.now for w in self._warps])
        a = math.exp(-dt / 240.0)
        self.mood = self.mood * a + math.sqrt(1.0 - a * a) * rng.standard_normal(len(self.mood))
        self.time += dt

    def _move_cells(self, h: float) -> None:
        rng = self.rng
        a = math.exp(-h / RUFFLE_TAU)
        self.ruffle = self.ruffle * a + math.sqrt(1 - a * a) * RUFFLE_SD * self.waviness * rng.standard_normal(self.ruffle.shape)
        # A cell that fills up with fat swells, in height more than in area
        fat = self.lipid_volume()
        s = 1.0 - math.exp(-h / 8.0)
        self.swell += s * (np.minimum(1.0 + 0.30 * fat, 1.12) - self.swell)
        self.top += s * (self.top0 * np.minimum(1.0 + 1.2 * fat, 1.45) - self.top)
        relax_elements(self.ex, self.ey, self.vx, self.vy, self.qx, self.qy, self.ruffle,
                       self.spacing, self.swell, h, self.W, self.H, 0.30, SHAPE_RATE, 1.0 / PLASTIC_TAU)
        cell_neighbours(self.ex, self.ey, self.W, self.H, self.neigh)
        # Slow swirling of the cytoplasm: angular velocity (rad/s) and drift (px/s)
        b = math.exp(-h / 12.0)
        self.swirl = self.swirl * b + math.sqrt(1 - b * b) * np.array([0.0030, 0.09, 0.09]) * rng.standard_normal(self.swirl.shape)

        m = len(self.nx)
        c = math.exp(-h / 6.0)
        self.nwander = self.nwander * c + math.sqrt(1 - c * c) * 0.10 * rng.standard_normal((m, 2))
        vx, vy = self._nuclear_velocity(h)
        self._nuclear_drift = np.column_stack([vx, vy])
        self.nspin = self.nspin * c + math.sqrt(1 - c * c) * 0.006 * rng.standard_normal(m)
        self.nang += h * self.nspin
        q = math.exp(-h / 40.0)
        d = self.nucleoli[..., :3] - self.nucleoli_home
        self.nucleoli[..., :3] = self.nucleoli_home + d * q + math.sqrt(1 - q * q) * 0.05 * rng.standard_normal(d.shape)
        self.nz += (1.0 - math.exp(-h / 6.0)) * (0.46 * self.top[self.ncell] - self.nz)

    def _nuclear_velocity(self, h: float) -> tuple[np.ndarray, np.ndarray]:
        """Nuclei are carried by the cytoplasm, wander a little, stay clear of border and twin."""
        p = self.planes(self.nx, self.ny, self.ncell)
        lack = np.maximum(self.nr * 0.98 + 3.0 - p[:, 0], 0.0) * (1.0 - math.exp(-h / 2.5)) / h
        cx, cy = self.ex.mean(1)[self.ncell], self.ey.mean(1)[self.ncell]
        vx = p[:, 3] + self.nwander[:, 0] + lack * p[:, 1] + 0.010 * self._dx(cx - self.nx)
        vy = p[:, 4] + self.nwander[:, 1] + lack * p[:, 2] + 0.010 * self._dy(cy - self.ny)
        for i in np.flatnonzero(np.diff(self.nfirst) > 1):
            k = self.nfirst[i]
            dx, dy = float(self._dx(self.nx[k + 1] - self.nx[k])), float(self._dy(self.ny[k + 1] - self.ny[k]))
            d = math.hypot(dx, dy) + 1e-6
            f = max(self.nr[k] + self.nr[k + 1] + 1.0 - d, 0.0) * 0.2
            vx[k] -= f * dx / d
            vy[k] -= f * dy / d
            vx[k + 1] += f * dx / d
            vy[k + 1] += f * dy / d
        return vx, vy

    def _growth(self, h: float, metabolism: float) -> np.ndarray:
        """Radial growth rate of every droplet (px/s); also creates new droplets."""
        rng = self.rng
        fat = self.lipid_volume()
        room = np.clip(1.0 - fat / 0.42, 0.0, 1.0)             # a cell can only hold so much
        gen = self.lipogenic * self.appetite * room
        lys = self.lipolytic * np.sqrt(self.appetite)
        # Resting cells hover around their own set point
        rest = 0.0045 * self.mood * np.where(self.mood > 0.0, room, 1.0) * (1.0 - max(self.lipogenic, self.lipolytic))
        size = self.r / (self.r + 1.0)
        rate = metabolism * self.taste * size * (0.062 * gen - 0.058 * lys + rest)[self.cell]
        # Newborn droplets are filled by the ER until they reach their first size
        young = self.goal > self.r
        rate = np.where(young, np.maximum(rate, 0.0) + metabolism * 0.22 * (1.0 - 0.6 * self.lipolytic), rate)
        self.goal[~young] = 0.0
        # The smallest ones are recycled, which balances the birth of new ones
        rate -= np.where(~young & (self.r < 1.0), 0.010 * metabolism * (1.0 - self.lipogenic), 0.0)

        n = len(self.kind)
        birth = metabolism * (0.035 + 1.15 * gen + 0.16 * lys * np.minimum(fat * 12.0, 1.0)) * self.area / self.area[: self.n_cells].mean()
        birth[self.n_cells:] = 0.0
        self._births += rng.poisson(birth * h)
        cell = np.repeat(np.arange(n), self._births.astype(np.int64))
        self._births[:] = 0
        if len(cell) and len(self.x) < 9000:
            x, y = self.random_points(cell, 0.5, peri=0.5)
            goal = np.exp(rng.normal(math.log(1.15), 0.32, len(cell)))
            self.add_droplets(cell, x, y, np.full(len(cell), R_BORN + 0.01), goal)
            rate = np.concatenate([rate, np.full(len(cell), 0.22 * metabolism)])
        return rate

    def _move_droplets(self, dt: float, rate: np.ndarray, transfer: float, calm: bool = False) -> None:
        rng = self.rng
        W, H = self.W, self.H
        n = len(self.x)
        nsub = max(1, int(math.ceil(dt / H_MAX - 1e-9)))
        h = dt / nsub
        if not hasattr(self, "_nuclear_drift"):
            self._nuclear_drift = np.zeros((len(self.nx), 2))
        for i in range(len(self.kind)):
            self.hub[i] = (self.nx[self.nfirst[i]], self.ny[self.nfirst[i]]) if i < self.n_cells else self._centre(i)
        first, order = self._by_cell()
        ia, ib = np.empty(30 * n + 64, np.int64), np.empty(30 * n + 64, np.int64)
        border = np.empty((n, 5))
        for s in range(nsub):
            if n and s % 4 == 0:
                border_planes(n, self.x, self.y, self.cell, self.ex, self.ey, self.vx, self.vy, self.skin, self.neigh, self.warp, W, H, border)
                if calm:
                    border[:, 3:] = 0.0
                bx0, by0 = self.x.copy(), self.y.copy()
                npair = droplet_pairs(first, order, self.x, self.y, self.r, 2.5, W, H, ia, ib)
            self.nvx, self.nvy = self._nuclear_drift[:, 0].copy(), self._nuclear_drift[:, 1].copy()
            if n:
                noise = rng.standard_normal((n, 3), dtype=np.float32) * (0.15 if calm else 1.0)
                uni = rng.random((n, 6), dtype=np.float32)
                if calm:
                    uni[:] = 1.0
                self.transfers += advance_droplets(
                    h, n, self.x, self.y, self.z, self.r, self.dvx, self.dvy, self.dvz, self.ax, self.ay, self.cell, rate,
                    self.run_t, self.run_len, self.run_v, self.run_x, self.run_y,
                    self.mate, self.mate_r0, self.mate_len, self.mate_t,
                    border, bx0, by0, self.top, self.swirl * (0.0 if calm else 1.0), self.hub, npair, ia, ib,
                    self.nfirst, self.nx, self.ny, self.nz, self.nvx, self.nvy, self.nrad, self.nfree, self.nhalf,
                    noise, uni, float(transfer), W, H)
            relax_outlines(h, self.nrad, self.nfree, self.nhalf)
            top_v = 1.2      # px/s, the nucleus is sluggish
            sp = np.hypot(self.nvx, self.nvy) + 1e-9
            f = h * np.minimum(1.0, top_v / sp)
            self.nx += f * self.nvx
            self.ny += f * self.nvy
        gone = (self.r <= R_BORN) & (self.goal <= self.r)
        if gone.any():
            # A partner that vanishes releases whoever was docked to it
            lost = np.isin(self.mate, np.flatnonzero(gone))
            self.mate[lost] = -1
            self._drop(gone)

    def _move_mitochondria(self, dt: float) -> None:
        first, order = self._by_cell()
        tau = 1.6
        decay = math.exp(-dt / tau)
        advance_mitochondria(
            decay, math.sqrt(1 - decay * decay), 1.0 - math.exp(-dt / 0.6),
            self.mx, self.my, self.mhome, self.mweight, self.mwob, self.mwobv, self.mshove, self.mspin, self.mspinv, self.mang,
            self.mhalf, self.mcell, self.ex, self.ey, first, order, self.x, self.y, self.r, self.z,
            self.nfirst, self.nx, self.ny, self.nrad,
            self.rng.standard_normal((len(self.mx), 3), dtype=np.float32), self.W, self.H)
