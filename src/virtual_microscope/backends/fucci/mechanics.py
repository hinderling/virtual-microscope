"""Compiled kernels: cells push, pull and squeeze each other, nuclei dent where they meet.

All loops are overdamped (cells have no inertia) and every relaxation is written as an exponential,
so the result does not depend on the length of the time step.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

N_RAY = 40                 # rays that describe the outline of a nucleus
N_WANDER = 32              # slow independent movements per cell (see ``wander``)
TAU = 2.0 * math.pi

# Channels of ``wander``
W_LOBE = 0                 # 0-5    three outline modes of the cell body
W_NUC = 6                  # 6-13   four outline modes of the nucleus
W_OFF = 14                 # 14-15  place of the nucleus in the cell
W_SPIN = 16                # 16     rotation of the nucleus
W_TURN = 17                # 17     change of the crawling direction
W_NUCLEOLI = 18            # 18-27  places of the nucleoli
W_SPINDLE = 28             # 28     rocking of the spindle
W_DEPTH = 29               # 29     height of the nucleus


@njit(cache=True, nogil=True)
def wander(t, freq, phase, out):
    """Two incommensurate waves per channel: smooth, never repeating, independent of the time step."""
    for k in range(freq.shape[0]):
        for c in range(freq.shape[1]):
            f = freq[k, c]
            out[k, c] = 0.75 * (math.sin(f * t + phase[k, c]) + math.sin(0.618 * f * t + 2.399 * phase[k, c] + 1.0))


@njit(cache=True, nogil=True)
def push_bodies(dt, W, H, n, here, x, y, vx, vy, pol, speed, turn, R, rnd, e1, e2, sep, axc, axs, press, elong, ease):
    """Contacts between cell bodies.  A dividing cell consists of two lobes.

    Neighbours hold on to each other over short gaps, resist being squeezed, and are flattened
    against each other.  Rounded cells are stiff and let go of their neighbours.  ``ease`` (0 to 1) is
    the freedom of a cell to move: newborn sisters take over their own motion little by little.
    """
    fx, fy, stiff = np.zeros(n), np.zeros(n), np.zeros(n)
    load, s1, s2 = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        if here[i] <= 0.02:
            continue
        li = 2 if sep[i] > 0.05 else 1
        for j in range(i + 1, n):
            if here[j] <= 0.02:
                continue
            dx0, dy0 = x[j] - x[i], y[j] - y[i]
            dx0 -= W * math.floor(dx0 / W + 0.5)
            dy0 -= H * math.floor(dy0 / H + 0.5)
            reach = 1.45 * (R[i] + R[j]) + sep[i] + sep[j] + 8.0
            if dx0 * dx0 + dy0 * dy0 > reach * reach:
                continue
            lj = 2 if sep[j] > 0.05 else 1
            for a in range(li):
                sa = (2 * a - 1) * sep[i] if li == 2 else 0.0
                for b in range(lj):
                    sb = (2 * b - 1) * sep[j] if lj == 2 else 0.0
                    dx = dx0 + sb * axc[j] - sa * axc[i]
                    dy = dy0 + sb * axs[j] - sa * axs[i]
                    d = math.sqrt(dx * dx + dy * dy) + 1e-6
                    nx, ny = dx / d, dy / d
                    c2, s = nx * nx - ny * ny, 2.0 * nx * ny
                    ri = R[i] * (1.0 + (e1[i] * c2 + e2[i] * s) * (1.0 - rnd[i])) * here[i]
                    rj = R[j] * (1.0 + (e1[j] * c2 + e2[j] * s) * (1.0 - rnd[j])) * here[j]
                    rest = (ri + rj) * (0.86 + 0.045 * (rnd[i] + rnd[j]))
                    gap = d - rest
                    if gap < 0.0:
                        f = -0.34 * gap * (1.0 - gap / 7.0)
                        kk = 0.34 * (1.0 - 2.0 * gap / 7.0)
                        load[i] += -gap / rest
                        load[j] += -gap / rest
                    elif gap < 8.0:
                        q = 1.0 - gap / 8.0
                        hold = (1.0 - 0.85 * rnd[i]) * (1.0 - 0.85 * rnd[j]) * here[i] * here[j]
                        f = -0.16 * gap * q * q * hold
                        kk = 0.16 * hold
                    else:
                        continue
                    fx[i] -= f * nx
                    fy[i] -= f * ny
                    fx[j] += f * nx
                    fy[j] += f * ny
                    stiff[i] += kk
                    stiff[j] += kk
                    s1[i] += f * c2
                    s2[i] += f * s
                    s1[j] += f * c2
                    s2[j] += f * s
    kv, kp = 1.0 - math.exp(-dt / 0.7), 1.0 - math.exp(-dt / 2.5)
    ke = 1.0 - math.exp(-dt / 3.0)
    for i in range(n):
        if here[i] <= 0.02:
            press[i] += (0.0 - press[i]) * kp
            continue
        # Crawling: persistent, turning slowly, drawn along by the neighbours' push
        v = math.hypot(vx[i], vy[i])
        pol[i] += turn[i] * dt
        if v > 1e-3:
            pol[i] += 0.9 * min(v, 0.5) * math.sin(math.atan2(vy[i], vx[i]) - pol[i]) * dt
        go = speed[i] * (1.0 - rnd[i]) * here[i]
        damp = (1.0 - math.exp(-stiff[i] * dt)) / (stiff[i] * dt) if stiff[i] * dt > 1e-6 else 1.0
        ux = (go * math.cos(pol[i]) + fx[i] * damp) * ease[i]
        uy = (go * math.sin(pol[i]) + fy[i] * damp) * ease[i]
        vx[i] += (ux - vx[i]) * kv
        vy[i] += (uy - vy[i]) * kv
        x[i] = (x[i] + ux * dt) % W
        y[i] = (y[i] + uy * dt) % H
        press[i] += (load[i] - press[i]) * kp
        # Squeezed along one axis, a cell gets shorter there and longer across; crawling stretches it
        own = elong[i] * (1.0 + 0.6 * max(0.0, 1.0 - press[i] / 0.15))
        g1 = -0.20 * s1[i] + own * math.cos(2.0 * pol[i])
        g2 = -0.20 * s2[i] + own * math.sin(2.0 * pol[i])
        m = math.hypot(g1, g2)
        if m > 0.38:
            g1, g2 = g1 * 0.38 / m, g2 * 0.38 / m
        e1[i] += (g1 - e1[i]) * ke
        e2[i] += (g2 - e2[i]) * ke


@njit(cache=True, nogil=True)
def ray(nr, k, angle):
    """Radius of nucleus ``k`` in the direction ``angle`` of its own frame (Catmull-Rom)."""
    a = angle * (N_RAY / TAU)
    i = math.floor(a)
    t = a - i
    i = int(i) % N_RAY
    p0, p1 = nr[k, (i - 1) % N_RAY], nr[k, i]
    p2, p3 = nr[k, (i + 1) % N_RAY], nr[k, (i + 2) % N_RAY]
    return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))


@njit(cache=True, nogil=True)
def push_nuclei(dt, W, H, n, firm, wx, wy, nx, ny, nz, ang, nr, dent, tx, ty, tz, R, rnd, ease):
    """Nuclei are held loosely by their cells, push each other aside, dent, or slide over each other."""
    k0, kz = 1.0 - math.exp(-dt / 2.2), 1.0 - math.exp(-dt / 6.0)
    kd = math.exp(-dt / 2.0)
    for i in range(n):
        if firm[i] <= 0.0:
            continue
        lim = 0.45 * R[i]
        nx[i] += (tx[i] * lim - nx[i]) * k0 * ease[i]
        ny[i] += (ty[i] * lim - ny[i]) * k0 * ease[i]
        nz[i] += (tz[i] - nz[i]) * kz
        for q in range(N_RAY):
            dent[i, q] *= kd
    rate = 1.0 - math.exp(-dt / 0.6)
    for i in range(n):
        if firm[i] <= 0.0:
            continue
        for j in range(i + 1, n):
            if firm[j] <= 0.0:
                continue
            dx, dy = wx[j] - wx[i], wy[j] - wy[i]
            dx -= W * math.floor(dx / W + 0.5)
            dy -= H * math.floor(dy / H + 0.5)
            d2 = dx * dx + dy * dy
            if d2 > 900.0:
                continue
            d = math.sqrt(d2) + 1e-6
            th = math.atan2(dy, dx)
            lap = ray(nr, i, th - ang[i]) + ray(nr, j, th + math.pi - ang[j]) + 0.5 - d
            if lap <= 0.0:
                continue
            dz = nz[j] - nz[i]
            level = firm[i] * firm[j] / (1.0 + (dz / 2.4) ** 2)      # nuclei at different heights pass
            move = min(0.42 * lap * level * rate, 1.0)
            ux, uy = dx / d, dy / d
            nx[i] -= move * ux
            ny[i] -= move * uy
            nx[j] += move * ux
            ny[j] += move * uy
            up = 0.16 * lap * firm[i] * firm[j] * dt * (1.0 if dz >= 0.0 else -1.0)
            nz[i] -= up
            nz[j] += up
            # Every ray that ends inside the other nucleus is pressed back
            for a, b, sx, sy in ((i, j, dx, dy), (j, i, -dx, -dy)):
                for q in range(N_RAY):
                    w = ang[a] + q * (TAU / N_RAY)
                    r = nr[a, q]
                    px, py = r * math.cos(w) - sx, r * math.sin(w) - sy
                    inside = ray(nr, b, math.atan2(py, px) - ang[b]) - math.hypot(px, py) + 0.25
                    if inside > 0.0:
                        dent[a, q] = min(dent[a, q] + 0.5 * inside * level * rate, 0.42 * r)


@njit(cache=True, nogil=True)
def shape_nuclei(n, show, area, strain1, strain2, ang, modes, amp, dent, nr):
    """Outline of every nucleus: an ellipse, slow folds and lobes, and the dents of its neighbours."""
    for k in range(n):
        if show[k] <= 0.0:
            continue
        rbar = math.sqrt(area[k] / math.pi)
        total = 0.0
        for q in range(N_RAY):
            a = q * (TAU / N_RAY)
            w = a + ang[k]
            c, s = math.cos(a), math.sin(a)
            c2, s2 = c * c - s * s, 2.0 * c * s
            c3, s3 = c2 * c - s2 * s, c2 * s + s2 * c
            c4, s4 = c2 * c2 - s2 * s2, 2.0 * c2 * s2
            c5, s5 = c4 * c - s4 * s, c4 * s + s4 * c
            f = strain1[k] * math.cos(2.0 * w) + strain2[k] * math.sin(2.0 * w)
            f += amp[k] * (0.105 * (modes[k, 0] * c2 + modes[k, 1] * s2) + 0.034 * (modes[k, 2] * c3 + modes[k, 3] * s3)
                           + 0.021 * (modes[k, 4] * c4 + modes[k, 5] * s4) + 0.013 * (modes[k, 6] * c5 + modes[k, 7] * s5))
            r = rbar * math.exp(f) - dent[k, q]
            nr[k, q] = r
            total += r * r
        scale = rbar / math.sqrt(total / N_RAY)      # pressed in at one side, it bulges at the others
        for q in range(N_RAY):
            nr[k, q] *= scale
