"""Mechanics and dynamics of a living mitochondrial network.

A mitochondrion is a chain or a small graph of nodes (at most three bonds each) with a radius, a
height in the cell, a dye content and a membrane potential.  Everything seen in the image follows
from a few local rules, integrated in short substeps:

* **Mechanics** (overdamped): bonds keep the tubule's length, bending stiffness keeps it smooth,
  the cytoplasm stirs and rattles it, tubules that meet push each other aside unless they pass at
  different heights, the cell edge and the nucleus are walls.
* **Transport**: motors take one tip along the microtubules; the rest of the tubule follows it on
  the same path.
* **Fission**: a neck forms over a few seconds (some open again), then the tubule parts there and
  the two pointed ends round up and recoil.
* **Fusion**: a tip that comes near a neighbour docks, stays in contact, and a narrow bridge widens
  until the lumen is common.  Dye and potential then mix through it.
* **Tubulation**: motors pull thin tubules out of the side or tip of a mitochondrion; they either
  slip back or fuse with another mitochondrion and thicken into a new branch.
* **Uncoupling**: without membrane potential fusion stops, tubules shorten and swell, necks break,
  middle-sized pieces curl up and close into rings.

Topology changes only where they cannot be seen: a tubule is cut where its radius has shrunk to
nothing, a new bond starts with zero weight, nodes are inserted on the curve that is already drawn.

Units: world px (6 px are about 1 um) and seconds.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from .cells import CELL, F_H, F_IN, F_NUC, F_TX, F_TY, PAD, Cells, smooth_noise

# Float columns of a node
(X, Y, Z, UX, UY, R, R0, WOB, L, C, P, PI, FT, NK, ZF, RUN, RUNT, HX, HY, REF, KAP, PB, PBT, TEX, DOCKT, FADE) = range(26)
NF = 26
# Integer columns
KIND, CELLID, COMP, SIZE, TOW, MODE, NKS, DOCK, OVER, KS = range(10)
NG = 10
MITO, VESICLE, DROPLET = 1, 2, 3
M_REST, M_GROW, M_RETRACT, M_SHAFT = 0, 1, 2, 3        # tubulation: resting, growing tip, retracting tip, shaft
N_OPEN, N_CLOSING, N_TRYING, N_REOPEN = 0, 1, 2, 3     # neck: none, going to cut, will not make it, relaxing
LEADER = -2                                            # TOW of the tip that leads a run

# Environment
E_PSI, E_FIS, E_FUS, E_MOVE, E_SHORT, E_CURL, E_BREAK, E_MASS = range(8)
ENV_REST = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])

EV_FISSION, EV_FUSION, EV_FLICKER, EV_TUBULE, EV_PEARL = range(5)
EVENT_NAMES = ("fission", "fusion", "depolarization", "tubulation", "pearling")

SPACING = 4.0            # resting distance of nodes
CALIBER = 1.55           # typical radius
THIN = 0.50              # radius of a pulled tubule
SUBSTEP = 0.2            # longest internal step (s)
HASH = 7.0               # contact grid
FLOW_N = 128             # flow tile
HOME = 0.80              # F_IN below which organelles are pushed back: lamellipodia stay empty

K_BOND, K_BEND, K_PUSH = 6.0, 4.5, 10.5       # rates of the restoring forces (1/s)
K_TRACK = 0.26           # rate at which tubules settle along the microtubules (1/s)
V_RUN, V_TUBE, V_DOCK = 4.6, 6.0, 2.6        # px/s
RATE_FISSION = 3.6e-4    # per node and second
RATE_DOCK = 0.042        # per tip and second, if a partner is in reach
RATE_RUN = 0.017         # per tip and second
RATE_TUBE = 0.0050       # per mitochondrion and second
RATE_FLICKER = 0.0030
RATE_PEARL = 0.0014
T_NECK, T_OPEN = 3.4, 2.6


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _u(s):
    """Uniform random number in [0, 1); xorshift64* kept in ``s`` so that a seed fixes everything."""
    x = s[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    s[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * 1.1102230246251565e-16


@njit(cache=True, nogil=True)
def _gauss(s):
    return (_u(s) + _u(s) + _u(s) + _u(s) - 2.0) * 1.7320508


@njit(cache=True, nogil=True)
def _sample(a, k, x, y, c):
    """Bilinear value of field ``c`` of cell ``k`` at a world position."""
    n = a.shape[1]
    u = min(max((x + PAD) / CELL - 0.5, 0.0), n - 1.001)
    v = min(max((y + PAD) / CELL - 0.5, 0.0), n - 1.001)
    i, j = int(u), int(v)
    u -= i
    v -= j
    return ((a[k, j, i, c] * (1 - u) + a[k, j, i + 1, c] * u) * (1 - v)
            + (a[k, j + 1, i, c] * (1 - u) + a[k, j + 1, i + 1, c] * u) * v)


@njit(cache=True, nogil=True)
def _deg(nb, i):
    return (nb[i, 0] >= 0) + (nb[i, 1] >= 0) + (nb[i, 2] >= 0)


@njit(cache=True, nogil=True)
def _bonded(nb, i, j):
    return nb[i, 0] == j or nb[i, 1] == j or nb[i, 2] == j


@njit(cache=True, nogil=True)
def _link(nb, ew, a, b, w):
    ka, kb = _deg(nb, a), _deg(nb, b)
    if ka > 2 or kb > 2 or a == b or _bonded(nb, a, b):
        return False
    nb[a, ka], nb[b, kb] = b, a
    ew[a, ka], ew[b, kb] = w, w
    return True


@njit(cache=True, nogil=True)
def _drop(nb, ew, a, b):
    """Remove ``b`` from the bonds of ``a``, keeping the used slots in front."""
    for k in range(3):
        if nb[a, k] == b:
            for q in range(k, 2):
                nb[a, q], ew[a, q] = nb[a, q + 1], ew[a, q + 1]
            nb[a, 2], ew[a, 2] = -1, 0.0
            return


@njit(cache=True, nogil=True)
def _swap(nb, a, old, new):
    for k in range(3):
        if nb[a, k] == old:
            nb[a, k] = new
            return


@njit(cache=True, nogil=True)
def _clone(f, g, nb, ew, meta, free, i):
    """New node with the properties of ``i`` and no bonds; -1 when the table is full."""
    if meta[1] > 0:
        meta[1] -= 1
        j = free[meta[1]]
    elif meta[0] < f.shape[0]:
        j = meta[0]
        meta[0] += 1
    else:
        return -1
    f[j] = f[i]
    g[j] = g[i]
    nb[j], ew[j] = -1, 0.0
    g[j, DOCK], g[j, TOW], g[j, NKS], g[j, MODE] = -1, -1, N_OPEN, M_REST
    f[j, RUN], f[j, RUNT] = 0.0, 0.0
    meta[2] = 1
    return j


@njit(cache=True, nogil=True)
def _kill(g, nb, ew, meta, free, i):
    for k in range(3):
        if nb[i, k] >= 0:
            _drop(nb, ew, nb[i, k], i)
    nb[i], ew[i] = -1, 0.0
    g[i, KIND] = 0
    free[meta[1]] = i
    meta[1] += 1
    meta[2] = 1


@njit(cache=True, nogil=True)
def _event(ev, meta, kind, x, y, cell):
    if meta[3] < ev.shape[0]:
        ev[meta[3], 0], ev[meta[3], 1], ev[meta[3], 2], ev[meta[3], 3] = kind, x, y, cell
        meta[3] += 1


@njit(cache=True, nogil=True)
def _label(g, nb, meta, stack):
    """Connected components: every mitochondrion gets a label and its number of nodes."""
    n = meta[0]
    for i in range(n):
        g[i, COMP] = -1
    count = 0
    for i in range(n):
        if g[i, KIND] != MITO or g[i, COMP] >= 0:
            continue
        top, done = 1, 0
        stack[0] = i
        g[i, COMP] = i
        while done < top:
            a = stack[done]
            done += 1
            for k in range(3):
                b = nb[a, k]
                if b >= 0 and g[b, COMP] < 0:
                    g[b, COMP] = i
                    stack[top] = b
                    top += 1
        for q in range(top):
            g[stack[q], SIZE] = top
        count += 1
    meta[2], meta[4] = 0, count


@njit(cache=True, nogil=True)
def _hops(nb, a, b, most):
    """True if ``b`` can be reached from ``a`` over at most ``most`` bonds."""
    ring = np.empty(64, np.int64)
    ring[0] = a
    lo, hi = 0, 1
    for _ in range(most):
        end = hi
        for q in range(lo, end):
            for k in range(3):
                c = nb[ring[q], k]
                if c == b:
                    return True
                if c >= 0 and hi < 64:
                    ring[hi] = c
                    hi += 1
        lo = end
    return False


@njit(cache=True, nogil=True)
def tangent(f, nb, ew, i, j):
    """Direction (and speed) with which the drawn curve leaves node ``i`` towards ``j``.

    Weighted over the other bonds of ``i``: the one that continues straight on dominates, and a
    bond that is still opening counts little, so the curve never jumps when the topology changes.
    """
    ax, ay = f[j, X] - f[i, X], f[j, Y] - f[i, Y]
    la = math.sqrt(ax * ax + ay * ay) + 1e-6
    tx, ty, sw = 0.15 * ax, 0.15 * ay, 0.15
    for k in range(3):
        h = nb[i, k]
        if h < 0 or h == j:
            continue
        bx, by = f[h, X] - f[i, X], f[h, Y] - f[i, Y]
        lb = math.sqrt(bx * bx + by * by) + 1e-6
        w = ew[i, k] * math.exp(-1.5 * (ax * bx + ay * by) / (la * lb))
        # Scale to this bond's length: neighbouring bonds may be very unequal after an insertion
        tx += w * 0.5 * (ax - bx * la / lb)
        ty += w * 0.5 * (ay - by * la / lb)
        sw += w
    return tx / sw, ty / sw


@njit(cache=True, nogil=True)
def _start_run(f, g, nb, stack, tip, duration, sx, sy):
    """Let the mitochondrion follow ``tip`` along its own contour for a while."""
    top, done = 1, 0
    stack[0] = tip
    g[tip, TOW], f[tip, RUNT] = LEADER, duration
    f[tip, HX], f[tip, HY] = sx, sy
    while done < top and top < 60:
        a = stack[done]
        done += 1
        for k in range(3):
            b = nb[a, k]
            if b >= 0 and b != g[a, TOW] and (g[b, TOW] == -1 or f[b, RUNT] <= 0.0) and b != tip:
                g[b, TOW], f[b, RUNT] = a, duration
                stack[top] = b
                top += 1
                if top >= 60:
                    break


# ---------------------------------------------------------------------------------------------
# One stretch of time
# ---------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True, fastmath=True)
def advance(f, g, nb, ew, meta, free, env, fields, flow, clock, steps, h, s, ev, events):
    """Integrate ``steps`` substeps of length ``h``.

    ``meta`` holds [highest index, free slots, relabel flag, logged events, number of
    mitochondria, target number of nodes, target number of mitochondria].
    """
    cap = f.shape[0]
    disp = np.zeros((cap, 3))
    track = np.zeros((cap, 2))
    stack = np.empty(cap, np.int64)
    ng = int((fields.shape[1] * CELL) / HASH) + 2
    head = np.empty(ng * ng + 1, np.int64)
    order = np.empty(cap, np.int64)
    slot = np.empty(cap, np.int64)
    psi, move = env[E_PSI], env[E_MOVE]
    drug = env[E_BREAK]
    a_noise, a_ves = math.exp(-h / 0.7), math.exp(-h / 0.9)
    b_noise, b_ves = math.sqrt(1 - a_noise ** 2), math.sqrt(1 - a_ves ** 2)
    a_wob = math.exp(-h / 22.0)
    b_wob = 0.10 * math.sqrt(1 - a_wob ** 2)
    a_zf = math.exp(-h / 60.0)
    b_zf = 0.31 * math.sqrt(1 - a_zf ** 2)
    f_bond, f_bend, f_push = 1 - math.exp(-K_BOND * h), 1 - math.exp(-K_BEND * h), 1 - math.exp(-K_PUSH * h)
    f_curl = 1 - math.exp(-3.0 * h)

    for _ in range(steps):
        clock[0] += h
        n = meta[0]
        if meta[2]:
            _label(g, nb, meta, stack)
        mass = 0
        for i in range(n):
            mass += g[i, KIND] == MITO
        surplus = mass / max(meta[5] * env[E_MASS], 1.0)
        pieces = meta[4] / max(meta[6], 1)

        # -- contact grid (counting sort) --
        head[:] = 0
        for i in range(n):
            if g[i, KIND] > 0:
                q = (min(max(int((f[i, Y] + PAD) / HASH), 0), ng - 1) * ng + min(max(int((f[i, X] + PAD) / HASH), 0), ng - 1))
                slot[i] = q
                head[q + 1] += 1
        for q in range(ng * ng):
            head[q + 1] += head[q]
        for i in range(n - 1, -1, -1):
            if g[i, KIND] > 0:
                head[slot[i] + 1] -= 1
                order[head[slot[i] + 1]] = i
        # head[q + 1] is now the start of bin q; its end is the start of the next one
        total = 0
        for i in range(n):
            total += g[i, KIND] > 0

        # -- forces --
        t = clock[0]
        for i in range(n):
            disp[i, 0] = disp[i, 1] = disp[i, 2] = 0.0
        for i in range(n):
            kind = g[i, KIND]
            if kind == 0:
                continue
            x, y, k = f[i, X], f[i, Y], g[i, CELLID]
            vx, vy = 0.0, 0.0
            # Cytoplasmic stirring: a divergence-free pattern that drifts over the cell
            for q in range(2):
                u = (x * (0.60 if q else 1.0) + t * (1.3 if q else -0.8) + 1000.0) % FLOW_N
                v = (y * (0.60 if q else 1.0) + t * (0.5 if q else 1.1) + 1000.0) % FLOW_N
                iu, iv = int(u), int(v)
                iu1, iv1 = (iu + 1) % FLOW_N, (iv + 1) % FLOW_N
                u -= iu
                v -= iv
                for c in range(2):
                    w = ((flow[iv, iu, c] * (1 - u) + flow[iv, iu1, c] * u) * (1 - v)
                         + (flow[iv1, iu, c] * (1 - u) + flow[iv1, iu1, c] * u) * v) * 0.34
                    if c:
                        vy += w
                    else:
                        vx += w
            # Rattling by the active cytoplasm: random but correlated over most of a second
            if kind == MITO:
                f[i, UX] = f[i, UX] * a_noise + b_noise * _gauss(s)
                f[i, UY] = f[i, UY] * a_noise + b_noise * _gauss(s)
                amp = 0.95 * (0.55 + 0.45 * move)
            else:
                f[i, UX] = f[i, UX] * a_ves + b_ves * _gauss(s)
                f[i, UY] = f[i, UY] * a_ves + b_ves * _gauss(s)
                amp = 1.9 * (0.6 + 0.4 * move) / math.sqrt(0.5 + f[i, R])
            vx += amp * f[i, UX]
            vy += amp * f[i, UY]

            tx, ty = _sample(fields, k, x, y, F_TX), _sample(fields, k, x, y, F_TY)
            track[i, 0], track[i, 1] = tx, ty

            # Motor-driven runs
            f[i, RUNT] = max(f[i, RUNT] - h, -1.0)
            goal = 1.0 if f[i, RUNT] > 0.0 else 0.0
            f[i, RUN] += (goal - f[i, RUN]) * (1 - math.exp(-h / 0.6))
            if f[i, RUN] > 0.01 and g[i, TOW] != -1:
                if g[i, TOW] == LEADER:
                    if tx * f[i, HX] + ty * f[i, HY] < 0.0:
                        tx, ty = -tx, -ty
                    f[i, HX] += 1.1 * h * tx
                    f[i, HY] += 1.1 * h * ty
                    q = math.sqrt(f[i, HX] ** 2 + f[i, HY] ** 2) + 1e-6
                    f[i, HX] /= q
                    f[i, HY] /= q
                    tx, ty = f[i, HX], f[i, HY]
                else:
                    j = g[i, TOW]
                    tx, ty = f[j, X] - x, f[j, Y] - y
                    q = math.sqrt(tx * tx + ty * ty) + 0.3
                    tx /= q
                    ty /= q
                v = V_TUBE if g[i, MODE] == M_GROW else V_RUN / (1.0 + g[i, SIZE] / 22.0) if kind == MITO else 1.5 * V_RUN
                v *= f[i, RUN] * move
                vx += v * tx
                vy += v * ty
            elif goal == 0.0 and f[i, RUN] < 0.01:
                g[i, TOW] = -1

            # Walls: cell edge and nucleus
            inside = _sample(fields, k, x, y, F_IN)
            if inside < HOME:
                gx = _sample(fields, k, x + 3, y, F_IN) - _sample(fields, k, x - 3, y, F_IN)
                gy = _sample(fields, k, x, y + 3, F_IN) - _sample(fields, k, x, y - 3, F_IN)
                q = math.sqrt(gx * gx + gy * gy) + 1e-5
                v = 26.0 * (HOME - inside)
                vx += v * gx / q
                vy += v * gy / q
            nuc = _sample(fields, k, x, y, F_NUC)
            if nuc > 0.10 and not g[i, OVER]:
                gx = _sample(fields, k, x + 2, y, F_NUC) - _sample(fields, k, x - 2, y, F_NUC)
                gy = _sample(fields, k, x, y + 2, F_NUC) - _sample(fields, k, x, y - 2, F_NUC)
                q = math.sqrt(gx * gx + gy * gy) + 1e-5
                v = 14.0 * (nuc - 0.10) + 1.0
                vx -= v * gx / q
                vy -= v * gy / q
            disp[i, 0] += vx * h
            disp[i, 1] += vy * h

            # Height: each has its own level, squeezed flat where the cell is thin
            f[i, ZF] = 0.42 + (f[i, ZF] - 0.42) * a_zf + b_zf * _gauss(s) if kind == MITO and not g[i, OVER] else f[i, ZF]
            # Where two cells overlap, one lamella lies on the other: its organelles ride
            # higher, so nothing from the two cells shares a place
            floor = 0.0
            for k2 in range(k):
                cov = _sample(fields, k2, x, y, F_IN)
                if cov > 0.45:
                    floor += 5.0 * (cov - 0.45)
            lo = f[i, R] + 0.5 + min(floor, 5.0)
            tall = _sample(fields, k, x, y, F_H) + min(floor, 5.0)
            # The network hugs the floor of the cell; only what rides over the nucleus is high up,
            # and that is what the focal plane sees as a blurred veil
            hi = max((tall if g[i, OVER] else min(tall, 12.0)) - f[i, R] * 0.6, lo)
            goal = lo + min(max(f[i, ZF], 0.0), 1.0) * (hi - lo)
            disp[i, 2] += (goal - f[i, Z]) * (1 - math.exp(-0.7 * h))

            # Contact with other organelles
            bx, by = slot[i] % ng, slot[i] // ng
            for jy in range(max(by - 1, 0), min(by + 2, ng)):
                for jx in range(max(bx - 1, 0), min(bx + 2, ng)):
                    q = jy * ng + jx
                    for m in range(head[q + 1], head[q + 2] if q + 2 <= ng * ng else total):
                        j = order[m]
                        if j <= i:
                            continue
                        dx, dy = x - f[j, X], y - f[j, Y]
                        reach = f[i, R] + f[j, R]
                        d2 = dx * dx + dy * dy
                        if d2 > reach * reach:
                            continue
                        if g[i, CELLID] != g[j, CELLID] or g[i, DOCK] == j or g[j, DOCK] == i:
                            continue
                        if kind == MITO and g[j, KIND] == MITO and g[i, COMP] == g[j, COMP]:
                            if g[i, SIZE] < 9 or _hops(nb, i, j, 3):
                                continue
                        dz = f[i, Z] - f[j, Z]
                        d = math.sqrt(d2 + dz * dz) + 1e-3
                        if d >= reach:
                            continue
                        w = f_push * (0.5 - 0.22 * drug) * (reach - d) / d
                        lift = 0.85 if dz >= 0.0 else -0.85       # exactly level: one slides over the other
                        disp[i, 0] += w * dx
                        disp[i, 1] += w * dy
                        disp[i, 2] += w * (dz + lift)
                        disp[j, 0] -= w * dx
                        disp[j, 1] -= w * dy
                        disp[j, 2] -= w * (dz + lift)

        # -- bonds and bending --
        for i in range(n):
            if g[i, KIND] != MITO:
                continue
            d_i = 0
            for q in range(3):
                j = nb[i, q]
                if j < 0:
                    continue
                d_i += 1
                if j < i:
                    continue
                dx, dy = f[j, X] - f[i, X], f[j, Y] - f[i, Y]
                d = math.sqrt(dx * dx + dy * dy) + 1e-4
                if g[i, MODE] == M_RETRACT or g[j, MODE] == M_RETRACT:
                    continue
                rest = 0.5 * SPACING * (f[i, L] + f[j, L])
                w = f_bond * 0.5 * (d - rest) / d
                if g[i, MODE] == M_GROW or g[j, MODE] == M_GROW:
                    w = w * 0.35 if d > rest else 0.0      # membrane flows into a growing tubule
                disp[i, 0] += w * dx
                disp[i, 1] += w * dy
                disp[j, 0] -= w * dx
                disp[j, 1] -= w * dy
                w = f_bond * 0.25 * (f[j, Z] - f[i, Z])
                disp[i, 2] += w
                disp[j, 2] -= w
                # Tubules lie along microtubules: turn the bond towards the nearer sense of the track
                if abs(f[i, KAP]) < 1e-3:
                    dot = dx * track[i, 0] + dy * track[i, 1]
                    cross = dx * track[i, 1] - dy * track[i, 0]
                    # Not every mitochondrion holds the same grip on a microtubule, so a field
                    # of them never lines up like a picket fence
                    grip = 0.30 + 0.0016 * ((g[i, COMP] * 2654435761) % 1000)
                    w = K_TRACK * grip * h * dot * cross / (d * d)
                    disp[i, 0] += w * 0.5 * dy
                    disp[i, 1] -= w * 0.5 * dx
                    disp[j, 0] -= w * 0.5 * dy
                    disp[j, 1] += w * 0.5 * dx
            if d_i < 2:
                continue
            pairs = 1 if d_i == 2 else 3
            for q in range(pairs):
                ka, kb = (0, 1) if q == 0 else (1, 2) if q == 1 else (0, 2)
                a, b = nb[i, ka], nb[i, kb]
                cx, cy = f[b, X] - f[a, X], f[b, Y] - f[a, Y]
                w = min(ew[i, ka], ew[i, kb])
                if d_i == 3:      # a branch point has one straight-through pair and a side arm
                    ax, ay = f[a, X] - f[i, X], f[a, Y] - f[i, Y]
                    gx, gy = f[b, X] - f[i, X], f[b, Y] - f[i, Y]
                    cosang = (ax * gx + ay * gy) / (math.sqrt((ax * ax + ay * ay) * (gx * gx + gy * gy)) + 1e-6)
                    if cosang > 0.25:      # arms that fold onto each other open up again
                        ax, ay = f[a, X] - f[b, X], f[a, Y] - f[b, Y]
                        q2 = w * f_bend * 0.35 * (cosang - 0.25) * SPACING / (math.sqrt(ax * ax + ay * ay) + 0.2)
                        disp[a, 0] += q2 * ax
                        disp[a, 1] += q2 * ay
                        disp[b, 0] -= q2 * ax
                        disp[b, 1] -= q2 * ay
                        continue
                    w *= 0.55 * min(max(-cosang, 0.0), 1.0) ** 2
                ox = 0.5 * (f[a, X] + f[b, X]) - f[i, X]
                oy = 0.5 * (f[a, Y] + f[b, Y]) - f[i, Y]
                rate = f_bend
                if d_i == 2 and abs(f[i, KAP]) > 1e-3:
                    bow = 0.5 * math.tan(0.5 * f[i, KAP])
                    ox -= bow * cy
                    oy += bow * cx
                    rate = f_curl
                w *= rate * 0.5
                disp[i, 0] += w * ox
                disp[i, 1] += w * oy
                disp[a, 0] -= 0.5 * w * ox
                disp[a, 1] -= 0.5 * w * oy
                disp[b, 0] -= 0.5 * w * ox
                disp[b, 1] -= 0.5 * w * oy

        # -- docking and retraction --
        for i in range(n):
            if g[i, KIND] != MITO:
                continue
            j = g[i, DOCK]
            if j >= 0:
                if g[j, KIND] != MITO or _deg(nb, j) > 2 or g[j, NKS] != N_OPEN or _deg(nb, i) > 1 or g[i, NKS] != N_OPEN or f[i, DOCKT] < -9.0 or psi < 0.25 and env[E_CURL] < 0.1:
                    g[i, DOCK], f[i, DOCKT], f[i, REF] = -1, 0.0, 4.0
                else:
                    dx, dy = f[j, X] - f[i, X], f[j, Y] - f[i, Y]
                    d = math.sqrt(dx * dx + dy * dy) + 1e-3
                    touch = 0.95 * (f[i, R] + f[j, R])
                    w = V_DOCK * h * min(max((d - 0.75 * touch) / 2.0, -0.5), 1.0) / d
                    disp[i, 0] += w * dx
                    disp[i, 1] += w * dy
                    disp[j, 0] -= 0.6 * w * dx
                    disp[j, 1] -= 0.6 * w * dy
                    disp[i, 2] += (f[j, Z] - f[i, Z]) * (1 - math.exp(-1.5 * h))
                    if d < 1.12 * touch + 0.3:
                        f[i, DOCKT] = max(f[i, DOCKT], 0.0) + h
                        if f[i, DOCKT] > 0.9 and _link(nb, ew, i, j, 0.01):
                            _event(ev, meta, EV_FUSION, f[i, X], f[i, Y], g[i, CELLID])
                            g[i, DOCK], f[i, REF], f[j, REF] = -1, 9.0, 9.0
                            f[i, RUNT], f[j, RUNT] = 0.0, 0.0
                            a = i                      # a pulled tubule that arrived becomes a branch
                            for _q in range(60):
                                g[a, MODE] = M_REST
                                b = -1
                                for q in range(3):
                                    if nb[a, q] >= 0 and g[nb[a, q], MODE] == M_SHAFT:
                                        b = nb[a, q]
                                if b < 0:
                                    break
                                a = b
                            meta[2] = 1
                    else:
                        f[i, DOCKT] = min(f[i, DOCKT], 0.0) - h
            if g[i, MODE] == M_RETRACT:
                j = nb[i, 0]
                if j < 0:
                    g[i, MODE] = M_REST
                    continue
                dx, dy = f[j, X] - f[i, X], f[j, Y] - f[i, Y]
                d = math.sqrt(dx * dx + dy * dy) + 1e-3
                w = min(V_TUBE * 0.8 * h / d, 0.6)
                disp[i, 0] += w * dx
                disp[i, 1] += w * dy

        # -- integrate, relax the shape and mix the contents --
        for i in range(n):
            kind = g[i, KIND]
            if kind == 0:
                continue
            f[i, X] += min(max(disp[i, 0], -1.2), 1.2)
            f[i, Y] += min(max(disp[i, 1], -1.2), 1.2)
            f[i, Z] += min(max(disp[i, 2], -0.8), 0.8)
            f[i, FADE] += (1.0 - f[i, FADE]) * (1 - math.exp(-h / 1.5))
            if kind != MITO:
                continue
            f[i, WOB] = f[i, WOB] * a_wob + b_wob * _gauss(s)
            f[i, REF] = max(f[i, REF] - h, 0.0)
            f[i, FT] = max(f[i, FT] - h, 0.0)
            f[i, PBT] = max(f[i, PBT] - h, 0.0)
            goal = 0.85 if f[i, PBT] > 0.0 else 0.0
            f[i, PB] += (goal - f[i, PB]) * (1 - math.exp(-h / 1.1))
            size = g[i, SIZE]
            deg, span, sw = 0, 0.0, 0.0
            m_r, m_c, m_p, m_pi, m_z = 0.0, 0.0, 0.0, 0.0, 0.0
            for q in range(3):
                j = nb[i, q]
                if j < 0:
                    continue
                deg += 1
                ew[i, q] += (1.0 - ew[i, q]) * (1 - math.exp(-h / T_OPEN)) * 1.0 + h * 0.02
                ew[i, q] = min(ew[i, q], 1.0)
                w = ew[i, q]
                span += math.sqrt((f[j, X] - f[i, X]) ** 2 + (f[j, Y] - f[i, Y]) ** 2)
                sw += w
                m_r += w * (f[j, R0] - f[i, R0])
                m_c += w * (f[j, C] - f[i, C])
                m_p += w * (f[j, P] - f[i, P])
                m_pi += w * (f[j, PI] - f[i, PI])
                m_z += w * (f[j, ZF] - f[i, ZF])
            f[i, C] += 0.22 * h * m_c
            f[i, PI] += 0.22 * h * m_pi
            f[i, PI] += (1.0 - f[i, PI]) * (1 - math.exp(-h / 90.0)) + 0.030 * math.sqrt(h) * _gauss(s)
            goal, rate = (0.10, 1.6) if f[i, FT] > 0.0 else (f[i, PI] * psi, 0.55)
            f[i, P] += (goal - f[i, P]) * (1 - math.exp(-rate * h)) + 1.2 * h * m_p
            if g[i, MODE] == M_REST:
                swell = 1.0 + 0.5 * drug * (0.10 + 0.0030 * ((g[i, COMP] * 40503) % 1000))
                f[i, R0] += h * (0.12 * m_r + 0.055 * (CALIBER * swell - f[i, R0]))
            if not g[i, OVER]:
                f[i, ZF] += 0.30 * h * m_z
            # Length: tips are a little compact; uncoupled mitochondria shorten, small ones to a ball
            goal = 0.80 if deg < 2 else 1.0
            goal *= min(max(surplus, 0.8), 1.25) ** -0.7
            if env[E_SHORT] < 1.0:
                # Pieces differ in how far they round up: some stay short rods, others swell to balls
                vary = 0.80 + 0.0004 * ((g[i, COMP] * 2654435761) % 1000)
                short = env[E_SHORT] + 0.18 if g[i, KS] and size > 5 else env[E_SHORT] if size > 4 else 0.22 + (env[E_SHORT] - 0.45) * 0.55
                short *= vary
                goal = min(goal, max(short, 0.12))
            f[i, L] += (goal - f[i, L]) * (1 - math.exp(-h / 4.0))
            # Radius: thinner when stretched, fatter when shortened, pinched at a neck.
            # A slow wave of matrix travels along the tubule, so no tubule has one width.
            pull = min(max(span / max(deg, 1) / (SPACING * f[i, L]), 0.8), 1.9) if deg else 1.0
            wave = 0.19 * math.sin(f[i, TEX] - 0.22 * t) + 0.09 * math.sin(1.7 * f[i, TEX] + 0.13 * t)
            taper = 1.0 - 0.26 * (deg < 2) * (0.25 + 0.0015 * ((g[i, COMP] * 69069 + i) % 500))
            goal = (f[i, R0] * (1.0 + f[i, WOB] + wave) * taper
                    * pull ** -0.5 * f[i, L] ** -0.33 * (1.0 + 0.16 * f[i, PB]))
            if goal > 4.3:      # even a fully swollen mitochondrion stays under ~1.5 um across
                goal = 4.3
            if g[i, NKS] == N_CLOSING or g[i, NKS] == N_TRYING:
                f[i, NK] = min(f[i, NK] + h / T_NECK * (1.0 + 0.8 * drug), 1.0)
                if g[i, NKS] == N_TRYING and f[i, NK] > 0.62:
                    g[i, NKS] = N_REOPEN
            elif f[i, NK] > 0.0:
                f[i, NK] *= math.exp(-h / 1.8)
                if f[i, NK] < 0.02:
                    f[i, NK] = 0.0
                    g[i, NKS] = N_OPEN
            q = f[i, NK]
            q = q * q * (3.0 - 2.0 * q)
            goal *= 1.0 - 0.95 * q
            f[i, R] += (goal - f[i, R]) * (1 - math.exp(-h / 0.7))
            # Curling into rings
            goal = 0.0
            if g[i, KS] == 1 or g[i, KS] == -1:
                goal = g[i, KS] * env[E_CURL] * min(6.6 / max(size, 5), 0.95)
            f[i, KAP] += (goal - f[i, KAP]) * (1 - math.exp(-h / 3.0))

        # -- events --
        if not events:
            continue
        calm = max(psi, 0.0)
        for i in range(n):
            kind = g[i, KIND]
            if kind == 0:
                continue
            if kind != MITO:
                if kind == VESICLE and _u(s) < 0.03 * h * move and f[i, RUNT] <= 0.0 and g[i, TOW] == -1:
                    sgn = 1.0 if _u(s) < 0.5 else -1.0
                    g[i, TOW], f[i, RUNT] = LEADER, 1.0 + 3.0 * _u(s)
                    f[i, HX] = sgn * _sample(fields, g[i, CELLID], f[i, X], f[i, Y], F_TX)
                    f[i, HY] = sgn * _sample(fields, g[i, CELLID], f[i, X], f[i, Y], F_TY)
                continue
            deg, size, k = _deg(nb, i), g[i, SIZE], g[i, CELLID]
            mode, a, b = g[i, MODE], nb[i, 0], nb[i, 1]

            # Fission: necks form anywhere, preferably next to branch points
            if deg == 2 and g[i, NKS] == N_OPEN and mode == M_REST and f[i, REF] <= 0.0 and size >= (3 if drug > 0.4 else 5):
                if g[a, NKS] != N_CLOSING and g[b, NKS] != N_CLOSING and (drug > 0.3 or (_deg(nb, a) > 1 and _deg(nb, b) > 1)):
                    rate = RATE_FISSION * env[E_FIS] * pieces ** (-3.3 * (1.0 - drug))
                    if _deg(nb, a) == 3 or _deg(nb, b) == 3:
                        rate *= 2.6
                    if drug > 0.2 and (g[i, KS] == 1 or g[i, KS] == -1):
                        rate *= 0.12
                    if ew[i, 0] > 0.97 and ew[i, 1] > 0.97 and _u(s) < rate * h:
                        g[i, NKS] = N_TRYING if _u(s) < 0.28 * (1.0 - drug) else N_CLOSING
            if g[i, NKS] == N_CLOSING and f[i, NK] >= 1.0 and f[i, R] < 0.16 * f[i, R0]:
                if deg == 2:
                    m = _clone(f, g, nb, ew, meta, free, i)
                    if m >= 0:
                        _drop(nb, ew, i, b)
                        _drop(nb, ew, b, i)
                        _link(nb, ew, m, b, 1.0)
                        for q in (i, m):
                            g[q, NKS], f[q, REF] = N_REOPEN, 9.0
                            f[q, FADE] = 0.0
                        _event(ev, meta, EV_FISSION, f[i, X], f[i, Y], k)
                        for q in (a, b):
                            g[q, TOW], f[q, RUNT] = -1, 0.0
                        # The tubule was under tension: both severed ends snap back
                        for q, o in ((i, a), (m, b)):
                            rx, ry = f[o, X] - f[q, X], f[o, Y] - f[q, Y]
                            rn = math.sqrt(rx * rx + ry * ry) + 1e-6
                            g[q, TOW], f[q, RUNT] = LEADER, 0.22 + 0.30 * _u(s)
                            f[q, HX], f[q, HY] = rx / rn, ry / rn
                        continue
                g[i, NKS] = N_REOPEN

            # Remeshing on the drawn curve
            for q in range(3):
                j = nb[i, q]
                if j < i or ew[i, q] < 0.95 or g[i, NKS] != N_OPEN or g[j, NKS] != N_OPEN:
                    continue
                dx, dy = f[j, X] - f[i, X], f[j, Y] - f[i, Y]
                d2 = dx * dx + dy * dy
                if d2 < (1.62 * SPACING) ** 2:
                    # Matrix lost while the network was shrunken grows back along the shaft
                    if not (surplus < 0.95 and d2 > (0.85 * SPACING) ** 2
                            and _u(s) < 0.05 * h * (1.0 - surplus) * psi):
                        continue
                m = _clone(f, g, nb, ew, meta, free, i)
                if m < 0:
                    continue
                tx, ty = tangent(f, nb, ew, i, j)
                wx, wy = tangent(f, nb, ew, j, i)
                for c in range(NF):
                    f[m, c] = 0.5 * (f[i, c] + f[j, c])
                f[m, X] += 0.125 * (tx + wx)
                f[m, Y] += 0.125 * (ty + wy)
                f[m, FADE] = 0.0
                f[m, TEX] = 0.5 * (f[i, TEX] + f[j, TEX])      # the matrix wave stays smooth
                f[m, KAP] = 0.0
                nb[i, q] = m
                _swap(nb, j, i, m)
                nb[m, 0], nb[m, 1], ew[m, 0], ew[m, 1] = i, j, 1.0, 1.0
                if g[i, MODE] != M_REST or g[j, MODE] != M_REST:
                    g[m, MODE] = M_SHAFT
                    f[m, R0] = min(f[i, R0], f[j, R0])
                if g[i, TOW] == j:
                    g[i, TOW], g[m, TOW] = m, j
                elif g[j, TOW] == i:
                    g[j, TOW], g[m, TOW] = m, i
                break
            if deg == 2 and mode == M_REST and g[i, NKS] == N_OPEN and size > (2 if env[E_SHORT] < 0.9 else 4):
                if g[a, NKS] == N_OPEN and g[b, NKS] == N_OPEN and not _bonded(nb, a, b) and g[a, MODE] == M_REST and g[b, MODE] == M_REST:
                    dx, dy = f[a, X] - f[b, X], f[a, Y] - f[b, Y]
                    near = 1.38 * SPACING * min(max(0.5 * (f[a, L] + f[b, L]), 0.30), 1.0)
                    if dx * dx + dy * dy < near * near and min(ew[i, 0], ew[i, 1]) > 0.99 and (surplus > 1.0 or env[E_SHORT] < 0.9) and _u(s) < 0.4 * h:
                        for q in range(3):
                            if nb[a, q] == i:
                                nb[a, q] = b
                            if nb[b, q] == i:
                                nb[b, q] = a
                        for q in (a, b):
                            if g[q, TOW] == i:
                                g[q, TOW] = -1
                        nb[i] = -1
                        # the matrix it held goes into its neighbours, which grow fatter
                        for q in (a, b):
                            # Each piece has its own ceiling, so the swollen ones are not one size
                            ceil = (1.45 + 0.0014 * ((g[q, COMP] * 24571) % 1000)) * CALIBER
                            f[q, R0] = min(math.sqrt(f[q, R0] ** 2 + 0.5 * f[i, R0] ** 2), ceil)
                        _kill(g, nb, ew, meta, free, i)
                        continue

            # A thin tubule slips back into its mother
            if mode == M_RETRACT:
                j = a
                dx, dy = f[j, X] - f[i, X], f[j, Y] - f[i, Y]
                if dx * dx + dy * dy < 0.8:
                    if g[j, MODE] == M_SHAFT and _deg(nb, j) == 2:
                        g[j, MODE] = M_RETRACT
                    _kill(g, nb, ew, meta, free, i)
                    continue
            if mode == M_GROW and f[i, RUNT] <= 0.0 and g[i, DOCK] < 0:
                g[i, MODE] = M_RETRACT

            # A stub left on a branch point is not a rigid antenna: it is pulled back in
            if deg == 1 and mode == M_REST and size > 6 and _deg(nb, a) == 3 and g[i, NKS] == N_OPEN:
                dx, dy = f[a, X] - f[i, X], f[a, Y] - f[i, Y]
                if dx * dx + dy * dy < (1.5 * SPACING) ** 2 and _u(s) < 0.05 * h:
                    g[i, MODE] = M_RETRACT

            if deg <= 1 and mode != M_RETRACT:
                # Motor runs, more frequent away from the crowded cell centre
                if mode == M_REST and f[i, RUN] < 0.05 and g[i, DOCK] < 0 and size < 34:
                    crowd = 1.0 - 0.6 * min(_sample(fields, k, f[i, X], f[i, Y], F_H) / 26.0, 1.0)
                    if _u(s) < RATE_RUN * h * move * crowd * (1.0 if size > 1 else 2.0):
                        if deg == 1:
                            sx, sy = f[i, X] - f[a, X], f[i, Y] - f[a, Y]
                        else:
                            sx, sy = _u(s) - 0.5, _u(s) - 0.5
                        q = math.sqrt(sx * sx + sy * sy) + 1e-3
                        _start_run(f, g, nb, stack, i, 2.5 + 6.0 * _u(s) ** 2, sx / q, sy / q)
                # Docking with a neighbour in reach
                ring = env[E_CURL] > 0.3 and (g[i, KS] == 1 or g[i, KS] == -1) and size > 5
                rate = RATE_DOCK * env[E_FUS] * min(pieces, 4.0) ** 2.2 * (8.0 if mode == M_GROW else 1.0)
                if ring:
                    rate = 0.8
                if g[i, DOCK] < 0 and f[i, REF] <= 0.0 and g[i, NKS] == N_OPEN and f[i, RUN] < 2.0 and _u(s) < rate * h:
                    best, near = -1, (5.0 if mode == M_GROW else 9.5) ** 2
                    bx, by = slot[i] % ng, slot[i] // ng
                    for jy in range(max(by - 1, 0), min(by + 2, ng)):
                        for jx in range(max(bx - 1, 0), min(bx + 2, ng)):
                            q = jy * ng + jx
                            for m in range(head[q + 1], head[q + 2] if q + 2 <= ng * ng else total):
                                j = order[m]
                                if g[j, KIND] != MITO or g[j, CELLID] != k or j == i or g[j, NKS] != N_OPEN or g[j, MODE] != M_REST:
                                    continue
                                dj = _deg(nb, j)
                                if dj > 2 or f[j, REF] > 0.0 or abs(f[i, Z] - f[j, Z]) > 6.0:
                                    continue
                                dx, dy = f[j, X] - f[i, X], f[j, Y] - f[i, Y]
                                d2 = dx * dx + dy * dy
                                if g[i, COMP] == g[j, COMP]:
                                    if not (ring and dj == 1) and (size < 26 or _u(s) < 0.75 or _hops(nb, i, j, 10)):
                                        continue
                                elif ring:
                                    continue
                                elif dj == 2:
                                    d2 *= 1.45              # tips prefer tips, but Y-branches are common
                                    if g[j, OVER] or (nb[j, 0] >= 0 and _deg(nb, nb[j, 0]) == 3) or (nb[j, 1] >= 0 and _deg(nb, nb[j, 1]) == 3):
                                        continue            # branch points keep their distance
                                if d2 < near:
                                    best, near = j, d2
                    if best >= 0:
                        g[i, DOCK], f[i, DOCKT] = best, 0.0

            # Tubulation from the flank or tip of a mitochondrion
            if mode == M_REST and deg in (1, 2) and size > 2 and g[i, NKS] == N_OPEN and _u(s) < RATE_TUBE / size * h * move * calm * env[E_FUS]:
                if (deg < 2 or (_deg(nb, a) < 3 and _deg(nb, b) < 3)) and not g[i, OVER]:
                    m = _clone(f, g, nb, ew, meta, free, i)
                    if m >= 0:
                        _link(nb, ew, i, m, 1.0)
                        sgn = 1.0 if _u(s) < 0.5 else -1.0
                        f[m, HX] = sgn * _sample(fields, k, f[i, X], f[i, Y], F_TX)
                        f[m, HY] = sgn * _sample(fields, k, f[i, X], f[i, Y], F_TY)
                        f[m, X] += 0.05 * f[m, HX]
                        f[m, Y] += 0.05 * f[m, HY]
                        f[m, R0], f[m, R], f[m, FADE] = THIN, THIN, 0.0
                        g[m, MODE], g[m, TOW] = M_GROW, LEADER
                        f[m, RUNT], f[m, REF] = 2.5 + 4.0 * _u(s), 1.5
                        _event(ev, meta, EV_TUBULE, f[i, X], f[i, Y], k)

            # Whole-organelle events
            if _u(s) < (RATE_FLICKER * calm + RATE_PEARL * calm * calm) / size * h and size > 1:
                pearl = _u(s) < RATE_PEARL / (RATE_PEARL + RATE_FLICKER) and size > 4
                span = 3.0 + 7.0 * _u(s)
                for j in range(n):
                    if g[j, KIND] == MITO and g[j, COMP] == g[i, COMP]:
                        if pearl:
                            f[j, PBT] = max(f[j, PBT], span)
                        else:
                            f[j, FT] = max(f[j, FT], span)
                _event(ev, meta, EV_PEARL if pearl else EV_FLICKER, f[i, X], f[i, Y], k)
            if drug > 0.25 and _u(s) < 0.03 * h and f[i, PBT] <= 0.0 and size > 3:
                f[i, PBT] = 6.0 + 8.0 * _u(s)              # swelling proceeds unevenly: beads

            # Uncoupled middle-sized pieces choose a side to curl to
            if env[E_CURL] > 0.15 and g[i, KS] == 0 and deg == 1 and size > 5 and meta[2] == 0:
                straight = size < 19 and _u(s) < 0.65
                sgn = (1 if _u(s) < 0.5 else -1) if straight else 2
                prev, a = -1, i
                for _q in range(size):
                    if a < 0 or _deg(nb, a) == 3:
                        break
                    g[a, KS] = sgn if sgn == 2 or nb[a, 0] == prev or prev < 0 else -sgn
                    b = nb[a, 0] if nb[a, 0] != prev else nb[a, 1]
                    prev, a = a, b
            elif env[E_CURL] < 0.05 and g[i, KS] != 0:
                g[i, KS] = 0


# ---------------------------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------------------------

class Network:
    """All mitochondria (and vesicles) of the cells in the field."""

    def __init__(self, cells: Cells, n_mito: int, fragmentation: float, seed: int):
        self.cells = cells
        self.rng = np.random.default_rng([seed, 23])
        cap = int(32 * n_mito + 4000)
        self.f = np.zeros((cap, NF), np.float64)
        self.g = np.zeros((cap, NG), np.int64)
        self.nb = np.full((cap, 3), -1, np.int64)
        self.ew = np.zeros((cap, 3), np.float64)
        self.free = np.zeros(cap, np.int64)
        self.meta = np.zeros(8, np.int64)
        self.env = ENV_REST.copy()
        self.ev = np.zeros((4096, 4))
        self.clock = np.zeros(1)
        self.s = np.array([self.rng.integers(1, 2 ** 63 - 1)], dtype=np.uint64)
        psi = smooth_noise(FLOW_N, 7.0, self.rng)
        fx = 0.5 * (np.roll(psi, -1, 0) - np.roll(psi, 1, 0))
        fy = -0.5 * (np.roll(psi, -1, 1) - np.roll(psi, 1, 1))
        self.flow = np.stack([fx, fy], -1).astype(np.float64)
        self.flow /= np.sqrt((self.flow ** 2).sum(-1).mean())
        self._populate(n_mito, fragmentation)
        self.meta[5] = int((self.g[:, KIND] == MITO).sum())
        self.meta[2] = 1
        self._run(4.0, events=False)
        self.meta[6] = max(int(self.meta[4]), 1)

    # -- initial network -----------------------------------------------------------------------

    def _populate(self, n_mito: int, fragmentation: float) -> None:
        rng, fld = self.rng, self.cells.fields
        ax = np.arange(self.cells.g) * CELL - PAD + 0.5 * CELL
        weight, share = [], []
        ax0 = np.arange(self.cells.g) * CELL - PAD + 0.5 * CELL
        gx, gy = np.meshgrid(ax0, ax0)
        for k in range(len(fld)):
            b = self.cells.bodies[k]
            ok = (fld[k, ..., F_IN] > HOME + 0.02) & (fld[k, ..., F_NUC] < 0.05)
            w = ok * (0.22 + 1.5 * np.clip(fld[k, ..., F_H] / 26.0, 0.0, 1.0) ** 1.3)
            # The side the centrosome is on carries more of the network, and the cell has
            # regions where there is simply nothing
            d = np.hypot(gx - b.centre[0], gy - b.centre[1]) + 1e-3
            side = ((gx - b.centre[0]) * b.polar[0] + (gy - b.centre[1]) * b.polar[1]) / d
            patch = cv2.resize(smooth_noise(48, 2.6, rng), (self.cells.g, self.cells.g),
                               interpolation=cv2.INTER_CUBIC)
            share.append(float(w.sum()) * b.load)
            weight.append(w * (1.0 + 0.38 * side) * np.clip(0.84 + 0.62 * patch, 0.34, 1.7))
        # ``n_mito`` counts what the world shows; the margin around it is filled at the same density
        seen = (ax > 0) & (ax < self.cells.size)
        vis = [float(w[np.ix_(seen, seen)].sum()) / max(float(w.sum()), 1e-6) for w in weight]
        # Each cell's count follows its own spread area, so no cell is left bare by its empty patches
        total = sum(q * v for q, v in zip(share, vis))
        occupied: dict = {}
        for k, w in enumerate(weight):
            m = int(round(n_mito * share[k] / max(total, 1e-6)))
            cdf = np.cumsum(w.ravel())
            if m == 0 or cdf[-1] <= 0:
                continue
            for _ in range(m):
                for _try in range(7):
                    q = int(np.searchsorted(cdf, rng.random() * cdf[-1]))
                    x, y = ax[q % self.cells.g] + rng.uniform(-1, 1), ax[q // self.cells.g] + rng.uniform(-1, 1)
                    zf = rng.random() ** 1.6
                    if self._clear(occupied, k, x, y, zf):
                        break
                short = rng.random() < fragmentation or rng.random() < 0.13
                size = int(rng.integers(1, 4)) if short else int(np.clip(rng.lognormal(2.32, 0.48), 4, 30))
                self._grow(k, x, y, zf, size, occupied)
            self._vesicles(k, w, cdf, ax)

    def _at(self, k, x, y, c) -> float:
        n = self.cells.g
        i = min(max(int((x + PAD) / CELL), 0), n - 1)
        j = min(max(int((y + PAD) / CELL), 0), n - 1)
        return float(self.cells.fields[k, j, i, c])

    def _clear(self, occupied, k, x, y, zf, own=-1) -> bool:
        """Is there room for another tubule here?  Heights are compared where the cell is thick."""
        z = zf * self._at(k, x, y, F_H)
        bx, by = int(x // 5), int(y // 5)
        for jy in (by - 1, by, by + 1):
            for jx in (bx - 1, bx, bx + 1):
                for (u, v, w, o) in occupied.get((k, jx, jy), ()):
                    if o != own and (u - x) ** 2 + (v - y) ** 2 + (w - z) ** 2 < 14.0:
                        return False
        return True

    def _grow(self, k, x, y, zf, size, occupied) -> None:
        """Lay a tubule along the microtubule tracks, with the wandering of a flexible filament."""
        rng = self.rng
        side = 1.0 if rng.random() < 0.5 else -1.0
        heading = math.atan2(side * self._at(k, x, y, F_TY), side * self._at(k, x, y, F_TX)) + rng.normal(0, 0.45)
        stray = rng.normal(0, 0.30 + 0.45 * rng.random())
        grip = rng.uniform(0.12, 0.62)      # how closely this one follows the track
        own, pts = int(self.meta[0]), []
        over = rng.random() < 0.17       # lying on top of the nucleus, in another plane
        if over:
            zf = 0.84 + 0.12 * rng.random()      # it rides over the nuclear bulge, far off focus
        for _ in range(size):
            pts.append((x, y))
            tx, ty = self._at(k, x, y, F_TX), self._at(k, x, y, F_TY)
            if tx * math.cos(heading) + ty * math.sin(heading) < 0:
                tx, ty = -tx, -ty
            stray = 0.80 * stray + rng.normal(0, 0.26)
            goal = math.atan2(ty, tx) + stray
            heading += grip * math.atan2(math.sin(goal - heading), math.cos(goal - heading)) + rng.normal(0, 0.16)
            nx, ny = x + SPACING * math.cos(heading), y + SPACING * math.sin(heading)
            if self._at(k, nx, ny, F_IN) < HOME or (self._at(k, nx, ny, F_NUC) > 0.12 and not over):
                break
            if not self._clear(occupied, k, nx, ny, zf, own):
                heading += rng.choice((-0.8, 0.8))
                nx, ny = x + SPACING * math.cos(heading), y + SPACING * math.sin(heading)
                if not self._clear(occupied, k, nx, ny, zf, own) or self._at(k, nx, ny, F_IN) < HOME:
                    break
            x, y = nx, ny
        caliber = CALIBER * float(np.clip(rng.lognormal(-0.02, 0.24), 0.58, 1.55))
        dye = float(rng.lognormal(0.0, 0.26))
        # Potential is set per mitochondrion and is not what sets dye loading, so the two
        # channels are not copies of each other
        pot = float(np.clip(rng.normal(1.0, 0.30), 0.32, 1.50))
        # The phase runs along the tubule, so the matrix wave is smooth from node to node
        tex = rng.uniform(0, 6.28) + np.cumsum(rng.normal(0.75, 0.25, len(pts)))
        first = int(self.meta[0])
        for m, (px, py) in enumerate(pts):
            i = int(self.meta[0])
            if i >= len(self.f):
                return
            self.meta[0] += 1
            fi = self.f[i]
            fi[X], fi[Y] = px, py
            fi[UX], fi[UY], fi[WOB] = rng.normal(0, 1), rng.normal(0, 1), rng.normal(0, 0.1)
            fi[R0] = fi[R] = caliber
            fi[L], fi[C], fi[P], fi[PI] = 1.0, dye, pot, pot
            fi[ZF] = 0.97 if over else zf
            fi[Z] = fi[ZF] * self._at(k, px, py, F_H)
            fi[TEX], fi[FADE], fi[REF] = tex[m], 1.0, rng.uniform(0, 6)
            self.g[i, [KIND, CELLID, COMP, TOW, DOCK, OVER]] = MITO, k, first, -1, -1, int(over)
            occupied.setdefault((k, int(px // 5), int(py // 5)), []).append((px, py, fi[Z], own))
            if m:
                _link(self.nb, self.ew, i, i - 1, 1.0)
        # Some tips are already joined to a neighbour
        tip = int(self.meta[0]) - 1
        if len(pts) > 3 and not over and rng.random() < 0.55:
            px, py = pts[-1]
            near = [(math.hypot(self.f[j, X] - px, self.f[j, Y] - py), j) for j in self._around(k, px, py, own)]
            near = [(d, j) for d, j in near if d < 9.0 and _deg(self.nb, j) == 2 and _deg(self.nb, self.nb[j, 0]) < 3
                    and _deg(self.nb, self.nb[j, 1]) < 3 and abs(self.f[j, Z] - self.f[tip, Z]) < 6.0]
            if near:
                _link(self.nb, self.ew, tip, min(near)[1], 1.0)

    def _around(self, k, x, y, own):
        n = int(self.meta[0])
        sel = (np.abs(self.f[:n, X] - x) < 9) & (np.abs(self.f[:n, Y] - y) < 9) & (self.g[:n, CELLID] == k) & (self.g[:n, KIND] == MITO)
        return [int(j) for j in np.flatnonzero(sel) if j < own]

    def _vesicles(self, k, w, cdf, ax) -> None:
        """Lysosomes, endosomes and a few lipid droplets, crowded around the nucleus."""
        rng = self.rng
        m = int(round(165 * float((w > 0).sum()) / 9000.0))
        body = np.cumsum((w * np.clip(self.cells.fields[k, ..., F_H] / 26.0, 0.05, 1.0)).ravel())
        for v in range(m):
            i = int(self.meta[0])
            if i >= len(self.f):
                return
            self.meta[0] += 1
            q = int(np.searchsorted(body, rng.random() * body[-1]))
            fi = self.f[i]
            fi[X], fi[Y] = ax[q % self.cells.g] + rng.uniform(-1, 1), ax[q // self.cells.g] + rng.uniform(-1, 1)
            droplet = rng.random() < 0.20
            fi[R] = fi[R0] = np.clip(rng.lognormal(-0.05 if droplet else 0.0, 0.33), 0.5, 2.6)
            fi[ZF], fi[L], fi[FADE] = rng.random(), 1.0, 1.0
            fi[Z] = fi[ZF] * self._at(k, fi[X], fi[Y], F_H)
            fi[C], fi[TEX] = rng.uniform(0.3, 1.0), rng.uniform(0, 6.28)
            self.g[i, [KIND, CELLID, COMP, TOW, DOCK]] = DROPLET if droplet else VESICLE, k, -1, -1, -1

    # -- time ----------------------------------------------------------------------------------

    def _run(self, dt: float, events: bool = True, longest: float = SUBSTEP) -> None:
        n = max(1, math.ceil(dt / longest - 1e-9))
        advance(self.f, self.g, self.nb, self.ew, self.meta, self.free, self.env, self.cells.fields, self.flow,
                self.clock, n, dt / n, self.s, self.ev, events)

    def step(self, dt: float, longest: float = SUBSTEP) -> list[tuple[str, float, float, int]]:
        """Advance by ``dt``; returns what happened as ``(event, x, y, cell)``."""
        if dt <= 0.0:
            return []
        self._run(dt, longest=longest)
        out = [(EVENT_NAMES[int(e[0])], float(e[1]), float(e[2]), int(e[3])) for e in self.ev[: self.meta[3]]]
        self.meta[3] = 0
        return out

    # -- description ---------------------------------------------------------------------------

    @property
    def n(self) -> int:
        return int(self.meta[0])

    def mitochondria(self) -> list[np.ndarray]:
        """Node indices of every mitochondrion, ordered along the tubule where it is unbranched."""
        if self.meta[2]:
            _label(self.g, self.nb, self.meta, np.empty(len(self.f), np.int64))
        out, n = [], self.n
        seen = self.g[:n, KIND] != MITO
        deg = (self.nb[:n] >= 0).sum(1)
        starts = np.concatenate([np.flatnonzero(~seen & (deg < 2)), np.flatnonzero(~seen & (deg >= 2))])
        for i in starts:
            if seen[i]:
                continue
            chain, stack = [], [int(i)]
            seen[i] = True
            while stack:
                a = stack.pop()
                chain.append(a)
                for b in self.nb[a]:
                    if b >= 0 and not seen[b]:
                        seen[b] = True
                        stack.append(int(b))
            out.append(np.array(chain))
        return out
