"""Spread U2OS-like cells: contour mechanics, nuclei, retraction fibres and organelles.

Each cell is a closed membrane contour of ``N_NODE`` points on glass, plus free bodies
(nucleus, mitochondria, vesicles) dragged along by its cytoplasm.  The culture lives on a
torus, so the dish continues seamlessly in every direction.

* **Free edges** are pulled in by line tension and contractility and held by adhesions
  ("pegs") fixed to the glass.  Between two pegs the edge hangs as a concave arc.  When a peg
  has served its time it weakens, the edge retracts smoothly to the next ones and may leave a
  retraction fibre behind.
* **Lamellipodia** are patches of activity that switch on and off along the contour and push
  the edge outwards.  They prefer free space and the current direction of travel and stop on
  touching a neighbour (contact inhibition), so cells crawl into gaps and share curved,
  slightly overlapping borders.
* **Neighbours** press on each other's thin margin.  A cell that advances indents the other one.
* **Nuclei** sit off-centre, turn slowly, are squeezed by an approaching edge and carry
  nucleoli at individual depths.
* **Organelles** rattle in the cytoskeleton and are now and then carried along microtubules.

Every random process is an Ornstein-Uhlenbeck process or a Poisson process with rates per unit
time, and every switch acts through a smooth envelope: results do not depend on the step size
and nothing jumps.  Distances are world pixels (about 1 um); time is in simulation seconds, in
which cell crawling is compressed roughly 30-fold so that a class can watch it.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

N_NODE = 96        # contour nodes per cell
N_PATCH = 3        # lamellipodial activity patches per cell
N_FIBRE = 10       # retraction fibres per cell
N_MITO = 96        # mitochondria per cell
N_VES = 58         # vesicles and lipid droplets per cell
N_ORG = N_MITO + N_VES
N_NUCL = 5         # nucleoli per nucleus, at most
N_FORM = 8         # nuclear outline harmonics 2..5 (cos, sin)

WIN = 100          # width of the coarse window around each cell ...
GRID = 2.0         # ... and its spacing (world px)

SUBSTEP = 0.5      # longest internal time step

# ── Nucleus fields ───────────────────────────────────────────────────────────
(NX, NY, NVX, NVY, NANG, NSPIN, NRX, NRY, OFX, OFY, MTX, MTY, NC) = range(13)
# ── Geometry fields ──────────────────────────────────────────────────────────
(AREA, CX, CY, PERIM, NG) = range(5)
# ── Activity patch fields ────────────────────────────────────────────────────
(A_POS, A_WID, A_AMP, A_GOAL, A_LEFT, NA) = range(6)
# ── Retraction fibre fields ──────────────────────────────────────────────────
(F_ON, F_X, F_Y, F_NODE, F_G, F_LEFT, F_BOW, NF) = range(8)
# ── Organelle fields ─────────────────────────────────────────────────────────
(O_X, O_Y, O_JX, O_JY, O_VX, O_VY, O_TX, O_TY, O_LEFT, O_Z, O_SIZE, O_ANG, O_SPIN, O_CURV,
 O_BEND, O_AMP, NO) = range(17)
# ── Nucleolus fields (positions relative to the nuclear radii) ───────────────
(U_X, U_Y, U_R, U_Z, U_E, U_A, U_HX, U_HY, NU) = range(9)

# ── Contour mechanics ────────────────────────────────────────────────────────
LINE = 4.2         # line tension / drag (px^2 per s)
SIGMA = 0.24       # contractile pressure / drag (px per s); LINE / SIGMA = radius of free arcs
K_AREA = 0.60      # extra pressure per relative area error, outside the normal range
V_EDGE = 1.90      # speed of a fully active free edge (px per s)
K_PEG = 2.6        # stiffness of a full-strength peg / drag (1 / s)
PEG_RATE = 0.0110  # new pegs per quiet node and second ...
PEG_GAP = 5        # ... if the next peg is more than this many nodes away
PEG_LIFE = 55.0    # mean life of a peg before it starts to yield (s)
PEG_ON, PEG_OFF = 3.0, 5.0
K_PUSH = 0.9       # stiffness of the contact with a neighbour (1 / s)
K_HOLD = 0.10      # weak adhesion that closes slits between neighbours (1 / s)
REACH = 9.0        # contacts are felt up to this distance
CLEFT = 3.0        # two stretches of one contour do not come closer than this ...
FOLD = 7           # ... if they are more than this many nodes apart
NUC_CLEAR = 4.5    # cytoplasm between nucleus and membrane


@njit(cache=True, inline="always")
def step01(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True)
def uni(rs):
    """Uniform deviate from a splitmix64 stream (numba's own generator is global state)."""
    rs[0] = rs[0] + np.uint64(0x9E3779B97F4A7C15)
    z = rs[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def gau(rs):
    return math.sqrt(-2.0 * math.log(1.0 - uni(rs))) * math.cos(2.0 * math.pi * uni(rs))


@njit(cache=True, inline="always")
def hit(rs, rate, h):
    """One Poisson event of the given rate within ``h``."""
    return uni(rs) < 1.0 - math.exp(-rate * h)


@njit(cache=True)
def sample_grad(f, x, y):
    """Bilinear value and gradient (per grid unit) of a coarse window field."""
    m = f.shape[0]
    x = min(max(x, 0.0), m - 1.001)
    y = min(max(y, 0.0), m - 1.001)
    i, j = int(x), int(y)
    u, v = x - i, y - j
    a, b, c, d = f[j, i], f[j, i + 1], f[j + 1, i], f[j + 1, i + 1]
    val = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v
    return val, (b - a) * (1 - v) + (d - c) * v, (c - a) * (1 - u) + (d - b) * u


@njit(cache=True)
def measure(P, nrm, geo):
    """Outward normals, area, centroid and perimeter of every contour."""
    n, K = P.shape[0], P.shape[1]
    for c in range(n):
        a = sx = sy = per = 0.0
        ox, oy = P[c, 0, 0], P[c, 0, 1]
        for i in range(K):
            j = i + 1 if i + 1 < K else 0
            m = i - 1 if i > 0 else K - 1
            x0, y0 = P[c, i, 0] - ox, P[c, i, 1] - oy
            x1, y1 = P[c, j, 0] - ox, P[c, j, 1] - oy
            w = x0 * y1 - x1 * y0
            a += w
            sx += (x0 + x1) * w
            sy += (y0 + y1) * w
            per += math.hypot(x1 - x0, y1 - y0)
            tx, ty = P[c, j, 0] - P[c, m, 0], P[c, j, 1] - P[c, m, 1]
            q = math.hypot(tx, ty) + 1e-9
            nrm[c, i, 0], nrm[c, i, 1] = ty / q, -tx / q
        a *= 0.5
        geo[c, AREA] = a
        geo[c, CX] = ox + sx / (6.0 * a)
        geo[c, CY] = oy + sy / (6.0 * a)
        geo[c, PERIM] = per


@njit(cache=True)
def find_contacts(P, nrm, W, H, dist, away, cleft, heal):
    """Signed distance of every node to the nearest foreign contour, and that contour's normal.

    ``dist`` is negative where the node lies inside its neighbour, 1e9 where nobody is near.
    ``cleft`` is the distance to the opposite bank of an indentation of the own contour.  ``heal``
    marks what lies between two stretches that have come close: positive for the bottom of a narrow
    cleft, which zips up, negative for the end of a thin tail, which is drawn in.
    """
    cleft[:] = 1e9
    heal[:] = 0.0
    n, K = P.shape[0], P.shape[1]
    nbx, nby = max(3, int(W / REACH)), max(3, int(H / REACH))
    bx, by = W / nbx, H / nby
    head = np.full(nbx * nby, -1, np.int64)
    link = np.empty(n * K, np.int64)
    qx = np.empty(n * K)
    qy = np.empty(n * K)
    for c in range(n):
        for k in range(K):
            m = c * K + k
            qx[m] = P[c, k, 0] - W * math.floor(P[c, k, 0] / W)
            qy[m] = P[c, k, 1] - H * math.floor(P[c, k, 1] / H)
            b = min(int(qy[m] / by), nby - 1) * nbx + min(int(qx[m] / bx), nbx - 1)
            link[m] = head[b]
            head[b] = m
    for c in range(n):
        for k in range(K):
            m = c * K + k
            i0, j0 = min(int(qx[m] / bx), nbx - 1), min(int(qy[m] / by), nby - 1)
            best, bi, bdx, bdy = REACH * REACH, -1, 0.0, 0.0
            own, oi = 81.0, -1
            for dj in range(-1, 2):
                for di in range(-1, 2):
                    e = head[((j0 + dj) % nby) * nbx + (i0 + di) % nbx]
                    while e >= 0:
                        if e // K != c:
                            dx, dy = qx[m] - qx[e], qy[m] - qy[e]
                            dx -= W * round(dx / W)
                            dy -= H * round(dy / H)
                            d2 = dx * dx + dy * dy
                            if d2 < best:
                                best, bi, bdx, bdy = d2, e, dx, dy
                        else:
                            q = abs(e % K - k)
                            if min(q, K - q) > FOLD:
                                dx, dy = P[c, k, 0] - P[c, e % K, 0], P[c, k, 1] - P[c, e % K, 1]
                                d2 = dx * dx + dy * dy
                                if d2 < own:
                                    own, oi = d2, e % K
                        e = link[e]
            if bi < 0:
                dist[c, k] = 1e9
            else:
                ax, ay = nrm[bi // K, bi % K, 0], nrm[bi // K, bi % K, 1]
                dist[c, k] = bdx * ax + bdy * ay
                away[c, k, 0], away[c, k, 1] = ax, ay
            if oi < 0 or nrm[c, k, 0] * nrm[c, oi, 0] + nrm[c, k, 1] * nrm[c, oi, 1] > 0.2:
                continue
            q = math.sqrt(own) + 1e-6
            span = (oi - k) % K
            first, span = (k, span) if span <= K // 2 else (oi, K - span)
            # The loop between both nodes runs clockwise around a cleft, counter-clockwise around a tail
            loop = 0.0
            x0, y0 = P[c, first, 0], P[c, first, 1]
            for i in range(first + 1, first + span):
                u, v = i % K, (i + 1) % K
                loop += (P[c, u, 0] - x0) * (P[c, v, 1] - y0) - (P[c, v, 0] - x0) * (P[c, u, 1] - y0)
            if loop < 0.0:
                ahead = (P[c, oi, 0] - P[c, k, 0]) * nrm[c, k, 0] + (P[c, oi, 1] - P[c, k, 1]) * nrm[c, k, 1]
                cleft[c, k] = q if ahead > 0.0 else -q
                mark = step01((9.0 - q) / 4.0)
            elif span <= K // 4:
                mark = -step01((4.5 - q) / 2.5)
            else:
                continue                      # a waist, not an appendage
            for i in range(first, first + span + 1):
                if abs(mark) > abs(heal[c, i % K]):
                    heal[c, i % K] = mark


@njit(cache=True)
def find_folds(P, fold, knot):
    """Mark the nodes of every loop in which a contour crosses itself, and where it does.

    ``fold`` is +1 around a pocket of medium that two lobes have closed off, -1 on a membrane
    that lies folded over the cell, 0 on the regular outline.
    """
    n, K = P.shape[0], P.shape[1]
    fold[:] = 0.0
    for c in range(n):
        for i in range(K):
            ax, ay = P[c, i, 0], P[c, i, 1]
            i1 = (i + 1) % K
            ex, ey = P[c, i1, 0] - ax, P[c, i1, 1] - ay
            for s in range(2, K // 4):
                j = (i + s) % K
                cx, cy = P[c, j, 0] - ax, P[c, j, 1] - ay
                if abs(cx) > 14.0 or abs(cy) > 14.0:
                    continue
                j1 = (j + 1) % K
                gx, gy = P[c, j1, 0] - P[c, j, 0], P[c, j1, 1] - P[c, j, 1]
                den = ex * gy - ey * gx
                if den == 0.0:
                    continue
                t, u = (cx * gy - cy * gx) / den, (cx * ey - cy * ex) / den
                if t < 0.0 or t > 1.0 or u < 0.0 or u > 1.0:
                    continue
                kx, ky = ax + t * ex, ay + t * ey
                loop = 0.0
                for m in range(i + 1, i + s):
                    q, r = m % K, (m + 1) % K
                    loop += (P[c, q, 0] - kx) * (P[c, r, 1] - ky) - (P[c, r, 0] - kx) * (P[c, q, 1] - ky)
                for m in range(i + 1, i + s + 1):
                    q = m % K
                    fold[c, q] = 1.0 if loop < 0.0 else -1.0
                    knot[c, q, 0], knot[c, q, 1] = kx, ky


@njit(cache=True)
def nucleus_gap(nuc, x, y, pad):
    """(normalised radius - 1) at (x, y) for the nuclear ellipse grown by ``pad``, and its gradient."""
    c, s = math.cos(nuc[NANG]), math.sin(nuc[NANG])
    dx, dy = x - nuc[NX], y - nuc[NY]
    a, b = nuc[NRX] + pad, nuc[NRY] + pad
    u, v = (dx * c + dy * s) / a, (-dx * s + dy * c) / b
    r = math.sqrt(u * u + v * v) + 1e-9
    gu, gv = u / (r * a), v / (r * b)
    gx, gy = gu * c - gv * s, gu * s + gv * c
    g = math.hypot(gx, gy) + 1e-9
    return (r - 1.0) / g, gx / g, gy / g


@njit(cache=True)
def advance_cells(P, nrm, geo, act, pat, peg, pegq, touch, polar, slender, nuc, area0, overlap, speed, fib,
                  dist, away, cleft, heal, fold, knot, W, H, h, rs):
    """One mechanical substep of all contours, pegs, lamellipodia and nuclei."""
    n, K = P.shape[0], P.shape[1]
    measure(P, nrm, geo)
    find_contacts(P, nrm, W, H, dist, away, cleft, heal)
    find_folds(P, fold, knot)
    new = np.empty((K, 2))
    a_touch = 1.0 - math.exp(-h / 1.5)
    for c in range(n):
        area, ds = geo[c, AREA], geo[c, PERIM] / K
        sp = speed[c]
        # ── polarity wanders; activity patches come and go ──
        polar[c] += gau(rs) * math.sqrt(h * sp) * 0.10
        for m in range(N_PATCH):
            pat[c, m, A_LEFT] -= h * sp
            if pat[c, m, A_LEFT] <= 0.0:
                if pat[c, m, A_GOAL] > 0.0:
                    pat[c, m, A_GOAL] = 0.0
                    pat[c, m, A_LEFT] = 5.0 + 14.0 * uni(rs)
                elif pat[c, m, A_AMP] < 0.03:
                    # Best of a few random spots: free space ahead wins
                    best, spot = -9.0, 0.0
                    for t in range(6):
                        k = int(uni(rs) * K) % K
                        ahead = nrm[c, k, 0] * math.cos(polar[c]) + nrm[c, k, 1] * math.sin(polar[c])
                        q = 1.6 * (1.0 - touch[c, k]) + uni(rs) + 0.5 * ahead + slender[c] * abs(ahead)
                        if q > best:
                            best, spot = q, float(k)
                    pat[c, m, A_POS] = spot
                    pat[c, m, A_WID] = 3.0 + 6.5 * uni(rs)
                    pat[c, m, A_GOAL] = 0.45 + 0.55 * uni(rs)
                    pat[c, m, A_LEFT] = 14.0 + 26.0 * uni(rs)
            tau = 4.0 if pat[c, m, A_GOAL] > 0.0 else 5.5
            pat[c, m, A_AMP] += (pat[c, m, A_GOAL] - pat[c, m, A_AMP]) * (1.0 - math.exp(-h * sp / tau))
            pat[c, m, A_POS] += gau(rs) * math.sqrt(h * sp) * 0.35
        room = step01((1.20 * area0[c] - area) / (0.45 * area0[c]))
        for k in range(K):
            a = 0.0
            for m in range(N_PATCH):
                d = k - pat[c, m, A_POS]
                d -= K * round(d / K)
                a += pat[c, m, A_AMP] * math.exp(-0.5 * (d / pat[c, m, A_WID]) ** 2)
            act[c, k] = min(a, 1.0) * (1.0 - 0.92 * touch[c, k])
        # Spreading is the work of lamellipodia; turgor only prevents collapse
        press = -SIGMA + K_AREA * (max(0.62 - area / area0[c], 0.0) - max(area / area0[c] - 1.05, 0.0))
        # ── nodes ──
        for k in range(K):
            i, j = (k - 1) % K, (k + 1) % K
            nx, ny = nrm[c, k, 0], nrm[c, k, 1]
            x, y = P[c, k, 0], P[c, k, 1]
            ex, ey = P[c, j, 0] - x, P[c, j, 1] - y
            fx, fy = P[c, i, 0] - x, P[c, i, 1] - y
            le, lf = math.hypot(ex, ey), math.hypot(fx, fy)
            # Kinks and what is being drawn in straighten faster than line tension alone would do
            iron = max(2.5 * step01(1.6 * (ex * fx + ey * fy) / (le * lf + 1e-9) + 0.4), -1.2 * heal[c, k])
            vn = ((ex + fx) * nx + (ey + fy) * ny) * min(LINE / (ds * ds) + 0.5 * iron, 0.45 / h)
            vn += press + V_EDGE * act[c, k] * room * sp
            drag = 1.0
            g = peg[c, k, 0]
            off = (pegq[c, k, 0] - x) * nx + (pegq[c, k, 1] - y) * ny
            stiff = K_PEG * g
            vn += stiff * off
            drag += h * stiff
            vx, vy = vn * nx, vn * ny
            # ── neighbours ──
            s = dist[c, k]
            near = 0.0
            if s < 1e8:
                gap = s + overlap[c]
                near = step01((4.5 - gap) / 4.0)
                if gap < 0.0:
                    f = K_PUSH * min(-gap, 6.0)
                    drag += h * K_PUSH
                elif gap < 7.0:
                    f = -K_HOLD * gap * (1.0 - gap / 7.0) * 2.0
                else:
                    f = 0.0
                vx += f * away[c, k, 0]
                vy += f * away[c, k, 1]
            q = cleft[c, k]
            if q < 6.0:
                # Banks of an indentation stop each other, and part again where they have crossed
                near = max(near, step01((6.0 - q) / 2.0))
                f = 0.5 * min(max(CLEFT - q, 0.0), 5.0)
                vx -= f * nx
                vy -= f * ny
            # Narrow clefts zip up from the bottom, thin tails and folds are drawn in
            vx += 2.2 * heal[c, k] * nx
            vy += 2.2 * heal[c, k] * ny
            touch[c, k] += (near - touch[c, k]) * a_touch
            # ── the nucleus is stiff: the edge gives way ──
            gap, gx, gy = nucleus_gap(nuc[c], x, y, NUC_CLEAR)
            if gap < 0.0:
                vx -= 0.9 * gap * gx
                vy -= 0.9 * gap * gy
                nuc[c, NVX] += 0.012 * gap * gx * h
                nuc[c, NVY] += 0.012 * gap * gy * h
            # Nodes slide along the contour to stay evenly spaced; motion proper is normal
            tx, ty = -ny, nx
            vt = 0.55 * (le - lf) + 0.25 * iron * ((ex + fx) * tx + (ey + fy) * ty)
            q = vx * nx + vy * ny
            if fold[c, k] != 0.0:
                # Whatever is tied off by a crossing shrinks towards it within seconds, and the
                # membrane left over evens out until the crossing dissolves
                gx, gy = knot[c, k, 0] - x, knot[c, k, 1] - y
                f = 0.8 * step01(0.5 * math.hypot(gx, gy) - 0.5)
                gx, gy = f * gx + 0.9 * (ex + fx), f * gy + 0.9 * (ey + fy)
                q, vt, drag = gx * nx + gy * ny, gx * tx + gy * ty, 1.0
                peg[c, k, 2] = 0.0
            new[k, 0] = x + h * (q * nx / drag + vt * tx)
            new[k, 1] = y + h * (q * ny / drag + vt * ty)
        for k in range(K):
            nx, ny = nrm[c, k, 0], nrm[c, k, 1]
            q = (new[k, 0] - P[c, k, 0]) * nx + (new[k, 1] - P[c, k, 1]) * ny
            P[c, k, 0], P[c, k, 1] = new[k, 0], new[k, 1]
            # ── pegs: (strength, time left, goal); they keep the edge's position on the glass ──
            off = (pegq[c, k, 0] - new[k, 0]) * nx + (pegq[c, k, 1] - new[k, 1]) * ny
            pegq[c, k, 0] = new[k, 0] + off * nx
            pegq[c, k, 1] = new[k, 1] + off * ny
            if peg[c, k, 2] > 0.0:
                strain = max(0.0, abs(off) - 1.6)
                peg[c, k, 1] -= h * sp * (1.0 + 1.5 * strain + 7.0 * act[c, k] + 6.0 * abs(heal[c, k]))
                if peg[c, k, 1] <= 0.0:
                    peg[c, k, 2] = 0.0
                    # A yielding peg on a free, quiet edge leaves a retraction fibre
                    if act[c, k] < 0.2 and touch[c, k] < 0.5 and uni(rs) < 0.6:
                        for m in range(N_FIBRE):
                            if fib[c, m, F_ON] == 0.0:
                                fib[c, m, F_ON] = 1.0
                                fib[c, m, F_X], fib[c, m, F_Y] = new[k, 0], new[k, 1]
                                fib[c, m, F_NODE] = k
                                fib[c, m, F_G] = 0.0
                                fib[c, m, F_LEFT] = 14.0 + 30.0 * uni(rs)
                                fib[c, m, F_BOW] = 0.10 * gau(rs)
                                break
            elif peg[c, k, 0] < 0.05 and act[c, k] < 0.5:
                lone = True
                for i in range(1, PEG_GAP + 1):
                    if peg[c, (k + i) % K, 2] > 0.0 or peg[c, k - i, 2] > 0.0:
                        lone = False
                if lone and hit(rs, PEG_RATE * sp * (1.0 - 0.75 * touch[c, k]), h):
                    peg[c, k, 2] = 0.5 + 0.5 * uni(rs)
                    peg[c, k, 1] = -PEG_LIFE * math.log(1.0 - 0.999 * uni(rs)) + 6.0
                    pegq[c, k, 0], pegq[c, k, 1] = new[k, 0], new[k, 1]
            tau = PEG_ON if peg[c, k, 2] > peg[c, k, 0] else PEG_OFF
            peg[c, k, 0] += (peg[c, k, 2] - peg[c, k, 0]) * (1.0 - math.exp(-h / tau))
        for m in range(N_FIBRE):
            if fib[c, m, F_ON] == 0.0:
                continue
            k = int(fib[c, m, F_NODE])
            ln = math.hypot(fib[c, m, F_X] - P[c, k, 0], fib[c, m, F_Y] - P[c, k, 1])
            out = (fib[c, m, F_X] - P[c, k, 0]) * nrm[c, k, 0] + (fib[c, m, F_Y] - P[c, k, 1]) * nrm[c, k, 1]
            fib[c, m, F_LEFT] -= h * sp
            want = step01((out - 1.0) / 3.0) * step01((26.0 - ln) / 6.0) * (1.0 - touch[c, k])
            if fib[c, m, F_LEFT] <= 0.0:
                want = 0.0
            fib[c, m, F_G] += (want - fib[c, m, F_G]) * (1.0 - math.exp(-h / 3.0))
            if fib[c, m, F_LEFT] < -14.0 and fib[c, m, F_G] < 0.01:
                fib[c, m, F_ON] = 0.0
        # ── nucleus follows the cell body, lagging behind ──
        ax = 0.10 * (geo[c, CX] + nuc[c, OFX] - nuc[c, NX])
        ay = 0.10 * (geo[c, CY] + nuc[c, OFY] - nuc[c, NY])
        q = 1.0 - math.exp(-h / 2.5)
        nuc[c, NVX] += (ax * 0.6 - nuc[c, NVX]) * q + gau(rs) * 0.020 * math.sqrt(q * sp)
        nuc[c, NVY] += (ay * 0.6 - nuc[c, NVY]) * q + gau(rs) * 0.020 * math.sqrt(q * sp)
        nuc[c, NX] += h * nuc[c, NVX]
        nuc[c, NY] += h * nuc[c, NVY]
        q = 1.0 - math.exp(-h / 9.0)
        nuc[c, NSPIN] += -nuc[c, NSPIN] * q + gau(rs) * 0.0065 * math.sqrt(q * sp)
        nuc[c, NANG] += h * nuc[c, NSPIN]


# ── Organelles ───────────────────────────────────────────────────────────────

@njit(cache=True)
def advance_organelles(org, nuc, dnuc, dcent, inside, ox, oy, h, rs):
    """Rattling, occasional directed runs and confinement of mitochondria and vesicles.

    ``inside`` is the coarse map of how deep a point lies inside its cell (0 at the edge).
    """
    a_j = math.exp(-h / 0.9)
    b_j = math.sqrt(1.0 - a_j * a_j)
    a_v = 1.0 - math.exp(-h / 0.8)
    for c in range(org.shape[0]):
        for m in range(org.shape[1]):
            o = org[c, m]
            mito = m < N_MITO
            jig = 0.10 if mito else 0.17
            o[O_JX] = a_j * o[O_JX] + b_j * jig * gau(rs)
            o[O_JY] = a_j * o[O_JY] + b_j * jig * gau(rs)
            # Saltatory transport along microtubules, which radiate from beside the nucleus
            o[O_LEFT] -= h
            if o[O_LEFT] <= 0.0:
                if o[O_TX] != 0.0 or o[O_TY] != 0.0:
                    o[O_TX] = o[O_TY] = 0.0
                    o[O_LEFT] = -(55.0 if mito else 24.0) * math.log(1.0 - 0.999 * uni(rs))
                else:
                    dx, dy = o[O_X] - nuc[c, MTX] - nuc[c, NX], o[O_Y] - nuc[c, MTY] - nuc[c, NY]
                    d = math.hypot(dx, dy) + 1e-6
                    v = (0.5 if mito else 1.5) * (0.5 + uni(rs))
                    if uni(rs) < step01((d - 8.0) / 38.0) * 0.8 + 0.1:
                        v = -v
                    t = 0.45 * gau(rs)
                    ct, st = math.cos(t), math.sin(t)
                    o[O_TX] = v * (dx * ct - dy * st) / d
                    o[O_TY] = v * (dx * st + dy * ct) / d
                    o[O_LEFT] = 1.5 + 4.0 * uni(rs)
            o[O_VX] += (o[O_TX] - o[O_VX]) * a_v
            o[O_VY] += (o[O_TY] - o[O_VY]) * a_v
            gx = (o[O_X] - ox[c]) / GRID
            gy = (o[O_Y] - oy[c]) / GRID
            e, ex, ey = sample_grad(inside[c], gx, gy)
            vx, vy = o[O_VX] + o[O_JX], o[O_VY] + o[O_JY]
            if e < 0.62:
                q = math.hypot(ex, ey) + 1e-4
                f = 2.4 * (0.62 - e)
                vx += f * ex / q
                vy += f * ey / q
            gap, ux, uy = nucleus_gap(nuc[c], o[O_X], o[O_Y], 0.6)
            if gap < 0.0:
                vx -= 0.8 * gap * ux
                vy -= 0.8 * gap * uy
            # Carried along by the cytoplasm: with the nucleus nearby, with the cell further out
            w = math.exp(-max(gap, 0.0) / 14.0)
            o[O_X] += h * vx + w * dnuc[c, 0] + (1.0 - w) * dcent[c, 0]
            o[O_Y] += h * vy + w * dnuc[c, 1] + (1.0 - w) * dcent[c, 1]
            if mito:
                q = 1.0 - math.exp(-h / 3.0)
                o[O_SPIN] += -o[O_SPIN] * q + 0.045 * gau(rs) * math.sqrt(2.0 * q)
                o[O_BEND] += -o[O_BEND] * q + 0.009 * gau(rs) * math.sqrt(2.0 * q)
                o[O_ANG] += h * o[O_SPIN]
                o[O_CURV] += h * (o[O_BEND] - 0.035 * o[O_CURV])
            q = 1.0 - math.exp(-h / 30.0)
            o[O_Z] += -o[O_Z] * q + 1.1 * gau(rs) * math.sqrt(q)


# ── Coarse shape windows ─────────────────────────────────────────────────────

@njit(cache=True, inline="always")
def insert_crossing(xs, turn, m, x, up):
    """Add a crossing of contour and scan line to the sorted list of ``m`` crossings.

    ``turn`` holds the change of the winding number: a fold of the membrane counts as cell,
    not as a hole.
    """
    i = m
    while i > 0 and xs[i - 1] > x:
        xs[i], turn[i] = xs[i - 1], turn[i - 1]
        i -= 1
    xs[i], turn[i] = x, 1.0 if up else -1.0


@njit(cache=True)
def window_cover(P, ox, oy, out):
    """Area coverage of each contour on its coarse window (exact horizontally, 3 lines per row)."""
    n, K = P.shape[0], P.shape[1]
    xs = np.empty(64)
    turn = np.empty(64)
    sub = 3
    out[:] = 0.0
    for c in range(n):
        for r in range(WIN * sub):
            y = (r + 0.5) / sub - 0.5
            m = 0
            for k in range(K):
                j = k + 1 if k + 1 < K else 0
                y0, y1 = (P[c, k, 1] - oy[c]) / GRID, (P[c, j, 1] - oy[c]) / GRID
                if (y0 <= y) != (y1 <= y) and m < 64:
                    x0, x1 = (P[c, k, 0] - ox[c]) / GRID, (P[c, j, 0] - ox[c]) / GRID
                    insert_crossing(xs, turn, m, x0 + (y - y0) / (y1 - y0) * (x1 - x0) + 0.5, y0 > y1)
                    m += 1
            row = r // sub
            wind = 0.0
            for q in range(m - 1):
                wind += turn[q]
                a, b = max(xs[q], 0.0), min(xs[q + 1], WIN - 1e-6)
                if wind < 0.5 or b <= a:
                    continue
                ia, ib = int(a), int(b)
                if ia == ib:
                    out[c, row, ia] += (b - a) / sub
                else:
                    out[c, row, ia] += (ia + 1 - a) / sub
                    for i in range(ia + 1, ib):
                        out[c, row, i] += 1.0 / sub
                    out[c, row, ib] += (b - ib) / sub


def depth_map(cover: np.ndarray, sigma: float) -> np.ndarray:
    """0 on the outline and beyond, rising to 1 about two ``sigma`` (world px) inside."""
    flat = cover.reshape(-1, WIN)              # one call for all; cells stay clear of the window rims
    out = cv2.GaussianBlur(flat, (0, 0), sigma / GRID, borderType=cv2.BORDER_CONSTANT)
    np.subtract(np.multiply(out, 2.0, out=out), 1.0, out=out)
    return np.maximum(out, 0.0, out=out).reshape(cover.shape)


class Culture:
    """State of all cells in a ``width`` x ``height`` dish with periodic borders."""

    def __init__(self, n_cells: int, width: float, height: float, seed: int):
        rng = np.random.default_rng(int(seed) * 7919 + 17)
        self.n, self.W, self.H = int(n_cells), float(width), float(height)
        n = self.n
        self.rs = np.array([(int(seed) * 2654435761 + 97) % 2 ** 63], dtype=np.uint64)

        # Room to cover almost all of the glass, up to their natural size
        mean = min(0.95 * self.W * self.H / max(n, 1), 7200.0)
        size = np.exp(rng.normal(0.0, 0.24, n))
        self.area0 = mean * np.clip(size / size.mean(), 0.55, 1.6)
        self.area_rest = self.area0.copy()
        self.scale = np.sqrt(self.area0 / 5400.0)       # linear size relative to a typical cell

        x, y, gap = self._scatter(rng)
        r = np.sqrt(self.area0 / np.pi)
        r0 = np.minimum(0.42 * r, 0.44 * gap)           # nobody starts inside somebody else
        th = 2.0 * np.pi * np.arange(N_NODE) / N_NODE
        long_axis = rng.uniform(0.0, np.pi, n)
        aspect = np.exp(np.abs(rng.normal(0.0, 0.32, n)))
        self.P = np.empty((n, N_NODE, 2))
        for c in range(n):
            a, b = r0[c], r0[c] / aspect[c]
            u, v = a * np.cos(th), b * np.sin(th)
            ca, sa = math.cos(long_axis[c]), math.sin(long_axis[c])
            self.P[c, :, 0] = x[c] + u * ca - v * sa
            self.P[c, :, 1] = y[c] + u * sa + v * ca
        self.nrm = np.zeros_like(self.P)
        self.geo = np.zeros((n, NG))
        self.act = np.zeros((n, N_NODE))
        self.touch = np.zeros((n, N_NODE))
        self.dist = np.full((n, N_NODE), 1e9)
        self.away = np.zeros((n, N_NODE, 2))
        self.cleft = np.full((n, N_NODE), 1e9)
        self.heal = np.zeros((n, N_NODE))
        self.fold = np.zeros((n, N_NODE))
        self.knot = np.zeros((n, N_NODE, 2))
        self.peg = np.zeros((n, N_NODE, 3))
        self.pegq = self.P.copy()
        self.pat = np.zeros((n, N_PATCH, NA))
        self.pat[..., A_WID] = 4.0
        self.pat[..., A_LEFT] = rng.uniform(0.0, 12.0, (n, N_PATCH))
        self.fib = np.zeros((n, N_FIBRE, NF))
        self.polar = long_axis + np.pi * rng.integers(0, 2, n)
        # Some cells are broad all round, others stretch out along their direction of travel
        self.slender = 0.5 + 3.0 * rng.random(n)
        self.overlap = rng.uniform(1.2, 3.6, n)         # how far lamellae slip over each other

        # ── nuclei ──
        self.nuc = np.zeros((n, NC))
        rn = 12.6 * np.clip(self.scale, 0.45, 1.25) ** 0.7 * np.exp(rng.normal(0.0, 0.07, n))
        asp = np.exp(np.abs(rng.normal(0.10, 0.13, n)))
        self.nuc[:, NX], self.nuc[:, NY] = x, y
        self.nuc[:, NANG] = long_axis + rng.normal(0.0, 0.5, n)
        self.nuc[:, NRX], self.nuc[:, NRY] = rn * np.sqrt(asp), rn / np.sqrt(asp)
        d, a = 0.16 * r * rng.random(n), rng.uniform(0.0, 2.0 * np.pi, n)
        self.nuc[:, OFX], self.nuc[:, OFY] = d * np.cos(a), d * np.sin(a)
        # Microtubule organising centre / Golgi side of the nucleus: the cell is thicker there
        a = a + np.pi + rng.normal(0.0, 0.6, n)
        self.nuc[:, MTX], self.nuc[:, MTY] = 0.95 * rn * np.cos(a), 0.95 * rn * np.sin(a)
        sd = np.repeat([0.042, 0.026, 0.016, 0.010], 2)
        self.form0 = rng.normal(0.0, 1.0, (n, N_FORM)) * sd
        self.form = self.form0.copy()
        self._form_sd = 0.35 * sd
        self.nucl = np.zeros((n, N_NUCL, NU))
        k = rng.choice([1, 2, 2, 3, 3, 4, 5], n)
        for c in range(n):
            for m in range(k[c]):
                for _ in range(20):
                    q, t = 0.66 * math.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
                    u, v = q * math.cos(t), q * math.sin(t)
                    size = rng.uniform(0.11, 0.24) * (1.25 if k[c] < 3 else 0.95)
                    if all(math.hypot(u - o[U_X], v - o[U_Y]) > size + o[U_R] + 0.08 for o in self.nucl[c, :m]):
                        break
                self.nucl[c, m, :] = (u, v, size, rng.normal(0.0, 0.9), rng.uniform(0.0, 0.32),
                                      rng.uniform(0, np.pi), u, v)

        self._slow_rng = np.random.default_rng(int(seed) * 31 + 11)

        # Let the discs spread, meet and crawl for a while: borders form by contact
        self.speed = np.ones(n)
        self.time = 0.0
        self.ox = np.zeros(n)
        self.oy = np.zeros(n)
        spread = np.full(n, 2.2)
        self.pat[..., A_AMP] = 0.35
        self.pat[..., A_POS] = rng.uniform(0, N_NODE, (n, N_PATCH))
        self._mechanics(0.5, 150, spread)
        self._mechanics(0.5, 170, self.speed)
        self.refresh_windows()
        self._place_organelles(rng)
        for _ in range(12):
            self._organelles(0.5, np.zeros((n, 2)), np.zeros((n, 2)))

    # ── set-up ───────────────────────────────────────────────────────────────

    def _scatter(self, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Random, roughly evenly spread seeding positions; bigger cells get more space."""
        n = self.n
        p = rng.uniform(0.0, 1.0, (n, 2)) * (self.W, self.H)
        r = np.sqrt(self.area0 / np.pi)
        for _ in range(90):
            d = p[:, None] - p[None]
            d[..., 0] -= self.W * np.round(d[..., 0] / self.W)
            d[..., 1] -= self.H * np.round(d[..., 1] / self.H)
            q = np.sqrt((d ** 2).sum(-1)) + 1e-6
            np.fill_diagonal(q, 1e9)
            f = np.maximum(0.98 * (r[:, None] + r[None]) - q, 0.0) / q
            p += np.clip(0.22 * (d * f[..., None]).sum(1), -8.0, 8.0)
        p %= (self.W, self.H)
        return p[:, 0], p[:, 1], q.min(1)

    def _place_organelles(self, rng) -> None:
        n = self.n
        o = self.org = np.zeros((n, N_ORG, NO))
        for c in range(n):
            nx, ny, rx = self.nuc[c, NX], self.nuc[c, NY], self.nuc[c, NRX]
            s = float(np.clip(self.scale[c], 0.45, 1.2))
            left = np.arange(N_ORG)
            for _ in range(14):
                m = len(left)
                if m == 0:
                    break
                # Dense around the nucleus, thinning out towards the lamella
                d = rx * 0.9 + rng.gamma(1.7, 9.0 * s, m)
                t = rng.uniform(0.0, 2.0 * np.pi, m)
                mt = rng.random(m) < 0.25
                x = nx + d * np.cos(t) + np.where(mt, self.nuc[c, MTX], 0.0)
                y = ny + d * np.sin(t) + np.where(mt, self.nuc[c, MTY], 0.0)
                gi = np.clip(np.rint((x - self.ox[c]) / GRID).astype(int), 0, WIN - 1)
                gj = np.clip(np.rint((y - self.oy[c]) / GRID).astype(int), 0, WIN - 1)
                ok = self.inside[c, gj, gi] > rng.uniform(0.45, 0.9, m)
                o[c, left[ok], O_X], o[c, left[ok], O_Y] = x[ok], y[ok]
                left = left[~ok]
            o[c, left, O_X] = nx + (rx + 3.0) * np.cos(np.arange(len(left)))
            o[c, left, O_Y] = ny + (rx + 3.0) * np.sin(np.arange(len(left)))
        dx = o[..., O_X] - (self.nuc[:, NX] + self.nuc[:, MTX])[:, None]
        dy = o[..., O_Y] - (self.nuc[:, NY] + self.nuc[:, MTY])[:, None]
        o[..., O_ANG] = np.arctan2(dy, dx) + rng.normal(0.0, 0.8, (n, N_ORG))
        o[..., O_CURV] = rng.normal(0.0, 0.10, (n, N_ORG))
        o[..., O_Z] = rng.normal(0.0, 1.1, (n, N_ORG))
        o[..., O_LEFT] = rng.exponential(25.0, (n, N_ORG))
        o[..., O_AMP] = rng.uniform(0.65, 1.2, (n, N_ORG))
        o[:, :N_MITO, O_SIZE] = np.clip(np.exp(rng.normal(1.45, 0.42, (n, N_MITO))), 1.6, 10.0)
        ves = np.exp(rng.normal(-0.72, 0.36, (n, N_VES)))
        big = rng.random((n, N_VES)) < 0.04
        o[:, N_MITO:, O_SIZE] = np.clip(np.where(big, 1.2 + 0.7 * rng.random((n, N_VES)), ves), 0.28, 2.0)

    # ── dynamics ─────────────────────────────────────────────────────────────

    def _mechanics(self, h: float, steps: int, speed: np.ndarray) -> None:
        for _ in range(steps):
            advance_cells(self.P, self.nrm, self.geo, self.act, self.pat, self.peg, self.pegq, self.touch,
                          self.polar, self.slender, self.nuc, self.area0, self.overlap, speed, self.fib,
                          self.dist, self.away, self.cleft, self.heal, self.fold, self.knot,
                          self.W, self.H, h, self.rs)

    def _organelles(self, h: float, dnuc: np.ndarray, dcent: np.ndarray) -> None:
        advance_organelles(self.org, self.nuc, dnuc, dcent, self.inside, self.ox, self.oy, h, self.rs)

    def advance(self, h: float, motility: np.ndarray, contraction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Advance by ``h`` (at most ``SUBSTEP``).  Returns displacements of nuclei and centroids."""
        self.area0 = self.area_rest * contraction
        before = self.nuc[:, NX:NY + 1].copy()
        cent = self.geo[:, CX:CY + 1].copy()
        self._mechanics(h, 1, motility)
        measure(self.P, self.nrm, self.geo)
        dnuc = self.nuc[:, NX:NY + 1] - before
        dcent = self.geo[:, CX:CY + 1] - cent
        self._organelles(h, dnuc, dcent)
        self._breathe(h)
        self.time += h
        return dnuc, dcent

    def _breathe(self, h: float) -> None:
        """Slow changes of nuclear outline and nucleolar positions (cheap, all cells at once)."""
        r = self._slow_rng
        a = math.exp(-h / 26.0)
        b = math.sqrt(1.0 - a * a)
        self.form = self.form0 + a * (self.form - self.form0) + b * self._form_sd * r.standard_normal(self.form.shape)
        a = math.exp(-h / 18.0)
        b = math.sqrt(1.0 - a * a) * 0.035
        for k, home in ((U_X, U_HX), (U_Y, U_HY)):
            d = self.nucl[..., k] - self.nucl[..., home]
            self.nucl[..., k] = self.nucl[..., home] + a * d + b * r.standard_normal(d.shape)

    def shift(self, s: np.ndarray) -> None:
        """Translate cell ``c`` with everything in and around it by ``s[c]``."""
        self.P += s[:, None]
        self.pegq += s[:, None]
        self.nuc[:, NX:NY + 1] += s
        self.geo[:, CX:CY + 1] += s
        self.org[..., O_X:O_Y + 1] += s[:, None]
        self.fib[..., F_X:F_Y + 1] += s[:, None]
        self.ox += s[:, 0]
        self.oy += s[:, 1]

    def wrap(self) -> np.ndarray:
        """Bring cells that left the unit cell of the torus back in; returns the shifts applied."""
        s = -np.floor(self.nuc[:, NX:NY + 1] / (self.W, self.H)) * (self.W, self.H)
        if np.any(s):
            self.shift(s)
        return s

    def windows(self, ids=slice(None)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Origins and coarse maps of how deep a point lies inside its cell (0 at the edge, up to 1).

        Windows sit on whole grid points of the dish, so a drifting cell does not shimmer.
        """
        ox = np.floor(self.geo[ids, CX] / GRID) * GRID - GRID * WIN / 2
        oy = np.floor(self.geo[ids, CY] / GRID) * GRID - GRID * WIN / 2
        cover = np.empty((len(ox), WIN, WIN), np.float32)
        window_cover(self.P[ids], ox, oy, cover)
        return ox, oy, depth_map(cover, 4.2)

    def refresh_windows(self) -> None:
        """Renew the maps that confine organelles and granules."""
        self.ox, self.oy, self.inside = self.windows()
        self.windows_time = self.time
