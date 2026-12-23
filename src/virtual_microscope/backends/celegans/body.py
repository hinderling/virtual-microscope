"""Mechanics of crawling worms: overdamped active rods on a wet agar surface.

A worm on agar has no inertia.  It lies in the groove its own body presses into
the surface, which lets it slide along its length easily but hardly sideways.
Everything visible in crawling follows from that and is not scripted here:

* The nervous system bends the head from side to side; every other part of the
  body copies the bend of the part in front of it.  The bends are therefore
  stored on a *tape* of curvature along the path.  Crawling forward writes new
  tape at the head, reversing runs the same tape backwards, so a reversing worm
  retraces its own track - as real ones do.
* The curvature wave pushes against anisotropic drag (resistive force theory):
  each substep solves the 3x3 force/torque balance for the rigid motion that
  goes with the change of shape.  Forward motion, the small slip, and the swing
  of an omega turn all come out of this balance.
* Touching bodies push each other.  A push bends the body locally (it is held
  by the agar elsewhere), moves it as a whole through the same drag balance,
  and is copied down the body like any other bend, so a worm that is deflected
  by an obstacle slides around it.

All positions are world pixels, angles radians, curvatures are scaled by body
length (kappa * L), time is seconds.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

N_NODES = 48            # node 0 is the nose, node N-1 the tail tip
TAPE_LEN = 2048         # curvature samples kept per worm ...
TAPE_RES = 256.0        # ... at this many samples per body length

# Columns of the per-worm state table.
(
    LEN, RAD, TH0, Q, C, C_T, AMP, AMP_T, BIAS, BIAS_T, PHI, LAM, OFFS, OM_Q0, OM_W,
    OM_K, FORAGE, SEED, VENTRAL, PBOC, SHORT, SHORT_T, STIFF, STIFF_T, CLIMB, CLIMB_T,
    NOSE, SIDE, REAR, DEFL, REV, TIME, HVAL, PUMP, PUMP_RATE, TWITCH,
) = range(36)
N_COLS = 36

DRAG_T = 1.0            # drag along the body (per px length)
DRAG_N = 45.0           # drag across the body: the groove holds it
STIFF_CONTACT = 9.0e3
H_MAX = 0.02            # longest mechanical substep (s)


@njit(cache=True, nogil=True)
def smooth_noise(t, seed, rate):
    """Band-limited random signal in about [-1, 1]; a pure function of time,
    so motion does not depend on how time is cut into steps."""
    a = 0.0
    for k in range(4):
        f = rate * (0.55 + 0.37 * k + 0.13 * math.sin(seed * (k + 1.7)))
        a += math.sin(6.2831853 * f * t + seed * (3.1 + 2.3 * k) + k * k) * (1.0 - 0.16 * k)
    return a / 2.2


@njit(cache=True, nogil=True)
def radius_profile(u, plump):
    """Half-width of the body / largest half-width, nose (0) to tail tip (1).

    ``plump`` (0 larva .. 1 gravid adult) adds the belly that the uterus makes.
    """
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u < 0.24:
        x = u / 0.24
        r = 0.36 + 0.61 * math.sin(1.5707963 * x ** 0.72)
        cap = u / 0.0125
        if cap < 1.0:                       # blunt, rounded nose
            r *= math.sqrt(cap * (2.0 - cap))
    elif u < 0.70:
        r = 0.97
    else:
        x = (u - 0.70) / 0.30               # slender, slightly concave tail
        r = 0.97 * (1.0 - x) ** 1.05 * (1.0 + 0.85 * x) * (1.0 - 0.52 * x * x)
    g = (u - 0.50) / 0.17
    r *= 1.0 + (0.085 * plump) * math.exp(-g * g)
    return r


@njit(cache=True, nogil=True)
def _tape_read(tape, q, hval, pos):
    """Curvature on the tape at path coordinate ``pos`` (<= q, the head)."""
    p = pos * TAPE_RES
    i = int(math.floor(p))
    top = q * TAPE_RES
    ti = int(math.floor(top))
    if i >= ti:                              # between last sample and the head
        a = tape[ti % TAPE_LEN]
        w = top - ti
        if w < 1e-6:
            return hval
        return a + (hval - a) * min(1.0, (p - ti) / w)
    f = p - i
    return tape[i % TAPE_LEN] * (1.0 - f) + tape[(i + 1) % TAPE_LEN] * f


@njit(cache=True, nogil=True)
def seg_length(w, j):
    """Length of segment j, including the defecation cramp of the rear body."""
    ds = w[LEN] * w[SHORT] / (N_NODES - 1)
    if w[PBOC] > 0.0:
        u = (j + 0.5) / (N_NODES - 1)
        x = (u - 0.55) / 0.45
        if x > 0.0:
            ds *= 1.0 - 0.17 * w[PBOC] * math.sin(3.1415927 * min(1.0, x)) ** 0.7
    return ds


@njit(cache=True, nogil=True)
def _head_command(w):
    h = w[AMP] * math.sin(w[PHI]) + w[BIAS] + w[OFFS] + w[DEFL]
    if w[OM_W] > 0.0:
        x = (w[Q] - w[OM_Q0]) / w[OM_W]
        if 0.0 < x < 1.0:                    # one deep bend towards the belly
            p = math.sin(3.1415927 * x) ** 2
            h = h * (1.0 - 0.75 * p) + w[OM_K] * w[VENTRAL] * p
    return h


@njit(cache=True, nogil=True)
def wall_sdf(x, y, wall):
    """Signed distance to the well wall / edge of the world (negative inside)
    and outward normal.  wall = (cx, cy, hx, hy, corner radius, circular)."""
    dx = x - wall[0]
    dy = y - wall[1]
    if wall[5] > 0.5:
        r = math.sqrt(dx * dx + dy * dy) + 1e-9
        return r - min(wall[2], wall[3]), dx / r, dy / r
    cr = wall[4]
    qx = abs(dx) - (wall[2] - cr)
    qy = abs(dy) - (wall[3] - cr)
    sx = 1.0 if dx >= 0 else -1.0
    sy = 1.0 if dy >= 0 else -1.0
    ox = max(qx, 0.0)
    oy = max(qy, 0.0)
    out = math.sqrt(ox * ox + oy * oy)
    sdf = out + min(max(qx, qy), 0.0) - cr
    if out > 1e-9:
        return sdf, sx * ox / out, sy * oy / out
    if qx > qy:
        return sdf, sx, 0.0
    return sdf, 0.0, sy


@njit(cache=True, nogil=True)
def _place(w, kap, x, y):
    """Nodes of a body from head position (x[0], y[0]), heading and curvature."""
    th = w[TH0]
    inv = 1.0 / (N_NODES - 1)
    for j in range(N_NODES - 1):
        if j > 0:
            th += kap[j] * inv
        ds = seg_length(w, j)
        x[j + 1] = x[j] - ds * math.cos(th)
        y[j + 1] = y[j] - ds * math.sin(th)


@njit(cache=True, nogil=True)
def advance(dt, n_sub, act, W, tape, KAP, X, Y, RN, wall, wall_margin, eggs, n_eggs):
    """Move all active worms by ``dt`` seconds in ``n_sub`` equal substeps.

    act:   indices of the worms that exist
    KAP:   curvature per joint, X/Y node positions, RN node half-widths
    eggs:  egg table of ``colony.py``; only eggs lying on the agar take part
    """
    h = dt / n_sub
    nw = len(act)
    n = N_NODES
    yx = np.empty(n)
    yy = np.empty(n)
    fx = np.zeros((nw, n))
    fy = np.zeros((nw, n))
    kxx = np.zeros((nw, n))                  # contact stiffness per node (n n^T)
    kxy = np.zeros((nw, n))
    kyy = np.zeros((nw, n))
    lat = np.empty(n)
    sm = np.empty(n)
    bb = np.empty((nw, 4))
    for _ in range(n_sub):
        # ---- contacts --------------------------------------------------
        for a in range(nw):
            m = act[a]
            x0 = x1 = X[m, 0]
            y0 = y1 = Y[m, 0]
            for i in range(n):
                fx[a, i] = fy[a, i] = kxx[a, i] = kxy[a, i] = kyy[a, i] = 0.0
                x0 = min(x0, X[m, i]); x1 = max(x1, X[m, i])
                y0 = min(y0, Y[m, i]); y1 = max(y1, Y[m, i])
            r = W[m, RAD] * 1.3
            bb[a, 0] = x0 - r; bb[a, 1] = y0 - r; bb[a, 2] = x1 + r; bb[a, 3] = y1 + r
        dec = math.exp(-h / 0.15)
        for a in range(nw):
            m = act[a]
            nose = side = rear = 0.0
            for b in range(nw):
                k = act[b]
                same = a == b
                if not same and (bb[a, 0] > bb[b, 2] or bb[b, 0] > bb[a, 2]
                                 or bb[a, 1] > bb[b, 3] or bb[b, 1] > bb[a, 3]):
                    continue
                if same and abs(W[m, OM_K]) < 1e-9 and W[m, SHORT] > 0.97:
                    continue                 # only deep bends can touch themselves
                # one of two bodies may lie over the other: then they do not push
                gate = 1.0 if same else (1.0 - W[m, CLIMB]) * (1.0 - W[k, CLIMB])
                if gate <= 0.01:
                    continue
                for i in range(n):
                    px = X[m, i]; py = Y[m, i]; ri = RN[m, i]
                    if not same and (px < bb[b, 0] - ri or px > bb[b, 2] + ri
                                     or py < bb[b, 1] - ri or py > bb[b, 3] + ri):
                        continue
                    best = 1e9; bj = -1; bt = 0.0; bnx = 0.0; bny = 0.0
                    for j in range(n - 1):
                        if same and abs(i - j) < 13:
                            continue
                        ex = X[k, j + 1] - X[k, j]; ey = Y[k, j + 1] - Y[k, j]
                        gx = px - X[k, j]; gy = py - Y[k, j]
                        l2 = ex * ex + ey * ey + 1e-9
                        t = (gx * ex + gy * ey) / l2
                        t = 0.0 if t < 0 else (1.0 if t > 1 else t)
                        cx = gx - t * ex; cy = gy - t * ey
                        d = math.sqrt(cx * cx + cy * cy)
                        g = d - RN[k, j] * (1 - t) - RN[k, j + 1] * t
                        if g < best:
                            best = g; bj = j; bt = t
                            bnx = cx / (d + 1e-9); bny = cy / (d + 1e-9)
                    dep = ri - best
                    if bj < 0 or dep <= 0.0:
                        continue
                    dep = min(dep, 1.2 * ri + 0.5) * gate
                    f = STIFF_CONTACT * dep
                    fx[a, i] += f * bnx; fy[a, i] += f * bny
                    s = STIFF_CONTACT * gate
                    kxx[a, i] += s * bnx * bnx; kxy[a, i] += s * bnx * bny; kyy[a, i] += s * bny * bny
                    if not same:
                        rel = dep / (W[m, RAD] + 1e-6)
                        if i < 3:
                            nose = max(nose, rel)
                        if i < 9:
                            tx = X[m, 0] - X[m, 4]; ty = Y[m, 0] - Y[m, 4]
                            c = tx * bny - ty * bnx
                            side += rel * (1.0 if c > 0 else -1.0)
                        if i > n - 12:
                            rear = max(rear, rel)
            for e in range(n_eggs):          # laid eggs are pushed, but resist a little
                if eggs[e, 5] < 0.5 or 0.0 < eggs[e, 14] < 25.0:
                    continue                 # in a uterus, or a shell with its larva still inside
                ex = eggs[e, 0]; ey = eggs[e, 1]
                if ex < bb[a, 0] - 9 or ex > bb[a, 2] + 9 or ey < bb[a, 1] - 9 or ey > bb[a, 3] + 9:
                    continue
                ca = math.cos(eggs[e, 2]); sa = math.sin(eggs[e, 2])
                for i in range(n):
                    dx = X[m, i] - ex; dy = Y[m, i] - ey
                    d = math.sqrt(dx * dx + dy * dy) + 1e-9
                    nx = dx / d; ny = dy / d
                    al = nx * ca + ny * sa; pe = -nx * sa + ny * ca
                    re = 1.0 / math.sqrt((al / eggs[e, 3]) ** 2 + (pe / eggs[e, 4]) ** 2)
                    dep = re + RN[m, i] - d
                    if dep <= 0.0:
                        continue
                    dep = min(dep, 4.0)
                    f = STIFF_CONTACT * 0.10 * dep
                    fx[a, i] += f * nx; fy[a, i] += f * ny
                    s = STIFF_CONTACT * 0.10
                    kxx[a, i] += s * nx * nx; kxy[a, i] += s * nx * ny; kyy[a, i] += s * ny * ny
                    push = dep * min(1.0, 7.0 * h)
                    eggs[e, 0] -= nx * push; eggs[e, 1] -= ny * push
                    tq = (-nx * sa + ny * ca) * (nx * ca + ny * sa)
                    eggs[e, 2] += 0.05 * push * tq
            for i in range(n):
                sd, nx, ny = wall_sdf(X[m, i], Y[m, i], wall)
                dep = sd + wall_margin + RN[m, i]
                if dep > 0.0:
                    dep = min(dep, 12.0)
                    fx[a, i] -= STIFF_CONTACT * dep * nx; fy[a, i] -= STIFF_CONTACT * dep * ny
                    s = STIFF_CONTACT
                    kxx[a, i] += s * nx * nx; kxy[a, i] += s * nx * ny; kyy[a, i] += s * ny * ny
            W[m, NOSE] = nose + (W[m, NOSE] - nose) * dec
            W[m, SIDE] = side + (W[m, SIDE] - side) * dec
            W[m, REAR] = rear + (W[m, REAR] - rear) * dec

        # ---- each worm: nerve, muscle, drag balance -------------------
        for a in range(nw):
            m = act[a]
            w = W[m]
            t = w[TIME] + h
            w[TIME] = t
            w[C] += (w[C_T] - w[C]) * (1.0 - math.exp(-h / 0.30))
            w[AMP] += (w[AMP_T] - w[AMP]) * (1.0 - math.exp(-h / 0.8))
            w[BIAS] += (w[BIAS_T] - w[BIAS]) * (1.0 - math.exp(-h / 0.7))
            w[SHORT] += (w[SHORT_T] - w[SHORT]) * (1.0 - math.exp(-h / 1.8))
            w[STIFF] += (w[STIFF_T] - w[STIFF]) * (1.0 - math.exp(-h / 1.2))
            w[CLIMB] += (w[CLIMB_T] - w[CLIMB]) * (1.0 - math.exp(-h / 0.7))
            w[PUMP] += h * w[PUMP_RATE]
            speed = w[C] * (1.0 + 0.16 * smooth_noise(t, w[SEED], 0.22))
            dq = speed * h
            q_old = w[Q]
            if dq >= 0.0:
                if w[REV] > 0.5:             # forward again: join the new wave to the tape
                    w[REV] = 0.0
                    v = _tape_read(tape[m], q_old, w[HVAL], q_old - 0.002)
                    v0 = _tape_read(tape[m], q_old, w[HVAL], q_old - 0.03)
                    s = max(-0.95, min(0.95, v / (w[AMP] + 1e-6)))
                    ph = math.asin(s)
                    w[PHI] = ph if v >= v0 else 3.1415927 - ph
                    w[OFFS] = 0.0
                    w[DEFL] = 0.0
                    if w[OM_Q0] <= q_old:
                        w[OM_W] = 0.0
                    w[OFFS] = v - _head_command(w)
                w[Q] = q_old + dq
                w[PHI] += 6.2831853 * dq / w[LAM]
                w[OFFS] *= math.exp(-dq / 0.09)
                # obstacles bend the head; the body behind copies the detour
                tgt = 5.0 * max(-1.0, min(1.0, -0.9 * w[SIDE]))
                w[DEFL] += (tgt - w[DEFL]) * (1.0 - math.exp(-h / 0.35))
                hv = _head_command(w)
                i0 = int(math.floor(q_old * TAPE_RES))
                i1 = int(math.floor(w[Q] * TAPE_RES))
                for i in range(i0 + 1, i1 + 1):
                    f = (i / TAPE_RES - q_old) / (dq + 1e-12)
                    tape[m, i % TAPE_LEN] = w[HVAL] + (hv - w[HVAL]) * f
                w[HVAL] = hv
            else:
                w[REV] = 1.0
                nv = _tape_read(tape[m], q_old, w[HVAL], q_old + dq)
                w[Q] = q_old + dq
                w[HVAL] = nv

            # local bending by contacts: smoothed sideways push -> curvature
            ds = w[LEN] * w[SHORT] / (n - 1)
            anyc = False
            for i in range(n):
                p = 0.0
                if kxx[a, i] + kyy[a, i] > 0.0:
                    i0 = max(0, i - 1); i1 = min(n - 1, i + 1)
                    tx = X[m, i0] - X[m, i1]; ty = Y[m, i0] - Y[m, i1]
                    l = math.sqrt(tx * tx + ty * ty) + 1e-9
                    p = (-fx[a, i] * ty + fy[a, i] * tx) / l / STIFF_CONTACT
                    anyc = True
                lat[i] = p
            if anyc:
                for i in range(n):
                    s = 0.0; ws = 0.0
                    for j in range(max(0, i - 7), min(n, i + 8)):
                        g = math.exp(-0.5 * ((i - j) / 3.0) ** 2)
                        s += g * lat[j]; ws += g
                    sm[i] = s / ws
            relax = 1.0 - math.exp(-h / 0.16)
            fa = w[FORAGE]
            f1 = smooth_noise(t, w[SEED] + 4.0, 0.55)
            f2 = smooth_noise(t, w[SEED] + 9.0, 1.5)
            for j in range(1, n - 1):
                u = j / (n - 1)
                tgt = _tape_read(tape[m], w[Q], w[HVAL], w[Q] - u) * (1.05 - 0.11 * u)
                if u < 0.30:                 # the nose keeps probing on its own
                    tgt += fa * (3.6 * f1 * math.exp(-((u - 0.12) / 0.065) ** 2)
                                 + 4.2 * f2 * math.exp(-((u - 0.055) / 0.035) ** 2))
                tgt *= w[STIFF]
                if w[TWITCH] > 0.0:
                    tgt += w[TWITCH] * smooth_noise(t + 3.0 * u, w[SEED] + 17.0, 1.1) * 5.0
                # sharper bends than this only exist in the egg; they open slowly
                lim = max(30.0, abs(KAP[m, j]))
                KAP[m, j] += (tgt - KAP[m, j]) * relax * min(1.0, (20.0 / (abs(KAP[m, j]) + 1e-9)) ** 2)
                if anyc:
                    d2 = (sm[j - 1] - 2.0 * sm[j] + sm[j + 1]) / (ds * ds)
                    # normal = left of heading; s runs backwards -> sign
                    KAP[m, j] -= d2 * w[LEN] * w[SHORT] * min(1.0, 16.0 * h) * 1.0
                KAP[m, j] = max(-lim, min(lim, KAP[m, j]))

            # shape change first, then the rigid motion that balances all forces
            yx[0] = X[m, 0]; yy[0] = Y[m, 0]
            _place(w, KAP[m], yx, yy)
            cx = cy = 0.0
            for i in range(n):
                cx += yx[i]; cy += yy[i]
            cx /= n; cy /= n
            a11 = a12 = a13 = a22 = a23 = a33 = 0.0
            b1 = b2 = b3 = 0.0
            for i in range(n):
                i0 = max(0, i - 1); i1 = min(n - 1, i + 1)
                tx = yx[i0] - yx[i1]; ty = yy[i0] - yy[i1]
                l = math.sqrt(tx * tx + ty * ty) + 1e-9
                tx /= l; ty /= l
                wt = ds * (0.35 + 0.65 * RN[m, i] / (w[RAD] + 1e-9))
                ct = DRAG_T * wt; cn = DRAG_N * wt
                dxx = ct * tx * tx + cn * ty * ty
                dxy = (ct - cn) * tx * ty
                dyy = ct * ty * ty + cn * tx * tx
                ux = (yx[i] - X[m, i]) / h; uy = (yy[i] - Y[m, i]) / h
                mxx = dxx + h * kxx[a, i]; mxy = dxy + h * kxy[a, i]; myy = dyy + h * kyy[a, i]
                gx = fx[a, i] - (mxx * ux + mxy * uy)
                gy = fy[a, i] - (mxy * ux + myy * uy)
                rx = yx[i] - cx; ry = yy[i] - cy
                a11 += mxx; a12 += mxy; a22 += myy
                a13 += -mxx * ry + mxy * rx
                a23 += -mxy * ry + myy * rx
                a33 += ry * (mxx * ry - mxy * rx) + rx * (-mxy * ry + myy * rx)
                b1 += gx; b2 += gy; b3 += rx * gy - ry * gx
            # symmetric 3x3 solve
            c11 = a22 * a33 - a23 * a23; c12 = a13 * a23 - a12 * a33; c13 = a12 * a23 - a13 * a22
            c22 = a11 * a33 - a13 * a13; c23 = a12 * a13 - a11 * a23; c33 = a11 * a22 - a12 * a12
            det = a11 * c11 + a12 * c12 + a13 * c13
            if abs(det) > 1e-12:
                vx = (c11 * b1 + c12 * b2 + c13 * b3) / det
                vy = (c12 * b1 + c22 * b2 + c23 * b3) / det
                om = (c13 * b1 + c23 * b2 + c33 * b3) / det
            else:
                vx = vy = om = 0.0
            ang = max(-0.25, min(0.25, om * h))
            ca = math.cos(ang); sa = math.sin(ang)
            for i in range(n):
                rx = yx[i] - cx; ry = yy[i] - cy
                X[m, i] = cx + ca * rx - sa * ry + vx * h
                Y[m, i] = cy + sa * rx + ca * ry + vy * h
            w[TH0] += ang


@njit(cache=True, nogil=True)
def refresh_radii(act, W, RN, plump):
    """Half-width of each node; a shortened body is thicker (constant volume)."""
    n = N_NODES
    for m in act:
        r = W[m, RAD] / math.sqrt(W[m, SHORT])
        for i in range(n):
            u = i / (n - 1)
            RN[m, i] = max(0.25 * W[m, RAD] * (1.0 if i < 2 else 0.12),
                           r * radius_profile(min(max(u, 0.004), 0.992), plump[m]))
            if W[m, PBOC] > 0.0 and u > 0.55:
                RN[m, i] *= 1.0 + 0.09 * W[m, PBOC] * math.sin(3.1415927 * (u - 0.55) / 0.45)


@njit(cache=True, nogil=True)
def _egg_radius(egg, nx, ny):
    """Distance from the centre of an egg to its shell in direction (nx, ny)."""
    ca = math.cos(egg[2]); sa = math.sin(egg[2])
    al = nx * ca + ny * sa; pe = -nx * sa + ny * ca
    return 1.0 / math.sqrt((al / egg[3]) ** 2 + (pe / egg[4]) ** 2)


@njit(cache=True, nogil=True)
def separate_eggs(eggs, h):
    """Laid eggs are hard: when a worm shoves one, it shoves the next."""
    n = len(eggs)
    k = 1.0 - math.exp(-9.0 * h)
    for i in range(n):
        if eggs[i, 15] == 0 or eggs[i, 5] < 0.5 or eggs[i, 14] > 0:
            continue
        for j in range(i):
            if eggs[j, 15] == 0 or eggs[j, 5] < 0.5 or eggs[j, 14] > 0:
                continue
            dx = eggs[i, 0] - eggs[j, 0]; dy = eggs[i, 1] - eggs[j, 1]
            r = eggs[i, 3] + eggs[j, 3]
            d2 = dx * dx + dy * dy
            if d2 > r * r:
                continue
            d = math.sqrt(d2) + 1e-6
            dx /= d; dy /= d
            ov = _egg_radius(eggs[i], dx, dy) + _egg_radius(eggs[j], dx, dy) - d
            if ov > 0.0:
                p = 0.5 * ov * k
                eggs[i, 0] += dx * p; eggs[i, 1] += dy * p
                eggs[j, 0] -= dx * p; eggs[j, 1] -= dy * p


def place_body(w: np.ndarray, kap: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
    """(Re)build node positions in place from the head node, heading and curvature."""
    _place(w, kap, x, y)
