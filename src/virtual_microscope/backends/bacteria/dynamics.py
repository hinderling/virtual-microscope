"""Mechanics of bacteria as slender elastic rods in three dimensions.

Every cell is a chain of ``NODES`` points along its axis, from the centre of one polar
cap to the other, with the cell radius around it. The same kernel moves all cells:

* Swimmers are propelled along their axis (run and tumble), feel the flow of the
  medium, follow the glass once they are near it, and bounce off or climb over others.
* Attached cells are held down by adhesion. They lengthen, push, slide along each
  other, bend, and where a colony is under pressure some are squeezed up into a second
  layer.

Everything is overdamped. Random influences act on *rates* with a memory (turning rate,
drift velocity), never on a position, so that paths are smooth at any time step.

Units: world pixels (= µm), seconds, radians. ``z`` is the height above the glass.
"""

from __future__ import annotations

import numpy as np
from numba import njit

NODES = 7
SUBSTEP = 0.05               # s with swimmers about: they move most of a cell width in it
COLONY_SUBSTEP = 0.10        # s for attached cells only
SWEEPS = 3                   # constraint sweeps per substep
CHAMBER_HEIGHT = 50.0        # µm

_SPEED_TAU = 0.09            # s, flagellar bundle forming / falling apart
_TUMBLE_TURN = 9.0           # rad/s, fastest turn during a tumble
_TUMBLE_SPEED = 0.12         # fraction of the run speed kept during a tumble
_TURN_TAU = 0.6              # s, memory of the turning rate during a run
_NEAR_GLASS = 3.0            # µm, height below which the glass guides a swimmer
_SETTLE_TAU = 2.5            # s, adhesion pulls an attached cell back onto the glass
_PULL_RANGE = 0.70           # µm, reach of the adhesion between neighbours
_PULL_RATE = 0.28            # µm/s
_LIFT_MOBILITY = 0.80        # mobility upwards relative to sideways
_MAX_SLIDE = 3.0             # µm/s, friction limits how fast attached cells give way
_MAX_BUMP = 14.0             # µm/s, the same for swimmers
_WALL_REACH = 8.0            # µm over which the wall of a well turns a swimmer
_WALL_TURN = 9.0             # rad/s at head-on incidence


# ── random numbers owned by the simulation (reproducible, no global state) ──

@njit(cache=True, nogil=True, inline="always")
def _uniform(state):
    """splitmix64, in (0, 1)."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (float(z >> np.uint64(11)) + 0.5) * 1.1102230246251565e-16


@njit(cache=True, nogil=True, inline="always")
def _normal(state):
    return np.sqrt(-2.0 * np.log(_uniform(state))) * np.cos(2.0 * np.pi * _uniform(state))


# ── shape helpers ──

@njit(cache=True, nogil=True)
def pose(P, x, y, z, theta, pitch):
    """Centre, heading and tilt of every chain."""
    K = P.shape[1]
    for i in range(P.shape[0]):
        sx = sy = sz = 0.0
        for k in range(K):
            sx += P[i, k, 0]
            sy += P[i, k, 1]
            sz += P[i, k, 2]
        x[i], y[i], z[i] = sx / K, sy / K, sz / K
        dx = P[i, K - 1, 0] - P[i, 0, 0]
        dy = P[i, K - 1, 1] - P[i, 0, 1]
        dz = P[i, K - 1, 2] - P[i, 0, 2]
        # keep the running angle continuous across +-pi
        a = np.arctan2(dy, dx)
        theta[i] += (a - theta[i] + np.pi) % (2.0 * np.pi) - np.pi
        pitch[i] = np.arctan2(dz, np.sqrt(dx * dx + dy * dy))


@njit(cache=True, nogil=True)
def place(P, i, x, y, z, theta, pitch, axis, kappa):
    """Lay chain ``i`` out as an arc of length ``axis`` and curvature ``kappa``."""
    K = P.shape[1]
    ch = np.cos(theta)
    sh = np.sin(theta)
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    mean = 0.0
    for k in range(K):
        s = axis * (k / (K - 1) - 0.5)
        mean += 0.5 * kappa * s * s / K
    for k in range(K):
        s = axis * (k / (K - 1) - 0.5)
        v = 0.5 * kappa * s * s - mean
        P[i, k, 0] = x + s * cp * ch - v * sh
        P[i, k, 1] = y + s * cp * sh + v * ch
        P[i, k, 2] = z + s * sp


@njit(cache=True, nogil=True)
def halves(P, i, radius, axis, first, second):
    """Chains of the two daughters of rod ``i``: together they cover it exactly."""
    K = P.shape[1]
    total = axis + 2.0 * radius
    sub = max(0.5 * total - 2.0 * radius, 1e-3)
    for part in range(2):
        out = first if part == 0 else second
        start = 0.0 if part == 0 else axis - sub
        for k in range(K):
            s = (start + sub * k / (K - 1)) / axis * (K - 1)
            m = min(max(int(np.floor(s)), 0), K - 2)
            f = s - m
            a = max(m - 1, 0)
            b = min(m + 2, K - 1)
            for d in range(3):
                p0, p1, p2, p3 = P[i, a, d], P[i, m, d], P[i, m + 1, d], P[i, b, d]
                if a == m:
                    p0 = 2.0 * p1 - p2
                if b == m + 1:
                    p3 = 2.0 * p2 - p1
                out[k, d] = p1 + 0.5 * f * (
                    p2 - p0 + f * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
                                   + f * (3.0 * (p1 - p2) + p3 - p0)))


# ── contacts ──

@njit(cache=True, nogil=True)
def _closest(px, py, pz, P, j, k):
    """Position of the point nearest to p on segment k of chain j, as a fraction."""
    ax, ay, az = P[j, k, 0], P[j, k, 1], P[j, k, 2]
    ex = P[j, k + 1, 0] - ax
    ey = P[j, k + 1, 1] - ay
    ez = P[j, k + 1, 2] - az
    e2 = ex * ex + ey * ey + ez * ez
    t = 0.0
    if e2 > 1e-12:
        t = ((px - ax) * ex + (py - ay) * ey + (pz - az) * ez) / e2
        t = min(max(t, 0.0), 1.0)
    dx = px - ax - t * ex
    dy = py - ay - t * ey
    dz = pz - az - t * ez
    return t, dx, dy, dz


@njit(cache=True, nogil=True)
def _find_contacts(P, rad, grip, reach, ci, cn, cj, cs, touching):
    """List (cell, node, other cell, segment) for everything closer than ``reach``."""
    n, K = P.shape[0], P.shape[1]
    lo = np.empty((n, 3))
    hi = np.empty((n, 3))
    for i in range(n):
        for d in range(3):
            a = b = P[i, 0, d]
            for k in range(1, K):
                a = min(a, P[i, k, d])
                b = max(b, P[i, k, d])
            lo[i, d] = a - rad[i] - 0.5 * reach
            hi[i, d] = b + rad[i] + 0.5 * reach
        touching[i] = 0.0
    order = np.argsort(lo[:, 0])
    m = 0
    cap = ci.shape[0]
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if lo[j, 0] > hi[i, 0]:
                break
            if lo[j, 1] > hi[i, 1] or hi[j, 1] < lo[i, 1] or lo[j, 2] > hi[i, 2] or hi[j, 2] < lo[i, 2]:
                continue
            limit = rad[i] + rad[j] + reach
            nearest = 1e9
            for side in range(2):
                p, q = (i, j) if side == 0 else (j, i)
                for k in range(K):
                    px, py, pz = P[p, k, 0], P[p, k, 1], P[p, k, 2]
                    if (px < lo[q, 0] or px > hi[q, 0] or py < lo[q, 1] or py > hi[q, 1]):
                        if (px < lo[q, 0] - rad[p] or px > hi[q, 0] + rad[p]
                                or py < lo[q, 1] - rad[p] or py > hi[q, 1] + rad[p]):
                            continue
                    best = 1e18
                    seg = 0
                    for s in range(K - 1):
                        _, dx, dy, dz = _closest(px, py, pz, P, q, s)
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best:
                            best = d2
                            seg = s
                    if best < limit * limit:
                        nearest = min(nearest, best)
                        if m < cap:
                            ci[m] = p
                            cn[m] = k
                            cj[m] = q
                            cs[m] = seg
                            m += 1
            if nearest < 1e8:
                gap = np.sqrt(nearest) - rad[i] - rad[j]
                w = min(max(1.0 - gap / reach, 0.0), 1.0)
                touching[i] += w * grip[j]
                touching[j] += w * grip[i]
    return m


@njit(cache=True, nogil=True)
def _resolve(P, rad, mob, grip, h, ci, cn, cj, cs, m, reverse, press):
    """One sweep over all contacts: overlapping bodies part, close neighbours cling."""
    pull = _PULL_RATE * h / SWEEPS
    for q in range(m):
        c = m - 1 - q if reverse else q
        i, k, j, s = ci[c], cn[c], cj[c], cs[c]
        t, dx, dy, dz = _closest(P[i, k, 0], P[i, k, 1], P[i, k, 2], P, j, s)
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        if d < 1e-6:
            dz = 1e-6
            d = 1e-6
        depth = rad[i] + rad[j] - d
        if depth <= 0.0:
            if depth < -_PULL_RANGE:
                continue
            # zero at contact and at the end of its range, so it never switches on abruptly
            f = -depth / _PULL_RANGE
            move = -pull * 4.0 * f * (1.0 - f) * grip[i] * grip[j]
            if move == 0.0:
                continue
        else:
            move = 0.45 * depth
            press[i] += depth
            press[j] += depth
        nx, ny, nz = dx / d, dy / d, dz / d
        wi, wj = mob[i], mob[j]
        aniso = nx * nx + ny * ny + _LIFT_MOBILITY * nz * nz
        lam = move / ((wi + wj * ((1.0 - t) ** 2 + t * t)) * aniso)
        a = wi * lam
        P[i, k, 0] += a * nx
        P[i, k, 1] += a * ny
        P[i, k, 2] += a * nz * _LIFT_MOBILITY
        for e in range(2):
            b = wj * lam * (t if e else 1.0 - t)
            P[j, s + e, 0] -= b * nx
            P[j, s + e, 1] -= b * ny
            P[j, s + e, 2] -= b * nz * _LIFT_MOBILITY


@njit(cache=True, nogil=True)
def _elastic(P, i, seg, kappa, stiff):
    """Keep the chain at its length and pull it back towards its own curvature."""
    K = P.shape[1]
    for k in range(1, K - 1):
        tx = P[i, k + 1, 0] - P[i, k - 1, 0]
        ty = P[i, k + 1, 1] - P[i, k - 1, 1]
        tn = np.sqrt(tx * tx + ty * ty) + 1e-9
        sag = -0.5 * kappa * seg * seg
        ox = 0.5 * (P[i, k - 1, 0] + P[i, k + 1, 0]) - sag * ty / tn - P[i, k, 0]
        oy = 0.5 * (P[i, k - 1, 1] + P[i, k + 1, 1]) + sag * tx / tn - P[i, k, 1]
        oz = 0.5 * (P[i, k - 1, 2] + P[i, k + 1, 2]) - P[i, k, 2]
        for d in range(3):
            o = 0.5 * stiff * (ox if d == 0 else oy if d == 1 else oz)
            P[i, k, d] += o
            P[i, k - 1, d] -= 0.5 * o
            P[i, k + 1, d] -= 0.5 * o
    for r in range(2):
        for q in range(K - 1):
            k = q if r == 0 else K - 2 - q
            dx = P[i, k + 1, 0] - P[i, k, 0]
            dy = P[i, k + 1, 1] - P[i, k, 1]
            dz = P[i, k + 1, 2] - P[i, k, 2]
            d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            f = 0.5 * (d - seg) / d
            P[i, k, 0] += f * dx
            P[i, k, 1] += f * dy
            P[i, k, 2] += f * dz
            P[i, k + 1, 0] -= f * dx
            P[i, k + 1, 1] -= f * dy
            P[i, k + 1, 2] -= f * dz


# ── one time step ──

@njit(cache=True, nogil=True)
def _swim(i, h, z, pitch, heading, S, running, active, v_run, curl, leaving, mean_run,
          mean_tumble, turn_sd, bias, wall_gap, wnx, wny, rs):
    """Speed, turning rate and tilting rate of swimmer ``i`` for this substep.

    Columns of ``S``: speed fraction, turning rate, tilting rate, run timer,
    tumble timer, tumble turning rate, tumble tilting rate.
    """
    keep = np.exp(-h / _TURN_TAU)
    kick = turn_sd * np.sqrt(1.0 - keep * keep)
    S[i, 1] = S[i, 1] * keep + kick * _normal(rs)
    S[i, 2] = S[i, 2] * keep + 0.35 * kick * _normal(rs)
    near = np.exp(-max(min(z, CHAMBER_HEIGHT - z) - 0.5, 0.0) / _NEAR_GLASS)
    yaw = tilt = 0.0
    if active[i]:
        if running[i]:
            # Climbing towards an attractant postpones the next tumble
            S[i, 3] -= h * (1.0 - bias[i])
            S[i, 0] += (1.0 - S[i, 0]) * (1.0 - np.exp(-h / _SPEED_TAU))
            # Counter-rotation of body and flagella next to glass bends runs to one side
            yaw = (S[i, 1] + curl[i] * near) * S[i, 0]
            tilt = S[i, 2] * S[i, 0] * (1.0 - near)
            if S[i, 3] <= 0.0:
                running[i] = False
                # Sum of four exponentials: mean 68 degrees, as in free swimmers
                angle = min(-0.297 * np.log(_uniform(rs) * _uniform(rs) * _uniform(rs) * _uniform(rs)), 2.9)
                # A large turn takes longer: the body swings round, it does not snap
                dur = max(mean_tumble * (1.0 - np.log(_uniform(rs))), angle / _TUMBLE_TURN)
                S[i, 4] = dur
                S[i, 5] = (angle if _uniform(rs) < 0.5 else -angle) / dur
                S[i, 6] = min(max(0.55 * _normal(rs), -1.0), 1.0) / dur
        else:
            yaw = S[i, 5]
            tilt = S[i, 6]
            S[i, 4] -= h
            S[i, 0] += (_TUMBLE_SPEED - S[i, 0]) * (1.0 - np.exp(-h / _SPEED_TAU))
            if S[i, 4] <= 0.0:
                running[i] = True
                S[i, 3] = -mean_run * np.log(_uniform(rs))
    else:
        S[i, 0] -= S[i, 0] * (1.0 - np.exp(-h / 0.35))
    # The glass aligns a swimmer with itself; one that has just let go points away
    goal = 0.30 if leaving[i] and z < 4.0 else 0.0
    tilt += (goal - pitch) * (2.2 * near + 0.25) * S[i, 0]
    if wall_gap > -_WALL_REACH:
        # The side wall of a well turns the swimmer along itself; it then follows the wall
        c, s = np.cos(heading), np.sin(heading)
        vn = c * wnx + s * wny
        if vn > 0.0:
            side = 1.0 if (wnx * s - wny * c) >= 0.0 else -1.0
            yaw += side * _WALL_TURN * vn * min(1.0 + wall_gap / _WALL_REACH, 1.0)
    return v_run[i] * S[i, 0], yaw, tilt


@njit(cache=True, nogil=True)
def advance(
    P, theta, rad, axis0, axis1, kappa, grip, hinge, drift, S, running, active, leaving, spin,
    v_run, curl, bias, flow, flow_x, flow_y, wall, wall_margin, mean_run, mean_tumble, turn_sd,
    dt, n_sub, rs, touching, press,
):
    """Move all cells by ``dt`` in ``n_sub`` substeps, in place.

    ``axis0`` and ``axis1`` are the axis lengths at the start and end of the step: rods
    lengthen while they push. ``grip`` is the adhesion, 0 swimming ... 1 attached.
    ``wall`` holds signed distance and outward normal of a well wall per cell.
    ``touching`` returns how many attached neighbours a cell has, ``press`` how hard it
    is squeezed (mean overlap per node).
    """
    n, K = P.shape[0], P.shape[1]
    h = dt / n_sub
    cap = max(64, 90 * n)
    ci = np.empty(cap, np.int32)
    cn = np.empty(cap, np.int32)
    cj = np.empty(cap, np.int32)
    cs = np.empty(cap, np.int32)
    mob = np.empty(n)
    seg = np.empty(n)
    stiff = np.empty(n)
    before = np.empty((K, 3))
    old = np.empty_like(P)
    move_x = np.zeros(n)
    move_y = np.zeros(n)
    for i in range(n):
        press[i] = 0.0
    keep = np.exp(-h / 2.5)
    kick = np.sqrt(1.0 - keep * keep)
    fold = 1.0 - np.exp(-h / 2.5)
    for sub in range(n_sub):
        f = (sub + 1.0) / n_sub
        for i in range(n):
            seg[i] = (axis0[i] + (axis1[i] - axis0[i]) * f) / (K - 1)
            # A longer piece of rod bends more easily
            stiff[i] = 1.0 / (1.0 + 2.6 * seg[i] ** 3)
            mob[i] = 1.0 - 0.75 * grip[i]
            cx = cy = cz = 0.0
            for k in range(K):
                cx += P[i, k, 0] / K
                cy += P[i, k, 1] / K
                cz += P[i, k, 2] / K
            ex = P[i, K - 1, 0] - P[i, 0, 0]
            ey = P[i, K - 1, 1] - P[i, 0, 1]
            ez = P[i, K - 1, 2] - P[i, 0, 2]
            flat = np.sqrt(ex * ex + ey * ey) + 1e-9
            heading = np.arctan2(ey, ex)
            pitch = np.arctan2(ez, flat)
            free = (1.0 - grip[i]) ** 2
            vx = vy = vz = yaw = tilt = 0.0
            if free > 0.0:
                gap = wall[i, 0] + move_x[i] * wall[i, 1] + move_y[i] * wall[i, 2] + wall_margin
                v, yaw, tilt = _swim(
                    i, h, cz, pitch, heading, S, running, active, v_run, curl, leaving,
                    mean_run, mean_tumble, turn_sd, bias, gap, wall[i, 1], wall[i, 2], rs)
                rel = min(max(cz / CHAMBER_HEIGHT, 0.0), 1.0)
                u = flow * 4.0 * rel * (1.0 - rel) * free
                # The first contact already stops a swimmer: it is tethered, not gliding
                v *= free * free * free
                vx = v * np.cos(pitch) * ex / flat + u * flow_x
                vy = v * np.cos(pitch) * ey / flat + u * flow_y
                vz = v * np.sin(pitch)
                yaw *= free
                tilt *= free
                if gap > 0.0:
                    vx -= gap * wall[i, 1] / h
                    vy -= gap * wall[i, 2] / h
            # Slow wander of attached cells: a drift velocity with a memory
            for d in range(3):
                drift[i, d] = drift[i, d] * keep + kick * _normal(rs)
            vx += 0.020 * drift[i, 0] * grip[i]
            vy += 0.020 * drift[i, 1] * grip[i]
            yaw += 0.012 * drift[i, 2] * grip[i]
            # A cell that has just caught the glass with one pole turns about that pole
            hold = 4.0 * grip[i] * (1.0 - grip[i])
            yaw += spin[i] * hold * free
            da = yaw * h + hinge[i] * fold
            hinge[i] -= hinge[i] * fold
            px = cx + hold * (P[i, 0, 0] - cx)
            py = cy + hold * (P[i, 0, 1] - cy)
            c, s = np.cos(da), np.sin(da)
            hx, hy = ex / flat, ey / flat
            ct, st = np.cos(tilt * h), np.sin(tilt * h)
            down = grip[i] * (1.0 - np.exp(-h / _SETTLE_TAU))
            for k in range(K):
                x = P[i, k, 0] - px
                y = P[i, k, 1] - py
                z = P[i, k, 2] - cz
                if st != 0.0:
                    a = x * hx + y * hy
                    x += (a * ct - z * st - a) * hx
                    y += (a * ct - z * st - a) * hy
                    z = a * st + z * ct
                P[i, k, 0] = px + x * c - y * s + vx * h
                P[i, k, 1] = py + x * s + y * c + vy * h
                zz = cz + z + vz * h
                P[i, k, 2] = zz + (rad[i] - zz) * down
            move_x[i] += vx * h
            move_y[i] += vy * h
        for i in range(n):
            for k in range(K):
                for d in range(3):
                    old[i, k, d] = P[i, k, d]
        m = _find_contacts(P, rad, grip, _PULL_RANGE, ci, cn, cj, cs, touching)
        for sweep in range(SWEEPS):
            # Alternate the direction so that no end of the list is favoured
            _resolve(P, rad, mob, grip, h, ci, cn, cj, cs, m, sweep % 2 == 1, press)
            for i in range(n):
                _elastic(P, i, seg[i], kappa[i], stiff[i])
                for k in range(K):
                    P[i, k, 2] = min(max(P[i, k, 2], rad[i]), CHAMBER_HEIGHT - rad[i])
        for i in range(n):
            top = 0.0
            for k in range(K):
                dx = P[i, k, 0] - old[i, k, 0]
                dy = P[i, k, 1] - old[i, k, 1]
                dz = P[i, k, 2] - old[i, k, 2]
                top = max(top, dx * dx + dy * dy + dz * dz)
            limit = (_MAX_BUMP + (_MAX_SLIDE - _MAX_BUMP) * grip[i]) * h
            if top > limit * limit:
                g = limit / np.sqrt(top)
                for k in range(K):
                    for d in range(3):
                        P[i, k, d] = old[i, k, d] + g * (P[i, k, d] - old[i, k, d])
    for i in range(n):
        press[i] /= n_sub * SWEEPS * K
