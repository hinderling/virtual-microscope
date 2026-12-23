"""Swimming, rolling, bumping and tugging of mammalian sperm at low Reynolds number.

One flagellum beats in the plane of the flat head.  The travelling bend, the slow static bend and
the elastic answer to contact forces together give the shape of the tail in the frame of the head;
resistive force theory (drag across a thin filament is about twice the drag along it) then gives
the rigid-body motion for which all viscous, contact and adhesion forces balance.  Speed, head yaw
and curved paths are results, not inputs:

* a cell that rolls about its long axis turns its asymmetric beat into a corkscrew and advances;
* a cell that cannot roll (flat on the glass, viscous medium) runs in circles;
* a cell held at its head tugs, swings and pushes what it is glued to.

Heads, tails, leukocytes and debris push each other in 3D, so cells deflect, bend and slide over or
under each other.  Passive matter is stirred by the tails, drifts with a slow common flow and
diffuses.  All random motion is a filtered (finite correlation time) process on fixed substeps, so
paths are smooth and the behaviour does not depend on the frame interval.

Units: um, s, and drag in units of the axial drag per um of flagellum in medium.
Numba rules: ``nogil=True, cache=True``, never ``parallel=True``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

N_NODES: int = 24            # 0 = neck, 23 = tip of the end piece
N_HEAD_PTS: int = 3          # contact spheres along the head
N_PTS: int = N_HEAD_PTS + N_NODES
N_DENT: int = 24             # angular resolution of a deformable cell outline

SECONDS_PER_DT: float = 0.10  # step(1.0) advances the sample by 0.1 s
MAX_SUB_DT: float = 0.05      # 5 ms: about 15 substeps per beat

SUBPOP_PROGRESSIVE: int = 0
SUBPOP_HYPERACTIVATED: int = 1
SUBPOP_CIRCULAR: int = 2
SUBPOP_IMMOTILE: int = 3
SUBPOP_NAMES: tuple[str, ...] = (
    "rapid_progressive",
    "hyperactivated",
    "non_progressive_circular",
    "immotile_sluggish",
)

# ── Sperm state columns ──────────────────────────────────────────────────────
(SX, SY, SZ, STH, SPI, SRO, SPH, SAM, SCB, SFR, SRR, SHY,
 SVX, SVY, SVZ, SVT, SLAT, SATT, SATW, SAX, SAY, SAZ, STIM) = range(23)
N_STATE: int = 23
FREE, STUCK_TO_GLASS = -1.0, -2.0      # values of SATT; >= 0 is the index of a body

# ── Sperm parameter columns (fixed per cell) ─────────────────────────────────
(PHL, PHW, PTL, PFR, PWN, PAM, PCB, PH2, PEL, PRR, PFL, PHS, PSUB, PTW,
 PNK, PC0, PC1, PZP, PW1, PW2, PW3, PQ1, PQ2, PQ3, PSLT) = range(25)
N_PARAM: int = 25

# ── Passive bodies: leukocytes, clumps, flocs ────────────────────────────────
BX, BY, BZ, BTH, BR, BVX, BVY, BVZ, BVT, BKIND, BPH = range(11)
N_BODY: int = 11
BODY_ROUND_CELL, BODY_CLUMP, BODY_FLOC = 0.0, 1.0, 2.0
BODY_SQUAME: float = 3.0       # lies flat on the slide: nothing pushes it, everything passes above

# ── Suspended particles ──────────────────────────────────────────────────────
QX, QY, QZ, QVX, QVY, QVZ, QD, QR, QKIND = range(9)
N_PART: int = 9

# ── Environment vector ───────────────────────────────────────────────────────
(ETEMP, EVISC, EHYP, EALIVE, EPERIOD, EHALFZ, EFLOWX, EFLOWY, ETIME) = range(9)
N_ENV: int = 9

# Contact stiffness.  Both stay well below (local drag) / (substep), the limit of stable explicit
# steps; a piece of tail has little drag of its own and must therefore be softer than a head.
_FIRM = 2400.0
_TAIL = 420.0
_BEND = 5.0e5            # flagellar bending stiffness at the neck
_WATER = 0.59            # water viscosity in the drag units used here


@njit(cache=True, nogil=True, inline="always")
def _uniform(state) -> float:
    """splitmix64: small, seeded, independent of NumPy's per-thread state."""
    state[0] = state[0] + np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * 1.1102230246251565e-16


@njit(cache=True, nogil=True, inline="always")
def _normal(state) -> float:
    u = _uniform(state)
    return math.sqrt(-2.0 * math.log(1.0 - u)) * math.cos(6.283185307179586 * _uniform(state))


@njit(cache=True, nogil=True, inline="always")
def _smooth(a: float, b: float, x: float) -> float:
    t = (x - a) / (b - a)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True, inline="always")
def _wrap(d: float, period: float) -> float:
    """Shortest separation on the periodic slide (period 0: finite well)."""
    return d - period * round(d / period) if period > 0.0 else d


@njit(cache=True, nogil=True)
def rotation(th: float, pitch: float, roll: float, m) -> None:
    """Columns of ``m``: swimming direction, lateral axis of the flat head, face normal."""
    ct, st = math.cos(th), math.sin(th)
    cq, sq = math.cos(-pitch), math.sin(-pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    m[0, 0], m[1, 0], m[2, 0] = ct * cq, st * cq, -sq
    m[0, 1], m[1, 1], m[2, 1] = ct * sq * sr - st * cr, st * sq * sr + ct * cr, cq * sr
    m[0, 2], m[1, 2], m[2, 2] = ct * sq * cr + st * sr, st * sq * cr - ct * sr, cq * cr


@njit(cache=True, nogil=True)
def flagellum_shape(s, p, bend, visc: float, rb) -> None:
    """Tail nodes in the head frame from the beat state and the elastic deflection ``bend``."""
    n = N_NODES
    ds = p[PTL] / (n - 1)
    hyp = s[SHY]
    # A viscous medium shortens the wave.
    waves = p[PWN] * (1.0 + 0.045 * (visc - 1.0)) * (1.0 - 0.16 * min(hyp, 1.0))
    rise = 0.24 - 0.12 * min(hyp, 1.0)
    phase = s[SPH]
    rb[0, 0] = -0.46 * p[PHL]
    rb[0, 1] = 0.0
    rb[0, 2] = 0.0
    psi0 = p[PNK]
    chi0 = 0.0
    for k in range(1, n):
        u = k / (n - 1.0)
        env = (1.0 - math.exp(-((u / rise) ** 1.6))) * (0.80 + 0.20 * u)
        a = 6.283185307179586 * waves * u - phase
        beat = math.sin(a) + p[PH2] * (1.0 + 1.5 * hyp) * math.sin(2.0 * a + 0.6)
        # Static bend: even along the tail at rest, concentrated near the midpiece when hyperactivated.
        g = (1.0 - min(hyp, 1.0)) * u + min(hyp, 1.0) * 0.95 * (1.0 - math.exp(-u / 0.26))
        psi = (p[PNK] + s[SCB] * g + p[PC0] * u ** 0.85 + p[PC1] * math.sin(4.4 * u)
               + s[SAM] * env * beat + bend[k, 0])
        chi = p[PEL] * s[SAM] * env * math.cos(a) + 0.02 * p[PC0] + bend[k, 1]
        if chi > 1.2:
            chi = 1.2
        elif chi < -1.2:
            chi = -1.2
        pm = 0.5 * (psi + psi0)
        cm = 0.5 * (chi + chi0)
        rb[k, 0] = rb[k - 1, 0] - ds * math.cos(pm) * math.cos(cm)
        rb[k, 1] = rb[k - 1, 1] - ds * math.sin(pm) * math.cos(cm)
        rb[k, 2] = rb[k - 1, 2] - ds * math.sin(cm)
        psi0 = psi
        chi0 = chi


@njit(cache=True, nogil=True)
def place_nodes(s, p, rb, m, pts, half_z) -> None:
    """Head spheres and tail nodes in the lab frame.

    A tail that beats towards the glass flattens against it: beyond 70 % of the half depth the
    height is compressed smoothly so that it never passes the surface.
    """
    free = 0.70 * half_z
    room = half_z - 0.4 - free
    rotation(s[STH], s[SPI], s[SRO], m)
    for h in range(N_HEAD_PTS):
        off = (0.27 - 0.27 * h) * p[PHL]
        for c in range(3):
            pts[h, c] = s[SX + c] + m[c, 0] * off
    for k in range(N_NODES):
        for c in range(3):
            pts[N_HEAD_PTS + k, c] = (
                s[SX + c] + m[c, 0] * rb[k, 0] + m[c, 1] * rb[k, 1] + m[c, 2] * rb[k, 2])
        z = pts[N_HEAD_PTS + k, 2]
        if abs(z) > free:
            flat = free + room * math.tanh((abs(z) - free) / room)
            pts[N_HEAD_PTS + k, 2] = flat if z > 0.0 else -flat


@njit(cache=True, nogil=True)
def _solve5(a, b) -> None:
    """Gaussian elimination of the (positive definite) resistance system, result in ``b``."""
    for i in range(5):
        inv = 1.0 / a[i, i]
        for j in range(i + 1, 5):
            f = a[j, i] * inv
            if f != 0.0:
                for k in range(i, 5):
                    a[j, k] -= f * a[i, k]
                b[j] -= f * b[i]
    for i in range(4, -1, -1):
        t = b[i]
        for k in range(i + 1, 5):
            t -= a[i, k] * b[k]
        b[i] = t / a[i, i]


@njit(cache=True, nogil=True)
def _balance(p, visc, rb, rb_old, dt, roll_rate, fb, tb, out) -> None:
    """Velocity (U1, U2, U3, W2, W3) for zero net force and torque at an imposed roll rate."""
    a00 = a01 = a02 = a11 = a12 = a22 = 0.0
    c = np.zeros((3, 3))
    d = np.zeros((3, 3))
    f0, f1, f2 = fb[0], fb[1], fb[2]
    t0, t1, t2 = tb[0], tb[1], tb[2]
    ds = p[PTL] / (N_NODES - 1)
    ck = np.empty((3, 3))
    inv = 1.0 / dt
    for k in range(1, N_NODES):
        u = (k - 0.5) / (N_NODES - 1.0)
        tx = (rb[k, 0] - rb[k - 1, 0]) / ds
        ty = (rb[k, 1] - rb[k - 1, 1]) / ds
        tz = (rb[k, 2] - rb[k - 1, 2]) / ds
        x = 0.5 * (rb[k, 0] + rb[k - 1, 0])
        y = 0.5 * (rb[k, 1] + rb[k - 1, 1])
        z = 0.5 * (rb[k, 2] + rb[k - 1, 2])
        vx = (x - 0.5 * (rb_old[k, 0] + rb_old[k - 1, 0])) * inv
        vy = (y - 0.5 * (rb_old[k, 1] + rb_old[k - 1, 1])) * inv
        vz = (z - 0.5 * (rb_old[k, 2] + rb_old[k - 1, 2])) * inv
        w = visc * ds * (1.15 - 0.40 * u)          # the midpiece is thicker
        cp = 1.95 * w
        ca = w - cp
        k00, k01, k02 = cp + ca * tx * tx, ca * tx * ty, ca * tx * tz
        k11, k12, k22 = cp + ca * ty * ty, ca * ty * tz, cp + ca * tz * tz
        a00 += k00
        a01 += k01
        a02 += k02
        a11 += k11
        a12 += k12
        a22 += k22
        ck[0, 0], ck[0, 1], ck[0, 2] = y * k02 - z * k01, y * k12 - z * k11, y * k22 - z * k12
        ck[1, 0], ck[1, 1], ck[1, 2] = z * k00 - x * k02, z * k01 - x * k12, z * k02 - x * k22
        ck[2, 0], ck[2, 1], ck[2, 2] = x * k01 - y * k00, x * k11 - y * k01, x * k12 - y * k02
        for r in range(3):
            for q in range(3):
                c[r, q] += ck[r, q]
            d[r, 0] += -z * ck[r, 1] + y * ck[r, 2]
            d[r, 1] += z * ck[r, 0] - x * ck[r, 2]
            d[r, 2] += -y * ck[r, 0] + x * ck[r, 1]
        gx = k00 * vx + k01 * vy + k02 * vz
        gy = k01 * vx + k11 * vy + k12 * vz
        gz = k02 * vx + k12 * vy + k22 * vz
        f0 -= gx
        f1 -= gy
        f2 -= gz
        t1 -= z * gx - x * gz
        t2 -= x * gy - y * gx
    # Flat ellipsoidal head: easiest along its axis, hardest broadside.
    size = _WATER * visc * 18.85 * (p[PHL] * p[PHW]) ** 0.5 * 0.5
    a00 += 0.72 * size
    a11 += 0.90 * size
    a22 += 1.15 * size
    rot = _WATER * visc * 25.1 * (0.36 * p[PHL]) ** 3
    d[1, 1] += rot
    d[2, 2] += rot

    a = np.empty((5, 5))
    a[0, 0], a[0, 1], a[0, 2] = a00, a01, a02
    a[1, 0], a[1, 1], a[1, 2] = a01, a11, a12
    a[2, 0], a[2, 1], a[2, 2] = a02, a12, a22
    for r in range(3):
        a[r, 3] = c[1, r]
        a[r, 4] = c[2, r]
        a[3, r] = c[1, r]
        a[4, r] = c[2, r]
    a[3, 3], a[3, 4], a[4, 3], a[4, 4] = d[1, 1], d[1, 2], d[2, 1], d[2, 2]
    out[0] = f0 - c[0, 0] * roll_rate
    out[1] = f1 - c[0, 1] * roll_rate
    out[2] = f2 - c[0, 2] * roll_rate
    out[3] = t1 - d[1, 0] * roll_rate
    out[4] = t2 - d[2, 0] * roll_rate
    _solve5(a, out)


@njit(cache=True, nogil=True, inline="always")
def _push(pen: float, stiffness: float) -> float:
    """Soft contact force: zero slope at first touch, linear when pressed."""
    return stiffness * pen * pen / (pen + 0.25)


@njit(cache=True, nogil=True)
def _contacts(S, P, pts, frc, B, dent_goal, bfrc, period, touch) -> None:
    """3D contact forces between sperm, leukocytes, clumps and flocs."""
    n = S.shape[0]
    nb = B.shape[0]
    frc[:] = 0.0
    bfrc[:] = 0.0
    dent_goal[:] = 0.0
    lo = np.empty((n, 3))
    hi = np.empty((n, 3))
    e3 = np.empty((n, 3))
    m = np.empty((3, 3))
    for i in range(n):
        rotation(S[i, STH], S[i, SPI], S[i, SRO], m)
        for c in range(3):
            e3[i, c] = m[c, 2]
            a = b = pts[i, 0, c]
            for k in range(1, N_PTS):
                v = pts[i, k, c]
                if v < a:
                    a = v
                elif v > b:
                    b = v
            lo[i, c] = a - 1.6
            hi[i, c] = b + 1.6

    for i in range(n):
        rhi = 0.42 * P[i, PHW]
        for j in range(i + 1, n):
            ox = _wrap(S[j, SX] - S[i, SX], period) - (S[j, SX] - S[i, SX])
            if lo[j, 0] + ox > hi[i, 0] or hi[j, 0] + ox < lo[i, 0]:
                continue
            oy = _wrap(S[j, SY] - S[i, SY], period) - (S[j, SY] - S[i, SY])
            if lo[j, 1] + oy > hi[i, 1] or hi[j, 1] + oy < lo[i, 1]:
                continue
            if lo[j, 2] > hi[i, 2] or hi[j, 2] < lo[i, 2]:
                continue
            rhj = 0.42 * P[j, PHW]
            for a in range(N_PTS):
                ax, ay, az = pts[i, a, 0], pts[i, a, 1], pts[i, a, 2]
                if (ax < lo[j, 0] + ox or ax > hi[j, 0] + ox or ay < lo[j, 1] + oy
                        or ay > hi[j, 1] + oy or az < lo[j, 2] or az > hi[j, 2]):
                    continue
                ra = rhi if a < N_HEAD_PTS else 0.62
                for b in range(N_PTS):
                    dx = pts[j, b, 0] + ox - ax
                    dy = pts[j, b, 1] + oy - ay
                    dz = pts[j, b, 2] - az
                    rs = ra + (rhj if b < N_HEAD_PTS else 0.62)
                    if dx * dx + dy * dy + dz * dz >= rs * rs:
                        continue
                    # Heads are flat: along the face normal they are half as thick.
                    for q, idx in ((i, a), (j, b)):
                        if idx < N_HEAD_PTS:
                            t = dx * e3[q, 0] + dy * e3[q, 1] + dz * e3[q, 2]
                            dx += t * e3[q, 0]
                            dy += t * e3[q, 1]
                            dz += t * e3[q, 2]
                    r = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if r >= rs:
                        continue
                    if r < 1e-6:
                        dz, r = 1e-6, 1e-6
                    f = _push(rs - r, _FIRM if a < N_HEAD_PTS and b < N_HEAD_PTS else _TAIL) / r
                    frc[i, a, 0] -= f * dx
                    frc[i, a, 1] -= f * dy
                    frc[i, a, 2] -= f * dz
                    frc[j, b, 0] += f * dx
                    frc[j, b, 1] += f * dy
                    frc[j, b, 2] += f * dz

    for b in range(nb):
        if B[b, BKIND] == BODY_SQUAME:
            continue
        rad = B[b, BR]
        for i in range(n):
            ox = _wrap(B[b, BX] - S[i, SX], period)
            oy = _wrap(B[b, BY] - S[i, SY], period)
            if ox * ox + oy * oy > (rad + P[i, PTL] + P[i, PHL]) ** 2:
                continue
            cx, cy = S[i, SX] + ox, S[i, SY] + oy
            glued = S[i, SATT] == b
            for a in range(N_PTS):
                if glued and a < N_HEAD_PTS + 4:
                    continue
                dx = pts[i, a, 0] - cx
                dy = pts[i, a, 1] - cy
                dz = pts[i, a, 2] - B[b, BZ]
                rs = rad + (0.42 * P[i, PHW] if a < N_HEAD_PTS else 0.62)
                r2 = dx * dx + dy * dy + dz * dz
                if r2 >= rs * rs:
                    continue
                r = max(math.sqrt(r2), 1e-3)
                pen = rs - r
                f = _push(pen, _FIRM if a < N_HEAD_PTS else _TAIL) / r
                if a == 0:
                    touch[i] = b
                frc[i, a, 0] += f * dx
                frc[i, a, 1] += f * dy
                frc[i, a, 2] += f * dz
                bfrc[b, 0] -= f * dx
                bfrc[b, 1] -= f * dy
                bfrc[b, 2] -= f * dz
                # Soft cells give way where they are pushed.
                planar = math.sqrt(dx * dx + dy * dy)
                if planar > 0.35 * r:
                    ang = (math.atan2(dy, dx) - B[b, BTH]) / 6.283185307179586 * N_DENT
                    c0 = int(math.floor(ang))
                    for q in range(-2, 4):
                        w = math.exp(-0.5 * ((c0 + q - ang) / 1.1) ** 2) * pen * 1.25
                        slot = (c0 + q) % N_DENT
                        if w > dent_goal[b, slot]:
                            dent_goal[b, slot] = w
        for o in range(b + 1, nb):
            if B[o, BKIND] == BODY_SQUAME:
                continue
            dx = _wrap(B[o, BX] - B[b, BX], period)
            dy = _wrap(B[o, BY] - B[b, BY], period)
            dz = B[o, BZ] - B[b, BZ]
            rs = rad + B[o, BR]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < rs * rs:
                r = max(math.sqrt(r2), 1e-3)
                f = _push(rs - r, _FIRM) / r
                for c, v in ((0, dx), (1, dy), (2, dz)):
                    bfrc[b, c] -= f * v
                    bfrc[o, c] += f * v


@njit(cache=True, nogil=True)
def _adhesion(S, P, pts, frc, B, bfrc, period, i, m) -> None:
    """Springs that hold a glued head on its clump (or on the glass)."""
    att = S[i, SATT]
    w = S[i, SATW]
    if att == FREE or w <= 0.0:
        return
    if att == STUCK_TO_GLASS:
        ax, ay, az = S[i, SAX], S[i, SAY], S[i, SAZ]
        fx = -900.0 * w * _wrap(pts[i, 0, 0] - ax, period)
        fy = -900.0 * w * _wrap(pts[i, 0, 1] - ay, period)
        fz = -900.0 * w * (pts[i, 0, 2] - az)
        frc[i, 0, 0] += fx
        frc[i, 0, 1] += fy
        frc[i, 0, 2] += fz
        return
    b = int(att)
    # Anchor in the frame of the clump: distance, bearing, height.
    ang = B[b, BTH] + S[i, SAY]
    ca, sa = math.cos(ang), math.sin(ang)
    for h, stiff, reach in ((0, 900.0, 0.0), (2, 260.0, 0.50 * P[i, PHL])):
        # The back of the head is held loosely, at the slant with which the cell got stuck.
        rx = S[i, SAX] * ca + reach * math.cos(ang + P[i, PSLT])
        ry = S[i, SAX] * sa + reach * math.sin(ang + P[i, PSLT])
        fx = -stiff * w * _wrap(pts[i, h, 0] - B[b, BX] - rx, period)
        fy = -stiff * w * _wrap(pts[i, h, 1] - B[b, BY] - ry, period)
        fz = -stiff * w * (pts[i, h, 2] - B[b, BZ] - S[i, SAZ])
        frc[i, h, 0] += fx
        frc[i, h, 1] += fy
        frc[i, h, 2] += fz
        bfrc[b, 0] -= fx
        bfrc[b, 1] -= fy
        bfrc[b, 2] -= fz
        bfrc[b, 3] -= rx * fy - ry * fx


@njit(cache=True, nogil=True)
def step_scene(S, P, bend, rb, pts, vel, B, dent, Q, rng, env, wall, n_sub: int, dt: float,
               travel, wraps) -> None:
    """Advance the whole preparation by ``n_sub`` substeps of ``dt`` (1.0 = 0.1 s of sample time).

    ``wall`` is (n, 3): signed distance and outward normal of a well wall at each head (may be
    empty).  ``travel`` returns the unwrapped displacement, ``wraps`` (n, 2) counts periods, so that
    position + period * wraps never jumps.
    """
    n = S.shape[0]
    nb = B.shape[0]
    nq = Q.shape[0]
    period = env[EPERIOD]
    half_z = env[EHALFZ]
    visc = env[EVISC]
    temp = env[ETEMP]
    alive = env[EALIVE]
    has_wall = wall.shape[0] == n
    sec = dt * SECONDS_PER_DT
    start = S[:, :2].copy()

    frc = np.zeros((n, N_PTS, 3))
    bfrc = np.zeros((nb, 4))
    dent_goal = np.zeros((nb, N_DENT))
    touch = np.empty(n)
    rb_old = np.empty((N_NODES, 3))
    m = np.empty((3, 3))
    fb = np.empty(3)
    tb = np.empty(3)
    sol = np.empty(5)

    # How the medium changes the beat: slower, a little smaller, no rolling.
    v_freq = 1.0 / (1.0 + 0.40 * (visc - 1.0))
    v_amp = 1.0 / (1.0 + 0.085 * (visc - 1.0))
    v_roll = 1.0 / (1.0 + 1.6 * (visc - 1.0))
    thermal = math.sqrt(max(alive, 0.0) / visc)

    # Hash grid of tail nodes: only nearby particles are stirred.
    cell = 12.0
    if period > 0.0:
        ng = max(3, int(period / cell))
        cell = period / ng
    else:
        ng = 0
        for i in range(n):
            ng = max(ng, int(max(S[i, SX], S[i, SY]) / cell) + 8)
    head = np.full(ng * ng, -1, dtype=np.int64) if nq > 0 else np.empty(0, dtype=np.int64)
    nxt = np.empty(n * N_PTS, dtype=np.int64)

    for _ in range(n_sub):
        t = env[ETIME]
        flow_x = env[EFLOWX] * (0.75 * math.sin(0.31 * t + 0.4) + math.sin(0.083 * t + 1.1))
        flow_y = env[EFLOWY] * (0.75 * math.cos(0.27 * t + 2.0) + math.cos(0.061 * t + 0.3))
        touch[:] = -1.0
        _contacts(S, P, pts, frc, B, dent_goal, bfrc, period, touch)

        for i in range(n):
            s = S[i]
            p = P[i]
            sub = int(p[PSUB])
            w1 = math.sin(p[PW1] * t + p[PQ1]) + 0.6 * math.sin(p[PW2] * t + p[PQ2])
            w2 = math.sin(p[PW2] * 1.7 * t + p[PQ3])
            w3 = math.sin(p[PW3] * t + p[PQ1] + 1.0)

            # ── Beat state follows drugs, temperature and mood with a delay, never in a jump ──
            hyp = env[EHYP] * p[PHS]
            if sub == SUBPOP_HYPERACTIVATED:
                hyp = max(hyp, 0.85) + 0.15 * env[EHYP]
            elif sub == SUBPOP_IMMOTILE:
                hyp *= 0.12
            gate = 1.0
            if p[PTW] > 0.0:
                # Twitchers: bursts of beating between long rests.
                gate = _smooth(-0.15, 0.75, math.sin(p[PW3] * 1.9 * t + p[PQ2])
                               * math.sin(p[PW1] * 2.3 * t + p[PQ3]) + 0.25 * w2 + 0.35 * env[EHYP])
            relax = 1.0 - math.exp(-dt / 1.2)
            s[SHY] += relax * (hyp - s[SHY])
            h1 = min(s[SHY], 1.0)
            s[SFR] += relax * (p[PFR] * temp * v_freq * (1.0 - 0.30 * h1) * (1.0 + 0.06 * w2)
                               * (0.35 + 0.65 * gate) * alive - s[SFR])
            # Fixation stops the clock but leaves the tail in the shape it had.
            if alive > 0.5:
                s[SAM] += relax * (p[PAM] * v_amp * (1.0 + 0.42 * s[SHY]) * (1.0 + 0.08 * w3) * gate - s[SAM])
                turn = 1.0 if p[PRR] >= 0.0 else -1.0
                s[SCB] += relax * (p[PCB] * (1.0 + 0.25 * w2) * (1.0 + 0.10 * (visc - 1.0))
                                   + turn * s[SHY] * (1.65 + 0.95 * w3) - s[SCB])
            roll_goal = p[PRR] * 6.283185307179586 * temp * v_roll * (1.0 - 0.70 * h1) * alive
            s[SRR] += relax * (roll_goal * (1.0 - s[SATW]) - s[SRR])
            omega = 6.283185307179586 * s[SFR]
            s[SPH] += omega * sec
            if s[SPH] > 6.283185307179586:
                s[SPH] -= 6.283185307179586

            # ── Adhesion comes and goes ──
            if s[SATT] == FREE:
                if touch[i] >= 0.0 and alive > 0.5 and B[int(touch[i]), BKIND] == BODY_CLUMP:
                    if _uniform(rng) < 1.0 - math.exp(-1.0 * dt) and s[SAM] > 0.2:
                        b = int(touch[i])
                        dx = _wrap(pts[i, 0, 0] - B[b, BX], period)
                        dy = _wrap(pts[i, 0, 1] - B[b, BY], period)
                        s[SATT] = touch[i]
                        s[SAX] = math.sqrt(dx * dx + dy * dy)
                        s[SAY] = math.atan2(dy, dx) - B[b, BTH]
                        s[SAZ] = pts[i, 0, 2] - B[b, BZ]
                        P[i, PSLT] = s[STH] + 3.141592653589793 - math.atan2(dy, dx)
                        s[SATW] = 0.0
                        s[STIM] = 100.0 + 500.0 * _uniform(rng)
            else:
                s[STIM] -= dt * (0.3 + 0.7 * min(temp, 1.0))
                goal = 1.0 if s[STIM] > 0.0 else 0.0
                s[SATW] += (1.0 - math.exp(-dt / 2.5)) * (goal - s[SATW])
                if goal == 0.0 and s[SATW] < 0.02:
                    s[SATT] = FREE
                    s[SATW] = 0.0

            rotation(s[STH], s[SPI], s[SRO], m)
            _adhesion(S, P, pts, frc, B, bfrc, period, i, m)

            # ── Wall of a well ──
            if has_wall:
                for a in range(N_PTS):
                    d = (wall[i, 0] + wall[i, 1] * (pts[i, a, 0] - start[i, 0])
                         + wall[i, 2] * (pts[i, a, 1] - start[i, 1]) + 9.0)
                    if d > 0.0:
                        f = _push(min(d, 8.0), _TAIL)
                        frc[i, a, 0] -= f * wall[i, 1]
                        frc[i, a, 1] -= f * wall[i, 2]

            # ── Elastic answer of the tail: moment of all forces further out ──
            fx = fy = fz = mx = my = mz = 0.0
            tx = ty = tz = 0.0
            ds = p[PTL] / (N_NODES - 1)
            loaded = False
            for a in range(N_PTS):
                gx, gy, gz = frc[i, a, 0], frc[i, a, 1], frc[i, a, 2]
                if gx != 0.0 or gy != 0.0 or gz != 0.0:
                    loaded = True
                    rx, ry, rz = pts[i, a, 0] - s[SX], pts[i, a, 1] - s[SY], pts[i, a, 2] - s[SZ]
                    fx += gx
                    fy += gy
                    fz += gz
                    tx += ry * gz - rz * gy
                    ty += rz * gx - rx * gz
                    tz += rx * gy - ry * gx
            give = 1.0 - math.exp(-dt / (0.35 * (0.6 + 0.4 * visc)))
            if loaded:
                cur = np.zeros((N_NODES, 2))
                qx = qy = qz = 0.0
                for k in range(N_NODES - 1, 0, -1):
                    a = N_HEAD_PTS + k
                    qx += frc[i, a, 0]
                    qy += frc[i, a, 1]
                    qz += frc[i, a, 2]
                    lx = pts[i, a, 0] - pts[i, a - 1, 0]
                    ly = pts[i, a, 1] - pts[i, a - 1, 1]
                    lz = pts[i, a, 2] - pts[i, a - 1, 2]
                    mx += ly * qz - lz * qy
                    my += lz * qx - lx * qz
                    mz += lx * qy - ly * qx
                    u = k / (N_NODES - 1.0)
                    stiff = _BEND * (0.25 + 0.75 * math.exp(-3.0 * u))
                    c3 = (mx * m[0, 2] + my * m[1, 2] + mz * m[2, 2]) / stiff
                    c2 = (mx * m[0, 1] + my * m[1, 1] + mz * m[2, 1]) / stiff
                    cur[k, 0] = 0.10 * math.tanh(c3 / 0.10)
                    cur[k, 1] = -0.06 * math.tanh(c2 / 0.06)
                g0 = g1 = 0.0
                for k in range(1, N_NODES):
                    g0 += cur[k, 0] * ds
                    g1 += cur[k, 1] * ds
                    # Bounded rate: water has to be pushed aside, so a knock never snaps the tail.
                    lim = 0.035 * k / (N_NODES - 1.0) + 0.005
                    bend[i, k, 0] += lim * math.tanh(give * (g0 - bend[i, k, 0]) / lim)
                    bend[i, k, 1] += lim * math.tanh(give * (g1 - bend[i, k, 1]) / lim)
            else:
                for k in range(1, N_NODES):
                    bend[i, k, 0] -= give * bend[i, k, 0]
                    bend[i, k, 1] -= give * bend[i, k, 1]

            # ── Force and torque balance ──
            rb_old[:] = rb[i]
            flagellum_shape(s, p, bend[i], visc, rb[i])
            # The flat face lingers parallel to the glass and flips quickly through edge-on;
            # flat swimmers and cells in viscous medium lock face-on.
            lock = p[PFL] + 6.0 * (1.0 - v_roll) + 5.0 * s[SATW]
            roll_rate = (s[SRR] * (1.0 - 0.55 * math.cos(2.0 * s[SRO]))
                         - lock * math.sin(2.0 * s[SRO]) * (0.15 + 0.85 * min(temp, 1.0)) * alive)
            for c in range(3):
                fb[c] = m[0, c] * fx + m[1, c] * fy + m[2, c] * fz
                tb[c] = m[0, c] * tx + m[1, c] * ty + m[2, c] * tz
            _balance(p, visc, rb[i], rb_old, sec, roll_rate, fb, tb, sol)

            # ── Thermal and convective motion, slow meandering of the course ──
            keep = math.exp(-dt / 2.5)
            kick = math.sqrt(1.0 - keep * keep) * thermal
            s[SVX] = keep * s[SVX] + kick * 0.7 * _normal(rng)
            s[SVY] = keep * s[SVY] + kick * 0.7 * _normal(rng)
            s[SVZ] = keep * s[SVZ] + kick * 0.5 * _normal(rng)
            s[SVT] = keep * s[SVT] + kick * 0.09 * _normal(rng)
            z_rel = s[SZ] / half_z
            slip = max(0.0, 1.0 - z_rel * z_rel) * alive * (1.0 - s[SATW])
            vx = m[0, 0] * sol[0] + m[0, 1] * sol[1] + m[0, 2] * sol[2]
            vy = m[1, 0] * sol[0] + m[1, 1] * sol[1] + m[1, 2] * sol[2]
            vz = m[2, 0] * sol[0] + m[2, 1] * sol[1] + m[2, 2] * sol[2]
            s[SX] += (vx + s[SVX] + flow_x * slip) * sec
            s[SY] += (vy + s[SVY] + flow_y * slip) * sec
            # Water between head and glass has to be squeezed out: the last micrometres take ever longer.
            vz += s[SVZ]
            if vz * s[SZ] > 0.0:
                vz *= 1.0 - _smooth(0.65 * half_z, 0.92 * half_z, abs(s[SZ]))
            s[SZ] += vz * sec
            sr, cr = math.sin(s[SRO]), math.cos(s[SRO])
            q = -s[SPI]
            yaw = (sol[3] * sr + sol[4] * cr) / math.cos(q)
            swim = min(1.0, s[SFR] / 6.0) * min(1.0, s[SAM] / 0.4)
            s[STH] += (yaw + s[SVT] + 0.30 * w1 * swim) * sec
            q += (sol[3] * cr - sol[4] * sr) * sec
            # Near the glass cells align with it; each keeps to its own layer.
            goal = 0.045 * (p[PZP] + 1.6 * w3 - s[SZ])
            goal = -0.16 if goal < -0.16 else (0.16 if goal > 0.16 else goal)
            q += (1.0 - math.exp(-(0.6 + 7.0 * swim) * sec)) * (-goal - q)
            s[SPI] = -(-0.9 if q < -0.9 else (0.9 if q > 0.9 else q))
            s[SRO] += (roll_rate + yaw * math.sin(q)) * sec

            lat = abs(-math.sin(s[STH]) * vx + math.cos(s[STH]) * vy)
            s[SLAT] = max(lat, s[SLAT] * math.exp(-dt / 1.0))

            before = pts[i].copy()
            place_nodes(s, p, rb[i], m, pts[i], half_z)
            for a in range(N_PTS):
                for c in range(3):
                    vel[i, a, c] = (pts[i, a, c] - before[a, c]) / sec

        # ── Leukocytes, clumps, flocs ──
        for b in range(nb):
            if B[b, BKIND] == BODY_SQUAME:
                continue
            rad = B[b, BR]
            drag = _WATER * visc * 18.85 * rad * (1.0 if B[b, BKIND] != BODY_CLUMP else 1.6)
            keep = math.exp(-dt / 3.0)
            kick = math.sqrt(1.0 - keep * keep) * thermal * math.sqrt(3.0 / rad)
            z_rel = B[b, BZ] / half_z
            slip = max(0.0, 1.0 - z_rel * z_rel) * alive
            for c, amp in ((0, 0.55), (1, 0.55), (2, 0.18)):
                B[b, BVX + c] = keep * B[b, BVX + c] + kick * amp * _normal(rng)
            B[b, BVT] = keep * B[b, BVT] + kick * 0.05 * _normal(rng)
            B[b, BX] += (bfrc[b, 0] / drag + B[b, BVX] + flow_x * slip) * sec
            B[b, BY] += (bfrc[b, 1] / drag + B[b, BVY] + flow_y * slip) * sec
            lim = half_z - min(rad, half_z - 1.0) - 0.2
            B[b, BZ] += (bfrc[b, 2] / drag + B[b, BVZ]) * sec
            B[b, BZ] += (1.0 - math.exp(-2.0 * sec)) * (max(-lim, min(lim, B[b, BZ])) - B[b, BZ])
            B[b, BTH] += (bfrc[b, 3] / (drag * rad * rad * 1.33) + B[b, BVT]) * sec
            soft = 1.0 if B[b, BKIND] == BODY_ROUND_CELL else 0.0
            for a in range(N_DENT):
                g = dent_goal[b, a] * soft
                rate = 1.0 - math.exp(-dt / (0.8 if g > dent[b, a] else 4.0))
                dent[b, a] += rate * (g - dent[b, a])

        # ── Fine particles: diffusion, flow, and the wake of every tail ──
        if nq > 0:
            head[:] = -1
            for i in range(n):
                for a in range(0, N_PTS, 2):
                    gx = int(math.floor(pts[i, a, 0] / cell))
                    gy = int(math.floor(pts[i, a, 1] / cell))
                    if period > 0.0:
                        gx %= ng
                        gy %= ng
                    elif gx < 0 or gy < 0 or gx >= ng or gy >= ng:
                        continue
                    idx = i * N_PTS + a
                    nxt[idx] = head[gy * ng + gx]
                    head[gy * ng + gx] = idx
            keep = math.exp(-dt / 0.6)
            kick = math.sqrt(1.0 - keep * keep) * thermal
            tau = 0.6 * SECONDS_PER_DT
            for q in range(nq):
                if Q[q, QD] <= 0.0:
                    continue            # settled and stuck to the glass
                sig = math.sqrt(Q[q, QD] / tau) * kick
                for c in range(3):
                    Q[q, QVX + c] = keep * Q[q, QVX + c] + sig * _normal(rng)
                x, y, z = Q[q, QX], Q[q, QY], Q[q, QZ]
                z_rel = z / half_z
                slip = max(0.0, 1.0 - z_rel * z_rel) * alive
                ux = Q[q, QVX] + flow_x * slip
                uy = Q[q, QVY] + flow_y * slip
                uz = Q[q, QVZ]
                wx = wy = wz = total = 0.0
                gx = int(math.floor(x / cell))
                gy = int(math.floor(y / cell))
                for ddy in range(-1, 2):
                    for ddx in range(-1, 2):
                        cx, cy = gx + ddx, gy + ddy
                        if period > 0.0:
                            cx %= ng
                            cy %= ng
                        elif cx < 0 or cy < 0 or cx >= ng or cy >= ng:
                            continue
                        idx = head[cy * ng + cx]
                        while idx >= 0:
                            i, a = idx // N_PTS, idx % N_PTS
                            dx = _wrap(x - pts[i, a, 0], period)
                            dy = _wrap(y - pts[i, a, 1], period)
                            dz = z - pts[i, a, 2]
                            r2 = dx * dx + dy * dy + dz * dz
                            if r2 < 81.0:
                                w = math.exp(-r2 / 11.0)
                                total += w
                                wx += w * vel[i, a, 0]
                                wy += w * vel[i, a, 1]
                                wz += w * vel[i, a, 2]
                            idx = nxt[idx]
                # Dragged along by the nearest tails, always slower than they move.
                w = 0.55 * alive / (1.0 + total)
                Q[q, QX] = x + (ux + w * wx) * sec
                Q[q, QY] = y + (uy + w * wy) * sec
                z += (uz + w * wz) * sec
                # Reflect softly at the glass.
                lim = half_z - 0.3
                if z > lim:
                    z = 2.0 * lim - z
                elif z < -lim:
                    z = -2.0 * lim - z
                Q[q, QZ] = z
        env[ETIME] = t + sec

    # ── The slide continues: what leaves through the hidden margin comes back on the other side ──
    for i in range(n):
        for c in range(2):
            travel[i, c] = S[i, c] - start[i, c]
            if period > 0.0:
                shift = math.floor(S[i, c] / period)
                if shift != 0.0:
                    S[i, c] -= shift * period
                    if S[i, SATT] == STUCK_TO_GLASS:
                        S[i, SAX + c] -= shift * period
                    for a in range(N_PTS):
                        pts[i, a, c] -= shift * period
                    wraps[i, c] += int(shift)
        S[i, STH] -= 6.283185307179586 * math.floor(S[i, STH] / 6.283185307179586)
        S[i, SRO] -= 6.283185307179586 * math.floor(S[i, SRO] / 6.283185307179586)
    if period > 0.0:
        for b in range(nb):
            for c in range(2):
                B[b, c] -= period * math.floor(B[b, c] / period)
        for q in range(nq):
            for c in range(2):
                Q[q, c] -= period * math.floor(Q[q, c] / period)
