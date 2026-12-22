"""Tip-growing pollen tubes: living state and the kernels that advance it.

What the model keeps true, because it is what one sees under the microscope:

* **Only the tip grows.**  A tube is a chain of wall nodes laid down behind a moving
  dome.  Once a node is a few micrometres behind the apex it is fixed to the
  substrate for good; the radius it was laid down with (growth pulses, drug induced
  swellings) stays visible as the history of the tube.
* **Meandering is a property of the path, not of time**: curvature is a smooth random
  function of arc length, so slow and fast tubes wander alike and the time step has
  no influence on the shape.
* **Growth pulses.**  Every tube is its own slightly irregular oscillator.  Tip calcium
  follows the growth rate with a short lag (Messerli et al. 2000; Cardenas et al. 2008).
* **Obstacles.**  A tip that meets another tube or a grain is slowed down and deflected
  and slides along it, or climbs over it when it arrives steeply; the obstacle yields
  a little and springs back, loose grains are pushed away.
* **Reverse fountain.**  Organelles run towards the tip along the cortex, turn round behind
  the clear zone and return through the core.  Large ones turn earlier than small ones.
  Callose plugs cut off the old part, whose left-over organelles only jiggle and fade.
* **Life and death.**  Grains sink into the focal plane, hydrate, form a papilla with a calcium
  hot spot, germinate, grow, and finally stop or burst at the tip.  Emptied tubes
  come loose and float out of focus.  Nothing ever appears or disappears in focus.

Lengths are world pixels (= um), times are sim steps.  All state is advanced in small
sub-steps and all rates are integrated exactly or scale with ``dt``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

DS = 1.5                # spacing of wall nodes along a tube
SUBSTEP = 0.25          # longest integration step of tips and contacts
MID_PLANE = 4.0         # height of the focal plane above the substrate = axis of a lying tube

DORMANT, GROWING, SENESCING, BYSTANDER = 0, 1, 2, 3

# ── per grain / tube state: columns of ``S`` ────────────────────────────────
# The kernels in render.py have these numbers compiled in, and numba's cache only watches the
# file a kernel lives in: after changing the layout, save render.py as well.
(
    GX, GY,             # grain centre
    GA, GB, GROT,       # hydrated half axes, orientation
    HYD, HYD_END,       # hydration (0 = dry, folded; 1 = turgid) and where it ends
    FILL,               # cytoplasm left in the grain
    TONE,               # pigmentation
    LIFT, ALPHA,        # height above the substrate and optical presence while floating
    DELAY,              # time to germination once the grain has settled
    LEN, HEAD, TZ,      # arc length up to the centre of the tip dome, heading, height
    RT, R0,             # radius of the dome now, normal radius
    RATE, VAVG,         # growth rate now, running mean
    THETA, PERIOD, JIT, # phase of the growth pulses, period, period fluctuation
    BASE, LIFE, GCON,   # mean growth rate, vitality, slowing by contact
    CA, CAREST, FLASH,  # calcium: tip gradient, resting level, burst transient
    CYTO, STREAM, CLK,  # cytoplasm left in the tube, streaming activity, its integral
    FRONT,              # extent of the clear zone relative to normal
    SWELL,              # swelling of the tip
    XVN,                # distance of the vegetative nucleus from the apex
    HAZ, HTHR,          # accumulated and tolerated burst hazard
    PRE,                # time since the tip wall started to fail (0 = sound)
    LMAX, TSEN, BURST,  # reserves, time since death, burst (1) or arrest (0)
    HOLD, FRAIL,        # rest before the dead tube comes loose; 1 = bursts when spent, 0 = just stops
    PLUGAT,             # arc length of the next callose plug
    EXPR, KBIAS, HOME,  # reporter expression, curvature bias, tendency to stay in view
    WASH,               # 1 while a drug holds the tip arrested
    SPIN,               # cytoplasmic rotation inside the grain
    NCOL,
) = range(49)

# wall nodes: channels of ``P``
PX, PY, PZ, PR, PUX, PUY = range(6)

# organelles: channels of ``O``
OX, OV, ORAD, OPHI, ODIR, OFRONT, OREAR, OSIZE, OKIND, OALPHA, OSPD, OFL = range(12)
VESICLE, AMYLOPLAST, MITO, VACUOLE = 0, 1, 2, 3
N_ORG = 460
ORG_PER_UM = 2.5

# drifting particles (spilled organelles and dirt in the medium): channels of ``F``
FX, FY, FZ, FVX, FVY, FBX, FBY, FSIZE, FAMP, FALPHA, FTAU, FDIFF = range(12)

# clouds of spilled cytosol: channels of ``C``
CX, CY, CVX, CVY, CSIG, CAMP, CGLOW, CWAIT, CGROW = range(9)

CA_TAU = 1.2            # response time of the calcium indicator
N_PLUG = 10
N_WAVE = 5
N_KINK = 6


# ── small helpers ───────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def rand(state):
    """Uniform deviate from a splitmix64 generator that belongs to one simulation."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, nogil=True)
def gauss(state):
    return (rand(state) + rand(state) + rand(state) + rand(state) - 2.0) * 1.7320508


@njit(cache=True, nogil=True, inline="always")
def smooth(x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True, inline="always")
def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@njit(cache=True, nogil=True, inline="always")
def ease(dt, tau):
    """Fraction of the way travelled in ``dt`` by an exponential relaxation."""
    return 1.0 - math.exp(-dt / tau)


@njit(cache=True, nogil=True, inline="always")
def pulse(theta):
    """Growth pulses rise faster than they fall."""
    return 0.90 * (math.sin(theta) + 0.24 * math.sin(2.0 * theta - 0.7))


@njit(cache=True, nogil=True)
def node_at(P, cnt, length, i, s):
    """Wall position, tangent, height and radius of tube ``i`` at arc length ``s``."""
    last = cnt[i] - 1
    k = int(s / DS)
    if k > last - 1:
        k = last - 1
    if k < 0:
        k = 0
    s0 = k * DS
    s1 = length if k + 1 == last else s0 + DS
    f = (s - s0) / max(s1 - s0, 1e-6)
    f = min(max(f, 0.0), 1.0)
    a, b = P[i, k], P[i, k + 1]
    x0, y0 = a[PX] + a[PUX], a[PY] + a[PUY]
    x1, y1 = b[PX] + b[PUX], b[PY] + b[PUY]
    tx, ty = x1 - x0, y1 - y0
    n = math.sqrt(tx * tx + ty * ty) + 1e-9
    return (x0 + f * tx, y0 + f * ty, tx / n, ty / n,
            a[PZ] + f * (b[PZ] - a[PZ]), a[PR] + f * (b[PR] - a[PR]))


# ── germination ─────────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def choose_pore(S, i, pores, P, cnt, n_tubes, W, H, wall):
    """Germinate through the aperture that looks at the most open space."""
    best, best_ang = -1e9, 0.0
    for p in range(pores.shape[1]):
        ang = S[i, GROT] + pores[i, p]
        c, s = math.cos(ang), math.sin(ang)
        score = 0.0
        for reach in (45.0, 95.0, 150.0):
            x, y = S[i, GX] + c * reach, S[i, GY] + s * reach
            out = max(-x, x - W, -y, y - H, 0.0)
            score -= 1.4 * out / reach
            if wall[0] > 0.0:
                r = math.hypot(x - wall[1], y - wall[2])
                score -= 2.0 * max(0.0, r - wall[3] + 25.0) / reach
            for j in range(S.shape[0]):
                if j != i:
                    d = math.hypot(S[j, GX] - x, S[j, GY] - y)
                    score -= 0.8 * max(0.0, 1.0 - d / 45.0)
            for j in range(n_tubes):
                if j != i and cnt[j] > 1:
                    for k in range(0, cnt[j], 6):
                        d = math.hypot(P[j, k, PX] - x, P[j, k, PY] - y)
                        score -= 0.12 * max(0.0, 1.0 - d / 30.0)
        if score > best:
            best, best_ang = score, ang
    return best_ang


@njit(cache=True, nogil=True)
def germinate(S, state, P, cnt, i, ang):
    """Lay down the first two wall nodes just inside the pore."""
    s = S[i]
    rel = ang - s[GROT]
    rim = s[GA] * s[GB] / math.hypot(s[GB] * math.cos(rel), s[GA] * math.sin(rel))
    x, y = s[GX] + math.cos(ang) * (rim - 3.2), s[GY] + math.sin(ang) * (rim - 3.2)
    s[HEAD], s[LEN], s[TZ], s[RT] = ang, 0.05, MID_PLANE + 2.5, 0.62 * s[R0]
    s[LIFE], s[GCON], s[RATE], s[VAVG] = 0.0, 1.0, 0.0, 0.0
    s[XVN] = 60.0
    for k in range(2):
        P[i, k, PX] = x + k * 0.05 * math.cos(ang)
        P[i, k, PY] = y + k * 0.05 * math.sin(ang)
        P[i, k, PZ], P[i, k, PR] = s[TZ], s[RT]
        P[i, k, PUX] = P[i, k, PUY] = 0.0
    cnt[i] = 2
    state[i] = GROWING


# ── contacts of a growing tip ───────────────────────────────────────────────

@njit(cache=True, nogil=True)
def feel(S, state, P, cnt, box, enc, emode, n_tubes, i, rng):
    """Look ahead of tip ``i``; return (turn per um, slowing 0..1, height to reach)."""
    s = S[i]
    last = cnt[i] - 1
    cx, cy = P[i, last, PX], P[i, last, PY]
    hx, hy = math.cos(s[HEAD]), math.sin(s[HEAD])
    R = s[RT]
    turn, slow, rest = 0.0, 0.0, MID_PLANE
    look = 24.0
    # tubes ------------------------------------------------------------------
    near, nj, nk, nl, nf = 1e9, -1, 0, 0.0, 0.0
    for j in range(n_tubes):
        if j == i or cnt[j] < 2 or S[j, LIFT] > 9.0:
            continue
        b = box[j]
        if cx < b[0] - look or cx > b[2] + look or cy < b[1] - look or cy > b[3] + look:
            continue
        for k in range(cnt[j]):
            dx = P[j, k, PX] + P[j, k, PUX] - cx
            dy = P[j, k, PY] + P[j, k, PUY] - cy
            f = dx * hx + dy * hy
            if f < -8.0 or f > look:
                continue
            lat = dy * hx - dx * hy
            if abs(lat) > R + P[j, k, PR] + 7.0:
                continue
            d = math.sqrt(dx * dx + dy * dy)
            if d < near:
                near, nj, nk, nl, nf = d, j, k, lat, f
    if nj < 0:
        enc[i] = -1
    else:
        k0, k1 = max(nk - 1, 0), min(nk + 1, cnt[nj] - 1)
        tx, ty = P[nj, k1, PX] - P[nj, k0, PX], P[nj, k1, PY] - P[nj, k0, PY]
        n = math.sqrt(tx * tx + ty * ty) + 1e-9
        tx, ty = tx / n, ty / n
        along = tx * hx + ty * hy
        if along < 0.0:
            tx, ty, along = -tx, -ty, -along
        if enc[i] != nj:
            # steep encounters usually lead over the obstacle, shallow ones along it
            enc[i] = nj
            climb = 0.12 + 0.75 * smooth((0.75 - along) / 0.6)
            emode[i] = 1 if rand(rng) < climb else 0
        both = R + P[nj, nk, PR]
        gap = max(near - both, 0.0)
        if emode[i] == 1:
            # the tip only rises when it really runs up against the other tube
            rest += (P[nj, nk, PZ] + 0.96 * both - rest) * (1.0 - smooth((gap - 5.0) / 5.0))
        else:
            grip = 1.0 - smooth(gap / 8.0)
            cross = hx * ty - hy * tx
            turn += grip * min(max(1.5 * cross, -1.0), 1.0) * 0.16
            if nf > 0.0:
                side = -1.0 if nl > 0.0 else 1.0
                turn += grip * side * 0.055 * smooth(1.0 - abs(nl) / (both + 3.0))
                slow = max(slow, 0.62 * grip * smooth(1.0 - gap / 5.0) * abs(cross))
    # grains -----------------------------------------------------------------
    for j in range(S.shape[0]):
        if j == i and s[LEN] < 45.0:
            continue
        if S[j, LIFT] > 14.0 or S[j, ALPHA] < 0.2:
            continue
        dx, dy = S[j, GX] - cx, S[j, GY] - cy
        d = math.sqrt(dx * dx + dy * dy)
        Rg = 0.80 * math.sqrt(S[j, GA] * S[j, GB])   # a tube can slip under the bulge of a sphere
        gap = d - Rg - R
        if gap > 11.0:
            continue
        f, lat = dx * hx + dy * hy, dy * hx - dx * hy
        if f < 0.0 or abs(lat) > Rg + R + 5.0:
            continue
        grip = 1.0 - smooth(max(gap, 0.0) / 11.0)
        side = -1.0 if lat > 0.0 else 1.0
        turn += side * grip * 0.12 * smooth((Rg + R + 5.0 - abs(lat)) / 12.0) * (f / (d + 1e-6))
        slow = max(slow, 0.7 * smooth(1.0 - gap / 5.0) * f / (d + 1e-6))
    return min(max(turn, -0.19), 0.19), slow, rest


@njit(cache=True, nogil=True)
def push_apart(S, state, P, cnt, box, n_tubes, i, dt):
    """Keep tip ``i`` out of its neighbours: the tip yields most, the obstacle a little."""
    last = cnt[i] - 1
    R = S[i, RT]
    give = ease(dt, 0.8)
    for j in range(n_tubes):
        if j == i or cnt[j] < 2 or S[j, LIFT] > 9.0:
            continue
        b = box[j]
        cx, cy, cz = P[i, last, PX], P[i, last, PY], P[i, last, PZ]
        if cx < b[0] - 12.0 or cx > b[2] + 12.0 or cy < b[1] - 12.0 or cy > b[3] + 12.0:
            continue
        best, bk = 1e9, -1
        for k in range(cnt[j]):
            dx = cx - P[j, k, PX] - P[j, k, PUX]
            dy = cy - P[j, k, PY] - P[j, k, PUY]
            dz = cz - P[j, k, PZ]
            d = dx * dx + dy * dy + dz * dz
            if d < best:
                best, bk = d, k
        if bk < 0:
            continue
        # distance to the wall between nodes, not to the nearest node
        dx = cx - P[j, bk, PX] - P[j, bk, PUX]
        dy = cy - P[j, bk, PY] - P[j, bk, PUY]
        k0, k1 = max(bk - 1, 0), min(bk + 1, cnt[j] - 1)
        tx, ty = P[j, k1, PX] - P[j, k0, PX], P[j, k1, PY] - P[j, k0, PY]
        n = math.sqrt(tx * tx + ty * ty) + 1e-9
        nx, ny = -ty / n, tx / n
        off = dx * nx + dy * ny
        if bk == cnt[j] - 1:
            off = math.sqrt(dx * dx + dy * dy) + 1e-9
            nx, ny = dx / off, dy / off
        dz = cz - P[j, bk, PZ]
        both = R + P[j, bk, PR]
        need = math.sqrt(max(both * both - dz * dz, 0.0))
        if abs(off) >= need or abs(off) > both + 2.0:
            continue
        sgn = 1.0 if off >= 0.0 else -1.0
        dep = need - abs(off)
        P[i, last, PX] += sgn * nx * 0.75 * dep * give
        P[i, last, PY] += sgn * ny * 0.75 * dep * give
        for k in range(max(bk - 14, 0), min(bk + 15, cnt[j])):
            q = (k - bk) * DS / 9.0
            w = math.exp(-q * q) * dep * 0.30 * dt
            P[j, k, PUX] -= sgn * nx * w
            P[j, k, PUY] -= sgn * ny * w
    for j in range(S.shape[0]):
        if j == i or S[j, LIFT] > 14.0:
            continue
        dx, dy = P[i, last, PX] - S[j, GX], P[i, last, PY] - S[j, GY]
        d = math.sqrt(dx * dx + dy * dy) + 1e-9
        dep = 0.78 * math.sqrt(S[j, GA] * S[j, GB]) + R - d
        if dep <= 0.0:
            continue
        loose = (state[j] == DORMANT or state[j] == BYSTANDER)
        mine = 0.45 if loose else 0.9
        P[i, last, PX] += dx / d * dep * mine * give
        P[i, last, PY] += dy / d * dep * mine * give
        if loose:
            S[j, GX] -= dx / d * dep * 0.5 * give
            S[j, GY] -= dy / d * dep * 0.5 * give
            S[j, GROT] += 0.02 * dep * give


@njit(cache=True, nogil=True)
def settle_grains(S, state, P, cnt, box, n_tubes, dt):
    """Loose grains never overlap each other or a tube that is already there."""
    n = S.shape[0]
    give = ease(dt, 1.5)
    for i in range(n):
        if S[i, LIFT] > 6.0 or S[i, ALPHA] < 0.2:
            continue
        li = state[i] == DORMANT or state[i] == BYSTANDER
        ri = math.sqrt(S[i, GA] * S[i, GB])
        for j in range(i + 1, n):
            if S[j, LIFT] > 6.0 or S[j, ALPHA] < 0.2:
                continue
            lj = state[j] == DORMANT or state[j] == BYSTANDER
            if not (li or lj):
                continue
            dx, dy = S[j, GX] - S[i, GX], S[j, GY] - S[i, GY]
            d = math.sqrt(dx * dx + dy * dy) + 1e-9
            dep = 0.97 * (ri + math.sqrt(S[j, GA] * S[j, GB])) - d
            if dep <= 0.0:
                continue
            wi = (0.5 if lj else 1.0) if li else 0.0
            S[i, GX] -= dx / d * dep * wi * give
            S[i, GY] -= dy / d * dep * wi * give
            S[j, GX] += dx / d * dep * (1.0 - wi) * give
            S[j, GY] += dy / d * dep * (1.0 - wi) * give


# ── one sub-step of the whole field ─────────────────────────────────────────

@njit(cache=True, nogil=True)
def advance(S, state, P, cnt, box, enc, emode, waves, kinks, plugs, nplug, pores,
            clouds, drug, prm, wall, sdf, W, H, rng, dt):
    """Advance grains and tubes by ``dt`` (<= SUBSTEP).

    ``drug``: relaxed (growth, oscillation, calcium, burst rate, clear zone, swelling,
    streaming) targets.  ``prm``: (osc amplitude, calcium phase lead, off-screen pad).
    ``sdf``: signed distance to the well wall and its outward normal for every tip.
    """
    n_tubes = P.shape[0]
    M = P.shape[1]
    settle_grains(S, state, P, cnt, box, n_tubes, dt)
    for i in range(S.shape[0]):
        s = S[i]
        s[SPIN] += dt * (0.012 + 0.030 * s[HYD]) * s[FILL] * (1.0 if state[i] != BYSTANDER else 0.0)
        if state[i] == BYSTANDER:
            continue
        if state[i] == DORMANT:
            if s[LIFT] > 0.0:
                s[LIFT] = max(0.0, s[LIFT] - dt * min(2.6, 0.10 + 0.11 * s[LIFT]))
                s[ALPHA] = 1.0 - smooth((s[LIFT] - 18.0) / 60.0)
                continue
            s[ALPHA] = 1.0
            s[HYD] += (s[HYD_END] - s[HYD]) * ease(dt, 14.0)
            s[DELAY] -= dt * max(0.05, min(drug[0], 1.0))
            if s[HEAD] == 0.0 and s[DELAY] < 16.0:      # calcium marks the pore well before the tube appears
                s[HEAD] = choose_pore(S, i, pores, P, cnt, n_tubes, W, H, wall) + 0.10 * gauss(rng)
            if s[DELAY] <= 0.0:
                germinate(S, state, P, cnt, i, s[HEAD])
            continue

        # ── slowly varying physiology ──
        k = ease(dt, 7.0)
        s[HYD] += (1.0 - s[HYD]) * k
        dead = state[i] == SENESCING
        s[STREAM] += ((0.0 if dead else drug[6]) - s[STREAM]) * k
        s[CLK] += dt * s[STREAM]
        s[FRONT] += (drug[4] - s[FRONT]) * ease(dt, 12.0)
        swell = max(drug[5], 0.75 * smooth(s[PRE] / 5.0))
        s[SWELL] += (swell - s[SWELL]) * ease(dt, 9.0)
        for q in range(nplug[i]):
            if plugs[i, q, 1] < 1.0:
                plugs[i, q, 1] = min(1.0, plugs[i, q, 1] + dt / 32.0)

        # elastic recovery of a wall that was pushed aside
        for q in range(1, cnt[i] - 1):
            p = P[i, q]
            if abs(p[PUX]) + abs(p[PUY]) > 1e-4:
                p[PUX] -= p[PUX] * dt / 14.0
                p[PUY] -= p[PUY] * dt / 14.0

        last = cnt[i] - 1
        if dead:
            s[TSEN] += dt
            s[RATE] = 0.0
            s[VAVG] += (0.0 - s[VAVG]) * k
            if s[BURST] > 0.5:
                s[CYTO] += (0.05 - s[CYTO]) * ease(dt, 9.0)
                s[FLASH] = 1.7 * math.exp(-s[TSEN] / 4.0) * smooth(s[TSEN] / 2.0)
                s[CAREST] += (0.05 - s[CAREST]) * ease(dt, 9.0)
                s[FILL] += (0.22 - s[FILL]) * ease(dt, 25.0)
            else:
                s[CYTO] += (0.55 - s[CYTO]) * ease(dt, 30.0)
                s[CAREST] += (0.12 - s[CAREST]) * ease(dt, 18.0)
            s[CA] += (0.0 - s[CA]) * ease(dt, 4.0)
            u = (s[TSEN] - s[HOLD]) / 50.0
            if u > 0.0:
                s[LIFT] = 80.0 * u * u
                s[ALPHA] = 1.0 - smooth((u - 0.15) / 0.85)
            continue

        # ── growth pulses ──
        a = math.exp(-dt / 20.0)
        s[JIT] = s[JIT] * a + math.sqrt(1.0 - a * a) * gauss(rng)
        s[THETA] += dt * 2.0 * math.pi / s[PERIOD] * max(0.3, 1.0 + 0.16 * s[JIT])
        amp = prm[0] * drug[1] * (0.35 + 0.65 * smooth(s[LEN] / 60.0))
        x, y = P[i, last, PX], P[i, last, PY]
        reach = smooth((s[LMAX] - s[LEN]) / 60.0 + 0.02)
        if wall[0] <= 0.0:
            out = max(-x, x - W, -y, y - H, 0.0)
            reach *= smooth((prm[2] - out) / 22.0)
        if s[PRE] > 0.0:
            s[PRE] += dt
            reach *= 1.0 - 0.9 * smooth(s[PRE] / 6.0)
        s[LIFE] += (reach - s[LIFE]) * ease(dt, 5.0)
        turn, slow, rest = feel(S, state, P, cnt, box, enc, emode, n_tubes, i, rng)
        s[GCON] += ((1.0 - slow) - s[GCON]) * ease(dt, 2.0)
        young = 0.40 + 0.60 * smooth(s[LEN] / 28.0)
        rate = s[BASE] * drug[0] * s[LIFE] * s[GCON] * young * max(0.0, 1.0 + amp * pulse(s[THETA]))
        s[RATE] = rate
        s[VAVG] += (rate - s[VAVG]) * ease(dt, 22.0)

        # tip calcium: pulses with the growth rate (phase set by ``ca_phase_lead``)
        beat = 0.5 + 0.5 * pulse(s[THETA] + prm[1] + math.atan(CA_TAU * 2.0 * math.pi / s[PERIOD]))
        osc = min(1.0, amp / 0.55)
        want = drug[2] * (0.25 + 0.75 * s[LIFE]) * ((1.0 - 0.72 * osc) + 1.15 * osc * beat)
        want *= 1.0 + 0.9 * smooth(s[PRE] / 5.0)
        s[CA] += (want - s[CA]) * ease(dt, CA_TAU)
        s[CAREST] += (1.0 - s[CAREST]) * ease(dt, 10.0)
        s[CYTO] += (1.0 - s[CYTO]) * ease(dt, 10.0)
        s[FILL] += ((1.0 - 0.72 * smooth(s[LEN] / 230.0)) - s[FILL]) * ease(dt, 20.0)

        # recovery from an arrest: growth resumes in a slightly different direction
        if drug[0] < 0.2:
            s[WASH] = 1.0
        elif s[WASH] > 0.5 and drug[0] > 0.45:
            s[WASH] = 0.0
            kinks[i, N_KINK - 1, 0] = s[LEN] + 7.0
            kinks[i, N_KINK - 1, 1] = (0.35 + 0.35 * rand(rng)) * (1.0 if rand(rng) < 0.5 else -1.0)

        # ── extension: lay down wall behind the dome ──
        neck = 0.62 + 0.38 * smooth(s[LEN] / 11.0)
        r_want = s[R0] * neck * (1.0 + 0.045 * amp * pulse(s[THETA] - 0.8)) * (1.0 + 0.42 * s[SWELL])
        s[RT] += (r_want - s[RT]) * ease(dt, 5.0)
        todo = rate * dt
        while todo > 0.0:
            ds = min(todo, 0.6)
            todo -= ds
            kap = s[KBIAS]
            for m in range(N_WAVE):
                kap += waves[i, m, 0] * math.sin(2.0 * math.pi * s[LEN] / waves[i, m, 1] + waves[i, m, 2])
            for m in range(N_KINK):
                q = (s[LEN] - kinks[i, m, 0]) / 5.0
                if abs(q) < 4.0:
                    kap += kinks[i, m, 1] * math.exp(-0.5 * q * q) / 12.53
            kap = kap * (1.0 - min(abs(turn) / 0.12, 1.0)) + turn
            h = s[HEAD]
            if wall[0] <= 0.0 and s[HOME] > 0.0:
                # many tubes curve away from the thinning edge of the drop
                ex = smooth((60.0 - x) / 60.0) - smooth((x - W + 60.0) / 60.0)
                ey = smooth((60.0 - y) / 60.0) - smooth((y - H + 60.0) / 60.0)
                if math.cos(h) * ex + math.sin(h) * ey < 0.5:
                    kap += s[HOME] * (math.cos(h) * ey - math.sin(h) * ex)
            elif wall[0] > 0.0 and sdf[i, 0] > -42.0:
                nx, ny = sdf[i, 1], sdf[i, 2]
                facing = math.cos(h) * nx + math.sin(h) * ny
                if facing > -0.12:
                    cr = math.cos(h) * ny - math.sin(h) * nx
                    prox = smooth((sdf[i, 0] + 42.0) / 26.0)
                    kap = kap * (1.0 - prox) - (1.0 if cr >= 0.0 else -1.0) * 0.14 * prox * (facing + 0.12) / 0.6
            s[HEAD] = h + kap * ds
            s[LEN] += ds
            hx, hy = math.cos(s[HEAD]), math.sin(s[HEAD])
            x += hx * ds
            y += hy * ds
            s[TZ] += (rest - s[TZ]) * ease(ds, 4.5)
            P[i, last, PX], P[i, last, PY], P[i, last, PZ], P[i, last, PR] = x, y, s[TZ], s[RT]
            if s[LEN] - (last - 1) * DS >= DS and last < M - 1:
                # the wall behind the dome is now finished; start a new node at the tip
                f = DS / (s[LEN] - (last - 1) * DS)
                for c in range(4):
                    P[i, last, c] = P[i, last - 1, c] + f * (P[i, last, c] - P[i, last - 1, c])
                last += 1
                cnt[i] = last + 1
                P[i, last, PX], P[i, last, PY], P[i, last, PZ], P[i, last, PR] = x, y, s[TZ], s[RT]
                P[i, last, PUX] = P[i, last, PUY] = 0.0
        P[i, last, PR] = s[RT]
        push_apart(S, state, P, cnt, box, n_tubes, i, dt)
        # the wall of the last few micrometres is still soft: it swells and smooths out
        soft = ease(dt, 6.0)
        for q in range(max(1, last - 9), last):
            want_r = s[R0] * neck + (s[RT] - s[R0] * neck) * (1.0 - smooth((last - q - 1.0) / 8.0))
            if want_r > P[i, q, PR]:
                P[i, q, PR] += (want_r - P[i, q, PR]) * soft
            if q >= last - 3:
                for c in range(2):
                    P[i, q, c] += 0.25 * soft * (P[i, q - 1, c] + P[i, q + 1, c] - 2.0 * P[i, q, c])

        # growing box around the tube, used to skip far neighbours
        x, y = P[i, last, PX], P[i, last, PY]
        box[i, 0], box[i, 1] = min(box[i, 0], x), min(box[i, 1], y)
        box[i, 2], box[i, 3] = max(box[i, 2], x), max(box[i, 3], y)

        # male germ unit: leaves the grain late, then keeps its distance to the tip
        L = s[LEN] + s[RT]
        hold = 36.0 + 5.0 * math.sin(0.021 * s[CLK] + s[PERIOD])
        s[XVN] += (min(hold, L + 12.0) - s[XVN]) * ease(dt, 10.0) if L > 30.0 else L + 12.0 - s[XVN]

        if s[LEN] > s[PLUGAT] + 62.0 and nplug[i] < N_PLUG:
            plugs[i, nplug[i], 0], plugs[i, nplug[i], 1] = s[PLUGAT], 0.0
            nplug[i] += 1
            s[PLUGAT] += 62.0 + 58.0 * rand(rng)

        # ── end of life: the thin tip wall fails, or the reserves are used up ──
        if s[LEN] > 60.0:
            s[HAZ] += drug[3] * dt * smooth((s[LEN] - 60.0) / 60.0)
        spent = s[LIFE] < 0.03 and s[LEN] > 40.0
        if s[PRE] <= 0.0 and (s[HAZ] > s[HTHR] or (spent and s[LEN] > s[LMAX] - 12.0 and s[FRAIL] > 0.5)):
            s[PRE] = 1e-6
        if s[PRE] > 7.0:
            state[i], s[TSEN], s[BURST] = SENESCING, 0.0, 1.0
            spill(S, P, cnt, clouds, i, rng)
        elif spent and s[PRE] <= 0.0:
            state[i], s[TSEN], s[BURST] = SENESCING, 0.0, 0.0


@njit(cache=True, nogil=True)
def spill(S, P, cnt, clouds, i, rng):
    """Queue the puffs of cytosol that leave a failing tip within a few steps."""
    last = cnt[i] - 1
    hx, hy = math.cos(S[i, HEAD]), math.sin(S[i, HEAD])
    x, y = P[i, last, PX] + hx * S[i, RT] * 0.7, P[i, last, PY] + hy * S[i, RT] * 0.7
    left = 14
    lean = 0.5 * (rand(rng) - 0.5)
    for c in range(clouds.shape[0]):
        if left == 0:
            break
        if clouds[c, CAMP] > 0.004 or clouds[c, CWAIT] > 0.0:
            continue
        left -= 1
        ang = S[i, HEAD] + lean + 0.42 * gauss(rng)
        v = 9.5 * (0.45 + 0.75 * rand(rng))
        clouds[c, CX], clouds[c, CY] = x, y
        clouds[c, CVX], clouds[c, CVY] = v * math.cos(ang), v * math.sin(ang)
        clouds[c, CSIG], clouds[c, CAMP] = 2.4, 0.0
        clouds[c, CGLOW] = 1.0
        clouds[c, CWAIT] = 0.05 + 6.0 * (left / 14.0) ** 1.4
        clouds[c, CGROW] = 7.0 + 9.0 * rand(rng)


# ── organelles ──────────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def stream(S, state, P, cnt, plugs, nplug, O, F, rng, dt):
    """Reverse-fountain streaming, trapping behind plugs, and expulsion on bursting."""
    n_tubes, K = O.shape[0], O.shape[1]
    kv, kr = ease(dt, 1.4), ease(dt, 2.6)
    af = math.exp(-dt / 6.0)
    bf = math.sqrt(1.0 - af * af)
    nf = 0
    crumb = np.zeros(12, np.float32)
    for i in range(n_tubes):
        if state[i] != GROWING and state[i] != SENESCING:
            continue
        s = S[i]
        L = s[LEN] + s[RT]
        # the youngest plug that is more than a thin ring marks the end of the living part
        x_plug = 1e9
        sealed = False
        for m in range(nplug[i] - 1, -1, -1):
            if plugs[i, m, 1] >= 0.2:
                x_plug = L - plugs[i, m, 0]
                sealed = plugs[i, m, 1] > 0.6
                break
        live = min(L, x_plug)
        dead = state[i] == SENESCING
        jet = 0.0
        if dead and s[BURST] > 0.5:
            jet = 9.0 * math.exp(-s[TSEN] / 5.0) * smooth(s[TSEN] / 0.6)
        for k in range(K):
            o = O[i, k]
            if o[ODIR] > 1.5:                       # already expelled
                continue
            o[OFL] = o[OFL] * af + bf * gauss(rng)
            if o[ODIR] == 0.0:                      # left behind a plug: fades away
                o[OALPHA] -= o[OALPHA] * ease(dt, 110.0)
                want = 0.10 * o[OFL]
                if o[OALPHA] < 0.03 and not dead:
                    o[OX] = o[OFRONT] + rand(rng) * max(live - o[OFRONT] - 4.0, 1.0)
                    o[ODIR] = 1.0 if rand(rng) < 0.5 else -1.0
                    o[OALPHA] = 0.0
            else:
                on = smooth((live * ORG_PER_UM - k) / 9.0 + 0.5)
                o[OALPHA] += (on - o[OALPHA]) * ease(dt, 8.0)
                lim = 1.0 + o[OFRONT] * s[FRONT]
                if o[ODIR] > 0.0 and o[OX] < lim:
                    o[ODIR] = -1.0
                elif o[ODIR] < 0.0 and o[OX] > min(o[OREAR], live + 5.0 if x_plug > 1e8 else live - 4.0):
                    o[ODIR] = 1.0
                if sealed and o[OX] > x_plug + 2.0:
                    o[ODIR] = 0.0
                pace = o[OSPD] * (1.0 + 0.45 * o[OFL])
                if o[ODIR] > 0.0:
                    want = s[VAVG] + 1.35 * s[STREAM] * pace
                else:
                    want = -0.85 * s[STREAM] * pace
                want += (1.0 - min(s[STREAM], 1.0)) * 0.10 * o[OFL]
                r_to = (0.62 + 0.30 * ((k * 0.618034) % 1.0)) if o[ODIR] > 0.0 else 0.42 * ((k * 0.754878) % 1.0)
                o[ORAD] += (r_to - o[ORAD]) * kr * max(s[STREAM], 0.02)
            if jet > 0.0 and o[OX] < x_plug:
                want = jet * math.exp(-o[OX] / 70.0) * (0.6 + 0.8 * o[OSPD])
            o[OV] += (want - o[OV]) * kv
            o[OX] += (s[RATE] - o[OV]) * dt
            o[OPHI] += dt * (0.05 * s[STREAM] * (1.0 if k & 1 else -0.6) + 0.035 * o[OFL])
            low = 0.6 + 0.5 * o[OSIZE]
            if o[OX] < low:
                if jet > 0.4:
                    nf = expel(S, P, cnt, F, i, o, nf, rng, jet)
                else:
                    o[OX] = low
            elif not dead and o[ODIR] != 0.0 and o[OX] > L + 14.0:
                o[OX] = L + 14.0
        if jet > 0.4:                               # vesicles and mitochondria too small to be tracked
            for _ in range(int(3.6 * jet * dt + rand(rng))):
                crumb[OSIZE] = 0.24 + 0.34 * rand(rng) ** 2
                crumb[OALPHA], crumb[ORAD], crumb[OPHI] = 1.0, rand(rng), 6.283 * rand(rng)
                nf = expel(S, P, cnt, F, i, crumb, nf, rng, jet)


@njit(cache=True, nogil=True)
def expel(S, P, cnt, F, i, o, start, rng, jet):
    """Hand an organelle over to the medium, at the place where it left the tip."""
    last = cnt[i] - 1
    h = S[i, HEAD]
    o[ODIR] = 2.0
    for q in range(start, F.shape[0]):
        if F[q, FALPHA] < 0.02 and F[q, FTAU] > 0.0:
            f = F[q]
            lat = 0.35 * S[i, RT] * o[ORAD] * math.cos(o[OPHI])
            f[FX] = P[i, last, PX] + math.cos(h) * S[i, RT] - math.sin(h) * lat
            f[FY] = P[i, last, PY] + math.sin(h) * S[i, RT] + math.cos(h) * lat
            f[FZ] = P[i, last, PZ] - MID_PLANE + 0.8 * gauss(rng)
            ang = h + 0.42 * gauss(rng)
            v = (0.35 + 1.75 * rand(rng)) * jet
            f[FVX], f[FVY] = v * math.cos(ang), v * math.sin(ang)
            f[FBX] = f[FBY] = 0.0
            f[FSIZE], f[FAMP] = o[OSIZE], 0.055 * o[OSIZE] + 0.012
            f[FALPHA], f[FTAU], f[FDIFF] = o[OALPHA], 70.0 + 60.0 * rand(rng), 0.16 / (0.5 + o[OSIZE])
            return q + 1
    return F.shape[0]


@njit(cache=True, nogil=True)
def drift(F, clouds, rng, dt):
    """Particles and cytosol in the medium: a jet that comes to rest, then diffusion."""
    stop = math.exp(-dt / 2.2)
    path = 2.2 * (1.0 - stop)
    ab = math.exp(-dt / 2.5)
    bb = math.sqrt(1.0 - ab * ab)
    for q in range(F.shape[0]):
        f = F[q]
        if f[FALPHA] < 1e-3:
            continue
        # Brownian velocity with a short memory, so that the path is smooth at any frame rate
        f[FBX] = f[FBX] * ab + bb * f[FDIFF] * gauss(rng)
        f[FBY] = f[FBY] * ab + bb * f[FDIFF] * gauss(rng)
        f[FX] += f[FVX] * path + f[FBX] * dt
        f[FY] += f[FVY] * path + f[FBY] * dt
        f[FVX] *= stop
        f[FVY] *= stop
        if f[FTAU] > 0.0:
            f[FALPHA] -= f[FALPHA] * ease(dt, f[FTAU])
    for q in range(clouds.shape[0]):
        c = clouds[q]
        if c[CWAIT] > 0.0:
            c[CWAIT] -= dt
            if c[CWAIT] <= 0.0:
                c[CWAIT], c[CAMP] = 0.0, 0.01
            continue
        if c[CAMP] <= 0.004:
            c[CAMP] = 0.0
            continue
        c[CX] += c[CVX] * path
        c[CY] += c[CVY] * path
        c[CVX] *= stop
        c[CVY] *= stop
        c[CSIG] += (c[CGROW] - c[CSIG]) * ease(dt, 7.0) + 0.02 * dt
        c[CGLOW] -= c[CGLOW] * ease(dt, 16.0)
        fill = 1.0 if c[CSIG] < 0.55 * c[CGROW] else 0.0
        c[CAMP] += (0.16 - c[CAMP]) * ease(dt, 1.8) if fill > 0.0 else -c[CAMP] * ease(dt, 34.0)
