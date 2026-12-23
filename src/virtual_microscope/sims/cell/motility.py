"""Crawling mechanics and Rac signalling of adherent cells on glass.

Nothing here is a drawn shape.  Every cell is a small set of coupled fields on its own
patch of the world grid (1 grid point = 1 world px), and outline, polarity, tails and
the answer to light come out of their interplay:

* **Outline** - a phase field ``phi`` (1 inside, 0 outside).  Its ``phi = 0.5`` contour
  moves with a normal velocity set by local pushing and pulling, and by line tension.
* **Rac** - ``rac`` follows the wave-pinning scheme (Mori, Jilkine & Edelstein-Keshet
  2008): active Rac amplifies itself and spreads slowly, inactive Rac is shared by the
  whole cell and limited in amount.  One region therefore wins and becomes the front.
  Light activates Rac where it falls, which draws on the shared pool: the lit edge
  protrudes *and everything else retracts*, as with PA-Rac1 (Wu et al. 2009).
* **Refractoriness** - ``lam`` trails ``rac`` and damps it, so fronts advance in pulses,
  stall, and hand over to a neighbouring stretch of edge.  It also records where the
  cell is a thin lamella rather than a thick body.
* **Adhesions** - points on the glass.  They form behind an advancing edge, never move,
  and hold the edge where it is pulled back over them.  Between them the edge sags into
  concave arcs; a tail that hangs on one of them stretches, lets go and recoils.
* **Contact** - a cell feels its neighbours' ``phi``.  Rac dies down where edges touch
  (contact inhibition of locomotion) and bodies push each other back.

Distances are world px, times are (compressed) seconds: one second here stands for about
two minutes in the dish.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# ── numerics ──────────────────────────────────────────────────────────
MAX_DT = 1.0 / 15.0     # s: longer steps are split
KSTEEP = 1.25           # 1/px: steepness of the outline profile
GAMMA = 2.4             # px^2/s: how fast that profile is restored
VMAX = 8.5              # px/s: fastest edge (a recoiling tail)

# ── Rac ───────────────────────────────────────────────────────────────
RAC_RATE = 1.15         # /s
RAC_DIFF = 3.0          # px^2/s
RAC_BASAL = 0.060
RAC_LIGHT = 0.95        # activation by full light
RAC_DAMP = 0.40         # strength of the slow negative feedback
RAC_CONTACT = 6.5       # /s: loss where a neighbour is touched
LAM_TAU = 7.0           # s
POLAR_GAIN = 0.55       # how much the internal compass (microtubules, Golgi) favours the front
POLAR_TAU = 9.0         # s: memory of that compass
LIGHT_PUSH = 2.40       # extra protrusion speed in full light
LIGHT_WINS = 0.55       # a lit front draws the Rac activators away from the dark parts of the edge
REAR_PULL = 0.55        # px/s: a polarised cell contracts at its back (Rho opposes Rac) ...
REAR_LIT = 5.0          # ... this much more when its front is lit ...
REAR_FREE = 0.60        # /s: ... and then it also lets go of its dark adhesions
PUSH_HALF = 0.85        # Rac level of half-maximal protrusion

# ── edge ──────────────────────────────────────────────────────────────
TENSION = 2.1           # px^2/s: line tension
CORTEX = 0.10           # px/s: steady inward pull of the cortex
AREA_PULL = 15.0        # px/s per relative excess of spread area
REACH_PULL = 0.12       # /s: elastic pull on parts far from the nucleus
SQUEEZE = 0.16          # /s: spindle-shaped cells resist getting broad
GRIP = 45.0             # friction of an edge that hangs on an adhesion
GRIP_R = 2.3            # px of edge held by one adhesion
WOBBLE = 0.34           # px/s: cortical fluctuations of a rounded cell
CUSHION = 5.0           # px/s: the outline cannot be pulled across the nucleus
CUSHION_W = 2.6         # px of cytoplasm around it
CONTACT_STICK = 0.9     # px/s: edges that nearly touch zip up (cadherins), except at the back of a cell
CONTACT_PUSH = 11.0     # px/s per unit overlap
CONTACT_FEEL = 0.34     # overlap of the soft outlines at which a neighbour is noticed
CONTACT_FREE = 0.66     # ... and at which it pushes back

# ── adhesions ─────────────────────────────────────────────────────────
N_FA = 40
N_SF = 26
FA_RATE = 6.5           # /s: nucleation attempts per cell
FA_SPACE = 5.2          # px
FA_ON, FA_OFF = 1.6, 0.55           # s: maturation and release
FA_LOAD = 0.030         # /s per squared pull: stretched adhesions let go

# per-cell constants
(P_AREA, P_RHO, P_PUSH, P_GRIP, P_SPINDLE, P_LIGHT, P_NOISE, P_POLAR, P_LAG, P_KEEP, P_WIDTH, P_TAIL,
 P_VEER) = range(13)
N_PAR = 13

# per-cell state
(S_AREA, S_RAC, S_CX, S_CY, S_NX, S_NY, S_AXIS, S_ELONG, S_MXX, S_MXY, S_MYY,
 S_FX, S_FY, S_ROUND, S_AREAF, S_VIGOUR, S_PHASE, S_LIT, S_FURROW, S_DIVAX,
 S_VX, S_VY, S_BX, S_BY, S_GHOST, S_PX, S_PY, S_TOUCH, S_NR, S_ORPHAN,
 S_EX, S_EY, S_EHILL, S_RESP, S_LX, S_LY,
 S_TX, S_TY) = range(38)        # S_TX, S_TY: shift of the granule pattern against the nucleus
N_ST = 38

# adhesion columns
(F_X, F_Y, F_S, F_ON, F_AGE, F_LOAD, F_OUT) = range(7)
N_F = 7
# stress fibre columns
(B_I, B_J, B_S, B_ON, B_W, B_BEND) = range(6)
N_B = 6
# blebs: x, y (world), strength
N_BLEB = 5


@njit(cache=True, nogil=True, inline="always")
def rand(state, i):
    """Uniform deviate of cell ``i``'s own xorshift stream (same result on any thread)."""
    s = state[i]
    s ^= s >> np.uint64(12)
    s ^= s << np.uint64(25)
    s ^= s >> np.uint64(27)
    state[i] = s
    return ((s * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, nogil=True, inline="always")
def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True)
def _flood(phi, i, x0, x1, y0, y1, nx, ny, conn):
    """Mark what still hangs together with the nucleus (two-way sweeps until stable)."""
    conn[y0 - 1:y1 + 1, x0 - 1:x1 + 1] = 0
    for y in range(max(y0, int(ny) - 2), min(y1, int(ny) + 3)):
        for x in range(max(x0, int(nx) - 2), min(x1, int(nx) + 3)):
            conn[y, x] = 1
    for _ in range(12):
        changed = False
        for y in range(y0, y1):
            for x in range(x0, x1):
                if conn[y, x] == 0 and phi[i, y, x] > 0.12 and (conn[y - 1, x] or conn[y, x - 1]):
                    conn[y, x] = 1
                    changed = True
        for y in range(y1 - 1, y0 - 1, -1):
            for x in range(x1 - 1, x0 - 1, -1):
                if conn[y, x] == 0 and phi[i, y, x] > 0.12 and (conn[y + 1, x] or conn[y, x + 1]):
                    conn[y, x] = 1
                    changed = True
        if not changed:
            break


@njit(cache=True, nogil=True)
def find_orphans(phi, box, org, st, alive):
    """Flag cells of which a visible piece has lost its connection to the nucleus."""
    P = phi.shape[1]
    conn = np.zeros((P, P), np.uint8)
    for i in range(phi.shape[0]):
        if not alive[i]:
            continue
        x0, x1 = max(1, box[i, 0]), min(P - 1, box[i, 1])
        y0, y1 = max(1, box[i, 2]), min(P - 1, box[i, 3])
        _flood(phi, i, x0, x1, y0, y1, st[i, S_NX] - org[i, 0], st[i, S_NY] - org[i, 1], conn)
        lost = 0.0
        for y in range(y0, y1):
            for x in range(x0, x1):
                if conn[y, x] == 0 and phi[i, y, x] > 0.3:
                    lost += 1.0
        st[i, S_ORPHAN] = lost


@njit(cache=True, nogil=True)
def add_occupancy(occ, phi, box, org, weight, alive):
    """Sum of all outlines on the periodic world grid."""
    H, W = occ.shape
    occ[:] = 0.0
    for i in range(phi.shape[0]):
        if not alive[i] or weight[i] <= 0.0:
            continue
        w = np.float32(weight[i])
        x0, x1, y0, y1 = box[i]
        for y in range(y0, y1):
            wy = (y + org[i, 1]) % H
            wx = (x0 + org[i, 0]) % W
            for x in range(x0, x1):
                occ[wy, wx] += w * phi[i, y, x]
                wx += 1
                if wx == W:
                    wx = 0


@njit(cache=True, nogil=True)
def _glow(li, x, y, lx, ly, lit, narrow):
    """Photo-activation felt at ``(x, y)`` (from the cell's centre).  The activated Rac does not stay
    under the spot ``li``: it reaches the edge on the lit side, in a sector that is wide or narrow."""
    if lit <= 0.0:
        return li
    r = math.sqrt(x * x + y * y) + 1e-6
    c = (x * lx + y * ly) / r
    return max(li, 0.85 * lit * _ease((c - narrow) / 0.45) * _ease((r - 6.0) / 12.0))


@njit(cache=True, nogil=True)
def _advance(i, phi, rac, lam, box, org, st, par, fa, bleb, occ, wall, light, tiles,
             rng, h, pn, rn, ln, grip, conn):
    """One substep of one cell: outline, Rac and lamella fields, then adhesions."""
    P = phi.shape[1]
    H, W = occ.shape
    T = tiles.shape[1]
    x0, x1, y0, y1 = box[i]
    x0, x1 = max(1, x0 - 2), min(P - 1, x1 + 2)
    y0, y1 = max(1, y0 - 2), min(P - 1, y1 + 2)
    ox, oy = org[i, 0], org[i, 1]

    area = max(st[i, S_AREA], 1.0)
    rnd = st[i, S_ROUND]
    target = par[i, P_AREA] * st[i, S_AREAF]
    excess = area / target - 1.0
    pull0 = CORTEX + AREA_PULL * max(excess, 0.0)
    fill = max(-excess, 0.0)
    slack = min(max(1.0 - excess / 0.30, 0.0), 1.0)
    tension = TENSION * (1.0 + 1.6 * rnd)
    rho = par[i, P_RHO] * st[i, S_VIGOUR] * (1.0 - rnd) + 0.35 * rnd
    pool = max(rho - st[i, S_RAC] / area, 0.0)
    push = par[i, P_PUSH]
    # how far the cell has woken up to the light: some answer at once, some take their time
    resp = st[i, S_RESP]
    lit_gain = RAC_LIGHT * max(par[i, P_LIGHT], 1.0) * (1.0 - rnd) * resp
    spread = min(RAC_DIFF * par[i, P_WIDTH], 0.23 / max(h, 1e-6))       # explicit scheme: stable below 1/4
    nx, ny = st[i, S_NX] - ox, st[i, S_NY] - oy
    cx, cy = st[i, S_CX] - ox, st[i, S_CY] - oy
    ax, ay = math.cos(st[i, S_AXIS]), math.sin(st[i, S_AXIS])
    reach = 1.75 * math.sqrt(target / math.pi)
    spindle = par[i, P_SPINDLE] * (1.0 - rnd)
    wide = math.sqrt(target / math.pi) * (1.0 - 0.52 * spindle)
    lit = resp
    # direction of the light, shorter than 1 if it hits the middle; each cell veers off a little
    cv, sv = math.cos(par[i, P_VEER]), math.sin(par[i, P_VEER])
    lx, ly = cv * st[i, S_LX] - sv * st[i, S_LY], sv * st[i, S_LX] + cv * st[i, S_LY]
    narrow = 0.85 - 1.05 * (par[i, P_WIDTH] - 0.35)
    fur = st[i, S_FURROW]
    nr = st[i, S_NR]
    orphans = st[i, S_ORPHAN] > 0.0
    if orphans:
        _flood(phi, i, x0, x1, y0, y1, nx, ny, conn)
    dx_, dy_ = math.cos(st[i, S_DIVAX]), math.sin(st[i, S_DIVAX])
    c1, c2 = math.cos(st[i, S_PHASE]), math.sin(st[i, S_PHASE])
    namp = par[i, P_NOISE]
    sh = i * 37
    half = math.sqrt(area / math.pi)
    px_, py_ = st[i, S_PX] * POLAR_GAIN * par[i, P_POLAR] / half, st[i, S_PY] * POLAR_GAIN * par[i, P_POLAR] / half
    back_x, back_y = -st[i, S_PX] / half, -st[i, S_PY] / half
    rear = REAR_PULL * (1.0 + REAR_LIT * lit) * (1.0 - rnd) * par[i, P_PUSH] / 2.5 * par[i, P_TAIL]
    # standing waves of the cortex, each with its own slow beat
    w2, w3, w5 = math.cos(1.3 * st[i, S_PHASE] + sh), math.cos(1.9 * st[i, S_PHASE] + 2.0 * sh), math.cos(2.9 * st[i, S_PHASE] + 3.0 * sh)
    vcap = min(VMAX, 0.62 / max(h, 1e-6))
    ks2 = KSTEEP * KSTEEP

    # grip of the adhesions on the edge
    for y in range(y0 - 1, y1 + 1):
        for x in range(x0 - 1, x1 + 1):
            grip[y, x] = 0.0
    rg = int(math.ceil(2.6 * GRIP_R))
    for k in range(N_FA):
        s = fa[i, k, F_S]
        if s <= 0.0:
            continue
        fx, fy = fa[i, k, F_X] - ox, fa[i, k, F_Y] - oy
        ix, iy = int(round(fx)), int(round(fy))
        for y in range(max(y0, iy - rg), min(y1, iy + rg + 1)):
            for x in range(max(x0, ix - rg), min(x1, ix + rg + 1)):
                d2 = (x - fx) ** 2 + (y - fy) ** 2
                grip[y, x] += s * math.exp(-0.5 * d2 / (GRIP_R * GRIP_R))

    bx0, bx1, by0, by1 = P, 0, P, 0
    A = R = SX = SY = 0.0
    BM = BX = BY = 0.0
    RX = RY = 0.0
    lit_sum = LX = LY = touch = 0.0
    seed_w = 0.0
    seed_x = seed_y = -1
    seed_h = 0.0
    for y in range(y0, y1):
        wy = (y + oy) % H
        for x in range(x0, x1):
            p = phi[i, y, x]
            w, e = phi[i, y, x - 1], phi[i, y, x + 1]
            n, s = phi[i, y - 1, x], phi[i, y + 1, x]
            if p < 2e-4 and w < 2e-4 and e < 2e-4 and n < 2e-4 and s < 2e-4:
                pn[y, x] = 0.0
                rn[y, x] = 0.0
                ln[y, x] = 0.0
                continue
            wx = (x + ox) % W
            # a cell that has come off the glass (ghost) neither feels nor pushes its neighbours
            other = max(occ[wy, wx] - p * (1.0 - st[i, S_GHOST]), 0.0) * (1.0 - st[i, S_GHOST]) + wall[wy, wx]
            a = rac[i, y, x]
            lm = lam[i, y, x]
            hill = a * a / (a * a + PUSH_HALF * PUSH_HALF)

            # ---- outline ----
            q = p * (1.0 - p)
            if p > 0.9995 and w > 0.9995 and e > 0.9995 and n > 0.9995 and s > 0.9995:
                pnew = min(p + h * 2.0 * (1.0 - p), 1.0)
            else:
                nw, ne = phi[i, y - 1, x - 1], phi[i, y - 1, x + 1]
                sw, se = phi[i, y + 1, x - 1], phi[i, y + 1, x + 1]
                lap = (4.0 * (w + e + n + s) + nw + ne + sw + se - 20.0 * p) / 6.0
                gx, gy = 0.5 * (e - w), 0.5 * (s - n)
                g2 = gx * gx + gy * gy
                tang = 0.0
                if g2 > 1e-7:
                    pxx, pyy = e - 2.0 * p + w, s - 2.0 * p + n
                    pxy = 0.25 * (se - sw - ne + nw)
                    tang = pxx + pyy - (gx * gx * pxx + 2.0 * gx * gy * pxy + gy * gy * pyy) / g2
                v = 0.0
                if q > 1e-3:
                    rx, ry = x - nx, y - ny
                    far = math.sqrt(rx * rx + ry * ry)
                    pull = pull0 + REACH_PULL * max(far - reach, 0.0)
                    if spindle > 0.0:
                        side = abs(-(x - cx) * ay + (y - cy) * ax)
                        pull += SQUEEZE * spindle * max(side - wide, 0.0)
                    li = _glow(light[wy, wx], x - cx, y - cy, lx, ly, lit, narrow)
                    back = max(rx * back_x + ry * back_y, -lit * (rx * lx + ry * ly) / half)
                    back = min(max(back, 0.0), 1.2)
                    pull += rear * (1.0 - li) * back
                    pull *= (1.0 - 0.72 * hill) / (1.0 + GRIP * (1.0 - rnd) * grip[y, x])
                    v = push * (1.0 + LIGHT_PUSH * li * lit) * hill * slack - pull
                    v += 0.9 * fill * (0.35 + hill * (1.0 + 4.0 * lit * li))    # spare membrane goes to the front
                    if rnd > 0.0:
                        v += rnd * 5.0 * (target / area - 1.0)
                        ang = math.atan2(y - cy, x - cx)
                        v += rnd * WOBBLE * (0.6 * w2 * math.cos(2.0 * ang + sh) + 1.0 * w3 * math.cos(3.0 * ang + 1.7 * sh)
                                             + 1.5 * w5 * math.cos(5.0 * ang + 2.9 * sh))
                    if far < nr + 2.0 * CUSHION_W and fur == 0.0:
                        v += CUSHION * (1.0 - _ease((far - nr) / (2.0 * CUSHION_W)))
                    v -= CONTACT_PUSH * max(other - CONTACT_FREE, 0.0)
                    if other > 0.01:
                        v += CONTACT_STICK * (1.0 - rnd) * max(1.0 - 2.5 * back, 0.0) * min(other / 0.05, 1.0) * max(1.0 - other / 0.6, 0.0)
                    if fur > 0.0:
                        u = (x - cx) * dx_ + (y - cy) * dy_
                        v += fur * (1.5 * min(abs(u) / 10.0, 1.0) - 4.6 * math.exp(-0.5 * (u / 3.2) ** 2))
                    for k in range(N_BLEB):
                        if bleb[i, k, 2] != 0.0:
                            d2 = (x + ox - bleb[i, k, 0]) ** 2 + (y + oy - bleb[i, k, 1]) ** 2
                            if d2 < 60.0:
                                v += bleb[i, k, 2] * math.exp(-0.5 * d2 / 5.0)
                    if orphans and conn[y, x] == 0:
                        v = -3.5        # a pinched-off fragment dies back, light or not
                    v = min(max(v, -vcap), vcap)
                    # the patch is finite: nothing may grow out of it
                    m = min(min(x, P - 1 - x), min(y, P - 1 - y))
                    if m < 8:
                        v -= 0.8 * (8 - m)
                dphi = GAMMA * (lap - ks2 * q * (1.0 - 2.0 * p)) - (GAMMA - tension) * tang + v * KSTEEP * q
                pnew = p + h * dphi
                pnew = min(max(pnew, 0.0), 1.0)
                if pnew < 1e-4:
                    pnew = 0.0
            pn[y, x] = pnew

            # ---- Rac and lamella ----
            if p > 0.6:
                lapr = 0.0
                lapl = 0.0
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    if phi[i, y + dy, x + dx] > 0.05:
                        lapr += rac[i, y + dy, x + dx] - a
                        lapl += lam[i, y + dy, x + dx] - lm
                noise = c1 * tiles[0, (y + oy + sh) % T, (x + ox) % T] + c2 * tiles[1, (y + oy) % T, (x + ox + sh) % T]
                spot = light[wy, wx]
                li = _glow(spot, x - cx, y - cy, lx, ly, lit, narrow)
                compass = 1.0 + min(max((x - cx) * px_ + (y - cy) * py_, -0.7), 0.7)
                src = RAC_BASAL * (1.0 + namp * noise) + compass * a * a / (1.0 + a * a) * (1.0 - LIGHT_WINS * resp * (1.0 - li)) \
                    + lit_gain * li * max(1.0 + 1.1 * namp * noise, 0.0)        # lobes, not one even arc
                src *= pool / (1.0 + RAC_DAMP * lm * (1.0 - 0.7 * li))
                rnew = a + h * (spread * lapr + RAC_RATE * (max(src, 0.0) - a)
                                - RAC_CONTACT * max(other - CONTACT_FEEL, 0.0) * a)
                lnew = lm + h * ((a - lm) / LAM_TAU + 0.8 * lapl)
                rnew = max(rnew, 0.0)
                lit_sum += spot * p
                LX += spot * p * (x - cx)
                LY += spot * p * (y - cy)
            else:
                # the soft rim outside the cortex simply mirrors the edge next to it
                sw_, sr, sl = p * p + 1e-6, a * (p * p + 1e-6), lm * (p * p + 1e-6)
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    pp = phi[i, y + dy, x + dx]
                    ww = 3.0 * pp * pp
                    sw_ += ww
                    sr += ww * rac[i, y + dy, x + dx]
                    sl += ww * lam[i, y + dy, x + dx]
                if h > 0.0:
                    rnew, lnew = sr / sw_, sl / sw_
                else:
                    rnew, lnew = a, lm
            rn[y, x] = rnew
            ln[y, x] = lnew

            if pnew > 0.0:
                if x < bx0: bx0 = x
                if x > bx1: bx1 = x
                if y < by0: by0 = y
                if y > by1: by1 = y
                A += pnew
                R += pnew * rnew
                SX += pnew * x
                SY += pnew * y
                b = pnew / (1.0 + 2.2 * lnew * lnew)      # thick part of the cell
                BM += b
                BX += b * x
                BY += b * y
                RX += pnew * rnew * x
                RY += pnew * rnew * y
                if q > 0.03:
                    touch += min(other, 1.0)
                if 0.72 < pnew < 0.985:
                    ww = hill + 0.05
                    seed_w += ww
                    if rand(rng, i) * seed_w < ww:
                        seed_x, seed_y, seed_h = x, y, hill

    # second moments of the thick part give the long axis
    if A < 1.0:
        return
    cx, cy = SX / A, SY / A
    BX, BY = BX / BM, BY / BM
    mxx = mxy = myy = 0.0
    for y in range(by0, by1 + 1):
        for x in range(bx0, bx1 + 1):
            p = pn[y, x]
            phi[i, y, x] = p
            rac[i, y, x] = rn[y, x]
            lam[i, y, x] = ln[y, x]
            mxx += p * (x - cx) ** 2
            mxy += p * (x - cx) * (y - cy)
            myy += p * (y - cy) ** 2
    # clear what fell out of the box
    for y in range(y0, y1):
        inside = by0 <= y <= by1
        for x in range(x0, x1):
            if not (inside and bx0 <= x <= bx1):
                phi[i, y, x] = 0.0
                rac[i, y, x] = 0.0
                lam[i, y, x] = 0.0
    box[i, 0], box[i, 1], box[i, 2], box[i, 3] = bx0, bx1 + 1, by0, by1 + 1
    if h > 0.0:
        kv = 1.0 - math.exp(-h / 1.5)
        st[i, S_VX] += kv * ((cx + ox - st[i, S_CX]) / h - st[i, S_VX])
        st[i, S_VY] += kv * ((cy + oy - st[i, S_CY]) / h - st[i, S_VY])
    st[i, S_AREA], st[i, S_RAC] = A, R
    st[i, S_CX], st[i, S_CY] = cx + ox, cy + oy
    st[i, S_BX], st[i, S_BY] = BX + ox, BY + oy
    st[i, S_MXX], st[i, S_MXY], st[i, S_MYY] = mxx / A, mxy / A, myy / A
    if R > 1e-3:
        st[i, S_FX], st[i, S_FY] = RX / R - cx, RY / R - cy
        # the compass follows the front and saturates
        d = math.sqrt(st[i, S_FX] ** 2 + st[i, S_FY] ** 2) / half
        g = 1.0 / max(d, 0.12) * min(d / 0.12, 1.0) / half
        kp = 1.0 - math.exp(-h * (1.0 + 4.0 * lit) / (POLAR_TAU * par[i, P_KEEP]))     # light resets the compass
        st[i, S_PX] += kp * (st[i, S_FX] * g - st[i, S_PX])
        st[i, S_PY] += kp * (st[i, S_FY] * g - st[i, S_PY])
    st[i, S_LIT] = lit_sum / A
    if lit_sum > 1.0:
        r = max(math.sqrt(LX * LX + LY * LY), 8.0 * lit_sum)
        k = 1.0 - math.exp(-h / 0.8)
        st[i, S_LX] += k * (LX / r - st[i, S_LX])
        st[i, S_LY] += k * (LY / r - st[i, S_LY])
    want = min(4.0 * st[i, S_LIT], 1.0) * min(par[i, P_LIGHT], 1.0)
    tau = par[i, P_LAG] if want > resp else 6.0 * par[i, P_KEEP]
    st[i, S_RESP] += (want - resp) * (1.0 - math.exp(-h / tau))
    st[i, S_TOUCH] = touch
    axis = 0.5 * math.atan2(2.0 * mxy, mxx - myy)
    root = math.sqrt((mxx - myy) ** 2 + 4.0 * mxy * mxy)
    elong = math.sqrt((mxx + myy + root) / max(mxx + myy - root, 1.0))
    st[i, S_ELONG] = elong
    d = (axis - st[i, S_AXIS] + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    st[i, S_AXIS] += d * (1.0 - math.exp(-h * min(elong - 1.0, 1.0) / 5.0))

    # one random spot of the edge, preferring active ones: ruffles start there
    st[i, S_EX], st[i, S_EY], st[i, S_EHILL] = seed_x + ox, seed_y + oy, seed_h if seed_x >= 0 else 0.0

    # ---- adhesions ----
    gain_on, gain_off = 1.0 - math.exp(-h / FA_ON), math.exp(-h / FA_OFF)
    free = -1
    crowd = False
    for k in range(N_FA):
        if fa[i, k, F_S] <= 0.0 and fa[i, k, F_ON] == 0.0:
            free = k
            continue
        fx, fy = fa[i, k, F_X] - ox, fa[i, k, F_Y] - oy
        if seed_x >= 0 and (fx - seed_x) ** 2 + (fy - seed_y) ** 2 < FA_SPACE * FA_SPACE:
            crowd = True
        ix, iy = min(max(int(round(fx)), 1), P - 2), min(max(int(round(fy)), 1), P - 2)
        p = phi[i, iy, ix]
        fa[i, k, F_AGE] += h
        fa[i, k, F_OUT] = p
        if fa[i, k, F_ON] == 1.0:
            fa[i, k, F_S] += (1.0 - fa[i, k, F_S]) * gain_on
            far = math.sqrt((fx - nx) ** 2 + (fy - ny) ** 2)
            load = 0.0
            if p < 0.8:         # the edge hangs on it
                load = pull0 + REACH_PULL * max(far - reach, 0.0)
            fa[i, k, F_LOAD] += (load - fa[i, k, F_LOAD]) * (1.0 - math.exp(-h / 0.8))
            off = 1.0 / par[i, P_GRIP] + FA_LOAD * fa[i, k, F_LOAD] ** 2 + 1.4 * rnd
            if p > 0.995 and lam[i, iy, ix] < 0.45 and far < 0.8 * reach:
                off += 0.10     # adhesions under the body turn over
            if lit > 0.0:
                off += REAR_FREE * par[i, P_TAIL] ** 2 * lit * (1.0 - light[(iy + oy) % H, (ix + ox) % W])
            if p < 0.12:
                off += 1.2
            if rand(rng, i) < 1.0 - math.exp(-off * h):
                fa[i, k, F_ON] = 0.0
        else:
            fa[i, k, F_S] *= gain_off
            if fa[i, k, F_S] < 0.015:
                fa[i, k, F_S] = 0.0
    if free >= 0 and not crowd and seed_x >= 0 and rnd < 0.3 and A > 1.0:
        if rand(rng, i) < 1.0 - math.exp(-FA_RATE * h * (1.0 - rnd)):
            fa[i, free, F_X] = seed_x + ox + rand(rng, i) - 0.5
            fa[i, free, F_Y] = seed_y + oy + rand(rng, i) - 0.5
            fa[i, free, F_S], fa[i, free, F_ON], fa[i, free, F_AGE] = 1e-3, 1.0, 0.0
            fa[i, free, F_LOAD], fa[i, free, F_OUT] = 0.0, 1.0


@njit(cache=True, nogil=True)
def advance_cells(i0, i1, phi, rac, lam, box, org, st, par, fa, bleb, occ, wall, light,
                  tiles, rng, alive, h):
    """Advance cells ``i0 .. i1`` by one substep ``h`` against a frozen neighbourhood."""
    P = phi.shape[1]
    pn = np.zeros((P, P), np.float32)
    rn = np.zeros((P, P), np.float32)
    ln = np.zeros((P, P), np.float32)
    grip = np.zeros((P, P), np.float32)
    conn = np.zeros((P, P), np.uint8)
    for i in range(i0, i1):
        if alive[i]:
            _advance(i, phi, rac, lam, box, org, st, par, fa, bleb, occ, wall, light, tiles,
                     rng, h, pn, rn, ln, grip, conn)


@njit(cache=True, nogil=True)
def recentre(phi, rac, lam, box, org, alive, margin):
    """Shift a cell's patch by whole grid points before the cell reaches its border."""
    P = phi.shape[1]
    for i in range(phi.shape[0]):
        if not alive[i]:
            continue
        x0, x1, y0, y1 = box[i]
        dx = (x0 + x1 - P) // 2
        dy = (y0 + y1 - P) // 2
        if abs(dx) < margin and abs(dy) < margin:
            continue
        for f in (phi, rac, lam):
            part = f[i, y0:y1, x0:x1].copy()
            f[i, y0:y1, x0:x1] = 0.0
            f[i, y0 - dy:y1 - dy, x0 - dx:x1 - dx] = part
        org[i, 0] += dx
        org[i, 1] += dy
        box[i, 0] -= dx
        box[i, 1] -= dx
        box[i, 2] -= dy
        box[i, 3] -= dy


@njit(cache=True, nogil=True)
def _crosses(fa, sf, i, a, b):
    """Would a bundle between adhesions ``a`` and ``b`` run across an existing one?"""
    x1, y1, x2, y2 = fa[i, a, F_X], fa[i, a, F_Y], fa[i, b, F_X], fa[i, b, F_Y]
    for k in range(N_SF):
        if sf[i, k, B_S] <= 0.0 or sf[i, k, B_ON] != 1.0:
            continue
        c, d = int(sf[i, k, B_I]), int(sf[i, k, B_J])
        x3, y3, x4, y4 = fa[i, c, F_X], fa[i, c, F_Y], fa[i, d, F_X], fa[i, d, F_Y]
        s1 = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
        s2 = (x2 - x1) * (y4 - y1) - (y2 - y1) * (x4 - x1)
        s3 = (x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)
        s4 = (x4 - x3) * (y2 - y3) - (y4 - y3) * (x2 - x3)
        if s1 * s2 < 0.0 and s3 * s4 < 0.0:
            return True
    return False


@njit(cache=True, nogil=True)
def update_fibres(i0, i1, fa, sf, st, rng, alive, h):
    """Stress fibres span two adhesions; they thicken, tire and vanish, but never slide."""
    for i in range(i0, i1):
        if not alive[i]:
            continue
        free = -1
        for k in range(N_SF):
            if sf[i, k, B_S] <= 0.0 and sf[i, k, B_ON] == 0.0:
                free = k
                continue
            a, b = int(sf[i, k, B_I]), int(sf[i, k, B_J])
            if sf[i, k, B_ON] == 1.0:
                held = fa[i, a, F_ON] == 1.0 and fa[i, b, F_ON] == 1.0
                fx, fy = fa[i, b, F_X] - fa[i, a, F_X], fa[i, b, F_Y] - fa[i, a, F_Y]
                off = (fx * math.sin(st[i, S_AXIS]) - fy * math.cos(st[i, S_AXIS])) ** 2 / (fx * fx + fy * fy + 1e-6)
                # bundles that no longer run along the cell are taken apart
                if not held or rand(rng, i) < 1.0 - math.exp(-h * (1.0 / 26.0 + 0.35 * off)):
                    sf[i, k, B_ON] = 0.0
                sf[i, k, B_S] += (1.0 - sf[i, k, B_S]) * (1.0 - math.exp(-h / 4.0))
            else:
                sf[i, k, B_S] *= math.exp(-h / 0.8)
                if sf[i, k, B_S] < 0.02:
                    sf[i, k, B_S] = 0.0
        if free < 0 or st[i, S_ROUND] > 0.2:
            continue
        go = 1.0 - math.exp(-14.0 * h)
        ca, sa = math.cos(st[i, S_AXIS]), math.sin(st[i, S_AXIS])
        for _ in range(9):
            if rand(rng, i) > go:
                continue
            a, b = int(rand(rng, i) * N_FA), int(rand(rng, i) * N_FA)
            if a == b or fa[i, a, F_ON] != 1.0 or fa[i, b, F_ON] != 1.0:
                continue
            if fa[i, a, F_AGE] < 1.5 or fa[i, b, F_AGE] < 1.5:
                continue
            dx, dy = fa[i, b, F_X] - fa[i, a, F_X], fa[i, b, F_Y] - fa[i, a, F_Y]
            length = math.sqrt(dx * dx + dy * dy)
            if length < 13.0:
                continue
            # tension runs along the cell, and so do the cables that carry it
            along = abs(dx * ca + dy * sa) / length
            if rand(rng, i) > 0.02 + 0.98 * along ** 16:
                continue
            if _crosses(fa, sf, i, a, b):
                continue
            busy = 0            # one bundle per adhesion, or they fan out like a star
            for k in range(N_SF):
                if sf[i, k, B_S] > 0.0:
                    ka, kb = sf[i, k, B_I], sf[i, k, B_J]
                    busy += (ka == a) + (kb == a) + (ka == b) + (kb == b)
            if busy > 0:
                continue
            sf[i, free, B_I], sf[i, free, B_J] = a, b
            sf[i, free, B_S], sf[i, free, B_ON] = 1e-3, 1.0
            sf[i, free, B_W] = 0.35 + 0.85 * rand(rng, i)
            sf[i, free, B_BEND] = (rand(rng, i) - 0.5) * 0.18
            break


def smooth_tiles(size: int, wavelengths, seed: int) -> np.ndarray:
    """Periodic unit-variance noise tiles, band-limited around the given wavelengths (px)."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None, :])
    out = []
    for wl in wavelengths:
        band = np.exp(-0.5 * ((f * wl - 1.0) / 0.45) ** 2) * (f > 0)
        t = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * band).real
        out.append(t / t.std())
    return np.asarray(out, dtype=np.float32)


def cloud_tile(size: int, shortest: float, longest: float, slope: float, seed: int) -> np.ndarray:
    """Periodic unit-variance noise with structure on every scale between two wavelengths."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None, :])
    amp = (np.maximum(f, 1.0 / longest) * longest) ** (-slope) * np.exp(-((f * shortest) ** 4))
    amp[0, 0] = 0.0
    t = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * amp).real
    return (t / t.std()).astype(np.float32)
