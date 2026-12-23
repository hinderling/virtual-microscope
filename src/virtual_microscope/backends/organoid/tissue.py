"""Living intestinal epithelium: cells as oriented particles on growing, budding shells.

Two coupled levels:

* **Skeleton** (slow, whole organoid): a lumpy body that breathes, swells and wrinkles, and
  crypts that bulge out of it, elongate, bend, sway, branch, and push each other aside when
  they meet.  Together they define the surface the epithelium would like to lie on.  The body
  grows when its cells are crowded and shrinks when crypts have formed and the villus cells
  absorb the lumen fluid (Yang et al. 2021, Nat Cell Biol).  An inflated organoid that
  collapses folds out new crypts (Tallapragada et al. 2021, Cell Stem Cell).
* **Cells** (fast, individual): every epithelial cell is a particle with a position (middle of
  the epithelium), an apico-basal direction (``nrm``, pointing out of the lumen), a preferred
  width and a height.  Neighbours push when squeezed, pull when stretched, slide past each
  other, keep level with each other and conserve their volume: stretched cells get flat.
  Nuclei are stiff and dodge each other in height, which staggers them in crowded crypts.

* **Turnover**: crypt cells divide, villus cells are squeezed out into the lumen, where they
  round up, break into pieces and accumulate as the dark content every organoid has.

Mitosis follows McKinley et al. (2018, eLife): the nucleus rises to the lumen side, the cell
rounds up there on a thin basal stalk, divides in the plane of the sheet, and the daughters
stretch back down between their neighbours.

Lengths are micrometres (= world pixels).  One time unit is a second at the default speed;
biology is compressed so that divisions, shedding and budding can be watched.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# ── cell size and mechanics ──────────────────────────────────────────────────
WIDTH_VILLUS = (7.6, 9.6)     # allowed range of the preferred cell width (um)
WIDTH_CRYPT = 7.2             # crypt cells are slimmer
HEX = 0.866                   # area of a hexagonal site / width**2
K_PUSH = 2.4                  # crowding pressure between neighbours (1 / time) ...
REACH = 1.7                   # ... felt up to this multiple of the preferred distance
K_SHEET = 0.30                # keeps the cells of a sheet level with each other
K_SURF = 0.35                 # pull towards the surface preferred by the whole organoid
K_CONTACT = 0.5               # two epithelia pressed against each other
CRYPT_RADIUS = 19.0           # radius of a crypt, mid-epithelium
MAX_NB, MAX_CT = 30, 16

# ── mitosis (time units after onset) ─────────────────────────────────────────
T_PLATE = 7.0                 # condensation, rounding, congression
T_ANA = 12.0                  # sister chromatids separate
T_CUT = 20.0                  # furrow has reached the lumen side, nuclei re-form
T_END = 31.0                  # daughters are columnar again

# ── shed cells ───────────────────────────────────────────────────────────────
T_SHED = 16.0                 # time a dying cell needs to be squeezed out
MAX_BODIES = 420
MAX_CRYPTS = 8

FLOATS = {                    # per-cell state: name -> number of components
    "pos": 3, "nrm": 3, "act": 3, "axm": 3, "rnd": 12, "wob": 6, "pul": 6,
    "d": 1, "area": 1, "h": 1, "mass": 1, "c": 1, "tipz": 1, "pan": 1, "gob": 1,
    "clk": 1, "spd": 1, "mit": 1, "die": 1, "sn": 1,
}
INTS = ("org", "uid", "sis", "kid", "tag")     # tag: which texture its membranes carry (inherited)


def smooth01(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@njit(cache=True, nogil=True)
def _s01(x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


# ──────────────────────────────────────────────────────────────────────────────
# Neighbour search
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def find_neighbours(n, pos, nrm, h, org, nb, nnb, ct, nct):
    """Lists sheet neighbours (same side of the same shell) and facing cells of other walls."""
    g = 26.0
    lo = np.empty(3)
    dim = np.empty(3, np.int64)
    for a in range(3):
        mn = 1e18
        mx = -1e18
        for i in range(n):
            v = pos[i, a]
            if v < mn:
                mn = v
            if v > mx:
                mx = v
        lo[a] = mn - 1.0
        dim[a] = int((mx - mn + 2.0) / g) + 1
    nc = dim[0] * dim[1] * dim[2]
    start = np.zeros(nc + 1, np.int64)
    key = np.empty(n, np.int64)
    for i in range(n):
        k = 0
        for a in range(3):
            k = k * dim[a] + int((pos[i, a] - lo[a]) / g)
        key[i] = k
        start[k + 1] += 1
    for k in range(nc):
        start[k + 1] += start[k]
    fill = start[:-1].copy()
    order = np.empty(n, np.int64)
    for i in range(n):
        order[fill[key[i]]] = i
        fill[key[i]] += 1
    for i in range(n):
        m = 0
        q = 0
        ix = int((pos[i, 0] - lo[0]) / g)
        iy = int((pos[i, 1] - lo[1]) / g)
        iz = int((pos[i, 2] - lo[2]) / g)
        for jx in range(max(0, ix - 1), min(dim[0], ix + 2)):
            for jy in range(max(0, iy - 1), min(dim[1], iy + 2)):
                for jz in range(max(0, iz - 1), min(dim[2], iz + 2)):
                    k = (jx * dim[1] + jy) * dim[2] + jz
                    for s in range(start[k], start[k + 1]):
                        j = order[s]
                        if j == i:
                            continue
                        dx = pos[j, 0] - pos[i, 0]
                        dy = pos[j, 1] - pos[i, 1]
                        dz = pos[j, 2] - pos[i, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 > 676.0:
                            continue
                        dot = nrm[i, 0] * nrm[j, 0] + nrm[i, 1] * nrm[j, 1] + nrm[i, 2] * nrm[j, 2]
                        if org[i] == org[j] and dot > 0.05:
                            if r2 < 300.0 and m < MAX_NB:
                                nb[i, m] = j
                                m += 1
                        elif q < MAX_CT:
                            reach = 0.5 * (h[i] + h[j]) + 6.0
                            if r2 < reach * reach:
                                ct[i, q] = j
                                q += 1
        nnb[i] = m
        nct[i] = q


# ──────────────────────────────────────────────────────────────────────────────
# The preferred surface
# ──────────────────────────────────────────────────────────────────────────────

N_NODE = 5                    # points along the axis of a crypt


@njit(cache=True, nogil=True, fastmath=True)
def surface(x, y, z, o, cen, rad, amp, ncr, cr_org, node, nrad):
    """Signed distance of a point to the mid-epithelium of organoid ``o``."""
    ux = x - cen[o, 0]
    uy = y - cen[o, 1]
    uz = z - cen[o, 2]
    r = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-6
    ux /= r
    uy /= r
    uz /= r
    a = amp[o]
    bump = (a[0] * (ux * ux - uy * uy) + a[1] * 2 * ux * uy + a[2] * 2 * ux * uz + a[3] * 2 * uy * uz
            + a[4] * (1.5 * uz * uz - 0.5) + a[5] * ux * (ux * ux - 3 * uy * uy)
            + a[6] * uy * (3 * ux * ux - uy * uy) + a[7] * 2 * uz * (ux * ux - uy * uy)
            + a[8] * 4 * ux * uy * uz + a[9] * ux * (5 * uz * uz - 1) + a[10] * uy * (5 * uz * uz - 1)
            + a[11] * uz * (5 * uz * uz - 3))
    # finer dents and bulges of a wall that is not under tension
    f = 6.5
    bump += a[12] * (math.sin(f * ux + a[13]) + math.sin(f * uy + a[14]) + math.sin(f * uz + a[15])
                     + math.sin(0.8 * f * (ux + uy) + a[16]) + math.sin(0.8 * f * (uy - uz) + a[17]))
    dist = r - rad[o] * (1.0 + bump)
    for k in range(ncr):
        if cr_org[k] != o:
            continue
        best = 1e9
        for s in range(N_NODE - 1):
            px = x - node[k, s, 0]
            py = y - node[k, s, 1]
            pz = z - node[k, s, 2]
            ax = node[k, s + 1, 0] - node[k, s, 0]
            ay = node[k, s + 1, 1] - node[k, s, 1]
            az = node[k, s + 1, 2] - node[k, s, 2]
            u = (px * ax + py * ay + pz * az) / (ax * ax + ay * ay + az * az + 1e-6)
            u = min(1.0, max(0.0, u))
            px -= u * ax
            py -= u * ay
            pz -= u * az
            q = math.sqrt(px * px + py * py + pz * pz) - (nrad[k, s] + u * (nrad[k, s + 1] - nrad[k, s]))
            if q < best:
                best = q
        kk = 15.0
        u = max(kk - abs(dist - best), 0.0) / kk
        dist = min(dist, best) - 0.25 * kk * u * u
    return dist


@njit(cache=True, nogil=True, fastmath=True)
def surface_and_normal(n, pos, org, cen, rad, amp, ncr, cr_org, node, nrad, dist, grad):
    """Distance and outward direction for many points (tetrahedral differences)."""
    e = 0.6
    for i in range(n):
        gx = gy = gz = sm = 0.0
        for s in range(4):
            sx = 1.0 if s in (0, 3) else -1.0
            sy = 1.0 if s in (1, 3) else -1.0
            sz = 1.0 if s in (2, 3) else -1.0
            v = surface(pos[i, 0] + e * sx, pos[i, 1] + e * sy, pos[i, 2] + e * sz, org[i], cen, rad, amp,
                        ncr, cr_org, node, nrad)
            gx += sx * v
            gy += sy * v
            gz += sz * v
            sm += 0.25 * v
        q = 1.0 / (math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9)
        dist[i] = sm
        grad[i, 0] = gx * q
        grad[i, 1] = gy * q
        grad[i, 2] = gz * q


@njit(cache=True, nogil=True, fastmath=True)
def carry_cells(n, pos, org, cen, rad, amp, ncr, cr_org, node, nrad, cen1, rad1, node1):
    """Cells are carried along when the skeleton moves from (cen, rad, node) to (cen1, ...).

    A growing crypt takes the cells of its tip with it and stretches the sheet behind, instead
    of pushing a new surface out through the old one.
    """
    for i in range(n):
        o = org[i]
        body = surface(pos[i, 0], pos[i, 1], pos[i, 2], o, cen, rad, amp, 0, cr_org, node, nrad)
        w0 = 1.0
        mx = my = mz = 0.0
        for k in range(ncr):
            if cr_org[k] != o:
                continue
            best = 1e9
            bs = 0
            bu = 0.0
            for s in range(N_NODE - 1):
                px = pos[i, 0] - node[k, s, 0]
                py = pos[i, 1] - node[k, s, 1]
                pz = pos[i, 2] - node[k, s, 2]
                ax = node[k, s + 1, 0] - node[k, s, 0]
                ay = node[k, s + 1, 1] - node[k, s, 1]
                az = node[k, s + 1, 2] - node[k, s, 2]
                u = (px * ax + py * ay + pz * az) / (ax * ax + ay * ay + az * az + 1e-6)
                u = min(1.0, max(0.0, u))
                q = math.sqrt((px - u * ax) ** 2 + (py - u * ay) ** 2 + (pz - u * az) ** 2)
                q -= nrad[k, s] + u * (nrad[k, s + 1] - nrad[k, s])
                if q < best:
                    best = q
                    bs = s
                    bu = u
            w = _s01(0.5 + (body - best) / 24.0)
            if w > 0.0:
                w0 *= 1.0 - w
                mx = (1.0 - w) * mx + w * ((1.0 - bu) * (node1[k, bs, 0] - node[k, bs, 0])
                                           + bu * (node1[k, bs + 1, 0] - node[k, bs + 1, 0]))
                my = (1.0 - w) * my + w * ((1.0 - bu) * (node1[k, bs, 1] - node[k, bs, 1])
                                           + bu * (node1[k, bs + 1, 1] - node[k, bs + 1, 1]))
                mz = (1.0 - w) * mz + w * ((1.0 - bu) * (node1[k, bs, 2] - node[k, bs, 2])
                                           + bu * (node1[k, bs + 1, 2] - node[k, bs + 1, 2]))
        g = rad1[o] / rad[o] - 1.0
        pos[i, 0] += mx + w0 * (cen1[o, 0] - cen[o, 0] + g * (pos[i, 0] - cen[o, 0]))
        pos[i, 1] += my + w0 * (cen1[o, 1] - cen[o, 1] + g * (pos[i, 1] - cen[o, 1]))
        pos[i, 2] += mz + w0 * (cen1[o, 2] - cen[o, 2] + g * (pos[i, 2] - cen[o, 2]))


# ──────────────────────────────────────────────────────────────────────────────
# Mechanics
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def move_cells(n, dt, pos, nrm, act, d, area, h, mass, mit, rnd, wob, uid, sis,
               nb, nnb, ct, nct, dpref, hpref, stretch, dist, grad):
    """One overdamped step of all epithelial cells, in place."""
    f = np.zeros((n, 3))
    t = np.zeros((n, 3))
    hav = np.zeros(n)
    for i in range(n):
        dens = mass[i]
        hs = 0.0
        hw = 0.0
        for s in range(nnb[i]):
            j = nb[i, s]
            rx = pos[j, 0] - pos[i, 0]
            ry = pos[j, 1] - pos[i, 1]
            rz = pos[j, 2] - pos[i, 2]
            r = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-9
            dij = 0.5 * (d[i] + d[j])
            if r >= 2.0 * dij:
                continue
            w = 1.0 - (0.5 * r / dij) ** 2
            w = w * w * w
            dens += mass[j] * w
            hs += w * h[j]
            hw += w
            for a in range(3):
                t[i, a] += w * nrm[j, a]
            rest = 0.5 * (dpref[i] * stretch[i] + dpref[j] * stretch[j])
            if sis[i] >= 0 and sis[i] == uid[j]:        # sisters start inside one mother cell
                rest *= 0.16 + 0.84 * _s01((mit[i] - T_ANA) / (T_CUT - T_ANA + 4.0))
            x = r / (REACH * rest)
            if x >= 1.0:
                continue
            both = mass[i] * mass[j]
            # always repulsive: the sheet is closed, so cells spread until it is evenly covered
            g = -K_PUSH * rest * (1.0 - x) ** 2 * both / r
            mx = 0.5 * (nrm[i, 0] + nrm[j, 0])
            my = 0.5 * (nrm[i, 1] + nrm[j, 1])
            mz = 0.5 * (nrm[i, 2] + nrm[j, 2])
            # crowding acts within the sheet only (else it would buckle); across it cells level out
            up = (rx * mx + ry * my + rz * mz) / (mx * mx + my * my + mz * mz + 1e-9)
            lev = K_SHEET * both * (1.0 - x * x) * up - g * up
            f[i, 0] += g * rx + lev * mx
            f[i, 1] += g * ry + lev * my
            f[i, 2] += g * rz + lev * mz
        # epithelia that meet: buds against each other, opposite sides of a narrow crypt
        for s in range(nct[i]):
            j = ct[i, s]
            rx = pos[j, 0] - pos[i, 0]
            ry = pos[j, 1] - pos[i, 1]
            rz = pos[j, 2] - pos[i, 2]
            r = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-9
            gap = 0.5 * (h[i] + h[j]) + 2.5 - r
            if gap > 0.0:
                g = -K_CONTACT * gap / r * mass[i] * mass[j]
                f[i, 0] += g * rx
                f[i, 1] += g * ry
                f[i, 2] += g * rz
        area[i] = 3.14159 * d[i] * d[i] / dens       # density kernel of radius 2 d
        hav[i] = (hs + h[i]) / (hw + 1.0)
        # each cell sits a little higher or lower than its neighbours, and drifts
        g = -K_SURF * (dist[i] - 1.0 * (rnd[i, 7] - 0.5) - 0.35 * wob[i, 1])
        for a in range(3):
            f[i, a] += g * grad[i, a] + act[i, a]
    for i in range(n):
        v = math.sqrt(f[i, 0] ** 2 + f[i, 1] ** 2 + f[i, 2] ** 2)
        g = dt / (1.0 + v / 4.0)
        # the cell axis: across the sheet, aligned with the neighbours, slightly tilted
        q = math.sqrt(t[i, 0] ** 2 + t[i, 1] ** 2 + t[i, 2] ** 2) + 1e-9
        tilt = 0.10
        lx = grad[i, 0] * 0.6 + 0.4 * t[i, 0] / q + tilt * wob[i, 3]
        ly = grad[i, 1] * 0.6 + 0.4 * t[i, 1] / q + tilt * wob[i, 4]
        lz = grad[i, 2] * 0.6 + 0.4 * t[i, 2] / q + tilt * wob[i, 5]
        q = 0.0
        for a in range(3):
            pos[i, a] += g * f[i, a]
            nrm[i, a] += dt / 2.5 * ((lx if a == 0 else ly if a == 1 else lz) - nrm[i, a])
            q += nrm[i, a] ** 2
        q = 1.0 / math.sqrt(q)
        for a in range(3):
            nrm[i, a] *= q
        # width actually available, and height from constant cell volume
        here = math.sqrt(area[i] / HEX * max(mass[i], 0.05))
        d[i] += dt * (min(here, 2.2 * dpref[i]) - d[i]) / 3.0
        tall = hpref[i] * min(1.45, (dpref[i] / max(d[i], 3.0)) ** 1.5)
        h[i] += dt * ((tall - h[i]) / 6.0 + (hav[i] - h[i]) / 2.0)


@njit(cache=True, nogil=True, fastmath=True)
def shell_volume(n, pos, nrm, area, mass, org, no, cen, vol, surf):
    """Enclosed volume (divergence theorem), area and centre of every shell."""
    for o in range(no):
        vol[o] = 0.0
        surf[o] = 0.0
        for a in range(3):
            cen[o, a] = 0.0
    cnt = np.zeros(no)
    for i in range(n):
        o = org[i]
        cnt[o] += mass[i] * area[i]
        for a in range(3):
            cen[o, a] += pos[i, a] * mass[i] * area[i]
    for o in range(no):
        for a in range(3):
            cen[o, a] /= max(cnt[o], 1e-9)
    for i in range(n):
        o = org[i]
        s = 0.0
        for a in range(3):
            s += (pos[i, a] - cen[o, a]) * nrm[i, a]
        vol[o] += s * area[i] * mass[i] / 3.0
        surf[o] += area[i] * mass[i]


# ──────────────────────────────────────────────────────────────────────────────
# Fate, cell cycle, nuclei
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def live_cells(n, dt, tf, pos, act, rnd, wob, pul, kick, h, mass, c, tipz, pan, gob, clk, spd,
               mit, die, sn, org, nb, nnb, dpref, hpref, stretch, swell, wall, width,
               ncr, cr_tip, cr_zone, cr_mat, cr_org):
    """Fate from the position along the crypt, cycle and nuclear movements of all cells."""
    qa = math.exp(-dt / 14.0)
    qb = 0.16 * math.sqrt(1.0 - qa * qa)
    wa = math.exp(-dt / 25.0)
    wb = math.sqrt(1.0 - wa * wa)
    ds = np.zeros(n)
    for i in range(n):
        best = 0.0
        tip = 0.0
        for k in range(ncr):
            if cr_org[k] != org[i]:
                continue
            r2 = 0.0
            for a in range(3):
                r2 += (pos[i, a] - cr_tip[k, a]) ** 2
            r = math.sqrt(r2)
            best = max(best, cr_mat[k] * _s01((cr_zone[k] + 9.0 - r) / 18.0))
            tip = max(tip, cr_mat[k] * _s01((30.0 - r) / 14.0))
        c[i] += dt / 7.0 * (best - c[i])
        tipz[i] += dt / 7.0 * (tip - tipz[i])
        paneth = 1.0 if rnd[i, 0] < 0.36 else 0.0
        pan[i] += dt * tf / 22.0 * (paneth * tipz[i] * c[i] - pan[i])
        goblet = 1.0 if rnd[i, 1] < 0.10 else 0.0
        gob[i] += dt * tf / 40.0 * (goblet * (1.0 - c[i]) - gob[i])
        stretch[i] = 1.0 + swell[org[i]] * (1.0 - 0.55 * c[i])
        grown = 0.0 if clk[i] < 0 else clk[i]
        if mit[i] >= 0.0 and mit[i] < T_ANA:
            grown = 1.0
        base = width + (WIDTH_CRYPT - width) * c[i]
        dpref[i] = base * math.sqrt(0.72 + 0.56 * grown) * (0.94 + 0.12 * rnd[i, 2]) * (1.0 + 0.16 * pan[i])
        hpref[i] = wall * (1.0 + 0.10 * c[i]) * (0.93 + 0.14 * rnd[i, 3])
        # cell cycle: only undifferentiated crypt cells divide
        if mit[i] >= 0.0:
            mit[i] += dt * tf
        elif die[i] < 0.0:
            clk[i] = min(1.0, clk[i] + dt * tf * spd[i] * _s01((c[i] - 0.25) / 0.5) * (1.0 - pan[i]))
        for a in range(3):
            act[i, a] = act[i, a] * qa + qb * kick[i, a] * math.sqrt(tf)
        for a in range(6):
            # the cell follows a random pull with a delay, so that nothing ever twitches
            pul[i, a] = pul[i, a] * wa + wb * kick[i, 3 + a]
            wob[i, a] += dt / 5.0 * (pul[i, a] - wob[i, a])
        # nuclei: basal in interphase, rising to the lumen side before division
        room = max(0.5 * h[i] - 3.6, 0.5)
        lvl = 0.62 - 1.15 * rnd[i, 4] * (0.35 + 0.65 * c[i]) + 0.10 * wob[i, 0]
        m = mit[i]
        if m >= 0.0:
            up = _s01((m + 2.0) / T_PLATE) * (1.0 - _s01((m - T_CUT + 3.0) / (T_END - T_CUT + 3.0)))
            lvl += up * (-0.92 - lvl)
        elif clk[i] > 0.86:
            lvl += _s01((clk[i] - 0.86) / 0.14) * 0.6 * (-0.8 - lvl)
        ds[i] = (max(-1.0, min(1.0, lvl)) * room - sn[i]) / 6.0
    # nuclei are the widest and stiffest part of a slim cell: they dodge each other in height
    for i in range(n):
        if mit[i] >= 0.0:
            continue
        for s in range(nnb[i]):
            j = nb[i, s]
            r2 = 0.0
            for a in range(3):
                r2 += (pos[i, a] - pos[j, a]) ** 2
            if r2 > 120.0:
                continue
            dz = sn[i] - sn[j]
            q = r2 / 42.0 + dz * dz / 70.0
            if q < 1.0:
                dz += 1.5 * (rnd[j, 4] - rnd[i, 4])
                ds[i] += 1.1 * (1.0 - q) * dz / (abs(dz) + 1.0)
    for i in range(n):
        room = max(0.5 * h[i] - 3.2, 0.5)
        sn[i] = max(-room, min(room, sn[i] + dt * tf * ds[i]))
        if die[i] >= 0.0:
            die[i] += dt * tf
            mass[i] = max(0.0, 1.0 - _s01(die[i] / T_SHED))
        elif mass[i] < 1.0:
            mass[i] = min(1.0, mass[i] + dt * tf / 12.0)


# ──────────────────────────────────────────────────────────────────────────────
# Lumen content
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def bodies_near_cells(nb_, bpos, borg, n, pos, org, lst, cnt):
    """For every shed body the epithelial cells within 24 um."""
    for b in range(nb_):
        m = 0
        for i in range(n):
            if org[i] != borg[b]:
                continue
            dx = pos[i, 0] - bpos[b, 0]
            if dx > 24.0 or dx < -24.0:
                continue
            dy = pos[i, 1] - bpos[b, 1]
            dz = pos[i, 2] - bpos[b, 2]
            if dx * dx + dy * dy + dz * dz < 576.0 and m < lst.shape[1]:
                lst[b, m] = i
                m += 1
        cnt[b] = m


@njit(cache=True, nogil=True, fastmath=True)
def move_bodies(nb_, dt, bpos, bvel, brad, bage, bout, bmass, borg, kick, n, pos, nrm, h, mass,
                lst, cnt, cen):
    """Shed cells are pushed off the wall, collide, stick in mucus and slowly settle."""
    f = np.zeros((nb_, 3))
    qa = math.exp(-dt / 5.0)
    qb = math.sqrt(1.0 - qa * qa)
    for b in range(nb_):
        for e in range(b + 1, nb_):
            if borg[b] != borg[e]:
                continue
            dx = bpos[e, 0] - bpos[b, 0]
            dy = bpos[e, 1] - bpos[b, 1]
            dz = bpos[e, 2] - bpos[b, 2]
            r2 = dx * dx + dy * dy + dz * dz
            rr = brad[b] + brad[e]
            if r2 > (rr + 9.0) ** 2:
                continue
            r = math.sqrt(r2) + 1e-6
            free = min(bout[b], bout[e])
            if r < rr:
                g = -0.7 * (rr - r) / r * free
            else:
                g = 0.012 * (r - rr) * (1.0 - (r - rr) / 9.0) / r * free
            wb = brad[e] ** 2 / (brad[b] ** 2 + brad[e] ** 2)
            f[b, 0] += g * dx * wb
            f[b, 1] += g * dy * wb
            f[b, 2] += g * dz * wb
            f[e, 0] -= g * dx * (1.0 - wb)
            f[e, 1] -= g * dy * (1.0 - wb)
            f[e, 2] -= g * dz * (1.0 - wb)
        sw = 0.0
        lev = 0.0
        ax = np.zeros(3)
        for s in range(cnt[b]):
            i = lst[b, s]
            if i >= n:
                continue
            r2 = 0.0
            z = 0.0
            for a in range(3):
                q = bpos[b, a] - pos[i, a]
                r2 += q * q
                z += q * nrm[i, a]
            side = r2 - z * z
            w = 1.0 - side / 160.0
            if w <= 0.0 or z > h[i]:
                continue
            w = w * w * mass[i]
            sw += w
            lev += w * (z + 0.5 * h[i])
            for a in range(3):
                ax[a] += w * nrm[i, a]
        if sw > 0.05:
            over = lev / sw + brad[b] + 1.0            # > 0: overlaps the apical surface
            if over > 0.0:
                g = -min(over, 14.0) * 0.30
                q = math.sqrt(ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2) + 1e-9
                for a in range(3):
                    f[b, a] += g * ax[a] / q
        size = 1.0 / (0.6 + 0.25 * brad[b])
        for a in range(3):
            bvel[b, a] = bvel[b, a] * qa + qb * 0.34 * size * kick[b, a]
        f[b, 2] -= 0.05 * bout[b]                      # gravity: dead cells sink ...
        # ... while mucus threads contract and gather them in a clump in the middle of the lumen
        for a in range(3):
            f[b, a] += bvel[b, a] * bout[b] + 0.0032 * bout[b] * (cen[borg[b], a] - bpos[b, a])
        v = math.sqrt(f[b, 0] ** 2 + f[b, 1] ** 2 + f[b, 2] ** 2)
        g = dt / (1.0 + v / 3.0)
        for a in range(3):
            bpos[b, a] += g * f[b, a]
        bage[b] += dt


# ──────────────────────────────────────────────────────────────────────────────
# Start shape
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def thin_points(pts, width):
    """Greedy thinning so that no two cells are closer than about their width."""
    keep = np.zeros(len(pts), np.bool_)
    kept = np.empty(len(pts), np.int64)
    m = 0
    for i in range(len(pts)):
        ok = True
        for s in range(m - 1, -1, -1):
            j = kept[s]
            w = 0.375 * (width[i] + width[j])
            dx = pts[i, 0] - pts[j, 0]
            if dx > w or dx < -w:
                continue
            dy = pts[i, 1] - pts[j, 1]
            dz = pts[i, 2] - pts[j, 2]
            if dx * dx + dy * dy + dz * dz < w * w:
                ok = False
                break
        if ok:
            keep[i] = True
            kept[m] = i
            m += 1
    return keep


@njit(cache=True, nogil=True, fastmath=True)
def crypt_nodes(ncr, cr_org, cr_dir, cr_bend, cr_dev, cr_sway, cr_len, cr_rad, cr_mat, cr_par, cr_var,
                swell, cen, rad, amp, node, nrad, tip):
    """Axis points and radii of all crypts from their length, bend and displacement."""
    for k in range(ncr):
        o = cr_org[k]
        young = 0.55 + 0.45 * cr_mat[k]
        r0 = cr_rad[k] * young * (1.0 + 0.4 * swell[o])
        ln = cr_len[k] * (1.0 - 0.4 * min(1.0, max(0.0, swell[o]) / 0.35))   # pulled into the body
        p = cr_par[k]
        base = np.zeros(3)
        if p >= 0:
            for a in range(3):
                base[a] = node[p, N_NODE - 2, a]
        else:
            q = np.empty(3)
            for a in range(3):
                q[a] = cen[o, a] + rad[o] * cr_dir[k, a]
            edge = rad[o] - surface(q[0], q[1], q[2], o, cen, rad, amp, 0, cr_org, node, nrad)
            for a in range(3):
                base[a] = cen[o, a] + (edge - 0.85 * r0) * cr_dir[k, a]
        for s in range(N_NODE):
            u = s / (N_NODE - 1.0)
            for a in range(3):
                node[k, s, a] = (base[a] + ln * u * cr_dir[k, a] + 0.5 * (ln * u) ** 2 * cr_bend[k, a]
                                 + u * u * (cr_dev[k, a] + cr_sway[k, a]))
            nrad[k, s] = r0 * (0.80 + 0.28 * u * u * (1.6 - 0.6 * u)) * (1.0 + 0.10 * (cr_var[k, s] - 0.5))
        q0 = 1e-6
        for a in range(3):
            tip[k, a] = node[k, N_NODE - 1, a] - node[k, N_NODE - 2, a] + 0.2 * cr_dir[k, a]
            q0 += tip[k, a] ** 2
        q0 = nrad[k, N_NODE - 1] / math.sqrt(q0)
        for a in range(3):
            tip[k, a] = node[k, N_NODE - 1, a] + q0 * tip[k, a]


@njit(cache=True, nogil=True, fastmath=True)
def push_crypts(ncr, dt, wall, cr_org, cr_par, cr_len, cr_dev, node, nrad, no, cen, rad, home):
    """Crypts and organoids that touch push each other aside."""
    for k in range(ncr):
        for m in range(ncr):
            if m == k or cr_par[m] == k or cr_par[k] == m:
                continue
            for s in range(2, N_NODE):
                for e in range(2, N_NODE):
                    r2 = 1e-6
                    for a in range(3):
                        r2 += (node[k, s, a] - node[m, e, a]) ** 2
                    lim = nrad[k, s] + nrad[m, e] + wall + 3.0
                    if r2 < lim * lim:
                        r = math.sqrt(r2)
                        g = 0.06 * dt * (lim - r) / r * s / (N_NODE - 1.0)
                        for a in range(3):
                            cr_dev[k, a] += g * (node[k, s, a] - node[m, e, a])
        for o in range(no):
            if o == cr_org[k]:
                continue
            for s in range(1, N_NODE):
                r2 = 1e-6
                for a in range(3):
                    r2 += (node[k, s, a] - cen[o, a]) ** 2
                lim = nrad[k, s] + rad[o] + wall + 5.0
                if r2 < lim * lim:
                    r = math.sqrt(r2)
                    g = 0.05 * dt * (lim - r) / r
                    for a in range(3):
                        cr_dev[k, a] += 0.5 * g * (node[k, s, a] - cen[o, a])
                        home[o, a] -= 0.5 * g * (node[k, s, a] - cen[o, a]) if o > 0 else 0.0
        # the gel yields, but a crypt can only be bent so far
        r = math.sqrt(cr_dev[k, 0] ** 2 + cr_dev[k, 1] ** 2 + cr_dev[k, 2] ** 2)
        lim = 0.45 * cr_len[k] + 2.0
        g = 1.0 / (1.0 + dt / 300.0 + 0.2 * dt * max(0.0, r / lim - 1.0))
        for a in range(3):
            cr_dev[k, a] *= g
    for o in range(1, no):                      # the smaller ones give way
        for m in range(no):
            if m == o:
                continue
            r2 = 1e-6
            for a in range(3):
                r2 += (cen[o, a] - cen[m, a]) ** 2
            lim = rad[o] + rad[m] + wall + 5.0
            if r2 < lim * lim:
                r = math.sqrt(r2)
                for a in range(3):
                    home[o, a] += 0.05 * dt * (lim - r) / r * (cen[o, a] - cen[m, a])


class Organoids:
    """All epithelial shells in the gel: the organoid under study and its neighbours."""

    STEP = 0.1                # largest internal step
    REBUILD = 0.6             # time between neighbour searches

    def __init__(self, seed: int, radius: float, wall: float, n_cells: int, n_buds: int,
                 centre: tuple[float, float, float], neighbours: bool = True,
                 lumen_fill: float = 0.6, cap: int = 6000):
        self.rng = np.random.default_rng(seed)
        self.cap = cap
        self.n = 0
        self.f = {k: np.zeros((cap, m)) if m > 1 else np.zeros(cap) for k, m in FLOATS.items()}
        self.i = {k: np.full(cap, -1, np.int64) for k in INTS}
        self.next_uid = 0
        self.wall = float(wall)
        r_mid = max(radius - 0.5 * wall, 8.0)
        ask = math.sqrt(4 * math.pi * r_mid ** 2 / max(n_cells, 1) / HEX)
        self.width = float(np.clip(ask, *WIDTH_VILLUS))

        no = 8
        self.n_org = 0
        self.cen = np.zeros((no, 3))          # skeleton: centre, body radius, irregularity
        self.rad = np.zeros(no)
        self.rad0 = np.zeros(no)
        self.body = np.zeros(no)              # body radius without swelling
        self.amp = np.zeros((no, 18))
        self.amp0 = np.zeros((no, 18))
        self.lump = np.zeros((no, 12))        # slow undulation of the body and what drives it
        self.wave = np.zeros((no, 12))
        self.swell = np.zeros(no)             # stretch of the body by the lumen pressure ...
        self.infl = np.zeros(no)              # ... spontaneous part: slow inflation ...
        self.leak = np.zeros(no)              # ... and sudden release
        self.secrete = np.zeros(no)           # ... and the part driven by a drug
        self.n0 = np.zeros(no)
        self.pace = np.ones(no)               # cell cycle speed; falls as the organoid fills up
        self.vol = np.zeros(no)
        self.surf = np.zeros(no)
        self.mid = np.zeros((no, 3))

        k = MAX_CRYPTS * no
        self.ncr = 0
        self.cr = {"dir": np.zeros((k, 3)), "bend": np.zeros((k, 3)), "dev": np.zeros((k, 3)),
                   "sway": np.zeros((k, 3)), "pull": np.zeros((k, 3)), "len": np.zeros(k), "goal": np.zeros(k), "rad": np.zeros(k),
                   "mat": np.zeros(k), "spd": np.ones(k), "feed": np.zeros(k), "var": np.zeros((k, N_NODE)), "zone": np.zeros(k)}
        self.cr_org = np.full(k, -1, np.int64)
        self.cr_par = np.full(k, -1, np.int64)
        self.node = np.zeros((k, N_NODE, 3))
        self.nrad = np.zeros((k, N_NODE))
        self.tip = np.zeros((k, 3))

        b = MAX_BODIES
        self.nb_ = 0
        self.b = {"pos": np.zeros((b, 3)), "vel": np.zeros((b, 3)), "rad": np.zeros(b), "age": np.zeros(b),
                  "life": np.zeros(b), "out": np.zeros(b), "mass": np.zeros(b), "dna": np.zeros(b),
                  "goal": np.zeros(b), "nuc": np.zeros((b, 3)), "nrm": np.zeros((b, 3)),
                  "rnd": np.zeros((b, 8)), "spin": np.zeros(b), "ecad": np.zeros(b),
                  "tex": np.zeros((b, 12)), "amp": np.zeros(b)}
        self.b_org = np.zeros(b, np.int64)

        self.nb = np.zeros((cap, MAX_NB), np.int64)
        self.nnb = np.zeros(cap, np.int64)
        self.ct = np.zeros((cap, MAX_CT), np.int64)
        self.nct = np.zeros(cap, np.int64)
        self.blst = np.zeros((b, 60), np.int64)
        self.bcnt = np.zeros(b, np.int64)
        self.dpref = np.zeros(cap)
        self.hpref = np.zeros(cap)
        self.stretch = np.ones(cap)
        self.dist = np.zeros(cap)
        self.grad = np.zeros((cap, 3))
        self._stale = 0.0
        self.time = 0.0
        self.n_div = 0
        self.n_shed = 0
        self.kill = 0.0                       # extra death rate (heat, cytokine)

        self._add_organoid(np.asarray(centre, float), radius, n_buds, True, lumen_fill)
        self._bring_crypt_to(np.asarray(centre, float))
        if neighbours:
            self._add_neighbours(self.cen[0].copy(), np.asarray(centre, float), radius, n_buds, lumen_fill)
        self._settle()

    # ── building ──────────────────────────────────────────────────────────

    def _new_crypt(self, o: int, u, length: float, goal: float, mat: float, parent: int = -1) -> bool:
        k, rng = self.ncr, self.rng
        if k >= len(self.cr_org) or np.sum(self.cr_org[:k] == o) >= MAX_CRYPTS:
            return False
        c = self.cr
        c["dir"][k] = u
        v = np.cross(u, rng.normal(0, 1, 3))
        v[2] *= 0.6                                       # mostly bends within the focal plane
        c["bend"][k] = v / np.sqrt((v * v).sum()) * rng.uniform(0.001, 0.011)
        c["dev"][k] = c["sway"][k] = c["pull"][k] = 0.0
        c["len"][k], c["goal"][k], c["mat"][k] = length, goal, mat
        c["rad"][k] = min(CRYPT_RADIUS, 0.62 * self.rad0[o]) * rng.uniform(0.90, 1.22)
        c["spd"][k] = rng.uniform(0.7, 1.35)
        c["var"][k] = rng.random(N_NODE)
        self.cr_org[k] = o
        self.cr_par[k] = parent
        self.ncr += 1
        return True

    def _bud_directions(self, n: int, flat: float) -> np.ndarray:
        """Irregular directions, mostly near the focal plane so that crypts are cut lengthwise."""
        rng = self.rng
        a = rng.uniform(0, 2 * np.pi) + np.arange(n) * 2 * np.pi / max(n, 1) + rng.normal(0, 0.26, n)
        z = rng.normal(0.0, flat, n)
        if n >= 4:
            z[rng.integers(n)] = rng.choice([-0.9, 0.9])
        u = np.stack([np.cos(a), np.sin(a), z], 1)
        return u / np.sqrt((u * u).sum(1, keepdims=True))

    def _nodes(self) -> None:
        c, k = self.cr, self.ncr
        crypt_nodes(k, self.cr_org, c["dir"], c["bend"], c["dev"], c["sway"], c["len"], c["rad"], c["mat"],
                    self.cr_par, c["var"], self.swell, self.cen, self.rad, self.amp, self.node, self.nrad, self.tip)
        c["zone"][:k] = 0.85 * c["len"][:k] + 20.0

    def _surface(self, p, o) -> tuple[np.ndarray, np.ndarray]:
        dist, grad = np.zeros(len(p)), np.zeros((len(p), 3))
        surface_and_normal(len(p), p, np.full(len(p), o), self.cen, self.rad, self.amp, self.ncr, self.cr_org,
                           self.node, self.nrad, dist, grad)
        return dist, grad

    def _add_organoid(self, centre, radius, n_buds, main, lumen_fill) -> int:
        rng = self.rng
        o = self.n_org
        self.n_org += 1
        r_mid = max(radius - 0.5 * self.wall, 8.0)
        self.cen[o] = centre
        self.rad[o] = self.rad0[o] = self.body[o] = r_mid
        self.amp0[o, :12] = rng.normal(0.0, 1.0, 12) * np.repeat([0.050, 0.030], [5, 7])
        self.amp0[o, 12] = 0.007
        self.amp0[o, 13:] = rng.uniform(0, 2 * np.pi, 5)
        if n_buds:
            for u in self._bud_directions(n_buds, 0.10 if main else 0.5):
                length = rng.uniform(0.35, 1.05) * min(r_mid, 85.0)
                self._new_crypt(o, u, length, length + rng.uniform(8, 26), 1.0)
        elif radius > 38:      # a young cyst already carries the first bulging stem-cell zones
            for u in self._bud_directions(int(np.clip(round(radius / 26.0), 2, 5)), 0.16 if main else 0.6):
                self._new_crypt(o, u, rng.uniform(4, 20), rng.uniform(42, 78), rng.uniform(0.45, 0.9))
        self.rad[o] = r_mid * (1.0 - self._absorbed(o))
        self._wrinkle(o)
        self._nodes()
        own = np.nonzero(self.cr_org[:self.ncr] == o)[0]
        area = 4 * math.pi * r_mid ** 2 + float(sum(2 * math.pi * self.cr["rad"][k] * self.cr["len"][k] for k in own))
        m = int(np.clip(8 * area / (HEX * 50.0), 1500, 40000))
        p = rng.normal(0, 1, (m, 3))
        cloud = [centre + p * (r_mid * rng.uniform(0.9, 1.1, m) / np.sqrt((p * p).sum(1)))[:, None]]
        for k in own:                               # points along the crypts
            m = int(8 * 2 * math.pi * 24 * (self.cr["len"][k] + 24) / 45.0)
            q = self.node[k, rng.integers(0, N_NODE - 1, m)]
            cloud.append(q + (self.node[k, -1] - self.node[k, 0]) * rng.uniform(-0.1, 0.4, (m, 1))
                         + rng.normal(0, 14, (m, 3)))
        p = np.concatenate(cloud)
        for _ in range(7):
            dist, grad = self._surface(p, o)
            p = p - np.clip(dist, -20, 20)[:, None] * grad
        dist, grad = self._surface(p, o)
        p = p[np.abs(dist) < 0.8]
        near = np.zeros(len(p))
        for k in own:
            r = np.sqrt(((p - self.tip[k]) ** 2).sum(1))
            near = np.maximum(near, self.cr["mat"][k] * smooth01((self.cr["zone"][k] + 9 - r) / 18))
        p, near = p[order := rng.permutation(len(p))], near[order]
        w = self.width + (WIDTH_CRYPT - self.width) * near
        keep = thin_points(p, w)
        p, w, near = p[keep], w[keep], near[keep]
        m = min(len(p), self.cap - self.n)
        s = slice(self.n, self.n + m)
        f = self.f
        f["pos"][s] = p[:m]
        f["nrm"][s] = self._surface(p, o)[1][:m]
        f["rnd"][s] = rng.random((m, 12))
        f["wob"][s] = f["pul"][s] = rng.normal(0, 1, (m, 6))
        f["d"][s] = w[:m]
        f["area"][s] = HEX * w[:m] ** 2
        f["h"][s] = self.wall
        f["mass"][s] = 1.0
        f["c"][s] = near[:m]
        f["clk"][s] = rng.random(m)
        f["spd"][s] = 1.0 / rng.uniform(170.0, 310.0, m)
        f["mit"][s] = -1.0
        f["die"][s] = -1.0
        f["sn"][s] = 2.0
        self.i["org"][s] = o
        self.i["uid"][s] = self.i["tag"][s] = np.arange(self.next_uid, self.next_uid + m)
        self.next_uid += m
        self.n += m
        self.n0[o] = m
        self._fill_lumen(o, centre, r_mid - 0.5 * self.wall, lumen_fill * (1.0 if main else 0.7))
        return o

    def _bring_crypt_to(self, spot) -> None:
        """Moves the organoid so that one crypt wall lies at ``spot``: high magnification then
        opens on dividing cells and not on the empty lumen."""
        k = self.ncr
        if k:
            m = int(np.argmin(np.abs(self.tip[:k, 2] - self.cen[0, 2]) + 0.15 * self.cr["len"][:k]))
            here = 0.5 * (self.node[m, -1] + self.node[m, -2])
        else:
            here = self.cen[0] + np.array([self.rad[0], 0.0, 0.0])
        move = spot - here
        move[2] = 0.0
        self.cen[0] += move
        self.f["pos"][:self.n] += move
        self.b["pos"][:self.nb_] += move
        self._nodes()

    def _add_neighbours(self, centre, spot, radius, n_buds, lumen_fill) -> None:
        """Smaller organoids of the same passage, elsewhere and at other heights in the gel."""
        rng = self.rng
        reach = radius + (75.0 if n_buds else 40.0)
        toward = math.atan2(spot[1] - centre[1], spot[0] - centre[0])   # the free side of the field
        for turn, r, buds, z in ((rng.uniform(-0.5, 0.0), rng.uniform(42, 54), 0, rng.uniform(20, 45)),
                                 (rng.uniform(0.75, 1.1), rng.uniform(30, 37), 0, -rng.uniform(40, 70)),
                                 (rng.uniform(2.6, 3.4), rng.uniform(50, 62), 3, rng.uniform(-20, 20))):
            a = toward + turn
            dist = reach + r + rng.uniform(16, 40) + (60 if buds else 0)
            self._add_organoid(centre + np.array([math.cos(a) * dist, math.sin(a) * dist, z]), r, buds,
                               False, lumen_fill)

    def _fill_lumen(self, o, centre, r_in, amount) -> None:
        """Dead cells of the past days: a loose clump, settled towards the bottom."""
        rng = self.rng
        m = int(np.clip(amount * 380 * (r_in / 100.0) ** 2, 0, MAX_BODIES - 130 - self.nb_))
        if m <= 0 or r_in < 6:
            return
        hub = rng.normal(0, 0.22, (4, 3)) * r_in
        hub[:, 2] -= 0.22 * r_in
        which = rng.integers(0, 4, m)
        p = hub[which] + rng.normal(0, 0.20, (m, 3)) * r_in
        q = np.sqrt((p * p).sum(1))
        p *= np.minimum(1.0, 0.78 * r_in / np.maximum(q, 1e-6))[:, None]
        for j in range(m):
            whole = rng.random() < 0.42
            rad = rng.uniform(3.0, 4.6) if whole else rng.uniform(0.9, 2.6)
            life = rng.uniform(150, 420)
            self._add_body(o, p[j] + centre, rad, life=life, age=rng.uniform(0, 0.7) * life, out=1.0,
                           dna=(rng.uniform(0.35, 1.1) if rng.random() < (0.55 if whole else 0.30) else 0.0),
                           nuc=rad * rng.uniform(0.42, 0.75, 3), ecad=rng.uniform(0.0, 0.7), mass=1.0)

    def _add_body(self, o, pos, rad, *, life, age=0.0, out=0.0, dna=0.0, nuc=None, nrm=(0, 0, 1.0), ecad=0.5,
                  mass=1.0, goal=None, tex=None, amp=1.0) -> None:
        if self.nb_ >= MAX_BODIES:
            return
        k = self.nb_
        b = self.b
        b["pos"][k] = pos
        b["vel"][k] = 0.0
        b["rad"][k] = rad
        b["goal"][k] = rad if goal is None else goal
        b["age"][k] = age
        b["life"][k] = life
        b["out"][k] = out
        b["mass"][k] = mass
        b["dna"][k] = dna
        b["nuc"][k] = nuc if nuc is not None else rad * 0.5
        b["nrm"][k] = nrm
        b["ecad"][k] = ecad
        b["rnd"][k] = self.rng.random(8)
        b["tex"][k] = self.rng.random(12) if tex is None else tex
        b["amp"][k] = amp
        b["spin"][k] = self.rng.uniform(0, 2 * np.pi)
        self.b_org[k] = o
        self.nb_ += 1

    def _settle(self) -> None:
        """Lets the seeded cells find their places and puts the cycle into full swing."""
        n = self.n
        self.kick = np.zeros((self.cap, 9))
        self._search()
        for _ in range(14):                                 # fate in equilibrium with position
            self._fate(6.0, cycle=False)
        for s in range(150):
            if s % 10 == 0:
                self._search()
            if s % 5 == 0:
                self._fate(0.5, cycle=False)
            self._move(0.1)
        # some cells are caught in the act from the first image on
        f = self.f
        ready = np.nonzero((f["c"][:n] > 0.5) & (f["pan"][:n] < 0.2))[0]
        for j in ready[self.rng.random(len(ready)) < 0.07]:
            self._enter_mitosis(j)
            f["mit"][j] = self.rng.uniform(0.0, T_ANA - 0.5)
            room = max(0.5 * f["h"][j] - 3.6, 0.5)
            f["sn"][j] = -0.9 * room * smooth01((f["mit"][j] + 2) / T_PLATE)
        self._search()
        self._volumes()

    # ── stepping ──────────────────────────────────────────────────────────

    def _search(self) -> None:
        f, n = self.f, self.n
        find_neighbours(n, f["pos"], f["nrm"], f["h"], self.i["org"], self.nb, self.nnb, self.ct, self.nct)
        bodies_near_cells(self.nb_, self.b["pos"], self.b_org, n, f["pos"], self.i["org"], self.blst, self.bcnt)
        self._stale = 0.0

    def _volumes(self) -> None:
        f = self.f
        shell_volume(self.n, f["pos"], f["nrm"], f["area"], f["mass"], self.i["org"], self.n_org,
                     self.mid, self.vol, self.surf)

    def _fate(self, dt: float, tf: float = 1.0, cycle: bool = True) -> None:
        f, c = self.f, self.cr
        clk = f["clk"] if cycle else f["clk"].copy()
        live_cells(self.n, dt, tf, f["pos"], f["act"], f["rnd"], f["wob"], f["pul"], self.kick, f["h"], f["mass"], f["c"],
                   f["tipz"], f["pan"], f["gob"], clk, f["spd"] * self.pace[self.i["org"]], f["mit"],
                   f["die"], f["sn"], self.i["org"], self.nb, self.nnb, self.dpref, self.hpref, self.stretch,
                   self.swell, self.wall, self.width, self.ncr, self.tip, c["zone"], c["mat"], self.cr_org)

    def _move(self, dt: float) -> None:
        f, n = self.f, self.n
        surface_and_normal(n, f["pos"], self.i["org"], self.cen, self.rad, self.amp, self.ncr, self.cr_org,
                           self.node, self.nrad, self.dist, self.grad)
        move_cells(n, dt, f["pos"], f["nrm"], f["act"], f["d"], f["area"], f["h"], f["mass"], f["mit"],
                   f["rnd"], f["wob"], self.i["uid"], self.i["sis"], self.nb, self.nnb, self.ct, self.nct,
                   self.dpref, self.hpref, self.stretch, self.dist, self.grad)

    def _enter_mitosis(self, j: int) -> None:
        """Chooses the spindle axis: in the plane of the epithelium."""
        f = self.f
        nrm = f["nrm"][j]
        v = np.cross(nrm, self.rng.normal(0, 1, 3))
        v *= 1.0 if (v * across(nrm[None])[0][0]).sum() >= 0 else -1.0     # on one side: turns, never flips
        f["axm"][j] = v / (np.sqrt((v * v).sum()) + 1e-9)
        f["mit"][j] = 0.0

    def step(self, dt: float, tf: float = 1.0) -> None:
        """Advances everything by ``dt``; ``tf`` is the metabolic rate (temperature)."""
        if dt <= 0:
            return
        m = max(1, int(math.ceil(dt / self.STEP - 1e-9)))
        for _ in range(m):
            self._substep(dt / m, tf)

    def _substep(self, dt: float, tf: float) -> None:
        self.time += dt
        self._stale += dt
        if self._stale >= self.REBUILD:
            self._search()
        n = self.n
        self.kick[:n] = self.rng.normal(0, 1, (n, 9))
        self._skeleton(dt, tf)
        self._fate(dt, tf)
        self._move(dt)
        self._bodies(dt, tf)
        self._events(dt, tf)

    def _skeleton(self, dt: float, tf: float) -> None:
        """Slow shape changes of the whole organoids: breathing, budding, swaying."""
        before = self.cen.copy(), self.rad.copy(), self.amp.copy(), self.node.copy(), self.nrad.copy()
        rng, c, k = self.rng, self.cr, self.ncr
        no = self.n_org
        # crypts mature, elongate, sway in the gel
        c["mat"][:k] = np.minimum(1.0, c["mat"][:k] + dt * tf / 45.0 * c["spd"][:k])
        n = self.n
        f = self.f
        org = self.i["org"][:n]
        loose = f["d"][:n] / np.maximum(self.dpref[:n] * self.stretch[:n], 1.0)    # > 1: too few cells
        for m in range(k):
            r2 = ((f["pos"][:n] - self.node[m, -1]) ** 2).sum(1)
            own = (r2 < 40.0 ** 2) & (org == self.cr_org[m])
            free = float(loose[own].mean()) if own.any() else 1.0
            c["feed"][m] += dt * (np.clip((1.22 - free) / 0.2, 0.0, 1.0) - c["feed"][m]) / 5.0
        left = np.clip(1.0 - c["len"][:k] / np.maximum(c["goal"][:k], 1.0), 0.0, 1.0)
        c["len"][:k] += dt * tf * 0.75 * c["feed"][:k] * np.sqrt(left) * c["mat"][:k] * c["spd"][:k]
        q = math.exp(-dt / 45.0)
        c["pull"][:k] = q * c["pull"][:k] + math.sqrt(1 - q * q) * 3.2 * rng.normal(0, 1, (k, 3))
        c["sway"][:k] += dt / 9.0 * (c["pull"][:k] - c["sway"][:k])
        # the wall of the body undulates; it wrinkles when the lumen has lost volume
        q = math.exp(-dt / 60.0)
        self.wave[:no] = q * self.wave[:no] + math.sqrt(1 - q * q) * rng.normal(0, 1, (no, 12))
        self.lump[:no] += dt / 12.0 * (self.wave[:no] - self.lump[:no])
        for o in range(no):
            absorbed = self._absorbed(o)
            own = (org == o) & (f["c"][:n] < 0.4)
            free = float(loose[own].mean()) if own.any() else 1.0
            self.body[o] = np.clip(self.body[o] * (1.0 + dt * 0.02 * np.clip(1.0 - free, -0.3, 0.3)),
                                   0.82 * self.rad0[o], 1.22 * self.rad0[o])
            self._wrinkle(o)
            # breathing: slow inflation; now and then the wall gives way and the lumen loses fluid
            if self.leak[o] > 0:
                self.leak[o] -= dt
                self.infl[o] -= dt * self.infl[o] / 4.0 * float(smooth01((12.0 - self.leak[o]) / 3.0))
            else:
                self.infl[o] += dt * tf * 0.0010 * rng.uniform(0.6, 1.4)
                if self.infl[o] > 0.035 and rng.random() < dt / 25.0:
                    self.leak[o] = 12.0
            self.swell[o] += dt * (self.infl[o] + self.secrete[o] - self.swell[o]) / 2.5
            self.rad[o] = self.body[o] * (1.0 - absorbed) * (1.0 + self.swell[o])
        self._nodes()
        push_crypts(k, dt, self.wall, self.cr_org, self.cr_par, c["len"], c["dev"], self.node, self.nrad, no, self.cen,
                    self.rad, self.cen)
        cen, rad, amp, node, nrad = before
        carry_cells(self.n, self.f["pos"], self.i["org"], cen, rad, amp, k, self.cr_org, node, nrad,
                    self.cen, self.rad, self.node)

    def _wrinkle(self, o: int) -> None:
        """Irregularity of the body: smoothed out by pressure, wrinkled when fluid is lost."""
        taut = float(np.clip(1.0 - self.swell[o] / 0.25, 0.25, 1.0))
        self.amp[o, :12] = (self.amp0[o, :12] + 0.010 * self.lump[o]) * (0.6 + 0.4 * taut)
        self.amp[o, 12] = (self.amp0[o, 12] + 0.06 * self._absorbed(o)) * taut
        self.amp[o, 13:] = self.amp0[o, 13:]

    def _absorbed(self, o: int) -> float:
        """Share of its radius a body has lost: villus cells between the crypts take up fluid."""
        k = self.ncr
        own = self.cr_org[:k] == o
        size = float(np.sum(self.cr["mat"][:k][own] * np.clip(self.cr["len"][:k][own] / 70.0, 0, 1.2)))
        return 0.13 * math.tanh(size / 4.0)

    def bud_somewhere(self, o: int = 0) -> bool:
        """Starts a new crypt in the largest free stretch of villus epithelium."""
        n, k = self.n, self.ncr
        idx = np.nonzero((self.i["org"][:n] == o) & (self.f["c"][:n] < 0.05))[0]
        if not len(idx):
            return False
        p = self.f["pos"][idx]
        gap = np.full(len(idx), 1e9)
        for m in np.nonzero(self.cr_org[:k] == o)[0]:
            for s in range(N_NODE):
                gap = np.minimum(gap, np.sqrt(((p - self.node[m, s]) ** 2).sum(1)))
        if gap.max() < 48:
            return False
        # prefer the plane under observation, where the student can see it happen
        gap = gap - 0.6 * np.abs(p[:, 2] - self.cen[o, 2]) + self.rng.uniform(0, 12, len(gap))
        u = p[int(np.argmax(gap))] - self.cen[o]
        return self._new_crypt(o, u / np.sqrt((u * u).sum()), 0.0, self.rng.uniform(45, 85), 0.0)

    def _bodies(self, dt: float, tf: float) -> None:
        m = self.nb_
        if not m:
            return
        b, f = self.b, self.f
        b["out"][:m] = np.minimum(1.0, b["out"][:m] + dt * tf / 9.0)
        b["rad"][:m] += dt * (b["goal"][:m] - b["rad"][:m]) / 5.0
        # nuclei of dying cells shrink into bright round pieces
        pyk = b["goal"][:m, None] * (0.38 + 0.25 * b["rnd"][:m, :1])
        b["nuc"][:m] += dt * (np.minimum(b["nuc"][:m], pyk) - b["nuc"][:m]) / 6.0
        b["spin"][:m] += dt * 0.03 * (b["rnd"][:m, 1] - 0.5)
        move_bodies(m, dt, b["pos"], b["vel"], b["rad"], b["age"], b["out"], b["mass"], self.b_org,
                    self.rng.normal(0, 1, (m, 3)), self.n, f["pos"], f["nrm"], f["h"], f["mass"],
                    self.blst, self.bcnt, self.mid)
        crowd = 1.0 + 3.0 * max(0.0, (m - 0.75 * MAX_BODIES) / (0.25 * MAX_BODIES))
        old = b["age"][:m] > b["life"][:m]
        b["age"][:m] += dt * (crowd - 1.0)
        b["mass"][:m] = np.where(old, b["mass"][:m] - dt / 30.0, b["mass"][:m])
        for j in np.nonzero(b["mass"][:m] <= 0.0)[0][::-1]:
            last = self.nb_ - 1
            for v in b.values():
                v[j] = v[last]
            self.b_org[j] = self.b_org[last]
            self.blst[j] = self.blst[last]
            self.bcnt[j] = self.bcnt[last]
            self.nb_ = last

    # ── births and deaths ─────────────────────────────────────────────────

    def _events(self, dt: float, tf: float) -> None:
        f, n, rng = self.f, self.n, self.rng
        mit, die = f["mit"][:n], f["die"][:n]
        org = self.i["org"][:n]
        # contact inhibition: a full organoid cycles slowly (rather than stopping cells at the last
        # step, which would release them in synchronous waves)
        full = np.array([np.sum(org == o) / max(self.n0[o], 1) for o in range(self.n_org)])
        pace = self.pace[:self.n_org]
        pace += min(dt * tf / 10.0, 1.0) * (np.clip((1.65 - full) / 0.6, 0.0, 1.0) - pace)
        loose = f["d"][:n] / np.maximum(self.dpref[:n] * self.stretch[:n], 1.0)
        # G2 -> M, held back where cells are squeezed
        ready = np.nonzero((f["clk"][:n] >= 1.0) & (mit < 0) & (die < 0) & (self.i["sis"][:n] < 0))[0]
        for j in ready:
            if rng.random() < dt * tf * 0.2 * smooth01((loose[j] - 0.80) / 0.14):
                self._enter_mitosis(j)
        before = self.next_uid, self.n
        for j in np.nonzero((mit >= T_ANA) & (self.i["sis"][:n] < 0) & (self.i["kid"][:n] < 1))[0]:
            self._split(j)
        done = np.nonzero(f["mit"][:self.n] >= T_END)[0]
        f["mit"][done] = -1.0
        f["clk"][done] = 0.0
        self.i["sis"][done] = -1
        self.i["kid"][done] = -1
        # villus cells are shed, most of all where they are crowded
        n = self.n
        loose = f["d"][:n] / np.maximum(self.dpref[:n] * self.stretch[:n], 1.0)
        rate = (1.0 - 0.9 * f["c"][:n]) * np.clip(np.exp(-14.0 * (loose - 0.98)), 0.05, 9.0) / 900.0 + 1 / 6000.0
        rate = rate * tf + self.kill * smooth01((1.45 - loose) / 0.35)      # survivors close the gaps
        hit = rng.random(n) < dt * rate
        for j in np.nonzero(hit & (f["die"][:n] < 0) & (f["mit"][:n] < 0) & (f["mass"][:n] > 0.99))[0]:
            self._shed(j)
        for j in np.nonzero(f["mass"][:self.n] <= 0.0)[0][::-1]:
            self._remove(j)
        if before != (self.next_uid, self.n):
            self._search()

    def _shed(self, j: int) -> None:
        """A cell starts to be squeezed out; its body now belongs to the lumen."""
        f = self.f
        f["die"][j] = 0.0
        w = nucleus_axes(f["h"][j], f["c"][j], f["d"][j], f["rnd"][j])
        self._add_body(int(self.i["org"][j]), f["pos"][j] + f["nrm"][j] * f["sn"][j], 2.4, goal=self.rng.uniform(3.4, 4.6),
                       life=self.rng.uniform(140, 380), dna=1.0, nuc=w, nrm=f["nrm"][j].copy(),
                       ecad=1.0, mass=1.0, tex=f["rnd"][j].copy(),
                       amp=float(chromatin_level(f["clk"][j], f["pan"][j], f["rnd"][j])))
        self.n_shed += 1

    def _split(self, j: int) -> None:
        """Anaphase: one particle becomes two that are still in the same place."""
        f, n = self.f, self.n
        if n >= self.cap:
            return
        for v in f.values():
            v[n] = v[j]
        for v in self.i.values():
            v[n] = v[j]
        self.nb[n] = self.nb[j]
        self.nnb[n] = self.nnb[j]
        self.ct[n] = self.ct[j]
        self.nct[n] = self.nct[j]
        self.dpref[n] = self.dpref[j]
        self.hpref[n] = self.hpref[j]
        self.stretch[n] = self.stretch[j]
        ax = f["axm"][j].copy()
        f["clk"][j] = f["clk"][n] = 0.0
        f["pos"][j] -= 0.06 * ax              # contact pressure moves them apart from here
        f["pos"][n] += 0.06 * ax
        f["axm"][n] = -ax
        f["rnd"][n, :4] = self.rng.random(4)     # own fate and size; looks are inherited, so nothing flips
        f["spd"][n] = 1.0 / self.rng.uniform(170.0, 310.0)
        self.i["uid"][n] = self.next_uid
        self.i["sis"][n] = self.i["uid"][j]
        self.i["sis"][j] = self.next_uid
        self.i["kid"][j] = self.i["kid"][n] = 1
        self.next_uid += 1
        self.n += 1
        self.n_div += 1

    def _remove(self, j: int) -> None:
        last = self.n - 1
        for v in self.f.values():
            v[j] = v[last]
        for v in self.i.values():
            v[j] = v[last]
        for v in (self.dpref, self.hpref, self.stretch):
            v[j] = v[last]
        self.n = last


def across(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two directions across the unit vectors ``n``.  They turn smoothly with ``n`` (except where it
    points straight down), so whatever is laid out in this frame never flips."""
    q = -1.0 / np.maximum(1.0 + n[:, 2], 1e-6)
    b = n[:, 0] * n[:, 1] * q
    return (np.stack([1.0 + n[:, 0] ** 2 * q, b, -n[:, 0]], 1),
            np.stack([b, 1.0 + n[:, 1] ** 2 * q, -n[:, 1]], 1))


def nucleus_axes(h, c, d, rnd):
    """Half axes (along the cell, and two across) of an interphase nucleus of constant volume."""
    a = np.clip(5.2 + 0.4 * c + 1.4 * (rnd[..., 5] - 0.5), 1.8, 0.36 * h)
    b = np.minimum(np.sqrt(68.0 * (0.85 + 0.3 * rnd[..., 6]) / a), 0.56 * d)
    e = 0.16 * (rnd[..., 7] - 0.5)
    return np.stack([a, b * (1.0 + e), b * (1.0 - e)], -1)


def chromatin_level(clk, pan, rnd):
    """DAPI brightness of an interphase nucleus: DNA content, compaction, cell type."""
    return (0.72 + 0.30 * rnd[..., 11]) * (1.0 + 0.18 * np.clip(clk, 0, 1)) * (1.0 - 0.22 * pan)
