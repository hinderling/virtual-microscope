"""Deformable, crawling, signalling *Dictyostelium* amoebae (Numba kernels).

Every cell that can be seen in any channel is one simulated amoeba; nothing is
decoration.  A cell is a short chain of soft beads (its *spine*, front to rear)
plus up to three pseudopods:

* **Volume** is conserved: a cell that stretches gets thinner, a cell that
  rounds up gets thicker (and therefore brighter in dark-field).
* **Crawling**: a pseudopod grows out of the front, sticks to the substrate and
  stays where it is while the body flows into it.  New pseudopods split off
  alternately to the left and to the right, which gives the typical zig-zag
  path.  The loser of a split is pulled back in.
* **Contacts** are solved in 3-D between beads.  On an open lawn all cells sit on
  the substrate and deflect each other; where many cells press inwards they
  climb on top of each other, and that pile *is* the mound.
* **Signalling** is a relay (Kessler & Levine 1993): extracellular cAMP diffuses
  and decays on a grid, a cell that senses enough of it fires, releases cAMP
  *from its rear* and is refractory for a while.  Target waves, spirals,
  annihilation of colliding waves and head-to-tail streams all follow from this.

Units are world pixels (= µm at 10x) and simulated seconds.  Biology is strongly
time-compressed (a cAMP pulse every ~10 s instead of every ~6 min) so that
students see aggregation within the first minute.
"""

from __future__ import annotations

import numpy as np
from numba import njit

K = 5    # spine beads per cell, 0 = front, K-1 = rear (uropod)
NP = 3   # pseudopod slots per cell

# ── Per-cell scalar columns of ``C`` ─────────────────────────────────────────
(
    C_R0,      # radius of the rounded-up cell (sets its volume)
    C_RAD,     # present mean bead radius (from volume and length)
    C_LEN,     # present resting length of the spine
    C_SPD,     # individual speed factor
    C_DEV,     # 0 = vegetative, 1 = fully aggregation competent
    C_CAMP,    # intracellular cAMP (what the biosensor reports)
    C_REL,     # cAMP release rate (smooth pulse)
    C_TSF,     # time since the cell last fired
    C_THR,     # individual threshold factor
    C_PERIOD,  # pacemaker period (0 = not a pacemaker)
    C_PTIM,    # pacemaker countdown
    C_GX, C_GY,      # remembered direction of the last cAMP wave (length = trust)
    C_SURGE,   # 0..1 chemotactic surge while a wave passes
    C_CRINGE,  # 0..1 rounding-up right at the wave front
    C_PX, C_PY,      # polarity (unit vector)
    C_AX, C_AY,      # smoothed active velocity
    C_VX, C_VY,      # smoothed real velocity
    C_AGG,     # 0..1 "is part of a mound" (smoothed)
    C_SIDE,    # side of the last pseudopod (+1 / -1)
    C_NEXT,    # time until the next pseudopod
    C_CX, C_CY, C_CZ,  # centroid
    C_MX, C_MY,      # inward pull / rotation set by the aggregate
    C_TX, C_TY, C_TZ,  # target position inside a slug
    C_SLUG,    # 0..1 "is part of a slug" (smoothed)
    C_DEAD,    # 1 = dead, rounded, only pushed around
    C_LIGHT,   # 0..1 bPAC illumination
    C_PRESS,   # contact pressure (smoothed)
    C_AGE,     # time since the cell entered the sample
    C_CLIMB,   # individual readiness to climb
    C_BASE,    # cAMP level the cell has adapted to
    C_COAT,    # 0..1 wrapped in the slime of a mound or slug (part of a tissue)
    C_BODY,    # 0..1 lies inside the smooth body of its mound or slug
    NC,
) = range(42)

# ── Pseudopod columns ────────────────────────────────────────────────────────
P_X, P_Y, P_S, P_MODE, P_T, P_DX, P_DY, P_BASE, P_LEN, NPC = range(10)
POD_IDLE, POD_GROW, POD_HOLD, POD_RETRACT = 0.0, 1.0, 2.0, 3.0

# Resting radii along the spine relative to the mean radius (blunt front,
# full belly, tapering uropod).
_W = np.array([0.92, 1.10, 1.12, 0.98, 0.72])


@njit(cache=True, nogil=True)
def _radius_from_volume(r0, length):
    """Radius of a capsule of given length that holds the volume of a sphere r0."""
    v = 4.0 / 3.0 * r0 * r0 * r0
    r = r0
    for _ in range(4):
        f = r * r * (length + 4.0 / 3.0 * r) - v
        df = 2.0 * r * length + 4.0 * r * r
        r -= f / df
    return r


@njit(cache=True, nogil=True)
def sort_beads(B, C, x0, y0, inv, nx, ny, start, idx, S):
    """Sort all spine beads into grid cells (``S``: x, y, z, radius, competence, body)."""
    n = B.shape[0]
    start[:] = 0
    m = n * K
    where = np.empty(m, np.int64)
    for i in range(n):
        for k in range(K):
            gx = min(max(int((B[i, k, 0] - x0) * inv), 0), nx - 1)
            gy = min(max(int((B[i, k, 1] - y0) * inv), 0), ny - 1)
            c = gy * nx + gx
            where[i * K + k] = c
            start[c + 1] += 1
    for c in range(nx * ny):
        start[c + 1] += start[c]
    fill = start[:-1].copy()
    for a in range(m):
        c = where[a]
        p = fill[c]
        fill[c] += 1
        idx[p] = a
        i = a // K
        k = a - i * K
        S[p, 0], S[p, 1], S[p, 2] = B[i, k, 0], B[i, k, 1], B[i, k, 2]
        S[p, 3] = C[i, C_RAD] * _W[k]
        S[p, 4] = C[i, C_DEV]
        S[p, 5] = C[i, C_BODY] * C[i, C_SLUG]


@njit(cache=True, nogil=True, fastmath=True)
def contacts(C, nx, ny, start, idx, S, corr, press):
    """Soft 3-D contacts and cell-cell adhesion between the beads of different cells.

    ``corr`` collects position corrections.  They are averaged over the contacts
    of a bead (weighted with the overlap), so a dense mound stays calm however
    many neighbours a cell has, and a new contact starts with zero weight.
    """
    corr[:] = 0.0
    press[:] = 0.0
    for gy in range(ny):
        for gx in range(nx):
            c = gy * nx + gx
            if start[c] == start[c + 1]:
                continue
            for pa in range(start[c], start[c + 1]):
                a = idx[pa]
                ia = a // K
                ax, ay, az, ra, da = S[pa, 0], S[pa, 1], S[pa, 2], S[pa, 3], S[pa, 4]
                inside = S[pa, 5] > 0.98
                # rest of this cell and the one to the right, then the row below
                for part in range(2):
                    if part == 0:
                        b0 = pa + 1
                        b1 = start[c + 2] if gx < nx - 1 else start[c + 1]
                    else:
                        if gy == ny - 1:
                            break
                        b0 = start[c + nx - (1 if gx > 0 else 0)]
                        b1 = start[c + nx + (2 if gx < nx - 1 else 1)]
                    for pb in range(b0, b1):
                        # cells deep in a slug hold their place in the tissue
                        if inside and S[pb, 5] > 0.98:
                            continue
                        dx = ax - S[pb, 0]
                        dy = ay - S[pb, 1]
                        dz = az - S[pb, 2]
                        rs = ra + S[pb, 3]
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 >= (rs + 2.2) * (rs + 2.2):
                            continue
                        b = idx[pb]
                        ib = b // K
                        if ib == ia:
                            continue
                        d = np.sqrt(d2) + 1e-6
                        ux, uy, uz = dx / d, dy / d, dz / d
                        if d < rs:
                            o = rs - d
                            # two cells squeezed on the same level: the readier
                            # climber slides on top
                            if o > 0.15 * rs:
                                uz += (0.35 * (C[ia, C_CLIMB] - C[ib, C_CLIMB])
                                       * max(C[ia, C_AGG], C[ib, C_AGG]))
                            w = o / rs
                            f = o * 0.5 * w
                            corr[a, 0] += ux * f
                            corr[a, 1] += uy * f
                            corr[a, 2] += uz * f
                            corr[a, 3] += w
                            corr[b, 0] -= ux * f
                            corr[b, 1] -= uy * f
                            corr[b, 2] -= uz * f
                            corr[b, 3] += w
                            press[ia] += w
                            press[ib] += w
                        else:
                            # adhesion (csA/cadA), smooth bump in the gap
                            q = (d - rs) / 2.2
                            f = 4.0 * q * (1.0 - q) * da * S[pb, 4]
                            corr[a, 4] -= ux * f
                            corr[a, 5] -= uy * f
                            corr[a, 6] += f
                            corr[b, 4] += ux * f
                            corr[b, 5] += uy * f
                            corr[b, 6] += f


@njit(cache=True, nogil=True)
def sort_cells(B, x0, y0, inv, nx, ny, head, nxt):
    """Coarse linked-list grid of the rear ends, for sensing neighbours."""
    head[:] = -1
    for i in range(B.shape[0]):
        gx = min(max(int((B[i, K - 1, 0] - x0) * inv), 0), nx - 1)
        gy = min(max(int((B[i, K - 1, 1] - y0) * inv), 0), ny - 1)
        c = gy * nx + gx
        nxt[i] = head[c]
        head[c] = i


@njit(cache=True, nogil=True)
def signal_step(h, C, B, field, spare, x0, y0, inv, D, decay, release,
                thr_lo, thr_hi, t_abs, t_rel, light_gain):
    """Relay of cAMP: sense, fire, release at the rear, diffuse, decay."""
    ny, nx = field.shape
    n = C.shape[0]
    for i in range(n):
        if C[i, C_DEAD] > 0.5:
            C[i, C_CAMP] += (0.0 - C[i, C_CAMP]) * (1.0 - np.exp(-h))
            continue
        fx = min(max((C[i, C_CX] - x0) * inv - 0.5, 0.0), nx - 1.001)
        fy = min(max((C[i, C_CY] - y0) * inv - 0.5, 0.0), ny - 1.001)
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        c00, c10 = field[iy, ix], field[iy, ix + 1]
        c01, c11 = field[iy + 1, ix], field[iy + 1, ix + 1]
        c = (c00 * (1 - tx) + c10 * tx) * (1 - ty) + (c01 * (1 - tx) + c11 * tx) * ty

        C[i, C_BASE] += (c - C[i, C_BASE]) * (1.0 - np.exp(-h / 2.5))
        C[i, C_TSF] += h
        t = C[i, C_TSF]
        fire = False
        if t > t_abs:
            u = min((t - t_abs) / t_rel, 1.0)
            thr = (thr_hi + (thr_lo - thr_hi) * u) * C[i, C_THR]
            # Freshly starved cells relay poorly; competence rises with every wave
            thr *= 1.35 - 0.80 * C[i, C_DEV]
            # adaptation: only a rise above the accustomed level counts, so a
            # crowd bathing in its own cAMP does not fire all the time
            fire = c - 0.92 * C[i, C_BASE] > thr or C[i, C_LIGHT] > 0.25
        if C[i, C_PERIOD] > 0.0:
            C[i, C_PTIM] -= h
            if C[i, C_PTIM] <= 0.0:
                C[i, C_PTIM] += C[i, C_PERIOD]
                fire = fire or t > 0.7 * t_abs
        if fire:
            C[i, C_TSF] = 0.0
            t = 0.0
            C[i, C_DEV] += (1.0 - C[i, C_DEV]) * 0.22

        # Smooth release pulse (~1.5 s), light keeps the cyclase on
        want = 0.0
        if t < 1.5 and C[i, C_AGE] + 1e-9 >= t:
            want = 1.0
        want = max(want, C[i, C_LIGHT])
        C[i, C_REL] += (want - C[i, C_REL]) * (1.0 - np.exp(-h * 4.0))
        rate = 3.4 if C[i, C_REL] > C[i, C_CAMP] else 0.75
        C[i, C_CAMP] += (C[i, C_REL] - C[i, C_CAMP]) * (1.0 - np.exp(-h * rate))

        # Direction sensing only on the rising flank ("back of the wave" is ignored)
        if t < 0.45 and t < C[i, C_AGE]:
            # compared over ~2 cell lengths, so that the wave counts and not
            # the nearest neighbour alone
            jx, jy = min(int(fx + 0.5), nx - 1), min(int(fy + 0.5), ny - 1)
            xl, xr, yu, yd = max(jx - 3, 0), min(jx + 3, nx - 1), max(jy - 3, 0), min(jy + 3, ny - 1)
            yp, yq, xp, xq = max(jy - 1, 0), min(jy + 1, ny - 1), max(jx - 1, 0), min(jx + 1, nx - 1)
            gx = (field[yp, xr] + field[jy, xr] + field[yq, xr]
                  - field[yp, xl] - field[jy, xl] - field[yq, xl]) / 3.0
            gy = (field[yd, xp] + field[yd, jx] + field[yd, xq]
                  - field[yu, xp] - field[yu, jx] - field[yu, xq]) / 3.0
            g = np.sqrt(gx * gx + gy * gy)
            if g > 0.05 * (c + 1e-3):
                # first come, first served: the cell trusts the flank that hit it,
                # not the cAMP it releases itself a moment later
                a = 1.0 - np.exp(-h * 9.0 * (1.0 - t / 0.45))
                C[i, C_GX] += (gx / g - C[i, C_GX]) * a
                C[i, C_GY] += (gy / g - C[i, C_GY]) * a
        fade = np.exp(-h / 11.0)
        C[i, C_GX] *= fade
        C[i, C_GY] *= fade

        fired = t < C[i, C_AGE]
        cringe = 1.0 if (t < 0.75 and fired) else 0.0
        surge = 1.0 if (0.6 < t < 4.6 and fired) else 0.0
        C[i, C_CRINGE] += (cringe - C[i, C_CRINGE]) * (1.0 - np.exp(-h * 3.5))
        C[i, C_SURGE] += (surge - C[i, C_SURGE]) * (1.0 - np.exp(-h * 1.6))

        # Release at the rear bead: the cell behind is led to this cell's tail
        amount = release * C[i, C_REL] * h + light_gain * C[i, C_LIGHT] * h
        if C[i, C_PERIOD] > 0.0:
            amount *= 4.0      # a pacemaker stands for the centre around it
        if amount > 0.0:
            fx = min(max((B[i, K - 1, 0] - x0) * inv - 0.5, 0.0), nx - 1.001)
            fy = min(max((B[i, K - 1, 1] - y0) * inv - 0.5, 0.0), ny - 1.001)
            ix, iy = int(fx), int(fy)
            tx, ty = fx - ix, fy - iy
            field[iy, ix] += amount * (1 - tx) * (1 - ty)
            field[iy, ix + 1] += amount * tx * (1 - ty)
            field[iy + 1, ix] += amount * (1 - tx) * ty
            field[iy + 1, ix + 1] += amount * tx * ty

    # Diffusion (explicit, sub-stepped for stability) and decay
    m = max(1, int(np.ceil(D * h * inv * inv / 0.2)))
    k = D * h * inv * inv / m
    loss = np.exp(-decay * h / m)
    src, dst = field, spare
    for _ in range(m):
        for y in range(ny):
            yu, yd = max(y - 1, 0), min(y + 1, ny - 1)
            for x in range(nx):
                xl, xr = max(x - 1, 0), min(x + 1, nx - 1)
                v = src[y, x]
                v += k * (src[yu, x] + src[yd, x] + src[y, xl] + src[y, xr] - 4.0 * v)
                # saturating phosphodiesterase keeps dense mounds from flooding the dish
                dst[y, x] = min(v * loss, 30.0)
        src, dst = dst, src
    if src is not field:
        field[:] = src


@njit(cache=True, nogil=True)
def crawl(h, B, C, P, U, x0, y0, inv, nx, ny, start, S, idx, cinv, cn, head, nxt, v0):
    """Pseudopods, polarity and active movement of every cell."""
    n = B.shape[0]
    for i in range(n):
        if C[i, C_DEAD] > 0.5:
            C[i, C_AX] = C[i, C_AY] = 0.0
            continue
        hx, hy, hz = B[i, 0, 0], B[i, 0, 1], B[i, 0, 2]
        px, py = C[i, C_PX], C[i, C_PY]
        dev, surge, cringe = C[i, C_DEV], C[i, C_SURGE], C[i, C_CRINGE]
        agg, slug = C[i, C_AGG], C[i, C_SLUG]
        rad = C[i, C_RAD]

        # ── Neighbours: nearest rear end in a cone ahead, and common direction ──
        fx = fy = alx = aly = 0.0
        if dev > 0.25 and slug < 0.5:
            best = 1e9
            cgx = min(max(int((hx - x0) * cinv), 0), cn - 1)
            cgy = min(max(int((hy - y0) * cinv), 0), cn - 1)
            for yy in range(max(cgy - 1, 0), min(cgy + 2, cn)):
                for xx in range(max(cgx - 1, 0), min(cgx + 2, cn)):
                    ib = head[yy * cn + xx]
                    while ib >= 0:
                        if ib != i and C[ib, C_DEAD] < 0.5:
                            ox, oy, oz = C[ib, C_CX] - C[i, C_CX], C[ib, C_CY] - C[i, C_CY], C[ib, C_CZ] - C[i, C_CZ]
                            near = 1.0 - (ox * ox + oy * oy + oz * oz) / 170.0
                            if near > 0.0:
                                alx += C[ib, C_VX] * near
                                aly += C[ib, C_VY] * near
                            dx = B[ib, K - 1, 0] - hx
                            dy = B[ib, K - 1, 1] - hy
                            d2 = dx * dx + dy * dy
                            if 1.0 < d2 < 361.0:
                                d = np.sqrt(d2)
                                cosa = (dx * px + dy * py) / d
                                same = C[ib, C_PX] * px + C[ib, C_PY] * py
                                if cosa > 0.35 and same > 0.0:
                                    score = d * (1.8 - cosa)
                                    if score < best:
                                        best = score
                                        fade = 1.0 - d / 19.0
                                        fx, fy = dx / d * fade, dy / d * fade
                        ib = nxt[ib]

        # ── Where the cell wants to go ──
        g = np.sqrt(C[i, C_GX] ** 2 + C[i, C_GY] ** 2)
        wg = (0.35 + 1.5 * surge) * dev
        wf = 1.5 * dev * min(1.0, 1.6 * g)
        calm = 1.0 - agg
        ux = 0.85 * px + calm * (wg * C[i, C_GX] + wf * fx) + agg * C[i, C_MX]
        uy = 0.85 * py + calm * (wg * C[i, C_GY] + wf * fy) + agg * C[i, C_MY]
        al = np.sqrt(alx * alx + aly * aly)
        if al > 1e-6:
            wa = (0.15 * dev + 0.55 * agg) * min(1.0, al * 0.25)
            ux += wa * alx / al
            uy += wa * aly / al
        un = np.sqrt(ux * ux + uy * uy) + 1e-9
        ux /= un
        uy /= un

        # ── Pseudopods ──
        quiet = max(agg, slug)
        C[i, C_NEXT] -= h * (0.75 + 0.7 * surge) * (1.0 - 0.9 * cringe)
        if C[i, C_NEXT] <= 0.0 and cringe < 0.35 and slug < 0.4:
            C[i, C_NEXT] = max(C[i, C_NEXT], -0.2) + 1.0 + 1.0 * U[i, 0]
            C[i, C_SIDE] = -C[i, C_SIDE] if U[i, 1] < 0.8 else C[i, C_SIDE]
            many = 2 if (U[i, 2] < 0.42 - 0.22 * dev * surge) else 1
            # Unpolarised cells also push out pods from their flanks
            flank = U[i, 3] < 0.40 * (1.0 - dev) ** 2
            for m in range(many):
                slot = -1
                for q in range(NP):
                    if P[i, q, P_MODE] == POD_IDLE:
                        slot = q
                        break
                if slot < 0:
                    break
                side = C[i, C_SIDE] * (1.0 if m == 0 else -1.0)
                spread = (0.62 - 0.34 * dev * min(1.0, g + 0.3 * surge)) * (0.7 + 0.6 * U[i, 4 + m])
                base = 0
                if flank and m == 1:
                    base = 1 + int(U[i, 6] * 2.99)
                    spread = 1.2 + 1.2 * U[i, 5]
                ca, sa = np.cos(side * spread), np.sin(side * spread)
                qx, qy = ux * ca - uy * sa, ux * sa + uy * ca
                P[i, slot, P_X] = B[i, base, 0] + qx * rad * 0.7
                P[i, slot, P_Y] = B[i, base, 1] + qy * rad * 0.7
                P[i, slot, P_S] = 0.0
                P[i, slot, P_MODE] = POD_GROW
                P[i, slot, P_T] = 0.0
                P[i, slot, P_DX], P[i, slot, P_DY] = qx, qy
                P[i, slot, P_BASE] = base
                P[i, slot, P_LEN] = (3.4 + 3.6 * U[i, 7]) * (1.0 - 0.55 * quiet) * (1.0 if m == 0 else 0.75) + rad

        dx = dy = 0.0
        for q in range(NP):
            mode = P[i, q, P_MODE]
            if mode == POD_IDLE:
                continue
            base = int(P[i, q, P_BASE])
            bx, by = B[i, base, 0], B[i, base, 1]
            P[i, q, P_T] += h
            ex, ey = P[i, q, P_X] - bx, P[i, q, P_Y] - by
            el = np.sqrt(ex * ex + ey * ey) + 1e-9
            along = ux * ex / el + uy * ey / el
            if mode == POD_GROW:
                # the tip bends a little towards the wanted direction while it grows
                bend = 1.0 - np.exp(-h * 0.8)
                P[i, q, P_DX] += (ux - P[i, q, P_DX]) * bend
                P[i, q, P_DY] += (uy - P[i, q, P_DY]) * bend
                qn = np.sqrt(P[i, q, P_DX] ** 2 + P[i, q, P_DY] ** 2) + 1e-9
                ve = (3.6 + 2.2 * surge) * (1.0 - 0.6 * quiet)
                # a tip that runs into another cell stalls and is given up
                blocked = 0.0
                tx, ty = P[i, q, P_X], P[i, q, P_Y]
                cgx = min(max(int((tx - x0) * inv), 0), nx - 1)
                cgy = min(max(int((ty - y0) * inv), 0), ny - 1)
                for yy in range(max(cgy - 1, 0), min(cgy + 2, ny)):
                    for b in range(start[yy * nx + max(cgx - 1, 0)], start[yy * nx + min(cgx + 1, nx - 1) + 1]):
                        if idx[b] // K == i:
                            continue
                        ox, oy, oz = tx - S[b, 0], ty - S[b, 1], hz - S[b, 2]
                        rr = S[b, 3] + 1.2
                        od2 = ox * ox + oy * oy + oz * oz
                        if od2 < rr * rr:
                            od = np.sqrt(od2) + 1e-6
                            over = 1.0 - od / rr
                            blocked = max(blocked, over)
                            P[i, q, P_X] += ox / od * over * 3.0 * h
                            P[i, q, P_Y] += oy / od * over * 3.0 * h
                ve *= max(0.0, 1.0 - 2.6 * blocked)
                P[i, q, P_X] += P[i, q, P_DX] / qn * ve * h
                P[i, q, P_Y] += P[i, q, P_DY] / qn * ve * h
                P[i, q, P_S] += (1.0 - 0.35 * quiet - P[i, q, P_S]) * (1.0 - np.exp(-h * 2.6))
                if el > P[i, q, P_LEN]:
                    P[i, q, P_MODE] = POD_HOLD
                    P[i, q, P_T] = 0.0
                elif blocked > 0.3 or P[i, q, P_T] > 2.6:
                    P[i, q, P_MODE] = POD_RETRACT
            elif mode == POD_HOLD:
                # stuck to the substrate; used up when the body has flowed into it
                if el < 0.9 * rad or P[i, q, P_T] > 3.0 or along < 0.1:
                    P[i, q, P_MODE] = POD_RETRACT
            else:
                # withdrawn at a limited speed that builds up; it thins out only
                # when it is almost back in the body
                back = min(h * (3.6 + 2.0 * cringe) * min(1.0, 0.15 + P[i, q, P_T] / 0.6) / el, 1.0)
                P[i, q, P_X] -= ex * back
                P[i, q, P_Y] -= ey * back
                P[i, q, P_S] *= np.exp(-h * (0.35 + 2.6 * min(max(1.9 - el / rad, 0.0), 1.0)))
                if P[i, q, P_S] < 0.02:
                    P[i, q, P_MODE] = POD_IDLE
                    P[i, q, P_S] = 0.0
            # a pod never tears off: if the body is carried away it lets go
            ex, ey = P[i, q, P_X] - bx, P[i, q, P_Y] - by
            el2 = np.sqrt(ex * ex + ey * ey) + 1e-9
            most = 1.15 * P[i, q, P_LEN]
            if el2 > most:
                pull = (1.0 - most / el2) * (1.0 - np.exp(-h * 8.0))
                P[i, q, P_X] -= ex * pull
                P[i, q, P_Y] -= ey * pull
                P[i, q, P_MODE] = POD_RETRACT
            if (cringe > 0.45 or slug > 0.5) and P[i, q, P_MODE] != POD_IDLE:
                P[i, q, P_MODE] = POD_RETRACT
            if P[i, q, P_MODE] == POD_RETRACT and mode != POD_RETRACT:
                P[i, q, P_T] = 0.0
            if P[i, q, P_MODE] == POD_GROW or P[i, q, P_MODE] == POD_HOLD:
                w = P[i, q, P_S] ** 2 * (0.15 + max(0.0, along) ** 2)
                dx += w * ex / el
                dy += w * ey / el

        # ── Active velocity of the front ──
        lead = np.sqrt(dx * dx + dy * dy)
        dx += 0.22 * ux
        dy += 0.22 * uy
        dn = np.sqrt(dx * dx + dy * dy) + 1e-9
        grip = min(1.0, 0.25 + 1.3 * lead)
        speed = v0 * C[i, C_SPD] * (0.42 + 0.18 * dev + 0.62 * surge * dev) * (1.0 - 0.8 * cringe)
        speed *= grip
        pull = np.sqrt(C[i, C_MX] ** 2 + C[i, C_MY] ** 2)
        speed = speed * calm + agg * v0 * 0.62 * C[i, C_SPD] * min(1.0, pull) * (0.75 + 0.35 * surge)
        wx, wy = speed * dx / dn, speed * dy / dn
        if agg > 0.02:
            wx += (ux * speed - wx) * agg
            wy += (uy * speed - wy) * agg
        if slug > 0.01:
            # inside a slug: keep the place in the moving body
            sx, sy = C[i, C_TX] - C[i, C_CX], C[i, C_TY] - C[i, C_CY]
            sl = np.sqrt(sx * sx + sy * sy) + 1e-9
            sv = min(sl * 0.55, 4.2)
            wx += (sx / sl * sv - wx) * slug
            wy += (sy / sl * sv - wy) * slug
        a = 1.0 - np.exp(-h * 3.0)
        C[i, C_AX] += (wx - C[i, C_AX]) * a
        C[i, C_AY] += (wy - C[i, C_AY]) * a

        # ── Polarity turns towards the way the front really goes ──
        a = 1.0 - np.exp(-h * (0.7 + 0.9 * agg + 1.2 * slug))
        an = np.sqrt(C[i, C_AX] ** 2 + C[i, C_AY] ** 2) + 1e-9
        qx = px + (C[i, C_AX] / an - px) * a
        qy = py + (C[i, C_AY] / an - py) * a
        qn = np.sqrt(qx * qx + qy * qy) + 1e-9
        C[i, C_PX], C[i, C_PY] = qx / qn, qy / qn

        # ── Body length: long and slender while surging, round when cringing ──
        want = (1.8 + 7.0 * dev * dev + 4.2 * dev * surge) * (C[i, C_R0] / 3.6)
        want *= (1.0 - 0.72 * cringe) * (1.0 - 0.42 * agg * (1.0 - slug))
        C[i, C_LEN] += (want - C[i, C_LEN]) * (1.0 - np.exp(-h * (1.1 + 2.2 * cringe)))


@njit(cache=True, nogil=True)
def relax(h, B, C, corr, press, gravity):
    """Move the beads: crawling, contact corrections, spine springs, substrate."""
    n = B.shape[0]
    ac = 1.0 - np.exp(-h * 7.0)
    asp = 1.0 - np.exp(-h * 14.0)
    ab = 1.0 - np.exp(-h * 3.0)
    ar = 1.0 - np.exp(-h * 1.6)
    sm = 1.0 - np.exp(-h * 2.0)
    for i in range(n):
        ox, oy = C[i, C_CX], C[i, C_CY]
        vx, vy = C[i, C_AX], C[i, C_AY]
        v = np.sqrt(vx * vx + vy * vy)
        slug = C[i, C_SLUG]
        # beads follow the bead in front of them, like water in its own channel
        lx, ly = B[i, 0, 0], B[i, 0, 1]
        B[i, 0, 0] += vx * h
        B[i, 0, 1] += vy * h
        for k in range(1, K):
            cx, cy = B[i, k, 0], B[i, k, 1]
            tx = lx - cx + 0.6 * C[i, C_PX]
            ty = ly - cy + 0.6 * C[i, C_PY]
            tn = np.sqrt(tx * tx + ty * ty) + 1e-9
            B[i, k, 0] += (tx / tn * v * (1.0 - slug) + vx * slug) * h
            B[i, k, 1] += (ty / tn * v * (1.0 - slug) + vy * slug) * h
            lx, ly = cx, cy
        # contacts
        for k in range(K):
            a = i * K + k
            w = corr[a, 3]
            s = 1.7 * ac / (0.12 + w)
            glue = 1.5 * h / (0.7 + corr[a, 6]) * (1.0 - slug)
            mx = corr[a, 0] * s + corr[a, 4] * glue
            my = corr[a, 1] * s + corr[a, 5] * glue
            mz = corr[a, 2] * s
            # viscous: nothing is squeezed out faster than ~6 µm per second
            slow = 1.0 / (1.0 + np.sqrt(mx * mx + my * my + mz * mz) / (6.0 * h + 1e-12))
            B[i, k, 0] += mx * slow
            B[i, k, 1] += my * slow
            B[i, k, 2] += mz * slow
        # spine length (twice, front to rear) and bending stiffness
        rest = C[i, C_LEN] / (K - 1)
        for _ in range(2):
            for k in range(1, K):
                dx = B[i, k - 1, 0] - B[i, k, 0]
                dy = B[i, k - 1, 1] - B[i, k, 1]
                dz = B[i, k - 1, 2] - B[i, k, 2]
                d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
                f = 0.5 * asp * (d - rest) / d
                B[i, k, 0] += dx * f
                B[i, k, 1] += dy * f
                B[i, k, 2] += dz * f
                B[i, k - 1, 0] -= dx * f
                B[i, k - 1, 1] -= dy * f
                B[i, k - 1, 2] -= dz * f
        for k in range(1, K - 1):
            for c in range(3):
                mid = 0.5 * (B[i, k - 1, c] + B[i, k + 1, c])
                m = (mid - B[i, k, c]) * ab * 0.5
                B[i, k, c] += m
                B[i, k - 1, c] -= 0.5 * m
                B[i, k + 1, c] -= 0.5 * m
        # the cortex does not fold up: a cell pushed together from the front
        # swings round instead of crumpling
        for span in range(2, K):
            least = (0.96 - 0.05 * (span - 2)) * span * rest
            for k in range(K - span):
                dx = B[i, k, 0] - B[i, k + span, 0] + 0.02 * C[i, C_PX]
                dy = B[i, k, 1] - B[i, k + span, 1] + 0.02 * C[i, C_PY]
                d = np.sqrt(dx * dx + dy * dy) + 1e-9
                if d < least:
                    f = min(0.5 * ab * (least - d), 2.2 * h) / d
                    B[i, k, 0] += dx * f
                    B[i, k, 1] += dy * f
                    B[i, k + span, 0] -= dx * f
                    B[i, k + span, 1] -= dy * f
        # sink to the substrate, never into it
        length = 0.0
        for k in range(K):
            r = C[i, C_RAD] * _W[k]
            if slug > 0.01:
                B[i, k, 2] += (C[i, C_TZ] - B[i, k, 2]) * (1.0 - np.exp(-h * 0.8)) * slug
            z = B[i, k, 2] - gravity * h * min(1.0, max(0.0, (B[i, k, 2] - r) * 0.5)) * (1.0 - slug)
            floor = 0.8 * r
            if z < floor:
                z += (floor - z) * (1.0 - np.exp(-h * 12.0))
            B[i, k, 2] = z
            if k > 0:
                length += np.sqrt(
                    (B[i, k, 0] - B[i, k - 1, 0]) ** 2
                    + (B[i, k, 1] - B[i, k - 1, 1]) ** 2
                    + (B[i, k, 2] - B[i, k - 1, 2]) ** 2
                )
        C[i, C_RAD] += (_radius_from_volume(C[i, C_R0], length) - C[i, C_RAD]) * ar
        cx = cy = cz = 0.0
        for k in range(K):
            cx += B[i, k, 0]
            cy += B[i, k, 1]
            cz += B[i, k, 2]
        C[i, C_CX], C[i, C_CY], C[i, C_CZ] = cx / K, cy / K, cz / K
        if h > 0.0:
            C[i, C_VX] += ((C[i, C_CX] - ox) / h - C[i, C_VX]) * sm
            C[i, C_VY] += ((C[i, C_CY] - oy) / h - C[i, C_VY]) * sm
        C[i, C_PRESS] += (press[i] - C[i, C_PRESS]) * sm
        C[i, C_AGE] += h
