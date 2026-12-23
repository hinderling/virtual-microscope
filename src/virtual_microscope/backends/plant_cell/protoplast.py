"""Living contents of a leaf layer: protoplasts, chloroplasts, nuclei, strands.

Everything lives in 3D.  A cell is a shallow box with rounded edges; its living
cytoplasm is only a thin film pressed against the inside of the box by the big
central vacuole.  Chloroplasts are lens-shaped discs lying flat in that film, so
the ones under the top face are seen from the face, the ones along the side
walls are seen edge-on, and those on the floor are out of focus.  No special
cases are drawn: the view follows from where a disc sits.

* **Cyclosis** - the film streams round the cell along the side walls, each cell
  with its own direction and vigour.  Every chloroplast has its own fluctuating
  grip on the actin tracks, so slow ones hold up fast ones; discs push, tilt and
  slide over each other.
* **Plasmolysis** - the protoplast is an elastic contour glued to the wall by
  adhesion sites of unequal strength.  When water leaves, the wall relaxes
  first; then the membrane peels off, corners first; the sites that still hold
  give it a scalloped, *concave* outline; as they fail it rounds up (*convex*).
  Hechtian strands keep connecting the old sites with the membrane.  Refilling
  runs the same mechanics backwards.

Plain first-order (overdamped) mechanics, integrated with sub-steps of at most
0.1 s: the behaviour per second does not depend on the caller's ``dt``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.plant_cell.leaf import N_CONTOUR, LeafLayer

MACRO_DT = 0.1          # largest sub-step for organelles (s)
CONTOUR_SUB = 4         # membrane sub-steps per organelle sub-step
EDGE_R = 9.0            # rounding radius of the cell box (world units)
N_STRANDS = 4           # transvacuolar strand slots per cell
N_HECHT = 26            # wall attachment sites per cell that can form a strand

TENSION = 5.0           # membrane line tension (1/s per vertex spacing)
MEMORY = 0.055          # the cortex remembers the shape of its cell (1/s)
PRESSURE = 46.0         # volume control (units/s per relative area error)
BENDING = 1.2           # keeps the membrane from forming cusps at the last bonds (1/s)
ADHESION = 6.5          # spring rate of an intact wall bond (1/s)
BOND_PULL = 9.0         # a bond cannot pull the membrane faster than this (units/s)


# ── Numba kernels ────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def _contour_frame(p, nrm):
    """Inward unit normals of one closed contour; returns (area, perimeter)."""
    n = p.shape[0]
    area = 0.0
    per = 0.0
    for i in range(n):
        a = i - 1 if i > 0 else n - 1
        b = i + 1 if i < n - 1 else 0
        tx = p[b, 0] - p[a, 0]
        ty = p[b, 1] - p[a, 1]
        ln = math.sqrt(tx * tx + ty * ty) + 1e-9
        nrm[i, 0] = -ty / ln
        nrm[i, 1] = tx / ln
        area += p[i, 0] * p[b, 1] - p[b, 0] * p[i, 1]
        per += math.sqrt((p[b, 0] - p[i, 0]) ** 2 + (p[b, 1] - p[i, 1]) ** 2)
    return 0.5 * area, per


@njit(cache=True, nogil=True, fastmath=True)
def _step_membrane(p, nrm, w, wn, bond, grip, bump, near, area0, lev, shrink, h):
    """One overdamped sub-step of a single protoplast contour."""
    n = p.shape[0]
    area, _ = _contour_frame(p, nrm)
    # Water loss first only takes the turgor out of the wall; beyond the
    # threshold the protoplast itself has to become smaller.
    x = (lev - 0.10) / 0.90
    x = 0.0 if x < 0.0 else x
    target = area0 * (1.0 - shrink * x)
    push = PRESSURE * (1.0 - area / target)
    push = max(-14.0, min(14.0, push))
    soft = x if x < 1.0 else 1.0
    push += 9.0 * max(0.0, 1.0 - 6.0 * soft)      # regained turgor fills the corners
    tens = TENSION * (0.10 + 0.90 * min(1.0, 4.0 * soft))
    bend = BENDING * min(1.0, 4.0 * soft)
    old_x, old_y = p[n - 1, 0], p[n - 1, 1]
    oldest_x, oldest_y = p[n - 2, 0], p[n - 2, 1]
    # Centres of cell and protoplast, for the weak pull towards a scaled-down cell
    wx = wy = qx = qy = 0.0
    for i in range(n):
        wx += w[i, 0]
        wy += w[i, 1]
        qx += p[i, 0]
        qy += p[i, 1]
    wx /= n
    wy /= n
    qx /= n
    qy /= n
    settle = max(0.0, 1.0 - lev / 0.08)
    mem = MEMORY * min(1.0, 4.0 * soft)
    size = math.sqrt(max(area, 1.0) / area0)
    first_x, first_y = p[0, 0], p[0, 1]
    second_x, second_y = p[1, 0], p[1, 1]
    for i in range(n):
        px, py = p[i, 0], p[i, 1]
        if i < n - 1:
            nx_x, nx_y = p[i + 1, 0], p[i + 1, 1]
        else:
            nx_x, nx_y = first_x, first_y
        if i < n - 2:
            nn_x, nn_y = p[i + 2, 0], p[i + 2, 1]
        elif i == n - 2:
            nn_x, nn_y = first_x, first_y
        else:
            nn_x, nn_y = second_x, second_y
        vx = tens * (old_x + nx_x - 2.0 * px)
        vy = tens * (old_y + nx_y - 2.0 * py)
        vx -= bend * (oldest_x + nn_x - 4.0 * (old_x + nx_x) + 6.0 * px)
        vy -= bend * (oldest_y + nn_y - 4.0 * (old_y + nx_y) + 6.0 * py)
        vx += mem * (qx + size * (w[i, 0] - wx) - px)
        vy += mem * (qy + size * (w[i, 1] - wy) - py)
        out = push + bump[i]
        vx -= out * nrm[i, 0]
        vy -= out * nrm[i, 1]
        gx, gy = w[i, 0] - px, w[i, 1] - py
        gap = math.sqrt(gx * gx + gy * gy)
        kb = bond[i] * min(ADHESION, BOND_PULL / (gap + 1e-9))
        vx += kb * gx
        vy += kb * gy
        # Bonds tear faster the further they are stretched, and re-form on contact
        tear = 0.035 * soft + 0.75 * soft * (gap / grip[i]) ** 2
        heal = 1.4 * (1.0 - soft) * math.exp(-gap * gap / 2.0)
        rate = tear + heal
        if rate > 0.0:
            eq = heal / rate
            bond[i] = eq + (bond[i] - eq) * math.exp(-rate * h)
        # Back in pond water the last folds are ironed flat against the wall
        pull = settle * min(2.0, 9.0 / (gap + 1e-9))
        vx = (1.0 - settle) * vx + pull * gx
        vy = (1.0 - settle) * vy + pull * gy
        p[i, 0] = px + h * vx
        p[i, 1] = py + h * vy
        oldest_x, oldest_y = old_x, old_y
        old_x, old_y = px, py
        # The wall is rigid: the membrane can never leave the lumen
        j = near[i]
        best = 1e18
        bj = j
        for k in range(-3, 4):
            m = (j + k) % n
            d = (p[i, 0] - w[m, 0]) ** 2 + (p[i, 1] - w[m, 1]) ** 2
            if d < best:
                best = d
                bj = m
        near[i] = bj
        depth = (p[i, 0] - w[bj, 0]) * wn[bj, 0] + (p[i, 1] - w[bj, 1]) * wn[bj, 1]
        if depth < 0.0 and best < 400.0:
            p[i, 0] -= depth * wn[bj, 0]
            p[i, 1] -= depth * wn[bj, 1]


@njit(cache=True, nogil=True, fastmath=True)
def _nearest(p, nrm, x, y, j0, span):
    """Closest point of a contour near vertex ``j0``: (depth, nx, ny, segment)."""
    n = p.shape[0]
    best = 1e18
    bj = j0
    bt = 0.0
    lo, hi = (-span, span + 1) if 2 * span < n else (0, n)
    for k in range(lo, hi):
        i = (j0 + k) % n
        j = i + 1 if i < n - 1 else 0
        ex, ey = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
        qx, qy = x - p[i, 0], y - p[i, 1]
        t = (qx * ex + qy * ey) / (ex * ex + ey * ey + 1e-12)
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        dx, dy = qx - t * ex, qy - t * ey
        d = dx * dx + dy * dy
        if d < best:
            best = d
            bj = i
            bt = t
    j = bj + 1 if bj < n - 1 else 0
    nx = (1.0 - bt) * nrm[bj, 0] + bt * nrm[j, 0]
    ny = (1.0 - bt) * nrm[bj, 1] + bt * nrm[j, 1]
    ln = math.sqrt(nx * nx + ny * ny) + 1e-9
    nx /= ln
    ny /= ln
    cx = (1.0 - bt) * p[bj, 0] + bt * p[j, 0]
    cy = (1.0 - bt) * p[bj, 1] + bt * p[j, 1]
    return (x - cx) * nx + (y - cy) * ny, nx, ny, bj


@njit(cache=True, nogil=True, fastmath=True)
def _bezier(g, q):
    a = (1.0 - q) * (1.0 - q)
    b = 2.0 * q * (1.0 - q)
    c = q * q
    x = a * g[0, 0] + b * g[1, 0] + c * g[2, 0]
    y = a * g[0, 1] + b * g[1, 1] + c * g[2, 1]
    z = a * g[0, 2] + b * g[1, 2] + c * g[2, 2]
    tx = 2.0 * (1.0 - q) * (g[1, 0] - g[0, 0]) + 2.0 * q * (g[2, 0] - g[1, 0])
    ty = 2.0 * (1.0 - q) * (g[1, 1] - g[0, 1]) + 2.0 * q * (g[2, 1] - g[1, 1])
    tz = 2.0 * (1.0 - q) * (g[1, 2] - g[0, 2]) + 2.0 * q * (g[2, 2] - g[1, 2])
    return x, y, z, tx, ty, tz


@njit(cache=True, nogil=True, fastmath=True)
def _step_organelles(
    h, noise, a0, a1, pos, vel, nrm3, psi, rad, thk, strain, ou, vig, home, held,
    seg, ride, rideq, p, pn, drift, hh, fdir, speed, sgeo, sstr, bump, disp, qt, full_search,
):
    """One sub-step for the organelles ``a0:a1`` of a single cell."""
    n = p.shape[0]
    keep = math.exp(-h / 0.45)          # speed changes take about half a second
    e_act, e_mot, e_wob = math.exp(-h / 7.0), math.exp(-h / 3.0), math.exp(-h / 2.6)
    s_act = math.sqrt(1.0 - e_act * e_act)
    s_mot = math.sqrt(1.0 - e_mot * e_mot)
    s_wob = math.sqrt(1.0 - e_wob * e_wob)
    relax_n = 1.0 - math.exp(-h / 0.8)
    relax_q = 1.0 - math.exp(-h / 1.1)
    for i in range(n):
        bump[i] *= math.exp(-h / 0.5)
    cx = cy = 0.0
    for i in range(n):
        cx += p[i, 0]
        cy += p[i, 1]
    cx /= n
    cy /= n
    inner = hh - EDGE_R

    for i in range(a0, a1):
        disp[i, 0] = disp[i, 1] = disp[i, 2] = 0.0
        qt[i, 0] = qt[i, 1] = 0.0
        ou[i, 0] = e_act * ou[i, 0] + s_act * noise[i, 0]
        ou[i, 1] = e_mot * ou[i, 1] + s_mot * noise[i, 1]
        ou[i, 2] = e_mot * ou[i, 2] + s_mot * noise[i, 2]
        ou[i, 3] = e_wob * ou[i, 3] + s_wob * noise[i, 3]
        ou[i, 4] = e_wob * ou[i, 4] + s_wob * noise[i, 4]
        ou[i, 5] = e_mot * ou[i, 5] + s_mot * noise[i, 5]

    # Discs collide: two lenses touch at a distance that depends on whether they
    # meet rim to rim or lie on top of each other.
    for i in range(a0, a1):
        for j in range(i + 1, a1):
            rx = pos[i, 0] - pos[j, 0]
            ry = pos[i, 1] - pos[j, 1]
            reach = rad[i] + rad[j]
            if rx > reach or rx < -reach or ry > reach or ry < -reach:
                continue
            rz = pos[i, 2] - pos[j, 2]
            if rz > reach or rz < -reach:
                continue
            dot = nrm3[i, 0] * nrm3[j, 0] + nrm3[i, 1] * nrm3[j, 1] + nrm3[i, 2] * nrm3[j, 2]
            sg = 1.0 if dot >= 0.0 else -1.0
            mx = nrm3[i, 0] + sg * nrm3[j, 0]
            my = nrm3[i, 1] + sg * nrm3[j, 1]
            mz = nrm3[i, 2] + sg * nrm3[j, 2]
            ml = math.sqrt(mx * mx + my * my + mz * mz) + 1e-9
            mx /= ml
            my /= ml
            mz /= ml
            rn = rx * mx + ry * my + rz * mz
            tx, ty, tz = rx - rn * mx, ry - rn * my, rz - rn * mz
            r_t = 0.95 * reach
            r_n = thk[i] + thk[j]
            r_n += (r_t - r_n) * 0.7 * (1.0 - abs(dot))
            f2 = (tx * tx + ty * ty + tz * tz) / (r_t * r_t) + rn * rn / (r_n * r_n)
            if f2 >= 1.0:
                continue
            f = math.sqrt(f2) + 1e-6
            gx = tx / (r_t * r_t) + rn * mx / (r_n * r_n)
            gy = ty / (r_t * r_t) + rn * my / (r_n * r_n)
            gz = tz / (r_t * r_t) + rn * mz / (r_n * r_n)
            gl = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
            gx /= gl
            gy /= gl
            gz /= gl
            mag = 3.6 * h * (1.0 - f) * min(r_t, 12.0)
            wi = rad[j] ** 2 / (rad[i] ** 2 + rad[j] ** 2)
            disp[i, 0] += mag * wi * gx
            disp[i, 1] += mag * wi * gy
            disp[i, 2] += mag * wi * gz
            disp[j, 0] -= mag * (1.0 - wi) * gx
            disp[j, 1] -= mag * (1.0 - wi) * gy
            disp[j, 2] -= mag * (1.0 - wi) * gz
            # Pressed flat against the neighbour, longer across the contact
            c2 = gx * gx - gy * gy
            s2 = 2.0 * gx * gy
            sq = 0.55 * (1.0 - f)
            qt[i, 0] -= sq * c2
            qt[i, 1] -= sq * s2
            qt[j, 0] -= sq * c2
            qt[j, 1] -= sq * s2

    for i in range(a0, a1):
        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]
        span = n if full_search else 5
        d, nx, ny, sj = _nearest(p, pn, x, y, seg[i], span)
        seg[i] = sj
        # Where in the box?  Depth below the surface and direction into the cell.
        zs = 1.0 if z >= 0.0 else -1.0
        qx, qz = EDGE_R - d, abs(z) - inner
        if qx > 0.0 and qz > 0.0:
            r = math.sqrt(qx * qx + qz * qz) + 1e-9
            s = EDGE_R - r
            ix, iy, iz = nx * qx / r, ny * qx / r, -zs * qz / r
        elif qx > 0.0 or d < hh - abs(z):
            s = d
            ix, iy, iz = nx, ny, 0.0
        else:
            s = hh - abs(z)
            ix, iy, iz = 0.0, 0.0, -zs
        side = math.sqrt(ix * ix + iy * iy)
        lie = thk[i] + 0.7                      # resting depth: half a disc plus the film
        act = vig[i] * (0.10 + 1.25 / (1.0 + math.exp(-1.5 * ou[i, 0])))
        tx, ty = -ny * -fdir, nx * -fdir        # stream direction along the wall

        if ride[i] >= 0:
            k = ride[i]
            bx, by, bz, ux, uy, uz = _bezier(sgeo[k], rideq[i])
            ul = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-6
            v = 0.75 * speed * (0.35 + act)
            vx = v * ux / ul + max(-9.0, min(9.0, 1.2 * (bx - x)))
            vy = v * uy / ul + max(-9.0, min(9.0, 1.2 * (by - y)))
            vz = v * uz / ul + max(-6.0, min(6.0, 1.2 * (bz - z)))
            rideq[i] += h * v / ul
            if rideq[i] > 0.94 or sstr[k] < 0.35:
                ride[i] = -1
        elif held[i] > 0:
            # A nucleus slung in the middle of the vacuole by its strands
            vx = 0.25 * (cx + 5.0 * ou[i, 1] - x)
            vy = 0.25 * (cy + 4.0 * ou[i, 2] - y)
            vz = 0.25 * (-0.15 * hh - z)
        else:
            u = speed * act * (0.05 + 0.95 * side * side) * math.exp(-max(s - lie - 1.0, 0.0) / 6.0)
            face = 1.0 - side
            vx = u * tx + (0.9 * face + 0.25) * ou[i, 1] * min(1.0, vig[i] + 0.2)
            vy = u * ty + (0.9 * face + 0.25) * ou[i, 2] * min(1.0, vig[i] + 0.2)
            vz = 0.55 * ou[i, 5] * side * vig[i]
            if home[i] == 0:
                vx -= 1.1 * face * nx * vig[i]
                vy -= 1.1 * face * ny * vig[i]
            else:
                vx += 1.0 * side * nx
                vy += 1.0 * side * ny
                vz += 1.3 * side * home[i]
            # The vacuole presses stragglers back into the film
            back = 0.75 * max(0.0, min(s - lie, 7.0))
            vx -= back * ix
            vy -= back * iy
            vz -= back * iz
        vel[i, 0] = vx + (vel[i, 0] - vx) * keep
        vel[i, 1] = vy + (vel[i, 1] - vy) * keep
        vel[i, 2] = vz + (vel[i, 2] - vz) * keep

        mx, my, mz = disp[i, 0], disp[i, 1], disp[i, 2]
        # A swelling or shrinking protoplast takes its contents along
        carry = math.exp(-max(d - lie, 0.0) / 26.0)
        cax = carry * drift[sj, 0]
        cay = carry * drift[sj, 1]
        if s < lie:                              # pressed against the membrane
            over = (lie - s) * (1.0 - math.exp(-9.0 * h))
            mx += over * ix
            my += over * iy
            mz += over * iz
            if side > 0.5:
                b = min(3.0 * (lie - s), 8.0)
                for k in range(-1, 3):
                    bump[(sj + k) % n] = max(bump[(sj + k) % n], b)
        ml = math.sqrt(mx * mx + my * my + mz * mz)
        lim = 9.0 * h
        if ml > lim:
            mx *= lim / ml
            my *= lim / ml
            mz *= lim / ml
        pos[i, 0] = x + h * vel[i, 0] + mx + cax
        pos[i, 1] = y + h * vel[i, 1] + my + cay
        pos[i, 2] = z + h * vel[i, 2] + mz

        # The disc settles flat into the film, wobbling a little
        if held[i] == 0 and ride[i] < 0:
            jx, jy, jz = ix, iy, iz
        else:
            jx, jy, jz = nrm3[i, 0], nrm3[i, 1], nrm3[i, 2]
        if jx * nrm3[i, 0] + jy * nrm3[i, 1] + jz * nrm3[i, 2] < 0.0:
            jx, jy, jz = -jx, -jy, -jz
        jx += 0.20 * ou[i, 3]
        jy += 0.20 * ou[i, 4]
        jz += 0.12 * (ou[i, 3] - ou[i, 4])
        kx = nrm3[i, 0] + relax_n * (jx - nrm3[i, 0])
        ky = nrm3[i, 1] + relax_n * (jy - nrm3[i, 1])
        kz = nrm3[i, 2] + relax_n * (jz - nrm3[i, 2])
        kl = math.sqrt(kx * kx + ky * ky + kz * kz) + 1e-9
        nrm3[i, 0], nrm3[i, 1], nrm3[i, 2] = kx / kl, ky / kl, kz / kl
        psi[i] += h * (0.22 * ou[i, 5] * (0.3 + act) * vig[i])
        for k in range(2):
            t = max(-0.20, min(0.20, qt[i, k]))
            strain[i, k] += relax_q * (t - strain[i, k])


@njit(cache=True, nogil=True)
def _advance(
    n_macro, h, noise, off, pos, vel, nrm3, psi, rad, thk, strain, ou, vig, home, held,
    seg, ride, rideq, p, pn, w, wn, bond, grip, bump, near, area0, lev0, lev1, shrink,
    moving, hh, fdir, speed, sgeo, sstr, disp, qt,
):
    """Advance membranes and organelles of every cell together."""
    nc = p.shape[0]
    drift = np.zeros((p.shape[1], 2))
    for m in range(n_macro):
        for c in range(nc):
            drift[:] = 0.0
            if moving[c]:
                drift[:] = -p[c]
                for k in range(CONTOUR_SUB):
                    t = (m + (k + 1.0) / CONTOUR_SUB) / n_macro
                    lev = lev0[c] + (lev1[c] - lev0[c]) * t
                    _step_membrane(
                        p[c], pn[c], w[c], wn[c], bond[c], grip[c], bump[c], near[c],
                        area0[c], lev, shrink[c], h / CONTOUR_SUB,
                    )
                _contour_frame(p[c], pn[c])
                drift += p[c]
            lev = lev0[c] + (lev1[c] - lev0[c]) * (m + 1.0) / n_macro
            _step_organelles(
                h, noise[m], off[c], off[c + 1], pos, vel, nrm3, psi, rad, thk, strain,
                ou, vig, home, held, seg, ride, rideq, p[c], pn[c], drift,
                hh[c] * (1.0 - 0.16 * lev), fdir[c], speed[c], sgeo[c], sstr[c], bump[c],
                disp, qt, m == 0,
            )


@njit(cache=True, nogil=True, fastmath=True)
def _place_granules(out, cell, path, s, off, z, p, pn, sgeo, sstr, centre, jit):
    """World positions (x, y, z, visibility) of the small streaming granules."""
    n = p.shape[1]
    for i in range(cell.shape[0]):
        c = cell[i]
        vis = 1.0
        if path[i] == -1:
            f = s[i] % n
            j = int(f)
            t = f - j
            j = j % n
            k = j + 1 if j < n - 1 else 0
            x = (1 - t) * p[c, j, 0] + t * p[c, k, 0] + off[i] * ((1 - t) * pn[c, j, 0] + t * pn[c, k, 0])
            y = (1 - t) * p[c, j, 1] + t * p[c, k, 1] + off[i] * ((1 - t) * pn[c, j, 1] + t * pn[c, k, 1])
            zz = z[i]
        elif path[i] >= 0:
            q = s[i] % 1.0
            x, y, zz, tx, ty, tz = _bezier(sgeo[c, path[i]], q)
            vis = sstr[c, path[i]] * min(1.0, 8.0 * q * (1.0 - q))
        else:
            x = centre[c, 0] + off[i]
            y = centre[c, 1] + z[i]
            zz = s[i]
        out[i, 0] = x + jit[i, 0]
        out[i, 1] = y + jit[i, 1]
        out[i, 2] = zz
        out[i, 3] = vis


# ── One living layer ─────────────────────────────────────────────────────────


class LivingSheet:
    """All protoplasts of one :class:`LeafLayer` and everything inside them.

    Organelle arrays are flat; ``off[c]:off[c+1]`` belong to cell ``c`` and the
    first entry of each cell is its nucleus.  ``pos[:, 2]`` is the height above
    the cell's mid-plane, which itself sits at ``z0`` in the leaf.
    """

    def __init__(
        self,
        layer: LeafLayer,
        rng: np.random.Generator,
        *,
        z0: float,
        half_depth: tuple[float, float],
        chloroplasts: tuple[int, int],
        radius: tuple[float, float],
        dead_cells: int = 0,
        world: float = 512.0,
    ):
        self.layer = layer
        self.rng = rng
        c = layer.n_cells
        n = N_CONTOUR
        rel_area = layer.area / np.median(layer.area)

        self.wall = layer.lumen.copy()
        self.wall_normal = layer.normal.copy()
        self.p = layer.lumen.copy()
        self.pn = layer.normal.copy()
        self.bond = np.ones((c, n))
        self.bump = np.zeros((c, n))
        self.near = np.tile(np.arange(n), (c, 1))
        # Adhesion strength: patchy along the wall, weak in the corners
        patch = rng.standard_normal((c, n))
        spec = np.fft.rfft(patch, axis=1) * np.exp(-0.5 * (np.arange(n // 2 + 1) / 9.0) ** 2)
        patch = np.fft.irfft(spec, n, axis=1)
        patch /= patch.std(axis=1, keepdims=True)
        self.grip = np.clip(3.2 * np.exp(0.85 * patch) * (1.0 - 0.75 * layer.corner), 0.6, 12.0)
        self.level = np.zeros(c)
        self._stage = np.zeros(c)          # osmolarity outside this cell, lags the bath
        self.shrink = rng.uniform(0.46, 0.64, c)
        # Solution enters from the left; every cell has its own permeability
        front = np.clip(layer.centre[:, 0] / world, 0.0, 1.0)
        self.uptake = np.exp(rng.normal(0.0, 0.14, c)) * (1.28 - 0.46 * front)
        self.half_depth = rng.uniform(*half_depth, c)
        self.z0 = z0 + rng.normal(0.0, 0.7, c)

        self.alive = np.ones(c, dtype=bool)
        self.vigour = np.ones(c)
        if dead_cells:
            inside = np.where(np.all((layer.centre > 0.12 * world) & (layer.centre < 0.88 * world), axis=1))[0]
            for d in rng.choice(inside, min(dead_cells, len(inside)), replace=False):
                self.alive[d] = False
        self.fdir = rng.choice([-1.0, 1.0], c)
        self.speed = np.clip(rng.lognormal(np.log(8.0), 0.40, c), 2.0, 15.0)
        self.speed[rng.random(c) < 0.08] *= 0.2

        # Organelles
        count = np.clip(rng.uniform(*chloroplasts, c) * np.sqrt(rel_area), 12, 110).astype(int)
        self.n_chloro = count
        self.off = np.concatenate(([0], np.cumsum(count + 1))).astype(np.int64)
        m = int(self.off[-1])
        self.cell = np.repeat(np.arange(c), count + 1)
        self.is_nucleus = np.zeros(m, dtype=bool)
        self.is_nucleus[self.off[:-1]] = True
        size = np.clip(rng.lognormal(0.0, 0.13, m), 0.68, 1.36)
        self.rad = rng.uniform(*radius, c)[self.cell] * size
        self.thk = self.rad * rng.uniform(0.34, 0.46, m)
        self.rad[self.is_nucleus] = rng.uniform(9.0, 11.5, c)
        self.thk[self.is_nucleus] = self.rad[self.is_nucleus] * rng.uniform(0.50, 0.66, c)
        self.shape_id = rng.integers(0, 1 << 20, m)
        self.pigment = np.clip(rng.normal(1.0, 0.15, m) * rng.normal(1.0, 0.09, c)[self.cell], 0.55, 1.5)
        # Flat, old plastids show a weak outline, plump ones a strong one
        self.outline = rng.uniform(0.45, 1.0, m)
        self.vig = np.clip(rng.normal(0.85, 0.25, m), 0.2, 1.5)
        self.vig[rng.random(m) < 0.12] *= 0.15          # stuck to the cortex
        self.vig[self.is_nucleus] = 0.22
        self.vig[~self.alive[self.cell]] = 0.0

        in_belt = np.clip(rng.normal(0.66, 0.16, c), 0.25, 0.92)
        pick = rng.random(m)
        belt = in_belt[self.cell]
        self.home = np.where(pick < belt, 0, np.where(pick < belt + 0.62 * (1.0 - belt), 1, -1)).astype(np.int64)
        self.home[self.is_nucleus] = 0
        self.held = np.zeros(m, dtype=np.int64)
        slung = (rng.random(c) < 0.24) & self.alive
        self.held[self.off[:-1][slung]] = 1

        self.seg = rng.integers(0, n, m)
        self.pos = np.zeros((m, 3))
        self.vel = np.zeros((m, 3))
        w, wn = self.wall[self.cell, self.seg], self.wall_normal[self.cell, self.seg]
        hh = self.half_depth[self.cell]
        t = rng.random(m)[:, None]
        mid = layer.centre[self.cell]
        lay = (self.thk + 1.0)[:, None]
        side = w + wn * lay
        face = (w + wn * (EDGE_R + 2.0)) * t + mid * (1.0 - t)
        self.pos[:, :2] = np.where((self.home == 0)[:, None], side, face)
        self.pos[:, 2] = np.where(
            self.home == 0, rng.uniform(-0.72, 0.72, m) * hh, self.home * (hh - self.thk - 1.0)
        )
        self.pos[self.held > 0, :2] = mid[self.held > 0]
        # In a dead cell the contents have collapsed into a few loose clumps
        for d in np.where(~self.alive)[0]:
            i = np.arange(self.off[d], self.off[d + 1])
            clump = layer.centre[d] + rng.normal(0.0, 0.17, (3, 2)) * layer.length[d]
            self.pos[i, :2] = clump[rng.integers(0, 3, len(i))] + rng.normal(0.0, 11.0, (len(i), 2))
            self.home[i] = np.where(rng.random(len(i)) < 0.6, -1, 1)
            self.pos[i, 2] = rng.uniform(-0.8, 0.5, len(i)) * self.half_depth[d]
            self.rad[i] *= 1.08
        self.nrm3 = np.zeros((m, 3))
        self.nrm3[:, :2] = np.where((self.home == 0)[:, None], wn, 0.0)
        self.nrm3[:, 2] = np.where(self.home == 0, 0.0, 1.0)
        sl = self.held > 0
        self.nrm3[sl] = [0.0, 0.0, 1.0]
        self.psi = rng.uniform(0.0, 2.0 * np.pi, m)
        self.strain = np.zeros((m, 2))
        self.ou = rng.standard_normal((m, 6))
        self.ride = np.full(m, -1, dtype=np.int64)
        self.rideq = np.zeros(m)
        self._disp = np.zeros((m, 3))
        self._qt = np.zeros((m, 2))
        self.nucleolus = rng.normal(0.0, 0.28, (c, 3))

        # Transvacuolar strands
        self.s_ends = np.zeros((c, N_STRANDS, 2))
        self.s_z = np.zeros((c, N_STRANDS, 3))
        self.s_bow = np.zeros((c, N_STRANDS, 2))
        self.s_on = np.zeros((c, N_STRANDS), dtype=bool)
        self.s_str = np.zeros((c, N_STRANDS))
        self.s_want = np.clip(rng.poisson(1.6, c), 0, N_STRANDS)
        self.s_want[slung] = N_STRANDS
        self.s_want[~self.alive] = 0
        self.slung = slung
        self.s_ou = rng.standard_normal((c, N_STRANDS, 2))
        for k in range(N_STRANDS):
            self._seed_strands(np.arange(c), np.full(c, k))
            self.s_on[:, k] = k < self.s_want
        self.s_str[:] = self.s_on
        self.s_geo = np.zeros((c, N_STRANDS, 3, 3))
        self._update_strand_geometry()

        # Small granules (mitochondria, spherosomes) that make the stream visible
        g_belt, g_strand, g_vac = 64, 8, 5
        cells = np.arange(c)
        kinds = np.concatenate([
            np.full(g_belt, -1), np.repeat(np.arange(N_STRANDS), g_strand), np.full(g_vac, -2),
        ])
        self.g_cell = np.repeat(cells, len(kinds))
        self.g_path = np.tile(kinds, c)
        g = len(self.g_cell)
        gz = 0.8 * self.half_depth[self.g_cell]
        self.g_s = np.where(self.g_path == -1, rng.uniform(0, n, g), rng.random(g))
        self.g_off = rng.uniform(1.0, 5.5, g)
        self.g_z = rng.uniform(-1.0, 1.0, g) * gz
        vac = self.g_path == -2
        self.g_off[vac] = rng.normal(0.0, 0.22, vac.sum()) * layer.width[self.g_cell[vac]]
        self.g_z[vac] = rng.normal(0.0, 0.22, vac.sum()) * layer.width[self.g_cell[vac]]
        self.g_s[vac] = rng.uniform(-0.6, 0.6, vac.sum()) * gz[vac]
        self.g_size = np.clip(rng.lognormal(np.log(0.75), 0.3, g), 0.4, 1.5)
        self.g_size[vac & (rng.random(g) < 0.75)] = 0.0       # few cells carry crystals
        self.g_rate = np.clip(rng.normal(1.25, 0.45, g), 0.1, 2.6)
        self.g_jit = rng.standard_normal((g, 2))
        self.g_ou = rng.standard_normal(g)
        self.granules = np.zeros((g, 4))

        # Hechtian strands: thin membrane tethers left behind at attachment sites
        self.h_site = np.sort(np.argsort(rng.random((c, n)), axis=1)[:, :N_HECHT], axis=1)
        self.h_len0 = rng.uniform(16.0, 60.0, (c, N_HECHT))
        self.h_ok = np.ones((c, N_HECHT))
        self.h_wave = rng.standard_normal((c, N_HECHT))
        self._place_granules()

    # ── strands ──────────────────────────────────────────────────────────────

    def _seed_strands(self, cells: np.ndarray, slots: np.ndarray) -> None:
        """Give (invisible) strand slots a new pair of anchor points."""
        m = len(cells)
        if m == 0:
            return
        r = self.rng
        a = r.uniform(0.0, N_CONTOUR, m)
        self.s_ends[cells, slots, 0] = a
        self.s_ends[cells, slots, 1] = a + N_CONTOUR * r.uniform(0.30, 0.70, m)
        hh = self.half_depth[cells]
        self.s_z[cells, slots] = r.uniform(-0.55, 0.55, (m, 3)) * hh[:, None]
        self.s_bow[cells, slots] = r.normal(0.0, 9.0, (m, 2))

    def _at(self, s: np.ndarray, inset: float) -> np.ndarray:
        """Points of every cell's protoplast contour at float vertex index ``s`` (C, k)."""
        c = np.arange(len(s))[:, None]
        i = np.floor(s).astype(int)
        t = (s - i)[..., None]
        i %= N_CONTOUR
        j = (i + 1) % N_CONTOUR
        q = self.p + inset * self.pn
        return (1.0 - t) * q[c, i] + t * q[c, j]

    def _update_strand_geometry(self) -> None:
        g = self.s_geo
        a, b = self._at(self.s_ends[:, :, 0], 2.0), self._at(self.s_ends[:, :, 1], 2.0)
        nuc = self.pos[self.off[:-1]]
        g[:, :, 0, :2] = a
        g[:, :, 2, :2] = np.where(self.slung[:, None, None], nuc[:, None, :2], b)
        g[:, :, 0, 2] = self.s_z[:, :, 0]
        g[:, :, 2, 2] = np.where(self.slung[:, None], nuc[:, None, 2], self.s_z[:, :, 1])
        g[:, :, 1, :2] = 0.5 * (g[:, :, 0, :2] + g[:, :, 2, :2]) + self.s_bow + 3.5 * self.s_ou
        g[:, :, 1, 2] = self.s_z[:, :, 2]

    def _step_strands(self, dt: float) -> None:
        r = self.rng
        live = self.alive[:, None] & (self.level[:, None] < 0.35)
        n_on = self.s_on.sum(axis=1)
        u = r.random(self.s_on.shape)
        fade = self.s_on & ((u < -math.expm1(-dt / 55.0)) | ~live)
        self.s_on[fade & ~(self.slung[:, None] & live)] = False
        gone = ~self.s_on & (self.s_str < 0.02)
        missing = (self.s_want - n_on)[:, None] > 0
        new = gone & missing & live & (u < -math.expm1(-dt / 9.0))
        cells, slots = np.nonzero(new)
        self._seed_strands(cells, slots)
        self.s_on[cells, slots] = True
        self.s_str += (self.s_on - self.s_str) * -math.expm1(-dt / 3.0)
        # Anchors creep along with the stream
        self.s_ends += (self.fdir * self.speed * self.vigour * dt * 0.018)[:, None, None] * self.alive[:, None, None]
        e = math.exp(-dt / 5.0)
        self.s_ou = e * self.s_ou + math.sqrt(1.0 - e * e) * r.standard_normal(self.s_ou.shape)
        self._update_strand_geometry()

        # Chloroplasts now and then leave the wall and cross the vacuole on a strand
        free = (self.ride < 0) & ~self.is_nucleus & (self.vig > 0.4)
        cand = np.where(free & (r.random(len(free)) < -math.expm1(-dt * 0.10)))[0]
        for i in cand:
            c = self.cell[i]
            k = int(r.integers(N_STRANDS))
            if self.s_str[c, k] < 0.8 or not self.s_on[c, k]:
                continue
            if np.hypot(*(self.pos[i, :2] - self.s_geo[c, k, 0, :2])) > 13.0:
                continue
            if np.sum(self.ride[self.off[c]:self.off[c + 1]] == k) < 2:
                self.ride[i], self.rideq[i] = k, 0.04

    # ── time ─────────────────────────────────────────────────────────────────

    def step(self, dt: float, bath: float, uptake: float = 1.0, warmth: float = 1.0) -> None:
        """Advance by ``dt`` seconds in a medium of osmotic strength ``bath`` (0..1)."""
        if dt <= 0.0:
            return
        r = self.rng
        lev0 = self.level.copy()
        k1, k2 = self.uptake * uptake / 2.6, self.uptake * uptake / 5.2
        e1, e2 = np.exp(-k1 * dt), np.exp(-k2 * dt)
        gap1, gap2 = self._stage - bath, self.level - bath
        self._stage = bath + gap1 * e1
        self.level = bath + gap2 * e2 + gap1 * k2 / (k1 - k2) * (e2 - e1)
        self.level[~self.alive] = 0.0                     # a dead membrane leaks: no osmosis
        self.vigour = (1.0 - 0.72 * self.level) * self.alive

        self._step_strands(dt)
        n_macro = max(1, int(math.ceil(dt / MACRO_DT - 1e-9)))
        h = dt / n_macro
        gap = np.abs(self.p - self.wall).max(axis=(1, 2))
        moving = (np.maximum(lev0, self.level) > 0.03) | (gap > 0.02)
        still = ~moving & (gap > 0.0)
        self.p[still] = self.wall[still]
        self.pn[still] = self.wall_normal[still]
        self.bond[still] = 1.0
        noise = r.standard_normal((n_macro, len(self.pos), 6), dtype=np.float32)
        _advance(
            n_macro, h, noise, self.off, self.pos, self.vel, self.nrm3, self.psi, self.rad,
            self.thk, self.strain, self.ou, self.vig, self.home, self.held, self.seg, self.ride,
            self.rideq, self.p, self.pn, self.wall, self.wall_normal, self.bond, self.grip,
            self.bump, self.near, self.layer.area, lev0, self.level, self.shrink, moving,
            self.half_depth, self.fdir, self.speed * self.vigour * warmth, self.s_geo, self.s_str,
            self._disp, self._qt,
        )
        # A chloroplast may slowly change its mind about face or side wall
        swap = np.where((r.random(len(self.home)) < -math.expm1(-dt / 160.0)) & ~self.is_nucleus)[0]
        self.home[swap] = r.permutation(self.home[swap])

        self._step_granules(dt, warmth)
        # Tethers thin out and part when overstretched, and heal on contact
        length = self.hecht_length()
        part = np.clip(length / self.h_len0 - 1.0, 0.0, 1.5) * 0.12
        heal = 0.8 * np.exp(-length ** 2)
        self.h_ok += (-self.h_ok * part + (1.0 - self.h_ok) * heal) * min(dt, 1.0)

    def _step_granules(self, dt: float, warmth: float) -> None:
        r = self.rng
        c = self.g_cell
        e = math.exp(-dt / 5.0)
        self.g_ou = e * self.g_ou + math.sqrt(1.0 - e * e) * r.standard_normal(len(c))
        v = self.speed[c] * self.vigour[c] * warmth * self.g_rate * np.clip(1.0 + 0.45 * self.g_ou, 0.0, 2.2)
        belt, strand = self.g_path == -1, self.g_path >= 0
        ds = np.sqrt(((self.p - np.roll(self.p, 1, axis=1)) ** 2).sum(axis=2)).mean(axis=1)
        self.g_s[belt] += (self.fdir[c] * v / ds[c] * dt)[belt]
        ln = np.linalg.norm(self.s_geo[:, :, 2, :2] - self.s_geo[:, :, 0, :2], axis=2) + 8.0
        self.g_s[strand] += (0.9 * v * dt)[strand] / ln[c[strand], self.g_path[strand]]
        # Brownian trembling, correlated over a few video frames
        e = math.exp(-dt / 0.35)
        amp = 0.32 / np.sqrt(np.maximum(self.g_size, 0.3)) * (0.15 + 0.85 * self.alive[c])
        self.g_jit = e * self.g_jit + math.sqrt(1.0 - e * e) * r.standard_normal(self.g_jit.shape)
        self._place_granules(amp)

    def _place_granules(self, amp: np.ndarray | float = 0.3) -> None:
        jit = self.g_jit * np.reshape(amp, (-1, 1))
        centre = self.p.mean(axis=1)
        # Vacuolar crystals are carried along when the vacuole shrinks
        fill = np.sqrt(np.clip(self.fill_fraction(), 0.2, 1.0))
        vac = self.g_path == -2
        off, z = self.g_off, self.g_z
        if np.any(fill < 0.999):
            scale = np.where(vac, fill[self.g_cell], 1.0)
            off, z = off * scale, z * scale
        _place_granules(
            self.granules, self.g_cell, self.g_path, self.g_s, off, z, self.p, self.pn,
            self.s_geo, self.s_str, centre, jit,
        )

    def settle(self, seconds: float) -> None:
        """Let the freshly filled cells find their traffic jams before anyone looks."""
        for _ in range(int(round(seconds / 2.0))):
            self.step(2.0, 0.0)

    # ── read-outs ────────────────────────────────────────────────────────────

    def fill_fraction(self) -> np.ndarray:
        """Protoplast area relative to its cell lumen, per cell."""
        q = np.roll(self.p, -1, axis=1)
        a = 0.5 * np.sum(self.p[..., 0] * q[..., 1] - q[..., 0] * self.p[..., 1], axis=1)
        return a / self.layer.area

    def membrane_gap(self) -> np.ndarray:
        """Distance of every membrane vertex from the wall (C, N)."""
        c = np.arange(len(self.p))[:, None]
        w, wn = self.wall[c, self.near], self.wall_normal[c, self.near]
        return np.maximum(np.sum((self.p - w) * wn, axis=2), 0.0)

    def hecht_length(self) -> np.ndarray:
        """Length of each potential Hechtian strand (C, N_HECHT)."""
        c = np.arange(len(self.p))[:, None]
        return np.linalg.norm(self.p[c, self.h_site] - self.wall[c, self.h_site], axis=2)
