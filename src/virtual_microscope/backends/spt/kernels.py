"""Compiled motion, photophysics and rendering of single molecules, vesicles and small structures.

Motion runs on a fixed internal clock (H seconds per tick) no matter how step() is called, so the
same stretch of time gives the same trajectories whether it is taken in one step or in a hundred.
The last second of every trajectory is remembered: a camera frame integrates the true path over its
exposure time, which is where motion blur and partly-lit blinking frames come from.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .cells import (
    NT,
    ROUND,
    TILE_PER_UM,
    body_depth,
    cell_height,
    edge_distance,
    nucleus_q,
    soft_outline,
    wrap_sample,
)

H = 0.01          # s, internal tick
HIST = 100        # ticks remembered (1 s): longest exposure with full motion blur

FREE, CONFINED, DIRECTED, CYTOSOL, DORSAL = 0, 1, 2, 3, 4
RUN, PAUSE, LEAVE, DOCK = 0, 1, 2, 3
EDGE_SPEED = 0.5  # µm/s, safe upper bound for a moving cell edge

# Columns of the per-particle float state. AX, AY: corral centre. S, U: position along and across the
# microtubule. V, VT: speed and target speed. ZT: target height (vesicles) or height of the cell above
# (cytosol). ROOM: distance the particle may still travel before the cell edge has to be checked again.
X, Y, Z, AX, AY, S, U, V, VT, TIMER, ZT, VIS, UNIT = range(13)
ROOM = S
N_STATE = 13

# Entries of the parameter vector.
P_DF, P_DC, P_DD, P_RC, P_V, P_BLINK, P_RECOV, P_BLEACH, P_REPL, P_HLAM, P_HNUC, P_FUSE = range(12)
N_PARAM = 12


@njit(cache=True, nogil=True, inline="always")
def membrane_gap(x, y, tile):
    """Distance between glass and basal membrane (µm). Tight at adhesions, loose elsewhere."""
    g = 0.080 - 0.024 * wrap_sample(tile, x, y, TILE_PER_UM)
    return min(max(g, 0.022), 0.17)


@njit(cache=True, nogil=True)
def random_in_cell(c, margin, cx, cy, R, Sl, rmax, rng):
    """Uniformly random point of cell c, at least `margin` from its edge."""
    x, y = cx[c], cy[c]
    for _ in range(400):
        r = rmax[c] * np.sqrt(rng.random())
        a = 6.283185307 * rng.random()
        x = cx[c] + r * np.cos(a)
        y = cy[c] + r * np.sin(a)
        if edge_distance(x, y, c, cx, cy, R, Sl) > margin:
            break
    return x, y


@njit(cache=True, nogil=True, inline="always")
def _on_track(st, i, k, tracks, tlen):
    """World position of vesicle i: arc length S along track k plus its sideways offset U."""
    m = tracks.shape[1] - 1
    f = min(max(st[i, S] / tlen[k], 0.0), 1.0) * m
    j = min(int(f), m - 1)
    a = f - j
    tx = tracks[k, j + 1, 0] - tracks[k, j, 0]
    ty = tracks[k, j + 1, 1] - tracks[k, j, 1]
    n = np.sqrt(tx * tx + ty * ty) + 1e-12
    return tracks[k, j, 0] + a * tx - st[i, U] * ty / n, tracks[k, j, 1] + a * ty + st[i, U] * tx / n


@njit(cache=True, nogil=True)
def new_vesicle(i, st, mode, track, non, noff, tracks, tlen, vesicle_unit, P, rng, anywhere):
    """Load a fresh cargo vesicle onto a random microtubule."""
    k = int(rng.random() * len(tlen))
    track[i] = k
    st[i, S] = tlen[k] * (0.04 + (0.9 if anywhere else 0.5) * rng.random())
    st[i, U] = 0.03 * rng.standard_normal()
    st[i, V] = 0.0
    mode[i] = RUN
    st[i, VT] = P[P_V] * (0.88 + 0.24 * rng.random()) * (1.0 if rng.random() < 0.72 else -1.0)
    st[i, TIMER] = 2.0 + 4.0 * rng.standard_exponential()
    st[i, ZT] = 0.05 + 0.10 * rng.random()
    st[i, UNIT] = vesicle_unit * np.exp(0.15 * rng.standard_normal())
    non[i] = 3 + int(5 * rng.random())
    noff[i] = 0


@njit(cache=True, nogil=True)
def new_molecule(i, kind, st, non, noff, molecule_unit, P, cx, cy, R, Sl, rmax, tile, rng):
    """A fresh fluorescent molecule reaches the basal membrane at a random place."""
    margin = P[P_RC] + 0.5 if kind == CONFINED else 0.4
    x, y = random_in_cell(0, margin, cx, cy, R, Sl, rmax, rng)
    st[i, AX], st[i, AY] = x, y
    if kind == CONFINED:
        r = P[P_RC] * np.sqrt(rng.random())
        a = 6.283185307 * rng.random()
        x += r * np.cos(a)
        y += r * np.sin(a)
    st[i, X], st[i, Y] = x, y
    st[i, ROOM] = 0.0
    st[i, Z] = membrane_gap(x, y, tile)
    st[i, UNIT] = molecule_unit * min(max(np.exp(0.26 * rng.standard_normal()), 0.5), 1.8)
    non[i] = 2 if rng.random() < 0.16 else 1        # some are dimers: two bleaching steps
    noff[i] = 0


@njit(cache=True, nogil=True)
def advance(n_ticks, kind, st, mode, track, non, noff, ident, next_id, hx, hy, hz, ha, head, ev, ev_ptr,
            cx, cy, R, Sl, rmax, nuc, tile, tracks, tlen, P, units, no_bleach, power, rng):
    """Advance all particles by n_ticks internal ticks. Returns (head, next_id, ev_ptr, n_new)."""
    n = len(kind)
    s_free = np.sqrt(2.0 * P[P_DF] * H)
    s_conf = np.sqrt(2.0 * P[P_DC] * H)
    s_dir = np.sqrt(2.0 * P[P_DD] * H)
    s_cyt = np.sqrt(2.0 * 1.6 * H)
    s_cytz = np.sqrt(2.0 * 0.8 * H)
    rc = P[P_RC]
    kv = 1.0 - np.exp(-H / 0.15)
    kz = 1.0 - np.exp(-H / 0.25)
    ku = np.exp(-H / 0.5)
    su = 0.028 * np.sqrt(1.0 - ku * ku)
    dvis = H / 0.3
    p_off = P[P_BLINK] * H
    p_bl = 0.0 if no_bleach else P[P_BLEACH] * power * H
    p_on = P[P_RECOV] * H
    p_new = 0.0 if no_bleach else P[P_REPL] * H
    n_new = 0
    for _ in range(n_ticks):
        head = (head + 1) % HIST
        for e in range(len(ev)):
            if ev[e, 3] > 0.0:
                ev[e, 2] += H
        for i in range(n):
            k = kind[i]
            if k <= DIRECTED and non[i] + noff[i] == 0:
                # Bleached. Once in a while an unbleached molecule from the cell interior replaces it.
                ha[head, i] = 0.0
                hx[head, i], hy[head, i], hz[head, i] = st[i, X], st[i, Y], st[i, Z]
                if p_new > 0.0 and rng.random() < p_new:
                    if k == DIRECTED:
                        new_vesicle(i, st, mode, track, non, noff, tracks, tlen, units[1], P, rng, False)
                        st[i, Z] = 0.6
                    else:
                        new_molecule(i, k, st, non, noff, units[0], P, cx, cy, R, Sl, rmax, tile, rng)
                        st[i, Z] = 0.45          # arrives from above: fades in as it nears the glass
                    st[i, VIS] = 0.0
                    ident[i] = next_id
                    next_id += 1
                    n_new += 1
                continue

            x, y, z = st[i, X], st[i, Y], st[i, Z]
            want_vis = 1.0
            if k == FREE or k == DORSAL:
                x += s_free * rng.standard_normal()
                y += s_free * rng.standard_normal()
            elif k == CONFINED:
                # The corral is part of the membrane skeleton: it gives way when the edge retracts.
                d = edge_distance(st[i, AX], st[i, AY], 0, cx, cy, R, Sl)
                if d < rc + 0.3:
                    f = 0.3 * H * min(1.0, rc + 0.3 - d) / max(1e-6, np.hypot(st[i, AX] - cx[0], st[i, AY] - cy[0]))
                    st[i, AX] -= f * (st[i, AX] - cx[0])
                    st[i, AY] -= f * (st[i, AY] - cy[0])
                dx = x + s_conf * rng.standard_normal() - st[i, AX]
                dy = y + s_conf * rng.standard_normal() - st[i, AY]
                r = np.sqrt(dx * dx + dy * dy)
                if r > rc:                       # bounce off the corral wall
                    f = max(2.0 * rc - r, 0.0) / r
                    dx *= f
                    dy *= f
                x, y = st[i, AX] + dx, st[i, AY] + dy
            elif k == CYTOSOL:
                x += s_cyt * rng.standard_normal()
                y += s_cyt * rng.standard_normal()
            else:
                x, y, z, next_id, ev_ptr, want_vis = _vesicle(
                    i, st, mode, track, non, noff, ident, next_id, ev, ev_ptr, cx, cy, R, Sl, tracks, tlen,
                    P, units, rng, kv, ku, su, s_dir, kz)

            if k != DIRECTED and k != CONFINED:
                # The cell edge is a wall: bounce back along the inward normal.
                st[i, ROOM] -= np.abs(x - st[i, X]) + np.abs(y - st[i, Y]) + EDGE_SPEED * H
                for _k in range(3 if st[i, ROOM] < 0.0 else 0):
                    d = edge_distance(x, y, 0, cx, cy, R, Sl)
                    st[i, ROOM] = 0.8 * (d - 0.12)
                    if d >= 0.12:
                        break
                    gx = edge_distance(x + 0.02, y, 0, cx, cy, R, Sl) - d
                    gy = edge_distance(x, y + 0.02, 0, cx, cy, R, Sl) - d
                    g = np.sqrt(gx * gx + gy * gy) + 1e-9
                    m = min(2.0 * (0.12 - d), 1.5)
                    x += m * gx / g
                    y += m * gy / g
            if k == FREE or k == CONFINED:
                z += (membrane_gap(x, y, tile) - z) * kz
            elif k == CYTOSOL or k == DORSAL:
                if (head + i) % 5 == 0:
                    d = edge_distance(x, y, 0, cx, cy, R, Sl)
                    st[i, ZT] = max(cell_height(d, nucleus_q(x, y, 0, cx, cy, nuc), P[P_HLAM], P[P_HNUC]), 0.12)
                top = max(st[i, ZT], 0.12)
                if k == DORSAL:
                    z += (top - z) * kz
                else:
                    z += s_cytz * rng.standard_normal()
                    lo = 0.08
                    if z > top:
                        z = max(2.0 * top - z, lo)
                    if z < lo:
                        z = min(2.0 * lo - z, top)
            st[i, X], st[i, Y], st[i, Z] = x, y, z
            v = st[i, VIS]
            v = min(v + dvis, want_vis) if v < want_vis else max(v - dvis, want_vis)
            st[i, VIS] = v

            if k <= DIRECTED:
                # Blinking and single-step bleaching. Excited molecules bleach faster in more light.
                u = rng.random()
                a = non[i] * p_off
                b = a + non[i] * p_bl
                if u < a:
                    non[i] -= 1
                    noff[i] += 1
                elif u < b:
                    non[i] -= 1
                elif u < b + noff[i] * p_on:
                    non[i] += 1
                    noff[i] -= 1
            hx[head, i], hy[head, i], hz[head, i] = x, y, z
            ha[head, i] = non[i] * st[i, UNIT] * v
    return head, next_id, ev_ptr, n_new


@njit(cache=True, nogil=True)
def _vesicle(i, st, mode, track, non, noff, ident, next_id, ev, ev_ptr, cx, cy, R, Sl, tracks, tlen,
             P, units, rng, kv, ku, su, s_dir, kz):
    """Motor-driven run-and-pause transport along a microtubule, ending in fusion or return."""
    want_vis = 1.0
    k = track[i]
    z = st[i, Z]
    st[i, TIMER] -= H
    if mode[i] == LEAVE:                     # drops off the track, up into the cell and out of the field
        z += 0.9 * H
        st[i, VT] = 0.0
        if z > 0.55:
            want_vis = 0.0
            if st[i, VIS] <= 0.0:
                new_vesicle(i, st, mode, track, non, noff, tracks, tlen, units[1], P, rng, False)
                k = track[i]
                z = 0.6
                want_vis = 1.0
                ident[i] = next_id
                next_id += 1
    elif st[i, TIMER] <= 0.0:
        if mode[i] == RUN:
            mode[i] = PAUSE
            st[i, TIMER] = 0.15 + 0.5 * rng.standard_exponential()
            st[i, VT] = 0.0
        elif mode[i] == PAUSE:
            mode[i] = RUN
            st[i, TIMER] = 2.0 + 4.0 * rng.standard_exponential()
            sign = 1.0 if rng.random() < 0.72 else -1.0
            if st[i, S] < 0.12 * tlen[k]:
                sign = 1.0
            elif st[i, S] > tlen[k] - 0.8:
                sign = -1.0
            st[i, VT] = sign * P[P_V] * (0.88 + 0.24 * rng.random())
            st[i, ZT] = 0.05 + 0.10 * rng.random()
        else:                                # DOCK: the vesicle fuses and spills its cargo
            e = ev_ptr % len(ev)
            ev[e, 0], ev[e, 1], ev[e, 2] = st[i, X], st[i, Y], 0.0
            ev[e, 3] = max(non[i], 1) * st[i, UNIT]
            ev[e, 4] = z
            ev_ptr += 1
            new_vesicle(i, st, mode, track, non, noff, tracks, tlen, units[1], P, rng, False)
            k = track[i]
            z = 0.6
            st[i, VIS] = 0.0
            ident[i] = next_id
            next_id += 1
    st[i, V] += (st[i, VT] - st[i, V]) * kv
    st[i, S] += st[i, V] * H + s_dir * rng.standard_normal()
    st[i, U] = st[i, U] * ku + su * rng.standard_normal()
    if mode[i] == RUN:
        far = st[i, S] > tlen[k] - 0.4
        if not far and st[i, VT] > 0.0:
            m = tracks.shape[1] - 1
            j = min(int(min((st[i, S] + 0.5) / tlen[k], 1.0) * m), m)
            far = edge_distance(tracks[k, j, 0], tracks[k, j, 1], 0, cx, cy, R, Sl) < 0.6
        if far and st[i, VT] > 0.0:          # reached the cell edge
            st[i, VT] = 0.0
            if rng.random() < P[P_FUSE]:
                mode[i] = DOCK
                st[i, TIMER] = 0.8 + 1.2 * rng.random()
                st[i, ZT] = 0.045
            else:
                mode[i] = PAUSE
                st[i, TIMER] = 0.3 + 0.8 * rng.random()
        elif st[i, S] < 0.5 and st[i, VT] < 0.0:
            mode[i] = LEAVE
    st[i, S] = min(max(st[i, S], 0.0), tlen[k])
    if mode[i] != LEAVE:
        z += (st[i, ZT] - z) * kz * 0.6
    x, y = _on_track(st, i, k, tracks, tlen)
    return x, y, z, next_id, ev_ptr, want_vis


# ── Rendering ────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def splat(buf, px, py, defocus, flux, lut, dz, zmax, dr, cut):
    """Add one point source with `flux` total counts at camera position (px, py)."""
    h, w = buf.shape
    fz = min(max((defocus + zmax) / dz, 0.0), lut.shape[0] - 1.001)
    iz = int(fz)
    az = np.float32(fz - iz)
    rc = cut[iz]
    x0, x1 = max(0, int(np.ceil(px - rc))), min(w - 1, int(np.floor(px + rc)))
    y0, y1 = max(0, int(np.ceil(py - rc))), min(h - 1, int(np.floor(py + rc)))
    if x0 > x1 or y0 > y1:
        return
    a, b = lut[iz], lut[iz + 1]
    k = np.float32(1.0 / dr)
    f = np.float32(flux)
    rc2 = rc * rc
    for i in range(y0, y1 + 1):
        dy = np.float32(i - py)
        dy2 = dy * dy
        for j in range(x0, x1 + 1):
            dx = np.float32(j - px)
            r2 = dx * dx + dy2
            if r2 >= rc2:
                continue
            u = np.sqrt(r2) * k
            m = int(u)
            t = u - np.float32(m)
            p = a[m] + t * (a[m + 1] - a[m])
            q = b[m] + t * (b[m + 1] - b[m])
            buf[i, j] += f * (p + az * (q - p))


@njit(cache=True, nogil=True)
def draw_movers(buf, hx, hy, hz, ha, head, n_sub, i0, i1, xc, yc, ppu, W, focus, inv_d, gain,
                lut, dz, zmax, dr, cut):
    """Exposure-integrated images of particles i0..i1 (their true path during the open shutter)."""
    h, w = buf.shape
    pad = 40.0
    for i in range(i0, i1):
        ax = ay = az = aw = 0.0
        # Sub-images closer together than a fraction of the (defocused) spot are taken as one.
        jz = int(min(max((hz[head, i] - focus + zmax) / dz, 0.0), lut.shape[0] - 1.0))
        join = 0.10 + (0.10 * max(cut[jz] - 7.0, 0.0)) ** 2
        faint = 0.25 / lut[jz, 0]
        ox = hx[head, i] - xc
        oy = hy[head, i] - yc
        sx = xc + W * np.round(ox / W)
        sy = yc + W * np.round(oy / W)
        qx = (hx[head, i] - sx) * ppu + 0.5 * w
        qy = (hy[head, i] - sy) * ppu + 0.5 * h
        if qx < -pad or qx > w + pad or qy < -pad or qy > h + pad:
            continue
        for m in range(n_sub):
            k = (head - m) % HIST
            a = ha[k, i] / n_sub
            if a <= 0.0:
                continue
            z = hz[k, i]
            if inv_d > 0.0:
                a *= np.exp(-z * inv_d)
            px = (hx[k, i] - sx) * ppu + 0.5 * w - 0.5
            py = (hy[k, i] - sy) * ppu + 0.5 * h - 0.5
            if aw > 0.0 and (px - ax / aw) ** 2 + (py - ay / aw) ** 2 > join:
                if aw * gain * n_sub > faint:
                    splat(buf, ax / aw, ay / aw, az / aw - focus, aw * gain, lut, dz, zmax, dr, cut)
                ax = ay = az = aw = 0.0
            ax += a * px
            ay += a * py
            az += a * z
            aw += a
        if aw * gain * n_sub > faint:
            splat(buf, ax / aw, ay / aw, az / aw - focus, aw * gain, lut, dz, zmax, dr, cut)


@njit(cache=True, nogil=True)
def draw_points(buf, x, y, z, a, xc, yc, ppu, W, focus, inv_d, gain, lut, dz, zmax, dr, cut):
    """Images of slow or immobile point-like objects."""
    h, w = buf.shape
    pad = 50.0
    for i in range(len(x)):
        if a[i] <= 0.0:
            continue
        dx = x[i] - xc
        dy = y[i] - yc
        px = (dx - W * np.round(dx / W)) * ppu + 0.5 * w - 0.5
        py = (dy - W * np.round(dy / W)) * ppu + 0.5 * h - 0.5
        if px < -pad or px > w + pad or py < -pad or py > h + pad:
            continue
        f = a[i] * gain
        if inv_d > 0.0:
            f *= np.exp(-z[i] * inv_d)
        if f > 0.5:
            splat(buf, px, py, z[i] - focus, f, lut, dz, zmax, dr, cut)


@njit(cache=True, nogil=True)
def dab(buf, px, py, sig, peak):
    """Add a small Gaussian blob (building block of soft lines and spreading clouds)."""
    h, w = buf.shape
    r = 3.0 * sig + 1.0
    x0, x1 = max(0, int(np.ceil(px - r))), min(w - 1, int(np.floor(px + r)))
    y0, y1 = max(0, int(np.ceil(py - r))), min(h - 1, int(np.floor(py + r)))
    if x0 > x1 or y0 > y1:
        return
    k = 0.5 / (sig * sig)
    ex = np.empty(x1 - x0 + 1, np.float32)
    for j in range(x0, x1 + 1):
        ex[j - x0] = np.exp(-k * (j - px) ** 2)
    for i in range(y0, y1 + 1):
        g = np.float32(peak * np.exp(-k * (i - py) ** 2))
        for j in range(x0, x1 + 1):
            buf[i, j] += g * ex[j - x0]


@njit(cache=True, nogil=True)
def draw_puffs(buf, ev, xc, yc, ppu, W, inv_d, gain, sig_psf, d_spread):
    """Exocytosis: the vesicle flashes as its lumen neutralises, then the cargo spreads and thins."""
    h, w = buf.shape
    for e in range(len(ev)):
        if ev[e, 3] <= 0.0:
            continue
        t = ev[e, 2]
        s2 = (sig_psf / ppu) ** 2 + 2.0 * d_spread * max(t - 0.12, 0.0)
        flux = ev[e, 3] * (1.0 + 1.5 * (1.0 - np.exp(-t / 0.07))) * np.exp(-t / 3.0)
        if inv_d > 0.0:
            flux *= np.exp(-ev[e, 4] * inv_d)
        sig = np.sqrt(s2) * ppu
        peak = flux * gain / (6.2831853 * sig * sig)
        if peak < 0.15:
            if t > 1.0:
                ev[e, 3] = 0.0
            continue
        dx = ev[e, 0] - xc
        dy = ev[e, 1] - yc
        dab(buf, (dx - W * np.round(dx / W)) * ppu + 0.5 * w - 0.5,
            (dy - W * np.round(dy / W)) * ppu + 0.5 * h - 0.5, sig, peak)


@njit(cache=True, nogil=True)
def draw_cells(out, xc, yc, um_per_node, W, cx, cy, R, Sl, vel, rmax, nuc, h_lam, h_nuc, haze, membrane, dense,
               tile, soft, inv_d, leak, b_mem, b_haze):
    """Diffuse fluorescence of every cell in view: basal membrane sheet plus cytoplasmic haze.

    inv_d > 0 selects evanescent excitation (membrane pattern dominates, `leak` = propagating stray
    light); inv_d == 0 is widefield, where brightness simply follows the thickness of the cell.
    """
    gh, gw = out.shape
    Rm, Sm = np.empty_like(R), np.empty_like(R)
    for c in range(len(cx)):
        soft_outline(c, R, Rm, Sm)
        ox0 = cx[c] - xc
        oy0 = cy[c] - yc
        ext = rmax[c] + 5.0
        for ty in range(-1, 2):
            for tx in range(-1, 2):
                ox = ox0 + tx * W
                oy = oy0 + ty * W
                j0 = max(0, int((ox - ext) / um_per_node + 0.5 * gw))
                j1 = min(gw, int((ox + ext) / um_per_node + 0.5 * gw) + 2)
                i0 = max(0, int((oy - ext) / um_per_node + 0.5 * gh))
                i1 = min(gh, int((oy + ext) / um_per_node + 0.5 * gh) + 2)
                for i in range(i0, i1):
                    y = cy[c] + (i + 0.5 - 0.5 * gh) * um_per_node - oy
                    for j in range(j0, j1):
                        x = cx[c] + (j + 0.5 - 0.5 * gw) * um_per_node - ox
                        d = edge_distance(x, y, c, cx, cy, R, Sl)
                        if d < -4.0:
                            continue
                        q = nucleus_q(x, y, c, cx, cy, nuc)
                        t = wrap_sample(tile, x, y, TILE_PER_UM)
                        # Out-of-focus light spills a little over the edge.
                        spill = 1.0 / (1.0 + np.exp(-(d - 0.35) / 0.55))
                        hh = cell_height(max(body_depth(d, x, y, c, cx, cy, Rm, Sm), 0.02), q, h_lam[c], h_nuc[c])
                        # Perinuclear membranes (ER, Golgi) are bright, the nucleus itself is not.
                        ring = np.exp(-((np.sqrt(q) - 1.35) / 0.55) ** 2)
                        body = hh * (1.0 + 0.55 * ring - 0.30 * np.exp(-q * q)) * (1.0 + 0.13 * t)
                        val = leak * b_haze * haze[c] * spill * body
                        if d > -2.5 * soft:
                            u = min(max(0.5 + d / (4.0 * soft), 0.0), 1.0)
                            cov = u * u * (3.0 - 2.0 * u)
                            rim = 1.0
                            if d < 6.0 and h_lam[c] < ROUND:
                                # Where the edge is protruding, the lamellipodium is folded and lies
                                # flat on the glass: a bright band that comes and goes with the activity.
                                f = (np.arctan2(y - cy[c], x - cx[c]) / 6.2831853) % 1.0 * NT
                                m = int(f)
                                v = vel[c, m % NT] * (1.0 - f + m) + vel[c, (m + 1) % NT] * (f - m)
                                act = min(max(0.35 + 9.0 * v, 0.05), 1.3)
                                rim += act * (0.45 * np.exp(-((d - 0.40) / 0.45) ** 2) + 0.24 * np.exp(-max(d, 0.0) / 1.8))
                            if inv_d > 0.0:
                                g = min(max(0.080 - 0.024 * t, 0.022), 0.17)
                                if h_lam[c] > ROUND:     # only the underside of a round cell touches
                                    g += 0.30 * max(0.0, 1.0 - d / (0.62 * rmax[c])) ** 2
                                e = np.exp(-g * inv_d) * (1.0 - 0.18 * np.exp(-0.7 * q))
                            else:
                                e = 1.0 + 0.06 * t
                            val += b_mem * membrane[c] * cov * rim * e
                        out[i, j] += val


@njit(cache=True, nogil=True)
def draw_line(buf, xs, ys, sig, peak, taper, bead_seed):
    """Soft beaded line through camera points (filopodia, retraction fibres, adhesions)."""
    total = 0.0
    n = len(xs)
    for i in range(n - 1):
        total += np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
    if total < 0.3:
        return
    step = 0.6 * sig
    amp = peak * step / (sig * 2.5066)       # dabs overlap to a line of height `peak`
    run = 0.0
    for i in range(n - 1):
        dx = xs[i + 1] - xs[i]
        dy = ys[i + 1] - ys[i]
        seg = np.hypot(dx, dy)
        pos = step * np.ceil(run / step) - run
        while pos < seg:
            f = (run + pos) / total
            a = amp * (1.0 + 0.35 * np.sin(0.9 * bead_seed + 0.23 * (run + pos)) * np.sin(0.41 * bead_seed + 0.09 * (run + pos)))
            if taper == 1:                   # fades towards the far end
                a *= 1.0 - 0.45 * f
            elif taper == 2:                 # fades towards both ends
                a *= np.sin(3.14159265 * min(max(f, 0.0), 1.0)) ** 0.7
            dab(buf, xs[i] + dx * pos / seg, ys[i] + dy * pos / seg, sig, a)
            pos += step
        run += seg


# ── Slow life of the cell surface ────────────────────────────────────────────

F_TH, F_LEN, F_VEL, F_TIMER, F_BEND, F_SWAY, F_MODE, F_GOAL = range(8)


@njit(cache=True, nogil=True, inline="always")
def _radius_at(c, th, R):
    f = (th / 6.283185307) % 1.0 * NT
    i = int(f)
    a = f - i
    return R[c, i % NT] * (1 - a) + R[c, (i + 1) % NT] * a


@njit(cache=True, nogil=True)
def step_filopodia(h, cell, F, lead, rng):
    """Filopodia shoot out of the active edge, wave about, and are pulled back in."""
    for i in range(len(cell)):
        m = int(F[i, F_MODE])
        F[i, F_TIMER] -= h
        goal = 0.0
        if m == 0:                           # waiting
            if F[i, F_TIMER] <= 0.0:
                for _ in range(12):
                    th = 6.283185307 * rng.random()
                    if rng.random() < lead[cell[i], int(th / 6.283185307 * NT) % NT]:
                        break
                F[i, F_TH] = th
                F[i, F_GOAL] = 1.2 + 3.6 * rng.random()
                F[i, F_BEND] = 0.35 * rng.standard_normal()
                F[i, F_MODE] = 1.0
                F[i, F_TIMER] = 10.0 + 20.0 * rng.random()
        elif m == 1:                         # growing, then holding
            goal = 0.22 * min(1.0, max(0.0, (F[i, F_GOAL] - F[i, F_LEN]) / 0.5))
            if F[i, F_TIMER] <= 0.0:
                F[i, F_MODE] = 2.0
        else:                                # retracting
            goal = -0.16
            if F[i, F_LEN] <= 0.0:
                F[i, F_LEN] = 0.0
                F[i, F_VEL] = 0.0
                goal = 0.0
                F[i, F_MODE] = 0.0
                F[i, F_TIMER] = 6.0 * rng.standard_exponential()
        F[i, F_VEL] += (goal - F[i, F_VEL]) * (1.0 - np.exp(-h / 0.8))
        F[i, F_LEN] = max(0.0, F[i, F_LEN] + h * F[i, F_VEL])
        k = np.exp(-h / 4.0)
        F[i, F_SWAY] = F[i, F_SWAY] * k + 0.20 * np.sqrt(1 - k * k) * rng.standard_normal()


@njit(cache=True, nogil=True)
def draw_filopodia(buf, cell, F, cx, cy, R, xc, yc, ppu, W, sig, peak, membrane, focus_dim):
    h, w = buf.shape
    xs, ys = np.empty(7), np.empty(7)
    for i in range(len(cell)):
        L = F[i, F_LEN]
        if L < 0.05:
            continue
        c = cell[i]
        th = F[i, F_TH]
        r = _radius_at(c, th, R)
        ox, oy = cx[c] - xc, cy[c] - yc
        ox -= W * np.round(ox / W)
        oy -= W * np.round(oy / W)
        x = ox + (r - 0.5) * np.cos(th)
        y = oy + (r - 0.5) * np.sin(th)
        if abs(x) * ppu > 0.5 * w + 90 or abs(y) * ppu > 0.5 * h + 90:
            continue
        a = th + 0.5 * F[i, F_BEND]
        for k in range(7):
            xs[k] = x * ppu + 0.5 * w - 0.5
            ys[k] = y * ppu + 0.5 * h - 0.5
            ds = (L + 0.5) / 6.0
            x += ds * np.cos(a)
            y += ds * np.sin(a)
            a += (F[i, F_BEND] * 0.25 + F[i, F_SWAY] * 0.3) * ds * 0.5
        fade = min(1.0, L / 0.6)
        draw_line(buf, xs, ys, sig, peak * membrane[c] * fade * focus_dim, 1, 3.0 + i)


FB_TH, FB_TIP, FB_AMP, FB_SAG, FB_HOLD = range(5)


@njit(cache=True, nogil=True)
def step_fibres(h, cell, B, R, rng):
    """Retraction fibres: where the edge pulls back, a thread stays glued to the glass until it snaps."""
    for i in range(len(cell)):
        r = _radius_at(cell[i], B[i, FB_TH], R)
        gap = B[i, FB_TIP] - r
        if gap <= 0.0:
            B[i, FB_TIP] = r
            B[i, FB_HOLD] = 15.0 + 60.0 * rng.random()
            gap = 0.0
        B[i, FB_HOLD] -= h
        # Lets go: elastic recoil, fast at first.
        rate = 1.6 if (B[i, FB_HOLD] < 0.0 or gap > 7.0) else 0.004
        B[i, FB_TIP] = r + gap * np.exp(-h * rate)


@njit(cache=True, nogil=True)
def draw_fibres(buf, cell, B, cx, cy, R, xc, yc, ppu, W, sig, peak, membrane, focus_dim):
    h, w = buf.shape
    xs, ys = np.empty(6), np.empty(6)
    for i in range(len(cell)):
        c = cell[i]
        th = B[i, FB_TH]
        r = _radius_at(c, th, R)
        L = B[i, FB_TIP] - r
        if L < 0.15:
            continue
        ox, oy = cx[c] - xc, cy[c] - yc
        ox -= W * np.round(ox / W)
        oy -= W * np.round(oy / W)
        co, si = np.cos(th), np.sin(th)
        x, y = ox + r * co, oy + r * si
        if abs(x) * ppu > 0.5 * w + 90 or abs(y) * ppu > 0.5 * h + 90:
            continue
        for k in range(6):
            f = k / 5.0
            s = r - 0.4 + f * (L + 0.4)
            side = B[i, FB_SAG] * L * f * (1.0 - f)
            xs[k] = (ox + s * co - side * si) * ppu + 0.5 * w - 0.5
            ys[k] = (oy + s * si + side * co) * ppu + 0.5 * h - 0.5
        draw_line(buf, xs, ys, sig, peak * membrane[c] * B[i, FB_AMP] * min(1.0, L / 0.8) * focus_dim, 0, 11.0 + i)


A_X, A_Y, A_ANG, A_LEN, A_AGE, A_LIFE, A_AMP = range(7)


@njit(cache=True, nogil=True)
def place_adhesion(i, cell, A, cx, cy, R, Sl, rmax, lead, rng):
    """Nucleate a focal adhesion under the lamella. It stays glued to the glass for its whole life."""
    c = cell[i]
    x, y = cx[c], cy[c]
    for _ in range(60):
        th = 6.283185307 * rng.random()
        r = _radius_at(c, th, R) - 0.9 - 3.6 * rng.random() ** 1.6
        x = cx[c] + r * np.cos(th)
        y = cy[c] + r * np.sin(th)
        d = edge_distance(x, y, c, cx, cy, R, Sl)
        if d > 0.8 and rng.random() < 0.25 + lead[c, int(th / 6.283185307 * NT) % NT]:
            break
    A[i, A_X], A[i, A_Y] = x, y
    A[i, A_ANG] = np.arctan2(y - cy[c], x - cx[c]) + 0.28 * rng.standard_normal()
    A[i, A_LEN] = 0.6 + 1.7 * rng.random()
    A[i, A_LIFE] = 35.0 + 60.0 * rng.random()
    A[i, A_AMP] = 0.45 + 0.75 * rng.random()
    A[i, A_AGE] = 0.0


@njit(cache=True, nogil=True)
def step_adhesions(h, cell, A, cx, cy, R, Sl, rmax, lead, rng):
    for i in range(len(cell)):
        A[i, A_AGE] += h
        # An adhesion overrun by the retracting edge disassembles early.
        if edge_distance(A[i, A_X], A[i, A_Y], cell[i], cx, cy, R, Sl) < 0.5:
            left = A[i, A_LIFE] - A[i, A_AGE]
            A[i, A_AGE] += h * 6.0 if left > 0 else 0.0
        if A[i, A_AGE] >= A[i, A_LIFE]:
            place_adhesion(i, cell, A, cx, cy, R, Sl, rmax, lead, rng)


@njit(cache=True, nogil=True)
def draw_adhesions(buf, cell, A, xc, yc, ppu, W, sig, peak, membrane):
    h, w = buf.shape
    xs, ys = np.empty(3), np.empty(3)
    for i in range(len(cell)):
        dx, dy = A[i, A_X] - xc, A[i, A_Y] - yc
        dx = (dx - W * np.round(dx / W)) * ppu
        dy = (dy - W * np.round(dy / W)) * ppu
        if abs(dx) > 0.5 * w + 40 or abs(dy) > 0.5 * h + 40:
            continue
        env = np.sin(3.14159265 * min(A[i, A_AGE] / A[i, A_LIFE], 1.0)) ** 2
        L = A[i, A_LEN] * (0.35 + 0.65 * env) * ppu
        co, si = np.cos(A[i, A_ANG]), np.sin(A[i, A_ANG])
        for k in range(3):
            f = k - 1.0
            xs[k] = dx + 0.5 * w - 0.5 + f * 0.5 * L * co
            ys[k] = dy + 0.5 * h - 0.5 + f * 0.5 * L * si
        draw_line(buf, xs, ys, sig, peak * env * A[i, A_AMP] * membrane[cell[i]], 2, 5.0 * i)


G_X, G_Y, G_Z, G_AMP, G_VX, G_VY = range(6)


@njit(cache=True, nogil=True)
def step_granules(h, cell, G, cx, cy, R, Sl, nuc, h_lam, h_nuc, rng):
    """Autofluorescent lysosomes jostle around the nucleus: correlated wandering, never still."""
    k = np.exp(-h / 1.5)
    kick = 0.075 * np.sqrt(1.0 - k * k)
    for i in range(len(cell)):
        c = cell[i]
        q = nucleus_q(G[i, G_X], G[i, G_Y], c, cx, cy, nuc)
        pull = 0.010 * (max(q - 3.2, 0.0) - 0.9 * max(1.1 - q, 0.0))
        G[i, G_VX] = G[i, G_VX] * k + kick * rng.standard_normal()
        G[i, G_VY] = G[i, G_VY] * k + kick * rng.standard_normal()
        G[i, G_X] += h * (G[i, G_VX] - pull * (G[i, G_X] - cx[c] - nuc[c, 0]))
        G[i, G_Y] += h * (G[i, G_VY] - pull * (G[i, G_Y] - cy[c] - nuc[c, 1]))
        d = edge_distance(G[i, G_X], G[i, G_Y], c, cx, cy, R, Sl)
        if d < 1.0:
            G[i, G_X] -= h * 0.3 * (1.0 - d) * (G[i, G_X] - cx[c]) / rmax_safe(R, c)
            G[i, G_Y] -= h * 0.3 * (1.0 - d) * (G[i, G_Y] - cy[c]) / rmax_safe(R, c)
        top = cell_height(max(d, 0.1), nucleus_q(G[i, G_X], G[i, G_Y], c, cx, cy, nuc), h_lam[c], h_nuc[c])
        G[i, G_Z] += 0.03 * np.sqrt(h) * rng.standard_normal()
        G[i, G_Z] = min(max(G[i, G_Z], 0.16), max(top - 0.1, 0.2))


@njit(cache=True, nogil=True, inline="always")
def rmax_safe(R, c):
    return max(R[c, 0], 1.0)


SP_X, SP_Y, SP_Z, SP_AMP, SP_ON, SP_VIS, SP_KIND = range(7)


@njit(cache=True, nogil=True)
def step_specks(h, K, W, no_bleach, power, rng):
    """Dye stuck to the glass. Single dyes blink, bleach in one step and are replaced; beads do not."""
    for i in range(len(K)):
        if K[i, SP_KIND] != 0.0:
            continue
        v = K[i, SP_VIS]
        if v < 1.0:
            K[i, SP_VIS] = min(1.0, v + h / 0.4)
        u = rng.random()
        if K[i, SP_ON] > 0.0:
            if u < 0.05 * h:
                K[i, SP_ON] = 0.0
            elif not no_bleach and u < (0.05 + 0.008 * power) * h:
                K[i, SP_X] = W * rng.random()
                K[i, SP_Y] = W * rng.random()
                K[i, SP_VIS] = 0.0
        elif u < 0.25 * h:
            K[i, SP_ON] = 1.0


@njit(cache=True, nogil=True)
def step_crowd(h, cell, D, diff, cx, cy, R, Sl, rng):
    """Membrane molecules of overexpressing cells: far too many to track, so only their shimmer counts."""
    s = np.sqrt(2.0 * diff * h)
    for i in range(len(cell)):
        x = D[i, 0] + s * rng.standard_normal()
        y = D[i, 1] + s * rng.standard_normal()
        d = edge_distance(x, y, cell[i], cx, cy, R, Sl)
        if d < 0.15:                         # step back in towards the middle of the cell
            r = np.hypot(x - cx[cell[i]], y - cy[cell[i]]) + 1e-9
            m = min(2.0 * (0.15 - d), 1.5) / r
            x -= m * (x - cx[cell[i]])
            y -= m * (y - cy[cell[i]])
        D[i, 0], D[i, 1] = x, y
