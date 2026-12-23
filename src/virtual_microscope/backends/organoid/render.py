"""Optics of the organoid: how cells at all heights contribute to the image of one focal plane.

* ``section``: which cell owns each pixel of the focal plane.  Every cell is a column around
  its axis; its width varies with height (nucleus, rounded mitotic body on a stalk), so the
  contacts between staggered cells bend like in a real pseudostratified epithelium.
* ``shade_junctions`` / ``shade_wall``: E-cadherin and transmitted light of that section.  A
  membrane that crosses the focal plane at an angle is smeared by the depth of the optical
  section, exactly as in a confocal image: crisp where it stands upright, a broad veil where
  it lies flat.
* ``draw_nuclei``: ellipsoidal nuclei and chromosomes, integrated along the optical axis.
* ``spread_haze`` / ``spread_layers``: everything out of focus.  In transmitted light a
  defocused cell acts as a weak lens, bright on one side of focus and dark on the other.
* ``draw_bodies``: shed cells, fragments and debris.

All kernels add into float32 images; coordinates are micrometres, ``ppu`` is pixels per um.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

N3 = 64          # edge of the periodic chromatin volume
NT = 256         # edge of the periodic cytoplasm tile


@njit(cache=True, nogil=True, fastmath=True)
def _bump(x):
    v = 1.0 / (1.0 + x * x)
    return v * v


@njit(cache=True, nogil=True, fastmath=True)
def _gauss(e):
    """exp(-e) for blurred spots: runs out smoothly at e = 8 and is much faster."""
    e = 1.0 - 0.125 * e
    if e <= 0.0:
        return 0.0
    e *= e
    e *= e
    return e * e


@njit(cache=True, nogil=True, fastmath=True)
def _s01(x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True, fastmath=True)
def _tile(t, x, y):
    """Bilinear lookup in a periodic tile (edge = power of two)."""
    m = t.shape[0] - 1
    fx = math.floor(x)
    fy = math.floor(y)
    ix = int(fx)
    iy = int(fy)
    x -= fx
    y -= fy
    a = t[iy & m, ix & m] * (1.0 - x) + t[iy & m, (ix + 1) & m] * x
    b = t[(iy + 1) & m, ix & m] * (1.0 - x) + t[(iy + 1) & m, (ix + 1) & m] * x
    return a * (1.0 - y) + b * y


@njit(cache=True, nogil=True, fastmath=True)
def _vol(t, x, y, z):
    """Trilinear lookup in the periodic chromatin volume."""
    m = N3 - 1
    fx = math.floor(x)
    fy = math.floor(y)
    fz = math.floor(z)
    ix = int(fx) & m
    iy = int(fy) & m
    iz = int(fz) & m
    x -= fx
    y -= fy
    z -= fz
    jx = (ix + 1) & m
    jy = (iy + 1) & m
    jz = (iz + 1) & m
    a = (t[iz, iy, ix] * (1 - x) + t[iz, iy, jx] * x) * (1 - y) + (t[iz, jy, ix] * (1 - x) + t[iz, jy, jx] * x) * y
    b = (t[jz, iy, ix] * (1 - x) + t[jz, iy, jx] * x) * (1 - y) + (t[jz, jy, ix] * (1 - x) + t[jz, jy, jx] * x) * y
    return a * (1 - z) + b * z


@njit(cache=True, nogil=True, fastmath=True)
def _beyond(s, h):
    """Cost of claiming space well past the ends of the cell: opposite walls meet halfway, but
    neighbours in one sheet always share the full height of the wall."""
    e = abs(s) - 0.5 * h - 2.5
    return 0.0 if e <= 0.0 else 0.25 * e * e


# ──────────────────────────────────────────────────────────────────────────────
# Who owns which pixel of the focal plane
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def _radius(s, half, sn, ball, fade):
    """Half width of a cell at height ``s``; ``ball`` = 1 for a rounded mitotic cell."""
    r = 1.0 + 0.10 * _bump((s - sn) / 6.0)
    if ball > 0.0:
        r += ball * (0.36 + 1.02 * _bump((s - sn) / 6.5) - r)
    return half * r * fade


@njit(cache=True, nogil=True, fastmath=True)
def section(n, pos, nrm, d, h, mass, sn, ball, pair, x0, y0, z, ppu, wx, wy, id1, id2, sa, sb, w0):
    """Nearest and second nearest cell column of every pixel, and the smoothed distances to
    the lumen side (``sa`` > 0: inside the wall) and the basal side (``sb`` < 0: inside).
    ``wx, wy`` displace the pixels a little, so that no membrane is ruler-straight."""
    hh, ww = id1.shape
    d1 = np.full((hh, ww), np.float32(1e9))
    d2 = np.full((hh, ww), np.float32(1e9))
    id1[:] = -1
    id2[:] = -1
    sa[:] = 0.0
    sb[:] = 0.0
    w0[:] = 0.0
    px = 1.0 / ppu
    for i in range(n):
        p = pair[i]
        if p >= 0 and p < i:
            continue                                     # drawn together with its sister
        tt = 1.55 * d[i]
        hf = 0.5 * h[i] + 6.0
        nz = nrm[i, 2]
        dz = z - pos[i, 2]
        if abs(dz) > hf * abs(nz) + tt * math.sqrt(max(0.0, 1.0 - nz * nz)):
            continue
        ex = hf * abs(nrm[i, 0]) + tt * math.sqrt(max(0.0, 1.0 - nrm[i, 0] ** 2))
        ey = hf * abs(nrm[i, 1]) + tt * math.sqrt(max(0.0, 1.0 - nrm[i, 1] ** 2))
        cx = pos[i, 0]
        cy = pos[i, 1]
        if p >= 0:
            ex += 0.5 * abs(pos[p, 0] - cx) + 2.0
            ey += 0.5 * abs(pos[p, 1] - cy) + 2.0
            cx = 0.5 * (cx + pos[p, 0])
            cy = 0.5 * (cy + pos[p, 1])
        c0 = max(0, int((cx - ex - x0) * ppu))
        c1 = min(ww, int((cx + ex - x0) * ppu) + 2)
        r0 = max(0, int((cy - ey - y0) * ppu))
        r1 = min(hh, int((cy + ey - y0) * ppu) + 2)
        if c0 >= c1 or r0 >= r1:
            continue
        fade = math.sqrt(mass[i])
        half = 0.5 * d[i]
        it2 = 1.0 / (tt * tt)
        for r in range(r0, r1):
            for c in range(c0, c1):
                dx = x0 + (c + 0.5) * px + wx[r, c] - pos[i, 0]
                dy = y0 + (r + 0.5) * px + wy[r, c] - pos[i, 1]
                s = dx * nrm[i, 0] + dy * nrm[i, 1] + dz * nz
                own = i
                t2 = dx * dx + dy * dy + dz * dz - s * s
                q = 1e9
                if s < hf and s > -hf and t2 < tt * tt:
                    rr = _radius(s, half, sn[i], ball[i], fade)
                    q = t2 / (rr * rr + 1e-4) + _beyond(s, h[i])
                    w = 1.0 - t2 * it2
                    w = w * w * mass[i] * _s01((hf - abs(s)) / 5.0)
                    w0[r, c] += w
                    sa[r, c] += w * (s + 0.5 * h[i])
                    sb[r, c] += w * (s - 0.5 * h[i])
                if p >= 0:
                    ax = dx + pos[i, 0] - pos[p, 0]
                    ay = dy + pos[i, 1] - pos[p, 1]
                    az = z - pos[p, 2]
                    s = ax * nrm[p, 0] + ay * nrm[p, 1] + az * nrm[p, 2]
                    t2 = ax * ax + ay * ay + az * az - s * s
                    if s < hf and s > -hf and t2 < tt * tt:
                        rr = _radius(s, 0.5 * d[p], sn[p], ball[p], 1.0)
                        k = t2 / (rr * rr + 1e-4) + _beyond(s, h[p])
                        if k < q:
                            q = k
                            own = p
                        w = 1.0 - t2 * it2
                        w = w * w * mass[p] * _s01((hf - abs(s)) / 5.0)
                        w0[r, c] += w
                        sa[r, c] += w * (s + 0.5 * h[p])
                        sb[r, c] += w * (s - 0.5 * h[p])
                if q < d1[r, c]:
                    d2[r, c] = d1[r, c]
                    id2[r, c] = id1[r, c]
                    d1[r, c] = q
                    id1[r, c] = own
                elif q < d2[r, c]:
                    d2[r, c] = q
                    id2[r, c] = own
    for r in range(hh):
        for c in range(ww):
            if w0[r, c] > 1e-3:
                sa[r, c] /= w0[r, c]
                sb[r, c] /= w0[r, c]


@njit(cache=True, nogil=True, fastmath=True)
def _contact(i, k, x, y, z, pos, nrm, d, h, mass, sn, ball, out):
    """Distance to the contact between cells i and k and the z component of its normal."""
    g = np.zeros(3)
    f = 0.0
    for a in range(2):
        j = i if a == 0 else k
        sg = -1.0 if a == 0 else 1.0
        vx = x - pos[j, 0]
        vy = y - pos[j, 1]
        vz = z - pos[j, 2]
        s = vx * nrm[j, 0] + vy * nrm[j, 1] + vz * nrm[j, 2]
        rr = _radius(s, 0.5 * d[j], sn[j], ball[j], math.sqrt(mass[j]))
        q = sg / (rr * rr + 1e-4)
        f += q * (vx * vx + vy * vy + vz * vz - s * s)
        g[0] += 2.0 * q * (vx - s * nrm[j, 0])
        g[1] += 2.0 * q * (vy - s * nrm[j, 1])
        g[2] += 2.0 * q * (vz - s * nrm[j, 2])
        e = abs(s) - 0.5 * h[j] - 2.5
        if e > 0.0:
            f += sg * 0.25 * e * e
            e *= sg * 0.5 * (1.0 if s > 0.0 else -1.0)
            for b in range(3):
                g[b] += e * nrm[j, b]
        if a == 0:
            out[2] = s
            out[3] = vx * vx + vy * vy + vz * vz - s * s
    m = math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) + 1e-6
    out[0] = f / m
    out[1] = g[2] / m


# ──────────────────────────────────────────────────────────────────────────────
# E-cadherin
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def shade_junctions(img, wx, wy, id1, id2, sa, sb, w0, pos, nrm, d, h, mass, sn, ball, pair, cut, gob, rnd, uid, nuc,
                    x0, y0, z, ppu, sz, tile, drift):
    """Adds E-cadherin: lateral membranes, brightest in the belt next to the lumen."""
    hh, ww = id1.shape
    px = 1.0 / ppu
    sm2 = 0.30 ** 2 + (0.42 * px) ** 2
    o = np.zeros(4)
    for r in range(hh):
        for c in range(ww):
            i = id1[r, c]
            if i < 0 or w0[r, c] < 0.02:
                continue
            u = sa[r, c]
            v = -sb[r, c]
            if u < -2.5 or v < -2.5:
                continue
            x = x0 + (c + 0.5) * px + wx[r, c]
            y = y0 + (r + 0.5) * px + wy[r, c]
            tx = _tile(tile, (x - pos[i, 0]) * 3.1 + 97.0 * rnd[i, 8], (y - pos[i, 1]) * 3.1 + 61.0 * rnd[i, 9] + drift)
            inside = _s01(0.5 + u / 1.2) * _s01(0.5 + v / 1.2)
            val = 0.0
            s = 0.0
            t2 = 0.0
            for a in range(2):
                k = id2[r, c] if a == 0 else pair[i]
                if k < 0:
                    continue
                _contact(i, k, x, y, z, pos, nrm, d, h, mass, sn, ball, o)
                s = o[2]
                t2 = o[3]
                e = o[0]
                sig2 = sm2 * (1.0 - o[1] * o[1]) + 0.09 * o[1] * o[1] + sz * sz * o[1] * o[1]
                if e * e > 12.0 * sig2:
                    continue
                # both cells contribute; the noise belongs to the contact, not to one side
                own = 0.72 + 0.28 * (rnd[i, 10] + rnd[k, 10])
                mx = 0.5 * (pos[i, 0] + pos[k, 0])
                my = 0.5 * (pos[i, 1] + pos[k, 1])
                spot = _tile(tile, (x - mx) * 2.3 + 0.37 * (uid[i] + uid[k]) + 0.6 * drift, (y - my) * 2.3 - 0.5 * drift)
                belt = math.exp(-0.5 * ((u - 1.4) / 1.5) ** 2)
                base = 0.62 + 0.30 * _s01(1.0 - v / 9.0)
                g = own * (base * (0.72 + 0.62 * spot) + 1.25 * belt)
                if a == 1:                                    # the furrow comes from the basal side
                    front = cut[i] * 1.25 * h[i]
                    g *= _s01((front - v) / 3.0) * (0.5 + 0.5 * cut[i])
                g *= min(1.0, 1.4 * min(mass[i], mass[k]) + 0.1)
                val = max(val, g * 0.42 / math.sqrt(sig2 + 0.02) * math.exp(-0.5 * e * e / sig2))
            solid = _s01(w0[r, c] / 0.3)
            val *= _s01(0.2 + u / 1.6) * _s01(0.35 + v / 1.4)
            # weak cortical signal at the free surfaces, patchy cytoplasm, dark nucleus
            nz2 = nrm[i, 2] ** 2
            sl = 0.45 ** 2 + sz * sz * nz2
            val += 0.17 * math.exp(-0.5 * (u - 0.3) ** 2 / sl) / math.sqrt(sl / 0.2) * (0.6 + 0.8 * tx)
            val += 0.10 * math.exp(-0.5 * (v - 0.3) ** 2 / sl) / math.sqrt(sl / 0.2)
            q = ((s - sn[i]) / nuc[i, 0]) ** 2 + t2 / (nuc[i, 1] ** 2)
            cyt = 0.055 + 0.085 * tx * tx
            cyt *= 1.0 - 0.72 * _s01((1.25 - q) / 0.5)
            if gob[i] > 0.05:                                  # mucus store of a goblet cell: a void
                th = ((s + 0.24 * h[i]) / (0.21 * h[i])) ** 2 + t2 / (0.16 * d[i] * d[i])
                cyt *= 1.0 - 0.85 * gob[i] * _s01((1.2 - th) / 0.5)
            img[r, c] += (val + cyt * inside) * solid


# ──────────────────────────────────────────────────────────────────────────────
# Transmitted light: the tissue in focus
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def shade_wall(opd, dark, wx, wy, id1, id2, sa, sb, w0, pos, nrm, d, h, mass, sn, ball, pair, cut, gob, pan, rnd, nuc, wob,
               x0, y0, z, ppu, tile_a, tile_b, mix, depth):
    """Optical path and absorption of the epithelium in the focal plane."""
    hh, ww = id1.shape
    px = 1.0 / ppu
    o = np.zeros(4)
    fine = min(1.0, 0.35 + 0.33 * ppu)
    for r in range(hh):
        for c in range(ww):
            i = id1[r, c]
            if i < 0 or w0[r, c] < 0.02:
                continue
            u = sa[r, c]
            v = -sb[r, c]
            if u < -3.0 or v < -3.0:
                continue
            x = x0 + (c + 0.5) * px + wx[r, c]
            y = y0 + (r + 0.5) * px + wy[r, c]
            soft = 0.7 + 0.35 * depth * abs(nrm[i, 2])
            e = 9.0
            k = id2[r, c]
            tilt = 0.0
            s = 0.0
            t2 = 0.0
            line = 0.0
            for a in range(2):
                k = id2[r, c] if a == 0 else pair[i]
                if k < 0:
                    continue
                _contact(i, k, x, y, z, pos, nrm, d, h, mass, sn, ball, o)
                s = o[2]
                t2 = o[3]
                tilt = o[1] * o[1]
                sig2 = 0.42 ** 2 + (0.35 * px) ** 2 + depth * depth * tilt
                q = 0.45 / math.sqrt(sig2) * math.exp(-0.5 * o[0] * o[0] / sig2)
                if a == 1:
                    q *= _s01((cut[i] * 1.25 * h[i] - v) / 3.0)
                line = max(line, q)
                e = min(e, abs(o[0]))
            # free surfaces are scalloped: every cell bulges a little, basally and at the lumen
            dome = 1.0 - math.exp(-e / 1.6)
            uu = u + 0.9 * (dome - 0.6) * (0.4 + rnd[i, 11])
            vv = v + 0.7 * (dome - 0.6)
            solid = _s01(w0[r, c] / 0.3)
            inside = _s01(0.5 + 0.5 * uu / soft) * _s01(0.5 + 0.5 * vv / soft) * solid
            # cytoplasm: two independent slowly exchanging textures = churning organelles
            ax = (x - pos[i, 0]) * 2.6 + 131.0 * rnd[i, 8] + 1.2 * wob[i, 1]
            ay = (y - pos[i, 1]) * 2.6 + 77.0 * rnd[i, 9] + 1.2 * wob[i, 2]
            tex = (1.0 - mix) * _tile(tile_a, ax, ay) + mix * _tile(tile_b, ax + 40.0, ay + 90.0)
            tex = (tex - 0.5) * fine
            q = ((s - sn[i]) / nuc[i, 0]) ** 2 + t2 / (nuc[i, 1] ** 2)
            in_nuc = _s01((1.35 - q) / 0.7)
            rim = in_nuc * (1.0 - in_nuc) * 4.0
            # organelles gather at the lumen side of the nucleus
            apical = _s01((sn[i] - s) / 6.0 + 0.4)
            p = 0.62 + 0.08 * (rnd[i, 3] - 0.5) + tex * (0.62 + 0.40 * apical) * (1.0 - 0.72 * in_nuc)
            p += -0.06 * in_nuc - 0.035 * rim - 0.11 * line
            a0 = 0.05 + 0.10 * (0.45 + apical) * (0.35 + tex) * (1.0 - 0.7 * in_nuc) + 0.035 * line + 0.008 * rim
            if ball[i] > 0.0:                                   # rounded cells: clear cytoplasm, bright halo
                p += 0.10 * ball[i] * _s01((1.0 - t2 / (0.42 * d[i] * d[i])) * 1.5)
            if gob[i] > 0.05:
                th = ((s + 0.24 * h[i]) / (0.21 * h[i])) ** 2 + t2 / (0.16 * d[i] * d[i])
                g = gob[i] * _s01((1.15 - th) / 0.5)
                p += -0.22 * g
                a0 *= 1.0 - 0.6 * g
            # brush border: a dense fringe lining the lumen
            brush = math.exp(-0.5 * ((uu - 0.4) / (0.55 + 0.3 * depth * abs(nrm[i, 2]))) ** 2)
            opd[r, c] += p * inside
            # basal surface: patchy, because the membrane is wrinkled and matrix sticks to it
            skin = math.exp(-0.5 * (vv / (0.7 + 0.3 * depth * abs(nrm[i, 2]))) ** 2)
            skin *= 0.25 + 1.5 * _tile(tile_b, x * 0.55 + 0.4 * z, y * 0.55)
            dark[r, c] += a0 * inside + ((0.15 + 0.10 * tex) * brush + 0.13 * skin) * (0.5 + 0.5 * inside) * solid


@njit(cache=True, nogil=True, fastmath=True)
def draw_granules(opd, dark, n, pos, nrm, h, sn, d, pan, rnd, wob, t1, t2, x0, y0, z, ppu, depth):
    """Secretory granules of Paneth cells: large, refractile, packed towards the lumen."""
    hh, ww = opd.shape
    for i in range(n):
        if pan[i] < 0.08 or abs(pos[i, 2] - z) > 16.0:
            continue
        for g in range(16):
            a = (g * 0.754877 + rnd[i, 4]) % 1.0
            b = (g * 0.569840 + rnd[i, 5]) % 1.0
            e = (g * 0.362890 + rnd[i, 6]) % 1.0
            if e > 0.35 + 0.65 * pan[i]:
                continue
            s = -0.47 * h[i] + 2.2 + a * max(3.0, sn[i] + 0.47 * h[i] - 5.0)
            q = 0.40 * d[i] * math.sqrt(b)
            f = 6.2832 * ((g * 0.618034 + rnd[i, 7]) % 1.0) + 0.5 * wob[i, 1]
            jx = 0.35 * math.sin(3.0 * wob[i, 2] + g)
            jy = 0.35 * math.sin(3.0 * wob[i, 3] + 2.0 * g)
            ca = q * math.cos(f) + jx
            sa = q * math.sin(f) + jy
            gz = pos[i, 2] + s * nrm[i, 2] + ca * t1[i, 2] + sa * t2[i, 2] - z
            if abs(gz) > 5.0:
                continue
            gx = pos[i, 0] + s * nrm[i, 0] + ca * t1[i, 0] + sa * t2[i, 0]
            gy = pos[i, 1] + s * nrm[i, 1] + ca * t1[i, 1] + sa * t2[i, 1]
            rad = 0.55 + 0.45 * ((g * 0.41 + rnd[i, 1]) % 1.0)
            sg = math.sqrt(0.45 * rad * rad + (0.22 * gz) ** 2 + (0.30 / ppu) ** 2)
            amp = pan[i] * 0.75 * rad * rad / (sg * sg + 0.25) * math.exp(-0.5 * (gz / (1.5 + depth)) ** 2)
            m = int(3.0 * sg * ppu) + 1
            cx = (gx - x0) * ppu - 0.5
            cy = (gy - y0) * ppu - 0.5
            for r in range(max(0, int(cy) - m), min(hh, int(cy) + m + 2)):
                for c in range(max(0, int(cx) - m), min(ww, int(cx) + m + 2)):
                    w = amp * _gauss(0.5 * ((r - cy) ** 2 + (c - cx) ** 2) / (sg * ppu) ** 2)
                    opd[r, c] += 0.95 * w
                    dark[r, c] += 0.24 * w


# ──────────────────────────────────────────────────────────────────────────────
# Nuclei
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def draw_nuclei(img, m, cen, fr, ax, amp, cond, rnd, wob, x0, y0, z, ppu, sz, vol, fine):
    """Adds ``m`` chromatin bodies (ellipsoids with frame ``fr`` and half axes ``ax``).

    ``cond`` runs from 0 (interphase: mottled, dark nucleoli, bright chromocentres of the
    mouse) to 1 (condensed chromosomes).
    """
    hh, ww = img.shape
    px = 1.0 / ppu
    for i in range(m):
        zf = z - cen[i, 2]
        mm = np.zeros((3, 3))
        for k in range(3):
            q = 1.0 / (ax[i, k] * ax[i, k])
            for a in range(3):
                for b in range(3):
                    mm[a, b] += q * fr[i, k, a] * fr[i, k, b]
        ex = 0.0
        ey = 0.0
        ez = 0.0
        for k in range(3):
            ex += (ax[i, k] * fr[i, k, 0]) ** 2
            ey += (ax[i, k] * fr[i, k, 1]) ** 2
            ez += (ax[i, k] * fr[i, k, 2]) ** 2
        ez = math.sqrt(ez)
        if abs(zf) > ez + 3.2 * sz:
            continue
        ex = 1.22 * math.sqrt(ex) + px
        ey = 1.22 * math.sqrt(ey) + px
        c0 = max(0, int((cen[i, 0] - ex - x0) * ppu))
        c1 = min(ww, int((cen[i, 0] + ex - x0) * ppu) + 2)
        r0 = max(0, int((cen[i, 1] - ey - y0) * ppu))
        r1 = min(hh, int((cen[i, 1] + ey - y0) * ppu) + 2)
        az = mm[2, 2]
        k1 = 1.0 * (rnd[i, 4] - 0.5) + 0.05 * wob[i, 1]
        k2 = 1.0 * (rnd[i, 5] - 0.5) + 0.05 * wob[i, 2]
        k3 = 0.9 * (rnd[i, 6] - 0.5) + 0.05 * wob[i, 3]
        k4 = 0.7 * (rnd[i, 7] - 0.5)
        lump = 0.30 * cond[i]
        g = 1.7 / sz
        zq = max(-ez, min(ez, zf))
        for r in range(r0, r1):
            dy = y0 + (r + 0.5) * px - cen[i, 1]
            for c in range(c0, c1):
                dx = x0 + (c + 0.5) * px - cen[i, 0]
                # local, normalised coordinates of the point in the focal plane
                l0 = (dx * fr[i, 0, 0] + dy * fr[i, 0, 1] + zq * fr[i, 0, 2])
                l1 = (dx * fr[i, 1, 0] + dy * fr[i, 1, 1] + zq * fr[i, 1, 2])
                l2 = (dx * fr[i, 2, 0] + dy * fr[i, 2, 1] + zq * fr[i, 2, 2])
                u0 = l0 / ax[i, 0]
                u1 = l1 / ax[i, 1]
                u2 = l2 / ax[i, 2]
                # nuclei are dented by their neighbours: bean, pear and wedge shapes
                q = 1.0 / max(1.0, u0 * u0 + u1 * u1 + u2 * u2)
                bend = q * (k1 * u0 * u1 + k2 * u0 * u2 + k3 * u1 * u2 + k4 * u0 * (q * u1 * u1 - 0.3))
                tex = _vol(vol, l0 * 3.0 + 64.0 * rnd[i, 8] + 1.5 * wob[i, 4],
                           l1 * 3.0 + 64.0 * rnd[i, 9] + 1.5 * wob[i, 5], l2 * 3.0 + 64.0 * rnd[i, 10])
                cc = mm[0, 0] * dx * dx + 2.0 * mm[0, 1] * dx * dy + mm[1, 1] * dy * dy
                cc *= 1.0 + 0.55 * bend - lump * 0.5 * (tex - 0.9)
                bb = mm[0, 2] * dx + mm[1, 2] * dy
                disc = bb * bb - az * (cc - 1.0)
                if disc <= 0.0:
                    continue
                q = math.sqrt(disc)
                za = (-bb - q) / az
                zb = (-bb + q) / az
                v = 1.0 / (1.0 + math.exp(-g * (zb - zf))) - 1.0 / (1.0 + math.exp(-g * (za - zf)))
                v *= min(1.0, 2.2 * q / math.sqrt(az))
                con = fine * (1.0 - 0.55 * cond[i])
                t = 1.0 + con * (tex - 1.0)
                if cond[i] < 0.9:
                    for s in range(2):
                        e0 = u0 - 0.75 * (rnd[i, 1 + s] - 0.5) - 0.05 * wob[i, s]
                        e1 = u1 - 0.75 * (rnd[i, 3 + s] - 0.5) - 0.05 * wob[i, s + 2]
                        e2 = u2 - 0.75 * (rnd[i, 6 + s] - 0.5)
                        w = (e0 * e0 * ax[i, 0] ** 2 + e1 * e1 * ax[i, 1] ** 2 + e2 * e2 * ax[i, 2] ** 2)
                        w /= (0.8 + 0.5 * rnd[i, 9 - s]) ** 2
                        t *= 1.0 - 0.62 * (1.0 - cond[i]) * fine / (1.0 + w * w)
                v *= amp[i] * t
                img[r, c] = img[r, c] + v - img[r, c] * v * 0.35


# ──────────────────────────────────────────────────────────────────────────────
# Out-of-focus light
# ──────────────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def spread_haze(img, m, cen, amp, x0, y0, z, ppu, near, far):
    """Fluorescence of planes above and below that still passes the pinholes."""
    hh, ww = img.shape
    row = np.empty(ww, np.float32)
    for i in range(m):
        dz = abs(cen[i, 2] - z)
        if dz > 3.0 * far:
            continue
        sg = math.sqrt(9.0 + (0.42 * dz) ** 2)
        a = amp[i] * _s01((dz - near) / 5.0) * math.exp(-dz / far) * 9.0 / (sg * sg)
        if a < 1e-4:
            continue
        cx = (cen[i, 0] - x0) * ppu - 0.5
        cy = (cen[i, 1] - y0) * ppu - 0.5
        q = 0.5 / (sg * ppu) ** 2
        k = int(3.2 * sg * ppu) + 1
        c0 = max(0, int(cx) - k)
        c1 = min(ww, int(cx) + k + 2)
        for c in range(c0, c1):
            row[c] = a * _gauss(q * (c - cx) ** 2)
        for r in range(max(0, int(cy) - k), min(hh, int(cy) + k + 2)):
            wy = np.float32(_gauss(q * (r - cy) ** 2))
            for c in range(c0, c1):
                img[r, c] += wy * row[c]


@njit(cache=True, nogil=True, fastmath=True)
def spread_layers(phase, dark, lens, lo, hi, m, pos, nrm, d, h, weight, x0, y0, z, ppu, blur):
    """Transmitted light through all cells whose blur width lies in [lo, hi).

    ``lens`` receives defocus * Laplacian of the (blurred) cell: cells above and below focus
    show up with opposite contrast and vanish as they come into focus.
    """
    hh, ww = dark.shape
    for i in range(m):
        dz = pos[i, 2] - z
        b2 = (blur * dz) ** 2 + 0.35
        size = b2 + 0.10 * d[i] * d[i]
        wide = math.sqrt(size)
        if wide < lo or wide >= hi:
            continue
        # footprint: column of width d and height h seen along the optical axis
        k = 0.075 * h[i] * h[i]
        sxx = size + k * nrm[i, 0] ** 2
        syy = size + k * nrm[i, 1] ** 2
        sxy = k * nrm[i, 0] * nrm[i, 1]
        det = sxx * syy - sxy * sxy
        ixx = syy / det
        iyy = sxx / det
        ixy = -sxy / det
        a = weight[i] * 0.10 * d[i] * d[i] * h[i] / math.sqrt(det)        # path length through the cell
        kx = 3.0 * math.sqrt(sxx)
        ky = 3.0 * math.sqrt(syy)
        c0 = max(0, int((pos[i, 0] - kx - x0) * ppu))
        c1 = min(ww, int((pos[i, 0] + kx - x0) * ppu) + 2)
        r0 = max(0, int((pos[i, 1] - ky - y0) * ppu))
        r1 = min(hh, int((pos[i, 1] + ky - y0) * ppu) + 2)
        tr = ixx + iyy
        for r in range(r0, r1):
            dy = y0 + (r + 0.5) / ppu - pos[i, 1]
            for c in range(c0, c1):
                dx = x0 + (c + 0.5) / ppu - pos[i, 0]
                gx = ixx * dx + ixy * dy
                gy = ixy * dx + iyy * dy
                e = 0.5 * (gx * dx + gy * dy)
                v = a * _gauss(e)
                phase[r, c] += v
                dark[r, c] += v
                lens[r, c] += v * dz * (gx * gx + gy * gy - tr)


@njit(cache=True, nogil=True, fastmath=True)
def draw_bodies(opd, dark, lens, fluo, mode, m, pos, rad, mass, ecad, solid, rnd, spin, x0, y0, z, ppu, blur, sz,
                tile, drift):
    """Dead cells, fragments and debris.  mode 0: transmitted light, 1: E-cadherin."""
    hh, ww = dark.shape if mode == 0 else fluo.shape
    for i in range(m):
        dz = pos[i, 2] - z
        r0 = rad[i]
        if mode == 0:
            b = math.hypot(blur * dz, 0.22)
            if abs(dz) > 130.0:
                continue
        else:
            if abs(dz) > r0 + 26.0:
                continue
            b = math.hypot(0.30 * max(0.0, abs(dz) - 0.4 * r0), 0.2)
        if mode == 1 and ecad[i] < 0.02:
            continue
        soft = 0.22 * r0 + 0.9 * b
        keep = r0 * r0 / (r0 * r0 + 1.6 * b * b)
        ext = 1.35 * r0 + 3.2 * soft
        cx = (pos[i, 0] - x0) * ppu - 0.5
        cy = (pos[i, 1] - y0) * ppu - 0.5
        k = int(ext * ppu) + 1
        if cx + k < 0 or cy + k < 0 or cx - k > ww or cy - k > hh:
            continue
        a1 = 0.26 * rnd[i, 1]
        a2 = 0.20 * rnd[i, 2]
        a3 = 0.12 * rnd[i, 3]
        ca = math.cos(spin[i])
        sa = math.sin(spin[i])
        tw = 1.0 - 0.75 * _s01(b / 1.5)
        # height of the focal plane inside the body: caps are smaller than the equator
        cap = math.sqrt(max(0.16, 1.0 - min(1.0, (dz / (1.15 * r0 + 0.3)) ** 2))) if mode > 0 else 1.0
        level = keep * mass[i]
        if mode > 0:
            level *= math.exp(-max(0.0, abs(dz) - r0) / (3.0 * sz + 2.0))
        for r in range(max(0, int(cy) - k), min(hh, int(cy) + k + 2)):
            for c in range(max(0, int(cx) - k), min(ww, int(cx) + k + 2)):
                qx = (c - cx) / ppu
                qy = (r - cy) / ppu
                lx = ca * qx + sa * qy
                ly = ca * qy - sa * qx
                q = math.sqrt(lx * lx + ly * ly) + 1e-6
                co = lx / q
                si = ly / q
                c2 = co * co - si * si
                s2 = 2.0 * co * si
                c3 = co * (4.0 * co * co - 3.0)
                s5 = si * (16.0 * si ** 4 - 20.0 * si * si + 5.0)
                edge = r0 * cap * (1.0 + a1 * c2 + a2 * (c3 + 0.5 * s2) + a3 * s5)
                f = (edge - q) / soft
                if f < -4.0:
                    continue
                p = 1.0 / (1.0 + math.exp(-2.2 * f))
                t = _tile(tile, lx * 2.4 + 200.0 * rnd[i, 4], ly * 2.4 + 200.0 * rnd[i, 5] + drift) - 0.5
                if mode == 0:
                    thick = min(1.0, 0.18 * r0 + 0.25)
                    v = level * p * thick
                    rim = 4.0 * p * (1.0 - p) * level * tw
                    opd[r, c] += v * tw * (0.42 + 0.75 * t) * (1.0 - 0.5 * solid[i])
                    dark[r, c] += solid[i] * (v * (0.42 + 0.8 * t * tw) + 0.12 * rim)
                    lens[r, c] += (dz / (6.0 + abs(dz))) * v * (1.0 - 2.4 * (1.0 - p)) * 0.55 * (1.0 - 0.5 * solid[i])
                else:
                    rim = 4.0 * p * (1.0 - p)
                    fluo[r, c] += ecad[i] * level * (0.22 * p * (1.0 + 1.2 * t * tw) + 0.40 * rim * (0.7 + t))


# ──────────────────────────────────────────────────────────────────────────────
# Textures
# ──────────────────────────────────────────────────────────────────────────────


def _band(rng, shape, sigma):
    """Periodic Gaussian noise of feature size ``sigma``, zero mean and unit variance."""
    f = np.fft.rfftn(rng.normal(0, 1, shape))
    k2 = np.zeros(f.shape)
    for a, s in enumerate(shape):
        k = np.fft.rfftfreq(s) if a == len(shape) - 1 else np.fft.fftfreq(s)
        k2 = k2 + (k ** 2).reshape([-1 if b == a else 1 for b in range(len(shape))])
    x = np.fft.irfftn(f * np.exp(-2.0 * (math.pi * sigma) ** 2 * k2), shape, axes=tuple(range(len(shape))))
    return (x - x.mean()) / x.std()


def cytoplasm_tile(rng) -> np.ndarray:
    """Organelles: a granular texture of mitochondria-sized specks, mean 0.5."""
    s = (NT, NT)
    x = 0.55 * _band(rng, s, 1.6) + 0.50 * _band(rng, s, 3.2) + 0.35 * _band(rng, s, 7.0)
    return np.clip(0.5 + 0.23 * x, 0.0, 1.2).astype(np.float32)


def chromatin_volume(rng) -> np.ndarray:
    """Mouse chromatin at 1/3 um: mottled, with a few bright chromocentres; mean about 1."""
    s = (N3, N3, N3)
    x = 0.12 * _band(rng, s, 1.0) + 0.16 * _band(rng, s, 2.2)
    f = np.zeros(s)
    n = int(N3 ** 3 / 27 / 26)                       # about one chromocentre per 26 um^3
    f.ravel()[rng.choice(N3 ** 3, n, replace=False)] = rng.uniform(0.6, 1.4, n)
    g = np.fft.rfftn(f)
    k2 = np.zeros(g.shape)
    for a in range(3):
        k = np.fft.rfftfreq(N3) if a == 2 else np.fft.fftfreq(N3)
        k2 = k2 + (k ** 2).reshape([-1 if b == a else 1 for b in range(3)])
    f = np.fft.irfftn(g * np.exp(-2.0 * (math.pi * 1.15) ** 2 * k2), s, axes=(0, 1, 2))
    f /= np.percentile(f, 99.7)
    x = 0.86 + x + 0.95 * np.clip(f, 0, 1.3)
    return np.clip(x / x.mean(), 0.35, 2.4).astype(np.float32)
