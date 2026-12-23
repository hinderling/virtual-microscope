"""Optics of the organoid: how cells at all heights contribute to the image of one focal plane.

* ``section``: which cells meet each point of the focal plane.  Every cell is a column around its
  axis; its width varies with height (nucleus, rounded mitotic body on a stalk), so the contacts
  between staggered cells bend like in a real pseudostratified epithelium.
* ``shade_junctions``: E-cadherin of that section.  A membrane that crosses the focal plane at an
  angle is smeared by the depth of the optical section, exactly as in a confocal image: crisp
  where it stands upright, a broad veil where it lies flat.
* ``draw_nuclei``: ellipsoidal nuclei and chromosomes, integrated along the optical axis.
* ``spread_haze``: fluorescence out of focus.

Transmitted light crosses the whole organoid, so brightfield is a projection, not a section:

* ``spread_layers``: shadow of all cells above and below.  A defocused cell is also a weak lens,
  bright on one side of focus and dark on the other.
* ``shade_wall``: the tissue in focus, with refraction fringes at both surfaces of the sheet.
* ``draw_granules``, ``draw_bodies``: Paneth granules, shed cells, fragments and debris.
* ``compose``: puts these together.

All kernels add into float32 images; coordinates are micrometres, ``ppu`` is pixels per um.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

N3 = 64          # edge of the periodic chromatin volume
NT = 256         # edge of the periodic cytoplasm tile

# "numpy": divisions are not tested for zero, which would cost a quarter of the time
fast = njit(cache=True, nogil=True, fastmath=True, error_model="numpy")


@fast
def _bump(x):
    v = 1.0 / (1.0 + x * x)
    return v * v


@fast
def _gauss(e):
    """exp(-e) for blurred spots: runs out smoothly at e = 8 and is much faster."""
    e = 1.0 - 0.125 * e
    if e <= 0.0:
        return 0.0
    e *= e
    e *= e
    return e * e


@fast
def _s01(x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


@fast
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


@fast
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


@fast
def _beyond(s, h):
    """Cost of claiming space well past the ends of the cell: opposite walls meet halfway, but
    neighbours in one sheet always share the full height of the wall."""
    e = abs(s) - 0.5 * h - 2.5
    return 0.0 if e <= 0.0 else 0.25 * e * e


# ──────────────────────────────────────────────────────────────────────────────
# Who owns which pixel of the focal plane
# ──────────────────────────────────────────────────────────────────────────────


# Columns of the packed cell table ``geo``: everything the kernels need to know about a cell lies side
# by side in memory (many small arrays, or views of rows, cost more time than the optics itself)
(PX, PY, PZ, NX, NY, NZ, HALF, H, SN, BALL, FADE, WEIGHT, NA, NB, GOB, CUT, PAIR, TAG, CRYPT, PAN,
 T1X, T1Y, T1Z, T2X, T2Y, T2Z, WOB1, WOB2, RND) = range(29)
NEAR = 5                                                 # cells that may share a pixel (rosettes: five)
WARP = 2.0                                               # more than the pixel displacement ever is (um)
FAR = 4.5                                                # lag behind the owner beyond which a cell never shows


def pack_cells(s) -> np.ndarray:
    """One row per cell: position, axis, half width, height, level of the nucleus, roundness, size,
    weight, nucleus, mucus, furrow, sister, type, directions across, drift and its random numbers."""
    return np.column_stack([
        s["pos"], s["nrm"], 0.5 * s["d"], s["h"], s["sn"], s["ball"], np.sqrt(s["mass"]), s["weight"], s["nuc"][:, :2],
        s["gob"], s["cut"], s["pair"], s["tag"] % 4096, s["c"], s["pan"], s["t1"], s["t2"], s["wob"][:, 1:3], s["rnd"],
    ]).astype(np.float32)


@fast
def _radius(s, half, sn, ball, fade):
    """Half width of a cell at height ``s``; ``ball`` = 1 for a rounded mitotic cell."""
    r = 1.0 + 0.10 * _bump((s - sn) / 6.0)
    if ball > 0.0:
        r += ball * (0.36 + 1.02 * _bump((s - sn) / 6.5) - r)
    return half * r * fade


@fast
def _span(dy, dz, nx, ny, nz, rad, half, cx, ppu, c0, c1):
    """Columns of one image row that a cylinder (radius ``rad``, half length ``half``) covers."""
    s0 = dy * ny + dz * nz                                # height along the axis at dx = 0
    lo, hi = -1e6, 1e6
    a = 1.0 - nx * nx
    q = dy * dy + dz * dz - s0 * s0 - rad * rad
    if a > 1e-4:
        b = nx * s0
        q = b * b - a * q
        if q <= 0.0:
            return 0, 0
        q = math.sqrt(q)
        lo, hi = (b - q) / a, (b + q) / a
    if abs(nx) > 1e-4:
        u, v = (-half - s0) / nx, (half - s0) / nx
        lo, hi = max(lo, min(u, v)), min(hi, max(u, v))
    elif abs(s0) > half:
        return 0, 0
    if hi <= lo:
        return 0, 0
    return max(c0, int(max((lo + cx) * ppu, 0.0))), min(c1, int(max((hi + cx) * ppu, 0.0)) + 2)


@fast
def section(n, geo, pair, x0, y0, z, ppu, warp, ids, surf):
    """The nearest cell columns of every pixel (``ids``), and the smooth surfaces of the sheet.

    ``surf`` holds weighted sums, to be interpolated and then divided by the weight: distance to
    the lumen side (> 0: inside the wall), to the basal side (< 0: inside), the weight, and the
    slope of the sheet.  All of this varies slowly, so a grid coarser than the image will do; the
    kernels below rank the cells again for every pixel of the image.
    ``warp`` displaces the pixels a little, so that no membrane is ruler-straight.
    """
    hh, ww = ids.shape[:2]
    dist = np.full((hh, ww, NEAR), np.float32(1e9))
    ids[:] = -1
    surf[:] = 0.0
    px = 1.0 / ppu
    for i in range(n):
        p = pair[i]
        if p >= 0 and p < i:
            continue                                     # drawn together with its sister
        for j in (i, p):
            if j < 0:
                continue
            nx, ny, nz = geo[j, NX], geo[j, NY], geo[j, NZ]
            tt = 3.1 * geo[j, HALF]
            hf = 0.5 * geo[j, H] + 6.0
            dz = z - geo[j, PZ]
            if abs(dz) > hf * abs(nz) + tt * math.sqrt(max(0.0, 1.0 - nz * nz)):
                continue
            ex = hf * abs(nx) + tt * math.sqrt(max(0.0, 1.0 - nx * nx))
            ey = hf * abs(ny) + tt * math.sqrt(max(0.0, 1.0 - ny * ny))
            c0 = max(0, int((geo[j, PX] - ex - x0) * ppu))
            c1 = min(ww, int((geo[j, PX] + ex - x0) * ppu) + 2)
            r0 = max(0, int((geo[j, PY] - ey - y0) * ppu))
            r1 = min(hh, int((geo[j, PY] + ey - y0) * ppu) + 2)
            if c0 >= c1 or r0 >= r1:
                continue
            it2 = 1.0 / (tt * tt)
            hh2 = 0.5 * geo[j, H]
            gx, gy, half, tall, sn = geo[j, PX], geo[j, PY], geo[j, HALF], geo[j, H], geo[j, SN]
            ball, fade, weight = geo[j, BALL], geo[j, FADE], geo[j, WEIGHT]
            for r in range(r0, r1):
                ca, cb = _span(y0 + (r + 0.5) * px - gy, dz, nx, ny, nz, tt + WARP, hf + WARP, gx - x0, ppu,
                               c0, c1)
                for c in range(ca, cb):
                    dx = x0 + (c + 0.5) * px + warp[r, c, 0] - gx
                    dy = y0 + (r + 0.5) * px + warp[r, c, 1] - gy
                    s = dx * nx + dy * ny + dz * nz
                    t2 = dx * dx + dy * dy + dz * dz - s * s
                    if s >= hf or s <= -hf or t2 >= tt * tt:
                        continue
                    w = 1.0 - t2 * it2
                    w = w * w * weight * _s01((hf - abs(s)) * 0.2)
                    surf[r, c, 0] += w * (s + hh2)
                    surf[r, c, 1] += w * (s - hh2)
                    surf[r, c, 2] += w
                    surf[r, c, 3] += w * nz
                    rr = _radius(s, half, sn, ball, fade)
                    q = np.float32(t2 / (rr * rr + 1e-4) + _beyond(s, tall))
                    k = NEAR
                    while k > 0 and q < dist[r, c, k - 1]:
                        k -= 1
                    if k < NEAR:
                        for m in range(NEAR - 1, k, -1):
                            dist[r, c, m] = dist[r, c, m - 1]
                            ids[r, c, m] = ids[r, c, m - 1]
                        dist[r, c, k] = q
                        ids[r, c, k] = j
    for r in range(hh):
        for c in range(ww):
            for k in range(1, NEAR):                     # half a grid cell of tolerance
                if dist[r, c, k] - dist[r, c, 0] > FAR + 1.0:
                    ids[r, c, k] = -1


@fast
def _surface(surf, warp, r, c, k, at):
    """Interpolates the coarse maps at pixel (r, c), ``k`` grid cells per pixel: depth below the
    lumen side and the basal side, weight, slope, displacement.  False where there is no wall."""
    y = (r + 0.5) * k - 0.5
    x = (c + 0.5) * k - 0.5
    r0 = max(0, min(surf.shape[0] - 2, int(y)))
    c0 = max(0, min(surf.shape[1] - 2, int(x)))
    y = max(0.0, min(1.0, y - r0))
    x = max(0.0, min(1.0, x - c0))
    a, b, d, e = (1 - y) * (1 - x), (1 - y) * x, y * (1 - x), y * x
    w = a * surf[r0, c0, 2] + b * surf[r0, c0 + 1, 2] + d * surf[r0 + 1, c0, 2] + e * surf[r0 + 1, c0 + 1, 2]
    if w < 0.02:
        return False
    for m in range(4):
        at[m] = (a * surf[r0, c0, m] + b * surf[r0, c0 + 1, m]
                 + d * surf[r0 + 1, c0, m] + e * surf[r0 + 1, c0 + 1, m]) / w
    at[1] = -at[1]
    at[2] = w
    for m in range(2):
        at[4 + m] = (a * warp[r0, c0, m] + b * warp[r0, c0 + 1, m]
                     + d * warp[r0 + 1, c0, m] + e * warp[r0 + 1, c0 + 1, m])
    return True


@fast
def _cells(ids, r, c, x, y, z, geo, kid, ev):
    """Evaluates the candidate cells at one point, nearest first; returns how many matter.

    ``ev`` per cell: height along its axis, squared distance from the axis, both relative
    measures' sum ``q`` that decides who owns the point, and the gradient of ``q``.
    """
    m = 0
    for a in range(NEAR):
        j = ids[r, c, a]
        if j < 0:
            break
        nx, ny, nz = geo[j, NX], geo[j, NY], geo[j, NZ]
        vx, vy, vz = x - geo[j, PX], y - geo[j, PY], z - geo[j, PZ]
        s = vx * nx + vy * ny + vz * nz
        t2 = vx * vx + vy * vy + vz * vz - s * s
        rr = _radius(s, geo[j, HALF], geo[j, SN], geo[j, BALL], geo[j, FADE])
        iq = 1.0 / (rr * rr + 1e-4)
        q = t2 * iq
        e = abs(s) - 0.5 * geo[j, H] - 2.5
        end = 0.0
        if e > 0.0:
            q += 0.25 * e * e
            end = 0.5 * e if s > 0.0 else -0.5 * e
        k = m
        while k > 0 and q < ev[k - 1, 2]:
            for b in range(6):
                ev[k, b] = ev[k - 1, b]
            kid[k] = kid[k - 1]
            k -= 1
        iq *= 2.0
        kid[k] = j
        ev[k, 0] = s
        ev[k, 1] = t2
        ev[k, 2] = q
        ev[k, 3] = iq * (vx - s * nx) + end * nx
        ev[k, 4] = iq * (vy - s * ny) + end * ny
        ev[k, 5] = iq * (vz - s * nz) + end * nz
        m += 1
    while m > 1 and ev[m - 1, 2] > ev[0, 2] + FAR:
        m -= 1
    return m


@fast
def _between(ev, a, b):
    """Distance to the contact between two of these cells, and the z component of its normal."""
    gx = ev[b, 3] - ev[a, 3]
    gy = ev[b, 4] - ev[a, 4]
    gz = ev[b, 5] - ev[a, 5]
    m = 1.0 / (math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6)
    return (ev[b, 2] - ev[a, 2]) * m, gz * m


@fast
def owners(own, warp, ids, surf, geo, x0, y0, z, ppu, res):
    """Index of the cell that owns each pixel of the image, -1 outside the epithelium."""
    kid = np.zeros(NEAR + 1, np.int64)
    ev = np.zeros((NEAR + 1, 6))
    at = np.zeros(6)
    grid = res / ppu
    own[:] = -1
    for r in range(own.shape[0]):
        rc = min(int((r + 0.5) * grid), ids.shape[0] - 1)
        for c in range(own.shape[1]):
            cc = min(int((c + 0.5) * grid), ids.shape[1] - 1)
            if ids[rc, cc, 0] < 0 or not _surface(surf, warp, r, c, grid, at) or at[0] <= 0.0 or at[1] <= 0.0:
                continue
            _cells(ids, rc, cc, x0 + (c + 0.5) / ppu + at[4], y0 + (r + 0.5) / ppu + at[5], z, geo, kid, ev)
            own[r, c] = kid[0]


# ──────────────────────────────────────────────────────────────────────────────
# E-cadherin
# ──────────────────────────────────────────────────────────────────────────────


@fast
def _cytosol(geo, j, x, y, s, t2, tile, drift):
    """Weak E-cadherin inside cell ``j``: patchy, no signal in the nucleus and in mucus."""
    tx = _tile(tile, (x - geo[j, PX]) * 3.1 + 97.0 * geo[j, RND + 8],
               (y - geo[j, PY]) * 3.1 + 61.0 * geo[j, RND + 9] + drift)
    q = ((s - geo[j, SN]) / geo[j, NA]) ** 2 + t2 / (geo[j, NB] ** 2)
    v = (0.055 + 0.085 * tx * tx) * (1.0 - 0.72 * _s01((1.25 - q) / 0.5))
    if geo[j, GOB] > 0.05:
        q = ((s + 0.24 * geo[j, H]) / (0.21 * geo[j, H])) ** 2 + t2 / (0.64 * geo[j, HALF] ** 2)
        v *= 1.0 - 0.85 * geo[j, GOB] * _s01((1.2 - q) / 0.5)
    return v


@fast
def _junction(geo, i, k, x, y, v, base, belt, fall, tile, drift):
    """Light of the contact between cells i and k; ``fall``: how far it is from this point."""
    # both cells contribute; the noise belongs to the contact, not to one side
    own = 0.72 + 0.28 * (geo[i, RND + 10] + geo[k, RND + 10])
    mx = 0.5 * (geo[i, PX] + geo[k, PX])
    my = 0.5 * (geo[i, PY] + geo[k, PY])
    spot = _tile(tile, (x - mx) * 2.3 + 0.37 * (geo[i, TAG] + geo[k, TAG]) + 0.6 * drift, (y - my) * 2.3 - 0.5 * drift)
    g = own * (base * (0.72 + 0.62 * spot) + belt)
    if k == geo[i, PAIR]:                                     # the furrow comes from the basal side
        g *= _s01((geo[i, CUT] * 1.25 * geo[i, H] - v) * 0.333) * (0.5 + 0.5 * geo[i, CUT])
    fade = min(geo[i, FADE], geo[k, FADE])
    if fade < 0.8:
        g *= min(1.0, 1.4 * fade * fade + 0.1)
    return g * fall


@fast
def shade_junctions(img, warp, ids, surf, geo, x0, y0, z, ppu, res, sz, tile, drift):
    """Adds E-cadherin: lateral membranes, brightest in the belt next to the lumen.

    Where a contact lies nearly flat in the focal plane both cells share the pixel, weighted by
    the light each sends through the optical section; and where several cells meet, the contacts
    among the others fade into this cell, at full weight on the border.  So nothing switches when
    a pixel changes its owner.
    """
    hh, ww = img.shape
    px = 1.0 / ppu
    grid = res * px
    sm2 = 0.30 ** 2 + (0.42 * px) ** 2
    kid = np.zeros(NEAR + 1, np.int64)
    ev = np.zeros((NEAR + 1, 6))
    share = np.zeros(NEAR + 1)
    at = np.zeros(6)
    for r in range(hh):
        rc = min(int((r + 0.5) * grid), ids.shape[0] - 1)
        for c in range(ww):
            cc = min(int((c + 0.5) * grid), ids.shape[1] - 1)
            if ids[rc, cc, 0] < 0 or not _surface(surf, warp, r, c, grid, at):
                continue
            u, v, w0 = at[0], at[1], at[2]
            if u < -2.5 or v < -2.5:
                continue
            x = x0 + (c + 0.5) * px + at[4]
            y = y0 + (r + 0.5) * px + at[5]
            m = _cells(ids, rc, cc, x, y, z, geo, kid, ev)
            i = kid[0]
            val = cyt = 0.0
            inside = _s01(0.5 + u / 1.2) * _s01(0.5 + v / 1.2)
            if inside > 0.0:
                cyt = _cytosol(geo, i, x, y, ev[0, 0], ev[0, 1], tile, drift)
            belt = 1.25 * _gauss(0.2222 * (u - 1.4) ** 2)
            base = 0.62 + 0.30 * _s01(1.0 - v / 9.0)
            sw = share[0] = 1.0
            nz2 = geo[i, NZ] ** 2
            for b in range(1, m):
                share[b] = 0.0
                k = kid[b]
                near = _s01(ev[0, 2] + FAR - ev[b, 2])       # runs out before the cell leaves the list
                for a in range(b):
                    if a > 0 and share[a] <= 0.0 and share[b] <= 0.0:
                        continue
                    e, nc = _between(ev, a, b)
                    nc *= nc
                    sig2 = sm2 * (1.0 - nc) + (0.09 + sz * sz) * nc
                    q = e * e / sig2
                    if q > 12.0:
                        continue
                    if a == 0:
                        w = near * (math.exp(-1.7 * math.sqrt(q)) - 0.03) / 0.97
                        if w > 0.0:
                            share[b] = w
                            sw += w
                            nz2 += w * geo[k, NZ] ** 2
                            if inside > 0.0:
                                cyt += w * _cytosol(geo, k, x, y, ev[b, 0], ev[b, 1], tile, drift)
                    w = near * 0.42 / math.sqrt(sig2 + 0.02) * (math.exp(-0.5 * q) - 0.00248)
                    if a > 0:
                        w *= max(share[a], share[b])
                    if 3.4 * w > val:                    # no contact is brighter than that
                        val = max(val, _junction(geo, kid[a], k, x, y, v, base, belt, w, tile, drift))
            solid = _s01(w0 / 0.3)
            val *= _s01(0.2 + u / 1.6) * _s01(0.35 + v / 1.4)
            # weak cortical signal at the free surfaces
            sl = 0.45 ** 2 + sz * sz * nz2 / sw
            ea = 0.5 * (u - 0.3) ** 2 / sl
            eb = 0.5 * (v - 0.3) ** 2 / sl
            if ea < 9.0:
                tx = _tile(tile, x * 3.1 + 11.0, y * 3.1 + drift)
                val += 0.17 * math.exp(-ea) / math.sqrt(sl / 0.2) * (0.6 + 0.8 * tx)
            if eb < 9.0:
                val += 0.10 * math.exp(-eb) / math.sqrt(sl / 0.2)
            img[r, c] += (val + max(cyt, 0.0) / sw * inside) * solid


# ──────────────────────────────────────────────────────────────────────────────
# Transmitted light: the tissue in focus
# ──────────────────────────────────────────────────────────────────────────────


@fast
def _organelles(geo, j, x, y, z, s, t2, tile_a, tile_b, speck, mix, upper, fine, detail, out):
    """What light meets inside cell ``j``: optical path, absorption and contrast of small grains."""
    # the pattern is stretched along the cell, as organelles in a columnar cell line up
    vx, vy = x - geo[j, PX], y - geo[j, PY]
    along = 0.12 * (vx * geo[j, NX] + vy * geo[j, NY])
    px = vx - along * geo[j, NX]
    py = vy - along * geo[j, NY]
    ax = px * 2.6 + 131.0 * geo[j, RND + 8] + 1.2 * geo[j, WOB1]
    ay = py * 2.6 + 77.0 * geo[j, RND + 9] + 1.2 * geo[j, WOB2]
    # two independent, slowly exchanging textures = organelles on the move
    tex = ((1.0 - mix) * _tile(tile_a, ax, ay) + mix * _tile(tile_b, ax + 40.0, ay + 90.0) - 0.5) * fine
    ds = s - geo[j, SN]
    q = (ds / geo[j, NA]) ** 2 + t2 / (geo[j, NB] ** 2)
    in_nuc = _s01((1.35 - q) / 0.7) * (1.0 - 0.8 * geo[j, BALL])
    rim = in_nuc * (1.0 - in_nuc) * 4.0
    apical = _s01(0.4 - ds / 6.0)                         # organelles gather towards the lumen
    crypt = geo[j, CRYPT]
    p = 0.62 + 0.10 * (geo[j, RND + 3] - 0.5) + tex * (0.48 + 0.42 * apical) * (1.0 - 0.80 * in_nuc)
    p -= 0.10 * in_nuc + 0.06 * rim
    a = 0.02 + (0.05 + 0.20 * crypt) * (0.5 + apical) * (0.45 + tex) * (1.0 - 0.75 * in_nuc) + 0.02 * rim
    grain = 0.0
    if geo[j, BALL] > 0.0:                                    # rounded cells: clear, bright
        p += 0.16 * geo[j, BALL] * _s01((1.0 - t2 / (1.68 * geo[j, HALF] ** 2)) * 1.5)
        a *= 1.0 - 0.5 * geo[j, BALL]
    if geo[j, GOB] > 0.05:                                    # the mucus of goblet cells is clear, too
        h = geo[j, H]
        g = geo[j, GOB] * _s01((1.15 - ((s + 0.24 * h) / (0.21 * h)) ** 2 - t2 / (0.64 * geo[j, HALF] ** 2)) / 0.5)
        p -= 0.26 * g
        a *= 1.0 - 0.7 * g
        apical *= 1.0 - g
    if detail > 0.0:
        # vesicles, lysosomes, mitochondria; another set comes into focus every few micrometres
        ax = 6.0 * px + 211.0 * geo[j, RND + 9] + 2.0 * geo[j, WOB1]
        ay = 6.0 * py + 167.0 * geo[j, RND + 8] + 2.0 * geo[j, WOB2]
        if upper > 0.03:
            grain = upper * _tile(speck, ax, ay)
        if upper < 0.97:
            grain += (1.0 - upper) * _tile(speck, ax + 101.0, ay + 57.0)
        grain *= detail * (0.8 + 1.1 * apical) * (1.0 - 0.92 * in_nuc)
        if in_nuc > 0.02:
            # nucleoli, at the places where they are dark in DAPI
            vz = z - geo[j, PZ]
            u1 = (vx * geo[j, T1X] + vy * geo[j, T1Y] + vz * geo[j, T1Z]) / geo[j, NB]
            u2 = (vx * geo[j, T2X] + vy * geo[j, T2Y] + vz * geo[j, T2Z]) / geo[j, NB]
            u0 = ds / geo[j, NA]
            for k in range(2):
                w = ((u0 - 0.75 * (geo[j, RND + 1 + k] - 0.5)) ** 2 * geo[j, NA] ** 2
                     + ((u1 - 0.75 * (geo[j, RND + 3 + k] - 0.5)) ** 2
                        + (u2 - 0.75 * (geo[j, RND + 6 + k] - 0.5)) ** 2) * geo[j, NB] ** 2)
                w /= (0.62 + 0.35 * geo[j, RND + 9 - k]) ** 2
                grain -= 0.20 * detail * in_nuc * (1.0 - 0.55 * w) * _gauss(0.5 * w)
    out[0] = p
    out[1] = a
    out[2] = grain


@fast
def _fringe(d, slope, w):
    """Refraction at the surface of the tissue; ``d``: depth below it.  In focus the border is a
    fine dark line with a faint bright one outside.  Where the sheet leans, its outline lies above
    or below the focal plane: a bright and a dark band, which swap sides through focus."""
    q = d / w
    line = _gauss(0.5 * ((q - 0.15) / 0.62) ** 2)
    halo = _gauss(0.5 * ((q + 1.55) / 0.85) ** 2)
    x = 1.9 * slope / (0.35 + abs(slope))
    band = _gauss(0.5 * ((q - 1.5) / 1.1) ** 2) - _gauss(0.5 * ((q + 1.2) / 1.0) ** 2)
    return -0.50 * line + 0.17 * halo + 0.21 * x * band


@fast
def shade_wall(opd, dark, lens, warp, ids, surf, geo, x0, y0, z, ppu, res, tile_a, tile_b, speck, mix, layer, depth):
    """The epithelium in the focal plane: optical path, absorption and direct contrast."""
    hh, ww = opd.shape
    px = 1.0 / ppu
    grid = res * px
    kid = np.zeros(NEAR + 1, np.int64)
    ev = np.zeros((NEAR + 1, 6))
    f = np.zeros(3)
    at = np.zeros(6)
    fine = min(1.0, 0.35 + 0.33 * ppu)
    detail = _s01((ppu - 1.2) / 2.8)
    s2 = 0.42 ** 2 + (0.35 * px) ** 2
    wide = 0.55 + 0.30 * depth                             # width of a fringe (um)
    inner = wide * (1.2 - 0.45 * detail)
    reach = 5.0 * wide
    # which of two sets of vesicles is in focus in each cell
    upper = 0.5 + 0.5 * np.sin(1.1 * z + layer + 6.28 * geo[:, RND + 4])
    upper = upper * upper * (3.0 - 2.0 * upper)
    for r in range(hh):
        rc = min(int((r + 0.5) * grid), ids.shape[0] - 1)
        for c in range(ww):
            cc = min(int((c + 0.5) * grid), ids.shape[1] - 1)
            if ids[rc, cc, 0] < 0 or not _surface(surf, warp, r, c, grid, at):
                continue
            u, v, w0 = at[0], at[1], at[2]
            if u < -4.5 * wide or v < -4.5 * wide:
                continue
            x = x0 + (c + 0.5) * px + at[4]
            y = y0 + (r + 0.5) * px + at[5]
            solid = _s01(w0 / 0.3)
            slope = max(-1.0, min(1.0, at[3]))
            steep = 1.0 - slope * slope                    # no outline where the sheet lies flat
            inside = 0.0
            far = 9.0
            bulge = crypt = 0.5
            if u > -2.2 and v > -2.2:
                m = _cells(ids, rc, cc, x, y, z, geo, kid, ev)
                i = kid[0]
                _organelles(geo, i, x, y, z, ev[0, 0], ev[0, 1], tile_a, tile_b, speck, mix, upper[i], fine, detail, f)
                p, a0, grain, sw, line = f[0], f[1], f[2], 1.0, 0.0
                bulge, crypt, flat = geo[i, RND + 11], geo[i, CRYPT], abs(geo[i, NZ])
                for b in range(1, m):
                    k = kid[b]
                    e, nc = _between(ev, 0, b)
                    e = abs(e)
                    # the surface dips at a contact; between sisters only as the furrow deepens
                    far = min(far, e + 9.0 * (1.0 - geo[i, CUT]) if k == geo[i, PAIR] else e)
                    sig2 = s2 + depth * depth * nc * nc
                    q = e * e / sig2
                    if q > 12.0:
                        continue
                    sg = 1.0 / math.sqrt(sig2)
                    w = 0.45 * sg * _gauss(0.5 * q)
                    if k == geo[i, PAIR]:
                        w *= _s01((geo[i, CUT] * 1.25 * geo[i, H] - v) / 3.0)
                    line = max(line, w)
                    if q > 1.2:
                        continue
                    w = (math.exp(-2.1 * math.sqrt(q)) - 0.1002) / 0.8998
                    if w > 0.0:                          # the other cell is within the section
                        _organelles(geo, k, x, y, z, ev[b, 0], ev[b, 1], tile_a, tile_b, speck, mix, upper[k], fine,
                                    detail * _s01(4.0 * w - 0.4), f)
                        p += w * f[0]
                        a0 += w * f[1]
                        grain += w * f[2]
                        bulge += w * geo[k, RND + 11]
                        crypt += w * geo[k, CRYPT]
                        flat += w * abs(geo[k, NZ])
                        sw += w
                sw = 1.0 / sw
                bulge *= sw
                crypt *= sw
                # free surfaces are scalloped: every cell bulges a little, basally and at the lumen
                if min(u, v) < reach:
                    dome = 0.4 - math.exp(-far / 1.6)
                    u += 0.9 * dome * (0.4 + bulge)
                    v += 0.7 * dome
                soft = 0.7 + 0.35 * depth * flat * sw
                inside = _s01(0.5 + 0.5 * u / soft) * _s01(0.5 + 0.5 * v / soft) * solid
                opd[r, c] += (p * sw - 0.13 * line) * inside
                dark[r, c] += (a0 * sw + 0.04 * line) * inside
                lens[r, c] += grain * sw * inside
            if min(u, v) > reach:
                continue
            # gel and lumen content bend light differently, and nowhere is the border even
            rough = _tile(tile_b, x * 0.55 + 0.4 * z, y * 0.55)
            rough = 0.5 * rough + 1.1 * rough * rough
            x = steep * solid
            if v < reach:
                lens[r, c] += x * (0.35 + 1.3 * rough) * _fringe(v, slope, wide)
                dark[r, c] += solid * (0.04 + 0.30 * rough * steep) * _gauss(0.5 * (v / (0.9 * wide)) ** 2)
            if u < reach:
                lens[r, c] += x * (0.25 + 0.9 * rough) * (0.55 + 0.20 * detail) * _fringe(u, slope, inner)
            # brush border: a dense fringe of microvilli on the lumen side, long on villus cells
            if detail > 0.0 and -3.0 < u < 2.0:
                q = _tile(speck, 7.0 * x0 + 9.0 * (c * px), 7.0 * y0 + 9.0 * (r * px))
                w = 1.0 - 0.6 * crypt
                x = w * _gauss(0.5 * ((u + 0.85) / 0.45) ** 2) * solid * detail
                lens[r, c] += x * (0.10 + 0.90 * q)
                dark[r, c] += 0.22 * w * _gauss(0.5 * ((u - 0.2) / 0.35) ** 2) * solid * detail
                dark[r, c] += 0.55 * x * (0.6 + 2.0 * abs(q))


@fast
def draw_granules(opd, dark, lens, n, geo, x0, y0, z, ppu, depth):
    """Secretory granules of Paneth cells: about 1 um, strongly refractile, packed towards the lumen.
    Each is a little ball lens: a bright spot in a dark ring on one side of focus, the reverse on
    the other, a dark outline in between."""
    hh, ww = opd.shape
    for i in range(n):
        if geo[i, PAN] < 0.08 or abs(geo[i, PZ] - z) > 16.0:
            continue
        pan, h, sn, d = geo[i, PAN], geo[i, H], geo[i, SN], 2.0 * geo[i, HALF]
        for g in range(20):
            a = (g * 0.754877 + geo[i, RND + 4]) % 1.0
            b = (g * 0.569840 + geo[i, RND + 5]) % 1.0
            e = (g * 0.362890 + geo[i, RND + 6]) % 1.0
            if e > 0.35 + 0.65 * pan:
                continue
            s = -0.47 * h + 1.6 + a * max(3.0, sn + 0.47 * h - 4.4)
            q = 0.40 * d * math.sqrt(b)
            f = 6.2832 * ((g * 0.618034 + geo[i, RND + 7]) % 1.0) + 0.5 * geo[i, WOB1]
            ca = q * math.cos(f) + 0.35 * math.sin(3.0 * geo[i, WOB2] + g)
            sa = q * math.sin(f) + 0.35 * math.sin(3.0 * geo[i, WOB1] + 2.0 * g)
            gz = geo[i, PZ] + s * geo[i, NZ] + ca * geo[i, T1Z] + sa * geo[i, T2Z] - z
            if abs(gz) > 7.0:
                continue
            gx = geo[i, PX] + s * geo[i, NX] + ca * geo[i, T1X] + sa * geo[i, T2X]
            gy = geo[i, PY] + s * geo[i, NY] + ca * geo[i, T1Y] + sa * geo[i, T2Y]
            rad = 0.45 + 0.45 * ((g * 0.41 + geo[i, RND + 1]) % 1.0)
            sg = math.sqrt(0.50 * rad * rad + (0.16 * gz) ** 2 + (0.32 / ppu) ** 2)
            amp = pan * rad * rad / (sg * sg + 0.12) * _gauss(0.5 * (gz / (2.2 + depth)) ** 2)
            side = -gz / (0.7 + abs(gz)) + 0.35
            m = int(3.6 * sg * ppu) + 1
            cx = (gx - x0) * ppu - 0.5
            cy = (gy - y0) * ppu - 0.5
            iq = 1.0 / (sg * ppu) ** 2
            for r in range(max(0, int(cy) - m), min(hh, int(cy) + m + 2)):
                for c in range(max(0, int(cx) - m), min(ww, int(cx) + m + 2)):
                    q = ((r - cy) ** 2 + (c - cx) ** 2) * iq
                    w = amp * _gauss(0.5 * q)
                    opd[r, c] += 0.25 * w
                    dark[r, c] += 0.16 * w
                    lens[r, c] += w * (0.70 * side * (1.0 - 0.75 * q) - 0.34 * q * (1.0 - 0.25 * q))


# ──────────────────────────────────────────────────────────────────────────────
# Nuclei
# ──────────────────────────────────────────────────────────────────────────────


@fast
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
                           l1 * 3.0 + 64.0 * rnd[i, 9] + 1.5 * wob[i, 5], l2 * 3.0 + 64.0 * rnd[i, 0])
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
                con = fine * (1.0 - 0.85 * cond[i])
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


@fast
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


@fast
def spread_layers(phase, dark, lens, lo, hi, m, pos, nrm, d, h, weight, opaque, x0, y0, z, ppu, blur):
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
        op = opaque[i]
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
                dark[r, c] += v * op
                lens[r, c] += v * dz * (gx * gx + gy * gy - tr)


@fast
def draw_bodies(opd, dark, lens, fluo, mode, m, pos, rad, mass, ecad, solid, rnd, spin, asp, glow, x0, y0, z,
                ppu, blur, sz, tile, drift):
    """Dead cells, fragments and debris.  mode 0: transmitted light, 1: E-cadherin.
    ``asp``: length / width, ``glow``: 1 for swollen, refractile bodies that act as lenses."""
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
        ext = 1.35 * r0 * math.sqrt(asp[i]) + 3.2 * soft
        qa = 1.0 / math.sqrt(asp[i])
        qb = math.sqrt(asp[i])
        cx = (pos[i, 0] - x0) * ppu - 0.5
        cy = (pos[i, 1] - y0) * ppu - 0.5
        k = int(ext * ppu) + 1
        if cx + k < 0 or cy + k < 0 or cx - k > ww or cy - k > hh:
            continue
        q = (1.0 - 0.85 * glow[i]) / asp[i] ** 1.5         # swollen cells are round, smears smooth
        a1 = 0.26 * rnd[i, 1] * q
        a2 = 0.20 * rnd[i, 2] * q
        a3 = 0.12 * rnd[i, 3] * q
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
                lx = (ca * qx + sa * qy) * qa
                ly = (ca * qy - sa * qx) * qb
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
                    lens[r, c] += ((dz / (6.0 + abs(dz))) * v * (1.0 - 2.4 * (1.0 - p))
                                   * 0.55 * (1.0 - 0.5 * solid[i]) / asp[i])
                    if glow[i] > 0.0:
                        q = (q / (0.62 * r0 + 0.5 * b)) ** 2
                        lens[r, c] += glow[i] * level * (0.62 * _gauss(q) - 0.50 * p * (1.0 - _gauss(q)))
                else:
                    rim = 4.0 * p * (1.0 - p)
                    fluo[r, c] += ecad[i] * level * (0.22 * p * (1.0 + 1.2 * t * tw) + 0.40 * rim * (0.7 + t))


@fast
def compose(img, a, near, wide, dark, lens, low, tile, speck, x0, y0, z, ppu, level, light):
    """Puts the brightfield image together.  ``a, near, wide``: optical path of the section, at two
    more blurs: partially coherent light shows its small-scale curvature.  ``low``: absorption,
    contrast and debris cloud of everything that is out of focus."""
    first = 0.5 + 0.5 * math.sin(0.9 * z)                  # other crumbs come into focus with depth
    crisp = 0.30 + 0.70 * _s01((ppu - 0.8) / 2.0)
    for r in range(img.shape[0]):
        for c in range(img.shape[1]):
            d = dark[r, c] + low[r, c, 0]
            q = low[r, c, 2]
            if q > 0.004:                                  # slime and crumbs between the dead cells
                x, y = x0 + c / ppu, y0 + r / ppu
                t = 0.55 * _tile(tile, x * 0.8, y * 0.8) + 0.75 * _tile(tile, x * 2.1 + 31.0, y * 2.1)
                q = level * q / (1.0 + 0.45 * q)
                d += q * 2.2 * t * t
                t = max(0.0, 2.6 * t - 1.1)                 # crumbs sit where the slime is dense
                t *= (first * (_tile(speck, x * 2.3, y * 2.3) + 0.7 * _tile(speck, x * 5.1 + 40.0, y * 5.1))
                      + (1.0 - first) * (_tile(speck, x * 2.3 + 77.0, y * 2.3)
                                         + 0.7 * _tile(speck, x * 5.1, y * 5.1 + 90.0)))
                q = 5.0 * crisp * min(1.0, 2.0 * q) * t
            else:
                q = 0.0
            x = q + 1.05 * (a[r, c] - near[r, c]) + 0.38 * (a[r, c] - wide[r, c]) + lens[r, c] + low[r, c, 1]
            x = x / (1.0 + 2.1 * x) if x > 0.0 else x / (1.0 - 1.05 * x)      # light is finite both ways
            img[r, c] = light * math.exp(-max(d, -0.05)) * (1.0 + x)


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


def vesicle_tile(rng) -> np.ndarray:
    """Contrast of small organelles at 6 pixels per um: round vesicles with a bright core and a dark
    outline, a few dark ones, and rod-shaped mitochondria; periodic."""
    out = np.zeros((NT, NT))
    yy, xx = np.mgrid[-10:11, -10:11].astype(float)
    for _ in range(760):
        r, c = rng.integers(0, NT, 2)
        kind = rng.random()
        size = 0.75 + 1.7 * rng.random() ** 1.8
        asp = rng.uniform(1.8, 2.8) if kind > 0.62 else rng.uniform(1.0, 1.25)
        a = rng.uniform(0, np.pi)
        u, v = (np.cos(a) * xx + np.sin(a) * yy) / asp, -np.sin(a) * xx + np.cos(a) * yy
        q = (u * u + v * v) / (size * size)
        amp = rng.uniform(0.10, 0.34) * (1.0 if kind < 0.45 else -0.5)
        np.add.at(out, ((r + np.arange(-10, 11))[:, None] % NT, (c + np.arange(-10, 11))[None] % NT),
                  amp * (1.0 - 0.55 * q) * np.exp(-0.5 * q))
    return (out - out.mean()).astype(np.float32)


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
