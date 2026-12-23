"""Compiled drawing kernels.  All of them work directly in camera pixels at any magnification.

``ox, oy`` is the world position of the upper left corner of the field of view and ``sc`` the
number of pixels per um.  The dish is periodic (``W, H``), so every object may be seen twice.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.fucci.mechanics import N_RAY, TAU, ray


def _fast(**options):
    """Compile for pictures: no zero-division checks, rounding order is free."""
    return njit(cache=True, nogil=True, fastmath=True, error_model="numpy", **options)


@_fast(inline="always")
def _sample(tile, ppu, x, y):
    """Bilinear look into a periodic tile at the position ``x, y`` (um)."""
    n = tile.shape[0]
    fx, fy = x * ppu, y * ppu
    ix, iy = math.floor(fx), math.floor(fy)
    ax, ay = fx - ix, fy - iy
    i0, j0 = int(ix) % n, int(iy) % n
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    return ((tile[j0, i0] * (1.0 - ax) + tile[j0, i1] * ax) * (1.0 - ay)
            + (tile[j1, i0] * (1.0 - ax) + tile[j1, i1] * ax) * ay)


@_fast(inline="always")
def _step(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@_fast()
def _images(x, y, r, ox, oy, sc, W, H, w, h, out):
    """Boxes (in pixels) of all periodic images of a disc that touch the field of view."""
    m = 0
    fw, fh = w / sc, h / sc
    x0, y0 = ox + (x - ox) % W, oy + (y - oy) % H
    for a in (-1, 0, 1):
        cx = x0 + a * W - ox
        if cx + r <= 0.0 or cx - r >= fw:
            continue
        for b in (-1, 0, 1):
            cy = y0 + b * H - oy
            if cy + r <= 0.0 or cy - r >= fh or m >= out.shape[0]:
                continue
            out[m, 0], out[m, 1] = cx, cy
            m += 1
    return m


@_fast()
def draw_nuclei(buf, ox, oy, sc, W, H, idx, x, y, ang, nr, amp, soft, grain, ta, tb, share, tex, nucleoli, nz, hole,
                rim, dome):
    """Add the light of the nuclei: outline, thickness, chromatin grain and nucleoli.

    ``hole`` is the contrast of the nucleoli (positive: dark), ``rim`` the brighter envelope,
    ``dome`` the share of the brightness that follows the height of the nucleus.
    """
    h, w = buf.shape
    ppu = ta.shape[0] / 64.0
    img = np.empty((4, 2))
    for q in range(len(idx)):
        k = idx[q]
        if amp[k] <= 1e-3:
            continue
        rmax = 0.0
        rbar = 0.0
        for a in range(N_RAY):
            rmax = max(rmax, nr[k, a])
            rbar += nr[k, a] / N_RAY
        sf = 1.4 * soft[k]
        reach = rmax * 1.02 + sf
        ca, sa = math.cos(ang[k]), math.sin(ang[k])
        g = grain[k]
        for m in range(_images(x[k], y[k], reach, ox, oy, sc, W, H, w, h, img)):
            cx, cy = img[m, 0], img[m, 1]
            x0, x1 = max(0, int((cx - reach) * sc)), min(w, int((cx + reach) * sc) + 2)
            y0, y1 = max(0, int((cy - reach) * sc)), min(h, int((cy + reach) * sc) + 2)
            for j in range(y0, y1):
                v = (j + 0.5) / sc - cy
                for i in range(x0, x1):
                    u = (i + 0.5) / sc - cx
                    r2 = u * u + v * v
                    if r2 > reach * reach:
                        continue
                    a, b = ca * u + sa * v, -sa * u + ca * v
                    r = math.sqrt(r2)
                    d = ray(nr, k, math.atan2(b, a)) - r if r > 0.3 else nr[k, 0]
                    if d <= -sf:
                        continue
                    edge = _step(0.5 + 0.5 * d / sf)
                    t = min(max(d, 0.0) / (0.62 * rbar), 1.0)
                    val = 1.0 - dome + dome * math.sqrt(1.0 - (1.0 - t) * (1.0 - t))
                    sx, sy = a + tex[k, 0], b + tex[k, 1]
                    c = _sample(ta, ppu, sx, sy) * (1.0 - share) + _sample(tb, ppu, sx, sy) * share
                    ragged = 0.20 * _sample(tb, ppu, 0.45 * sx, 0.45 * sy)
                    f = 1.0 + g * c
                    if rim > 0.0:
                        f += rim * math.exp(-((d - 0.35) / 0.45) ** 2)
                    for p in range(nucleoli.shape[1]):
                        rn = nucleoli[k, p, 2] * rbar
                        if rn <= 0.0:
                            break
                        du, dv = a - nucleoli[k, p, 0] * rbar, b - nucleoli[k, p, 1] * rbar
                        e = nucleoli[k, p, 4]
                        dd = math.sqrt(du * du * (1.0 + e) + dv * dv * (1.0 - e)) / rn - ragged
                        if dd < 1.9:
                            f_in = _step((1.22 + sf / rn * 0.5 - dd) / (0.42 + sf / rn))
                            faint = rn * rn / (rn * rn + 0.7 * soft[k] * soft[k])       # washed out by blur
                            f *= 1.0 - hole * faint * f_in * (1.0 - 0.32 * abs(nucleoli[k, p, 3]))
                            if hole > 0.0:                # chromatin is packed around the nucleolus
                                f += 0.16 * hole * g / (g + 0.1) * math.exp(-((dd - 1.4) / 0.35) ** 2)
                    buf[j, i] += amp[k] * edge * val * max(f, 0.05)


@_fast()
def draw_chromosomes(buf, ox, oy, sc, W, H, idx, x, y, wx, wy, ang, rn, u, cond, poles, axc, axs, tilt, size, chrom, amp, t,
                     soft, eat):
    """Condensed chromosomes as a crowd of short rods.

    They thicken in place, gather on the plate one after the other, tremble there, part, bend
    around the poles and melt together.  With ``eat`` > 0 they are cut out of ``buf`` instead,
    as the reporters in the cytoplasm cannot enter them.
    """
    h, w = buf.shape
    img = np.empty((4, 2))
    acc = np.zeros((1, 1), np.float32)
    for q in range(len(idx)):
        k = idx[q]
        if cond[k] <= 0.002 or amp[k] <= 1e-3:
            continue
        early = rn[k] + math.hypot(wx[k] - x[k], wy[k] - y[k]) if poles[k] <= 0.02 else 0.0
        reach = max(11.0 * math.sqrt(size[k]) + poles[k], early) + 3.0 + 3.0 * soft[k]
        prog = u[k]
        wide = 6.6 * math.sqrt(size[k]) * (1.0 - 0.20 * _step((prog - 0.52) / 0.3) - 0.10 * _step((prog - 0.74) / 0.2))
        apart = poles[k]
        two = 2 if apart > 0.02 else 1
        ana = _step((prog - 0.52) / 0.10)
        tel = _step((prog - 0.72) / 0.18)
        slim = 0.42 + 0.20 * tel
        sg = math.sqrt(slim * slim + soft[k] * soft[k])
        gain = 1.35 * slim / sg * (1.0 if two == 2 else 2.0) * (1.0 + 0.25 * tel)
        for m in range(_images(x[k], y[k], reach, ox, oy, sc, W, H, w, h, img)):
            cx, cy = img[m, 0], img[m, 1]
            bx0, bx1 = max(0, int((cx - reach) * sc)), min(w, int((cx + reach) * sc) + 2)
            by0, by1 = max(0, int((cy - reach) * sc)), min(h, int((cy + reach) * sc) + 2)
            if bx1 <= bx0 or by1 <= by0:
                continue
            if acc.shape[0] < by1 - by0 or acc.shape[1] < bx1 - bx0:
                acc = np.zeros((by1 - by0, bx1 - bx0), np.float32)
            acc[:by1 - by0, :bx1 - bx0] = 0.0
            nxo = wx[k] - x[k] if two == 1 else 0.0
            nyo = wy[k] - y[k] if two == 1 else 0.0
            for c in range(chrom.shape[1]):
                a0, r0 = chrom[k, c, 0], chrom[k, c, 1]
                late = chrom[k, c, 7]
                gather = _step((prog - 0.18 - 0.10 * late) / 0.17)
                hx, hy = rn[k] * r0 * math.cos(a0 + ang[k]) + nxo, rn[k] * r0 * math.sin(a0 + ang[k]) + nyo
                yp, zp = wide * r0 / 0.86 * math.sin(a0), wide * r0 / 0.86 * math.cos(a0)
                shake = 0.20 * (1.0 - 0.7 * ana)
                jx = shake * math.sin(1.5 * t + chrom[k, c, 6]) + 0.5 * shake * math.sin(2.6 * t + 2.0 * chrom[k, c, 6])
                jy = 0.8 * shake * math.sin(1.2 * t + 1.7 * chrom[k, c, 6])
                for s in range(two):
                    sign = 2.0 * s - 1.0
                    xp = 0.62 * chrom[k, c, 3] * (1.0 - 0.45 * ana) + jx + zp * math.sin(tilt[k]) * (1.0 - 0.75 * ana)
                    yq = yp + jy
                    if two == 2:
                        pull = apart * (1.0 - 0.17 * late * _step((prog - 0.52) / 0.05) * (1.0 - tel))
                        xp += sign * (pull + ana * 0.026 * (yq * yq - 0.3 * wide * wide))
                    # Spindle frame to world
                    px = axc[k] * xp - axs[k] * yq
                    py = axs[k] * xp + axc[k] * yq
                    swirl = 2.2 * gather * (1.0 - gather)
                    px = hx + (px - hx) * gather - swirl * (py - hy) * 0.35
                    py = hy + (py - hy) * gather + swirl * (px - hx) * 0.35
                    base = math.atan2(axs[k], axc[k])
                    da = chrom[k, c, 4] * (1.0 - 0.4 * ana) + (0.0 if two == 1 else -0.10 * sign * yq * ana)
                    th = base + da + (1.0 - gather) * (a0 * 3.0)
                    lc, ls = math.cos(th), math.sin(th)
                    half = 1.25 * chrom[k, c, 5] * (1.0 - 0.20 * ana)
                    ext = half + 2.6 * sg
                    qx, qy = cx + px, cy + py
                    x0, x1 = max(bx0, int((qx - ext) * sc)), min(bx1, int((qx + ext) * sc) + 2)
                    y0, y1 = max(by0, int((qy - ext) * sc)), min(by1, int((qy + ext) * sc) + 2)
                    for j in range(y0, y1):
                        v = (j + 0.5) / sc - qy
                        for i in range(x0, x1):
                            z = (i + 0.5) / sc - qx
                            al = lc * z + ls * v
                            ac = -ls * z + lc * v
                            over = max(abs(al) - half, 0.0)
                            e = (ac * ac + over * over) / (2.0 * sg * sg)
                            if e < 5.0:
                                acc[j - by0, i - bx0] += gain * math.exp(-e)
            for j in range(by0, by1):
                for i in range(bx0, bx1):
                    a = acc[j - by0, i - bx0]
                    if a > 1e-3:
                        c = (1.0 - math.exp(-0.42 * a)) * cond[k]
                        if eat > 0.0:
                            buf[j, i] *= 1.0 - eat * c
                        else:
                            buf[j, i] += amp[k] * c


@_fast(inline="always")
def _outline(u, v, r2, R, e1, e2, lob):
    """Depth (um) below the outline of a cell body: positive inside."""
    r = math.sqrt(r2)
    if r < 0.5:
        return R
    c, s = u / r, v / r
    c2, s2 = c * c - s * s, 2.0 * c * s
    c3, s3 = c2 * c - s2 * s, c2 * s + s2 * c
    c4, s4 = c2 * c2 - s2 * s2, 2.0 * c2 * s2
    c5, s5 = c4 * c - s4 * s, c4 * s + s4 * c
    e = e1 * c2 + e2 * s2
    f = lob[0] * c3 + lob[1] * s3 + lob[2] * c4 + lob[3] * s4 + lob[4] * c5 + lob[5] * s5
    return R * (1.0 + e + 0.5 * e * e + f) - r


@_fast()
def paint_bodies(depth, gap, own, ox, oy, sc, W, H, x, y, R, e1, e2, lob, gain, group, pinch, wob, tile, off, nx, ny, rn, keep):
    """Share the dish out among the cell bodies: every point belongs to the cell it lies deepest in.

    ``depth``: distance to the free outline of the owner, ``gap``: distance to the contact line.
    ``group``: the two lobes of a dividing cell have the same number; the line between them fades in
    with ``pinch``.  A nucleus (``nx, ny, rn``) is never left outside: the border bends around it.
    """
    h, w = depth.shape
    ppu = tile.shape[0] / 64.0
    first = np.zeros((h, w), np.float32)
    second = np.zeros((h, w), np.float32)
    depth[:] = 0.0
    own[:] = -1
    img = np.empty((4, 2))
    for k in range(len(x)):
        if R[k] < 0.8:
            continue
        e = math.hypot(e1[k], e2[k])
        reach = R[k] * (1.0 + e + 0.5 * e * e + np.abs(lob[k]).sum()) + 2.2 * wob[k]
        if keep[k] > 0.0:
            reach = max(reach, math.hypot(nx[k], ny[k]) + 1.3 * rn[k])
        for m in range(_images(x[k], y[k], reach, ox, oy, sc, W, H, w, h, img)):
            cx, cy = img[m, 0], img[m, 1]
            x0, x1 = max(0, int((cx - reach) * sc)), min(w, int((cx + reach) * sc) + 2)
            y0, y1 = max(0, int((cy - reach) * sc)), min(h, int((cy + reach) * sc) + 2)
            for j in range(y0, y1):
                v = (j + 0.5) / sc - cy
                for i in range(x0, x1):
                    u = (i + 0.5) / sc - cx
                    r2 = u * u + v * v
                    if r2 > reach * reach:
                        continue
                    d = _outline(u, v, r2, R[k], e1[k], e2[k], lob[k])
                    q2 = ((u - nx[k]) ** 2 + (v - ny[k]) ** 2) / (rn[k] * rn[k])
                    if q2 < 3.2:
                        d += keep[k] * 7.0 * (1.0 - q2 / 3.2) ** 2
                    # Unevenness of the border; deep inside nobody else has a claim
                    near = min((math.sqrt(r2) / R[k] - 0.40) * 4.0, 1.0)
                    if near > 0.0 and d > -2.5 * wob[k]:
                        d += near * wob[k] * _sample(tile, ppu, u + off[k, 0], v + off[k, 1])
                    if d <= 0.0:
                        continue
                    s = d * gain[k]
                    if s > first[j, i]:
                        o = own[j, i]
                        if o >= 0 and group[o] == group[k]:
                            second[j, i] = max(second[j, i], first[j, i] - (1.0 - pinch[k]) * 40.0)
                        else:
                            second[j, i] = first[j, i]
                        first[j, i] = s
                        depth[j, i] = d
                        own[j, i] = k
                    else:
                        if group[own[j, i]] == group[k]:
                            s -= (1.0 - pinch[k]) * 40.0
                        if s > second[j, i]:
                            second[j, i] = s
    for j in range(h):
        for i in range(w):
            o = own[j, i]
            gap[j, i] = (first[j, i] - max(second[j, i], 0.0)) / (1.0 + gain[o]) if o >= 0 else 0.0


@_fast()
def fill_round(buf, ox, oy, sc, W, H, idx, x, y, R, sep, axc, axs, e1, e2, lob, amp, soft):
    """Light from the whole body of rounded cells (their nuclear envelope has gone)."""
    h, w = buf.shape
    img = np.empty((4, 2))
    for q in range(len(idx)):
        k = idx[q]
        if amp[k] <= 1e-3:
            continue
        reach = R[k] * 1.25 + sep[k] + 2.0 * soft[k]
        sf = 0.35 + 1.3 * soft[k]
        for m in range(_images(x[k], y[k], reach, ox, oy, sc, W, H, w, h, img)):
            cx, cy = img[m, 0], img[m, 1]
            x0, x1 = max(0, int((cx - reach) * sc)), min(w, int((cx + reach) * sc) + 2)
            y0, y1 = max(0, int((cy - reach) * sc)), min(h, int((cy + reach) * sc) + 2)
            for j in range(y0, y1):
                v = (j + 0.5) / sc - cy
                for i in range(x0, x1):
                    u = (i + 0.5) / sc - cx
                    best = -1e3
                    for s in (-1.0, 1.0):
                        a, b = u - s * sep[k] * axc[k], v - s * sep[k] * axs[k]
                        best = max(best, _outline(a, b, a * a + b * b, R[k], e1[k], e2[k], lob[k]))
                        if sep[k] <= 0.0:
                            break
                    if best <= -sf:
                        continue
                    t = min(max(best, 0.0) / R[k], 1.0)
                    buf[j, i] += amp[k] * _step(0.5 + 0.5 * best / sf) * (0.30 + 0.70 * math.sqrt(1.0 - (1.0 - t) ** 2))


@_fast()
def draw_balls(buf, ox, oy, sc, W, H, x, y, r, amp, soft, stretch, turn, hollow, tile, rough):
    """Smooth dense bodies (chromatin of dead cells, specks).  Out of focus they turn into rings.

    ``rough`` is the contrast of their inner structure, taken from ``tile``.
    """
    h, w = buf.shape
    ppu = tile.shape[0] / 64.0
    img = np.empty((4, 2))
    for k in range(len(x)):
        if amp[k] <= 1e-3 or r[k] <= 0.0:
            continue
        s = soft[k]
        big = math.sqrt(r[k] * r[k] + 1.7 * s * s)
        level = amp[k] * r[k] * r[k] / (big * big)
        reach = 1.5 * big + 0.8 * s
        c, d = math.cos(turn[k]), math.sin(turn[k])
        sf = 0.10 * big + 0.9 * min(s, 0.55 * big) + 0.05
        ring = hollow * _step((s / r[k] - 0.8) / 1.5)
        for m in range(_images(x[k], y[k], reach, ox, oy, sc, W, H, w, h, img)):
            cx, cy = img[m, 0], img[m, 1]
            x0, x1 = max(0, int((cx - reach) * sc)), min(w, int((cx + reach) * sc) + 2)
            y0, y1 = max(0, int((cy - reach) * sc)), min(h, int((cy + reach) * sc) + 2)
            for j in range(y0, y1):
                v = (j + 0.5) / sc - cy
                for i in range(x0, x1):
                    u = (i + 0.5) / sc - cx
                    a, b = c * u + d * v, -d * u + c * v
                    q = math.sqrt(a * a * (1.0 - stretch[k]) + b * b * (1.0 + stretch[k]))
                    e = _step(0.5 + 0.5 * (big - q) / sf)
                    if e > 0.0:
                        t = min(q / big, 1.0)
                        shape = (0.45 + 0.55 * math.sqrt(1.0 - t * t)) * (1.0 - ring) + ring * (0.55 + 0.55 * t * t * t)
                        if rough > 0.0:
                            shape *= 1.0 + rough * _sample(tile, ppu, 0.4 * a + 7.3 * k, 0.4 * b + 3.1 * k) / (1.0 + s * s)
                        buf[j, i] += level * e * shape


@_fast()
def expose(sig, light, floor, shot, read, pool, start, out):
    """Camera: uneven light, stray light, photon noise and read noise, 8 bits."""
    h, w = sig.shape
    for j in range(h):
        o = start[j]
        for i in range(w):
            v = sig[j, i] * light[j, i] + floor
            v += pool[o + i] * math.sqrt(max(v, 0.0) * shot + read * read)
            out[j, i] = 0 if v < 0.0 else 255 if v > 254.5 else int(v + 0.5)


@_fast()
def cell_optics(opd, glow, depth, gap, own, ox, oy, sc, W, H, x, y, R, rnd, nx, ny, rn, off, tone, clouds, organelles, wobble):
    """Optical thickness of the sheet (``opd``) and refraction by rounded cells (``glow``).

    A spread cell is a thin skirt with a thicker middle, full of threads and granules that crowd
    near the nucleus.  Where two cells meet, one often lies over the other, so the line between
    them is sharp in one place and lost in the next.  A rounded cell is a ball with a bright rim.
    """
    h, w = opd.shape
    ppu, ppw = clouds.shape[0] / 64.0, wobble.shape[0] / 64.0
    for j in range(h):
        wy0 = oy + (j + 0.5) / sc
        for i in range(w):
            k = own[j, i]
            d = depth[j, i] if k >= 0 else -1.0
            if d <= 0.0:
                opd[j, i] = 0.0
                glow[j, i] = 0.0
                continue
            u, v = ox + (i + 0.5) / sc - x[k], wy0 - y[k]
            u -= W * math.floor(u / W + 0.5)
            v -= H * math.floor(v / H + 0.5)
            q = math.hypot(u - nx[k], v - ny[k]) / rn[k]
            su, sv = u + off[k, 0], v + off[k, 1]
            a = _sample(clouds, ppu, su, sv)
            b = _sample(organelles, ppu, sv + 17.0, su + 5.0)
            r = rnd[k]
            f = _sample(wobble, ppw, su + 31.0, sv + 11.0) if r > 0.0 or gap[j, i] < 4.0 else 0.0
            free = 1.0 - 0.75 * math.exp(-d / 0.9)
            seam = min(max(0.42 + 0.38 * f, 0.0), 1.0)
            seam += (1.0 - seam) * r
            wall = free * (1.0 - seam * math.exp(-gap[j, i] / 0.8))
            e = min(d, gap[j, i])
            skirt = 1.0 - math.exp(-e / 4.5)
            mid = math.exp(-max(q - 0.4, 0.0) ** 2 / 1.5)
            t = 0.17 + 0.09 * skirt + 0.20 * mid * skirt
            out = 0.30 + 0.70 * _step((q - 0.80) / 0.45)    # few organelles above the nucleus
            near = math.exp(-(max(q - 1.35, 0.0) / 0.85) ** 2)
            t += out * skirt * (0.022 * a + (b - 0.45) * (0.05 + 0.17 * near)) * (1.0 - 0.6 * r)
            t *= wall * tone[k]
            if r > 0.0:
                s = min(e / R[k], 1.0)
                ball = math.sqrt(1.0 - (1.0 - s) * (1.0 - s))
                t = t * (1.0 - r) + r * 0.55 * ball
                rim = math.exp(-((d - 1.0) / 1.1) ** 2) * (1.0 + 0.45 * f)
                body = _step(e / 1.0)
                glow[j, i] = r * r * r * body * (0.26 + 0.24 * rim + 0.17 * ball + 0.035 * a - 0.075 * (b - 0.45))
            else:
                glow[j, i] = 0.0
            opd[j, i] = t


@_fast()
def nucleus_optics(opd, ox, oy, sc, W, H, idx, x, y, ang, nr, amp, soft, ta, ppu, tex, nucleoli, nz):
    """Nuclei in transmitted light: paler than the cytoplasm, a fine dark envelope, dark nucleoli."""
    h, w = opd.shape
    img = np.empty((4, 2))
    for q in range(len(idx)):
        k = idx[q]
        if amp[k] <= 1e-3:
            continue
        rmax, rmin, rbar = 0.0, 1e9, 0.0
        for a in range(N_RAY):
            rmax, rmin = max(rmax, nr[k, a]), min(rmin, nr[k, a])
            rbar += nr[k, a] / N_RAY
        sf = 0.35 + 1.2 * soft[k]
        reach = rmax * 1.02 + 2.0 * sf
        ca, sa = math.cos(ang[k]), math.sin(ang[k])
        for m in range(_images(x[k], y[k], reach, ox, oy, sc, W, H, w, h, img)):
            cx, cy = img[m, 0], img[m, 1]
            x0, x1 = max(0, int((cx - reach) * sc)), min(w, int((cx + reach) * sc) + 2)
            y0, y1 = max(0, int((cy - reach) * sc)), min(h, int((cy + reach) * sc) + 2)
            for j in range(y0, y1):
                v = (j + 0.5) / sc - cy
                for i in range(x0, x1):
                    u = (i + 0.5) / sc - cx
                    r2 = u * u + v * v
                    if r2 > reach * reach:
                        continue
                    a, b = ca * u + sa * v, -sa * u + ca * v
                    r = math.sqrt(r2)
                    d = rmin - r
                    if d < 2.4 * sf:                      # close to the envelope its true shape matters
                        d = ray(nr, k, math.atan2(b, a)) - r
                    if d <= -2.0 * sf:
                        continue
                    c = _sample(ta, ppu, a + tex[k, 0], b + tex[k, 1])
                    ragged = 0.20 * _sample(ta, ppu, 0.45 * (a + tex[k, 0]), 0.45 * (b + tex[k, 1]))
                    f = -0.085 * _step(0.5 + 0.5 * d / sf) + 0.012 * c * _step(d / sf)
                    f += 0.075 * math.exp(-(d / sf) ** 2)
                    for p in range(nucleoli.shape[1]):
                        rn = nucleoli[k, p, 2] * rbar
                        if rn <= 0.0:
                            break
                        du, dv = a - nucleoli[k, p, 0] * rbar, b - nucleoli[k, p, 1] * rbar
                        e = nucleoli[k, p, 4]
                        dd = math.sqrt(du * du * (1.0 + e) + dv * dv * (1.0 - e)) / rn - ragged
                        if dd < 2.2:
                            f += 0.21 * _step((1.15 + sf / rn * 0.5 - dd) / (0.5 + sf / rn)) * (1.0 - 0.3 * abs(nucleoli[k, p, 3]))
                    opd[j, i] += amp[k] * f


@_fast()
def draw_strand(buf, ox, oy, sc, W, H, px, py, pz, amp, width, blur, focus):
    """A fibre lying in the dish: the closest point of a polyline decides."""
    h, w = buf.shape
    img = np.empty((4, 2))
    reach_all = 0.0
    n = len(px)
    mx, my = px.mean(), py.mean()
    for a in range(n):
        reach_all = max(reach_all, math.hypot(px[a] - mx, py[a] - my))
    for m in range(_images(mx, my, reach_all + 20.0, ox, oy, sc, W, H, w, h, img)):
        sx, sy = img[m, 0] - mx, img[m, 1] - my
        acc = np.zeros((h, w), np.float32)
        for a in range(n - 1):
            ax, ay, bx, by = px[a] + sx, py[a] + sy, px[a + 1] + sx, py[a + 1] + sy
            s = blur * abs(0.5 * (pz[a] + pz[a + 1]) - focus)
            g = math.sqrt(width * width + s * s)
            reach = 2.6 * g
            x0, x1 = max(0, int((min(ax, bx) - reach) * sc)), min(w, int((max(ax, bx) + reach) * sc) + 2)
            y0, y1 = max(0, int((min(ay, by) - reach) * sc)), min(h, int((max(ay, by) + reach) * sc) + 2)
            ll = (bx - ax) ** 2 + (by - ay) ** 2 + 1e-9
            for j in range(y0, y1):
                v = (j + 0.5) / sc
                for i in range(x0, x1):
                    u = (i + 0.5) / sc
                    t = min(max(((u - ax) * (bx - ax) + (v - ay) * (by - ay)) / ll, 0.0), 1.0)
                    d2 = (u - ax - t * (bx - ax)) ** 2 + (v - ay - t * (by - ay)) ** 2
                    e = d2 / (2.0 * g * g)
                    if e < 4.0:
                        acc[j, i] = max(acc[j, i], width / g * math.exp(-e))
        for j in range(h):
            for i in range(w):
                buf[j, i] += amp * acc[j, i]
