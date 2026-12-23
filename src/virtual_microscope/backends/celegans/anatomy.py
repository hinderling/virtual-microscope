"""Anatomy of a worm in body coordinates, and the kernels that paint it.

Body coordinates: ``u`` runs from the nose (0) to the tail tip (1), ``q`` from
one edge (-1) over the midline to the other (+1; positive = left of heading).
Worms lie on their side, so one edge is dorsal and the other ventral.

``map_body`` finds (u, q) for every camera pixel a body covers.  The ``shade_*``
kernels then add that pixel's optical path or fluorescence.  Small things -
gut granules, nuclei, fat droplets - are individual particles from
``particle_table`` that drift and jiggle; they are drawn by ``splat_particles``
into all channels, so DIC and fluorescence always show the same objects.

Two depth layers are painted separately, ``mid`` (pharynx, gut lumen, germ
line) and ``top`` (cuticle, muscle, skin), so that focusing moves through the
animal.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.celegans.body import radius_profile

# particle kinds
GRANULE, NUCLEUS, DROPLET, GERM = 0, 1, 2, 3


def pharynx_fraction(scale: float) -> float:
    """The pharynx is a third of an L1 but only a sixth of an adult."""
    return 0.185 + 0.165 * max(0.0, 1.0 - scale) ** 1.6


@njit(cache=True, nogil=True, fastmath=True)
def smooth(a, b, x):
    t = (x - a) / (b - a)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True, fastmath=True)
def ns(tile, x, y):
    """Bilinear lookup in a 512 px periodic noise tile."""
    fx = math.floor(x)
    fy = math.floor(y)
    ix = int(fx) & 511
    iy = int(fy) & 511
    fx = x - fx
    fy = y - fy
    jx = (ix + 1) & 511
    jy = (iy + 1) & 511
    return ((tile[iy, ix] * (1 - fx) + tile[iy, jx] * fx) * (1 - fy)
            + (tile[jy, ix] * (1 - fx) + tile[jy, jx] * fx) * fy)


@njit(cache=True, nogil=True, fastmath=True)
def hash01(a, b):
    x = math.sin(a * 127.1 + b * 311.7) * 43758.5453
    return x - math.floor(x)


@njit(cache=True, nogil=True)
def ribbon(X, Y, sub):
    """Catmull-Rom refinement of the node polyline, with unit normals."""
    n = len(X)
    m = (n - 1) * sub + 1
    px = np.empty(m); py = np.empty(m); nx = np.empty(m); ny = np.empty(m)
    for i in range(n - 1):
        i0 = max(0, i - 1); i3 = min(n - 1, i + 2)
        for k in range(sub + (1 if i == n - 2 else 0)):
            t = k / sub
            t2 = t * t; t3 = t2 * t
            a = -0.5 * t3 + t2 - 0.5 * t; b = 1.5 * t3 - 2.5 * t2 + 1.0
            c = -1.5 * t3 + 2.0 * t2 + 0.5 * t; d = 0.5 * t3 - 0.5 * t2
            j = i * sub + k
            px[j] = a * X[i0] + b * X[i] + c * X[i + 1] + d * X[i3]
            py[j] = a * Y[i0] + b * Y[i] + c * Y[i + 1] + d * Y[i3]
    for j in range(m):
        a = max(0, j - 1); b = min(m - 1, j + 1)
        tx = px[a] - px[b]; ty = py[a] - py[b]
        l = math.sqrt(tx * tx + ty * ty) + 1e-12
        nx[j] = -ty / l; ny[j] = tx / l
    return px, py, nx, ny


@njit(cache=True, nogil=True, fastmath=True)
def map_body(px, py, nx, ny, r0, plump, pad, w, h, idx, uu, qq, rr):
    """List every pixel within ``pad`` px of a body: index, u, q and radius (px).

    ``r0`` is the largest half-width in px.  Where a body folds over itself a
    pixel is listed once per layer.
    """
    m = len(px)
    cap = len(idx)
    k = 0
    for j in range(m - 1):
        ax = px[j]; ay = py[j]; bx = px[j + 1]; by = py[j + 1]
        u0 = j / (m - 1); u1 = (j + 1) / (m - 1)
        r = r0 * max(radius_profile(u0, plump), radius_profile(u1, plump)) + pad
        ex = abs(nx[j]) * r; ey = abs(ny[j]) * r
        fx = abs(nx[j + 1]) * r; fy = abs(ny[j + 1]) * r
        x0 = int(math.floor(min(ax - ex, bx - fx))); x1 = int(math.ceil(max(ax + ex, bx + fx)))
        y0 = int(math.floor(min(ay - ey, by - fy))); y1 = int(math.ceil(max(ay + ey, by + fy)))
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
            continue
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(w - 1, x1); y1 = min(h - 1, y1)
        # tangents (towards the tail) at both ends of the segment
        t0x = -ny[j]; t0y = nx[j]; t1x = -ny[j + 1]; t1y = nx[j + 1]
        for yy in range(y0, y1 + 1):
            for xx in range(x0, x1 + 1):
                da = (xx - ax) * t0x + (yy - ay) * t0y
                db = (bx - xx) * t1x + (by - yy) * t1y
                if da < 0.0 or db <= 0.0:
                    continue
                t = da / (da + db + 1e-12)
                cx = ax + (bx - ax) * t; cy = ay + (by - ay) * t
                mx = nx[j] + (nx[j + 1] - nx[j]) * t; my = ny[j] + (ny[j + 1] - ny[j]) * t
                v = (xx - cx) * mx + (yy - cy) * my
                if abs(v) > r:
                    continue
                u = u0 + (u1 - u0) * t
                R = r0 * radius_profile(u, plump)
                if abs(v) > R + pad:
                    continue
                if k >= cap:
                    return k
                idx[k] = yy * w + xx
                uu[k] = u; qq[k] = v; rr[k] = R
                k += 1
    return k


@njit(cache=True, nogil=True, fastmath=True)
def pharynx_radius(x):
    """Half-width of the pharynx as a fraction of the body's, x = u / pharynx length."""
    if x <= 0.02 or x >= 1.0:
        return 0.0
    d = min(1.0, (x - 0.02) / 0.055)                         # blunt front end behind the lips
    pc = 0.37 * math.sqrt(d * (2.0 - d)) * smooth(0.64, 0.50, x) * (1.0 + 0.25 * x)
    d = (x - 0.500) / 0.115
    mc = 0.56 * math.sqrt(max(0.0, 1.0 - d * d))
    isth = 0.185 * smooth(0.55, 0.62, x) * smooth(0.90, 0.80, x)
    d = (x - 0.880) / 0.118
    tb = 0.70 * math.sqrt(max(0.0, 1.0 - d * d)) * (1.0 + 0.10 * d)
    a = max(pc, isth)
    b = max(mc, tb)
    k = 0.07
    s = 0.5 + 0.5 * (b - a) / k
    s = 0.0 if s < 0 else (1.0 if s > 1 else s)
    return b * s + a * (1 - s) + k * s * (1 - s)


@njit(cache=True, nogil=True, fastmath=True)
def gut_shape(u, PL, adult, vs):
    """Centre and half-width of the intestine (in q); the gonad pushes it aside."""
    on = smooth(PL * 0.985, PL * 1.05 + 0.01, u) * smooth(0.925, 0.885, u)
    g = adult * math.exp(-((u - 0.505) / 0.135) ** 4)
    c = 0.40 * g * vs + 0.06 * math.sin(23.0 * u)
    hw = (0.70 - 0.20 * g) * (1.0 - 0.32 * smooth(0.80, 0.92, u)) * (0.86 + 0.14 * smooth(PL, PL + 0.07, u))
    return on, c, hw


@njit(cache=True, nogil=True, fastmath=True)
def shade_transmitted(n, idx, uu, vv, rr, mid, top, absb, cover, tile, P):
    """Optical path (mid / top layer), absorption and coverage of one body.

    P = (length, half-width [world px], scale, pharynx fraction, ventral sign,
         pump phase, time, seed, adultness, ovulation x2, opacity, age scale)
    """
    L = P[0]; R0 = P[1]; sc = P[2]; PL = P[3]; vs = P[4]
    pump = max(0.0, math.sin(6.2831853 * P[5])) ** 2
    T = P[6]; seed = P[7]; adult = P[8]; opa = P[11]; k = P[12]
    fm = mid.ravel(); ft = top.ravel(); fa = absb.ravel(); fc = cover.ravel()
    ox = seed * 37.0
    # texture octaves the camera can resolve; finer ones would flicker
    f1 = min(1.0, 0.9 * sc); f2 = min(2.6, 1.0 * sc); f3 = min(6.5, 1.0 * sc)
    hi = 1.0 if sc >= 4 else 0.55
    fine = 1.0 if sc >= 6 else 0.0
    slosh = 0.45 * math.sin(0.9 * T + seed) + 0.30 * math.sin(2.3 * T + 2 * seed)
    wcut = max(0.55, 0.16 * sc)
    body = 0.088 * opa
    for i in range(n):
        v = vv[i]; R = rr[i]; u = uu[i]; j = idx[i]
        av = abs(v)
        out = av - R
        # water is drawn up along the flank: a soft wedge beside the body
        if out > 0.0:
            fm[j] += 0.26 * R / sc / 9.0 * opa * math.exp(-out / (0.42 * R + 0.6))
            if out > 0.6:
                continue
        else:
            fm[j] += 0.26 * R / sc / 9.0 * opa
        cov = 0.5 - out
        cov = 0.0 if cov < 0 else (1.0 if cov > 1 else cov)
        q = v / (R + 1e-6)
        q = -1.0 if q < -1 else (1.0 if q > 1 else q)
        aq = abs(q)
        fc[j] = max(fc[j], cov * min(1.0, opa))
        s = u * L; y = v / sc                               # world px along / across
        Rw = R / sc
        z = math.sqrt(1.0 - q * q)
        zz = z * (1.0 - 0.18 * z)                           # slightly flattened tube
        m = body * Rw * zz * 1.22
        a = 0.0
        # --- skin: cuticle line, furrows (annuli), side ridges (alae) ---
        d = (av - R + 1.3 * wcut) / wcut
        m += 0.075 * opa * math.exp(-d * d) * min(1.0, Rw / 3.0)
        t = 0.0
        if fine > 0:
            ann = math.sin(6.2831853 * s / 0.42 + 0.9 * ns(tile, s * 0.8 + ox, y * 0.5))
            t += 0.007 * ann * (0.35 + 0.65 * aq) * smooth(0.99, 0.6, aq)
            m += 0.010 * ann * smooth(0.90, 0.985, aq) * smooth(1.0, 0.985, aq)
            if adult > 0.5 and aq < 0.12:
                t += 0.012 * math.cos(6.2831853 * y / 0.40) * smooth(0.12, 0.08, aq) * smooth(0.06, 0.10, u) * smooth(0.93, 0.88, u)
        # muscle quadrants show as faint lengthwise fibres just under the skin
        if sc >= 3 and 0.40 < aq < 0.97:
            t += 0.011 * ns(tile, s * 0.45 + ox, y * 5.0 + 40.0) * smooth(0.40, 0.55, aq) * smooth(0.97, 0.88, aq)
        # clear cytoplasm of skin and muscle: soft lumps, not flat
        m += (0.016 * ns(tile, s * f1 + ox, y * f1 + 9.0) + 0.007 * hi * ns(tile, s * f2 + ox, y * f2)
              + 0.0035 * fine * ns(tile, s * f3 + ox, y * f3 + 60.0)) * z * opa
        if u < PL * 1.05:                                      # head ganglia: a cobble of small cells
            m += 0.019 * hi * ns(tile, s * min(1.5, sc) + ox + 21.0, y * min(1.7, sc)) * smooth(0.45, 0.62, u / PL) * z * opa

        # --- pharynx ---
        x = u / PL
        inph = 0.0
        if x < 1.03:
            qc = 0.05 * math.sin(9.0 * u / PL + seed)
            rp = pharynx_radius(x)
            meta = math.exp(-((x - 0.50) / 0.07) ** 2)
            tbx = (x - 0.885 - 0.012 * pump) / 0.055
            if rp > 0.01:
                rp *= 1.0 + 0.05 * pump * (meta + math.exp(-tbx * tbx))
                pq = (q - qc) / rp
                ap = abs(pq)
                edge = (1.0 - ap) * rp * R                   # px inside the outline
                inph = smooth(-0.6, 0.9, edge)
                pz = math.sqrt(max(0.0, 1.0 - min(1.0, ap) ** 2))
                m += 0.30 * opa * pz * inph * min(1.0, rp * 2.4) * Rw / 7.0
                e = (edge - 0.5 * wcut) / (0.9 * wcut)
                m += 0.055 * opa * math.exp(-e * e) * Rw / 7.0
                # radial muscle fibres, irregular
                fr = ns(tile, s * min(8.0, sc * 1.05) + ox, y * min(1.3, sc * 0.3) + 77.0)
                fl = ns(tile, s * min(2.2, sc * 0.9) + ox, y * min(2.2, sc * 0.9) + 7.0)
                m += (0.010 * hi * fr + 0.007 * fl) * inph * opa * smooth(0.05, 0.40, ap)
                # triradiate lumen: opens during a pump
                op = 0.045 + (0.10 * meta + 0.035) * pump
                lw = max(op * rp * Rw * 2.0, 0.62 / sc)
                yl = (y - qc * Rw) / lw
                lum = smooth(0.02, 0.10, x) * smooth(0.985, 0.94, x)
                m -= (0.10 + 0.10 * pump * meta) * opa * math.exp(-yl * yl) * lum
                m += 0.035 * opa * math.exp(-((abs(yl) - 1.9) / 0.8) ** 2) * lum
                # grinder: three interlocking plates in the back bulb that rock with
                # each pump; every animal lies a little differently on its side
                if x > 0.76:
                    gy = pq * 2.1
                    g2 = tbx * tbx * 1.2 + gy * gy
                    g0 = math.exp(-g2)
                    lie = 0.5 * math.sin(3.7 * seed) + 0.7 * pump
                    teeth = math.cos(3.0 * math.atan2(gy, 1.1 * tbx) + lie) * math.sqrt(g2) * 1.5
                    teeth += 0.45 * ns(tile, s * 1.1 + ox, y * 1.1 + 140.0) - 0.35 * math.exp(-5.0 * g2)
                    m += 0.13 * opa * g0 * teeth
                    a += 0.30 * g0
        # nerve ring: a smooth collar across the isthmus
        if 0.58 < x < 0.82 and inph < 0.9:
            m += 0.035 * opa * math.exp(-((x - 0.70 - 0.05 * q) / 0.045) ** 2) * z * (1 - inph)

        # --- intestine ---
        on, gc, gh = gut_shape(u, PL, adult, vs)
        if on > 0.0:
            gq = (q - gc) / gh
            eg = on * smooth(1.10, 0.72, abs(gq)) * (1.0 - inph)
            if eg > 0.0:
                n1 = ns(tile, (s + slosh) * f2 + ox, y * f2 + 200.0)
                n2 = ns(tile, (s - 0.6 * slosh) * f3 + ox + 90.0, (y + 0.10 * slosh) * f3 + 31.0)
                n0 = ns(tile, s * 0.36 + ox + 13.0, y * 0.36)
                m += eg * opa * (0.034 * n1 + 0.021 * hi * n2 + 0.030 * n0 + 0.045)
                a += eg * (0.20 + 0.06 * n0 + 0.05 * n1) * min(1.0, Rw / 4.0)
                # lumen: winding slit between the paired gut cells, moving with its content
                yl = y - Rw * (gc + 0.20 * gh * math.sin(31.0 * u + seed) + 0.11 * gh * math.sin(74.0 * u + 0.35 * T))
                lw = max(0.6 / sc, 0.055 * Rw * (1.0 + 1.4 * math.exp(-((u - PL - 0.03) / 0.025) ** 2)))
                e = yl / lw
                m -= 0.085 * opa * eg * math.exp(-e * e)
                m += 0.030 * opa * eg * math.exp(-((abs(e) - 1.8) / 0.7) ** 2)
                # borders between the nine gut cell rings
                c = u * 11.0 + 0.10 * q
                c = (c - math.floor(c) - 0.5) * L / 11.0 / max(0.35, 0.8 / sc)
                m -= 0.020 * eg * math.exp(-c * c) * opa

        # --- gonad of the adult: maturing eggs lie on the belly side ---
        if adult > 0.0:
            for arm in range(2):
                e = (0.352 - u) if arm == 0 else (u - 0.658)   # distance from spermatheca
                if -0.018 < e < 0.150:
                    ov = P[9 + arm]
                    ov = ov * ov * (3 - 2 * ov)
                    qo = (q * -vs - 0.36) / 0.52               # belly side
                    if abs(qo) < 1.05:
                        # oocytes grow towards the spermatheca; the row advances by one
                        c = e / 0.0265 + ov * 1.0
                        c = c if c < 1.6 else 1.6 + (c - 1.6) * 1.25
                        cid = math.floor(c)
                        env = smooth(1.02, 0.80, abs(qo)) * smooth(0.150, 0.125, e) * smooth(-0.018, -0.004, e) * adult
                        fr = (c - cid - 0.5)
                        dpx = (0.5 - abs(fr)) * 0.0265 * L * sc
                        m += env * opa * (0.030 * ns(tile, s * f2 + 300.0, y * f2 + 5.0) + 0.05)
                        m -= env * opa * 0.055 * math.exp(-(dpx / max(0.8, 0.25 * sc)) ** 2)
                        # clear nucleus with one nucleolus
                        dx = fr * 0.0265 * L; dy = qo * 0.52 * Rw
                        rn = math.sqrt(dx * dx + dy * dy)
                        nr = 1.75
                        m -= env * opa * 0.075 * smooth(nr + 0.4, nr - 0.35, rn)
                        m += env * opa * 0.075 * math.exp(-(rn / 0.55) ** 2)
                    # spermatheca: a pouch of tiny sperm
                    if e < 0.004:
                        m += 0.05 * opa * ns(tile, s * f3 + 11.0, y * f3) * math.exp(-((e + 0.008) / 0.007) ** 2) * smooth(1.0, 0.6, abs(qo)) * adult
            # vulva: a slit through the belly wall with lips
            e = (u - 0.505) * L
            y2 = -vs * y
            sl = math.exp(-(e / max(0.45, 0.6 / sc)) ** 2) * smooth(0.45 * Rw, 0.75 * Rw, y2)
            m -= 0.11 * sl * adult * opa
            m += 0.075 * adult * opa * math.exp(-((abs(e) - 1.5) / 0.8) ** 2) * smooth(0.62 * Rw, 0.95 * Rw, y2)
        elif k > 0.56:                                          # L4: half-moon of the forming vulva
            e = (u - 0.505) * L; y2 = -vs * y - 0.62 * Rw
            d = math.sqrt(e * e + y2 * y2) / (0.30 * Rw)
            m -= 0.10 * opa * smooth(1.15, 0.80, d) * smooth(-0.1, 0.25, y2 / (0.30 * Rw))
        # anus and rectum
        e = (u - 0.915) * L + 0.9 * (q * -vs)
        m -= 0.055 * opa * math.exp(-(e / max(0.4, 0.7 / sc)) ** 2) * smooth(-0.1, 0.7, -vs * q)

        fm[j] += m * cov
        ft[j] += t * cov * opa
        fa[j] += (a + 0.035) * cov * opa


@njit(cache=True, nogil=True, fastmath=True)
def splat_particles(part, frac, px, py, nx, ny, r0, plump, P, mode, fa, fb, fc):
    """Draw the small moving things of one body.

    mode 0: DIC (fa = mid layer, fb = top layer, fc = absorption)
    mode 1: green autofluorescence (fa)
    """
    h, w = fa.shape
    m = len(px)
    L = P[0]; sc = P[2]; T = P[6]; opa = P[11]; k = P[12]
    size = k ** 0.55
    soft = 0.40 + 0.60 * k                                    # small animals are clearer
    for i in range(int(len(part) * 1.0)):
        kind = part[i, 2]
        vis = (frac - part[i, 7]) * 12.0                       # small worms own fewer
        if vis <= 0.0:
            continue
        vis = min(1.0, vis)
        if mode == 1 and part[i, 8] <= 0.0:
            continue
        ph = part[i, 5]
        u = part[i, 0]; q = part[i, 1]
        if kind == GRANULE or kind == DROPLET:
            # shuffled by body movements, plus their own jitter
            u += (0.55 * math.sin(0.9 * T + ph) + 0.40 * math.sin(0.37 * T + 3.0 * ph)) / L
            q += 0.045 * math.sin(0.8 * T + 1.7 * ph) + 0.03 * math.sin(1.9 * T + 2.9 * ph)
        if u < 0.005 or u > 0.985:
            continue
        p = u * (m - 1)
        j = int(p)
        f = p - j
        cx = px[j] + (px[j + 1] - px[j]) * f
        cy = py[j] + (py[j + 1] - py[j]) * f
        if cx < -60 or cy < -60 or cx > w + 60 or cy > h + 60:
            continue
        v = q * r0 * radius_profile(u, plump)
        cx += (nx[j] + (nx[j + 1] - nx[j]) * f) * v
        cy += (ny[j] + (ny[j + 1] - ny[j]) * f) * v
        if kind == GRANULE or kind == DROPLET:
            jit = 0.045 * sc
            cx += jit * (math.sin(4.1 * T + 5 * ph) + 0.7 * math.sin(7.3 * T + 11 * ph))
            cy += jit * (math.sin(4.7 * T + 7 * ph) + 0.7 * math.sin(6.6 * T + 13 * ph))
        r = part[i, 3] * size * sc
        amp = part[i, 4] * opa * vis * soft
        if kind == NUCLEUS or kind == GERM:
            if mode == 1 or r < 1.1:
                continue
            # nuclei lie at all depths: few are cut through the middle and in focus
            away = 0.5 + 0.5 * math.sin(7.3 * ph)              # 0 in focus .. 1 out of it
            edge = max(0.9, (0.34 + 0.95 * away) * r)
            core = (0.35 + 0.85 * math.cos(1.5 * away)) * (0.75 + 0.35 * math.sin(3.1 * ph))
            ovl = 0.16 * math.sin(5.7 * ph)                     # slightly oval
            reach = (r + 0.5 * edge) * 1.18 + 1.0
            x0 = max(0, int(cx - reach)); x1 = min(w - 1, int(cx + reach) + 1)
            y0 = max(0, int(cy - reach)); y1 = min(h - 1, int(cy + reach) + 1)
            fld = fb if part[i, 6] > 0.5 else fa
            nl = (0.30 if kind == NUCLEUS else 0.42) * r * (1.0 + 0.5 * away)
            dx0 = 0.24 * r * math.sin(ph); dy0 = 0.24 * r * math.cos(ph)
            for yy in range(y0, y1 + 1):
                for xx in range(x0, x1 + 1):
                    dx = xx - cx; dy = yy - cy
                    d = math.sqrt(dx * dx * (1.0 + ovl) + dy * dy * (1.0 - ovl) + 0.9 * ovl * dx * dy)
                    if d > reach:
                        continue
                    a = -amp * smooth(r + 0.5 * edge, r - 0.5 * edge, d)
                    dx -= dx0; dy -= dy0
                    a += core * amp * math.exp(-(dx * dx + dy * dy) / (nl * nl + 0.2))
                    fld[yy, xx] += a
            continue
        s2 = r * r * 0.5 + 0.36
        g = r * r * 0.5 / s2                                    # keep the mass when blurred
        if mode == 1:
            amp = part[i, 8] * vis * opa
        amp *= g if sc > 1.5 else math.sqrt(g)
        reach = 2.6 * math.sqrt(s2)
        x0 = max(0, int(cx - reach)); x1 = min(w - 1, int(cx + reach) + 1)
        y0 = max(0, int(cy - reach)); y1 = min(h - 1, int(cy + reach) + 1)
        fld = fb if (part[i, 6] > 0.5 and mode == 0) else fa
        for yy in range(y0, y1 + 1):
            for xx in range(x0, x1 + 1):
                dx = xx - cx; dy = yy - cy
                e = amp * math.exp(-(dx * dx + dy * dy) / (2.0 * s2))
                fld[yy, xx] += e
                if mode == 0 and amp > 0.0:
                    fc[yy, xx] += 0.55 * e


def particle_table(seed: int, vs: float) -> np.ndarray:
    """Granules, nuclei and droplets of one animal.

    Rows: u, q, kind, radius [adult world px], DIC amplitude, phase, layer
    (0 mid / 1 top), rank (small animals show only low ranks), GFP-channel
    autofluorescence.
    """
    rng = np.random.default_rng(seed)
    rows = []

    def add(n, u, q, kind, r, amp, layer, fluo=0.0, rank=None):
        rk = rng.random(n) if rank is None else np.full(n, rank)
        cols = [np.broadcast_to(np.asarray(c, float), (n,)) for c in
                (u, q, kind, r, amp, rng.uniform(0, 6.28, n), layer, rk, fluo)]
        rows.append(np.column_stack(cols))

    # gut granules: clustered in the gut cells, many sizes, some brightly autofluorescent
    n = 620
    cl = rng.uniform(0.2, 0.90, 60)
    u = np.where(rng.random(n) < 0.6, rng.choice(cl, n) + rng.normal(0, 0.010, n), rng.uniform(0.2, 0.91, n))
    g = np.exp(-((u - 0.505) / 0.135) ** 4)
    q = 0.40 * g * vs + np.clip(rng.normal(0, 0.36, n), -0.66, 0.66) * (1 - 0.30 * g) * np.where(u > 0.82, 0.72, 1)
    r = 0.17 + 0.36 * rng.random(n) ** 3.0
    fl = np.where(rng.random(n) < 0.38, rng.uniform(14, 62, n), 0.0) * np.clip(r / 0.3, 0.5, 1.5)
    add(n, np.clip(u, 0.19, 0.915), q, GRANULE, r, np.where(rng.random(n) < 0.8, 1, -0.7) * (0.07 + 0.19 * r), 0, fl)
    # fat droplets in gut and skin: few, larger, very refractile
    n = 46
    add(n, rng.uniform(0.2, 0.93, n), np.clip(rng.normal(0, 0.45, n), -0.85, 0.85), DROPLET,
        rng.uniform(0.38, 0.80, n), rng.uniform(0.09, 0.17, n), 0)
    # skin granules near the surface
    n = 150
    add(n, rng.uniform(0.03, 0.96, n), rng.uniform(-0.9, 0.9, n), GRANULE, rng.uniform(0.12, 0.3, n),
        rng.uniform(0.02, 0.05, n), 1)
    # paired gut nuclei, large with a big nucleolus
    n = 18
    u = np.linspace(0.225, 0.87, n) + rng.normal(0, 0.008, n)
    g = np.exp(-((u - 0.505) / 0.135) ** 4)
    add(n, u, 0.40 * g * vs + 0.30 * np.where(np.arange(n) % 2, 1, -1) * (1 - 0.3 * g) + rng.normal(0, .05, n),
        NUCLEUS, rng.uniform(1.15, 1.45, n), rng.uniform(0.07, 0.10, n), 0, rank=0.0)
    # nerve cells around the back of the pharynx, and in the tail
    n = 86
    u = np.concatenate([np.clip(rng.normal(0.150, 0.026, n - 10), 0.075, 0.215), rng.uniform(0.89, 0.945, 10)])
    q = np.where(rng.random(n) < 0.5, -1, 1) * rng.uniform(0.30, 0.84, n)
    q[-10:] = rng.uniform(-0.55, 0.55, 10)
    add(n, u, q, NUCLEUS, rng.uniform(0.44, 0.92, n), rng.uniform(0.020, 0.062, n), rng.random(n) < 0.4, rank=0.0)
    # skin nuclei along the side, ventral cord nuclei along the belly
    n = 16
    add(n, np.linspace(0.12, 0.90, n) + rng.normal(0, 0.012, n), rng.normal(0, 0.14, n), NUCLEUS,
        rng.uniform(0.75, 1.0, n), rng.uniform(0.04, 0.06, n), 1, rank=0.0)
    n = 26
    add(n, np.sort(rng.uniform(0.2, 0.89, n)), -vs * rng.uniform(0.80, 0.88, n), NUCLEUS,
        rng.uniform(0.42, 0.55, n), rng.uniform(0.04, 0.06, n), 0, rank=0.0)
    # germ line: the dorsal arms are packed with small nuclei (adults and L4 only)
    for a, b in ((0.235, 0.405), (0.605, 0.775)):
        g = []
        for iu, uc in enumerate(np.arange(a, b, 0.0088)):
            for iq in range(4):
                g.append((uc + 0.0044 * (iq % 2) + rng.normal(0, 0.0021), 0.36 + 0.135 * iq + rng.normal(0, 0.036)))
        g = np.array(g)
        add(len(g), g[:, 0], g[:, 1] * vs, GERM, rng.uniform(0.56, 0.84, len(g)),
            rng.uniform(0.022, 0.058, len(g)), 0, rank=0.70)
    return np.vstack(rows).astype(np.float64)


@njit(cache=True, nogil=True, fastmath=True)
def shade_pharynx_gfp(n, idx, uu, vv, rr, out, tile, P, gain):
    """myo-2::GFP: pharyngeal muscle, dark lumen and grinder; dim gut glow."""
    L = P[0]; sc = P[2]; PL = P[3]; vs = P[4]
    pump = max(0.0, math.sin(6.2831853 * P[5])) ** 2
    seed = P[7]; adult = P[8]; opa = P[11]
    fo = out.ravel()
    ox = seed * 37.0
    f2 = min(2.6, 1.0 * sc)
    for i in range(n):
        R = rr[i]; v = vv[i]; u = uu[i]
        if abs(v) > R + 0.5:
            continue
        q = v / (R + 1e-6)
        q = -1.0 if q < -1 else (1.0 if q > 1 else q)
        z = math.sqrt(1.0 - q * q)
        s = u * L; y = v / sc; Rw = R / sc
        sig = 3.2 * z * min(1.0, Rw / 4.0) * opa
        on, gc, gh = gut_shape(u, PL, adult, vs)
        if on > 0:
            eg = on * smooth(1.10, 0.6, abs((q - gc) / gh))
            sig += eg * (7.0 + 2.5 * ns(tile, s * 0.4 + ox, y * 0.4)) * min(1.0, Rw / 4.0) * opa
        x = u / PL
        if x < 1.0 and gain > 0.0:
            rp = pharynx_radius(x)
            if rp > 0.01:
                qc = 0.05 * math.sin(9.0 * u / PL + seed)
                meta = math.exp(-((x - 0.50) / 0.07) ** 2)
                tbx = (x - 0.885 - 0.012 * pump) / 0.055
                rp *= 1.0 + 0.05 * pump * (meta + math.exp(-tbx * tbx))
                pq = (q - qc) / rp
                ap = abs(pq)
                c = smooth(-0.7, 0.8, (1.0 - ap) * rp * R)
                if c > 0:
                    th = 0.35 + 0.75 * math.sqrt(max(0.0, 1.0 - min(1.0, ap) ** 2))   # thickness
                    op = 0.075 + (0.12 * meta + 0.03) * pump
                    lw = max(op * rp * Rw * 1.8, 0.55 / sc)
                    yl = (y - qc * Rw) / lw
                    th *= 1.0 - 0.72 * math.exp(-yl * yl) * smooth(0.03, 0.08, x) * smooth(0.99, 0.95, x)
                    if x > 0.76:
                        gy = pq * 1.9
                        th *= 1.0 - 0.78 * math.exp(-(tbx * tbx * 1.1 + gy * gy))
                    # rings of muscle cells express unequally; thin gaps between them
                    b = 0.80 if x < 0.36 else (1.10 if x < 0.60 else (0.62 if x < 0.77 else 1.18))
                    for e in (0.36, 0.60, 0.77):
                        b *= 1.0 - 0.20 * math.exp(-((x - e) / 0.012) ** 2)
                    fr = ns(tile, s * min(5.0, sc * 0.9) + ox, y * min(1.0, sc * 0.35) + 77.0)
                    bl = ns(tile, s * 0.5 + ox, y * 0.5 + 3.0)
                    sig += 205.0 * gain * c * th * b * (1.0 + 0.085 * fr + 0.09 * bl)
        fo[idx[i]] += sig


@njit(cache=True, nogil=True, fastmath=True)
def shade_muscle(n, idx, uu, vv, rr, near, far, tile, P, KAP, gain):
    """myo-3::mCherry: four muscle quadrants, each two staggered rows of spindle
    cells.  The two quadrants facing the objective go to ``near``, the others,
    seen through the animal, to ``far``.  Cells on the inside of a bend shorten
    and get brighter."""
    L = P[0]; sc = P[2]; PL = P[3]; vs = P[4]; seed = P[7]; adult = P[8]; opa = P[11]
    fn = near.ravel(); ff = far.ravel()
    ox = seed * 37.0
    nk = len(KAP)
    for i in range(n):
        R = rr[i]; v = vv[i]; u = uu[i]
        if abs(v) > R + 0.5 or u < 0.012 or u > 0.975:
            continue
        q = v / (R + 1e-6)
        q = -0.9999 if q < -0.9999 else (0.9999 if q > 0.9999 else q)
        s = u * L; Rw = R / sc
        cov = 0.5 - (abs(v) - R)
        cov = 0.0 if cov < 0 else (1.0 if cov > 1 else cov)
        ang = math.asin(abs(q))
        side = 1.0 if q > 0 else -1.0
        kj = KAP[min(nk - 1, int(u * (nk - 1)))] / 9.0       # >0 bends the left side out
        con = 1.0 + 0.24 * max(-1.0, min(1.0, -kj * side))
        lim = smooth(0.012, 0.05, u) * smooth(0.975, 0.90, u)
        base = 7.0 * math.sqrt(1 - q * q) * min(1.0, Rw / 4.0) * lim
        tot_n = base * 0.6; tot_f = base * 0.4
        for layer in range(2):
            a_in = 0.36 + 0.05 * math.sin(40.0 * u + layer + side) + 0.16 * smooth(0.14, 0.05, u)
            b = (ang - a_in) / (1.44 - a_in)
            if b < -0.15 or b > 1.0:
                continue
            # two staggered rows; pointed cell ends interleave with the next cell
            wob = 0.16 * ns(tile, s * 0.16 + ox + 50 * layer, side * 40.0 + 11.0 * b)
            x = u * 10.5 * (1.0 + 0.10 * u) + 0.27 * layer + 0.4 * (side > 0) + wob
            mid = 0.50 + 0.17 * math.sin(6.2831853 * x)          # zig-zag border between the rows
            row = 0 if b < mid else 1
            c = x + (0.5 if row else 0.0)
            br = b / mid if row == 0 else (b - mid) / (1.0 - mid)  # 0..1 across the row
            c += 0.34 * (br - 0.5)
            cid = math.floor(c)
            fr = c - cid
            hb = hash01(cid + 17.0 * row, seed + 3.0 * layer + side)
            ex = 0.45 + 0.85 * hb
            if hb < 0.08:                                       # mosaic: a few cells lost the array
                ex = 0.12
            cell = L / 10.5
            taper = min(fr, 1.0 - fr) * 2.0                      # 0 at the tips, 1 mid-cell
            half = 0.5 * (0.52 + 0.48 * math.sqrt(taper))        # cells are slimmer at the tips
            gapw = (half - abs(br - 0.5)) * 0.5 * Rw * math.cos(min(1.35, ang)) + 0.10
            gapl = min(fr, 1.0 - fr) * cell * 0.8
            wg = max(0.34, 0.62 / sc)
            e = smooth(-0.6 * wg, 0.9 * wg, gapw) * (1.0 - 0.90 * math.exp(-(gapl / (1.6 * wg)) ** 2))
            e *= smooth(-0.15, -0.02, b) * smooth(1.0, 0.90, b)
            if e <= 0:
                continue
            fil = 0.0
            if sc >= 3:                                         # A-bands, nearly lengthwise
                ph = 6.2831853 * (br * 4.5 + 1.3 * fr + 0.22 * ns(tile, s * 0.7 + ox, 60.0 + 9 * b))
                fil = 0.34 * math.sin(ph) * smooth(2.5, 7.0, sc)
            lump = 0.14 * ns(tile, s * min(1.3, sc) + ox, b * 14.0 + 90.0 * layer)
            nu = math.exp(-((fr - 0.5) / 0.075) ** 2 - ((br - 0.5) / 0.24) ** 2)
            val = 128.0 * ex * e * con * (1.0 + fil + lump + 0.35 * nu) / (0.55 + 0.6 * math.cos(ang))
            if layer == 0:
                tot_n += val * 0.82 * lim
            else:
                tot_f += val * 0.36 * lim
        if adult > 0.5:                                          # vulval muscles: a small bright X
            x = (u - 0.505) * L; y2 = -vs * q
            if abs(x) < 7.0 and y2 > 0.25:
                d = abs(abs(x) - (1.0 + 4.2 * (0.97 - y2)))
                tot_n += 120.0 * adult * math.exp(-(d / 0.75) ** 2) * smooth(0.25, 0.5, y2) * smooth(7.0, 5.0, abs(x))
        fn[idx[i]] += tot_n * cov * gain * opa
        ff[idx[i]] += tot_f * cov * gain * opa


@njit(cache=True, nogil=True, fastmath=True)
def shade_egg(mid, absb, cover, cx, cy, ang, a, b, sc, seed, cells, nc, w_cells, shell, inside, tile, empty, haze, planes):
    """An embryo in its shell (sizes in px).

    cells: (x, y, z, radius, nucleus) in units of the half length; the optical
    section z = 0 decides which blastomeres and nuclei are seen sharply.
    """
    h, w = mid.shape
    ca = math.cos(ang); sa = math.sin(ang)
    reach = a * 1.35 + 3
    x0 = max(0, int(cx - reach)); x1 = min(w - 1, int(cx + reach) + 1)
    y0 = max(0, int(cy - reach)); y1 = min(h - 1, int(cy + reach) + 1)
    aw = a / sc
    wl = max(0.75, 0.16 * sc)
    f2 = min(3.4, 1.0 * sc)
    k1 = 0.05 * math.sin(seed); k2 = 0.03 * math.sin(2.1 * seed)
    for yy in range(y0, y1 + 1):
        for xx in range(x0, x1 + 1):
            dx = xx - cx; dy = yy - cy
            px = dx * ca + dy * sa; py = -dx * sa + dy * ca
            X = px / a; Y = py / b
            d = math.sqrt(X * X + Y * Y)
            # eggs are not perfect ellipses, and an empty shell is crumpled
            d *= 1.0 + k1 * X * min(1.0, d) + k2 * (2 * X * X - 1) * min(1.0, d)
            if empty > 0:
                th = math.atan2(Y, X)
                # sagging outline with a torn end where the larva left
                d *= (1.0 + 0.09 * math.sin(2 * th + seed) + 0.05 * math.sin(3 * th + 2 * seed)
                      + 0.045 * ns(tile, 6.0 * math.cos(th) + seed * 5.0, 6.0 * math.sin(th)))
                tear = 1.0 - 0.9 * math.exp(-(math.sin(0.5 * (th - seed)) / 0.20) ** 2)
            for p in range(len(planes)):                         # flattened where eggs touch
                g = 1.0 + (dx * planes[p, 0] + dy * planes[p, 1] - planes[p, 2] + 0.5 * wl) / b
                k = min(1.0, max(0.0, 0.5 + (g - d) / 0.24))
                d = d * (1.0 - k) + g * k + 0.12 * k * (1.0 - k)
            out = (d - 1.0) * b
            if out > 0.34 * b + 1:
                continue
            m = 0.0; ab = 0.0
            if out > 0:
                if inside == 0:
                    m += 0.085 * haze * math.exp(-out / (0.22 * b + 0.5)) * smooth(0.34 * b, 0.0, out)
            cov = smooth(0.7, -0.7, out)
            z = math.sqrt(max(0.0, 1.0 - min(1.0, d) ** 2))
            if empty > 0:
                e = (out + 0.5 * wl) / wl
                fold = ns(tile, px / sc * 0.42 + seed * 3.0, py / sc * 0.42)
                m += empty * (0.060 * tear * (0.8 + 0.35 * fold) * math.exp(-e * e)
                              + z * (0.020 + 0.030 * math.exp(-(fold / 0.22) ** 2)))
                mid[yy, xx] += m
                continue
            m += (0.085 * haze + 0.38 * z * (1 - 0.15 * z)) * cov * shell * (0.55 if inside else 1.0)
            e = (out + 0.8 * wl) / wl
            m += 0.085 * shell * math.exp(-e * e)
            e = (out + 3.0 * wl) / wl                            # fluid gap under the shell
            m -= 0.040 * shell * math.exp(-e * e)
            if w_cells > 0 and d < 1.0:
                b1 = 1e9; b2 = 1e9; k = 0
                Yn = Y * b / a
                for c in range(nc):
                    r = cells[c, 3]
                    if r <= 0:
                        continue
                    ex = X - cells[c, 0]; ey = Yn - cells[c, 1]; ez = cells[c, 2]
                    p = (ex * ex + ey * ey + ez * ez) - r * r
                    if p < b1:
                        b2 = b1; b1 = p; k = c
                    elif p < b2:
                        b2 = p
                r = cells[k, 3]
                ex = X - cells[k, 0]; ey = Yn - cells[k, 1]; ez = cells[k, 2]
                incell = smooth(0.10, -0.02, b1 / (r + 0.05))
                gap = (b2 - b1) / (2.2 * r + 0.05) * a          # ~ px to the neighbour's border
                g = math.exp(-(gap / (1.1 * wl)) ** 2)
                m -= w_cells * incell * 0.060 * g
                m += w_cells * incell * 0.10 * r * 1.6 * math.sqrt(max(0.0, 1.0 - min(1.0, (ex * ex + ey * ey) / (r * r + 1e-6))))
                # yolk granules everywhere but in the nucleus
                rn = r * 0.46
                dn = math.sqrt(ex * ex + ey * ey)
                rz = rn * rn - ez * ez
                nu = 0.0
                if rz > 0:
                    rz = math.sqrt(rz)
                    nu = cells[k, 4] * smooth(rz * 1.12, rz * 0.82, dn)
                gr = 0.70 * ns(tile, px / sc * f2 + seed * 9.0, py / sc * f2) + 0.55 * ns(tile, px / sc * min(6.5, sc) + 50.0, py / sc * min(6.5, sc) + seed)
                m += w_cells * incell * (0.052 * gr * (1.0 - 0.88 * nu) - 0.050 * nu)
                m += w_cells * nu * 0.045 * math.exp(-(dn / (0.30 * rn + 1e-6)) ** 2) * smooth(0.12, 0.03, r - 0.25)
                ab += w_cells * incell * 0.10
            mid[yy, xx] += m
            absb[yy, xx] += ab * cov
            cover[yy, xx] = max(cover[yy, xx], cov)


@njit(cache=True, nogil=True, fastmath=True)
def shade_dirt(rows, near, deep, absb, x0w, y0w, sc, tile, r_max):
    """Grains, bubbles, clumps and specks lying on or in the agar."""
    h, w = near.shape
    for i in range(len(rows)):
        kind = int(rows[i, 2])
        if kind == 3:
            continue
        cx = (rows[i, 0] - x0w) * sc - 0.5; cy = (rows[i, 1] - y0w) * sc - 0.5
        r = rows[i, 3] * sc
        re = 1.7 * r + 3
        if cx < -re or cy < -re or cx > w + re or cy > h + re:
            continue
        seed = rows[i, 5]; an = rows[i, 4]
        fld = deep if rows[i, 6] < -4.0 else near
        ca = math.cos(an); sa = math.sin(an)
        asp = 0.55 + 0.45 * hash01(seed, 1.0)
        for yy in range(max(0, int(cy - re)), min(h - 1, int(cy + re) + 1) + 1):
            for xx in range(max(0, int(cx - re)), min(w - 1, int(cx + re) + 1) + 1):
                dx = xx - cx; dy = yy - cy
                if kind == 1:                                    # gas bubble: smooth and round
                    d = math.sqrt(dx * dx + dy * dy) / r
                    if d < 1.3:
                        fld[yy, xx] -= 0.42 * min(1.0, rows[i, 3] / 4) * math.sqrt(max(0.0, 1.0 - d * d))
                        absb[yy, xx] += 0.30 * math.exp(-((d - 0.97) / 0.10) ** 2)
                    continue
                X = (dx * ca + dy * sa) / r; Y = (-dx * sa + dy * ca) / (r * asp)
                th = math.atan2(Y, X)
                d = math.sqrt(X * X + Y * Y)
                if kind == 0:                                    # crystal: angular, dense
                    d *= 1.0 + 0.16 * math.sin(3 * th + seed) + 0.12 * math.sin(5 * th + 2.3 * seed) + 0.05 * math.sin(9 * th + seed)
                    c = smooth(1.0 + 0.8 / r, 1.0 - 1.1 / r - 0.15, d)
                    fld[yy, xx] += c * (0.20 + 0.10 * X * math.sin(seed) + 0.05 * ns(tile, dx / sc * min(2.0, sc) + seed, dy / sc * min(2.0, sc)))
                    absb[yy, xx] += 0.42 * c * hash01(seed, 2.0)
                elif kind == 2:                                  # lump of bacteria
                    d *= 1.0 + 0.25 * ns(tile, math.cos(th) * 6 + seed, math.sin(th) * 6)
                    c = math.exp(-1.6 * d * d)
                    fld[yy, xx] += c * (0.13 + 0.035 * ns(tile, dx / sc * min(2.6, sc) + seed * 3, dy / sc * min(2.6, sc)))
                    absb[yy, xx] += 0.05 * c
                else:
                    fld[yy, xx] += (0.07 + 0.09 * hash01(seed, 3.0)) * math.exp(-1.4 * (dx * dx + dy * dy) / (r * r + 0.3)) * r * r / (r * r + 0.3)
