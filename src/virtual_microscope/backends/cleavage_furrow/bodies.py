"""Bodies that stand up from the glass: rounding, dividing, respreading and dying cells.

One implicit outline covers the whole story.  A body is one lobe, or two lobes joined by a
furrow; while a cell rounds up or respreads, its outline moves between the footprint it has
in the flat layer and a slightly irregular circle.  All transitions are changes of the same
few numbers, so nothing is swapped and nothing can pop.

Bodies are added on top of the flat layer (cells are transparent), sit a few micrometres
above it and therefore have their own focus.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.sheet import _step3
from virtual_microscope.backends.cleavage_furrow.tissue import _outline, _smooth, _tile_pair

# Optical path
BALL_OPD = 1.12       # centre of a fully rounded cell
WALL_OPD = 0.10       # its steep flank, right at the outline
LUMP_OPD = 0.050      # uneven thickness of the cell body
CORTEX_OPD = 0.050
AFLOAT_TEXTURE = 0.050
BODY_Z = 2.6          # height of the equator of a rounded cell above the flat layer (um)

# Columns of the geometry vector
(G_CX, G_CY, G_AX, G_AY, G_D, G_R1, G_R2, G_K, G_MING, G_PINCH, G_ROUND, G_PART, G_NCOL) = range(13)


@njit(cache=True, fastmath=True)
def body_sdf(h, w, x0, y0, inv, g, shape, foot, blebs):
    """Signed distance (world px, negative inside) to the outline of a body.

    ``foot`` is the polar outline of the footprint, which counts with weight ``1 - G_ROUND``.
    ``blebs`` lists ``(along, across, radius)`` in body coordinates.
    """
    f32 = np.float32
    one, zero, half = f32(1.0), f32(0.0), f32(0.5)
    out = np.empty((h, w), f32)
    ax, ay, d = f32(g[G_AX]), f32(g[G_AY]), f32(g[G_D])
    r1, r2 = f32(g[G_R1]), f32(g[G_R2])
    kk, min_g = f32(g[G_K]), f32(g[G_MING])
    pinch, part = f32(g[G_PINCH]), f32(g[G_PART])
    flat = one - f32(g[G_ROUND])
    m = foot.shape[0]
    waist = f32((0.28 * g[G_R1]) ** 2)
    two = d > f32(1e-3)
    for y in range(h):
        wy = f32(y0 + (y + 0.5) * inv - g[G_CY])
        for x in range(w):
            wx = f32(x0 + (x + 0.5) * inv - g[G_CX])
            s = wx * ax + wy * ay
            t = wy * ax - wx * ay
            if not two:
                r = math.sqrt(s * s + t * t) + f32(1e-3)
                ex, ey = wx / r, wy / r
                q = min(r / r1, one)
                e = r - r1 * (one + q * q * _outline(ex, ey, shape, 0))
                if flat > f32(1e-3):
                    u = f32(math.atan2(ey, ex) * (m / (2.0 * math.pi)))
                    if u < zero:
                        u += f32(m)
                    k = int(u)
                    a = u - f32(k)
                    k %= m
                    p0, p1 = foot[k - 1 if k > 0 else m - 1], foot[k]
                    p2, p3 = foot[k + 1 if k + 1 < m else 0], foot[(k + 2) % m]
                    # Uniform B-spline: rounds off the corners of the footprint
                    b = one - a
                    rf = (b * b * b * p0 + (f32(3.0) * a * a * a - f32(6.0) * a * a + f32(4.0)) * p1
                          + (f32(3.0) * b * b * b - f32(6.0) * b * b + f32(4.0)) * p2 + a * a * a * p3) / f32(6.0)
                    e = (one - flat) * e + flat * (r - rf)
            else:
                s1, s2 = s + d, s - d
                q1 = math.sqrt(s1 * s1 + t * t) + f32(1e-3)
                q2 = math.sqrt(s2 * s2 + t * t) + f32(1e-3)
                # Irregularities fade next to the furrow while the lobes are still joined
                damp = one - pinch * (one - s * s / (s * s + waist))
                u1, v1, u2, v2 = s1 / q1, t / q1, s2 / q2, t / q2
                a, b = min(q1 / r1, one), min(q2 / r2, one)
                d1 = q1 - r1 * (one + damp * a * a * _outline(u1 * ax - v1 * ay, u1 * ay + v1 * ax, shape, 0))
                d2 = q2 - r2 * (one + damp * b * b * _outline(u2 * ax - v2 * ay, u2 * ay + v2 * ax, shape, 1))
                apart = min(d1, d2)
                e = apart
                if kk > f32(1e-4) and part < one:
                    # Cubic blend of both lobes: its curvature is continuous, so that the
                    # saddle between them has no creases
                    k3 = f32(1.5) * kk
                    hh = max(k3 - abs(d2 - d1), zero) / k3
                    e = apart - k3 * hh * hh * hh * f32(1.0 / 6.0)
                    om = half * hh * hh
                    if d1 > d2:
                        om = one - om
                    gs, gt = (one - om) * u1 + om * u2, (one - om) * v1 + om * v2
                    slope = max(math.sqrt(gs * gs + gt * gt), min_g)
                    # A true distance is needed at the outline only
                    deep = _step3(-e / (f32(0.45) * r1))
                    e /= slope + (one - slope) * deep
                    e = (one - part) * e + part * apart
            for k in range(blebs.shape[0]):
                rb = f32(blebs[k, 2])
                if rb < f32(0.25):
                    continue
                bx, by = s - f32(blebs[k, 0]), t - f32(blebs[k, 1])
                db = math.sqrt(bx * bx + by * by) - rb
                # A narrow neck joins the bleb to the cell
                kb = min(rb * f32(0.7), f32(1.6))
                hh = min(max(half + half / kb * (e - db), zero), one)
                e = e * (one - hh) + db * hh - kb * hh * (one - hh)
            out[y, x] = e
    return out


@njit(cache=True, fastmath=True)
def press(a, b, lift_a, lift_b):
    """Flatten two touching bodies against each other, in place.

    ``a`` and ``b`` are the distance maps of the same pixels.  Equally tall bodies share a
    straight interface like two soap bubbles; a low one yields to a tall one.
    """
    f32 = np.float32
    wa = f32(lift_a / (lift_a + lift_b))
    wb = f32(1.0) - wa
    soft = f32(1.6)
    # A neighbour that has barely risen cannot dent a tall one yet
    ra, rb = min(f32(2.0) * wb, f32(1.0)) / (f32(4.0) * soft), min(f32(2.0) * wa, f32(1.0)) / (f32(4.0) * soft)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            ea, eb = a[y, x], b[y, x]
            if ea > soft or eb > soft:
                continue
            cut = wa * ea - wb * eb
            h = max(soft - abs(ea - cut), f32(0.0))
            a[y, x] = max(ea, cut) + h * h * ra
            cut = -cut
            h = max(soft - abs(eb - cut), f32(0.0))
            b[y, x] = max(eb, cut) + h * h * rb


@njit(cache=True, fastmath=True)
def paint_body(sdf, lift, px0, py0, x0, y0, inv, g, gids, tox, toy, spl, spw, spx, spy, spv, height, grain, afloat,
               tile_f, tile_c, tile_scale, opd, wall, own, edge, env, tex_f, tex_c):
    """Optical path of a body on its patch; also claims its pixels in the scene maps.

    ``lift`` (0..1) raises a flat mound (no slope at its rim) into a steep-walled ball.
    ``spl, spw, spx, spy, spv`` describe the granule-free spindle: half length, half width,
    axis and visibility.  A body that is ``afloat`` is no longer part of the layer: it brings
    its own cytoplasmic texture and hides nobody.
    """
    f32 = np.float32
    one, zero, half = f32(1.0), f32(0.0), f32(0.5)
    h, w = sdf.shape
    scale = f32(1.0 / inv)
    power = 1.75 - 1.17 * lift
    rin = f32(max(1.0, 0.5 * (g[G_R1] + g[G_R2])))
    top = f32(height * BALL_OPD * lift)
    lf = f32(lift)
    share = _step3(f32(4.0) * lf)
    d = f32(g[G_D])
    ax, ay = f32(g[G_AX]), f32(g[G_AY])
    for y in range(h):
        wy = f32(y0 + (y + 0.5) * inv - g[G_CY])
        for x in range(w):
            e = sdf[y, x]
            mask = min(max(f32(0.5) - e * scale, zero), one)
            opd[y, x] = zero
            wall[y, x] = zero
            # Light refracted out of the aperture by the steep flank: a thin dark outline
            r1 = (e + f32(0.35)) * f32(1.15)
            if r1 < f32(3.0):
                wall[y, x] = lf * lf * math.exp(-r1 * r1)
            if mask <= zero:
                continue
            wx = f32(x0 + (x + 0.5) * inv - g[G_CX])
            s = wx * ax + wy * ay
            t = wy * ax - wx * ay
            depth = max(-e, zero)
            u = one - min(depth / rin, one)
            prof = math.pow(max(one - math.pow(u, f32(2.35)), f32(1e-5)), f32(power))
            k = 1 if s > zero else 0
            side = d if k else -d
            cx, cy = side * ax, side * ay
            tf, tc = _tile_pair(tile_f, tile_c, (wx - cx) * tile_scale + tox[k], (wy - cy) * tile_scale + toy[k])
            if d > zero and abs(s) < f32(4.0):
                # The cytosol of both halves mingles at the equator
                j = 1 - k
                q = half - f32(0.5) * _step3(abs(s) * f32(0.25))
                tf2, tc2 = _tile_pair(tile_f, tile_c, (wx + cx) * tile_scale + tox[j], (wy + cy) * tile_scale + toy[j])
                tf += q * (tf2 - tf)
                tc += q * (tc2 - tc)
            clear = zero
            if spv > 0.0:
                a = (wx * f32(spx) + wy * f32(spy)) / f32(spl)
                b = (wy * f32(spx) - wx * f32(spy)) / f32(spw)
                clear = f32(spv) * _step3(f32(1.5) * (f32(1.1) - a * a - b * b))
            yy, xx = py0 + y, px0 + x
            r1 = depth * f32(0.9)
            val = mask * f32(WALL_OPD) * lf + top * prof
            val += lf * (f32(CORTEX_OPD) * math.exp(-r1 * r1) * mask + f32(LUMP_OPD * grain) * tc * prof * (one - f32(0.8) * clear))
            if afloat:
                val += f32(AFLOAT_TEXTURE * 1.25 * grain) * lf * prof * mask * (f32(0.72) * tf + f32(0.42) * tc)
            opd[y, x] = val
            if mask <= f32(0.5) or afloat:
                continue
            # A cell that only begins to rise is still the flat cell it was, seen in the sheet
            new = one
            if own[yy, xx] == gids[k]:
                new = share
            elif depth < f32(4.0) * (one - share):
                continue
            own[yy, xx] = gids[k]
            edge[yy, xx] = max(edge[yy, xx] * (one - lf), new * depth)
            env[yy, xx] = env[yy, xx] * (one - lf) + lf * f32(1.25 * grain) * prof * (one - f32(0.85) * clear)
            tex_f[yy, xx] += new * (tf - tex_f[yy, xx])
            tex_c[yy, xx] += new * (tc - tex_c[yy, xx])


@njit(cache=True, fastmath=True)
def body_myosin(sig, sdf, px0, py0, x0, y0, inv, g, cortex, pool, lift, band, polar, width,
                ring, ring_r, ring_w, tilt, tex_f, tex_c):
    """Cortical myosin, cytoplasmic pool, equatorial band and contractile ring of a body.

    ``band`` enriches the cortex around the equator within ``width`` and ``polar`` clears it
    at the poles; ``ring`` is the signal of the ring itself, seen edge-on as two shallow arcs.
    """
    f32 = np.float32
    one, zero = f32(1.0), f32(0.0)
    h, w = sdf.shape
    scale = f32(1.0 / inv)
    ax, ay = f32(g[G_AX]), f32(g[G_AY])
    rin = f32(max(1.0, 0.5 * (g[G_R1] + g[G_R2])))
    iw = f32(1.0 / max(width, 0.5))
    rw = f32(1.0 / max(ring_w, 0.5))
    irr = f32(1.0 / max(ring_r, 0.6))
    cw = f32(1.0 / max(1.05, 0.7 * inv))
    lf = f32(lift)
    for y in range(h):
        wy = f32(y0 + (y + 0.5) * inv - g[G_CY])
        for x in range(w):
            e = sdf[y, x]
            wx = f32(x0 + (x + 0.5) * inv - g[G_CX])
            s = wx * ax + wy * ay
            t = wy * ax - wx * ay
            add = zero
            mask = min(max(f32(0.5) - e * scale, zero), one)
            if mask > zero:
                tf, tc = tex_f[py0 + y, px0 + x], tex_c[py0 + y, px0 + x]
                depth = max(-e, zero)
                a = depth * cw
                u = one - min(depth / rin, one)
                shell = u * u * u                                    # upper and lower cortex, seen face-on
                rough = min(max(f32(0.80) + f32(0.30) * tf + f32(0.18) * tc, f32(0.30)), f32(1.8))
                eq = s * iw
                eq = math.exp(-eq * eq)
                zone = one + f32(band) * eq - f32(polar) * (one - eq)
                add = mask * lf * (
                    f32(cortex) * (math.exp(-a * a) * rough + f32(0.10) * shell + f32(0.07) * rough) * zone
                    + f32(pool) * math.sqrt(max(one - u * u, zero)) * (one + f32(0.16) * tc + f32(0.12) * tf))
            if ring > 0.5:
                q = t * irr
                over = (abs(t) - f32(ring_r)) * f32(0.8) + f32(0.5)
                if over < one:
                    q = min(q * q, f32(0.99))
                    arc = f32(tilt) * f32(ring_r) * math.sqrt(one - q)
                    a, b = (s - arc) * rw, (s + arc) * rw
                    tip = _step3(one - over)
                    # Clusters of filaments give the ring its beads
                    bead = min(max(one + f32(0.26) * tex_c[py0 + y, px0 + x] + f32(0.16) * tex_f[py0 + y, px0 + x], f32(0.45)), f32(1.7))
                    add += f32(ring) * tip * bead * (f32(0.62) * math.exp(-a * a) + f32(0.42) * math.exp(-b * b)) * (
                        f32(0.72) + f32(0.60) * q * q)
            sig[y, x] = add


# ── Chromosomes ──────────────────────────────────────────────────────────────

N_CHROM = 23


def _short_way(angle: np.ndarray) -> np.ndarray:
    """Wrap a turning angle to -pi .. pi."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class Chromosomes:
    """Condensed chromosomes of every cycling slot, each with a kinetochore and two arms.

    Prophase threads -> scattered prometaphase chromosomes that congress one after the other
    -> a metaphase plate whose members keep oscillating while the whole spindle rocks ->
    sisters that part, arms trailing -> compact telophase masses that turn into nuclei.
    """

    def __init__(self, n_slots: int, rng: np.random.Generator):
        self.rng = rng
        n = (n_slots, N_CHROM)
        self.seat = np.zeros(n)              # position across the plate
        self.home = np.zeros((*n, 2))        # position in the prophase nucleus
        self.turn = np.zeros(n)              # orientation before congression
        self.arms = np.zeros((*n, 2))        # arm lengths / R
        self.splay = np.zeros((*n, 2))       # opening of the V
        self.lean = np.zeros(n)
        self.delay = np.zeros(n)
        self.osc = np.zeros((*n, 3))         # amplitude, period, phase
        self.width = np.zeros(n)
        self.lag = np.zeros((*n, 2))         # unequal progress of the two sisters
        for i in range(n_slots):
            self.renew(i)

    def renew(self, i: int) -> None:
        rng, n = self.rng, N_CHROM
        self.seat[i] = rng.permutation(np.linspace(-1.0, 1.0, n) + rng.uniform(-0.13, 0.13, n))
        r, a = 0.92 * np.sqrt(rng.random(n)), rng.uniform(0.0, 2.0 * math.pi, n)
        self.home[i] = np.column_stack([r * np.cos(a), r * np.sin(a)])
        self.turn[i] = rng.uniform(0.0, 2.0 * math.pi, n)
        size = np.clip(rng.lognormal(math.log(0.145), 0.38, n), 0.07, 0.29)
        self.arms[i] = np.column_stack([size, size * rng.uniform(0.35, 1.0, n)])
        self.splay[i] = rng.uniform(0.45, 1.35, (n, 2))
        self.lean[i] = rng.normal(0.0, 0.6, n)
        self.delay[i] = rng.uniform(0.0, 11.0, n)
        self.osc[i] = np.column_stack([rng.uniform(0.02, 0.055, n), rng.uniform(12.0, 24.0, n), rng.uniform(0.0, 6.28, n)])
        self.width[i] = rng.uniform(0.031, 0.044, n)
        self.lag[i] = rng.normal(0.0, 0.034, (n, 2))

    def segments(self, i: int, R: float, axis: float, rest: float, nuc_r: float, since_nebd: float, time: float,
                 anaphase: float, d_ch, compact: float) -> tuple[np.ndarray, np.ndarray]:
        """Arm segments ``(x0, y0, x1, y1)`` relative to the cell centre, and half widths.

        ``axis`` is the momentary direction of the rocking spindle, ``rest`` the one it rocks
        about.  ``since_nebd`` drives congression, ``anaphase`` (0..1) the parting of the sisters to
        the distances ``d_ch`` on either side, and ``compact`` (0..1) telophase compaction.
        """
        cong = _smooth((since_nebd - self.delay[i]) / 9.0)[:, None]
        side = np.array([-1.0, 1.0])
        amp, period, phase = self.osc[i].T
        osc = amp * (np.sin(2.0 * math.pi * time / period + phase) + 0.5 * np.sin(2.0 * math.pi * time / (0.61 * period) + 2.0 * phase))
        seat = self.seat[i][:, None]
        span = 0.62 - 0.16 * anaphase - 0.14 * compact
        c, s = math.cos(axis), math.sin(axis)
        # Kinetochores in spindle coordinates; the plate is slightly bowed in anaphase
        ks = (osc + 0.030 * self.lean[i])[:, None] * (1.0 - anaphase) + side * (0.018 + np.asarray(d_ch) / R + anaphase * self.lag[i]
                                                       - (0.20 * anaphase + 0.12 * compact) * span * seat ** 2)
        kt = span * seat * np.ones(2)
        # ... and before congression, at random places of the former nucleus
        hx, hy = (self.home[i] * nuc_r / R).T
        hs, ht = (hx * c + hy * s)[:, None], (-hx * s + hy * c)[:, None]
        ks = cong * ks + (1.0 - cong) * (hs + 0.018 * side)
        kt = cong * kt + (1.0 - cong) * ht
        # Arms: outwards from the plate in metaphase, trailing behind the kinetochore in anaphase
        meta = np.arctan2(seat * 1.2, 0.35 * np.sin(self.turn[i])[:, None]) * np.ones(2)
        trail = np.arctan2(0.55 * seat * np.ones(2), -side * np.ones_like(seat))
        pro = (self.turn[i] - axis)[:, None] * np.ones(2)
        a = anaphase * (1.0 - 0.5 * compact)
        # Arms swing the short way round; in the plate they may point to either side.  The way is
        # chosen once, from the resting axis: decided anew at every moment, it would flip
        goal = self.turn[i][:, None] - rest
        meta = goal + 0.5 * _short_way(2.0 * (meta - goal))
        trail = meta + _short_way(trail - meta)
        ang = (1.0 - a) * (pro + cong * (meta - pro)) + a * trail + 0.45 * self.lean[i][:, None] * (1.0 - 0.35 * a)
        spread = self.splay[i] * (1.0 - 0.55 * a)
        length = self.arms[i] * (1.0 - 0.62 * compact) * (1.0 + 0.25 * a)
        segs = []
        for arm, sign in ((0, 1.0), (1, -1.0)):
            th1 = ang + sign * spread[:, arm, None]
            th2 = th1 - sign * 0.55 * spread[:, arm, None]
            ln = 0.5 * length[:, arm, None]
            ms, mt = ks + ln * np.cos(th1), kt + ln * np.sin(th1)
            es, et = ms + ln * np.cos(th2), mt + ln * np.sin(th2)
            segs += [np.stack([ks, kt, ms, mt], -1), np.stack([ms, mt, es, et], -1)]
        q = R * np.concatenate(segs).reshape(-1, 4)
        xy = np.column_stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c,
                              q[:, 2] * c - q[:, 3] * s, q[:, 2] * s + q[:, 3] * c])
        wid = np.repeat(np.tile(self.width[i], 4), 2) * R * (1.0 + 0.95 * compact)
        return xy.astype(np.float32), wid.astype(np.float32)


@njit(cache=True, fastmath=True)
def stamp_chromosomes(out, own, gids, seg, wid, cx, cy, ox, oy, scale, soft, amp):
    """Add the chromosomes of one cell; arms that touch melt into one dense body."""
    f32 = np.float32
    H, W = out.shape
    one, zero = f32(1.0), f32(0.0)
    big = (wid.max() * scale + soft + 1.0)
    px0 = max(0, int((cx + min(seg[:, 0].min(), seg[:, 2].min()) - ox) * scale - big))
    py0 = max(0, int((cy + min(seg[:, 1].min(), seg[:, 3].min()) - oy) * scale - big))
    px1 = min(W, int((cx + max(seg[:, 0].max(), seg[:, 2].max()) - ox) * scale + big) + 2)
    py1 = min(H, int((cy + max(seg[:, 1].max(), seg[:, 3].max()) - oy) * scale + big) + 2)
    if px1 <= px0 or py1 <= py0:
        return
    mass = np.zeros((py1 - py0, px1 - px0), f32)
    for k in range(seg.shape[0]):
        ax, ay = f32((cx + seg[k, 0] - ox) * scale - px0), f32((cy + seg[k, 1] - oy) * scale - py0)
        bx, by = f32((cx + seg[k, 2] - ox) * scale - px0), f32((cy + seg[k, 3] - oy) * scale - py0)
        r0 = wid[k] * f32(scale)
        r = f32(1.12) * r0 + f32(soft) + f32(0.45)
        peak = min(one, f32(1.6) * r0 / r)
        ex, ey = bx - ax, by - ay
        l2 = one / (ex * ex + ey * ey + f32(1e-3))
        ir2 = one / (r * r)
        x0, x1 = max(0, int(min(ax, bx) - r)), min(mass.shape[1], int(max(ax, bx) + r) + 2)
        y0, y1 = max(0, int(min(ay, by) - r)), min(mass.shape[0], int(max(ay, by) + r) + 2)
        for y in range(y0, y1):
            dy = f32(y) + f32(0.5) - ay
            for x in range(x0, x1):
                dx = f32(x) + f32(0.5) - ax
                u = min(max((dx * ex + dy * ey) * l2, zero), one)
                px, py = dx - u * ex, dy - u * ey
                q = one - (px * px + py * py) * ir2
                if q > zero:
                    mass[y, x] += peak * q * q
    for y in range(mass.shape[0]):
        for x in range(mass.shape[1]):
            v = mass[y, x]
            if v > zero:
                i = own[py0 + y, px0 + x]
                if i == gids[0] or i == gids[1]:
                    out[py0 + y, px0 + x] += f32(amp) * (one - math.exp(f32(-1.2) * v))


# ── Blebs ────────────────────────────────────────────────────────────────────

class Blebs:
    """Membrane blebs: they shoot out within a few steps, then the cortex reels them in."""

    def __init__(self, n_bodies: int, n: int, rng: np.random.Generator, life: tuple[float, float] = (9.0, 20.0)):
        self.rng = rng
        self.span = life
        self.par = np.zeros((n_bodies, n, 5))      # side, angle, size / R, age, life
        for i in range(n_bodies):
            for k in range(n):
                self._renew(i, k)
        self.par[..., 3] = rng.uniform(0.0, 1.0, (n_bodies, n)) * self.par[..., 4]

    def _renew(self, i: int, k: int) -> None:
        rng = self.rng
        self.par[i, k] = (
            1.0 if rng.random() < 0.5 else -1.0, rng.normal(0.0, 0.75), rng.uniform(0.10, 0.27), 0.0,
            rng.uniform(*self.span))

    def step(self, dt: float) -> None:
        self.par[..., 3] += dt
        for i, k in np.argwhere(self.par[..., 3] >= self.par[..., 4]):
            self._renew(int(i), int(k))

    def table(self, i: int, d: float, radii, axis, shape: np.ndarray, weight: float) -> np.ndarray:
        """``(along, across, radius)`` of all blebs of a body.

        They sit on the actual outline of the lobes at ``-+d`` (``radii``, relative outline
        harmonics ``shape``), so that even a nascent bleb is attached to the membrane.
        """
        side, ang, size, age, life = self.par[i].T
        u = age / life
        grow = _smooth(u / 0.16) * (1.0 - _smooth((u - 0.22) / 0.78))
        k = (side > 0.0).astype(np.int64)
        c, s = side * np.cos(ang), np.sin(ang)
        r = np.asarray(radii)[k]
        rim = np.array([_outline(np.float32(p * axis[0] - q * axis[1]), np.float32(p * axis[1] + q * axis[0]), shape, j)
                        for p, q, j in zip(c, s, k)])
        rad = size * r * grow * weight
        dist = r * (1.0 + rim) - 0.45 * rad
        return np.column_stack([side * d + dist * c, dist * s, rad])


NO_BLEBS = np.zeros((0, 3))
