"""Image formation for the pollen culture.

Both channels are drawn from the same state (:mod:`culture`):

* **Transmitted light** accumulates the optical path (um) and the pigment absorption of every
  object into a stack of *defocus levels*.  An object contributes to the two levels that
  bracket its own blur, so anything can move through focus without a jump.  The levels
  are blurred, summed and turned into an oblique/DIC-like image: directional relief,
  light lost at steep refracting edges, and a transport-of-intensity term that makes
  outlines flip between bright and dark when one focuses through them.
* **Calcium** accumulates indicator molecules times their calcium response.  Organelles
  displace cytosol, so the very same granules that glitter in transmitted light pass
  as small shadows in fluorescence.

All geometry is evaluated in world units and rasterised straight into the viewport, which
keeps the cost independent of the size of the world and sharp at every magnification.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.pollen_tube import growth as g
from virtual_microscope.backends.pollen_tube.grains import SIZE, SPAN, grain_bank
from virtual_microscope.backends.pollen_tube.growth import node_at, smooth

SIGMA = np.array([0.0, 1.7, 5.0, 13.0, 34.0])     # blur of the defocus levels (output pixels)
N_LEVEL = len(SIGMA)
TILE_UM = 64.0                              # period of the texture tiles
FLOW_T = 5.5                                # life time of a patch of cytoplasmic texture

# refractive index differences to the medium
N_CYTO, N_WALL, N_CALLOSE = 0.024, 0.046, 0.034
N_GRAIN, N_EXINE = 0.030, 0.034

# amber of sporopollenin and pollen coat: relative absorption of (R, G, B)
AMBER = np.array([0.60, 0.82, 1.36], np.float32)
LAMP = np.array([1.012, 1.0, 0.972], np.float32)


# ── texture ─────────────────────────────────────────────────────────────────

def _band_noise(rng, n: int, lo: float, hi: float) -> np.ndarray:
    """Periodic noise with structure between ``lo`` and ``hi`` pixels, unit variance."""
    f = np.fft.fftfreq(n)
    r2 = f[:, None] ** 2 + f[None, :] ** 2
    band = np.exp(-2.0 * (math.pi * lo) ** 2 * r2) - np.exp(-2.0 * (math.pi * hi) ** 2 * r2)
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * band).real
    return x / x.std()


def make_tiles(seed: int) -> list[np.ndarray]:
    """Cytoplasmic graininess at 1, 2, 4 and 8 px/um, plus a coarse cloudiness tile."""
    rng = np.random.default_rng(seed)
    n = int(TILE_UM * 8)
    fine = _band_noise(rng, n, 2.0, 4.5)
    mid = _band_noise(rng, n, 4.0, 11.0)
    # ER, vesicles and mitochondria: skewed towards a few bright grains
    tex = 0.55 * np.sinh(0.9 * fine) / 1.3 + 0.75 * mid
    tiles = []
    for k in (8, 4, 2, 1):
        t = cv2.resize(tex, (n // k, n // k), interpolation=cv2.INTER_AREA)
        tiles.append((t / t.std()).astype(np.float32))
    coarse = _band_noise(rng, 128, 2.0, 9.0) * 0.8 + _band_noise(rng, 128, 7.0, 25.0) * 0.6
    tiles.append(coarse.astype(np.float32))
    return tiles


@njit(cache=True, nogil=True, inline="always")
def tex(tile, u, v):
    """Bilinear lookup in a periodic tile whose side is a power of two."""
    m = tile.shape[0] - 1
    fu, fv = math.floor(u), math.floor(v)
    iu, iv = int(fu) & m, int(fv) & m
    a, b = u - fu, v - fv
    ju, jv = (iu + 1) & m, (iv + 1) & m
    return ((tile[iv, iu] * (1 - a) + tile[iv, ju] * a) * (1 - b)
            + (tile[jv, iu] * (1 - a) + tile[jv, ju] * a) * b)


# ── defocus levels ──────────────────────────────────────────────────────────

@njit(cache=True, nogil=True, inline="always")
def blur_of(z, focus, gain, half_dof):
    """Blur (px) of a structure at height ``z``: flat within the depth of field."""
    d = z - focus
    return gain * (math.sqrt(d * d + half_dof * half_dof) - half_dof) * 1.15


@njit(cache=True, nogil=True, inline="always")
def level(sig, sigma):
    """Lower level and weight of the upper one, so that the variance of the blur is right."""
    n = sigma.shape[0]
    if sig >= sigma[n - 1]:
        return n - 2, 1.0
    k = 0
    while sig > sigma[k + 1]:
        k += 1
    a, b = sigma[k] ** 2, sigma[k + 1] ** 2
    return k, (sig * sig - a) / (b - a)


# ── tubes ───────────────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def trace_tube(P, cnt, length, i, ox, oy, sc, H, W, near, arc, side, touched):
    """For every pixel on tube ``i`` find arc length and signed distance from its axis (um).

    Pixels in the tip dome get an arc length beyond ``length``.  Returns the number of
    pixels; ``near`` must be large everywhere and has to be reset by the caller.
    """
    n = 0
    last = cnt[i] - 1
    step = 2 if sc < 1.5 else 1
    a = 0
    while a < last:
        b = min(a + step, last)
        pa, pb = P[i, a], P[i, b]
        ax, ay = pa[g.PX] + pa[g.PUX] - ox, pa[g.PY] + pa[g.PUY] - oy
        bx, by = pb[g.PX] + pb[g.PUX] - ox, pb[g.PY] + pb[g.PUY] - oy
        R = max(pa[g.PR], pb[g.PR]) * 1.02 + 0.2
        cap = 0.25 * R if b == last else 0.0
        x0 = max(int((min(ax, bx) - R - cap) * sc), 0)
        x1 = min(int((max(ax, bx) + R + cap) * sc) + 2, W)
        y0 = max(int((min(ay, by) - R - cap) * sc), 0)
        y1 = min(int((max(ay, by) + R + cap) * sc) + 2, H)
        if x1 > x0 and y1 > y0:
            tx, ty = bx - ax, by - ay
            ln = math.sqrt(tx * tx + ty * ty) + 1e-9
            tx /= ln
            ty /= ln
            sa = a * g.DS
            sl = (length if b == last else b * g.DS) - sa
            R2 = R * R
            for iy in range(y0, y1):
                qy = (iy + 0.5) / sc - ay
                for ix in range(x0, x1):
                    qx = (ix + 0.5) / sc - ax
                    f = qx * tx + qy * ty
                    l = qy * tx - qx * ty
                    if f < 0.0:
                        if a == 0:
                            continue
                        d2 = f * f + l * l
                        s = sa
                    elif f > ln:
                        e = f - ln
                        if b == last:
                            d2 = l * l + 0.72 * e * e       # the dome is slightly prolate
                            s = length + e
                        else:
                            d2 = l * l + e * e
                            s = sa + sl
                    else:
                        d2 = l * l
                        s = sa + sl * f / ln
                    if d2 > R2:
                        continue
                    if d2 < near[iy, ix]:
                        if near[iy, ix] > 1e8:
                            touched[n] = iy * W + ix
                            n += 1
                        near[iy, ix] = d2
                        arc[iy, ix] = s
                        side[iy, ix] = 1.0 if l >= 0.0 else -1.0
        a = b
    return n


@njit(cache=True, nogil=True, inline="always")
def flow_texture(tile, res, s, d, u, clk, salt):
    """Texture carried along the tube at speed ``u``.

    Patches would be sheared to threads if they were simply advected, so two copies with
    limited life time take turns: each fades in, travels and fades out again.
    """
    out = 0.0
    p = clk / FLOW_T
    for q in range(2):
        t = p + 0.5 * q
        c = math.floor(t)
        a = t - c
        off = c * 23.7 + q * 11.3 + salt
        w = math.sin(math.pi * a)
        out += w * tex(tile, (s - u * (a - 0.5) * FLOW_T + off) * res, (d + off * 1.7) * res)
    return out


@njit(cache=True, nogil=True)
def draw_tubes(mode, phi, amb, S, state, P, cnt, plugs, nplug, tile, coarse, res, salt, ox, oy, sc, focus,
               gain, half_dof, sigma, lam, rest, time, scratch):
    """Rasterise all tubes. ``mode`` 0: optical path + absorption; 1: calcium fluorescence."""

    near, arc, side, touched = scratch
    H, W = near.shape
    for i in range(P.shape[0]):
        if cnt[i] < 2 or (state[i] != g.GROWING and state[i] != g.SENESCING):
            continue
        s = S[i]
        if s[g.ALPHA] <= 0.0:
            continue
        shx, shy = 0.20 * s[g.LIFT], -0.13 * s[g.LIFT]
        L = s[g.LEN]
        Rt = s[g.RT]
        n = trace_tube(P, cnt, L, i, ox - shx, oy - shy, sc, H, W, near, arc, side, touched)
        apex = L + 1.18 * Rt
        clk = s[g.CLK] + 0.12 * time            # a little agitation remains without streaming
        dead = state[i] == g.SENESCING
        gone = 1.0 - s[g.CYTO]
        limp = gone if (dead and s[g.BURST] < 0.5) else 0.0
        tw = max(0.55, 1.15 / sc)
        wall_amp = N_WALL * 0.55 / tw
        for t in range(n):
            iy, ix = touched[t] // W, touched[t] % W
            q = arc[iy, ix]
            D = math.sqrt(near[iy, ix]) * side[iy, ix]
            near[iy, ix] = 1e9
            k = min(int(q / g.DS), cnt[i] - 2)
            f = min(max((q - k * g.DS) / g.DS, 0.0), 1.0)
            R = P[i, k, g.PR] * (1 - f) + P[i, k + 1, g.PR] * f
            z = P[i, k, g.PZ] * (1 - f) + P[i, k + 1, g.PZ] * f - g.MID_PLANE + s[g.LIFT]
            xt = max(apex - q, 0.0)
            # outline: every wall is a little uneven
            R *= 1.0 + 0.022 * tex(coarse, q * 0.22 + 17.0 * i, 9.0 * i + 0.5)
            r2 = D * D
            if r2 >= R * R:
                continue
            ro = 2.0 * math.sqrt(R * R - r2)
            Ri = R - tw
            ri = 2.0 * math.sqrt(max(Ri * Ri - r2, 0.0))
            rr = abs(D) / R
            body = smooth(q / 3.0) * s[g.ALPHA]
            # old part: once a plug has closed, only a thin lining is left behind it
            live = 1.0
            for m in range(nplug[i]):
                live *= 1.0 - (1.0 - smooth((q - plugs[i, m, 0] + 1.0) / 5.0)) * smooth(plugs[i, m, 1])
            # large vacuoles behind the nuclei, irregular and slowly moving with the stream
            vq = q - 0.45 * s[g.CLK]
            va = smooth((xt - 48.0) / 55.0) * (0.42 + 0.30 * tex(coarse, vq * 0.075 + 31.0 * i, 40.0 + 3.0 * i))
            va = max(va, 0.86 * (1.0 - live))
            Rv = Ri * min(max(va, 0.0), 0.92)
            off = 0.22 * R * tex(coarse, vq * 0.10 + 5.0, 77.0 + 7.0 * i)
            rv = 2.0 * math.sqrt(max(Rv * Rv - (D - off) * (D - off), 0.0))
            # dying cytoplasm pulls away from the wall
            if limp > 0.01:
                Rc = Ri * (1.0 - limp * (0.30 + 0.62 * abs(tex(coarse, q * 0.11 + 3.0, 11.0 * i))))
                ri = 2.0 * math.sqrt(max(Rc * Rc - r2, 0.0))
                rv = 0.0
            cy = (1.0 - gone * (1.0 if s[g.BURST] > 0.5 else 0.15)) * (0.28 + 0.72 * live)

            # male germ unit: smooth lens shaped bodies that push the granules aside
            nuc = 0.0
            if not dead or s[g.BURST] < 0.5:
                e = ((xt - s[g.XVN]) / 6.0) ** 2 + ((D - 0.25 * R) / (0.58 * R)) ** 2
                e2 = ((xt - s[g.XVN] - 13.5) / 6.5) ** 2 + ((D + 0.15 * R) / (0.36 * R)) ** 2
                nuc = max(1.0 - e, 0.85 * (1.0 - e2))
                nuc = smooth(nuc * 2.2)

            sg = blur_of(z, focus, gain, half_dof)
            lv, w = level(sg, sigma)
            if mode == 0:
                # cytoplasm streams forward along the cortex and back through the core; the
                # vesicle cloud in the tip simply travels with the tip
                lane = 1.35 * smooth((rr - 0.38) / 0.3) - 0.85 * (1.0 - smooth((rr - 0.25) / 0.3))
                apical = 1.0 - smooth((xt - 5.0 * s[g.FRONT]) / 9.0)
                u = s[g.VAVG] * apical + (1.0 - apical) * lane * s[g.STREAM] + (1.0 - apical) * s[g.VAVG] * smooth(rr * 2.0 - 0.8)
                grain = flow_texture(tile, res, q, D, u, clk, 7.0 * i + salt)
                clear = smooth((xt - 3.0 * s[g.FRONT]) / (13.0 * s[g.FRONT] + 0.5))
                rough = (0.014 + 0.072 * clear) * (1.0 - 0.8 * nuc)
                # inverted cone of secretory vesicles
                cone = smooth((1.0 - rr - xt / 11.0) * 2.5) * s[g.FRONT] * (0.0 if dead else 1.0)
                o = N_CYTO * cy * (ri - 0.75 * rv) * (1.0 + rough * grain + 0.10 * cone * (1.0 + 0.8 * grain))
                o += N_WALL * 0.17 * nuc * ri
                o += wall_amp * (ro - 2.0 * math.sqrt(max(Ri * Ri - r2, 0.0)))
                a = 0.030 * cy * (ri / (2.0 * R)) * (1.0 + 0.8 * grain * clear)
                for m in range(nplug[i]):
                    # callose grows inwards from the wall until the ring closes to a plug
                    gr = plugs[i, m, 1]
                    x = q - plugs[i, m, 0]
                    if abs(x) < 6.0 and gr > 0.0:
                        half = (0.9 + 1.7 * rr * rr) * (0.4 + 0.6 * gr) + 0.5 * tex(coarse, D * 0.3 + 5.0 * m, 13.0 * i)
                        ring = smooth((rr - 1.0 + 1.25 * gr) / 0.25)
                        o += N_CALLOSE * ro * ring * smooth((half - abs(x)) / 0.9 + 0.5) * smooth(gr * 3.0)
                o *= body
                a *= body
            else:
                conc = s[g.CAREST] * rest * (0.35 + 0.65 * live)
                conc += s[g.CA] * (0.62 * math.exp(-xt / lam) + 0.55 * math.exp(-xt / (0.32 * lam)) * (1.0 - 0.45 * rr * rr))
                conc += s[g.FLASH] * math.exp(-xt / 55.0)
                cyt = max(ri - 0.88 * rv, 0.0) / (2.0 * s[g.R0])
                o = conc * cyt * cy * s[g.EXPR] * (1.0 - 0.30 * nuc)
                o += 0.012 * (ro - ri) / R
                o *= body
                a = 0.0
            phi[lv, iy, ix] += (1.0 - w) * o
            phi[lv + 1, iy, ix] += w * o
            if a != 0.0:
                amb[lv, iy, ix] += (1.0 - w) * a
                amb[lv + 1, iy, ix] += w * a


# ── small round and rod shaped bodies ───────────────────────────────────────

@njit(cache=True, nogil=True, inline="always")
def stamp(img, lv, w, x, y, a, b, c, s, amp, H, W):
    """Soft ellipsoid with half axes ``a`` (along (c, s)) and ``b``, in pixels."""
    m = max(a, b) + 0.5
    x0, x1 = max(int(x - m), 0), min(int(x + m) + 1, W)
    y0, y1 = max(int(y - m), 0), min(int(y + m) + 1, H)
    for iy in range(y0, y1):
        dy = iy + 0.5 - y
        for ix in range(x0, x1):
            dx = ix + 0.5 - x
            u, v = (dx * c + dy * s) / a, (dy * c - dx * s) / b
            e = 1.0 - u * u - v * v
            if e > 0.0:
                q = amp * e * math.sqrt(e)
                img[lv, iy, ix] += (1.0 - w) * q
                img[lv + 1, iy, ix] += w * q


@njit(cache=True, nogil=True)
def draw_organelles(mode, phi, amb, S, state, P, cnt, O, ox, oy, sc, focus, gain, half_dof, sigma, lam, rest):
    H, W = phi.shape[1], phi.shape[2]
    reach = 0.95 / sc       # nothing is drawn smaller than about two pixels across
    for i in range(O.shape[0]):
        if cnt[i] < 2 or (state[i] != g.GROWING and state[i] != g.SENESCING) or S[i, g.ALPHA] <= 0.0:
            continue
        s = S[i]
        L, Rt = s[g.LEN], s[g.RT]
        shx, shy = 0.20 * s[g.LIFT], -0.13 * s[g.LIFT]
        ch, sh = math.cos(s[g.HEAD]), math.sin(s[g.HEAD])
        for k in range(O.shape[1]):
            o = O[i, k]
            vis = o[g.OALPHA] * s[g.ALPHA]
            if vis < 0.02 or o[g.ODIR] > 1.5:
                continue
            q = L + Rt - o[g.OX]
            if q < 0.5:
                continue
            vis *= smooth(q / 5.0)
            e = max(q - L, 0.0)
            x, y, tx, ty, z, R = node_at(P, cnt, L, i, min(q, L))
            if e > 0.0:
                tx, ty = ch, sh
                x += e * ch
                y += e * sh
            size = o[g.OSIZE]
            room = max(R * math.sqrt(max(1.0 - 0.72 * (e / Rt) ** 2, 0.0)) - 0.6 - 0.7 * size, 0.0) * o[g.ORAD]
            lat, dep = room * math.cos(o[g.OPHI]), room * math.sin(o[g.OPHI])
            px, py = (x - ty * lat + shx - ox) * sc, (y + tx * lat + shy - oy) * sc
            if px < -20 or py < -20 or px > W + 20 or py > H + 20:
                continue
            sg = blur_of(z - g.MID_PLANE + dep + s[g.LIFT], focus, gain, half_dof)
            lv, w = level(sg, sigma)
            kind = int(o[g.OKIND])
            b = max(size, reach)
            a = max((2.3 if kind == g.MITO else 1.0) * size, reach)
            shrink = (size / b) * math.sqrt(size / b)
            if mode == 0:
                if kind == g.AMYLOPLAST:
                    amp = 0.135 * size
                elif kind == g.VACUOLE:
                    amp = -0.060 * size
                elif kind == g.MITO:
                    amp = 0.095 * size
                else:
                    amp = 0.105 * size
                stamp(phi, lv, w, px, py, a * sc * 1.25, b * sc * 1.25, tx, ty, amp * vis * shrink, H, W)
                if kind == g.AMYLOPLAST:
                    stamp(amb, lv, w, px, py, a * sc * 1.25, b * sc * 1.25, tx, ty, 0.06 * vis * shrink, H, W)
            else:
                # the organelle displaces indicator-loaded cytosol
                xt = max(o[g.OX], 0.0)
                conc = s[g.CAREST] * rest + s[g.CA] * (0.62 * math.exp(-xt / lam) + 0.4 * math.exp(-xt / (0.32 * lam)))
                conc += s[g.FLASH] * math.exp(-xt / 55.0)
                amp = -0.80 * conc * size * (1.35 if kind == g.AMYLOPLAST else 1.0) / s[g.R0] * s[g.EXPR] * s[g.CYTO]
                stamp(phi, lv, w, px, py, a * sc * 1.2, b * sc * 1.2, tx, ty, amp * vis * shrink, H, W)


@njit(cache=True, nogil=True)
def draw_particles(phi, amb, F, ox, oy, sc, focus, gain, half_dof, sigma, amp_scale):
    H, W = phi.shape[1], phi.shape[2]
    reach = 0.95 / sc
    for q in range(F.shape[0]):
        f = F[q]
        if f[g.FALPHA] < 0.01:
            continue
        px, py = (f[g.FX] - ox) * sc, (f[g.FY] - oy) * sc
        if px < -20 or py < -20 or px > W + 20 or py > H + 20:
            continue
        sg = blur_of(f[g.FZ], focus, gain, half_dof)
        lv, w = level(sg, sigma)
        b = max(f[g.FSIZE], reach)
        shrink = (f[g.FSIZE] / b) ** 1.5
        # elongated crumbs, each with its own shape and orientation
        el = 1.0 + 0.7 * ((q * 0.618034) % 1.0) ** 2
        an = q * 2.4
        amp = f[g.FAMP] * f[g.FALPHA] * shrink * amp_scale
        stamp(phi, lv, w, px, py, b * sc * 1.3 * el, b * sc * 1.3, math.cos(an), math.sin(an), amp, H, W)
        if amb.shape[0] == phi.shape[0] and f[g.FSIZE] > 0.7:
            stamp(amb, lv, w, px, py, b * sc * 1.3 * el, b * sc * 1.3, math.cos(an), math.sin(an), 0.8 * amp, H, W)


@njit(cache=True, nogil=True)
def draw_clouds(grid, C, ox, oy, cell, glow):
    """Spilled cytosol on a coarse grid; ``cell`` is the grid spacing in um."""
    H, W = grid.shape
    for q in range(C.shape[0]):
        c = C[q]
        if c[g.CAMP] <= 0.004:
            continue
        sig = c[g.CSIG]
        amp = c[g.CAMP] * 1.1 / (1.0 + (sig / 6.0) ** 1.6) * (c[g.CGLOW] if glow else 1.0)
        x, y, r = c[g.CX] - ox, c[g.CY] - oy, 2.8 * sig
        x0, x1 = max(int((x - r) / cell), 0), min(int((x + r) / cell) + 2, W)
        y0, y1 = max(int((y - r) / cell), 0), min(int((y + r) / cell) + 2, H)
        for iy in range(y0, y1):
            dy = (iy + 0.5) * cell - y
            for ix in range(x0, x1):
                dx = (ix + 0.5) * cell - x
                e = (dx * dx + dy * dy) / (2.0 * sig * sig)
                if e < 4.0:
                    grid[iy, ix] += amp * (math.exp(-e) - 0.0183)


# ── grains ──────────────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def draw_grains(mode, phi, amb, S, state, variant, mirror, maps, granules, tile, res, coarse, ox, oy, sc,
                focus, gain, half_dof, sigma):
    H, W = phi.shape[1], phi.shape[2]
    N = maps.shape[2]
    for i in range(S.shape[0]):
        s = S[i]
        if s[g.ALPHA] <= 0.0:
            continue
        cx, cy = s[g.GX] + 0.20 * s[g.LIFT] - ox, s[g.GY] - 0.13 * s[g.LIFT] - oy
        hyd = s[g.HYD]
        A, B = s[g.GA] * (1.06 - 0.06 * hyd), s[g.GB] * (0.60 + 0.40 * hyd)
        reach = 1.08 * max(A, B)
        x0, x1 = max(int((cx - reach) * sc), 0), min(int((cx + reach) * sc) + 2, W)
        y0, y1 = max(int((cy - reach) * sc), 0), min(int((cy + reach) * sc) + 2, H)
        if x1 <= x0 or y1 <= y0:
            continue
        c, sn = math.cos(s[g.GROT]), math.sin(s[g.GROT])
        m = maps[variant[i]]
        mir = mirror[i]
        rad = math.sqrt(A * B)
        fill = s[g.FILL]
        # a grain is much taller than a tube: its equator, front and back lie in different planes
        zc = 1.8 + s[g.LIFT]
        lb, wb = level(blur_of(zc, focus, gain, half_dof), sigma)
        lf, wf = level(blur_of(zc + 3.0, focus, gain, half_dof), sigma)
        lk, wk = level(blur_of(zc - 3.0, focus, gain, half_dof), sigma)
        spin = s[g.SPIN]
        c1, s1 = math.cos(spin), math.sin(spin)
        c2, s2 = math.cos(-0.6 * spin + 1.0), math.sin(-0.6 * spin + 1.0)
        dead = state[i] == g.BYSTANDER
        tox = 1.35 / rad                                    # exine thickness / radius
        ti = 1.0 - tox - 0.035 - 0.05 * (1.0 - fill)        # surface of the protoplast
        # calcium rises at the pore some time before the tube appears, and then moves out with the tip
        hot = 0.0
        if s[g.HEAD] != 0.0 and s[g.LIFT] <= 0.0:
            if state[i] == g.DORMANT:
                hot = smooth(1.0 - s[g.DELAY] / 14.0)
            elif state[i] == g.GROWING:
                hot = 1.0 - smooth(s[g.LEN] / 9.0)
        hx, hy = 0.86 * rad * math.cos(s[g.HEAD]), 0.86 * rad * math.sin(s[g.HEAD])
        al = s[g.ALPHA]
        rough = 0.012 / math.sqrt(res)
        for iy in range(y0, y1):
            wy = (iy + 0.5) / sc - cy
            for ix in range(x0, x1):
                wx = (ix + 0.5) / sc - cx
                u, v = (wx * c + wy * sn) / A, (wy * c - wx * sn) / B * mir
                r0 = u * u + v * v
                if r0 > 1.17:
                    continue
                mu, mv = (u / SPAN + 1.0) * 0.5 * N - 0.5, (v / SPAN + 1.0) * 0.5 * N - 0.5
                iu, iv = min(max(int(mu), 0), N - 2), min(max(int(mv), 0), N - 2)
                fu, fv = mu - iu, mv - iv
                w00, w01, w10, w11 = (1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv
                front = w00 * m[0, iv, iu] + w01 * m[0, iv, iu + 1] + w10 * m[0, iv + 1, iu] + w11 * m[0, iv + 1, iu + 1]
                back = w00 * m[1, iv, iu] + w01 * m[1, iv, iu + 1] + w10 * m[1, iv + 1, iu] + w11 * m[1, iv + 1, iu + 1]
                pore = w00 * m[2, iv, iu] + w01 * m[2, iv, iu + 1] + w10 * m[2, iv + 1, iu] + w11 * m[2, iv + 1, iu + 1]
                fur = w00 * m[3, iv, iu] + w01 * m[3, iv, iu + 1] + w10 * m[3, iv + 1, iu] + w11 * m[3, iv + 1, iu + 1]
                # outline: low order lumps, fine sculpture in profile, dents at the pores
                an1, an2 = u + 2.0 * v, 2.0 * u - v
                lump = 1.0 + 0.012 * math.sin(1.7 * an1 + i) + 0.010 * math.sin(2.3 * an2 + 2.0 * i)
                lump += 0.010 * front - 0.018 * pore * (1.0 - 0.5 * hyd) - 0.13 * (1.0 - hyd) * fur * r0
                r = math.sqrt(r0) / lump
                if r >= 1.0:
                    continue
                r2 = r * r
                co = math.sqrt(1.0 - r2)
                # the wall is neither equally thick everywhere nor tight against the protoplast
                thick = tox * (1.0 + 0.30 * math.sin(1.3 * an1 + 3.0 * i) + 0.22 * math.sin(2.9 * an2 + i) + 0.55 * front)
                gap = 0.022 * (1.0 + math.sin(1.9 * an2 + 5.0 * i))
                ce = math.sqrt(max((1.0 - thick) ** 2 - r2, 0.0))
                cp = math.sqrt(max((ti - gap) ** 2 - r2, 0.0))
                shell = 2.0 * rad * (co - ce)
                plasm = 2.0 * rad * cp
                ux, uy = u * rad, v * rad
                t1 = tex(tile, (ux * c1 - uy * s1 + 9.0 * i) * res, (ux * s1 + uy * c1) * res)
                t2 = tex(tile, (ux * c2 - uy * s2 + 31.0) * res, (ux * s2 + uy * c2 + 5.0 * i) * res)
                t3 = tex(coarse, (ux * c1 - uy * s1) * 0.62 + 9.0 * i, (ux * s1 + uy * c1) * 0.62)
                # a grain that has lost its contents shows a few strands around a large vacuole
                hollow = smooth((0.62 - fill) / 0.5)
                dens = fill * (1.0 - 0.8 * hollow * smooth(0.62 + 0.30 * t3 + 0.10 * t2))
                if mode == 0:
                    o = N_GRAIN * plasm * (0.30 + 0.70 * dens) * (1.0 + 0.010 * t3)
                    o += rough * (0.4 + dens) * (t1 + 0.8 * t2) * min(cp * 2.2, 1.0)
                    o += N_EXINE * shell * (1.0 - 0.45 * pore) + 0.05 * pore * hyd
                    o -= 0.16 * (1.0 - hyd) * fur
                    a = s[g.TONE] * (0.040 * shell * (1.0 - 0.6 * pore) + 0.0052 * plasm * (0.25 + 0.75 * dens) * (1.0 + 0.16 * t3))
                    a += 0.32 * (1.0 - hyd) * (fur + 0.25)
                    # granules act as tiny lenses: bright cores, dark gaps
                    a -= 0.105 * dens * (t1 + 0.8 * t2) * min(cp * 2.0, 1.0)
                    rf, rb = 0.017 * front * co ** 0.5, 0.013 * back * co ** 0.5
                    af, ab = 0.045 * front * s[g.TONE], 0.025 * back * s[g.TONE]
                else:
                    auto = (0.0125 if not dead else 0.0165) * s[g.TONE]
                    o = auto * shell * (1.0 - 0.6 * pore)
                    live = 0.0036 * s[g.EXPR] if not dead else 0.0016 * (0.5 + s[g.TONE])
                    o += live * plasm * (0.15 + 0.85 * dens) * (1.0 + 0.10 * t3 - 0.05 * t1)
                    if hot > 0.0:
                        dx, dy = wx - hx, wy - hy
                        o += 0.75 * hot * s[g.EXPR] * math.exp(-(dx * dx + dy * dy) / 26.0)
                    a = 0.0
                    rf, rb, af, ab = 0.016 * front, 0.012 * back, 0.0, 0.0
                o *= al
                phi[lb, iy, ix] += (1.0 - wb) * o
                phi[lb + 1, iy, ix] += wb * o
                phi[lf, iy, ix] += (1.0 - wf) * rf * al
                phi[lf + 1, iy, ix] += wf * rf * al
                phi[lk, iy, ix] += (1.0 - wk) * rb * al
                phi[lk + 1, iy, ix] += wk * rb * al
                if mode == 0:
                    a *= al
                    amb[lb, iy, ix] += (1.0 - wb) * a
                    amb[lb + 1, iy, ix] += wb * a
                    amb[lf, iy, ix] += (1.0 - wf) * af * al
                    amb[lf + 1, iy, ix] += wf * af * al
                    amb[lk, iy, ix] += (1.0 - wk) * ab * al
                    amb[lk + 1, iy, ix] += wk * ab * al
        # storage granules: starch and lipid bodies at all depths of the protoplast
        turn = 1.9 * i
        ct, st = math.cos(turn), math.sin(turn)
        reach = 0.95 / sc
        for k in range(granules.shape[0]):
            vis = smooth((fill * 1.05 - (k + 0.5) / granules.shape[0]) * 9.0) * al
            if vis <= 0.02:
                continue
            q = granules[k]
            an = q[2] + q[4] * spin + i
            u, v, z = q[0] * math.cos(an), q[1], q[0] * math.sin(an)
            u, v = u * ct - v * st, u * st + v * ct
            px = (cx + A * u * c - B * v * sn) * sc
            py = (cy + A * u * sn + B * v * c) * sc
            if px < -20 or py < -20 or px > W + 20 or py > H + 20:
                continue
            lv, w = level(blur_of(zc + 0.55 * rad * z, focus, gain, half_dof), sigma)
            b = max(q[3], reach)
            shrink = (q[3] / b) ** 1.5 * vis
            if mode == 0:
                stamp(phi, lv, w, px, py, b * sc * 1.25, b * sc * 1.25, 1.0, 0.0, 0.065 * q[3] * shrink, H, W)
                stamp(amb, lv, w, px, py, b * sc * 1.25, b * sc * 1.25, 1.0, 0.0,
                      (0.08 if q[5] > 0.5 else -0.07) * shrink, H, W)
            else:
                stamp(phi, lv, w, px, py, b * sc * 1.25, b * sc * 1.25, 1.0, 0.0, -0.007 * q[3] * shrink, H, W)


# ── contrast ────────────────────────────────────────────────────────────────

@njit(cache=True, nogil=True, fastmath=True)
def transmitted(phi, amb, lamp, sc, defocus, bg, out):
    """Optical path and pigment to an RGB image under oblique illumination."""
    H, W = phi.shape
    g1 = 0.5 * sc
    l1 = sc * sc
    e0, e1, e2 = AMBER[0], AMBER[1], AMBER[2]
    lost = 95.0 * (1.0 + 0.9 / l1)      # steep edges refract light out of a small aperture first
    b0, b1, b2 = bg * LAMP[0], bg * LAMP[1], bg * LAMP[2]
    for y in range(H):
        ym, yp = max(y - 1, 0), min(y + 1, H - 1)
        for x in range(W):
            xm, xp = max(x - 1, 0), min(x + 1, W - 1)
            gx = (phi[y, xp] - phi[y, xm]) * g1
            gy = (phi[yp, x] - phi[ym, x]) * g1
            lap = (phi[y, xp] + phi[y, xm] + phi[yp, x] + phi[ym, x] - 4.0 * phi[y, x]) * l1
            d = (0.78 * gx + 0.62 * gy) * 5.6
            m = (gx * gx + gy * gy) * lost
            t = lap * defocus
            i = 1.0 + 0.56 * d / math.sqrt(1.0 + d * d) - 0.46 * t / math.sqrt(1.0 + 2.2 * t * t)
            i *= 1.0 - 0.60 * m / (1.0 + m)
            i *= lamp[y, x]
            a = amb[y, x]
            out[y, x, 0] = b0 * i * math.exp(-a * e0)
            out[y, x, 1] = b1 * i * math.exp(-a * e1)
            out[y, x, 2] = b2 * i * math.exp(-a * e2)


@njit(cache=True, nogil=True, fastmath=True)
def expose_rgb(img, bank, k, offs, read, shot):
    """Sensor noise for a colour frame: mostly common to the channels after demosaicing."""
    H, W = img.shape[0], img.shape[1]
    out = np.empty((H, W, 3), np.uint8)
    m = bank.shape[0]
    p = k % (m - 4 * W)
    for y in range(H):
        p = (p + W + offs[y]) % (m - 4 * W)
        for x in range(W):
            n = bank[p + x]
            for c in range(3):
                v = img[y, x, c]
                v += (0.80 * n + 0.60 * bank[p + x + (c + 1) * W]) * math.sqrt(read + shot * max(v, 0.0))
                out[y, x, c] = np.uint8(min(max(v + 0.5, 0.0), 255.0))
    return out


@njit(cache=True, nogil=True, fastmath=True)
def expose_gray(img, bank, k, offs, read, shot, black):
    """Shot and read noise of a monochrome camera, with a soft shoulder instead of clipping."""
    H, W = img.shape
    out = np.empty((H, W, 3), np.uint8)
    m = bank.shape[0]
    p = k % (m - 2 * W)
    for y in range(H):
        p = (p + W + offs[y]) % (m - 2 * W)
        for x in range(W):
            v = max(img[y, x], 0.0)
            v += black + bank[p + x] * math.sqrt(read + shot * v)
            if v > 215.0:
                v = 215.0 + 40.0 * (1.0 - math.exp(-(v - 215.0) / 40.0))
            u = np.uint8(min(max(v + 0.5, 0.0), 255.0))
            out[y, x, 0] = out[y, x, 1] = out[y, x, 2] = u
    return out


# ── the renderer ────────────────────────────────────────────────────────────

class PollenRenderer:
    PSF = {10: 0.58, 20: 0.70, 40: 0.95, 100: 1.55}

    def __init__(self, seed: int):
        self.tiles = make_tiles(9000)
        self.bank = grain_bank()
        self.seed = seed
        rng = np.random.default_rng(seed + 5150)
        self.salt = float(rng.uniform(0.0, 500.0))
        self._noise = np.random.default_rng(4099).standard_normal(1 << 21, dtype=np.float32)
        self._noise_rng = np.random.default_rng(seed + 4099)
        self._lamp: dict = {}
        self._hot: dict = {}
        self._buf: dict = {}

    # ── buffers and fixed patterns ──────────────────────────────────────────

    def _scratch(self, H: int, W: int):
        if (H, W) not in self._buf:
            self._buf = {(H, W): (
                np.zeros((N_LEVEL, H, W), np.float32), np.zeros((N_LEVEL, H, W), np.float32),
                (np.full((H, W), 1e9, np.float32), np.zeros((H, W), np.float32),
                 np.zeros((H, W), np.float32), np.zeros(H * W, np.int64)),
            )}
        phi, amb, scratch = self._buf[(H, W)]
        phi[:] = 0.0
        amb[:] = 0.0
        return phi, amb, scratch

    def lamp(self, H: int, W: int) -> np.ndarray:
        """Uneven illumination and dust on the optics.  It stays put when the stage moves."""
        if (H, W) not in self._lamp:
            rng = np.random.default_rng(self.seed + 31)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            u, v = (xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)
            a = rng.uniform(0.0, 2.0 * math.pi)
            f = 1.0 + 0.045 * (math.cos(a) * u + math.sin(a) * v)
            f -= 0.085 * ((u - 0.12) ** 2 + (v + 0.08) ** 2)
            f += 0.010 * cv2.resize(self.tiles[-1][:24, :24], (W, H), interpolation=cv2.INTER_CUBIC)
            for _ in range(int(rng.integers(5, 9))):        # dust far from focus: faint rings
                x, y, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(4.0, 15.0) * W / 512
                d = np.hypot((xx - x) * rng.uniform(0.85, 1.15), yy - y) / r
                depth = rng.uniform(0.010, 0.030)
                f -= depth * (0.55 / (1.0 + np.exp(np.minimum((d - 1.0) * 9.0, 50.0))) + 0.55 * np.exp(-((d - 1.0) / 0.16) ** 2)
                              - 0.35 * np.exp(-((d - 1.35) / 0.18) ** 2))
            self._lamp[(H, W)] = f.astype(np.float32)
        return self._lamp[(H, W)]

    def _collapse(self, stack: np.ndarray, psf: float) -> np.ndarray:
        """Blur every defocus level by its amount and add them up."""
        H, W = stack.shape[1:]
        out = stack[0].copy()
        for k in range(1, N_LEVEL):
            lay = stack[k]
            if not np.any(lay[::3, ::3]) and not np.any(lay):
                continue
            sig, r = float(SIGMA[k]), 1
            while sig / r > 7.0:
                r *= 2
            if r > 1:
                small = cv2.resize(lay, (W // r, H // r), interpolation=cv2.INTER_AREA)
                small = cv2.GaussianBlur(small, (0, 0), sig / r)
                out += cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
            else:
                out += cv2.GaussianBlur(lay, (0, 0), sig)
        return cv2.GaussianBlur(out, (0, 0), psf) if psf > 0.3 else out

    # ── scene ───────────────────────────────────────────────────────────────

    def fields(self, cult, mode: int, view, focus: float, time: float, lam: float, rest: float):
        """Return (signal, pigment): optical path in um for mode 0, light for mode 1."""
        ox, oy, sc, H, W, gain, half_dof = view
        phi, amb, scratch = self._scratch(H, W)
        lv = int(np.clip(round(math.log2(8.0 / sc)), 0, 3))
        tile, res = self.tiles[lv], 8.0 / (1 << lv)
        draw_grains(mode, phi, amb, cult.S, cult.state, cult.variant, cult.mirror, self.bank.maps,
                    self.bank.granules, tile, res, self.tiles[-1], ox, oy, sc, focus, gain, half_dof, SIGMA)
        draw_tubes(mode, phi, amb, cult.S, cult.state, cult.P, cult.cnt, cult.plugs, cult.nplug, tile,
                   self.tiles[-1], res, self.salt, ox, oy, sc, focus, gain, half_dof, SIGMA, lam, rest, time, scratch)
        draw_organelles(mode, phi, amb, cult.S, cult.state, cult.P, cult.cnt, cult.O, ox, oy, sc, focus,
                        gain, half_dof, SIGMA, lam, rest)
        none = np.zeros((0, 1, 1), np.float32)
        draw_particles(phi, amb if mode == 0 else none, cult.F if mode == 0 else cult.F[:cult.n_dirt:9],
                       ox, oy, sc, focus, gain, half_dof, SIGMA, 1.0 if mode == 0 else 1.6)
        if np.any(cult.clouds[:, g.CAMP] > 0.004):
            r = int(np.clip(sc, 1, 8))                  # relief shows every kink: resolve the smallest puff
            grid = np.zeros((H // r, W // r), np.float32)
            draw_clouds(grid, cult.clouds, ox, oy, r / sc, mode == 1)
            up = cv2.resize(grid, (W, H), interpolation=cv2.INTER_CUBIC)
            if mode == 0:
                phi[1] += up
            else:
                phi[1] += 1.2 * np.maximum(up, 0.0)
        return phi, amb

    def ground(self, ox, oy, sc, H, W, tile, res) -> np.ndarray:
        """A world-fixed texture tile cut out for the viewport."""
        n = tile.shape[0]
        x0, y0 = ox * res, oy * res
        big = np.tile(tile, (math.ceil((H * res / sc + 2) / n) + 1, math.ceil((W * res / sc + 2) / n) + 1))
        M = np.float32([[res / sc, 0, x0 % n], [0, res / sc, y0 % n]])
        return cv2.warpAffine(big, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def transmitted(self, cult, view, focus: float, time: float, mag: int, bg: float) -> np.ndarray:
        phi, amb = self.fields(cult, 0, view, focus, time, 1.0, 0.0)
        ox, oy, sc, H, W = view[:5]
        psf = self.PSF.get(mag, 0.8)
        path = self._collapse(phi, psf)
        pigment = self._collapse(amb, psf)
        coarse = self.tiles[-1]
        path += 0.0045 * self.ground(ox, oy, sc, H, W, coarse, 0.25)       # medium is never quite even
        out = np.empty((H, W, 3), np.float32)
        z = 0.30 + float(np.clip(focus, -7.0, 7.0))
        transmitted(path, pigment, self.lamp(H, W), sc, z, bg, out)
        return out

    def calcium(self, cult, view, focus: float, time: float, mag: int, lam: float, rest: float, gain: float) -> np.ndarray:
        f, _ = self.fields(cult, 1, view, focus, time, lam, rest)
        H, W = view[3], view[4]
        sig = self._collapse(f, self.PSF.get(mag, 0.8))
        # widefield haze: light from above and below the focal plane
        small = cv2.resize(sig, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        haze = cv2.GaussianBlur(small, (0, 0), 3.2) * 0.17 + cv2.GaussianBlur(small, (0, 0), 9.0) * 0.12
        sig += cv2.resize(haze, (W, H), interpolation=cv2.INTER_LINEAR) + 0.010
        sig *= 0.45 + 0.55 * self.lamp(H, W) ** 2
        return sig * np.float32(gain)

    # ── camera ──────────────────────────────────────────────────────────────

    def camera(self, img: np.ndarray, exposure: float) -> np.ndarray:
        H = img.shape[0]
        k = int(self._noise_rng.integers(1 << 30))
        offs = self._noise_rng.integers(0, 1 << 16, H)
        if img.ndim == 3:
            return expose_rgb(img, self._noise, k, offs, 1.6, 0.030)
        if img.shape not in self._hot:             # a few hot pixels of the sensor
            r = np.random.default_rng(self.seed + 77)
            self._hot = {img.shape: (r.integers(0, img.size, 14), r.uniform(4.0, 26.0, 14).astype(np.float32))}
        at, amp = self._hot[img.shape]
        img = img.astype(np.float32, copy=True)
        img.reshape(-1)[at] += amp * max(exposure / 50.0, 0.1)
        return expose_gray(img, self._noise, k, offs, 3.2, 0.16, 5.0)
