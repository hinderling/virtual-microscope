"""Microscope image of the simulated amoebae.

The renderer turns the state of :class:`population.Population` into physical maps
of the current field of view (local thickness, light-scattering granules, amount
of fluorophore) and only then applies the contrast method.  All channels are
therefore different views of the same cells: a contractile vacuole that is a dark
hole in GFP is the same hole that has a bright rim in dark-field.

Every cell is an implicit surface: its spine beads and pseudopods contribute soft
kernels whose sum is cut at a threshold.  Where two cells on the same level meet,
the pixel belongs to the one with the larger value, so neighbours share one
common, curved border without gap or overlap.  Cells at clearly different heights
cover each other instead.

Nothing here changes the biology: texture, organelles and drifting particles are
smooth functions of the simulated time.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.dictyostelium import amoebae as am
from virtual_microscope.backends.dictyostelium.amoebae import K, NP
from virtual_microscope.pipeline.image_utils import fast_blur, vignette_map

_CUT = 0.30          # threshold of the implicit surface
_SPREAD = 1.56       # kernel radius relative to the bead radius
_NOISE_PX = 256      # noise tile: 256 px of 0.125 µm = 32 µm
_NOISE_T = 24        # time slices of the (periodic) noise volume
_NOISE_RES = 8.0     # noise pixels per µm

# rows of the output stack of ``paint_cells``
L_SEEN, L_OPD, L_SCAT, L_FLUO, L_SLIME = 0, 1, 2, 3, 4


# ── Evolving noise ───────────────────────────────────────────────────────────

_NOISE: dict[str, np.ndarray] = {}


def _band_noise(rng, scale_um: float, power: float = 1.0) -> np.ndarray:
    """Smooth space-time noise, periodic in x, y and t, unit variance."""
    t, n = _NOISE_T, _NOISE_PX
    f = np.fft.rfftn(rng.standard_normal((t, n, n)).astype(np.float32))
    kx = np.fft.rfftfreq(n) * _NOISE_RES * scale_um
    ky = np.fft.fftfreq(n) * _NOISE_RES * scale_um
    kt = np.fft.fftfreq(t) * 5.0
    k2 = kx[None, None, :] ** 2 + ky[None, :, None] ** 2
    f *= (k2 ** (0.5 * power)) * np.exp(-3.2 * k2 - 1.6 * kt[:, None, None] ** 2)
    v = np.fft.irfftn(f, s=(t, n, n), axes=(0, 1, 2)).astype(np.float32)
    return v / float(v.std())


def _noise(name: str) -> np.ndarray:
    if name not in _NOISE:
        rng = np.random.default_rng(90210)
        edge = _band_noise(rng, 2.6) + 0.55 * _band_noise(rng, 1.15)
        _NOISE["edge"] = (edge / edge.std()).astype(np.float32)
        grain = _band_noise(rng, 0.75) + 0.6 * _band_noise(rng, 1.7)
        _NOISE["grain"] = (grain / grain.std()).astype(np.float32)
    return _NOISE[name]


_RND = np.random.default_rng(4711).random(8192)


# ── Cells ────────────────────────────────────────────────────────────────────

@njit(cache=True, nogil=True, inline="always")
def _step01(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True, fastmath=True)
def _spot(out, layer, own, me, i0, x, y, r, amp, ox, oy):
    """Soft additive disc, only on pixels owned by cell ``me``."""
    h, w = own.shape
    x0, x1 = max(int(x - r), 0), min(int(x + r) + 2, w)
    y0, y1 = max(int(y - r), 0), min(int(y + r) + 2, h)
    ir2 = 1.0 / (r * r)
    for j in range(y0, y1):
        dy2 = (j - y) ** 2
        for i in range(x0, x1):
            q = (dy2 + (i - x) ** 2) * ir2
            if q < 1.0 and own[j, i] == me:
                out[layer, j, i] += amp * (1.0 - q) * (1.0 - q)


@njit(cache=True, nogil=True, fastmath=True)
def _scale_disc(out, own, me, x, y, r, soft, f_seen, f_scat, f_fluo):
    """Multiply the layers inside a disc (nucleus, vacuole) with a soft edge."""
    h, w = own.shape
    ro = r + soft
    x0, x1 = max(int(x - ro), 0), min(int(x + ro) + 2, w)
    y0, y1 = max(int(y - ro), 0), min(int(y + ro) + 2, h)
    for j in range(y0, y1):
        for i in range(x0, x1):
            if own[j, i] != me:
                continue
            d = np.sqrt((j - y) ** 2 + (i - x) ** 2)
            if d >= ro:
                continue
            a = _step01((ro - d) / (2.0 * soft))
            out[L_SEEN, j, i] *= 1.0 + a * (f_seen - 1.0)
            out[L_OPD, j, i] *= 1.0 + a * (f_seen - 1.0)
            out[L_SCAT, j, i] *= 1.0 + a * (f_scat - 1.0)
            out[L_FLUO, j, i] *= 1.0 + a * (f_fluo - 1.0)


@njit(cache=True, nogil=True, fastmath=True)
def paint_cells(order, B, C, P, track, expr, rnd, edge, grain, t, x0, y0, s, focus, blur_um,
                channel, detail, out, fmax, zmax, own, f, fp):
    """Paint all cells from the substrate upwards.

    ``channel`` 0 = transmitted light, 1 = Lifeact-GFP, 2 = cAMP sensor.
    """
    hh, ww = own.shape
    W = am._W
    nrnd = len(rnd)
    nmax = K + 3 * NP
    kx, ky, kr, kw = np.empty(nmax), np.empty(nmax), np.empty(nmax), np.empty(nmax)
    for oi in range(len(order)):
        i = order[oi]
        rad = C[i, am.C_RAD]
        agg = C[i, am.C_AGG]
        dead = C[i, am.C_DEAD] > 0.5
        dev = C[i, am.C_DEV]
        rid = int(track[i]) * 37
        cz = C[i, am.C_CZ]
        defocus = abs(cz - 0.8 * rad - focus)
        soft = blur_um * defocus                         # blur of this cell in µm
        nk = 0
        for k in range(K):
            gap = 0.0
            if k > 0:
                gap += np.sqrt((B[i, k, 0] - B[i, k - 1, 0]) ** 2 + (B[i, k, 1] - B[i, k - 1, 1]) ** 2)
            if k < K - 1:
                gap += np.sqrt((B[i, k, 0] - B[i, k + 1, 0]) ** 2 + (B[i, k, 1] - B[i, k + 1, 1]) ** 2)
            if 0 < k < K - 1:
                gap *= 0.5
            r = rad * W[k] * _SPREAD * (1.0 + 0.09 * agg)
            if dead:        # shrunken, lumpy corpses; each its own shape
                r *= 0.62 + 0.55 * rnd[(rid + 60 + k) % nrnd]
            kx[nk] = (B[i, k, 0] - x0) * s
            ky[nk] = (B[i, k, 1] - y0) * s
            kr[nk] = r * s
            # beads that sit on top of each other (round cell) count as one
            kw[nk] = min(1.0, 0.26 + gap / (0.72 * r))
            nk += 1
        nbody = nk
        for q in range(NP):
            ps = P[i, q, am.P_S]
            if ps < 0.03:
                continue
            b = int(P[i, q, am.P_BASE])
            # a stretched pod gets a thicker root, so it never falls into beads
            far = np.sqrt((P[i, q, am.P_X] - B[i, b, 0]) ** 2 + (P[i, q, am.P_Y] - B[i, b, 1]) ** 2)
            r = max((1.05 + 0.32 * rad) * (0.35 + 0.65 * ps), 0.24 * far) * _SPREAD
            for m in range(3):
                a = 1.0 - 0.34 * m
                kx[nk] = (B[i, b, 0] + a * (P[i, q, am.P_X] - B[i, b, 0]) - x0) * s
                ky[nk] = (B[i, b, 1] + a * (P[i, q, am.P_Y] - B[i, b, 1]) - y0) * s
                kr[nk] = r * s * (1.0 + 0.13 * m)
                kw[nk] = (0.66 - 0.06 * m) * ps
                nk += 1
        bx0, by0, bx1, by1 = 1e9, 1e9, -1e9, -1e9
        for k in range(nk):
            bx0 = min(bx0, kx[k] - kr[k])
            by0 = min(by0, ky[k] - kr[k])
            bx1 = max(bx1, kx[k] + kr[k])
            by1 = max(by1, ky[k] + kr[k])
        ix0, iy0 = max(int(bx0), 0), max(int(by0), 0)
        ix1, iy1 = min(int(bx1) + 2, ww), min(int(by1) + 2, hh)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        for y in range(iy0, iy1):
            for x in range(ix0, ix1):
                f[y, x] = 0.0
                fp[y, x] = 0.0
        for k in range(nk):
            r2 = 1.0 / (kr[k] * kr[k])
            w = kw[k]
            xa, xb = max(int(kx[k] - kr[k]), 0), min(int(kx[k] + kr[k]) + 2, ww)
            ya, yb = max(int(ky[k] - kr[k]), 0), min(int(ky[k] + kr[k]) + 2, hh)
            pod = k >= nbody
            for y in range(ya, yb):
                dy2 = (y - ky[k]) ** 2 * r2
                if dy2 >= 1.0:
                    continue
                for x in range(xa, xb):
                    q = dy2 + (x - kx[k]) ** 2 * r2
                    if q < 1.0:
                        v = w * (1.0 - q) * (1.0 - q)
                        f[y, x] += v
                        if pod:
                            fp[y, x] += v

        # ── evolving texture, attached to the cell but churning ──
        ph = rnd[rid % nrnd]
        te = ((0.02 if dead else 1.0 + 0.5 * ph) * t + ph * _NOISE_T) % _NOISE_T
        e0 = int(te) % _NOISE_T
        e1, ew = (e0 + 1) % _NOISE_T, te - int(te)
        tg = (t * (1.1 + 0.5 * ph) + 7.0 * ph) % _NOISE_T
        g0 = int(tg) % _NOISE_T
        g1, gw = (g0 + 1) % _NOISE_T, tg - int(tg)
        # cytoplasm streams towards the front while the cell crawls
        flow = 0.35 * t
        nx0 = rnd[(rid + 1) % nrnd] * 256.0 - C[i, am.C_CX] * _NOISE_RES
        ny0 = rnd[(rid + 2) % nrnd] * 256.0 - C[i, am.C_CY] * _NOISE_RES
        px, py = C[i, am.C_PX], C[i, am.C_PY]
        ns = _NOISE_RES / s
        rough = 0.30 if dead else 0.32 - 0.20 * agg
        slope = 1.0 / (0.55 / (rad * s) * 1.0 + 0.30 * soft / rad + 0.03)
        height = 1.75 * rad * (1.12 if dead else 1.0)
        # Elongated, moving cells scatter more light sideways than round ones:
        # this makes the light bands of dark-field aggregation waves.
        long = min(C[i, am.C_LEN] / 9.0, 1.3)
        glint = (0.62 + 0.55 * long) * (0.8 + 0.4 * rnd[(rid + 3) % nrnd])
        sharp = 1.0 / (1.0 + (soft * 2.2) ** 2)
        camp = C[i, am.C_CAMP]
        ex = expr[i]
        slime = max(0.8 * agg, C[i, am.C_SLUG])
        me = i + 1
        for y in range(iy0, iy1):
            nyf = (y * ns + y0 * _NOISE_RES) + ny0
            for x in range(ix0, ix1):
                v = f[y, x]
                if v < 0.16:
                    continue
                nxf = (x * ns + x0 * _NOISE_RES) + nx0
                a, b = int(nyf) & 255, int(nxf) & 255
                e = edge[e0, a, b] * (1.0 - ew) + edge[e1, a, b] * ew
                pod = min(fp[y, x] / v, 1.0)
                v *= 1.0 + rough * (0.7 + 0.9 * pod) * min(max(e, -2.2), 2.2) * 0.55
                cov = _step01((v - _CUT) * slope + 0.5)
                if cov <= 0.0:
                    continue
                q = max(v - _CUT, 0.0)
                th = height * (1.16 * q / (q + 0.17)) * (1.0 - 0.45 * pod)
                old = fmax[y, x]
                over = 0.0
                if old > 0.0:
                    over = _step01((cz - zmax[y, x]) / (1.05 * rad))
                    win = _step01((v - old) / 0.10 + 0.5)
                    cov *= over + (1.0 - over) * win
                    if cov <= 0.0:
                        continue
                a = int(nyf + flow * py) & 255
                b = int(nxf + flow * px) & 255
                gr = grain[g0, a, b] * (1.0 - gw) + grain[g1, a, b] * gw
                body = min(q * 2.2, 1.0)
                if channel == 0:
                    # vesicles scatter; the pseudopod is clear (hyaline)
                    gg = max(gr - 0.25, 0.0)
                    sc = body * (1.0 - 0.88 * pod) * (0.10 + 0.52 * gg * gg * sharp) * glint
                    if dead:
                        sc *= 1.5
                    fl = 0.0
                elif channel == 1:
                    rim = np.exp(-((q - 0.10) / 0.13) ** 2)
                    tail = 0.0
                    ruffle = max(e, 0.0)
                    fl = ex * (
                        0.115 * th * (1.0 + 0.10 * gr * sharp)
                        + (0.26 + 0.50 * pod * (0.6 + 0.5 * ruffle)) * rim * (1.0 - 0.5 * agg)
                        + 0.62 * pod * body * (0.45 + 0.55 * ruffle)
                    )
                    sc = 0.0
                else:
                    fl = ex * th * (0.038 + 0.215 * camp) * (1.0 + 0.10 * gr * sharp)
                    sc = 0.0
                keep = 1.0 - cov
                out[L_SEEN, y, x] = keep * out[L_SEEN, y, x] + cov * (th + 0.42 * over * out[L_SEEN, y, x])
                out[L_OPD, y, x] = keep * out[L_OPD, y, x] + cov * (th + over * out[L_OPD, y, x])
                out[L_SCAT, y, x] = keep * out[L_SCAT, y, x] + cov * (sc + 0.62 * over * out[L_SCAT, y, x])
                out[L_FLUO, y, x] = keep * out[L_FLUO, y, x] + cov * (fl + 0.72 * over * out[L_FLUO, y, x])
                out[L_SLIME, y, x] = keep * out[L_SLIME, y, x] + cov * slime
                if cov > 0.5:
                    fmax[y, x] = v
                    zmax[y, x] = cz
                    own[y, x] = me

        # ── Organelles (positions follow the bent spine and never stand still) ──
        rs = rad * s
        nves = detail
        span = np.sqrt((B[i, 0, 0] - B[i, K - 1, 0]) ** 2 + (B[i, 0, 1] - B[i, K - 1, 1]) ** 2)
        for m in range(nves + 3):
            r1 = rnd[(rid + 11 * m + 5) % nrnd]
            r2_ = rnd[(rid + 11 * m + 6) % nrnd]
            r3 = rnd[(rid + 11 * m + 7) % nrnd]
            r4 = rnd[(rid + 11 * m + 8) % nrnd]
            if m == 0:      # nucleus: behind the middle, slow
                a = 0.56 + 0.10 * (r1 - 0.5) + 0.05 * np.sin(0.31 * t + 6.3 * r2_)
                u = 0.30 * np.sin(0.23 * t + 6.3 * r3) + 0.2 * (r4 - 0.5)
            elif m == 1:    # contractile vacuole: rear half, at the side
                a = 0.80 + 0.12 * np.sin(0.11 * t + 6.3 * r2_)
                u = (0.45 if r3 > 0.5 else -0.45) + 0.12 * np.sin(0.17 * t + 6.3 * r4)
            elif m == 2:    # second bladder / large endosome
                a = 0.36 + 0.14 * np.sin(0.19 * t + 6.3 * r2_)
                u = 0.45 * np.sin(0.13 * t + 6.3 * r4)
            else:           # vesicles, jostling
                a = 0.16 + 0.80 * r2_ + 0.09 * np.sin((0.35 + 0.5 * r1) * t + 6.3 * r4) + 0.05 * np.sin((0.9 + 0.8 * r3) * t + 6.3 * r1)
                u = 1.5 * (r4 - 0.5) + 0.20 * np.sin((0.45 + 0.5 * r4) * t + 6.3 * r1) + 0.10 * np.sin((1.1 + 0.7 * r2_) * t + 6.3 * r3)
            # along the whole body (spine plus the two rounded ends), across it
            # only as far as the cell is wide there
            half = 0.5 * span
            lon = (2.0 * a - 1.0) * (half + 0.62 * rad)
            past = max(abs(lon) - half, 0.0)
            u *= np.sqrt(max(1.0 - (past / rad) ** 2, 0.0))
            sp = min(max(0.5 + 0.5 * lon / (half + 1e-6), 0.0), 1.0) * (K - 1)
            k = min(int(sp), K - 2)
            w = sp - k
            tx, ty = B[i, k, 0] - B[i, k + 1, 0] + 0.8 * px, B[i, k, 1] - B[i, k + 1, 1] + 0.8 * py
            tn = np.sqrt(tx * tx + ty * ty) + 1e-9
            past = -past if lon > 0.0 else past
            bx = B[i, k, 0] * (1 - w) + B[i, k + 1, 0] * w + tx / tn * past
            by = B[i, k, 1] * (1 - w) + B[i, k + 1, 1] * w + ty / tn * past
            x = (bx - ty / tn * u * rad - x0) * s
            y = (by + tx / tn * u * rad - y0) * s
            if x < -3 * rs or y < -3 * rs or x > ww + 3 * rs or y > hh + 3 * rs:
                continue
            sf = soft * s
            fade = 1.0 / (1.0 + (soft / 0.9) ** 2)
            if m == 0:
                r = (1.45 + 0.35 * r1) * s
                _scale_disc(out, own, me, x, y, r, 0.22 * s + 0.5 + sf, 1 - 0.14 * fade, 1 - 0.80 * fade, 1 - 0.26 * fade)
                if s >= 1.9 and channel == 0:
                    # nucleoli are flat caps under the nuclear envelope
                    for c in range(2 + int(r2_ * 1.99)):
                        th_ = 6.283 * rnd[(rid + 90 + c) % nrnd] + 0.12 * t * (r3 - 0.5)
                        _spot(out, L_SEEN, own, me, i, x + 0.62 * r * np.cos(th_), y + 0.62 * r * np.sin(th_), 0.62 * s + 0.6 + sf, 0.22 * fade, 0, 0)
                        _spot(out, L_OPD, own, me, i, x + 0.62 * r * np.cos(th_), y + 0.62 * r * np.sin(th_), 0.62 * s + 0.6 + sf, 0.85 * fade, 0, 0)
            elif m == 1 or (m == 2 and r1 < 0.45):
                if dead:
                    continue
                cyc = (t / (13.0 + 11.0 * r1) + r2_ + 0.5 * m) % 1.0
                grow = np.sqrt(min(cyc / 0.80, 1.0)) * (1.0 - _step01((cyc - 0.88) / 0.10))
                r = (1.25 + 0.5 * r3) * grow * (1.0 if m == 1 else 0.7) * s
                if r > 0.35 * s:
                    a = _step01((r / s - 0.35) / 0.35) * fade
                    _scale_disc(out, own, me, x, y, r, 0.16 * s + 0.45 + sf, 1 - 0.62 * a, 1 - 0.9 * a, 1 - 0.55 * a)
            elif m > 2:
                dz = (rnd[(rid + 11 * m + 9) % nrnd] - 0.5) * 1.6 * rad + 0.5 * np.sin(0.7 * t + 6.3 * r2_)
                b = blur_um * abs(dz) + soft
                r = 0.20 + 0.34 * r3 ** 2.5
                re = np.sqrt(r * r + b * b)
                gain = (r / re) ** 2
                if gain < 0.05:
                    continue
                if channel == 0:
                    _spot(out, L_SCAT, own, me, i, x, y, (1.9 * re) * s + 0.5, 1.15 * gain * glint * (0.5 + r1), 0, 0)
                    _spot(out, L_OPD, own, me, i, x, y, (1.9 * re) * s + 0.5, 0.9 * gain, 0, 0)
                    _spot(out, L_SEEN, own, me, i, x, y, (1.9 * re) * s + 0.5, 0.5 * gain, 0, 0)
                elif r3 > 0.45:
                    # vesicles exclude the soluble probe
                    _scale_disc(out, own, me, x, y, 1.1 * re * s, 0.25 * s + 0.4, 1.0, 1.0, 1 - 0.5 * gain)


@njit(cache=True, nogil=True, fastmath=True)
def paint_rods(items, x0, y0, s, blur_um, focus, h_out, s_out):
    """Small things on the agar (bacteria, membrane shreds, grit) as soft capsules.

    ``items``: x, y, angle, length, radius, thickness, scatter, height above agar.
    """
    hh, ww = h_out.shape
    for n in range(items.shape[0]):
        x, y, a, length, r, th, sc, z = items[n]
        b = blur_um * abs(z - focus)
        re = np.sqrt(r * r + b * b)
        g = (r / re) * ((length + r) / (length + re))
        cx, cy = (x - x0) * s, (y - y0) * s
        hl = 0.5 * length * s
        ro = 1.5 * re * s + 0.6
        ext = hl + ro + 1
        if cx < -ext or cy < -ext or cx > ww + ext or cy > hh + ext:
            continue
        ca, sa = np.cos(a), np.sin(a)
        for j in range(max(int(cy - ext), 0), min(int(cy + ext) + 2, hh)):
            for i in range(max(int(cx - ext), 0), min(int(cx + ext) + 2, ww)):
                dx, dy = i - cx, j - cy
                u = dx * ca + dy * sa
                v = -dx * sa + dy * ca
                u = max(abs(u) - hl, 0.0)
                q = (u * u + v * v) / (ro * ro)
                if q < 1.0:
                    k = (1.0 - q) * (1.0 - q) * g
                    h_out[j, i] = max(h_out[j, i], th * k)
                    s_out[j, i] = max(s_out[j, i], sc * k)


@njit(cache=True, nogil=True, fastmath=True)
def blend_coat(H, S, coat, bulk, mist):
    for y in range(H.shape[0]):
        for x in range(H.shape[1]):
            k = min(coat[y, x], 1.0)
            if k > 0.004:
                H[y, x] += 0.72 * k * (1.15 * bulk[y, x] - H[y, x])
                S[y, x] += 0.55 * k * (1.10 * mist[y, x] - S[y, x])


@njit(cache=True, nogil=True, fastmath=True)
def shade_darkfield(H, S, inv_px, lx, ly, out):
    """Light bent into the objective by slopes (|grad H|), granules and bulk.

    The condenser is never perfectly centred, so slopes facing one side are a
    little brighter (``lx, ly``).
    """
    h, w = H.shape
    for y in range(h):
        yu, yd = max(y - 1, 0), min(y + 1, h - 1)
        for x in range(w):
            xl, xr = max(x - 1, 0), min(x + 1, w - 1)
            gx = (H[y, xr] - H[y, xl]) * inv_px
            gy = (H[yd, x] - H[yu, x]) * inv_px
            g = np.sqrt(gx * gx + gy * gy)
            side = 1.0 + (gx * lx + gy * ly) / (g + 0.4)
            out[y, x] = 0.30 * g * side / (1.0 + 0.16 * g) + S[y, x] + 0.030 * H[y, x]


# ── Renderer ─────────────────────────────────────────────────────────────────

class DictyosteliumRenderer:
    """Draws the current field of view for one sample."""

    DF_BG = 41.0
    GFP_BG = 5.0
    CAMP_BG = 6.0

    # lateral blur (µm) per µm of defocus: grows with the numerical aperture
    _NA_BLUR = {10: 0.05, 20: 0.09, 40: 0.15, 100: 0.26}

    def __init__(self, seed: int, world: int):
        self.world = int(world)
        self.reset(seed)

    def reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed + 5150)
        self._make_agar(rng)
        self._make_litter(rng)
        self._make_dust(rng)
        self._hot: dict = {}
        self._buf: dict[int, tuple] = {}
        self._hot_seed = seed
        a = rng.uniform(0, 2 * np.pi)
        self._lamp = 0.26 * np.cos(a), 0.26 * np.sin(a)

    # ── Things that lie in the dish ──────────────────────────────────────────

    def _make_agar(self, rng) -> None:
        """Weak relief and haze of the agar surface (moves with the sample)."""
        n = 512
        w = rng.standard_normal((n, n)).astype(np.float32)
        wrap = np.pad(w, 64, mode="wrap")
        tex = np.zeros((n, n), np.float32)
        for sig, a in ((0.8, 0.35), (2.2, 0.45), (7.0, 0.7), (24.0, 1.0)):
            b = cv2.GaussianBlur(wrap, (0, 0), sig)[64:-64, 64:-64]
            tex += a * b / float(b.std())
        self._agar = tex / float(tex.std())
        # fine tile for high magnification, 0.125 µm per pixel
        fine = np.pad(rng.standard_normal((n, n)).astype(np.float32), 32, mode="wrap")
        b = cv2.GaussianBlur(fine, (0, 0), 2.0) - cv2.GaussianBlur(fine, (0, 0), 6.0)
        b = b[32:-32, 32:-32]
        self._agar_fine = b / float(b.std())

    def _make_litter(self, rng) -> None:
        """Leftover food bacteria, cell shreds and grit: ``x y ang len r thick scat z``."""
        W, rows = self.world, []
        area = (W / 512.0) ** 2
        # remains of the bacterial lawn, in loose drifts
        for _ in range(int(rng.integers(5, 9) * area)):
            cx, cy = rng.uniform(0, W, 2)
            m = int(rng.integers(5, 34))
            spread = rng.uniform(4, 17)
            ang = rng.uniform(0, np.pi)
            e = rng.uniform(0.35, 1.0)
            u, v = rng.normal(0, spread, m), rng.normal(0, spread * e, m)
            x = cx + u * np.cos(ang) - v * np.sin(ang)
            y = cy + u * np.sin(ang) + v * np.cos(ang)
            for a, b in zip(x, y):
                rows.append((a, b, rng.uniform(0, np.pi), rng.uniform(0.9, 2.3), rng.uniform(0.38, 0.5),
                             rng.uniform(0.35, 0.6), rng.uniform(0.35, 0.8), 0.5))
        for _ in range(int(150 * area)):  # single bacteria and specks, most of them tiny
            big = rng.random() ** 3
            rows.append((*rng.uniform(0, W, 2), rng.uniform(0, np.pi), 2.2 * big * rng.random(),
                         0.18 + 0.45 * big, 0.12 + 0.45 * big, 0.12 + 0.9 * big, rng.uniform(0.0, 0.8)))
        for _ in range(int(5 * area)):    # crumbs of agar and salt
            cx, cy = rng.uniform(0, W, 2)
            r = rng.uniform(0.8, 2.2)
            for _ in range(int(rng.integers(3, 7))):
                rows.append((cx + rng.normal(0, 0.7 * r), cy + rng.normal(0, 0.7 * r), rng.uniform(0, np.pi),
                             rng.uniform(0.2, 1.0) * r, rng.uniform(0.3, 0.7) * r, rng.uniform(0.5, 1.6),
                             rng.uniform(0.1, 0.6), rng.uniform(0.5, 3.0)))
        for _ in range(int(9 * area)):    # shreds of lysed cells
            cx, cy = rng.uniform(0, W, 2)
            for _ in range(int(rng.integers(3, 9))):
                rows.append((cx + rng.normal(0, 1.7), cy + rng.normal(0, 1.7), rng.uniform(0, np.pi),
                             rng.uniform(0.3, 3.0), rng.uniform(0.3, 1.1), rng.uniform(0.2, 0.7),
                             rng.uniform(0.1, 0.6), rng.uniform(0.2, 2.0)))
        for _ in range(int(3 * area)):    # fibres
            x, y = rng.uniform(0, W, 2)
            a, bend = rng.uniform(0, 2 * np.pi), rng.normal(0, 0.10)
            for _ in range(int(rng.integers(7, 20))):
                a += bend + rng.normal(0, 0.09)
                x, y = x + 2.6 * np.cos(a), y + 2.6 * np.sin(a)
                rows.append((x, y, a, 3.0, 0.34, 0.32, 0.22, rng.uniform(1.0, 1.4)))
        self._litter = np.asarray(rows, dtype=np.float64)
        # specks floating in the thin liquid film: diffuse slowly, mostly out of focus
        m = int(13 * area)
        self._floaters = np.column_stack([
            rng.uniform(0, W, m), rng.uniform(0, W, m), rng.uniform(0.25, 0.7, m),
            rng.uniform(3.0, 26.0, m), rng.uniform(0.6, 1.8, m)])
        self._float_ph = rng.uniform(0, 2 * np.pi, (m, 6))

    def _make_dust(self, rng) -> None:
        """Dirt on camera window and lenses: fixed to the image, not to the sample."""
        n = 512
        d = np.zeros((n, n), np.float32)
        for _ in range(int(rng.integers(5, 9))):
            x, y = rng.uniform(20, n - 20, 2)
            r = rng.uniform(3.0, 15.0)
            one = np.zeros((n, n), np.float32)
            pts = np.array([[x + r * q * np.cos(a), y + r * q * np.sin(a)] for a, q in
                            zip(np.sort(rng.uniform(0, 2 * np.pi, 9)), rng.uniform(0.75, 1.15, 9))])
            cv2.fillPoly(one, [np.round(pts * 16).astype(np.int32)], 1.0, cv2.LINE_AA, 4)
            one = cv2.GaussianBlur(one, (0, 0), 1.0 + 0.32 * r)
            d += one / max(float(one.max()), 1e-6) * rng.uniform(0.3, 1.0)
        self._dust = d

    def get_hot_pixels(self, shape):
        key = tuple(shape)
        if key not in self._hot:
            r = np.random.default_rng(self._hot_seed + 99)
            m = max(3, int(shape[0] * shape[1] * 1.2e-5))
            self._hot[key] = (r.integers(0, shape[0] * shape[1], m), r.uniform(8.0, 40.0, m).astype(np.float32))
        return self._hot[key]

    # ── Physical maps ────────────────────────────────────────────────────────

    def _buffers(self, n: int):
        if n not in self._buf:
            self._buf[n] = (np.zeros((5, n, n), np.float32), np.zeros((n, n), np.float32),
                            np.zeros((n, n), np.float32), np.zeros((n, n), np.int32),
                            np.zeros((n, n), np.float32), np.zeros((n, n), np.float32),
                            np.zeros((n, n), np.float32))
        buf = self._buf[n]
        for a in buf[:4]:
            a[:] = 0
        return buf

    def maps(self, sim, channel: int):
        """Thickness, scatter, fluorophore and owner maps of the field of view."""
        vb = sim._viewport_bounds(clamp=True)
        s_out = vb.scale
        ss = 1.5 if s_out < 1.5 else 1       # low power: cells are few pixels wide
        n = int(vb.out_w * ss)
        s = s_out * ss
        pop = sim.population
        C = pop.C
        x, y = C[:, am.C_CX], C[:, am.C_CY]
        pad = 20.0
        vis = np.flatnonzero((x > vb.x0 - pad) & (x < vb.x1 + pad) & (y > vb.y0 - pad) & (y < vb.y1 + pad))
        order = vis[np.argsort(C[vis, am.C_CZ], kind="stable")]
        out, fmax, zmax, own, f, fp, tmp = self._buffers(n)
        blur = self._NA_BLUR.get(int(sim.current_objectiv), 0.1)
        focus = float(sim.focal_plane - sim.tissue_z)
        expr = sim._expr_gfp if channel == 1 else sim._expr_camp
        detail = {1: 3, 2: 9, 4: 18}.get(int(s_out), 26)
        hairs = None
        if s_out > 1.5:
            hairs = self._filopodia(pop, vis)
        if channel == 0:
            if hairs is not None:
                paint_rods(hairs, vb.x0, vb.y0, s, blur, focus, out[L_OPD], out[L_SCAT])
            paint_rods(self._litter, vb.x0, vb.y0, s, blur, focus, out[L_OPD], out[L_SCAT])
            fl = self._floating(pop.t)
            paint_rods(fl, vb.x0, vb.y0, s, blur, focus, out[L_OPD], out[L_SCAT])
            out[L_SEEN] = out[L_OPD]
        elif channel == 1 and hairs is not None:   # actin bundles
            hairs[:, 5] = 0.55 * np.tile(expr[vis], 4)
            paint_rods(hairs, vb.x0, vb.y0, s, blur, focus, out[L_FLUO], tmp)
        paint_cells(order, pop.B, C, pop.P, pop.track, expr, _RND, _noise("edge"), _noise("grain"),
                    pop.t, vb.x0, vb.y0, s, focus, blur, channel, detail,
                    out, fmax, zmax, own, f, fp)
        return vb, ss, s, out, own, tmp

    @staticmethod
    def _filopodia(pop, vis: np.ndarray) -> np.ndarray:
        """Thin spikes that grow out of the cells and shrink back, two in front, two behind."""
        C, B, t, rows = pop.C[vis], pop.B[vis], pop.t, []
        alone = (1.0 - C[:, am.C_AGG]) * (1.0 - C[:, am.C_CRINGE]) * (C[:, am.C_DEAD] < 0.5)
        ang = np.arctan2(C[:, am.C_PY], C[:, am.C_PX])
        for j in range(4):
            r1, r2, r3 = (_RND[(pop.track[vis] * 37 + 200 + 3 * j + q) % len(_RND)] for q in range(3))
            size = np.sin((0.5 + 0.9 * r1) * t + 6.3 * r2)
            size = alone * np.clip(size, 0.0, 1.0) * (1.2 + 3.2 * r3)
            root = B[:, 0 if j < 2 else K - 1]
            a = ang + (0.0 if j < 2 else np.pi) + 2.2 * (r3 - 0.5) + 0.15 * np.sin(0.9 * t + 6.3 * r1)
            reach = 0.85 * C[:, am.C_RAD] * (1.0 if j < 2 else 0.7) + 0.5 * size
            rows.append(np.column_stack([
                root[:, 0] + reach * np.cos(a), root[:, 1] + reach * np.sin(a), a, size,
                np.full(len(a), 0.16), 0.38 * np.minimum(size, 1.0), 0.06 * np.minimum(size, 1.0),
                np.full(len(a), 0.4)]))
        return np.concatenate(rows)

    def _floating(self, t: float) -> np.ndarray:
        f, p = self._floaters, self._float_ph
        x = f[:, 0] + 5.0 * np.sin(0.11 * t + p[:, 0]) + 2.2 * np.sin(0.43 * t + p[:, 1]) + 0.5 * np.sin(1.7 * t + p[:, 2])
        y = f[:, 1] + 5.0 * np.sin(0.09 * t + p[:, 3]) + 2.2 * np.sin(0.39 * t + p[:, 4]) + 0.5 * np.sin(1.9 * t + p[:, 5])
        z = np.zeros(len(f))
        return np.column_stack([x, y, z, z, f[:, 2], 0.8 * f[:, 4], 1.6 * f[:, 4], f[:, 3]])

    def _agar_view(self, vb, trail: np.ndarray | None) -> np.ndarray:
        """Agar relief in the window, plus slime trails, at output resolution."""
        n = vb.out_w
        M = np.float32([[1 / vb.scale, 0, vb.x0], [0, 1 / vb.scale, vb.y0]])
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        a = cv2.warpAffine(self._agar, M, (n, n), flags=flags, borderMode=cv2.BORDER_WRAP)
        if vb.scale > 1.5:
            q = 8.0 / vb.scale
            F = np.float32([[q, 0, vb.x0 * 8.0], [0, q, vb.y0 * 8.0]])
            w = 0.5 if vb.scale < 3 else 0.8
            a = a + w * cv2.warpAffine(self._agar_fine, F, (n, n), flags=flags, borderMode=cv2.BORDER_WRAP)
        if trail is not None:
            tr = cv2.warpAffine(trail, M, (n, n), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            a = a + 2.6 * tr / (1.0 + 0.5 * tr) * (1.0 + 0.35 * a)
        return a

    # ── Contrast methods ─────────────────────────────────────────────────────

    def darkfield(self, sim) -> np.ndarray:
        vb, ss, s, out, _, tmp = self.maps(sim, 0)
        n = vb.out_w
        H = cv2.GaussianBlur(out[L_SEEN], (0, 0), max(0.55, 0.26 * s), dst=None)
        S = cv2.GaussianBlur(out[L_SCAT], (0, 0), max(0.5, 0.20 * s))
        self._slime_coat(H, S, out, s)
        shade_darkfield(H, S, 0.5 * s, *self._lamp, tmp)
        img = tmp if ss == 1 else cv2.resize(tmp, (n, n), interpolation=cv2.INTER_AREA)
        # light scattered several times in thick piles leaves as a soft glow
        glow = fast_blur(cv2.resize(out[L_OPD], (n // 4, n // 4), interpolation=cv2.INTER_AREA), 2.0 + 1.1 * vb.scale)
        glow = cv2.resize(glow, (n, n), interpolation=cv2.INTER_LINEAR)
        bloom = fast_blur(img, 2.2 + 1.6 * vb.scale)
        light = 0.80 * img + 0.20 * bloom + 0.012 * glow + 0.0022 * glow * glow
        agar = self._agar_view(vb, sim.trail_map())
        back = self.DF_BG + 2.4 * agar + 11.0 * self._dust_view(n)
        res = back + 205.0 * (1.0 - np.exp(-1.05 * light))
        return res * self._field(n)

    @staticmethod
    def _slime_coat(H, S, out, s: float) -> None:
        """Mounds and slugs are wrapped in slime: single cells show through faintly."""
        n = H.shape[0]
        if float(out[L_SLIME, ::4, ::4].max()) < 0.05:
            return
        q = max(2, int(s))                     # work at ~1 px per µm
        m = n // q
        coat = fast_blur(cv2.resize(out[L_SLIME], (m, m), interpolation=cv2.INTER_AREA), 1.6 * s / q)
        bulk = fast_blur(cv2.resize(out[L_OPD], (m, m), interpolation=cv2.INTER_AREA), 2.6 * s / q)
        mist = fast_blur(cv2.resize(S, (m, m), interpolation=cv2.INTER_AREA), 2.2 * s / q)
        coat, bulk, mist = (cv2.resize(a, (n, n), interpolation=cv2.INTER_LINEAR) for a in (coat, bulk, mist))
        blend_coat(H, S, coat, bulk, mist)

    def _dust_view(self, n: int) -> np.ndarray:
        return self._dust if n == 512 else cv2.resize(self._dust, (n, n))

    def _field(self, n: int) -> np.ndarray:
        """Uneven dark-field illumination: vignette plus a gentle tilt."""
        key = ("field", n)
        if key not in self._hot:
            g = np.linspace(-1, 1, n, dtype=np.float32)
            lx, ly = self._lamp
            self._hot[key] = vignette_map((n, n), strength=0.16) * (1.0 + 0.32 * (lx * g[None, :] + ly * g[:, None]))
        return self._hot[key]

    def transmitted(self, sim):
        """OPD / absorption / scatter fields for the shared condenser optics."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        vb, ss, s, out, _, _ = self.maps(sim, 0)
        n = vb.out_w
        opd, scat = out[L_OPD], out[L_SCAT]
        if ss != 1:
            opd = cv2.resize(opd, (n, n), interpolation=cv2.INTER_AREA)
            scat = cv2.resize(scat, (n, n), interpolation=cv2.INTER_AREA)
        agar = self._agar_view(vb, sim.trail_map())
        opd = 0.115 * opd + 0.012 * agar
        return OpticalPathField(opd=opd.astype(np.float32), absorb=(0.05 * opd).astype(np.float32),
                                scatter=(0.22 * scat).astype(np.float32), scale=vb.scale)

    def fluorescence(self, sim, channel: int) -> np.ndarray:
        """Background-free photon image of GFP (1) or the cAMP sensor (2)."""
        vb, ss, s, out, _, _ = self.maps(sim, channel)
        n = vb.out_w
        F = out[L_FLUO]
        img = cv2.GaussianBlur(F, (0, 0), max(0.6, 0.22 * s))
        if ss != 1:
            img = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
        # widefield: light from above and below the focal plane
        haze = fast_blur(img, 4.0 * vb.scale) * 0.10 + fast_blur(img, 17.0 * vb.scale) * 0.10
        x = 0.92 * img + haze
        gain = 152.0 if channel == 1 else 215.0
        x = gain * x
        return x / (1.0 + np.maximum(x - 120.0, 0.0) / 420.0) * self._field_epi(n)

    def _field_epi(self, n: int) -> np.ndarray:
        key = ("epi", n)
        if key not in self._hot:
            g = np.linspace(-1, 1, n, dtype=np.float32)
            self._hot[key] = np.exp(-0.20 * ((g[None, :] - 0.12) ** 2 + (g[:, None] + 0.08) ** 2))
        return self._hot[key]

    def labels(self, sim) -> np.ndarray:
        """Instance mask of the field of view (0 = background, i + 1 = cell i)."""
        vb, ss, _, _, own, _ = self.maps(sim, 0)
        pick = ((np.arange(vb.out_w) + 0.5) * ss).astype(int)
        return own[np.ix_(pick, pick)]
