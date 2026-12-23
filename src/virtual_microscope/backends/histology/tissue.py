"""Architecture of the virtual colon section: what lies where on the slide, before any cell is drawn.

The mucosa is modelled as a block of tissue in three dimensions. Crypts are test-tube shaped wells that
run from the surface epithelium down to the muscularis mucosae, on an irregular hexagonal lattice, bending
together with their neighbours and sometimes splitting in two (crypt fission). The section is a thin plane
through that block, and its tilt changes slowly along the slide, as in a real specimen that was not embedded
perfectly flat. Round, oval, lengthwise, base-only and tangentially shaved crypts therefore all come from
one and the same geometry; none of them is drawn as a shape.

Below the mucosa follow the muscularis mucosae, the submucosa (wavy collagen, arterioles, venules, lymphatics,
ganglia, fat lobules) and the muscularis propria. In tumours (grade 2-3) an infiltrating gland field replaces the
normal mucosa around the parking position of the stage.

Coordinates are slide micrometres, y pointing down in the image, (0, 0) = where the ``glandular`` slide parks.
``z`` is the height inside the section, about -2 .. +2 um.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .noise import BLOB, rnd, smax, smp, sstep

# ── parameters shared with the kernels (float64 vector P) ────────────────────
(P_SEED, P_GRADE, P_R0, P_SPACE, P_T0, P_EPI, P_GOBLET, P_CELLS, P_FATX, P_FATY, P_FATR, P_FOLX, P_FOLY, P_FOLR,
 P_TUMX, P_TUMY, P_TUMR, P_XL, P_XR, P_HB, P_NUCSC, P_MITO, P_HX, P_HY, P_NOFAT, P_N) = range(26)

TAB_X0, TAB_DX, TAB_N = -4200.0, 6.0, 1401
(T_Y, T_U, T_A, T_V) = range(4)

CHUNK = 128.0       # um, side of one scene chunk
GRID = 2.0          # um, spacing of the field nodes
MARGIN = 24.0       # um, overlap computed around a chunk
NG = int((CHUNK + 2 * MARGIN) / GRID) + 1
BLOCK = 16          # nodes, side of the patches in which the fields are computed; neighbouring chunks share them
VES_REACH = 110.0   # um, a vessel whose centre is farther away has no influence on a node

# field planes; those before F_RAW are plain functions of the position, the others are derived from their slopes
(F_B, F_BZ, F_GX, F_GY, F_H, F_FAT, F_EDGE, F_VD, F_VW, F_VT, F_D, F_FOLL, F_TUM, F_LUM, F_WM, F_VH, F_BASE, F_FOLD,
 F_HM, F_THICK, F_LOOSE, F_CLEFT, F_Q0, F_Q1, F_Q2, F_TANG, F_C2, F_S2, F_VGX, F_VGY, F_N) = range(31)
F_RAW = F_TANG

VES_CAP, VES_VENULE, VES_ARTERIOLE, VES_LYMPH, VES_NERVE = range(5)

MM_HALF = 15.0      # half thickness of the muscularis mucosae, true (perpendicular) measure
SUBMUCOSA = 560.0   # thickness of the submucosa in the section


def build_table(seed: int) -> np.ndarray:
    """Course of the muscularis mucosae along the slide and tilt of the section plane, by x position."""
    rng = np.random.default_rng(seed + 811)
    x = TAB_X0 + TAB_DX * np.arange(TAB_N)

    def wave(lam, amp, k=5):
        out = np.zeros_like(x)
        for _ in range(k):
            out += np.sin(2 * np.pi * x / (lam * rng.uniform(0.7, 1.4)) + rng.uniform(0, 2 * np.pi)) / np.sqrt(k)
        return amp * out

    # only long waves here: every position in the mucosa is measured from this line, so a kink would be
    # carried all the way up to the surface. The small undulations of the muscle are added in compute_block.
    tilt = 0.64 + 0.38 * np.cos(np.pi * (x + 330 + rng.uniform(-70, 70)) / 950.0)
    ymm = 300.0 + wave(1900, 55, 3)
    ymm -= np.interp(0.0, x, ymm) - 300.0
    dy = np.gradient(ymm, TAB_DX)
    u = np.cumsum(np.sqrt(1 + dy**2)) * TAB_DX
    v0 = 0.22 * u + wave(1600, 60, 3) + rng.uniform(0, 5000)
    return np.stack([ymm, u + rng.uniform(0, 5000), tilt, v0]).astype(np.float64)


@njit(cache=True, nogil=True, fastmath=True)
def frame(x, y, tab):
    """Position relative to the muscularis mucosae.

    Returns (h, u, v0, tilt, tx, ty): height above its centre line, arc length along it, lateral offset of the section
    plane, tilt of the plane and the unit tangent of the layer.
    """
    xc = x
    ym = 0.0
    sl = 0.0
    h = 0.0
    for _ in range(3):
        t = (xc - TAB_X0) / TAB_DX
        t = 1.0 if t < 1.0 else (TAB_N - 3.0 if t > TAB_N - 3.0 else t)
        i = int(t)
        f = t - i
        ym = tab[T_Y, i] * (1 - f) + tab[T_Y, i + 1] * f
        sl = ((tab[T_Y, i + 1] - tab[T_Y, i - 1]) * (1 - f) + (tab[T_Y, i + 2] - tab[T_Y, i]) * f) / (2 * TAB_DX)
        nrm = 1.0 / np.sqrt(1 + sl * sl)
        h = (ym - y + sl * (x - xc)) * nrm
        # the foot point is damped so that the folds stay single valued far from the layer
        hh = h if abs(h) < 300.0 else 300.0 * (1 if h > 0 else -1)
        xc = x - hh * sl * nrm
    u = tab[T_U, i] * (1 - f) + tab[T_U, i + 1] * f
    a = tab[T_A, i] * (1 - f) + tab[T_A, i + 1] * f
    v = tab[T_V, i] * (1 - f) + tab[T_V, i + 1] * f
    return h, u, v, a, nrm, sl * nrm


_NEAR_FIRST = (0, 1, -1, 2)


@njit(cache=True, nogil=True, fastmath=True)
def crypt_field(u, v, d, P, tex):
    """Signed distance (um, positive outside) to the basement membrane of the nearest crypt, in tissue space.

    u, v: position in the plane of the mucosa; d: height above the muscularis mucosae.
    Also returns the height above the crypt's own base and a random number that belongs to the crypt.
    """
    seed = int(P[P_SEED])
    S = P[P_SPACE]
    R0 = P[P_R0]
    g = P[P_GRADE]
    f1 = 16.0 / 190.0
    # neighbouring crypts lean and bend together
    uu = u + 10.0 * smp(tex, BLOB, v * f1 + 11.3, d * f1) + 3.5 * smp(tex, BLOB, d * 0.21, v * 0.13 + 77.0)
    vv = v + 10.0 * smp(tex, BLOB, d * f1 + 200.7, u * f1) + 3.5 * smp(tex, BLOB, u * 0.13 + 31.0, d * 0.21)
    rs = S * 0.866
    j0 = int(np.floor(vv / rs))
    best = 1e9
    second = 1e9
    bh = 0.5
    bbase = 0.0
    jit = 0.17 + 0.06 * g
    lean = 3.0 + 3.0 * g
    # a crypt this much nearer than its axis is as near as it can get (widest calibre, splitting, longest oval)
    slim = 1.0 / (1.16 + 0.10 * g)
    wide = 1.22 * R0 + 2.0
    split = 0.12 + 0.16 * g
    # the lattice cell around the point first, so that most of the others can be ruled out at a glance
    for jo in _NEAR_FIRST:
        j = j0 + jo
        i0 = int(np.floor(uu / S - 0.5 * (j & 1)))
        for io in _NEAR_FIRST:
            i = i0 + io
            r1 = rnd(i, j, seed + 1)
            if rnd(i, j, seed + 9) < 0.025:
                continue
            r2 = rnd(i, j, seed + 2)
            du = uu - (i + 0.5 * (j & 1) + jit * (2 * r1 - 1)) * S
            dv = vv - (j + jit * (2 * r2 - 1)) * rs
            r6 = rnd(i, j, seed + 6)
            # only the two nearest crypts matter
            if (np.sqrt(du * du + dv * dv) - 1.42 * lean) * slim - wide * (1.62 if r6 < split else 1.0) > second:
                continue
            r3 = rnd(i, j, seed + 3)
            r4 = rnd(i, j, seed + 4)
            r5 = rnd(i, j, seed + 5)
            du -= lean * np.sin(d / 61.0 + 6.28 * r3)
            dv -= lean * np.sin(d / 73.0 + 6.28 * r4)
            if du * du + dv * dv > (1.7 * S) ** 2:
                continue
            base = 6.0 + 20.0 * r3 * r3
            # some crypts are slender, others wide, and none is a tube of constant width; at most 1.22 R0, see `wide`
            R = R0 * (0.78 + 0.31 * r4 + 0.08 * np.exp(-((d - base - 28.0) / 34.0) ** 2) + 0.05 * np.sin(d / 37.0 + 6.28 * r5))
            # oval cross-section with its own long axis
            c2 = np.cos(3.14 * r5)
            s2 = np.sin(3.14 * r5)
            p = du * c2 + dv * s2
            q = -du * s2 + dv * c2
            e = 1.0 + (0.16 + 0.10 * g) * r2
            p /= e
            q *= 0.5 + 0.5 * e
            dz = d - (base + R)
            if dz > 0:
                dz = 0.0
            if r6 < split:
                # crypt fission: the base is already two, the neck still one
                hs = base + 90.0 + 130.0 * rnd(i, j, seed + 7)
                o = (hs - d) * 0.30
                o = 0.0 if o < 0 else (0.62 * R if o > 0.62 * R else o)
                R *= 1.0 - 0.17 * o / (0.62 * R)
                da = np.sqrt((p - o) ** 2 + q * q + dz * dz) - R
                db = np.sqrt((p + o) ** 2 + q * q + dz * dz) - R
                sd = -smax(-da, -db, 7.0)
            else:
                sd = np.sqrt(p * p + q * q + dz * dz) - R
            if sd < best:
                second = best
                best = sd
                bh = r1
                bbase = d - base
            elif sd < second:
                second = sd
    # crypts flatten against each other but always keep a thin sheet of lamina propria between them
    gap = 5.0 if g < 1 else 2.5
    sd = smax(best, 0.5 * (best - second) + 0.5 * gap, 7.0)
    sd += (1.5 + 1.3 * g) * smp(tex, BLOB, u * 0.33 + d * 0.21, v * 0.33 - d * 0.27) + (0.55 + 0.4 * g) * smp(tex, BLOB, u * 0.9 - d * 0.6, v * 0.9 + d * 0.5)
    return sd, bbase, bh


@njit(cache=True, nogil=True, fastmath=True)
def tumour_field(x, y, z, P, tex):
    """Signed distance (positive inside epithelium) of infiltrating malignant glands; also the lumen distance and a hash."""
    seed = int(P[P_SEED]) + 5000
    g3 = P[P_GRADE] >= 2.5
    S = 98.0 if g3 else 128.0
    xs = x + z * 0.35
    ys = y - z * 0.25
    wx = 17 * smp(tex, BLOB, xs * 0.13, ys * 0.13) + 4.0 * smp(tex, BLOB, xs * 0.36 + 40, ys * 0.36)
    wy = 17 * smp(tex, BLOB, xs * 0.13 + 90, ys * 0.13 + 50) + 4.0 * smp(tex, BLOB, xs * 0.36, ys * 0.36 + 140)
    px = xs + wx
    py = ys + wy
    i0 = int(np.floor(px / S))
    j0 = int(np.floor(py / S))
    b = -1e3
    bm = -1e3
    hsh = 0.0
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            r1 = rnd(i, j, seed + 1)
            r2 = rnd(i, j, seed + 2)
            r3 = rnd(i, j, seed + 3)
            r4 = rnd(i, j, seed + 4)
            if r4 < (0.10 if g3 else 0.07):
                continue
            ax = (i + 0.5 + 0.72 * (r1 - 0.5)) * S
            ay = (j + 0.5 + 0.72 * (r2 - 0.5)) * S
            R = (15.0 + 44.0 * r3) if g3 else (34.0 + 34.0 * r3 * r3)
            L = 46.0 * rnd(i, j, seed + 5)
            t = 6.283 * rnd(i, j, seed + 6)
            c = np.cos(t)
            s = np.sin(t)
            p = (px - ax) * c + (py - ay) * s
            q = -(px - ax) * s + (py - ay) * c
            p = p - L if p > L else (p + L if p < -L else 0.0)
            q += 7.0 * np.sin(p * 0.045)
            bi = R - np.sqrt(p * p + q * q)
            if bi > bm:
                bm = bi
                hsh = r1
            b = smax(b, bi, 15.0)
    b += 1.5 * smp(tex, BLOB, xs * 0.6, ys * 0.6 + 17)
    H = (33.0 if not g3 else 46.0) * (0.8 + 0.5 * hsh)
    lum = b - H
    # cribriform growth: round extra lumina punched into thick epithelium
    if hsh > (0.45 if not g3 else 0.62):
        C = 33.0
        ci = int(np.floor(xs / C))
        cj = int(np.floor(ys / C))
        for j in range(cj - 1, cj + 2):
            for i in range(ci - 1, ci + 2):
                r1 = rnd(i, j, seed + 11)
                r2 = rnd(i, j, seed + 12)
                rr = 4.0 + 9.0 * rnd(i, j, seed + 13)
                if rnd(i, j, seed + 14) < 0.25:
                    continue
                dx = xs + 0.25 * wx - (i + 0.2 + 0.6 * r1) * C
                dy = ys + 0.25 * wy - (j + 0.2 + 0.6 * r2) * C
                e = 0.75 + 0.5 * r2
                dl = rr - np.sqrt(dx * dx * e + dy * dy / e)
                m = b - 13.0
                dl = dl if dl < m else m
                lum = smax(lum, dl, 5.0)
    return b, lum, hsh


@njit(cache=True, nogil=True, fastmath=True)
def epithelium(x, y, z, P, tab, tex):
    """Distance from the basement membrane, positive into the epithelium and on through the lumen.

    Returns (b, lumen distance, h, true height d, height above own crypt base, tumour weight, hash, layer tangent, tilt).
    """
    h, u, v0, a, tx, ty = frame(x, y, tab)
    ca = np.cos(a)
    sa = np.sin(a)
    d = h * ca - z * sa
    v = v0 + h * sa + z * ca
    g = P[P_GRADE]
    f = 16.0 / 130.0
    top = P[P_T0] + 9.0 * smp(tex, BLOB, u * f, v * f) + 1.5 * smp(tex, BLOB, u * 0.4 + 9, v * 0.4)
    if d < -40.0 or d > top + 70.0:
        sd, base, hs = 60.0, d, 0.5          # no crypts below the muscle or out in the bowel lumen
    else:
        sd, base, hs = crypt_field(u, v, d, P, tex)
    # the neck widens where the crypt opens on to the surface
    m = np.exp(-(((d - top) / 17.0) ** 2)) if d < top else 1.0
    b = smax(-sd + 6.0 * m, d - top, 13.0)
    if d < -5.0:
        b = min(b, d + 2.0)
    H = P[P_EPI] * (1.0 + 0.06 * smp(tex, BLOB, u * 0.4, v * 0.4 + d * 0.3))
    lum = b - H
    tum = 0.0
    if g >= 1.5:
        rt = np.sqrt((x - P[P_TUMX]) ** 2 + (1.35 * (y - P[P_TUMY])) ** 2)
        rt = P[P_TUMR] - rt + 60.0 * smp(tex, BLOB, x * 0.05, y * 0.05) + 16.0 * smp(tex, BLOB, x * 0.2, y * 0.2)
        if rt > -40.0:
            tum = sstep(-30.0, 30.0, rt)
            # lumen side of the bowel wall stays open: the tumour ulcerates towards it
            if d < top + 40.0:
                bt, lt, ht = tumour_field(x, y, z, P, tex)
                w = 45.0
                b = max(b - w * tum, bt - w * (1.0 - tum))
                lum = max(lum - w * tum, lt - w * (1.0 - tum))
                if tum > 0.5:
                    hs = ht
                    base = 60.0
    return b, lum, h, d, base, tum, hs, tx, ty, a


@njit(cache=True, nogil=True, fastmath=True)
def edge_distance(x, y, h, P, tex):
    """Distance to the cut or torn margin of the piece of tissue (positive inside)."""
    e = min(x - P[P_XL], P[P_XR] - x)
    e = min(e, h + P[P_HB])
    if e < 400.0:
        e += 55 * smp(tex, BLOB, x * 0.05, y * 0.05) + 9 * smp(tex, BLOB, x * 0.4, y * 0.4) + 2.2 * smp(tex, BLOB, x * 2.0, y * 2.0)
    return e


@njit(cache=True, nogil=True, fastmath=True)
def list_vessels(x0, y0, x1, y1, P, tab, tex, out):
    """Vessels and nerves whose centre lies in the box. Returns their number.

    Columns: x, y, half axes a, b, cos, sin, wall, type, hash.
    """
    seed = int(P[P_SEED]) + 300
    n = 0
    for lay in range(3):
        S = (150.0, 46.0, 420.0)[lay]
        for j in range(int(np.floor(y0 / S)) - 1, int(np.floor(y1 / S)) + 2):
            for i in range(int(np.floor(x0 / S)) - 1, int(np.floor(x1 / S)) + 2):
                r = [rnd(i, j, seed + 20 * lay + k) for k in range(9)]
                x = (i + 0.12 + 0.76 * r[0]) * S
                y = (j + 0.12 + 0.76 * r[1]) * S
                if x < x0 or x > x1 or y < y0 or y > y1 or n >= out.shape[0]:
                    continue
                b, lum, h, d, base, tum, hs, tx, ty, a = epithelium(x, y, 0.0, P, tab, tex)
                if edge_distance(x, y, h, P, tex) < 40.0:
                    continue
                wm = MM_HALF / max(np.cos(a), 0.4)
                sub = h < -wm - 25.0 and h > -SUBMUCOSA + 30.0
                ang = 6.283 * r[2]
                wall = 0.0
                kind = -1
                if lay == 0 and sub and r[3] < 0.86:
                    if r[4] < 0.34:
                        kind = VES_ARTERIOLE
                        ra = 7.0 + 17.0 * r[5] * r[5]
                        rb = ra * (0.55 + 0.4 * r[6])
                        wall = 6.0 + 0.55 * ra
                    elif r[4] < 0.80:
                        kind = VES_VENULE
                        ra = 13.0 + 34.0 * r[5] * r[5]
                        rb = ra * (0.30 + 0.55 * r[6])
                        wall = 2.6
                    else:
                        kind = VES_LYMPH
                        ra = 14.0 + 22.0 * r[5]
                        rb = ra * (0.25 + 0.35 * r[6])
                        wall = 1.3
                elif lay == 1 and h > -wm and r[3] < 0.80:
                    kind = VES_CAP
                    ra = 3.6 + 4.6 * r[5] * r[5]
                    rb = ra * (0.55 + 0.4 * r[6])
                    if tum > 0.5:
                        ra *= 1.0 + 1.6 * r[7] * r[7]
                    wall = 1.0
                    if b > -(rb + 2.5):
                        kind = -1
                elif lay == 2 and sub and r[3] < 0.75:
                    kind = VES_NERVE
                    ra = 19.0 + 14.0 * r[5]
                    rb = ra * (0.5 + 0.25 * r[6])
                    ang = np.arctan2(ty, tx) + 0.5 * (r[2] - 0.5)
                    wall = 2.0
                if kind < 0 or b > -4.0:
                    continue
                out[n, 0] = x
                out[n, 1] = y
                out[n, 2] = ra
                out[n, 3] = rb
                out[n, 4] = np.cos(ang)
                out[n, 5] = np.sin(ang)
                out[n, 6] = wall
                out[n, 7] = kind
                out[n, 8] = r[8]
                n += 1
    return n


@njit(cache=True, nogil=True, fastmath=True)
def fat_field(x, y, h, P, tex):
    """Positive inside fat lobules (um-like units), only in the submucosa and below."""
    r = np.sqrt((x - P[P_FATX]) ** 2 + (1.25 * (y - P[P_FATY])) ** 2)
    f = P[P_FATR] - r + 45 * smp(tex, BLOB, x * 0.07, y * 0.07) + 12 * smp(tex, BLOB, x * 0.25, y * 0.25)
    # stray lobules elsewhere along the submucosa
    g = 95 * smp(tex, BLOB, x * 0.040 + 100, y * 0.055 + 30) - 105.0 + 12 * smp(tex, BLOB, x * 0.25, y * 0.25)
    f = f if f > g else g
    lim = min(-h - 75.0, h + SUBMUCOSA - 45.0)
    if P[P_NOFAT] > 0.0:
        lim = min(lim, np.sqrt((x - P[P_HX]) ** 2 + (y - P[P_HY]) ** 2) - P[P_NOFAT])
    return f if f < lim else lim


@njit(cache=True, nogil=True, fastmath=True)
def fat_warp(x, y, tex):
    """Slow noise that shears the lattice of the adipocytes."""
    return (x + 6.0 * smp(tex, BLOB, x * 0.19, y * 0.19) + 0.8 * smp(tex, BLOB, x * 0.5 + 50, y * 0.5),
            y + 6.0 * smp(tex, BLOB, x * 0.19 + 91, y * 0.19 + 33) + 0.8 * smp(tex, BLOB, x * 0.5, y * 0.5 + 70))


@njit(cache=True, nogil=True, fastmath=True)
def fat_cell(x, y, seed, tex):
    """Adipocytes as a foam: (distance to the membrane, to the third cell, membrane normal, cell centre,
    centre of the neighbour).

    A power diagram on a jittered lattice, sheared by slow noise so that no membrane is a straight line.
    """
    S = 56.0
    xw, yw = fat_warp(x, y, tex)
    i0 = int(np.floor(xw / S))
    j0 = int(np.floor(yw / S))
    d1 = d2 = d3 = 1e9
    x1 = y1 = x2 = y2 = 0.0
    for j in range(j0 - 2, j0 + 3):
        for i in range(i0 - 2, i0 + 3):
            px = (i + 0.5 + 0.8 * (rnd(i, j, seed + 71) - 0.5)) * S
            py = (j + 0.5 + 0.8 * (rnd(i, j, seed + 72) - 0.5)) * S
            d = (xw - px) ** 2 + (yw - py) ** 2 - 900.0 * rnd(i, j, seed + 73)
            if d < d1:
                d3 = d2
                d2, x2, y2 = d1, x1, y1
                d1, x1, y1 = d, px, py
            elif d < d2:
                d3 = d2
                d2, x2, y2 = d, px, py
            elif d < d3:
                d3 = d
    nx = x2 - x1
    ny = y2 - y1
    n = np.sqrt(nx * nx + ny * ny) + 1e-6
    return (d2 - d1) / (2 * n), (d3 - d1) / (2 * n), nx / n, ny / n, x1, y1, x2, y2


@njit(cache=True, nogil=True, fastmath=True)
def in_fat(xc, yc, P, tab, tex):
    """Whether the adipocyte territory with centre (xc, yc) holds a fat cell: lobules end in whole cells."""
    return fat_field(xc, yc, frame(xc, yc, tab)[0], P, tex) > 0.0


@njit(cache=True, nogil=True, fastmath=True)
def fat_shoulder(x, y, fd, f3, tex):
    """Distance to the membrane where a fat cell bulges into the collagen: its corners are rounded off."""
    return -smax(-fd, -f3, 22.0) - 0.6 + 0.5 * smp(tex, BLOB, x * 0.5, y * 0.5)


@njit(cache=True, nogil=True, fastmath=True)
def fat_at(x, y, P, tab, tex):
    """(is this inside an adipocyte, distance to its membrane, distance to the third cell, membrane normal).

    Inside a lobule the cells touch; towards the collagen each one bulges with a round shoulder.
    """
    fd, f3, nx, ny, xc, yc, xn, yn = fat_cell(x, y, int(P[P_SEED]), tex)
    if not in_fat(xc, yc, P, tab, tex):
        return False, 0.0, 0.0, 0.0, 0.0
    if fd < 14.0 and f3 < 32.0 and not in_fat(xn, yn, P, tab, tex):
        fd = fat_shoulder(x, y, fd, f3, tex)
        if fd < 0.0:
            return False, 0.0, 0.0, 0.0, 0.0
    return True, fd, f3, nx, ny


@njit(cache=True, nogil=True, fastmath=True)
def fat_sites(x0, y0, x1, y1, P, tab, tex):
    """Adipocyte lattice of a box, worked out once for all its pixels.

    Returns (table[j, i] = centre x, y, size bonus, 1 if it holds a fat cell; index of the first column; first row).
    """
    S = 56.0
    seed = int(P[P_SEED])
    ia, ja = int(np.floor((x0 - 40.0) / S)) - 2, int(np.floor((y0 - 40.0) / S)) - 2
    ib, jb = int(np.floor((x1 + 40.0) / S)) + 3, int(np.floor((y1 + 40.0) / S)) + 3
    t = np.zeros((jb - ja, ib - ia, 4))
    for j in range(ja, jb):
        for i in range(ia, ib):
            q = t[j - ja, i - ia]
            q[0] = (i + 0.5 + 0.8 * (rnd(i, j, seed + 71) - 0.5)) * S
            q[1] = (j + 0.5 + 0.8 * (rnd(i, j, seed + 72) - 0.5)) * S
            q[2] = 900.0 * rnd(i, j, seed + 73)
            q[3] = 1.0 if in_fat(q[0], q[1], P, tab, tex) else 0.0
    return t, ia, ja


@njit(cache=True, nogil=True, fastmath=True)
def fat_shortlist(x, y, r, t, ia, ja, tex, out):
    """Adipocytes that can be among the three nearest anywhere within ``r`` um of (x, y): fills ``out[n, 4]``.

    Returns their number, 0 if none of them is a fat cell.
    """
    S = 56.0
    xw, yw = fat_warp(x, y, tex)
    r *= 3.0                                 # the warp stretches distances, at most by this much
    i0 = int(np.floor(xw / S)) - ia
    j0 = int(np.floor(yw / S)) - ja
    m, n = t.shape[0], t.shape[1]
    d1 = d2 = d3 = 1e9                       # upper bounds of the three smallest distances
    for j in range(max(0, j0 - 2), min(m, j0 + 3)):
        for i in range(max(0, i0 - 2), min(n, i0 + 3)):
            e = np.sqrt((xw - t[j, i, 0]) ** 2 + (yw - t[j, i, 1]) ** 2)
            d = (e + r) ** 2 - t[j, i, 2]
            if d < d1:
                d1, d2, d3 = d, d1, d2
            elif d < d2:
                d2, d3 = d, d2
            elif d < d3:
                d3 = d
    k = 0
    any_fat = False
    for j in range(max(0, j0 - 2), min(m, j0 + 3)):
        for i in range(max(0, i0 - 2), min(n, i0 + 3)):
            e = np.sqrt((xw - t[j, i, 0]) ** 2 + (yw - t[j, i, 1]) ** 2)
            e = e - r if e > r else 0.0
            if e * e - t[j, i, 2] <= d3:
                out[k, 0], out[k, 1], out[k, 2], out[k, 3] = t[j, i, 0], t[j, i, 1], t[j, i, 2], t[j, i, 3]
                any_fat = any_fat or t[j, i, 3] > 0.0
                k += 1
    return k if any_fat else 0


@njit(cache=True, nogil=True, fastmath=True)
def fat_near(x, y, c, n, tex):
    """The same as :func:`fat_at` without the normal, from the ``n`` cells of :func:`fat_shortlist`."""
    xw, yw = fat_warp(x, y, tex)
    d1 = d2 = d3 = 1e9
    x1 = y1 = x2 = y2 = f1 = f2 = 0.0
    for k in range(n):
        px, py = c[k, 0], c[k, 1]
        d = (xw - px) ** 2 + (yw - py) ** 2 - c[k, 2]
        if d < d1:
            d3 = d2
            d2, x2, y2, f2 = d1, x1, y1, f1
            d1, x1, y1, f1 = d, px, py, c[k, 3]
        elif d < d2:
            d3 = d2
            d2, x2, y2, f2 = d, px, py, c[k, 3]
        elif d < d3:
            d3 = d
    if f1 == 0.0:
        return False, 0.0, 0.0
    e = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) + 1e-6
    fd, f3 = (d2 - d1) / (2 * e), (d3 - d1) / (2 * e)
    if fd < 14.0 and f3 < 32.0 and f2 == 0.0:
        fd = fat_shoulder(x, y, fd, f3, tex)
    return fd >= 0.0, fd, f3


@njit(cache=True, nogil=True, fastmath=True)
def fold_field(x, y, P, tex):
    """Creases made when the ribbon floated on to the glass: positive (um) inside a fold, where the tissue lies double.

    None is laid across the middle of the parking position; panning a field or two finds the first one.
    """
    seed = int(P[P_SEED]) + 900
    S = 620.0
    best = -50.0
    i0 = int(np.floor(x / S))
    j0 = int(np.floor(y / S))
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            if rnd(i, j, seed) > 0.62:
                continue
            cx = (i + rnd(i, j, seed + 1)) * S
            cy = (j + rnd(i, j, seed + 2)) * S
            L = 60.0 + 150.0 * rnd(i, j, seed + 3)
            if (cx - P[P_HX]) ** 2 + (cy - P[P_HY]) ** 2 < (190.0 + L) ** 2:
                continue
            t = 1.57 + 1.5 * (rnd(i, j, seed + 4) - 0.5)       # mostly along the direction of the crypts
            c = np.cos(t)
            s = np.sin(t)
            p = (x - cx) * c + (y - cy) * s
            q = -(x - cx) * s + (y - cy) * c
            if abs(p) > L:
                continue
            q += 0.0011 * (rnd(i, j, seed + 5) - 0.5) * p * p + 7.0 * smp(tex, BLOB, p * 0.15 + 60 * i, 9.0 + 40 * j)
            w = (3.0 + 7.0 * rnd(i, j, seed + 6)) * (1.0 - (p / L) ** 2) * (1.0 + 0.25 * smp(tex, BLOB, p * 0.4, 70.0 * i))
            f = w - abs(q) - 0.4
            best = f if f > best else best
    return best


@njit(cache=True, nogil=True, fastmath=True)
def fold_within(x, y, r, P):
    """False if no fold can come closer than 15 um to the disc of radius r around (x, y)."""
    seed = int(P[P_SEED]) + 900
    S = 620.0
    i0 = int(np.floor(x / S))
    j0 = int(np.floor(y / S))
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            if rnd(i, j, seed) > 0.62:
                continue
            L = 60.0 + 150.0 * rnd(i, j, seed + 3)
            t = 1.57 + 1.5 * (rnd(i, j, seed + 4) - 0.5)
            dx = x - (i + rnd(i, j, seed + 1)) * S
            dy = y - (j + rnd(i, j, seed + 2)) * S
            p = abs(dx * np.cos(t) + dy * np.sin(t)) - L
            q = abs(-dx * np.sin(t) + dy * np.cos(t)) - 65.0       # room for its bends and its width
            if p < r + 15.0 and q < r + 15.0:
                return True
    return False


@njit(cache=True, nogil=True, fastmath=True)
def section_thickness(x, y, P, tex):
    """Relative thickness of the section: slow waves, and the chatter of the vibrating knife here and there."""
    n1 = smp(tex, BLOB, x * 0.042 + 210, y * 0.042)
    a = 1.0 + 0.055 * n1 + 0.030 * smp(tex, BLOB, x * 0.17, y * 0.17 + 120)
    kc, ks = knife_direction(P)
    p = (x - P[P_HX]) * kc + (y - P[P_HY]) * ks
    return a + 0.040 * sstep(0.2, 1.4, n1) * np.sin(p * 0.115 + 1.2 * smp(tex, BLOB, x * 0.03, y * 0.03))


@njit(cache=True, nogil=True, fastmath=True)
def knife_direction(P):
    """Unit vector in which the knife travelled."""
    a = -0.42 + 0.5 * rnd(1, 2, int(P[P_SEED]) + 77)
    return np.cos(a), np.sin(a)


@njit(cache=True, nogil=True, fastmath=True)
def sheet_direction(k, seed):
    """Unit vector of the main direction of collagen sheet k."""
    a = 0.10 + 0.42 * (k - 1) + 0.35 * (rnd(k, 5, seed) - 0.5)
    return np.cos(a), np.sin(a)


@njit(cache=True, nogil=True, fastmath=True)
def compute_block(bx, by, P, tab, tex, ves, nves, F):
    """Raw field planes ``F[F_RAW, BLOCK, BLOCK]`` on the 2 um nodes of block (bx, by).

    ves: all vessels whose centre is within VES_REACH of the block, more do no harm.
    """
    dzz = 2.0
    seed = int(P[P_SEED])
    half = 0.5 * BLOCK * GRID
    folded = fold_within(bx * BLOCK * GRID + half, by * BLOCK * GRID + half, 1.42 * half, P)
    for j in range(BLOCK):
        y = (by * BLOCK + j) * GRID
        for i in range(BLOCK):
            x = (bx * BLOCK + i) * GRID
            b, lum, h, d, base, tum, hs, tx, ty, a = epithelium(x, y, 0.0, P, tab, tex)
            b2 = epithelium(x, y, dzz, P, tab, tex)[0] if b > -8.0 and lum < 8.0 else b
            F[F_B, j, i] = b
            F[F_BZ, j, i] = (b2 - b) / dzz
            F[F_LUM, j, i] = lum
            F[F_H, j, i] = h
            F[F_D, j, i] = d
            F[F_BASE, j, i] = base
            F[F_TUM, j, i] = tum
            F[F_VH, j, i] = hs
            F[F_EDGE, j, i] = edge_distance(x, y, h, P, tex)
            F[F_FAT, j, i] = fat_field(x, y, h, P, tex)
            F[F_FOLD, j, i] = fold_field(x, y, P, tex) if folded else -50.0
            wm = MM_HALF * (1.0 + 0.22 * smp(tex, BLOB, x * 0.12, y * 0.12)) / max(np.cos(a), 0.4)
            F[F_WM, j, i] = wm
            r = np.sqrt((x - P[P_FOLX]) ** 2 + (1.15 * (y - P[P_FOLY])) ** 2)
            F[F_FOLL, j, i] = P[P_FOLR] - r + 14 * smp(tex, BLOB, x * 0.12, y * 0.12)
            # everything that varies over many cells is cheaper here than pixel by pixel
            F[F_HM, j, i] = h + 5.0 * smp(tex, BLOB, x * 0.22, y * 0.22)
            F[F_THICK, j, i] = section_thickness(x, y, P, tex)
            F[F_LOOSE, j, i] = smp(tex, BLOB, x * 0.11 + 55, y * 0.17)
            F[F_CLEFT, j, i] = smp(tex, BLOB, x * 0.16 + 60, y * 0.16 + 13)
            for k in range(3):
                # collagen: coordinate across the wavy, crimped bundles of sheet k
                q = 0.0
                if h < 60.0:
                    c, s = sheet_direction(k, seed)
                    p = x * c + y * s + 60.0 * k
                    q = -x * s + y * c
                    q += 24.0 * smp(tex, BLOB, x * 0.035 + 71 * k, y * 0.035) + 3.6 * smp(tex, BLOB, x * 0.15, y * 0.15 + 37 * k)
                    ph = 1.6 * smp(tex, BLOB, p * 0.13 + 19 * k, q * 0.20)
                    q += (1.5 + 0.7 * smp(tex, BLOB, x * 0.11 + 5, y * 0.11 + 30 * k)) * np.sin(p * 0.21 + ph)
                F[F_Q0 + k, j, i] = q
            # nearest vessel
            vd = 60.0
            vk = -1
            for k in range(nves):
                dx = x - ves[k, 0]
                dy = y - ves[k, 1]
                ra = ves[k, 2]
                if abs(dx) > ra + 60 or abs(dy) > ra + 60:
                    continue
                w = 0.12 * ves[k, 3]
                fw = 6.0 / ves[k, 3]
                dx += w * smp(tex, BLOB, x * fw + 100 * ves[k, 8], y * fw)
                dy += w * smp(tex, BLOB, x * fw, y * fw + 100 * ves[k, 8])
                p = (dx * ves[k, 4] + dy * ves[k, 5]) / ra
                q = (-dx * ves[k, 5] + dy * ves[k, 4]) / ves[k, 3]
                rho = np.sqrt(p * p + q * q) + 1e-6
                gr = np.sqrt((p / ra) ** 2 + (q / ves[k, 3]) ** 2) + 1e-6
                sd = (rho - 1.0) * rho / gr
                sd = sd if sd > -ves[k, 3] else -ves[k, 3]
                if sd - ves[k, 6] < vd - (ves[vk, 6] if vk >= 0 else 0.0):
                    vd = sd
                    vk = k
            F[F_VD, j, i] = vd
            F[F_VT, j, i] = ves[vk, 7] if vk >= 0 else -1.0
            F[F_VW, j, i] = ves[vk, 6] if vk >= 0 else 0.0
            # layer tangent, replaced below where something bends the fibres
            F[F_GX, j, i] = tx
            F[F_GY, j, i] = ty


@njit(cache=True, nogil=True, fastmath=True)
def finish_fields(cx, cy, P, tex, F):
    """Slopes, tangency and fibre directions of chunk (cx, cy), once its raw planes are filled in."""
    X0 = cx * CHUNK - MARGIN
    Y0 = cy * CHUNK - MARGIN
    for j in range(NG):
        jm = j - 1 if j > 0 else 0
        jp = j + 1 if j < NG - 1 else j
        for i in range(NG):
            im = i - 1 if i > 0 else 0
            ip = i + 1 if i < NG - 1 else i
            tx = F[F_GX, j, i]
            ty = F[F_GY, j, i]
            b = F[F_B, j, i]
            gx = (F[F_B, j, ip] - F[F_B, j, im]) / ((ip - im) * GRID)
            gy = (F[F_B, jp, i] - F[F_B, jm, i]) / ((jp - jm) * GRID)
            m = np.sqrt(gx * gx + gy * gy) + 1e-6
            bz = F[F_BZ, j, i]
            F[F_TANG, j, i] = m / np.sqrt(m * m + bz * bz + 1e-6)
            wx = (F[F_VD, j, ip] - F[F_VD, j, im])
            wy = (F[F_VD, jp, i] - F[F_VD, jm, i])
            wn = np.sqrt(wx * wx + wy * wy) + 1e-6
            F[F_VGX, j, i] = wx / wn
            F[F_VGY, j, i] = wy / wn
            # fibre direction as a doubled angle (a fibre has no head or tail)
            h = F[F_H, j, i]
            wm = F[F_WM, j, i]
            x = X0 + i * GRID
            y = Y0 + j * GRID
            if h > wm:
                # lamina propria: strands run along the crypts and wrap around them
                c = ty * ty - tx * tx
                s = -2.0 * tx * ty
                w = np.exp(-max(-b, 0.0) / 11.0)
            else:
                c = tx * tx - ty * ty
                s = 2.0 * tx * ty
                w = np.exp(-max(-b, 0.0) / 11.0) if h > -wm else 0.0
            if F[F_TUM, j, i] > 0.5:
                w = np.exp(-max(-b, 0.0) / 30.0)
            t = 0.55 * smp(tex, BLOB, x * 0.2, y * 0.2) + 0.45 * smp(tex, BLOB, x * 0.55, y * 0.55)
            if (h < wm and h > -wm) or h < -SUBMUCOSA:
                t *= 0.32
            ct = np.cos(2 * t)
            st = np.sin(2 * t)
            c, s = c * ct - s * st, c * st + s * ct
            gx /= m
            gy /= m
            w *= min(1.0, m / 0.4)
            c = c * (1 - w) + w * (gy * gy - gx * gx)
            s = s * (1 - w) - w * 2 * gx * gy
            vw = F[F_VW, j, i]
            q = F[F_VD, j, i] - vw
            if q < 25.0:
                w = 1.0 if q < 0 else np.exp(-q / 7.0)
                vx = F[F_VGX, j, i]
                vy = F[F_VGY, j, i]
                c = c * (1 - w) + w * (vy * vy - vx * vx)
                s = s * (1 - w) - w * 2 * vx * vy
            nrm = np.sqrt(c * c + s * s) + 1e-6
            F[F_C2, j, i] = c / nrm
            F[F_S2, j, i] = s / nrm
            F[F_GX, j, i] = gx
            F[F_GY, j, i] = gy


@njit(cache=True, nogil=True, fastmath=True)
def gland_mask(x0, y0, q, P, tab, tex, out):
    """1 inside glands and surface epithelium including the crypt lumina, 0 in connective tissue and on bare glass."""
    n, m = out.shape
    st = max(1, int(1.0 / q))
    for j in range(0, n, st):
        for i in range(0, m, st):
            x = x0 + (i + 0.5 * st) * q
            y = y0 + (j + 0.5 * st) * q
            r = epithelium(x, y, 0.0, P, tab, tex)
            on = r[0] > 0.0 and edge_distance(x, y, r[2], P, tex) > 0.0
            if on and r[1] > 0.0 and r[5] < 0.5 and r[3] > P[P_T0]:
                on = False                 # the bowel lumen itself is not a gland
            if on:
                out[j:j + st, i:i + st] = 1
