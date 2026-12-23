"""Turns the architecture and the cells of a piece of slide into stain density.

The result of a tile is optical density per stain (hematoxylin, eosin, and an orange-red residual for haemoglobin,
eosinophil granules and pigment) in one or three depth layers. With three layers the user can focus *through* the
section: a nucleus that lies in its upper third is sharp when the lower third is blurred, as at a real 40x.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .cells import (
    FL_APOPTOTIC, FL_LOBE, FL_MALIGNANT, FL_MITOTIC, FL_SQUEEZED, K_ADIPO, K_ENDO, K_EOS, K_EPI, K_FIBRO, K_GANGLION,
    K_LYMPHO, K_MACRO, K_PLASMA, K_SCHWANN, K_SMC, N_A, N_B, N_BEND, N_C, N_CA, N_CB, N_CC, N_CONC, N_CS, N_CX, N_CY,
    N_FLAG, N_H, N_HZ, N_KIND, N_S, N_X, N_Y, N_Z, V_A, V_B, V_C, V_H, V_S, V_X, V_Y, V_Z)
from .noise import BLOB, CLOUD, CLUMP, FIL, GRAIN, angle, rnd, smp, smp_row, sstep, streak
from .tissue import (
    F_B, F_BZ, F_C2, F_CLEFT, F_D, F_EDGE, F_FAT, F_FOLD, F_FOLL, F_GX, F_GY, F_H, F_HM, F_LOOSE, F_LUM, F_N, F_Q0,
    F_Q1, F_Q2, F_S2, F_TANG, F_THICK, F_TUM, F_VD, F_VH, F_VT, F_VW, F_WM, GRID, MARGIN, NG, P_GRADE, P_HX, P_HY,
    P_SEED, SUBMUCOSA, VES_ARTERIOLE, VES_NERVE, VES_VENULE, fat_near, fat_shortlist, fat_sites, knife_direction,
    sheet_direction)

THICK = 4.0         # um, thickness of the section
# field planes that the pixels need between the nodes (F_VT is a type and is never interpolated)
_ALWAYS = np.array([F_B, F_BZ, F_LUM, F_EDGE, F_THICK, F_FOLD, F_TUM])
_STROMA = np.array([F_H, F_HM, F_WM, F_VD, F_VW, F_FOLL, F_FAT, F_C2, F_S2, F_CLEFT])
_COLLAGEN = np.array([F_LOOSE, F_Q0, F_Q1, F_Q2])
_EPITHELIUM = np.array([F_GX, F_GY, F_TANG])
_TUMOUR = np.array([F_D, F_VH])
PATCH = 8           # px, square for which the adipocytes in reach are looked up together
OD_SCALE = 16000.0  # uint16 counts per unit of optical density


@njit(cache=True, nogil=True, fastmath=True)
def _collagen(x, y, q0, q1, q2, C, tex, lod, loose):
    """Interwoven, crimped collagen bundles of the submucosa: eosin density.

    Three sheets of bundles are laid over each other. A bundle hides what is below it, has its own thickness and fine
    fibrils, and is set off from its neighbours by a pale cleft, so the eye can follow single bundles through the weave.
    q0, q1, q2: coordinate across the bundles of each sheet (field planes F_Q0..2); C: their directions.
    loose: 0 .. 1, oedema that lets the bundles shrink and come apart.
    """
    E = 0.015
    for k in range(3):
        p = x * C[k, 0] + y * C[k, 1] + 60.0 * k
        q = q0 if k == 0 else (q1 if k == 1 else q2)
        # bundle profile: stretched noise, its level tells how thick the bundle is here
        n = (0.72 * smp(tex, BLOB, p * 0.110 + 91 * k, q * 1.15) + 0.62 * smp(tex, BLOB, p * 0.07, q * 0.47 + 47 * k)
             + 0.42 * smp(tex, BLOB, p * 0.16 + 33, q * 2.7 + 11 * k))
        t = n - 1.25 * loose * (0.8 + 0.2 * k)
        m = sstep(-0.42, 0.02, t)
        if m > 0.0:
            tone = smp(tex, BLOB, p * 0.05 + 13 * k, q * 0.62 + 200)
            fib = smp(tex, GRAIN, p * 0.30, q * 5.0 + 23 * k)
            fib2 = smp(tex, GRAIN, p * 0.9, q * 14.0 + 23 * k) * lod
            e = 0.30 + 0.075 * tone + 0.045 * fib + 0.035 * fib2 + 0.05 * min(n, 1.2)
            E = E * (1.0 - 0.82 * m) + e * m
        t = (t + 0.34) / 0.16
        if abs(t) < 3.0:
            E *= 1.0 - 0.45 * np.exp(-t * t)
    return E


@njit(cache=True, nogil=True, fastmath=True)
def _splat(O, n, cx, cy, ca, cb, cc, cs, flare, reach, X0, Y0, q, N, f1, f2, ident):
    """Nearest and second nearest elliptical body per pixel (normalised radius), for bodies that press on each other.

    reach: radii up to which a body matters to those who ask, only that part of its box is visited.
    """
    for k in range(n):
        a = O[k, ca]
        if a <= 0.0:
            continue
        b = O[k, cb]
        c = O[k, cc]
        s = O[k, cs]
        x = O[k, cx]
        y = O[k, cy]
        r = 1.35 * max(a, b)
        i0 = max(0, int((x - r - X0) / q))
        i1 = min(N, int((x + r - X0) / q) + 2)
        j0 = max(0, int((y - r - Y0) / q))
        j1 = min(N, int((y + r - Y0) / q) + 2)
        # u^2 + v^2 < r2 along a pixel row is a quadratic in dx
        r2 = (reach * (1.0 + 1.6 * flare)) ** 2
        qa = (c / a) ** 2 + (s / b) ** 2
        qb = c * s * (1.0 / a ** 2 - 1.0 / b ** 2)
        qc = (s / a) ** 2 + (c / b) ** 2
        for j in range(j0, j1):
            dy = Y0 + (j + 0.5) * q - y
            t = (qb * dy) ** 2 - qa * (qc * dy * dy - r2)
            if t <= 0.0:
                continue
            t = np.sqrt(t)
            ia = max(i0, int((x + (-qb * dy - t) / qa - X0) / q) - 1)
            ib = min(i1, int((x + (-qb * dy + t) / qa - X0) / q) + 2)
            for i in range(ia, ib):
                dx = X0 + (i + 0.5) * q - x
                u = (dx * c + dy * s) / a
                v = (-dx * s + dy * c) / b
                v *= 1.0 - flare * u
                d = u * u + v * v
                if d < f1[j, i]:
                    f2[j, i] = f1[j, i]
                    f1[j, i] = d
                    ident[j, i] = k
                elif d < f2[j, i]:
                    f2[j, i] = d
    # squares are enough to find the nearest, the pixels want radii
    for j in range(N):
        for i in range(N):
            f1[j, i] = np.sqrt(f1[j, i])
            f2[j, i] = np.sqrt(f2[j, i])


@njit(cache=True, nogil=True, fastmath=True)
def _between(F, planes, jj, fy, na, nb, ci, cf, row, fr):
    """Interpolate the given field planes for one pixel row: ``fr[plane, i]``.

    jj, fy: node row above and position below it; ci, cf: node left of each pixel and position right of it;
    na, nb: range of nodes in use; row: scratch.
    """
    v = np.float32(fy)
    for k in planes:
        for i in range(na, nb):
            row[i] = F[k, jj, i] + (F[k, jj + 1, i] - F[k, jj, i]) * v
        for i in range(len(ci)):
            a = row[ci[i]]
            fr[k, i] = a + (row[ci[i] + 1] - a) * cf[i]


@njit(cache=True, nogil=True, fastmath=True)
def raster_tile(X0, Y0, q, N, nl, cx0, cy0, F, P, tab, tex, bank, NU, nn, VA, nv, RB, nr, out):
    """Render the N x N tile with corner (X0, Y0) um and pixel size q um into ``out[nl, N, N, 3]`` (uint16)."""
    seed = int(P[P_SEED])
    g = P[P_GRADE]
    od = np.zeros((nl, N, N, 3), np.float32)
    vf1 = np.full((N, N), 81.0, np.float32)
    vf2 = np.full((N, N), 81.0, np.float32)
    vid = np.full((N, N), -1, np.int32)
    cf1 = np.full((N, N), 81.0, np.float32)
    cf2 = np.full((N, N), 81.0, np.float32)
    cid = np.full((N, N), -1, np.int32)
    ef1 = np.full((N, N), 81.0, np.float32)
    ef2 = np.full((N, N), 81.0, np.float32)
    eid = np.full((N, N), -1, np.int32)
    _splat(VA, nv, V_X, V_Y, V_A, V_B, V_C, V_S, 0.16, 1.6, X0, Y0, q, N, vf1, vf2, vid)
    _splat(NU, nn, N_CX, N_CY, N_CA, N_CB, N_CC, N_CS, 0.0, 1.4, X0, Y0, q, N, cf1, cf2, cid)
    # columnar territory of each epithelial cell: long along the crypt radius, narrow across
    EP = np.zeros((nn, 6), np.float32)
    ne = 0
    for k in range(nn):
        if int(NU[k, N_KIND]) == K_EPI and not (int(NU[k, N_FLAG]) & (FL_LOBE | FL_MITOTIC | FL_APOPTOTIC)):
            c, s = NU[k, N_C], NU[k, N_S]
            if int(NU[k, N_FLAG]) & FL_SQUEEZED:
                c, s = s, -c
            EP[ne, 0] = NU[k, N_X]
            EP[ne, 1] = NU[k, N_Y]
            EP[ne, 2] = 17.0
            EP[ne, 3] = 5.0
            EP[ne, 4] = c
            EP[ne, 5] = s
            ne += 1
    _splat(EP, ne, 0, 1, 2, 3, 4, 5, 0.0, 1.6, X0, Y0, q, N, ef1, ef2, eid)

    # detail finer than the pixel is faded out instead of aliased
    lod1 = sstep(1.2, 3.0, 1.0 / q)          # ~1 um structure
    lod05 = sstep(1.0, 2.4, 0.5 / q)         # ~0.5 um structure
    zk = np.zeros(nl, np.float32)
    for k in range(nl):
        zk[k] = 0.0 if nl == 1 else (k - 1) * THICK / 3.0
    wk = 1.0 / nl
    ox = cx0 - MARGIN
    oy = cy0 - MARGIN
    aa = 0.5 * q + 0.12
    gain = np.zeros((N, N), np.float32)
    kc, ks = knife_direction(P)
    k1 = 150.0 + 90.0 * rnd(3, 2, seed + 77)
    k2 = -330.0 - 200.0 * rnd(4, 2, seed + 77)
    C = np.zeros((3, 2))
    for k in range(3):
        C[k, 0], C[k, 1] = sheet_direction(k, seed)
    # adipocytes in reach of each patch of PATCH x PATCH pixels
    sites, fia, fja = fat_sites(X0, Y0, X0 + N * q, Y0 + N * q, P, tab, tex)
    npt = (N + PATCH - 1) // PATCH
    fats = np.zeros((npt, 25, 4))
    nfat = np.zeros(npt, np.int64)

    # field nodes left of each pixel column
    ci = np.zeros(N, np.int64)
    cf = np.zeros(N, np.float32)
    for i in range(N):
        gx = (X0 + (i + 0.5) * q - ox) / GRID
        ci[i] = int(gx)
        cf[i] = gx - ci[i]
    na = ci[0]
    nb = ci[N - 1] + 2
    row = np.zeros(NG, np.float32)
    fr = np.zeros((F_N, N), np.float32)
    r10 = np.zeros(N, np.float32)
    r5 = np.zeros(N, np.float32)
    rg = np.zeros(N, np.float32)
    rg2 = np.zeros(N, np.float32)
    rcl = np.zeros(N, np.float32)
    xa = X0 + 0.5 * q

    for j in range(N):
        Y = Y0 + (j + 0.5) * q
        if j % PATCH == 0:
            for k in range(npt):
                nfat[k] = fat_shortlist(X0 + (k + 0.5) * PATCH * q, Y0 + (j + 0.5 * PATCH) * q, 0.71 * PATCH * q,
                                        sites, fia, fja, tex, fats[k])
        gy = (Y - oy) / GRID
        jj = int(gy)
        fy = gy - jj
        jn = int(gy + 0.5)
        _between(F, _ALWAYS, jj, fy, na, nb, ci, cf, row, fr)
        if fr[F_B].min() < 6.0:
            _between(F, _STROMA, jj, fy, na, nb, ci, cf, row, fr)
            if min(fr[F_H].min(), fr[F_HM].min()) < 0.0:
                _between(F, _COLLAGEN, jj, fy, na, nb, ci, cf, row, fr)
        if fr[F_B].max() > -6.0 and fr[F_LUM].min() < 6.0:
            _between(F, _EPITHELIUM, jj, fy, na, nb, ci, cf, row, fr)
        if fr[F_TUM].max() > 0.0:
            _between(F, _TUMOUR, jj, fy, na, nb, ci, cf, row, fr)
        smp_row(tex, BLOB, xa * 1.7, q * 1.7, Y * 1.7, r10)
        smp_row(tex, BLOB, xa * 3.4 + 40, q * 3.4, Y * 3.4 + 90, r5)
        smp_row(tex, CLOUD, xa * 0.55, q * 0.55, Y * 0.55, rcl)
        if lod1 > 0.0:
            smp_row(tex, GRAIN, xa * 9.0, q * 9.0, Y * 9.0, rg)
        if lod05 > 0.0:
            smp_row(tex, GRAIN, xa * 22.0 + 100, q * 22.0, Y * 22.0, rg2)
        for i in range(N):
            edge = fr[F_EDGE, i]
            if edge < -2.0:
                continue
            X = X0 + (i + 0.5) * q
            tiss = sstep(-0.8, 0.8, edge)
            # ── what the technician left behind: thickness, knife scores, folds ──
            a = fr[F_THICK, i]
            t = -(X - P[P_HX]) * ks + (Y - P[P_HY]) * kc
            for kk in range(2):
                d = t - (k1 if kk == 0 else k2)
                if abs(d) < 16.0:
                    p = (X - P[P_HX]) * kc + (Y - P[P_HY]) * ks
                    d -= 1.5 * smp(tex, BLOB, p * 0.03, 5.0 + 90 * kk)
                    on = sstep(-0.5, 0.9, smp(tex, BLOB, p * 0.12, 33.0 + 60 * kk))
                    a *= 1.0 - 0.62 * on * np.exp(-(d / 0.75) ** 2)
                    a *= 1.0 + 0.16 * on * np.exp(-((d - 1.7) / 1.0) ** 2)
            fo = fr[F_FOLD, i]
            if fo > -3.0:
                a *= 1.0 + sstep(-aa, aa, fo) * (0.85 + 0.35 * sstep(2.5, 3.5, fo) + 0.12 * smp(tex, BLOB, X * 0.9, Y * 0.9)) - 0.25 * np.exp(-((fo + 1.2) / 0.8) ** 2)
            # dye collects along the margins of the tissue
            if edge < 110.0:
                a *= 1.0 + 0.22 * np.exp(-max(edge, 0.0) / 14.0)
            gain[j, i] = a
            m10 = r10[i]
            m5 = r5[i]
            cl = rcl[i]
            b = fr[F_B, i] + 0.40 * m10 + 0.18 * m5
            lum = fr[F_LUM, i] + 0.50 * m10 + 0.12 * m5
            tum = fr[F_TUM, i]
            fine = 0.5 * lod1 * rg[i] + 0.3 * lod05 * rg2[i]

            H = E = R = 0.0       # stroma side
            He = Ee = 0.0    # epithelium
            Hl = El = 0.0    # lumen
            # ── stroma ─────────────────────────────────────────────────
            if b < 3.0:
                h = fr[F_H, i]
                wm = fr[F_WM, i]
                vd = fr[F_VD, i]
                vw = fr[F_VW, i]
                vt = F[F_VT, jn, ci[i] + (1 if cf[i] >= 0.5 else 0)]
                # nothing uses the fibre direction in plain collagen
                th = 0.5 * angle(fr[F_S2, i], fr[F_C2, i]) if h > -80.0 or h < -SUBMUCOSA or vt >= 0 or tum > 0.4 else 0.0
                adip = False
                k = i // PATCH
                if nfat[k] > 0 and fr[F_FAT, i] > -75.0:
                    adip, fd, f3 = fat_near(X, Y, fats[k], nfat[k], tex)
                foll = fr[F_FOLL, i]
                hm = fr[F_HM, i]
                body = 1.0
                if adip:
                    # adipocytes: the lipid was dissolved away, only the membranes and slips of cytoplasm remain
                    # membranes thicken into small triangles where three cells meet
                    t = 0.38 + 0.07 * m10 + 1.5 * np.exp(-max(f3, 0.0) / 1.7)
                    m = 1.0 - sstep(t - 0.3 - aa, t + 0.3 + aa, fd)
                    E = 0.44 * m + 0.010
                    H = 0.09 * m
                    body = 0.0
                elif h < -SUBMUCOSA or (abs(hm) < wm and tum < 0.6):
                    # smooth muscle: long cells side by side with thin clefts between bundles
                    cross = h < -SUBMUCOSA and h > -SUBMUCOSA - 330.0
                    if cross:
                        s1 = 0.55 * smp(tex, BLOB, X * 3.1, Y * 3.1)
                        s3 = smp(tex, FIL, X * 0.9, Y * 0.9)
                        cleft = 0.8 * sstep(1.2, 2.6, s3 + 0.5 * smp(tex, BLOB, X * 0.3, Y * 0.3))
                    else:
                        s1 = 0.7 * streak(bank, X * 4.1, Y * 4.1, th) + 0.45 * lod1 * streak(bank, X * 11.3, Y * 11.3, th)
                        s3 = streak(bank, X * 1.17 + 60, Y * 1.17, th)
                        cleft = sstep(1.25, 2.3, s3 + 0.35 * cl)
                    E = 0.47 + 0.09 * s1 + 0.05 * cl + 0.03 * fine
                    H = 0.12 + 0.04 * s1 + 0.02 * cl
                    E *= 1.0 - 0.78 * cleft
                    H *= 1.0 - 0.7 * cleft
                    # the muscle frays into the neighbouring stroma
                    body = sstep(0.0, 6.0, wm - abs(hm)) if h > -SUBMUCOSA else sstep(0.0, 12.0, -SUBMUCOSA - h)
                if body < 1.0 and not adip:
                    if hm < 0.0 and tum < 0.5:
                        E2 = _collagen(X, Y, fr[F_Q0, i], fr[F_Q1, i], fr[F_Q2, i], C, tex, lod1, sstep(-0.4, 2.0, fr[F_LOOSE, i] + 0.4 * cl))
                        H2 = 0.07 * E2
                    else:
                        E2 = 0.24
                        H2 = 0.05
                    E = E * body + E2 * (1 - body)
                    H = H * body + H2 * (1 - body)
                elif not adip and body >= 1.0 and not (h < -SUBMUCOSA or (abs(hm) < wm and tum < 0.6)):
                    if h < 0.0 and tum < 0.5:
                        E = _collagen(X, Y, fr[F_Q0, i], fr[F_Q1, i], fr[F_Q2, i], C, tex, lod1, sstep(-0.4, 2.0, fr[F_LOOSE, i] + 0.4 * cl))
                        H = 0.07 * E
                    elif tum > 0.5:
                        # desmoplastic stroma: loose, bluish young matrix with pink strands
                        s1 = np.exp(-(streak(bank, X * 2.9, Y * 2.9, th) / 0.42) ** 2) - 0.38 + 0.35 * lod1 * streak(bank, X * 9.7, Y * 9.7, th)
                        s3 = streak(bank, X * 1.31 + 80, Y * 1.31, th)
                        E = 0.26 + 0.17 * s1 + 0.13 * s3 + 0.05 * cl
                        H = 0.085 + 0.035 * s1 - 0.02 * cl
                        o = sstep(0.55, 1.6, -s3 - 0.45 * cl)
                        E *= 1.0 - 0.80 * o
                        H *= 1.0 - 0.65 * o
                    else:
                        # lamina propria: a sponge of fine strands around the cells
                        s3 = smp(tex, BLOB, X * 1.05 + 9, Y * 1.05)
                        # single strands show in some places, elsewhere they melt into a felt
                        w = sstep(-0.9, 1.1, smp(tex, BLOB, X * 0.55 + 40, Y * 0.55))
                        s1 = (0.30 + 0.95 * w) * (np.exp(-(streak(bank, X * 3.3, Y * 3.3, th) / 0.42) ** 2) - 0.42)
                        s1 += 0.34 * streak(bank, X * 1.5 + 70, Y * 1.5, th) + 0.14 * lod1 * streak(bank, X * 9.1, Y * 9.1, th)
                        s1 += 0.12 * lod1 * smp(tex, CLOUD, X * 4.1, Y * 4.1 + 23)
                        E = 0.235 + 0.15 * s1 + 0.03 * cl + 0.03 * fine
                        H = 0.060 + 0.03 * s1
                        o = sstep(0.25, 1.35, s3 + 0.35 * cl - 0.55 * s1)
                        E *= 1.0 - 0.86 * o
                        H *= 1.0 - 0.80 * o
                        if foll > -6.0:
                            w = sstep(-6.0, 10.0, foll)
                            E = E * (1 - w) + w * (0.16 + 0.05 * s1)
                            H = H * (1 - w) + w * (0.15 + 0.04 * s1)
                E = max(E, 0.0)
                H = max(H, 0.0)
                # cell bodies in the connective tissue
                k = cid[j, i]
                if k >= 0 and cf1[j, i] < 1.12:
                    kd = int(NU[k, N_KIND])
                    ra = NU[k, N_CB]
                    w = sstep(0.0, 0.9, (1.0 - cf1[j, i]) * ra + 0.5 + 0.30 * m10 + 0.10 * m5) * sstep(-0.1, 0.55, (cf2[j, i] - cf1[j, i]) * ra)
                    if kd == K_PLASMA:
                        # amphophilic cytoplasm with a pale hof beside the nucleus
                        dx = X - (NU[k, N_X] + 0.62 * (NU[k, N_CX] - NU[k, N_X]) * 1.6)
                        dy = Y - (NU[k, N_Y] + 0.62 * (NU[k, N_CY] - NU[k, N_Y]) * 1.6)
                        hof = np.exp(-(dx * dx + dy * dy) / 2.6)
                        mt = smp(tex, CLOUD, X * 5.0, Y * 5.0)
                        ce, ch = 0.29 - 0.09 * hof + 0.05 * fine + 0.02 * mt, 0.44 - 0.25 * hof + 0.04 * fine + 0.03 * mt
                        H = H * (1 - w) + ch * w
                        E = E * (1 - w) + ce * w
                    elif kd == K_EOS:
                        gn = smp(tex, CLUMP, X * 17.0, Y * 17.0) * lod05
                        H = H * (1 - w) + 0.02 * w
                        E = E * (1 - w) + (0.62 + 0.18 * gn) * w
                        R += (0.24 + 0.14 * gn) * w
                    elif kd == K_MACRO:
                        fo = smp(tex, FIL, X * 5.6 + 3 * m5, Y * 5.6)
                        H = H * (1 - w) + (0.070 + 0.018 * fo) * w
                        E = E * (1 - w) + (0.19 + 0.045 * fo) * w
                    elif kd == K_GANGLION:
                        fo = smp(tex, CLUMP, X * 9.0, Y * 9.0) * lod1
                        H = H * (1 - w) + (0.20 + 0.07 * fo) * w
                        E = E * (1 - w) + (0.36 + 0.04 * fo) * w
                    elif kd == K_LYMPHO:
                        H = H * (1 - w) + 0.16 * w
                        E = E * (1 - w) + 0.17 * w
                    else:
                        H = H * (1 - w) + 0.15 * w
                        E = E * (1 - w) + 0.30 * w
                # vessels and nerves
                if vt >= 0 and vd < vw + 3.0:
                    vv = vd + 0.30 * m10
                    if vt == VES_NERVE:
                        w = sstep(1.0, -1.5, vv)
                        s1 = streak(bank, X * 5.3, Y * 5.3, th)
                        if k < 0 or cf1[j, i] > 1.0:
                            E = E * (1 - w) + w * (0.27 + 0.10 * s1)
                            H = H * (1 - w) + w * (0.10 + 0.05 * s1)
                    else:
                        lumen = sstep(aa, -aa, vv)
                        if vt == VES_ARTERIOLE:
                            s1 = streak(bank, X * 4.7, Y * 4.7, th)
                            w = sstep(vw + 1.5, vw - 1.0, vv + 0.4 * m10)
                            E = E * (1 - w) + w * (0.45 + 0.085 * s1)
                            H = H * (1 - w) + w * (0.12 + 0.03 * s1)
                            # wavy internal elastic lamina
                            e = np.exp(-((vv - 1.5 - 0.45 * m10) / 0.45) ** 2)
                            E += 0.22 * e
                        else:
                            e = np.exp(-((vv - 0.55 * vw) / (0.55 * vw + 0.25)) ** 2)
                            E += 0.24 * e * (1.0 - lumen)
                            H += 0.03 * e * (1.0 - lumen)
                        pl = 0.035 if vt != VES_VENULE else 0.075 + 0.03 * cl
                        E = E * (1 - lumen) + pl * lumen
                        H = H * (1 - lumen) + 0.006 * lumen
                        R = R * (1 - lumen)
                # basement membrane and its thin collagen table
                if b > -4.0:
                    e = np.exp(-((b + 0.8) / 0.75) ** 2)
                    E += (0.13 + 0.06 * m10) * e
                # shrinkage opens clefts along the crypts and between strands
                cr = fr[F_CLEFT, i]
                if cr > 0.9:
                    w = sstep(0.9, 1.7, cr) * np.exp(-((b + 2.4) / 1.1) ** 2) * 0.95
                    E *= 1 - w
                    H *= 1 - w
            # ── epithelium ─────────────────────────────────────────────
            if b > -3.0 and lum < 3.0:
                depth = b - lum
                u = b / max(depth, 4.0)
                k = eid[j, i]
                ce = rnd(int(50 * EP[k, 0]), int(50 * EP[k, 1]), seed) - 0.5 if k >= 0 else 0.0
                if g >= 0.5 and (tum > 0.5 or g < 1.5):
                    Ee = 0.34 + 0.06 * u + 0.05 * ce + 0.06 * fine + 0.03 * cl
                    He = 0.25 - 0.05 * u + 0.09 * ce + 0.05 * fine + 0.03 * m10
                else:
                    Ee = 0.27 + 0.10 * u + 0.05 * ce + 0.05 * fine + 0.03 * cl
                    He = 0.20 - 0.05 * u + 0.08 * ce + 0.04 * fine + 0.02 * m10
                # organelles and filaments line up with the long axis of the cell
                gn = np.sqrt(fr[F_GX, i] ** 2 + fr[F_GY, i] ** 2)
                st = streak(bank, X * 3.9, Y * 3.9, angle(fr[F_GY, i], fr[F_GX, i])) * sstep(0.2, 0.8, gn) * fr[F_TANG, i]
                gt = smp(tex, CLOUD, X * 3.3 + 50, Y * 3.3)
                Ee += (0.022 * st + 0.022 * gt) * (0.4 + 0.6 * lod1)
                He += (0.020 * st + 0.024 * gt) * (0.4 + 0.6 * lod1)
                # lateral membranes
                bd = (ef2[j, i] - ef1[j, i]) * 4.6
                if ef1[j, i] < 1.2 and bd < 3.0 * (0.42 + 0.6 * q):
                    e = np.exp(-(bd / (0.42 + 0.6 * q)) ** 2) * sstep(0.10, 0.35, u) * (0.55 + 0.45 * min(1.0, abs(m10)))
                    Ee += 0.12 * e
                    He += 0.07 * e
                # brush border and terminal web along the lumen
                if lum > -4.0:
                    e = np.exp(-((lum + 0.8) / 0.7) ** 2)
                    Ee += 0.13 * e
                    He += 0.06 * e
                # goblet mucin
                k = vid[j, i]
                if k >= 0 and vf1[j, i] < 1.15:
                    ra = VA[k, V_B]
                    w1 = (1.0 - vf1[j, i]) * ra + 0.06 * m5 + 0.30 * m10
                    w2 = (vf2[j, i] - vf1[j, i]) * ra * 0.62 - 0.32
                    w = w1 if w1 < w2 else w2
                    rim = np.exp(-((w + 0.10) / 0.5) ** 2)
                    w = sstep(-0.25 - aa, 0.55 + aa, w) * (0.80 + 0.2 * tiss)
                    tn = VA[k, V_H]
                    o = 97.0 * tn
                    fo = smp(tex, FIL, X * 4.4 + o, Y * 4.4 - o)
                    fo2 = smp(tex, CLOUD, X * 2.6 - o, Y * 2.6 + o)
                    # most are pale, a few packed; the mucin lies unevenly, and its tint runs from grey-blue to lilac
                    fill = 0.060 + 0.20 * tn * tn
                    slow = smp(tex, BLOB, X * 0.85 + o, Y * 0.85 - o)
                    mh = fill * (1.0 + 0.45 * fo * lod1 + 0.40 * fo2 + 0.38 * slow)
                    me = 0.018 + 0.03 * tn + 0.06 * ((tn * 7.3) % 1.0) + 0.022 * fo2
                    He = He * (1 - w) + max(mh, 0.01) * w + 0.05 * rim
                    Ee = Ee * (1 - w) + max(me, 0.0) * w + 0.06 * rim
                # clear halo around lymphocytes, dividing and dying cells inside the epithelium
                k = cid[j, i]
                if k >= 0 and cf1[j, i] < 1.1:
                    fl = int(NU[k, N_FLAG])
                    rc = cf1[j, i] + 0.10 * m10 + 0.03 * m5
                    w = sstep(1.05, 0.88, rc)
                    if fl & FL_APOPTOTIC:
                        # shrunken cell: how far it has pulled away and how red it is differ from one to the next
                        h = NU[k, N_H]
                        ed = 0.70 + 0.24 * h
                        in_ = sstep(ed + 0.10, ed - 0.10, rc + 0.10 * smp(tex, BLOB, X * 0.9, Y * 0.9))
                        Ee = Ee * (1 - w) + w * (0.12 + (0.24 + 0.20 * ((h * 7.3) % 1.0)) * in_)
                        He = He * (1 - w) + w * (0.07 + 0.15 * in_)
                    elif fl & FL_MITOTIC:
                        Ee = Ee * (1 - w) + w * (0.17 + 0.04 * fine)
                        He = He * (1 - w) + w * (0.085 + 0.03 * fine)
                    elif int(NU[k, N_KIND]) == K_LYMPHO:
                        Ee = Ee * (1 - 0.62 * w)
                        He = He * (1 - 0.70 * w)
            # ── lumen ──────────────────────────────────────────────────
            if lum > -3.0:
                s1 = smp(tex, FIL, X * 1.5 + 3.0 * m10, Y * 1.5 + 3.0 * m5)
                nec = 0.0
                if tum > 0.5 and fr[F_D, i] < 330.0:
                    nec = sstep(1.0, 6.0, lum - 2.5 + 3.0 * cl + 3.5 * smp(tex, BLOB, X * 0.28, Y * 0.28 + 44)) * sstep(0.10, 0.25, fr[F_VH, i])
                if nec > 0.0:
                    # dirty necrosis: smudgy pink ghosts of cells, frothy gaps and nuclear dust in drifts
                    c1 = smp(tex, CLOUD, X * 4.3 + 77, Y * 4.3)
                    c2_ = smp(tex, CLUMP, X * 1.7 + 6 * m10, Y * 1.7)
                    c3 = smp(tex, CLUMP, X * 6.1 + 5 * c1, Y * 6.1 + 30)
                    drift = sstep(-0.3, 1.3, cl + 0.6 * smp(tex, BLOB, X * 0.6, Y * 0.6))
                    El = nec * max(0.0, 0.36 + 0.10 * c1 + 0.05 * c2_ + 0.07 * cl + 0.05 * fine)
                    Hl = nec * max(0.0, 0.09 + 0.05 * c1 + 0.03 * c2_ + 0.26 * drift * max(0.0, c3 - 0.5))
                else:
                    # threads and pools of secreted mucus, thinning out away from the surface
                    far = np.exp(-max(lum, 0.0) / 34.0)
                    p = sstep(-0.2, 1.4, cl + 0.55 * smp(tex, BLOB, X * 0.35, Y * 0.35)) * far
                    Hl = p * max(0.0, 0.085 + 0.060 * s1)
                    El = p * max(0.0, 0.035 + 0.020 * s1)
            # ── section thickness: each depth layer has its own border ─
            bz = fr[F_BZ, i]
            sl = 0.35 * abs(bz) * THICK * wk + aa
            for k in range(nl):
                w = sstep(-sl, sl, b + zk[k] * bz)
                v = sstep(-sl, sl, lum + zk[k] * bz)
                h_ = H + (He - H) * w
                e_ = E + (Ee - E) * w
                r_ = R * (1 - w)
                h_ += (Hl - h_) * v
                e_ += (El - e_) * v
                r_ *= 1 - v
                a = wk * tiss
                od[k, j, i, 0] = h_ * a
                od[k, j, i, 1] = e_ * a
                od[k, j, i, 2] = r_ * a

    _nuclei(X0, Y0, q, N, nl, NU, nn, tex, od, lod1, lod05)
    _red_cells(X0, Y0, q, N, nl, RB, nr, tex, od)
    for k in range(nl):
        for j in range(N):
            for i in range(N):
                for c in range(3):
                    v = od[k, j, i, c] * gain[j, i] * OD_SCALE
                    out[k, j, i, c] = 0 if v < 0 else (65535 if v > 65535 else int(v + 0.5))


@njit(cache=True, nogil=True)
def _look(kind, fl, h):
    """Look of a nucleus by cell type.

    Returns (outline wobble, mean stain, clump contrast, grain, membrane rim, clump frequency, number of nucleoli).
    """
    if fl & FL_MITOTIC:
        return 0.26, 1.0, 0.0, 0.05, 0.0, 9.0, 0
    if fl & FL_APOPTOTIC:
        return 0.05, 1.05, 0.0, 0.0, 0.0, 9.0, 0
    if kind == K_LYMPHO:
        return 0.07, 0.86, 0.20, 0.06, 0.12, 8.0, 0
    if kind == K_PLASMA:
        return 0.06, 0.66, 0.28, 0.05, 0.40, 6.5, 0
    if kind == K_EOS:
        return 0.10, 0.92, 0.12, 0.04, 0.10, 8.0, 0
    if kind in (K_FIBRO, K_ENDO, K_SMC, K_SCHWANN, K_ADIPO):
        return 0.13, 0.78, 0.13, 0.10, 0.20, 7.0, 0
    if kind == K_MACRO:
        return 0.09, 0.52, 0.14, 0.10, 0.42, 7.0, 1
    if kind == K_GANGLION:
        return 0.04, 0.50, 0.08, 0.08, 0.45, 9.0, 2
    if fl & FL_MALIGNANT:
        v = (h * 7.9) % 1.0
        return 0.07 + 0.075 * ((h * 23.1) % 1.0), 0.46 + 0.34 * v, 0.07 + 0.09 * v, 0.14, 0.40 - 0.24 * v, 7.0, 1 + int(2.4 * ((h * 13.3) % 1.0))
    if fl & FL_SQUEEZED:
        return 0.15, 0.86, 0.12, 0.08, 0.12, 8.0, 0
    # ordinary epithelium: some nuclei are open and pale, others dense
    v = (h * 7.9) % 1.0
    return 0.095, 0.66 + 0.16 * (v - 0.5), 0.17, 0.10, 0.26 + 0.14 * (0.5 - v), 7.0, 1 if v < 0.6 else 0


@njit(cache=True, nogil=True, fastmath=True)
def label_nuclei(X0, Y0, q, NU, nn, tex, out):
    """Instance mask with exactly the outlines that :func:`_nuclei` stains; nuclei that are barely cut are left out."""
    h_, w_ = out.shape
    best = np.zeros((h_, w_), np.float32)
    lab = 0
    for k in range(nn):
        a, b, c, s = NU[k, N_A], NU[k, N_B], NU[k, N_C], NU[k, N_S]
        x, y, z, hz, h = NU[k, N_X], NU[k, N_Y], NU[k, N_Z], NU[k, N_HZ], NU[k, N_H]
        kind = int(NU[k, N_KIND])
        fl = int(NU[k, N_FLAG])
        if not fl & FL_LOBE:
            lab += 1                      # the lobe that follows its nucleus shares its label
        wob = _look(kind, fl, h)[0]
        r = 1.35 * max(a, b) + 1.0
        o1 = 511.0 * h
        o2 = 511.0 * ((h * 37.7) % 1.0)
        fw = 16.0 / max(3.6, 1.9 * a)
        for j in range(max(0, int((y - r - Y0) / q)), min(h_, int((y + r - Y0) / q) + 2)):
            dy = Y0 + (j + 0.5) * q - y
            for i in range(max(0, int((x - r - X0) / q)), min(w_, int((x + r - X0) / q) + 2)):
                dx = X0 + (i + 0.5) * q - x
                lx = dx * c + dy * s
                ly = -dx * s + dy * c
                ly += NU[k, N_BEND] * (lx * lx - 0.35 * a * a)
                u = lx / a + wob * smp(tex, BLOB, lx * fw + o1, ly * fw + o2) * min(1.0, b / a + 0.3)
                v = ly / b + wob * smp(tex, BLOB, lx * fw + o2, ly * fw + o1)
                rr = u * u + v * v
                if kind in (K_FIBRO, K_SMC, K_SCHWANN, K_ENDO):
                    rr = u * u * (0.55 + 0.45 * u * u) + v * v
                if rr >= 1.0:
                    continue
                zz = hz * np.sqrt(1.0 - rr)
                m = (min(z + zz, 0.5 * THICK) - max(z - zz, -0.5 * THICK)) / THICK * NU[k, N_CONC]
                if m > 0.24 and m > best[j, i]:
                    best[j, i] = m
                    out[j, i] = lab


@njit(cache=True, nogil=True, fastmath=True)
def _nuclei(X0, Y0, q, N, nl, NU, nn, tex, od, lod1, lod05):
    """Nuclei as ellipsoids cut by the section: stain follows the chord length, chromatin has its own texture."""
    dz = THICK / nl
    for k in range(nn):
        a, b = NU[k, N_A], NU[k, N_B]
        c, s = NU[k, N_C], NU[k, N_S]
        x, y, z, hz = NU[k, N_X], NU[k, N_Y], NU[k, N_Z], NU[k, N_HZ]
        kind = int(NU[k, N_KIND])
        fl = int(NU[k, N_FLAG])
        h = NU[k, N_H]
        conc = NU[k, N_CONC]
        bend = NU[k, N_BEND]
        r = 1.35 * max(a, b) + 1.0
        i0 = max(0, int((x - r - X0) / q))
        i1 = min(N, int((x + r - X0) / q) + 2)
        j0 = max(0, int((y - r - Y0) / q))
        j1 = min(N, int((y + r - Y0) / q) + 2)
        if i0 >= i1 or j0 >= j1:
            continue
        o1 = 511.0 * h
        o2 = 511.0 * ((h * 37.7) % 1.0)
        wob, lev, clump, grain, rim, fc, nuc = _look(kind, fl, h)
        fw = 16.0 / max(3.6, 1.9 * a)
        far = 1.0 + 5.0 * wob              # beyond this many half axes no wobble brings the outline back
        n1x = 0.45 * a * np.cos(6.28 * h)
        n1y = 0.40 * b * np.sin(17.0 * h)
        n2x = -0.35 * a * np.cos(9.0 * h)
        n2y = 0.35 * b * np.cos(23.0 * h)
        nr2 = (0.42 + 0.22 * (nuc >= 1)) ** 2 if not fl & FL_MALIGNANT else (0.62 + 0.45 * ((h * 5.1) % 1.0)) ** 2
        if kind == K_GANGLION:
            nr2 = 1.25 ** 2
            n1x *= 0.4
            n1y *= 0.4
        for j in range(j0, j1):
            dy = Y0 + (j + 0.5) * q - y
            for i in range(i0, i1):
                dx = X0 + (i + 0.5) * q - x
                lx = dx * c + dy * s
                ly = -dx * s + dy * c
                ly += bend * (lx * lx - 0.35 * a * a)
                if abs(lx) > far * a or abs(ly) > far * b:
                    continue
                w1 = smp(tex, BLOB, lx * fw + o1, ly * fw + o2)
                w2 = smp(tex, BLOB, lx * fw + o2, ly * fw + o1)
                u = lx / a + wob * w1 * min(1.0, b / a + 0.3)
                v = ly / b + wob * w2
                if kind in (K_FIBRO, K_SMC, K_SCHWANN, K_ENDO):
                    # blunt cigar rather than lens
                    u2 = u * u
                    rr = u2 * (0.55 + 0.45 * u2) + v * v
                else:
                    rr = u * u + v * v
                if rr >= 1.0:
                    continue
                zz = hz * np.sqrt(1.0 - rr)
                if fl & FL_MITOTIC:
                    # chromosome arms fray the outline
                    zz *= 1.0 + 0.28 * lod1 * smp(tex, BLOB, lx * 13 + o1, ly * 13 + o2)
                t = lev + 0.4 * rim * (1.0 - lod1)
                if clump > 0.0:
                    t += clump * lod1 * smp(tex, CLUMP, lx * fc + o1, ly * fc + o2)
                    # euchromatin and heterochromatin fields: the stain is patchy on a scale of 1-2 um
                    t += 0.09 * lod1 * smp(tex, CLOUD, lx * 5.5 + o2, ly * 5.5 + o1)
                if lod05 > 0.0:
                    t += grain * lod05 * smp(tex, GRAIN, lx * 24 + o2, ly * 24 + o1)
                t += rim * lod1 * sstep(0.55, 0.88, rr)
                e = 0.10
                if nuc >= 1:
                    d2 = (lx - n1x) ** 2 + (ly - n1y) ** 2
                    w = np.exp(-(d2 / nr2) ** 2) * lod1
                    if nuc >= 2 and kind != K_GANGLION:
                        d2 = (lx - n2x) ** 2 + (ly - n2y) ** 2
                        w = max(w, np.exp(-(d2 / (0.6 * nr2)) ** 2) * lod1)
                    t += 0.62 * w
                    e += 0.28 * w
                lo = z - zz
                hi = z + zz
                for l in range(nl):
                    za = -0.5 * THICK + l * dz
                    zb = za + dz
                    m = min(hi, zb) - max(lo, za)
                    if m <= 0.0:
                        continue
                    m /= THICK
                    # the nucleus displaces the cytoplasm it lies in
                    w = m * nl
                    keep = 1.0 - 0.75 * (w if w < 1.0 else 1.0)
                    od[l, j, i, 0] = od[l, j, i, 0] * keep + conc * max(t, 0.1) * m
                    od[l, j, i, 1] = od[l, j, i, 1] * keep + (0.16 + e) * m
                    od[l, j, i, 2] *= keep


@njit(cache=True, nogil=True, fastmath=True)
def _red_cells(X0, Y0, q, N, nl, RB, nr, tex, od):
    """Red blood cells: pliable discs, paler in the middle, packed against each other in the vessels."""
    dz = THICK / nl
    for k in range(nr):
        a, b, c, s = RB[k, V_A], RB[k, V_B], RB[k, V_C], RB[k, V_S]
        x, y, z, h = RB[k, V_X], RB[k, V_Y], RB[k, V_Z], RB[k, V_H]
        r = 1.3 * a + 0.5
        i0 = max(0, int((x - r - X0) / q))
        i1 = min(N, int((x + r - X0) / q) + 2)
        j0 = max(0, int((y - r - Y0) / q))
        j1 = min(N, int((y + r - Y0) / q) + 2)
        o = 400.0 * h
        for j in range(j0, j1):
            dy = Y0 + (j + 0.5) * q - y
            for i in range(i0, i1):
                dx = X0 + (i + 0.5) * q - x
                w1 = smp(tex, BLOB, dx * 3.0 + o, dy * 3.0)
                u = (dx * c + dy * s) / a + 0.065 * w1
                v = (-dx * s + dy * c) / b + 0.065 * smp(tex, BLOB, dx * 3.0, dy * 3.0 + o)
                rr = u * u + v * v
                if rr >= 1.0:
                    continue
                w = sstep(0.0, 0.30, 1.0 - rr)
                t = w * (0.62 + 0.36 * sstep(0.05, 0.6, rr)) * (0.68 + 0.5 * h)
                for l in range(nl):
                    zl = -0.5 * THICK + (l + 0.5) * dz
                    m = 1.0 if nl == 1 else max(0.0, 1.0 - abs(zl - z) / (1.2 * dz)) * 0.9
                    if m <= 0.0:
                        continue
                    kp = 1.0 - 0.6 * w * min(1.0, m)
                    od[l, j, i, 0] *= kp
                    od[l, j, i, 1] = od[l, j, i, 1] * kp + 0.56 * t * m
                    od[l, j, i, 2] = od[l, j, i, 2] * kp + 0.30 * t * m
