"""Who lives where: nuclei with their cell bodies, goblet mucin vacuoles and red blood cells of one scene chunk.

Cells are found by dart throwing on a jittered lattice that covers the whole slide: each lattice point proposes a cell
that suits the tissue it lies in, proposals are taken in order of a random priority, and one is refused if it would
sit on top of a cell that is already there. The order depends on the slide position only, so neighbouring chunks agree
about the cells at their common border.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .noise import BLOB, CLOUD, rnd, smp, sstep
from .tissue import (
    CHUNK, F_B, F_BASE, F_C2, F_EDGE, F_FAT, F_FOLL, F_GX, F_GY, F_H, F_LUM, F_S2, F_TANG, F_TUM, F_VD, F_VGX, F_VGY,
    F_VH, F_VT, F_VW, F_WM, GRID, MARGIN, NG, P_CELLS, P_GOBLET, P_GRADE, P_MITO, P_NUCSC, P_SEED, SUBMUCOSA,
    VES_ARTERIOLE, VES_CAP, VES_LYMPH, VES_NERVE, VES_VENULE)

# columns of a nucleus (a cell with nucleus)
(N_X, N_Y, N_Z, N_A, N_B, N_C, N_S, N_HZ, N_KIND, N_H, N_CONC, N_BEND, N_FLAG, N_CX, N_CY, N_CA, N_CB, N_CC, N_CS,
 N_COLS) = range(20)
# columns of a vacuole or a red cell
(V_X, V_Y, V_Z, V_A, V_B, V_C, V_S, V_HZ, V_H, V_COLS) = range(10)

(K_EPI, K_FIBRO, K_LYMPHO, K_ENDO, K_ADIPO, K_PLASMA, K_EOS, K_SMC, K_MACRO, K_NEUTRO, K_GANGLION, K_SCHWANN) = range(12)
FL_MITOTIC, FL_APOPTOTIC, FL_LOBE, FL_MALIGNANT, FL_SQUEEZED = 1, 2, 4, 8, 16

LAT = 2.5           # um, lattice of proposals
PAD = 18.0          # um, proposals outside the chunk that can still influence its cells


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def fld(F, k, gx, gy):
    """Bilinear field value at grid position (gx, gy) of a chunk."""
    i = int(gx)
    j = int(gy)
    i = 0 if i < 0 else (NG - 2 if i > NG - 2 else i)
    j = 0 if j < 0 else (NG - 2 if j > NG - 2 else j)
    u = gx - i
    v = gy - j
    a = F[k, j, i] * (1 - u) + F[k, j, i + 1] * u
    b = F[k, j + 1, i] * (1 - u) + F[k, j + 1, i + 1] * u
    return a * (1 - v) + b * v


@njit(cache=True, nogil=True, fastmath=True)
def fat_cell(x, y, seed, tex):
    """Adipocytes as a foam: returns (distance to the membrane, distance to the nearest corner-ish, nx, ny, hash).

    A power diagram on a jittered lattice, sheared by slow noise so that no membrane is a straight line.
    """
    S = 56.0
    xw = x + 6.0 * smp(tex, BLOB, x * 0.19, y * 0.19) + 0.8 * smp(tex, BLOB, x * 0.5 + 50, y * 0.5)
    yw = y + 6.0 * smp(tex, BLOB, x * 0.19 + 91, y * 0.19 + 33) + 0.8 * smp(tex, BLOB, x * 0.5, y * 0.5 + 70)
    i0 = int(np.floor(xw / S))
    j0 = int(np.floor(yw / S))
    d1 = d2 = d3 = 1e9
    x1 = y1 = x2 = y2 = 0.0
    hs = 0.0
    for j in range(j0 - 2, j0 + 3):
        for i in range(i0 - 2, i0 + 3):
            px = (i + 0.5 + 0.8 * (rnd(i, j, seed + 71) - 0.5)) * S
            py = (j + 0.5 + 0.8 * (rnd(i, j, seed + 72) - 0.5)) * S
            w = rnd(i, j, seed + 73)
            d = (xw - px) ** 2 + (yw - py) ** 2 - 900.0 * w
            if d < d1:
                d3 = d2
                d2, x2, y2 = d1, x1, y1
                d1, x1, y1 = d, px, py
                hs = w
            elif d < d2:
                d3 = d2
                d2, x2, y2 = d, px, py
            elif d < d3:
                d3 = d
    nx = x2 - x1
    ny = y2 - y1
    n = np.sqrt(nx * nx + ny * ny) + 1e-6
    return (d2 - d1) / (2 * n), (d3 - d1) / (2 * n), nx / n, ny / n, hs


@njit(cache=True, nogil=True, fastmath=True)
def _ell(dx, dy, a, b, c, s):
    """Radius of an ellipse (a, b; axis c, s) in the direction (dx, dy)."""
    p = dx * c + dy * s
    q = -dx * s + dy * c
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    return a * b * r / np.sqrt((b * p) ** 2 + (a * q) ** 2 + 1e-12)


@njit(cache=True, nogil=True, fastmath=True)
def place_cells(cx, cy, P, F, tex, NU, VA, RB):
    """Fill NU, VA, RB with the cells whose lattice point lies in chunk (cx, cy); returns the three counts."""
    seed = int(P[P_SEED]) + 700
    g = P[P_GRADE]
    cells = P[P_CELLS]
    X0 = cx * CHUNK
    Y0 = cy * CHUNK
    ox = X0 - MARGIN
    oy = Y0 - MARGIN
    ia = int(np.floor((X0 - PAD) / LAT))
    ib = int(np.ceil((X0 + CHUNK + PAD) / LAT))
    ja = int(np.floor((Y0 - PAD) / LAT))
    jb = int(np.ceil((Y0 + CHUNK + PAD) / LAT))
    m = (ib - ia) * (jb - ja)
    prio = np.empty(m, np.float32)
    C = np.empty((m, 24), np.float32)      # proposal: class, exclusion half axes, then the cell columns
    CL_VAC, CL_NUC, CL_RBC = 0, 1, 2
    n = 0
    for j in range(ja, jb):
        for i in range(ia, ib):
            r1 = rnd(i, j, seed + 1)
            r2 = rnd(i, j, seed + 2)
            x = (i + r1) * LAT
            y = (j + r2) * LAT
            gx = (x - ox) / GRID
            gy = (y - oy) / GRID
            if gx < 0 or gy < 0 or gx > NG - 1 or gy > NG - 1:
                continue
            if fld(F, F_EDGE, gx, gy) < 3.0:
                continue
            r3 = rnd(i, j, seed + 3)
            r4 = rnd(i, j, seed + 4)
            r5 = rnd(i, j, seed + 5)
            r6 = rnd(i, j, seed + 6)
            r7 = rnd(i, j, seed + 7)
            r8 = rnd(i, j, seed + 8)
            b = fld(F, F_B, gx, gy)
            lum = fld(F, F_LUM, gx, gy)
            tum = fld(F, F_TUM, gx, gy) > 0.5
            tang = fld(F, F_TANG, gx, gy)
            ux = fld(F, F_GX, gx, gy)
            uy = fld(F, F_GY, gx, gy)
            un = np.sqrt(ux * ux + uy * uy)
            if un < 0.2:
                ux, uy = np.cos(6.283 * r7), np.sin(6.283 * r7)
            else:
                ux /= un
                uy /= un
            cls = -1
            ea = eb = 3.0
            z = (r4 - 0.5) * 4.6
            kind = K_EPI
            na = nb = 3.0
            hz = 2.6
            conc = 1.1
            bend = 0.0
            flag = 0
            ax, ay = ux, uy
            ccx, ccy = x, y
            ca = cb = 0.0
            cax, cay = 1.0, 0.0
            pr = r3
            va = vb = 0.0
            if b > 0.6 and lum < -1.0:
                base = fld(F, F_BASE, gx, gy)
                depth = b - lum                      # local height of the epithelium
                malig = g >= 0.5
                gob = P[P_GOBLET]
                if tum:
                    gob = 0.025 if g < 2.5 else 0.012
                if not tum and base > 330.0:
                    gob *= 0.35                      # few goblet cells on the surface
                # goblet cells come in runs, some crypts are full of them, others nearly spent
                gob *= 0.62 + 0.62 * sstep(-0.9, 0.9, smp(tex, BLOB, x * 0.30 + 7, y * 0.30))
                want_v = b > 8.0 + 3.2 * tang and lum < -4.4 and rnd(i // 2, j // 2, seed + 10) < gob
                if want_v:
                    cls = CL_VAC
                    s = 0.80 + 0.42 * r5
                    va = 7.4 * s * (0.62 + 0.38 * tang)
                    vb = 5.4 * s * (0.90 + 0.2 * r6)
                    ea, eb = va * 0.84, vb * 0.90
                    hz = vb
                    z = (r4 - 0.5) * 5.0
                    pr = 0.02 + 0.5 * r3
                else:
                    # cell in division: rounded up at the lumen side, in the lower (proliferating) half of the crypt
                    pm = P[P_MITO] * (1.0 if (base < 150.0 or tum) else (0.12 if base < 230.0 else 0.0))
                    if lum < -4.0 and lum > (-12.0 if not tum else -30.0) and r8 < pm:
                        cls = CL_NUC
                        flag = FL_MITOTIC
                        z = (r4 - 0.5) * 1.5
                        ph = r5
                        na, nb, hz = 4.6, 1.5, 3.4       # metaphase plate seen from the side
                        t = 6.283 * r7
                        if r6 < 0.75:
                            t = np.arctan2(uy, ux) + 0.5 * (r7 - 0.5)
                        ax, ay = np.cos(t), np.sin(t)
                        if g >= 1.5:
                            na *= 1.15 + 0.5 * ph
                            nb *= 1.2
                        conc = 1.5
                        ea = eb = 5.4
                        ca = cb = 6.3 + 1.2 * (g >= 1.5)
                        pr = 0.001 * r3
                    elif (base < 130.0 or tum) and r8 > 1.0 - (0.0006 + 0.0003 * g) and lum < -3.0:
                        cls = CL_NUC
                        flag = FL_APOPTOTIC
                        na = nb = 1.5 + 0.9 * r5
                        hz = 1.8
                        z = (r4 - 0.5) * 1.6
                        conc = 1.9
                        ea = eb = 4.2
                        ca = cb = 4.6
                        pr = 0.001 + 0.001 * r3
                    elif r8 > 0.988 and b < 13.0 and b > 2.5:
                        # intraepithelial lymphocyte: small, dark, with a clear halo
                        cls = CL_NUC
                        kind = K_LYMPHO
                        na = 2.5 + 0.4 * r5
                        nb = na * (0.8 + 0.2 * r6)
                        hz = 2.4
                        conc = 1.45
                        ea = eb = 2.7
                        ca = cb = 3.6
                        pr = 0.6 * r3
                    else:
                        if not malig:
                            lo, hi = 1.0 + 1.6 * tang, 11.0      # nuclei stand close to the basement membrane
                            la, lb = 4.35, 2.75
                        elif g < 1.5:
                            lo, hi = 3.2, 6.0 + 0.50 * depth      # pencil-shaped, pseudostratified nuclei
                            la, lb = 5.9, 2.65
                        elif not tum:
                            lo, hi = 2.9, 9.4
                            la, lb = 4.35, 2.75
                        elif g < 2.5:
                            lo, hi = 3.4, 7.0 + 0.55 * depth
                            la, lb = 6.0, 3.0
                        else:
                            lo, hi = 3.4, depth - 3.5
                            la, lb = 4.6, 3.5
                        if b > lo and b < hi and lum < -3.5:
                            cls = CL_NUC
                            sz = 0.84 + 0.32 * r5
                            if tum:
                                sz = (0.76 + 0.46 * r5 + (0.75 * r8 ** 4 if g >= 2.5 else 0.0)) * P[P_NUCSC]
                                flag = FL_MALIGNANT
                            e = la / lb * (0.82 + 0.36 * r6)
                            nb = lb * sz
                            na = nb * (1.0 + (e - 1.0) * tang)
                            hz = nb * (1.0 + 0.4 * (1 - tang))
                            t = 0.42 * (r7 - 0.5) * (1.0 + 0.8 * g)
                            ax = ux * np.cos(t) - uy * np.sin(t)
                            ay = ux * np.sin(t) + uy * np.cos(t)
                            conc = (1.02 if not malig else 1.08) * (0.82 + 0.36 * r7)
                            ea, eb = na * 0.78, nb * (0.80 if not malig else 0.82)
                            if tum and g >= 2.5:
                                ea, eb = na * 0.98, nb * 1.02
                            pr = 0.3 + 0.7 * r3 + 0.012 * abs(b - 6.0)
                            if not malig and b < 4.3 and tang > 0.6:
                                # squeezed flat against the basement membrane under a full goblet cell
                                ax, ay = -uy, ux
                                na, nb = 3.9 * sz, 1.75 * sz
                                hz = 2.6
                                conc *= 1.18
                                bend = 0.05
                                ea, eb = na * 0.9, nb
                                flag = FL_SQUEEZED
            elif b < -0.9:
                vd = fld(F, F_VD, gx, gy)
                vw = fld(F, F_VW, gx, gy)
                vt = F[F_VT, int(gy + 0.5), int(gx + 0.5)]
                h = fld(F, F_H, gx, gy)
                wm = fld(F, F_WM, gx, gy)
                fat = fld(F, F_FAT, gx, gy)
                vh = fld(F, F_VH, gx, gy)
                c2 = fld(F, F_C2, gx, gy)
                s2 = fld(F, F_S2, gx, gy)
                nn = np.sqrt(c2 * c2 + s2 * s2) + 1e-6
                tx = np.sqrt(max(0.0, 0.5 * (1 + c2 / nn)))
                ty = np.sqrt(max(0.0, 0.5 * (1 - c2 / nn)))
                if s2 < 0:
                    ty = -ty
                foll = fld(F, F_FOLL, gx, gy)
                ax, ay = tx, ty
                t = 0.7 * (r7 - 0.5)
                if vt >= 0 and vd < vw + 0.8:
                    if vt == VES_NERVE:
                        if vd < -7.0 and r8 < 0.10:
                            cls = CL_NUC
                            kind = K_GANGLION
                            na = nb = 4.3
                            hz = 4.0
                            z = (r4 - 0.5) * 2.0
                            conc = 0.95
                            ca, cb = 9.5 + 3 * r5, 7.0 + 2 * r6
                            ccx = x + 2.2 * (r6 - 0.5)
                            ccy = y + 2.2 * (r5 - 0.5)
                            cax, cay = ax, ay
                            ea, eb = 10.0, 7.5
                            pr = 0.01 * r3
                        elif vd < -1.0 and r8 < 0.42:
                            cls = CL_NUC
                            kind = K_SCHWANN
                            na, nb, hz = 4.6 + 2 * r5, 1.25 + 0.3 * r6, 1.4
                            bend = 0.10 * (r7 - 0.5)
                            conc = 1.05
                            ea, eb = na * 0.9, 2.3
                    elif vd < -1.6:
                        full = smp(tex, BLOB, x * 0.10 + 40, y * 0.10) + (1.2 if vt == VES_VENULE else (0.35 if vt == VES_CAP else (-0.4 if vt == VES_ARTERIOLE else -3.0)))
                        if full > 0.0:
                            cls = CL_RBC
                            va = 3.5 * (0.90 + 0.16 * r5)
                            vb = va * (0.70 + 0.30 * r6)
                            hz = 1.0 + 0.8 * r7
                            t = 6.283 * r7
                            ax, ay = np.cos(t), np.sin(t)
                            ea, eb = va * 0.70, vb * 0.70
                            z = (r4 - 0.5) * 3.0
                    elif vd > -0.6 and vd < 1.7 and r8 < 0.42:
                        cls = CL_NUC
                        kind = K_ENDO
                        na, nb, hz = 3.6 + 2.0 * r5, 1.05 + 0.5 * r6, 1.5
                        vs = -1.0
                        ax = -fld(F, F_VGY, gx, gy)
                        ay = fld(F, F_VGX, gx, gy)
                        nn = np.sqrt(ax * ax + ay * ay) + 1e-6
                        ax /= nn
                        ay /= nn
                        bend = 0.035 * vs
                        conc = 1.2
                        ea, eb = na * 1.15, 1.6
                        pr = 0.4 * r3
                    elif vt == VES_ARTERIOLE and vd > 3.0 and vd < vw - 0.5 and r8 < 0.5:
                        cls = CL_NUC
                        kind = K_SMC
                        na, nb, hz = 4.4 + 2.2 * r5, 1.15 + 0.4 * r6, 1.4
                        bend = -0.02
                        conc = 0.95
                        ea, eb = na * 1.1, 2.3
                elif fat > 1.0:
                    fd, f3, fnx, fny, fh = fat_cell(x, y, int(P[P_SEED]), tex)
                    if fd < 1.6 and r8 < (0.035 if f3 > 6.0 else 0.22):
                        cls = CL_NUC
                        kind = K_ADIPO if f3 > 6.0 or r5 < 0.4 else K_ENDO
                        na, nb, hz = 3.6 + 1.6 * r5, 1.2 + 0.5 * r6, 1.6
                        ax, ay = -fny, fnx
                        conc = 1.15
                        ea, eb = 5.0, 2.2
                elif foll > 0.0 and h > -170.0 and not tum:
                    cls = CL_NUC
                    kind = K_LYMPHO
                    gc = foll > 62.0
                    if gc and r8 < 0.6:
                        # germinal centre: larger, paler blasts and a few macrophages
                        na = 3.4 + 0.9 * r5
                        nb = na * (0.72 + 0.22 * r6)
                        conc = 0.80
                        ea = eb = na * 0.88
                        ca = cb = na * 1.35
                    else:
                        na = 2.6 + 0.5 * r5
                        nb = na * (0.84 + 0.16 * r6)
                        conc = 1.35 * (0.86 + 0.28 * r8)
                        ea = eb = na * 0.80
                        ca = cb = na * 1.12
                    ax, ay = np.cos(6.283 * r7), np.sin(6.283 * r7)
                elif abs(h) < wm and not tum:
                    if r8 < 0.42:
                        cls = CL_NUC
                        kind = K_SMC
                        na, nb, hz = 5.2 + 3.6 * r5, 1.15 + 0.45 * r6, 1.4
                        bend = 0.03 * (r7 - 0.5)
                        conc = 0.98
                        ea, eb = na * 1.05, 2.6
                elif h < -SUBMUCOSA:
                    if r8 < 0.30:
                        cls = CL_NUC
                        kind = K_SMC
                        if h > -SUBMUCOSA - 330.0:
                            na, nb, hz = 1.7 + 1.1 * r5, 1.3 + 0.3 * r6, 2.4
                            ea, eb = 4.0, 3.4
                        else:
                            na, nb, hz = 5.0 + 4.6 * r5, 1.0 + 0.5 * r6, 1.4
                            ea, eb = na * 1.05, 3.4
                        conc = 0.92
                elif h < -wm and not tum:
                    near = vd < vw + 16.0
                    den = 0.018 + (0.09 if near else 0.0) + 0.05 * sstep(0.4, 1.8, smp(tex, BLOB, x * 0.16, y * 0.16))
                    if r8 < den * cells:
                        cls = CL_NUC
                        if r5 < (0.80 if not near else 0.55):
                            kind = K_FIBRO
                            na, nb, hz = 3.2 + 6.0 * r6, 0.85 + 0.6 * r3, 1.3
                            t *= 0.9
                            conc = 1.12
                            bend = 0.09 * (r7 - 0.5)
                            ea, eb = na * 1.1, 3.2
                        else:
                            kind = K_LYMPHO if r6 < 0.93 else K_EOS
                            na = 2.5 + 0.5 * r6
                            nb = na * 0.92
                            conc = 1.4
                            ea = eb = 3.0
                            ca = cb = 3.6
                else:
                    # lamina propria, or the reactive stroma of a tumour
                    peri = b > -3.6
                    den = 0.70 + 0.22 * smp(tex, BLOB, x * 0.27, y * 0.27 + 60) + 0.18 * smp(tex, BLOB, x * 0.10 + 9, y * 0.10)
                    if tum:
                        inf = smp(tex, BLOB, x * 0.075 + 120, y * 0.075)
                        den = 0.16 + 0.75 * sstep(0.5, 1.5, inf)
                    den *= cells
                    if b > -1.7:
                        pass
                    elif peri and r8 < 0.40:
                        # pericryptal sheath of thin myofibroblasts
                        cls = CL_NUC
                        kind = K_FIBRO
                        ax, ay = -uy, ux
                        na, nb, hz = 3.8 + 2.2 * r5, 0.95 + 0.35 * r6, 1.4
                        conc = 1.02
                        ea, eb = na * 1.05, 1.7
                        t = 0.0
                    elif not peri and r8 < den:
                        cls = CL_NUC
                        q = r6
                        lymph = smp(tex, BLOB, x * 0.12 + 33, y * 0.12 + 81) * 0.13
                        pf = 0.22 if not tum else 0.55 - 0.35 * sstep(0.5, 1.5, inf)
                        if q < pf:
                            kind = K_FIBRO
                            na, nb, hz = 4.0 + 2.6 * r5, 1.15 + 0.55 * r3 + (0.5 if tum else 0.0), 1.5
                            conc = 1.0
                            bend = 0.10 * (r7 - 0.5)
                            ea, eb = na * 0.95, 2.4
                        elif q < pf + (1 - pf) * (0.40 + lymph):
                            kind = K_LYMPHO
                            na = 2.55 + 0.55 * r5
                            nb = na * (0.84 + 0.16 * r7)
                            hz = 2.6
                            conc = 1.42 * (0.88 + 0.24 * r4)
                            ea = eb = 3.05
                            ca = cb = 3.5
                        elif q < pf + (1 - pf) * 0.80:
                            kind = K_PLASMA
                            na = 2.65 + 0.35 * r5
                            nb = na * (0.90 + 0.1 * r7)
                            conc = 1.25
                            ca, cb = 5.4 + 0.9 * r5, 4.0 + 0.5 * r7
                            th = 6.283 * r7
                            cax, cay = np.cos(th), np.sin(th)
                            ccx = x + 1.9 * cax          # the nucleus sits at one end of the cell
                            ccy = y + 1.9 * cay
                            ea = eb = 4.0
                        elif q < pf + (1 - pf) * 0.845:
                            kind = K_EOS
                            na = 1.75 + 0.3 * r5
                            nb = na * 0.86
                            conc = 1.45
                            ca, cb = 4.9, 4.4
                            ccx = x + 1.6 * np.cos(6.283 * r7)
                            ccy = y + 1.6 * np.sin(6.283 * r7)
                            ea = eb = 4.0
                            z *= 0.5
                        else:
                            kind = K_MACRO
                            na = 3.6 + 0.8 * r5
                            nb = na * (0.62 + 0.2 * r7)
                            conc = 0.70
                            ca, cb = 7.4 + 2.0 * r5, 5.4 + 1.2 * r7
                            th = 6.283 * r3
                            cax, cay = np.cos(th), np.sin(th)
                            ccx = x + 2.4 * cay
                            ccy = y - 2.4 * cax
                            ea = eb = 5.2
                            bend = 0.10
                        if kind != K_FIBRO:
                            ax, ay = np.cos(6.283 * r7), np.sin(6.283 * r7)
                    elif not tum and h > 60.0 and rnd(i, j, seed + 12) < 0.55 * sstep(1.05, 1.9, smp(tex, BLOB, x * 0.055 + 170, y * 0.07)):
                        cls = CL_RBC                 # bleeding caused by the biopsy forceps
                        va = 3.4 * (0.92 + 0.12 * r5)
                        vb = va * (0.72 + 0.28 * r6)
                        hz = 1.2
                        z = (r4 - 0.5) * 3.0
                        ea, eb = va * 0.72, vb * 0.72
                    elif tum and rnd(i, j, seed + 12) < 0.02 * sstep(0.9, 1.7, smp(tex, BLOB, x * 0.09 + 70, y * 0.09)):
                        cls = CL_RBC                 # leaked red cells
                        va = vb = 3.4
                        hz = 1.2
                        ea = eb = 2.8
                if cls == CL_NUC and kind in (K_FIBRO, K_SCHWANN):
                    ct, st = np.cos(t), np.sin(t)
                    ax, ay = ax * ct - ay * st, ax * st + ay * ct
            if cls < 0:
                continue
            c = C[n]
            c[0] = cls
            c[1] = ea
            c[2] = eb
            q = c[4:]
            if cls == CL_NUC:
                q[N_X], q[N_Y], q[N_Z], q[N_A], q[N_B], q[N_C], q[N_S], q[N_HZ] = x, y, z, na, nb, ax, ay, hz
                q[N_KIND], q[N_H], q[N_CONC], q[N_BEND], q[N_FLAG] = kind, rnd(i, j, seed + 13), conc, bend, flag
                q[N_CX], q[N_CY], q[N_CA], q[N_CB], q[N_CC], q[N_CS] = ccx, ccy, ca, cb, cax, cay
            else:
                q[V_X], q[V_Y], q[V_Z], q[V_A], q[V_B], q[V_C], q[V_S], q[V_HZ], q[V_H] = x, y, z, va, vb, ax, ay, hz, rnd(i, j, seed + 13)
            prio[n] = pr + (0.0 if cls == CL_VAC else 2.0)
            n += 1

    order = np.argsort(prio[:n])
    HC = 11.0
    nh = int((CHUNK + 2 * PAD) / HC) + 3
    head = -np.ones((3, nh, nh), np.int32)
    link = -np.ones(n, np.int32)
    nn_ = nv = nr = 0
    for o in range(n):
        k = order[o]
        c = C[k]
        cls = int(c[0])
        x, y = c[4], c[5]
        hx = int((x - X0 + PAD) / HC) + 1
        hy = int((y - Y0 + PAD) / HC) + 1
        hx = min(max(hx, 1), nh - 2)
        hy = min(max(hy, 1), nh - 2)
        ok = True
        cc, cs = (c[4 + N_C], c[4 + N_S]) if cls == CL_NUC else (c[4 + V_C], c[4 + V_S])
        first = 0 if cls == CL_NUC else cls
        for l in range(first, cls + 1):
            shrink = 1.0 if l == cls else 0.80       # a nucleus may indent a vacuole a little
            for jj in range(hy - 1, hy + 2):
                for ii in range(hx - 1, hx + 2):
                    p = head[l, jj, ii]
                    while p >= 0 and ok:
                        d = C[p]
                        dx = x - d[4]
                        dy = y - d[5]
                        dc, ds = (d[4 + N_C], d[4 + N_S]) if l == CL_NUC else (d[4 + V_C], d[4 + V_S])
                        lim = shrink * (_ell(dx, dy, c[1], c[2], cc, cs) + _ell(dx, dy, d[1], d[2], dc, ds))
                        if dx * dx + dy * dy < lim * lim:
                            ok = False
                        p = link[p]
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue
        link[k] = head[cls, hy, hx]
        head[cls, hy, hx] = k
        if x < X0 or y < Y0 or x >= X0 + CHUNK or y >= Y0 + CHUNK:
            continue
        if cls == CL_NUC and nn_ < NU.shape[0] - 3:
            NU[nn_, :N_COLS] = c[4:4 + N_COLS]
            nn_ += 1
            kind = int(c[4 + N_KIND])
            fl = int(c[4 + N_FLAG])
            h = c[4 + N_H]
            if kind == K_EOS or kind == K_NEUTRO:
                # second lobe of the segmented nucleus
                q = NU[nn_]
                q[:] = NU[nn_ - 1]
                t = 6.283 * h
                q[N_X] += 2.7 * np.cos(t)
                q[N_Y] += 2.7 * np.sin(t)
                q[N_FLAG] = FL_LOBE
                q[N_CA] = 0.0
                q[N_H] = 1.0 - h
                nn_ += 1
            if fl & FL_MITOTIC and h > 0.55:
                # anaphase: two plates drawing apart
                sep = 1.9 + 6.0 * (h - 0.55)
                q = NU[nn_]
                q[:] = NU[nn_ - 1]
                w = NU[nn_ - 1]
                dx, dy = -w[N_S] * sep, w[N_C] * sep
                w[N_X] += dx
                w[N_Y] += dy
                w[N_A] *= 0.86
                w[N_B] *= 0.80
                w[N_BEND] = 0.05
                q[N_X] -= dx
                q[N_Y] -= dy
                q[N_A] *= 0.86
                q[N_B] *= 0.80
                q[N_BEND] = -0.05
                q[N_FLAG] = FL_MITOTIC | FL_LOBE
                q[N_CA] = 0.0
                nn_ += 1
            if fl & FL_APOPTOTIC:
                # karyorrhexis: a second, smaller fragment
                q = NU[nn_]
                q[:] = NU[nn_ - 1]
                t = 6.283 * h
                q[N_X] += 2.6 * np.cos(t)
                q[N_Y] += 2.6 * np.sin(t)
                q[N_A] *= 0.55
                q[N_B] *= 0.55
                q[N_FLAG] = FL_APOPTOTIC | FL_LOBE
                q[N_CA] = 0.0
                nn_ += 1
        elif cls == CL_VAC and nv < VA.shape[0]:
            VA[nv, :V_COLS] = c[4:4 + V_COLS]
            nv += 1
        elif cls == CL_RBC and nr < RB.shape[0]:
            RB[nr, :V_COLS] = c[4:4 + V_COLS]
            nr += 1
    return nn_, nv, nr
