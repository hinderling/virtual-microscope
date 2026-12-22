"""Final image formation: Nomarski DIC of the optical path, and the myosin sheet kernels."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# Fringe amplitude and bias of the DIC prism, in grey levels
DIC_BG = 143.0
DIC_AMPLITUDE = 96.0
DIC_SHEAR = 8.5            # shear distance x phase slope, per unit gradient of the optical path

TEXTURE_OPD, VESICLE_OPD, MITO_OPD, NUCLEOLUS_OPD = 0.050, 0.17, 0.085, 0.22


@njit(cache=True, fastmath=True)
def compose(opd, env, nuc, own, edge, tex_f, tex_c, gran, nucl, chrom, wall, specks, dark, absorb, scatter):
    """Add everything inside the cells to ``opd``; fill the absorption and scatter fields."""
    f32 = np.float32
    H, W = opd.shape
    one = f32(1.0)
    for y in range(H):
        for x in range(W):
            e = env[y, x]
            g = gran[y, x]
            n = nucl[y, x]
            c = chrom[y, x]
            c /= one + f32(1.9) * c            # stacked chromosomes saturate
            v = opd[y, x] + specks[y, x] + c + f32(NUCLEOLUS_OPD) * n
            a = f32(0.10) * n + f32(0.32) * c + wall[y, x]
            s = f32(0.6) * wall[y, x] + f32(0.30) * n + f32(0.6) * c
            if own[y, x] >= 0:
                free = one - f32(0.93) * nuc[y, x]
                # The endomembranes thin out towards the periphery and are absent from nucleus and spindle
                v += (f32(TEXTURE_OPD) * (f32(0.72) * tex_f[y, x] + f32(0.42) * tex_c[y, x]) * e + g) * free
                d = edge[y, x] * f32(1.2)
                d = math.exp(-d * d)
                a += f32(0.035) * e + f32(0.03) * d + f32(0.25) * abs(g)
                s += f32(0.08) * d + f32(0.9) * abs(g)
            opd[y, x] = v
            absorb[y, x] = a + dark[y, x]
            scatter[y, x] = s + abs(specks[y, x]) + dark[y, x]


@njit(cache=True, fastmath=True)
def nomarski(opd, broad, absorb, gain, defocus, light):
    """Interference of two images sheared along the diagonal.

    Slopes facing the upper left are bright, those facing the lower right dark.  Very steep
    slopes run past the fringe maximum and fade again, which is what gives round cells their
    fine double contours.  Out of focus, a weak curvature term (transport of intensity)
    brightens or darkens small bodies depending on the side of the focus they are on.
    """
    f32 = np.float32
    H, W = opd.shape
    out = np.empty((H, W), f32)
    lim = f32(2.15)
    g1, g2 = f32(0.7071 * 0.5 * gain), f32(0.7071 * 0.5 * 0.35 * gain)
    tie = f32(defocus)
    for y in range(H):
        ya, yb = max(y - 1, 0), min(y + 1, H - 1)
        for x in range(W):
            xa, xb = max(x - 1, 0), min(x + 1, W - 1)
            sh = g1 * (opd[y, xb] - opd[y, xa] + opd[yb, x] - opd[ya, x])
            sh += g2 * (broad[y, xb] - broad[y, xa] + broad[yb, x] - broad[ya, x])
            # Smooth limiter: the condenser aperture averages over many phases
            sh /= math.sqrt(f32(1.0) + (sh / lim) * (sh / lim))
            v = f32(DIC_BG) + f32(DIC_AMPLITUDE) * math.sin(sh)
            v += tie * (opd[y, x] - broad[y, x])
            v *= math.exp(f32(-0.42) * absorb[y, x])
            out[y, x] = min(max(v * light[y, x], f32(0.0)), f32(255.0))
    return out


@njit(cache=True, fastmath=True)
def myosin_sheet(sig, own, edge, env, tex_f, tex_c, belt, pool, width):
    """Junctional belt and cytoplasmic pool of the flat cells (arrays indexed by ``own``)."""
    f32 = np.float32
    H, W = sig.shape
    n = belt.shape[0]
    for y in range(H):
        for x in range(W):
            i = own[y, x]
            if i < 0 or i >= n:
                continue
            tf, tc = tex_f[y, x], tex_c[y, x]
            a = edge[y, x] / width
            line = math.exp(-a * a) * min(max(f32(0.72) + f32(0.42) * tf + f32(0.24) * tc, f32(0.18)), f32(2.2))
            sig[y, x] += belt[i] * line + pool[i] * env[y, x] * (f32(1.0) + f32(0.20) * tc + f32(0.22) * tf)
