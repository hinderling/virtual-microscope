"""Stress granules as liquid condensates that share one pool of G3BP1 with the cytosol.

The whole story follows from a single balance per cell.  Stress lowers the concentration at
which G3BP1 stays dissolved (``csat``).  The cytosol is then supersaturated:

* **assembly**: many tiny granules nucleate all over the cytoplasm and grow by taking protein
  from the cytosol, which visibly dims;
* **coarsening**: as the pool approaches saturation nucleation stops, and the smallest granules
  shrink again in favour of the larger ones (Ostwald ripening);
* **fusion**: granules jiggle in their cytoskeletal cage, now and then travel along microtubules,
  mostly towards the nucleus, touch, stick, flow into each other and slowly round up;
* **dissolution**: once the stress is gone ``csat`` rises above the total concentration; granules
  shrink, the smallest vanish first, and the cytosol brightens again.

Radii start at and return to zero, protein changes hands continuously during fusion, and a
granule disappears only when nothing of it is left, so nothing ever pops in or out.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.stress_granule.cells import (
    AREA, GRID, MTX, MTY, NRX, NX, NY, gau, hit, nucleus_gap, sample_grad, step01, uni,
)

(G_ON, G_X, G_Y, G_R, G_VX, G_VY, G_JX, G_JY, G_TX, G_TY, G_LEFT, G_C2, G_S2, G_C3, G_S3, G_C4,
 G_S4, G_Z, G_AGE, G_ID, G_HOST, G_LOBE, NG) = range(23)

C_CALM, C_STRESS = 1.55, 0.52    # solubility of G3BP1 without and with stress (relative to its total)
CURVE = 0.045                    # extra solubility of small granules (px): drives coarsening
POOL = 0.0098                    # protein in a granule per px^3, relative to a typical cell's total
AREA_REF = 5400.0
R_SEED = 0.10                    # radius at nucleation: far too faint to be seen
RUFFLE = np.array([0.100, 0.100, 0.036, 0.036, 0.018, 0.018])   # shape fluctuations (modes 2..4)


@njit(cache=True)
def advance_granules(g, nuc, geo, inside, ox, oy, dnuc, dcent, stress, sens, pool, light, kin,
                     next_id, h, rs):
    """One substep for all granules.  ``kin``: nucleation, growth, dissolution, r_max, max number.

    ``pool`` receives the dissolved fraction of G3BP1 per cell.  ``light`` weights nucleation
    sites (coarse window per cell) when stress is applied locally with the SLM.
    """
    k_nuc, k_grow, k_diss, r_max, n_max = kin
    a_j = math.exp(-h / 0.8)
    b_j = math.sqrt(1.0 - a_j * a_j)
    a_v = 1.0 - math.exp(-h / 1.0)
    N = g.shape[1]
    for c in range(g.shape[0]):
        cap = AREA_REF / max(geo[c, AREA], 400.0) * POOL
        vol = 0.0
        num = 0
        for m in range(N):
            if g[c, m, G_ON] > 0.0:
                vol += g[c, m, G_R] ** 3
                num += 1
        free = max(1.0 - cap * vol, 0.02)
        pool[c] = free
        csat = C_CALM + (C_STRESS - C_CALM) * stress[c]
        over = free - csat
        # ── nucleation, anywhere in the cytoplasm that is thick enough ──
        if over > 0.0 and num < min(n_max, N):
            rate = k_nuc * sens[c] * over * over * (1.0 - num / n_max)
            tries = 0
            while hit(rs, rate, h) and tries < 6 and num < min(n_max, N):
                tries += 1
                for t in range(12):
                    r = nuc[c, NRX] * (0.95 + 2.5 * uni(rs) ** 1.35)      # densest around the nucleus
                    a = 2.0 * math.pi * uni(rs)
                    x = nuc[c, NX] + 0.35 * nuc[c, MTX] + r * math.cos(a)
                    y = nuc[c, NY] + 0.35 * nuc[c, MTY] + r * math.sin(a)
                    gi, gj = (x - ox[c]) / GRID, (y - oy[c]) / GRID
                    e, ex, ey = sample_grad(inside[c], gi, gj)
                    lit, ex, ey = sample_grad(light[c], gi, gj)
                    gap, ex, ey = nucleus_gap(nuc[c], x, y, 0.8)
                    if gap < 0.0 or uni(rs) > step01((e - 0.35) / 0.6) * lit:
                        continue
                    for m in range(N):
                        if g[c, m, G_ON] == 0.0:
                            for q in range(NG):
                                g[c, m, q] = 0.0
                            g[c, m, G_ON] = 1.0
                            g[c, m, G_X], g[c, m, G_Y] = x, y
                            g[c, m, G_R] = R_SEED
                            g[c, m, G_Z] = 0.9 * gau(rs)
                            g[c, m, G_LEFT] = -14.0 * math.log(1.0 - 0.999 * uni(rs))
                            g[c, m, G_HOST] = -1.0
                            for q in range(6):
                                g[c, m, G_C2 + q] = RUFFLE[q] * gau(rs)
                            next_id[0] += 1
                            g[c, m, G_ID] = next_id[0]
                            break
                    num += 1
                    break
        if num == 0:
            continue
        for m in range(N):
            o = g[c, m]
            if o[G_ON] == 0.0:
                continue
            r = o[G_R]
            # ── exchange with the cytosol ──
            crit = csat * (1.0 + CURVE / max(r, 0.12))
            d = free - crit
            if d > 0.0:
                # Droplets with more mRNA to hold on to grow faster, which keeps their sizes mixed
                rich = (o[G_ID] * 0.6180339887) % 1.0
                rich = 0.35 + 1.75 * rich * rich
                o[G_R] = r + h * k_grow * rich * d / (r + 0.35) * step01((r_max - r) / (0.25 * r_max))
            else:
                o[G_R] = r + h * k_diss * d / (min(r, 1.3) + 0.35)
            o[G_AGE] += h
            if o[G_R] <= 0.05:
                o[G_ON] = 0.0
                continue
            r = o[G_R]
            # ── motion: rattling in the cage, runs along microtubules, slow drift inwards ──
            slow = 1.0 / (0.75 + r)
            o[G_JX] = a_j * o[G_JX] + b_j * 0.58 * slow * gau(rs)
            o[G_JY] = a_j * o[G_JY] + b_j * 0.58 * slow * gau(rs)
            dx, dy = o[G_X] - nuc[c, NX] - nuc[c, MTX], o[G_Y] - nuc[c, NY] - nuc[c, MTY]
            d = math.hypot(dx, dy) + 1e-6
            o[G_LEFT] -= h
            if o[G_LEFT] <= 0.0:
                if o[G_TX] != 0.0 or o[G_TY] != 0.0:
                    o[G_TX] = o[G_TY] = 0.0
                    o[G_LEFT] = -11.0 * math.log(1.0 - 0.999 * uni(rs))
                else:
                    v = 1.9 * (0.4 + uni(rs)) / (0.8 + r)
                    if uni(rs) < 0.20 + 0.75 * step01((d - 10.0) / 30.0):
                        v = -v
                    t = 0.5 * gau(rs)
                    ct, st = math.cos(t), math.sin(t)
                    o[G_TX] = v * (dx * ct - dy * st) / d
                    o[G_TY] = v * (dx * st + dy * ct) / d
                    o[G_LEFT] = 1.5 + 3.5 * uni(rs)
            pull = 0.14 * step01((d - 8.0) / 25.0)
            o[G_VX] += (o[G_TX] - pull * dx / d - o[G_VX]) * a_v
            o[G_VY] += (o[G_TY] - pull * dy / d - o[G_VY]) * a_v
            vx, vy = o[G_VX] + o[G_JX], o[G_VY] + o[G_JY]
            e, ex, ey = sample_grad(inside[c], (o[G_X] - ox[c]) / GRID, (o[G_Y] - oy[c]) / GRID)
            need = 0.55 + 0.12 * min(r, 2.0)
            if e < need:
                # Motors do not carry it through the membrane: it slides along or is pushed back
                q = math.hypot(ex, ey) + 1e-4
                f = 4.0 * (need - e) - min((vx * ex + vy * ey) / q, 0.0) * step01((need - e) / 0.15)
                vx += f * ex / q
                vy += f * ey / q
            # The nucleus is stiffer than a droplet: the granule is held off and flattens against it
            gap, ux, uy = nucleus_gap(nuc[c], o[G_X], o[G_Y], 0.0)
            press = 0.92 * r + 0.25 - gap
            if press > 0.0:
                f = 0.8 * press - min(vx * ux + vy * uy, 0.0) * step01(press / 0.4)
                vx += f * ux
                vy += f * uy
                f = h * 0.22 * min(press / r, 0.6)
                o[G_C2] -= f * (ux * ux - uy * uy)
                o[G_S2] -= f * 2.0 * ux * uy
            # ── shape: relaxes by surface tension, keeps being kneaded by the cytoskeleton ──
            tau = 2.2 + 3.4 * r
            size = r / (r + 0.7)
            q = 1.0 - math.exp(-h / tau)
            for k in range(6):
                s = q if k < 2 else 1.0 - math.exp(-h * (1.5 if k < 4 else 2.0) / tau)
                o[G_C2 + k] += -o[G_C2 + k] * s + RUFFLE[k] * size * gau(rs) * math.sqrt(s * (2.0 - s))
            q = 1.0 - math.exp(-h / 25.0)
            o[G_Z] += -o[G_Z] * q + 0.75 * gau(rs) * math.sqrt(q)
            w = math.exp(-max(gap, 0.0) / 14.0)
            o[G_X] += h * vx + w * dnuc[c, 0] + (1.0 - w) * dcent[c, 0]
            o[G_Y] += h * vy + w * dnuc[c, 1] + (1.0 - w) * dcent[c, 1]
            o[G_HOST] = -1.0
        # ── contacts: attraction at close range, then coalescence ──
        for a in range(N):
            if g[c, a, G_ON] == 0.0:
                continue
            for b in range(a + 1, N):
                if g[c, b, G_ON] == 0.0:
                    continue
                dx, dy = g[c, b, G_X] - g[c, a, G_X], g[c, b, G_Y] - g[c, a, G_Y]
                ra, rb = g[c, a, G_R], g[c, b, G_R]
                reach = 1.05 * (ra + rb) + 1.8
                d2 = dx * dx + dy * dy
                if d2 > reach * reach:
                    continue
                d = math.sqrt(d2) + 1e-6
                both = ra + rb
                small = min(ra, rb)
                # Nascent specks hardly interact, but what is already inside a droplet is swallowed whole
                grip = max(step01((small - 0.25) / 0.35), step01(4.0 - 3.5 * d / max(ra, rb)))
                ux, uy = dx / d, dy / d
                if d < 1.02 * both and small > 0.4:
                    # Wetted droplets hold on to each other: motors no longer pull them apart
                    for m in (a, b):
                        if g[c, m, G_TX] != 0.0 or g[c, m, G_TY] != 0.0:
                            g[c, m, G_LEFT] = min(g[c, m, G_LEFT], 0.3)
                wa = rb ** 2 / (ra ** 2 + rb ** 2)          # the smaller partner moves more
                if d > 0.92 * both:
                    v = 0.55 * step01((reach - d) / (reach - 0.92 * both)) * grip
                else:
                    # Capillary flow: fast for small, slow for large droplets
                    v = (0.20 + 0.62 * (0.92 * both - d) / both) / (0.55 + 0.45 * small) * grip
                v = min(v * h, 0.5 * d)
                g[c, a, G_X] += wa * v * ux
                g[c, a, G_Y] += wa * v * uy
                g[c, b, G_X] -= (1.0 - wa) * v * ux
                g[c, b, G_Y] -= (1.0 - wa) * v * uy
                if d < 0.92 * both:
                    # Protein flows through the neck from the smaller into the larger one
                    i, j, s = (a, b, 1.0) if ra >= rb else (b, a, -1.0)
                    big, tiny = g[c, i], g[c, j]
                    depth = (0.92 * both - d) / (0.92 * both)
                    f = 1.0 - math.exp(-h * grip * 2.6 * depth * depth / (0.6 + 0.4 * tiny[G_R]))
                    dv = f * tiny[G_R] ** 3
                    v0 = big[G_R] ** 3
                    v1 = v0 + dv
                    big[G_R] = v1 ** (1.0 / 3.0)
                    tiny[G_R] = max(tiny[G_R] ** 3 - dv, 0.0) ** (1.0 / 3.0)
                    big[G_X] += s * ux * d * dv / v1
                    big[G_Y] += s * uy * d * dv / v1
                    # The added material sits on one side: elongated first, rounding up later
                    q = 1.1 * dv / v1 * min(d / big[G_R], 1.6) ** 2
                    big[G_C2] += q * (ux * ux - uy * uy)
                    big[G_S2] += q * 2.0 * ux * uy
                    q *= 0.35 * s
                    big[G_C3] += q * (4.0 * ux ** 3 - 3.0 * ux)
                    big[G_S3] += q * (3.0 * uy - 4.0 * uy ** 3)
                    tiny[G_HOST] = big[G_ID]
                    if tiny[G_R] < 0.12:
                        tiny[G_ON] = 0.0
        for m in range(N):
            if g[c, m, G_ON] > 0.0:
                q = math.hypot(g[c, m, G_C2], g[c, m, G_S2])
                if q > 0.42:
                    g[c, m, G_C2] *= 0.42 / q
                    g[c, m, G_S2] *= 0.42 / q


class Granules:
    """All stress granules of a culture (fixed slots per cell)."""

    def __init__(self, n_cells: int, *, max_per_cell: int, radius_range, formation: float,
                 dissolution: float, heterogeneity: float, seed: int):
        self.config = {
            "max_foci_per_cell": max_per_cell, "foci_radius_range": radius_range, "formation_rate": formation,
            "dissolution_rate": dissolution, "heterogeneity": heterogeneity}
        rng = np.random.default_rng(int(seed) * 104729 + 5)
        self.max_per_cell = int(max_per_cell)
        self.g = np.zeros((n_cells, max(self.max_per_cell, 1) + 4, NG))
        self.pool = np.ones(n_cells)
        self.sens = np.clip(1.0 + rng.normal(0.0, heterogeneity, n_cells), 0.25, 1.9)
        self.next_id = np.zeros(1, np.int64)
        self.rs = np.array([(int(seed) * 40503 + 1234567) % 2 ** 63], dtype=np.uint64)
        self.kin = (75.0 * float(formation), 0.22 * math.sqrt(max(formation, 0.0) / 0.42),
                    0.33 * float(dissolution) / 0.09, 0.80 * float(radius_range[1]), self.max_per_cell)

    def advance(self, h, cult, dnuc, dcent, stress, light) -> None:
        advance_granules(self.g, cult.nuc, cult.geo, cult.inside, cult.ox, cult.oy, dnuc, dcent,
                         stress, self.sens, self.pool, light, self.kin, self.next_id, h, self.rs)

    def counts(self) -> np.ndarray:
        return (self.g[..., G_ON] > 0.0).sum(1)
