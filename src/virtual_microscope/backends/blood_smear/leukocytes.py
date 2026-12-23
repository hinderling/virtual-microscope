"""White cells, drawn once at oil-immersion resolution and then reused as sprites.

The features an examiner goes by are built from the inside out: the nucleus is a
union of discs along a chain (lobes, tapering necks, thin filaments), its
chromatin is clumped, blocky or lacy, and the cytoplasm carries the granules,
vacuoles and tint of the cell type. The outline comes from the packed smear, so
dents made by neighbouring red cells are part of it.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .smear import WhiteCell, fast_atan2, outline_radius
from .stain import bump, sstep, tex3

SPRITE_SCALE = 6.4  # pixels per unit
CODE = {"neutrophil": 0, "lymphocyte": 1, "monocyte": 2, "eosinophil": 3, "basophil": 4, "smudge": 5}

# Optical densities (R, G, B)
CHROMATIN = {
    "neutrophil": (0.86, 1.50, 0.58), "lymphocyte": (0.88, 1.42, 0.54), "monocyte": (0.66, 1.16, 0.42),
    "eosinophil": (0.80, 1.36, 0.56), "basophil": (0.62, 1.02, 0.40), "smudge": (0.42, 0.86, 0.32),
}
CYTOPLASM = {
    "neutrophil": (0.040, 0.095, 0.062), "lymphocyte": (0.320, 0.235, 0.055), "monocyte": (0.235, 0.240, 0.125),
    "eosinophil": (0.065, 0.300, 0.300), "basophil": (0.110, 0.185, 0.070), "smudge": (0.0, 0.0, 0.0),
}


# ── Nuclei as chains of discs ────────────────────────────────────────────────

def _relax_lobes(rng, r, R, tight):
    """Lobes of a segmented nucleus: linked like beads, crammed into the cell."""
    n = len(r)
    a0, turn = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1]) * rng.uniform(1.0, 2.4)
    a = a0 + turn * np.arange(n)
    p = np.stack([np.cos(a), np.sin(a)], 1) * R * rng.uniform(0.25, 0.55, (n, 1))
    link = [(r[i] + r[i + 1]) * rng.uniform(*tight) for i in range(n - 1)]
    for _ in range(150):
        f = np.zeros_like(p)
        for i in range(n):
            for j in range(i + 1, n):
                d = p[j] - p[i]
                s = np.hypot(*d) + 1e-6
                if j == i + 1:
                    c = (link[i] - s) * 0.4
                else:
                    c = max(0.0, 1.06 * (r[i] + r[j]) - s) * 0.4
                f[i] -= d / s * c
                f[j] += d / s * c
            s = np.hypot(*p[i]) + 1e-6
            f[i] -= p[i] / s * max(0.0, s + r[i] - 0.84 * R) * 0.6
        p += 0.6 * f
    return p


def _lobed_nucleus(rng, n, fill, R, aspect, tight, filament):
    """Discs (x, y, radius, lobe) of a segmented nucleus."""
    w = rng.uniform(0.75, 1.25, n)
    r = np.sqrt(fill * R * R * w / w.sum())
    p = _relax_lobes(rng, r, R, tight)
    out = []
    for i in range(n):
        nb = [p[j] - p[i] for j in (i - 1, i + 1) if 0 <= j < n]
        t = np.arctan2(*np.sum(nb, 0)[::-1]) if nb and rng.random() < 0.5 else rng.uniform(0, np.pi)
        a = rng.uniform(*aspect)
        big, small = r[i] * np.sqrt(a), r[i] / np.sqrt(a)
        for s in np.linspace(-1, 1, 7):  # an egg rather than an ellipse
            q = small * np.sqrt(max(0.0, 1 - 0.35 * s * s)) * (1 + 0.14 * s)
            out.append((p[i, 0] + np.cos(t) * s * (big - small), p[i, 1] + np.sin(t) * s * (big - small), q, i))
    for i in range(n - 1):
        d = p[i + 1] - p[i]
        side = np.array([-d[1], d[0]]) * rng.normal(0, 0.10)
        f = rng.uniform(*filament)
        for s in np.linspace(0, 1, 26):
            neck = max(r[i] * 0.80 * max(0.0, 1 - s / 0.52) ** 0.75,
                       r[i + 1] * 0.80 * max(0.0, 1 - (1 - s) / 0.52) ** 0.75)
            c = p[i] + d * s + side * np.sin(np.pi * s)
            out.append((c[0], c[1], max(f, neck), i if s < 0.5 else i + 1))
    return np.array(out)


def _sausage(rng, R, thick, arc, span, bulge, wob=0.12):
    """Band or horseshoe: a thick bent rope (bands, monocytes)."""
    a = np.linspace(-0.5, 0.5, 30) * span
    rr = arc * R * (1 + 0.15 * np.sin(2 * a + rng.uniform(0, 6)))
    r = thick * R * (1 + bulge * (2 * np.abs(a / span)) ** 2 + wob * np.sin(4.2 * a + rng.uniform(0, 6)))
    x, y = np.cos(a) * rr, np.sin(a) * rr
    x -= x.mean() * 0.85
    t = rng.uniform(0, 2 * np.pi)
    lobe = np.zeros(30)
    return np.stack([x * np.cos(t) - y * np.sin(t), x * np.sin(t) + y * np.cos(t), r, lobe], 1)


def _nucleus(rng, kind, R):
    if kind == "neutrophil":
        if rng.random() < 0.035:  # band form: not yet segmented
            return _sausage(rng, R, 0.19, 0.50, rng.uniform(3.2, 4.2), 0.12, wob=0.06)
        n = int(rng.choice([2, 3, 4, 5], p=[0.12, 0.42, 0.34, 0.12]))
        return _lobed_nucleus(rng, n, rng.uniform(0.25, 0.33), R, (1.05, 1.75), (1.00, 1.42), (0.26, 0.55))
    if kind == "eosinophil":
        n = 2 if rng.random() < 0.8 else 3
        return _lobed_nucleus(rng, n, rng.uniform(0.24, 0.31), R, (1.05, 1.45), (0.98, 1.22), (0.28, 0.60))
    if kind == "basophil":
        return _lobed_nucleus(rng, int(rng.integers(2, 4)), 0.34, R, (1.0, 1.5), (0.70, 0.95), (0.8, 1.4))
    if kind == "monocyte":
        style = rng.random()
        if style < 0.45:  # kidney
            return _sausage(rng, R, rng.uniform(0.33, 0.39), 0.30, rng.uniform(1.8, 2.6), 0.06)
        if style < 0.8:  # horseshoe
            return _sausage(rng, R, rng.uniform(0.25, 0.30), 0.43, rng.uniform(3.0, 4.1), 0.16)
        return _sausage(rng, R, rng.uniform(0.30, 0.35), 0.36, rng.uniform(2.6, 3.4), 0.10, wob=0.24)  # folded over itself
    # lymphocyte: round, often with a shallow dent
    r = R * (rng.uniform(0.75, 0.86) if R < 8.4 else rng.uniform(0.62, 0.74))
    t, off = rng.uniform(0, 2 * np.pi), (0.95 * R - r) * rng.uniform(0.3, 0.85)
    cx, cy = off * np.cos(t), off * np.sin(t)
    dent = rng.uniform(0.0, 0.22) * r
    u = rng.uniform(0, 2 * np.pi)
    return np.array([(cx + np.cos(u + a) * dent, cy + np.sin(u + a) * dent, r - dent * 0.7, 0)
                     for a in (0.0, 1.3, 2.6, 3.9, 5.0)])


@njit(cache=True, nogil=True)
def _scatter(seed, n_try, R, rlo, rhi, gap, discs, over_nucleus, n_max, clump, inset):
    """Granule positions by dart throwing: x, y, r, tone."""
    np.random.seed(seed)
    out = np.empty((n_max, 4))
    m = 0
    rm = 0.0
    for k in range(R.shape[1]):
        rm = max(rm, R[0, k])
    cx = np.random.uniform(-0.5, 0.5, 5) * rm
    cy = np.random.uniform(-0.5, 0.5, 5) * rm
    for _ in range(n_try):
        if m == n_max:
            break
        x, y = np.random.uniform(-rm, rm), np.random.uniform(-rm, rm)
        if np.random.random() < clump:
            q = np.random.randint(5)
            x, y = cx[q] + np.random.normal(0, 0.28 * rm), cy[q] + np.random.normal(0, 0.28 * rm)
        r = rlo + (rhi - rlo) * np.random.random() ** 1.3
        rho = np.sqrt(x * x + y * y)
        if rho + inset * r > outline_radius(R, 0, fast_atan2(y, x)):
            continue
        s = -1e9
        for k in range(len(discs)):
            s = max(s, discs[k, 2] - np.hypot(x - discs[k, 0], y - discs[k, 1]))
        if s > 0.0 and np.random.random() > over_nucleus:
            continue
        ok = True
        for k in range(m):
            if (out[k, 0] - x) ** 2 + (out[k, 1] - y) ** 2 < (gap * (out[k, 2] + r)) ** 2:
                ok = False
                break
        if ok:
            out[m, 0], out[m, 1], out[m, 2] = x, y, r
            out[m, 3] = min(1.35, max(0.6, np.random.normal(1.0, 0.16)))
            m += 1
    return out[:m]


# ── Drawing ──────────────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def _paint(out, scale, code, R, discs, n_lobes, holes, chrom, cyto, T, tu, tv, cs, sn, dense):
    """Fill one sprite (centre in the middle) with cytoplasm and nucleus."""
    n = out.shape[0]
    aa = 0.5 / scale
    depth = np.empty(max(1, n_lobes))
    n_edge = 1.7 if code == 4 else 0.48
    for iy in range(n):
        y = (iy + 0.5 - 0.5 * n) / scale
        for ix in range(n):
            x = (ix + 0.5 - 0.5 * n) / scale
            r = np.sqrt(x * x + y * y)
            Rt = outline_radius(R, 0, fast_atan2(y, x))
            s = Rt - r
            if s < -2.0:
                continue
            u, v = (x * cs - y * sn), (x * sn + y * cs)
            c1, g1, f1 = tex3(T, tu + u * 8.0, tv + v * 8.0)
            if code == 5:  # smudge cell: a burst nucleus, its chromatin dragged out into a net
                b1, _, _ = tex3(T, tu + 300.0 + u * 1.6, tv + 40.0 + v * 3.6)
                c2, _, _ = tex3(T, tv + u * 2.4 + 2.0 * b1, tu + v * 5.4)
                a = sstep(-0.10, 1.25, s / (0.55 * Rt) + 0.30 * b1 + 0.16 * c2)
                net = sstep(-1.6, 1.5, 0.75 * c2 + 0.45 * c1 + 0.20 * g1 + 0.8 * s / Rt - 0.2)
                m = a * (0.34 + 0.62 * net) * (1.0 + 0.05 * g1)
                for q in range(3):
                    out[iy, ix, q] = m * chrom[q]
                out[iy, ix, 3] = 0.35 * m
                out[iy, ix, 5] = 0.75 * m
                continue

            b1, _, _ = tex3(T, tu + 300.0 + u * 3.2, tv + 40.0 + v * 3.2)
            b2, _, _ = tex3(T, tu + 90.0 + u * 3.2, tv + 330.0 + v * 3.2)

            # -- cytoplasm
            ragged = 0.32 * b1 + 0.08 * c1 if code == 2 else 0.18 * b1 + 0.04 * c1
            a = sstep(0.0, 1.0, (s + ragged + aa) / (1.15 if code == 2 else 0.75))
            rho = min(1.0, r / Rt)
            _, g3, f3 = tex3(T, tv + u * 11.0, tu + v * 11.0)

            # -- nucleus: warped union of discs
            wx = x + 0.24 * b1 + 0.06 * c1
            wy = y + 0.24 * b2 - 0.06 * c1
            c2, g2, _ = tex3(T, tu + 200.0 + u * 12.0, tv + 90.0 + v * 12.0)
            for q in range(n_lobes):
                depth[q] = -1e9
            for k in range(len(discs)):
                dx, dy = wx - discs[k, 0], wy - discs[k, 1]
                d = discs[k, 2] - np.sqrt(dx * dx + dy * dy)
                q = int(discs[k, 3])
                h = 0.5 + 0.5 * (d - depth[q]) / 0.55  # smooth union
                if h >= 1.0:
                    depth[q] = d
                elif h > 0.0:
                    depth[q] = depth[q] + (d - depth[q]) * h + 0.55 * h * (1.0 - h)
            sd = -1e9
            pile = 0.0
            for q in range(n_lobes):
                sd = max(sd, depth[q])
                pile += sstep(-0.1, 1.6, depth[q])
            nuc = sstep(0.0, 1.0, (sd + aa) / n_edge)

            m = 1.0
            if nuc > 0.0:
                if code == 1:  # lymphocyte: smooth dark blocks, narrow pale rifts
                    c = sstep(-1.9, 1.0, 0.85 * c2 + 0.45 * c1 + 0.30 * g2)
                    m = 0.62 + 0.42 * c + 0.05 * b1 + 0.035 * g1
                elif code == 2:  # monocyte: lacy strands and long soft folds
                    c3, _, _ = tex3(T, tv + u * 3.6 + 6.0 * b1, tu + v * 3.6 + 6.0 * b2)
                    strand = 1.0 - min(1.0, abs(0.8 * c2 + 0.5 * g2) * 0.75)
                    fold = 1.0 - min(1.0, abs(c3) * 2.0)
                    m = 0.66 + 0.24 * strand + 0.22 * fold * fold + 0.09 * c1 + 0.05 * g1
                elif code == 4:
                    m = 0.80 + 0.10 * c2 + 0.08 * b1
                else:  # granulocytes: coarse dark clumps with paler violet between them
                    c = sstep(-1.5, 1.3, 0.80 * c2 + 0.45 * c1 + 0.42 * g2)
                    m = 0.56 + 0.52 * c + 0.04 * g1
                m *= 1.0 + 0.10 * bump((sd - 0.55) / 0.45)  # chromatin lines the envelope
                m *= 0.90 + 0.16 * min(pile, 2.4) - 0.06
                m *= dense

            base = 1.0
            extra = 0.0  # fine purple-pink granules
            if code == 0:
                base = 1.0 + 0.16 * c1 + 0.12 * g1
                extra = 0.17 * sstep(-0.4, 1.9, g3 + 0.4 * f3) + 0.16 * sstep(1.3, 2.4, g3)
            elif code == 1:
                base = (0.66 + 0.55 * rho * rho) * (1.0 + 0.10 * c1 + 0.05 * g1)
                base *= 1.0 - 0.45 * bump((sd + 0.55) / 0.55)
            elif code == 2:
                base = (1.0 - 0.42 * sstep(0.72, 1.0, rho)) * (1.0 + 0.07 * c1 + 0.10 * g1 + 0.08 * g3)
                extra = 0.075 * sstep(0.5, 2.0, g3)
            elif code == 3 or code == 4:
                base = 1.0 + 0.2 * c1
            for k in range(len(holes)):  # vacuoles
                d = holes[k, 2] - np.hypot(x - holes[k, 0], y - holes[k, 1])
                if d > -0.6:
                    base *= 1.0 - 0.88 * sstep(-0.12, 0.38, d)
                    base += 0.12 * bump((d + 0.18) / 0.22)
            for q in range(3):
                tone = (0.55, 1.0, 0.36)[q]
                cy = a * (base * cyto[q] + extra * tone)
                out[iy, ix, q] = cy * (1.0 - 0.6 * nuc) + nuc * m * chrom[q]
            out[iy, ix, 3] = a * (0.34 + 0.05 * g1 + 0.7 * extra) + 0.34 * nuc * m
            out[iy, ix, 4] = 0.34 * a * bump((s - 0.45) / 0.65) + 0.07 * a * (1.0 + 0.3 * g1)
            out[iy, ix, 5] = nuc * m


@njit(cache=True, nogil=True)
def _paint_granules(out, scale, gr, od, blend, soft, glint, rough, T):
    """Coarse granules. Packed eosinophil granules share walls (max), loose ones add up."""
    n = out.shape[0]
    aa = 0.5 / scale
    for k in range(len(gr)):
        gx, gy, r, tone = gr[k, 0], gr[k, 1], gr[k, 2], gr[k, 3]
        m = r * (1.0 + 1.5 * rough) + aa
        for iy in range(max(0, int((gy - m) * scale + 0.5 * n)), min(n, int((gy + m) * scale + 0.5 * n) + 1)):
            y = (iy + 0.5 - 0.5 * n) / scale - gy
            for ix in range(max(0, int((gx - m) * scale + 0.5 * n)), min(n, int((gx + m) * scale + 0.5 * n) + 1)):
                x = (ix + 0.5 - 0.5 * n) / scale - gx
                d = np.sqrt(x * x + y * y)
                if rough > 0.0:  # granules are lumps, not balls
                    c1, _, _ = tex3(T, ix * 9.0 / scale + 77.0 * tone, iy * 9.0 / scale)
                    d += rough * r * c1
                e = sstep(0.0, 1.0, (r - d + aa) / (soft * r + aa))
                if e <= 0.0:
                    continue
                e *= tone * (1.0 - glint * bump(np.hypot(x + 0.25 * r, y + 0.25 * r) / (0.38 * r)))
                for q in range(3):
                    v = e * od[q]
                    old = out[iy, ix, q]
                    out[iy, ix, q] = max(old, v) + blend * min(old, v)
                out[iy, ix, 3] += 0.30 * e


def paint_white_cell(w: WhiteCell, T: np.ndarray) -> np.ndarray:
    """Return the (n, n, 6) dye sprite of one white cell at SPRITE_SCALE."""
    rng = np.random.default_rng(w.seed)
    R = w.R[None].astype(np.float32)
    n = 2 * int(np.ceil((float(R.max()) + 1.6) * SPRITE_SCALE))
    out = np.zeros((n, n, 6), np.float32)
    code = CODE[w.kind]
    size = float(w.radius)
    discs = _nucleus(rng, w.kind, size) if code != 5 else np.zeros((0, 4))
    n_lobes = int(discs[:, 3].max()) + 1 if len(discs) else 0
    holes = np.zeros((0, 3))
    if w.kind == "monocyte" and rng.random() < 0.8:
        g = _scatter(int(rng.integers(1 << 30)), 400, R * 0.93, 0.28, 0.95, 1.05, discs, 0.06, int(rng.integers(2, 11)), 0.6, 1.0)
        holes = g[:, :3].copy()
    t = rng.uniform(0, 2 * np.pi)
    stain = rng.normal(1.0, 0.05)
    _paint(out, SPRITE_SCALE, code, R, discs, n_lobes, holes,
           np.array(CHROMATIN[w.kind]) * stain, np.array(CYTOPLASM[w.kind]) * rng.normal(1.0, 0.10), T,
           rng.uniform(0, 512), rng.uniform(0, 512), np.cos(t), np.sin(t), rng.normal(1.0, 0.04))
    seed = int(rng.integers(1 << 30))
    if w.kind == "eosinophil":
        g = _scatter(seed, 9000, R, 0.46, 0.74, 0.66, discs, 0.14, 420, 0.0, 1.05)
        _paint_granules(out, SPRITE_SCALE, g, np.array([0.105, 0.520, 0.590]) * rng.normal(1.0, 0.06), 0.35, 0.9, 0.10, 0.10, T)
    elif w.kind == "basophil":
        g = _scatter(seed, 2600, R, 0.50, 1.15, 0.34, discs, 0.9, int(rng.integers(95, 160)), 0.5, 0.9)
        g[:, 3] *= np.where(rng.random(len(g)) < 0.18, 0.30, 1.0)  # washed out: they dissolve in water
        _paint_granules(out, SPRITE_SCALE, g, np.array([0.92, 1.45, 0.58]), 0.22, 0.75, 0.0, 0.26, T)
    elif w.kind == "lymphocyte" and size > 8.4:  # large lymphocyte: a few azurophilic granules
        g = _scatter(seed, 200, R * 0.92, 0.18, 0.34, 1.5, discs, 0.0, int(rng.integers(2, 12)), 0.3, 1.0)
        _paint_granules(out, SPRITE_SCALE, g, np.array([0.42, 0.80, 0.20]), 0.5, 0.9, 0.0, 0.1, T)
    return out
