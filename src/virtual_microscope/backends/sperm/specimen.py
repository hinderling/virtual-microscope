"""What is in the drop: individual sperm, leukocytes, a clump, flocs and fine debris.

Builds the state and parameter arrays of :mod:`.physics` and the appearance tables of
:mod:`.render` from one seed.  No two heads are alike: size, taper, skew, vacuoles, residual
cytoplasm and staining vary, and the usual share of cells is misshapen, bent, coiled or dead.
"""

from __future__ import annotations

import numpy as np

from virtual_microscope.backends.sperm import physics as ph

# ── Appearance columns per sperm ─────────────────────────────────────────────
(MTAPER, MBASE, MSKEW, MC2, MP2, MC3, MP3, MV1A, MV1B, MV1R, MV2A, MV2B, MV2R,
 MDROP, MDROPR, MDAPI, MHEAD, MTAIL, MACRO, MBEAD, MTWIN) = range(21)
N_MORPH = 21

# ── Appearance points of passive bodies ──────────────────────────────────────
(CX, CY, CZ, CMASS, CSIG, CWOB, CFRQ, CPHA, CDNA) = range(9)
N_CLOUD = 9

GOLDEN = np.pi * (3.0 - np.sqrt(5.0))


def _disc(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Even, lattice-free covering of the unit disc (sunflower spiral)."""
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n)
    return r * np.cos(i * GOLDEN), r * np.sin(i * GOLDEN)


def _assign_classes(n: int, fractions, rng) -> np.ndarray:
    fr = np.asarray(fractions, dtype=np.float64)
    fr = fr / fr.sum()
    counts = np.floor(fr * n).astype(int)
    if n >= 8:
        counts = np.maximum(counts, 1)
    counts[0] += n - int(counts.sum())
    sub = np.repeat(np.arange(4), np.maximum(counts, 0))[:n]
    rng.shuffle(sub)
    return sub


def build_sperm(n, rng, head_length, head_width, tail_length, beat_hz, wavelength, amplitude_scale,
                fractions, period, half_z, clump_xy=None, spread=None):
    """Return ``(S, P, M)``: state, physical parameters and appearance of ``n`` sperm."""
    S = np.zeros((n, ph.N_STATE))
    P = np.zeros((n, ph.N_PARAM))
    M = np.zeros((n, N_MORPH))
    sub = _assign_classes(n, fractions, rng)
    P[:, ph.PSUB] = sub

    # ── Form ──
    P[:, ph.PHL] = head_length * np.clip(rng.normal(1.0, 0.055, n), 0.86, 1.16)
    P[:, ph.PHW] = head_width * np.clip(rng.normal(1.0, 0.06, n), 0.84, 1.18)
    P[:, ph.PTL] = tail_length * np.clip(rng.normal(1.0, 0.05, n), 0.86, 1.13)
    M[:, MTAPER] = rng.normal(0.13, 0.05, n)
    M[:, MBASE] = rng.uniform(0.02, 0.26, n)
    M[:, MSKEW] = rng.normal(0.0, 0.035, n)
    M[:, MC2] = np.abs(rng.normal(0.0, 0.018, n))
    M[:, MC3] = np.abs(rng.normal(0.0, 0.022, n))
    M[:, MP2] = rng.uniform(0, 2 * np.pi, n)
    M[:, MP3] = rng.uniform(0, 2 * np.pi, n)
    for a, b, r, chance in ((MV1A, MV1B, MV1R, 0.45), (MV2A, MV2B, MV2R, 0.15)):
        has = rng.random(n) < chance
        M[:, a] = rng.uniform(-0.35, 0.6, n)
        M[:, b] = rng.uniform(-0.45, 0.45, n)
        M[:, r] = np.where(has, rng.uniform(0.10, 0.22, n), 0.0)
    M[:, MDAPI] = np.clip(np.exp(rng.normal(0.0, 0.16, n)), 0.68, 1.45)
    M[:, MHEAD] = 1.0
    M[:, MTAIL] = 1.0
    M[:, MACRO] = rng.uniform(0.78, 0.98, n)      # reacted acrosomes are thinner
    M[:, MBEAD] = rng.uniform(0, 2 * np.pi, n)
    # Residual cytoplasm: at the neck or slipped down to the end of the midpiece.
    drop = rng.random(n)
    M[:, MDROP] = np.where(drop < 0.06, 0.030, np.where(drop < 0.15, 0.20, -1.0))
    M[:, MDROPR] = rng.uniform(0.75, 1.35, n)

    # Misshapen heads: tapered, round, swollen, amorphous.
    odd = rng.random(n)
    for i in np.flatnonzero(odd < 0.13):
        kind = rng.integers(4)
        if kind == 0:
            P[i, ph.PHW] *= 0.72
            P[i, ph.PHL] *= 1.10
            M[i, MTAPER] = 0.30
        elif kind == 1:
            P[i, ph.PHL] *= 0.74
            M[i, MTAPER], M[i, MACRO] = 0.02, 1.0
        elif kind == 2:
            P[i, ph.PHL] *= 1.17
            P[i, ph.PHW] *= 1.20
        else:
            M[i, MC2], M[i, MC3] = rng.uniform(0.06, 0.12), rng.uniform(0.07, 0.14)
            M[i, MSKEW] = rng.normal(0.0, 0.10)

    # ── Beat ──
    waves = tail_length / max(wavelength, 1e-3)
    P[:, ph.PH2] = rng.uniform(0.04, 0.14, n)
    P[:, ph.PHS] = rng.uniform(0.75, 1.15, n)
    P[:, ph.PZP] = np.clip(rng.normal(0.0, 1.9, n) + np.where(rng.random(n) < 0.18, rng.choice([-5.0, 5.0], n), 0.0),
                           -half_z + 2.5, half_z - 2.5)
    for c, lo, hi in ((ph.PW1, 0.5, 1.4), (ph.PW2, 1.6, 3.6), (ph.PW3, 0.7, 2.2)):
        P[:, c] = rng.uniform(lo, hi, n)
    for c in (ph.PQ1, ph.PQ2, ph.PQ3):
        P[:, c] = rng.uniform(0, 2 * np.pi, n)
    side = rng.choice([-1.0, 1.0], n)
    P[:, ph.PFR] = beat_hz * rng.uniform(0.84, 1.20, n)
    P[:, ph.PWN] = waves * rng.uniform(0.92, 1.10, n)
    P[:, ph.PAM] = 0.80 * amplitude_scale * rng.uniform(0.86, 1.12, n)
    P[:, ph.PCB] = rng.normal(0.0, 0.10, n)
    P[:, ph.PEL] = rng.uniform(0.10, 0.24, n)
    P[:, ph.PRR] = side * rng.uniform(2.0, 4.0, n)

    # A few straight swimmers glide flat along the glass without rolling.
    flat = (sub == ph.SUBPOP_PROGRESSIVE) & (rng.random(n) < 0.14)
    P[flat, ph.PRR] *= 0.05
    P[flat, ph.PFL] = 14.0
    P[flat, ph.PEL] = 0.05
    P[flat, ph.PCB] *= 0.5

    c = sub == ph.SUBPOP_HYPERACTIVATED
    P[c, ph.PFR] *= 1.05
    P[c, ph.PAM] *= 1.02
    P[c, ph.PRR] *= 0.14

    c = sub == ph.SUBPOP_CIRCULAR
    k = int(c.sum())
    P[c, ph.PFR] *= rng.uniform(0.72, 0.98, k)
    P[c, ph.PAM] *= rng.uniform(0.72, 0.92, k)
    P[c, ph.PCB] = side[c] * rng.uniform(0.85, 1.35, k)
    P[c, ph.PRR] *= 0.05
    P[c, ph.PFL] = 16.0
    P[c, ph.PEL] = 0.05

    for i in np.flatnonzero(sub == ph.SUBPOP_IMMOTILE):
        P[i, ph.PRR] *= 0.02
        P[i, ph.PFR] *= 0.45
        P[i, ph.PZP] = np.clip(rng.normal(-2.0, 3.2), -half_z + 1.6, half_z - 2.5)
        fate = rng.random()
        if fate < 0.32:                                     # twitching in place
            P[i, ph.PTW] = 1.0
            P[i, ph.PAM] *= rng.uniform(0.30, 0.55)
            P[i, ph.PCB] = rng.normal(0.0, 0.5)
            continue
        P[i, ph.PAM] = P[i, ph.PFR] = P[i, ph.PRR] = 0.0
        P[i, ph.PCB] = 0.0
        P[i, ph.PC0] = rng.normal(0.0, 0.8)                 # dead: a relaxed, irregular curve
        P[i, ph.PC1] = rng.normal(0.0, 0.32)
        if fate < 0.52:                                     # coiled tail
            P[i, ph.PC0] = side[i] * rng.uniform(7.5, 11.5)
            P[i, ph.PC1] = rng.normal(0.0, 0.25)
        elif fate < 0.66:                                   # broken neck
            P[i, ph.PNK] = side[i] * rng.uniform(1.0, 2.3)
        elif fate < 0.76:                                   # loose head
            P[i, ph.PTL] = 2.5
            P[i, ph.PC0] = P[i, ph.PC1] = 0.0
            M[i, MTAIL] = 0.0
            M[i, MDROP] = -1.0
    # Some live cells carry a bent neck too; they swim in tight, odd arcs.
    bent = (sub != ph.SUBPOP_IMMOTILE) & (rng.random(n) < 0.035)
    P[bent, ph.PNK] = side[bent] * rng.uniform(0.5, 1.1, int(bent.sum()))

    # Double heads (1) and double tails (2): rare, and memorable when a student finds one.
    if n >= 24:
        ok = np.flatnonzero((sub != ph.SUBPOP_CIRCULAR) & (P[:, ph.PNK] == 0.0) & (P[:, ph.PTL] > 20.0)
                            & (np.abs(P[:, ph.PC0]) < 3.0) & (P[:, ph.PFL] == 0.0))
        picked = rng.permutation(ok)[:2 * max(1, n // 80)]
        M[picked, MTWIN] = 1.0 + np.arange(len(picked)) % 2

    # ── Where they are ──
    lo, hi = (0.0, period) if period > 0.0 else spread
    pos = np.empty((n, 2))
    gap = min(20.0, 0.45 * (hi - lo) / max(np.sqrt(n), 1.0))
    for i in range(n):
        for _ in range(16):
            cand = rng.uniform(lo, hi, 2)
            if i == 0 or np.min(((pos[:i] - cand) ** 2).sum(axis=1)) > gap * gap:
                break
        pos[i] = cand
    S[:, ph.SX:ph.SY + 1] = pos
    S[:, ph.SZ] = P[:, ph.PZP]
    S[:, ph.STH] = rng.uniform(0, 2 * np.pi, n)
    S[:, ph.SRO] = np.where(P[:, ph.PFL] > 0.0, 0.0, rng.uniform(0, 2 * np.pi, n))
    S[:, ph.SPH] = rng.uniform(0, 2 * np.pi, n)
    S[:, ph.SAM] = np.where(P[:, ph.PTW] > 0, 0.0, P[:, ph.PAM])
    S[:, ph.SFR] = P[:, ph.PFR]
    S[:, ph.SCB] = P[:, ph.PCB]
    S[:, ph.SRR] = P[:, ph.PRR] * 2 * np.pi
    S[:, ph.SATT] = ph.FREE

    # ── Stuck cells: a few glued head-first to each clump, a few to the glass ──
    swimmers = list(np.flatnonzero((sub == ph.SUBPOP_PROGRESSIVE) & (P[:, ph.PNK] == 0.0)))
    if clump_xy is not None and n >= 24:
        for b, x, y, z, rad in clump_xy:
            # Never a neat star: cells crowd on one side, at different depths and slants.
            k = int(rng.integers(3, 6))
            ang = rng.uniform(0, 2 * np.pi)
            for j in range(k):
                if len(swimmers) < 6:
                    break
                i = swimmers.pop()
                ang += rng.uniform(0.35, 0.85) if rng.random() < 0.6 else rng.uniform(1.3, 2.6)
                r0 = rad * rng.uniform(0.45, 1.05)
                hz = rng.uniform(-2.2, 2.2)
                P[i, ph.PSLT] = rng.normal(0.0, 0.55)
                r = r0 + 0.27 * P[i, ph.PHL]
                S[i, ph.SX], S[i, ph.SY] = x + r * np.cos(ang), y + r * np.sin(ang)
                S[i, ph.SZ] = z + hz
                P[i, ph.PZP] = z + hz
                S[i, ph.STH] = ang + np.pi + P[i, ph.PSLT]
                S[i, ph.SATT], S[i, ph.SATW] = b, 1.0
                S[i, ph.SAX], S[i, ph.SAY], S[i, ph.SAZ] = r0, ang, hz
                S[i, ph.STIM] = 250.0 * rng.uniform(1.0, 8.0)
                S[i, ph.SRO] = 0.0
        for j in range(max(1, n // 45)):
            if len(swimmers) < 6:
                break
            i = swimmers.pop()
            z = -half_z + 1.4
            S[i, ph.SZ] = P[i, ph.PZP] = z
            S[i, ph.SRO] = 0.0
            S[i, ph.SATT], S[i, ph.SATW] = ph.STUCK_TO_GLASS, 1.0
            S[i, ph.SAX] = S[i, ph.SX] + 0.27 * P[i, ph.PHL] * np.cos(S[i, ph.STH])
            S[i, ph.SAY] = S[i, ph.SY] + 0.27 * P[i, ph.PHL] * np.sin(S[i, ph.STH])
            S[i, ph.SAZ] = z
            S[i, ph.STIM] = 100.0 * rng.uniform(1.0, 9.0)
    return S, P, M


def _leukocyte(rng, rad):
    """Granular cell with a lobed nucleus, or a smooth immature germ cell with round nuclei."""
    rows = []
    x, y = _disc(170)
    thick = 2.0 * np.sqrt(np.maximum(1.0 - x * x - y * y, 0.02)) * rad
    granular = rng.random() < 0.65
    dens = 0.19 if granular else 0.21
    area = np.pi * rad * rad / len(x)
    for a, b, t in zip(x, y, thick):
        rows.append((a * rad, b * rad, 0.0, dens * t * area, 0.62, 0.0, 0.0, 0.0, 0.0))
    for a in np.arange(60) * 2 * np.pi / 60:
        rows.append((0.965 * rad * np.cos(a), 0.965 * rad * np.sin(a), 0.0, 0.10, 0.30, 0.0, 0.0, 0.0, 0.0))
    for _ in range(int(rng.integers(90, 130)) if granular else int(rng.integers(14, 30))):
        r, a = rad * 0.88 * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
        h = rng.uniform(-0.55, 0.55) * np.sqrt(max(rad * rad - r * r, 0.1))
        rows.append((r * np.cos(a), r * np.sin(a), h, rng.lognormal(np.log(0.13), 0.55), rng.uniform(0.14, 0.34),
                     rng.uniform(0.12, 0.38), rng.uniform(5.0, 22.0), rng.uniform(0, 2 * np.pi), 0.0))
    # Nucleus: visible in DAPI, a faint smoother area in phase contrast.
    if granular:
        lobes, a0 = [], rng.uniform(0, 2 * np.pi)
        for j in range(int(rng.integers(2, 5))):
            a = a0 + j * rng.uniform(1.1, 1.5)
            lobes.append((0.42 * rad * np.cos(a), 0.42 * rad * np.sin(a), rad * rng.uniform(0.24, 0.32)))
    else:
        lobes = [(rng.normal(0, 0.12) * rad, rng.normal(0, 0.12) * rad, rad * rng.uniform(0.50, 0.62))]
        if rng.random() < 0.4:
            d = 0.42 * rad
            lobes = [(d, 0.0, 0.36 * rad), (-d, 0.1 * rad, 0.36 * rad)]
    for lx, ly, lr in lobes:
        k = max(14, int(16 * lr * lr))
        u, v = _disc(k)
        for a, b in zip(u, v):
            t = np.sqrt(max(1.0 - a * a - b * b, 0.05))
            rows.append((lx + a * lr, ly + b * lr, rng.normal(0, 0.4), 0.02 * t, 0.42, 0.0, 0.0, 0.0,
                         1.5 * t * lr * np.pi * lr * lr / k))
    return rows


def _clump(rng, rad):
    """Strands of mucus and residual cytoplasm matted with granules."""
    rows = []
    for _ in range(int(rng.integers(3, 6))):
        a, r = rng.uniform(0, 2 * np.pi), rad * rng.uniform(0.0, 0.55)
        x, y, turn = r * np.cos(a), r * np.sin(a), rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.integers(14, 30))):
            turn += rng.normal(0, 0.35)
            x, y = x + 0.42 * np.cos(turn), y + 0.42 * np.sin(turn)
            if np.hypot(x, y) > rad * 1.12:
                turn += 1.2
            rows.append((x, y, rng.normal(0, 0.9), rng.uniform(0.10, 0.45), rng.uniform(0.35, 0.95),
                         0.0, 0.0, 0.0, 0.0))
    for _ in range(int(rng.integers(16, 30))):
        r, a = rad * np.sqrt(rng.random()) * 1.05, rng.uniform(0, 2 * np.pi)
        rows.append((r * np.cos(a), r * np.sin(a), rng.normal(0, 1.0), rng.lognormal(np.log(0.35), 0.6),
                     rng.uniform(0.18, 0.5), rng.uniform(0.03, 0.10), rng.uniform(3.0, 9.0),
                     rng.uniform(0, 2 * np.pi), 0.0))
    return rows


def _floc(rng, rad):
    rows = []
    x = y = 0.0
    turn = rng.uniform(0, 2 * np.pi)
    for _ in range(int(rng.integers(6, 6 + int(7 * rad)))):
        turn += rng.normal(0, 1.1)
        x, y = x + rng.uniform(0.2, 0.7) * np.cos(turn), y + rng.uniform(0.2, 0.7) * np.sin(turn)
        if np.hypot(x, y) > rad:
            x, y = 0.5 * x, 0.5 * y
        rows.append((x, y, rng.normal(0, 0.5), rng.uniform(0.06, 0.55), rng.uniform(0.15, 0.45),
                     rng.uniform(0.0, 0.08), rng.uniform(4.0, 12.0), rng.uniform(0, 2 * np.pi),
                     0.5 if rng.random() < 0.05 else 0.0))
    return rows


def _squame(rng):
    """Shed squamous epithelial cell: a wide, wafer-thin polygon lying on the slide.

    Folded borders, a small dense nucleus and scattered granules; the film itself hardly shows.
    """
    rows = []
    rad = rng.uniform(20.0, 27.0)
    k = int(rng.integers(5, 8))
    corner = (np.arange(k) + rng.uniform(-0.28, 0.28, k)) * 2 * np.pi / k
    far = rad * rng.uniform(0.80, 1.18, k)
    px, py = far * np.cos(corner), far * np.sin(corner)
    # Border: sides sag between the corners, corners are rounded, folds are uneven.
    t = np.linspace(0.0, k, 40 * k, endpoint=False)
    i, f = t.astype(int), t % 1.0
    sag = 1.0 - rng.uniform(0.04, 0.16, k)[i] * np.sin(np.pi * f)
    bx = ((1 - f) * px[i] + f * px[(i + 1) % k]) * sag
    by = ((1 - f) * py[i] + f * py[(i + 1) % k]) * sag
    soft = np.exp(-0.5 * (np.arange(-18, 19) / 6.0) ** 2)
    soft /= soft.sum()
    bx, by = (np.convolve(np.r_[v[-18:], v, v[:18]], soft, "valid") for v in (bx, by))
    wander = np.convolve(rng.standard_normal(len(t) + 24), np.ones(25) / 5.0, "valid")
    bx, by = bx + 0.45 * wander, by + 0.45 * np.roll(wander, 60)
    fold = np.clip(0.55 + 0.75 * np.convolve(rng.standard_normal(len(t) + 28), np.ones(29) / 5.4, "valid"), 0.10, 1.9)
    step = np.hypot(np.diff(bx, append=bx[:1]), np.diff(by, append=by[:1]))
    for x, y, m, d in zip(bx, by, fold, step):
        rows.append((x, y, 0.35 * m, 0.20 * m * d, 0.34, 0.0, 0.0, 0.0, 0.0))
    # Creases running inwards from the border.
    for _ in range(int(rng.integers(4, 8))):
        j = int(rng.integers(len(t)))
        x, y = bx[j], by[j]
        turn = np.arctan2(-y, -x) + rng.normal(0, 0.8)
        n = int(rng.integers(18, 52))
        for q in range(n):
            turn += rng.normal(0, 0.07)
            x, y = x + 0.36 * np.cos(turn), y + 0.36 * np.sin(turn)
            rows.append((x, y, 0.2, 0.065 * np.sin(np.pi * (q + 0.5) / n), 0.30, 0.0, 0.0, 0.0, 0.0))
    for _ in range(int(rng.integers(140, 220))):
        j, r = int(rng.integers(len(t))), np.sqrt(rng.random()) * 0.94
        rows.append((bx[j] * r, by[j] * r, rng.uniform(-0.1, 0.4), rng.lognormal(np.log(0.040), 0.7),
                     rng.uniform(0.15, 0.40), 0.0, 0.0, 0.0, 0.0))
    ox, oy, a0 = *(rng.normal(0, 0.10, 2) * rad), rng.uniform(0, np.pi)
    x, y = _disc(90)
    for a, b in zip(3.9 * x, 2.9 * y):
        u, v = ox + a * np.cos(a0) - b * np.sin(a0), oy + a * np.sin(a0) + b * np.cos(a0)
        bump = 1.0 + 0.4 * rng.standard_normal()
        rows.append((u, v, 0.4, 0.062 * bump, 0.42, 0.0, 0.0, 0.0, 0.36))
    return rows


def build_bodies(rng, period, spread, half_z, view_centre, n_sperm):
    """Return ``(B, cloud, start)``: body states and their appearance points (CSR layout)."""
    lo, hi = (0.0, period) if period > 0.0 else spread
    fields = ((hi - lo) / 512.0) ** 2
    n_round = max(2, min(60, int(round(2.6 * fields))))
    n_clump = max(1, min(8, int(round(0.7 * fields)))) if n_sperm >= 24 else 0
    n_flat = max(1, min(12, int(round(1.2 * fields)))) if n_sperm >= 24 else 0
    n_floc = max(5, min(220, int(round(11.0 * fields))))
    B = np.zeros((n_round + n_clump + n_floc + n_flat, ph.N_BODY))
    clouds, start = [], [0]
    for b in range(len(B)):
        for _ in range(30):
            xy = rng.uniform(lo + 12.0, hi - 12.0, 2)
            if b < n_clump:
                # The first clump sits off-centre inside the default field of view.
                if b == 0:
                    a = rng.uniform(0, 2 * np.pi)
                    xy = view_centre + rng.uniform(62.0, 92.0) * np.array([np.cos(a), np.sin(a)])
                break
            if b == len(B) - 1:
                # One squame reaches into the default field from the side.
                a = rng.uniform(0, 2 * np.pi)
                xy = view_centre + rng.uniform(150.0, 200.0) * np.array([np.cos(a), np.sin(a)])
            # Keep the middle of the default view free for the swimmers.
            d = np.abs(xy - view_centre).max()
            if d > 40.0 and (b == 0 or np.min(np.hypot(*(B[:b, :2] - xy).T)) > 24.0):
                break
        if b < n_clump:
            kind, rad = ph.BODY_CLUMP, rng.uniform(3.4, 4.8)
            rows, z = _clump(rng, rad), rng.uniform(-0.8, 0.8)
        elif b < n_clump + n_round:
            kind, rad = ph.BODY_ROUND_CELL, rng.uniform(4.4, 6.4)
            rows, z = _leukocyte(rng, rad), rng.uniform(-3.0, 1.0)
        elif b >= len(B) - n_flat:
            kind, rad = ph.BODY_SQUAME, 24.0
            rows, z = _squame(rng), -half_z + 0.3
        else:
            kind, rad = ph.BODY_FLOC, rng.uniform(0.9, 2.6)
            rows, z = _floc(rng, rad), np.clip(rng.normal(-1.0, 4.0), -half_z + 1.0, half_z - 1.0)
        B[b, ph.BX:ph.BY + 1] = xy
        B[b, ph.BZ], B[b, ph.BR], B[b, ph.BKIND] = z, rad, kind
        B[b, ph.BTH], B[b, ph.BPH] = rng.uniform(0, 2 * np.pi, 2)
        clouds.extend(rows)
        start.append(len(clouds))
    cloud = np.array(clouds, dtype=np.float64).reshape(-1, N_CLOUD)
    return B, cloud, np.array(start, dtype=np.int64)


def build_particles(rng, period, spread, half_z, max_count):
    """Seminal granules, refractile droplets, vesicles, and dirt that has settled on the glass."""
    lo, hi = (0.0, period) if period > 0.0 else spread
    fields = ((hi - lo) / 512.0) ** 2
    counts = np.array([900, 110, 12, 170]) * fields
    if counts.sum() > max_count:
        counts *= max_count / counts.sum()
    counts = np.maximum(counts.astype(int), 1)
    n = int(counts.sum())
    kind = np.repeat(np.arange(4), counts)
    Q = np.zeros((n, ph.N_PART))
    Q[:, ph.QX:ph.QY + 1] = rng.uniform(lo, hi, (n, 2))
    Q[:, ph.QZ] = rng.uniform(-half_z + 0.4, half_z - 0.4, n)
    Q[:, ph.QKIND] = kind
    rad = np.select(
        [kind == 0, kind == 1, kind == 2],
        [np.clip(rng.lognormal(np.log(0.205), 0.30, n), 0.10, 0.40),
         np.clip(rng.lognormal(np.log(0.38), 0.25, n), 0.24, 0.75), rng.uniform(0.8, 1.5, n)],
        default=np.clip(rng.lognormal(np.log(0.30), 0.40, n), 0.12, 0.8))
    Q[:, ph.QR] = rad
    Q[:, ph.QD] = np.where(kind == 3, 0.0, 0.24 / rad)      # Stokes-Einstein, um^2/s
    settled = kind == 3
    Q[settled, ph.QZ] = np.where(rng.random(int(settled.sum())) < 0.7, -half_z + 0.35, half_z - 0.35)
    return Q
