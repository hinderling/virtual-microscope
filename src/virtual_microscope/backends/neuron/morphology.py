"""Growth of a dissociated hippocampal culture: somata, dendrites, axons, spines, boutons.

The arbors are *grown*, not drawn.  Dendritic tips of all cells advance together, wander
with a persistent curvature, thin out at every fork (Rall's 3/2 rule) and steer away from
sister branches, which is what gives real dendritic trees their even, non-overlapping
spread.  Axons grow afterwards through the finished dendrites: they run taut and almost
straight over the substrate, latch on to neurites they meet at a shallow angle, follow them
for a while (fascicles, and rows of synapses along a dendrite) and slide around somata.
Boutons sit on axons, preferentially where the axon touches a dendrite or a soma, so the
synaptophysin channel outlines the dendrites without being told to.

Neurons whose soma lies just outside the world are grown as well; their dendrites and axons
enter the field like in any crop of a real dish.

Everything ends up in flat arrays of *nodes* grouped into *chains* (unbranched stretches).
Lengths are world pixels; one world pixel corresponds to about half a micrometre here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

DENDRITE, AXON = 0, 1
DS_DENDRITE = 2.5     # node spacing
DS_AXON = 3.5
MARGIN = 46.0         # neurites are followed this far beyond the world
_GRID = 3.0           # cell of the "who is here" lookup grid used by growing axons
_MAX_K = 420          # longest chain, in nodes


@dataclass
class Network:
    """Flat description of all neurites (nodes, chains) and what sits on them."""

    # nodes
    x: np.ndarray
    y: np.ndarray
    r: np.ndarray            # calibre (radius)
    z: np.ndarray            # height above the substrate plane, um
    s: np.ndarray            # path distance from the soma
    arc: np.ndarray          # distance along the own chain
    amp: np.ndarray          # 0..1, fades a branch in where it leaves the parent
    stiff: np.ndarray        # adhesion to the substrate, 1/s
    node_cell: np.ndarray
    # chains
    c0: np.ndarray           # first node
    c1: np.ndarray           # one past the last node
    kind: np.ndarray
    cell: np.ndarray         # neuron index; off-field neurons come last; -1 unknown
    parent: np.ndarray       # node the chain hangs on; -1 = soma; -2 = free (enters the field)
    # spines
    sp_node: np.ndarray
    sp_frac: np.ndarray
    sp_side: np.ndarray
    sp_len: np.ndarray
    sp_head: np.ndarray
    sp_lean: np.ndarray
    sp_kind: np.ndarray      # 0 mushroom, 1 thin, 2 stubby, 3 filopodium
    # boutons
    bo_node: np.ndarray
    bo_frac: np.ndarray
    bo_amp: np.ndarray
    bo_size: np.ndarray
    bo_contact: np.ndarray
    branch_points: list = field(default_factory=list)


# ── Dendrites ────────────────────────────────────────────────────────────────


@njit(cache=True)
def _grow_dendrites(rng, sx, sy, sr, p_cell, p_ang, p_rad, p_budget, p_branch, lo, hi, max_chains):
    """Advance all dendritic tips together until their growth budget is spent."""
    X = np.zeros((max_chains, _MAX_K), np.float64)
    Y = np.zeros((max_chains, _MAX_K), np.float64)
    R = np.zeros((max_chains, _MAX_K), np.float64)
    S = np.zeros((max_chains, _MAX_K), np.float64)
    n = np.zeros(max_chains, np.int64)
    cell = np.full(max_chains, -1, np.int64)
    par_c = np.full(max_chains, -1, np.int64)
    par_k = np.full(max_chains, -1, np.int64)
    theta = np.zeros(max_chains)
    kappa = np.zeros(max_chains)
    budget = np.zeros(max_chains)
    target = np.zeros(max_chains)
    since = np.zeros(max_chains)
    pb = np.zeros(max_chains)
    order = np.zeros(max_chains, np.int64)
    active = np.zeros(max_chains, np.bool_)
    nc = 0
    for i in range(p_cell.shape[0]):
        c = p_cell[i]
        cell[nc] = c
        theta[nc] = p_ang[i]
        X[nc, 0] = sx[c] + 0.30 * sr[c] * math.cos(p_ang[i])
        Y[nc, 0] = sy[c] + 0.30 * sr[c] * math.sin(p_ang[i])
        # The cell body runs out into a thick dendrite, a thin one just leaves it
        R[nc, 0] = p_rad[i] + min(0.25, max(0.02, 0.105 * (p_rad[i] - 0.55))) * sr[c]
        S[nc, 0] = 0.30 * sr[c]
        target[nc] = p_rad[i]
        budget[nc] = p_budget[i]
        pb[nc] = p_branch[i]
        n[nc] = 1
        active[nc] = True
        nc += 1

    ds = DS_DENDRITE
    reach = 46.0
    alive = True
    while alive:
        alive = False
        for c in range(nc):
            if not active[c]:
                continue
            alive = True
            k = n[c] - 1
            x, y, th = X[c, k], Y[c, k], theta[c]
            ci = cell[c]
            ct, st = math.cos(th), math.sin(th)

            # Sister branches avoid each other
            fx = fy = 0.0
            for c2 in range(nc):
                if cell[c2] != ci:
                    continue
                for j in range(0, n[c2], 3):
                    if c2 == c and k - j < 14:
                        continue
                    if c2 == par_c[c] and abs(j - par_k[c]) < 12 and k < 14:
                        continue
                    if par_c[c2] == c and k - par_k[c2] + j < 14:
                        continue
                    dx, dy = x - X[c2, j], y - Y[c2, j]
                    d = math.sqrt(dx * dx + dy * dy)
                    if d < reach:
                        w = (1.0 - d / reach) ** 2 / (d + 4.0)
                        fx += w * dx
                        fy += w * dy
            # Leave the own soma, go around foreign ones
            for q in range(sx.shape[0]):
                dx, dy = x - sx[q], y - sy[q]
                d = math.sqrt(dx * dx + dy * dy) + 1e-9
                if q == ci:
                    g = 0.55 * math.exp(-d / 60.0)
                else:
                    g = 3.0 * max(0.0, 1.0 - (d - sr[q]) / 26.0)
                fx += g * dx / d
                fy += g * dy / d
            turn = (ct * fy - st * fx) * 0.055
            turn = min(0.13, max(-0.13, turn))
            kappa[c] = 0.88 * kappa[c] + 0.0070 * rng.standard_normal()
            th += turn + kappa[c] * ds + 0.028 * rng.standard_normal()
            if rng.random() < 0.012:
                th += 0.28 * rng.standard_normal()      # an occasional kink
            x += ds * math.cos(th)
            y += ds * math.sin(th)
            theta[c] = th
            target[c] = max(0.50, target[c] * math.exp(-ds / 230.0))
            ease = 0.13 if order[c] == 0 else 0.30
            X[c, k + 1], Y[c, k + 1] = x, y
            R[c, k + 1] = R[c, k] + ease * (target[c] - R[c, k])
            S[c, k + 1] = S[c, k] + ds
            n[c] += 1
            budget[c] -= ds
            since[c] += ds
            if budget[c] <= 0.0 or n[c] >= _MAX_K - 1 or x < lo or x > hi or y < lo or y > hi:
                active[c] = False
                continue

            p = 1.35 * pb[c] * math.exp(-S[c, k] / 330.0) * ds
            if since[c] > 12.0 and S[c, k] > sr[ci] + 9.0 and target[c] > 0.55 and nc < max_chains and budget[c] > 22.0 and rng.random() < p:
                share = 0.30 + 0.22 * rng.random()
                side = 1.0 if rng.random() < 0.5 else -1.0
                spread = 0.62 + 0.42 * rng.random()
                m = nc
                nc += 1
                cell[m] = ci
                par_c[m], par_k[m] = c, k + 1
                theta[m] = th + side * spread * (1.0 - 0.6 * share)
                theta[c] = th - side * spread * share * 0.85
                target[m] = max(0.52, target[c] * share ** (2.0 / 3.0) * 1.08)
                target[c] = max(0.52, target[c] * (1.0 - share) ** (2.0 / 3.0) * 1.04)
                X[m, 0], Y[m, 0] = x, y
                R[m, 0] = target[m] * 1.15
                S[m, 0] = S[c, k + 1]
                n[m] = 1
                order[m] = order[c] + 1
                budget[m] = budget[c] * (0.65 + 0.5 * rng.random())
                pb[m] = pb[c] * 0.92
                since[c] = since[m] = 0.0
                # Both daughters bend back towards the old direction, never quite straight
                kappa[c] = side * (0.004 + 0.008 * rng.random())
                kappa[m] = -side * (0.006 + 0.012 * rng.random())
                active[m] = True
    return X, Y, R, S, n, cell, par_c, par_k, nc


# ── Axons ────────────────────────────────────────────────────────────────────


@njit(cache=True)
def _mark(gt, gk, x0, y0, x, y, tx, ty, kind, r):
    i = int((x - x0) / _GRID)
    j = int((y - y0) / _GRID)
    if 0 <= i < gk.shape[1] and 0 <= j < gk.shape[0]:
        if gk[j, i] != 1 or kind == 0:
            gt[j, i, 0], gt[j, i, 1] = tx, ty
            gt[j, i, 2], gt[j, i, 3] = x, y
            gt[j, i, 4] = r
            gk[j, i] = 1 if kind == 0 else 2


@njit(cache=True)
def _grow_axons(rng, sx, sy, sr, a_x, a_y, a_ang, a_cell, a_budget, dx_, dy_, dr_, dtx, dty, lo, hi, max_chains):
    """Grow axons one after the other through dendrites and earlier axons."""
    X = np.zeros((max_chains, _MAX_K), np.float64)
    Y = np.zeros((max_chains, _MAX_K), np.float64)
    T = np.zeros((max_chains, _MAX_K), np.float64)     # contact with a dendrite / soma (0..1)
    n = np.zeros(max_chains, np.int64)
    cell = np.full(max_chains, -1, np.int64)
    par_c = np.full(max_chains, -1, np.int64)
    par_k = np.full(max_chains, -1, np.int64)
    ang = np.zeros(max_chains)
    budget = np.zeros(max_chains)
    depth = np.zeros(max_chains, np.int64)
    m = int((hi - lo) / _GRID) + 2
    gt = np.zeros((m, m, 5))
    gk = np.zeros((m, m), np.int64)
    for i in range(dx_.shape[0]):
        _mark(gt, gk, lo, lo, dx_[i], dy_[i], dtx[i], dty[i], 0, dr_[i])
    nc = 0
    for i in range(a_x.shape[0]):
        X[nc, 0], Y[nc, 0] = a_x[i], a_y[i]
        ang[nc], cell[nc], budget[nc] = a_ang[i], a_cell[i], a_budget[i]
        n[nc] = 1
        nc += 1
    ds = DS_AXON
    c = 0
    while c < nc:
        th = ang[c]
        kappa = 0.0
        follow = False
        clock = 0.0                                    # path since the last change of mind
        while budget[c] > 0.0 and n[c] < _MAX_K - 1:
            k = n[c] - 1
            x, y = X[c, k], Y[c, k]
            ct, st = math.cos(th), math.sin(th)
            # Nearest neurite in front of the tip
            i0 = int((x + 2.5 * ct - lo) / _GRID)
            j0 = int((y + 2.5 * st - lo) / _GRID)
            best, bi, bj = 1e9, -1, -1
            for j in range(max(0, j0 - 2), min(m, j0 + 3)):
                for i in range(max(0, i0 - 2), min(m, i0 + 3)):
                    if gk[j, i] == 0:
                        continue
                    ex, ey = gt[j, i, 2] - x, gt[j, i, 3] - y
                    d = abs(ex * gt[j, i, 1] - ey * gt[j, i, 0])
                    if gk[j, i] == 1:
                        d -= 2.0                        # dendrites are the preferred partner
                    if d < best:
                        best, bi, bj = d, i, j
            touch = 0.0
            clock += ds
            if bi >= 0 and k > 3:
                tx, ty = gt[bj, bi, 0], gt[bj, bi, 1]
                co = tx * ct + ty * st
                if co < 0.0:
                    tx, ty, co = -tx, -ty, -co
                dend = gk[bj, bi] == 1
                if not follow:
                    p = (0.75 if dend else 0.40) if co > 0.80 else ((0.17 if dend else 0.05) if co > 0.25 else 0.01)
                    if clock > 16.0 and rng.random() < p:
                        follow, clock = True, 0.0
                elif rng.random() < (0.020 if dend else 0.016) and clock > 20.0:
                    follow, clock = False, 0.0
                    th += (0.22 + 0.4 * rng.random()) * (1.0 if rng.random() < 0.5 else -1.0)
                if follow:
                    # Run parallel, at the flank of the partner
                    off = (gt[bj, bi, 2] - x) * (-ty) + (gt[bj, bi, 3] - y) * tx
                    want = (gt[bj, bi, 4] + 0.7) if dend else 0.8
                    side = 1.0 if off > 0 else -1.0
                    aim = math.atan2(ty, tx) + min(0.55, max(-0.55, 0.16 * (off - side * want)))
                    dth = (aim - th + math.pi) % (2.0 * math.pi) - math.pi
                    th += min(0.30, max(-0.30, 0.55 * dth))
                if dend and abs((gt[bj, bi, 2] - x) * (-ty) + (gt[bj, bi, 3] - y) * tx) < gt[bj, bi, 4] + 2.6:
                    touch = 1.0
            elif follow:
                follow, clock = False, 0.0
            kappa = 0.90 * kappa + 0.0016 * rng.standard_normal()
            th += kappa * ds + (0.030 if follow else 0.016) * rng.standard_normal()
            if not follow and rng.random() < 0.006:
                th += 0.45 * rng.standard_normal()
            # Slide around somata
            for q in range(sx.shape[0]):
                ex, ey = x - sx[q], y - sy[q]
                d = math.sqrt(ex * ex + ey * ey) + 1e-9
                gap = d - sr[q] * 1.02
                if gap < 5.0 and not (q == cell[c] and k < 9):
                    ex, ey = ex / d, ey / d
                    inward = -(math.cos(th) * ex + math.sin(th) * ey)
                    if inward > -0.15:
                        s = 1.0 if (-ey * math.cos(th) + ex * math.sin(th)) > 0 else -1.0
                        aim = math.atan2(s * ex, -s * ey)
                        push = 0.35 if gap < 1.5 else 0.0
                        dth = (aim + (-s) * push - th + math.pi) % (2.0 * math.pi) - math.pi
                        th += min(0.75, max(-0.75, 0.8 * dth))
                    touch = 1.0
            x += ds * math.cos(th)
            y += ds * math.sin(th)
            X[c, k + 1], Y[c, k + 1] = x, y
            T[c, k + 1] = touch
            n[c] += 1
            budget[c] -= ds
            if x < lo or x > hi or y < lo or y > hi:
                break
            if depth[c] < 2 and k > 10 and budget[c] > 50.0 and nc < max_chains and rng.random() < 0.012:
                s = 1.0 if rng.random() < 0.5 else -1.0
                X[nc, 0], Y[nc, 0] = x, y
                ang[nc] = th + s * (0.55 + 0.75 * rng.random())
                th -= s * 0.12
                cell[nc], depth[nc] = cell[c], depth[c] + 1
                par_c[nc], par_k[nc] = c, k + 1
                budget[nc] = budget[c] * (0.35 + 0.55 * rng.random())
                n[nc] = 1
                nc += 1
        for k in range(1, n[c]):
            ex, ey = X[c, k] - X[c, k - 1], Y[c, k] - Y[c, k - 1]
            d = math.sqrt(ex * ex + ey * ey) + 1e-9
            _mark(gt, gk, lo, lo, X[c, k], Y[c, k], ex / d, ey / d, 1, 0.3)
        c += 1
    return X, Y, T, n, cell, par_c, par_k, nc


# ── Assembly ─────────────────────────────────────────────────────────────────


def _smooth_line(p: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        if len(p) > 2:
            p[1:-1] = 0.25 * (p[:-2] + p[2:]) + 0.5 * p[1:-1]
    return p


def _coloured(rng, n: int, corr: float) -> np.ndarray:
    """Smooth unit-variance noise along a chain (correlation length in nodes)."""
    m = max(2, int(n / corr) + 3)
    knots = rng.standard_normal(m)
    u = np.linspace(0.0, m - 1.001, n)
    i = u.astype(int)
    f = u - i
    f = f * f * (3.0 - 2.0 * f)
    return knots[i] * (1.0 - f) + knots[i + 1] * f


def place_somata(rng, n: int, size: float, radii: np.ndarray) -> np.ndarray:
    """Irregular positions as they settle after plating: some pairs touch, some gaps stay empty."""
    pad = min(34.0, 0.10 * size)
    pts: list[tuple[float, float]] = []
    partner = -1
    if n >= 5:
        partner = int(rng.integers(2, n))            # one neuron settles against a neighbour
    for i in range(n):
        best, best_score = None, -1e9
        for _ in range(60):
            if i == partner:
                j = int(rng.integers(0, i))
                a = rng.uniform(0.0, 2.0 * math.pi)
                d = (radii[i] + radii[j]) * rng.uniform(1.12, 1.35)
                x, y = pts[j][0] + d * math.cos(a), pts[j][1] + d * math.sin(a)
            elif i == 0:                                  # something to look at under high magnification
                x, y = 0.5 * size + rng.normal(0.0, 13.0, 2)
            else:
                x, y = rng.uniform(pad, size - pad, 2)
            if not (pad <= x <= size - pad and pad <= y <= size - pad):
                continue
            gaps = [math.hypot(x - q[0], y - q[1]) - 1.08 * (radii[i] + radii[k]) for k, q in enumerate(pts)]
            score = min(gaps, default=1.0)
            if i != partner:
                score = min(score, 0.17 * size + rng.uniform(0.0, 0.10 * size))
            if score > best_score:
                best, best_score = (x, y), score
            if i == partner and score > 0.0:
                break
        pts.append(best if best is not None else tuple(rng.uniform(pad, size - pad, 2)))
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def grow_culture(rng, somata: list[dict], size: float, *, n_through: int) -> Network:
    """Grow dendrites, axons, spines and boutons for the given somata."""
    sx = np.array([s["x"] for s in somata])
    sy = np.array([s["y"] for s in somata])
    sr = np.array([s["r"] for s in somata])
    lo, hi = -MARGIN, size + MARGIN

    prim = [(i, a, r, b, s["branching"]) for i, s in enumerate(somata) for a, r, b in s["primaries"]]
    p = np.array(prim, dtype=np.float64).reshape(-1, 5)
    # Off-field somata sit beyond the margin: let their dendrites start there
    lo_d, hi_d = min(lo, float(sx.min()) - 30.0), max(hi, float(sx.max()) + 30.0)
    lo_d, hi_d = min(lo_d, float(sy.min()) - 30.0), max(hi_d, float(sy.max()) + 30.0)
    X, Y, R, S, n, cell, pc, pk, nc = _grow_dendrites(
        rng, sx, sy, sr, p[:, 0].astype(np.int64), p[:, 1].copy(), p[:, 2].copy(), p[:, 3].copy(),
        p[:, 4].copy(), lo_d, hi_d, 40 * max(1, len(somata)),
    )

    chains = []        # (x, y, r, s, kind, cell, parent chain, parent k, touch)
    for c in range(nc):
        m = int(n[c])
        xy = _smooth_line(np.stack([X[c, :m], Y[c, :m]], 1), 2)
        r = R[c, :m].copy()
        interneuron = somata[int(cell[c])]["inhibitory"]
        # Calibre is never constant: gentle swellings (mitochondria), beaded in interneurons
        swell = (0.27 if interneuron else 0.17) * _coloured(rng, m, 3.4 if interneuron else 5.0)
        swell[1:-1] = 0.25 * (swell[:-2] + swell[2:]) + 0.5 * swell[1:-1]
        swell += 0.07 * _coloured(rng, m, 1.7)           # the outline is never quite smooth
        r *= np.maximum(0.6, 1.0 + swell * (1.0 - 0.5 * np.exp(-S[c, :m] / 30.0)))
        if pc[c] < 0:                                     # the membrane sweeps from the cell body into the dendrite
            q, sb = float(r[min(m - 1, 14)]), sr[int(cell[c])]
            r += (0.04 + 0.035 * q) * sb * np.exp(-np.maximum(0.0, S[c, :m] - 0.80 * sb) / (0.30 * sb + 1.6 * q))
        tail = min(6, m)
        r[-tail:] *= np.linspace(1.0, 0.3, tail)
        chains.append((xy[:, 0], xy[:, 1], r, S[c, :m].copy(), DENDRITE, int(cell[c]), int(pc[c]), int(pk[c]), None))

    dx = np.concatenate([c[0] for c in chains])
    dy = np.concatenate([c[1] for c in chains])
    dr = np.concatenate([c[2] for c in chains])
    tx = np.concatenate([np.gradient(c[0]) if len(c[0]) > 1 else np.zeros(1) for c in chains])
    ty = np.concatenate([np.gradient(c[1]) if len(c[1]) > 1 else np.zeros(1) for c in chains])
    nrm = np.hypot(tx, ty) + 1e-9

    # Axons: one per neuron, plus the many that only pass through the field
    ax = []
    for i, s in enumerate(somata):
        a = s["axon_angle"]
        ax.append((s["x"] + 0.7 * s["r"] * math.cos(a), s["y"] + 0.7 * s["r"] * math.sin(a), a, i,
                   rng.uniform(1.2, 2.2) * 420.0))
    for _ in range(n_through):
        edge = int(rng.integers(0, 4))
        u = rng.uniform(-0.05, 1.05) * size
        a = rng.normal(0.0, 0.62) + (0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi)[edge]
        x, y = ((lo + 4.0, u), (hi - 4.0, u), (u, lo + 4.0), (u, hi - 4.0))[edge]
        ax.append((x, y, a, -1, rng.uniform(0.8, 2.6) * 420.0))
    a = np.array(ax, dtype=np.float64)
    AX, AY, AT, an, acell, apc, apk, anc = _grow_axons(
        rng, sx, sy, sr, a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy(), a[:, 3].astype(np.int64),
        a[:, 4].copy(), dx, dy, dr, tx / nrm, ty / nrm, lo_d, hi_d, 5 * len(ax) + 8,
    )
    n_dend = len(chains)
    axon_of = {}
    for c in range(anc):
        m = int(an[c])
        if m < 5:
            continue
        axon_of[c] = len(chains)
        xy = _smooth_line(np.stack([AX[c, :m], AY[c, :m]], 1), 3)
        arc = np.arange(m) * DS_AXON
        # Free stretches are never ruler-straight: slack and past detours leave gentle waves
        t = np.gradient(xy, axis=0)
        t /= np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9
        slack = np.convolve(np.pad(1.0 - AT[c, :m], 6, mode="edge"), np.ones(13) / 13.0, "valid")
        wave = 2.6 * _coloured(rng, m, 11.0) + 0.7 * _coloured(rng, m, 4.0)
        wave = (wave - wave[0]) * slack * np.minimum(1.0, arc / 30.0)
        xy = xy + wave[:, None] * np.stack([-t[:, 1], t[:, 0]], 1)
        r = np.full(m, 0.27) * rng.uniform(0.8, 1.25) * (1.0 + 0.16 * _coloured(rng, m, 3.0))
        if apc[c] < 0 and acell[c] >= 0:
            r += 0.55 * np.exp(-arc / 13.0)          # axon hillock and initial segment
        r[-4:] *= np.linspace(1.0, 0.25, 4)
        chains.append((xy[:, 0], xy[:, 1], r, arc, AXON, int(acell[c]), int(apc[c]), int(apk[c]), AT[c, :m].copy()))

    # Flatten
    lens = [len(c[0]) for c in chains]
    c1 = np.cumsum(lens).astype(np.int64)
    c0 = c1 - np.array(lens, dtype=np.int64)
    parent = np.full(len(chains), -1, dtype=np.int64)
    branch_points = []
    amp, z, arc, stiff = [], [], [], []
    for i, (x, y, r, s, kind, ci, pch, pkk, _) in enumerate(chains):
        m = len(x)
        if pch >= 0:
            host = pch if kind == DENDRITE else axon_of.get(pch, -1)
            parent[i] = c0[host] + min(pkk, lens[host] - 1) if host >= 0 else -2
            if host >= 0:
                branch_points.append((int(parent[i]), ci, kind))
        elif ci < 0:
            parent[i] = -2
        ds = DS_DENDRITE if kind == DENDRITE else DS_AXON
        a = np.arange(m) * ds
        arc.append(a)
        if pch >= 0 and kind == DENDRITE:
            rp = float(chains[pch][2][min(pkk, lens[pch] - 1)])
            amp.append(np.clip((a - 0.25 * rp) / max(1.1 * rp, 0.8), 0.0, 1.0))
        else:
            amp.append(np.ones(m))
        if kind == DENDRITE:
            zs = somata[ci]["z"]
            z.append(0.6 * zs * np.exp(-s / 30.0) + 0.42 * _coloured(rng, m, 26.0) * (1.0 - np.exp(-s / 40.0)))
            stiff.append(0.55 + 1.4 * np.exp(-s / 40.0))
        else:
            # Taut spans between occasional adhesion points
            k = np.full(m, 0.10)
            pos = rng.exponential(9.0)
            while pos < m:
                k[int(pos)] = rng.uniform(0.8, 2.2)
                pos += 5.0 + rng.exponential(9.0)
            stiff.append(k)
            z.append(0.55 * _coloured(rng, m, 22.0) + rng.normal(0.0, 0.35))

    cat = lambda k: np.concatenate([c[k] for c in chains]).astype(np.float64)
    kind = np.array([c[4] for c in chains], dtype=np.int64)
    ccell = np.array([c[5] for c in chains], dtype=np.int64)
    node_cell = np.repeat(ccell, lens)
    net = dict(
        x=cat(0), y=cat(1), r=cat(2), s=cat(3), z=np.concatenate(z), arc=np.concatenate(arc),
        amp=np.concatenate(amp), stiff=np.concatenate(stiff), node_cell=node_cell,
        c0=c0, c1=c1, kind=kind, cell=ccell, parent=parent,
    )
    spines = _decorate_spines(rng, somata, chains[:n_dend], c0)
    boutons = _decorate_boutons(rng, chains, n_dend, c0)
    return Network(**net, **spines, **boutons, branch_points=branch_points)


def _decorate_spines(rng, somata, dend, c0) -> dict:
    node, frac, side, length, head, lean, kind = [], [], [], [], [], [], []
    for i, (x, _, _, s, _, ci, *_rest) in enumerate(dend):
        m = len(x)
        # Pyramidal dendrites are spiny; GABAergic interneurons are nearly smooth
        density = 0.03 if somata[ci]["inhibitory"] else 0.26
        ds = DS_DENDRITE
        # Spines come in patches rather than evenly spaced
        local = density * ds * np.exp(0.8 * _coloured(rng, m, 6.0) - 0.3)
        local *= np.clip((s - somata[ci]["r"] - 6.0) / 18.0, 0.0, 1.0)
        for k in np.flatnonzero(rng.random(m) < local):
            if k >= m - 2:
                continue
            u = rng.random()
            t = 0 if u < 0.38 else 1 if u < 0.70 else 2 if u < 0.88 else 3
            node.append(c0[i] + k)
            frac.append(rng.random())
            side.append(1.0 if rng.random() < 0.5 else -1.0)
            lo, hi = ((1.0, 2.4), (1.2, 3.2), (0.3, 0.8), (3.0, 7.0))[t]
            length.append(rng.uniform(lo, hi) * math.exp(rng.normal(0.0, 0.25)))
            head.append(float(min(0.80, (0.60, 0.38, 0.54, 0.22)[t] * math.exp(rng.normal(0.0, 0.26)))))
            lean.append(rng.normal(0.0, 0.42))
            kind.append(t)
    f = lambda a, d=np.float64: np.array(a, dtype=d)
    return dict(sp_node=f(node, np.int64), sp_frac=f(frac), sp_side=f(side), sp_len=f(length),
                sp_head=f(head), sp_lean=f(lean), sp_kind=f(kind, np.int64))


def _decorate_boutons(rng, chains, n_dend, c0) -> dict:
    node, frac, amp, size, contact = [], [], [], [], []
    for i in range(n_dend, len(chains)):
        x, _, _, _, _, ci, pch, _, touch = chains[i]
        m = len(x)
        pos = (26.0 if (ci >= 0 and pch < 0) else 4.0) + rng.exponential(6.0)
        gain = math.exp(rng.normal(0.0, 0.35))            # some axons are simply brighter
        while pos < (m - 2) * DS_AXON:
            k = int(pos / DS_AXON)
            t = touch[k] > 0.5 or touch[min(k + 1, m - 1)] > 0.5
            if rng.random() < (0.92 if t else 0.34):
                node.append(c0[i] + k)
                frac.append(pos / DS_AXON - k)
                q = math.exp(rng.normal(-0.15, 0.75)) * (1.0 if t else 0.42)
                amp.append(min(2.6, gain * q))
                size.append(0.44 * q ** 0.30 * math.exp(rng.normal(0.0, 0.18)) + 0.08)
                contact.append(t)
            pos += 2.6 + rng.exponential(4.2 if t else 9.0)
    f = lambda a, d=np.float64: np.array(a, dtype=d)
    return dict(bo_node=f(node, np.int64), bo_frac=f(frac), bo_amp=f(amp), bo_size=f(size),
                bo_contact=f(contact, np.bool_))
