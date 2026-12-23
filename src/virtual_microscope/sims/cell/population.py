"""A population of crawling fibroblasts: what each cell contains and what happens to it.

:mod:`motility` moves the outlines.  This module adds everything that lives inside or
hangs on them, always as objects with their own position on the glass, so that nothing is
a texture glued to a moving outline:

* **Nucleus** - pulled along by the cell body with a lag, squeezed and turned by it, and
  itself a solid object the outline cannot cross.
* **Organelles** - vesicles that jiggle and now and then run along microtubules, and
  mitochondria, which are little chains of beads that writhe.  Both are pushed about by
  edge, nucleus and lamella.
* **Retraction fibres** - when the edge peels off an adhesion that still holds, a thin
  tether stays behind, later lets go and recoils.
* **Mitosis** - chromatin condenses, the cell lets go of the glass and rounds up on its
  retraction fibres, chromosomes gather on a plate and separate, a furrow cuts the cell,
  and both daughters spread and crawl apart, for a while joined by a midbody.
* **Apoptosis** - keeps the number of cells steady: one cell shrinks, blebs, comes off the
  glass and drifts away out of focus.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.pipeline.threading_utils import parallel_ranges
from virtual_microscope.sims.cell import motility as mo
from virtual_microscope.sims.cell.motility import (
    F_ON, F_OUT, F_S, F_X, F_Y, KSTEEP, MAX_DT, N_BLEB, N_FA, N_PAR, N_SF, N_ST, P_AREA,
    P_LIGHT, P_RHO, P_SPINDLE, P_WIDTH, S_AREA, S_AREAF, S_AXIS, S_BX, S_BY, S_CX, S_CY, S_DIVAX, S_EHILL,
    S_ELONG, S_EX, S_EY, S_FURROW, S_GHOST, S_NR, S_NX, S_NY, S_PHASE, S_PX, S_PY,
    S_RAC, S_RESP, S_ROUND, S_TX, S_TY, S_VIGOUR,
)

# ── what a cell contains ──────────────────────────────────────────────
N_GRAN = 84             # vesicles, lysosomes, lipid droplets
N_MITO, N_BEAD = 22, 6  # mitochondria and beads per mitochondrion
N_CHROM = 36            # chromosome arms shown in mitosis
N_CHC = 20              # chromocentres (bright DAPI dots of mouse nuclei)
N_NCL = 4               # nucleoli at most
N_RUF = 7               # ruffles travelling at the same time
N_ARC = 6               # transverse actin arcs behind them
N_HARM = 6              # nuclear outline: harmonics 2, 3, 4 (cos, sin)
BEAD = 1.55             # px between beads
NUC_TAU = 1.9           # s: nucleus follows the cell body

# ── life ──────────────────────────────────────────────────────────────
CYCLE = 900.0           # s between divisions of one cell (one every ~30 s among 30 cells)
INTERPHASE, ROUNDING, METAPHASE, ANAPHASE, SPREADING, DYING, FLOATING = range(7)
T_ROUND = 13.0          # s: prophase until fully round
T_META = 10.0           # s: plate
T_SPREAD = 18.0         # s: a daughter flattens out again
T_FURROW = 1.6          # s after anaphase onset until the furrow bites
T_DIE = 15.0            # s of shrinking and blebbing
T_FLOAT = 26.0          # s of drifting out of focus
ROUND_AREA = 0.235      # footprint of a round cell relative to the spread one
PLATE = 0.29            # half length of the metaphase plate / base radius

# ── tethers ───────────────────────────────────────────────────────────
N_TETHER_PER_CELL = 9
(R_X, R_Y, R_CELL, R_S, R_ON, R_AGE, R_LIFE, R_BEND, R_KIND, R_PEER) = range(10)
RETRACTION, MIDBODY = 0.0, 1.0
N_TRAIL_PER_CELL = 16   # specks of membrane left where a cell let go
T_TRAIL = 45.0          # s until they are washed off

WARM_UP = 22.0          # s that pass before anybody looks


@njit(cache=True, nogil=True)
def sample(f, x, y):
    """Bilinear value and gradient of a patch at ``(x, y)`` (patch coordinates)."""
    P = f.shape[0]
    x = min(max(x, 0.0), P - 1.001)
    y = min(max(y, 0.0), P - 1.001)
    ix, iy = int(x), int(y)
    fx, fy = x - ix, y - iy
    a, b = f[iy, ix], f[iy, ix + 1]
    c, d = f[iy + 1, ix], f[iy + 1, ix + 1]
    v = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    gx = (b - a) * (1 - fy) + (d - c) * fy
    gy = (c - a) * (1 - fx) + (d - b) * fx
    return v, gx, gy


@njit(cache=True, nogil=True)
def _drift(x, y, i, phi, lam, org, st, nuc, h):
    """Velocity of cytoplasm at world position ``(x, y)`` in cell ``i``: dragged by the
    nucleus nearby, pushed inwards by the edge, kept out of the nucleus and thin lamella."""
    nx, ny, na, ne, nr = st[i, S_NX], st[i, S_NY], nuc[i, 0], nuc[i, 1], st[i, S_NR]
    dx, dy = x - nx, y - ny
    r = math.sqrt(dx * dx + dy * dy) + 1e-6
    w = math.exp(-0.5 * (r / (2.4 * nr)) ** 2)
    vx, vy = w * nuc[i, 2], w * nuc[i, 3]
    # elliptic distance to the nuclear envelope
    c, s = math.cos(na), math.sin(na)
    u, v = (dx * c + dy * s) / math.sqrt(ne), (-dx * s + dy * c) * math.sqrt(ne)
    q = math.sqrt(u * u + v * v) + 1e-6
    q = q / nr
    if q < 1.12:
        k = 9.0 * (1.12 - q) * (1.0 - 0.85 * st[i, S_ROUND])
        vx += k * dx / r * nr * 0.4
        vy += k * dy / r * nr * 0.4
    px, py = x - org[i, 0], y - org[i, 1]
    p, gx, gy = sample(phi[i], px, py)
    if p < 0.985:
        g = math.sqrt(gx * gx + gy * gy)
        if g > 1e-3:
            gx, gy = gx / g, gy / g
        else:               # outside altogether: head for the nucleus
            gx, gy = -dx / r, -dy / r
        k = 2.0 + 9.0 * (1.0 - p)
        vx += k * gx
        vy += k * gy
    l, gx, gy = sample(lam[i], px, py)
    if l > 0.35 and r > 1.3 * nr:
        k = min(l - 0.35, 0.8)
        vx -= k * dx / r * 1.6
        vy -= k * dy / r * 1.6
    cap = 0.7 / max(h, 1e-4)
    v = math.sqrt(vx * vx + vy * vy)
    if v > cap:
        vx, vy = vx * cap / v, vy * cap / v
    return vx, vy


@njit(cache=True, nogil=True)
def move_organelles(i0, i1, phi, lam, org, st, nuc, gran, gvel, mito, mdir, alive, noise, h):
    """Brownian jiggle, microtubule runs, and being pushed about by the rest of the cell."""
    keep = math.exp(-h / 0.45)
    amp = math.sqrt(max(1.0 - keep * keep, 0.0))
    M = noise.shape[0]
    root = math.sqrt(h)
    for i in range(i0, i1):
        if not alive[i]:
            continue
        o = (i * 7919) % M
        calm = 1.0 - 0.5 * st[i, S_ROUND]
        for k in range(gran.shape[1]):
            n1, n2 = noise[o % M], noise[(o + 1) % M]
            o += 2
            act = gran[i, k, 5]
            sd = (0.42 + 2.1 * act) * calm
            gvel[i, k, 0] = gvel[i, k, 0] * keep + amp * sd * n1
            gvel[i, k, 1] = gvel[i, k, 1] * keep + amp * sd * n2
            x, y = gran[i, k, 0], gran[i, k, 1]
            vx, vy = _drift(x, y, i, phi, lam, org, st, nuc, h)
            # loose attraction to an own distance from the nucleus
            dx, dy = x - st[i, S_NX], y - st[i, S_NY]
            r = math.sqrt(dx * dx + dy * dy) + 1e-6
            pr = gran[i, k, 6] * st[i, S_NR] * (1.0 - 0.35 * st[i, S_ROUND])
            t = 0.10 * (pr - r) / r
            gran[i, k, 0] = x + h * (vx + gvel[i, k, 0] + t * dx)
            gran[i, k, 1] = y + h * (vy + gvel[i, k, 1] + t * dy)
        for k in range(mito.shape[1]):
            nb = mito.shape[2]
            # the thread as a whole wanders; its beads wriggle
            mdir[i, k, 0] = mdir[i, k, 0] * keep + amp * 0.30 * noise[o % M]
            mdir[i, k, 1] = mdir[i, k, 1] * keep + amp * 0.30 * noise[(o + 1) % M]
            o += 2
            for b in range(nb):
                x, y = mito[i, k, b, 0], mito[i, k, b, 1]
                vx, vy = _drift(x, y, i, phi, lam, org, st, nuc, h)
                fx = fy = 0.0
                for d in (-1, 1):
                    j = b + d
                    if 0 <= j < nb:
                        ex, ey = mito[i, k, j, 0] - x, mito[i, k, j, 1] - y
                        el = math.sqrt(ex * ex + ey * ey) + 1e-6
                        f = 5.0 * (el - BEAD) / el
                        fx += f * ex
                        fy += f * ey
                    j = b + 2 * d
                    if 0 <= j < nb:         # stiffness: next-nearest beads keep apart
                        ex, ey = mito[i, k, j, 0] - x, mito[i, k, j, 1] - y
                        el = math.sqrt(ex * ex + ey * ey) + 1e-6
                        f = 1.6 * (el - 1.85 * BEAD) / el
                        fx += f * ex
                        fy += f * ey
                dx, dy = x - st[i, S_NX], y - st[i, S_NY]
                r = math.sqrt(dx * dx + dy * dy) + 1e-6
                t = 0.05 * min(1.9 * st[i, S_NR] - r, 0.0) / r
                mito[i, k, b, 0] = x + h * (vx + fx + mdir[i, k, 0] + t * dx) + root * 0.16 * noise[o % M]
                mito[i, k, b, 1] = y + h * (vy + fy + mdir[i, k, 1] + t * dy) + root * 0.16 * noise[(o + 1) % M]
                o += 2


@njit(cache=True, nogil=True)
def nucleus_push(phi, org, st, nuc, alive, out):
    """How the cell edge pushes on each nucleus (it must stay covered by cytoplasm)."""
    for i in range(phi.shape[0]):
        out[i, 0] = out[i, 1] = 0.0
        if not alive[i]:
            continue
        nr, ne = st[i, S_NR], nuc[i, 1]
        c, s = math.cos(nuc[i, 0]), math.sin(nuc[i, 0])
        for k in range(16):
            t = k * math.pi / 8.0
            u, v = (nr * math.sqrt(ne) + 2.0) * math.cos(t), (nr / math.sqrt(ne) + 2.0) * math.sin(t)
            dx, dy = u * c - v * s, u * s + v * c
            p, _, _ = sample(phi[i], st[i, S_NX] + dx - org[i, 0], st[i, S_NY] + dy - org[i, 1])
            if p < 0.95:
                f = (0.95 - p) * 0.8 / (nr + 2.0)
                out[i, 0] -= f * dx
                out[i, 1] -= f * dy


@njit(cache=True, nogil=True)
def edge_towards(phi, org, i, x0, y0, x1, y1):
    """First point on the way from ``(x0, y0)`` to ``(x1, y1)`` where the cell begins."""
    dx, dy = x1 - x0, y1 - y0
    n = int(math.sqrt(dx * dx + dy * dy) * 2.0) + 1
    prev = 0.0
    P = phi.shape[1]
    for k in range(n + 1):
        t = k / n
        x, y = x0 + t * dx, y0 + t * dy
        px, py = x - org[i, 0], y - org[i, 1]
        if px < 0 or py < 0 or px > P - 1 or py > P - 1:
            v = 0.0
        else:
            v, _, _ = sample(phi[i], px, py)
        if v >= 0.5:
            if k == 0:
                return x, y, 0.0
            t = (k - 1 + (0.5 - prev) / max(v - prev, 1e-6)) / n
            return x0 + t * dx, y0 + t * dy, t * math.sqrt(dx * dx + dy * dy)
        prev = v
    return x1, y1, -1.0


@njit(cache=True, nogil=True)
def update_tethers(tether, phi, org, st, h):
    """Age, release and recoil of retraction fibres."""
    for k in range(tether.shape[0]):
        if tether[k, R_S] <= 0.0 or tether[k, R_KIND] != 0.0:
            continue
        i = int(tether[k, R_CELL])
        x, y = tether[k, R_X], tether[k, R_Y]
        bx, by, length = edge_towards(phi, org, i, x, y, st[i, S_NX], st[i, S_NY])
        tether[k, R_AGE] += h
        if tether[k, R_ON] == 1.0:
            tether[k, R_S] += (1.0 - tether[k, R_S]) * (1.0 - math.exp(-h / 0.5))
            if tether[k, R_AGE] > tether[k, R_LIFE] or length < 0.0 or length > 42.0 or \
                    (length == 0.0 and tether[k, R_AGE] > 1.0):
                tether[k, R_ON] = 0.0
        else:
            g = 1.0 - math.exp(-h / 0.45)
            if length > 0.0:
                tether[k, R_X] += (bx - x) * g
                tether[k, R_Y] += (by - y) * g
            tether[k, R_S] *= math.exp(-h / 0.5)
            if tether[k, R_S] < 0.02:
                tether[k, R_S] = 0.0


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ramp(x):
    """Nearly steady rise from 0 to 1 with soft ends (changes that must never look like a switch)."""
    return 0.6 * np.clip(x, 0.0, 1.0) + 0.4 * _smooth(x)


class Population:
    """All cells of one dish, as flat arrays (one row per slot)."""

    def __init__(self, width: int, height: int, n_cells: int, base_radius: float, seed: int,
                 light_sensitive: float = 1.0, warm_up: float = WARM_UP):
        self.W, self.H = int(width), int(height)
        self.n_target = int(n_cells)
        self.base = float(base_radius)
        self.rng = np.random.default_rng(seed + 11)
        self.light_sensitive = float(light_sensitive)
        self.time = 0.0

        M = self.M = self.n_target + max(6, self.n_target // 4)
        P = self.P = int(16 * math.ceil(8.0 * self.base / 16.0))
        self.alive = np.zeros(M, np.bool_)
        self.phi = np.zeros((M, P, P), np.float32)
        self.rac = np.zeros((M, P, P), np.float32)
        self.lam = np.zeros((M, P, P), np.float32)
        self.box = np.zeros((M, 4), np.int64)
        self.org = np.zeros((M, 2), np.int64)
        self.st = np.zeros((M, N_ST))
        self.par = np.zeros((M, N_PAR))
        self.fa = np.zeros((M, N_FA, mo.N_F))
        self.sf = np.zeros((M, N_SF, mo.N_B))
        self.bleb = np.zeros((M, N_BLEB, 3))
        self.bleb_t = np.full((M, N_BLEB), -1.0)
        self.streams = self.rng.integers(1, 2 ** 63, M).astype(np.uint64)
        self.weight = np.ones(M)            # presence on the glass (0 = floated off)

        self.nuc = np.zeros((M, 4))         # angle, aspect, velocity
        self.nuc_r = np.zeros(M)
        self.nuc_h = np.zeros((M, N_HARM))
        self.nucleoli = np.zeros((M, N_NCL, 6))     # x, y, r, z, strength, aspect
        self.chroc = np.zeros((M, N_CHC, 4))        # x, y, r, strength
        self.chrom = np.zeros((M, N_CHROM, 6))      # x, y, angle, length, amount, across
        self.gran = np.zeros((M, N_GRAN, 7))        # x, y, z, r, amp, activity, distance
        self.gvel = np.zeros((M, N_GRAN, 2))
        self.mito = np.zeros((M, N_MITO, N_BEAD, 2))
        self.mdir = np.zeros((M, N_MITO, 2))
        self.mamp = np.zeros((M, N_MITO))
        self.ruffle = np.zeros((M, N_RUF, 8))   # x, y, age, life, speed, strength, breadth, width
        self.arc = np.zeros((M, N_ARC, 8))      # same columns
        self.tether = np.zeros((max(60, M * N_TETHER_PER_CELL), 10))

        self.trail = np.zeros((M * N_TRAIL_PER_CELL, 4))    # x, y, strength, size
        self._next_trail = 0

        self.mode = np.zeros(M, np.int64)
        self.clock = np.zeros(M)            # s since the current phase began
        self.next_div = np.zeros(M)
        self.cond = np.zeros(M)             # chromatin condensation
        self.nebd = np.zeros(M)             # loss of the nuclear envelope
        self.grow = np.ones(M)              # spread area reached after division
        self.ramp = np.ones(M)              # daughters: amount of newly made organelles
        self.lift = np.zeros(M)             # height above the glass, px
        self.float = np.zeros((M, 2))       # drift of a detached cell
        self.fade = np.ones(M)              # what is left of it in the image
        # appearance: lipid, tempo, texture offsets (2, 3), DAPI, actin; 6 and 7 are scratch
        self.look = self.rng.random((M, 8))
        self.look_goal = self.look.copy()
        self.born = np.zeros(M, np.int64)   # running number, for tracking
        self._count = 0

        self.occ = np.zeros((self.H, self.W), np.float32)
        self.wall = np.zeros((self.H, self.W), np.float32)
        self.light = np.zeros((self.H, self.W), np.float32)
        wl = 1.6 * self.base
        self.tiles = mo.smooth_tiles(128, (wl, wl), 5)
        self._gauss = np.random.default_rng(99).standard_normal(1 << 17)

        self._seed_cells()
        self._schedule(warm_up)
        for _ in range(int(round(warm_up / MAX_DT))):
            self._substep(MAX_DT)
        self.time = 0.0

    # ── setting up ────────────────────────────────────────────────────

    def _traits(self, i: int) -> None:
        """Every cell is an individual: migrating fans, slim spindles, idle spread cells."""
        rng, u = self.rng, self.rng.random()
        area = 1.72 * math.pi * self.base ** 2 * math.exp(rng.normal(0.0, 0.27))
        k = self.base / 20.0
        if u < 0.45:        # migrating
            p = [1.08 * area, rng.uniform(2.1, 2.5), k * rng.uniform(2.4, 3.4), rng.uniform(16, 32),
                 rng.uniform(0.0, 0.45), 1.0, rng.uniform(1.0, 2.0), rng.uniform(0.8, 1.3)]
        elif u < 0.75:      # spindle
            p = [0.85 * area, rng.uniform(1.8, 2.2), k * rng.uniform(2.0, 2.9), rng.uniform(24, 45),
                 rng.uniform(0.7, 1.15), 1.0, rng.uniform(1.0, 2.0), rng.uniform(0.7, 1.2)]
        else:               # spread and idle
            p = [1.35 * area, rng.uniform(1.8, 2.1), k * rng.uniform(1.3, 1.9), rng.uniform(22, 40),
                 0.0, 1.0, rng.uniform(1.8, 3.0), rng.uniform(0.2, 0.6)]
        # expression of the light switch differs from cell to cell, and some hardly have any
        dose = float(np.clip(1.3 * math.exp(rng.normal(0.0, 0.42)), 0.5, 2.2)) if rng.random() > 0.05 else 0.2
        p[P_LIGHT] = dose if rng.random() < self.light_sensitive else 0.0
        p += [0.3 + rng.gamma(1.2, 1.0), math.exp(rng.normal(0.0, 0.55)),     # delay (s), persistence
              rng.uniform(0.35, 1.15), rng.uniform(0.60, 1.60),               # front width, grip of the tail
              rng.normal(0.0, 0.30)]                                          # angle by which it misses the light
        p[P_RHO] *= 0.86 + 0.20 * p[P_WIDTH]        # broad fronts need more Rac
        self.par[i] = p
        self.nuc_r[i] = 0.40 * self.base * (p[P_AREA] / (690.0 * k * k * math.pi)) ** 0.28 * rng.uniform(0.92, 1.10)
        self.look[i] = self.look_goal[i] = rng.random(8)

    def _new_id(self, i: int) -> None:
        self._count += 1
        self.born[i] = self._count

    def _seed_cells(self) -> None:
        rng, P, W, H = self.rng, self.P, self.W, self.H
        n = self.n_target
        yy, xx = np.mgrid[:P, :P].astype(np.float64) - P / 2
        gap = min(2.75 * self.base, 0.80 * math.sqrt(W * H / max(n, 1)))
        pts: list[np.ndarray] = [np.array([W / 2 + 9.0, H / 2 - 7.0])]      # somebody in the centre
        while len(pts) < n:
            q, g = rng.uniform(0, (W, H)), gap
            for _ in range(60):
                d = (np.array(pts) - q + (W / 2, H / 2)) % (W, H) - (W / 2, H / 2)
                if np.hypot(d[:, 0], d[:, 1]).min() > g:
                    break
                q, g = rng.uniform(0, (W, H)), g * 0.985
            pts.append(q)
        for i in range(n):
            self.alive[i] = True
            self._new_id(i)
            self._traits(i)
            area = self.par[i, P_AREA]
            asp = rng.uniform(1.1, 1.5) + 1.3 * self.par[i, P_SPINDLE]
            b = math.sqrt(area / math.pi / asp)
            t, f = rng.uniform(0, math.pi), rng.uniform(0, 2 * math.pi)
            u = xx * math.cos(t) + yy * math.sin(t)
            v = -xx * math.sin(t) + yy * math.cos(t)
            phi = 1.0 / (1.0 + np.exp(np.minimum(KSTEEP * (np.hypot(u / asp, v) - b), 60.0)))
            phi[phi < 1e-4] = 0.0
            self.phi[i] = phi
            front = (xx * math.cos(f) + yy * math.sin(f)) > 0.3 * b
            self.rac[i] = (0.25 + 1.1 * front) * (phi > 0)
            self.lam[i] = 0.5 * self.rac[i]
            self.org[i] = np.floor(pts[i]).astype(np.int64) - P // 2
            st = self.st[i]
            st[S_AREAF] = st[S_VIGOUR] = 1.0
            st[S_AXIS], st[S_PX], st[S_PY] = t, math.cos(f), math.sin(f)
            st[S_PHASE] = rng.uniform(0, 2 * math.pi)
            self._refresh(i)
            st[S_NX], st[S_NY] = st[S_CX], st[S_CY]
            self._fill(i, slice(None), slice(None))

    def _refresh(self, i: int) -> None:
        """Bounding box, area and centroid straight from the fields."""
        ys, xs = np.nonzero(self.phi[i] > 0)
        self.box[i] = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        p = self.phi[i][ys, xs].astype(np.float64)
        a = p.sum()
        st = self.st[i]
        st[S_AREA], st[S_RAC] = a, (p * self.rac[i][ys, xs]).sum()
        st[S_CX] = (p * xs).sum() / a + self.org[i, 0]
        st[S_CY] = (p * ys).sum() / a + self.org[i, 1]
        st[S_BX], st[S_BY] = st[S_CX], st[S_CY]
        st[S_NR] = self.nuc_r[i]

    def _fill(self, i: int, g, m) -> None:
        """New organelles ``g`` (granules) and ``m`` (mitochondria) around the nucleus."""
        rng, st, r = self.rng, self.st[i], self.nuc_r[i]
        k = self.gran[i][g].shape[0]
        dist = 1.15 + rng.gamma(2.0, 0.33, k)
        a = rng.uniform(0, 2 * math.pi, k)
        gr = np.zeros((k, 7))
        gr[:, 0], gr[:, 1] = st[S_NX] + dist * r * np.cos(a), st[S_NY] + dist * r * np.sin(a)
        gr[:, 2] = rng.normal(0.0, 1.3, k)
        gr[:, 3] = 0.24 + rng.gamma(2.0, 0.085, k)
        kind = rng.random(k)
        fat = kind < 0.01 + 0.16 * self.look[i, 0] ** 4         # some cells carry lipid droplets
        gr[:, 4] = np.where(fat, rng.uniform(1.1, 2.0, k), 0.10 + rng.gamma(2.0, 0.095, k))
        gr[fat, 3] *= 1.35
        gr[:, 5] = np.where(rng.random(k) < 0.14, rng.uniform(0.4, 1.0, k), 0.0)
        gr[:, 6] = dist
        self.gran[i][g] = gr
        k = self.mito[i][m].shape[0]
        a = rng.uniform(0, 2 * math.pi, k)
        dist = r * rng.uniform(1.15, 2.1, k)
        t = rng.uniform(0, 2 * math.pi, k)
        s = (np.arange(N_BEAD) - (N_BEAD - 1) / 2) * BEAD
        self.mito[i][m] = np.stack([
            st[S_NX] + dist[:, None] * np.cos(a)[:, None] + s * np.cos(t)[:, None],
            st[S_NY] + dist[:, None] * np.sin(a)[:, None] + s * np.sin(t)[:, None]], -1)
        self.mamp[i][m] = rng.uniform(0.5, 1.0, k)
        if isinstance(g, slice):
            self._fill_nucleus(i)

    def _fill_nucleus(self, i: int) -> None:
        rng = self.rng
        self.nuc[i] = self.st[i, S_AXIS], 1.25, 0.0, 0.0
        self.nuc_h[i] = 0.0
        n = rng.choice([1, 2, 2, 3, 3, 4])
        ncl = np.zeros((N_NCL, 6))
        a, d = rng.uniform(0, 2 * math.pi, N_NCL), rng.uniform(0.1, 0.62, N_NCL)
        ncl[:, 0], ncl[:, 1] = d * np.cos(a), d * np.sin(a)
        ncl[:, 2] = rng.uniform(0.11, 0.25, N_NCL)
        ncl[:, 3] = rng.normal(0, 0.8, N_NCL)
        ncl[:n, 4] = rng.uniform(0.6, 1.0, n)
        ncl[:, 5] = rng.uniform(0, math.pi, N_NCL)
        self.nucleoli[i] = ncl
        a, d = rng.uniform(0, 2 * math.pi, N_CHC), np.sqrt(rng.uniform(0, 0.80, N_CHC))
        self.chroc[i] = np.stack([d * np.cos(a), d * np.sin(a), rng.uniform(0.05, 0.13, N_CHC),
                                  rng.uniform(0.2, 1.0, N_CHC)], -1)

    def _schedule(self, warm_up: float) -> None:
        """Spread the divisions over the cycle, with one under way when the lamp goes on."""
        n = self.n_target
        order = self.rng.permutation(n)
        c = self.st[:n, [S_CX, S_CY]] - (self.W / 2, self.H / 2)
        near = np.argsort(np.hypot(c[:, 0], c[:, 1]))
        # the central cell stays in interphase; two of its neighbours start the show
        first = [int(k) for k in near[2:7:3]]
        rest = [int(k) for k in order if k not in first]
        for j, k in enumerate(rest):
            self.next_div[k] = warm_up + 30.0 + (j + self.rng.uniform(0.2, 0.8)) * CYCLE / n
        for k, t in zip(first, (warm_up - T_ROUND - 4.0, warm_up + 5.0)):
            self.next_div[k] = max(t, 0.5)

    # ── time ──────────────────────────────────────────────────────────

    def step(self, dt: float) -> None:
        n = max(1, int(math.ceil(dt / MAX_DT - 1e-9)))
        for _ in range(n):
            self._substep(dt / n)

    def _noise(self, *shape: int) -> np.ndarray:
        n = int(np.prod(shape))
        k = int(self.rng.integers(len(self._gauss) - n))
        return self._gauss[k:k + n].reshape(shape)

    @staticmethod
    def _ou(x, tau, sd, noise, h):
        """Exact step of a bounded random walk (independent of the step length)."""
        a = math.exp(-h / tau)
        x *= a
        x += sd * math.sqrt(max(1.0 - a * a, 0.0)) * noise

    def _substep(self, h: float) -> None:
        if h <= 0.0:
            return
        st, alive, M = self.st, self.alive, self.M
        self._life(h)
        mo.add_occupancy(self.occ, self.phi, self.box, self.org, self.weight, alive)
        # moods: vigour wanders, light refreshes it
        a = math.exp(-h / 30.0)
        st[:, S_VIGOUR] = 1.0 + (st[:, S_VIGOUR] - 1.0) * a \
            + 0.10 * math.sqrt(max(1 - a * a, 0.0)) * self._noise(M) + h * 0.0025 * st[:, S_RESP]
        st[:, S_PHASE] += h * 2 * math.pi / (11.0 + 8.0 * self.look[:, 1])
        parallel_ranges(M, mo.advance_cells, self.phi, self.rac, self.lam, self.box, self.org, st,
                        self.par, self.fa, self.bleb, self.occ, self.wall, self.light, self.tiles,
                        self.streams, alive, h, min_per_worker=4)
        self._nuclei(h)
        move_organelles(0, M, self.phi, self.lam, self.org, st, self.nuc, self.gran, self.gvel,
                        self.mito, self.mdir, alive, self._noise(1 << 14), h)
        mo.update_fibres(0, M, self.fa, self.sf, st, self.streams, alive, h)
        self._tethers(h)
        self._ruffles(h)
        mo.recentre(self.phi, self.rac, self.lam, self.box, self.org, alive, 5)
        before = math.floor(self.time / 0.4)
        self.time += h
        if math.floor(self.time / 0.4) != before:
            mo.find_orphans(self.phi, self.box, self.org, st, alive)
            self._wrap()

    def _nuclei(self, h: float) -> None:
        st, nuc, M = self.st, self.nuc, self.M
        push = np.empty((M, 2))
        nucleus_push(self.phi, self.org, st, nuc, self.alive, push)
        # a cell crawling towards light pulls its nucleus along harder
        k = 1.0 - np.exp(-h / NUC_TAU * (1.0 + 2.0 * st[:, S_RESP]))
        ahead = 0.9 * st[:, S_RESP]
        for c, (n, b, m) in enumerate(((S_NX, S_BX, S_CX), (S_NY, S_BY, S_CY))):
            step = k * (st[:, b] + ahead * (st[:, m] - st[:, b]) - st[:, n]) + (1.0 - math.exp(-6.0 * h)) * push[:, c]
            step = np.clip(step, -5.0 * h, 5.0 * h) * self.alive
            st[:, n] += step
            nuc[:, 2 + c] += (1.0 - math.exp(-h / 0.4)) * (step / h - nuc[:, 2 + c])
        # squeezed and turned by the cell body
        want = 1.12 + 0.24 * np.clip(st[:, S_ELONG] - 1.0, 0.0, 2.2)
        nuc[:, 1] += (1.0 - math.exp(-h / 7.0)) * (want - nuc[:, 1])
        d = (st[:, S_AXIS] - nuc[:, 0] + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        nuc[:, 0] += d * (1.0 - math.exp(-h / 9.0)) + 0.035 * math.sqrt(h) * self._noise(M)
        # nuclear outlines breathe; high harmonics stay small or the nucleus looks square
        self._ou(self.nuc_h, 14.0, 0.026 * np.array([1.0, 1.0, 0.7, 0.7, 0.4, 0.4]), self._noise(M, N_HARM), h)
        a = math.sqrt(h)
        for f, amp, rim in ((self.nucleoli, 0.016, 0.66), (self.chroc, 0.014, 0.88)):
            f[:, :, :2] += amp * a * self._noise(*f.shape[:2], 2)
            r = np.hypot(f[:, :, 0], f[:, :, 1])
            f[:, :, :2] *= np.minimum(1.0, 1.0 - 0.5 * h * np.maximum(r - rim, 0.0) / np.maximum(r, 1e-6))[..., None]
        live = self.gran[:, :, 2]
        self._ou(live, 25.0, 1.3, self._noise(M, N_GRAN), h)
        # vesicles switch between resting and running
        flip = self.rng.random((M, N_GRAN)) < h * np.where(self.gran[:, :, 5] > 0, 0.30, 0.045)
        self.gran[:, :, 5] = np.where(flip, np.where(self.gran[:, :, 5] > 0, 0.0, 0.7), self.gran[:, :, 5])

    def _ruffles(self, h: float) -> None:
        """Membrane folds rise at active edges and travel towards the cell body."""
        ru, st, rng = self.ruffle, self.st, self.rng
        ru[:, :, 2] += h
        ru[:, :, 5] *= ru[:, :, 2] < ru[:, :, 3]
        k = self.base / 20.0
        go = self.alive & (st[:, S_EHILL] > 0.35) & (rng.random(self.M) < 1.0 - math.exp(-1.5 * h))
        for i in np.flatnonzero(go):
            free = np.flatnonzero(ru[i, :, 5] <= 0.0)
            if len(free):
                ru[i, free[0]] = (st[i, S_EX], st[i, S_EY], 0.0, rng.uniform(3.0, 7.0), k * rng.uniform(1.3, 2.6),
                                  rng.uniform(0.35, 1.0) * st[i, S_EHILL], k * rng.uniform(4.0, 12.0), rng.uniform(0.7, 1.3))

        # transverse arcs condense at the base of the lamellipodium and flow back with the lamella
        arc = self.arc
        arc[:, :, 2] += h
        arc[:, :, 5] *= arc[:, :, 2] < arc[:, :, 3]
        go = self.alive & (st[:, S_EHILL] > 0.30) & (rng.random(self.M) < 1.0 - math.exp(-0.75 * h))
        for i in np.flatnonzero(go):
            free = np.flatnonzero(arc[i, :, 5] <= 0.0)
            if len(free):
                arc[i, free[0]] = (st[i, S_EX], st[i, S_EY], 0.0, rng.uniform(7.0, 13.0), k * rng.uniform(0.7, 1.3),
                                   rng.uniform(0.4, 1.0), k * rng.uniform(9.0, 19.0), rng.uniform(0.45, 0.80))

    def _tethers(self, h: float) -> None:
        """Edges peeling off a living adhesion leave a retraction fibre behind."""
        fa, te = self.fa, self.tether
        update_tethers(te, self.phi, self.org, self.st, h)
        self.trail[:, 2] *= math.exp(-h / T_TRAIL)
        left = (fa[:, :, F_S] > 0.25) & (fa[:, :, F_OUT] < 0.35) & self.alive[:, None]
        for i, k in np.argwhere(left):
            fa[i, k, F_ON] = 0.0
            if fa[i, k, F_OUT] < 0.0:
                continue
            fa[i, k, F_OUT] = -1.0
            fa[i, k, F_S] = 0.2         # the footprint fades, its hold passes to the fibre
            self._leave_trace(fa[i, k, F_X], fa[i, k, F_Y])
            if self.rng.random() < 0.75:
                self._add_tether(i, fa[i, k, F_X], fa[i, k, F_Y], RETRACTION, self.rng.uniform(5.0, 15.0))
        mid = np.flatnonzero((te[:, R_S] > 0) & (te[:, R_KIND] == MIDBODY))
        for k in mid:
            i, j = int(te[k, R_CELL]), int(te[k, R_PEER])
            te[k, R_AGE] += h
            far = math.hypot(self.st[i, S_CX] - self.st[j, S_CX], self.st[i, S_CY] - self.st[j, S_CY])
            if te[k, R_AGE] > te[k, R_LIFE] or not (self.alive[i] and self.alive[j]) or far > 4.5 * self.base:
                te[k, R_ON] = 0.0
            if te[k, R_ON] == 1.0:
                te[k, R_S] += (1.0 - te[k, R_S]) * (1.0 - math.exp(-h / 0.9))
            else:
                te[k, R_S] *= math.exp(-h / 0.7)
                te[k, R_S] *= te[k, R_S] > 0.02

    def _leave_trace(self, x: float, y: float) -> None:
        """Crawling cells leave crumbs of membrane on the glass."""
        rng = self.rng
        for _ in range(int(rng.integers(1, 4))):
            self.trail[self._next_trail] = (x + rng.normal(0, 1.1), y + rng.normal(0, 1.1),
                                            rng.uniform(0.3, 1.0), rng.uniform(0.20, 0.42))
            self._next_trail = (self._next_trail + 1) % len(self.trail)

    def _add_tether(self, i, x, y, kind, life, peer=0) -> None:
        free = np.flatnonzero(self.tether[:, R_S] <= 0.0)
        if len(free):
            self.tether[free[0]] = (x, y, i, 1e-3 if kind == RETRACTION else 0.08, 1.0, 0.0, life,
                                    self.rng.normal(0.0, 0.05), kind, peer)

    def _wrap(self) -> None:
        """The dish is periodic: move whole cells by one period, never their pieces."""
        c = self.st[:, [S_CX, S_CY]]
        size = np.array([self.W, self.H])
        move = -np.floor(c / size).astype(np.int64) * size
        for i in np.flatnonzero(self.alive & np.any(move != 0, axis=1)):
            if np.any((self.tether[:, R_S] > 0) & (self.tether[:, R_KIND] == MIDBODY)
                      & ((self.tether[:, R_CELL] == i) | (self.tether[:, R_PEER] == i))):
                continue        # sisters stay in one frame while they are joined
            self._translate(i, *move[i])

    def _translate(self, i: int, dx: int, dy: int) -> None:
        self.org[i] += (dx, dy)
        for cx, cy in ((S_CX, S_CY), (S_NX, S_NY), (S_BX, S_BY)):
            self.st[i, cx] += dx
            self.st[i, cy] += dy
        for f in (self.fa[i], self.gran[i], self.bleb[i], self.ruffle[i], self.arc[i]):
            f[:, 0] += dx
            f[:, 1] += dy
        self.mito[i] += (dx, dy)
        mine = (self.tether[:, R_CELL] == i) & (self.tether[:, R_KIND] == RETRACTION)
        self.tether[mine, R_X] += dx
        self.tether[mine, R_Y] += dy

    # ── life and death ────────────────────────────────────────────────

    def _life(self, h: float) -> None:
        if h <= 0.0:
            return
        alive, mode, clock, st = self.alive, self.mode, self.clock, self.st
        clock += h
        self.next_div -= h * ((mode == INTERPHASE) & alive)
        k = 1.0 - math.exp(-h / 25.0)
        for c in (0, 1, 4, 5):
            self.look[:, c] += k * (self.look_goal[:, c] - self.look[:, c])
        # daughters keep growing for a while
        self.grow += (1.0 - np.exp(-h / 55.0)) * (1.0 - self.grow)
        calm = mode == INTERPHASE
        st[calm, S_AREAF] = self.grow[calm]
        due = np.flatnonzero(alive & calm & (self.next_div <= 0.0))
        if len(due):
            if alive.sum() < self.M - 1:
                self._start_mitosis(int(due[0]))
            else:
                self.next_div[due] = self.rng.uniform(5.0, 15.0, len(due))
        busy = np.flatnonzero(alive & (mode != INTERPHASE))
        for i in busy:
            (self._rounding, self._metaphase, self._anaphase, self._spreading,
             self._dying, self._floating)[mode[i] - 1](int(i), h)
        self._blebs(h)
        # keep the culture at its density
        spare = (alive & (mode < DYING)).sum() - self.n_target
        if spare > 0 and not np.any(mode == DYING) and self.rng.random() < 1.0 - math.exp(-h * spare / 14.0):
            c = st[:, [S_CX, S_CY]]
            ok = np.flatnonzero(alive & calm & (self.next_div > 60.0) & (self.grow > 0.8))
            if len(ok):
                d = np.abs(c[ok] - (self.W / 2, self.H / 2)).max(1)
                ok = ok[d > 1.6 * self.base] if np.any(d > 1.6 * self.base) else ok
                self._start_dying(int(self.rng.choice(ok)))

    def _set(self, i: int, mode: int) -> None:
        self.mode[i], self.clock[i] = mode, 0.0

    def _start_mitosis(self, i: int) -> None:
        self._set(i, ROUNDING)
        st, rng = self.st[i], self.rng
        st[S_DIVAX] = st[S_AXIS] + rng.normal(0.0, 0.25)    # spindles follow the old long axis
        r = self.nuc_r[i]
        a, d = rng.uniform(0, 2 * math.pi, N_CHROM), r * 0.92 * np.sqrt(rng.random(N_CHROM))
        ch = self.chrom[i]
        ch[:, 0], ch[:, 1] = d * np.cos(a), d * np.sin(a)
        ch[:, 2] = rng.uniform(0, math.pi, N_CHROM)
        ch[:, 3] = rng.uniform(0.6, 1.8, N_CHROM) * r / 8.0
        ch[:, 4] = rng.uniform(0.75, 1.1, N_CHROM)
        ch[:, 5] = rng.normal(0.0, 1.0, N_CHROM)

    def _chromosomes(self, i: int, along, across, angle, tau: float, jitter: float, h: float) -> None:
        """Let chromosome arms relax towards target positions given in the spindle frame."""
        ch, t = self.chrom[i], self.st[i, S_DIVAX]
        c, s = math.cos(t), math.sin(t)
        k = 1.0 - math.exp(-h / tau)
        ch[:, 0] += k * (across * c - along * s - ch[:, 0])
        ch[:, 1] += k * (across * s + along * c - ch[:, 1])
        ch[:, 2] += k * ((t + angle - ch[:, 2] + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
        ch[:, :2] += jitter * math.sqrt(h) * self._noise(N_CHROM, 2)

    def _plate(self, i: int):
        u = np.linspace(-1.0, 1.0, N_CHROM // 2).repeat(2)
        size = PLATE * self.base * (self.par[i, P_AREA] / 2160.0 * (20.0 / self.base) ** 2) ** 0.33
        return (u + 0.07 * self.chrom[i, ::-1, 5]) * size

    def _across(self, i: int, along: np.ndarray, wide: float) -> np.ndarray:
        """Distance of each arm from the ideal plate: the plate is bent, and its chromosomes
        keep oscillating to and fro between the spindle poles."""
        u, t = along / (PLATE * self.base), self.time
        own = self.chrom[i, :, 5]
        a, b = 6.28 * self.look[i, 2], 6.28 * self.look[i, 3]
        bend = 0.045 * np.sin(2.3 * u + a + 0.13 * t) + 0.030 * np.sin(5.1 * u + b - 0.21 * t)
        return self.base * (wide * own + bend + 0.028 * np.sin((0.7 + 0.25 * own) * t + 9.0 * own))

    def _rounding(self, i: int, h: float) -> None:
        t, st = self.clock[i], self.st[i]
        self.cond[i] = _smooth(t / 5.5)
        st[S_ROUND] = _ramp((t - 1.0) / (T_ROUND - 1.5))
        self._mitotic_blebs(i, h)
        st[S_AREAF] = self.grow[i] + (ROUND_AREA - self.grow[i]) * st[S_ROUND]
        self.nebd[i] = _smooth((t - 5.0) / 3.5)
        if t > 7.0:
            along = self._plate(i)
            g = _smooth((t - 7.0) / 6.0)
            self._chromosomes(i, along, self._across(i, along, 0.045 + 0.09 * (1.0 - g)), 0.9 * self.chrom[i, :, 5],
                              4.0 - 2.6 * g, 0.10, h)
        else:
            self.chrom[i, :, :2] += 0.05 * math.sqrt(h) * self._noise(N_CHROM, 2)
        if t > T_ROUND:
            self._set(i, METAPHASE)

    def _mitotic_blebs(self, i: int, h: float) -> None:
        if self.st[i, S_ROUND] > 0.5 and self.rng.random() < 1.0 - math.exp(-0.45 * h):
            self._bleb(i, self.rng.uniform(0, 2 * math.pi), 3.2)

    def _metaphase(self, i: int, h: float) -> None:
        st = self.st[i]
        st[S_ROUND], st[S_AREAF], self.cond[i], self.nebd[i] = 1.0, ROUND_AREA, 1.0, 1.0
        st[S_DIVAX] += 0.09 * math.sqrt(h) * self._noise(1)[0]      # the spindle rocks
        self._mitotic_blebs(i, h)
        along = self._plate(i)
        self._chromosomes(i, along, self._across(i, along, 0.045), 0.9 * self.chrom[i, :, 5], 1.3, 0.12, h)
        if self.clock[i] > T_META:
            self._set(i, ANAPHASE)

    def _anaphase(self, i: int, h: float) -> None:
        t, st = self.clock[i], self.st[i]
        side = np.where(np.arange(N_CHROM) % 2 == 0, 1.0, -1.0)
        along = self._plate(i) * (1.0 - 0.25 * _smooth(t / 5.0))
        sep = 0.46 * self.base * _smooth(t / 5.0)
        bow = 1.0 - 0.28 * (along / max(np.abs(along).max(), 1e-6)) ** 2
        self._chromosomes(i, along, side * sep * bow + 0.036 * self.base * self.chrom[i, :, 5],
                          0.35 * self.chrom[i, :, 5], 0.7, 0.06, h)
        st[S_FURROW] = _smooth((t - T_FURROW) / 3.0) * (1.0 + 0.10 * max(t - 6.0, 0.0))
        st[S_AREAF] = ROUND_AREA * (1.0 + 0.30 * _smooth(t / 4.0))
        if t > T_FURROW + 1.0 and self.rng.random() < 1.0 - math.exp(-1.1 * h):
            self._bleb(i, st[S_DIVAX] + self.rng.choice([0.0, math.pi]) + self.rng.normal(0.0, 0.7), 4.5)
        if t > 3.5:
            neck = self._neck(i)
            if neck < 0.42 or t > 16.0:
                self._split(i)

    def _neck(self, i: int) -> float:
        """Largest ``phi`` across the division plane."""
        st = self.st[i]
        c, s = math.cos(st[S_DIVAX]), math.sin(st[S_DIVAX])
        best = 0.0
        for q in np.arange(-0.8 * self.base, 0.8 * self.base, 0.5):
            v, _, _ = sample(self.phi[i], st[S_CX] - q * s - self.org[i, 0], st[S_CY] + q * c - self.org[i, 1])
            best = max(best, v)
        return best

    def _split(self, i: int) -> None:
        free = np.flatnonzero(~self.alive)
        if not len(free):
            return
        j, P, st = int(free[0]), self.P, self.st
        t = st[i, S_DIVAX]
        c, s = math.cos(t), math.sin(t)
        cx, cy = st[i, S_CX], st[i, S_CY]
        yy, xx = np.mgrid[:P, :P]
        u = (xx + self.org[i, 0] - cx) * c + (yy + self.org[i, 1] - cy) * s
        cut = (1.0 / (1.0 + np.exp(np.clip(-4.0 * u, -50, 50)))).astype(np.float32)
        for f in (self.st, self.par, self.org, self.nuc, self.nuc_h, self.look, self.gran, self.gvel, self.mito,
                  self.mdir, self.mamp, self.chrom, self.cond, self.nebd, self.nucleoli, self.chroc):
            f[j] = f[i]
        self.phi[j] = self.phi[i] * cut
        self.phi[i] *= 1.0 - cut
        self.fa[i] = self.fa[j] = 0.0
        self.sf[i] = self.sf[j] = 0.0
        self.ruffle[i] = self.ruffle[j] = 0.0
        self.arc[i] = self.arc[j] = 0.0
        self.bleb[j], self.bleb_t[j] = 0.0, -1.0
        self.alive[j], self.weight[j], self.lift[j], self.float[j] = True, 1.0, 0.0, 0.0
        self._new_id(j)
        self._new_id(i)
        area_m = self.par[i, P_AREA]
        for k, side in ((j, 1.0), (i, -1.0)):
            f = self.phi[k]
            f[f < 1e-4] = 0.0
            self.rac[k], self.lam[k] = 0.35 * (f > 0), 0.1 * (f > 0)
            look = self.look[k].copy()
            self._traits(k)
            # sisters start out identical and slowly become individuals; their texture stays
            self.look_goal[k] = 0.5 * look + 0.5 * self.look[k]
            self.look[k] = look
            self.par[k, P_AREA] = 0.5 * (self.par[k, P_AREA] + area_m)
            self.st[k, [S_FURROW, S_RAC]] = 0.0
            self._refresh(k)
            # half of the chromosomes and organelles go to each side
            ch = self.chrom[k]
            mine = (ch[:, 0] * c + ch[:, 1] * s) * side > 0
            ch[~mine, 4] = 0.0
            nx, ny = cx + ch[mine, 0].mean(), cy + ch[mine, 1].mean()
            ch[:, 0] += cx - nx
            ch[:, 1] += cy - ny
            # the granules stay where they are although the nucleus is a new one
            self.st[k, S_TX] += nx - self.st[k, S_NX]
            self.st[k, S_TY] += ny - self.st[k, S_NY]
            self.st[k, S_NX], self.st[k, S_NY] = nx, ny
            self.st[k, S_AXIS] = t + 0.5 * math.pi
            self.st[k, S_PX], self.st[k, S_PY] = side * c, side * s
            self.grow[k] = 0.62
            self.st[k, S_AREAF] = self.st[k, S_AREA] / self.par[k, P_AREA]
            self._keep_side(k, cx, cy, c * side, s * side)
            self._fill_nucleus(k)
            self.nuc[k, 0], self.nuc[k, 1] = t + 0.5 * math.pi, 1.5
            self.next_div[k] = CYCLE * self.rng.uniform(0.8, 1.2)
            self._set(k, SPREADING)
        # retraction fibres of the mother stay with the nearer daughter
        te = self.tether
        far = (te[:, R_S] > 0) & (te[:, R_CELL] == i) & (te[:, R_KIND] == RETRACTION)
        far &= ((te[:, R_X] - cx) * c + (te[:, R_Y] - cy) * s) > 0
        te[far, R_CELL] = j
        self._add_tether(i, cx, cy, MIDBODY, self.rng.uniform(11.0, 17.0), peer=j)

    def _keep_side(self, k: int, cx: float, cy: float, c: float, s: float) -> None:
        """Organelles beyond the furrow belong to the sister; new ones appear faint and grow."""
        g = self.gran[k]
        away = (g[:, 0] - cx) * c + (g[:, 1] - cy) * s < 0
        m = self.mito[k].mean(1)
        gone = (m[:, 0] - cx) * c + (m[:, 1] - cy) * s < 0
        self._fill(k, np.flatnonzero(away), np.flatnonzero(gone))
        self.gran[k, away, 4] *= -1.0       # negative amplitude: still to be made
        self.mamp[k, gone] *= -1.0
        self.ramp[k] = 0.0

    def _spreading(self, i: int, h: float) -> None:
        t, st = self.clock[i], self.st[i]
        g = _ramp((t - 1.5) / (T_SPREAD - 2.0))
        st[S_ROUND] = 1.0 - g
        self.grow[i] = max(self.grow[i], 0.62)
        a0 = 0.5 * ROUND_AREA * 1.25
        st[S_AREAF] = a0 + (self.grow[i] - a0) * g
        self.cond[i] = 1.0 - _smooth((t - 1.0) / 9.0)
        self.nebd[i] = 1.0 - _smooth(t / 6.0)
        k = 1.0 - math.exp(-h / 5.0)
        self.chrom[i, :, :2] *= 1.0 - 0.25 * k
        self.st[i, S_NR] = self.nuc_r[i] * (0.62 + 0.38 * _smooth(t / 14.0))
        self.ramp[i] = _smooth(t / 14.0)
        if t < 5.0 and self.rng.random() < 1.0 - math.exp(-0.8 * h):
            self._bleb(i, self.rng.uniform(0, 2 * math.pi), 4.0)
        if t > T_SPREAD:
            self.gran[i, :, 4] = np.abs(self.gran[i, :, 4])
            self.mamp[i] = np.abs(self.mamp[i])
            self.cond[i] = self.nebd[i] = 0.0
            st[S_ROUND] = 0.0
            self._set(i, INTERPHASE)

    def _start_dying(self, i: int) -> None:
        self._set(i, DYING)
        self.chrom[i, :, 4] = 0.0

    def _dying(self, i: int, h: float) -> None:
        t, st = self.clock[i], self.st[i]
        st[S_ROUND] = _ramp(t / 11.0)
        st[S_AREAF] = self.grow[i] + (0.17 - self.grow[i]) * _ramp(t / 11.5)
        st[S_NR] = self.nuc_r[i] * (1.0 - 0.42 * _smooth((t - 1.0) / 8.0))
        if t > 2.5 and self.rng.random() < 1.0 - math.exp(-3.2 * h):
            self._bleb(i, self.rng.uniform(0, 2 * math.pi), 6.0)
        if t > T_DIE:
            self._set(i, FLOATING)
            a = self.rng.uniform(0, 2 * math.pi)
            self.float[i] = 0.0
            self.look[i, 6] = a / (2 * math.pi)

    def _floating(self, i: int, h: float) -> None:
        t, st = self.clock[i], self.st[i]
        g = _smooth(t / T_FLOAT)
        self.weight[i] = 1.0 - _smooth(t / 5.0)
        self.fade[i] = 1.0 - _smooth((t - 0.55 * T_FLOAT) / (0.44 * T_FLOAT))      # out of the light path
        st[S_GHOST] = 1.0 - self.weight[i]
        self.lift[i] = 46.0 * g * g + 4.0 * _smooth(t / 5.0)
        a = 2 * math.pi * self.look[i, 6] + 0.6 * math.sin(0.25 * t)
        v = 2.4 * _smooth(t / 9.0)
        self.float[i] += h * v * np.array([math.cos(a), math.sin(a)])
        if self.rng.random() < 1.0 - math.exp(-0.6 * h):
            self._bleb(i, self.rng.uniform(0, 2 * math.pi), 3.0)
        if t > T_FLOAT:
            self._remove(i)

    def _remove(self, i: int) -> None:
        self.alive[i] = False
        self.phi[i] = 0.0
        self.box[i] = 0
        for f in (self.st, self.fa, self.sf, self.bleb, self.gvel, self.mdir, self.ruffle, self.arc):
            f[i] = 0.0
        self.mode[i], self.cond[i], self.nebd[i], self.grow[i] = INTERPHASE, 0.0, 0.0, 1.0
        self.lift[i], self.weight[i], self.fade[i], self.bleb_t[i] = 0.0, 1.0, 1.0, -1.0
        self.float[i] = 0.0
        self.tether[(self.tether[:, R_CELL] == i) | (self.tether[:, R_PEER] == i), R_S] = 0.0

    def _bleb(self, i: int, angle: float, strength: float) -> None:
        """The membrane tears off the cortex: a bubble shoots out and is slowly pulled back."""
        free = np.flatnonzero(self.bleb_t[i] < 0.0)
        if not len(free):
            return
        cx, cy = self.st[i, S_CX], self.st[i, S_CY]
        r = 1.5 * self.base
        x, y, _ = edge_towards(self.phi, self.org, i, cx + r * math.cos(angle), cy + r * math.sin(angle), cx, cy)
        self.bleb[i, free[0], :2] = x, y
        self.bleb_t[i, free[0]] = 0.0
        self.look[i, 7] = strength

    def _blebs(self, h: float) -> None:
        run = self.bleb_t >= 0.0
        if not run.any():
            return
        t = self.bleb_t
        t[run] += h
        amp = self.look[:, 7, None]
        out = amp * np.sin(np.clip(t / 0.9, 0.0, 1.0) * math.pi)
        back = -0.35 * amp * np.sin(np.clip((t - 1.1) / 2.6, 0.0, 1.0) * math.pi)
        self.bleb[:, :, 2] = np.where(run, np.where(t < 0.9, out, back), 0.0)
        t[t > 3.7] = -1.0
        self.bleb[:, :, 2][t < 0.0] = 0.0
