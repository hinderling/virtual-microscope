"""Living three-dimensional tissue of a tumour spheroid.

Every cell is one soft particle in 3D.  Nothing is scripted to sit in a layer; the
layers follow from what the cells do:

* **Turnover** -- well-oxygenated cells near the surface cycle and divide.  Cells
  that end up deeper than oxygen reaches die, condense, break up and are finally
  dissolved.  Volume gained at the rim and lost in the core drives a slow inward
  creep of the whole tissue ("treadmilling"), so a cell born at the surface is
  carried towards the core over its life.
* **Mechanics** -- overdamped soft repulsion and adhesion between neighbours, plus
  surface tension.  Neighbours push back on dividing cells, close the hole behind a
  cell that leaves, and squeeze each other out of round (``stress`` -> shape).
* **Division** -- a cell rounds up, its chromosomes line up in a plate, and the cell
  splits into two lobes that start at the *same* position with the mother's size.
  They move apart and shrink to half the volume each, so nothing ever pops.
* **Death** -- necrosis in the core (leaky, pyknotic nucleus, fragments, fading) and
  apoptosis at the rim (blebbing, shrinking, detaching).  Detached cells and
  fragments drift in the medium and settle around the spheroid.

Distances are world pixels (= um), relative to the centre of the spheroid; ``z``
points away from the objective.  Times are simulated seconds; biology is heavily
compressed so that a student sees it happen.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates

MAX_SUBSTEP = 0.5       # longest integration step (s); keeps the relaxation stable

# Cell cycle
T_ROUND, T_META = 7.0, 7.0        # rounding up, metaphase
T_SPLIT = T_ROUND + T_META        # anaphase onset: one particle becomes two
T_SEP = 9.0                       # sisters move apart
T_CUT = 8.0                       # the bridge between them is cut
T_RESPREAD = 14.0                 # sisters lose their roundness again
CYCLE = 560.0                     # mean time between divisions of a rim cell
T_REGROW = 90.0                   # daughter grows back to full volume
MITOTIC_SWELL = 0.09              # cells take up water when they round up
SISTER_SHRINK = 1.0 - 0.5 ** (1.0 / 3.0)

# Death
NECROSIS_RATE = 0.05              # per s, once oxygen has run out
CORE_LIFE = 230.0                 # s a dead core cell stays recognisable ...
LOOSE_LIFE = 80.0                 # ... and a shed one, which is soon washed apart
LYSIS = 60.0                      # then it needs this long to dissolve
COLLAPSE = 45.0                   # s in which the tissue sinks into holes left by dissolved cells
SHED_RATE = 4.5e-4                # apoptosis of an exposed rim cell, per s
BUD_RATE = 0.8e-4                 # live cells leaving the surface, per s
HEAT_KILL = 0.012                 # per s and degree above 42 C

# Mechanics
STIFF, STICK = 0.55, 0.30         # repulsion / adhesion rate (1/s)
REACH_ADH = 1.42                  # adhesion ends at this multiple of the contact distance
TENSION = 0.055                   # inward pull on exposed cells (um/s)
CRAWL_RIM, CRAWL_BULK = 0.10, 0.03   # active motion (um/s)
CRAWL_TAU = 40.0                  # its persistence (s)
SHAPE_TAU = 28.0                  # wobble of the cell outline (s)

GRID = 5.0                        # voxel of the depth map (um)


def rotate(v: np.ndarray, m: np.ndarray) -> np.ndarray:
    """``v @ m.T`` for rows ``v``, without BLAS.

    Apple's Accelerate reads past the end of small factors (seen for 9 x 3): harmless most of the
    time, but it kills Python when the array happens to end at the edge of a memory region.
    """
    return np.einsum("ij,kj->ik", v, m)


def smooth(x):
    """C2-continuous step from 0 to 1."""
    u = np.clip(x, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


# ── Compiled kernels ─────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def _pair_forces(pos, r, w, coh, sis, sis_len, hold, free, F, S, N, W, K):
    """Contact forces between neighbours, found with a uniform grid.

    In:  ``w`` weight of a cell in a contact, ``coh`` its stickiness; ``sis``/``sis_len``/``hold``
         index of the sister cell, their set distance and how firmly the spindle holds it;
         ``free`` marks cells that have left the tissue.
    Out: ``F`` force, ``S`` stress tensor, ``N``/``W`` mean direction towards open space (weighted
         sum and weight), ``K`` closeness of the nearest cell that belongs to the tissue.
    """
    n = pos.shape[0]
    F[:] = 0.0
    S[:] = 0.0
    N[:] = 0.0
    W[:] = 0.0
    K[:] = 0.0
    if n < 2:
        return
    rmax = 0.0
    lo = np.array([1e9, 1e9, 1e9])
    hi = -lo
    for i in range(n):
        rmax = max(rmax, r[i])
        for k in range(3):
            lo[k] = min(lo[k], pos[i, k])
            hi[k] = max(hi[k], pos[i, k])
    size = 2.0 * rmax * REACH_ADH + 1e-3
    nx = int((hi[0] - lo[0]) / size) + 1
    ny = int((hi[1] - lo[1]) / size) + 1
    nz = int((hi[2] - lo[2]) / size) + 1
    head = np.full(nx * ny * nz, -1, np.int64)
    link = np.empty(n, np.int64)
    cx = np.empty(n, np.int64)
    cy = np.empty(n, np.int64)
    cz = np.empty(n, np.int64)
    for i in range(n - 1, -1, -1):
        cx[i] = int((pos[i, 0] - lo[0]) / size)
        cy[i] = int((pos[i, 1] - lo[1]) / size)
        cz[i] = int((pos[i, 2] - lo[2]) / size)
        c = (cz[i] * ny + cy[i]) * nx + cx[i]
        link[i] = head[c]
        head[c] = i
    for i in range(n):
        xi, yi, zi, ri = pos[i, 0], pos[i, 1], pos[i, 2], r[i]
        for gz in range(max(0, cz[i] - 1), min(nz, cz[i] + 2)):
            for gy in range(max(0, cy[i] - 1), min(ny, cy[i] + 2)):
                for gx in range(max(0, cx[i] - 1), min(nx, cx[i] + 2)):
                    j = head[(gz * ny + gy) * nx + gx]
                    while j >= 0:
                        if j > i:
                            dx = xi - pos[j, 0]
                            dy = yi - pos[j, 1]
                            dz = zi - pos[j, 2]
                            d2 = dx * dx + dy * dy + dz * dz
                            rest = ri + r[j]
                            if d2 < (REACH_ADH * rest) ** 2:
                                d = math.sqrt(d2) + 1e-9
                                f = 0.0
                                u = d / rest
                                ww = w[i] * w[j]
                                if u < 1.0:
                                    f = STIFF * rest * (1.0 - u) * (1.0 + 1.5 * (1.0 - u))
                                else:
                                    q = (u - 1.0) / (REACH_ADH - 1.0)
                                    f = -STICK * rest * (u - 1.0) * (1.0 - q) ** 2 * coh[i] * coh[j]
                                if sis[i] == j and hold[i] > 0.0:
                                    # Sister cells: the spindle, then the midbody, sets the distance
                                    f = hold[i] * 1.6 * (sis_len[i] - d) + (1.0 - hold[i]) * f
                                    ww = hold[i] + (1.0 - hold[i]) * ww
                                dx /= d
                                dy /= d
                                dz /= d
                                fw = f * ww
                                F[i, 0] += fw * dx
                                F[i, 1] += fw * dy
                                F[i, 2] += fw * dz
                                F[j, 0] -= fw * dx
                                F[j, 1] -= fw * dy
                                F[j, 2] -= fw * dz
                                for a in (i, j):
                                    S[a, 0] += fw * dx * dx
                                    S[a, 1] += fw * dy * dy
                                    S[a, 2] += fw * dz * dz
                                    S[a, 3] += fw * dx * dy
                                    S[a, 4] += fw * dx * dz
                                    S[a, 5] += fw * dy * dz
                                e = ww * (1.0 - (d / (REACH_ADH * rest)) ** 2) * min(coh[i], coh[j])
                                N[i, 0] += e * dx
                                N[i, 1] += e * dy
                                N[i, 2] += e * dz
                                N[j, 0] -= e * dx
                                N[j, 1] -= e * dy
                                N[j, 2] -= e * dz
                                near = 1.0 - (d / (REACH_ADH * rest)) ** 2
                                if not free[j]:
                                    K[i] = max(K[i], near)
                                if not free[i]:
                                    K[j] = max(K[j], near)
                                W[i] += e
                                W[j] += e
                        j = link[j]


@njit(cache=True, nogil=True)
def _stamp(vol, pos, rad, origin):
    """Mark voxels covered by tissue."""
    nz, ny, nx = vol.shape
    for i in range(pos.shape[0]):
        R = rad[i]
        c0 = (pos[i, 0] - origin) / GRID
        c1 = (pos[i, 1] - origin) / GRID
        c2 = (pos[i, 2] - origin) / GRID
        q = R / GRID
        for k in range(max(0, int(c2 - q)), min(nz, int(c2 + q) + 2)):
            for j in range(max(0, int(c1 - q)), min(ny, int(c1 + q) + 2)):
                for m in range(max(0, int(c0 - q)), min(nx, int(c0 + q) + 2)):
                    if (k - c2) ** 2 + (j - c1) ** 2 + (m - c0) ** 2 < q * q:
                        vol[k, j, m] = 1


# ── Tissue ───────────────────────────────────────────────────────────────────

class Tissue:
    """State and dynamics of all cells and debris of one spheroid."""

    def __init__(self, radius: float, n_cells: int, necrotic_fraction: float,
                 quiescent_fraction: float, max_cells: int, seed: int):
        self.rng = np.random.default_rng(int(seed))
        self.R0 = float(radius)
        self.max_cells = int(max_cells)
        # Oxygen reaches a fixed depth, whatever the size of the spheroid
        self.viable_depth = max(6.0, self.R0 * (1.0 - necrotic_fraction))
        self.prolif_depth = max(4.0, self.R0 * (1.0 - necrotic_fraction - quiescent_fraction))
        self.time = 0.0            # culture time (s)
        self.clock = 0.0           # activity clock: runs slower in the cold
        self.activity = 1.0
        self.growth_rate = 1.0     # proliferation relative to the untreated culture
        self.carrying = min(self.max_cells, int(1.6 * n_cells))
        self.killed_by_drug = 0
        self.arena = 250.0         # half width of the medium in which loose cells drift
        self.confine = None        # optional callable(x, y) -> (x, y): well wall
        self._flow_r = np.linspace(0.0, 2.2 * self.R0 + 60.0, 48)
        self._flow_v = np.zeros_like(self._flow_r)
        self._depth_age = 1e9
        self._seed_cells(int(n_cells))
        self._seed_debris()
        self._equilibrate()

    # ── Initial state ────────────────────────────────────────────────────

    def _seed_cells(self, n: int) -> None:
        rng, R = self.rng, self.R0
        volume = 4.0 / 3.0 * math.pi * R ** 3 / max(n, 1)
        self.spacing = float((volume * 1.27) ** (1.0 / 3.0))
        a = self.spacing
        # Never a perfect ball: slightly oval, with low-order bumps on the surface
        oval = np.exp(np.clip(rng.normal(0.0, 0.045, 3), -0.08, 0.08))
        oval /= np.cbrt(oval.prod())
        d = rng.normal(size=(9, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        amp = rng.normal(0.0, 0.05, 9)
        # Dart throwing keeps cells apart without any lattice order
        pts = np.empty((0, 3))
        m = int(n * 1.0)
        while len(pts) < m:
            p = rng.uniform(-1.2 * R, 1.2 * R, (4 * m, 3))
            u = np.linalg.norm(p, axis=1) + 1e-9
            lump = (np.maximum(rotate(p / u[:, None], d), 0.0) ** 3 * amp).sum(axis=1)
            pts = np.vstack([pts, p[u < 0.965 * R * (1.0 + lump - 0.02)]])
        pos = pts[:m] * oval
        self.n = m
        k = m
        self.pos = pos
        self.r_full = 0.5 * a * np.clip(rng.lognormal(0.0, 0.10, k), 0.78, 1.30)
        self.g = 1.0 - 0.5 * np.exp(-rng.uniform(0.0, CYCLE, k) / T_REGROW)   # volume relative to a full-grown cell
        self.rm = self.r_full.copy()                       # mother's radius at the split
        self.mot = rng.normal(size=(k, 3))
        self.shp = rng.normal(size=(k, 6))
        self.stress = np.zeros((k, 6))
        self.normal = np.zeros((k, 3))
        self.expo = np.zeros(k)
        self.depth = np.maximum(0.0, R - np.linalg.norm(pos / oval, axis=1))
        self.cyc = rng.uniform(0.0, 1.0, k)
        self.cyc_len = CYCLE * rng.uniform(0.75, 1.25, k)
        self.mit = np.full(k, -1.0)                        # time since mitotic entry, -1 = interphase
        self.axis = np.tile([1.0, 0.0, 0.0], (k, 1))
        self.sis = np.full(k, -1, np.int64)
        self.ts = np.full(k, 1e6)                          # time since the split
        self.dead = np.full(k, -1.0)                       # time since the onset of death, -1 = alive
        self.apop = np.zeros(k, bool)                      # apoptosis (True) or necrosis
        self.life = CORE_LIFE * rng.uniform(0.6, 1.5, k)
        self.det = np.full(k, -1.0)                        # time since detachment, -1 = in the tissue
        self.touch = np.zeros(k)                           # contact with the tissue (loose cells)
        self.vol = 0.5 ** 3 * np.ones(k)                   # tissue volume at the previous step
        self.sens = rng.normal(size=k)                     # individual robustness
        self.drug = np.zeros(k)                            # drug taken up
        self.cal0 = np.clip(rng.lognormal(0.0, 0.32, k), 0.45, 1.75)
        self.cal_to = self.cal0.copy()
        self.tone = rng.normal(size=k)
        self.pi0 = np.clip(rng.lognormal(0.0, 0.30, k), 0.5, 1.9)
        self.toff = rng.uniform(0.0, 64.0, (k, 3))
        self.tvel = rng.normal(0.0, 0.05, (k, 3))
        self.noff = rng.normal(0.0, 0.10, (k, 3))          # nucleus position / cell radius
        self.nrad = rng.uniform(0.54, 0.66, k)             # nuclear radius / cell radius
        self.frag = rng.normal(size=(k, 4, 3)).clip(-1.7, 1.7)
        self.fsize = np.clip(rng.lognormal(-0.75, 0.45, (k, 4)), 0.15, 0.95)
        self.crumble = rng.uniform(0.0, 1.0, k)            # how far the dead nucleus falls apart
        self.seed = rng.integers(0, 1 << 30, k)
        self.uid = np.arange(1, k + 1)                     # identity of a cell, never reused
        self._next_uid = k + 1
        # The centre has been dead for a while: its cells are at all stages of decay
        core = self.depth > self.viable_depth * (1.0 + 0.10 * self.sens)
        self.dead[core] = rng.uniform(15.0, CORE_LIFE + 0.6 * LYSIS, int(core.sum()))
        spont = (~core) & (self.expo < 1.0) & (rng.random(k) < 0.012 + 0.05 * smooth(
            (self.depth - 0.7 * self.viable_depth) / (0.3 * self.viable_depth)))
        self.dead[spont] = rng.uniform(5.0, 100.0, int(spont.sum()))
        self.apop[spont] = True
        self._alloc()

    _FIELDS = ("pos r_full g rm mot shp stress normal expo depth cyc cyc_len mit axis sis ts dead apop life "
               "det touch vol sens drug cal0 cal_to tone pi0 toff tvel noff nrad frag fsize crumble seed uid").split()

    def _alloc(self) -> None:
        n = len(self.pos)
        self.n = n
        self._F = np.zeros((n, 3))
        self._S = np.zeros((n, 6))
        self._N = np.zeros((n, 3))
        self._W = np.zeros(n)
        self._K = np.zeros(n)

    def _keep(self, keep: np.ndarray) -> None:
        """Drop cells; indices of sisters follow."""
        new = np.cumsum(keep) - 1
        for f in self._FIELDS:
            setattr(self, f, getattr(self, f)[keep])
        s = self.sis
        ok = s >= 0
        s[ok] = np.where(keep[s[ok]], new[s[ok]], -1)
        self._alloc()

    def _duplicate(self, idx: np.ndarray) -> np.ndarray:
        """Append exact copies of cells ``idx``; returns their new indices."""
        n = self.n
        for f in self._FIELDS:
            v = getattr(self, f)
            setattr(self, f, np.concatenate([v, v[idx]]))
        self.uid[n:] = np.arange(self._next_uid, self._next_uid + len(idx))
        self._next_uid += len(idx)
        self._alloc()
        return np.arange(n, n + len(idx))

    def _seed_debris(self) -> None:
        """Loose cells and fragments that surround every real spheroid."""
        rng, R = self.rng, self.R0
        # Clumps of one to five cells, most of them close to the spheroid
        clumps = rng.choice([1, 1, 1, 2, 2, 3, 5], 17)
        idx = rng.choice(self.n, min(int(clumps.sum()), self.n), replace=False)
        new = self._duplicate(idx)
        home = np.repeat(np.arange(len(clumps)), clumps)[:len(new)]
        ang = rng.uniform(0, 2 * np.pi, len(clumps))
        rad = np.minimum(R * (1.13 + rng.exponential(0.34, len(clumps))), self.arena - 20.0)
        z = np.where(rng.random(len(clumps)) < 0.55, self.floor(rad) + 5.0, rng.uniform(-0.8, 0.45, len(clumps)) * R)
        self.pos[new] = np.stack([rad * np.cos(ang), rad * np.sin(ang), z], 1)[home] \
            + rng.normal(0.0, 0.42 * self.spacing, (len(new), 3))
        self.det[new] = 100.0
        self.sis[new] = -1
        self.mit[new] = -1.0
        self.g[new] = 1.0
        self.depth[new] = 0.0
        self.seed[new] = rng.integers(0, 1 << 30, len(new))
        self.toff[new] = rng.uniform(0, 64.0, (len(new), 3))
        self.frag[new] = rng.normal(size=(len(new), 4, 3)).clip(-1.7, 1.7)
        self.r_full[new] = 0.5 * self.spacing * rng.uniform(0.75, 1.1, len(new))
        alive = rng.random(len(new)) < 0.30
        self.dead[new] = np.where(alive, -1.0, rng.uniform(8.0, 150.0, len(new)))
        self.life[new] = LOOSE_LIFE * rng.uniform(0.7, 3.0, len(new)) + np.maximum(self.dead[new], 0.0) * rng.random(len(new))
        self.apop[new] = True
        self._alloc()
        # Sub-cellular fragments: x, y, z, radius, birth, life span, brightness (calcein, PI), density
        q = 330
        ang = rng.uniform(0, 2 * np.pi, q)
        rad = R * (0.9 + rng.gamma(1.6, 0.36, q))
        # Dirt is patchy: more than half of it lies in a few drifts, the rest anywhere
        patch = rng.integers(0, 11, q)
        pa, pr = rng.uniform(0, 2 * np.pi, 11), R * (0.95 + rng.exponential(0.55, 11))
        spread = rng.lognormal(2.5, 0.5, 11)[patch]
        lump = rng.random(q) < 0.6
        x = np.where(lump, pr[patch] * np.cos(pa[patch]) + rng.normal(0, 1, q) * spread, rad * np.cos(ang))
        y = np.where(lump, pr[patch] * np.sin(pa[patch]) + rng.normal(0, 1, q) * spread, rad * np.sin(ang))
        x, y = (np.clip(v, -1.35 * self.arena, 1.35 * self.arena) for v in (x, y))
        rad = np.hypot(x, y)
        z = np.where(rng.random(q) < 0.55, self.floor(rad), rng.uniform(-0.95, 0.6, q) * R)
        self.bits = np.stack([
            x, y, z, np.clip(rng.lognormal(-0.35, 0.65, q), 0.3, 3.2),
            -rng.uniform(20.0, 300.0, q), rng.uniform(250.0, 900.0, q),
            np.where(rng.random(q) < 0.25, rng.uniform(0.2, 0.9, q), 0.03),
            np.where(rng.random(q) < 0.30, rng.uniform(0.2, 0.9, q), 0.02),
            rng.uniform(0.5, 1.4, q), rng.uniform(0.0, 64.0, q)], 1)

    def _equilibrate(self) -> None:
        """Let the packing relax and the turnover reach its steady flow."""
        for _ in range(60):
            self._relax(0.5, flow=False)
        self._update_depth(1e3)
        self.vol = self._volumes(self.radii())
        debris = self.bits.copy()
        for h in [0.5] * 50 + [0.1] * 15:                    # ends with the step of the live view
            self._advance(h, 1.0, None)
        self.bits = debris
        self.time = self.clock = 0.0
        self.killed_by_drug = 0

    # ── Derived quantities ───────────────────────────────────────────────

    def floor(self, rho):
        """Height of the U-shaped well bottom at distance ``rho`` from the axis."""
        return -1.05 * self.radius_now() + np.minimum(np.asarray(rho) ** 2 / 900.0, 45.0)

    def radius_now(self) -> float:
        return getattr(self, "_radius", self.R0)

    def roundness(self) -> np.ndarray:
        """1 for a detached or dividing sphere, 0 for a cell moulded by its neighbours."""
        up = np.where(self.mit >= 0.0, smooth(self.mit / T_ROUND), 0.0)
        down = np.where(self.ts < T_SEP + T_RESPREAD, 1.0 - smooth((self.ts - T_SEP) / T_RESPREAD), 0.0)
        loose = np.where(self.det >= 0.0, smooth(self.det / 8.0), 0.0)
        gone = np.where(self.dead >= 0.0, 0.75 * smooth(self.dead / 12.0), 0.0)
        return np.maximum(np.maximum(up, down), np.maximum(loose, gone))

    def radii(self) -> np.ndarray:
        r = self.r_full * np.cbrt(self.g)
        r = np.where(self.mit >= 0.0, r * (1.0 + MITOTIC_SWELL * smooth(self.mit / T_ROUND)), r)
        early = self.ts < T_SEP
        if early.any():
            r[early] = self.rm[early] * (1.0 - SISTER_SHRINK * smooth(self.ts[early] / T_SEP))
        d = self.dead >= 0.0
        if d.any():
            t = self.dead[d]
            swell = np.where(self.apop[d], 0.0, 0.05 * smooth(t / 6.0))
            shrink = 0.22 * smooth(t / np.where(self.apop[d], 16.0, 60.0))
            r[d] *= (1.0 + swell - shrink) * (1.0 - 0.72 * smooth((t - self.life[d]) / LYSIS))
        return r

    def _volumes(self, r: np.ndarray) -> np.ndarray:
        """Tissue volume per cell; two nascent sisters share the volume of their mother."""
        v = r ** 3
        early = self.ts < T_SEP
        v[early] = 0.5 * self.rm[early] ** 3
        v[self.det >= 0.0] = 0.0
        return v

    # ── Dynamics ─────────────────────────────────────────────────────────

    def step(self, dt: float, activity: float, treatment: dict | None, heat: float = 0.0) -> None:
        """Advance by ``dt`` seconds; ``treatment`` describes the drug in the medium."""
        if dt <= 0.0:
            return
        k = max(1, int(math.ceil(dt / MAX_SUBSTEP - 1e-9)))
        h = dt / k
        for _ in range(k):
            self._advance(h, activity, treatment, heat)

    def _advance(self, h: float, activity: float, treatment: dict | None, heat: float = 0.0) -> None:
        self.activity = activity
        self.time += h
        self.clock += h * activity
        self._life_cycle(h, activity, treatment, heat)
        self._relax(h, flow=True, activity=activity)
        self._depth_age += h
        if self._depth_age > 1.0:
            self._update_depth(self._depth_age)
        self._move_bits(h)

    def _relax(self, h: float, flow: bool, activity: float = 1.0) -> None:
        """One overdamped step of all positions."""
        rng, n = self.rng, self.n
        r = self.radii()
        free = self.det >= 0.0
        isdead = self.dead >= 0.0
        coh = np.where(isdead, 1.0 - 0.6 * smooth(self.dead / 15.0), 1.0)
        away = np.where(free, smooth(self.det / 6.0), 0.0)   # letting go takes a few seconds
        # Dead cells stay sticky (free DNA): they hang on to the spheroid and to each other
        coh = coh * (1.0 - away * np.where(isdead, 0.35, 0.75))
        w = np.where(self.ts < T_SEP, 0.5 + 0.5 * smooth(self.ts / T_SEP), 1.0)
        # Nascent sisters are pushed apart by the spindle; afterwards they are ordinary neighbours
        paired = (self.sis >= 0) & (self.ts < T_SEP + T_CUT)
        hold = np.where(paired, 1.0 - smooth((self.ts - T_SEP) / T_CUT), 0.0)
        if paired.any():                                     # the spindle turns with its two cells
            i = np.flatnonzero(paired)
            span = self.pos[i] - self.pos[self.sis[i]]
            gap = np.linalg.norm(span, axis=1, keepdims=True)
            ax = self.axis[i] + (1.0 - math.exp(-h / 2.5)) * smooth(gap / 4.0) * (span / (gap + 1e-9) - self.axis[i])
            self.axis[i] = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        length = 2.0 * (1.0 - SISTER_SHRINK) * self.rm * smooth(self.ts / T_SEP)
        _pair_forces(self.pos, r, w, coh, self.sis, length, hold, free, self._F, self._S, self._N, self._W, self._K)
        self.touch += (1.0 - math.exp(-h / 2.5)) * (np.minimum(1.0, 4.0 * self._K) - self.touch)

        # Smoothly filtered surroundings: outward normal, exposure and stress
        a = 1.0 - math.exp(-h / 4.0)
        raw = self._N / np.maximum(self._W, 2.2)[:, None]
        self.normal += a * (raw - self.normal)
        size = np.linalg.norm(self.normal, axis=1)
        self.expo += a * (smooth((size - 0.13) / 0.24) - self.expo)
        s = self._S / np.maximum(r, 1.0)[:, None]
        tr = s[:, :3].sum(axis=1, keepdims=True) / 3.0
        s[:, :3] -= tr
        self.stress += (1.0 - math.exp(-h / 5.0)) * (s - self.stress)
        unit = self.normal / np.maximum(size, 1e-6)[:, None]

        # Persistent active motion; rim cells crawl along the surface, not away from it
        p = math.exp(-h * activity / CRAWL_TAU)
        self.mot = p * self.mot + math.sqrt(1.0 - p * p) * rng.standard_normal((n, 3))
        p = math.exp(-h * activity / SHAPE_TAU)
        self.shp = p * self.shp + math.sqrt(1.0 - p * p) * rng.standard_normal((n, 6))
        along = (self.mot * unit).sum(axis=1, keepdims=True)
        e = self.expo[:, None]
        crawl = (CRAWL_BULK + (CRAWL_RIM - CRAWL_BULK) * e) * (self.mot - e * along * unit)
        crawl *= (np.where(isdead, 1.0 - smooth(self.dead / 6.0), 1.0) * (1.0 - self.roundness()) * activity)[:, None]
        v = self._F + crawl
        v -= (TENSION * self.expo * (1.0 - away))[:, None] * unit

        rho = np.linalg.norm(self.pos, axis=1) + 1e-9
        if flow:
            v += self._turnover_flow(h, r, rho, 1.0 - away)
        if free.any():
            v[free] += self._drift(self.pos[free], self.det[free], unit[free], self.seed[free], self.mot[free])
        speed = np.linalg.norm(v, axis=1)
        limit = 3.0
        v *= (limit / np.maximum(speed, limit))[:, None]
        self.pos = self.pos + h * v
        if free.any():
            self._confine(free)

    def _turnover_flow(self, h, r, rho, held) -> np.ndarray:
        """Radial creep that carries tissue from where volume is made to where it is lost."""
        vol = self._volumes(r)
        grid = self._flow_r
        gain = np.histogram(rho, bins=grid, weights=(vol - self.vol) / h)[0]
        self.vol = vol
        # Holes in the core (too little tissue in a shell) pull their surroundings in
        shell = np.diff(grid ** 3)
        filled = np.histogram(rho, bins=grid, weights=vol)[0] / shell
        interior = grid[1:] < self.radius_now() - 1.6 * self.spacing
        gain -= np.maximum(0.0, 0.62 - filled) * shell * interior / COLLAPSE
        # incompressible: 4 pi r^2 v = d/dt of the volume inside r (cells fill ~68 % as spheres)
        total = np.concatenate([[0.0], np.cumsum(gain)])
        v = total / (3.0 * 0.68 * np.maximum(grid, 9.0) ** 2) * np.minimum(1.0, grid / 9.0)
        self._flow_v += (1.0 - math.exp(-h / 6.0)) * (v - self._flow_v)
        speed = np.interp(rho, self._flow_r, self._flow_v) * held
        return self.pos * (speed / np.maximum(rho, 1e-6))[:, None]

    def _drift(self, p, age, unit, seed, wander) -> np.ndarray:
        """Loose cells leave the surface, follow slow convection and sink."""
        own = (seed % 997) / 997.0
        push = (0.12 + 0.75 * own ** 2) * smooth(age / 6.0) * np.exp(-age / (8.0 + 14.0 * own))
        v = push[:, None] * unit
        v += (self._convection(p) + 0.05 * wander) * smooth(age / 12.0)[:, None]
        v[:, 2] -= (0.06 + 0.12 * ((seed % 991) / 991.0)) * smooth(age / 12.0)
        gap = p[:, 2] - self.floor(np.hypot(p[:, 0], p[:, 1]))
        v[:, :2] *= (0.12 + 0.88 * smooth(gap / 9.0))[:, None]
        v[:, 2] = v[:, 2] * smooth((gap - 5.0) / 6.0) + 0.25 * np.maximum(0.0, 6.0 - gap)
        return v

    def _convection(self, p) -> np.ndarray:
        """Slow, smooth, divergence-poor eddies of the medium (um/s)."""
        t = self.time
        x, y, z = p[:, 0] / 95.0, p[:, 1] / 95.0, p[:, 2] / 70.0
        return 0.16 * np.stack([
            np.sin(y + 0.7 * z + 0.011 * t) + 0.6 * np.sin(1.9 * y - 0.017 * t + 1.0),
            np.sin(0.9 * x - 0.8 * z + 0.013 * t + 2.0) + 0.6 * np.sin(1.7 * x + 0.015 * t),
            0.35 * np.sin(1.1 * x + 1.3 * y + 0.019 * t)], 1)

    def _confine(self, free) -> None:
        lim = self.arena - 8.0
        p = self.pos[free]
        p[:, :2] = np.clip(p[:, :2], -lim, lim)
        if self.confine is not None:
            p[:, 0], p[:, 1] = self.confine(p[:, 0], p[:, 1])
        self.pos[free] = p

    # ── Life and death ───────────────────────────────────────────────────

    def _life_cycle(self, h, activity, treatment, heat) -> None:
        rng = self.rng
        ha = h * activity
        alive = self.dead < 0.0
        free = self.det >= 0.0
        # Newborn cells keep the brightness of the mother and drift to their own
        self.cal0 += (1.0 - math.exp(-ha / 45.0)) * (self.cal_to - self.cal0)
        self.g = np.where(alive & (self.ts >= T_SEP), self.g + (1.0 - self.g) * (1.0 - math.exp(-ha / T_REGROW)), self.g)
        self.ts += ha
        self.dead[~alive] += h
        self.det[free] += h
        self.sis[self.ts > T_SEP + T_RESPREAD] = -1

        inhibit = 1.0
        if treatment is not None:
            c = treatment["conc"] * np.exp(-self.depth / treatment["depth"]) \
                * smooth(1.6 - self.depth / max(8.0 * math.sqrt(max(treatment["age"], 0.0)), 1e-3))
            self.drug += (1.0 - math.exp(-h / 6.0)) * (c - self.drug)
            inhibit = 1.0 - treatment["inhibit"] * np.clip(1.5 * self.drug, 0.0, 1.0)
        elif self.drug.any():
            self.drug *= math.exp(-h / 25.0)

        # Proliferation: only where oxygen is plentiful, and less so when the culture is crowded
        room = float(np.clip(2.2 * (1.0 - self.n_attached() / self.carrying) + 0.45, 0.0, 1.0))
        cap = self.max_cells - self.n_attached()
        rate = self.growth_rate * room * smooth(1.8 - 1.6 * self.depth / self.prolif_depth) * inhibit
        self.cyc += np.where(alive & ~free & (self.mit < 0.0), ha * rate / self.cyc_len, 0.0)
        enter = np.flatnonzero((self.cyc >= 1.0) & alive & ~free & (self.mit < 0.0) & (self.ts > 60.0))[:max(cap, 0)]
        if len(enter):
            self.mit[enter] = 0.0
            # Spindles lie mostly in the plane of the surface
            ax = rng.normal(size=(len(enter), 3))
            nn = self.normal[enter] / np.maximum(np.linalg.norm(self.normal[enter], axis=1, keepdims=True), 1e-6)
            ax -= 0.85 * self.expo[enter, None] * (ax * nn).sum(axis=1, keepdims=True) * nn
            self.axis[enter] = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        in_mit = self.mit >= 0.0
        self.mit[in_mit & alive] += ha
        self._split(np.flatnonzero((self.mit >= T_SPLIT) & alive))
        self._die(h, treatment, heat)

    def _split(self, mothers: np.ndarray) -> None:
        if not len(mothers):
            return
        rng = self.rng
        r = self.radii()[mothers]
        twins = self._duplicate(mothers)
        for idx, sign in ((mothers, 1.0), (twins, -1.0)):
            m = len(idx)
            self.rm[idx] = r
            self.pos[idx] += sign * 1e-3 * self.axis[idx]
            self.r_full[idx] = 0.5 * self.spacing * np.clip(rng.lognormal(0.0, 0.10, m), 0.78, 1.30)
            self.g[idx] = ((1.0 - SISTER_SHRINK) * r / self.r_full[idx]) ** 3
            self.ts[idx] = 0.0
            self.vol[idx] = 0.5 * r ** 3
            self.mit[idx] = -1.0
            self.cyc[idx] = rng.uniform(0.0, 0.25, m)
            self.cyc_len[idx] = CYCLE * rng.uniform(0.75, 1.25, m)
            self.cal_to[idx] = np.clip(rng.lognormal(0.0, 0.32, m), 0.45, 1.75)
            self.sens[idx] = rng.normal(size=m)
            self.life[idx] = CORE_LIFE * rng.uniform(0.6, 1.5, m)
            self.frag[idx] = rng.normal(size=(m, 4, 3)).clip(-1.7, 1.7)
        old = self.tvel[twins]
        self.tvel[twins] = rng.normal(0.0, 0.05, (len(twins), 3))
        self.toff[twins] += (old - self.tvel[twins]) * self.clock    # same texture now, different later
        self.axis[twins] *= -1.0                             # always points away from the sister
        self.sis[mothers], self.sis[twins] = twins, mothers

    def _die(self, h, treatment, heat) -> None:
        rng, n = self.rng, self.n
        alive = self.dead < 0.0
        free = self.det >= 0.0
        calm = (self.mit < 0.0) & (self.ts > T_SEP)          # a dividing cell finishes first
        hypoxic = NECROSIS_RATE * smooth((self.depth - self.viable_depth * (1.0 + 0.10 * self.sens)) / 7.0)
        apo = np.where(free, 0.004, SHED_RATE * smooth((self.expo - 0.35) / 0.4) + 2.0e-5)
        apo = apo + heat * HEAT_KILL
        drug = np.zeros(n)
        if treatment is not None:
            cycling = smooth(1.8 - 1.6 * self.depth / self.prolif_depth)
            drug = self.drug * (treatment["kill"] * cycling + treatment["kill_quiet"] * (1.0 - cycling)) \
                * np.exp(0.7 * self.sens)
        u = rng.random(n)
        total = hypoxic * self.activity + apo + drug
        die = alive & calm & (u < 1.0 - np.exp(-h * total))
        if die.any():
            which = rng.random(n) * total
            necro = which < hypoxic * self.activity
            self.dead[die] = 0.0
            self.apop[die] = ~necro[die]
            by_drug = die & (which > hypoxic * self.activity + apo)
            self.killed_by_drug += int(by_drug.sum())
        # Dead cells at the surface let go; a few live ones bud off as well
        ready = ~free & (self.dead > 9.0) & (self.expo > 0.30)
        u = rng.random(n)
        leave = ready & (u < 1.0 - math.exp(-h * 0.035))
        budding = ~free & alive & calm & (self.expo > 0.6) & (self.depth < 8.0) & (self.n_free() < 90)
        leave |= budding & (u < 1.0 - math.exp(-h * BUD_RATE))
        if leave.any():
            self.det[leave] = 0.0
            self.life[leave] = np.maximum(self.dead[leave], 0.0) + LOOSE_LIFE * rng.uniform(0.7, 2.2, int(leave.sum()))
            self._spawn_bits(self.pos[leave & (self.dead >= 0.0)])
        crowded = max(0, self.n_free() - 320)
        gone = (self.dead > self.life + LYSIS)
        if crowded:                                          # the oldest loose cells dissolve first
            old = np.flatnonzero(free & (self.dead >= 0.0) & (self.dead < self.life))
            old = old[np.argsort(-self.det[old])][:crowded]
            self.life[old] = self.dead[old]
        if gone.any():
            self._keep(~gone)

    def _spawn_bits(self, where: np.ndarray) -> None:
        """Apoptotic bodies: a dying surface cell sheds a few fragments, which fade in."""
        rng = self.rng
        if not len(where) or len(self.bits) > 420:
            return
        k = 3
        p = np.repeat(where, k, axis=0)
        m = len(p)
        self.bits = np.concatenate([self.bits, np.column_stack([
            p + rng.normal(0.0, 3.5, (m, 3)), rng.uniform(0.5, 1.7, m), np.full(m, self.time),
            rng.uniform(120.0, 420.0, m), rng.uniform(0.0, 0.8, m) ** 2, rng.uniform(0.0, 0.8, m) ** 2,
            rng.uniform(0.6, 1.4, m), rng.uniform(0.0, 64.0, m)])])

    def _move_bits(self, h) -> None:
        b = self.bits
        if not len(b):
            return
        p = b[:, :3]
        gap = p[:, 2] - self.floor(np.hypot(p[:, 0], p[:, 1]))
        lift = smooth(gap / 9.0)
        v = 1.15 * self._convection(p)
        # Small particles diffuse: slow correlated wandering, individual per particle
        ph = b[:, 9:10] * np.array([[1.0, 1.7, 2.3]])
        v += 0.10 * np.sin(0.23 * self.clock + 6.0 * ph) + 0.07 * np.sin(0.57 * self.clock + 9.0 * ph)
        v[:, 2] -= 0.02 * b[:, 3]
        v *= (0.05 + 0.95 * lift)[:, None]
        # Excluded from the tissue
        rho = np.linalg.norm(p, axis=1) + 1e-6
        inside = smooth((self.radius_now() + 4.0 - rho) / 8.0)
        v += (0.8 * inside / rho)[:, None] * p
        v[:, 2] += 0.2 * np.maximum(0.0, -gap)
        b[:, :3] = p + h * v
        keep = self.time - b[:, 4] < b[:, 5]
        if not keep.all():
            self.bits = b[keep]

    # ── Depth below the surface ──────────────────────────────────────────

    def _update_depth(self, elapsed: float) -> None:
        """Distance of every cell to the nearest free surface, on a coarse voxel grid."""
        self._depth_age = 0.0
        t = self.det < 0.0
        p = self.pos[t]
        if not len(p):
            return
        reach = 0.95 * self.spacing                        # closes the gaps between neighbours
        half = float(np.abs(p).max()) + reach + 2.0 * GRID
        m = int(2 * half / GRID) + 1
        vol = np.zeros((m, m, m), np.uint8)
        _stamp(vol, p, np.full(len(p), reach), -half)
        # Holes left by dissolved cells in the core are not a surface: no oxygen comes from there
        vol = binary_fill_holes(vol)
        dist = distance_transform_edt(vol).astype(np.float32) * GRID
        at = map_coordinates(dist, ((p[:, ::-1] + half) / GRID).T, order=1)
        swell = reach - 0.5 * self.spacing                 # how far the voxel surface lies outside the cells
        a = 1.0 - math.exp(-elapsed / 4.0)
        volume = float(vol.sum()) * GRID ** 3
        target = (3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0) - swell
        self._radius = target if elapsed > 100.0 else self._radius + a * (target - self._radius)
        # Oxygen arrives from all sides, not only from the nearest dent of the surface, so
        # the scale is set by the size of the whole ball: its centre is one radius deep
        at = np.maximum(at - swell, 0.0)
        ratio = float(np.clip(self._radius / max(float(np.percentile(at, 99.8)), 1.0), 1.0, 1.7))
        self._depth_gain = ratio if elapsed > 100.0 else self._depth_gain + a * (ratio - self._depth_gain)
        u = np.minimum(at / max(self._radius, 1.0), 1.0)
        fresh = np.zeros(self.n)
        fresh[t] = at * (1.0 + (self._depth_gain - 1.0) * smooth(1.6 * u))
        self.depth += a * (fresh - self.depth)

    # ── Book-keeping ─────────────────────────────────────────────────────

    def n_attached(self) -> int:
        return int((self.det < 0.0).sum())

    def n_free(self) -> int:
        return int((self.det >= 0.0).sum())
