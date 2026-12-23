"""The living part of the epithelium: cell cycle, mitosis, death, crawling and cell contents.

:mod:`.mechanics` moves the outlines; this module decides what each cell wants (size, tension,
direction) and keeps track of what it contains (nucleus, chromosomes, organelles).

Timing is compressed for the classroom.  A mitosis takes about a minute from the first signs
of rounding to two flat daughters, and there are always a few of them under way:

====================  =======================================================================
``mit`` (seconds)     what happens
====================  =======================================================================
0 .. 12               the cell rounds up; chromatin condenses, the nuclear envelope vanishes
12 .. 24              chromosomes congress to a jittering metaphase plate
24 .. 34              anaphase: the two sets of chromatids move apart
25.5 .. 35            the cleavage furrow closes from both sides; two cells from now on
36 .. 62              the daughters flatten, their nuclei re-form, neighbours are pushed back
====================  =======================================================================

The number of cells is kept in balance by extrusion: when the sheet gets crowded the most
squeezed cells are pinched out by their neighbours, die and float off (see :mod:`.debris`).

Positions are world units (1 um), periodic in both directions: the sheet has no border.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from virtual_microscope.backends.voronoi import mechanics as mx
from virtual_microscope.backends.voronoi.mechanics import ELL, NOISE, PATCH

NODES = 27.0              # grid nodes per mean cell diameter
SUBSTEP = 0.25            # longest step of the outline dynamics (s)
N_ORG = 44                # organelles per cell
N_CHR = 26                # chromosomes that are drawn
N_ANG = 36                # samples of a nuclear outline
N_NUCL = 4                # nucleoli per nucleus at most
MITOSES = 0.085           # divisions per second in the whole sheet

# Mitosis time line (s)
ROUND, ANAPHASE, CUT, CLOSED, FLATTEN, DONE = 12.0, 24.0, 25.5, 35.0, 36.0, 62.0
SHRINK = 0.40             # loss of footprint when a cell rounds up
TAUT = 1.9                # gain in surface tension of a round cell
BALL = 4.2                # speed at which the cortex of a mitotic cell restores a circular outline (nodes/s)
SPINDLE = 0.38            # half distance of the separated chromatids / radius of the round mother

# Extrusion time line (s)
EXPEL = 40.0
MOTILE = 0.17             # crawling speed (nodes/s)
ROUGH = 0.13              # speed of junctional fluctuations (nodes/s)
FULL = 1.12               # wished-for area relative to the room there is: keeps the sheet under slight pressure
PRESSURE = 1.1            # outward speed per relative lack of area (nodes/s)

RUNNERS, RUN_TIME = 5, 8.0        # every n-th granule is a vesicle that travels; persistence of a run (s)

# Organelle kinds
GRANULE, MITO, DROPLET, ENDOSOME = 0, 1, 2, 3


def smooth(x):
    """C2-continuous step from 0 to 1."""
    u = np.clip(x, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


_POOL = np.random.default_rng(90210).standard_normal(1 << 20, dtype=np.float32)


def gauss(rng: np.random.Generator, shape) -> np.ndarray:
    """Normal deviates cut from a shared pool at a random offset (much faster than drawing)."""
    n = int(np.prod(shape))
    k = int(rng.integers(_POOL.size - n))
    return _POOL[k:k + n].reshape(shape)


def diffuse(x: np.ndarray, tau, dt: float, rng: np.random.Generator) -> None:
    """Advance unit-variance Ornstein-Uhlenbeck processes in place."""
    a = np.exp(-dt / np.asarray(tau, np.float32)).astype(np.float32)
    x *= a
    x += np.sqrt(1.0 - a * a) * gauss(rng, x.shape)


class Walks:
    """Unit-variance random walks without jitter.

    Raw diffusion has no velocity: filmed fast enough it trembles.  Here a slow lag follows the
    diffusion, so that the walks move smoothly at any frame rate and wander equally far.
    """

    LAG = 0.3                 # time constant of the lag / correlation time

    def __init__(self, **shapes):
        self.raw = {n: np.zeros(s, np.float32) for n, s in shapes.items()}

    def renew(self, owner, k: int, rng) -> None:
        for n, r in self.raw.items():
            r[k] = rng.standard_normal(r.shape[1:])
            getattr(owner, n)[k] = r[k]

    def step(self, owner, dt: float, rng, **tau) -> None:
        for n, t in tau.items():
            diffuse(self.raw[n], t, dt, rng)
            b = 1.0 - math.exp(-dt / (self.LAG * t))
            x = getattr(owner, n)
            x += (math.sqrt(1.0 + self.LAG) * self.raw[n] - x) * np.float32(b)


class LivingNoise:
    """Periodic noise maps that renew themselves in place instead of sliding along.

    Each step a hidden map fades a little and receives a randomly shifted copy of its template,
    and the visible map follows with a lag: every spot performs its own smooth random walk.
    """

    def __init__(self, size: int, bands, tau: float, seed: int):
        rng = np.random.default_rng(20261)
        k = np.fft.fftfreq(size)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        out = np.zeros((size, size))
        for sigma, weight in bands:
            f = np.fft.fft2(rng.standard_normal((size, size)))
            # Difference of Gaussians: a band of grain sizes without slow drift of the mean
            band = np.exp(-2.0 * (np.pi * sigma) ** 2 * k2) - np.exp(-2.0 * (np.pi * 3.2 * sigma) ** 2 * k2)
            t = np.real(np.fft.ifft2(f * band))
            out += weight * t / t.std()
        self.base = (out / out.std()).astype(np.float32)
        self.rng = np.random.default_rng(seed)
        self.tau = float(tau)
        self.raw = np.roll(self.base, tuple(self.rng.integers(0, size, 2)), (0, 1))
        self.now = self.raw.copy()
        self.version = 0

    def step(self, dt: float) -> None:
        a = math.exp(-dt / self.tau)
        dy, dx = (int(v) for v in self.rng.integers(0, len(self.base), 2))
        sign = 1.0 if self.rng.random() < 0.5 else -1.0
        kick = np.roll(self.base, (dy, dx), (0, 1))
        self.raw = cv2.addWeighted(self.raw, a, kick, sign * math.sqrt(1.0 - a * a), 0.0)
        b = 1.0 - math.exp(-dt / (Walks.LAG * self.tau))
        self.now = cv2.addWeighted(self.now, 1.0 - b, self.raw, b * math.sqrt(1.0 + Walks.LAG), 0.0)
        self.version += 1


@njit(cache=True, nogil=True)
def stir(phi, live, mx_, my_, h, pos, vel, speed, kind, home, nuc, nr, env, noise, dt):
    """Move organelles (positions in um relative to the cell centroid).

    They jostle with a persistent random velocity, stay inside the plasma membrane, are kept
    out of the nucleus and are loosely held around it by the microtubules.
    """
    n_sub = max(1, int(math.ceil(dt / 0.5)))
    s = dt / n_sub
    m = nr.shape[1]
    c = 0
    for q in range(live.shape[0]):
        k = live[q]
        for a in range(pos.shape[1]):
            x, y = pos[k, a, 0], pos[k, a, 1]
            vx, vy = vel[k, a, 0], vel[k, a, 1]
            # Vesicles on a microtubule run for many seconds, everything else jostles
            decay = math.exp(-s / (RUN_TIME if kind[k, a] == 0 and a % RUNNERS == 0 else 1.6))
            kick = math.sqrt(1.0 - decay * decay)
            for _ in range(n_sub):
                vx = decay * vx + kick * noise[c]
                vy = decay * vy + kick * noise[c + 1]
                c += 2
                x += s * speed[k, a] * vx
                y += s * speed[k, a] * vy
                u, v = mx_[k] + x / h, my_[k] + y / h
                f = mx.sample(phi[k], u, v)
                if f < 0.86:
                    gx = mx.sample(phi[k], u + 1.0, v) - mx.sample(phi[k], u - 1.0, v)
                    gy = mx.sample(phi[k], u, v + 1.0) - mx.sample(phi[k], u, v - 1.0)
                    g = math.sqrt(gx * gx + gy * gy)
                    if g < 1e-3:
                        gx, gy = -x, -y
                        g = math.sqrt(x * x + y * y) + 1e-6
                    p = min(1.0, 2.5 * s) * (0.86 - f) * 3.0 * h
                    x += p * gx / g
                    y += p * gy / g
                dx, dy = x - nuc[k, 0], y - nuc[k, 1]
                d = math.sqrt(dx * dx + dy * dy) + 1e-6
                t = math.atan2(dy, dx) * m / (2.0 * math.pi)
                if t < 0:
                    t += m
                i = int(t) % m
                r = nr[k, i] + (t - int(t)) * (nr[k, (i + 1) % m] - nr[k, i]) + 0.5
                if d < r and env[k] > 0.0:
                    p = min(1.0, 2.0 * s) * (r - d) * env[k]
                    x += p * dx / d
                    y += p * dy / d
                elif kind[k, a] != 3:
                    p = min(0.5, 0.012 * s) * (home[k, a] * r - d)
                    x += p * dx / d
                    y += p * dy / d
            pos[k, a, 0], pos[k, a, 1] = x, y
            vel[k, a, 0], vel[k, a, 1] = vx, vy
    return c


class Epithelium:
    """State of the sheet.  Cells live in slots; ``live`` lists the slots in use."""

    def __init__(self, width: float, height: float, n_cells: int, seed: int,
                 jitter: float = 0.7, nucleus_area: float = 0.2, settle: float = 90.0):
        self.w, self.hgt = float(width), float(height)
        self.n0 = n = max(2, int(n_cells))
        self.jitter = float(np.clip(jitter, 0.0, 1.5))
        self.rng = np.random.default_rng([int(seed), 11])
        self.noise = np.random.default_rng([int(seed), 12])
        self.a_ref = self.w * self.hgt / n                    # um^2
        d = math.sqrt(4.0 * self.a_ref / math.pi)
        self.nx = max(PATCH + 8, int(round(self.w / d * NODES)))
        self.h = self.w / self.nx
        self.ny = max(PATCH + 8, int(round(self.hgt / self.h)))
        self.hgt = self.ny * self.h                           # the sheet repeats after a whole number of nodes
        self.scale = d / 40.8                                 # size of these cells relative to MDCK at n = 200
        self.r_nuc = math.sqrt(nucleus_area * self.a_ref / math.pi)
        self.cycle = float(np.clip(n / MITOSES, 500.0, 2600.0))
        self.time = 0.0
        self.version = 0
        self.next_id = 1
        self.n_divisions = self.n_extrusions = 0
        self.births: list[tuple[int, int]] = []               # (slot, mother slot) since last read
        self.expelled: list[int] = []                         # slots that started to die since last read

        # What the outside world does to the cells (set by the microscope)
        self.pace = 1.0             # temperature
        self.egta = 0.0             # calcium withdrawn: 0 .. 1
        self.nocodazole = 0.0       # microtubules lost: 0 .. 1
        self.stress = 0.0           # heat shock: 0 .. 1.5, kills cells
        self.field = np.zeros(2)    # crawling bias in an electric field

        cap = self.cap = int(1.5 * n) + 24
        self.alive = np.zeros(cap, bool)
        self.phi = np.zeros((cap, PATCH, PATCH), np.float32)
        self._buf = np.zeros_like(self.phi)
        self._total = np.zeros((self.ny + PATCH, self.nx + PATCH), np.float32)
        self.px0, self.py0 = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        self.box = np.zeros((cap, 4), np.int64)
        self.owner = np.zeros((self.ny, self.nx), np.int32)
        self._best = np.zeros((self.ny, self.nx), np.float32)
        self.contact = np.zeros((cap, cap), np.float32)
        for name in ("mx", "my", "nodes", "sxx", "syy", "sxy", "vx", "vy", "base", "goal", "age", "phase",
                     "pace_own", "mit", "ext", "hoechst", "ecad", "size_nuc", "aspect", "turn", "spin",
                     "nuc_age", "bulk", "axis", "depth"):
            setattr(self, name, np.zeros(cap))
        self.mit[:] = self.ext[:] = -1.0
        self.sister = np.full(cap, -1)
        self.side = np.zeros(cap)
        self.mid = np.zeros((cap, 2))
        self.id, self.mother_id = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        self.polar = np.zeros((cap, 2), np.float32)
        self.nuc = np.zeros((cap, 2))                         # nuclear centre relative to the centroid
        self.nuc_off, self.nuc_walk = np.zeros((cap, 2)), np.zeros((cap, 2), np.float32)
        self.nr, self.rest = np.ones((cap, N_ANG)), np.ones((cap, N_ANG))
        self.form, self.wave = np.zeros((cap, 8)), np.zeros((cap, 8), np.float32)
        self.dent = np.zeros((cap, 3))
        self.nucleoli, self.nucl_walk = np.zeros((cap, N_NUCL, 6)), np.zeros((cap, N_NUCL, 3), np.float32)
        self.tex = np.zeros((cap, 2))                         # origin of the cytoplasmic texture (um)
        self.splay = np.zeros((cap, 4))
        self.org = np.zeros((cap, N_ORG, 2))
        self.org_vel = np.zeros((cap, N_ORG, 2))
        self.org_kind = np.zeros((cap, N_ORG), np.int64)
        self.org_look = np.zeros((cap, N_ORG, 6))             # length, width, contrast, depth, angle, home
        self.org_amp = np.zeros((cap, N_ORG))
        self.org_walk = np.zeros((cap, N_ORG, 2), np.float32)
        self.chrom = np.zeros((cap, N_CHR, 6))
        self.chrom_walk = np.zeros((cap, N_CHR, 3), np.float32)
        self.wobble = np.zeros((cap, 1), np.float32)
        self.walks = Walks(wave=(cap, 8), nuc_walk=(cap, 2), nucl_walk=(cap, N_NUCL, 3), org_walk=(cap, N_ORG, 2),
                           chrom_walk=(cap, N_CHR, 3), wobble=(cap, 1))
        # How a cell looks in transmitted light: size and strength of its grain, width of the clear
        # rim, tendency to bulge.  Drawn from a stream of its own.
        self.skin, self.skin_aim = np.zeros((cap, 4)), np.zeros((cap, 4))
        self.looks = np.random.default_rng([int(seed), 13])
        n_w = 7
        self.relief_wave = np.column_stack([self.looks.choice([-2, -1, 1, 2], (n_w, 2)), self.looks.uniform(0, 6.283, n_w),
                                            self.looks.uniform(0.5, 1.0, n_w)])
        self.poke = np.zeros((cap, 2), np.int64)
        self.rough_map = LivingNoise(NOISE, ((3.0, 1.0), (6.0, 0.7)), 11.0, int(seed) * 7 + 1)

        self._plant()
        self._settle(settle)

    # ── Setting up ──

    def _plant(self) -> None:
        """Seed the dish unevenly and let every cell claim the ground closest to it."""
        rng, n = self.rng, self.n0
        # Plating density varies across the dish
        yy, xx = np.mgrid[0:64, 0:64] / 64.0
        f = np.zeros((64, 64))
        for _ in range(7):
            kx, ky = rng.integers(-2, 3, 2)
            f += np.cos(2.0 * np.pi * (kx * xx + ky * yy) + rng.uniform(0, 6.28)) * (kx != 0 or ky != 0)
        self.crowding = np.exp(0.17 * self.jitter / 0.7 * f / max(f.std(), 1e-6))    # wished-for area, relative
        box = (self.w, self.hgt)
        pts = np.empty((0, 2))
        for _ in range(n):
            c = rng.uniform(0.0, 1.0, (14, 2)) * box
            if len(pts):
                gap = cKDTree(pts, boxsize=box).query(c)[0] / np.sqrt(self._local(c[:, 0], c[:, 1]))
                c = c[np.argmax(gap)]
            else:
                c = c[0]
            pts = np.vstack([pts, np.minimum(c, np.nextafter(box, 0))])
        gy, gx = np.mgrid[0:self.ny, 0:self.nx]
        nodes = np.column_stack([gx.ravel() * self.w / self.nx, gy.ravel() * self.hgt / self.ny])
        for relax in range(3):
            who = cKDTree(pts, boxsize=box).query(nodes)[1]
            if relax < 2:       # one or two steps towards even spacing, less for a higher ``jitter``
                d = (nodes - pts[who] + 0.5 * np.array(box)) % box - 0.5 * np.array(box)
                count = np.maximum(np.bincount(who, minlength=n), 1)
                shift = np.column_stack([np.bincount(who, d[:, i], n) / count for i in (0, 1)])
                pts = (pts + shift * float(np.clip(1.25 - self.jitter, 0.1, 1.0))) % box
        who = who.reshape(self.ny, self.nx)
        self._pad = PATCH // 2
        for k in range(n):
            self._new_cell(k, 0)
            px, py = int(pts[k, 0] / self.h) - self._pad, int(pts[k, 1] / self.h) - self._pad
            self.px0[k], self.py0[k] = px % self.nx, py % self.ny
            rows, cols = (py + np.arange(PATCH)) % self.ny, (px + np.arange(PATCH)) % self.nx
            own = (who[rows][:, cols] == k).astype(np.float32)
            own[[0, -1]] = own[:, [0, -1]] = 0.0
            self.phi[k] = cv2.GaussianBlur(own, (0, 0), 1.3)
            self.box[k] = 0, PATCH, 0, PATCH
            # Exponentially growing population: more young than old cells
            self.phase[k] = -math.log2(1.0 - 0.5 * rng.random())
            self.age[k] = self.phase[k] * self.cycle
            self.nuc_age[k] = 1e3
            self.org_amp[k] = 1.0
        self._listing()
        self._measure()

    def _local(self, x, y):
        """Wished-for relative cell area at a place of the dish."""
        return self.crowding[(np.asarray(y) / self.hgt * 64).astype(int) % 64, (np.asarray(x) / self.w * 64).astype(int) % 64]

    def _settle(self, seconds: float) -> None:
        """Let the sheet relax and live for a while, so that a random moment greets the visitor."""
        for _ in range(int(seconds)):
            self.step(1.0)
        live = self.live
        calm = live[(self.mit[live] < 0) & (self.ext[live] < 0)]
        # Something should be about to happen close to the middle of the first view
        c = self.position(calm) - 0.5 * np.array([self.w, self.hgt])
        order = calm[np.argsort(np.hypot(c[:, 0], c[:, 1] * 1.0) - 0.4 * np.sqrt(self.area(calm)))]
        for k in order[1:2]:
            self.phase[k] = 1.0 - 2.0 / self.cycle
        self.births = [(k, m) for k, m in self.births if self.sister[k] >= 0]     # visible as sisters

    # ── Appearance of a new cell ──

    def _new_cell(self, k: int, mother_id: int) -> None:
        rng = self.rng
        j = self.jitter / 0.7
        self.alive[k] = True
        self.id[k], self.mother_id[k] = self.next_id, mother_id
        self.next_id += 1
        giant = rng.random() < 0.03
        self.goal[k] = np.exp(rng.normal(0.0, 0.22 * j)) * (1.55 if giant else 1.0)
        self.base[k] = self.goal[k]
        self.phase[k] = self.age[k] = self.nuc_age[k] = 0.0
        self.pace_own[k] = rng.uniform(0.75, 1.3)
        self.mit[k] = self.ext[k] = -1.0
        self.sister[k] = -1
        self.hoechst[k] = np.exp(rng.normal(0.0, 0.10))
        self.ecad[k] = np.clip(np.exp(rng.normal(-0.03, 0.30)), 0.35, 1.9)
        self.bulk[k] = np.exp(rng.normal(0.0, 0.10))
        self.size_nuc[k] = np.exp(rng.normal(0.0, 0.075)) * (1.35 if giant else 1.0)
        self.aspect[k] = 1.0 + abs(rng.normal(0.18, 0.16))
        self.turn[k] = rng.uniform(0.0, 2.0 * math.pi)
        self.depth[k] = rng.normal(0.0, 1.2)
        self.nuc_off[k] = rng.normal(0.0, 0.10, 2)
        self.form[k] = np.clip(rng.standard_normal(8), -2.0, 2.0)
        self.dent[k] = rng.uniform(0, 2 * math.pi), 0.20 * (rng.random() < 0.22) * rng.uniform(0.5, 1.0), rng.uniform(0.3, 0.55)
        self._new_nucleoli(k)
        self.tex[k] = rng.uniform(0.0, 512.0, 2)
        self.splay[k] = rng.normal(0.0, 1.0), abs(rng.normal(0.0, 1.2)), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
        self.poke[k] = rng.integers(0, NOISE, 2)
        self.polar[k] = rng.standard_normal(2)
        self.walks.renew(self, k, self.noise)
        look = self.looks.standard_normal(4)
        self.skin[k] = np.exp(0.24 * look[0]), np.exp(np.clip(0.26 * look[1], -0.45, 0.45)), 2.6 * np.exp(0.40 * look[2]), 0.22 * look[3]
        self.skin_aim[k] = self.skin[k]                             # daughters start like their mother
        for a in range(N_ORG):
            self._new_organelle(k, a)
        r = 0.62 * math.sqrt(self.a_ref / math.pi) * np.sqrt(rng.uniform(0.25, 1.4, N_ORG))
        t = rng.uniform(0.0, 2.0 * math.pi, N_ORG)
        self.org[k] = np.column_stack([r * np.cos(t), r * np.sin(t)])
        self.org_amp[k] = 0.0

    def _new_nucleoli(self, k: int) -> None:
        rng = self.rng
        self.nucleoli[k] = 0.0
        placed: list = []
        for a in range(int(rng.choice([1, 2, 2, 3, 3, 4]))):
            for _ in range(20):
                p = rng.uniform(-0.62, 0.62, 2)
                if p @ p < 0.36 and all(np.hypot(*(p - q)) > 0.42 for q in placed):
                    placed.append(p)
                    # position, radius, height, aspect, angle; everything relative to the nucleus
                    self.nucleoli[k, a] = p[0], p[1], rng.uniform(0.10, 0.19), rng.uniform(-1, 1), rng.uniform(0.62, 1.0), rng.uniform(0, 3.14)
                    break

    def _new_organelle(self, k: int, a: int) -> None:
        rng = self.rng
        kind = int(rng.choice(4, p=(0.38, 0.40, 0.07, 0.15)))
        self.org_kind[k, a] = kind
        if kind == MITO:
            size = rng.uniform(1.0, 2.3), rng.uniform(0.22, 0.34)
        elif kind == DROPLET:
            size = (rng.uniform(0.45, 0.95),) * 2
        else:
            r = rng.uniform(0.26, 0.50)
            size = r, r * rng.uniform(0.75, 1.0)
        self.org_look[k, a] = *size, rng.uniform(0.45, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(0, math.pi), 1.0 + rng.gamma(1.6, 0.30)

    # ── Reading the state ──

    def _listing(self) -> None:
        self.live = np.flatnonzero(self.alive)

    def _measure(self) -> None:
        mx.measure(self.phi, self.live, self.box, self.nodes, self.mx, self.my, self.sxx, self.syy, self.sxy)
        mx.recentre(self.phi, self._buf, self.live, self.px0, self.py0, self.box, self.mx, self.my, self.nx, self.ny)

    def position(self, k) -> np.ndarray:
        """Cell centroids in the world, ``(n, 2)``."""
        return np.column_stack([((self.px0[k] + self.mx[k]) * self.h) % self.w, ((self.py0[k] + self.my[k]) * self.h) % self.hgt])

    def area(self, k) -> np.ndarray:
        return self.nodes[k] * self.h * self.h

    def wrap(self, d: np.ndarray) -> np.ndarray:
        """Shortest periodic displacement."""
        box = np.array([self.w, self.hgt])
        return (d + 0.5 * box) % box - 0.5 * box

    def roundness(self, k) -> np.ndarray:
        """How far a cell has rounded up: 0 flat .. 1 ball."""
        m = self.mit[k]
        r = np.where(m < 0.0, 0.0, smooth(m / ROUND) * (1.0 - smooth((m - FLATTEN) / (DONE - FLATTEN))))
        return np.maximum(r, 0.9 * smooth(self.ext[k] / 16.0))

    def outside(self, k) -> np.ndarray:
        """Share of an extruded cell that sits on top of the sheet instead of in it."""
        size = np.sqrt(np.maximum(self.area(k), 0.0) / self.a_ref)
        return np.where(self.ext[k] >= 0, smooth((self.ext[k] - 8.0) / 18.0) * (1.0 - smooth((size - 0.30) / 0.45)), 0.0)

    def relief(self, x, y) -> np.ndarray:
        """Slow undulation of the sheet: about +1 where cells stand tall and dome, -1 where they lie flat."""
        x, y = np.asarray(x) / self.w, np.asarray(y) / self.hgt
        out = 0.0
        for kx, ky, phase, a in self.relief_wave:
            out = out + a * np.cos(2.0 * math.pi * (kx * x + ky * y) + phase)
        return out / math.sqrt(0.5 * float((self.relief_wave[:, 3] ** 2).sum()))

    def raised(self, k) -> np.ndarray:
        """How far a cell has bulged out of the sheet: follows the rounding, but takes its time."""
        mit = self.mit[k]
        rise = np.where((mit >= 0) & (mit < ANAPHASE), smooth((mit - 0.5) / 15.5), 1.0)
        return np.where(mit >= 0, np.where(mit < ANAPHASE, rise, self.roundness(k)), self.roundness(k))

    def furrow(self, k) -> np.ndarray:
        """Opening of the contractile ring between two sisters: 1 open .. 0 closed."""
        return np.where(self.sister[k] < 0, 0.0, 1.0 - smooth((self.mit[k] - CUT) / (CLOSED - CUT)))

    def condensed(self, k) -> np.ndarray:
        """Weight of individual chromosomes against the interphase nucleus."""
        m = self.mit[k]
        return np.where(m < 0.0, 0.0, smooth((m - 1.0) / 8.0) * (1.0 - smooth((m - 38.0) / 10.0)))

    def envelope(self, k) -> np.ndarray:
        """Presence of a nuclear envelope."""
        m = self.mit[k]
        return np.where(m < 0.0, 1.0, np.where(m < 30.0, 1.0 - smooth((m - 6.0) / 5.0), smooth((m - 37.0) / 9.0)))

    def dna(self, k) -> np.ndarray:
        """DNA content: 1 in G1, doubling through S phase, 2 in G2; back to 1 per daughter."""
        return 1.0 + smooth((self.phase[k] - 0.42) / 0.36)

    # ── Dynamics ──

    def step(self, dt: float) -> None:
        """Advance everything by ``dt`` seconds at 37 C; the pace scales with temperature."""
        dt = float(dt) * self.pace
        if dt <= 0.0:
            return
        self._life(dt)
        self._crawl(dt)
        self._outlines(dt)
        self._contents(dt)
        self.time += dt
        self.version += 1

    def _life(self, dt: float) -> None:
        """Cell cycle, entry into mitosis, division, death."""
        rng, k = self.rng, self.live
        self.age[k] += dt
        self.nuc_age[k] += dt
        calm = (self.mit[k] < 0) & (self.ext[k] < 0)
        # Cells that found room grow faster than squeezed ones
        room = np.clip(self.nodes[k] * self.h ** 2 / self.a_ref, 0.5, 1.6) ** 0.7
        self.phase[k] += np.where(calm, dt / self.cycle * self.pace_own[k] * room * (1.0 - 0.8 * self.egta), 0.0)
        self.goal[k] = np.clip(self.goal[k], 0.45, 2.4)
        self.base[k] += (self.goal[k] - self.base[k]) * (1.0 - math.exp(-dt / 80.0))

        for i in k[calm & (self.phase[k] >= 1.0)]:
            self._enter_mitosis(int(i))
        m = k[self.mit[k] >= 0.0]
        # Without microtubules there is no spindle: the checkpoint holds the cell in metaphase
        held = (self.mit[m] < ANAPHASE) & (self.nocodazole > 0.5)
        self.mit[m] = np.where(held, np.minimum(self.mit[m] + dt, max(ANAPHASE - 1.0, 0.0)), self.mit[m] + dt)
        for i in m[(self.mit[m] >= CUT) & (self.sister[m] < 0) & (self.mit[m] < CLOSED)]:
            self._divide(int(i))
        k = self.live
        done = k[self.mit[k] >= DONE]
        self.mit[done] = -1.0
        self.sister[done] = -1

        e = k[self.ext[k] >= 0.0]
        self.ext[e] += dt
        gone = e[(self.ext[e] > 20.0) & (self.nodes[e] < 14.0)]
        if len(gone):
            self.alive[gone] = False
            self.phi[gone] = 0.0
            self.ext[gone] = -1.0
            self.n_extrusions += len(gone)
            self._listing()
        self._homeostasis(dt)

    def _homeostasis(self, dt: float) -> None:
        """Crowded cells are squeezed out of the sheet (live cell extrusion)."""
        k = self.live
        staying = k[self.ext[k] < 0.0]
        surplus = len(staying) - self.n0
        rate = MITOSES * min(self.n0 / 200.0, 1.0) * (0.35 + 0.16 * max(surplus, 0) * 200.0 / self.n0) * (surplus > -0.03 * self.n0)
        rate += 0.35 * self.stress * (len(staying) > 0.6 * self.n0)
        if rate <= 0.0 or self.rng.random() > 1.0 - math.exp(-rate * dt):
            return
        ok = staying[(self.mit[staying] < 0.0) & (self.age[staying] > 60.0)]
        # Not next to a cell that is dividing or dying already
        busy = k[(self.mit[k] >= 0.0) | (self.ext[k] >= 0.0)]
        if len(busy) and len(ok):
            ok = ok[self.contact[np.ix_(ok, busy)].sum(1) <= 0.0]
        if len(ok) == 0:
            return
        squeeze = self.base[ok] * self._growth(ok) * self.a_ref / np.maximum(self.area(ok), 1.0)
        small = self.a_ref / np.maximum(self.area(ok), 1.0)
        p = np.exp(np.clip(2.5 * squeeze + 1.8 * small, 0, 14))
        i = int(self.rng.choice(ok, p=p / p.sum()))
        self.ext[i] = 0.0
        self.expelled.append(i)

    def _enter_mitosis(self, k: int) -> None:
        self.phase[k] = 1.0
        self.mit[k] = 0.0
        self.sister[k] = -1
        # Hertwig's rule: cells divide across their long axis
        long = 0.5 * math.atan2(2.0 * self.sxy[k], self.sxx[k] - self.syy[k])
        self.axis[k] = long + self.rng.normal(0.0, 0.22)
        self._new_chromosomes(k)

    def _new_chromosomes(self, k: int) -> None:
        rng, n = self.rng, N_CHR
        c = self.chrom[k]
        r, t = np.sqrt(rng.random(n)) * 0.82, rng.uniform(0, 2 * math.pi, n)
        c[:, 0], c[:, 1] = r * np.cos(t), r * np.sin(t)            # place in the prophase nucleus
        c[:, 2] = (rng.permutation(n) + rng.uniform(0.1, 0.9, n)) / n * 2.0 - 1.0     # place along the plate
        c[:, 3] = rng.uniform(1.0, 2.3, n)                         # arm length (um)
        c[:, 4] = rng.uniform(0, math.pi, n)                       # orientation in prophase
        c[:, 5] = rng.normal(0.0, 0.45, n)                         # tilt against the spindle axis

    def _slot(self) -> int:
        free = np.flatnonzero(~self.alive)
        return int(free[0]) if len(free) else -1

    def _divide(self, a: int) -> None:
        """Cut the field of cell ``a`` along the metaphase plate; nothing moves at this instant."""
        b = self._slot()
        if b < 0:                                                   # cannot happen with sane numbers
            self.mit[a] = DONE
            return
        c, s = math.cos(self.axis[a]), math.sin(self.axis[a])
        px, py = self.px0[a], self.py0[a]
        jj, ii = np.mgrid[0:PATCH, 0:PATCH]
        along = ((ii - self.mx[a]) * c + (jj - self.my[a]) * s) / ELL
        half = (1.0 / (1.0 + np.exp(np.clip(-along, -40, 40)))).astype(np.float32)
        whole, box = self.phi[a].copy(), self.box[a].copy()        # the halves add up to the mother
        middle = np.array([(px + self.mx[a]) * self.h, (py + self.my[a]) * self.h])
        mother = int(self.id[a])
        keep = {n: np.copy(getattr(self, n)[a]) for n in (
            "vx", "vy", "base", "mit", "axis", "wobble", "hoechst", "ecad", "bulk", "tex", "splay", "poke",
            "chrom", "chrom_walk", "polar", "nuc", "wave", "skin")}
        org = {n: getattr(self, n)[a].copy() for n in ("org_vel", "org_kind", "org_look", "org_amp", "org_walk")}
        spot = self.org[a].copy()
        for q, side in ((a, -1.0), (b, 1.0)):
            self._new_cell(q, mother)
            for n, v in keep.items():
                getattr(self, n)[q] = v
            self.base[q] = 0.5 * keep["base"] / 0.62
            self.phi[q] = whole * (half if side > 0 else 1.0 - half)
            self.box[q] = box
            self.px0[q], self.py0[q] = px, py
            self.side[q] = side
        self.sister[a], self.sister[b] = b, a
        self._listing()
        self._measure()
        for q, side in ((a, -1.0), (b, 1.0)):
            rel = self.wrap(self.position(np.array([q]))[0] - middle)
            self.mid[q] = -rel                                      # spindle centre relative to the centroid
            self.nuc[q] -= rel
            self.tex[q] += rel                                      # the cytoplasm stays where it is
            # Every organelle stays where it is and belongs to the half that contains it ...
            mine = (spot[:, 0] * c + spot[:, 1] * s) * side > 0.0
            n = int(mine.sum())
            self.org[q, :n] = spot[mine] - rel
            for name, v in org.items():
                getattr(self, name)[q, :n] = v[mine]
            # ... and the missing ones are made anew over time
            r = 0.4 * math.sqrt(self.area(q) / math.pi) * np.sqrt(self.rng.random(N_ORG - n))
            t = self.rng.uniform(0, 2 * math.pi, N_ORG - n)
            self.org[q, n:] = np.column_stack([r * np.cos(t), r * np.sin(t)])
            self.org_amp[q, n:] = 0.0
        self.n_divisions += 1
        self.births += [(a, a), (b, a)]

    def _growth(self, k) -> np.ndarray:
        """Size of a cell relative to its mature footprint."""
        return 0.62 + 0.38 * smooth((self.age[k] - 25.0) / 130.0)

    def _crawl(self, dt: float) -> None:
        """Persistent random crawling; cells tend to follow their neighbours, which makes the sheet swirl."""
        k = self.live
        diffuse(self.polar, 38.0, dt, self.noise)
        c = self.contact[np.ix_(k, k)]
        c = c / np.maximum(c.sum(1, keepdims=True), 1e-6)
        own = 1.0 - np.maximum(self.roundness(k), 0.6 * self.egta)
        for name, i in (("vx", 0), ("vy", 1)):
            v = getattr(self, name)
            aim = MOTILE * self.polar[k, i] * 0.75 + 0.72 * np.einsum("ij,j->i", c, v[k]) + self.field[i]
            v[k] += (aim * own - v[k]) * (1.0 - math.exp(-dt / 6.0))

    def _outlines(self, dt: float) -> None:
        k, cap = self.live, self.cap
        self.rough_map.step(dt)
        noise = np.pad(self.rough_map.now, ((0, PATCH), (0, PATCH)), mode="wrap")
        r = np.zeros(cap)
        r[k] = self.roundness(k)
        dying = np.zeros(cap)
        dying[k] = smooth(self.ext[k] / EXPEL)
        size = np.zeros(cap)
        size[k] = (self.base[k] * self._growth(k) * self._local(*self.position(k).T) * (1.0 - SHRINK * np.where(self.mit[k] >= 0, r[k], 0.0))
                   * (1.0 - dying[k]) * (1.0 - 0.36 * self.egta))
        size[k] *= FULL * self.a_ref / self.h ** 2
        want = np.maximum(size, 1.0)
        tension = (1.0 + TAUT * r + 0.7 * self.egta).astype(np.float64)
        rough = ROUGH * (1.0 - r) * (1.0 - 0.6 * self.egta)
        # Daughters push off each other along the spindle while the furrow closes
        vx, vy = self.vx.copy(), self.vy.copy()
        s = k[self.sister[k] >= 0]
        if len(s):
            v = 0.16 * self.side[s] * smooth((self.mit[s] - CUT) / 4.0) * (1.0 - smooth((self.mit[s] - 34.0) / 6.0))
            vx[s] += v * np.cos(self.axis[s])
            vy[s] += v * np.sin(self.axis[s])
        grip = np.full(cap, 1.0 - self.egta)
        ball = BALL * np.maximum(r, 0.35 * self.egta)
        ball[s] *= smooth((self.mit[s] - CUT) / 6.0)                # the furrow starts gently
        soft = 1.25 - 0.95 * r * (self.mit >= 0.0)
        n_sub = max(1, int(math.ceil(dt / SUBSTEP - 1e-9)))
        sdt = dt / n_sub
        for _ in range(n_sub):
            push = PRESSURE * np.clip(want / np.maximum(self.nodes, 1.0) - 1.0, -0.7, 0.8)
            mx.field_sum(self.phi, k, self.px0, self.py0, self.box, self._total)
            mx.evolve(self.phi, self._buf, k, self.px0, self.py0, self.box, self._total, noise,
                      self.poke[:, 0], self.poke[:, 1], tension, push, rough, vx, vy, grip, ball, soft, self.mx, self.my, self.nodes, sdt)
            old = self.position(k)
            self._measure()
            # Contents are stored relative to the centroid, but stay behind when only the outline moves
            slip = self.wrap(self.position(k) - old) - np.column_stack([vx[k], vy[k]]) * self.h * sdt
            self.org[k] -= 0.5 * slip[:, None]
        mx.contacts(self.phi, k, self.px0, self.py0, self.box, self.owner, self._best, self.contact)

    def _contents(self, dt: float) -> None:
        """Nuclei, chromosomes, organelles."""
        k, rng = self.live, self.noise
        self.skin[:, 1:] += (self.skin_aim[:, 1:] - self.skin[:, 1:]) * (1.0 - math.exp(-dt / 50.0))
        self.walks.step(self, dt, rng, wave=40.0, nuc_walk=55.0, nucl_walk=45.0, org_walk=25.0, chrom_walk=6.0, wobble=12.0)
        a = math.exp(-dt / 25.0)
        self.spin = a * self.spin + math.sqrt(1.0 - a * a) * gauss(rng, (self.cap,))
        self.turn += 0.010 * self.spin * dt

        # Resting place of the nucleus: near the middle, or wherever the spindle takes the chromatids
        r_cell = np.sqrt(self.area(k) / math.pi)
        m = self.mit[k]
        rnd = self.roundness(k)
        aim = (self.nuc_off[k] + 0.07 * self.nuc_walk[k]) * r_cell[:, None] * (1.0 - rnd[:, None])
        sis = self.sister[k]
        two = sis >= 0
        if two.any():
            q = k[two]
            # Spindle centre: follows the middle between the sisters
            gap = self.wrap(self.position(self.sister[q]) - self.position(q))
            self.mid[q] += (0.5 * gap - self.mid[q]) * (1.0 - math.exp(-dt / 1.5))
            ax = np.column_stack([np.cos(self.axis[q]), np.sin(self.axis[q])]) * self.side[q][:, None]
            pole = self.mid[q] + ax * self.separation(q)[:, None]
            leave = smooth((self.mit[q] - 38.0) / 18.0)[:, None]
            aim[two] = pole * (1.0 - leave) + aim[two] * leave
        # The spindle holds the chromosomes tightly, the nucleus is only loosely centred
        held = np.where(m < 0.0, 0.0, smooth((m - 3.0) / 9.0) * (1.0 - smooth((m - 40.0) / 14.0)))
        stiff = np.exp(math.log(1.0 / 7.0) + held * math.log(7.0 / 0.6))
        self.nuc[k] += (aim - self.nuc[k]) * (1.0 - np.exp(-dt * stiff))[:, None]

        self.rest[k] = self._nuclear_rest(k)
        env = np.zeros(self.cap)
        env[k] = self.envelope(k)
        solid = k[env[k] > 0.02]
        u, v = self.mx + self.nuc[:, 0] / self.h, self.my + self.nuc[:, 1] / self.h
        nr = self.nr / self.h
        mx.squeeze_nuclei(self.phi, solid, self.mx, self.my, u, v, nr, self.rest / self.h, 0.35, 1.6 / self.h * self.scale, dt)
        self.nr[solid] = nr[solid] * self.h
        self.nuc[solid] = np.column_stack([(u - self.mx)[solid], (v - self.my)[solid]]) * self.h
        off = k[env[k] <= 0.02]
        self.nr[off] = self.rest[off]

        self.org_amp[k] += (1.0 - self.org_amp[k]) * (1.0 - math.exp(-dt / 45.0))
        n_sub = max(1, int(math.ceil(dt / 0.5)))
        speed = np.where(self.org_kind == MITO, 0.10, 0.24) * self.scale * (1.0 - 0.45 * self.nocodazole)
        speed[:, ::RUNNERS] += (0.55 * self.scale * (1.0 - self.nocodazole)) * (self.org_kind[:, ::RUNNERS] == GRANULE)
        stir(self.phi, k, self.mx, self.my, self.h, self.org, self.org_vel, speed, self.org_kind,
             self.org_look[:, :, 5], self.nuc, self.nr, env, gauss(rng, (len(k) * N_ORG * 2 * n_sub,)), dt)

    def separation(self, k) -> np.ndarray:
        """Distance of a set of chromatids from the middle of the spindle (um)."""
        r = math.sqrt((1.0 - SHRINK) * self.a_ref / math.pi) * np.sqrt(self.base[k] * 2.0 * 0.62)
        return SPINDLE * 1.25 * r * smooth((self.mit[k] - ANAPHASE) / 11.0)

    def nuclear_radius(self, k) -> np.ndarray:
        """Mean radius a nucleus would like to have (um)."""
        flat = np.clip(self.area(k) / self.a_ref, 0.5, 1.8) ** 0.18          # squeezed cells are tall, so is the nucleus
        young = 0.50 + 0.50 * smooth((self.nuc_age[k] - 12.0) / 50.0)          # daughters start with compact nuclei
        dead = 1.0 - 0.52 * smooth(self.ext[k] / 15.0)                        # pyknosis
        return self.r_nuc * self.size_nuc[k] * (self.dna(k) / 1.4) ** 0.36 * flat * young * dead

    def _nuclear_rest(self, k) -> np.ndarray:
        """Resting outline: a dented, slowly undulating ellipse."""
        th = 2.0 * math.pi * np.arange(N_ANG) / N_ANG
        t = th[None, :] - self.turn[k][:, None]
        q = np.sqrt(self.aspect[k])[:, None]
        r = 1.0 / np.sqrt((np.cos(t) / q) ** 2 + (np.sin(t) * q) ** 2)
        c = (self.form[k] + 0.5 * self.wave[k]) * np.repeat([0.034, 0.030, 0.016, 0.010], 2)
        for i in range(4):
            r += c[:, 2 * i, None] * np.cos((i + 2) * t) + c[:, 2 * i + 1, None] * np.sin((i + 2) * t)
        d = (t - self.dent[k, 0][:, None] + math.pi) % (2.0 * math.pi) - math.pi
        r -= self.dent[k, 1][:, None] * np.exp(-0.5 * (d / self.dent[k, 2][:, None]) ** 2)
        return r * self.nuclear_radius(k)[:, None]
