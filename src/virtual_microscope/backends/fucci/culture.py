"""The biology: a crowded culture of cycling, dividing, dying and crawling cells.

One state drives every channel.  A cell is a soft body (outline, polarity, strain) that carries a
deformable nucleus.  Its position in the cell cycle decides everything else: the reporter levels,
when it rounds up, when its chromosomes condense, line up and part, and when two daughters leave.

Nothing here is drawn at random while time runs.  All fates are decided at birth (how much stress a
cell survives, how fast it cycles, how it wanders), so the culture tells the same story whether it
is advanced in steps of 0.1 s or of 1 s, and nothing can jump.
"""

from __future__ import annotations

import math

import numpy as np

from virtual_microscope.backends.fucci import mechanics as mc

G1, S, G2, M = 0, 1, 2, 3
CELL_AREA = 660.0            # um^2 per cell in a confluent sheet
MAX_STEP = 0.25              # longest step of the mechanics (s)
N_CHROM = 42                 # chromosomes that are drawn per mitotic cell
N_NUCLEOLI = 5
N_FRAG, N_BLEB = 6, 12
HELD_AT = 0.45               # a spindle poison holds cells here (share of mitosis)
SPLIT = 0.52                 # start of anaphase (share of mitosis)


def ramp(a, b, x):
    """Smooth step from 0 at ``a`` to 1 at ``b``."""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def reporter_levels(phase, p, red0):
    """Relative amounts of Cdt1 (red) and Geminin (green) at progress ``p`` of a phase.

    Red builds up during G1 after a colourless start and is destroyed when replication begins;
    green rises from then on and disappears within moments at the onset of anaphase.
    """
    phase, p = np.asarray(phase), np.asarray(p, float)
    g1 = 1.0 - np.exp(-2.4 * np.maximum(p - 0.10, 0.0) ** 1.15)
    red = np.select([phase == G1, phase == S], [0.012 + 1.09 * g1, 0.012 + (red0 - 0.012) * np.exp(-(5.2 * p) ** 1.25)], 0.012)
    green = np.select(
        [phase == G1, phase == S, phase == G2],
        [np.full_like(p, 0.012), 0.012 + 0.62 * (1.0 - np.exp(-2.1 * p ** 1.2)) / 0.8775, 0.632 + 0.368 * p],
        0.012 + 0.988 * (1.0 - ramp(0.49, 0.68, p)))
    return np.clip(red, 0.0, 1.0), np.clip(green, 0.0, 1.0)


class Corpses:
    """Dying cells: they round up, bleb, break into pieces, lose contact and finally float away.

    A corpse belongs to its cell until the cell has left the sheet; the remains live on alone.
    """

    CAP = 220

    def __init__(self):
        n = self.CAP
        self.on = np.zeros(n, bool)
        self.slot = np.full(n, -1)
        self.x, self.y, self.z = np.zeros(n), np.zeros(n), np.zeros(n)
        self.p = np.zeros(n)                  # 0 first signs, 1 has left the sheet, 2.4 out of sight
        self.life = np.ones(n)
        self.r0, self.nr0 = np.ones(n), np.ones(n)
        self.dna, self.uptake = np.ones(n), np.ones(n)
        self.spin = np.zeros(n)
        self.vx, self.vy = np.zeros(n), np.zeros(n)
        self.frag = np.zeros((n, N_FRAG, 6))  # angle, distance, radius, brightness, stretch, delay
        self.bleb = np.zeros((n, N_BLEB, 6))  # angle, size, frequency, phase, reach, onset

    def add(self, slot, x, y, r0, nr0, dna, rng) -> int:
        free = np.flatnonzero(~self.on)
        k = int(free[0]) if len(free) else int(np.argmax(self.p))
        self.on[k], self.slot[k] = True, slot
        self.x[k], self.y[k], self.z[k], self.p[k] = x, y, 0.0, 0.0
        self.life[k] = rng.uniform(11.0, 15.0)
        self.r0[k], self.nr0[k], self.dna[k] = r0, nr0, dna
        self.uptake[k] = np.clip(rng.lognormal(0.0, 0.25), 0.6, 1.7)
        self.spin[k] = rng.uniform(-0.12, 0.12)
        self.vx[k], self.vy[k] = 0.0, 0.0
        pieces = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.22, 0.16, 0.2, 0.18, 0.14, 0.10]))
        size = rng.uniform(0.25, 1.0, N_FRAG) ** 1.3
        size[0] = 1.0
        size[pieces:] = 0.0
        size *= 0.70 / math.sqrt((size ** 2).sum())
        a0 = rng.uniform(0, mc.TAU)
        self.frag[k, :, 0] = a0 + np.arange(N_FRAG) * mc.TAU / max(pieces, 1) + rng.uniform(-0.6, 0.6, N_FRAG)
        self.frag[k, :, 1] = rng.uniform(0.35, 1.15, N_FRAG) * (0.25 if pieces == 1 else 1.0)
        self.frag[k, :, 2] = size
        self.frag[k, :, 3] = rng.uniform(0.75, 1.25, N_FRAG)
        self.frag[k, :, 4] = rng.uniform(0.0, 0.28, N_FRAG)
        self.frag[k, :, 5] = rng.uniform(0.0, 0.08, N_FRAG)
        self.bleb[k, :, 0] = rng.uniform(0, mc.TAU) + mc.TAU * rng.beta(1.3, 1.9, N_BLEB)
        self.bleb[k, :, 1] = np.clip(rng.lognormal(-1.35, 0.55, N_BLEB), 0.09, 0.72)
        self.bleb[k, :, 2] = mc.TAU / rng.uniform(2.2, 5.0, N_BLEB)
        self.bleb[k, :, 3] = rng.uniform(0, mc.TAU, N_BLEB)
        self.bleb[k, :, 4] = rng.uniform(0.25, 1.12, N_BLEB)
        self.bleb[k, :, 5] = rng.uniform(0.02, 0.35, N_BLEB)
        return k


class Culture:
    """State of the dish and the rules that move it forward."""

    def __init__(self, width: float, height: float, n_cells: int, seed: int, durations: dict, *,
                 max_cells: int | None = None, divide: bool = True, nucleus_share: float = 1.0):
        self.W, self.H = float(width), float(height)
        self.seed = int(seed) & 0xFFFFFFFF
        self.rng = np.random.default_rng([self.seed, 5150])         # only for setting up the dish
        self.durations = dict(durations)
        self.divide = divide
        self.capacity = self.W * self.H / CELL_AREA
        self.max_cells = int(max_cells) if max_cells is not None else int(1.18 * max(self.capacity, n_cells, 40))
        self.nucleus_share = float(nucleus_share)
        cap = self.cap = self.max_cells + 12
        f, i, b = (lambda *s: np.zeros((cap, *s))), np.zeros(cap, int), np.zeros(cap, bool)
        # Population
        self.n = 0                                        # slots in use, unborn sisters included
        self.n_born = 0                                   # slots that have ever held a cell
        self.alive, self.unborn = b.copy(), b.copy()
        self.id, self.mother = i.copy(), i.copy()
        self.line = i.copy()                              # pedigree number, see ``_dice``
        self._next_id = 1
        # Body
        self.x, self.y, self.vx, self.vy, self.pol = f(), f(), f(), f(), f()
        self.size, self.speed0, self.elong, self.press = f(), f(), f(), f()
        self.R, self.e1, self.e2, self.lobe_gain = f(), f(), f(), f()
        self.freq, self.wave, self.w = f(mc.N_WANDER), f(mc.N_WANDER), f(mc.N_WANDER)
        # Cell cycle
        self.phase, self.timer = i.copy(), f()
        self.g1_rate, self.birth, self.red0 = f(), f(), f()
        self.held, self.twin = b.copy(), np.full(cap, -1)
        # Reporters: levels follow the cycle, amounts differ from clone to clone
        self.red, self.green = f(), f()
        self.amp_red, self.amp_green, self.amp_dna = f(), f(), f()
        # Nucleus
        self.nx, self.ny, self.nz, self.ang = f(), f(), f(), f()
        self.nsize, self.narea, self.nwarp = f(), f(), f()
        self.n1, self.n2 = f(), f()
        self.dent, self.nr = f(mc.N_RAY), f(mc.N_RAY)
        self.tex = f(2)                                   # place in the chromatin tile
        self.contrast = f()
        self.nucleoli = f(N_NUCLEOLI, 5)                  # x, y, radius, height, stretch
        self.spots = f(N_NUCLEOLI, 5)                     # the nucleoli where they are right now
        # Mitosis
        self.axis, self.tilt = f(), f()
        self.chrom = f(N_CHROM, 8)
        # Death
        self.tolerance, self.strain = f(), f()
        self.corpse = np.full(cap, -1)
        self.corpses = Corpses()
        # Environment (all of them follow the devices gradually)
        self.poison = self.cytostatic = self.heat = self.wash = 0.0
        self.rate = 1.0                                   # temperature
        self.arrest: int | None = None
        self.fixed = 0.0
        self.clock = 0.0
        self.version = 0
        self.n_divisions = self.n_deaths = self.n_lost = 0
        self._seed_dish(int(n_cells))

    # ── Seeding ───────────────────────────────────────────────────────────

    def _dice(self, k: int, what: int) -> np.random.Generator:
        """Random numbers that belong to one cell and one event of its life.

        They depend on the family tree only, not on what happens elsewhere in the dish, so the same
        seed tells the same story at any time step.
        """
        return np.random.default_rng([self.seed, int(self.line[k]), what])

    @staticmethod
    def _descend(line: int, which: int) -> int:
        """Pedigree number of a daughter."""
        return (line * 6364136223846793005 + 1442695040888963407 * which + 1) & 0x7FFFFFFFFFFFFFFF

    def _traits(self, k: int, mother: int | None = None) -> None:
        """Everything that is decided at birth."""
        self.line[k] = k + 1 if mother is None else self._descend(int(self.line[mother]), 2)
        r = self._dice(k, 0)
        self.id[k], self._next_id = self._next_id, self._next_id + 1
        self.mother[k] = 0 if mother is None else self.id[mother]
        self.freq[k] = mc.TAU / r.uniform(14.0, 34.0, mc.N_WANDER)
        self.freq[k, mc.W_LOBE:mc.W_LOBE + 6] = mc.TAU / r.uniform(9.0, 22.0, 6)
        self.freq[k, mc.W_OFF:mc.W_OFF + 2] = mc.TAU / r.uniform(20.0, 45.0, 2)
        self.freq[k, mc.W_SPINDLE] = mc.TAU / r.uniform(3.0, 5.0)
        self.wave[k] = r.uniform(0, mc.TAU, mc.N_WANDER)
        self.g1_rate[k] = np.clip(r.lognormal(0.0, 0.24), 0.58, 1.7)
        self.speed0[k] = np.clip(r.lognormal(-1.05, 0.45), 0.1, 0.95)
        self.elong[k] = 0.30 * r.random() ** 1.4
        self.tolerance[k] = r.exponential(1.0)
        self.strain[k] = 0.0
        if mother is None:
            giant = r.random() < 0.018                    # a few polyploid giants in every cancer line
            self.size[k] = np.clip(r.lognormal(0.0, 0.17), 0.68, 1.5) * (1.32 if giant else 1.0)
            self.nsize[k] = np.clip(r.lognormal(0.0, 0.18), 0.66, 1.65) * (1.9 if giant else 1.0)
            self.nwarp[k] = r.uniform(0.6, 1.35) * (1.9 if giant else 1.0)
            self.amp_red[k] = np.clip(r.lognormal(-0.10, 0.42), 0.32, 1.75)
            self.amp_green[k] = np.clip(r.lognormal(-0.10, 0.42), 0.32, 1.75)
            self.amp_dna[k] = np.clip(r.lognormal(0.0, 0.20), 0.6, 1.6)
        else:                                             # a daughter resembles her mother
            for a, s in ((self.size, 0.05), (self.nsize, 0.07)):
                a[k] = a[mother] * r.lognormal(0.0, s)
            self.size[k] = np.clip(self.size[k], 0.75, 1.5)
            self.nsize[k] = np.clip(self.nsize[k], 0.65, 2.2)
            self.nwarp[k] = np.clip(0.5 * self.nwarp[mother] + 0.5 * r.uniform(0.6, 1.4), 0.6, 2.2)
            for a in (self.amp_red, self.amp_green, self.amp_dna):
                a[k] = a[mother]
        self._nucleus_traits(k)

    def _nucleus_traits(self, k: int, what: int = 1) -> None:
        r = self._dice(k, what)
        self.ang[k] = r.uniform(0, mc.TAU)
        self.tex[k] = r.uniform(0, 64.0, 2)
        self.contrast[k] = r.uniform(0.65, 1.2)
        self.dent[k] = 0.0
        count = int(r.choice([1, 2, 3, 4, 5], p=[0.20, 0.34, 0.28, 0.13, 0.05]))
        self.nucleoli[k] = 0.0
        for q in range(count):
            for _ in range(12):                           # not on top of each other
                a, d = r.uniform(0, mc.TAU), 0.62 * math.sqrt(r.random())
                px, py = d * math.cos(a), d * math.sin(a)
                if all((px - o[0]) ** 2 + (py - o[1]) ** 2 > 0.13 for o in self.nucleoli[k, :q]):
                    break
            self.nucleoli[k, q] = px, py, r.uniform(0.6, 1.0) * 0.30 / count ** 0.33, r.uniform(-1, 1), r.uniform(-0.35, 0.35)
        c = self.chrom[k]
        # Place in the nucleus, place on the plate, arm direction and length, trembling, delay
        c[:, 0], c[:, 1] = r.uniform(0, mc.TAU, N_CHROM), 0.86 * np.sqrt(r.random(N_CHROM))
        c[:, 2] = np.sin(np.linspace(-1.35, 1.35, N_CHROM)) + r.normal(0, 0.05, N_CHROM)
        c[:, 3] = r.normal(0, 1.0, N_CHROM)
        c[:, 4], c[:, 5] = r.normal(0, 0.55, N_CHROM), r.uniform(0.55, 1.35, N_CHROM)
        c[:, 6] = r.uniform(0, mc.TAU, N_CHROM)
        c[:, 7] = r.uniform(0.0, 1.0, N_CHROM) ** 3

    def _seed_dish(self, n: int) -> None:
        """Cells of a culture that has been growing for some days: clones, sisters, loose spots."""
        r, d = self.rng, self.durations
        n = self.n_start = min(n, self.max_cells)
        for k in range(n):
            self._traits(k)
        self.n = self.n_born = n
        self.alive[:n] = True
        share = n / self.capacity
        # Subconfluent cells sit in islands
        n_isle = max(3, int(round(n / 14)))
        ix, iy = r.uniform(0, self.W, n_isle), r.uniform(0, self.H, n_isle)
        spread = 0.5 * math.sqrt(self.W * self.H / n_isle)
        loose = min(1.0, max(0.0, (share - 0.35) / 0.4))
        home = r.integers(0, n_isle, n)
        self.x[:n] = np.where(r.random(n) < loose, r.uniform(0, self.W, n), ix[home] + r.normal(0, 0.55 * spread, n)) % self.W
        self.y[:n] = np.where(r.random(n) < loose, r.uniform(0, self.H, n), iy[home] + r.normal(0, 0.55 * spread, n)) % self.H
        self.pol[:n] = r.uniform(0, mc.TAU, n)
        # Ages of an unsynchronised population: young cells outnumber old ones
        slow = self._crowd_rates(np.zeros(n))
        length = np.array([d[G1] / slow[0].mean(), d[S] / slow[1], d[G2] / slow[1], d[M]])
        edge = np.concatenate([[0.0], np.cumsum(length)]) / length.sum()
        age = -np.log2(1.0 - 0.5 * (r.permutation(n) + r.random(n)) / n)
        ph = np.clip(np.searchsorted(edge, age, side="right") - 1, 0, 3)
        done = (age - edge[ph]) / (edge[ph + 1] - edge[ph])
        few = (ph == M) & (r.random(n) < 0.45)            # a few per cent in mitosis, not more
        ph[few], done[few] = S, r.random(int(few.sum()))
        self.phase[:n] = ph
        self.timer[:n] = done * np.array([d[q] for q in range(4)])[ph]
        self.birth[:n] = np.where(ph == G1, self.timer[:n] / max(slow[0].mean(), 0.1), 999.0)
        # Sisters stay close: the youngest cells come in pairs
        young = np.flatnonzero((ph == G1) & (self.timer[:n] < 0.45 * d[G1]))
        young = young[np.argsort(self.timer[young])]
        for a, b in zip(young[::2], young[1::2]):
            t = r.uniform(0, mc.TAU)
            self.x[b], self.y[b] = (self.x[a] + 15 * math.cos(t)) % self.W, (self.y[a] + 15 * math.sin(t)) % self.H
            for q in (self.timer, self.birth, self.amp_red, self.amp_green, self.amp_dna, self.size, self.nsize):
                q[b] = q[a]
        self.R[:n] = self._natural_radius(np.arange(n))
        self.red0[:n] = 0.9
        self.axis[:n] = self.pol[:n]
        self.tilt[:n] = r.normal(0, 0.2, n)
        self.narea[:n] = self._nucleus_target(np.arange(n))
        self.pose()
        for _ in range(110):                              # let them find their places
            self._mechanics(0.35, still=True)
            self.pose()
        for k in np.flatnonzero(self.phase[:n] == M):
            self.axis[k] = self._long_axis(k)
        # A few cells were already dying when the dish was put on the stage
        well = np.flatnonzero((self.phase[:n] != M) & (self.birth[:n] > 6.0))
        for q, k in enumerate(r.permutation(well)[: max(2, int(round(0.03 * n))) if n >= 25 else 0]):
            self.kill(int(k))
            c = self.corpse[k]
            self.corpses.p[c] = [0.62, 0.18, 0.45, 0.80, 0.30, 0.70][q % 6]
        self.n_deaths = 0
        self._bury(0.0)
        self.pose()

    def _natural_radius(self, k):
        """Radius of a cell that has settled among neighbours; it grows through the cycle."""
        d = self.durations
        p = self.timer[k] / np.array([d[q] for q in range(4)])[self.phase[k]]
        grown = np.select([self.phase[k] == G1, self.phase[k] == S, self.phase[k] == G2], [0.40 * p, 0.40 + 0.35 * p, 0.75 + 0.25 * p], 1.0)
        return 15.8 * self.size[k] * (0.90 + 0.17 * np.clip(grown, 0, 1))

    def _nucleus_target(self, k):
        d = self.durations
        p = np.clip(self.timer[k] / np.array([d[q] for q in range(4)])[self.phase[k]], 0, 1)
        grown = np.select([self.phase[k] == G1, self.phase[k] == S, self.phase[k] == G2],
                          [158.0 + 24.0 * p, 182.0 + 62.0 * p, 244.0 + 34.0 * p], 278.0)
        young = np.where(self.phase[k] == G1, np.exp(-self.birth[k] / 4.0), 0.0)
        return (grown * (1.0 - young) * self.nsize[k] + 74.0 * young * self.size[k]) * self.nucleus_share

    def _long_axis(self, k: int) -> float:
        """Cells divide along their long axis (Hertwig)."""
        return 0.5 * math.atan2(self.e2[k], self.e1[k] + 1e-9) + 0.25 * float(self.w[k, mc.W_SPINDLE])

    # ── What the cells look like right now ────────────────────────────────

    def progress(self) -> np.ndarray:
        d = np.array([max(1e-3, float(self.durations[q])) for q in range(4)])
        return np.clip(self.timer / d[self.phase], 0.0, 1.0)

    def pose(self) -> None:
        """Derive all visible geometry from the state (pure function: call it as often as you like)."""
        self._reserve_twins()
        n = self.n
        self.version += 1
        mc.wander(self.clock, self.freq, self.wave, self.w)
        p = self.progress()
        mit = self.phase == M
        u = self.u = np.where(mit, np.where(self.held, np.minimum(p, HELD_AT), p), 0.0)
        part = self.divide * 1.0
        young = (self.phase == G1) & (self.birth < 9.0)
        self.rnd = np.where(mit, ramp(0.0, 0.24, u) * (1.0 if self.divide else 1.0 - ramp(0.6, 1.0, u)),
                            np.where(young, 1.0 - ramp(0.2, 8.0, self.birth), 0.0))
        # Volume is kept when a cell rounds up: the footprint shrinks
        round_r = 9.7 * np.sqrt(self.size) * np.where(mit, 1.0 - 0.20 * part * ramp(SPLIT, 0.86, u), 0.80)
        self.Rb = self.R * (1.0 - self.rnd) + round_r * self.rnd
        self.sep = np.where(mit, part * 7.4 * np.sqrt(self.size) * ramp(SPLIT + 0.01, 0.90, u), 0.0)
        self.pinch = np.where(mit, part * ramp(0.66, 0.97, u), 1.0)
        self.condensed = np.where(mit, ramp(0.02, 0.20, u) * (1.0 - ramp(0.76, 1.0, u)), 0.0)
        self.open = np.where(mit, ramp(0.17, 0.26, u), 0.0)             # nuclear envelope gone
        rock = 0.10 * self.w[:, mc.W_SPINDLE] * ramp(0.1, 0.3, u) * (1.0 - ramp(0.5, 0.6, u))
        self.ax_c, self.ax_s = np.cos(self.axis + rock), np.sin(self.axis + rock)
        self.poles = np.where(mit, part * (8.1 * ramp(SPLIT, 0.74, u) + 0.5 * ramp(0.74, 1.0, u)) * np.sqrt(self.size), 0.0)
        # Death: the body leaves the sheet
        dead = np.zeros(self.cap)
        has = np.flatnonzero(self.corpse >= 0)
        dead[has] = self.corpses.p[self.corpse[has]]
        self.dead = dead
        self.here = np.where(self.alive, 1.0 - ramp(0.10, 0.62, dead), 0.0)
        shrink = 1.0 - 0.38 * ramp(0.02, 0.36, dead)
        self.nuc_scale = shrink
        self.vis = np.where(self.alive | self.unborn, (1.0 - self.condensed) * (1.0 - ramp(0.27, 0.42, dead)), 0.0)
        self.shell = np.where(self.alive | self.unborn, (1.0 - self.open + ramp(0.80, 1.0, u)) * (1.0 - ramp(0.27, 0.42, dead)), 0.0)
        # Nucleoli drift through the nucleus, swell and shrink a little
        drift = self.w[:, mc.W_NUCLEOLI:mc.W_NUCLEOLI + 2 * N_NUCLEOLI].reshape(self.cap, N_NUCLEOLI, 2)
        self.spots[:] = self.nucleoli
        self.spots[:, :, :2] += 0.085 * drift
        self.spots[:, :, 2] *= 1.0 + 0.10 * drift[:, :, 1]
        self.spots[:, :, 4] += 0.15 * drift[:, :, 0]
        # Where the nuclei are
        self.wx, self.wy = self.x + self.nx, self.y + self.ny
        split = np.flatnonzero(mit & (self.twin >= 0))
        for k in split:
            j = self.twin[k]
            for q, s in ((k, -1.0), (j, 1.0)):
                self.wx[q] = self.x[k] + s * self.ax_c[k] * self.poles[k]
                self.wy[q] = self.y[k] + s * self.ax_s[k] * self.poles[k]
            self.vis[j], self.shell[j] = self.vis[k], self.shell[k]
            # The new envelope closes tightly around the chromosomes, then the nucleus swells
            self.narea[k] = self.narea[j] = (54.0 + 20.0 * float(ramp(0.82, 1.0, u[k]))) * self.size[k] * self.nucleus_share
        self.z = self.nz * (1.0 - 0.6 * self.rnd) + 1.0 * self.rnd
        self.z[self.twin[split]] = self.z[split]
        mc.shape_nuclei(n, np.maximum(self.vis, self.shell), self.narea * shrink ** 2, self.n1, self.n2, self.ang, self.w[:, mc.W_NUC:mc.W_NUC + 8],
                        self.nwarp * (1.0 - 0.6 * self.rnd), self.dent, self.nr)
        self._levels(p)

    def settle(self) -> None:
        """Give every nucleus the size that belongs to its phase at once, then update the picture."""
        k = np.flatnonzero(self.alive & (self.phase != M))
        self.narea[k] = self._nucleus_target(k)
        self.pose()

    def _levels(self, p: np.ndarray) -> None:
        red, green = reporter_levels(self.phase, np.where(self.phase == M, self.u, p), self.red0)
        fade = np.where(self.alive, 1.0 - ramp(0.0, 0.36, self.dead), 0.0)
        self.red, self.green = red * fade, green * fade
        self.dna = 2.0 + 2.0 * np.select([self.phase == S, self.phase >= G2], [p, 1.0], 0.0)
        for k in np.flatnonzero((self.phase == M) & (self.twin >= 0)):   # each daughter nucleus holds half
            self.dna[k] = self.dna[self.twin[k]] = 2.0

    # ── Sister nuclei exist from anaphase on, before the cells part ───────

    def _reserve_twins(self) -> None:
        late = self.alive & (self.phase == M) & self.divide & (self.corpse < 0)
        late &= (self.timer >= SPLIT * self.durations[M]) & ~self.held
        for k in np.flatnonzero((self.twin >= 0) & ~late):
            self._drop_twin(k)
        for k in np.flatnonzero(late & (self.twin < 0)):
            free = np.flatnonzero(~self.alive & ~self.unborn & (self.corpse < 0))
            if not len(free):
                continue
            j = int(free[0])
            self._traits(j, mother=k)
            keep = self.id[k]
            self._nucleus_traits(k, 2)                    # both daughters build new nuclei
            self.id[k] = keep
            self.unborn[j], self.twin[k] = True, j
            self.phase[j], self.timer[j], self.birth[j] = G1, 0.0, 0.0
            across = self.axis[k] + 0.5 * math.pi         # flat plates turn into flat nuclei
            for q in (k, j):
                self.n1[q], self.n2[q] = 0.34 * math.cos(2 * across), 0.34 * math.sin(2 * across)
                self.nz[q] = 0.0
            self.n = max(self.n, j + 1)
            self.freq[j, mc.W_LOBE:mc.W_LOBE + 6] = self.freq[k, mc.W_LOBE:mc.W_LOBE + 6]
            self.wave[j, mc.W_LOBE:mc.W_LOBE + 6] = self.wave[k, mc.W_LOBE:mc.W_LOBE + 6]

    def _drop_twin(self, k: int) -> None:
        j = self.twin[k]
        self.twin[k] = -1
        if j >= 0 and self.unborn[j]:
            self.unborn[j] = False

    # ── Moving forward ────────────────────────────────────────────────────

    def advance(self, dt: float, longest: float = MAX_STEP) -> None:
        steps = max(1, math.ceil(dt / longest - 1e-9))
        h = dt / steps
        for _ in range(steps):
            life = h * self.rate * (1.0 - self.fixed)     # biological time
            self._cycle(life)
            self._mechanics(life)
            self._die(life, h * (1.0 - self.fixed))
            self.clock += life
            self.pose()

    def _healthy(self) -> np.ndarray:
        return self.alive & (self.corpse < 0)

    def _crowd_rates(self, press) -> tuple[np.ndarray, float]:
        """Contact inhibition: speed of G1 (per cell) and of S and G2 (whole dish)."""
        ok = self._healthy()
        ahead = ok.sum() + 0.55 * (ok & (self.phase >= S)).sum()       # cells that are committed to divide
        full = float(ramp(0.76, 1.22, ahead / self.capacity))
        local = np.clip(full * (0.62 + 0.62 * ramp(0.10, 0.55, press)), 0.0, 1.0)
        return 1.5 - 1.30 * local, 1.12 - 0.72 * full

    def _cycle(self, h: float) -> None:
        d, ok = self.durations, self._healthy()
        g1, sg2 = self._crowd_rates(self.press)
        pace = np.select([self.phase == G1, self.phase == M], [g1 * self.g1_rate, 1.0], sg2)
        pace = pace * (1.0 - 0.72 * max(self.poison, 0.8 * self.heat) * (self.phase != M))
        self.birth[self.alive] += h
        self.timer[ok] += h * pace[ok]
        length = np.array([float(d[q]) for q in range(4)])
        stop = G1 if (self.poison > 0.3 or self.cytostatic > 0.3) and self.arrest is None else self.arrest
        if stop == M:
            self.held |= ok & (self.phase == M) & (self.timer >= HELD_AT * length[M]) & (self.timer <= SPLIT * length[M] + h)
        elif self.held.any():
            self.timer[self.held] = HELD_AT * length[M]
            self.held[:] = False
        # Room for the daughters: the G2 checkpoint waits when the dish is full
        room = self.max_cells - int(self.alive.sum()) - int((ok & (self.phase == M)).sum())
        for k in np.flatnonzero(ok & (self.timer >= length[self.phase])):
            ph, over = int(self.phase[k]), float(self.timer[k] - length[self.phase[k]])
            if ph == stop and (ph != M or self.held[k]):  # who has begun to part cannot be stopped
                self.timer[k] = length[ph]
            elif ph == M:
                self._divide(k, over)
            elif ph == G2 and self.divide and room <= 0:
                self.timer[k] = length[ph]
            else:
                if ph == G1:
                    self.red0[k] = self.red[k]
                if ph == G2:
                    room -= 1
                    self.axis[k] = self._long_axis(k)
                    self.tilt[k] = self._dice(k, 3).normal(0.0, 0.28)
                self.phase[k], self.timer[k] = ph + 1, over

    def _divide(self, k: int, over: float) -> None:
        """The last bridge is cut.  The two lobes have looked like two cells for a while."""
        self.phase[k], self.timer[k], self.birth[k] = G1, over, over
        if not self.divide:
            return
        j = int(self.twin[k])
        if j < 0:                                         # stepped over the whole of anaphase at once
            self.phase[k], self.timer[k] = M, 0.9 * self.durations[M]
            self.pose()
            j = int(self.twin[k])
            if j < 0:
                return
            self.phase[k], self.timer[k] = G1, over
        self.twin[k] = -1
        self.unborn[j], self.alive[j] = False, True
        self.n_born = max(self.n_born, j + 1)
        self.phase[j], self.timer[j], self.birth[j] = G1, over, over
        c, s, size = self.ax_c[k], self.ax_s[k], math.sqrt(self.size[k])
        sep, poles = 7.4 * size, 8.6 * size
        x, y = self.x[k], self.y[k]
        self.size[j] = self.size[k]                       # both rounded halves are the same at first
        for a in (self.vx, self.vy, self.press, self.R, self.e1, self.e2, self.nz):
            a[j] = a[k]
        for q, sign in ((k, -1.0), (j, 1.0)):
            self.x[q], self.y[q] = (x + sign * c * sep) % self.W, (y + sign * s * sep) % self.H
            self.nx[q], self.ny[q] = sign * c * (poles - sep), sign * s * (poles - sep)
            self.pol[q] = math.atan2(sign * s, sign * c) + 0.8 * self.w[q, mc.W_TURN]     # sisters crawl apart
            self.e1[q] = self.e2[q] = 0.0
        # From now on two bodies with one lobe each take part in the pushing
        self.sep[k] = self.sep[j] = 0.0
        self.here[j], self.rnd[j], self.Rb[j] = 1.0, self.rnd[k], self.Rb[k]
        self.line[k] = self._descend(int(self.line[k]), 1)
        dice = self._dice(k, 4)
        self.g1_rate[k] = np.clip(dice.lognormal(0.0, 0.24), 0.58, 1.7)
        self.tolerance[k], self.strain[k] = dice.exponential(1.0), 0.0
        self.mother[k] = self.mother[j] = self.id[k]
        self.id[k], self._next_id = self._next_id, self._next_id + 1
        self.n_divisions += 1

    def _mechanics(self, h: float, still: bool = False) -> None:
        if h <= 0.0:
            return
        n, w = self.n, self.w
        local = ramp(0.10, 0.60, self.press)
        speed = 0.0 * self.speed0 if still else self.speed0 * (1.0 - 0.55 * local) * (0.8 + 0.35 * w[:, mc.W_NUCLEOLI]).clip(0.15)
        ease = np.where(self.phase == G1, ramp(0.0, 2.0, self.birth), 1.0)
        mc.push_bodies(h, self.W, self.H, n, self.here, self.x, self.y, self.vx, self.vy, self.pol, speed,
                       0.16 * w[:, mc.W_TURN], self.Rb, self.rnd, self.e1, self.e2, self.sep, self.ax_c, self.ax_s,
                       self.press, self.elong, ease)
        k = np.arange(self.cap)
        # Cells spread out where there is room
        want = self._natural_radius(k) * (1.24 - 0.24 * ramp(0.02, 0.22, self.press))
        self.R += (want - self.R) * (1.0 - math.exp(-h / 5.0))
        if n:
            # Chromosomes on the spindle push nobody; new nuclei become firm little by little
            firm = np.where(self.alive & ((self.phase != M) | (self.u < 0.2)), self.vis * ease, 0.0)
            # The nucleus trails behind the leading edge and sits off centre
            back = -0.30 * ramp(0.1, 0.5, np.hypot(self.vx, self.vy))
            tx = 0.55 * w[:, mc.W_OFF] + back * np.cos(self.pol)
            ty = 0.55 * w[:, mc.W_OFF + 1] + back * np.sin(self.pol)
            self.wx, self.wy = self.x + self.nx, self.y + self.ny
            mc.push_nuclei(h, self.W, self.H, n, firm, self.wx, self.wy, self.nx, self.ny, self.nz, self.ang, self.nr,
                           self.dent, tx, ty, 1.4 * w[:, mc.W_DEPTH], self.Rb, self.rnd, ease)
        self.ang += 0.10 * w[:, mc.W_SPIN] * h
        born = self.alive & (self.phase != M)
        gain = 1.0 - math.exp(-h / 3.5)
        self.n1[born] += (0.62 * self.e1[born] - self.n1[born]) * gain
        self.n2[born] += (0.62 * self.e2[born] - self.n2[born]) * gain
        self.narea[born] += (self._nucleus_target(k)[born] - self.narea[born]) * (1.0 - math.exp(-h / 1.5))

    # ── Death ─────────────────────────────────────────────────────────────

    def kill(self, k: int) -> bool:
        if not self.alive[k] or self.corpse[k] >= 0:
            return False
        self._drop_twin(k)
        self.corpse[k] = self.corpses.add(k, self.x[k] + self.nx[k], self.y[k] + self.ny[k], self.Rb[k],
                                          math.sqrt(max(self.narea[k], 40.0) / math.pi), self.amp_dna[k], self._dice(k, 5))
        self.n_deaths += 1
        return True

    def _die(self, h: float, raw: float) -> None:
        ok = self._healthy()
        n_ok = int(ok.sum())
        local = ramp(0.10, 0.60, self.press)
        hazard = np.full(self.cap, 0.0013 * h) if self.cytostatic < 0.3 and self.divide else np.zeros(self.cap)
        if self.cytostatic < 0.3 and self.divide:         # crowded cells are squeezed out of the sheet
            hazard += 0.042 * h * max(0.0, n_ok / (0.95 * self.capacity) - 1.0) * (0.5 + local)
        toxic = 0.075 * self.poison + 0.040 * self.heat
        if toxic > 1e-4:                                  # a few resistant cells always survive
            keep = max(12, 0.17 * self.n_start)
            toxic *= min(1.0, max(0.0, (n_ok - keep) / max(8.0, 0.14 * self.n_start)))
        self.strain[ok] += (hazard + toxic * raw)[ok]
        for k in np.flatnonzero(ok & (self.strain > self.tolerance) & (self.phase != M) & (self.birth > 5.0)):
            self.kill(int(k))
        self._bury(raw)

    def _bury(self, h: float) -> None:
        c = self.corpses
        on = np.flatnonzero(c.on)
        if not len(on):
            return
        p, slot = c.p[on], c.slot[on]
        # Dead cells pile up while the poison is there; a wash takes them away
        pace = np.where(p < 1.0, 1.0 / c.life[on], 0.11)
        pace = pace * (1.0 - 0.70 * max(self.poison, self.heat) * ramp(0.55, 0.68, p)) * (1.0 + 1.6 * self.wash * ramp(0.4, 0.6, p))
        p = c.p[on] = p + h * pace
        bound = slot >= 0
        b = on[bound]
        k = slot[bound]
        held = 1.0 - ramp(0.42, 0.62, p[bound])
        free = np.ones(len(on))
        free[bound] = 1.0 - held
        t, own = self.clock, c.spin[on]
        flow = self.wash * 9.0 * ramp(0.45, 1.0, p)
        ux = free * (0.55 * np.sin(0.23 * t + 90.0 * own) + 0.35 * np.sin(0.41 * t + 30.0 * own)) + flow
        uy = free * (0.55 * np.sin(0.19 * t + 120.0 * own) + 0.35 * np.cos(0.37 * t + 50.0 * own)) - 0.35 * flow
        g = 1.0 - math.exp(-h / 1.2) if h > 0 else 0.0
        c.vx[on] += (ux - c.vx[on]) * g
        c.vy[on] += (uy - c.vy[on]) * g
        c.x[on] += c.vx[on] * h
        c.y[on] += c.vy[on] * h
        # As long as it is attached the corpse moves with its cell
        pull = 1.0 - np.exp(-h * 4.0 * held) if h > 0 else held
        for a, q, lim in ((c.x, self.x + self.nx, self.W), (c.y, self.y + self.ny, self.H)):
            gap = q[k] - a[b]
            gap -= lim * np.round(gap / lim)
            a[b] += gap * pull
        c.x[on] %= self.W
        c.y[on] %= self.H
        c.z[on] = 9.0 * ramp(0.5, 1.15, p) + 16.0 * ramp(1.0, 2.4, p)
        loose = p[bound] > 0.62                            # the cell is where its remains are
        self.x[k[loose]], self.y[k[loose]] = c.x[b[loose]], c.y[b[loose]]
        self.nx[k[loose]] = self.ny[k[loose]] = 0.0
        for q in on[(p >= 1.0) & bound]:
            k = c.slot[q]
            self.alive[k], self.corpse[k], c.slot[q] = False, -1, -1
            self.n_lost += 1
        c.on[on[p >= 2.4]] = False
