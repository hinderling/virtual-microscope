"""Expression and hybridisation: every fluorescent point of the specimen.

One mRNA carries a few dozen short oligos. How many of them bind differs from
molecule to molecule, so single-RNA brightness scatters around one mean - and
only around one, which is how a student knows that a spot is a single molecule.
Active genes hold many nascent transcripts at once and show up as the few
nuclear dots that are clearly brighter than everything else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .culture import INTERPHASE, Z_GLASS, Culture

RED, GREEN = 0, 1
MRNA, NASCENT, SPECK = 0, 1, 2


@dataclass
class Spots:
    """Point emitters of one colour. ``amp`` is in units of one average mRNA."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    amp: np.ndarray
    cell: np.ndarray       # owner, -1 = background
    kind: np.ndarray       # MRNA | NASCENT | SPECK
    grip: np.ndarray       # how firmly the probes hold on during a wash

    def of(self, cell: int, *kinds: int) -> np.ndarray:
        return np.flatnonzero((self.cell == cell) & np.isin(self.kind, kinds))


@dataclass
class CellCounts:
    """Ground truth of one cell."""

    copies: int
    active: list[int]           # transcription sites that are on, per colour
    mrna: list[int]             # single molecules, per colour


class Hybridisation:
    """Draws transcripts for a :class:`Culture` and keeps them as point lists."""

    def __init__(self, culture: Culture, seed: int, locus_copies: int,
                 amplified_fraction: float, deleted_fraction: float,
                 amplified_range: tuple[int, int]):
        self.culture = culture
        self.locus_copies = int(locus_copies)
        self.rng = np.random.default_rng(int(seed) + 90017)
        self._bins: list[list[tuple]] = [[], []]
        self.cells: list[CellCounts] = []
        self._draw_copies(amplified_fraction, deleted_fraction, amplified_range)
        for i, c in enumerate(culture.cells):
            self._express(i, c)
        self._specks()
        self.spots = [self._pack(b) for b in self._bins]
        self.granules = self._granules()

    def _draw_copies(self, amplified: float, deleted: float, span) -> None:
        rng = self.rng
        lo, hi = int(span[0]), max(int(span[0]), int(span[1]))
        # stratified draw: a small dish still shows the requested mixture
        n = len(self.culture.cells)
        u = (rng.permutation(n) + rng.random(n)) / max(n, 1)
        for c, v in zip(self.culture.cells, u):
            if v < amplified:
                c.copies = int(rng.integers(lo, hi + 1))
            elif v < amplified + deleted:
                c.copies = 0 if rng.random() < 0.3 else max(0, self.locus_copies - 1)
            else:
                c.copies = self.locus_copies
        # the cell under the objective at start-up is one of the amplified ones
        cells = self.culture.cells
        first, top = cells[self.culture.framed], max(cells, key=lambda c: c.copies * (not c.mitotic))
        first.copies, top.copies = top.copies, first.copies

    # ── per cell ─────────────────────────────────────────────────────────

    def _express(self, i: int, c) -> None:
        rng = self.rng
        n_ref = self.locus_copies
        # red: bursts make cells wildly different, extra copies push the mean up
        burst = rng.gamma(1.5 * max(c.copies, 1), 1.0) / 1.5
        n_red = 0 if c.copies == 0 else int(min(rng.poisson(30.0 * burst), 520))
        # green: housekeeping transcripts keep a constant concentration
        n_green = int(rng.poisson(0.021 * c.area * np.exp(rng.normal(0, 0.18))))
        if c.mitotic:
            n_green = int(rng.poisson(75))
        active = []
        for ch, (copies, n) in enumerate(((c.copies, n_red), (n_ref, n_green))):
            on = 0
            if c.nucleus.phase == INTERPHASE:       # chromatin is silent in mitosis
                on = int(rng.binomial(copies, 0.78 if ch == RED else 0.62))
            active.append(on)
            self._place(ch, i, c, n, on)
        self.cells.append(CellCounts(c.copies, active, [n_red, n_green]))

    def _place(self, ch: int, i: int, c, n: int, on: int) -> None:
        rng, cul = self.rng, self.culture
        nuclear = int(rng.binomial(n, 0.10)) if c.nucleus.phase == INTERPHASE else 0
        x, y, z = cul.cytoplasmic_points(c, n - nuclear, rng)
        # some messages travel or rest together (polysomes, P-bodies)
        m = n - nuclear
        if m > 25:
            hubs = rng.integers(0, m, max(1, m // 45))
            follow = np.flatnonzero(rng.random(m) < 0.07)
            h = hubs[rng.integers(0, len(hubs), len(follow))]
            x[follow] = x[h] + rng.normal(0, 0.55, len(follow))
            y[follow] = y[h] + rng.normal(0, 0.55, len(follow))
            z[follow] = np.maximum(z[h] + rng.normal(0, 0.25, len(follow)), Z_GLASS + 0.05)
        nx, ny, nz = cul.nuclear_points(c.nucleus, nuclear, rng, 0.95)
        amp = np.clip(rng.normal(1.0, 0.23, n), 0.35, 1.9)
        self._add(ch, np.r_[x, nx], np.r_[y, ny], np.r_[z, nz], amp, i, MRNA)
        if on:
            sx, sy, sz = cul.nuclear_points(c.nucleus, on, rng, 0.78, sep=2.6)
            size = np.clip(rng.lognormal(1.55, 0.45, on), 2.2, 14.0)
            k = 6            # a gene body is ~0.3 µm long: not quite a point
            for a, b, d, s in zip(sx, sy, sz, size):
                share = rng.dirichlet(np.full(k, 2.0)) * s
                self._add(ch, a + rng.normal(0, 0.11, k), b + rng.normal(0, 0.11, k),
                          d + rng.normal(0, 0.12, k), share, i, NASCENT)

    def _add(self, ch, x, y, z, amp, cell, kind) -> None:
        n = len(x)
        self._bins[ch].append((x, y, z, amp, np.full(n, cell), np.full(n, kind),
                               np.exp(self.rng.normal(0, 0.30, n))))

    def _pack(self, bins) -> Spots:
        c = self.culture
        a = [np.concatenate(v) for v in zip(*bins)]
        return Spots(a[0] % c.w, a[1] % c.h, a[2], a[3], a[4].astype(int), a[5].astype(int), a[6])

    # ── false positives ──────────────────────────────────────────────────

    def _specks(self) -> None:
        """Probe stuck to glass and debris: mostly dim, a few bright clumps."""
        rng, c = self.rng, self.culture
        scale = c.w * c.h / 512.0 ** 2
        for ch in (RED, GREEN):
            n = int(rng.poisson(150 * scale))
            self._add(ch, rng.uniform(0, c.w, n), rng.uniform(0, c.h, n), Z_GLASS + rng.uniform(0, 0.2, n),
                      np.clip(rng.lognormal(-0.95, 0.5, n), 0.1, 1.6), -1, SPECK)
        for _ in range(int(rng.poisson(7 * scale))):       # precipitate, all colours
            x, y, r = rng.uniform(0, c.w), rng.uniform(0, c.h), rng.uniform(0.2, 0.9)
            k = int(rng.integers(4, 16))
            q = rng.normal(0, r, (k, 3))
            for ch in (RED, GREEN):
                self._add(ch, x + q[:, 0], y + q[:, 1], Z_GLASS + np.abs(q[:, 2]) + 0.1,
                          rng.lognormal(0.3, 0.6, k) * (1.0 if ch == RED else 0.7), -1, SPECK)

    def _granules(self) -> np.ndarray:
        """Lipofuscin / lysosomes: (x, y, z, red, green, dapi, membrane).

        Perinuclear, irregular, slightly larger than a molecule and visible
        in every filter set. Old cells carry many, young ones hardly any.
        """
        rng, out = self.rng, []
        for c in self.culture.cells:
            if c.mitotic:
                continue
            nu = c.nucleus
            n = int(min(rng.lognormal(1.9, 0.95), 55))
            side = rng.uniform(0, 2 * np.pi)
            for _ in range(n):
                t = rng.normal(side, 0.85)
                d = float(nu.radius(t - nu.angle)) + 0.8 + rng.gamma(1.6, 2.0)
                x, y = nu.x + d * np.cos(t), nu.y + d * np.sin(t)
                ix = int((x - c.x0) * self.culture.ppu / 2)
                iy = int((y - c.y0) * self.culture.ppu / 2)
                if not (0 <= iy < c.cyt.shape[0] and 0 <= ix < c.cyt.shape[1]) or c.cyt[iy, ix] < 0.5:
                    continue
                z = Z_GLASS + rng.uniform(0.2, 0.9) * c.cyt[iy, ix]
                k = int(rng.integers(2, 7))
                b = float(rng.lognormal(-0.35, 0.55)) / np.sqrt(k)
                r = rng.uniform(0.10, 0.28)
                for _ in range(k):
                    out.append((x + rng.normal(0, r), y + rng.normal(0, r), z + rng.normal(0, r),
                                0.55 * b, 1.0 * b, 0.35 * b, 0.6 * b))
        a = np.array(out, float).reshape(-1, 7)
        a[:, 0] %= self.culture.w
        a[:, 1] %= self.culture.h
        return a
