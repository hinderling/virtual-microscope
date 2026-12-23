"""Everything in the dish that is not a living cell: grit, remains of dead cells, lint, floaters.

A well seeded a day ago is never clean.  The objects are drawn per 256 um square from a generator
seeded with the position of the square, so a well of any size has them and they are where they were
when the stage comes back.  What lies on the plastic is fixed to the sample; what floats above it
wanders (a fixed function of time) and is out of focus according to its height.
"""
from __future__ import annotations

import numpy as np

from virtual_microscope.backends.erk_ktr.cells import well_sdf
from virtual_microscope.backends.erk_ktr.textures import jiggle, wander

SQUARE = 256.0                  # um
BLUR_PER_UM = 0.13              # um of blur per um of defocus


class Culture:
    """Debris and floaters as lists of soft blobs."""

    def __init__(self, seed: int, wells: np.ndarray, half: float, corner: float):
        self.seed, self.wells, self.half, self.corner = int(seed), np.asarray(wells, float), float(half), float(corner)
        self._squares: dict = {}

    def _in_well(self, xy: np.ndarray, margin: float) -> np.ndarray:
        ok = np.zeros(len(xy), dtype=bool)
        for w in self.wells:
            ok |= np.array([well_sdf(x - w[0], y - w[1], self.half, self.corner)[0] < -margin for x, y in xy], dtype=bool)
        return ok

    def _square(self, ix: int, iy: int):
        """(settled, floating) blobs of one square.

        settled: x, y, sigma (um), optical path (rad), glow; floating: key, x, y, height (um), sigma, path, lens, glow.
        """
        known = self._squares.get((ix, iy))
        if known is not None:
            return known
        rng = np.random.default_rng([self.seed + 900, ix + 5000, iy + 5000])
        corner = np.array([ix, iy]) * SQUARE
        blobs = []

        def add(xy, sigma, path, glow):
            n = len(xy)
            blobs.append(np.column_stack([xy, np.broadcast_to(sigma, n), np.broadcast_to(path, n), np.broadcast_to(glow, n)]))

        n = rng.poisson(7)                                          # fine grit, dark or refractile
        size = 0.20 + rng.gamma(1.5, 0.13, n)
        add(corner + rng.uniform(0, SQUARE, (n, 2)), size, np.where(rng.random(n) < 0.7, 1.0, -0.7) * rng.uniform(0.25, 1.0, n),
            np.where(rng.random(n) < 0.25, rng.uniform(4, 16, n), 0.0))
        for _ in range(rng.poisson(0.45)):                          # crumbled remains of a dead cell
            m, c = int(rng.integers(5, 22)), corner + rng.uniform(0, SQUARE, 2)
            spread = rng.uniform(1.5, 4.5) * np.array([1.0, rng.uniform(0.4, 1.0)])
            a = rng.uniform(0, np.pi)
            xy = rng.normal(0.0, 1.0, (m, 2)) * spread
            xy = np.column_stack([xy[:, 0] * np.cos(a) - xy[:, 1] * np.sin(a), xy[:, 0] * np.sin(a) + xy[:, 1] * np.cos(a)])
            add(c + xy, rng.gamma(2.2, 0.22, m) + 0.2, rng.uniform(0.15, 0.75, m), rng.uniform(2, 13) * rng.uniform(0.3, 1.0, m))
        if rng.random() < 0.05:                                     # lint
            m, step = int(rng.integers(90, 240)), 0.4
            u = np.linspace(0.0, 1.0, m)
            smooth = lambda k: np.interp(u, np.linspace(0, 1, k), rng.standard_normal(k))
            # a limp thread with bends and kinks, twisted, and only partly in the focal plane
            a = rng.uniform(0, 2 * np.pi) + 0.95 * smooth(5) + 0.32 * smooth(16) + 0.10 * smooth(50)
            xy = corner + rng.uniform(0, SQUARE, 2) + np.cumsum(np.column_stack([np.cos(a), np.sin(a)]), axis=0) * step
            width = rng.uniform(0.35, 0.6) * (1.0 + 0.22 * smooth(int(m * step / 5.0) + 2))
            sigma = np.hypot(np.maximum(width, 0.25), BLUR_PER_UM * np.abs(9.0 * smooth(4)))
            add(xy, sigma, 0.17 * np.square(width / sigma) * (1.0 + 0.35 * smooth(30)) * np.minimum(1.0, 12.0 * np.minimum(u, 1.0 - u)), 2.0)
        settled = np.concatenate(blobs)
        settled = settled[self._in_well(settled[:, :2], 2.0)]

        many, few = rng.poisson(1.3), int(rng.random() < 0.30)      # small particles, whole dead cells
        rows = []
        for big in [0] * many + [1] * few:
            z = rng.uniform(6.0, 34.0) if not big else rng.uniform(10.0, 48.0)
            rows.append([rng.integers(1 << 28), *(corner + rng.uniform(0, SQUARE, 2)), z,
                         rng.uniform(2.8, 4.6) if big else 0.4 + rng.gamma(1.6, 0.35), rng.uniform(0.3, 0.8),
                         rng.uniform(0.25, 0.6) if big else rng.uniform(0.0, 0.25), rng.uniform(10, 30) if big else rng.uniform(0, 14)])
        floating = np.array(rows).reshape(-1, 8)
        floating = floating[self._in_well(floating[:, 1:3], 45.0)]
        if len(self._squares) > 4000:
            self._squares.clear()
        self._squares[ix, iy] = settled, floating
        return settled, floating

    def blobs(self, origin, scale: float, shape: tuple[int, int], t: float, focus: float = 0.0):
        """Visible blobs: positions (um), sigma (um), path (rad), lens and glow amplitudes."""
        lo = np.floor((np.asarray(origin) - 60.0) / SQUARE).astype(int)
        hi = np.floor((np.asarray(origin) + np.array(shape[::-1]) / scale + 60.0) / SQUARE).astype(int)
        settled, floating = zip(*[self._square(ix, iy) for iy in range(lo[1], hi[1] + 1) for ix in range(lo[0], hi[0] + 1)])
        s, f = np.concatenate(settled), np.concatenate(floating)
        key = f[:, 0].astype(np.int64)
        # carried by convection in the medium, tumbling a little
        xy = f[:, 1:3] + 1.5 * jiggle(key, t) + np.column_stack([
            13.0 * wander(key + 5, t, 38.0), 13.0 * wander(key + 6, t, 38.0)])
        z = np.maximum(f[:, 3] + 3.5 * wander(key + 7, t, 30.0), 2.0)
        blur = BLUR_PER_UM * np.abs(z - focus)
        sigma = np.hypot(f[:, 4], blur)
        dim = np.square(f[:, 4] / sigma)                            # light is conserved when it spreads
        zero = np.zeros(len(s))
        return (np.concatenate([s[:, :2], xy]), np.concatenate([s[:, 2], sigma]),
                np.concatenate([s[:, 3], f[:, 5] * dim]), np.concatenate([zero, f[:, 6] * dim]),
                np.concatenate([s[:, 4], f[:, 7] * dim]))
