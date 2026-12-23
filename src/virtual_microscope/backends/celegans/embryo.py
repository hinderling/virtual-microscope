"""Embryos: from the one-cell stage in the uterus to the wriggling pretzel that hatches.

An embryo is described only by its *age* (0 = fertilised, 1 = hatching).  The
cleavage pattern is simulated once per lineage template - cells divide in
near-synchronous rounds, push each other apart and are held by the eggshell -
and stored densely in time; the renderer interpolates.  Every daughter starts
exactly where its mother was, so nothing pops when a cell divides.

Development is compressed from ~14 h to a few minutes so that a student sees
cleavages, elongation, twitching and hatching in one sitting.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numba import njit

MAX_CELLS = 72
N_TIMES = 240
AGE_LAID = 0.26         # eggs are laid around the start of gastrulation
AGE_CELLS_END = 0.60    # the ball of cells has become a folded worm
AGE_BODY = 0.52         # ... which starts to show here (comma stage)
N_TEMPLATES = 4


@njit(cache=True)
def _relax(pos, rad, n, n_iter):
    """Cells repel, and the shell (unit-free ellipsoid 1 x .6 x .6) contains them."""
    for _ in range(n_iter):
        for i in range(n):
            for j in range(i):
                d0 = 0.0
                for c in range(3):
                    d0 += (pos[i, c] - pos[j, c]) ** 2
                d = math.sqrt(d0) + 1e-6
                want = 0.93 * (rad[i] + rad[j])
                if d < want:
                    p = 0.10 * (want - d) / d
                    for c in range(3):
                        q = (pos[i, c] - pos[j, c]) * p
                        pos[i, c] += q
                        pos[j, c] -= q
            ex = max(0.05, 1.0 - 0.86 * rad[i])
            ey = max(0.03, 0.6 - 0.86 * rad[i])
            s = math.sqrt((pos[i, 0] / ex) ** 2 + (pos[i, 1] ** 2 + pos[i, 2] ** 2) / (ey * ey))
            if s > 1.0:
                f = 1.0 + (1.0 / s - 1.0) * 0.35
                for c in range(3):
                    pos[i, c] *= f


@functools.lru_cache(maxsize=None)
def lineage(template: int) -> tuple[np.ndarray, np.ndarray]:
    """Cells over developmental age.

    Returns ``cells`` (N_TIMES, MAX_CELLS, 5) = x, y, z, radius, nucleus (0..1),
    in units of the egg's half length, and ``count`` (N_TIMES,).  Slot order is
    stable: a daughter takes a new slot, its sister keeps the mother's.
    """
    rng = np.random.default_rng(7100 + template)
    pos = np.zeros((MAX_CELLS, 3))
    rad = np.zeros(MAX_CELLS)
    vol = np.zeros(MAX_CELLS)
    vol[0] = 0.36
    due = np.full(MAX_CELLS, 9.0)
    due[0] = 0.045
    born = np.full(MAX_CELLS, -1.0)
    gen = np.zeros(MAX_CELLS, int)
    n = 1
    cells = np.zeros((N_TIMES, MAX_CELLS, 5), np.float32)
    count = np.zeros(N_TIMES, np.int64)
    pos[0] = (0.12, 0.0, 0.0)
    ages = np.linspace(0.0, AGE_CELLS_END + 0.02, N_TIMES)
    for k, t in enumerate(ages):
        for i in range(n):
            if t >= due[i] and n < MAX_CELLS:
                g = gen[i]
                # AB/P1 is unequal and along the long axis; later rounds alternate
                frac = 0.57 if g == 0 else rng.uniform(0.44, 0.56)
                if g == 0:
                    ax = np.array([1.0, 0.0, 0.0])
                elif g == 1:
                    ax = np.array([0.35, 0.9, 0.2]) if i == 0 else np.array([1.0, 0.1, 0.1])
                else:
                    ax = rng.normal(size=3)
                ax = ax / np.linalg.norm(ax)
                vol[n] = vol[i] * (1 - frac)
                vol[i] *= frac
                pos[n] = pos[i] - 0.012 * ax
                pos[i] = pos[i] + 0.012 * ax
                gen[i] = gen[n] = g + 1
                born[i] = born[n] = t
                for c in (i, n):
                    due[c] = t + (0.030 + 0.012 * g) * rng.uniform(0.8, 1.25)
                if g == 1 and i != 0:        # P1 divides a little after AB
                    due[n] += 0.01
                n += 1
        rad[:n] = 0.62 * np.cbrt(vol[:n] / (4.0 / 3.0 * np.pi * 0.36)) * 1.45
        _relax(pos, rad, n, 7)
        for i in range(n):
            # nuclei fade before division and reform after it
            a = 1.0 if born[i] < 0 else min(1.0, (t - born[i]) / 0.012)
            b = min(1.0, max(0.0, (due[i] - t) / 0.010))
            cells[k, i] = (*pos[i], rad[i], min(a, b))
        count[k] = n
    # a slot not yet used sits on its future mother with zero size: no pop at birth
    for i in range(1, n):
        first = int(np.argmax(cells[:, i, 3] > 0))
        cells[:first, i, :3] = cells[first, i, :3]
    return cells, count


@functools.lru_cache(maxsize=1)
def all_lineages() -> tuple[np.ndarray, np.ndarray]:
    parts = [lineage(k) for k in range(N_TEMPLATES)]
    return np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])


def _noise(t: float, seed: float, rate: float) -> float:
    return sum(
        math.sin(2 * math.pi * rate * (0.6 + 0.4 * k) * t + seed * (1.3 + k)) for k in range(3)
    ) / 2.2


def folded_body(age: float, t: float, seed: float, a: float, b: float, n: int):
    """Midline of the folded embryo inside its shell, in egg coordinates.

    From the comma stage the body gets longer and thinner and folds back on
    itself (two-fold, three-fold); from the two-fold stage muscles work and the
    embryo rolls and twitches.  Returns ``(xy, z, radius)``, nose first.
    """
    f = min(1.0, max(0.0, (age - AGE_BODY) / 0.24))
    f = f * f * (3 - 2 * f)
    passes = 0.95 + 2.25 * f
    active = min(1.0, max(0.0, (age - 0.66) / 0.06))
    rad = b * (0.52 - 0.155 * f)
    ax, by = (a - rad) * 0.93, max(0.2, b - rad) * 0.95
    roll = 0.5 * seed + 1.5 * active * _noise(t, seed, 0.045)
    slide = 0.075 * active * _noise(t, seed + 3.0, 0.11) + 0.012 * active * _noise(t, seed + 5.0, 0.8)
    s = np.linspace(0.0, 1.0, 6 * n)
    ph = np.pi * passes * (s + slide * (1 - 0.4 * s))
    x = ax * np.cos(ph) * (1.0 - 0.10 * np.sin(3 * s + seed))
    y0 = (2.0 * s - 1.0) * (0.35 + 0.35 * f) + 0.20 * np.sin(ph * 1.0 + 0.4)
    z0 = 0.55 * np.sin(2.1 * np.pi * s + seed) * f
    y = by * (y0 * math.cos(roll) + z0 * math.sin(roll))
    z = by * (-y0 * math.sin(roll) + z0 * math.cos(roll))
    # stay inside the shell
    q = np.sqrt((x / ax) ** 2 + (y / by) ** 2)
    k = np.where(q > 1.0, 1.0 / q, 1.0)
    x, y = x * k, y * k
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    u = np.linspace(0.0, arc[-1], n)
    xy = np.column_stack([np.interp(u, arc, x), np.interp(u, arc, y)])
    return xy, np.interp(u, arc, z), rad
