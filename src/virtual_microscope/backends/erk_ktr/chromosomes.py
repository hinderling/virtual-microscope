"""Condensed chromosomes: threads in prophase, a ragged plate, two unequal sets that are pulled apart.

Every chromosome is a pair of sister chromatids with two arms each.  Where they are follows from the time
since the start of mitosis alone, on the same clock for the mother and for her daughters, so the
pictures of the figure before and after the division are the same.
"""
from __future__ import annotations

import numpy as np

from virtual_microscope.backends.erk_ktr import life
from virtual_microscope.backends.erk_ktr.life import ease, glide
from virtual_microscope.backends.erk_ktr.textures import wander

N_CHROM = 23
HALF_WIDTH = 0.50           # um
T_COMPACT = (24.0, 32.0)    # the sets contract into dense, curved bodies
COLUMNS = 14


def draw_set(seed: int) -> np.ndarray:
    """(N_CHROM, COLUMNS) constants of the chromosomes of one cell, and of its two sets of chromatids."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 4711])
    n = N_CHROM
    c = np.empty((n, COLUMNS))
    c[:, 0] = rng.permutation(np.linspace(-1.0, 1.0, n) + rng.uniform(-0.10, 0.10, n))      # place in the plate
    a, d = rng.uniform(0.0, 2.0 * np.pi, n), 0.88 * np.sqrt(rng.random(n))
    c[:, 1], c[:, 2] = d * np.cos(a), d * np.sin(a)                                         # place in the nucleus
    c[:, 3] = rng.uniform(0.0, 2.0 * np.pi, n)                                              # direction of the arms
    c[:, 4] = np.clip(np.exp(rng.normal(np.log(1.30), 0.36, n)), 0.7, 2.3)                  # their lengths (um)
    c[:, 5] = c[:, 4] * rng.uniform(0.3, 1.0, n)
    c[:, 6] = rng.uniform(0.4, 1.3, n)                                                      # angle between them
    c[:, 7] = rng.uniform(0.0, 1.0, n)                                                      # when it reaches the plate
    c[:, 8], c[:, 9] = rng.normal(0.0, 1.0, (2, n))                                         # stragglers of either set
    # the two sets: how curved, how long; the plate: how bent
    c[:, 10], c[:, 11] = rng.normal(0.15, 0.10, 2)[:, None] * np.ones(n)
    c[:, 12] = rng.uniform(-0.12, 0.12)
    c[:, 13] = rng.uniform(-0.09, 0.09)
    return c


def arms(consts, keys, side, tau, t, size, gaps, nuc_r, nuc_turn, loose):
    """Arms of the chromatids of ``m`` cells, relative to the middle of the figure, in the frame of the spindle.

    ``side``: 0 for a mother (both sets), +-1 for a daughter (her set only, relative to its own middle).
    ``size`` (m, 2) and ``gaps`` (m, 2): sizes of the two halves of the cell, and how far the sets have moved.
    ``nuc_turn``: angle of the nucleus to the spindle; ``loose`` 0..1: how far they have decondensed.
    Returns the segments (m, k, 4), their half widths (m, k), and which of them belong to the cell.
    """
    m = len(consts)
    c = consts.transpose(2, 0, 1)                       # (column, cell, chromosome)
    tau = np.asarray(tau, float)[:, None]
    start, end = life.T_ALIGN
    there = glide(tau, start + 2.4 * c[7], end - 2.4 + 2.4 * c[7])
    apart = life.ease(tau, *life.T_SEGREGATE)
    dense = glide(tau, *T_COMPACT)
    k = keys[:, None] + 7919 * np.arange(1, N_CHROM + 1)
    sway = 0.028 * wander(k, t, 1.9) + 0.020 * wander(k + 77, t, 5.0)
    seat = c[0]
    ca, sa = np.cos(nuc_turn)[:, None], np.sin(nuc_turn)[:, None]
    hx, hy = nuc_r[:, None] * c[1], nuc_r[:, None] * c[2]
    hx, hy = hx * ca - hy * sa, hx * sa + hy * ca
    own, wide, mine = [], [], []
    turn = c[3] + 0.35 * wander(k + 191, t, 6.0)
    for n, sign in enumerate((1.0, -1.0)):
        r = size[:, n, None]
        odd = 1.0 + sign * c[13]
        span = r * (0.56 - 0.07 * apart - 0.05 * dense) * odd
        bend = r * (c[12] * (seat * seat - 0.35) + 0.035 * np.sin(2.6 * seat + 40.0 * c[13]))
        x = r * (sway * (1.0 - 0.6 * apart) + 0.02 * sign) + bend * (1.0 - apart)
        x = x + sign * apart * r * (c[10 + n] * (seat * seat - 0.35) + 0.045 * c[8 + n] * (1.0 - 0.5 * dense))
        x = hx + (x - hx) * there
        y = hy + (seat * span - hy) * there
        x = x + sign * np.where(side == 0, gaps[:, n], 0.0)[:, None]
        x, y = x * (1.0 + 0.45 * loose[:, None]), y * (1.0 + 0.10 * loose[:, None])
        for arm, open_ in ((c[4], 0.5 * c[6]), (c[5], -0.5 * c[6])):
            # anywhere in the nucleus and in the plate; when pulled, they trail behind
            dx = np.cos(turn + open_) * (1.0 - apart) - sign * np.cos(1.5 * open_ + 0.25 * seat) * apart
            dy = np.sin(turn + open_) * (1.0 - apart) + (np.sin(1.5 * open_) + 0.25 * seat) * apart
            ln = arm * (1.0 - 0.50 * dense) * (r / 11.0)
            own.append(np.stack([x, y, x + ln * dx, y + ln * dy], -1))
            wide.append(np.broadcast_to(HALF_WIDTH * (1.0 + 0.65 * dense) * (r / 11.0), (m, N_CHROM)))
            mine.append(np.broadcast_to(((side == 0) | (side == sign))[:, None], (m, N_CHROM)))
    return np.concatenate(own, 1), np.concatenate(wide, 1), np.concatenate(mine, 1)


def visibility(cond):
    """How much of the chromatin is drawn as chromosomes instead of as a nucleus."""
    return ease(cond, 0.25, 0.85)
