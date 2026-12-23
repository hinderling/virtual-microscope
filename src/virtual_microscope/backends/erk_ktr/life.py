"""Life cycle of the cells: when they divide and die, and what that does to their shape.

Time is compressed, a second of simulation stands for one or two minutes of a real culture,
so a division takes about half a minute and the first ones are seen right after opening.

* **Division** (``MITOSIS``, clock in seconds): chromatin condenses while the cell lets go of
  the glass, on one side first, and rounds up.  The chromosomes gather in a ragged metaphase plate,
  the chromatids are pulled apart, a furrow bites in, deeper from one side, and new membrane closes
  between two daughters of about half the volume, never quite equal.  They peel apart, respread
  at their own pace, their chromatin decondenses, and they grow back to full size.
* **Apoptosis** (``DYING``): the cell shrinks and blebs, its nucleus collapses and breaks into
  pieces, and the corpse comes off the glass and drifts out of focus.
* **ERK pulses.**  A dying cell makes its neighbours fire.  They relay the pulse to theirs, over
  two or three rows, until refractory cells or bare glass stop it (Gagliardi et al. 2021).
  Single cells also fire on their own now and then.

Everything here is a smooth function of a cell's clock: nothing may jump when a stage begins,
when a mother is replaced by her daughters, or when a corpse is finally removed.
"""
from __future__ import annotations

import numpy as np
from numba import njit, vectorize

INTERPHASE, MITOSIS, DYING = 0.0, 1.0, 2.0

DIVIDE_RATE = 1.0 / 750.0           # /s per cell in a well with room to grow
DEATH_RATE = 1.0 / 2100.0           # /s
CAPACITY = 1.30         # divisions cease at this multiple of the seeded cell number
GROWTH_TAU = 70.0       # s: daughters grow back to full size
BIRTH_SIZE = 0.63       # footprint of a round daughter relative to its round mother (half the volume)
ROUND_AREA = 0.30       # footprint of a round cell relative to the spread one (for a cell of mean flatness)
MEAN_SPREAD = 1.43      # mean of area0 / (pi base_r^2)

# clock of a division (s)
T_CONDENSE = (0.0, 7.0)
T_ALIGN = (6.0, 12.5)               # chromosomes gather in the metaphase plate
T_SEGREGATE = (18.5, 24.5)          # anaphase
T_FURROW = (19.5, 30.0)
T_SPLIT = 30.0
SEAM = 0.93             # how far the lobes are apart in the end (1: they only touch)
T_DECONDENSE = (1.0, 11.0)          # age of the daughters
BRIDGE_LIFE = 22.0                  # thin cytoplasmic bridge between the sisters

# clock of a death (s)
T_SHRINK = (0.0, 14.0)
T_BLEB = (2.0, 9.0)
T_PYKNOSIS = (4.0, 12.0)
T_FRAGMENT = (12.0, 20.0)           # nucleus breaks up
T_CRUMBLE = (16.0, 29.0)            # the cell contracts into a clump of apoptotic bodies ...
T_LIFT = (27.0, 50.0)               # ... which comes off the glass
T_GONE = 50.0

# endogenous ERK pulses
PULSE_RISE, PULSE_HOLD, PULSE_FALL = 3.5, 4.5, 11.0         # s
PULSE_RATE = 1.0 / 1100.0           # /s: spontaneous pulses of single cells
WAVE_ONSET = 2.0        # s after the start of apoptosis
WAVE_REACH = 60.0       # um: how far a pulse is passed on in one go ...
WAVE_DELAY = 1.6, 0.045 # s, s/um: ... and after what delay
WAVE_ROWS = 3
REFRACTORY = 30.0       # s

# columns of Population.form: size and shape that follow from the stage of life
(F_BASE, F_AREA, F_NUC, F_BODY, F_SOLID, F_ROUND, F_CLEAVE, F_SEP1, F_SEP2, F_LOBE1, F_LOBE2, F_SKEW, F_FILL) = range(13)
N_FORM = 13


def ease(x, lo=0.0, hi=1.0):
    """Smooth 0 -> 1 between ``lo`` and ``hi``, with zero slope at both ends."""
    u = np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def glide(x, lo, hi):
    """As :func:`ease`, but at a more even pace."""
    u = np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@njit(cache=True, nogil=True)
def _ease(x, span):
    u = min(max((x - span[0]) / (span[1] - span[0]), 0.0), 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


@vectorize(["f8(f8,f8,f8)"], cache=True)
def condensation(stage, clock, age):
    """0 (interphase chromatin) .. 1 (compact mitotic chromosomes)."""
    return _ease(clock, T_CONDENSE) if stage == MITOSIS else 1.0 - _ease(age, T_DECONDENSE)


@vectorize(["f8(f8,f8)"], cache=True)
def furrow(stage, clock):
    """Progress 0..1 of cytokinesis."""
    u = min(max((clock - T_FURROW[0]) / (T_FURROW[1] - T_FURROW[0]), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u) if stage == MITOSIS else 0.0


@vectorize(["f8(f8,f8)"], cache=True)
def segregation(stage, clock):
    """Progress 0..1 of the chromatids on their way to the poles."""
    return _ease(clock, T_SEGREGATE) if stage == MITOSIS else 0.0


@vectorize(["f8(f8,f8)"], cache=True)
def flatness(base_r, area0):
    """Spread area of a cell relative to that of a typical one of its size."""
    return area0 / (MEAN_SPREAD * np.pi * base_r * base_r)


@njit(cache=True, nogil=True)
def body_form(base_r, area0, growth, stage, clock, age, spread, lean, tilt, out):
    """Fill ``out`` (n, N_FORM) with the sizes that the mechanics and the renderer need.

    ``lean`` and ``tilt`` (-1..1) make every division a little asymmetric: one daughter gets more, and the
    furrow bites deeper from one side.
    """
    for i in range(len(base_r)):
        size = np.sqrt(growth[i])
        dying = stage[i] == DYING
        shrink = crumble = pyknosis = gone = 0.0
        if dying:
            shrink, crumble, pyknosis = _ease(clock[i], T_SHRINK), _ease(clock[i], T_CRUMBLE), _ease(clock[i], T_PYKNOSIS)
            gone = _ease(clock[i], (T_CRUMBLE[0] + 3.0, T_CRUMBLE[1] + 8.0))
        f = out[i]
        f[F_BASE] = base_r[i] * size
        f[F_AREA] = area0[i] * growth[i] * (1.0 - 0.42 * shrink) * (1.0 - 0.45 * crumble)
        # a very flat cell has not much more volume than the others, so it does not make a giant ball
        f[F_ROUND] = ball = np.sqrt(ROUND_AREA * f[F_AREA] / np.pi) * flatness(base_r[i], area0[i]) ** -0.25
        f[F_NUC] = min(size, 1.0) * (1.0 - 0.28 * condensation(stage[i], clock[i], age[i])) * (1.0 - 0.45 * pyknosis)
        s = min(max(spread[i], 0.0), 1.0)
        s = s * s * (3.0 - 2.0 * s)
        f[F_BODY] = 0.62 * f[F_BASE] * s + 0.98 * ball * (1.0 - s)
        f[F_SOLID] = 1.0 - gone
        # Cytokinesis: two spheres that keep the volume of the mother move apart until they meet in a short seam.
        # Both cut it at the same width, whatever their size; ``F_FILL`` rounds off the waist between them
        q = furrow(stage[i], clock[i])
        lobe = ball * (1.0 - (1.0 - np.sqrt(BIRTH_SIZE)) * q)
        odd = 0.07 * lean[i]
        f[F_LOBE1], f[F_LOBE2] = lobe * (1.0 + odd * q * q), lobe * (1.0 - odd * q * q)
        f[F_SEP1] = lobe * q * np.sqrt(SEAM * SEAM + 2.0 * odd + (odd * q) ** 2)
        f[F_SEP2] = lobe * q * np.sqrt(SEAM * SEAM - 2.0 * odd + (odd * q) ** 2)
        f[F_SKEW] = 0.65 * tilt[i] * lobe * 4.0 * (q * (1.0 - q)) ** 2
        f[F_FILL] = lobe * q * (2.2 * (1.0 - q) + 0.02)
        f[F_CLEAVE] = _ease(clock[i], (T_SEGREGATE[0], T_FURROW[0] + 1.0)) if stage[i] == MITOSIS else 0.0


def pulse_shape(since):
    """Time course of an endogenous ERK pulse, 0..1."""
    return ease(since, 0.0, PULSE_RISE) * (1.0 - ease(since, PULSE_HOLD, PULSE_HOLD + PULSE_FALL))
