"""Life cycle of the cells: when they divide and die, and what that does to their shape.

Time is compressed, a second of simulation stands for one or two minutes of a real culture,
so a division takes about half a minute and the first ones are seen right after opening.

* **Division** (``MITOSIS``, clock in seconds): chromatin condenses while the cell lets go of
  the glass and rounds up, the chromosomes gather in a metaphase plate, the chromatids are pulled
  apart, the cell stretches, furrows and is replaced by two daughters of half the volume.  They
  respread, their chromatin decondenses, and they grow back to full size.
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

INTERPHASE, MITOSIS, DYING = 0.0, 1.0, 2.0

DIVIDE_RATE = 1.0 / 750.0           # /s per cell in a well with room to grow
DEATH_RATE = 1.0 / 2100.0           # /s
CAPACITY = 1.30         # divisions cease at this multiple of the seeded cell number
GROWTH_TAU = 70.0       # s: daughters grow back to full size
BIRTH_SIZE = 0.63       # footprint of a round daughter relative to its round mother (half the volume)
ROUND_AREA = 0.30       # footprint of a round cell relative to the spread one

# clock of a division (s)
T_CONDENSE = (0.0, 7.0)
T_ALIGN = (6.0, 12.5)               # chromosomes gather in the metaphase plate
T_SEGREGATE = (18.5, 24.5)          # anaphase
T_FURROW = (20.0, 27.0)
T_SPLIT = 27.5
T_DECONDENSE = (1.0, 11.0)          # age of the daughters
BRIDGE_LIFE = 22.0                  # thin cytoplasmic bridge between the sisters

# clock of a death (s)
T_SHRINK = (0.0, 14.0)
T_BLEB = (2.0, 9.0)
T_PYKNOSIS = (4.0, 12.0)
T_FRAGMENT = (12.0, 20.0)           # nucleus breaks up
T_CRUMBLE = (18.0, 27.0)            # so does the cell
T_LIFT = (24.0, 50.0)               # the remains come off the glass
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
(F_BASE, F_AREA, F_NUC, F_BODY, F_SOLID, F_SEP, F_LOBE, F_NECK, F_CLEAVE, F_ROUND) = range(10)
N_FORM = 10


def ease(x, lo=0.0, hi=1.0):
    """Smooth 0 -> 1 between ``lo`` and ``hi``, with zero slope at both ends."""
    u = np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def condensation(stage, clock, age):
    """0 (interphase chromatin) .. 1 (compact mitotic chromosomes)."""
    up = np.where(stage == MITOSIS, ease(clock, *T_CONDENSE), 0.0)
    down = np.where(stage == MITOSIS, 0.0, 1.0 - ease(age, *T_DECONDENSE))
    return np.maximum(up, down)


def furrow(stage, clock):
    """Progress 0..1 of cytokinesis."""
    return np.where(stage == MITOSIS, ease(clock, *T_FURROW), 0.0)


def segregation(stage, clock):
    """Progress 0..1 of the chromatids on their way to the poles."""
    return np.where(stage == MITOSIS, ease(clock, *T_SEGREGATE), 0.0)


def lift(stage, clock):
    """0 on the glass .. 1 out of sight."""
    return np.where(stage == DYING, ease(clock, *T_LIFT), 0.0)


def body_form(base_r, area0, growth, stage, clock, age, spread, out):
    """Fill ``out`` (n, N_FORM) with the sizes that the mechanics and the renderer need."""
    size = np.sqrt(growth)
    dying = stage == DYING
    shrink = np.where(dying, ease(clock, *T_SHRINK), 0.0)
    out[:, F_BASE] = base_r * size
    out[:, F_AREA] = area = area0 * growth * (1.0 - 0.42 * shrink)
    round_r = np.sqrt(ROUND_AREA * area / np.pi)
    cond = condensation(stage, clock, age)
    out[:, F_NUC] = np.minimum(size, 1.0) * (1.0 - 0.28 * cond) * (1.0 - 0.45 * np.where(dying, ease(clock, *T_PYKNOSIS), 0.0))
    q = furrow(stage, clock)
    s = np.clip(spread, 0.0, 1.0)
    s = s * s * (3.0 - 2.0 * s)
    out[:, F_BODY] = 0.62 * out[:, F_BASE] * s + 0.98 * round_r * (1.0 - s)
    out[:, F_SOLID] = 1.0 - np.where(dying, ease(clock, *T_CRUMBLE), 0.0)
    # dumbbell: two spheres that keep the volume of the mother and end up side by side
    lobe = round_r * (1.0 - (1.0 - np.sqrt(BIRTH_SIZE)) * q)
    out[:, F_LOBE] = lobe
    out[:, F_SEP] = 1.03 * lobe * q
    out[:, F_NECK] = 0.96 * round_r * (1.0 - q) + 0.7 * q
    out[:, F_CLEAVE] = np.where(stage == MITOSIS, ease(clock, T_SEGREGATE[0], T_FURROW[0] + 1.0), 0.0)
    out[:, F_ROUND] = round_r
    return out


def dumbbell(cos_phi, sep, lobe, neck):
    """Outline r(phi) of two overlapping circles at +-``sep`` joined by a neck of half width ``neck``."""
    c = np.abs(cos_phi)
    s = np.sqrt(np.maximum(1.0 - c * c, 1e-9))
    disc = lobe * lobe - sep * sep * s * s
    circle = np.where(disc > 0.0, sep * c + np.sqrt(np.maximum(disc, 0.0)), 0.0)
    strip = np.minimum(neck / s, np.hypot(sep, neck))
    return np.maximum(circle, strip)


def pulse_shape(since):
    """Time course of an endogenous ERK pulse, 0..1."""
    return ease(since, 0.0, PULSE_RISE) * (1.0 - ease(since, PULSE_HOLD, PULSE_HOLD + PULSE_FALL))
