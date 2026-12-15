"""Showcase images for the reaction_diffusion backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel, to_gray


def _lut_egfp(gray: np.ndarray) -> np.ndarray:
    """Authentic eGFP / TagGFP2 fluorescence LUT preserving camera baseline
    floor and unclipped highlight roll-off (no destructive contrast stretch).
    """
    x = to_gray(gray).astype(np.float32) / 255.0
    r = (0.28 * np.power(x, 1.50) + 0.05 * x) * 255.0
    g = (0.96 * np.power(x, 0.94) + 0.04 * x) * 255.0
    b = (0.16 * np.power(x, 1.80) + 0.04 * x) * 255.0
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def _lut_mscarlet(gray: np.ndarray) -> np.ndarray:
    """Authentic mScarlet3 / Alexa568 fluorescence LUT preserving camera
    baseline floor and smooth luminous wave-crest roll-off.
    """
    x = to_gray(gray).astype(np.float32) / 255.0
    r = (0.98 * np.power(x, 0.93) + 0.02 * x) * 255.0
    g = (0.52 * np.power(x, 1.30) + 0.04 * x) * 255.0
    b = (0.16 * np.power(x, 1.95) + 0.02 * x) * 255.0
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the reaction_diffusion backend.

      1. Stripes preset (20x), both-species (mode 0): natural unclipped
         phase-contrast / transmitted-light micrograph of Turing labyrinth
         stripes on a supported lipid bilayer.
      2. Spirals preset (20x), activator-U (mode 1): TagGFP2 epifluorescence/TIRF
         micrograph of self-organizing spiral waves on a supported lipid bilayer.
      3. Waves preset (10x), inhibitor-V (mode 2): mScarlet3 epifluorescence/TIRF
         micrograph of traveling protein wave fronts with soft widefield bloom.
      4. Spirals preset (20x), inhibitor-V (mode 2): mScarlet3 epifluorescence/TIRF
         micrograph of luminous spiral wave crests with TIRF vignetting & specks.
    """
    from virtual_microscope.backends.reaction_diffusion import create_sim

    images = []

    # 1. Stripes preset at 20x, both-species (mode 0, natural grayscale)
    sim = create_sim(grid_size=512, preset="stripes", seed=seed)
    sim.current_objectiv = 20
    for _ in range(5):
        sim.step(dt=1.0)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    images.append(gray_to_rgb(bf, stretch=False))
    del sim

    # 2. Spirals preset at 20x, activator-U (mode 1, TagGFP2 / eGFP LUT)
    sim = create_sim(grid_size=512, preset="spirals", seed=seed)
    sim.current_objectiv = 20
    for _ in range(5):
        sim.step(dt=1.0)
    u = snap_channel(sim, mode=1, exposure=50.0)
    images.append(_lut_egfp(u))
    del sim

    # 3. Waves preset at 10x, inhibitor-V (mode 2, mScarlet3 LUT)
    sim = create_sim(grid_size=512, preset="waves", seed=seed)
    for _ in range(5):
        sim.step(dt=1.0)
    v = snap_channel(sim, mode=2, exposure=50.0)
    images.append(_lut_mscarlet(v))
    del sim

    # 4. Spirals preset at 20x, inhibitor-V (mode 2, mScarlet3 LUT)
    sim = create_sim(grid_size=512, preset="spirals", seed=seed + 1)
    sim.current_objectiv = 20
    for _ in range(5):
        sim.step(dt=1.0)
    v2 = snap_channel(sim, mode=2, exposure=50.0)
    images.append(_lut_mscarlet(v2))
    del sim

    return images
