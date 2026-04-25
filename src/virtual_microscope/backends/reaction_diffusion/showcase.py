"""Showcase images for the reaction_diffusion backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, snap_channel, GREEN, ORANGE,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the reaction_diffusion backend.

    v3 showcase: instead of four BF frames at four presets (which masked
    the v3 fluorescence-ceiling and asymmetric-spiral fixes), surface one
    frame per channel + the new spirals preset:

      1. Waves preset, BF (transmitted-light view of V-fronts).
      2. Spots preset, activator-U fluorescence (TagGFP2 false-colour).
      3. Stripes preset, inhibitor-V fluorescence (mScarlet3 false-colour).
      4. Spirals preset, inhibitor-V fluorescence (Pearson 1993 ε-zone with
         half-disc seeded asymmetric IC, the v3 fix).
    """
    from virtual_microscope.backends.reaction_diffusion import create_sim

    images = []

    # 1. Waves preset, BF
    sim = create_sim(grid_size=512, preset="waves", seed=seed)
    for _ in range(5):
        sim.step(dt=1.0)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    images.append(apply_cmap(bf, "gray"))
    del sim

    # 2. Spots preset, activator-U (TagGFP2 / GREEN)
    sim = create_sim(grid_size=512, preset="spots", seed=seed)
    for _ in range(5):
        sim.step(dt=1.0)
    u = snap_channel(sim, mode=1, exposure=50.0)
    images.append(apply_color(u, GREEN))
    del sim

    # 3. Stripes preset, inhibitor-V (mScarlet3 / ORANGE)
    sim = create_sim(grid_size=512, preset="stripes", seed=seed)
    for _ in range(5):
        sim.step(dt=1.0)
    v = snap_channel(sim, mode=2, exposure=50.0)
    images.append(apply_color(v, ORANGE))
    del sim

    # 4. Spirals preset, inhibitor-V (showcases the v3 asymmetric-IC fix)
    sim = create_sim(grid_size=512, preset="spirals", seed=seed)
    for _ in range(5):
        sim.step(dt=1.0)
    v = snap_channel(sim, mode=2, exposure=50.0)
    images.append(apply_color(v, ORANGE))
    del sim

    return images
