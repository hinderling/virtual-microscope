"""Showcase images for the mito backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, composite_max, snap_channel, CYAN, GREEN,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the mito backend.

    Uses apply_color (no bg subtraction) to show MitoTracker fluorescence.
    1. Phase-contrast BF overview of spread mammalian cell
    2. MitoTracker (green) — branching mitochondrial reticulum
    3. DAPI nucleus (cyan) — chromatin-textured oval nucleus with nucleoli
    4. Composite MitoTracker + DAPI
    """
    from virtual_microscope.backends.mito import create_sim

    sim = create_sim(world_size=512, n_tubules=160, seed=seed, internal_scale=4)
    sim.auto_step = False  # decouple imaging from simulation

    bf = snap_channel(sim, mode=0, exposure=50.0)
    mito = snap_channel(sim, mode=2, exposure=55.0)
    dapi = snap_channel(sim, mode=1, exposure=55.0)

    img1 = apply_cmap(bf, "gray", stretch=False)
    img2 = apply_color(mito, GREEN)
    img3 = apply_color(dapi, CYAN)

    # 4 — Composite MitoTracker + DAPI (same timepoint, channels overlap)
    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
