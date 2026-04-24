"""Showcase images for the bacteria backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, composite_max, snap_channel, GREEN,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the bacteria backend.

    1. Phase contrast — rod-shaped cells with halo
    2. GFP fluorescence (green) — glowing rods on dark background
    3. After 20 steps — colony has grown, cells dividing (phase contrast)
    4. Composite: phase contrast + GFP overlay
    """
    from virtual_microscope.backends.bacteria import create_sim

    sim = create_sim(n_cells=30, seed=seed, world_size=512, internal_scale=4)
    sim.auto_step = False  # decouple imaging from simulation
    # Use 40x objective for showcase frames: at default 10x, individual
    # bacteria render as ~3 viewport pixels — invisible at thumbnail
    # size in the gallery. 40x crops a 128 world-px FOV into the same
    # 512-px viewport, so each bacterium becomes ~12 viewport pixels and
    # is clearly resolvable. This is also closer to how labs actually
    # image E. coli (40x air or 100x oil immersion).
    sim.current_objectiv = 40
    sim._dof = sim._dof_table.get(40, 6.0)

    # 1 — Phase contrast
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray")

    # 2 — GFP fluorescence
    # Use a higher exposure than the original 20 ms: at exp=20 the brightest
    # cell pixel raw is ~18/255, so contrast_stretch in apply_color pins its
    # 99.5 percentile to noise (the cell-occupied area is <0.2% of the FOV).
    # exp=120 puts the brightest cells comfortably in the 100+/255 range
    # while autofluor bg stays around 5-8/255, so contrast_stretch maps
    # cells to bright green and noise stays dim.
    gfp = snap_channel(sim, mode=1, exposure=120.0)
    img2 = apply_color(gfp, GREEN)

    # 3 — After growth steps: larger colony
    for _ in range(20):
        sim.step(dt=1.0)
    bf_grown = snap_channel(sim, mode=0, exposure=50.0)
    img3 = apply_cmap(bf_grown, "gray")

    # 4 — Composite: brightfield + GFP overlay
    gfp_grown = snap_channel(sim, mode=1, exposure=120.0)
    gray_bg = apply_cmap(bf_grown, "gray")
    green_fg = apply_color(gfp_grown, GREEN)
    img4 = composite_max(gray_bg, green_fg)

    return [img1, img2, img3, img4]
