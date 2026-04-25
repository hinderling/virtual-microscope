"""Showcase images for the stress_granule backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, composite_max, snap_channel, CYAN, GREEN,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the stress_granule backend.

    v3: drives the showcase through ``setup_stress_granule`` so the realism
    wrappers (heterogeneous foci, granular cytoplasm, viewport-scale FPN
    in ``_finalize_output``) are installed; reads the granule channel from
    the dynamic mode_id returned by ``enable_stress_granules`` (was 2,
    actually 3 — that's the membrane vs. SG mis-stain trap from
    viability v2). Activates SG formation explicitly so the panel shows
    foci, not a baseline GFP frame.
    """
    from virtual_microscope.backends.stress_granule import setup_stress_granule

    core, sim = setup_stress_granule(n_cells=30, seed=seed)
    sg_mode_id = sim._sg_mode_id

    # Trigger SG formation (Perfusion=Drug ≡ arsenite via auto-coupling).
    sim.set_stress_granule_active(True)
    for _ in range(40):  # ~enough to push >70% cells into the stressed state
        sim.step(dt=1.0)

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray")

    nuc = snap_channel(sim, mode=1, exposure=60.0)
    img2 = apply_color(nuc, CYAN)

    sg = snap_channel(sim, mode=sg_mode_id, exposure=60.0)
    img3 = apply_color(sg, GREEN)

    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
