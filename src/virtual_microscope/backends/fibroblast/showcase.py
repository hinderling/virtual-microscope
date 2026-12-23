"""Showcase images for the fibroblast backend (40x Nomarski DIC + epifluorescence)."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add, gray_to_rgb, snap_channel, tint_fluorescence,
)

# Realistic fluorescence LUT tints (R, G, B)
_DAPI_BLUE = (45, 165, 255)
_PHALLOIDIN_GREEN = (30, 238, 55)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of live migrating fibroblasts.

    One field of view (256 um) in all channels:
      1. Nomarski DIC: flat lamellae, granular bodies, tails, a cell in mitosis if one is near
      2. DAPI (blue-cyan): chromatin, bright chromocentres, dark nucleoli
      3. Phalloidin (green): stress fibers, cortical bundles, branched network at the fronts
      4. Merge of DAPI and phalloidin
    """
    from virtual_microscope.backends.fibroblast import create_sim

    sim = create_sim(world_size=512, n_cells=20, seed=seed, internal_scale=4)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    # 1 — Crisp Nomarski DIC (preserve authentic neutral gray bas-relief balance)
    dic = snap_channel(sim, mode=0, exposure=50.0)
    img1 = gray_to_rgb(dic, stretch=False)

    # 2 — DAPI nuclei (high-percentile stretch preserves chromatin & nucleolar voids)
    dapi = snap_channel(sim, mode=1, exposure=60.0)
    img2 = tint_fluorescence(
        dapi, _DAPI_BLUE, plow=0.5, phigh=99.95, lo_cap=None, min_span=0.0,
    )

    # 3 — Phalloidin F-actin stress fibers & cortical bundles
    actin = snap_channel(sim, mode=2, exposure=60.0)
    img3 = tint_fluorescence(
        actin, _PHALLOIDIN_GREEN, plow=0.5, phigh=99.92, lo_cap=None, min_span=0.0,
    )

    # 4 — Composite DAPI + phalloidin merge
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
