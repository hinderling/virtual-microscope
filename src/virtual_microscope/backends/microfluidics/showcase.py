"""Showcase images for the microfluidics backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_max, snap_channel, tint_fluorescence,
)

# Realistic epifluorescence display LUTs (DAPI cyan-blue, fluorescein green)
_DAPI_CYAN = (35, 210, 255)
_FLUORESCEIN_GREEN = (25, 245, 55)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the microfluidics backend."""
    from virtual_microscope.backends.microfluidics import create_sim

    sim = create_sim(
        n_cells=45, channel_width=100, flow_speed=3.0,
        gradient=True, seed=seed, internal_scale=4,
    )
    # 20x objective frames the PDMS channel at ~40% of viewport height so
    # suspended cell granules, phase halos, chromatin texture, and dye
    # exclusion shadows are clearly resolvable at gallery scale.
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    dapi = snap_channel(sim, mode=1, exposure=60.0)
    img2 = tint_fluorescence(dapi, _DAPI_CYAN, plow=1.0, phigh=99.92, lo_cap=6.0)

    grad = snap_channel(sim, mode=2, exposure=60.0)
    img3 = tint_fluorescence(grad, _FLUORESCEIN_GREEN, plow=1.0, phigh=99.85, lo_cap=6.0)

    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
