"""Showcase images for the organoid backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_max, snap_channel, tint_fluorescence,
)

# Realistic DAPI blue and E-cadherin Alexa488 green LUTs
_DAPI_BLUE = (45, 145, 255)
_ECAD_GREEN = (35, 235, 60)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of a budding 3D intestinal organoid."""
    from virtual_microscope.backends.organoid import create_sim

    sim = create_sim(
        outer_radius=104,
        wall_thickness=25,
        n_cells=480,
        n_buds=7,
        seed=seed,
        internal_scale=4,
        lumen_opacity=0.65,
    )

    # 1. Transmitted brightfield (preserve realistic Matrigel background tone)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # 2. DAPI nuclear cross-section
    dapi = snap_channel(sim, mode=1, exposure=55.0)
    img2 = tint_fluorescence(dapi, _DAPI_BLUE, plow=None, phigh=99.8, min_span=165.0)

    # 3. E-cadherin basolateral junctional staining
    ecad = snap_channel(sim, mode=2, exposure=55.0)
    img3 = tint_fluorescence(ecad, _ECAD_GREEN, plow=None, phigh=99.8, min_span=165.0)

    # 4. Composite merge (DAPI + E-cadherin)
    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
