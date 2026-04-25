"""Showcase images for the stress_granule backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, apply_fluorescence, composite_max,
    snap_channel, CYAN, GREEN,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the stress_granule backend.

    v3: drives the showcase through ``setup_stress_granule`` so the realism
    wrappers (heterogeneous foci, granular cytoplasm, viewport-scale FPN
    in ``_finalize_output``) are installed; reads the granule channel from
    the dynamic mode_id returned by ``enable_stress_granules`` (was 2,
    actually 3 — that's the membrane vs. SG mis-stain trap from
    viability v2). Activates SG formation explicitly so panels 3-4 show
    foci, not a baseline GFP frame. Panels 3 and 4 are 100×: at 20×
    foci are sub-pixel on the 256×256 thumbnail and disappear regardless
    of the contrast-stretch policy.
    """
    from virtual_microscope.backends.stress_granule import setup_stress_granule

    core, sim = setup_stress_granule(n_cells=30, seed=seed)
    sg_mode_id = sim._sg_mode_id

    # Trigger SG formation by setting Perfusion=Drug (state 4). The
    # auto-coupling in _sync_perfusion_drug_state() reads this on each
    # step() and sets _sg_stress_active=True. Calling
    # set_stress_granule_active() directly is overwritten on the next
    # step, so the device state is the right entry point.
    core.setState("Perfusion", 4)
    for _ in range(40):  # ~enough to push >70% cells into the stressed state
        sim.step(dt=1.0)

    # Panel 1-2 at 20× (overview — many cells with nuclei).
    sim.current_objectiv = "20x"
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray")

    nuc = snap_channel(sim, mode=1, exposure=60.0)
    img2 = apply_color(nuc, CYAN)

    # Panel 3-4 at 100× — center on the cell with the most foci so the
    # G3BP1 puncta read clearly. At 20× a single focus is ~3-5 px on the
    # 256×256 thumbnail (below visual threshold); at 100× the same focus
    # is 30-50 px and clearly visible against the granular cytoplasm.
    counts = [len(c) for c in sim._sg_cells]
    if any(counts):
        hot = int(np.argmax(counts))
        hcx = float(sim.centers[hot][0])
        hcy = float(sim.centers[hot][1])
        # setXYPosition is offset from world centre (256, 256).
        core.setXYPosition(hcx - 256, hcy - 256)
    core.setState("Objective", 3)  # 100×

    sg100 = snap_channel(sim, mode=sg_mode_id, exposure=80.0)
    img3 = apply_color(sg100, GREEN)

    nuc100 = snap_channel(sim, mode=1, exposure=80.0)
    nuc100_rgb = apply_color(nuc100, CYAN)
    img4 = composite_max(nuc100_rgb, img3)

    return [img1, img2, img3, img4]
