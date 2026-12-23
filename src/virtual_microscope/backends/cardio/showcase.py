"""Showcase images for the cardio backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add,
    gray_to_rgb,
    snap_channel,
    tint_fluorescence,
)

# Realistic epifluorescence LUT tints (R, G, B)
_GCAMP_GREEN = (18, 242, 72)
_CX43_ORANGE = (255, 118, 32)


def _advance_to_systole(sim, level: float = 0.45, limit: int = 600):
    """Step in 10 ms frames until that fraction of the myocytes is in a transient."""
    for _ in range(limit):
        sim.step(0.01)
        if sim.get_active_fraction() > level:
            return
    return


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the cardio backend.

    1. Phase-contrast monolayer (20x): irregular iPSC-derived myocytes with
       myofibril bundles and Z-line striation, flat stromal cells between them,
       oval and binucleate nuclei, granules and debris.
    2. A calcium wave crossing the field (20x): GCaMP6f in green over the
       Cx43-mScarlet3 plaques that carry it from cell to cell.
    3. Optical pacing (10x GCaMP6f): a spot of blue light drives the cells it
       covers, and the wave they launch takes over the dish.
    4. Peak systole under isoproterenol (40x phase-contrast): a faster, stronger
       twitch with visibly shortened sarcomeres.
    """
    from virtual_microscope.backends.cardio import create_sim

    sim = create_sim(grid_size=512, n_cells=300, seed=seed, internal_scale=4)
    sim.auto_step = False
    _advance_to_systole(sim)

    # 1 — Phase contrast at 20x (interference of the diffracted and background waves)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    img1 = gray_to_rgb(snap_channel(sim, mode=0, exposure=50.0), stretch=False)

    # 2 — Calcium wave (green) with the gap-junction plaques (orange)
    gcamp20 = snap_channel(sim, mode=1, exposure=55.0)
    gcamp20_rgb = tint_fluorescence(
        gcamp20, _GCAMP_GREEN, plow=0.3, phigh=99.85, lo_cap=None, min_span=0.0,
    )
    cx43_20 = snap_channel(sim, mode=2, exposure=60.0)
    cx43_rgb = tint_fluorescence(
        cx43_20, _CX43_ORANGE, plow=1.5, phigh=99.85, lo_cap=None, min_span=0.0,
    )
    img2 = composite_add(gcamp20_rgb, cx43_rgb)

    # 3 — Optical pacing: a lit patch becomes the fastest source and captures the dish
    sim_slm = create_sim(
        grid_size=512, n_cells=300, arrhythmia_fraction=0.15, seed=seed, internal_scale=4
    )
    sim_slm.auto_step = False
    sim_slm.current_objectiv = 10
    sim_slm._dof = sim_slm._dof_table.get(10, 6.0)
    yy, xx = np.ogrid[:512, :512]
    sim_slm._handle_mask(((xx - 340) ** 2 + (yy - 180) ** 2) <= 38 ** 2)
    sim_slm.step(2.0)                       # let the paced wave take over
    _advance_to_systole(sim_slm, level=0.35)
    img3 = tint_fluorescence(
        snap_channel(sim_slm, mode=1, exposure=55.0),
        _GCAMP_GREEN, plow=0.3, phigh=99.85, lo_cap=None, min_span=0.0,
    )

    # 4 — Peak systole at 40x under isoproterenol
    sim.apply_drug("isoproterenol", onset_rate=0.4)
    sim.step(8.0)                           # until the drug has fully arrived
    sim.current_objectiv = 40
    sim._dof = sim._dof_table.get(40, 1.5)
    peak, img4 = -1.0, None
    for _ in range(80):                     # catch the frame with the strongest twitch
        sim.step(0.01)
        if sim.get_ground_truth()["max_displacement_um"] > peak:
            peak = sim.get_ground_truth()["max_displacement_um"]
            img4 = gray_to_rgb(snap_channel(sim, mode=0, exposure=50.0), stretch=False)

    return [img1, img2, img3, img4]
