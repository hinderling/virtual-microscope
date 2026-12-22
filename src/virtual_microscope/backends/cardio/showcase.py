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


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the cardio backend.

    1. Phase-contrast syncytium (20x): swirling elongated & branching
       iPSC-cardiomyocytes, crisp transverse Z-disc striations, oval/binucleate
       nuclei with dark nucleoli, and perinuclear mitochondrial granules.
    2. Systolic GCaMP6f Ca2+ wave + discrete Cx43 intercalated discs (20x):
       smooth propagating striated Ca2+ wavefront with oval nuclear exclusions
       and stepped pinpoint Cx43 plaques at longitudinal cell poles.
    3. SLM optical pacing capture (10x GCaMP6f): optogenetic illumination spot
       initiating a clean radial wave that captures an arrhythmic syncytium.
    4. High-mag systolic sarcomeric contraction under isoproterenol (40x
       phase-contrast): shortened Z-disc striations wrapping around nuclei.
    """
    from virtual_microscope.backends.cardio import create_sim

    sim = create_sim(grid_size=512, n_cells=300, seed=seed, internal_scale=4)
    sim.auto_step = False

    # Advance to mid-systolic wavefront crossing the central 20x viewport
    for _ in range(28):
        sim.step(dt=0.1)

    # 1 — Phase-contrast syncytium at 20x (native OpticalPathField -> Zernike phase)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    bf20 = snap_channel(sim, mode=0, exposure=50.0)
    img1 = gray_to_rgb(bf20, stretch=False)

    # 2 — Composite GCaMP6f systolic wave (green) + pinpoint Cx43 intercalated discs (orange)
    gcamp20 = snap_channel(sim, mode=1, exposure=55.0)
    gcamp20_rgb = tint_fluorescence(
        gcamp20, _GCAMP_GREEN, plow=0.3, phigh=99.85, lo_cap=None, min_span=0.0,
    )
    cx43_20 = snap_channel(sim, mode=2, exposure=60.0)
    cx43_rgb = tint_fluorescence(
        cx43_20, _CX43_ORANGE, plow=1.5, phigh=99.85, lo_cap=None, min_span=0.0,
    )
    img2 = composite_add(gcamp20_rgb, cx43_rgb)

    # 3 — SLM optical pacing capture across the dish (10x GCaMP6f)
    sim_slm = create_sim(
        grid_size=512, n_cells=300, arrhythmia_fraction=0.15, seed=seed, internal_scale=4
    )
    sim_slm.auto_step = False
    sim_slm.current_objectiv = 10
    sim_slm._dof = sim_slm._dof_table.get(10, 6.0)
    # Illuminate a focused ChR2 pacing spot near upper-right quadrant to capture wave
    yy, xx = np.ogrid[:512, :512]
    slm_spot = ((xx - 340) ** 2 + (yy - 180) ** 2) <= (38 ** 2)
    sim_slm._handle_mask(slm_spot)
    for _ in range(18):
        sim_slm.step(dt=0.1)
    gcamp_slm = snap_channel(sim_slm, mode=1, exposure=55.0)
    img3 = tint_fluorescence(
        gcamp_slm, _GCAMP_GREEN, plow=0.3, phigh=99.85, lo_cap=None, min_span=0.0,
    )

    # 4 — High-magnification 40x Phase-contrast systolic contraction under isoproterenol
    sim.apply_drug("isoproterenol", onset_rate=0.4)
    for _ in range(14):
        sim.step(dt=0.1)
    sim.current_objectiv = 40
    sim._dof = sim._dof_table.get(40, 2.0)
    bf40 = snap_channel(sim, mode=0, exposure=50.0)
    img4 = gray_to_rgb(bf40, stretch=False)

    return [img1, img2, img3, img4]
