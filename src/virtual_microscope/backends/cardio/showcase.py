"""Showcase images for the cardio backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add, gray_to_rgb, snap_channel, tint_fluorescence,
)

# Realistic epifluorescence LUT tints (R, G, B)
_GCAMP_GREEN = (18, 242, 72)
_CX43_ORANGE = (255, 118, 32)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the cardio backend.

    1. Phase-contrast monolayer (20x): swirling elongated iPSC-cardiomyocytes,
       oval/binucleate nuclei with nucleoli, perinuclear granules, myofibrils
    2. GCaMP6f full-dish calcium waves (10x): primary pacemaker wavefront +
       arrhythmic ectopic focus interference
    3. GCaMP6f systolic wavefront closeup (20x): cytoplasmic calcium fluorescence
       flowing across elongated cells with soft oval nuclear exclusion & bloom
    4. Composite GCaMP6f + Cx43/N-cadherin intercalated discs (20x)
    """
    from virtual_microscope.backends.cardio import create_sim

    sim = create_sim(grid_size=512, n_cells=300, seed=seed, internal_scale=4)
    sim.auto_step = False  # decouple imaging from simulation

    # 1 — Phase-contrast monolayer at 20x (authentic neutral gray balance)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    bf20 = snap_channel(sim, mode=0, exposure=50.0)
    img1 = gray_to_rgb(bf20, stretch=False)

    # Advance smoothly to mid-systolic propagation with ectopic focus interference
    for _ in range(30):
        sim.step(dt=0.1)

    # 2 — Full-dish GCaMP6f calcium wave + ectopic interference (10x)
    sim.current_objectiv = 10
    sim._dof = sim._dof_table.get(10, 6.0)
    gcamp_dish = snap_channel(sim, mode=1, exposure=55.0)
    img2 = tint_fluorescence(
        gcamp_dish, _GCAMP_GREEN, plow=0.3, phigh=99.85, lo_cap=None, min_span=0.0,
    )

    # 3 — 20x GCaMP6f systolic wavefront sweeping across elongated cardiomyocytes
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    gcamp20 = snap_channel(sim, mode=1, exposure=55.0)
    img3 = tint_fluorescence(
        gcamp20, _GCAMP_GREEN, plow=0.3, phigh=99.85, lo_cap=None, min_span=0.0,
    )

    # 4 — Composite GCaMP6f (green) + Cx43/N-cadherin cell junctions (orange)
    cx43_20 = snap_channel(sim, mode=2, exposure=60.0)
    cx43_rgb = tint_fluorescence(
        cx43_20, _CX43_ORANGE, plow=1.0, phigh=99.80, lo_cap=None, min_span=0.0,
    )
    img4 = composite_add(img3, cx43_rgb)

    return [img1, img2, img3, img4]
