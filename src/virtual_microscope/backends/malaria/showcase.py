"""Showcase images for the malaria backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    CYAN,
    MAGENTA,
    apply_color,
    composite_max,
    gray_to_rgb,
    snap_channel,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the malaria backend.

    1. 40x high-dry Giemsa thin-smear survey (edge-to-edge monolayer, ~10% parasitemia)
    2. 100x oil-immersion P. falciparum ring-stage field (signet rings, double
       chromatin dots, appliqué rim forms, multi-infected RBC, platelets, neutrophil)
    3. 100x oil-immersion mixed mature stages (rings, pigmented trophozoites,
       schizont merozoite rosettes, and crescent gametocytes with Laveran's bib)
    4. 100x auxiliary training-aid composite (chromatin-aid in magenta +
       RBC-overlay in cyan aligned to panel 3)
    """
    from virtual_microscope.backends.malaria.sim import MalariaSmearSim

    # 1 — 40x high-dry Giemsa diagnostic survey field (edge-to-edge monolayer)
    sim1 = MalariaSmearSim(
        world_size=512,
        n_rbc=5000,
        n_wbc=12,
        parasitemia=0.10,
        multi_infection_rate=0.14,
        applique_rate=0.35,
        seed=seed + 42,
    )
    sim1.current_objectiv = 40
    sim1.camera_offset = np.array([0.0, 0.0])
    img1 = gray_to_rgb(snap_channel(sim1, mode=0, exposure=50.0), stretch=False)

    # 2 — 100x oil-immersion P. falciparum ring-stage diagnostic field
    sim2 = MalariaSmearSim(
        world_size=512,
        n_rbc=5000,
        n_wbc=10,
        parasitemia=0.16,
        stage_distribution={
            "ring": 0.94,
            "trophozoite": 0.03,
            "schizont": 0.015,
            "gametocyte": 0.015,
        },
        multi_infection_rate=0.20,
        applique_rate=0.35,
        seed=seed + 11,
    )
    sim2.current_objectiv = 100
    # Center near a segmented neutrophil in the interior of the smear
    best_off = np.array([0.0, 0.0])
    for i_w in range(sim2.n_wbc):
        if sim2._wbc_types[i_w] == "neutrophil":
            wx, wy = float(sim2._wbc_x[i_w]), float(sim2._wbc_y[i_w])
            if 64.0 < wx < 448.0 and 64.0 < wy < 448.0:
                best_off = np.array([wx - 256.0 - 12.0, wy - 256.0 + 4.0])
                break
    sim2.camera_offset = best_off
    img2 = gray_to_rgb(snap_channel(sim2, mode=0, exposure=50.0), stretch=False)

    # 3 — 100x oil-immersion mixed mature Plasmodium stages
    sim3 = MalariaSmearSim(
        world_size=512,
        n_rbc=5000,
        n_wbc=10,
        parasitemia=0.18,
        stage_distribution={
            "ring": 0.32,
            "trophozoite": 0.28,
            "schizont": 0.22,
            "gametocyte": 0.18,
        },
        multi_infection_rate=0.15,
        applique_rate=0.30,
        seed=seed + 23,
    )
    sim3.current_objectiv = 100
    sim3.camera_offset = np.array([15.0, -10.0])
    img3 = gray_to_rgb(snap_channel(sim3, mode=0, exposure=50.0), stretch=False)

    # 4 — 100x auxiliary training-aid composite (chromatin-aid + RBC-overlay)
    nuc = snap_channel(sim3, mode=1, exposure=50.0)
    mem = snap_channel(sim3, mode=2, exposure=50.0)
    img4 = composite_max(
        apply_color(nuc, MAGENTA),
        apply_color(mem, CYAN),
    )

    del sim1, sim2, sim3
    return [img1, img2, img3, img4]
