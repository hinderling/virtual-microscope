"""Showcase images for the colony_counter backend."""

from __future__ import annotations

import cv2
import numpy as np
from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the colony_counter backend.

    1. Whole-plate LB agar spread plate (warm amber agar + 3D domed E. coli colonies)
    2. Whole-plate blue-white lacZ (X-gal) screening plate
    3. Whole-plate GFP fluorescence plate (blue-LED GelDoc emission + bloom)
    4. 2x zoomed detail of blue-white screening colonies (3D glossy domes & teal cores)
    """
    from virtual_microscope.backends.colony_counter import create_sim

    # 1 — Whole-plate LB agar spread plate
    sim_lb = create_sim(
        n_colonies=110, plate_type="spread",
        colony_size_range=(4, 15), satellite_fraction=0.06, seed=seed,
    )
    img1 = gray_to_rgb(snap_channel(sim_lb, mode=0, exposure=50.0), stretch=False)

    # 2 — Whole-plate blue-white X-gal screening plate
    sim_bw = create_sim(
        n_colonies=110, plate_type="spread",
        colony_size_range=(4, 15), satellite_fraction=0.05,
        staining="blue-white", blue_fraction=0.38, seed=seed + 1,
    )
    img2 = gray_to_rgb(snap_channel(sim_bw, mode=0, exposure=50.0), stretch=False)

    # 3 — Whole-plate GFP fluorescence plate
    sim_gfp = create_sim(
        n_colonies=130, plate_type="spread",
        colony_size_range=(3.5, 14), satellite_fraction=0.05,
        staining="gfp", seed=seed + 2,
    )
    img3 = gray_to_rgb(snap_channel(sim_gfp, mode=2, exposure=50.0), stretch=False)

    # 4 — 2x Zoomed blue-white colony detail (crop center quarter -> upscale to 512)
    h, w = img2.shape[:2]
    crop4 = img2[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    img4 = cv2.resize(crop4, (512, 512), interpolation=cv2.INTER_LANCZOS4)

    del sim_lb, sim_bw, sim_gfp
    return [img1, img2, img3, img4]
