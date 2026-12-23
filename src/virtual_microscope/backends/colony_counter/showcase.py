"""Showcase images for the colony_counter backend."""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the colony_counter backend.

    1. LB plate with single colonies after a day at 37 C
    2. Four-quadrant streak plate
    3. GFP colonies under blue light
    4. Close look at a blue-white screen: colonies that touch, satellites, lamp reflections
    """
    from virtual_microscope.backends.colony_counter import create_sim

    def photo(mode=0, **kw):
        sim = create_sim(dynamic=False, **kw)
        return gray_to_rgb(snap_channel(sim, mode=mode, exposure=50.0), stretch=False)

    lb = photo(n_colonies=130, satellite_fraction=0.06, seed=seed + 7)
    streak = photo(plate_type="streak", seed=seed + 3)
    gfp = photo(mode=2, n_colonies=130, staining="gfp", seed=seed + 2)
    screen = photo(n_colonies=130, staining="blue-white", blue_fraction=0.38, satellite_fraction=0.05, seed=seed + 1)
    close = cv2.resize(screen[60:316, 200:456], (512, 512), interpolation=cv2.INTER_LANCZOS4)
    return [lb, streak, gfp, close]
