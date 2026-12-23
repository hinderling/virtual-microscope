"""Showcase images for the plate_reader backend: photographs of four finished plates."""

from __future__ import annotations

import numpy as np


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 photographs (512x512 RGB) of 96-well plates, one per assay chemistry.

    1. MTT viability: purple formazan, clear plate on a light pad
    2. ELISA: yellow TMB after the stop solution
    3. Bradford: brown dye that protein turns blue
    4. Kinase assay: green fluorescence in a black plate
    """
    from virtual_microscope.backends.plate_reader import create_sim

    images = []
    for i, assay in enumerate(("viability", "elisa", "bradford", "kinase")):
        sim = create_sim(assay_type=assay, seed=seed + i)
        images.append(sim.render_plate_image(noise_seed=seed + i))
    return images
