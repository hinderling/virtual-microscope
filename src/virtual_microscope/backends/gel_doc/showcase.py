"""Showcase images for the gel_doc backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the gel_doc backend.

    Native RGB raw-sensor gel documentation frames:
    1. Crisp monochrome UV/SYBR 10-lane agarose DNA gel (1 kb Plus ladder + digests/PCR)
    2. Monochrome UV/SYBR PCR & colony-screening agarose gel
    3. Chemiluminescent Western blot (apoptosis cleavage panel)
    4. White-light Coomassie Brilliant Blue SDS-PAGE protein gel (IPTG expression)
    """
    from virtual_microscope.backends.gel_doc import create_sim

    sim_dna = create_sim(
        n_lanes=10, gel_type="dna", experiment="dna_default", seed=seed + 1
    )
    img1 = gray_to_rgb(
        snap_channel(sim_dna, mode=0, exposure=52.0, intensity=1.0), stretch=False
    )

    sim_pcr = create_sim(
        n_lanes=8, gel_type="dna", experiment="cloning", seed=seed + 3
    )
    img2 = gray_to_rgb(
        snap_channel(sim_pcr, mode=0, exposure=52.0, intensity=1.0), stretch=False
    )

    sim_w = create_sim(
        n_lanes=8, gel_type="western", experiment="apoptosis", seed=seed
    )
    img3 = gray_to_rgb(
        snap_channel(sim_w, mode=0, exposure=55.0, intensity=1.0), stretch=False
    )

    sim_c = create_sim(
        n_lanes=8, gel_type="coomassie", experiment="expression", seed=seed + 2
    )
    img4 = gray_to_rgb(
        snap_channel(sim_c, mode=0, exposure=50.0, intensity=1.0), stretch=False
    )

    del sim_dna, sim_pcr, sim_w, sim_c
    return [img1, img2, img3, img4]
