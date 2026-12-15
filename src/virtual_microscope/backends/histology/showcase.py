"""Showcase images for the histology backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the histology backend.

    Native Beer-Lambert H&E RGB across magnification and tumour grades:
      1. Normal glandular epithelium + fibrous stroma (grade 0, 10x)
      2. Normal glandular crypt detail — vesicular nuclei & goblet mucin (grade 0, 20x)
      3. Moderately differentiated adenocarcinoma (grade 2, 10x)
      4. Poorly differentiated / cribriform carcinoma (grade 3, 20x)
    """
    from virtual_microscope.backends.histology import create_sim

    # 1 — Normal glandular tissue (10x overview)
    sim = create_sim(tissue_type="glandular", seed=seed, grade=0, internal_scale=4)
    img1 = gray_to_rgb(snap_channel(sim, mode=0, exposure=50.0), stretch=False)

    # 2 — Normal glandular detail (20x magnification)
    sim.current_objectiv = 20
    img2 = gray_to_rgb(snap_channel(sim, mode=0, exposure=50.0), stretch=False)

    # 3 — Moderately differentiated adenocarcinoma (grade 2, 10x)
    sim2 = create_sim(tissue_type="glandular", seed=seed, grade=2, internal_scale=4)
    img3 = gray_to_rgb(snap_channel(sim2, mode=0, exposure=50.0), stretch=False)

    # 4 — High-grade / cribriform adenocarcinoma (grade 3, 20x)
    sim3 = create_sim(tissue_type="glandular", seed=seed + 10, grade=3, internal_scale=4)
    sim3.current_objectiv = 20
    img4 = gray_to_rgb(snap_channel(sim3, mode=0, exposure=50.0), stretch=False)

    del sim, sim2, sim3
    return [img1, img2, img3, img4]
