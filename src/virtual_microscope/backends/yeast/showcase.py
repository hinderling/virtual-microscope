"""Showcase images for the yeast backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_max, snap_channel,
)


def _apply_lut(gray: np.ndarray, base_rgb: tuple[float, float, float],
               highlight_boost: float = 0.35) -> np.ndarray:
    """Map grayscale fluorescence (0..255) to a realistic microscope LUT.

    Bright saturated features (e.g. chitin bud-neck septa) subtly roll toward
    luminous white, matching real widefield fluorescence micrographs.
    """
    t = np.clip(gray.astype(np.float32) / 255.0, 0.0, 1.0)
    hi = np.clip((t - 0.68) / 0.32, 0.0, 1.0) ** 1.6 * highlight_boost
    out = np.empty((*gray.shape, 3), dtype=np.uint8)
    for c in range(3):
        val = t * base_rgb[c] + hi * (255.0 - base_rgb[c])
        out[..., c] = np.clip(val, 0.0, 255.0).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the yeast backend.

    Framed at 100x oil-immersion on budding S. cerevisiae microcolonies so
    ovoid mother cells, emerging/mature buds, internal vacuoles, bright
    Calcofluor-White bud-neck septum rings & bud scars, and cytoplasmic GFP
    vacuolar exclusion voids read unmistakably.
    """
    from virtual_microscope.backends.yeast import create_sim

    sim = create_sim(world_size=512, n_cells=200, seed=seed, internal_scale=4)
    # Pause auto_step across the multi-channel snap so all 3 channels are
    # pixel-registered on the exact same budding microcolonies.
    sim.auto_step = False
    sim.current_objectiv = 100

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    cfw = snap_channel(sim, mode=1, exposure=55.0)
    img2 = _apply_lut(cfw, (78.0, 180.0, 255.0), highlight_boost=0.80)

    gfp = snap_channel(sim, mode=2, exposure=55.0)
    img3 = _apply_lut(gfp, (28.0, 224.0, 70.0), highlight_boost=0.22)

    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
