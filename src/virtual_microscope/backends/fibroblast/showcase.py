"""Showcase images for the fibroblast backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add, gray_to_rgb, snap_channel,
)

# Realistic fluorescence LUT tints (R, G, B)
_DAPI_BLUE = (45, 165, 255)
_PHALLOIDIN_GREEN = (30, 238, 55)


def _tint_fluorescence(
    img: np.ndarray,
    color: tuple[int, int, int],
    plow: float = 0.5,
    phigh: float = 99.95,
) -> np.ndarray:
    """Map grayscale fluorescence to RGB without clipping small bright features."""
    f = img.astype(np.float32)
    lo = float(np.percentile(f, plow))
    hi = float(np.percentile(f, phigh))
    if hi <= lo + 1.0:
        norm = np.zeros_like(f)
    else:
        norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    out = np.empty((*img.shape[:2], 3), dtype=np.uint8)
    out[..., 0] = np.clip(norm * color[0], 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(norm * color[1], 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(norm * color[2], 0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the fibroblast backend.

    Uses 20x objective (256 µm FOV -> 2 px/µm) so subcellular detail — concave
    catenary margins, translucent lamellipodia, perinuclear granules, mottled
    DAPI chromatin with dark nucleoli, and curved stress fibers with focal
    adhesions — is crisply resolved.

    1. Phase contrast showing spread adherent fibroblast morphology
    2. DAPI nuclei (blue-cyan) with chromatin mottling and nucleoli
    3. Phalloidin F-actin (green) stress-fiber web and cortical arcs
    4. Composite DAPI + phalloidin merge
    """
    from virtual_microscope.backends.fibroblast import create_sim

    sim = create_sim(world_size=512, n_cells=15, seed=seed, internal_scale=4)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    # 1 — Phase contrast (preserve authentic neutral gray balance, no harsh clip)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = gray_to_rgb(bf, stretch=False)

    # 2 — DAPI nuclei (high-percentile stretch preserves chromatin & nucleolar voids)
    dapi = snap_channel(sim, mode=1, exposure=60.0)
    img2 = _tint_fluorescence(dapi, _DAPI_BLUE, plow=0.5, phigh=99.95)

    # 3 — Phalloidin F-actin stress fibers & cortical bundles
    actin = snap_channel(sim, mode=2, exposure=60.0)
    img3 = _tint_fluorescence(actin, _PHALLOIDIN_GREEN, plow=0.5, phigh=99.92)

    # 4 — Composite DAPI + phalloidin merge
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
