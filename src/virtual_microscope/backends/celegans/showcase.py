"""Showcase images for the celegans backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_add, snap_channel,
)


def _colorize_linear(img: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
    """Linearly map a fluorescence grayscale sensor frame to RGB without
    stretching dark background noise into visible static."""
    f = img.astype(np.float32) / 255.0
    out = np.zeros((*img.shape[:2], 3), dtype=np.uint8)
    out[..., 0] = np.clip(f * rgb[0], 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(f * rgb[1], 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip(f * rgb[2], 0.0, 255.0).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the celegans backend.

    Uses 20x objective centered on the worm body to showcase authentic adult
    C. elegans anatomy across all three optical channels:
      1. Nomarski DIC (translucent 3D bas-relief, bilobed pharynx, embryos, gut)
      2. myo-2::GFP pharynx + subtle autofluorescent gut granules (green)
      3. myo-3::mCherry longitudinal diamond-cell body-wall muscle (crimson-red)
      4. Composite GFP + mCherry dual-channel epifluorescence merge
    """
    from virtual_microscope.backends.celegans import create_sim

    sim = create_sim(world_size=1024, worm_length=240.0, worm_width=20.0, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20  # 20x objective (256 world-px FOV -> 2x native resolution)
    sim._dof = sim._dof_table.get(20, 4.0)

    # Center the stage cleanly on the worm's body center of mass
    cx, cy = sim.get_body_center()
    sim.camera_offset = np.array([
        cx - sim.viewport_width / 2.0,
        cy - sim.viewport_height / 2.0,
    ], dtype=np.float64)

    bf = snap_channel(sim, mode=0, exposure=50.0)
    gfp = snap_channel(sim, mode=1, exposure=55.0)
    mch = snap_channel(sim, mode=2, exposure=55.0)

    # Raw linear grayscale for DIC preserves neutral-gray agar without amplifying grain
    img1 = apply_cmap(bf, "gray", stretch=False)
    # Realistic GFP emerald-green and mCherry crimson-magenta fluorescence LUTs
    img2 = _colorize_linear(gfp, (30, 255, 50))
    img3 = _colorize_linear(mch, (255, 35, 95))
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
