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

    The 20x field around the lead adult, in all channels:
      1. Nomarski DIC (pharynx, gut, embryos in the uterus, tracks in the lawn)
      2. myo-2::GFP pharynx and autofluorescent gut granules (green)
      3. myo-3::mCherry body-wall muscle (red)
      4. merge of the two fluorescence channels
    """
    from virtual_microscope.backends.celegans import create_sim

    sim = create_sim(seed=seed)
    sim.auto_step = False
    for _ in range(30):
        sim.step(0.1)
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

    img1 = apply_cmap(bf, "gray", stretch=False)
    img2 = _colorize_linear(gfp, (42, 248, 56))
    img3 = _colorize_linear(mch, (235, 58, 92))
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
