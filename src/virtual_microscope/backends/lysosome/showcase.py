"""Showcase images for the lysosome backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_add, snap_channel,
)


def _lut_lysotracker(gray: np.ndarray) -> np.ndarray:
    """Realistic LysoTracker Deep Red / Magenta epifluorescence LUT.

    Deep black background -> rich crimson-magenta midtones -> luminous
    hot-magenta/pale-pink saturated perinuclear cluster cores.
    """
    x = np.clip(gray.astype(np.float32) / 255.0, 0.0, 1.0)
    # Gentle fluorescence display curve preserving dark background & bright core bloom
    r = np.clip(x * 1.15, 0.0, 1.0)
    g = np.clip((x - 0.52) / 0.48, 0.0, 1.0) ** 1.65 * 0.85
    b = np.clip(x * 0.86 + np.clip(x - 0.65, 0.0, 1.0) * 0.45, 0.0, 1.0)
    return np.stack([r * 255.0, g * 255.0, b * 255.0], axis=-1).clip(0, 255).astype(np.uint8)


def _lut_dapi(gray: np.ndarray) -> np.ndarray:
    """Realistic DAPI royal-blue epifluorescence LUT."""
    x = np.clip(gray.astype(np.float32) / 255.0, 0.0, 1.0)
    r = np.clip(x * 0.16 + np.clip(x - 0.72, 0.0, 1.0) * 0.40, 0.0, 1.0)
    g = np.clip(x * 0.56 + np.clip(x - 0.65, 0.0, 1.0) * 0.25, 0.0, 1.0)
    b = np.clip(x * 1.12, 0.0, 1.0)
    return np.stack([r * 255.0, g * 255.0, b * 255.0], axis=-1).clip(0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the lysosome backend.

    1. Phase-contrast epithelial monolayer (BF)
    2. LysoTracker Deep Red / Magenta — juxtanuclear clusters + peripheral puncta
    3. DAPI nuclei (blue) with chromatin & nucleoli texture
    4. Merged LysoTracker + DAPI epifluorescence composite
    """
    from virtual_microscope.backends.lysosome import create_sim

    sim = create_sim(n_cells=20, seed=seed)
    sim.enable_lysosomes(
        n_min=8, n_max=20, radius_min=1.2, radius_max=2.5,
        intensity_mean=205.0, intensity_std=35.0, diffusion_rate=0.3,
    )
    # Advance several steps to show live Brownian/trafficking motion
    for _ in range(10):
        sim.step(dt=1.0)

    # 1 — Phase-contrast brightfield
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray")

    # 2 — LysoTracker Deep Red / Magenta (mode 3)
    lyso = snap_channel(sim, mode=3, exposure=55.0)
    img2 = _lut_lysotracker(lyso)

    # 3 — DAPI nuclei (mode 1)
    nuc = snap_channel(sim, mode=1, exposure=55.0)
    img3 = _lut_dapi(nuc)

    # 4 — Composite LysoTracker + DAPI (additive fluorescence merge)
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
