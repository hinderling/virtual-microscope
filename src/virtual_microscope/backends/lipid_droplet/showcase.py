"""Showcase images for the lipid_droplet backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap,
    composite_add,
    contrast_stretch,
    snap_channel,
    to_gray,
)


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with rich charcoal-gray Zernike dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.5) - 16.0))
    hi = float(min(255.0, np.percentile(f, 99.6) + 12.0))
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    g = np.clip(np.power(t, 1.26) * 232.0 + 8.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _bodipy_false_color(img: np.ndarray) -> np.ndarray:
    """Map single-channel BODIPY 493/503 sensor frame to realistic emerald-lime LUT.

    Preserves 3D spherical dome highlights without clipping cores into flat yellow discs:
    dim cytoplasm maps to deep forest emerald while bright 3D droplet cores glow
    luminous lime-emerald, matching real BODIPY 493/503 hepatocyte micrographs.
    """
    gray = contrast_stretch(to_gray(img), plow=0.2, phigh=99.95)
    t = gray.astype(np.float32) / 255.0
    r = np.clip((t ** 1.75) * 0.48 * 255.0, 0.0, 255.0)
    g = np.clip((t ** 0.90) * 1.00 * 255.0, 0.0, 255.0)
    b = np.clip((t ** 1.95) * 0.24 * 255.0, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _dapi_false_color(img: np.ndarray) -> np.ndarray:
    """Map DAPI sensor frame to realistic epifluorescence cobalt-blue LUT."""
    gray = contrast_stretch(to_gray(img), plow=0.2, phigh=99.9)
    t = gray.astype(np.float32) / 255.0
    r = np.clip((t ** 1.65) * 0.24 * 255.0, 0.0, 255.0)
    g = np.clip((t ** 1.15) * 0.56 * 255.0, 0.0, 255.0)
    b = np.clip((t ** 0.92) * 1.00 * 255.0, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the lipid_droplet backend.

    1. Phase-contrast showing hepatocyte monolayer + subtle refractile droplets
    2. BODIPY 493/503 lipid droplets (3D spherical green/chartreuse fluorescence)
    3. DAPI nuclei (cobalt-blue epifluorescence with chromatin & nucleoli)
    4. Composite BODIPY 493/503 + DAPI merge (strict nuclear exclusion)
    """
    from virtual_microscope.backends.lipid_droplet import create_sim

    sim = create_sim(n_cells=25, seed=seed, steatotic_fraction=0.45)
    sim.enable_lipid_droplets(
        normal_n_range=(1, 5),
        steatotic_n_range=(18, 42),
        steatotic_fraction=0.45,
        radius_range=(3.0, 8.0),
        intensity_mean=155.0,
        intensity_std=42.0,
        macrovesicular_fraction=0.15,
    )

    # 1 — Phase-contrast showing hepatocyte monolayer & refractile droplets
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = _format_phase_contrast(bf)

    # 2 — BODIPY 493/503 neutral lipid droplets (mode 3)
    ld = snap_channel(sim, mode=3, exposure=50.0)
    img2 = _bodipy_false_color(ld)

    # 3 — DAPI nuclei (mode 1)
    nuc = snap_channel(sim, mode=1, exposure=50.0)
    img3 = _dapi_false_color(nuc)

    # 4 — Composite BODIPY 493/503 + DAPI
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
