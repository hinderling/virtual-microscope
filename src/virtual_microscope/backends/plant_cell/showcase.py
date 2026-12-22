"""Showcase images for the plant_cell backend (living green Elodea leaf tissue)."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_add, gray_to_rgb, snap_channel, to_gray,
)

# Authentic epifluorescence emission tints (R, G, B)
_DAPI_RGB = (88.0, 118.0, 255.0)
_CFW_RGB = (34.0, 218.0, 252.0)
_CHLORO_RGB = (255.0, 56.0, 68.0)


def _fluorescence_lut(
    img: np.ndarray,
    color: tuple[float, float, float],
    hi_pct: float = 99.75,
) -> np.ndarray:
    """Map dark-background fluorescence frame to realistic RGB without crushing sCMOS floor."""
    gray = to_gray(img).astype(np.float32)
    lo = float(np.percentile(gray, 0.5)) * 0.5
    hi = max(float(np.percentile(gray, hi_pct)), lo + 40.0)
    t = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    core = np.clip((t - 0.84) / 0.16, 0.0, 1.0) ** 1.6 * 34.0
    out = np.empty((*gray.shape, 3), dtype=np.float32)
    out[..., 0] = t * color[0] + core
    out[..., 1] = t * color[1] + core
    out[..., 2] = t * color[2] + core * 0.45
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _snap_bf_rgb(sim) -> np.ndarray:
    bf = snap_channel(sim, mode=0, exposure=50.0)
    return bf if bf.ndim == 3 else gray_to_rgb(bf, stretch=False)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Four 512x512 RGB views of a living Elodea leaf.

    1. Overview at 10x: cell files, streaming chloroplasts, second layer below
    2. Fluorescence merge: chlorophyll (red), cellulose walls (cyan), nuclei (blue)
    3. Close-up while the protoplasts pull away from the wall in salt water
    4. Later: rounded protoplasts on Hechtian strands
    """
    from virtual_microscope.backends.plant_cell import create_sim

    sim = create_sim(world_size=512, staining="elodea", seed=seed, internal_scale=4)

    img1 = _snap_bf_rgb(sim)

    dapi = snap_channel(sim, mode=1, exposure=55.0)
    cfw = snap_channel(sim, mode=2, exposure=55.0)
    chl = snap_channel(sim, mode=3, exposure=55.0)
    dapi_rgb = _fluorescence_lut(dapi, _DAPI_RGB, hi_pct=99.80)
    cfw_rgb = _fluorescence_lut(cfw, _CFW_RGB, hi_pct=99.75)
    chl_rgb = _fluorescence_lut(chl, _CHLORO_RGB, hi_pct=99.70)
    img2 = composite_add(composite_add(chl_rgb, cfw_rgb), dapi_rgb)

    # Panel 3: salt water, protoplasts still held at a few sites
    sim.state_devices["Perfusion"] = {"label": "Drug", "state": "4"}
    for _ in range(9):
        sim.step(dt=1.0)
    sim.current_objectiv = 20
    img3 = _snap_bf_rgb(sim)

    # Panel 4: the last sites have let go
    for _ in range(22):
        sim.step(dt=1.0)
    img4 = _snap_bf_rgb(sim)

    return [img1, img2, img3, img4]
