"""Showcase images for the plant_cell backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_add, gray_to_rgb, snap_channel, to_gray,
)

# Authentic fluorescence emission tints (R, G, B)
_DAPI_RGB = (92.0, 108.0, 255.0)
_CFW_RGB = (34.0, 214.0, 250.0)


def _fluorescence_lut(img: np.ndarray, color: tuple[float, float, float],
                      hi_pct: float = 99.75) -> np.ndarray:
    """Map dark-background fluorescence frame to realistic RGB without crushing sCMOS floor."""
    gray = to_gray(img).astype(np.float32)
    # Preserve dark sCMOS noise floor while normalizing dynamic range cleanly
    lo = float(np.percentile(gray, 0.5)) * 0.5
    hi = max(float(np.percentile(gray, hi_pct)), lo + 40.0)
    t = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    # Gentle highlight desaturation on brightest peaks (real widefield fluorophore look)
    core = np.clip((t - 0.82) / 0.18, 0.0, 1.0) ** 1.6 * 36.0
    out = np.empty((*gray.shape, 3), dtype=np.float32)
    out[..., 0] = t * color[0] + core
    out[..., 1] = t * color[1] + core
    out[..., 2] = t * color[2] + core * 0.35
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the plant_cell backend."""
    from virtual_microscope.backends.plant_cell import create_sim

    sim = create_sim(world_size=512, staining="iodine", seed=seed, internal_scale=4)

    # Panel 1: Brightfield iodine (swap OpenCV BGR -> RGB)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    if bf.ndim == 3:
        bf = bf[..., ::-1].copy()
    img1 = gray_to_rgb(bf, stretch=False) if bf.ndim == 3 else apply_cmap(bf, "gray")

    # Panel 2: DAPI nuclei (blue-violet fluorescence)
    dapi = snap_channel(sim, mode=1, exposure=55.0)
    img2 = _fluorescence_lut(dapi, _DAPI_RGB)

    # Panel 3: Calcofluor-White cell walls (luminous cyan fluorescence)
    cfw = snap_channel(sim, mode=2, exposure=55.0)
    img3 = _fluorescence_lut(cfw, _CFW_RGB)

    # Panel 4: 2-channel epifluorescence merge (DAPI + Calcofluor-White)
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
