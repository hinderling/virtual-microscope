"""Showcase images for the calcium backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel


def _apply_gcamp_lut(img: np.ndarray) -> np.ndarray:
    """Photorealistic deep emerald GCaMP6f LUT (no pastel mint wash or auto-stretch)."""
    v = img.astype(np.float32) * (1.0 / 255.0)
    v2 = v * v
    v3 = v2 * v
    out = np.empty((*img.shape[:2], 3), dtype=np.uint8)
    out[..., 0] = np.clip((0.03 * v + 0.20 * v3) * 255.0, 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip((0.98 * v + 0.04 * v2) * 255.0, 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip((0.09 * v + 0.14 * v3) * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def _apply_fixed_lut(img: np.ndarray, rgb: tuple[float, float, float]) -> np.ndarray:
    """Map calibrated [0, 255] fluorescence grayscale to RGB without auto-stretching."""
    norm = img.astype(np.float32) * (1.0 / 255.0)
    out = np.empty((*img.shape[:2], 3), dtype=np.uint8)
    out[..., 0] = np.clip(norm * rgb[0], 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(norm * rgb[1], 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip(norm * rgb[2], 0.0, 255.0).astype(np.uint8)
    return out


# Photorealistic fluorescence LUT for mScarlet3/E-cadherin
_ECAD_SCARLET = (255.0, 108.0, 42.0)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the calcium backend.

    1. Phase-contrast — organic epithelial cobblestone monolayer
    2. GCaMP6f fluorescence (emerald green) — wave nucleation & early spread
    3. GCaMP6f fluorescence after stepping — bright propagating calcium wave
    4. E-cadherin fluorescence (orange-red) — organic cell-cell junctions
    """
    from virtual_microscope.backends.calcium import create_sim

    sim = create_sim(grid_size=512, n_cells=200, seed=seed, internal_scale=4)
    sim.auto_step = False  # decouple imaging from simulation

    # 1 — Phase-contrast epithelial monolayer (raw calibrated grayscale)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # 2 — GCaMP6f early propagating wave
    sim.step(dt=1.0)
    sim.step(dt=1.0)
    gcamp_early = snap_channel(sim, mode=1, exposure=55.0)
    img2 = _apply_gcamp_lut(gcamp_early)

    # 3 — GCaMP6f mid-wave propagation with bright crescent wavefront + refractory wake
    for _ in range(5):
        sim.step(dt=1.0)
    gcamp_wave = snap_channel(sim, mode=1, exposure=55.0)
    img3 = _apply_gcamp_lut(gcamp_wave)

    # 4 — E-cadherin adherens junctions (mScarlet3)
    ecad = snap_channel(sim, mode=2, exposure=55.0)
    img4 = _apply_fixed_lut(ecad, _ECAD_SCARLET)

    return [img1, img2, img3, img4]
