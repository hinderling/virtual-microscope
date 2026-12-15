"""Showcase images for the flow_cytometry backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add,
    gray_to_rgb,
    snap_channel,
    to_gray,
)

# Realistic fluorophore emission pseudocolors: FITC (519 nm green), PE (578 nm orange-red)
_FITC_RGB = (35, 255, 65)
_PE_RGB = (255, 60, 22)


def _colorize_fl(img: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
    """Map calibrated dark-baseline fluorescence frame to RGB without noise stretch."""
    gray = to_gray(img).astype(np.float32)
    # Preserve authentic dark sCMOS noise floor while keeping full 0..255 dynamic range
    norm = np.clip((gray - 1.0) / 245.0, 0.0, 1.0)
    out = np.empty((*gray.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(norm * rgb[0], 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(norm * rgb[1], 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(norm * rgb[2], 0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the flow_cytometry backend.

    All four panels show the same co-registered batch of suspended leukocytes
    flowing through the microfluidic sheath-flow channel:
      1. Brightfield / phase-contrast
      2. FL1-FITC epifluorescence (CD3+ T lymphocytes)
      3. FL2-PE epifluorescence (CD14+ monocytes, CD8+ T cells)
      4. Dual-channel FITC + PE composite merge
    """
    from virtual_microscope.backends.flow_cytometry import create_sim

    # Co-registered multi-channel capture of the same hydrodynamically focused batch
    # (advance 2 priming batches so the showcase captures a representative mix of
    # lymphocytes, monocytes, granulocytes, eosinophils, doublets, and debris)
    n_events = 22
    sim_bf = create_sim(n_total=10000, events_per_snap=n_events, seed=seed)
    sim_fl1 = create_sim(n_total=10000, events_per_snap=n_events, seed=seed)
    sim_fl2 = create_sim(n_total=10000, events_per_snap=n_events, seed=seed)
    for s in (sim_bf, sim_fl1, sim_fl2):
        s._n_collected = 2 * n_events

    bf = snap_channel(sim_bf, mode=0, exposure=50.0)
    img1 = gray_to_rgb(bf, stretch=False)

    fl1 = snap_channel(sim_fl1, mode=1, exposure=75.0)
    img2 = _colorize_fl(fl1, _FITC_RGB)

    fl2 = snap_channel(sim_fl2, mode=2, exposure=75.0)
    img3 = _colorize_fl(fl2, _PE_RGB)

    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
