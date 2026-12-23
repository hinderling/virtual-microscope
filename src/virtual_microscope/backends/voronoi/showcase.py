"""Showcase images for the voronoi backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add,
    snap_channel,
    tint_fluorescence,
    to_gray,
)

# Realistic epifluorescence display LUTs (DAPI cyan-blue, E-cadherin magenta)
_DAPI_CYAN = (40, 185, 255)
_ECAD_MAGENTA = (245, 45, 215)


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with rich charcoal-gray Zernike dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.5) - 16.0))
    hi = float(min(255.0, np.percentile(f, 99.6) + 12.0))
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    g = np.clip(np.power(t, 1.32) * 232.0 + 8.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the voronoi backend.

    1. Phase contrast of the living epithelium at 10x (neutral gray)
    2. Phase contrast at 20x with a dividing cell in the middle
    3. E-cadherin junctions (magenta on black), same field
    4. Dual-channel fluorescence composite (DAPI + E-cadherin), same field
    """
    from virtual_microscope.backends.voronoi import create_sim
    from virtual_microscope.backends.voronoi.tissue import ANAPHASE

    sim = create_sim(seed=seed)
    sheet = sim._tissue
    for _ in range(90):                                  # wait for chromatids that move apart
        clock = sheet.mit[sheet.live] - ANAPHASE
        if ((clock > 3.0) & (clock < 7.0)).any():
            break
        sim.step(1.0)
    img1 = _format_phase_contrast(snap_channel(sim, mode=0, exposure=50.0))

    star = sheet.live[np.argmin(np.abs(sheet.mit[sheet.live] - ANAPHASE - 5.0))]
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.camera_offset = sheet.position(np.array([star]))[0] - 256.0
    img2 = _format_phase_contrast(snap_channel(sim, mode=0, exposure=50.0))
    dna = tint_fluorescence(snap_channel(sim, mode=1, exposure=60.0), _DAPI_CYAN, phigh=99.7)
    img3 = tint_fluorescence(snap_channel(sim, mode=2, exposure=60.0), _ECAD_MAGENTA, phigh=99.7)
    return [img1, img2, img3, composite_add(dna, img3)]
