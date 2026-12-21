"""Showcase images for the wound_healing backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add,
    snap_channel,
    tint_fluorescence,
    to_gray,
)

# Realistic epifluorescence display LUTs (matching voronoi showcase)
_DAPI_CYAN = (40, 185, 255)
_ECAD_MAGENTA = (245, 45, 215)


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with rich balanced Zernike mid-gray dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.4) - 16.0))
    hi = float(min(255.0, np.percentile(f, 99.6) + 14.0))
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    g = np.clip(np.power(t, 1.26) * 232.0 + 8.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of wound_healing.

    1. Phase-contrast at t=0 — fresh epithelial scratch wound with organic
       scalloped margins, bare tissue-culture plastic with faint pipette
       micro-scratches, bright Becke halo, and sparse refractile debris.
    2. DAPI nuclear fluorescence at t=0 — crisp glowing chromatin-textured
       nuclei flanking the dark cell-free wound gap.
    3. Phase-contrast after migration — advancing leader-cell fronts and
       ruffled lamellipodia organically narrowing the wound gap.
    4. DAPI + E-cadherin fluorescence merge after migration — advancing
       cobblestone epithelial sheets closing the dark gap.
    """
    from virtual_microscope.backends.wound_healing import create_sim

    sim = create_sim(
        n_cells=160,
        seed=seed,
        wound_width=145,
        migration_speed=3.0,
        internal_scale=4,
    )

    # Pre-equilibrate confluent monolayer, then cut an organic scratch wound
    for _ in range(5):
        sim.step(dt=1.0)
    sim.create_wound(
        shape="rectangle",
        center=(256, 256),
        size=(145, 512),
        jagged=0.5,
    )

    # 1 — Phase-contrast fresh wound (t = 0)
    bf0 = snap_channel(sim, mode=0, exposure=55.0)
    img1 = _format_phase_contrast(bf0)

    # 2 — DAPI nuclear fluorescence (t = 0)
    nuc0 = snap_channel(sim, mode=1, exposure=100.0)
    img2 = tint_fluorescence(nuc0, _DAPI_CYAN, phigh=99.7, lo_cap=9.0)

    # 3 — Step forward to show collective sheet migration & leader fronts
    for _ in range(26):
        sim.step(dt=1.0)
    bf_mig = snap_channel(sim, mode=0, exposure=55.0)
    img3 = _format_phase_contrast(bf_mig)

    # 4 — DAPI + E-cadherin fluorescence composite after migration
    nuc_mig = snap_channel(sim, mode=1, exposure=100.0)
    mem_mig = snap_channel(sim, mode=2, exposure=100.0)
    nuc_rgb = tint_fluorescence(nuc_mig, _DAPI_CYAN, phigh=99.7, lo_cap=9.0)
    mem_rgb = tint_fluorescence(mem_mig, _ECAD_MAGENTA, phigh=99.7, lo_cap=9.0)
    img4 = composite_add(nuc_rgb, mem_rgb)

    return [img1, img2, img3, img4]
