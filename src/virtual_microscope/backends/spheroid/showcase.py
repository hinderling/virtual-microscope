"""Showcase images for the spheroid backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, snap_channel,
)


def _false_color_fluo(gray: np.ndarray, rgb: tuple[int, int, int], dark_floor: float = 0.0) -> np.ndarray:
    """Map monochrome fluorescence sensor readout to false-color RGB preserving sCMOS noise floor."""
    f = np.clip((gray.astype(np.float32) - dark_floor) / max(255.0 - dark_floor, 1.0), 0.0, 1.0)
    out = np.zeros((*gray.shape, 3), dtype=np.uint8)
    out[..., 0] = (f * rgb[0]).clip(0, 255).astype(np.uint8)
    out[..., 1] = (f * rgb[1]).clip(0, 255).astype(np.uint8)
    out[..., 2] = (f * rgb[2]).clip(0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the spheroid backend.

    1. Transmitted-light brightfield (equatorial optical section + necrotic core)
    2. Calcein-AM live-cell fluorescence (emerald green cobblestone shell)
    3. Propidium Iodide dead-cell fluorescence (crimson punctate necrotic core + apoptotic nuclei)
    4. 3D Volumetric Live/Dead view (translucent emerald outer shell around crimson necrotic core)
    """
    from virtual_microscope.backends.spheroid import create_sim

    sim = create_sim(radius=80, n_cells=2000, necrotic_fraction=0.45, seed=seed, internal_scale=4)
    # 20x objective frames the 3D multicellular spheroid cleanly across ~62% of the FOV
    sim.current_objectiv = 20
    sim._dof = sim._dof_table[20]

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    calcein = snap_channel(sim, mode=1, exposure=52.0)
    img2 = _false_color_fluo(calcein, (18, 245, 58))

    pi = snap_channel(sim, mode=2, exposure=52.0)
    img3 = _false_color_fluo(pi, (255, 24, 20))

    img4 = sim.render_3d_live_dead(yaw=28.0, pitch=18.0, degrees=True, exposure=52.0)

    return [img1, img2, img3, img4]
