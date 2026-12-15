"""Showcase images for the microfluidics backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_max, snap_channel, to_gray,
)

# Realistic epifluorescence display LUTs (DAPI cyan-blue, fluorescein green)
_DAPI_CYAN = (35, 210, 255)
_FLUORESCEIN_GREEN = (25, 245, 55)


def _tint_fluorescence(img: np.ndarray, color: tuple[int, int, int],
                       plow: float = 1.0, phigh: float = 99.9) -> np.ndarray:
    """Map bright-on-dark fluorescence sensor data to an RGB LUT.

    Preserves 3D nuclear chromatin gradients, widefield vignetting, and subtle
    PDMS wall optical scatter without clipping sparse bright nuclei flat.
    """
    f = to_gray(img).astype(np.float32)
    lo = float(min(6.0, np.percentile(f, plow)))
    hi = float(max(np.percentile(f, phigh), lo + 40.0))
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    out = np.empty((*f.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(norm * color[0], 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(norm * color[1], 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(norm * color[2], 0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the microfluidics backend."""
    from virtual_microscope.backends.microfluidics import create_sim

    sim = create_sim(
        n_cells=45, channel_width=100, flow_speed=3.0,
        gradient=True, seed=seed, internal_scale=4,
    )
    # 20x objective frames the PDMS channel at ~40% of viewport height so
    # suspended cell granules, phase halos, chromatin texture, and dye
    # exclusion shadows are clearly resolvable at gallery scale.
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    dapi = snap_channel(sim, mode=1, exposure=60.0)
    img2 = _tint_fluorescence(dapi, _DAPI_CYAN, phigh=99.92)

    grad = snap_channel(sim, mode=2, exposure=60.0)
    img3 = _tint_fluorescence(grad, _FLUORESCEIN_GREEN, phigh=99.85)

    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
