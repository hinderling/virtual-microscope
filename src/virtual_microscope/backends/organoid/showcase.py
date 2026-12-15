"""Showcase images for the organoid backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_max, snap_channel,
)

# Realistic DAPI blue and E-cadherin Alexa488 green LUTs
_DAPI_BLUE = (45, 145, 255)
_ECAD_GREEN = (35, 235, 60)


def _tint_fluorescence(gray: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """Map raw fluorescence sensor uint8 frame to RGB preserving dark noise floor."""
    f = gray.astype(np.float32)
    hi = max(float(np.percentile(f, 99.8)), 160.0)
    norm = np.clip((f - 1.0) / max(hi - 1.0, 1.0), 0.0, 1.0)
    out = np.zeros((*gray.shape[:2], 3), dtype=np.uint8)
    out[..., 0] = (norm * color[0]).clip(0, 255).astype(np.uint8)
    out[..., 1] = (norm * color[1]).clip(0, 255).astype(np.uint8)
    out[..., 2] = (norm * color[2]).clip(0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of a budding 3D intestinal organoid."""
    from virtual_microscope.backends.organoid import create_sim

    sim = create_sim(
        outer_radius=106,
        wall_thickness=24,
        n_cells=400,
        n_buds=5,
        seed=seed,
        internal_scale=4,
        lumen_opacity=0.6,
    )

    # 1. Transmitted brightfield (preserve realistic Matrigel background tone)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # 2. DAPI nuclear cross-section
    dapi = snap_channel(sim, mode=1, exposure=55.0)
    img2 = _tint_fluorescence(dapi, _DAPI_BLUE)

    # 3. E-cadherin basolateral junctional staining
    ecad = snap_channel(sim, mode=2, exposure=55.0)
    img3 = _tint_fluorescence(ecad, _ECAD_GREEN)

    # 4. Composite merge (DAPI + E-cadherin)
    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
