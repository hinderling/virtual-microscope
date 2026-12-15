"""Showcase images for the voronoi backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add,
    snap_channel,
    to_gray,
)

# Realistic epifluorescence display LUTs (DAPI cyan-blue, E-cadherin magenta)
_DAPI_CYAN = (40, 185, 255)
_ECAD_MAGENTA = (245, 45, 215)


def _tint_fluorescence(img: np.ndarray, color: tuple[int, int, int],
                       phigh: float = 99.7) -> np.ndarray:
    """Map bright-on-dark fluorescence sensor data directly to an RGB LUT.

    Avoids local-background inversion (which fails on sparse bright nuclei and
    thin junction meshes) while clipping only the camera dark-current pedestal
    so background stays rich near-black and optical PSF glow is preserved.
    """
    f = to_gray(img).astype(np.float32)
    lo = float(min(8.0, np.percentile(f, 5.0)))
    hi = float(max(np.percentile(f, phigh), lo + 40.0))
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    out = np.empty((*f.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(norm * color[0], 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(norm * color[1], 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(norm * color[2], 0, 255).astype(np.uint8)
    return out


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with silky mid-gray dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.5) - 20.0))
    hi = float(min(255.0, np.percentile(f, 99.5) + 14.0))
    if hi <= lo:
        hi = lo + 1.0
    g = np.clip((f - lo) / (hi - lo) * 235.0 + 10.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the voronoi backend.

    1. Phase-contrast epithelial monolayer (neutral gray)
    2. DAPI nuclear chromatin stain (cyan-blue on black)
    3. E-cadherin membrane junctions (magenta on black)
    4. Dual-channel fluorescence composite (DAPI + E-cadherin)
    """
    from virtual_microscope.backends.voronoi import create_sim

    sim = create_sim(n_cells=60, seed=seed, internal_scale=4)

    bf = snap_channel(sim, mode=0, exposure=55.0)
    img1 = _format_phase_contrast(bf)

    nuc = snap_channel(sim, mode=1, exposure=100.0)
    img2 = _tint_fluorescence(nuc, _DAPI_CYAN, phigh=99.7)

    mem = snap_channel(sim, mode=2, exposure=100.0)
    img3 = _tint_fluorescence(mem, _ECAD_MAGENTA, phigh=99.7)

    img4 = composite_add(img2, img3)
    return [img1, img2, img3, img4]
