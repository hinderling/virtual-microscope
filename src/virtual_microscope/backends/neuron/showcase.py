"""Showcase images for the neuron backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_max, snap_channel,
)

# Authentic widefield EGFP and mScarlet3/Synaptophysin LUTs (zero percentile clipping of somata!)
_GFP_MID = np.array([62.0, 226.0, 78.0], dtype=np.float32)
_GFP_HI = np.array([198.0, 255.0, 198.0], dtype=np.float32)
_SYN_MID = np.array([232.0, 68.0, 212.0], dtype=np.float32)
_SYN_HI = np.array([255.0, 198.0, 248.0], dtype=np.float32)


def _tint_linear_fluo(gray: np.ndarray, mid: np.ndarray, hi: np.ndarray, gain: float = 1.05) -> np.ndarray:
    """Linear fluorescence tint with gentle highlight desaturation (preserves 3D soma shading)."""
    norm = np.clip((gray.astype(np.float32) - 2.0) / 245.0 * gain, 0.0, 1.0)
    peak = np.clip((norm - 0.72) / 0.28, 0.0, 1.0) ** 1.5
    rgb = norm[..., None] * mid[None, None, :]
    rgb = rgb * (1.0 - 0.35 * peak[..., None]) + (peak[..., None] * hi[None, None, :]) * 0.35
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the neuron backend.

    1. Phase contrast — pyramidal/multipolar somata + dendrites + axon mesh
    2. Cytosolic GFP / MAP2 dendrites (green) — full arbor with 3D soma & nuclear shadow
    3. Synaptophysin puncta (magenta) — synaptic markers
    4. Composite: green dendrites + magenta synapses
    """
    from virtual_microscope.backends.neuron import create_sim

    sim = create_sim(n_neurons=8, world_size=512, seed=seed, internal_scale=4)

    # 1 — Phase contrast (preserve authentic unclipped Zernike gray balance)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # 2 — Cytosolic GFP / MAP2 dendrites (linear scientific LUT preserves 3D soma shading)
    map2 = snap_channel(sim, mode=1, exposure=50.0)
    img2 = _tint_linear_fluo(map2, _GFP_MID, _GFP_HI, gain=1.08)

    # 3 — Synaptophysin puncta (magenta)
    syn = snap_channel(sim, mode=2, exposure=50.0)
    img3 = _tint_linear_fluo(syn, _SYN_MID, _SYN_HI, gain=1.12)

    # 4 — Composite: dendrites (green) + synapses (magenta)
    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
