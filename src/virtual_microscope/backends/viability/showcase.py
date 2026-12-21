"""Showcase images for the viability backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_max, snap_channel, to_gray,
)


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with rich charcoal-gray Zernike dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.5) - 16.0))
    hi = float(min(255.0, np.percentile(f, 99.6) + 12.0))
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    g = np.clip(np.power(t, 1.26) * 232.0 + 8.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _colorize_fluo(gray: np.ndarray, rgb: tuple[int, int, int],
                   plow: float = 0.5, phigh: float = 99.85) -> np.ndarray:
    """False-color a fluorescence snap while preserving bright highlight detail."""
    f = gray.astype(np.float32)
    lo = float(np.percentile(f, plow))
    hi = max(float(np.percentile(f, phigh)), lo + 30.0)
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    out = np.zeros((*gray.shape[:2], 3), dtype=np.uint8)
    out[:, :, 0] = np.clip(norm * rgb[0], 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(norm * rgb[1], 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(norm * rgb[2], 0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the viability backend.

    Panels:
      1. Phase-contrast epithelial monolayer (mode 0)
      2. Calcein-AM live cytoplasm (green, organic 3D domes + junction clefts)
      3. EthD-1 / PI dead nuclei (red, pyknotic chromatin + apoptotic blebs)
      4. Live/Dead composite showing live (green), dead (red), and active
         cytotoxic-transition dying cells (dual-stained amber/orange)
    """
    from virtual_microscope.backends.viability import create_sim

    # Start with ~78% live cells, then expose briefly to cytotoxic perfusion
    # so ~25% are dead and several cells are actively transitioning (dim green
    # cytoplasm + emerging orange/amber EthD-1 nucleus).
    sim = create_sim(n_cells=60, seed=seed, live_fraction=0.78)
    info = sim.enable_viability_staining(
        live_fraction=0.78, rng_seed=seed + 1000,
    )
    calcein_mode = info["calcein_mode_id"]
    pi_mode = info["pi_mode_id"]

    sim.state_devices["Perfusion"] = {"state": "4", "label": "Drug"}
    for _ in range(3):
        sim.step(dt=0.8)

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = _format_phase_contrast(bf)

    calcein = snap_channel(sim, mode=calcein_mode, exposure=50.0)
    # Realistic FITC/Calcein-AM emerald-green LUT (slight warmth prevents harsh neon look)
    img2 = _colorize_fluo(calcein, (12, 245, 22), plow=0.5, phigh=99.7)

    pi = snap_channel(sim, mode=pi_mode, exposure=55.0)
    # Preserve sparse pyknotic chromatin mottling with high upper percentile
    img3 = _colorize_fluo(pi, (255, 24, 14), plow=0.5, phigh=99.92)

    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
