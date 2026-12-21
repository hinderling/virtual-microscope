"""Showcase images for the viability backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add, snap_channel, to_gray,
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


def _colorize_calcein(gray: np.ndarray, plow: float = 0.5, phigh: float = 99.75) -> np.ndarray:
    """Rich FITC/Calcein-AM emerald-green LUT with subtle shadow depth."""
    f = gray.astype(np.float32)
    lo = float(np.percentile(f, plow))
    hi = max(float(np.percentile(f, phigh)), lo + 30.0)
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    g_curve = np.power(norm, 0.94)
    out = np.zeros((*gray.shape[:2], 3), dtype=np.uint8)
    out[:, :, 0] = np.clip(g_curve * 16.0 + np.power(norm, 2.4) * 38.0, 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(g_curve * 238.0, 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(g_curve * 20.0 + np.power(norm, 2.6) * 18.0, 0, 255).astype(np.uint8)
    return out


def _colorize_pi(gray: np.ndarray, plow: float = 0.5, phigh: float = 99.92) -> np.ndarray:
    """Glowing EthD-1 / PI crimson-orange LUT matching 20x live/dead micrographs."""
    f = gray.astype(np.float32)
    lo = float(np.percentile(f, plow))
    hi = max(float(np.percentile(f, phigh)), lo + 30.0)
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    out = np.zeros((*gray.shape[:2], 3), dtype=np.uint8)
    out[:, :, 0] = np.clip(np.power(norm, 0.68) * 255.0, 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(np.power(norm, 2.05) * 82.0 + np.power(norm, 3.4) * 35.0, 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(np.power(norm, 2.8) * 20.0, 0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the viability backend.

    Panels:
      1. Phase-contrast dense 20x epithelial monolayer (mode 0)
      2. Calcein-AM live cytoplasm (dense fine emerald polygonal monolayer with
         perinuclear heterogeneity and smooth intercellular borders)
      3. EthD-1 / PI dead nuclei (compact glowing red-orange pyknotic nuclei)
      4. Live/Dead composite matching dense 20x widefield Calcein-AM + EthD-1
         epifluorescence (live green monolayer + compact glowing red-orange PI nuclei)
    """
    from virtual_microscope.backends.viability import create_sim

    sim = create_sim(n_cells=220, seed=seed, live_fraction=0.89)
    calcein_mode = sim._calcein_mode_id
    pi_mode = sim._pi_mode_id

    # Brief cytotoxic drug exposure so a handful of cells are actively transitioning
    sim.state_devices["Perfusion"] = {"state": "4", "label": "Drug"}
    for _ in range(2):
        sim.step(dt=0.6)

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = _format_phase_contrast(bf)

    calcein = snap_channel(sim, mode=calcein_mode, exposure=50.0)
    img2 = _colorize_calcein(calcein, plow=0.5, phigh=99.75)

    pi = snap_channel(sim, mode=pi_mode, exposure=55.0)
    img3 = _colorize_pi(pi, plow=0.5, phigh=99.90)

    # Additive/screen-like blend so glowing red-orange PI beads pop cleanly over green
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
