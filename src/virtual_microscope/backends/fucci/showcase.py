"""Showcase images for the fucci backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_add, snap_channel, to_gray,
)

# Photorealistic FUCCI2 emission LUTs:
#   mCherry-hCdt1 (610 nm): warm vermilion-crimson red
#   mVenus-hGem   (528 nm): natural yellow-green / chartreuse-emerald
_MCHERRY_LUT = np.array([250.0, 52.0, 18.0], dtype=np.float32) / 255.0
_MVENUS_LUT = np.array([122.0, 238.0, 34.0], dtype=np.float32) / 255.0


def _tint_fluorescence(img: np.ndarray, lut_rgb: np.ndarray,
                       gain: float = 1.08) -> np.ndarray:
    """Apply a realistic linear fluorescence LUT without clipping dark floor."""
    gray = to_gray(img).astype(np.float32)
    # Preserve authentic sCMOS background floor & 3D domed highlight roll-off
    norm = np.clip((gray * gain) / 255.0, 0.0, 1.0)
    rgb = norm[:, :, None] * (lut_rgb[None, None, :] * 255.0)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the fucci backend.

    1. Phase-contrast — epithelial monolayer with organic nuclei & nucleoli
    2. mCherry-Cdt1 — G1 phase nuclear fluorescence (red-orange)
    3. mVenus-Geminin — S/G2 nuclear & M-phase diffuse cytoplasmic fluorescence
    4. Dual-color FUCCI merge — red G1, amber/yellow early-S, green S/G2/M
    """
    from virtual_microscope.backends.fucci import create_sim

    sim = create_sim(n_cells=60, seed=seed)
    sim.enable_fucci_reporter(
        g1_duration=30, s_duration=15, g2_duration=10, m_duration=8,
        core=None,
    )

    # Advance for natural tissue relaxation & full asynchronous cell-cycle mix
    for _ in range(25):
        sim.step(dt=1.0)

    # 1 — Phase-contrast tissue monolayer
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray")

    # 2 — mCherry-Cdt1 (G1 nuclear fluorescence)
    rfp = snap_channel(sim, mode=sim._cdt1_mode_id, exposure=50.0)
    img2 = _tint_fluorescence(rfp, _MCHERRY_LUT, gain=1.08)

    # 3 — mVenus-Geminin (S/G2 nuclear + M diffuse cytoplasmic fluorescence)
    gfp = snap_channel(sim, mode=sim._geminin_mode_id, exposure=50.0)
    img3 = _tint_fluorescence(gfp, _MVENUS_LUT, gain=1.08)

    # 4 — Additive dual-color FUCCI merge (natural amber/yellow G1→S transition)
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
