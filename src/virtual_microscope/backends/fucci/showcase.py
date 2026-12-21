"""Showcase images for the fucci backend (3-color FUCCI2 + Far-Red H2B-miRFP670)."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_add, snap_channel, tint_fluorescence, to_gray,
)

# Photorealistic FUCCI2 + Far-Red H2B emission LUTs:
#   mCherry-hCdt1  (610 nm): warm vermilion-crimson red
#   mVenus-hGem    (527 nm): natural yellow-green / chartreuse-emerald
#   H2B-miRFP670   (670 nm): crisp lavender-white (mono) / magenta-white (merge)
_MCHERRY_LUT = np.array([250.0, 52.0, 18.0], dtype=np.float32) / 255.0
_MVENUS_LUT = np.array([122.0, 238.0, 34.0], dtype=np.float32) / 255.0
_H2B_MONO_LUT = np.array([244.0, 214.0, 238.0], dtype=np.float32) / 255.0


def compose_fucci_h2b_rgb(
    rfp: np.ndarray,
    gfp: np.ndarray,
    h2b: np.ndarray,
) -> np.ndarray:
    """Compose a photorealistic 3-color FUCCI2 + Far-Red H2B-miRFP670 RGB merge.

    Preserves rich vermilion G1 (mCherry-Cdt1), golden-amber early-S, emerald
    S/G2 (mVenus-Geminin), vivid violet-magenta post-mitotic dark-gap nuclei
    (H2B-only), and blazing magenta-white condensed mitotic chromosomes inside
    diffuse green metaphase cytoplasm and dark anaphase cytoplasm.
    """
    r_g = to_gray(rfp).astype(np.float32)
    g_g = to_gray(gfp).astype(np.float32)
    h_g = to_gray(h2b).astype(np.float32)

    r_norm = np.clip((r_g - 2.0) / 236.0, 0.0, 1.0)
    g_norm = np.clip((g_g - 2.0) / 236.0, 0.0, 1.0)
    h_norm = np.clip((h_g - 2.0) / 245.0, 0.0, 1.0)

    # Dual-color FUCCI2 base (additive red + green -> natural amber/yellow S overlap)
    fucci_rgb = (
        r_norm[:, :, None] * (_MCHERRY_LUT[None, None, :] * 255.0)
        + g_norm[:, :, None] * (_MVENUS_LUT[None, None, :] * 255.0)
    )
    fucci_rgb = np.clip(fucci_rgb, 0.0, 255.0)

    # Far-red H2B: rich violet-magenta in interphase/telophase + crisp magenta-white
    # highlight core for condensed prophase/metaphase/anaphase chromosomes
    hi = np.clip((h_norm - 0.56) / 0.44, 0.0, 1.0) ** 1.35
    h_boost = np.clip(h_norm * 1.38, 0.0, 1.0)
    h2b_rgb = np.empty((*h_g.shape, 3), dtype=np.float32)
    h2b_rgb[:, :, 0] = np.clip(222.0 * h_boost + 45.0 * hi, 0.0, 255.0)
    h2b_rgb[:, :, 1] = np.clip(32.0 * h_boost + 195.0 * hi, 0.0, 255.0)
    h2b_rgb[:, :, 2] = np.clip(238.0 * h_boost + 25.0 * hi, 0.0, 255.0)

    # Smooth display weighting: vivid violet-magenta in early-G1 dark-gap and
    # telophase, blazing magenta-white on mitotic chromosomes, while preserving
    # pure rich emerald S/G2 and vermilion G1 without magenta+green gray washout
    fucci_lum = np.clip((r_norm + g_norm) * 1.05, 0.0, 1.0)
    w_h2b = np.maximum((1.0 - fucci_lum) ** 1.65, hi ** 0.65)

    # Screen blend preserves highlights smoothly without clipping artifacts
    a = fucci_rgb / 255.0
    b = (h2b_rgb * w_h2b[:, :, None]) / 255.0
    merged = (1.0 - (1.0 - a) * (1.0 - b)) * 255.0
    return np.clip(merged, 0.0, 255.0).astype(np.uint8)


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with rich charcoal-gray Zernike dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.5) - 16.0))
    hi = float(min(255.0, np.percentile(f, 99.6) + 12.0))
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    g = np.clip(np.power(t, 1.28) * 232.0 + 8.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the fucci backend.

    1. Phase-contrast — epithelial monolayer with organic nuclei & mitotic rounding
    2. FUCCI2 dual-color — mCherry-Cdt1 (red G1) + mVenus-Geminin (green S/G2/M)
    3. Far-Red H2B-miRFP670 — constitutive chromatin & textbook mitosis stages
    4. 3-color FUCCI2 + H2B-miRFP670 merge — red G1, amber S, green G2/M + magenta chromatin
    """
    from virtual_microscope.backends.fucci import create_sim

    sim = create_sim(n_cells=60, seed=seed)
    sim.enable_fucci_reporter(
        g1_duration=30, s_duration=15, g2_duration=10, m_duration=8,
        core=None,
    )

    # Advance for natural tissue relaxation & asynchronous cell-cycle mix
    for _ in range(25):
        sim.step(dt=1.0)

    # 1 — Phase-contrast tissue monolayer
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = _format_phase_contrast(bf)

    # 2 — FUCCI2 dual-color (mCherry-Cdt1 + mVenus-Geminin)
    rfp = snap_channel(sim, mode=sim._cdt1_mode_id, exposure=50.0)
    gfp = snap_channel(sim, mode=sim._geminin_mode_id, exposure=50.0)
    rfp_rgb = tint_fluorescence(rfp, _MCHERRY_LUT, gain=1.08)
    gfp_rgb = tint_fluorescence(gfp, _MVENUS_LUT, gain=1.08)
    img2 = composite_add(rfp_rgb, gfp_rgb)

    # 3 — Far-Red H2B-miRFP670 chromatin channel (lavender-white)
    h2b = snap_channel(sim, mode=sim._h2b_mode_id, exposure=50.0)
    img3 = tint_fluorescence(h2b, _H2B_MONO_LUT, gain=1.05)

    # 4 — 3-color FUCCI2 + Far-Red H2B-miRFP670 merge
    img4 = compose_fucci_h2b_rgb(rfp, gfp, h2b)

    return [img1, img2, img3, img4]
