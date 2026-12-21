"""Showcase images for the fucci backend (3-color FUCCI2 + Cyan H2B-miRFP670)."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add, snap_channel, tint_fluorescence, to_gray,
)

# Photorealistic FUCCI2 + Cyan H2B emission LUTs matching dense confluent FUCCI micrographs:
#   mCherry-hCdt1  (610 nm): rich vermilion-crimson red
#   mVenus-hGem    (527 nm): vibrant emerald-chartreuse green
#   H2B-miRFP670   (670 nm): crisp cyan-teal (interphase) -> blazing ice-cyan-white (mitosis)
_MCHERRY_LUT = np.array([248.0, 44.0, 14.0], dtype=np.float32) / 255.0
_MVENUS_LUT = np.array([48.0, 226.0, 42.0], dtype=np.float32) / 255.0
_H2B_MONO_LUT = np.array([76.0, 224.0, 250.0], dtype=np.float32) / 255.0


def compose_fucci_h2b_rgb(
    rfp: np.ndarray,
    gfp: np.ndarray,
    h2b: np.ndarray,
) -> np.ndarray:
    """Compose a photorealistic 3-color FUCCI2 + Cyan H2B-miRFP670 RGB merge.

    Preserves rich vermilion G1 (mCherry-Cdt1), golden-amber early-S, emerald
    S/G2 (mVenus-Geminin), crisp teal-cyan post-mitotic dark-gap nuclei
    (H2B-only), and blazing ice-cyan-white condensed mitotic chromosomes
    (prophase, metaphase plates, anaphase chromatid clusters) on subtle dark
    epithelial monolayer silhouettes.
    """
    r_g = to_gray(rfp).astype(np.float32)
    g_g = to_gray(gfp).astype(np.float32)
    h_g = to_gray(h2b).astype(np.float32)

    r_norm = np.clip((r_g - 2.0) / 228.0, 0.0, 1.0)
    g_norm = np.clip((g_g - 2.0) / 228.0, 0.0, 1.0)
    h_norm = np.clip((h_g - 2.0) / 238.0, 0.0, 1.0)

    # Dual-color FUCCI2 base (additive red + green -> rich golden-amber S overlap)
    fucci_rgb = (
        np.power(r_norm, 0.94)[:, :, None] * (_MCHERRY_LUT[None, None, :] * 255.0)
        + np.power(g_norm, 0.94)[:, :, None] * (_MVENUS_LUT[None, None, :] * 255.0)
    )
    fucci_rgb = np.clip(fucci_rgb, 0.0, 255.0)

    # Crisp Cyan H2B: deep teal-cyan in interphase/early-G1 dark-gap + blazing
    # ice-cyan-white core ONLY on condensed prophase/metaphase/anaphase chromosomes
    hi = np.clip((h_norm - 0.64) / 0.36, 0.0, 1.0) ** 1.35
    h_boost = np.clip(h_norm * 1.48, 0.0, 1.0)
    h2b_rgb = np.empty((*h_g.shape, 3), dtype=np.float32)
    h2b_rgb[:, :, 0] = np.clip(24.0 * h_boost + 195.0 * hi, 0.0, 255.0)
    h2b_rgb[:, :, 1] = np.clip(174.0 * h_boost + 81.0 * hi, 0.0, 255.0)
    h2b_rgb[:, :, 2] = np.clip(212.0 * h_boost + 43.0 * hi, 0.0, 255.0)

    # Smooth display weighting: vivid teal-cyan in early-G1 dark-gap and telophase,
    # blazing ice-cyan-white on condensed mitotic figures, while preserving rich
    # saturated vermilion G1, golden-amber S, and emerald G2 nuclei
    fucci_lum = np.clip((r_norm + g_norm) * 1.15, 0.0, 1.0)
    w_h2b = np.maximum((1.0 - fucci_lum) ** 1.65, hi ** 0.58)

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

    1. Phase-contrast — dense confluent epithelial monolayer with mitotic rounding
    2. FUCCI2 dual-color — mCherry-Cdt1 (red G1), amber S, mVenus-Geminin (green G2/M)
    3. H2B-miRFP670 — constitutive cyan chromatin & crisp mitotic chromosome figures
    4. 3-color FUCCI2 + cyan H2B merge — dense confluent monolayer in homeostatic steady state
    """
    from virtual_microscope.backends.fucci import create_sim

    sim = create_sim(n_cells=140, seed=seed)

    # Advance into dense homeostatic dynamic steady state (~175 packed confluent nuclei
    # with asynchronous G1/S/G2 + active prophase/metaphase/anaphase figures)
    for _ in range(38):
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

    # 3 — H2B-miRFP670 chromatin channel (crisp cyan-white)
    h2b = snap_channel(sim, mode=sim._h2b_mode_id, exposure=50.0)
    img3 = tint_fluorescence(h2b, _H2B_MONO_LUT, gain=1.08)

    # 4 — 3-color FUCCI2 + Cyan H2B merge
    img4 = compose_fucci_h2b_rgb(rfp, gfp, h2b)

    return [img1, img2, img3, img4]
