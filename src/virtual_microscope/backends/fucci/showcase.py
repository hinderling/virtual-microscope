"""Showcase images for the fucci backend (Homeostatic FUCCI2 + H2B + SYTOX-Blue)."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import snap_channel, to_gray

# Photorealistic 4-color emission LUTs for homeostatic cell-cycle & apoptosis imaging:
#   mCherry-hCdt1  (610 nm): rich vermilion-crimson red (G1)
#   mVenus-hGem    (527 nm): vibrant emerald-chartreuse green (S/G2/M)
#   H2B-miRFP670   (670 nm): crisp teal-cyan (interphase) -> blazing ice-cyan-white (mitosis)
#   SYTOX-Blue     (474 nm): vivid electric royal-blue (permeabilized apoptotic pyknotic nuclei)
_MCHERRY_LUT = np.array([248.0, 44.0, 14.0], dtype=np.float32) / 255.0
_MVENUS_LUT = np.array([48.0, 226.0, 42.0], dtype=np.float32) / 255.0
_H2B_MONO_LUT = np.array([76.0, 224.0, 250.0], dtype=np.float32) / 255.0
_SYTOX_BLUE_LUT = np.array([42.0, 126.0, 255.0], dtype=np.float32) / 255.0


def compose_fucci_h2b_rgb(
    rfp: np.ndarray,
    gfp: np.ndarray,
    h2b: np.ndarray,
    sytox: np.ndarray | None = None,
) -> np.ndarray:
    """Compose a photorealistic 4-color FUCCI2 + Cyan H2B + SYTOX-Blue RGB merge.

    Preserves rich vermilion G1 (mCherry-Cdt1), golden-amber early-S, emerald
    S/G2 (mVenus-Geminin), crisp teal-cyan post-mitotic dark-gap nuclei
    (H2B-only), blazing ice-cyan-white condensed mitotic chromosomes, AND
    unmistakable vivid electric royal-blue SYTOX-Blue+ apoptotic pyknotic /
    karyorrhectic nuclei. Backward-compatible when ``sytox`` is omitted.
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
    # ice-cyan-white core ONLY on condensed mitotic chromosomes
    hi = np.clip((h_norm - 0.64) / 0.36, 0.0, 1.0) ** 1.35
    h_boost = np.clip(h_norm * 1.48, 0.0, 1.0)
    h2b_rgb = np.empty((*h_g.shape, 3), dtype=np.float32)
    h2b_rgb[:, :, 0] = np.clip(24.0 * h_boost + 195.0 * hi, 0.0, 255.0)
    h2b_rgb[:, :, 1] = np.clip(174.0 * h_boost + 81.0 * hi, 0.0, 255.0)
    h2b_rgb[:, :, 2] = np.clip(212.0 * h_boost + 43.0 * hi, 0.0, 255.0)

    # Smooth display weighting for H2B
    fucci_lum = np.clip((r_norm + g_norm) * 1.15, 0.0, 1.0)
    w_h2b = np.maximum((1.0 - fucci_lum) ** 1.65, hi ** 0.58)

    # Orthogonal SYTOX-Blue dead-cell channel (electric royal-blue pyknotic nuclei)
    if sytox is not None:
        s_g = to_gray(sytox).astype(np.float32)
        s_norm = np.clip((s_g - 2.5) / 210.0, 0.0, 1.0)
        # Attenuate overlapping cyan H2B on SYTOX+ dead nuclei so dead cells read
        # unmistakably as electric royal-blue while mitotic figures stay ice-cyan-white
        sytox_dom = np.clip(s_norm * 1.45, 0.0, 1.0)
        w_h2b = w_h2b * (1.0 - 0.85 * sytox_dom)
    else:
        s_norm = None

    a = fucci_rgb / 255.0
    b = (h2b_rgb * w_h2b[:, :, None]) / 255.0
    merged = 1.0 - (1.0 - a) * (1.0 - b)

    if s_norm is not None:
        s_pow = np.power(s_norm, 0.88)
        s_hi = np.clip((s_norm - 0.68) / 0.32, 0.0, 1.0) ** 1.45
        sytox_rgb = np.empty((*s_norm.shape, 3), dtype=np.float32)
        sytox_rgb[:, :, 0] = np.clip(38.0 * s_pow + 86.0 * s_hi, 0.0, 255.0) / 255.0
        sytox_rgb[:, :, 1] = np.clip(102.0 * s_pow + 108.0 * s_hi, 0.0, 255.0) / 255.0
        sytox_rgb[:, :, 2] = np.clip(255.0 * np.clip(s_pow * 1.18, 0.0, 1.0), 0.0, 255.0) / 255.0
        merged = 1.0 - (1.0 - merged) * (1.0 - sytox_rgb)

    return np.clip(merged * 255.0, 0.0, 255.0).astype(np.uint8)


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


def _snap_4ch_merge(sim) -> np.ndarray:
    """Snap mCherry-Cdt1, mVenus-Geminin, H2B-miRFP670, and SYTOX-Blue and compose RGB."""
    rfp = snap_channel(sim, mode=sim._cdt1_mode_id, exposure=50.0)
    gfp = snap_channel(sim, mode=sim._geminin_mode_id, exposure=50.0)
    h2b = snap_channel(sim, mode=sim._h2b_mode_id, exposure=50.0)
    sytox = snap_channel(sim, mode=sim._sytox_mode_id, exposure=55.0)
    return compose_fucci_h2b_rgb(rfp, gfp, h2b, sytox=sytox)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the homeostatic fucci backend.

    1. Phase-contrast — confluent monolayer with both mitotic rounding halos & apoptotic blebs/pyknosis
    2. Baseline homeostatic 4-color merge — FUCCI2 + H2B + SYTOX-Blue with mitoses & apoptosis in balance
    3. Cytotoxic Perfusion=Drug apoptosis surge — arrested cycling & bright blue SYTOX-Blue+ pyknotic nuclei
    4. Perfusion=Wash recovery — cleared apoptotic debris & renewed S/G2/M proliferation
    """
    from virtual_microscope.backends.fucci import create_sim

    sim = create_sim(n_cells=140, seed=seed)
    sim.state_devices["Temperature"] = {"state": "4", "label": "37"}
    sim.state_devices["Perfusion"] = {"state": "0", "label": "Off"}

    # Advance into true homeostatic dynamic steady state (ongoing mitoses
    # balanced by multi-step apoptotic blebbing & SYTOX-Blue+ deaths)
    for _ in range(44):
        sim.step(dt=1.0)

    # 1 — Phase-contrast tissue monolayer (mitotic rounding + apoptotic blebs/pyknosis)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = _format_phase_contrast(bf)

    # 2 — Baseline homeostatic 4-color merge (FUCCI2 + H2B + SYTOX-Blue)
    img2 = _snap_4ch_merge(sim)

    # 3 — Cytotoxic Perfusion=Drug (staurosporine) apoptosis surge
    sim.state_devices["Perfusion"] = {"state": "4", "label": "Drug"}
    for _ in range(22):
        sim.step(dt=1.0)
    img3 = _snap_4ch_merge(sim)

    # 4 — Perfusion=Wash recovery (corpse clearance + renewed S/G2/M proliferation)
    sim.state_devices["Perfusion"] = {"state": "6", "label": "Wash"}
    for _ in range(46):
        sim.step(dt=1.0)
    img4 = _snap_4ch_merge(sim)

    return [img1, img2, img3, img4]
