"""Showcase images for the erk_ktr backend.

4 pure-microscopy 512x512 RGB frames highlighting the multi-well optoFGFR +
ERK-KTR translocation biosensor workflow (zero text or synthetic overlays):
  1. Phase contrast — islands of crawling cells with thin pale lamellipodia,
     shared borders, nuclei with nucleoli, perinuclear organelles, debris, and
     dividing or dying cells shining bright.
  2. Two-color epifluorescence — plasma-membrane optoFGFR-mVenus (yellow-green,
     polarized lacy Golgi + sub-micron endocytic vesicles) + H2B-miRFP670
     chromatin nuclei (magenta with nucleolar exclusion voids).
  3. Targeted CyanStim SLM projection — patterned 470 nm blue stimulation beam
     illuminating the right half of the live phase-contrast field.
  4. Post-stimulation ERK-KTR-mScarlet3 translocation — illuminated right-half
     cells export ERK-KTR from nucleus to cytoplasm (dark ovoid nuclear voids
     inside bright 3D-dome cytoplasm) while unstimulated left-half controls
     remain nuclear-bright with nucleolar exclusion voids.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope._showcase_utils import apply_cmap


def _tint_ktr(ktr: np.ndarray) -> np.ndarray:
    """Warm amber-vermilion mScarlet3 LUT preserving nucleoplasmic, cytosolic & sCMOS floor detail."""
    raw = ktr.astype(np.float32)
    # Preserve genuine subtle live sCMOS dark-floor read noise (never flat (0,0,0) void)
    bg_floor = np.clip(0.9 + raw * 0.34, 0.9, 5.5)
    k = np.maximum(raw - 9.0, 0.0) / 212.0
    # soft shoulder: thick round cells and bright nuclei keep their texture
    k = np.where(k > 0.6, 0.6 + 0.4 * np.tanh((k - 0.6) / 0.5), k) ** 0.90
    rgb = np.zeros((*k.shape, 3), dtype=np.float32)
    rgb[..., 0] = 248.0 * k + 1.00 * bg_floor
    rgb[..., 1] = 104.0 * (k ** 1.15) + 0.52 * bg_floor
    rgb[..., 2] = 24.0 * (k ** 1.45) + 0.34 * bg_floor
    hi = np.clip((k - 0.70) / 0.30, 0.0, 1.0) ** 1.4
    rgb[..., 0] += 10.0 * hi
    rgb[..., 1] += 40.0 * hi
    rgb[..., 2] += 14.0 * hi
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _merge_mvenus_h2b(mv: np.ndarray, h2b: np.ndarray) -> np.ndarray:
    """Two-color epifluorescence merge: optoFGFR-mVenus (yellow-green) + H2B-miRFP670 (magenta)."""
    mv_raw = mv.astype(np.float32)
    h2b_raw = h2b.astype(np.float32)
    v_bg = np.clip(mv_raw * 0.34, 0.0, 4.5)
    h_bg = np.clip(h2b_raw * 0.34, 0.0, 4.5)
    v = np.clip((mv_raw - 9.0) / 188.0, 0.0, 1.0) ** 0.90
    h = np.clip((h2b_raw - 9.0) / 192.0, 0.0, 1.0) ** 0.94
    rgb = np.zeros((*v.shape, 3), dtype=np.float32)
    rgb[..., 0] = 212.0 * v + 205.0 * h + 0.55 * v_bg + 0.55 * h_bg
    rgb[..., 1] = 232.0 * v + 26.0 * h + 0.65 * v_bg + 0.25 * h_bg
    rgb[..., 2] = 24.0 * v + 188.0 * h + 0.25 * v_bg + 0.60 * h_bg
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _overlay_cyan_dmd(
    phase_gray: np.ndarray,
    cyan_stim: np.ndarray,
    alpha: float = 0.13,
    edge_sigma: float = 10.0,
) -> np.ndarray:
    """Composite a physically optical DMD 470 nm CyanStim beam onto live phase contrast.

    Applies a wide soft Gaussian edge PSF blur (sigma ~ 8-12 px) and a delicate
    translucent additive/screen cyan-blue luminance lift so underlying phase-contrast
    cells, nucleoli, vesicles, and Zernike halos shine cleanly through with zero
    opaque paint washout.
    """
    base = apply_cmap(phase_gray, "gray", stretch=False).astype(np.float32)
    raw_beam = np.clip((cyan_stim.astype(np.float32) - 9.0) / 210.0, 0.0, 1.0)
    # Soft wide optical DMD beam edge PSF + subtle live sensor micro-texture
    soft_beam = cv2.GaussianBlur(raw_beam, (0, 0), edge_sigma)
    beam = np.clip(0.92 * soft_beam + 0.08 * cv2.GaussianBlur(raw_beam, (0, 0), 2.0), 0.0, 1.0)
    # Physical 470 nm cyan-blue additive/screen optical photon lift (preserves full contrast)
    cyan_col = np.array([26.0, 196.0, 255.0], dtype=np.float32)[None, None, :]
    lift = (beam * alpha)[..., None] * cyan_col * (1.0 - 0.42 * (base / 255.0))
    # Tiny optical beam-splitter red attenuation (~3%) inside illuminated zone for authentic cyan hue
    out = base + lift
    out[..., 0] -= 4.5 * beam * alpha * (base[..., 0] / 128.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _snap(sim, mode: int, mask: np.ndarray | None = None, exposure: float = 60.0) -> np.ndarray:
    sim.mode = mode
    return sim.snap_frame(mask=mask, exposure=exposure, intensity=1.0)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 pure-microscopy 512x512 RGB showcase frames for erk_ktr."""
    from virtual_microscope.backends.erk_ktr import create_sim

    sim = create_sim(n_cells=40, well_size=1024.0, n_wells=1, base_radius=22.0, seed=seed + 7)

    # Brief settle so focal-adhesion crawl dynamics look natural
    for _ in range(40):
        sim.step(0.05)

    # Frame 1: Phase contrast (10x)
    phase = _snap(sim, mode=0, exposure=52.0)
    f1 = apply_cmap(phase, "gray", stretch=False)

    # Frame 2: Two-color optoFGFR-mVenus (yellow-green) + H2B-miRFP670 (magenta)
    mv0 = _snap(sim, mode=2, exposure=62.0)
    h2b0 = _snap(sim, mode=1, exposure=58.0)
    f2 = _merge_mvenus_h2b(mv0, h2b0)

    # Right-half SLM stimulation pattern
    slm_mask = np.zeros((512, 512), dtype=np.uint8)
    slm_mask[32:480, 264:488] = 255

    # Frame 3: CyanStim projected SLM beam on live phase-contrast field
    cyan_stim = _snap(sim, mode=3, mask=slm_mask, exposure=54.0)
    phase_pre = _snap(sim, mode=0, exposure=52.0)
    f3 = _overlay_cyan_dmd(phase_pre, cyan_stim, alpha=0.13, edge_sigma=10.0)

    # Deliver pulsed optogenetic stimulation over ~14 simulated seconds
    for step_i in range(280):
        if step_i % 20 == 0:
            sim.stimulate(slm_mask)
        sim.step(0.05)

    # Frame 4: Post-stimulation ERK-KTR-mScarlet3 translocation
    # (illuminated right-half cells: dark ovoid nuclei + bright 3D-dome cytoplasm;
    #  unstimulated left-half controls: textured bright ovoid nuclei + nucleolar voids)
    ktr_post = _snap(sim, mode=4, exposure=48.0)
    f4 = _tint_ktr(ktr_post)

    return [f1, f2, f3, f4]
