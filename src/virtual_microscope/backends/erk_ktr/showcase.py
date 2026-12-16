"""Showcase images for the erk_ktr backend.

4 pure-microscopy 512x512 RGB frames highlighting the multi-well optoFGFR +
ERK-KTR translocation biosensor workflow (zero text or synthetic overlays):
  1. Phase contrast — adherent spread cells with focal-adhesion cusps, concave
     tension arcs, selective exterior Zernike halos, ovoid nuclei, nucleoli,
     and perinuclear refractile vesicles.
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

import numpy as np

from virtual_microscope._showcase_utils import apply_cmap


def _tint_ktr(ktr: np.ndarray) -> np.ndarray:
    """Warm amber-vermilion mScarlet3 LUT preserving nucleoplasmic & cytosolic detail."""
    k = np.clip((ktr.astype(np.float32) - 4.0) / 215.0, 0.0, 1.0) ** 0.90
    rgb = np.zeros((*k.shape, 3), dtype=np.float32)
    rgb[..., 0] = 248.0 * k
    rgb[..., 1] = 104.0 * (k ** 1.15)
    rgb[..., 2] = 24.0 * (k ** 1.45)
    hi = np.clip((k - 0.70) / 0.30, 0.0, 1.0) ** 1.4
    rgb[..., 0] += 10.0 * hi
    rgb[..., 1] += 40.0 * hi
    rgb[..., 2] += 14.0 * hi
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _merge_mvenus_h2b(mv: np.ndarray, h2b: np.ndarray) -> np.ndarray:
    """Two-color epifluorescence merge: optoFGFR-mVenus (yellow-green) + H2B-miRFP670 (magenta)."""
    v = np.clip((mv.astype(np.float32) - 4.0) / 190.0, 0.0, 1.0) ** 0.90
    h = np.clip((h2b.astype(np.float32) - 4.0) / 195.0, 0.0, 1.0) ** 0.94
    rgb = np.zeros((*v.shape, 3), dtype=np.float32)
    rgb[..., 0] = 212.0 * v + 205.0 * h
    rgb[..., 1] = 232.0 * v + 26.0 * h
    rgb[..., 2] = 24.0 * v + 188.0 * h
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _tint(img: np.ndarray, rgb: tuple[float, float, float], floor: float = 4.0, gain: float = 1.2) -> np.ndarray:
    f = np.clip((img.astype(np.float32) - floor) * (gain / 255.0), 0.0, 1.0)
    out = np.empty((*f.shape, 3), dtype=np.float32)
    out[..., 0] = f * rgb[0] * 255.0
    out[..., 1] = f * rgb[1] * 255.0
    out[..., 2] = f * rgb[2] * 255.0
    return out


def _snap(sim, mode: int, mask: np.ndarray | None = None, exposure: float = 60.0) -> np.ndarray:
    sim.mode = mode
    return sim.snap_frame(mask=mask, exposure=exposure, intensity=1.0)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 pure-microscopy 512x512 RGB showcase frames for erk_ktr."""
    from virtual_microscope.backends.erk_ktr import create_sim

    sim = create_sim(n_cells=32, well_size=1024.0, n_wells=1, base_radius=23.0, seed=seed + 7)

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
    phase_pre = _snap(sim, mode=0, exposure=50.0)
    f3_acc = (
        apply_cmap(phase_pre, "gray", stretch=False).astype(np.float32) * 0.58
        + _tint(cyan_stim, (0.16, 0.76, 1.00), floor=4.0, gain=1.12)
    )
    f3 = np.clip(f3_acc, 0, 255).astype(np.uint8)

    # Deliver pulsed optogenetic stimulation over ~14 simulated seconds
    for step_i in range(280):
        if step_i % 20 == 0:
            sim.stimulate(slm_mask)
        sim.step(0.05)

    # Frame 4: Post-stimulation ERK-KTR-mScarlet3 translocation
    # (illuminated right-half cells: dark ovoid nuclei + bright 3D-dome cytoplasm;
    #  unstimulated left-half controls: textured bright ovoid nuclei + nucleolar voids)
    ktr_post = _snap(sim, mode=4, exposure=62.0)
    f4 = _tint_ktr(ktr_post)

    return [f1, f2, f3, f4]
