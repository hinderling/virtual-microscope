"""Showcase images for the pollen_tube backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import (
    apply_cmap,
    snap_channel,
    to_gray,
)


def _colorize_calcium(img: np.ndarray) -> np.ndarray:
    """Map GCaMP / YC3.6 Ca2+ fluorescence to green without clipping tip peaks.

    Uses full dynamic range (99.98th percentile) so bright tip-focused Ca2+
    domes clearly stand out against the translucent granular shank.
    """
    gray = to_gray(img).astype(np.float32)
    lo = float(np.percentile(gray, 2.0))
    hi = float(max(np.percentile(gray, 99.98), lo + 40.0))
    norm = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    # Slight gamma lift keeps granular shank visible while blazing bright at tips
    g = np.power(norm, 0.85)
    # Intense tip peaks get a subtle bright yellow-green fluorescence core
    core = np.clip((norm - 0.72) / 0.28, 0.0, 1.0) ** 1.4
    out = np.zeros((*gray.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(core * 110.0, 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(g * 255.0, 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip(core * 65.0 + g * 18.0, 0.0, 255.0).astype(np.uint8)
    return out


def _merge_bf_fluo(bf_rgb: np.ndarray, fluo_rgb: np.ndarray) -> np.ndarray:
    """Blend grayscale brightfield base with additive green Ca2+ overlay."""
    bf_f = bf_rgb.astype(np.float32) * 0.74
    fl_f = fluo_rgb.astype(np.float32) * 1.02
    return np.clip(bf_f + fl_f, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the pollen_tube backend.

    1. Brightfield / phase-contrast — germinating pollen grains & growing tubes
    2. Tip-focused Ca2+ fluorescence (GCaMP / YC3.6, green) at same timepoint
    3. Growth progression — elongated pollen tubes with callose plugs (later t)
    4. Composite — brightfield + tip-focused Ca2+ fluorescence merge
    """
    from virtual_microscope.backends.pollen_tube import create_sim

    sim = create_sim(n_tubes=10, seed=seed)
    sim.auto_step = False  # decouple imaging from simulation stepping

    # Grow to mid-germination stage
    for _ in range(75):
        sim.step(dt=1.0)

    # 1 — True-color Brightfield
    bf_early = snap_channel(sim, mode=0, exposure=50.0)
    img1 = bf_early if bf_early.ndim == 3 else apply_cmap(bf_early, "gray", stretch=False)

    # 2 — Tip-focused Ca2+ fluorescence (green)
    ca_early = snap_channel(sim, mode=1, exposure=95.0)
    img2 = _colorize_calcium(ca_early)

    # 3 — Growth progression (advance further so tubes elongate & form callose plugs)
    for _ in range(95):
        sim.step(dt=1.0)
    bf_late = snap_channel(sim, mode=0, exposure=50.0)
    img3 = bf_late if bf_late.ndim == 3 else apply_cmap(bf_late, "gray", stretch=False)

    # 4 — Composite (brightfield + green tip-focused Ca2+ fluorescence)
    ca_late = snap_channel(sim, mode=1, exposure=95.0)
    ca_late_rgb = _colorize_calcium(ca_late)
    img4 = _merge_bf_fluo(img3, ca_late_rgb)

    return [img1, img2, img3, img4]
