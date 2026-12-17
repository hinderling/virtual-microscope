"""Showcase images for the zebrafish backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, composite_add, contrast_stretch, snap_channel, to_gray, GREEN,
)

# Realistic mCherry crimson-red emission color
MCHERRY = (255, 34, 72)


def _colorize_fl(img: np.ndarray, color: tuple[int, int, int],
                 phigh: float = 99.85, gamma: float = 0.92) -> np.ndarray:
    """Map grayscale fluorescence to RGB while preserving highlight detail
    and subtle dark sCMOS noise floor."""
    gray = to_gray(img).astype(np.float32)
    hi = max(float(np.percentile(gray, phigh)), 165.0)
    norm = np.power(np.clip(gray / max(hi, 1.0), 0.0, 1.0), gamma)
    out = np.zeros((*gray.shape, 3), dtype=np.uint8)
    out[..., 0] = (norm * color[0]).clip(0, 255).astype(np.uint8)
    out[..., 1] = (norm * color[1]).clip(0, 255).astype(np.uint8)
    out[..., 2] = (norm * color[2]).clip(0, 255).astype(np.uint8)
    return out


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the zebrafish backend.

    1. Brightfield — transparent 48 hpf embryo anatomy (head, eye, heart, yolk,
       chevron somites, vacuolated notochord, fin fold, dendritic melanophores)
    2. Tg(flk1:GFP) — cranial & trunk vascular endothelium (DA, PCV, CVP, ISVs, DLAV)
    3. Tg(myl7:mCherry) — glowing beating two-chamber trabeculated heart
    4. Composite: Tg(flk1:GFP; myl7:mCherry) vasculature + cardiac myocardium
    """
    from virtual_microscope.backends.zebrafish import create_sim

    sim = create_sim(n_rbc=30, cardiac_freq=2.5, seed=seed, internal_scale=2)
    sim.camera_offset = np.array([75.0, 0.0])
    sim.focal_plane = 0.0

    # 1 — Brightfield (preserve authentic transmitted Köhler tone without noise stretching)
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # 2 — GFP vasculature
    gfp = snap_channel(sim, mode=1, exposure=60.0)
    img2 = _colorize_fl(gfp, GREEN, phigh=99.80, gamma=0.90)

    # 3 — mCherry cardiac (high phigh preserves trabecular wall detail!)
    mch = snap_channel(sim, mode=2, exposure=60.0)
    img3 = _colorize_fl(mch, MCHERRY, phigh=99.96, gamma=0.88)

    # 4 — Composite: GFP + mCherry
    img4 = composite_add(img2, img3)

    return [img1, img2, img3, img4]
