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

    1. Brightfield, 10x: the living larva in its agarose
    2. flk1:GFP, 10x: all blood vessels
    3. myl7:mCherry, 40x: heart muscle with its trabeculae
    4. Brightfield, 20x, with both labels laid over it
    """
    from virtual_microscope.backends.zebrafish import create_sim

    sim = create_sim(seed=seed)
    sim.camera_offset = np.array([75.0, 0.0])
    sim.focal_plane = 0.0

    # 1 — brightfield
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = bf if (bf.ndim == 3 and bf.shape[2] == 3) else apply_cmap(bf, "gray", stretch=False)

    # 2 — GFP vasculature
    gfp = snap_channel(sim, mode=1, exposure=60.0)
    img2 = _colorize_fl(gfp, GREEN, phigh=99.80, gamma=0.90)

    # 3 — heart muscle in diastole, when the trabeculae are spread out
    sim.step(0.2)
    sim.current_objectiv = 40
    sim.camera_offset = np.array([-31.0, 48.0])
    mch = snap_channel(sim, mode=2, exposure=60.0)
    img3 = _colorize_fl(mch, MCHERRY, phigh=99.96, gamma=0.88)

    # 4 — overlay; the faint glow of the yolk is suppressed so that it keeps its own colour
    sim.current_objectiv = 20
    sim.camera_offset = np.array([-26.0, 6.0])
    img1b = snap_channel(sim, mode=0, exposure=50.0)
    gfp = snap_channel(sim, mode=1, exposure=60.0)
    mch = snap_channel(sim, mode=2, exposure=60.0)
    gfp_g = to_gray(gfp).astype(np.float32)
    gfp_hi = max(float(np.percentile(gfp_g, 99.80)), 165.0)
    gfp_n = np.clip((gfp_g / gfp_hi - 0.16) / 0.84, 0.0, 1.0) ** 0.92
    gfp_ov = np.stack([gfp_n * 0.24, gfp_n * 1.00, gfp_n * 0.22], axis=-1)

    mch_g = to_gray(mch).astype(np.float32)
    mch_hi = max(float(np.percentile(mch_g, 99.96)), 165.0)
    mch_n = np.clip((mch_g / mch_hi - 0.06) / 0.94, 0.0, 1.0) ** 0.82
    mch_ov = np.stack([mch_n * 1.00, mch_n * 0.22, mch_n * 0.18], axis=-1)

    bf_f = img1b.astype(np.float32) / 255.0
    fl_a = np.clip(np.maximum(gfp_n * 0.88, mch_n * 0.95), 0.0, 0.95)[..., None]
    fluo_sum = np.clip(gfp_ov * 0.95 + mch_ov * 1.08, 0.0, 1.0)
    merged = bf_f * (1.0 - 0.72 * fl_a) + fluo_sum * 0.96
    img4 = np.clip(merged * 255.0, 0, 255).astype(np.uint8)

    return [img1, img2, img3, img4]
