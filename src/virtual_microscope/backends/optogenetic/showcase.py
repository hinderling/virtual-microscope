"""Showcase images for the optogenetic backend.

4 pure-microscopy frames highlighting polarized fibroblast morphology and
optogenetic PA-Rac1 light-guided crawling (zero synthetic tracks or text):
  1. Unstimulated migrating fibroblasts in phase contrast (random polarity)
  2. Early blue SLM illumination at upper margins — cells re-polarizing upward
  3. Directed upward crawling under SLM guidance with stretched & snapping tails
  4. Co-registered epifluorescence merge: DAPI nuclei (blue) + mScarlet3
     membrane/cortical actin (orange-red) highlighting ruffling leading edges
"""

from __future__ import annotations

import cv2
import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel


def _build_top_mask(sim) -> np.ndarray:
    """Create an SLM mask placing a blue spot right on each cell's upper leading rim.

    Each spot is centered ~0.98 * cell.base_r above the soma center with radius
    ~0.58 * cell.base_r so it overlaps the upper membrane margin before
    stimulation and frames the stimulated lamellipodium directly inside the disc.
    """
    h, w = sim.viewport_height, sim.viewport_width
    mask = np.zeros((h, w), dtype=np.uint8)
    ox, oy = float(sim.camera_offset[0]), float(sim.camera_offset[1])
    wrap_world = (
        abs(ox) < 1e-3
        and abs(oy) < 1e-3
        and w == int(round(sim.width))
        and h == int(round(sim.height))
    )

    for cell in sim._cells:
        r_cell = float(getattr(cell, "base_r", sim.base_radius))
        r_spot = max(4, int(round(r_cell * 0.57)))
        cx = int(round(cell.center[0] - ox))
        cy = int(round(cell.center[1] - oy - r_cell * 1.03))
        if wrap_world:
            for dx in (-w, 0, w):
                for dy in (-h, 0, h):
                    px, py = cx + dx, cy + dy
                    if -r_spot <= px < w + r_spot and -r_spot <= py < h + r_spot:
                        cv2.circle(mask, (px, py), r_spot, 255, -1)
        elif -r_spot <= cx < w + r_spot and -r_spot <= cy < h + r_spot:
            cv2.circle(mask, (cx, cy), r_spot, 255, -1)
    return mask


def _overlay_mask(
    bf_rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (55, 145, 255),
    alpha: float = 0.28,
) -> np.ndarray:
    """Overlay *mask* onto *bf_rgb* as a soft projected DMD/SLM blue light wash."""
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 2.4)
    a = (soft * alpha)[..., None]
    col = np.array(color, dtype=np.float32)[None, None, :]
    out = bf_rgb.astype(np.float32) * (1.0 - a) + col * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _merge_fluo_rgb(dapi: np.ndarray, membrane: np.ndarray) -> np.ndarray:
    """Additive scientific fluorescence composite: DAPI (blue) + mScarlet3 (orange-red)."""
    d = np.clip((dapi.astype(np.float32) - 5.0) / 215.0, 0.0, 1.0) ** 0.94
    m = np.clip((membrane.astype(np.float32) - 5.0) / 205.0, 0.0, 1.0) ** 0.92
    rgb = np.zeros((*dapi.shape[:2], 3), dtype=np.float32)
    rgb[..., 0] = 48.0 * d + 252.0 * m
    rgb[..., 1] = 158.0 * d + 118.0 * m
    rgb[..., 2] = 255.0 * d + 48.0 * m
    # Gentle realistic highlight desaturation on bright actin/chromatin peaks
    peak_d = np.clip((d - 0.72) / 0.28, 0.0, 1.0) ** 1.4
    peak_m = np.clip((m - 0.72) / 0.28, 0.0, 1.0) ** 1.4
    rgb[..., 0] += 55.0 * peak_d + 25.0 * peak_m
    rgb[..., 1] += 40.0 * peak_d + 75.0 * peak_m
    rgb[..., 2] += 15.0 * peak_d + 55.0 * peak_m
    return np.clip(rgb, 0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 pure-microscopy 512x512 RGB showcase frames."""
    from virtual_microscope.backends.optogenetic import create_sim

    sim = create_sim(n_cells=24, world_size=512, base_radius=20.0, seed=seed)
    sim.auto_step = False

    dt = 0.02
    frames: list[np.ndarray] = []

    # Frame 0: Unstimulated migrating fibroblasts in pure phase contrast
    bf0 = snap_channel(sim, mode=0, exposure=85.0)
    frames.append(apply_cmap(bf0, "gray", stretch=False))

    # Advance into early SLM stimulation (cells turning & extending fans upward)
    for sub in range(70):
        if sub % 4 == 0:
            mask = _build_top_mask(sim)
        sim.apply_optogenetic_stimulator(mask)
        sim.step(dt=dt)

    mask1 = _build_top_mask(sim)
    bf1 = snap_channel(sim, mode=0, exposure=85.0)
    frames.append(_overlay_mask(apply_cmap(bf1, "gray", stretch=False), mask1, alpha=0.26))

    # Continue directed crawling migration (polarized fronts, stretched/snapping tails)
    for sub in range(170):
        if sub % 4 == 0:
            mask = _build_top_mask(sim)
        sim.apply_optogenetic_stimulator(mask)
        sim.step(dt=dt)

    mask2 = _build_top_mask(sim)
    bf2 = snap_channel(sim, mode=0, exposure=85.0)
    frames.append(_overlay_mask(apply_cmap(bf2, "gray", stretch=False), mask2, alpha=0.26))

    # Frame 3: Co-registered fluorescence composite (DAPI + mScarlet3 membrane/actin)
    dapi = snap_channel(sim, mode=1, exposure=95.0)
    mem = snap_channel(sim, mode=2, exposure=105.0)
    frames.append(_merge_fluo_rgb(dapi, mem))

    return frames
