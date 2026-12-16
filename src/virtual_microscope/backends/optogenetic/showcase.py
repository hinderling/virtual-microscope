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
        r_spot = max(5, int(round(r_cell * 0.60)))
        cx = int(round(cell.center[0] - ox))
        cy = int(round(cell.center[1] - oy - r_cell * 1.02))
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
    """Additive scientific fluorescence composite: DAPI (deep sapphire royal blue) + Phalloidin (copper/fiery orange-red).

    Preserves subtle dark sCMOS sensor floor (~2-5 RGB) and avoids lavender/white
    clipping on DAPI chromatin peaks.
    """
    d_raw = dapi.astype(np.float32)
    m_raw = membrane.astype(np.float32)
    d_bg = np.clip(d_raw * 0.32, 0.0, 2.2)
    m_bg = np.clip(m_raw * 0.50, 0.0, 4.0)

    d = np.clip((d_raw - 3.5) / 225.0, 0.0, 1.0) ** 0.96
    m = np.clip((m_raw - 3.0) / 196.0, 0.0, 1.0) ** 0.92

    rgb = np.zeros((*dapi.shape[:2], 3), dtype=np.float32)
    # Deep rich royal-cobalt blue DAPI (NEVER electric sky-blue/cyan!) + crimson-vermilion-to-copper F-actin!
    rgb[..., 0] = 16.0 * d + 236.0 * m + m_bg
    rgb[..., 1] = 56.0 * d + 72.0 * m + 0.25 * m_bg
    rgb[..., 2] = 228.0 * d + 14.0 * m + d_bg
    # Gentle royal-blue chromatin peak lift (caps naturally ~235, zero cyan washout!) + warm copper actin highlights
    peak_d = np.clip((d - 0.72) / 0.28, 0.0, 1.0) ** 1.5
    peak_m = np.clip((m - 0.58) / 0.42, 0.0, 1.0) ** 1.45
    rgb[..., 0] += 10.0 * peak_d + 18.0 * peak_m
    rgb[..., 1] += 24.0 * peak_d + 36.0 * peak_m
    rgb[..., 2] += 10.0 * peak_d + 6.0 * peak_m
    return np.clip(rgb, 0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 pure-microscopy 512x512 RGB showcase frames from an oversized 768x768 coverslip."""
    from virtual_microscope.backends.optogenetic import create_sim

    sim = create_sim(n_cells=92, world_size=768, base_radius=19.5, seed=seed)
    sim.camera_offset = np.array([128.0, 128.0], dtype=np.float64)
    sim.auto_step = False

    dt = 0.02
    frames: list[np.ndarray] = []

    # Frame 0: Unstimulated migrating fibroblasts in pure phase contrast
    bf0 = snap_channel(sim, mode=0, exposure=100.0)
    frames.append(apply_cmap(bf0, "gray", stretch=False))

    # Advance into early SLM stimulation (cells turning & extending fans upward)
    for sub in range(70):
        if sub % 4 == 0:
            mask = _build_top_mask(sim)
        sim.apply_optogenetic_stimulator(mask)
        sim.step(dt=dt)

    mask1 = _build_top_mask(sim)
    bf1 = snap_channel(sim, mode=0, exposure=100.0)
    frames.append(_overlay_mask(apply_cmap(bf1, "gray", stretch=False), mask1, alpha=0.26))

    # Continue directed crawling migration (polarized fronts, stretched/snapping tails)
    for sub in range(170):
        if sub % 4 == 0:
            mask = _build_top_mask(sim)
        sim.apply_optogenetic_stimulator(mask)
        sim.step(dt=dt)

    mask2 = _build_top_mask(sim)
    bf2 = snap_channel(sim, mode=0, exposure=100.0)
    frames.append(_overlay_mask(apply_cmap(bf2, "gray", stretch=False), mask2, alpha=0.26))

    # Frame 3: Co-registered fluorescence composite (DAPI + mScarlet3 membrane/actin)
    dapi = snap_channel(sim, mode=1, exposure=95.0)
    mem = snap_channel(sim, mode=2, exposure=100.0)
    frames.append(_merge_fluo_rgb(dapi, mem))

    return frames
