"""Showcase images for the optogenetic backend.

Four plain micrographs:
  1. Freely crawling fibroblasts in phase contrast, one of them dividing
  2. The first seconds of blue light ahead of each nucleus: cells turn towards it
  3. All cells crawl towards the light, trailing retraction fibres
  4. The same field in fluorescence: DAPI (blue) and F-actin (orange)
"""

from __future__ import annotations

import cv2
import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel


def _build_top_mask(sim) -> np.ndarray:
    """SLM pattern with one spot on the upper edge of every cell in view."""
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
    color: tuple[int, int, int] = (36, 178, 255),
    alpha: float = 0.15,
    edge_sigma: float = 5.2,
) -> np.ndarray:
    """Overlay *mask* onto *bf_rgb* as a translucent optical DMD/SLM light beam.

    Uses wide optical PSF edge feathering (sigma ~ 4.5-6.0) and physical
    additive/screen photonic blending so the underlying phase-contrast cell
    morphology, ruffles, and halos shine cleanly through the projected light.
    """
    raw = mask.astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(raw, (0, 0), edge_sigma)
    # Gentle wide diffraction halo skirt around the focused DMD beam spot
    halo = cv2.GaussianBlur(raw, (0, 0), edge_sigma * 2.1)
    beam = np.clip(0.84 * soft + 0.16 * halo, 0.0, 1.0)
    peak = float(beam.max())
    if peak > 1e-4:
        beam = np.clip(beam / max(peak, 0.78), 0.0, 1.0)

    # Cap effective optical luminance gain cleanly even when external callers
    # pass legacy paint-alpha values (e.g. 0.26-0.28) so phase detail never washes out.
    eff_alpha = min(float(alpha), 0.16)
    base = bf_rgb.astype(np.float32)
    col = np.array(color, dtype=np.float32)[None, None, :]
    # Physical screen/additive optical light lift (preserves 100% local cell contrast)
    lift = (beam * eff_alpha)[..., None] * col * (1.0 - 0.44 * (base / 255.0))
    out = base + lift
    out[..., 0] -= 3.5 * beam * eff_alpha * (base[..., 0] / 128.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _merge_fluo_rgb(dapi: np.ndarray, membrane: np.ndarray) -> np.ndarray:
    """Additive scientific fluorescence composite: DAPI (deep sapphire royal blue) + Phalloidin (copper/fiery orange-red).

    Preserves subtle live dark sCMOS sensor read-noise floor (~2-5 RGB, zero
    flat (0,0,0) clipping) and avoids lavender/white clipping on DAPI peaks.
    """
    d_raw = dapi.astype(np.float32)
    m_raw = membrane.astype(np.float32)
    # Live dark sCMOS floor from unclipped sensor read noise (~6 +/- 1.7 ADU)
    d_bg = np.clip(0.8 + d_raw * 0.38, 0.8, 4.8)
    m_bg = np.clip(0.8 + m_raw * 0.42, 0.8, 5.2)
    g_bg = 0.28 * d_bg + 0.30 * m_bg

    d = np.clip((d_raw - 6.5) / 222.0, 0.0, 1.0) ** 0.96
    m = np.clip((m_raw - 6.5) / 192.0, 0.0, 1.0) ** 0.92

    rgb = np.zeros((*dapi.shape[:2], 3), dtype=np.float32)
    # Deep rich royal-cobalt blue DAPI + crimson-vermilion-to-copper F-actin + live sCMOS floor
    rgb[..., 0] = 16.0 * d + 236.0 * m + m_bg
    rgb[..., 1] = 56.0 * d + 72.0 * m + g_bg
    rgb[..., 2] = 228.0 * d + 14.0 * m + d_bg
    # Gentle royal-blue chromatin peak lift (caps naturally ~235, zero cyan washout!) + warm copper actin highlights
    peak_d = np.clip((d - 0.72) / 0.28, 0.0, 1.0) ** 1.5
    peak_m = np.clip((m - 0.58) / 0.42, 0.0, 1.0) ** 1.45
    rgb[..., 0] += 10.0 * peak_d + 18.0 * peak_m
    rgb[..., 1] += 24.0 * peak_d + 36.0 * peak_m
    rgb[..., 2] += 10.0 * peak_d + 6.0 * peak_m
    return np.clip(rgb, 0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return the four 512x512 RGB showcase frames."""
    from virtual_microscope.backends.optogenetic import create_sim

    # a coverslip larger than the field, so that the image never shows a cell twice
    sim = create_sim(n_cells=62, world_size=768, base_radius=20.0, seed=seed)
    sim.camera_offset = np.array([128.0, 128.0], dtype=np.float64)
    sim.auto_step = False

    def steer(seconds: float) -> np.ndarray:
        for k in range(int(round(seconds / 0.1))):
            if k % 3 == 0:
                sim.apply_optogenetic_stimulator(_build_top_mask(sim))
            sim.step(0.1)
        return _build_top_mask(sim)

    def phase() -> np.ndarray:
        return apply_cmap(snap_channel(sim, mode=0, exposure=70.0), "gray", stretch=False)

    frames = [phase()]
    for seconds in (5.0, 18.0):
        mask = steer(seconds)
        frames.append(_overlay_mask(phase(), mask, alpha=0.15))
    dapi = snap_channel(sim, mode=1, exposure=80.0)
    actin = snap_channel(sim, mode=2, exposure=110.0)
    frames.append(_merge_fluo_rgb(dapi, actin))
    return frames
