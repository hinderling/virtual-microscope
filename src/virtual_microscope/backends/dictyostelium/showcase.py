"""Showcase images for the dictyostelium backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap,
    snap_channel,
)

# Authentic widefield scientific fluorescence LUTs (subtle highlight desaturation like real sCMOS)
_GFP_MID = np.array([108.0, 212.0, 118.0], dtype=np.float32)
_GFP_HI = np.array([218.0, 255.0, 215.0], dtype=np.float32)
_CAMP_MID = np.array([236.0, 160.0, 72.0], dtype=np.float32)
_CAMP_HI = np.array([255.0, 236.0, 178.0], dtype=np.float32)
_CAMP_AMBER = np.array([238.0, 162.0, 78.0], dtype=np.float32)


def _colorize_scientific(
    gray: np.ndarray, mid: np.ndarray, hi: np.ndarray, gamma: float = 0.92
) -> np.ndarray:
    """Map raw 8-bit fluorescence frame to realistic RGB with gentle highlight desaturation."""
    norm = np.clip(gray.astype(np.float32) / 238.0, 0.0, 1.0) ** gamma
    # Smoothly shift intense peaks toward pale highlight color (like real widefield micrographs)
    peak = np.clip((norm - 0.65) / 0.35, 0.0, 1.0) ** 1.4
    base_rgb = norm[..., None] * mid[None, None, :]
    out = base_rgb * (1.0 - 0.45 * peak[..., None]) + (peak[..., None] * hi[None, None, :]) * 0.45
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _composite_fluo(gfp_gray: np.ndarray, camp_gray: np.ndarray) -> np.ndarray:
    """Balanced additive scientific merge of GFP (emerald) + cAMP reporter (warm amber)."""
    g = np.clip(gfp_gray.astype(np.float32) / 236.0, 0.0, 1.0) ** 0.92
    c = np.clip(camp_gray.astype(np.float32) / 242.0, 0.0, 1.0) ** 0.95
    rgb = (
        g[..., None] * (_GFP_MID * 1.05)[None, None, :]
        + c[..., None] * (_CAMP_AMBER * 0.78)[None, None, :]
    )
    over = np.maximum(rgb - 215.0, 0.0)
    rgb = np.where(rgb > 215.0, 215.0 + 40.0 * np.tanh(over / 40.0), rgb)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def largest_mound_offset(sim) -> np.ndarray:
    """Stage offset that centres the largest mound (or the densest crowd) at 20x."""
    groups = [a for a in sim.population.aggregates.values() if a.phase == "mound"]
    margin = 0.25 * sim.width
    inner = [a for a in groups if margin < a.x < sim.width - margin and margin < a.y < sim.height - margin]
    if inner or groups:
        best = max(inner or groups, key=lambda a: a.n)
        x, y = best.x, best.y
    else:
        cells = np.column_stack([sim._cell_x, sim._cell_y])
        crowd = [np.sum(np.hypot(*(cells - c).T) < 40.0) for c in cells[::7]]
        x, y = cells[::7][int(np.argmax(crowd))]
    x = np.clip(x, margin, sim.width - margin)
    y = np.clip(y, margin, sim.height - margin)
    return np.array([x - sim.viewport_width / 2.0, y - sim.viewport_height / 2.0])


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 512x512 RGB images that follow one sample through aggregation.

    1. Dark-field: branching streams run into a mound (20x)
    2. cAMP sensor: waves sweep over the lawn (10x)
    3. Lifeact-GFP: crawling amoebae with pseudopods (20x)
    4. GFP + cAMP: the whole field while streams form (10x)
    """
    from virtual_microscope.backends.dictyostelium import create_sim

    sim = create_sim(seed=seed)
    sim.auto_step = False

    def look(objective: int, offset=(0.0, 0.0)) -> None:
        sim.current_objectiv = objective
        sim._dof = sim._dof_table.get(objective, 6.0)
        sim.camera_offset = np.asarray(offset, dtype=float)

    sim.step(dt=8.0)
    look(10)
    waves = snap_channel(sim, mode=2, exposure=60.0)
    img2 = _colorize_scientific(waves, _CAMP_MID, _CAMP_HI, gamma=0.90)

    sim.step(dt=2.0)
    look(20)
    crawling = snap_channel(sim, mode=1, exposure=60.0)
    img3 = _colorize_scientific(crawling, _GFP_MID, _GFP_HI, gamma=0.88)

    sim.step(dt=27.0)
    look(10)
    img4 = _composite_fluo(snap_channel(sim, mode=1, exposure=60.0), snap_channel(sim, mode=2, exposure=60.0))

    sim.step(dt=11.0)
    look(20, largest_mound_offset(sim))
    img1 = apply_cmap(snap_channel(sim, mode=0, exposure=52.0), "gray", stretch=False)

    return [img1, img2, img3, img4]
