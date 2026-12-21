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


def _best_mound_offset(sim, fov_world: float) -> np.ndarray:
    """Center FOV on the mound with the richest surrounding streaming network."""
    margin = fov_world * 0.5
    best_score = -1e9
    best_cx, best_cy = sim.width * 0.5, sim.height * 0.5

    ax = getattr(sim, "_pacemaker_anchor_x", None)
    ay = getattr(sim, "_pacemaker_anchor_y", None)
    if ax is not None and len(ax) > 0:
        candidates = [(float(ax[i]), float(ay[i])) for i in range(len(ax))]
    else:
        candidates = [
            (float(sim._cell_x[i]), float(sim._cell_y[i]))
            for i in sim._pacemaker_indices
        ]
    if not candidates:
        candidates = [(sim.width * 0.5, sim.height * 0.5)]

    for px, py in candidates:
        cx = float(np.clip(px, margin, sim.width - margin))
        cy = float(np.clip(py, margin, sim.height - margin))
        # Penalize clamping displacement so the mound stays nicely centered in the FOV
        center_shift = float(np.hypot(px - cx, py - cy))
        d = np.hypot(sim._cell_x - cx, sim._cell_y - cy)
        in_fov = d < fov_world * 0.46
        score = (
            float(np.sum(in_fov & (sim._cell_state == sim.STATE_STREAMING))) * 1.6
            + float(np.sum(in_fov & (sim._cell_state == sim.STATE_AGGREGATED))) * 1.0
            - center_shift * 2.5
        )
        if score > best_score:
            best_score = score
            best_cx, best_cy = cx, cy

    return np.array([
        best_cx - sim.viewport_width / 2.0,
        best_cy - sim.viewport_height / 2.0,
    ])


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the dictyostelium backend.

    1. Dark-field streaming & aggregation mound (20x, mode 0)
    2. cAMP biosensor spiral & concentric target waves (10x, mode 2)
    3. Polarized Lifeact-GFP chemotaxing amoebae in streams (20x, mode 1)
    4. Dual-channel composite: GFP cells + cAMP waves during aggregation (10x)
    """
    from virtual_microscope.backends.dictyostelium import create_sim

    sim = create_sim(n_cells=560, n_pacemakers=3, seed=seed, pulse_period=10)
    sim.auto_step = False

    # Advance to lush multi-arm spiral & concentric target wave propagation (t=28)
    for _ in range(28):
        sim.step(dt=1.0)

    # 2 — cAMP reporter spiral & target waves across the field (10x)
    sim.current_objectiv = 10
    sim._dof = sim._dof_table.get(10, 6.0)
    sim.camera_offset = np.array([0.0, 0.0])
    camp_waves = snap_channel(sim, mode=2, exposure=55.0)
    img2 = _colorize_scientific(camp_waves, _CAMP_MID, _CAMP_HI, gamma=0.90)

    # Advance into rich dendritic head-to-tail streaming & mound formation (t=44)
    for _ in range(16):
        sim.step(dt=1.0)

    # 4 — Dual-channel composite at 10x (GFP cells + cAMP spiral/target waves)
    gfp_10x = snap_channel(sim, mode=1, exposure=60.0)
    camp_10x = snap_channel(sim, mode=2, exposure=52.0)
    img4 = _composite_fluo(gfp_10x, camp_10x)

    # 1 — Dark-field 20x centered on luminous aggregation mound & branching streams
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.camera_offset = _best_mound_offset(sim, fov_world=256.0)
    df_20x = snap_channel(sim, mode=0, exposure=54.0)
    img1 = apply_cmap(df_20x, "gray", stretch=False)

    # 3 — Polarized Lifeact-GFP chemotaxing amoebae converging into mound (20x)
    gfp_20x = snap_channel(sim, mode=1, exposure=64.0)
    img3 = _colorize_scientific(gfp_20x, _GFP_MID, _GFP_HI, gamma=0.88)

    return [img1, img2, img3, img4]
