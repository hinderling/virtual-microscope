"""Showcase images for the volvox backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel

# Authentic scientific widefield fluorescence LUTs with gentle highlight roll-off
_CHL_MID = np.array([56.0, 224.0, 88.0], dtype=np.float32)
_CHL_HI = np.array([218.0, 255.0, 198.0], dtype=np.float32)
_ECM_MID = np.array([248.0, 152.0, 44.0], dtype=np.float32)
_ECM_HI = np.array([255.0, 232.0, 172.0], dtype=np.float32)


def _colorize_scientific(
    gray: np.ndarray, mid: np.ndarray, hi: np.ndarray, gamma: float = 0.92
) -> np.ndarray:
    """Map raw 8-bit fluorescence frame to RGB with natural highlight roll-off."""
    norm = np.clip((gray.astype(np.float32) - 1.5) / 236.0, 0.0, 1.0) ** gamma
    peak = np.clip((norm - 0.65) / 0.35, 0.0, 1.0) ** 1.4
    base_rgb = norm[..., None] * mid[None, None, :]
    out = base_rgb * (1.0 - 0.42 * peak[..., None]) + (peak[..., None] * hi[None, None, :]) * 0.42
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _composite_fluo(chl_gray: np.ndarray, ecm_gray: np.ndarray) -> np.ndarray:
    """Balanced additive scientific merge of Chlorophyll (emerald) + Pherophorin ECM (amber)."""
    c = np.clip((chl_gray.astype(np.float32) - 1.5) / 235.0, 0.0, 1.0) ** 0.92
    e = np.clip((ecm_gray.astype(np.float32) - 1.5) / 235.0, 0.0, 1.0) ** 0.94
    rgb = (
        c[..., None] * (_CHL_MID * 1.05)[None, None, :]
        + e[..., None] * (_ECM_MID * 0.90)[None, None, :]
    )
    over = np.maximum(rgb - 218.0, 0.0)
    rgb = np.where(rgb > 218.0, 218.0 + 37.0 * np.tanh(over / 37.0), rgb)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the volvox backend.

    1. Brightfield / DIC (20x, mode 0) — translucent hollow gelatinous ECM
       sphere, sharp equatorial somatic cells with cytoplasmic bridges &
       flagella, defocused hemisphere cells, and stippled daughter colonies
    2. Chlorophyll Autofluorescence (20x, mode 1) — individual glowing
       cup-shaped somatic chloroplasts + stippled glowing daughter colonies
    3. Pherophorin ECM (20x, mode 2) — limb-brightened outer ECM shell,
       3D Voronoi honeycomb compartment lattice, and daughter ECM envelopes
    4. Dual-channel fluorescence merge after 3D rolling & swimming
       (Chlorophyll emerald + Pherophorin ECM amber)
    """
    from virtual_microscope.backends.volvox import create_sim

    sim = create_sim(n_somatic=320, n_gonidia=6, colony_radius=74.0, seed=seed)
    # Frame cleanly at 20x so somatic cells, daughter stippling, and ECM honeycomb read unmistakably
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.focal_plane = 0.0
    sim.camera_offset = np.array([
        sim.colony_pos[0] - sim.viewport_width / 2.0,
        sim.colony_pos[1] - sim.viewport_height / 2.0,
    ])

    # 1 — Brightfield / DIC
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # 2 — Chlorophyll autofluorescence
    chl = snap_channel(sim, mode=1, exposure=52.0)
    img2 = _colorize_scientific(chl, _CHL_MID, _CHL_HI, gamma=0.90)

    # 3 — Pherophorin ECM honeycomb & outer boundary shell
    ecm = snap_channel(sim, mode=2, exposure=52.0)
    img3 = _colorize_scientific(ecm, _ECM_MID, _ECM_HI, gamma=0.92)

    # 4 — Advance 3D rolling & swimming, recenter gently, and composite Chl + ECM
    for _ in range(10):
        sim.step(dt=0.35)
    sim.camera_offset = np.array([
        sim.colony_pos[0] - sim.viewport_width / 2.0,
        sim.colony_pos[1] - sim.viewport_height / 2.0,
    ])
    chl2 = snap_channel(sim, mode=1, exposure=52.0)
    ecm2 = snap_channel(sim, mode=2, exposure=52.0)
    img4 = _composite_fluo(chl2, ecm2)

    return [img1, img2, img3, img4]
