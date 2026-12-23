"""Showcase images for the volvox backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel

# Pseudo-colours of the two fluorescence channels
_CHL_MID = np.array([255.0, 48.0, 92.0], dtype=np.float32)
_ECM_MID = np.array([64.0, 226.0, 122.0], dtype=np.float32)


def _composite_fluo(chl_gray: np.ndarray, ecm_gray: np.ndarray) -> np.ndarray:
    """Additive merge of chlorophyll (red) and pherophorin (green)."""
    c = np.clip(chl_gray.astype(np.float32) / 238.0, 0.0, 1.0) ** 0.92
    e = np.clip(ecm_gray.astype(np.float32) / 238.0, 0.0, 1.0) ** 0.94
    rgb = (
        c[..., None] * (_CHL_MID * 1.05)[None, None, :]
        + e[..., None] * (_ECM_MID * 0.90)[None, None, :]
    )
    over = np.maximum(rgb - 218.0, 0.0)
    rgb = np.where(rgb > 218.0, 218.0 + 37.0 * np.tanh(over / 37.0), rgb)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def look_at(sim, spheroid, objective: int, height: float = 0.0) -> None:
    """Centre a spheroid in the field; ``height`` = focus above its middle in units of its radius."""
    sim.current_objectiv = objective
    sim.focal_plane = float(spheroid.pos[2] + height * spheroid.radius)
    sim.camera_offset = spheroid.pos[:2] - np.array([sim.viewport_width, sim.viewport_height]) / 2.0


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the volvox backend.

    1. Brightfield, 10x: a drop of pond water with spheroids of all ages
    2. Brightfield, 20x: optical section through a mother with her juveniles
    3. Chlorophyll (red) + pherophorin (green), 20x: focus on the upper cell layer
    4. Brightfield, 20x: juveniles hatching from their mother
    """
    from virtual_microscope.backends.volvox import create_sim

    sim = create_sim(seed=seed)
    sim.step(1.0)
    sim.current_objectiv = 10
    img1 = apply_cmap(snap_channel(sim, mode=0, exposure=50.0), "gray", stretch=False)

    look_at(sim, sim.tracked, 20)
    img2 = apply_cmap(snap_channel(sim, mode=0, exposure=50.0), "gray", stretch=False)

    look_at(sim, sim.tracked, 20, 0.8)
    img3 = _composite_fluo(snap_channel(sim, mode=1, exposure=60.0), snap_channel(sim, mode=2, exposure=60.0))

    mother = sim.tracked
    while mother.brood.inside.all():
        sim.step(0.5)
    sim.step(9.0)
    look_at(sim, mother, 20)
    img4 = apply_cmap(snap_channel(sim, mode=0, exposure=50.0), "gray", stretch=False)
    return [img1, img2, img3, img4]
