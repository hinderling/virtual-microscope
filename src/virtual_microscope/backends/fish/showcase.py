"""Showcase images for the fish backend: pseudocoloured views of the raw channels."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import snap_channel, to_gray

BLUE, ORANGE, GREEN, WHITE = (42, 104, 255), (255, 104, 36), (64, 255, 84), (205, 214, 222)


def lut(img: np.ndarray, colour, lo: float, hi: float, gamma: float = 0.8) -> np.ndarray:
    """Linear-light pseudocolour between two display limits, as in any image viewer."""
    g = to_gray(img).astype(np.float32)
    t = np.clip((g - lo) / (hi - lo), 0, 1) ** gamma
    return t[..., None] * np.asarray(colour, np.float32)


def add(*layers: np.ndarray) -> np.ndarray:
    """Additive merge of pseudocoloured channels."""
    return np.clip(sum(layers), 0, 255).astype(np.uint8)


def merge(dapi: np.ndarray, red: np.ndarray, green: np.ndarray, dapi_hi: float = 260.0) -> np.ndarray:
    """The usual smFISH figure: DAPI blue, both probe sets on top, cytoplasm just visible."""
    return add(lut(dapi, BLUE, 8, dapi_hi), lut(red, ORANGE, 12, 140), lut(green, GREEN, 14, 150))


def _look(sim, objective: int, focus: float = 0.0, dx: float = 0.0, dy: float = 0.0) -> None:
    sim.current_objectiv = objective
    sim._dof = sim._dof_table.get(objective, 1.5)
    sim.focal_plane = sim.tissue_z + focus
    sim.camera_offset[:] = ((sim.width - sim.viewport_width) / 2 + dx, (sim.height - sim.viewport_height) / 2 + dy)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Four 512x512 RGB panels.

    1. 20x overview: nuclei and membrane stain
    2. 40x two-colour smFISH, single molecules and transcription sites
    3. 40x three-colour merge of the same field
    4. 100x merge of the amplified cell
    """
    from virtual_microscope.backends.fish import create_sim

    sim = create_sim(seed=seed + 7)
    red, green = sim._fish_mode_id, sim._fish_green_mode_id

    def snap(mode: int) -> np.ndarray:
        return snap_channel(sim, mode=mode, exposure=55.0)

    _look(sim, 20)
    p1 = add(lut(snap(1), BLUE, 8, 230), lut(snap(2), WHITE, 8, 190))
    _look(sim, 40)
    d, r, g = snap(1), snap(red), snap(green)
    p2 = add(lut(r, ORANGE, 12, 140), lut(g, GREEN, 14, 150))
    p3 = merge(d, r, g)
    _look(sim, 100, 0.4)
    p4 = merge(snap(1), snap(red), snap(green))
    return [p1, p2, p3, p4]
