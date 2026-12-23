"""Showcase images for the spt (single-particle tracking) backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import snap_channel

# Fixed display windows (camera counts shown as black and white), as one would set them in a viewer.
TIRF_WINDOW = (12.0, 175.0)
WIDEFIELD_WINDOW = (22.0, 225.0)


def display_window(frame: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Raw camera frame -> gray RGB with a fixed linear display range (no per-frame stretching)."""
    lo, hi = window
    g = np.clip((frame.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 512x512 RGB images of the spt backend.

    1. 100x TIRF, one 50 ms frame: single molecules on the footprint of a living cell
    2. 100x widefield, same field and moment: the haze of the cell body hides most of them
    3. 40x TIRF: the whole cell, its neighbours, and dye stuck to the glass
    4. 100x TIRF, maximum projection of 10 s: diffusing clouds, tight corrals, transport tracks
    """
    from virtual_microscope.backends.spt import create_sim

    sim = create_sim(seed=seed)
    sim.current_objectiv = 100
    sim.step(2.0)
    tirf = display_window(snap_channel(sim, mode=1, exposure=50.0, intensity=1.0), TIRF_WINDOW)
    wide = display_window(snap_channel(sim, mode=0, exposure=50.0, intensity=1.0), WIDEFIELD_WINDOW)
    sim.current_objectiv = 40
    overview = display_window(snap_channel(sim, mode=1, exposure=50.0, intensity=1.0), TIRF_WINDOW)

    sim.current_objectiv = 100
    mip = snap_channel(sim, mode=1, exposure=50.0, intensity=1.0)
    for _ in range(100):
        sim.step(dt=0.1)
        mip = np.maximum(mip, snap_channel(sim, mode=1, exposure=50.0, intensity=1.0))
    return [tirf, wide, overview, display_window(mip, (25.0, 190.0))]
