"""Showcase images for the reaction_diffusion backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel, to_gray

MIND_GREEN = (70, 255, 120)
MINE_MAGENTA = (255, 70, 215)


def two_colour(mind: np.ndarray, mine: np.ndarray) -> np.ndarray:
    """MinD-GFP in green, MinE-mScarlet in magenta, with fixed display limits (no flicker in movies)."""
    out = np.zeros((*to_gray(mind).shape, 3), np.float32)
    for img, colour, lo, hi in ((mind, MIND_GREEN, 14.0, 215.0), (mine, MINE_MAGENTA, 16.0, 225.0)):
        x = np.clip((to_gray(img).astype(np.float32) - lo) / (hi - lo), 0.0, 1.0) ** 0.9
        out += x[..., None] * np.array(colour, np.float32)
    return np.clip(out + 3.0, 0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Four 512x512 RGB views of Min protein patterns on a supported lipid bilayer.

    1. Travelling waves, 10x, MinD-GFP in TIRF.
    2. Spirals, 20x, two colours: MinE chasing MinD.
    3. The same kind of waves without any label: interference reflection, 40x, at a hole in the bilayer.
    4. Dividing MinE spots invading fresh membrane, 10x.
    """
    from virtual_microscope.backends.reaction_diffusion import create_sim

    def view(preset, objective, seconds, offset=(0, 0)):
        sim = create_sim(preset=preset, seed=seed)
        sim.auto_step = False
        sim.current_objectiv = objective
        sim.camera_offset = sim.camera_offset + np.array(offset, dtype=float)
        for _ in range(seconds):
            sim.step(dt=1.0)
        return sim

    waves = view("waves", 10, 4)
    spirals = view("spirals", 20, 6)
    hole = view("waves", 40, 6)
    # Centre the stage on the largest hole.
    y, x = np.unravel_index(int(np.argmin(hole.membrane.edge)), hole.membrane.edge.shape)
    hole.camera_offset = np.array([x - 256.0 + 24.0, y - 256.0 - 18.0])
    spots = view("mitosis", 10, 12)
    return [
        gray_to_rgb(snap_channel(waves, mode=1, exposure=60.0), stretch=False),
        two_colour(snap_channel(spirals, mode=1, exposure=50.0), snap_channel(spirals, mode=2, exposure=50.0)),
        gray_to_rgb(snap_channel(hole, mode=0, exposure=60.0), stretch=False),
        gray_to_rgb(snap_channel(spots, mode=2, exposure=75.0), stretch=False),
    ]
