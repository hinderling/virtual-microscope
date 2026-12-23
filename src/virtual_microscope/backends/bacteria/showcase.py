"""Showcase images for the bacteria backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel


def _tint(gray: np.ndarray, rgb: tuple[float, float, float],
          gain: float = 1.0, highlight_boost: float = 0.22) -> np.ndarray:
    """Convert raw uint8 fluorescence frame to authentic microscope false-color RGB
    with soft highlight roll-off toward luminous pale tint (matching real sCMOS)."""
    f = np.clip(gray.astype(np.float32) * gain / 255.0, 0.0, 1.0)
    hi = np.clip((f - 0.68) / 0.32, 0.0, 1.0) ** 1.5 * highlight_boost
    out = np.empty((*gray.shape, 3), dtype=np.uint8)
    for c in range(3):
        val = (f * rgb[c] + hi * (1.0 - rgb[c])) * 255.0
        out[..., c] = np.clip(val, 0, 255).astype(np.uint8)
    return out


def composite(phase: np.ndarray, gfp: np.ndarray, dapi: np.ndarray) -> np.ndarray:
    """Phase contrast with GFP in green and nucleoids in blue."""
    out = (phase.astype(np.float32) * 0.30)[..., None]
    out = out + _tint(gfp, (0.02, 0.78, 0.03), gain=0.80)
    out = out + _tint(dapi, (0.12, 0.38, 1.0), gain=1.0)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 512x512 RGB images of the bacteria backend, all of the same culture.

    1. Phase contrast at 100x: microcolonies on the glass, swimmers above them
    2. The same field in GFP: every clone has its own brightness
    3. Phase contrast after about two generations at 37 °C
    4. The same field as a composite of phase contrast, GFP and DAPI
    """
    from virtual_microscope.backends.bacteria import create_sim

    sim = create_sim(seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 100
    sim._dof = sim._dof_table.get(100, 0.6)
    sim.state_devices["Temperature"] = {"label": "37.0"}

    def grow(seconds):
        for _ in range(int(round(seconds / 0.1))):
            sim.step(dt=0.1)

    grow(6.0)
    phase = snap_channel(sim, mode=0, exposure=50.0, intensity=1.0)
    gfp = snap_channel(sim, mode=1, exposure=50.0, intensity=1.0)
    img1 = apply_cmap(phase, "gray", stretch=False)
    img2 = _tint(gfp, (0.07, 1.0, 0.08))

    grow(38.0)
    phase = snap_channel(sim, mode=0, exposure=50.0, intensity=1.0)
    gfp = snap_channel(sim, mode=1, exposure=50.0, intensity=1.0)
    dapi = snap_channel(sim, mode=2, exposure=50.0, intensity=1.0)
    return [img1, img2, apply_cmap(phase, "gray", stretch=False), composite(phase, gfp, dapi)]
