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


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the bacteria backend.

    1. Phase contrast (100x agarose pad) — growing E. coli microcolonies with
       dark phase-dense rods, luminous halos, and dividing septa
    2. GFP fluorescence (green) — cytoplasmic GFP rods on a clean dark floor
    3. Grown & dividing microcolonies (phase contrast after growth at 37°C)
    4. Composite: phase contrast + GFP (green) + DAPI nucleoids (blue-cyan)
    """
    from virtual_microscope.backends.bacteria import create_sim

    sim = create_sim(n_cells=30, seed=seed, world_size=512, internal_scale=4)
    sim.auto_step = False
    sim.current_objectiv = 100
    sim._dof = sim._dof_table.get(100, 0.6)

    # Organic asymmetric microcolony placement across the 100x FOV (64 um):
    # hero colony upper-left/center, medium colonies lower-right & lower-left,
    # and an emerging cluster upper-right
    cx0, cy0 = sim.width * 0.5, sim.height * 0.5
    sim.seed_microcolonies(
        centers=[
            (cx0 - 9.0, cy0 - 7.0),
            (cx0 + 13.0, cy0 + 9.0),
            (cx0 - 14.0, cy0 + 15.0),
            (cx0 + 15.0, cy0 - 15.0),
            (cx0 + 1.0, cy0 + 19.0),
        ],
        growth_steps=82,
        dt=1.0,
        temperature=37.0,
    )

    # 1 — Phase contrast (t = 0)
    bf = snap_channel(sim, mode=0, exposure=50.0, intensity=1.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # 2 — Cytoplasmic GFP fluorescence (t = 0, green)
    gfp = snap_channel(sim, mode=1, exposure=55.0, intensity=1.0)
    img2 = _tint(gfp, (0.07, 1.0, 0.08), gain=1.04)

    # 3 — Grown & dividing microcolonies (advance at 37°C)
    sim.state_devices["Temperature"] = {"label": "37.0"}
    for _ in range(28):
        sim.step(dt=1.0)
    bf_grown = snap_channel(sim, mode=0, exposure=50.0, intensity=1.0)
    img3 = apply_cmap(bf_grown, "gray", stretch=False)

    # 4 — Multi-channel composite: subtle phase + emerald GFP + vivid blue DAPI nucleoids
    gfp_grown = snap_channel(sim, mode=1, exposure=50.0, intensity=1.0)
    dapi_grown = snap_channel(sim, mode=2, exposure=55.0, intensity=1.0)
    phase_base = (bf_grown.astype(np.float32) * 0.28)[..., None]
    gfp_rgb = _tint(gfp_grown, (0.02, 0.78, 0.03), gain=0.88).astype(np.float32)
    dapi_rgb = _tint(dapi_grown, (0.12, 0.38, 1.0), gain=1.10).astype(np.float32)
    img4 = np.clip(phase_base + gfp_rgb + dapi_rgb, 0.0, 255.0).astype(np.uint8)

    return [img1, img2, img3, img4]
