"""Showcase images for the lipid_droplet backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import snap_channel, to_gray


def merge_channels(
    bodipy: np.ndarray, dapi: np.ndarray | None = None, membrane: np.ndarray | None = None, gain: float = 1.0,
) -> np.ndarray:
    """False-colour merge: lipid green, DNA blue, cell borders magenta-grey.

    The green ramp is steeper than linear, so a droplet keeps the shading of a sphere
    instead of turning into a flat disc, and only its brightest core tends to white.
    """
    def norm(img: np.ndarray, hi: float) -> np.ndarray:
        return np.clip((to_gray(img).astype(np.float32) - 6.0) / (hi / gain - 6.0), 0.0, 1.0)

    g = norm(bodipy, 225.0)
    rgb = np.stack([0.50 * g ** 2.6, g ** 1.25, 0.42 * g ** 3.0], axis=-1)
    if dapi is not None:
        b = norm(dapi, 175.0)
        rgb += np.stack([0.16 * b ** 1.5, 0.36 * b ** 1.2, 0.95 * b], axis=-1)
    if membrane is not None:
        m = norm(membrane, 230.0)
        rgb += m[..., None] * np.array([0.62, 0.22, 0.50], dtype=np.float32)
    # Highlights roll off instead of clipping
    rgb = np.where(rgb > 0.8, 0.8 + 0.2 * np.tanh((rgb - 0.8) / 0.2), rgb)
    return (rgb * 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 images (512x512 RGB) of the lipid_droplet backend.

    1. Phase contrast at 20x: hepatocytes with refractile droplets and bile canaliculi
    2. BODIPY 493/503 at 10x: lean and steatotic cells side by side
    3. Merge at 20x of droplets, nuclei and cell borders
    4. The same cells after a minute in oleic acid
    """
    from virtual_microscope.backends.lipid_droplet import create_sim

    sim = create_sim(n_cells=25, seed=seed, steatotic_fraction=0.45)

    def merge() -> np.ndarray:
        return merge_channels(*(snap_channel(sim, mode=m, exposure=50.0) for m in (3, 1, 2)))

    bodipy = merge_channels(snap_channel(sim, mode=3, exposure=50.0))
    sim.current_objectiv = 20
    phase = to_gray(snap_channel(sim, mode=0, exposure=50.0))
    before = merge()
    sim.state_devices["Perfusion"] = {"label": "Drug", "state": "4"}
    for _ in range(60):
        sim.step(1.0)
    return [np.repeat(phase[..., None], 3, axis=2), bodipy, before, merge()]
