"""Showcase images for the spectrophotometer backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import snap_channel


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 images of the spectrophotometer.

    1. Cuvette rack at t=0 (all yellow, full NADH).
    2. Spectrum heatmap at t=0 (bright 340 nm band across all enzyme cuvettes).
    3. Cuvette rack at t=600 s (high-S clear, low-S still yellow).
    4. Spectrum heatmap at t=600 s (340 nm band fades top→bottom by [S]).
    """
    from virtual_microscope.backends.spectrophotometer import create_sim

    # 1 — Rack at t=0 (no snap yet)
    sim1 = create_sim(seed=seed)
    rack_t0 = snap_channel(sim1, mode=0, exposure=50.0)

    # 2 — Spectrum at t=0 (use a fresh sim so step doesn't double-fire)
    sim2 = create_sim(seed=seed)
    spec_t0 = snap_channel(sim2, mode=1, exposure=50.0)

    # 3 — Rack at t=600 s (20 snaps × 30 s/snap)
    sim3 = create_sim(seed=seed)
    for _ in range(20):
        snap_channel(sim3, mode=0, exposure=50.0)
    rack_t600 = snap_channel(sim3, mode=0, exposure=50.0)

    # 4 — Spectrum at t=600 s
    sim4 = create_sim(seed=seed)
    for _ in range(20):
        snap_channel(sim4, mode=1, exposure=50.0)
    spec_t600 = snap_channel(sim4, mode=1, exposure=50.0)

    # Ensure RGB so the gallery thumbs render uniformly
    def _to_rgb(img):
        if img.ndim == 2:
            return np.stack([img, img, img], axis=-1)
        return img

    out = [_to_rgb(rack_t0), _to_rgb(spec_t0), _to_rgb(rack_t600), _to_rgb(spec_t600)]
    del sim1, sim2, sim3, sim4
    return out
