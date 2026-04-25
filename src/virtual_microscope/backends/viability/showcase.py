"""Showcase images for the viability backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, composite_max, snap_channel, GREEN, RED,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the viability backend.

    Use ~30% dead cells so the PI signal is visibly populated, and target
    the calcein/PI channels by their actual mode_ids (channels 3 and 4
    after register_channel — modes 1/2 are the inherent nucleus/membrane
    channels of the underlying tissue, NOT the viability stains).
    """
    from virtual_microscope.backends.viability import create_sim

    # 30% dead → enough PI-positive nuclei in the showcase frame to read
    # the live/dead distinction at thumbnail resolution.
    sim = create_sim(n_cells=60, seed=seed, live_fraction=0.7)
    info = sim.enable_viability_staining(
        live_fraction=0.7, rng_seed=seed + 1000,
    )
    calcein_mode = info["calcein_mode_id"]
    pi_mode = info["pi_mode_id"]

    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray")

    calcein = snap_channel(sim, mode=calcein_mode, exposure=60.0)
    img2 = apply_color(calcein, GREEN)

    # PI is sparse (only ~30 % of cells dead); bump exposure so the
    # signal lands above thumbnail noise floor without saturating.
    pi = snap_channel(sim, mode=pi_mode, exposure=120.0)
    img3 = apply_color(pi, RED)

    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
