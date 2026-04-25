"""Showcase images for the wound_healing backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, snap_channel, GREEN,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of wound_healing.

    1. Brightfield at t=0 — fresh scratch with bright bare-substrate
       stripe + ragged tear edges + debris
    2. Nucleus fluorescence (green) at t=0
    3. Brightfield after stepping — wound closing
    4. Nucleus fluorescence after stepping — migration front

    Uses ``setup_wound_healing`` (not ``create_sim``) so the v1 realism
    overlay (substrate stripe, Becke halo, tear strands, macro debris)
    is installed on the sim.
    """
    from virtual_microscope.backends.wound_healing import setup_wound_healing

    core, sim = setup_wound_healing(
        n_cells=100, seed=seed, wound_width=120, migration_speed=2.0,
    )

    # 1 — Brightfield at t=0 (wound gap visible)
    bf0 = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf0, "gray")

    # 2 — Nucleus fluorescence at t=0
    nuc0 = snap_channel(sim, mode=1, exposure=60.0)
    img2 = apply_color(nuc0, GREEN)

    # 3 — Step to let wound close
    for _ in range(30):
        sim.step(dt=1.0)
    bf_healed = snap_channel(sim, mode=0, exposure=50.0)
    img3 = apply_cmap(bf_healed, "gray")

    # 4 — Nucleus fluorescence after wound closure
    nuc_healed = snap_channel(sim, mode=1, exposure=60.0)
    img4 = apply_color(nuc_healed, GREEN)

    return [img1, img2, img3, img4]
