"""Showcase images for the fucci backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap, apply_color, composite_max, snap_channel, RED, GREEN,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the fucci backend.

    Both FUCCI channels are NUCLEAR (Cdt1 and Geminin are NLS-fusion proteins).
    1. Brightfield — tissue monolayer
    2. mCherry-Cdt1 (red) — G1 phase nuclei bright
    3. mVenus-Geminin (green) — S/G2/M phase nuclei bright
    4. Composite: red G1 + green S/G2/M (yellow = early S overlap)
    """
    # Use create_sim + manual enable_fucci_reporter (no core) so the
    # showcase can drive sim.mode directly without _update_mode() resetting
    # it. We need to register the FUCCI extra channels manually here, but
    # since no core is available we just call _render_fucci_*_full() and
    # snap them directly via mode IDs that we know FucciSim assigns.
    from virtual_microscope.backends.fucci import create_sim

    sim = create_sim(n_cells=60, seed=seed)
    sim.enable_fucci_reporter(
        g1_duration=30, s_duration=15, g2_duration=10, m_duration=8,
        core=None,
    )
    # Manually register the FUCCI extra channels (no core = enable_fucci
    # skips them). We only need them in _extra_channels so _render_for_mode
    # can find them by mode id.
    geminin_img = sim._render_fucci_geminin_full()
    sim._geminin_mode_id = sim.add_channel(
        "mVenus-Geminin", geminin_img,
        filter_label="TagGFP2(483/506)", led_label="GREEN",
    )
    sim._render_hooks[sim._geminin_mode_id] = sim._render_fucci_geminin_full
    cdt1_img = sim._render_fucci_cdt1_full()
    sim._cdt1_mode_id = sim.add_channel(
        "mCherry-Cdt1", cdt1_img,
        filter_label="mScarlet3(569/582)", led_label="ORANGE",
    )
    sim._render_hooks[sim._cdt1_mode_id] = sim._render_fucci_cdt1_full

    # Run more steps for good phase distribution
    for _ in range(25):
        sim.step(dt=1.0)

    # 1 — Brightfield tissue
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray")

    # 2 — mCherry-Cdt1 (red hot LUT) — G1 cells bright
    rfp = snap_channel(sim, mode=sim._cdt1_mode_id, exposure=60.0)
    img2 = apply_color(rfp, RED)

    # 3 — mVenus-Geminin (green hot LUT) — S/G2/M cells bright (NUCLEAR)
    gfp = snap_channel(sim, mode=sim._geminin_mode_id, exposure=60.0)
    img3 = apply_color(gfp, GREEN)

    # 4 — Composite: red + green + yellow mix (proper FUCCI dual reporter)
    img4 = composite_max(img2, img3)

    return [img1, img2, img3, img4]
