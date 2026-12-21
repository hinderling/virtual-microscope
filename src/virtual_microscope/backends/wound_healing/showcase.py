"""Showcase images for the wound_healing backend (scratch wound + SLM laser ablation)."""

from __future__ import annotations

import cv2
import numpy as np
from virtual_microscope._showcase_utils import (
    composite_add,
    snap_channel,
    tint_fluorescence,
    to_gray,
)

# Realistic epifluorescence display LUTs
_DAPI_CYAN = (40, 185, 255)
_ECAD_MAGENTA = (245, 45, 215)


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with crisp Zernike mid-gray dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.4) - 14.0))
    hi = float(min(255.0, np.percentile(f, 99.6) + 12.0))
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    g = np.clip(np.power(t, 1.24) * 236.0 + 6.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _make_ablation_mask(shape: tuple[int, int] = (512, 512)) -> np.ndarray:
    """Build an organic SLM laser-ablation micro-wound mask (central circular/oval spot)."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (82, 68), -14.0, 0.0, 360.0, 255, -1)
    return mask


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of wound_healing.

    1. Phase-contrast fresh vertical scratch wound in a dense epithelial
       monolayer (t=0, organic scalloped margins, bare polystyrene micro-scratches,
       bright phase halos, and protruding leader lamellipodia).
    2. Phase-contrast immediately after SLM laser micro-ablation on a confluent
       monolayer (custom oval micro-wound cut via core.setSLMImage +
       core.displaySLMImage, showing crisp laser-cut margin & transient debris).
    3. Phase-contrast during progressive closure of the SLM-ablated micro-wound
       (surrounding leader cells polarized radially inward with lamellipodia).
    4. DAPI + E-cadherin fluorescence merge of the migrating epithelial sheet
       closing the SLM-ablated wound.
    """
    from virtual_microscope.backends.wound_healing import (
        create_sim,
        setup_wound_healing,
    )

    # 1 — Dense phase-contrast classic scratch wound with emerging leader fronts
    sim_scratch = create_sim(
        n_cells=280,
        seed=seed,
        wound_width=146,
        migration_speed=3.0,
        internal_scale=4,
    )
    for _ in range(7):
        sim_scratch.step(dt=1.0)
    bf0 = snap_channel(sim_scratch, mode=0, exposure=55.0)
    img1 = _format_phase_contrast(bf0)
    del sim_scratch

    # 2 — SLM Laser Ablation on a confluent monolayer via standard UniMMCore SLM API
    # Immediately after UV pulse: abundant lysed cell ghosts, refractive blebs, and granular debris
    core, sim = setup_wound_healing(
        n_cells=240,
        seed=seed + 1,
        wound_width=0,
        confluent=True,
        migration_speed=3.2,
        realtime=False,
    )
    mask = _make_ablation_mask((512, 512))
    core.setSLMImage("SLM", mask)
    core.displaySLMImage("SLM")

    core.setConfig("Channel", "phase-contrast")
    core.setExposure(55.0)
    bf_ablate0 = core.snap()
    img2 = _format_phase_contrast(bf_ablate0)

    # 3 — Mid-closure (~20 steps): debris visibly drifted, defocused into soft
    # out-of-focus bokeh halos, and fading while leader cells extend lamellipodia inward
    for _ in range(20):
        sim.step(dt=1.0)
    core.setConfig("Channel", "phase-contrast")
    core.setExposure(55.0)
    bf_ablate_mid = core.snap()
    img3 = _format_phase_contrast(bf_ablate_mid)

    # 4 — Advanced closure (~44 steps total): debris cleared/faded, DAPI + E-cadherin merge
    for _ in range(24):
        sim.step(dt=1.0)
    core.setConfig("Channel", "DAPI")
    core.setExposure(100.0)
    nuc_mig = core.snap()
    core.setConfig("Channel", "membrane")
    core.setExposure(100.0)
    mem_mig = core.snap()
    nuc_rgb = tint_fluorescence(nuc_mig, _DAPI_CYAN, phigh=99.7, lo_cap=9.0)
    mem_rgb = tint_fluorescence(mem_mig, _ECAD_MAGENTA, phigh=99.7, lo_cap=9.0)
    img4 = composite_add(nuc_rgb, mem_rgb)

    return [img1, img2, img3, img4]
