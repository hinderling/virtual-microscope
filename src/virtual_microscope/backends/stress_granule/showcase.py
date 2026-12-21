"""Showcase images for the stress_granule backend (crisp 60x G3BP1-GFP + DAPI)."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import (
    composite_add, tint_fluorescence, to_gray,
)

# Realistic high-NA epifluorescence LUTs matching crisp 60x DAPI & G3BP1-GFP
_DAPI_BLUE = (24, 86, 245)
_GFP_GREEN = (18, 255, 36)


def _snap_config(core, channel: str, exposure: float) -> np.ndarray:
    """Select channel via core config group and snap a 512x512 sensor frame."""
    core.setConfig("Channel", channel)
    core.setExposure(exposure)
    return core.snap()


def _tint_dapi_60x(img: np.ndarray) -> np.ndarray:
    """Crisp royal-blue DAPI LUT preserving sharp chromatin & dark circular nucleoli."""
    g = to_gray(img).astype(np.float32)
    t = np.clip((g - 2.0) / 238.0, 0.0, 1.0)
    t_mid = np.power(t, 0.90)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 14.0 * t_mid + 24.0 * (t ** 2.3)
    out[..., 1] = 64.0 * t_mid + 52.0 * (t ** 2.0)
    out[..., 2] = 205.0 * t_mid + 48.0 * (t ** 1.4)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the stress_granule backend.

    1. 40x unstressed baseline (DAPI + diffuse cytoplasmic G3BP1-GFP silhouettes, 0 foci)
    2. 20x stressed G3BP1-GFP overview after arsenite perfusion (Perfusion=Drug)
    3. 40x crisp high-NA G3BP1-GFP solo view resolving irregular perinuclear condensates
    4. 40x dual-channel composite (crisp DAPI blue nuclei with clear dark nucleoli +
       well-defined green cytoplasmic G3BP1 silhouettes + bright irregular stress granules)
    """
    from virtual_microscope.backends.stress_granule import setup_stress_granule

    core, sim = setup_stress_granule(
        n_cells=58,
        seed=seed,
        formation_rate=0.72,
        max_foci_per_cell=36,
        realtime=False,
    )

    # Pick an interior cell to frame ~5-6 spread cells at 40x
    interior = [
        i for i in range(sim.n_cells)
        if sim.alive[i]
        and 120.0 <= sim.cell_centroids[i][0] <= sim.width - 120.0
        and 120.0 <= sim.cell_centroids[i][1] <= sim.height - 120.0
    ]
    focus_xy = (0.0, 0.0)
    if interior:
        center_cell = min(
            interior,
            key=lambda idx: (
                (sim.cell_centroids[idx][0] - sim.width * 0.5) ** 2
                + (sim.cell_centroids[idx][1] - sim.height * 0.5) ** 2
            ),
        )
        focus_xy = (
            float(sim.cell_centroids[center_cell][0]) - sim.width / 2.0,
            float(sim.cell_centroids[center_cell][1]) - sim.height / 2.0,
        )

    # Panel 1 — Unstressed baseline at 40x (diffuse cytoplasmic G3BP1-GFP + crisp DAPI)
    core.setXYPosition(focus_xy[0], focus_xy[1])
    core.setState("Objective", 2)  # 40x
    sg_base = _snap_config(core, "granule-channel", exposure=54.0)
    nuc_base = _snap_config(core, "DAPI", exposure=52.0)
    sg_base_rgb = tint_fluorescence(
        sg_base, _GFP_GREEN, plow=0.5, phigh=99.9, lo_cap=2.5, min_span=190.0, gamma=0.92,
    )
    img1 = composite_add(_tint_dapi_60x(nuc_base), sg_base_rgb)

    # Trigger chemical stress via Perfusion=Drug (state 4) and evolve SG assembly
    core.setState("Perfusion", 4)
    for _ in range(44):
        sim.step(dt=1.0)

    # Panel 2 — 20x overview showing stressed monolayer
    core.setState("Objective", 1)  # 20x
    core.setXYPosition(0.0, 0.0)
    sg20 = _snap_config(core, "granule-channel", exposure=52.0)
    img2 = tint_fluorescence(
        sg20, _GFP_GREEN, plow=0.5, phigh=99.95, lo_cap=2.5, min_span=85.0,
        gamma=0.88, highlight_white=0.22,
    )

    # Re-center on densest stressed cell at 40x for Panels 3 & 4
    if interior:
        hot = max(
            interior,
            key=lambda idx: (
                sum(f["r"] * f["intensity"] for f in sim._sg_cells[idx])
                * float(sim._sg_cell_brightness[idx])
            ),
        )
        hcx, hcy = float(sim.cell_centroids[hot][0]), float(sim.cell_centroids[hot][1])
        core.setXYPosition(hcx - sim.width / 2.0, hcy - sim.height / 2.0)
    core.setState("Objective", 2)  # 40x

    # Panel 3 — 40x crisp G3BP1-GFP solo
    sg40 = _snap_config(core, "granule-channel", exposure=54.0)
    img3 = tint_fluorescence(
        sg40, _GFP_GREEN, plow=0.5, phigh=99.95, lo_cap=2.5, min_span=85.0,
        gamma=0.88, highlight_white=0.24,
    )

    # Panel 4 — 40x dual-channel composite (crisp DAPI + G3BP1-GFP stress granules)
    nuc40 = _snap_config(core, "DAPI", exposure=52.0)
    img4 = composite_add(_tint_dapi_60x(nuc40), img3)

    return [img1, img2, img3, img4]
