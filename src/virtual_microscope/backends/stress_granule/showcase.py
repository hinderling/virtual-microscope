"""Showcase images for the stress_granule backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import composite_add, to_gray

# Realistic epifluorescence LUTs matching widefield DAPI (deep royal blue) and G3BP1-GFP (emerald green)
_DAPI_BLUE = (22, 82, 248)
_GFP_GREEN = (24, 255, 52)


def _format_phase_contrast(img: np.ndarray) -> np.ndarray:
    """Format phase-contrast frame with clean mid-gray dynamic range."""
    f = to_gray(img).astype(np.float32)
    lo = float(max(0.0, np.percentile(f, 0.5) - 20.0))
    hi = float(min(255.0, np.percentile(f, 99.5) + 14.0))
    if hi <= lo:
        hi = lo + 1.0
    g = np.clip((f - lo) / (hi - lo) * 235.0 + 10.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _tint_fluorescence(
    img: np.ndarray,
    color: tuple[int, int, int],
    phigh: float = 99.9,
    gamma: float = 1.0,
    highlight_white: float = 0.0,
) -> np.ndarray:
    """Map bright-on-dark fluorescence sensor data directly to an RGB LUT."""
    f = to_gray(img).astype(np.float32)
    # Preserve natural sCMOS dark floor instead of clipping background to flat 0
    lo = float(min(2.5, np.percentile(f, 0.5)))
    hi = float(max(np.percentile(f, phigh), lo + 85.0))
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        norm = np.power(norm, gamma)
    out = np.empty((*f.shape, 3), dtype=np.float32)
    out[..., 0] = norm * color[0]
    out[..., 1] = norm * color[1]
    out[..., 2] = norm * color[2]
    # Subtle hot-core luminance bloom on peak granule centers (matches real GFP displays)
    if highlight_white > 0.0:
        hot = np.clip((norm - 0.80) / 0.20, 0.0, 1.0) ** 1.5
        out[..., 0] += hot * (255.0 - color[0]) * highlight_white
        out[..., 2] += hot * (255.0 - color[2]) * highlight_white * 0.55
    return np.clip(out, 0, 255).astype(np.uint8)


def _snap_config(core, channel: str, exposure: float) -> np.ndarray:
    """Select channel via core config group and snap a 512x512 sensor frame."""
    core.setConfig("Channel", channel)
    core.setExposure(exposure)
    return core.snap()


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the stress_granule backend.

    1. 20× phase-contrast epithelial monolayer
    2. 20× G3BP1-GFP epifluorescence after arsenite stress (Perfusion=Drug):
       diffuse polygonal cytoplasm, dark oval nuclear cutouts, perinuclear puncta
    3. 40× zoomed G3BP1-GFP view resolving heterogeneous irregular perinuclear
       stress granules, cytoplasmic granularity, and nuclear exclusion
    4. 40× dual-channel composite (DAPI blue nuclei + G3BP1-GFP green granules)
    """
    from virtual_microscope.backends.stress_granule import setup_stress_granule

    core, sim = setup_stress_granule(
        n_cells=55,
        seed=seed,
        formation_rate=0.55,
        max_foci_per_cell=30,
        realtime=False,
    )

    # Trigger chemical stress via Perfusion=Drug (state 4) and evolve SG assembly
    core.setState("Perfusion", 4)
    for _ in range(44):
        sim.step(dt=1.0)

    # Panels 1 & 2 at 20× overview (~15 cells across viewport)
    core.setState("Objective", 1)  # 20×
    core.setXYPosition(0.0, 0.0)

    bf20 = _snap_config(core, "phase-contrast", exposure=55.0)
    img1 = _format_phase_contrast(bf20)

    sg20 = _snap_config(core, "granule-channel", exposure=52.0)
    img2 = _tint_fluorescence(sg20, _GFP_GREEN, phigh=99.95, gamma=0.90, highlight_white=0.35)

    # Panels 3 & 4 at 40× (~4-5 stressed cells centered near a dense SG cluster)
    interior = [
        i for i in range(sim.n_cells)
        if sim.alive[i]
        and 120.0 <= sim.cell_centroids[i][0] <= sim.width - 120.0
        and 120.0 <= sim.cell_centroids[i][1] <= sim.height - 120.0
    ]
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
    core.setState("Objective", 2)  # 40×

    sg40 = _snap_config(core, "granule-channel", exposure=54.0)
    img3 = _tint_fluorescence(sg40, _GFP_GREEN, phigh=99.95, gamma=0.90, highlight_white=0.38)

    nuc40 = _snap_config(core, "DAPI", exposure=52.0)
    nuc40_rgb = _tint_fluorescence(nuc40, _DAPI_BLUE, phigh=99.7, gamma=1.05)
    img4 = composite_add(nuc40_rgb, img3)

    return [img1, img2, img3, img4]
