"""lipid_droplet backend for virtual-microscope (LipidDropletSim + lipid droplets).

Realism v3 (2026-04-25, scoped to backends/lipid_droplet/__init__.py):
The base ``LipidDropletSim._render_lipid_droplets_full`` produced perfectly
flat, geometric droplets on a pitch-black background. Real BODIPY 493/503
hepatocyte images show:

  - Diffuse cytoplasmic green from incomplete lipid partitioning + ER
    membrane staining (Qiu & Simon 2017 PMC5448404; Listenberger et al.).
  - Lipofuscin autofluorescence puncta — a well-known confound at the
    BODIPY emission wavelength in hepatocytes.
  - Bright peripheral phospholipid-monolayer rim with a slightly dimmer
    triglyceride core in larger droplets.
  - Diffuse out-of-focus halos from droplets in adjacent Z planes
    (epifluorescence, hepatocytes are 20-30 µm thick).
  - Sub-droplet shot noise / texture, not perfectly uniform fill.

This fix wraps the sim's render hook from ``setup_lipid_droplet`` so the
upstream sim file stays untouched (other parallel agents are editing
shared voronoi files).
"""

BACKEND_INFO = {
    "description": "Simulates intracellular lipid droplets stained with BODIPY for hepatic steatosis studies. Features steatotic and normal cell populations with temperature and perfusion.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion"],
    "specimen": "Hepatocytes with intracellular lipid droplets",
    "modality": "Phase-contrast + epifluorescence",
    "experiment_guide": (
        "Observe intracellular lipid droplets stained with BODIPY in a hepatocyte "
        "monolayer. A configurable fraction of cells are steatotic (fatty) with "
        "abundant large droplets. Track lipid accumulation over time. Temperature "
        "affects metabolic rate; perfusion delivers lipogenic or lipolytic drugs."
    ),
    "device_effects": {
        "Temperature": "Higher temperature increases lipid metabolism rate",
        "Perfusion": "Delivers oleic acid (lipogenic) or forskolin (lipolytic) to modulate steatosis",
    },
    "key_parameters": {
        "n_cells": "Number of hepatocytes (default 25)",
        "steatotic_fraction": "Fraction of steatotic cells (default 0.4)",
    },
}

from pathlib import Path

import cv2
import numpy as np

from virtual_microscope.backends.lipid_droplet.sim import LipidDropletSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=25, seed=42, steatotic_fraction=0.4, normal_n_range=(1, 5), steatotic_n_range=(15, 40), radius_range=(3.0, 8.0), width=512, height=512, internal_scale=4) -> LipidDropletSim:
    """Create a LipidDropletSim for lipid droplet imaging."""
    return LipidDropletSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.3,
        internal_scale=internal_scale,
        textured_nuclei=True,
    )


def _install_realistic_bodipy_render(sim: LipidDropletSim) -> None:
    """Wrap sim's BODIPY render hook with cytoplasm + lipofuscin + OOF halos.

    Adds the realism layers documented in the module docstring without
    touching ``backends/lipid_droplet/sim.py``. The wrapper:

      1. Pre-bakes a per-cell diffuse cytoplasm mask (Gaussian-feathered
         fill of each ``cell_polygon``), brighter for steatotic cells.
      2. Pre-samples lipofuscin spots inside each cell (sub-droplet
         puncta scattered in the cytoplasm).
      3. On every render call, builds the BODIPY frame as
            background_AF + diffuse_cytoplasm + lipofuscin
            + per-droplet (OOF halo + rim + dimmed core + noise),
         then applies the existing PSF blur.
    """
    from scipy.ndimage import gaussian_filter

    if not hasattr(sim, "_ld_cells"):
        return  # enable_lipid_droplets() was never called — nothing to wrap

    s = sim.internal_scale
    H_int, W_int = sim._ih, sim._iw
    rng = np.random.default_rng(int(sim.seed) + 9133)

    # ---- 1. Diffuse cytoplasmic background, baked once ----
    # Real BODIPY hepatocytes have a smoothly varying cytoplasmic glow
    # without sharp polygon-shaped intensity steps. We feather aggressively
    # AND add a low-frequency intra-cell intensity gradient so the
    # background reads as biological haze rather than tiled fills.
    cyto_buf = np.zeros((H_int, W_int), dtype=np.float32)
    cell_masks = []  # list of (cell_idx, contour_int, is_steatotic)
    for i in range(sim.n_cells):
        if i >= len(sim.cell_polygons):
            continue
        poly = sim.cell_polygons[i]
        if poly is None or len(poly) < 3:
            continue
        contour_int = np.round(np.asarray(poly) * s).astype(np.int32)
        cell_mask = np.zeros((H_int, W_int), dtype=np.uint8)
        cv2.fillPoly(cell_mask, [contour_int], 1)
        is_st = bool(sim._ld_steatotic[i]) if i < len(sim._ld_steatotic) else False
        # Slightly compressed steatotic vs normal range so polygon-step
        # at cell boundaries is less obvious after feathering.
        base = rng.uniform(26.0, 38.0) if is_st else rng.uniform(16.0, 24.0)
        cyto_buf += cell_mask.astype(np.float32) * base
        cell_masks.append((i, contour_int, is_st))

    # Add a low-frequency cytoplasm texture (Perlin-like via gaussian
    # blur of noise) so the diffuse stain isn't perfectly flat.
    if cyto_buf.max() > 0:
        cyto_noise = rng.normal(0.0, 1.0, cyto_buf.shape).astype(np.float32)
        cyto_noise = gaussian_filter(cyto_noise, sigma=max(3.0, 4.0 * s))
        # Normalise then modulate by ±25 % of local cytoplasm intensity.
        if np.abs(cyto_noise).max() > 0:
            cyto_noise = cyto_noise / np.abs(cyto_noise).max()
        cyto_buf = cyto_buf * (1.0 + 0.25 * cyto_noise)

    # Heavy edge feather so polygon shape is fully dissolved (was 2.0*s,
    # now 3.5*s) — prevents the hexagonal-tile look at 10x.
    cyto_buf = gaussian_filter(cyto_buf, sigma=max(1.5, 3.5 * s))

    # ---- 2. Lipofuscin autofluorescence puncta, baked once ----
    # Bumped count (was 2-6 + 3 for steatotic) and brightness so puncta
    # read at 10x — the speckled background is a recognisable hepatocyte
    # tell in real BODIPY images.
    lipo_buf = np.zeros((H_int, W_int), dtype=np.float32)
    for i, contour_int, is_st in cell_masks:
        n_lipo = int(rng.integers(4, 9) + (4 if is_st else 0))
        cx, cy = float(sim.centers[i, 0]), float(sim.centers[i, 1])
        nuc_r = float(sim.nucleus_radii[i]) if hasattr(sim, "nucleus_radii") else 8.0
        cell_r_est = float(np.sqrt(sim.cell_areas[i] / np.pi)) if hasattr(sim, "cell_areas") else 25.0
        for _ in range(n_lipo):
            angle = float(rng.uniform(0, 2 * np.pi))
            r_place = float(rng.uniform(nuc_r * 1.05, max(nuc_r * 1.2, cell_r_est * 0.85)))
            lx = float(np.clip(cx + r_place * np.cos(angle), 2, sim.width - 2))
            ly = float(np.clip(cy + r_place * np.sin(angle), 2, sim.height - 2))
            lx_i = int(round(lx * s))
            ly_i = int(round(ly * s))
            r_i = max(1, int(round(rng.uniform(0.7, 1.6) * s)))
            intens = float(rng.uniform(60.0, 110.0))
            cv2.circle(lipo_buf, (lx_i, ly_i), r_i, intens, -1)

    # Slight blur on lipofuscin so it doesn't look pixel-blocky.
    lipo_buf = gaussian_filter(lipo_buf, sigma=max(0.7, 0.3 * s))

    # Stash baked layers on the sim so render hook is fast.
    sim._bodipy_cyto_buf = cyto_buf
    sim._bodipy_lipo_buf = lipo_buf

    # Cache PSF sigma for reuse.
    sigma_internal = float(getattr(sim, "_ld_sigma_internal", max(1.0, 0.4 * s)))

    def _render_bodipy_v3() -> np.ndarray:
        """Composite: AF background + cytoplasm + lipofuscin + droplets."""
        buf = np.zeros((H_int, W_int), dtype=np.float32)

        # 0. Faint diffuse autofluorescence baseline (whole frame).
        buf += rng.uniform(2.5, 5.5)

        # 1. Per-cell diffuse cytoplasmic BODIPY (baked).
        buf += sim._bodipy_cyto_buf

        # 2. Lipofuscin puncta (baked).
        buf += sim._bodipy_lipo_buf

        # 3. Out-of-focus halos — wide, dim copies of each droplet.
        # Real epifluorescence picks up LDs in adjacent Z planes; halos
        # are ~2× radius and ~15-25 % core intensity.
        oof_buf = np.zeros((H_int, W_int), dtype=np.float32)
        for cell_droplets in sim._ld_cells:
            for ld in cell_droplets:
                lx_i = int(round(ld["x"] * s))
                ly_i = int(round(ld["y"] * s))
                r_i = max(2, int(round(ld["r"] * s)))
                if not (0 <= lx_i < W_int and 0 <= ly_i < H_int):
                    continue
                halo_r = int(r_i * 2.2)
                halo_i = float(ld["intensity"]) * 0.20
                cv2.circle(oof_buf, (lx_i, ly_i), halo_r, halo_i, -1)
        # Heavy blur on the halos — they are out of focus by definition.
        oof_buf = gaussian_filter(oof_buf, sigma=max(2.0, 1.5 * s))
        buf += oof_buf

        # 4. In-focus droplets with rim + dimmed core + per-droplet noise.
        droplet_buf = np.zeros((H_int, W_int), dtype=np.float32)
        for cell_droplets in sim._ld_cells:
            for ld in cell_droplets:
                lx_i = int(round(ld["x"] * s))
                ly_i = int(round(ld["y"] * s))
                r_i = max(2, int(round(ld["r"] * s)))
                if not (0 <= lx_i < W_int and 0 <= ly_i < H_int):
                    continue
                core_intensity = float(ld["intensity"])
                # Phospholipid monolayer fluoresces brighter than the
                # neutral-lipid core: render core slightly dimmed
                # (~85 %) then overlay a brighter rim at full intensity.
                core_dimmed = core_intensity * 0.85
                cv2.circle(droplet_buf, (lx_i, ly_i), r_i, core_dimmed, -1)
                if r_i >= 4:
                    rim_intensity = min(255.0, core_intensity * 1.15)
                    rim_thickness = max(1, r_i // 5)
                    cv2.circle(droplet_buf, (lx_i, ly_i), r_i,
                               rim_intensity, rim_thickness)

        # Per-pixel speckle inside droplet regions: scale shot noise with
        # local intensity so flat fills become slightly textured.
        if droplet_buf.max() > 0:
            speckle = rng.normal(0.0, 1.0, droplet_buf.shape).astype(np.float32)
            droplet_buf = droplet_buf + speckle * np.sqrt(np.maximum(droplet_buf, 0.0)) * 0.6

        buf += droplet_buf

        # 5. PSF blur (mild) to glue everything and soften droplet edges.
        if buf.max() > 0:
            buf = gaussian_filter(buf, sigma=sigma_internal)

        # Whole-frame Poisson-like read noise so background isn't dead-flat.
        buf += rng.normal(0.0, 1.5, buf.shape).astype(np.float32)

        img_g = np.clip(buf, 0, 255).astype(np.uint8)
        return cv2.merge([img_g, img_g, img_g])

    # Replace the hook so DynamicVoronoiSim's lazy renderer picks it up
    # on every tissue invalidation. Also overwrite the static cached
    # image so the first snap (before any step) shows the new look.
    sim._render_hooks[sim._ld_mode_id] = _render_bodipy_v3
    sim._extra_channels[sim._ld_mode_id]["image"] = _render_bodipy_v3()


def setup_lipid_droplet(n_cells=25, seed=42, steatotic_fraction=0.4, normal_n_range=(1, 5), steatotic_n_range=(15, 40), radius_range=(3.0, 8.0), **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, steatotic_fraction=steatotic_fraction, normal_n_range=normal_n_range, steatotic_n_range=steatotic_n_range, radius_range=radius_range)
    core = load_cfg(sim, Path(__file__).parent / "lipid_droplet.cfg")
    sim.enable_lipid_droplets(
        core=core,
        normal_n_range=normal_n_range,
        steatotic_n_range=steatotic_n_range,
        steatotic_fraction=steatotic_fraction,
        radius_range=radius_range,
        intensity_mean=210.0,
        intensity_std=25.0,
    )
    _install_realistic_bodipy_render(sim)
    return core, sim
