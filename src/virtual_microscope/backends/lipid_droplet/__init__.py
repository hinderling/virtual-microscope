"""lipid_droplet backend for virtual-microscope (LipidDropletSim + lipid droplets).

Realism v5 (2026-04-25, scoped to backends/lipid_droplet/__init__.py):
The v3-v4 wrapper made cytoplasm visibly bright (16-38 cnt baseline)
under the assumption that BODIPY had a diffuse fill component. That was
wrong for BODIPY 493/503 specifically — Qiu & Simon 2017 (PMC5448404)
explicitly state the dye is "virtually non-fluorescent in water or
other polar solvents", which is the whole reason it's preferred over
Nile Red for LD work. Real BODIPY 493/503 hepatocyte images show:

  - Near-zero / dark cytoplasm (mean ~5-15 cnt on uint8 scale), so the
    droplets pop as bright punctate structures on a dark field with a
    contrast ratio of 10:1 or better (Listenberger 2016 Curr Protocols
    Cell Biol; Walther & Farese 2012 Annu Rev Biochem; Spangenburg
    2011 PMC3180081 intramuscular LDs).
  - Sparse autofluorescence (lipofuscin / mitochondrial flavins) in
    aged or primary hepatocytes — but well-controlled BODIPY assays
    minimise this; HepG2 / 3T3-L1 cell-line images show essentially no
    autofluorescence puncta. v3-v4 oversold this.
  - Punctate bright disks (microvesicles 1-3 µm, intermediate 3-9 µm,
    macrovesicles > 9 µm — Qiu & Simon 2017). Steatotic cells routinely
    show 30-100+ visible LDs at 100x; v3-v4 was placing 4-10 due to
    over-aggressive macrovesicular sizing collapsing the rejection
    sampler.
  - Bright peripheral phospholipid-monolayer rim with a slightly dimmer
    triglyceride core in larger droplets — keep this from v2-v3, it is
    correct.
  - Per-frame camera grain. v3-v4 added grain at internal scale, which
    gets damped ~4x by the bilinear downsample (per the fucci /
    stress_granule audits). bodipy-channel skips OpticalPipeline like
    every other DV-wrapper extra channel; v5 adds a ``_finalize_output``
    override on LipidDropletSim so viewport-scale FPN + shot noise +
    DC pedestal land on the camera frame.

v5 changes scoped to this file: cytoplasm fill 5-10x dimmer, lipofuscin
2-4x sparser/dimmer, OOF halo 30% dimmer (still present, hepatocytes
are 20 µm thick), default ``macrovesicular_fraction`` lowered from 0.5
to 0.15 in setup_lipid_droplet so steatotic cells get a many-tiny-LDs
look (microvesicular steatosis dominates in real disease early-stage).
The proper viewport-scale grain pipeline lives in sim.py
``_finalize_output``.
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
    """Install the v5 BODIPY render: dim cytoplasm, sparse autofluorescence,
    out-of-focus halos, in-focus droplets with rim + dimmed core.

    BODIPY 493/503 is environmentally quenched in polar solvents — the
    cytoplasm should read as essentially dark, with droplets popping at
    a 10:1+ contrast ratio. v3-v4 over-rendered the cytoplasm fill;
    this v5 wrapper keeps the layered composition but pulls cytoplasm
    intensity down ~5-10x and reduces lipofuscin so the dye's
    selectivity is visible. Per-pixel camera grain is now applied at
    viewport scale in ``LipidDropletSim._finalize_output`` (DV-wrapper
    extra-channel pattern, see fucci / stress_granule lessons in
    skills/realism-audit.md).
    """
    from scipy.ndimage import gaussian_filter

    if not hasattr(sim, "_ld_cells"):
        return  # enable_lipid_droplets() was never called — nothing to wrap

    s = sim.internal_scale
    H_int, W_int = sim._ih, sim._iw
    rng = np.random.default_rng(int(sim.seed) + 9133)

    # ---- 1. Cytoplasmic BODIPY: minimal, near-baseline ----
    # Qiu & Simon 2017 (PMC5448404): "virtually non-fluorescent in water
    # or other polar solvents". Real BODIPY images show cytoplasm at
    # ~5-12 cnt on uint8 scale — barely above background. Steatotic
    # cells get a slight bump because diffuse ER lipid is present, but
    # not the 26-38 cnt v3-v4 fill that drowned the punctate signal.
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
        # 5-9 cnt for normal cells, 7-12 cnt for steatotic — within the
        # "minimal cytoplasmic background" range published in real BODIPY
        # protocols.
        base = rng.uniform(7.0, 12.0) if is_st else rng.uniform(5.0, 9.0)
        cyto_buf += cell_mask.astype(np.float32) * base
        cell_masks.append((i, contour_int, is_st))

    # Low-frequency cytoplasm texture: still want some intra-cell
    # variation so the dim fill doesn't look painted-on.
    if cyto_buf.max() > 0:
        cyto_noise = rng.normal(0.0, 1.0, cyto_buf.shape).astype(np.float32)
        cyto_noise = gaussian_filter(cyto_noise, sigma=max(3.0, 4.0 * s))
        if np.abs(cyto_noise).max() > 0:
            cyto_noise = cyto_noise / np.abs(cyto_noise).max()
        cyto_buf = cyto_buf * (1.0 + 0.25 * cyto_noise)

    # Heavy edge feather so polygon shape is fully dissolved.
    cyto_buf = gaussian_filter(cyto_buf, sigma=max(1.5, 3.5 * s))

    # ---- 2. Lipofuscin autofluorescence puncta — sparse and dim ----
    # Real well-controlled BODIPY assays (HepG2, 3T3-L1, primary
    # cultures < 1 week) show very little autofluorescence. v3-v4
    # placed 4-13 puncta per cell at 60-110 cnt — visible enough to
    # be confused with real LDs. v5: 0-3 puncta per cell at 30-55 cnt,
    # only on a fraction of cells so it reads as a per-cell variant
    # rather than a uniform speckle texture.
    lipo_buf = np.zeros((H_int, W_int), dtype=np.float32)
    for i, contour_int, is_st in cell_masks:
        if rng.random() > 0.45:  # only ~45% of cells show any AF puncta
            continue
        n_lipo = int(rng.integers(0, 3) + (1 if is_st else 0))
        if n_lipo <= 0:
            continue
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
            r_i = max(1, int(round(rng.uniform(0.6, 1.2) * s)))
            intens = float(rng.uniform(30.0, 55.0))
            cv2.circle(lipo_buf, (lx_i, ly_i), r_i, intens, -1)

    lipo_buf = gaussian_filter(lipo_buf, sigma=max(0.7, 0.3 * s))

    sim._bodipy_cyto_buf = cyto_buf
    sim._bodipy_lipo_buf = lipo_buf

    sigma_internal = float(getattr(sim, "_ld_sigma_internal", max(1.0, 0.4 * s)))

    def _render_bodipy_v5() -> np.ndarray:
        """Composite: AF baseline + dim cytoplasm + sparse lipofuscin
        + dim OOF halos + in-focus droplets with rim + dimmed core."""
        buf = np.zeros((H_int, W_int), dtype=np.float32)

        # 0. Faint diffuse autofluorescence baseline (whole frame).
        # Kept low — this represents extracellular medium AF; the
        # viewport-scale read noise + DC pedestal is added later in
        # ``_finalize_output``.
        buf += rng.uniform(1.0, 2.0)

        # 1. Per-cell diffuse cytoplasmic BODIPY (baked, dim).
        buf += sim._bodipy_cyto_buf

        # 2. Lipofuscin puncta (baked, sparse).
        buf += sim._bodipy_lipo_buf

        # 3. Out-of-focus halos — slightly dimmer than v3-v4 (15% of
        # core intensity vs 20%) since the brighter cytoplasm fill is
        # gone and we want droplets to stay punctate. Real
        # epifluorescence on 20 µm hepatocytes still shows OOF blur
        # from LDs in adjacent Z planes — keep the layer.
        oof_buf = np.zeros((H_int, W_int), dtype=np.float32)
        for cell_droplets in sim._ld_cells:
            for ld in cell_droplets:
                lx_i = int(round(ld["x"] * s))
                ly_i = int(round(ld["y"] * s))
                r_i = max(2, int(round(ld["r"] * s)))
                if not (0 <= lx_i < W_int and 0 <= ly_i < H_int):
                    continue
                halo_r = int(r_i * 2.2)
                halo_i = float(ld["intensity"]) * 0.15
                cv2.circle(oof_buf, (lx_i, ly_i), halo_r, halo_i, -1)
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
                # neutral-lipid core (Walther & Farese 2012 Annu Rev
                # Biochem fig 2): render core dimmed (~85 %) then
                # overlay a brighter rim at full intensity.
                core_dimmed = core_intensity * 0.85
                cv2.circle(droplet_buf, (lx_i, ly_i), r_i, core_dimmed, -1)
                if r_i >= 4:
                    rim_intensity = min(255.0, core_intensity * 1.15)
                    rim_thickness = max(1, r_i // 5)
                    cv2.circle(droplet_buf, (lx_i, ly_i), r_i,
                               rim_intensity, rim_thickness)

        # Per-pixel speckle inside droplet regions: shot noise scaling
        # with local intensity so flat fills become slightly textured.
        if droplet_buf.max() > 0:
            speckle = rng.normal(0.0, 1.0, droplet_buf.shape).astype(np.float32)
            droplet_buf = droplet_buf + speckle * np.sqrt(np.maximum(droplet_buf, 0.0)) * 0.6

        buf += droplet_buf

        # 5. PSF blur (mild) to glue everything and soften droplet edges.
        if buf.max() > 0:
            buf = gaussian_filter(buf, sigma=sigma_internal)

        # Note: per-frame camera grain (read noise, FPN, viewport-scale
        # shot noise, DC pedestal) is added in
        # ``LipidDropletSim._finalize_output`` AFTER the bilinear
        # downsample so it survives at the camera's pixel scale.
        # Internal-scale noise is damped 4x by the downsample (per
        # spt v2 + fucci v1 audit lessons).

        img_g = np.clip(buf, 0, 255).astype(np.uint8)
        return cv2.merge([img_g, img_g, img_g])

    # Replace the hook so DynamicVoronoiSim's lazy renderer picks it up
    # on every tissue invalidation. Also overwrite the static cached
    # image so the first snap (before any step) shows the new look.
    sim._render_hooks[sim._ld_mode_id] = _render_bodipy_v5
    sim._extra_channels[sim._ld_mode_id]["image"] = _render_bodipy_v5()


def setup_lipid_droplet(n_cells=25, seed=42, steatotic_fraction=0.4,
                         normal_n_range=(1, 5), steatotic_n_range=(15, 40),
                         radius_range=(3.0, 8.0),
                         macrovesicular_fraction=0.15, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels.

    ``macrovesicular_fraction`` defaults to 0.15 (v5): real early-stage
    steatosis is dominated by microvesicular droplets that displace the
    nucleus rather than a few giant fused macrovesicles. Pass 0.5+ to
    model advanced macrovesicular steatosis.
    """
    sim = create_sim(n_cells=n_cells, seed=seed, steatotic_fraction=steatotic_fraction, normal_n_range=normal_n_range, steatotic_n_range=steatotic_n_range, radius_range=radius_range)
    core = load_cfg(sim, Path(__file__).parent / "lipid_droplet.cfg")
    sim.enable_lipid_droplets(
        core=core,
        normal_n_range=normal_n_range,
        steatotic_n_range=steatotic_n_range,
        steatotic_fraction=steatotic_fraction,
        radius_range=radius_range,
        # v6 (post-MAX-cap): 210 → 110. The b49f839 fluo MAX cap fix
        # lifted _apply_exposure clamp from 0.5x to 2.0x (intensity=100,
        # exp=50). At intensity_mean=210 with the v5 wrapper's rim 1.15x
        # and per-droplet shot speckle on top, the BODIPY composite was
        # fully saturating — bodipy-channel showed p99=255 / sat_frac=0.14
        # at default 20x with 40% steatotic cells, killing the v5c
        # lognormal heterogeneity (the whole bright-bead-on-dimmer-cluster
        # look the wrapper exists to produce). 110 puts post-exposure
        # p99~224 and sat<1% with std≈57, so the lognormal tail
        # (sigma=0.30) renders as visible per-droplet brightness variation
        # again. See viability v3 for the precedent and
        # skills/realism-audit.md for the over-saturation lesson.
        intensity_mean=110.0,
        intensity_std=25.0,
        macrovesicular_fraction=macrovesicular_fraction,
    )
    _install_realistic_bodipy_render(sim)
    return core, sim
