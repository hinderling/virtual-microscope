"""stress_granule backend for virtual-microscope (StressGranuleSim + stress granules).

Realism v3 (2026-04-25): widens the foci-brightness/size population so the
puncta don't read clonal, raises the per-cell saturation cap from 12 → 25,
and pairs the wrapper with a viewport-scale FPN/shot-noise pass on the
granule extra channel (added to ``StressGranuleSim._finalize_output``, see
sim.py).

  - Wider lognormal radius (sigma 0.55 → 0.70) — longer macro-granule tail
    visible at 100x.
  - Stronger size-coupled intensity boost (30% → 55%) and broader Gaussian
    on intensity (std 1.4× → 1.8×), with the floor in the np.clip lowered
    from 90 → 70 — real G3BP1 puncta show 3-5× brightness range
    (Markmiller et al 2018 Cell Fig 1; Glauninger et al 2022 Mol Cell Fig 2).
  - Increased perinuclear bias (60% → 70%) and tighter perinuclear band —
    real polysome-derived SGs sit in a denser ring than v2 rendered.
  - Faster onset: caller-side defaults shifted to formation_rate=0.35,
    dissolution_rate=0.08, max_foci_per_cell=25 (in
    backends/stress_granule/sim.py:enable_stress_granules — kinetics live
    on the sim, the wrapper only edits the per-focus shape/intensity).

Realism v2 (2026-04-25) — reference baseline:
  - Lognormal granule size distribution (replacing uniform(2, 4)).
  - Per-cell baseline G3BP1 expression heterogeneity (~3x lognormal spread).
  - Granular cytoplasmic G3BP1 background (multi-octave speckle, not flat).
  - Faint PSF halos around each focus.

All wrapper changes scope to this file and to ``backends/stress_granule/sim.py``
— no edits to ``sims/voronoi/*`` — safe to run alongside other DV-wrapper
subagents.
"""

BACKEND_INFO = {
    "description": "Simulates stress granule formation and dissolution with G3BP1-GFP foci. Supports SLM stimulation, temperature, and perfusion for stress induction.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion"],
    "specimen": "Epithelial cells with G3BP1-GFP stress granule reporter",
    "modality": "Phase-contrast + epifluorescence",
    "experiment_guide": (
        "Watch stress granule formation and dissolution in response to cellular "
        "stress. G3BP1-GFP foci appear under heat shock, oxidative stress, or "
        "SLM-triggered optogenetic stress. Track foci count and size over time. "
        "Temperature induces heat-shock stress; perfusion delivers arsenite or "
        "other stressors."
    ),
    "device_effects": {
        "SLM": "Triggers localised stress response in illuminated cells, inducing granule formation",
        "Temperature": "Heat shock (≥43°C) induces rapid stress granule assembly",
        "Perfusion": "Delivers chemical stressors (arsenite, thapsigargin) that trigger granule formation",
    },
    "key_parameters": {
        "n_cells": "Number of cells (default 30)",
        "formation_rate": "Stress granule formation rate (default 0.35)",
        "dissolution_rate": "Stress granule dissolution rate (default 0.08)",
        "max_foci_per_cell": "Saturation cap (default 25; literature 5-30 SG/cell)",
    },
}

from pathlib import Path

import cv2
import numpy as np

from virtual_microscope.backends.stress_granule.sim import StressGranuleSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=30, seed=42, foci_radius_range=(2.0, 4.0), max_foci_per_cell=25, formation_rate=0.35, dissolution_rate=0.08, heterogeneity=0.35, width=512, height=512, internal_scale=4) -> StressGranuleSim:
    """Create a StressGranuleSim for stress granule imaging."""
    return StressGranuleSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.30,
        internal_scale=internal_scale,
        textured_nuclei=True,
    )


# --------------------------------------------------------------------------
# Realism v2 wrappers (kept inside __init__.py to stay parallel-safe)
# --------------------------------------------------------------------------


def _install_heterogeneous_focus_factory(sim) -> None:
    """Replace ``sim._sg_new_focus`` with a heterogeneous-size+perinuclear version.

    Real G3BP1 SGs span a wide size range (sub-300 nm cores up to ~7 µm² area
    composites) and nucleate preferentially in the perinuclear cytoplasm, where
    polysomes are densest. The original implementation used uniform(2, 4) px
    radius, uniform angular placement in the cytoplasmic annulus, and a tight
    Gaussian intensity — every focus looked clonal.
    """

    rmin, rmax = sim._sg_radius_range
    # Lognormal: mean ~ rmin, ~15% above 2*rmin, ~3% above 3*rmin (the rare
    # "fused macro-granules"). v3 widens sigma 0.55 → 0.70 so the largest
    # macro-granules (rare 5-7 px world radius) are visible at 100x.
    log_mu = float(np.log(max(rmin * 0.85, 0.5)))
    log_sigma = 0.70

    def _heterogeneous_new_focus(cell_idx: int):
        rng = sim.rng
        i = cell_idx
        cx, cy = float(sim.centers[i][0]), float(sim.centers[i][1])
        cell_r = (
            float(np.sqrt(sim.cell_areas[i] / np.pi))
            if hasattr(sim, "cell_areas") else 30.0
        )
        nuc_r = (
            float(sim.nucleus_radii[i])
            if hasattr(sim, "nucleus_radii") else cell_r * 0.3
        )
        existing = sim._sg_cells[i]

        for attempt in range(40):
            angle = float(rng.uniform(0, 2 * np.pi))
            # v3: 70% perinuclear (just outside nucleus), 30% scattered.
            # Polysome-derived SGs nucleate denser around the nucleus
            # (Kedersha & Anderson 2002; Markmiller 2018 Cell Fig 1).
            if float(rng.random()) < 0.70:
                r_place = float(rng.uniform(nuc_r * 1.05, max(nuc_r * 1.40, nuc_r * 1.2)))
            else:
                r_place = float(rng.uniform(nuc_r * 1.45, cell_r * 0.82))
            # Clamp r_place inside cytoplasm
            r_place = min(r_place, cell_r * 0.85)
            r_place = max(r_place, nuc_r * 1.05)

            fx = cx + r_place * np.cos(angle)
            fy = cy + r_place * np.sin(angle)
            fx = float(np.clip(fx, 2, sim.width - 2))
            fy = float(np.clip(fy, 2, sim.height - 2))

            # Lognormal radius — clipped to a plausible band so we don't flood
            # the cell with one giant blob at the start. v3: widen upper cap
            # 1.8×rmax → 2.4×rmax for the rare macro-granules.
            fr = float(np.exp(rng.normal(log_mu, log_sigma)))
            fr = float(np.clip(fr, max(0.6, rmin * 0.5), rmax * 2.4))

            # Size-coupled intensity (v3): boost 30% → 55%; G3BP1 enrichment
            # in fused macro-granules is dramatic in real images.
            size_norm = (fr - rmin) / max(rmax - rmin, 1e-6)
            size_boost = 1.0 + 0.55 * float(np.clip(size_norm, -0.3, 1.5))
            intensity_mean = sim._sg_intensity_mean * size_boost
            # v3: lower clip floor 90 → 70 so dim/early foci can read on
            # the textured cytoplasm; widen sigma 1.4× → 1.8× for 3-5×
            # brightness range across the population.
            intensity = float(np.clip(
                rng.normal(intensity_mean, sim._sg_intensity_std * 1.8),
                70, 255,
            ))

            # Avoid overlap with existing foci (allow slight overlap for fusion look)
            overlap = False
            for ef in existing:
                d = np.sqrt((fx - ef["x"]) ** 2 + (fy - ef["y"]) ** 2)
                if d < (fr + ef["r"]) * 0.85:
                    overlap = True
                    break
            if not overlap:
                return {"x": fx, "y": fy, "r": fr, "intensity": intensity}
        return None

    sim._sg_new_focus = _heterogeneous_new_focus


def _install_baseline_g3bp1_heterogeneity(sim) -> None:
    """Per-cell baseline G3BP1 expression (cyto+nuc dim levels) is constant in the
    base sim. Real GFP-G3BP1 transient/stable lines vary ~3x cell-to-cell; here we
    sample lognormal multipliers and store them on the sim for use during render.
    """
    rng = np.random.default_rng(int(sim.rng.integers(0, 2**31 - 1)))
    # ~3x spread (mean ~1.0, p5 ~0.5, p95 ~2.0)
    mults = rng.lognormal(mean=0.0, sigma=0.40, size=sim.n_cells)
    sim._sg_cell_brightness = mults.astype(np.float32)


def _bake_cyto_g3bp1_texture(sim) -> np.ndarray:
    """Pre-compute a granular cytoplasmic G3BP1 background masked to alive cells.

    Uses two-octave Perlin-ish speckle (low-freq + mid-freq Gaussian noise) so
    the cytoplasm reads as 'living cell with G3BP1 oligomers' instead of a flat
    paint fill. Each cell is multiplied by its per-cell brightness.
    """
    s = sim.internal_scale
    iw, ih = sim._iw, sim._ih
    rng = np.random.default_rng(int(sim.rng.integers(0, 2**31 - 1)))

    # Two octaves of noise on the internal-scale buffer.
    coarse = rng.normal(0.0, 1.0, (max(ih // 32, 4), max(iw // 32, 4))).astype(np.float32)
    coarse = cv2.resize(coarse, (iw, ih), interpolation=cv2.INTER_LINEAR)
    coarse = cv2.GaussianBlur(coarse, (0, 0), s * 1.5)

    fine = rng.normal(0.0, 1.0, (max(ih // 8, 4), max(iw // 8, 4))).astype(np.float32)
    fine = cv2.resize(fine, (iw, ih), interpolation=cv2.INTER_LINEAR)
    fine = cv2.GaussianBlur(fine, (0, 0), s * 0.6)

    # Combine: coarse gives the per-region brightness modulation, fine gives
    # the sub-µm granularity that real G3BP1 cyto puncta show in TIRF.
    speckle = 0.7 * coarse + 0.5 * fine
    # Normalise to ~unit std
    sd = float(np.std(speckle)) or 1.0
    speckle = (speckle / sd).astype(np.float32)

    # Cell mask + per-cell brightness — paint each cell as a soft cyto glow
    # (Gaussian falloff from centre) modulated by the speckle.
    bg = np.zeros((ih, iw), dtype=np.float32)
    Y, X = np.mgrid[0:ih, 0:iw].astype(np.float32)

    cyto_base = 38.0  # mean cytoplasmic G3BP1 level (rendered before speckle gain)
    speckle_amp = 12.0  # +/- counts per std of speckle (~5% of dynamic range)

    alive = getattr(sim, "alive", None)
    cell_mults = getattr(sim, "_sg_cell_brightness", None)

    for i in range(sim.n_cells):
        if alive is not None and not alive[i]:
            continue
        cx = float(sim.centers[i][0]) * s
        cy = float(sim.centers[i][1]) * s
        cell_r = (
            float(np.sqrt(sim.cell_areas[i] / np.pi)) * s
            if hasattr(sim, "cell_areas") else 30.0 * s
        )
        nuc_r = (
            float(sim.nucleus_radii[i]) * s
            if hasattr(sim, "nucleus_radii") else cell_r * 0.3
        )
        # Gaussian falloff envelope over the cell area (thinner at the edge);
        # broaden somewhat so cells read as filled at baseline rather than only
        # bright at the centre.
        sigma_env = cell_r * 0.75
        r2 = (X - cx) ** 2 + (Y - cy) ** 2
        env = np.exp(-r2 / (2.0 * sigma_env * sigma_env))
        # Per-cell brightness multiplier
        mult = float(cell_mults[i]) if cell_mults is not None else 1.0
        bg += env * (cyto_base * mult)
        # Slight nucleus suppression (G3BP1 is mostly cytoplasmic)
        env_nuc = np.exp(-r2 / (2.0 * (nuc_r * 0.65) ** 2))
        bg -= env_nuc * (cyto_base * 0.55 * mult)

    # Apply speckle modulation only inside cells (where bg > a few counts)
    cell_mask = np.clip(bg / max(cyto_base * 0.4, 1.0), 0.0, 1.0)
    bg = bg + speckle * speckle_amp * cell_mask

    # Cap so the bg never approaches focus intensity (focus peaks at 200+).
    # Cap at ~90/255 (35% of range) — leaves clear separation from focus peaks
    # at 150-220, while letting baseline cell shapes be visible.
    np.clip(bg, 0.0, 90.0, out=bg)
    return bg


def _make_realistic_sg_renderer(sim, original_render):
    """Wrap the granule render to add granular cytoplasmic G3BP1 + PSF halos.

    Strategy:
      1. Compute the original (foci-only at this point with flat cyto fill)
         render in a separate buffer using a stripped-down redraw, but it's
         simpler to just call the original then *replace* its uniform cytoplasm
         with the speckled background.
      2. Add a wide-Gaussian "halo" pass on top of bright foci so they read
         as diffraction-limited puncta with skirts, not solid disks.
    """

    s = sim.internal_scale
    iw, ih = sim._iw, sim._ih

    # Pre-bake the static cytoplasmic background once (cells don't migrate
    # appreciably during a stress-granule experiment).
    sim._sg_bg_layer = _bake_cyto_g3bp1_texture(sim)

    def _render_foci_only() -> np.ndarray:
        """Render only the foci on a black background (no cyto fill)."""
        from scipy.ndimage import gaussian_filter
        buf = np.zeros((ih, iw), dtype=np.float32)
        if hasattr(sim, "_sg_cells"):
            for cell_foci in sim._sg_cells:
                for f in cell_foci:
                    fx_i = int(round(f["x"] * s))
                    fy_i = int(round(f["y"] * s))
                    fr_i = max(2, int(round(f["r"] * s)))
                    if 0 <= fx_i < iw and 0 <= fy_i < ih:
                        cv2.circle(buf, (fx_i, fy_i), fr_i,
                                   float(f["intensity"]), -1)
        # Tight PSF (matches original 0.5*s sigma)
        if buf.max() > 0:
            buf = gaussian_filter(buf, sigma=max(0.5 * s, 1.0))
        return buf

    def render_with_realism() -> np.ndarray:
        # Granular cytoplasm (pre-baked, static)
        bg = sim._sg_bg_layer.copy()

        # Foci on top
        foci_buf = _render_foci_only()

        # Halo: a wider blur of the foci buffer, scaled down — mimics PSF skirt.
        if foci_buf.max() > 0:
            halo = cv2.GaussianBlur(foci_buf, (0, 0), s * 1.6)
            # Scale halo so its peak is small (~12% of focus peak) but the
            # skirt extends well past the focus edge — this is what makes
            # bright puncta look like real diffraction-limited spots.
            halo *= 0.18
            foci_buf = foci_buf + halo

        # Combine
        out = bg + foci_buf
        out = np.clip(out, 0.0, 255.0).astype(np.uint8)
        return cv2.merge([out, out, out])

    return render_with_realism


def setup_stress_granule(n_cells=30, seed=42, foci_radius_range=(2.0, 4.0), max_foci_per_cell=25, formation_rate=0.35, dissolution_rate=0.08, heterogeneity=0.35, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, foci_radius_range=foci_radius_range, max_foci_per_cell=max_foci_per_cell, formation_rate=formation_rate, dissolution_rate=dissolution_rate, heterogeneity=heterogeneity)
    core = load_cfg(sim, Path(__file__).parent / "stress_granule.cfg")
    sim.enable_stress_granules(
        core=core,
        foci_radius_range=foci_radius_range,
        max_foci_per_cell=max_foci_per_cell,
        formation_rate=formation_rate,
        dissolution_rate=dissolution_rate,
        heterogeneity=heterogeneity,
        baseline_foci=0,
    )

    # Realism v2: heterogeneous foci, baseline G3BP1 spread, granular cytoplasm
    _install_baseline_g3bp1_heterogeneity(sim)
    _install_heterogeneous_focus_factory(sim)
    original_render = sim._render_stress_granules_full
    sim._render_hooks[sim._sg_mode_id] = _make_realistic_sg_renderer(sim, original_render)
    # Re-render so the cached _extra_channels image reflects the wrapper
    sim._extra_channels[sim._sg_mode_id]["image"] = sim._render_hooks[sim._sg_mode_id]()

    return core, sim
