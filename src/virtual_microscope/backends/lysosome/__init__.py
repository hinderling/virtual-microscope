"""lysosome backend for virtual-microscope (LysosomeSim + lysosomes).

Realism v2 (2026-04-25):
  Real LysoTracker / LAMP1 imaging shows three features the base
  ``enable_lysosomes()`` renderer does not capture out of the box:
    1. **Perinuclear clustering.** Lysosomes accumulate near the MTOC,
       so ~60-70% of puncta sit in a halo within ~1.5x the nuclear
       radius (Bandyopadhyay 2014; Korolchuk 2011).
    2. **Lognormal brightness/size heterogeneity.** Single lysosomes
       and multi-lyso aggregates coexist; intensity is right-skewed
       (a few very bright clusters dominate).
    3. **Faint cytoplasmic haze.** LysoTracker also dimly labels the
       cytoplasm via passive uptake into smaller acidic compartments
       and free dye, so the background between puncta is not pure black.
  Additionally, the base ``_render_lysosomes_full`` injects each puncta
  as a single internal-resolution pixel before Gaussian filtering;
  with ``internal_scale=4`` and ``INTER_AREA`` downsample to viewport,
  peak intensity collapses by ~4-10×, leaving the channel near-black
  even at exposure=50. Compensated below by injecting puncta as
  **filled disks scaled to a small physical radius** then PSF-blurring,
  which preserves peak after downsample.

  All changes are scoped to this wrapper file (per the DV-wrapper
  audit rule); the shared ``LysosomeSim``/``DynamicVoronoiSim`` code
  is not modified.
"""

BACKEND_INFO = {
    "description": "Simulates lysosomal trafficking with LysoTracker-stained puncta undergoing Brownian motion. Features configurable lysosome count and diffusion rate with temperature and perfusion.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion"],
    "specimen": "Epithelial cells with LysoTracker-stained lysosomes",
    "modality": "Phase-contrast + epifluorescence",
    "experiment_guide": (
        "Watch LysoTracker-stained lysosomes undergoing Brownian diffusion inside "
        "epithelial cells. Track individual puncta over time for single-particle "
        "analysis. Temperature modulates diffusion rate; perfusion delivers "
        "agents that alter lysosomal trafficking (e.g. chloroquine, bafilomycin)."
    ),
    "device_effects": {
        "Temperature": "Higher temperature increases lysosomal diffusion rate",
        "Perfusion": "Delivers agents that alter lysosomal pH or trafficking (chloroquine, bafilomycin)",
    },
    "key_parameters": {
        "n_cells": "Number of cells (default 20)",
        "n_lyso_min": "Minimum lysosomes per cell (default 5)",
        "n_lyso_max": "Maximum lysosomes per cell (default 20)",
        "diffusion_rate": "Brownian diffusion coefficient (default 0.3)",
    },
}

from pathlib import Path

import numpy as np
import cv2

from virtual_microscope.backends.lysosome.sim import LysosomeSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=20, seed=42, n_lyso_min=5, n_lyso_max=20, diffusion_rate=0.3, width=512, height=512, internal_scale=4, **kwargs) -> LysosomeSim:
    """Create a LysosomeSim for lysosome imaging."""
    return LysosomeSim(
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


def _apply_perinuclear_bias_and_heterogeneity(sim, perinuclear_fraction=0.65,
                                              size_mu=0.55, size_sigma=0.55,
                                              intensity_mu=5.30, intensity_sigma=0.55):
    """Reposition lysosomes around each nucleus and resample size + intensity.

    - perinuclear_fraction of puncta land within [1.0, 1.6]*nuc_r (perinuclear halo)
    - the rest scatter in [1.6*nuc_r, 0.85*cell_r] (peripheral)
    - size: lognormal (mu=0.55, sigma=0.55) -> median ~1.7, p95 ~4.3 world px
    - intensity: lognormal (mu=5.30, sigma=0.55) -> median ~200, p95 ~500 (clipped)
      Right-skew gives a handful of very bright clusters (multi-lyso aggregates)
      which match real LysoTracker images; clipping at 255 makes them appear
      saturated, like real bright perinuclear puncta.
    """
    rng = np.random.default_rng(int(sim.rng.integers(0, 1 << 31)))
    for i, lysosomes in enumerate(sim._lyso_cells):
        if not lysosomes:
            continue
        cx = float(sim.centers[i][0])
        cy = float(sim.centers[i][1])
        if hasattr(sim, "cell_areas"):
            cell_r = float(np.sqrt(sim.cell_areas[i] / np.pi))
        else:
            cell_r = 30.0
        nuc_r = float(sim.nucleus_radii[i]) if hasattr(sim, "nucleus_radii") else cell_r * 0.3
        peri_inner = max(nuc_r * 1.02, 1.0)
        peri_outer = min(nuc_r * 1.65, cell_r * 0.95)
        peri_outer = max(peri_outer, peri_inner + 1.0)
        scatter_inner = peri_outer
        scatter_outer = max(cell_r * 0.85, scatter_inner + 1.0)
        for lyso in lysosomes:
            angle = float(rng.uniform(0, 2 * np.pi))
            if rng.random() < perinuclear_fraction:
                # sqrt-uniform inside annulus -> uniform area density
                u = float(rng.uniform(0, 1))
                r = float(np.sqrt(u * (peri_outer**2 - peri_inner**2) + peri_inner**2))
            else:
                u = float(rng.uniform(0, 1))
                r = float(np.sqrt(u * (scatter_outer**2 - scatter_inner**2) + scatter_inner**2))
            nx = cx + r * np.cos(angle)
            ny = cy + r * np.sin(angle)
            lyso["x"] = float(np.clip(nx, 2, sim.width - 2))
            lyso["y"] = float(np.clip(ny, 2, sim.height - 2))
            # Lognormal size (world px) — clip to physically plausible range.
            lyso["r"] = float(np.clip(rng.lognormal(size_mu, size_sigma), 0.8, 5.0))
            # Lognormal intensity — clip at 255 so brightest aggregates saturate.
            lyso["intensity"] = float(np.clip(rng.lognormal(intensity_mu, intensity_sigma), 60.0, 255.0))


def _make_render_hook(sim, baseline_intensity=18.0, baseline_noise_amp=6.0,
                      psf_sigma_internal=None):
    """Build a replacement render hook that restores brightness post-downsample
    and adds a faint cytoplasmic LysoTracker baseline.

    Strategy:
      - Draw each puncta as a filled disk of radius ``r * internal_scale``
        with the per-puncta intensity. This survives the 4x INTER_AREA
        downsample because the bright region spans many internal pixels.
      - Apply a small Gaussian blur (~0.6x internal_scale) so puncta have
        soft diffraction-limited edges, not hard circles.
      - Overlay a faint cytoplasmic baseline inside each cell polygon
        (LysoTracker passive uptake + free-dye autofluorescence). Modulated
        by low-frequency noise so the cytoplasm is not flat.
    """
    s = sim.internal_scale
    if psf_sigma_internal is None:
        psf_sigma_internal = max(0.6 * s, 1.5)

    # Pre-compute a per-cell cytoplasmic-baseline mask once. It depends only
    # on cell_polygons and nucleus geometry, both of which are static.
    iw, ih = sim._iw, sim._ih
    baseline_mask = np.zeros((ih, iw), dtype=np.float32)
    if hasattr(sim, "cell_polygons"):
        for i, poly in enumerate(sim.cell_polygons[: sim.n_cells]):
            if not getattr(sim, "_renderable", np.ones(sim.n_cells, dtype=bool))[i]:
                continue
            if poly is None or len(poly) < 3:
                continue
            pts = (np.asarray(poly) * s).astype(np.int32)
            cv2.fillPoly(baseline_mask, [pts], baseline_intensity)
            # Subtract nuclear region (no LysoTracker in nucleus).
            cx = float(sim.centers[i][0])
            cy = float(sim.centers[i][1])
            nuc_r = float(sim.nucleus_radii[i]) if hasattr(sim, "nucleus_radii") else 6.0
            cv2.circle(baseline_mask, (int(cx * s), int(cy * s)),
                       int(max(2, nuc_r * s * 1.05)), 0.0, -1)
    # Add low-frequency texture so cytoplasm is not flat.
    texture_rng = np.random.default_rng(int(sim.rng.integers(0, 1 << 31)))
    coarse = texture_rng.normal(
        0.0, baseline_noise_amp,
        size=(max(8, ih // 32), max(8, iw // 32))
    ).astype(np.float32)
    coarse = cv2.resize(coarse, (iw, ih), interpolation=cv2.INTER_LINEAR)
    coarse = cv2.GaussianBlur(coarse, (0, 0), sigmaX=2.5 * s)
    baseline = np.clip(baseline_mask + coarse * (baseline_mask > 0), 0, 60)

    def render_hook():
        from scipy.ndimage import gaussian_filter
        # Float buffer with cytoplasmic baseline.
        buf = baseline.copy()
        # Stamp each puncta as a filled disk of radius r * internal_scale.
        for cell_lysosomes in sim._lyso_cells:
            for lyso in cell_lysosomes:
                lx = int(round(lyso["x"] * s))
                ly = int(round(lyso["y"] * s))
                if not (0 <= lx < iw and 0 <= ly < ih):
                    continue
                radius = max(1, int(round(lyso["r"] * s)))
                intensity = float(lyso["intensity"])
                # Filled disk, additive (so overlapping clusters super-saturate).
                cv2.circle(buf, (lx, ly), radius, intensity, -1)
        # Light Gaussian PSF for diffraction-limited soft edges.
        if psf_sigma_internal > 0.5:
            buf = gaussian_filter(buf, sigma=psf_sigma_internal)
        img = np.clip(buf, 0, 255).astype(np.uint8)
        return cv2.merge([img, img, img])

    return render_hook


def setup_lysosome(n_cells=20, seed=42, n_lyso_min=5, n_lyso_max=20, diffusion_rate=0.3, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels.

    See module docstring for realism notes.
    """
    sim = create_sim(n_cells=n_cells, seed=seed, n_lyso_min=n_lyso_min, n_lyso_max=n_lyso_max, diffusion_rate=diffusion_rate)
    core = load_cfg(sim, Path(__file__).parent / "lysosome.cfg")
    sim.enable_lysosomes(
        core=core,
        n_min=n_lyso_min,
        n_max=n_lyso_max,
        radius_min=1.5,
        radius_max=3.0,
        intensity_mean=215.0,
        intensity_std=20.0,
        diffusion_rate=diffusion_rate,
    )
    # Realism pass: perinuclear bias + lognormal size/intensity heterogeneity,
    # then swap in a richer render hook with cytoplasmic baseline + filled-disk
    # puncta that survive the 4x INTER_AREA downsample.
    _apply_perinuclear_bias_and_heterogeneity(sim)
    sim._render_hooks[sim._lyso_mode_id] = _make_render_hook(sim)
    # Force a re-render of the cached image so the first snap reflects the
    # new puncta distribution + baseline (the original enable_lysosomes()
    # render is now stale).
    sim._extra_channels[sim._lyso_mode_id]["image"] = sim._render_hooks[sim._lyso_mode_id]()
    return core, sim
