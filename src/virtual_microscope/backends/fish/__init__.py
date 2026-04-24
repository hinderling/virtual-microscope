"""fish backend for virtual-microscope (FishSim + FISH probes).

Realism v2 (2026-04-25): adds amplified-cluster co-localisation (HSR/double-minute
pattern), diffuse Cy3 cytoplasmic haze, and faint nuclear-envelope glow on top of
the punctate probe spots — all scoped to this file via a render-hook wrapper.
"""

BACKEND_INFO = {
    "description": "Simulates fluorescence in situ hybridisation (FISH) with punctate probe signals in nuclei. Supports gene amplification and deletion with temperature, perfusion, and electrode.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Electrode"],
    "specimen": "Tissue section with FISH probes",
    "modality": "Phase-contrast + epifluorescence",
    "experiment_guide": (
        "Examine fluorescence in situ hybridisation (FISH) signals in an "
        "epithelial tissue section. Each nucleus contains punctate probe signals "
        "indicating gene copy number. A fraction of cells show amplification "
        "(extra copies) or deletion (fewer copies). Useful for training HER2-FISH "
        "scoring algorithms."
    ),
    "device_effects": {
        "Temperature": "No biological effect (static specimen); adjusts thermal noise",
        "Perfusion": "No biological effect on fixed tissue",
        "Electrode": "No biological effect on fixed tissue",
    },
    "key_parameters": {
        "n_cells": "Number of cells in the tissue section (default 40)",
        "locus_copies": "Normal gene copy number (default 2)",
        "amplified_fraction": "Fraction of cells with gene amplification (default 0.15)",
    },
}

from pathlib import Path

import numpy as np

from virtual_microscope.backends.fish.sim import FishSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=40, seed=42, locus_copies=2, amplified_fraction=0.15, deleted_fraction=0.10, amplified_copies_range=(3, 6), width=512, height=512, internal_scale=4) -> FishSim:
    """Create a FishSim for FISH probe imaging."""
    return FishSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.6,
        nucleus_fraction=0.32,
        internal_scale=internal_scale,
        textured_nuclei=True,
    )


def _cluster_amplified_spots(sim, locus_copies: int, cluster_jitter_world_px: float = 1.4) -> None:
    """In real HER2/MYCN amplification, extra copies sit on HSRs or double-minutes
    and co-localise into one or two tight foci, not 5 widely scattered spots.
    Re-roll positions of amplified cells: keep `locus_copies` spots scattered, then
    pile the remaining "extra" copies inside one tight cluster (≤2 world px).
    """
    rng = np.random.default_rng(int(sim.rng.integers(0, 2**31 - 1)))
    n_clustered_cells = 0
    for i, spots in enumerate(sim._fish_spots):
        n = len(spots)
        if n <= locus_copies + 1 or n == 0:
            continue
        # cell is amplified: keep the first `locus_copies` as scattered "normal"
        # spots, then anchor the rest in a tight cluster around one of the existing
        # spot positions (the HSR locus)
        cx = float(sim.centers[i][0])
        cy = float(sim.centers[i][1])
        nuc_r = float(sim.nucleus_radii[i]) if hasattr(sim, "nucleus_radii") else 20.0
        # Choose cluster anchor inside the nucleus, away from edge
        anchor_r = float(rng.uniform(0.0, nuc_r * 0.45))
        anchor_a = float(rng.uniform(0.0, 2 * np.pi))
        ax = cx + anchor_r * np.cos(anchor_a)
        ay = cy + anchor_r * np.sin(anchor_a)
        # Keep first locus_copies as-is (normal alleles); cluster the extras
        for j in range(locus_copies, n):
            dx = float(rng.normal(0.0, cluster_jitter_world_px))
            dy = float(rng.normal(0.0, cluster_jitter_world_px))
            spots[j]["x"] = ax + dx
            spots[j]["y"] = ay + dy
            # Boost cluster intensity slightly (overlapping probes saturate)
            spots[j]["intensity"] = float(min(255.0, spots[j]["intensity"] * 1.15))
        n_clustered_cells += 1
    sim._fish_n_amplified_clusters = n_clustered_cells


def _make_realistic_fish_renderer(sim, original_render,
                                  cyto_haze_intensity: float = 11.0,
                                  nuc_rim_intensity: float = 14.0,
                                  speckle_intensity: float = 6.0):
    """Wrap the FishSim render hook to add diffuse cytoplasmic Cy3 background,
    a faint nuclear-envelope glow, and irregular speckle on top of the
    punctate probe spots.

    Real Cy3-labelled FISH images are not pure black between spots: tissue
    autofluorescence + unbound probe gives a low diffuse haze (granular, not
    uniform), and counterstained nuclei show a faint envelope ring in the
    orange channel from spectral bleed plus probe accumulation at the lamina.

    Amplitudes:
      - cyto_haze: ~11/255 ≈ 4.3% of range, fills the cell's Voronoi area
      - nuc_rim:   ~14/255 ≈ 5.5% of range, narrow ring at nucleus boundary
      - speckle:   ~6/255 ≈ 2.4% of range, multiplicative noise on top
      Spots remain at 235 (92% of range), so they still dominate. Cap at 45
      keeps the background well below the spot intensity.
    """
    import cv2

    s = sim.internal_scale
    iw, ih = sim._iw, sim._ih

    # Pre-bake the static haze + rim layer once (positions don't move in FISH).
    bg_layer = np.zeros((ih, iw), dtype=np.float32)

    Y, X = np.mgrid[0:ih, 0:iw].astype(np.float32)

    renderable = getattr(sim, "_renderable", None)
    alive = getattr(sim, "alive", None)

    for i in range(sim.n_cells):
        if renderable is not None and not renderable[i]:
            continue
        if alive is not None and not alive[i]:
            continue
        cx = float(sim.centers[i][0]) * s
        cy = float(sim.centers[i][1]) * s
        nuc_r = float(sim.nucleus_radii[i]) * s
        cyto_r = nuc_r * 2.6  # approximate cytoplasm extent

        # Diffuse cytoplasmic haze: soft Gaussian falloff
        r2 = (X - cx) ** 2 + (Y - cy) ** 2
        bg_layer += cyto_haze_intensity * np.exp(-r2 / (2 * (cyto_r * 0.55) ** 2))

        # Nuclear envelope rim: subtle ring at r ≈ nuc_r, narrow Gaussian
        r = np.sqrt(r2)
        ring = nuc_rim_intensity * np.exp(-((r - nuc_r * 0.92) ** 2) / (2 * (nuc_r * 0.14) ** 2))
        bg_layer += ring

    # Add granular speckle (unbound probe / autofluorescent debris) — multiplicative
    # so it only shows where there's already some cyto signal
    speck_rng = np.random.default_rng(int(sim.rng.integers(0, 2**31 - 1)))
    speckle = speck_rng.normal(0.0, 1.0, (ih // 4, iw // 4)).astype(np.float32)
    speckle = cv2.resize(speckle, (iw, ih), interpolation=cv2.INTER_LINEAR)
    speckle = cv2.GaussianBlur(speckle, (0, 0), s * 0.6)
    # Modulate by haze envelope so speckle only appears inside cells
    bg_layer = bg_layer + speckle * speckle_intensity * np.clip(bg_layer / cyto_haze_intensity, 0.0, 1.0)

    # Cap the background so it never approaches spot intensity
    np.clip(bg_layer, 0.0, 45.0, out=bg_layer)

    # Slight blur for realism (already at internal scale; PSF will hit it again)
    bg_blur_sigma = max(1.0, s * 0.7)
    k = int(bg_blur_sigma * 4) | 1
    bg_layer = cv2.GaussianBlur(bg_layer, (k, k), bg_blur_sigma)

    sim._fish_bg_layer = bg_layer

    def render_with_realism():
        spots_img = original_render()  # uint8 (ih, iw, 3), all channels equal
        # Take grayscale plane and combine with bg_layer
        plane = spots_img[..., 0].astype(np.float32)
        combined = np.clip(plane + sim._fish_bg_layer, 0.0, 255.0).astype(np.uint8)
        return cv2.merge([combined, combined, combined])

    return render_with_realism


def setup_fish(n_cells=40, seed=42, locus_copies=2, amplified_fraction=0.15, deleted_fraction=0.10, amplified_copies_range=(3, 6), **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, locus_copies=locus_copies, amplified_fraction=amplified_fraction, deleted_fraction=deleted_fraction, amplified_copies_range=amplified_copies_range)
    core = load_cfg(sim, Path(__file__).parent / "fish.cfg")
    sim.enable_fish_probes(
        core=core,
        locus_copies=locus_copies,
        amplified_fraction=amplified_fraction,
        deleted_fraction=deleted_fraction,
        amplified_copies_range=amplified_copies_range,
        probe_intensity=235.0,
        probe_intensity_std=14.0,
        fwhm_world_px=1.6,
    )

    # Realism v2: cluster amplified copies (HSR/double-minute pattern) and add
    # diffuse cytoplasmic Cy3 haze + nuclear-envelope glow.
    _cluster_amplified_spots(sim, locus_copies=locus_copies)
    original_render = sim._render_fish_full
    sim._render_hooks[sim._fish_mode_id] = _make_realistic_fish_renderer(
        sim, original_render,
    )
    # Re-render so the initial _extra_channels image reflects the wrapper output
    sim._extra_channels[sim._fish_mode_id]["image"] = sim._render_hooks[sim._fish_mode_id]()

    return core, sim
