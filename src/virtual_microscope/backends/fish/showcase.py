"""Showcase images for the fish (clinical interphase HER2 FISH) backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import snap_channel, to_gray


def _tint_dapi(img: np.ndarray) -> np.ndarray:
    """Render DAPI nuclear counterstain in deep clinical royal-blue LUT.

    Keeps DAPI rich cobalt/royal blue (low R/G contamination) so overlaid
    SpectrumOrange FISH puncta stay blazing fiery red-orange instead of
    washing out to white.
    """
    g = to_gray(img).astype(np.float32)
    g = np.clip((g - 5.0) / 245.0, 0.0, 1.0)
    t = np.power(g, 0.96)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 16.0 * t + 36.0 * (t ** 2.6)
    out[..., 1] = 44.0 * t + 56.0 * (t ** 2.2)
    out[..., 2] = 188.0 * t + 48.0 * (t ** 1.5)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _tint_spectrum_orange(img: np.ndarray) -> np.ndarray:
    """Render SpectrumOrange / Cy3 FISH probe channel without background blowup.

    Avoids destructive 99.5th-percentile stretching (which blows up faint
    autofluorescence because crisp FISH puncta occupy <0.5% of pixels).
    Maps delicate Airy wings to deep crimson-red, main puncta to vivid fiery
    SpectrumOrange-red, and peak probe/cluster cores to bright glowing orange.
    """
    g = to_gray(img).astype(np.float32)
    t = np.clip((g - 2.0) / 248.0, 0.0, 1.0)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 255.0 * np.power(t, 0.68)
    out[..., 1] = 130.0 * np.power(t, 1.75) + 45.0 * np.power(t, 3.4)
    out[..., 2] = 48.0 * np.power(t, 3.2)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _merge_dapi_fish(dapi_rgb: np.ndarray, fish_rgb: np.ndarray) -> np.ndarray:
    """Clinical dual-bandpass DAPI + SpectrumOrange merge.

    Uses physically additive fluorescence blending with gentle blue-channel
    headroom attenuation under intense orange probe cores so red-orange
    puncta remain vivid and never clip to washed-out lavender-white.
    """
    d = dapi_rgb.astype(np.float32)
    f = fish_rgb.astype(np.float32)
    # Intense SpectrumOrange spot cores dominate the local blue transmission
    probe_strength = np.clip(f[..., 0] / 255.0, 0.0, 1.0) ** 1.6
    out = np.empty_like(d)
    out[..., 0] = np.clip(d[..., 0] * (1.0 - 0.55 * probe_strength) + f[..., 0], 0.0, 255.0)
    out[..., 1] = np.clip(d[..., 1] * (1.0 - 0.65 * probe_strength) + f[..., 1], 0.0, 255.0)
    out[..., 2] = np.clip(d[..., 2] * (1.0 - 0.78 * probe_strength) + f[..., 2], 0.0, 255.0)
    return out.astype(np.uint8)


def _center_on_amplified_region(sim, fov_world: float) -> None:
    """Pan stage to center the FOV on the densest cluster of amplified nuclei."""
    gt = sim.get_fish_copy_numbers()
    amp_cells = [p for p in gt.get("per_cell", []) if p["is_amplified"]]
    if not amp_cells:
        return
    half = fov_world * 0.42
    best_xy = (amp_cells[0]["x"], amp_cells[0]["y"])
    best_score = -1.0
    for c in amp_cells:
        cx, cy = c["x"], c["y"]
        if cx < half or cx > sim.width - half or cy < half or cy > sim.height - half:
            continue
        score = sum(
            p["copy_number"]
            for p in amp_cells
            if abs(p["x"] - cx) <= half and abs(p["y"] - cy) <= half
        )
        if score > best_score:
            best_score = score
            best_xy = (cx, cy)
    sim.camera_offset[0] = best_xy[0] - sim.viewport_width / 2.0
    sim.camera_offset[1] = best_xy[1] - sim.viewport_height / 2.0


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of clinical HER2 FISH.

    1. DAPI nuclei (20x clinical field, royal-blue mottled chromatin & dark nucleoli)
    2. SpectrumOrange FISH probes (crisp pinpoint pairs & amplified HSR clusters)
    3. Clean DAPI + SpectrumOrange merge (every dot aligned inside its nucleus)
    4. High-magnification 40x HER2-amplified tumor view (tight multi-dot clusters)
    """
    from virtual_microscope.backends.fish.sim import FishSim

    def _build(
        n_cells: int,
        sim_seed: int,
        locus_copies: int,
        amp_frac: float,
        del_frac: float,
        amp_range: tuple[int, int],
        objective: int,
        nuc_frac: float = 0.37,
        fwhm: float = 1.15,
    ):
        s = FishSim(
            n_cells=n_cells,
            width=512,
            height=512,
            viewport_width=512,
            viewport_height=512,
            seed=sim_seed,
            jitter=0.65,
            nucleus_fraction=nuc_frac,
            internal_scale=4,
            textured_nuclei=True,
        )
        s.current_objectiv = objective
        s._dof = s._dof_table.get(objective, 4.0)
        s.enable_fish_probes(
            locus_copies=locus_copies,
            amplified_fraction=amp_frac,
            deleted_fraction=del_frac,
            amplified_copies_range=amp_range,
            probe_intensity=238.0,
            probe_intensity_std=16.0,
            fwhm_world_px=fwhm,
            cluster_amplified=True,
        )
        return s

    # Clinical mixed field (20x objective -> ~14-18 closely-packed tumor nuclei)
    sim = _build(
        n_cells=60,
        sim_seed=seed + 3,
        locus_copies=2,
        amp_frac=0.28,
        del_frac=0.10,
        amp_range=(6, 11),
        objective=20,
        nuc_frac=0.38,
        fwhm=1.15,
    )
    _center_on_amplified_region(sim, fov_world=256.0)

    # 1 — DAPI counterstain (royal-blue chromatin nuclei)
    nuc = snap_channel(sim, mode=1, exposure=55.0)
    img1 = _tint_dapi(nuc)

    # 2 — SpectrumOrange FISH probes (crisp puncta & amplified micro-clusters)
    fish_ch = snap_channel(sim, mode=sim._fish_mode_id, exposure=55.0)
    img2 = _tint_spectrum_orange(fish_ch)

    # 3 — Dual-channel DAPI + SpectrumOrange merge
    img3 = _merge_dapi_fish(img1, img2)

    # 4 — High-magnification 40x HER2-amplified tumor nuclei (dense HSR clusters)
    sim2 = _build(
        n_cells=72,
        sim_seed=seed + 11,
        locus_copies=2,
        amp_frac=0.50,
        del_frac=0.05,
        amp_range=(7, 13),
        objective=40,
        nuc_frac=0.40,
        fwhm=0.82,
    )
    _center_on_amplified_region(sim2, fov_world=128.0)
    nuc2 = snap_channel(sim2, mode=1, exposure=55.0)
    fish2 = snap_channel(sim2, mode=sim2._fish_mode_id, exposure=55.0)
    img4 = _merge_dapi_fish(_tint_dapi(nuc2), _tint_spectrum_orange(fish2))

    del sim, sim2
    return [img1, img2, img3, img4]
