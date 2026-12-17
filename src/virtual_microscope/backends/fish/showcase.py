"""Showcase images for the fish (clinical interphase HER2 FISH) backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import snap_channel, to_gray


def _tint_dapi(img: np.ndarray) -> np.ndarray:
    """Render DAPI nuclear counterstain in deep clinical royal-blue LUT.

    Preserves the subtle dark navy-black sCMOS noise floor and faint
    perinuclear cytoplasmic autofluorescence (never clipping to flat 0)
    while keeping DAPI rich cobalt/royal blue so overlaid SpectrumOrange
    and SpectrumGreen FISH puncta stay crisp and vivid.
    """
    g = to_gray(img).astype(np.float32)
    # Soft floor mapping preserves subtle dark-navy sCMOS noise (~2-12 ADU)
    # Deep sapphire/cobalt blue LUT (low R/G contamination) matching ref_fish_fl
    t = np.clip((g - 1.0) / 250.0, 0.0, 1.0)
    t_mid = np.power(t, 1.02)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 8.0 * t_mid + 20.0 * (t ** 2.8)
    out[..., 1] = 36.0 * t_mid + 44.0 * (t ** 2.4)
    out[..., 2] = 178.0 * t_mid + 46.0 * (t ** 1.6)
    # Subtle dark-navy sCMOS baseline tint (keeps background authentic, never pure 0)
    out[..., 0] += 1.5
    out[..., 1] += 4.5
    out[..., 2] += 9.5
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _tint_spectrum_orange(img: np.ndarray) -> np.ndarray:
    """Render SpectrumOrange / Cy3 FISH probe channel without background blowup.

    Maps delicate Airy wings to deep crimson-red, main puncta to vivid fiery
    SpectrumOrange-red, and peak probe/cluster cores to bright glowing orange-white.
    """
    g = to_gray(img).astype(np.float32)
    t = np.clip((g - 1.5) / 245.0, 0.0, 1.0)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 255.0 * np.power(t, 0.64)
    out[..., 1] = 135.0 * np.power(t, 1.65) + 72.0 * np.power(t, 3.2)
    out[..., 2] = 75.0 * np.power(t, 3.0)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _tint_spectrum_green(img: np.ndarray) -> np.ndarray:
    """Render SpectrumGreen / FITC centromeric reference probe (CEP17) channel.

    Preserves ultra-faint greenish perinuclear cytoplasmic autofluorescence ghost
    while rendering diffraction-limited FITC puncta as crisp vivid emerald-green
    spots with hot lime-white centers.
    """
    g = to_gray(img).astype(np.float32)
    t = np.clip((g - 1.5) / 245.0, 0.0, 1.0)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 52.0 * np.power(t, 2.2) + 125.0 * np.power(t, 3.6)
    out[..., 1] = 255.0 * np.power(t, 0.66)
    out[..., 2] = 72.0 * np.power(t, 1.45) + 95.0 * np.power(t, 3.4)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _merge_dapi_fish(
    dapi_rgb: np.ndarray,
    fish_rgb: np.ndarray,
    green_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Clinical multi-bandpass DAPI + SpectrumOrange (+ optional SpectrumGreen) merge.

    Uses physically additive fluorescence blending with gentle blue-channel
    headroom attenuation under intense probe cores so red-orange and emerald-green
    puncta remain vivid and never clip to washed-out lavender-white.
    """
    d = dapi_rgb.astype(np.float32)
    f = fish_rgb.astype(np.float32)
    probe_r = np.clip(f[..., 0] / 255.0, 0.0, 1.0) ** 1.5
    if green_rgb is not None:
        g = green_rgb.astype(np.float32)
        probe_g = np.clip(g[..., 1] / 255.0, 0.0, 1.0) ** 1.6
    else:
        g = 0.0
        probe_g = 0.0

    probe_tot = np.clip(probe_r + probe_g, 0.0, 1.0)
    out = np.empty_like(d)
    out[..., 0] = np.clip(d[..., 0] * (1.0 - 0.50 * probe_tot) + f[..., 0] + (g[..., 0] if green_rgb is not None else 0.0), 0.0, 255.0)
    out[..., 1] = np.clip(d[..., 1] * (1.0 - 0.60 * probe_r) + f[..., 1] + (g[..., 1] if green_rgb is not None else 0.0), 0.0, 255.0)
    out[..., 2] = np.clip(d[..., 2] * (1.0 - 0.78 * probe_r - 0.62 * probe_g) + f[..., 2] + (g[..., 2] if green_rgb is not None else 0.0), 0.0, 255.0)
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
        nuc_frac=0.41,
        fwhm=1.10,
    )
    _center_on_amplified_region(sim, fov_world=256.0)

    # 1 — DAPI counterstain (royal-blue mottled chromatin nuclei + subtle navy sCMOS floor)
    nuc = snap_channel(sim, mode=1, exposure=55.0)
    img1 = _tint_dapi(nuc)

    # 2 — Dual-probe FISH (SpectrumOrange HER2 + SpectrumGreen CEP17 puncta & HSR clusters)
    fish_ch = snap_channel(sim, mode=sim._fish_mode_id, exposure=55.0)
    fish_grn = snap_channel(sim, mode=sim._fish_green_mode_id, exposure=55.0)
    orange_rgb = _tint_spectrum_orange(fish_ch)
    green_rgb = _tint_spectrum_green(fish_grn)
    img2 = np.clip(orange_rgb.astype(np.float32) + green_rgb.astype(np.float32), 0.0, 255.0).astype(np.uint8)

    # 3 — Clinical 3-color merge (DAPI + HER2 SpectrumOrange + CEP17 SpectrumGreen)
    img3 = _merge_dapi_fish(img1, orange_rgb, green_rgb)

    # 4 — High-magnification 40x HER2/CEP17 view (paired diploid + amplified tumor nuclei)
    sim2 = _build(
        n_cells=64,
        sim_seed=seed + 11,
        locus_copies=2,
        amp_frac=0.35,
        del_frac=0.05,
        amp_range=(6, 11),
        objective=40,
        nuc_frac=0.44,
        fwhm=0.80,
    )
    _center_on_amplified_region(sim2, fov_world=128.0)
    nuc2 = snap_channel(sim2, mode=1, exposure=55.0)
    fish2 = snap_channel(sim2, mode=sim2._fish_mode_id, exposure=55.0)
    fish2_g = snap_channel(sim2, mode=sim2._fish_green_mode_id, exposure=55.0)
    img4 = _merge_dapi_fish(
        _tint_dapi(nuc2),
        _tint_spectrum_orange(fish2),
        _tint_spectrum_green(fish2_g),
    )

    del sim, sim2
    return [img1, img2, img3, img4]
