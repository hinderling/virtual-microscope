"""Showcase images for the fish (crisp 60x high-NA smFISH / interphase FISH) backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import snap_channel, to_gray


def _tint_dapi(img: np.ndarray) -> np.ndarray:
    """Render high-NA DAPI nuclear counterstain + neutral dark-grey cytoplasmic silhouette.

    Low-intensity broadband cytoplasmic autofluorescence (~2..28 ADU) renders as a
    smooth neutral charcoal-grey textured cell silhouette against pitch-black
    extracellular space, while DAPI nuclei (>32 ADU, including dark sapphire
    nucleoli at ~45..70 ADU) glow crisp royal/cobalt blue with ZERO dark outline seam.
    """
    g = to_gray(img).astype(np.float32)
    # Neutral dark-charcoal frosted cytoplasmic silhouette (0..42 gray)
    cyto_val = np.clip((g - 2.0) / 28.0, 0.0, 1.0) * 42.0

    # Deep royal/cobalt blue DAPI LUT starting cleanly from nuclear edge (>26 ADU)
    # Using smooth blend with monotonic blue luminance prevents any dark hairline seam!
    nuc_t = np.clip((g - 26.0) / 218.0, 0.0, 1.0)
    nuc_w = np.clip((g - 26.0) / 18.0, 0.0, 1.0)
    nuc_w = nuc_w * nuc_w * (3.0 - 2.0 * nuc_w)
    t_mid = np.power(nuc_t, 0.78)
    dapi_r = 14.0 + 18.0 * t_mid + 24.0 * (nuc_t ** 2.2)
    dapi_g = 38.0 + 58.0 * t_mid + 52.0 * (nuc_t ** 1.9)
    dapi_b = 98.0 + 118.0 * t_mid + 39.0 * (nuc_t ** 1.3)

    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = cyto_val * (1.0 - nuc_w) + dapi_r * nuc_w
    out[..., 1] = cyto_val * (1.0 - nuc_w) + dapi_g * nuc_w
    out[..., 2] = cyto_val * (1.0 - nuc_w) + dapi_b * nuc_w
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _tint_spectrum_orange(img: np.ndarray) -> np.ndarray:
    """Render SpectrumOrange / Cy3 FISH & smFISH channel: crisp fiery pinpoint puncta."""
    g = to_gray(img).astype(np.float32)
    dot_t = np.clip((g - 22.0) / 218.0, 0.0, 1.0)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 255.0 * np.power(dot_t, 0.56)
    out[..., 1] = 110.0 * np.power(dot_t, 1.45) + 75.0 * np.power(dot_t, 2.8)
    out[..., 2] = 50.0 * np.power(dot_t, 2.9)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _tint_spectrum_green(img: np.ndarray) -> np.ndarray:
    """Render SpectrumGreen / FITC smFISH & CEP17 channel: crisp emerald pinpoint puncta."""
    g = to_gray(img).astype(np.float32)
    dot_t = np.clip((g - 22.0) / 218.0, 0.0, 1.0)
    out = np.zeros((*g.shape, 3), dtype=np.float32)
    out[..., 0] = 36.0 * np.power(dot_t, 2.1) + 95.0 * np.power(dot_t, 3.4)
    out[..., 1] = 255.0 * np.power(dot_t, 0.58)
    out[..., 2] = 52.0 * np.power(dot_t, 1.55) + 72.0 * np.power(dot_t, 3.2)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _merge_dapi_fish(
    dapi_rgb: np.ndarray,
    fish_rgb: np.ndarray,
    green_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """High-NA 3-color DAPI + SpectrumOrange + SpectrumGreen merge.

    Preserves crisp neutral textured dark-grey cytoplasmic silhouettes, sharp
    royal-blue DAPI chromatin/nucleoli, and razor-crisp vivid red-orange &
    emerald-green diffraction-limited puncta.
    """
    d = dapi_rgb.astype(np.float32)
    f = fish_rgb.astype(np.float32)
    probe_r = np.clip(f[..., 0] / 255.0, 0.0, 1.0) ** 1.35
    if green_rgb is not None:
        g = green_rgb.astype(np.float32)
        probe_g = np.clip(g[..., 1] / 255.0, 0.0, 1.0) ** 1.40
    else:
        g = None
        probe_g = 0.0

    probe_tot = np.clip(probe_r + probe_g, 0.0, 1.0)
    out = np.empty_like(d)
    out[..., 0] = np.clip(
        d[..., 0] * (1.0 - 0.52 * probe_tot) + f[..., 0] + (g[..., 0] if g is not None else 0.0),
        0.0, 255.0,
    )
    out[..., 1] = np.clip(
        d[..., 1] * (1.0 - 0.62 * probe_r) + f[..., 1] + (g[..., 1] if g is not None else 0.0),
        0.0, 255.0,
    )
    out[..., 2] = np.clip(
        d[..., 2] * (1.0 - 0.80 * probe_r - 0.65 * probe_g) + f[..., 2] + (g[..., 2] if g is not None else 0.0),
        0.0, 255.0,
    )
    return out.astype(np.uint8)


def _center_on_amplified_region(sim, fov_world: float) -> None:
    """Pan stage to frame a transcriptionally bursting amplified cell beside basal neighbors."""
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
        # Slight offset so the bursting cell sits organically off-center next to basal cells
        score = float(c["copy_number"])
        if score > best_score:
            best_score = score
            best_xy = (cx + fov_world * 0.14, cy - fov_world * 0.08)
    sim.camera_offset[0] = best_xy[0] - sim.viewport_width / 2.0
    sim.camera_offset[1] = best_xy[1] - sim.viewport_height / 2.0


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of 60x high-NA FISH / smFISH.

    1. High-NA DAPI nuclei + faint textured adherent cytoplasmic silhouettes
    2. Dual-color smFISH & nuclear probes (crisp pinpoint red/orange + green puncta)
    3. Crisp 3-color high-NA epifluorescence merge (royal-blue chromatin/nucleoli,
       textured cytoplasmic silhouettes, bursting + basal mRNA puncta)
    4. High-NA view centered on a second bursting cell + basal neighbors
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
        nuc_frac: float = 0.36,
        fwhm: float = 0.48,
    ):
        s = FishSim(
            n_cells=n_cells,
            width=512,
            height=512,
            viewport_width=512,
            viewport_height=512,
            seed=sim_seed,
            jitter=0.62,
            nucleus_fraction=nuc_frac,
            internal_scale=4,
            textured_nuclei=True,
        )
        s.current_objectiv = objective
        s._dof = s._dof_table.get(objective, 1.5)
        s.enable_fish_probes(
            locus_copies=locus_copies,
            amplified_fraction=amp_frac,
            deleted_fraction=del_frac,
            amplified_copies_range=amp_range,
            probe_intensity=244.0,
            probe_intensity_std=16.0,
            fwhm_world_px=fwhm,
            cluster_amplified=True,
        )
        return s

    # Primary high-NA 40x/60x field (~5-7 large spread adherent cells in 512x512 FOV)
    sim = _build(
        n_cells=64,
        sim_seed=seed + 3,
        locus_copies=2,
        amp_frac=0.22,
        del_frac=0.12,
        amp_range=(6, 10),
        objective=40,
        nuc_frac=0.38,
        fwhm=0.38,
    )
    _center_on_amplified_region(sim, fov_world=128.0)

    # 1 — High-NA DAPI nuclei + faint textured cytoplasmic silhouettes
    nuc = snap_channel(sim, mode=1, exposure=55.0)
    img1 = _tint_dapi(nuc)

    # 2 — Dual-color smFISH + nuclear probes (red/orange + green diffraction-limited puncta)
    fish_ch = snap_channel(sim, mode=sim._fish_mode_id, exposure=55.0)
    fish_grn = snap_channel(sim, mode=sim._fish_green_mode_id, exposure=55.0)
    orange_rgb = _tint_spectrum_orange(fish_ch)
    green_rgb = _tint_spectrum_green(fish_grn)
    img2 = np.clip(orange_rgb.astype(np.float32) + green_rgb.astype(np.float32), 0.0, 255.0).astype(np.uint8)

    # 3 — High-NA 3-color merge matching crisp 60x smFISH epifluorescence
    img3 = _merge_dapi_fish(img1, orange_rgb, green_rgb)

    # 4 — Second high-NA field showing another bursting vs basal cell contrast
    sim2 = _build(
        n_cells=60,
        sim_seed=seed + 11,
        locus_copies=2,
        amp_frac=0.25,
        del_frac=0.10,
        amp_range=(6, 10),
        objective=40,
        nuc_frac=0.39,
        fwhm=0.38,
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
