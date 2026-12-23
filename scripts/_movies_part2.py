"""Showcase movie recipes (part 2 of 3) for virtual-microscope backends.

Backends (9):
    histology, lipid_droplet,
    microfluidics, mito, neuron, optogenetic, organoid,
    plant_cell, plate_reader.

All recipes produce 96 frames @ 20 fps (4.8 s), 512x512 uint8 RGB,
containing pure microscopy imagery only (no text, timestamps, scale bars,
or UI chrome).
"""

from __future__ import annotations

import cv2
import numpy as np

from generate_movies import (
    LUT_CYAN,
    LUT_DAPI,
    LUT_GFP,
    LUT_MAGENTA,
    crossfade,
    overlay_fluo_on_bf,
    screen_merge,
    smoothstep,
    snap_mode,
    stop_realtime_engine,
    tint_linear,
    to_rgb_gray,
)


# ── Local calibrated LUT helpers (fixed scaling — zero frame flicker) ────────


def _subpixel_zoom_crop(
    img: np.ndarray,
    cx: float,
    cy: float,
    zoom: float,
    out_size: int = 512,
) -> np.ndarray:
    """Smooth subpixel zoom and pan on a 512x512 RGB image using cubic resampling."""
    h, w = img.shape[:2]
    half_w = (w * 0.5) / zoom
    half_h = (h * 0.5) / zoom
    cx_c = float(np.clip(cx, half_w, w - half_w))
    cy_c = float(np.clip(cy, half_h, h - half_h))
    sx = out_size / (2.0 * half_w)
    sy = out_size / (2.0 * half_h)
    tx = (out_size * 0.5) - cx_c * sx
    ty = (out_size * 0.5) - cy_c * sy
    mat = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
    return cv2.warpAffine(
        img,
        mat,
        (out_size, out_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _bodipy_lut_fixed(img: np.ndarray, lo: float = 2.0, hi: float = 220.0) -> np.ndarray:
    """Calibrated BODIPY 493/503 emerald-lime LUT with fixed gain (matches showcase.py)."""
    g = img[:, :, 0] if img.ndim == 3 else img
    gf = g.astype(np.float32)
    above = np.maximum(gf - lo, 0.0)
    sub = np.clip(gf / max(lo, 1.0), 0.0, 1.0) * min(lo * 0.35, 2.0)
    t = np.clip((above + sub) / max(hi - lo, 1.0), 0.0, 1.0)
    r = np.clip((t ** 1.75) * 0.48 * 255.0, 0.0, 255.0)
    g_c = np.clip((t ** 0.90) * 1.00 * 255.0, 0.0, 255.0)
    b = np.clip((t ** 1.95) * 0.24 * 255.0, 0.0, 255.0)
    return np.stack([r, g_c, b], axis=-1).astype(np.uint8)


def _dapi_cobalt_fixed(img: np.ndarray, lo: float = 2.0, hi: float = 225.0) -> np.ndarray:
    """Calibrated DAPI royal/cobalt-blue epifluorescence LUT with fixed gain."""
    g = img[:, :, 0] if img.ndim == 3 else img
    gf = g.astype(np.float32)
    above = np.maximum(gf - lo, 0.0)
    sub = np.clip(gf / max(lo, 1.0), 0.0, 1.0) * min(lo * 0.35, 2.0)
    t = np.clip((above + sub) / max(hi - lo, 1.0), 0.0, 1.0)
    r = np.clip((t ** 1.60) * 0.24 * 255.0, 0.0, 255.0)
    g_c = np.clip((t ** 1.15) * 0.56 * 255.0, 0.0, 255.0)
    b = np.clip((t ** 0.90) * 1.00 * 255.0, 0.0, 255.0)
    return np.stack([r, g_c, b], axis=-1).astype(np.uint8)


def _lysotracker_lut_fixed(img: np.ndarray) -> np.ndarray:
    """Calibrated LysoTracker Deep Red / hot-magenta LUT (matches showcase.py)."""
    g = img[:, :, 0] if img.ndim == 3 else img
    x = np.clip(g.astype(np.float32) / 255.0, 0.0, 1.0)
    r = np.clip(x * 1.18, 0.0, 1.0)
    g_c = np.clip((x - 0.50) / 0.50, 0.0, 1.0) ** 1.60 * 0.85
    b = np.clip(x * 0.88 + np.clip(x - 0.62, 0.0, 1.0) * 0.45, 0.0, 1.0)
    return np.stack([r * 255.0, g_c * 255.0, b * 255.0], axis=-1).clip(0, 255).astype(np.uint8)


def _dapi_lyso_lut_fixed(img: np.ndarray) -> np.ndarray:
    """Calibrated royal-blue DAPI LUT matching lysosome/showcase.py."""
    g = img[:, :, 0] if img.ndim == 3 else img
    x = np.clip(g.astype(np.float32) / 255.0, 0.0, 1.0)
    r = np.clip(x * 0.16 + np.clip(x - 0.72, 0.0, 1.0) * 0.40, 0.0, 1.0)
    g_c = np.clip(x * 0.56 + np.clip(x - 0.65, 0.0, 1.0) * 0.25, 0.0, 1.0)
    b = np.clip(x * 1.12, 0.0, 1.0)
    return np.stack([r * 255.0, g_c * 255.0, b * 255.0], axis=-1).clip(0, 255).astype(np.uint8)


def _tint_fixed_range(
    img: np.ndarray,
    color_255: tuple[float, float, float],
    lo: float,
    hi: float,
    core_desat: float = 0.0,
) -> np.ndarray:
    """Map uint8 fluorescence to RGB using fixed [lo, hi] bounds (no per-frame stretch)."""
    g = (img[:, :, 0] if img.ndim == 3 else img).astype(np.float32)
    t = np.clip((g - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    out = np.empty((*g.shape, 3), dtype=np.float32)
    if core_desat > 0.0:
        core = np.clip((t - 0.82) / 0.18, 0.0, 1.0) ** 1.6 * core_desat
        out[..., 0] = t * color_255[0] + core
        out[..., 1] = t * color_255[1] + core
        out[..., 2] = t * color_255[2] + core * 0.35
    else:
        out[..., 0] = t * color_255[0]
        out[..., 1] = t * color_255[1]
        out[..., 2] = t * color_255[2]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _composite_max(*imgs: np.ndarray) -> np.ndarray:
    """Pixel-wise maximum merge of RGB images."""
    out = imgs[0].copy()
    for im in imgs[1:]:
        out = np.maximum(out, im)
    return out


# ── 2. histology ─────────────────────────────────────────────────────────────


def _movie_histology(seed: int = 0) -> list[np.ndarray]:
    """20x H&E whole-slide glide: Grade 0 normal crypts -> Grade 3 adenocarcinoma + H/E stain reveal."""
    from virtual_microscope.backends.histology import create_sim

    stop_realtime_engine()
    sim_norm = create_sim(tissue_type="glandular", seed=seed, grade=0, internal_scale=4)
    sim_norm.current_objectiv = 20

    sim_tum = create_sim(tissue_type="glandular", seed=seed + 10, grade=3, internal_scale=4)
    sim_tum.current_objectiv = 20

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        # Continuous smooth curved 20x XY slide trajectory across world space
        u = i / float(n_frames - 1)
        ox = -95.0 + 190.0 * smoothstep(0.0, 0.72, u) + 18.0 * smoothstep(0.72, 1.0, u)
        oy = -52.0 * np.cos(u * np.pi * 1.15) + 22.0 * np.sin(u * np.pi * 2.0)

        if i < 32:
            # Phase 1: Pure Grade 0 normal polarized glandular crypts & wavy pink stroma
            sim_norm.camera_offset = np.array([ox, oy], dtype=np.float64)
            frames.append(to_rgb_gray(snap_mode(sim_norm, mode=0, exposure=50.0)))
        elif i < 50:
            # Phase 2: Smooth glide transition from Grade 0 normal crypts into Grade 3 adenocarcinoma
            a = smoothstep(32.0, 49.0, float(i))
            sim_norm.camera_offset = np.array([ox, oy], dtype=np.float64)
            sim_tum.camera_offset = np.array([ox - 20.0, oy], dtype=np.float64)
            f0 = to_rgb_gray(snap_mode(sim_norm, mode=0, exposure=50.0))
            f3 = to_rgb_gray(snap_mode(sim_tum, mode=0, exposure=50.0))
            frames.append(crossfade(f0, f3, a))
        else:
            # Phase 3: Grade 3 adenocarcinoma + crisp Beer-Lambert H&E -> Hematoxylin -> Eosin -> H&E reveal
            sim_tum.camera_offset = np.array([ox - 20.0, oy], dtype=np.float64)
            if i < 58:
                frames.append(to_rgb_gray(snap_mode(sim_tum, mode=0, exposure=50.0)))
            elif i < 64:
                he = to_rgb_gray(snap_mode(sim_tum, mode=0, exposure=50.0))
                h_only = to_rgb_gray(snap_mode(sim_tum, mode=1, exposure=50.0))
                frames.append(crossfade(he, h_only, smoothstep(58.0, 63.0, float(i))))
            elif i < 71:
                # Hold pure Hematoxylin (blue-purple pleomorphic nuclei only)
                frames.append(to_rgb_gray(snap_mode(sim_tum, mode=1, exposure=50.0)))
            elif i < 76:
                h_only = to_rgb_gray(snap_mode(sim_tum, mode=1, exposure=50.0))
                e_only = to_rgb_gray(snap_mode(sim_tum, mode=2, exposure=50.0))
                frames.append(crossfade(h_only, e_only, smoothstep(71.0, 75.0, float(i))))
            elif i < 83:
                # Hold pure Eosin (pink cytoplasm & wavy collagen stroma only)
                frames.append(to_rgb_gray(snap_mode(sim_tum, mode=2, exposure=50.0)))
            elif i < 89:
                e_only = to_rgb_gray(snap_mode(sim_tum, mode=2, exposure=50.0))
                he = to_rgb_gray(snap_mode(sim_tum, mode=0, exposure=50.0))
                frames.append(crossfade(e_only, he, smoothstep(83.0, 88.0, float(i))))
            else:
                frames.append(to_rgb_gray(snap_mode(sim_tum, mode=0, exposure=50.0)))

    del sim_norm, sim_tum
    return frames


# ── 3. lipid_droplet ─────────────────────────────────────────────────────────


def _movie_lipid_droplet(seed: int = 0) -> list[np.ndarray]:
    """20x hepatocytes under oleic acid perfusion: BODIPY 493/503 + DAPI steatosis timelapse."""
    from virtual_microscope.backends.lipid_droplet import create_sim

    stop_realtime_engine()
    sim = create_sim(n_cells=25, seed=seed, steatotic_fraction=0.14)
    sim.enable_lipid_droplets(
        normal_n_range=(1, 4),
        steatotic_n_range=(10, 18),
        steatotic_fraction=0.14,
        radius_range=(2.8, 7.5),
        intensity_mean=162.0,
        intensity_std=42.0,
        macrovesicular_fraction=0.16,
    )
    sim.current_objectiv = 20
    sim.camera_offset = np.array([0.0, 0.0], dtype=np.float64)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i == 10:
            # Start oleic acid lipogenic perfusion
            sim.state_devices["Perfusion"] = {"label": "Drug", "state": "4"}
        if i > 0:
            sim.step(dt=0.65)

        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
        dapi_raw = snap_mode(sim, mode=1, exposure=52.0)
        bodipy_raw = snap_mode(sim, mode=3, exposure=52.0)

        dapi_rgb = _dapi_cobalt_fixed(dapi_raw, lo=2.0, hi=220.0)
        bodipy_rgb = _bodipy_lut_fixed(bodipy_raw, lo=2.0, hi=210.0)
        fluo = screen_merge(bodipy_rgb, dapi_rgb)

        # Smoothly reveal fluorescence over subtle phase-contrast hepatocyte borders
        fluo_mix = smoothstep(2.0, 16.0, float(i))
        bf_w = 1.0 - 0.76 * fluo_mix
        fl_w = 1.05 * fluo_mix
        frames.append(overlay_fluo_on_bf(bf, fluo, bf_weight=bf_w, fluo_weight=fl_w))

    del sim
    return frames


# ── 6. microfluidics ─────────────────────────────────────────────────────────


def _movie_microfluidics(seed: int = 0) -> list[np.ndarray]:
    """10x two-pump PDMS Y-junction laminar chemotaxis: co-flow -> pump flip -> Fickian diffusion."""
    from virtual_microscope.backends.microfluidics import create_sim
    from virtual_microscope.backends.microfluidics.showcase import _merge_phase_fluo_dapi

    stop_realtime_engine()
    sim = create_sim(
        n_cells=36,
        channel_width=152,
        pump_top="Medium",
        pump_bottom="Medium",
        seed=seed,
        internal_scale=4,
    )
    sim.current_objectiv = 10
    sim._dof = sim._dof_table.get(10, 8.0)

    # The cells are scattered and start to sense the gradient: accumulation is slow and
    # goes on during the whole movie
    for _ in range(4):
        sim.step(dt=1.0)

    # Calibrate fixed fluorescence dynamic range so diffusion decay is authentic (zero flicker)
    dapi0 = snap_mode(sim, mode=1, exposure=60.0).astype(np.float32)
    grad0 = snap_mode(sim, mode=2, exposure=55.0).astype(np.float32)
    dapi_lo, dapi_hi = 5.0, float(max(np.percentile(dapi0, 99.92), 145.0))
    grad_lo, grad_hi = 6.0, float(max(1.25 * np.percentile(grad0, 99.80), 200.0))

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i == 40:
            # Flip pump ratio -> green chemoattractant stream shifts upward, cells follow
            sim.set_pump_rates(pump_top="Slow", pump_bottom="Fast")
        elif i == 68:
            # Stop both pumps -> advection halts and remaining fluorescein diffuses flat
            sim.set_pump_rates(pump_top="Off", pump_bottom="Off")
        if i > 0:
            sim.step(dt=1.0)

        bf = snap_mode(sim, mode=0, exposure=50.0)
        if i < 18:
            # Pure phase-contrast Y-junction + polarized crawling amoeboid cells
            frames.append(to_rgb_gray(bf))
        else:
            dapi = snap_mode(sim, mode=1, exposure=60.0)
            grad = snap_mode(sim, mode=2, exposure=55.0)
            merged = _merge_phase_fluo_dapi(bf, grad, dapi, grad_lo, grad_hi, dapi_lo, dapi_hi)
            if i < 26:
                a = smoothstep(18.0, 25.0, float(i))
                bf_rgb = to_rgb_gray(bf).astype(np.float32)
                frames.append(
                    np.clip((1.0 - a) * bf_rgb + a * merged.astype(np.float32), 0.0, 255.0).astype(np.uint8)
                )
            else:
                frames.append(merged)

    del sim
    return frames


# ── 7. mito ──────────────────────────────────────────────────────────────────


def _movie_mito(seed: int = 0) -> list[np.ndarray]:
    """Living mitochondrial network: baseline reticulum -> CCCP -> washout recovery.

    The shot opens on the phase image of the cells, dissolves into the two dyes, drifts across the
    field, then watches one cell closely while an uncoupler takes the potential away and the washout
    lets the network knit itself back together.
    """
    from virtual_microscope.backends.mito import create_sim
    from virtual_microscope.backends.mito.showcase import compose_mito_tmrm_rgb

    stop_realtime_engine()
    sim = create_sim(
        world_size=512,
        n_tubules=560,
        n_cells=3,
        fission_rate=0.04,
        fusion_rate=0.04,
        fixed_dt=1.4,
        seed=seed,
        internal_scale=4,
    )
    sim.auto_step = False
    for _ in range(20):            # let the network settle before the camera starts
        sim.step()

    frames: list[np.ndarray] = []
    for i in range(96):
        if i == 30:                # move in on one cell for the drug
            sim.state_devices["Objective"] = {"label": "40x"}
        if i == 40:
            sim.state_devices["Perfusion"] = {"state": 4, "label": "Drug"}
        elif i == 70:
            sim.state_devices["Perfusion"] = {"state": 6, "label": "Wash"}
        if i > 0:
            sim.step()
        # The stage creeps the way a real one does, in fractions of a pixel
        sim.camera_offset = (14.0 * smoothstep(0.0, 95.0, float(i)) - 4.0,
                             9.0 * smoothstep(0.0, 95.0, float(i)))
        mt = snap_mode(sim, mode=2, exposure=64.0 + 12.0 * smoothstep(40.0, 95.0, float(i)))
        tm = snap_mode(sim, mode=3, exposure=70.0)
        fluo = compose_mito_tmrm_rgb(mt, tm)
        if i < 14:
            bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
            frames.append(crossfade(bf, fluo, smoothstep(0.0, 13.0, float(i))))
        else:
            frames.append(fluo)

    del sim
    return frames


# ── 8. neuron ────────────────────────────────────────────────────────────────


def _movie_neuron(seed: int = 0) -> list[np.ndarray]:
    """DIV 14 hippocampal neurons: phase over astrocyte carpet -> ChR2 SLM cascade -> Bicuculline burst."""
    from virtual_microscope.backends.neuron import create_sim

    stop_realtime_engine()
    sim = create_sim(n_neurons=8, world_size=512, seed=seed, internal_scale=4)
    sim.auto_step = False
    sim._ca_base_dim = 0.58

    adj = sim.get_connectivity_ground_truth().get("adjacency", {})
    cands = [i for i, n in enumerate(sim.neurons) if not n.get("inhibitory") and len(adj.get(i, [])) >= 1]
    tgt_i = max(cands, key=lambda i: len(adj.get(i, []))) if cands else 0
    tgt = sim.neurons[tgt_i]
    tx, ty, sr = int(round(tgt["soma_x"])), int(round(tgt["soma_y"])), int(round(tgt["soma_r"] * 1.45))
    slm_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(slm_mask, (tx, ty), sr, 255, -1)
    yy, xx = np.ogrid[:512, :512]
    ring = np.exp(-0.5 * ((np.hypot(xx - tx, yy - ty) - sr) / 1.4) ** 2)[..., None]

    frames: list[np.ndarray] = []
    for i in range(96):
        if i == 38:
            sim.apply_slm_mask(slm_mask)
        elif i == 43:
            sim.apply_slm_mask(np.zeros((512, 512), dtype=np.uint8))
        elif i == 66:
            sim.state_devices["Perfusion"] = {"state": 5, "label": "Drug_B"}
        if i > 0:
            sim.step(dt=0.65 if i < 24 else 0.90)

        a = smoothstep(18.0, 32.0, float(i))
        if a <= 0.0:
            frames.append(to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0)))
            continue
        map2_rgb = tint_linear(snap_mode(sim, mode=1, exposure=54.0), LUT_GFP, gain=1.16, floor=1.5)
        syn_rgb = tint_linear(snap_mode(sim, mode=2, exposure=54.0), LUT_MAGENTA, gain=1.15, floor=1.5)
        fluo = screen_merge(map2_rgb, syn_rgb)
        if 38 <= i < 45:
            fluo = np.clip(fluo.astype(np.float32) + ring * np.array([40.0, 195.0, 255.0]) * 0.60, 0, 255).astype(np.uint8)
        frames.append(crossfade(to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0)), fluo, a) if a < 1.0 else fluo)

    del sim
    return frames


# ── 9. optogenetic ───────────────────────────────────────────────────────────


def _movie_optogenetic(seed: int = 0) -> list[np.ndarray]:
    """Polarized fibroblasts steered upward by blue SLM discs -> live F-actin + DAPI reveal."""
    from virtual_microscope.backends.optogenetic import create_sim
    from virtual_microscope.backends.optogenetic.showcase import (
        _build_top_mask,
        _merge_fluo_rgb,
        _overlay_mask,
    )

    stop_realtime_engine()
    # Oversized 768x768 coverslip eliminates toroidal edge wrapping in the 512x512 FOV
    sim = create_sim(n_cells=68, world_size=768, base_radius=19.5, seed=seed)
    sim.camera_offset = np.array([128.0, 128.0], dtype=np.float64)
    sim.auto_step = False

    n_frames = 100
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        mask = _build_top_mask(sim)
        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=95.0))

        # Smoothly turn on soft optical blue SLM illumination discs over frames 6..15
        slm_on = smoothstep(6.0, 15.0, float(i))
        slm_off = 1.0 - smoothstep(54.0, 66.0, float(i))
        slm_alpha = 0.15 * slm_on * slm_off
        if slm_alpha > 0.005:
            bf_view = _overlay_mask(bf, mask, color=(36, 178, 255), alpha=slm_alpha)
        else:
            bf_view = bf

        # Crossfade into live migrating F-actin + DAPI over frames 56..68 so substrate-anchored
        # stress-fiber assembly/disassembly is clearly visible during frames 68..100!
        fluo_alpha = smoothstep(56.0, 68.0, float(i))
        if fluo_alpha <= 0.0:
            frames.append(bf_view)
        else:
            nuc_raw = snap_mode(sim, mode=1, exposure=100.0)
            mem_raw = snap_mode(sim, mode=2, exposure=108.0)
            fluo = _merge_fluo_rgb(nuc_raw, mem_raw)
            frames.append(crossfade(bf_view, fluo, fluo_alpha))

        # Advance optogenetic closed-loop stimulation & passive-tail fibroblast crawling
        if i < 8:
            for _ in range(3):
                sim.step(dt=0.025)
        else:
            for sub in range(7):
                if sub % 4 == 0:
                    cur_mask = _build_top_mask(sim)
                sim.apply_optogenetic_stimulator(cur_mask)
                sim.step(dt=0.025)

    del sim
    return frames


# ── 10. organoid ─────────────────────────────────────────────────────────────


def _movie_organoid(seed: int = 0) -> list[np.ndarray]:
    """7-bud intestinal organoid: 3D confocal Z-stack (DAPI + E-cad) -> BF forskolin swelling."""
    from virtual_microscope.backends.organoid import create_sim

    stop_realtime_engine()
    sim = create_sim(
        outer_radius=102,
        wall_thickness=24,
        n_cells=480,
        n_buds=7,
        seed=seed,
        internal_scale=4,
        lumen_opacity=0.6,
    )
    sim.enable_swelling(swell_rate=1.8, max_expansion=38.0, shrink_rate=0.5)

    dapi_col = (45.0, 145.0, 255.0)
    ecad_col = (35.0, 235.0, 60.0)

    # Calibrate fixed fluorescence maxima at equatorial plane (z=0) so poles stay authentic
    sim.set_focal_plane(0.0)
    dapi_eq = snap_mode(sim, mode=1, exposure=55.0).astype(np.float32)
    ecad_eq = snap_mode(sim, mode=2, exposure=55.0).astype(np.float32)
    dapi_hi = max(float(np.percentile(dapi_eq, 99.8)), 165.0)
    ecad_hi = max(float(np.percentile(ecad_eq, 99.8)), 165.0)

    def _snap_fluo_slice() -> np.ndarray:
        d = _tint_fixed_range(snap_mode(sim, mode=1, exposure=55.0), dapi_col, 0.0, dapi_hi)
        e = _tint_fixed_range(snap_mode(sim, mode=2, exposure=55.0), ecad_col, 0.0, ecad_hi)
        return screen_merge(d, e)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i < 44:
            # Phase 1a: Confocal Z-stack sweep lower off-plane buds (-68) -> equatorial (0) -> upper (+68)
            s = smoothstep(0.0, 43.0, float(i))
            z = -68.0 + 136.0 * s
            sim.set_focal_plane(z)
            frames.append(_snap_fluo_slice())
        elif i < 56:
            # Phase 1b: Smooth return glide from upper plane (+68) back to equatorial lumen (0)
            s = smoothstep(44.0, 55.0, float(i))
            z = 68.0 * (1.0 - s)
            sim.set_focal_plane(z)
            frames.append(_snap_fluo_slice())
        else:
            # Phase 2: Equatorial brightfield + live forskolin/CFTR lumen swelling
            sim.set_focal_plane(0.0)
            if i == 56:
                sim.state_devices["Perfusion"] = {"label": "Drug"}
            sim.step(dt=0.65)
            bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
            if i < 68:
                fl = _snap_fluo_slice()
                a = smoothstep(56.0, 67.0, float(i))
                frames.append(crossfade(fl, bf, a))
            else:
                frames.append(bf)

    del sim
    return frames


# ── 12. plant_cell ───────────────────────────────────────────────────────────


def _movie_plant_cell(seed: int = 0) -> list[np.ndarray]:
    """Living green Elodea: cyclosis -> Perfusion plasmolysis & washout -> Chlorophyll+Calcofluor+DAPI."""
    from virtual_microscope.backends.plant_cell import create_sim

    stop_realtime_engine()
    sim = create_sim(world_size=512, staining="elodea", seed=seed, internal_scale=4)

    dapi0 = snap_mode(sim, mode=1, exposure=55.0).astype(np.float32)
    cfw0 = snap_mode(sim, mode=2, exposure=55.0).astype(np.float32)
    chl0 = snap_mode(sim, mode=3, exposure=55.0).astype(np.float32)
    dapi_lo, dapi_hi = float(np.percentile(dapi0, 0.5)) * 0.5, max(float(np.percentile(dapi0, 99.8)), 45.0)
    cfw_lo, cfw_hi = float(np.percentile(cfw0, 0.5)) * 0.5, max(float(np.percentile(cfw0, 99.75)), 45.0)
    chl_lo, chl_hi = float(np.percentile(chl0, 0.5)) * 0.5, max(float(np.percentile(chl0, 99.7)), 45.0)

    def _snap_bf_rgb() -> np.ndarray:
        bf = snap_mode(sim, mode=0, exposure=50.0)
        return to_rgb_gray(bf[..., ::-1].copy() if bf.ndim == 3 else bf)

    frames: list[np.ndarray] = []
    for i in range(96):
        if i == 16:
            sim.state_devices["Perfusion"] = {"label": "Drug", "state": "4"}
        elif i == 46:
            sim.state_devices["Perfusion"] = {"label": "Wash", "state": "6"}
        if i > 0:
            sim.step(dt=0.85 if i < 46 else 1.05)

        bf_rgb = _snap_bf_rgb()
        if i < 68:
            frames.append(bf_rgb)
        else:
            dapi_rgb = _tint_fixed_range(snap_mode(sim, mode=1, exposure=55.0), (88.0, 118.0, 255.0), dapi_lo, dapi_hi, core_desat=34.0)
            cfw_rgb = _tint_fixed_range(snap_mode(sim, mode=2, exposure=55.0), (34.0, 218.0, 252.0), cfw_lo, cfw_hi, core_desat=34.0)
            chl_rgb = _tint_fixed_range(snap_mode(sim, mode=3, exposure=55.0), (255.0, 56.0, 68.0), chl_lo, chl_hi, core_desat=34.0)
            fluo = screen_merge(screen_merge(chl_rgb, cfw_rgb), dapi_rgb)
            a = smoothstep(68.0, 79.0, float(i))
            frames.append(crossfade(bf_rgb, fluo, a) if a < 1.0 else fluo)

    del sim
    return frames


# ── 13. plate_reader ─────────────────────────────────────────────────────────


def _movie_plate_reader(seed: int = 0) -> list[np.ndarray]:
    """Photorealistic 96-well microplates: animated MTT -> TMB ELISA -> Bradford -> Fluorescence tour."""
    from virtual_microscope.backends.plate_reader import create_sim
    from virtual_microscope.backends.plate_reader.showcase import (
        _render_black_fluorescence_plate,
        _render_clear_plate,
    )

    stop_realtime_engine()

    # Capture live 8x12 plate reader detector readings for all 4 assay presets
    sim_v = create_sim(assay_type="viability", seed=seed)
    data_v = snap_mode(sim_v, mode=0, exposure=50.0, intensity=1.0).astype(np.float32)

    sim_e = create_sim(assay_type="elisa", seed=seed + 1)
    data_e = snap_mode(sim_e, mode=0, exposure=50.0, intensity=1.0).astype(np.float32)

    sim_b = create_sim(assay_type="bradford", seed=seed + 2)
    data_b = snap_mode(sim_b, mode=0, exposure=50.0, intensity=1.0).astype(np.float32)

    sim_f = create_sim(assay_type="kinase", seed=seed + 3)
    data_f = snap_mode(sim_f, mode=0, exposure=50.0, intensity=1.0).astype(np.float32)

    del sim_v, sim_e, sim_b, sim_f

    # Smooth column-staggered kinetic development envelope (8x12) so color rises organically
    col_idx = np.linspace(0.0, 1.0, 12, dtype=np.float32)[None, :]
    row_idx = np.linspace(0.0, 1.0, 8, dtype=np.float32)[:, None]

    def _develop_clear(
        target: np.ndarray,
        baseline: float,
        progress: float,
        style: str,
        plate_seed: int,
    ) -> np.ndarray:
        # Per-well smooth reaction progress with gentle enzymatic wave
        p_well = np.clip((progress * 1.28 - 0.14 * col_idx - 0.08 * row_idx), 0.0, 1.0)
        p_well = p_well * p_well * (3.0 - 2.0 * p_well)
        cur = baseline + (target - baseline) * p_well
        return _render_clear_plate(cur, assay_style=style, seed=plate_seed)

    # 4 segments of 24 frames each = 96 frames total (continuous kinetic ramps, 0 frozen frames)
    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i < 23:
            # Segment 1 (0..22): MTT formazan purple viability continuous kinetic development
            prog = smoothstep(0.0, 22.0, float(i))
            p = 0.16 + 0.84 * prog
            frames.append(_develop_clear(data_v, 700.0, p, "viability", seed))
        elif i < 46:
            # Segment 2 (23..45): Crossfade into TMB/HRP golden-amber ELISA continuous development
            t_local = i - 23
            p = 0.14 + 0.86 * smoothstep(0.0, 22.0, float(t_local))
            e_cur = _develop_clear(data_e, 450.0, p, "elisa", seed + 1)
            if t_local < 6:
                a = smoothstep(0.0, 5.0, float(t_local))
                v_live = _develop_clear(data_v, 700.0, 1.0, "viability", seed)
                frames.append(crossfade(v_live, e_cur, a))
            else:
                frames.append(e_cur)
        elif i < 68:
            # Segment 3 (46..67): Crossfade into Coomassie Bradford metachromatic blue-to-brown shift
            t_local = i - 46
            p = 0.12 + 0.88 * smoothstep(0.0, 21.0, float(t_local))
            b_cur = _develop_clear(data_b, 1200.0, p, "bradford", seed + 2)
            if t_local < 6:
                a = smoothstep(0.0, 5.0, float(t_local))
                e_live = _develop_clear(data_e, 450.0, 1.0, "elisa", seed + 1)
                frames.append(crossfade(e_live, b_cur, a))
            else:
                frames.append(b_cur)
        else:
            # Segment 4 (68..95): Crossfade onto black-walled glowing emerald kinetic fluorescence plate
            t_local = i - 68
            prog = smoothstep(0.0, 27.0, float(t_local))
            p_well = np.clip((prog * 1.25 - 0.12 * col_idx - 0.08 * row_idx), 0.0, 1.0)
            p_well = 0.12 + 0.88 * (p_well * p_well * (3.0 - 2.0 * p_well))
            f_cur = _render_black_fluorescence_plate(data_f * p_well, seed=seed + 3)
            if t_local < 6:
                a = smoothstep(0.0, 5.0, float(t_local))
                b_live = _develop_clear(data_b, 1200.0, 1.0, "bradford", seed + 2)
                frames.append(crossfade(b_live, f_cur, a))
            else:
                frames.append(f_cur)

    return frames


# ── Recipe registry ──────────────────────────────────────────────────────────

RECIPES = {
    "histology": _movie_histology,
    "lipid_droplet": _movie_lipid_droplet,
    "microfluidics": _movie_microfluidics,
    "mito": _movie_mito,
    "neuron": _movie_neuron,
    "optogenetic": _movie_optogenetic,
    "organoid": _movie_organoid,
    "plant_cell": _movie_plant_cell,
    "plate_reader": _movie_plate_reader,
}
