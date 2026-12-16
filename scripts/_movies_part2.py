"""Showcase movie recipes (part 2 of 3) for virtual-microscope backends.

Backends (13):
    histology, lipid_droplet, lysosome, malaria,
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
    """Calibrated BODIPY 493/503 emerald-to-chartreuse-gold LUT with fixed gain."""
    g = img[:, :, 0] if img.ndim == 3 else img
    t = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    r = np.clip((t ** 1.40) * 0.86 * 255.0, 0.0, 255.0)
    g_c = np.clip((t ** 0.90) * 1.00 * 255.0, 0.0, 255.0)
    b = np.clip((t ** 2.15) * 0.20 * 255.0, 0.0, 255.0)
    return np.stack([r, g_c, b], axis=-1).astype(np.uint8)


def _dapi_cobalt_fixed(img: np.ndarray, lo: float = 2.0, hi: float = 225.0) -> np.ndarray:
    """Calibrated DAPI royal/cobalt-blue epifluorescence LUT with fixed gain."""
    g = img[:, :, 0] if img.ndim == 3 else img
    t = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)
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


# ── 4. lysosome ──────────────────────────────────────────────────────────────


def _movie_lysosome(seed: int = 0) -> list[np.ndarray]:
    """20x live epithelial cells: LysoTracker (hot magenta) + DAPI trafficking & chloroquine swelling."""
    from virtual_microscope.backends.lysosome import create_sim

    stop_realtime_engine()
    sim = create_sim(n_cells=20, seed=seed)
    sim.enable_lysosomes(
        n_min=10,
        n_max=22,
        radius_min=1.2,
        radius_max=2.4,
        intensity_mean=210.0,
        intensity_std=35.0,
        diffusion_rate=0.55,
    )
    sim.current_objectiv = 20
    sim.camera_offset = np.array([0.0, 0.0], dtype=np.float64)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i == 40:
            # Perfuse chloroquine to induce osmotic lysosome swelling/vacuolation
            sim.state_devices["Perfusion"] = {"label": "Drug", "state": "4"}
        if i > 0:
            dt = 0.85 if i < 40 else 1.05
            sim.step(dt=dt)

        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
        dapi_raw = snap_mode(sim, mode=1, exposure=55.0)
        lyso_raw = snap_mode(sim, mode=3, exposure=58.0)

        dapi_rgb = _dapi_lyso_lut_fixed(dapi_raw)
        lyso_rgb = _lysotracker_lut_fixed(lyso_raw)
        fluo = screen_merge(lyso_rgb, dapi_rgb)

        # Brief phase-contrast intro -> luminous LysoTracker + DAPI over faint phase-contrast
        fluo_mix = smoothstep(0.0, 14.0, float(i))
        bf_w = 1.0 - 0.82 * fluo_mix
        fl_w = 1.02 * fluo_mix
        frames.append(overlay_fluo_on_bf(bf, fluo, bf_weight=bf_w, fluo_weight=fl_w))

    del sim
    return frames


# ── 5. malaria ───────────────────────────────────────────────────────────────


def _movie_malaria(seed: int = 0) -> list[np.ndarray]:
    """100x oil-immersion Giemsa thin smear XY scan -> chromatin-aid + RBC-overlay reveal."""
    from virtual_microscope.backends.malaria.sim import MalariaSmearSim

    stop_realtime_engine()
    sim = MalariaSmearSim(
        world_size=512,
        n_rbc=5000,
        n_wbc=14,
        parasitemia=0.20,
        stage_distribution={
            "ring": 0.34,
            "trophozoite": 0.26,
            "schizont": 0.22,
            "gametocyte": 0.18,
        },
        multi_infection_rate=0.18,
        applique_rate=0.35,
        seed=seed + 23,
    )
    sim.current_objectiv = 100

    # Locate an interior segmented neutrophil to anchor the end of our diagnostic scan
    end_off = np.array([15.0, -10.0], dtype=np.float64)
    for i_w in range(sim.n_wbc):
        if sim._wbc_types[i_w] == "neutrophil":
            wx, wy = float(sim._wbc_x[i_w]), float(sim._wbc_y[i_w])
            if 105.0 < wx < 405.0 and 105.0 < wy < 405.0:
                end_off = np.array([wx - 256.0 - 8.0, wy - 256.0 + 4.0], dtype=np.float64)
                break

    # Start offset ~78 world px away (~1.5 FOV widths at 100x) staying safely inside smear
    dx = -76.0 if end_off[0] > 0 else 76.0
    dy = -26.0 if end_off[1] > 0 else 26.0
    start_off = np.clip(end_off + np.array([dx, dy]), -165.0, 165.0)

    n_frames = 96
    frames: list[np.ndarray] = []

    # Pre-compute aligned end-of-scan Giemsa & auxiliary channels
    sim.camera_offset = end_off.copy()
    giemsa_end = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
    nuc_end = snap_mode(sim, mode=1, exposure=50.0)
    rbc_end = snap_mode(sim, mode=2, exposure=50.0)
    aid_end = _composite_max(
        tint_linear(nuc_end, LUT_MAGENTA, gain=1.08),
        tint_linear(rbc_end, LUT_CYAN, gain=0.95),
    )

    for i in range(n_frames):
        if i < 68:
            # Smooth S-curve XY diagnostic slide scan across 100x Giemsa thin smear
            s = smoothstep(0.0, 67.0, float(i))
            arc = np.sin(s * np.pi) * 14.0
            off = start_off * (1.0 - s) + end_off * s + np.array([0.0, arc])
            sim.camera_offset = off
            frames.append(to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0)))
        elif i < 80:
            # Smooth cross-fade from Giemsa -> crisp pixel-aligned chromatin-aid (magenta) + RBC-overlay (cyan)
            a = smoothstep(68.0, 79.0, float(i))
            frames.append(crossfade(giemsa_end, aid_end, a))
        else:
            # Hold crisp 100% aligned magenta chromatin-aid + cyan RBC-overlay composite
            frames.append(aid_end)

    del sim
    return frames


# ── 6. microfluidics ─────────────────────────────────────────────────────────


def _movie_microfluidics(seed: int = 0) -> list[np.ndarray]:
    """20x PDMS microfluidic channel with traps + laminar fluorescein gradient & DAPI."""
    from virtual_microscope.backends.microfluidics import create_sim

    stop_realtime_engine()
    sim = create_sim(
        n_cells=48,
        channel_width=100,
        flow_speed=2.6,
        n_traps=4,
        gradient=True,
        seed=seed,
        internal_scale=4,
    )
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    # Brief warmup so cells are distributed nicely along channel and traps
    for _ in range(8):
        sim.step(dt=0.5)

    # Calibrate fixed fluorescence dynamic range from initial frame (zero flicker)
    dapi0 = snap_mode(sim, mode=1, exposure=60.0).astype(np.float32)
    grad0 = snap_mode(sim, mode=2, exposure=60.0).astype(np.float32)
    dapi_lo = float(min(6.0, np.percentile(dapi0, 1.0)))
    dapi_hi = float(max(np.percentile(dapi0, 99.92), dapi_lo + 45.0))
    grad_lo = float(min(6.0, np.percentile(grad0, 1.0)))
    grad_hi = float(max(np.percentile(grad0, 99.85), grad_lo + 45.0))

    dapi_col = (35.0, 210.0, 255.0)
    fluo_col = (25.0, 245.0, 55.0)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i > 0:
            sim.step(dt=0.55)

        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
        if i < 24:
            # Pure phase-contrast laminar streaming past PDMS trapping posts
            frames.append(bf)
        else:
            dapi_raw = snap_mode(sim, mode=1, exposure=60.0)
            grad_raw = snap_mode(sim, mode=2, exposure=60.0)
            dapi_rgb = _tint_fixed_range(dapi_raw, dapi_col, dapi_lo, dapi_hi)
            grad_rgb = _tint_fixed_range(grad_raw, fluo_col, grad_lo, grad_hi)
            fluo_comp = _composite_max(dapi_rgb, grad_rgb)

            if i < 42:
                # Smoothly blend fluorescence over phase-contrast
                a = smoothstep(24.0, 41.0, float(i))
                frames.append(
                    overlay_fluo_on_bf(bf, fluo_comp, bf_weight=1.0 - 0.80 * a, fluo_weight=a)
                )
            elif i < 78:
                # Crisp multicolor fluorescence (DAPI nuclei + fluorescein gradient with cell shadows)
                # Keep a hint of BF fading out then holding pure fluorescence
                bf_w = 0.20 * (1.0 - smoothstep(42.0, 50.0, float(i)))
                frames.append(overlay_fluo_on_bf(bf, fluo_comp, bf_weight=bf_w, fluo_weight=1.0))
            else:
                # Smooth blend back to BF + fluorescence overlay
                a = smoothstep(78.0, 93.0, float(i))
                frames.append(
                    overlay_fluo_on_bf(bf, fluo_comp, bf_weight=0.35 * a, fluo_weight=1.0 - 0.12 * a)
                )

    del sim
    return frames


# ── 7. mito ──────────────────────────────────────────────────────────────────


def _movie_mito(seed: int = 0) -> list[np.ndarray]:
    """Spread mammalian cell: MitoTracker emerald reticulum + DAPI motility -> CCCP fragmentation."""
    from virtual_microscope.backends.mito import create_sim

    stop_realtime_engine()
    sim = create_sim(
        world_size=512,
        n_tubules=160,
        fission_rate=0.06,
        fusion_rate=0.04,
        fixed_dt=1.4,
        seed=seed,
        internal_scale=4,
    )
    sim.auto_step = False

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i == 34:
            # Apply CCCP protonophore uncoupler -> depolarization + network fragmentation
            sim.apply_drug("cccp", onset_rate=0.025)
        if i > 0:
            sim.step()

        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
        dapi_raw = snap_mode(sim, mode=1, exposure=55.0)
        # Smooth camera exposure compensation during late CCCP depolarization so
        # fragmented beaded puncta stay clearly visible while visibly dimming
        mito_exp = 60.0 + 55.0 * smoothstep(38.0, 95.0, float(i))
        mito_raw = snap_mode(sim, mode=2, exposure=mito_exp)

        dapi_rgb = tint_linear(dapi_raw, LUT_CYAN, gain=1.08, floor=2.0)
        mito_rgb = tint_linear(mito_raw, LUT_GFP, gain=1.32, floor=2.0, gamma=0.90)
        fluo = _composite_max(mito_rgb, dapi_rgb)

        # Phase-contrast reveal -> vivid MitoTracker + DAPI with faint phase-contrast context
        fluo_mix = smoothstep(0.0, 15.0, float(i))
        bf_w = 1.0 - 0.88 * fluo_mix
        fl_w = 1.05 * fluo_mix
        frames.append(overlay_fluo_on_bf(bf, fluo, bf_weight=bf_w, fluo_weight=fl_w))

    del sim
    return frames


# ── 8. neuron ────────────────────────────────────────────────────────────────


def _movie_neuron(seed: int = 0) -> list[np.ndarray]:
    """Primary cortical neuron network: phase-contrast -> GCaMP6f Ca2+ bursts + Synaptophysin."""
    from virtual_microscope.backends.neuron import create_sim

    stop_realtime_engine()
    sim = create_sim(n_neurons=8, world_size=512, seed=seed, internal_scale=4)
    sim.auto_step = False
    sim.enable_synaptic_connections()
    sim.enable_calcium_activity(
        frequency=0.22,
        decay_rate=0.28,
        peak_intensity=245,
        spread_radius=38,
        base_dim=0.38,
    )

    # Pre-snap static phase-contrast and synaptophysin channels (only MAP2/GCaMP6f changes!)
    bf_rgb = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
    syn_raw = snap_mode(sim, mode=2, exposure=55.0)
    syn_rgb = tint_linear(syn_raw, LUT_MAGENTA, gain=1.12, floor=1.0)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i >= 10:
            sim.step(dt=1.0)

        map2_raw = snap_mode(sim, mode=1, exposure=55.0)
        map2_rgb = tint_linear(map2_raw, LUT_GFP, gain=1.15, floor=1.0)
        fluo = _composite_max(map2_rgb, syn_rgb)

        if i < 20:
            a = smoothstep(4.0, 19.0, float(i))
            frames.append(crossfade(bf_rgb, fluo, a))
        else:
            frames.append(fluo)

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

        # Smoothly turn on blue SLM illumination discs over frames 6..15, fade before fluo reveal
        slm_on = smoothstep(6.0, 15.0, float(i))
        slm_off = 1.0 - smoothstep(54.0, 66.0, float(i))
        slm_alpha = 0.28 * slm_on * slm_off
        if slm_alpha > 0.005:
            bf_view = _overlay_mask(bf, mask, color=(55, 145, 255), alpha=slm_alpha)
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
    """5-bud intestinal organoid: 3D confocal Z-stack (DAPI + E-cad) -> BF forskolin swelling."""
    from virtual_microscope.backends.organoid import create_sim

    stop_realtime_engine()
    sim = create_sim(
        outer_radius=102,
        wall_thickness=24,
        n_cells=400,
        n_buds=5,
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
        d = _tint_fixed_range(snap_mode(sim, mode=1, exposure=55.0), dapi_col, 1.0, dapi_hi)
        e = _tint_fixed_range(snap_mode(sim, mode=2, exposure=55.0), ecad_col, 1.0, ecad_hi)
        return _composite_max(d, e)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i < 44:
            # Phase 1a: Confocal Z-stack sweep lower cobblestone pole (-88) -> equatorial (0) -> upper pole (+88)
            s = smoothstep(0.0, 43.0, float(i))
            z = -88.0 + 176.0 * s
            sim.set_focal_plane(z)
            frames.append(_snap_fluo_slice())
        elif i < 56:
            # Phase 1b: Smooth return glide from upper pole (+88) back to equatorial lumen (0)
            s = smoothstep(44.0, 55.0, float(i))
            z = 88.0 * (1.0 - s)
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
    """Iodine-stained onion epidermis: hypertonic plasmolysis & deplasmolysis -> DAPI + Calcofluor-White."""
    from virtual_microscope.backends.plant_cell import create_sim

    stop_realtime_engine()
    sim = create_sim(world_size=512, staining="iodine", seed=seed, internal_scale=4)

    # Calibrate fixed fluorescence LUT bounds from baseline frame (zero flicker)
    dapi0 = snap_mode(sim, mode=1, exposure=55.0).astype(np.float32)
    cfw0 = snap_mode(sim, mode=2, exposure=55.0).astype(np.float32)
    dapi_lo = float(np.percentile(dapi0, 0.5)) * 0.5
    dapi_hi = max(float(np.percentile(dapi0, 99.75)), dapi_lo + 40.0)
    cfw_lo = float(np.percentile(cfw0, 0.5)) * 0.5
    cfw_hi = max(float(np.percentile(cfw0, 99.75)), cfw_lo + 40.0)

    dapi_col = (92.0, 108.0, 255.0)
    cfw_col = (34.0, 214.0, 250.0)

    def _snap_bf_rgb() -> np.ndarray:
        bf = snap_mode(sim, mode=0, exposure=50.0)
        if bf.ndim == 3:
            bf = bf[..., ::-1].copy()  # PlantCellSim mode 0 is OpenCV BGR
        return to_rgb_gray(bf)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i == 6:
            # Apply hypertonic salt solution -> plasmolysis (protoplasts retract + Hechtian strands)
            sim.apply_salt(concentration=0.80)
        elif i == 40:
            # Wash with distilled water -> deplasmolysis (protoplasts re-expand)
            sim.apply_water()

        if 6 <= i < 40:
            sim.step(dt=0.68)
        elif 40 <= i < 68:
            sim.step(dt=1.08)

        bf_rgb = _snap_bf_rgb()
        if i < 68:
            frames.append(bf_rgb)
        elif i < 80:
            dapi_raw = snap_mode(sim, mode=1, exposure=55.0)
            cfw_raw = snap_mode(sim, mode=2, exposure=55.0)
            dapi_rgb = _tint_fixed_range(dapi_raw, dapi_col, dapi_lo, dapi_hi, core_desat=36.0)
            cfw_rgb = _tint_fixed_range(cfw_raw, cfw_col, cfw_lo, cfw_hi, core_desat=36.0)
            fluo = screen_merge(dapi_rgb, cfw_rgb)
            a = smoothstep(68.0, 79.0, float(i))
            frames.append(crossfade(bf_rgb, fluo, a))
        else:
            dapi_raw = snap_mode(sim, mode=1, exposure=55.0)
            cfw_raw = snap_mode(sim, mode=2, exposure=55.0)
            dapi_rgb = _tint_fixed_range(dapi_raw, dapi_col, dapi_lo, dapi_hi, core_desat=36.0)
            cfw_rgb = _tint_fixed_range(cfw_raw, cfw_col, cfw_lo, cfw_hi, core_desat=36.0)
            frames.append(screen_merge(dapi_rgb, cfw_rgb))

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

    # Pre-render end states for smooth crossfades between the 4 plates
    # Note: for clear plates, _render_clear_plate uses absolute Beer-Lambert OD (no percentile
    # re-normalization!), so animating `cur` from baseline -> target is 100% physically faithful!
    v_full = _render_clear_plate(data_v, assay_style="viability", seed=seed)
    e_full = _render_clear_plate(data_e, assay_style="elisa", seed=seed + 1)
    b_full = _render_clear_plate(data_b, assay_style="bradford", seed=seed + 2)

    # For black fluorescence plate, render dark-well baseline (all wells at low basal)
    # and full glowing plate, plus intermediate kinetic stages where brighter wells ignite first!
    f_dark = _render_black_fluorescence_plate(np.zeros_like(data_f), seed=seed + 3)
    f_full = _render_black_fluorescence_plate(data_f, seed=seed + 3)

    # 4 segments of 24 frames each = 96 frames total (with smooth 6-frame crossfades)
    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i < 23:
            # Segment 1 (0..22): MTT formazan purple viability development
            prog = smoothstep(0.0, 17.0, float(i))
            p = 0.18 + 0.82 * prog
            frames.append(_develop_clear(data_v, 700.0, p, "viability", seed))
        elif i < 46:
            # Segment 2 (23..45): Crossfade into TMB/HRP golden-amber ELISA development
            t_local = i - 23
            p = 0.15 + 0.85 * smoothstep(2.0, 18.0, float(t_local))
            e_cur = _develop_clear(data_e, 450.0, p, "elisa", seed + 1)
            if t_local < 5:
                a = smoothstep(0.0, 4.0, float(t_local))
                frames.append(crossfade(v_full, e_cur, a))
            else:
                frames.append(e_cur)
        elif i < 68:
            # Segment 3 (46..67): Crossfade into Coomassie Bradford metachromatic blue-to-brown shift
            t_local = i - 46
            p = 0.12 + 0.88 * smoothstep(2.0, 17.0, float(t_local))
            b_cur = _develop_clear(data_b, 1200.0, p, "bradford", seed + 2)
            if t_local < 5:
                a = smoothstep(0.0, 4.0, float(t_local))
                frames.append(crossfade(e_full, b_cur, a))
            else:
                frames.append(b_cur)
        else:
            # Segment 4 (68..95): Crossfade onto black-walled glowing emerald fluorescence plate
            t_local = i - 68
            p = 0.25 + 0.75 * smoothstep(4.0, 22.0, float(t_local))
            f_cur = crossfade(f_dark, f_full, p)
            if t_local < 5:
                a = smoothstep(0.0, 4.0, float(t_local))
                frames.append(crossfade(b_full, f_cur, a))
            else:
                frames.append(f_cur)

    return frames


# ── Recipe registry ──────────────────────────────────────────────────────────

RECIPES = {
    "histology": _movie_histology,
    "lipid_droplet": _movie_lipid_droplet,
    "lysosome": _movie_lysosome,
    "malaria": _movie_malaria,
    "microfluidics": _movie_microfluidics,
    "mito": _movie_mito,
    "neuron": _movie_neuron,
    "optogenetic": _movie_optogenetic,
    "organoid": _movie_organoid,
    "plant_cell": _movie_plant_cell,
    "plate_reader": _movie_plate_reader,
}
