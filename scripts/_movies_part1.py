"""Showcase movie recipes (part 1 of 3): 14 backends.

Backends:
    bacteria, blood_smear, calcium, cardio, celegans, cleavage_furrow,
    colony_counter, dictyostelium, erk_ktr, fibroblast, fish,
    flow_cytometry, fucci, gel_doc.

Every recipe takes ``seed: int = 0`` and returns a list of 96 RGB uint8
(512, 512, 3) frames (4.8 s @ 20 fps) containing pure microscopy imagery
with zero text overlays, timestamps, scale bars, or UI borders.
"""

from __future__ import annotations

import cv2
import numpy as np

from generate_movies import (
    crossfade,
    overlay_fluo_on_bf,
    screen_merge,
    smoothstep,
    snap_mode,
    stop_realtime_engine,
    to_rgb_gray,
)


# ── Local optical helpers ────────────────────────────────────────────────────

def _linear_lut(
    gray: np.ndarray,
    rgb: tuple[float, float, float],
    lo: float = 0.0,
    hi: float = 255.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Fixed-calibration linear/gamma LUT (no per-frame auto-stretch flicker)."""
    g = gray[:, :, 0] if gray.ndim == 3 else gray
    denom = max(hi - lo, 1.0)
    t = np.clip((g.astype(np.float32) - lo) / denom, 0.0, 1.0)
    if gamma != 1.0:
        t = np.power(t, gamma)
    out = np.empty((*t.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(t * rgb[0], 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(t * rgb[1], 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip(t * rgb[2], 0.0, 255.0).astype(np.uint8)
    return out


def _zoom_pan(
    img: np.ndarray,
    zoom: float = 1.0,
    cx: float | None = None,
    cy: float | None = None,
) -> np.ndarray:
    """Sub-pixel smooth Lanczos zoom & pan centered at (cx, cy)."""
    h, w = img.shape[:2]
    if cx is None:
        cx = w * 0.5
    if cy is None:
        cy = h * 0.5
    if abs(zoom - 1.0) < 1e-4 and abs(cx - w * 0.5) < 1e-3 and abs(cy - h * 0.5) < 1e-3:
        return img
    z = max(1.0, float(zoom))
    # Clamp center so crop never leaves image bounds
    half_w = w / (2.0 * z)
    half_h = h / (2.0 * z)
    cx = float(np.clip(cx, half_w, w - half_w))
    cy = float(np.clip(cy, half_h, h - half_h))
    tx = w * 0.5 - cx * z
    ty = h * 0.5 - cy * z
    M = np.array([[z, 0.0, tx], [0.0, z, ty]], dtype=np.float32)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _center_camera(sim, wx: float, wy: float) -> None:
    """Position stage camera so world coordinate (wx, wy) sits at viewport center."""
    sim.camera_offset = np.array(
        [wx - sim.viewport_width * 0.5, wy - sim.viewport_height * 0.5],
        dtype=np.float64,
    )


# ── 1. bacteria ──────────────────────────────────────────────────────────────

def movie_bacteria(seed: int = 0) -> list[np.ndarray]:
    """100x agarose-pad E. coli microcolonies growing & dividing into palisade rafts.

    Phase-contrast intro -> smooth cross-fade into multicolor Phase + GFP + DAPI
    bi-lobed nucleoids composite as colonies keep elongating and dividing.
    """
    from virtual_microscope.backends.bacteria import create_sim

    stop_realtime_engine()
    sim = create_sim(n_cells=30, seed=seed, world_size=512, internal_scale=4)
    sim.auto_step = False
    sim.current_objectiv = 100
    sim._dof = sim._dof_table.get(100, 0.6)

    cx0, cy0 = sim.width * 0.5, sim.height * 0.5
    sim.seed_microcolonies(
        centers=[
            (cx0 - 9.0, cy0 - 7.0),
            (cx0 + 13.0, cy0 + 9.0),
            (cx0 - 14.0, cy0 + 15.0),
            (cx0 + 15.0, cy0 - 15.0),
            (cx0 + 1.0, cy0 + 19.0),
        ],
        growth_steps=42,
        dt=1.0,
        temperature=37.0,
    )
    sim.state_devices["Temperature"] = {"label": "37.0"}

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i > 0:
            sim.step(dt=0.55)

        bf = snap_mode(sim, mode=0, exposure=50.0, intensity=1.0)
        bf_rgb = to_rgb_gray(bf)

        alpha = smoothstep(30, 50, i)
        if alpha <= 0.0:
            frames.append(bf_rgb)
            continue

        gfp = snap_mode(sim, mode=1, exposure=50.0, intensity=1.0)
        dapi = snap_mode(sim, mode=2, exposure=55.0, intensity=1.0)

        # Calibrated gains from bacteria/showcase.py
        phase_base = bf_rgb.astype(np.float32) * 0.28
        gfp_rgb = _linear_lut(gfp, (0.02 * 255.0 * 0.88, 0.78 * 255.0 * 0.88, 0.03 * 255.0 * 0.88))
        dapi_rgb = _linear_lut(dapi, (0.12 * 255.0 * 1.10, 0.38 * 255.0 * 1.10, 1.00 * 255.0 * 1.10))
        comp = np.clip(
            phase_base + gfp_rgb.astype(np.float32) + dapi_rgb.astype(np.float32),
            0.0,
            255.0,
        ).astype(np.uint8)
        frames.append(crossfade(bf_rgb, comp, alpha))

    return frames


# ── 2. blood_smear ───────────────────────────────────────────────────────────

def movie_blood_smear(seed: int = 0) -> list[np.ndarray]:
    """100x Wright-Giemsa peripheral blood smear: Z-focus rack + smooth XY slide scan."""
    from virtual_microscope.backends.blood_smear.sim import BloodSmearSim
    from virtual_microscope.backends.blood_smear.showcase import _place_featured_wbcs

    stop_realtime_engine()
    sim = BloodSmearSim(
        world_size=512,
        n_rbc=960,
        n_wbc=26,
        n_platelets=165,
        abnormal_rbc={
            "sickle": 0.07,
            "target": 0.07,
            "spherocyte": 0.05,
            "elliptocyte": 0.05,
            "schistocyte": 0.04,
        },
        rouleaux_fraction=0.14,
        seed=seed + 23,
        internal_scale=4,
    )
    sim.current_objectiv = 100
    sim._dof = sim._dof_table.get(100, 0.5)

    # Anchor mid-point of slide scan near a prominent rouleaux stack near center
    mid_x, mid_y = 256.0, 256.0
    if sim._rouleaux_stacks:
        best_stack = min(
            sim._rouleaux_stacks,
            key=lambda st: (st["center"][0] - 256.0) ** 2 + (st["center"][1] - 256.0) ** 2,
        )
        mid_x = float(np.clip(best_stack["center"][0], 140.0, 372.0))
        mid_y = float(np.clip(best_stack["center"][1], 140.0, 372.0))

    # Place rich hematology differential cleanly along a gentle diagonal S-curve path
    _place_featured_wbcs(
        sim,
        mid_x,
        mid_y,
        [
            ("neutrophil", -52.0, -24.0),
            ("lymphocyte", -34.0, -4.0),
            ("monocyte", -8.0, -14.0),
            ("eosinophil", 18.0, 12.0),
            ("basophil", 44.0, 6.0),
            ("neutrophil", 56.0, 26.0),
        ],
        clear_fov_radius=95.0,
    )

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        u = i / (n_frames - 1)
        # Smooth ease-in-out glide across ~120 world-px (~1.9 FOV widths at 100x)
        s = smoothstep(0.0, 1.0, u)
        wx = mid_x - 58.0 + 116.0 * s
        wy = mid_y - 24.0 + 48.0 * s + 9.0 * np.sin(2.0 * np.pi * s)

        # Brief smooth Z-focus rack from softly defocused into razor-sharp oil-immersion focus
        z_t = 1.0 - smoothstep(0.0, 22.0, float(i))
        sim.focal_plane = float(sim.tissue_z + 2.8 * z_t)

        _center_camera(sim, wx, wy)
        frame = snap_mode(sim, mode=0, exposure=50.0, intensity=1.0)
        frames.append(to_rgb_gray(frame))

    return frames


# ── 3. calcium ───────────────────────────────────────────────────────────────

def _calcium_gcamp_lut(img: np.ndarray) -> np.ndarray:
    """Photorealistic emerald-GFP LUT with highlight warmth (from calcium/showcase.py)."""
    g = img[:, :, 0] if img.ndim == 3 else img
    v = g.astype(np.float32) * (1.0 / 255.0)
    v3 = v * v * v
    out = np.empty((*v.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip((0.08 * v + 0.22 * v3) * 255.0, 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(v * 255.0, 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip((0.20 * v + 0.16 * v3) * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def movie_calcium(seed: int = 0) -> list[np.ndarray]:
    """Epithelial monolayer with SLM-triggered propagating GCaMP6f calcium waves."""
    from virtual_microscope.backends.calcium import create_sim

    stop_realtime_engine()
    sim = create_sim(grid_size=512, n_sources=0, n_cells=200, seed=seed, internal_scale=4)
    sim.auto_step = False
    sim.current_objectiv = 10
    sim._dof = sim._dof_table.get(10, 6.0)

    # Static cobblestone phase-contrast and E-cadherin junction references
    bf_static = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0))
    ecad_raw = snap_mode(sim, mode=2, exposure=55.0, intensity=1.0)
    ecad_rgb = _linear_lut(ecad_raw, (255.0, 108.0, 42.0))
    backdrop = np.clip(
        bf_static.astype(np.float32) * 0.22 + ecad_rgb.astype(np.float32) * 0.20,
        0.0,
        255.0,
    ).astype(np.uint8)

    # SLM masks for two staggered optogenetic calcium-wave triggers that collide & annihilate
    mask1 = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(mask1, (150, 185), 26, 255, -1)
    mask2 = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(mask2, (375, 345), 26, 255, -1)
    mask_off = np.zeros((512, 512), dtype=np.uint8)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Fire SLM pulse #1 at frames 6-8, pulse #2 at opposite corner at frames 34-36
        if 6 <= i <= 8:
            sim._handle_mask(mask1)
        elif 34 <= i <= 36:
            sim._handle_mask(mask2)
        else:
            sim._handle_mask(mask_off)

        if i > 0:
            sim.step(dt=0.11)

        alpha = smoothstep(8, 20, i)
        if alpha <= 0.0:
            bf_now = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0))
            frames.append(bf_now)
            continue

        gcamp = snap_mode(sim, mode=1, exposure=55.0, intensity=1.0)
        gcamp_rgb = _calcium_gcamp_lut(gcamp)
        comp = screen_merge(backdrop, gcamp_rgb)
        if alpha < 1.0:
            bf_now = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0))
            frames.append(crossfade(bf_now, comp, alpha))
        else:
            frames.append(comp)

    return frames


# ── 4. cardio ────────────────────────────────────────────────────────────────

def movie_cardio(seed: int = 0) -> list[np.ndarray]:
    """20x swirling iPSC-cardiomyocyte syncytium beating rhythmically.

    Brief phase-contrast contraction reveal -> smooth cross-fade into vivid
    GCaMP6f (green) systolic waves + Cx43/N-cadherin (amber-orange) junctions.
    """
    from virtual_microscope.backends.cardio import create_sim

    stop_realtime_engine()
    sim = create_sim(
        grid_size=512,
        n_cells=300,
        normal_freq=1.1,
        arrhythmia_fraction=0.0,
        coupling_strength=2.4,
        seed=seed,
        internal_scale=4,
    )
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    # Calibrate Cx43 junctional bounds once at baseline
    cx43_probe = snap_mode(sim, mode=2, exposure=60.0, intensity=1.0)
    cx43_lo = float(np.percentile(cx43_probe, 1.0))
    cx43_hi = max(cx43_lo + 20.0, float(np.percentile(cx43_probe, 99.80)))

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i > 0:
            sim.step(dt=0.22)

        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0))
        alpha = smoothstep(12, 24, i)
        if alpha <= 0.0:
            frames.append(bf)
            continue

        gcamp = snap_mode(sim, mode=1, exposure=55.0, intensity=1.0)
        cx43 = snap_mode(sim, mode=2, exposure=60.0, intensity=1.0)

        # Fixed diastolic floor subtraction makes every beat pulse dark -> blazing emerald
        gcamp_rgb = _linear_lut(gcamp, (18.0, 245.0, 72.0), lo=28.0, hi=250.0, gamma=1.22)
        cx43_rgb = _linear_lut(cx43, (255.0, 118.0, 32.0), lo=cx43_lo, hi=cx43_hi)
        fluo = screen_merge(gcamp_rgb, (cx43_rgb.astype(np.float32) * 0.80).astype(np.uint8))
        comp = overlay_fluo_on_bf(bf, fluo, bf_weight=0.18, fluo_weight=1.0)
        frames.append(crossfade(bf, comp, alpha))

    return frames


# ── 5. celegans ──────────────────────────────────────────────────────────────

def movie_celegans(seed: int = 0) -> list[np.ndarray]:
    """20x crawling C. elegans: Nomarski DIC -> myo-2::GFP pharynx + myo-3::mCherry muscle."""
    from virtual_microscope.backends.celegans import create_sim

    stop_realtime_engine()
    sim = create_sim(world_size=1024, worm_length=240.0, worm_width=20.0, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    cam_x, cam_y = sim.get_body_center()
    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i > 0:
            sim.step(dt=0.05)

        wx, wy = sim.get_body_center()
        # Smoothly damped camera follow so agar background visibly drifts past the crawling worm
        cam_x += 0.16 * (wx - cam_x)
        cam_y += 0.16 * (wy - cam_y)
        margin = 135.0
        cam_x = float(np.clip(cam_x, margin, sim.width - margin))
        cam_y = float(np.clip(cam_y, margin, sim.height - margin))
        _center_camera(sim, cam_x, cam_y)

        dic = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0))
        alpha = smoothstep(28, 48, i)
        if alpha <= 0.0:
            frames.append(dic)
            continue

        gfp = snap_mode(sim, mode=1, exposure=55.0, intensity=1.0)
        mch = snap_mode(sim, mode=2, exposure=55.0, intensity=1.0)
        gfp_rgb = _linear_lut(gfp, (30.0, 255.0, 50.0))
        mch_rgb = _linear_lut(mch, (255.0, 35.0, 95.0))
        fluo = screen_merge(gfp_rgb, mch_rgb)
        comp = overlay_fluo_on_bf(dic, fluo, bf_weight=0.38, fluo_weight=1.0)
        frames.append(crossfade(dic, comp, alpha))

    return frames


# ── 6. cleavage_furrow ───────────────────────────────────────────────────────

def movie_cleavage_furrow(seed: int = 0) -> list[np.ndarray]:
    """20x cytokinesis: phase-contrast + Myosin-II-mRFP contractile ring peak & abscission."""
    from virtual_microscope.backends.cleavage_furrow import create_sim

    stop_realtime_engine()
    sim = create_sim(n_cells=12, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20

    # Pick the cell near center that maximizes the number of dividing cells inside the 20x FOV
    cx_all = np.asarray(sim._mother_cx, dtype=np.float64)
    cy_all = np.asarray(sim._mother_cy, dtype=np.float64)
    best_cx, best_cy = sim.width * 0.5, sim.height * 0.5
    best_score = -1e9
    for cx, cy in zip(cx_all, cy_all):
        tx = float(np.clip(cx, 128.0, sim.width - 128.0))
        ty = float(np.clip(cy, 128.0, sim.height - 128.0))
        in_fov = np.sum((np.abs(cx_all - tx) < 105.0) & (np.abs(cy_all - ty) < 105.0))
        dist_center = np.hypot(tx - 256.0, ty - 256.0)
        score = float(in_fov) * 10.0 - dist_center * 0.04
        if score > best_score:
            best_score = score
            best_cx, best_cy = tx, ty
    _center_camera(sim, best_cx, best_cy)

    # Probe peak myosin intensity at mid-ingression on a shadow copy so LUT scale stays fixed
    probe_sim = create_sim(n_cells=12, seed=seed)
    probe_sim.auto_step = False
    probe_sim.current_objectiv = 20
    _center_camera(probe_sim, best_cx, best_cy)
    for _ in range(30):
        probe_sim.step(dt=1.0)
    myo_peak = snap_mode(probe_sim, mode=1, exposure=100.0, intensity=1.0).astype(np.float32)
    myo_lo = float(np.percentile(myo_peak, 15.0))
    myo_hi = max(myo_lo + 15.0, float(np.percentile(myo_peak, 99.85)))
    del probe_sim

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i > 0:
            sim.step(dt=0.90)

        bf_raw = snap_mode(sim, mode=0, exposure=50.0, intensity=1.0).astype(np.float32)
        # Gentle calibrated tone mapping preserves crisp halos without amplifying sensor grain
        bf_norm = np.clip((bf_raw - 32.0) / 196.0, 0.0, 1.0) * 255.0
        base = np.stack([bf_norm, bf_norm, bf_norm], axis=-1) * 0.88

        myo_raw = snap_mode(sim, mode=1, exposure=100.0, intensity=1.0).astype(np.float32)
        norm = np.clip((myo_raw - myo_lo) / (myo_hi - myo_lo), 0.0, 1.0)
        vis = np.power(norm, 0.88)
        core = np.power(np.clip((norm - 0.65) / 0.35, 0.0, 1.0), 1.3)

        glow = np.empty_like(base)
        glow[..., 0] = vis * 242.0 + core * 35.0
        glow[..., 1] = vis * 52.0 + core * 165.0
        glow[..., 2] = vis * 22.0 + core * 55.0

        comp = np.clip(base + glow, 0.0, 255.0).astype(np.uint8)
        frames.append(comp)

    return frames


# ── 7. colony_counter ────────────────────────────────────────────────────────

def movie_colony_counter(seed: int = 0) -> list[np.ndarray]:
    """Cinematic agar plate tour: LB spread -> blue-white X-gal 2x zoom -> GFP GelDoc."""
    from virtual_microscope.backends.colony_counter import create_sim

    stop_realtime_engine()
    sim_lb = create_sim(
        n_colonies=110,
        plate_type="spread",
        colony_size_range=(4, 15),
        satellite_fraction=0.06,
        seed=seed,
    )
    img_lb = to_rgb_gray(snap_mode(sim_lb, mode=0, exposure=50.0, intensity=1.0))

    sim_bw = create_sim(
        n_colonies=110,
        plate_type="spread",
        colony_size_range=(4, 15),
        satellite_fraction=0.05,
        staining="blue-white",
        blue_fraction=0.38,
        seed=seed + 1,
    )
    img_bw = to_rgb_gray(snap_mode(sim_bw, mode=0, exposure=50.0, intensity=1.0))

    sim_gfp = create_sim(
        n_colonies=130,
        plate_type="spread",
        colony_size_range=(3.5, 14),
        satellite_fraction=0.05,
        staining="gfp",
        seed=seed + 2,
    )
    img_gfp = to_rgb_gray(snap_mode(sim_gfp, mode=2, exposure=50.0, intensity=1.0))

    del sim_lb, sim_bw, sim_gfp

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i < 18:
            # LB agar whole-plate gentle push-in
            t = smoothstep(0, 18, i)
            fr = _zoom_pan(img_lb, zoom=1.0 + 0.07 * t, cx=256.0, cy=256.0)
        elif i < 27:
            # Seamless cross-fade LB -> whole-plate blue-white X-gal plate
            a = smoothstep(18, 27, i)
            lb_f = _zoom_pan(img_lb, zoom=1.07, cx=256.0, cy=256.0)
            fr = crossfade(lb_f, img_bw, a)
        elif i < 33:
            # Brief hold on whole-plate blue-white X-gal before zooming in
            fr = img_bw
        elif i < 68:
            # Smooth 2.15x zoom-in onto glossy turquoise & cream colonies, glide, ease back out
            if i < 47:
                t = smoothstep(33, 47, i)
                z = 1.0 + 1.15 * t
                cx = 256.0 - 18.0 * t
                cy = 256.0 + 14.0 * t
            elif i < 57:
                t = smoothstep(47, 57, i)
                z = 2.15
                cx = 238.0 + 28.0 * t
                cy = 270.0 - 20.0 * t
            else:
                t = smoothstep(57, 68, i)
                z = 2.15 - 1.15 * t
                cx = 266.0 - 10.0 * t
                cy = 250.0 + 6.0 * t
            fr = _zoom_pan(img_bw, zoom=z, cx=cx, cy=cy)
        elif i < 77:
            # Cross-fade blue-white plate -> glowing emerald GelDoc GFP plate
            a = smoothstep(68, 77, i)
            fr = crossfade(img_bw, img_gfp, a)
        else:
            # Glowing GFP plate gentle push-in
            t = smoothstep(77, n_frames - 1, i)
            fr = _zoom_pan(img_gfp, zoom=1.0 + 0.14 * t, cx=256.0 + 12.0 * t, cy=256.0 - 8.0 * t)

        frames.append(fr)

    return frames


# ── 8. dictyostelium ─────────────────────────────────────────────────────────

def _dicty_composite(gfp_gray: np.ndarray, camp_gray: np.ndarray) -> np.ndarray:
    """Emerald Lifeact-GFP amoebae + warm amber-gold cell-relayed cAMP biosensor waves."""
    g = np.clip(gfp_gray.astype(np.float32) / 235.0, 0.0, 1.0) ** 0.92
    c = np.clip(camp_gray.astype(np.float32) / 225.0, 0.0, 1.0) ** 0.88
    gfp_mid = np.array([62.0, 218.0, 96.0], dtype=np.float32)
    camp_gold = np.array([255.0, 178.0, 58.0], dtype=np.float32)
    camp_core = np.array([255.0, 238.0, 168.0], dtype=np.float32)
    peak = np.clip((c - 0.55) / 0.45, 0.0, 1.0) ** 1.3

    rgb = (
        g[..., None] * (gfp_mid * 0.72)[None, None, :]
        + c[..., None] * (camp_gold * 0.95)[None, None, :]
        + peak[..., None] * (camp_core * 0.40)[None, None, :]
    )
    over = np.maximum(rgb - 220.0, 0.0)
    rgb = np.where(rgb > 220.0, 220.0 + 35.0 * np.tanh(over / 35.0), rgb)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def movie_dictyostelium(seed: int = 0) -> list[np.ndarray]:
    """10x Dictyostelium chemotaxis: dark-field -> cAMP spiral waves + Lifeact-GFP streams."""
    from virtual_microscope.backends.dictyostelium import create_sim

    stop_realtime_engine()
    sim = create_sim(n_cells=420, n_pacemakers=3, seed=seed, pulse_period=10)
    sim.auto_step = False
    sim.current_objectiv = 10
    sim._dof = sim._dof_table.get(10, 6.0)
    sim.camera_offset = np.array([0.0, 0.0])

    # Pre-warm into active spiral wave emission & early dendritic streaming
    for _ in range(20):
        sim.step(dt=1.0)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i > 0:
            sim.step(dt=0.35)

        alpha = smoothstep(22, 40, i)
        if alpha <= 0.0:
            df = snap_mode(sim, mode=0, exposure=56.0, intensity=1.0)
            frames.append(to_rgb_gray(df))
            continue

        gfp = snap_mode(sim, mode=1, exposure=62.0, intensity=1.0)
        camp = snap_mode(sim, mode=2, exposure=54.0, intensity=1.0)
        comp = _dicty_composite(gfp, camp)
        if alpha < 1.0:
            df = snap_mode(sim, mode=0, exposure=56.0, intensity=1.0)
            frames.append(crossfade(to_rgb_gray(df), comp, alpha))
        else:
            frames.append(comp)

    return frames


# ── 9. fibroblast ────────────────────────────────────────────────────────────

def movie_fibroblast(seed: int = 0) -> list[np.ndarray]:
    """20x spread fibroblasts: phase -> DAPI+Phalloidin + Cytochalasin-D disassembly & washout."""
    from virtual_microscope.backends.fibroblast import create_sim

    stop_realtime_engine()
    sim = create_sim(world_size=512, n_cells=15, seed=seed, internal_scale=4)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    # Calibrate fixed baseline DAPI & F-actin normalization bounds (prevents auto-gain hiding drug effect!)
    dapi0 = snap_mode(sim, mode=1, exposure=60.0, intensity=1.0)
    actin0 = snap_mode(sim, mode=2, exposure=60.0, intensity=1.0)
    dapi_lo, dapi_hi = float(np.percentile(dapi0, 0.5)), max(20.0, float(np.percentile(dapi0, 99.95)))
    actin_lo, actin_hi = float(np.percentile(actin0, 0.5)), max(20.0, float(np.percentile(actin0, 99.92)))

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Hold intact randomly oriented stress fibers through f=24, then apply 15% uniaxial
        # stretch so old substrate-anchored fibers disassemble in place while new perpendicular
        # stress fibers & focal adhesions assemble along the strain-avoidance axis (f=24..95).
        if i == 24:
            sim.state_devices["Stretch"] = {"label": "15%"}

        if i >= 24:
            sim.step(dt=1.0)

        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0))
        alpha = smoothstep(10, 20, i)
        if alpha <= 0.0:
            frames.append(bf)
            continue

        dapi = snap_mode(sim, mode=1, exposure=60.0, intensity=1.0)
        actin = snap_mode(sim, mode=2, exposure=60.0, intensity=1.0)
        dapi_rgb = _linear_lut(dapi, (45.0, 165.0, 255.0), lo=dapi_lo, hi=dapi_hi)
        actin_rgb = _linear_lut(actin, (30.0, 238.0, 55.0), lo=actin_lo, hi=actin_hi)
        fluo = screen_merge(dapi_rgb, actin_rgb)
        comp = overlay_fluo_on_bf(bf, fluo, bf_weight=0.14, fluo_weight=1.0)
        frames.append(crossfade(bf, comp, alpha))

    return frames


# ── 10. fish ─────────────────────────────────────────────────────────────────

def movie_fish(seed: int = 0) -> list[np.ndarray]:
    """40x clinical HER2-FISH: 3D Z-focus rack + gentle XY slide glide across nuclei."""
    from virtual_microscope.backends.fish.sim import FishSim
    from virtual_microscope.backends.fish.showcase import (
        _merge_dapi_fish,
        _tint_dapi,
        _tint_spectrum_orange,
    )

    stop_realtime_engine()
    sim = FishSim(
        n_cells=72,
        width=512,
        height=512,
        viewport_width=512,
        viewport_height=512,
        seed=seed + 11,
        jitter=0.65,
        nucleus_fraction=0.40,
        internal_scale=4,
        textured_nuclei=True,
    )
    sim.current_objectiv = 40
    sim._dof = sim._dof_table.get(40, 1.5)
    sim.enable_fish_probes(
        locus_copies=2,
        amplified_fraction=0.42,
        deleted_fraction=0.05,
        amplified_copies_range=(7, 13),
        probe_intensity=238.0,
        probe_intensity_std=16.0,
        fwhm_world_px=0.82,
        cluster_amplified=True,
    )

    # Pick a high-amplification starting point and a rich destination across diploid + amplified nuclei
    gt = sim.get_fish_copy_numbers()
    cells = gt.get("per_cell", [])
    amp_cells = [c for c in cells if c["is_amplified"] and 95.0 <= c["x"] <= 417.0 and 95.0 <= c["y"] <= 417.0]
    if amp_cells:
        best = max(
            amp_cells,
            key=lambda c: sum(
                p["copy_number"]
                for p in amp_cells
                if abs(p["x"] - c["x"]) <= 54.0 and abs(p["y"] - c["y"]) <= 54.0
            ),
        )
        x0, y0 = float(best["x"]), float(best["y"])
    else:
        x0, y0 = 256.0, 256.0

    # Glide target ~88 world-px away toward center/opposite quadrant so we sweep diploid & amplified cells
    dx = 84.0 if x0 < 256.0 else -84.0
    dy = 48.0 if y0 < 256.0 else -48.0
    x1 = float(np.clip(x0 + dx, 85.0, 427.0))
    y1 = float(np.clip(y0 + dy, 85.0, 427.0))

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i < 48:
            # Smooth 3D Z-focus rack: -4.2 -> +1.3 (through intranuclear depth) -> settle cleanly at 0.0
            if i < 34:
                t = smoothstep(0.0, 34.0, float(i))
                z = -4.2 + 5.5 * t
            else:
                t = smoothstep(34.0, 48.0, float(i))
                z = 1.3 - 1.3 * t
            sim.focal_plane = float(sim.tissue_z + z)
            wx, wy = x0, y0
        else:
            # Smooth gentle XY slide glide at crisp focus z = 0.0
            sim.focal_plane = float(sim.tissue_z)
            t = smoothstep(48.0, float(n_frames - 1), float(i))
            wx = x0 + (x1 - x0) * t
            wy = y0 + (y1 - y0) * t

        _center_camera(sim, wx, wy)
        dapi = snap_mode(sim, mode=1, exposure=55.0, intensity=1.0)
        fish = snap_mode(sim, mode=sim._fish_mode_id, exposure=55.0, intensity=1.0)
        comp = _merge_dapi_fish(_tint_dapi(dapi), _tint_spectrum_orange(fish))
        frames.append(comp)

    return frames


# ── 11. flow_cytometry ───────────────────────────────────────────────────────

def movie_flow_cytometry(seed: int = 0) -> list[np.ndarray]:
    """10x imaging flow cytometry: smooth laminar hydrodynamic stream in BF + FITC + PE."""
    from virtual_microscope.backends.flow_cytometry import create_sim
    from virtual_microscope.backends.flow_cytometry.render import _hash_u01, fsc_to_radius_vec

    stop_realtime_engine()
    sim = create_sim(n_total=10000, events_per_snap=22, seed=seed)

    # Construct a continuous stream of 90 real events laid out horizontally along [-760, 560]
    batch_start = 44
    n_stream = 90
    ids = np.arange(batch_start, batch_start + n_stream, dtype=np.int64)
    w, h = sim.viewport_width, sim.viewport_height
    ch_y0, ch_y1 = h // 4, 3 * h // 4
    y_center = 0.5 * (ch_y0 + ch_y1)
    ch_h = ch_y1 - ch_y0

    # Stratified horizontal positions + Box-Muller hydrodynamic sheath focusing in Y
    u_x = (np.arange(n_stream, dtype=np.float64) + _hash_u01(ids, seed + 6001) * 0.72) / n_stream
    x0 = -760.0 + u_x * 1300.0
    u1 = np.clip(_hash_u01(ids, seed + 6113), 1e-6, 1.0 - 1e-6)
    u2 = _hash_u01(ids, seed + 6227)
    z_y = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    y0 = np.clip(y_center + z_y * (ch_h * 0.165), ch_y0 + 26.0, ch_y1 - 26.0)

    # Relax any accidental initial overlaps so singlets stay crisp and separated
    sl = slice(batch_start, batch_start + n_stream)
    rad = fsc_to_radius_vec(sim._sample_fsc[sl], sim._sample_pop[sl] == 3)
    rad = np.where(sim._sample_is_doublet[sl], rad * 1.48, rad)
    min_sep = rad[:, None] + rad[None, :] + 7.0
    for _ in range(6):
        dx = x0[:, None] - x0[None, :]
        dy = y0[:, None] - y0[None, :]
        dist = np.hypot(dx, dy)
        np.fill_diagonal(dist, 1e6)
        overlap = min_sep - dist
        mask = overlap > 0.0
        if not np.any(mask):
            break
        inv_d = np.where(mask, 1.0 / np.maximum(dist, 0.5), 0.0)
        push = np.where(mask, overlap * 0.52, 0.0)
        x0 += np.sum(dx * inv_d * push, axis=1)
        y0 = np.clip(y0 + np.sum(dy * inv_d * push, axis=1), ch_y0 + 26.0, ch_y1 - 26.0)

    # Parabolic Poiseuille laminar velocity profile across the channel (faster on centerline)
    y_norm = (y0 - y_center) / (0.5 * ch_h)
    vx = 9.2 * (1.0 - 0.34 * (y_norm ** 2))

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        xs = x0 + vx * float(i)
        # Keep only events near/inside the viewport for fast rendering while preserving indices
        # (Use a mask to slice contiguous arrays cleanly into render_bf / render_fl)
        vis = np.flatnonzero((xs >= -38.0) & (xs <= w + 38.0))
        vis_pos = [(float(xs[k]), float(y0[k])) for k in vis]
        ev_idx = batch_start + vis

        # Build compact per-frame event views so FlowChannelRenderer draws only visible cells
        pair_meta = None
        if sim._pair_meta is not None:
            pair_meta = {key: arr[ev_idx] for key, arr in sim._pair_meta.items()}

        bf_raw = sim._renderer.render_bf(
            positions=vis_pos,
            batch_start=0,
            event_ids=ev_idx,
            sample_fsc=sim._sample_fsc[ev_idx],
            sample_ssc=sim._sample_ssc[ev_idx],
            sample_fl1=sim._sample_fl1[ev_idx],
            sample_fl2=sim._sample_fl2[ev_idx],
            sample_pop=sim._sample_pop[ev_idx],
            sample_is_doublet=sim._sample_is_doublet[ev_idx],
            sample_is_eos=sim._sample_is_eos[ev_idx],
            pair_meta=pair_meta,
            snap_count=i + 1,
            exposure=50.0,
            intensity=100.0,
        )
        bf_rgb = to_rgb_gray(bf_raw)

        alpha = smoothstep(20, 36, i)
        if alpha <= 0.0:
            frames.append(bf_rgb)
            continue

        fl1_raw = sim._renderer.render_fl(
            channel=1,
            positions=vis_pos,
            batch_start=0,
            event_ids=ev_idx,
            sample_fsc=sim._sample_fsc[ev_idx],
            sample_ssc=sim._sample_ssc[ev_idx],
            sample_fl1=sim._sample_fl1[ev_idx],
            sample_fl2=sim._sample_fl2[ev_idx],
            sample_pop=sim._sample_pop[ev_idx],
            sample_is_doublet=sim._sample_is_doublet[ev_idx],
            sample_is_eos=sim._sample_is_eos[ev_idx],
            pair_meta=pair_meta,
            snap_count=i + 1,
            exposure=78.0,
            intensity=100.0,
        )
        fl2_raw = sim._renderer.render_fl(
            channel=2,
            positions=vis_pos,
            batch_start=0,
            event_ids=ev_idx,
            sample_fsc=sim._sample_fsc[ev_idx],
            sample_ssc=sim._sample_ssc[ev_idx],
            sample_fl1=sim._sample_fl1[ev_idx],
            sample_fl2=sim._sample_fl2[ev_idx],
            sample_pop=sim._sample_pop[ev_idx],
            sample_is_doublet=sim._sample_is_doublet[ev_idx],
            sample_is_eos=sim._sample_is_eos[ev_idx],
            pair_meta=pair_meta,
            snap_count=i + 1,
            exposure=78.0,
            intensity=100.0,
        )

        fitc_rgb = _linear_lut(fl1_raw, (35.0, 255.0, 65.0), lo=1.0, hi=246.0)
        pe_rgb = _linear_lut(fl2_raw, (255.0, 60.0, 22.0), lo=1.0, hi=246.0)
        fluo = screen_merge(fitc_rgb, pe_rgb)
        comp = overlay_fluo_on_bf(bf_rgb, fluo, bf_weight=0.40, fluo_weight=1.0)
        frames.append(crossfade(bf_rgb, comp, alpha))

    return frames


# ── 12. fucci ────────────────────────────────────────────────────────────────

def movie_fucci(seed: int = 0) -> list[np.ndarray]:
    """20x live FUCCI2 monolayer: mCherry-Cdt1 (red G1) + mVenus-Geminin (green S/G2/M)."""
    from virtual_microscope.backends.fucci import create_sim

    stop_realtime_engine()
    sim = create_sim(n_cells=60, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.enable_fucci_reporter(
        g1_duration=30,
        s_duration=15,
        g2_duration=10,
        m_duration=8,
        core=None,
    )

    # Pre-warm for asynchronous cell-cycle distribution across the monolayer
    for _ in range(22):
        sim.step(dt=1.0)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i > 0:
            sim.step(dt=0.72)

        bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0))
        alpha = smoothstep(10, 22, i)
        if alpha <= 0.0:
            frames.append(bf)
            continue

        rfp = snap_mode(sim, mode=sim._cdt1_mode_id, exposure=50.0, intensity=1.0)
        gfp = snap_mode(sim, mode=sim._geminin_mode_id, exposure=50.0, intensity=1.0)

        # Photorealistic FUCCI2 emission LUTs from fucci/showcase.py
        rfp_rgb = _linear_lut(rfp, (250.0, 52.0, 18.0), lo=0.0, hi=236.0)
        gfp_rgb = _linear_lut(gfp, (122.0, 238.0, 34.0), lo=0.0, hi=236.0)
        fluo = screen_merge(rfp_rgb, gfp_rgb)
        comp = overlay_fluo_on_bf(bf, fluo, bf_weight=0.26, fluo_weight=1.0)
        frames.append(crossfade(bf, comp, alpha))

    return frames


# ── 13. gel_doc ──────────────────────────────────────────────────────────────

def movie_gel_doc(seed: int = 0) -> list[np.ndarray]:
    """Stationary GelDoc showcase: Western exposure ramp -> DNA digest -> PCR 10-lane -> Coomassie -> Western signaling."""
    from virtual_microscope.backends.gel_doc import create_sim

    stop_realtime_engine()
    sim_w1 = create_sim(n_lanes=8, gel_type="western", experiment="apoptosis", seed=seed)
    sim_d1 = create_sim(n_lanes=8, gel_type="dna", experiment="dna_default", seed=seed + 1)
    sim_d2 = create_sim(n_lanes=7, gel_type="dna", experiment="pcr", seed=seed + 3)
    sim_c1 = create_sim(n_lanes=8, gel_type="coomassie", experiment="expression", seed=seed + 2)
    sim_c2 = create_sim(n_lanes=8, gel_type="coomassie", experiment="dose_response", seed=seed + 4)

    # Pre-snap stationary full-gel frames for crisp cross-fades (zero zoom/pan)
    w1_hi = to_rgb_gray(snap_mode(sim_w1, mode=0, exposure=80.0, intensity=1.0))
    d1_fr = to_rgb_gray(snap_mode(sim_d1, mode=0, exposure=52.0, intensity=1.0))
    d2_fr = to_rgb_gray(snap_mode(sim_d2, mode=0, exposure=54.0, intensity=1.0))
    c1_fr = to_rgb_gray(snap_mode(sim_c1, mode=0, exposure=50.0, intensity=1.0))
    c2_fr = to_rgb_gray(snap_mode(sim_c2, mode=0, exposure=50.0, intensity=1.0))

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i < 24:
            # Smooth chemiluminescent Western blot exposure ramp (dim -> crisp isoforms)
            t = smoothstep(0.0, 22.0, float(i))
            exp_ms = 6.0 + 74.0 * (t ** 1.15)
            fr = to_rgb_gray(snap_mode(sim_w1, mode=0, exposure=exp_ms, intensity=1.0))
        elif i < 31:
            fr = crossfade(w1_hi, d1_fr, smoothstep(24.0, 30.0, float(i)))
        elif i < 42:
            fr = d1_fr
        elif i < 49:
            fr = crossfade(d1_fr, d2_fr, smoothstep(42.0, 48.0, float(i)))
        elif i < 60:
            fr = d2_fr
        elif i < 67:
            fr = crossfade(d2_fr, c1_fr, smoothstep(60.0, 66.0, float(i)))
        elif i < 78:
            fr = c1_fr
        elif i < 85:
            fr = crossfade(c1_fr, c2_fr, smoothstep(78.0, 84.0, float(i)))
        else:
            fr = c2_fr
        frames.append(fr)

    del sim_w1, sim_d1, sim_d2, sim_c1, sim_c2
    return frames


# ── 8b. erk_ktr ──────────────────────────────────────────────────────────────

def _erk_ktr_lut(ktr: np.ndarray) -> np.ndarray:
    """Warm amber-vermilion ERK-KTR-mScarlet3 LUT preserving nuclear & cytosolic texture."""
    k = np.clip((ktr.astype(np.float32) - 4.0) / 215.0, 0.0, 1.0) ** 0.90
    rgb = np.zeros((*k.shape, 3), dtype=np.float32)
    rgb[..., 0] = 248.0 * k
    rgb[..., 1] = 104.0 * (k ** 1.15)
    rgb[..., 2] = 24.0 * (k ** 1.45)
    hi = np.clip((k - 0.70) / 0.30, 0.0, 1.0) ** 1.4
    rgb[..., 0] += 10.0 * hi
    rgb[..., 1] += 40.0 * hi
    rgb[..., 2] += 14.0 * hi
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def movie_erk_ktr(seed: int = 0) -> list[np.ndarray]:
    """OptoFGFR + ERK-KTR reversible translocation under targeted CyanStim SLM pulses."""
    from virtual_microscope.backends.erk_ktr import create_sim

    stop_realtime_engine()
    sim = create_sim(n_cells=32, well_size=1024.0, n_wells=1, base_radius=23.0, seed=seed + 7)
    for _ in range(40):
        sim.step(0.05)

    stim_mask = np.zeros((512, 512), dtype=np.uint8)
    stim_mask[32:480, 264:488] = 255
    soft_stim = cv2.GaussianBlur(stim_mask.astype(np.float32) / 255.0, (0, 0), 2.5)
    cyan_col = np.array([42.0, 192.0, 255.0], dtype=np.float32)[None, None, :]

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Advance dynamics (~0.35 s per video frame -> ~33 s total biology)
        if i > 0:
            stim_on = 20 <= i <= 54
            for sub in range(7):
                if stim_on and sub == 0:
                    sim.stimulate(stim_mask)
                elif not stim_on and sub == 0:
                    sim.stimulate(None)
                sim.step(0.05)

        alpha_fluo = smoothstep(8, 18, i)
        if alpha_fluo <= 0.0:
            sim.mode = 0
            bf = sim.snap_frame(exposure=52.0)
            frames.append(to_rgb_gray(bf))
            continue

        sim.mode = 4
        ktr = sim.snap_frame(exposure=62.0)
        comp = _erk_ktr_lut(ktr)

        # Subtle pulsing cyan beam overlay while SLM is illuminating the right ROI
        if 20 <= i <= 56:
            env = smoothstep(19, 23, i) * (1.0 - smoothstep(52, 57, i))
            pulse = 0.72 + 0.28 * np.sin(2.0 * np.pi * (i - 20) / 8.0)
            wash = (soft_stim * (0.26 * env * pulse))[..., None]
            comp = np.clip(
                comp.astype(np.float32) * (1.0 - 0.28 * wash) + cyan_col * wash,
                0.0,
                255.0,
            ).astype(np.uint8)

        if alpha_fluo < 1.0:
            sim.mode = 0
            bf = to_rgb_gray(sim.snap_frame(exposure=52.0))
            comp = crossfade(bf, comp, alpha_fluo)

        frames.append(comp)

    return frames


# ── Recipe registry ──────────────────────────────────────────────────────────

RECIPES = {
    "bacteria": movie_bacteria,
    "blood_smear": movie_blood_smear,
    "calcium": movie_calcium,
    "cardio": movie_cardio,
    "celegans": movie_celegans,
    "cleavage_furrow": movie_cleavage_furrow,
    "colony_counter": movie_colony_counter,
    "dictyostelium": movie_dictyostelium,
    "erk_ktr": movie_erk_ktr,
    "fibroblast": movie_fibroblast,
    "fish": movie_fish,
    "flow_cytometry": movie_flow_cytometry,
    "fucci": movie_fucci,
    "gel_doc": movie_gel_doc,
}
