"""Showcase movie recipes (part 3): pollen_tube through zebrafish.

Generates 512x512 RGB frame sequences (96 frames @ 20 fps = 4.8 s) of pure
microscopy imagery — no text overlays, no timestamps, no scale bars, no UI
chrome — calibrated to match each backend's showcase LUTs and optics.
"""

from __future__ import annotations

import cv2
import numpy as np

from generate_movies import (
    LUT_DAPI,
    LUT_MAGENTA,
    add_scmos_floor,
    crossfade,
    overlay_fluo_on_bf,
    screen_merge,
    smoothstep,
    snap_mode,
    stop_realtime_engine,
    tint_linear,
    to_rgb_gray,
)


# ── Calibrated non-flickering fluorescence LUT helpers ───────────────────────

def _gray2d(img: np.ndarray) -> np.ndarray:
    """Return 2D float32 view of a grayscale or 3-channel monochrome sensor snap."""
    g = img[:, :, 0] if img.ndim == 3 else img
    return g.astype(np.float32)


def _lut_fixed(
    img: np.ndarray,
    rgb: tuple[float, float, float],
    lo: float = 2.0,
    hi: float = 245.0,
    gamma: float = 1.0,
    highlight_white: float = 0.0,
) -> np.ndarray:
    """Fixed-scale fluorescence LUT preserving subtle sub-floor camera noise."""
    f = _gray2d(img)
    if lo > 0.0:
        above = np.maximum(f - lo, 0.0)
        sub = np.clip(f / max(lo, 1.0), 0.0, 1.0) * min(lo * 0.30, 2.2)
        norm = np.clip((above + sub) / max(hi - lo, 1.0), 0.0, 1.0)
    else:
        norm = np.clip(f / max(hi, 1.0), 0.0, 1.0)
    if gamma != 1.0:
        norm = np.power(norm, gamma)
    out = np.empty((*f.shape, 3), dtype=np.float32)
    out[..., 0] = norm * rgb[0]
    out[..., 1] = norm * rgb[1]
    out[..., 2] = norm * rgb[2]
    if highlight_white > 0.0:
        hot = np.clip((norm - 0.76) / 0.24, 0.0, 1.0) ** 1.45
        out[..., 0] += hot * (255.0 - rgb[0]) * highlight_white
        out[..., 1] += hot * (255.0 - rgb[1]) * highlight_white * 0.65
        out[..., 2] += hot * (255.0 - rgb[2]) * highlight_white * 0.55
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _format_phase_fixed(img: np.ndarray, lo: float = 18.0, hi: float = 238.0) -> np.ndarray:
    """Fixed silky mid-gray phase-contrast scaling (zero per-frame luminance jump)."""
    f = _gray2d(img)
    g = np.clip((f - lo) / max(hi - lo, 1.0) * 236.0 + 10.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


# ── 1. pollen_tube ───────────────────────────────────────────────────────────

def movie_pollen_tube(seed: int = 0) -> list[np.ndarray]:
    """10x germinating pollen tubes: true-color RGB BF -> oscillating apical Ca2+ timelapse."""
    from virtual_microscope.backends.pollen_tube import create_sim

    sim = create_sim(n_tubes=10, seed=seed)
    sim.auto_step = False

    # Brief warmup so opening frames showcase dormant grains germinating alongside mature oscillating tips
    for _ in range(15):
        sim.step(dt=1.0)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        bf = snap_mode(sim, mode=0, exposure=50.0)
        bf_rgb = to_rgb_gray(bf)

        fl_alpha = smoothstep(28.0, 46.0, float(i))
        if fl_alpha <= 0.0:
            frames.append(bf_rgb)
        else:
            ca = snap_mode(sim, mode=1, exposure=95.0)
            f = _gray2d(ca)
            norm = np.clip((f - 2.0) / 188.0, 0.0, 1.0)
            g = np.power(norm, 0.85)
            core = np.clip((norm - 0.72) / 0.28, 0.0, 1.0) ** 1.4
            ca_rgb = np.empty((*f.shape, 3), dtype=np.uint8)
            ca_rgb[..., 0] = np.clip(core * 115.0, 0.0, 255.0).astype(np.uint8)
            ca_rgb[..., 1] = np.clip(g * 255.0, 0.0, 255.0).astype(np.uint8)
            ca_rgb[..., 2] = np.clip(core * 65.0 + g * 18.0, 0.0, 255.0).astype(np.uint8)
            frames.append(
                overlay_fluo_on_bf(
                    bf_rgb,
                    ca_rgb,
                    bf_weight=1.0 - 0.25 * fl_alpha,
                    fluo_weight=1.02 * fl_alpha,
                )
            )
        sim.step(dt=1.8)

    return frames


# ── 2. reaction_diffusion ────────────────────────────────────────────────────

def _rd_egfp(gray: np.ndarray) -> np.ndarray:
    """Authentic eGFP / TagGFP2 LUT from reaction_diffusion showcase."""
    x = _gray2d(gray) / 255.0
    r = (0.28 * np.power(x, 1.50) + 0.05 * x) * 255.0
    g = (0.96 * np.power(x, 0.94) + 0.04 * x) * 255.0
    b = (0.16 * np.power(x, 1.80) + 0.04 * x) * 255.0
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def _rd_mscarlet(gray: np.ndarray) -> np.ndarray:
    """Authentic mScarlet3 LUT from reaction_diffusion showcase."""
    x = _gray2d(gray) / 255.0
    r = (0.98 * np.power(x, 0.93) + 0.02 * x) * 255.0
    g = (0.52 * np.power(x, 1.30) + 0.04 * x) * 255.0
    b = (0.16 * np.power(x, 1.95) + 0.02 * x) * 255.0
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def movie_reaction_diffusion(seed: int = 0) -> list[np.ndarray]:
    """20x Gray-Scott spirals: activator-U (eGFP) + inhibitor-V (mScarlet3) + mid-video SLM pulse."""
    from virtual_microscope.backends.reaction_diffusion import create_sim

    sim = create_sim(grid_size=512, preset="spirals", seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20

    # Establish mature self-organizing spiral waves
    for _ in range(6):
        sim.step(dt=1.0)

    # Circular SLM perturbation mask slightly off-center so new wave trains radiate asymmetrically
    yy, xx = np.ogrid[:512, :512]
    slm_mask = ((xx - 236) ** 2 + (yy - 248) ** 2) <= 58 ** 2

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Mid-video SLM mask pulse (frames 32..44) seeding a fresh perturbation domain
        if 32 <= i <= 44:
            sim._handle_mask(slm_mask)
        else:
            sim._stim_mask = None

        u_raw = snap_mode(sim, mode=1, exposure=50.0)
        v_raw = snap_mode(sim, mode=2, exposure=50.0)

        # Balanced multicolor merge: rich emerald activator-U + punchy fiery mScarlet3 crests
        u_clean = np.clip(_gray2d(u_raw) - 10.0, 0.0, 255.0)
        v_clean = np.clip((_gray2d(v_raw) - 14.0) * (255.0 / 241.0), 0.0, 255.0)
        u_rgb = (_rd_egfp(u_clean).astype(np.float32) * 0.56).clip(0, 255).astype(np.uint8)
        v_rgb = _rd_mscarlet(v_clean)
        merged = screen_merge(u_rgb, v_rgb)
        frames.append(merged)

        # Keep stim mask active during the PDE step for the SLM pulse window
        if 32 <= i <= 44:
            sim._handle_mask(slm_mask)
        else:
            sim._stim_mask = None
        sim.step(dt=0.26)

    sim._stim_mask = None
    return frames


# ── 4. sperm ─────────────────────────────────────────────────────────────────

def movie_sperm(seed: int = 0) -> list[np.ndarray]:
    """20x CASA mammalian spermatozoa: crisp positive phase-contrast -> royal-blue DAPI fluorescence."""
    from virtual_microscope.backends.sperm import create_sim
    from virtual_microscope.backends.sperm.showcase import _best_cluster_offset

    sim = create_sim(n_sperm=45, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.camera_offset = _best_cluster_offset(sim, fov_world=256.0, min_sep=10.0)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        alpha = smoothstep(52.0, 68.0, float(i))
        if alpha <= 0.0:
            bf = snap_mode(sim, mode=0, exposure=50.0)
            frame = to_rgb_gray(bf)
        else:
            dapi = snap_mode(sim, mode=1, exposure=100.0)
            dapi_rgb = add_scmos_floor(
                _lut_fixed(dapi, (52.0, 126.0, 250.0), lo=2.0, hi=195.0, gamma=0.92),
                pedestal=2.2,
                read_sigma=1.2,
            )
            if alpha < 1.0:
                bf_rgb = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
                frame = crossfade(bf_rgb, dapi_rgb, alpha)
            else:
                frame = dapi_rgb

        frames.append(frame)
        sim.step(dt=0.25)

    return frames


# ── 5. spheroid ──────────────────────────────────────────────────────────────

def movie_spheroid(seed: int = 0) -> list[np.ndarray]:
    """20x 3D tumor spheroid: confocal Z-stack -> full 360° rotating 3D Live/Dead & Brightfield."""
    from virtual_microscope.backends.spheroid import create_sim

    sim = create_sim(radius=80, n_cells=2000, necrotic_fraction=0.45, seed=seed, internal_scale=4)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table[20]

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        if i < 36:
            # Phase 1: Confocal optical Z-stack (-72 -> equator 0 -> +72 -> equator 0)
            sim.volumetric_3d = False
            sim.set_rotation(0.0, 0.0, 0.0, degrees=True)
            if i < 28:
                u = i / 27.0
                s = 2.0 * u - 1.0
                z = 72.0 * (0.65 * s + 0.35 * (s ** 3))
            else:
                t_back = smoothstep(28.0, 35.0, float(i))
                z = 72.0 * (1.0 - t_back)
            sim.focal_plane = float(z)
            cal = snap_mode(sim, mode=1, exposure=52.0)
            pi = snap_mode(sim, mode=2, exposure=52.0)
            cal_rgb = _lut_fixed(cal, (18.0, 245.0, 58.0), lo=0.0, hi=255.0)
            pi_rgb = _lut_fixed(pi, (255.0, 24.0, 20.0), lo=0.0, hi=255.0)
            frames.append(screen_merge(cal_rgb, pi_rgb))
        else:
            # Phase 2: Smooth 360° 3D volumetric rotation in Live/Dead fluo -> rotating 3D brightfield
            t_rot = (i - 36) / float(n_frames - 1 - 36)
            yaw_deg = 360.0 * t_rot
            pitch_deg = 18.0 * smoothstep(36.0, 46.0, float(i))

            # Cross-fade equatorial 2D slice -> 3D volumetric Live/Dead over frames 36..44
            v3d_alpha = smoothstep(36.0, 44.0, float(i))
            bf_alpha = smoothstep(66.0, 78.0, float(i))

            if bf_alpha < 1.0:
                ld_3d = sim.render_3d_live_dead(
                    yaw=yaw_deg, pitch=pitch_deg, degrees=True, exposure=52.0, intensity=1.0
                )
            else:
                ld_3d = None

            if v3d_alpha < 1.0:
                sim.volumetric_3d = False
                sim.set_rotation(0.0, 0.0, 0.0, degrees=True)
                sim.focal_plane = 0.0
                cal = snap_mode(sim, mode=1, exposure=52.0)
                pi = snap_mode(sim, mode=2, exposure=52.0)
                eq_2d = screen_merge(
                    _lut_fixed(cal, (18.0, 245.0, 58.0), lo=0.0, hi=255.0),
                    _lut_fixed(pi, (255.0, 24.0, 20.0), lo=0.0, hi=255.0),
                )
                ld_frame = crossfade(eq_2d, ld_3d, v3d_alpha)
            else:
                ld_frame = ld_3d

            if bf_alpha <= 0.0:
                frames.append(ld_frame)
            elif bf_alpha >= 1.0:
                bf_3d = to_rgb_gray(
                    sim.render_3d_view(
                        mode=0, yaw=yaw_deg, pitch=pitch_deg, degrees=True, exposure=50.0, intensity=1.0
                    )
                )
                frames.append(bf_3d)
            else:
                bf_3d = to_rgb_gray(
                    sim.render_3d_view(
                        mode=0, yaw=yaw_deg, pitch=pitch_deg, degrees=True, exposure=50.0, intensity=1.0
                    )
                )
                frames.append(crossfade(ld_frame, bf_3d, bf_alpha))

    return frames


# ── 6. spt ───────────────────────────────────────────────────────────────────

def movie_spt(seed: int = 0) -> list[np.ndarray]:
    """100x single-particle tracking: dense grayscale Widefield -> grayscale TIRF with replenishment."""
    from virtual_microscope.backends.spt import create_sim
    from virtual_microscope.backends.spt.showcase import _find_densest_100x_center, _tirf_gray_lut

    sim = create_sim(n_free=110, n_confined=65, n_directed=32, bleach_rate=0.004, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 100

    best_cx, best_cy = _find_densest_100x_center(sim)
    sim.camera_offset = np.array(
        [best_cx - sim.viewport_width / 2.0, best_cy - sim.viewport_height / 2.0],
        dtype=float,
    )

    frames: list[np.ndarray] = []
    for i in range(96):
        alpha = smoothstep(24.0, 40.0, float(i))
        wf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0, intensity=1.0)) if alpha < 1.0 else None
        tirf = _tirf_gray_lut(snap_mode(sim, mode=1, exposure=52.0, intensity=1.0)) if alpha > 0.0 else None
        frames.append(wf if alpha <= 0.0 else (tirf if alpha >= 1.0 else crossfade(wf, tirf, alpha)))
        sim.step(dt=0.14)

    return frames


# ── 7. stress_granule ────────────────────────────────────────────────────────

def movie_stress_granule(seed: int = 0) -> list[np.ndarray]:
    """40x arsenite stress perfusion (Perfusion=4): live G3BP1-GFP + DAPI granule assembly."""
    from virtual_microscope.backends.stress_granule import setup_stress_granule

    # Quick 0.05s dry-run to locate the interior cell that develops the densest SG cluster
    probe_core, probe_sim = setup_stress_granule(
        n_cells=55,
        seed=seed,
        formation_rate=0.55,
        max_foci_per_cell=30,
        realtime=False,
    )
    probe_core.setState("Perfusion", 4)
    for _ in range(44):
        probe_sim.step(dt=1.0)
    interior = [
        idx for idx in range(probe_sim.n_cells)
        if probe_sim.alive[idx]
        and 120.0 <= probe_sim.cell_centroids[idx][0] <= probe_sim.width - 120.0
        and 120.0 <= probe_sim.cell_centroids[idx][1] <= probe_sim.height - 120.0
    ]
    target_xy = (0.0, 0.0)
    if interior:
        hot = max(
            interior,
            key=lambda idx: (
                sum(f["r"] * f["intensity"] for f in probe_sim._sg_cells[idx])
                * float(probe_sim._sg_cell_brightness[idx])
            ),
        )
        hcx, hcy = float(probe_sim.cell_centroids[hot][0]), float(probe_sim.cell_centroids[hot][1])
        target_xy = (hcx - probe_sim.width / 2.0, hcy - probe_sim.height / 2.0)
    del probe_core, probe_sim

    stop_realtime_engine()
    core, sim = setup_stress_granule(
        n_cells=55,
        seed=seed,
        formation_rate=0.55,
        max_foci_per_cell=30,
        realtime=False,
    )
    core.setXYPosition(target_xy[0], target_xy[1])
    core.setState("Objective", 2)  # 40x

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Baseline unstressed (0..7) -> arsenite assembly (8..55) -> washout dissolution to baseline (56..95)
        if i == 8:
            core.setState("Perfusion", 4)
        elif i == 56:
            core.setState("Perfusion", 0)

        core.setConfig("Channel", "granule-channel")
        core.setExposure(54.0)
        sg_raw = core.snap()

        core.setConfig("Channel", "DAPI")
        core.setExposure(52.0)
        dapi_raw = core.snap()

        # Fixed calibration preserves diffuse cytoplasm baseline, sCMOS floor & granule nucleation
        sg_rgb = _lut_fixed(
            sg_raw, (24.0, 255.0, 52.0), lo=2.0, hi=248.0, gamma=0.90, highlight_white=0.38
        )
        dapi_rgb = _lut_fixed(
            dapi_raw, (22.0, 82.0, 248.0), lo=1.5, hi=250.0, gamma=1.05
        )
        frames.append(screen_merge(dapi_rgb, sg_rgb))

        sim.step(dt=0.45 if i < 8 else 0.75)

    return frames


# ── 8. viability ─────────────────────────────────────────────────────────────

def movie_viability(seed: int = 0) -> list[np.ndarray]:
    """Dense 220-cell cytotoxic drug perfusion (Perfusion=4): Calcein-AM (green) -> amber -> EthD-1 (red)."""
    from virtual_microscope.backends.viability import create_sim

    sim = create_sim(n_cells=220, seed=seed, live_fraction=0.92)
    info = sim.enable_viability_staining(live_fraction=0.92, rng_seed=seed + 1000)
    calcein_mode = info["calcein_mode_id"]
    pi_mode = info["pi_mode_id"]

    sim.current_objectiv = 10
    sim._dof = sim._dof_table.get(10, 6.0)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Brief healthy baseline (frames 0..7), then perfuse cytotoxic drug
        if i == 8:
            sim.state_devices["Perfusion"] = {"state": "4", "label": "Drug"}

        cal = snap_mode(sim, mode=calcein_mode, exposure=50.0)
        pi = snap_mode(sim, mode=pi_mode, exposure=55.0)

        cal_rgb = _lut_fixed(cal, (14.0, 245.0, 26.0), lo=2.0, hi=218.0, gamma=0.95)
        pi_rgb = _lut_fixed(pi, (255.0, 26.0, 14.0), lo=1.5, hi=205.0, gamma=0.92)
        # Additive merge makes transitioning dual-stained cells glow vivid amber/orange
        frames.append(screen_merge(cal_rgb, pi_rgb))

        sim.step(dt=0.16)

    return frames


# ── 9. volvox ────────────────────────────────────────────────────────────────

def movie_volvox(seed: int = 0) -> list[np.ndarray]:
    """20x tumbling 3D-rolling Volvox carteri: brightfield -> Chlorophyll + Pherophorin ECM."""
    from virtual_microscope.backends.volvox import create_sim
    from virtual_microscope.backends.volvox.showcase import _composite_fluo

    sim = create_sim(n_somatic=320, n_gonidia=6, colony_radius=74.0, seed=seed)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.focal_plane = 0.0

    # Initialize camera smoothly centered on the colony
    cam = np.array([
        sim.colony_pos[0] - sim.viewport_width / 2.0,
        sim.colony_pos[1] - sim.viewport_height / 2.0,
    ], dtype=float)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        target = np.array([
            sim.colony_pos[0] - sim.viewport_width / 2.0,
            sim.colony_pos[1] - sim.viewport_height / 2.0,
        ], dtype=float)
        # Smooth camera tracking keeps the tumbling colony effortlessly framed
        cam = cam + 0.35 * (target - cam)
        sim.camera_offset = cam.copy()

        alpha = smoothstep(32.0, 52.0, float(i))
        if alpha <= 0.0:
            bf = snap_mode(sim, mode=0, exposure=50.0)
            frame = to_rgb_gray(bf)
        elif alpha >= 1.0:
            chl = snap_mode(sim, mode=1, exposure=52.0)
            ecm = snap_mode(sim, mode=2, exposure=52.0)
            frame = _composite_fluo(chl, ecm)
        else:
            bf = to_rgb_gray(snap_mode(sim, mode=0, exposure=50.0))
            chl = snap_mode(sim, mode=1, exposure=52.0)
            ecm = snap_mode(sim, mode=2, exposure=52.0)
            fluo = _composite_fluo(chl, ecm)
            frame = crossfade(bf, fluo, alpha)

        frames.append(frame)
        sim.step(dt=0.28)

    return frames


# ── 10. voronoi ──────────────────────────────────────────────────────────────

def movie_voronoi(seed: int = 0) -> list[np.ndarray]:
    """20x confluent MDCK monolayer: XY slide pan + Z-focus rack + Phase->DAPI->Ecad->Composite."""
    from virtual_microscope.backends.voronoi import create_sim

    sim = create_sim(n_cells=90, seed=seed, internal_scale=4)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)

    n_frames = 96
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        u = i / float(n_frames - 1)
        # Smooth organic XY slide pan staying safely inside the 512x512 world at 20x (fov=256)
        dx = 68.0 * np.sin(2.0 * np.pi * u * 0.65 - 0.5)
        dy = 46.0 * np.sin(2.0 * np.pi * u * 0.45 + 0.3)
        sim.camera_offset = np.array([dx, dy], dtype=float)

        # Gentle Z-focus rack at the beginning (-10 um -> sharp 0.0 um by frame 18)
        z_in = 1.0 - smoothstep(0.0, 18.0, float(i))
        sim.focal_plane = float(-10.5 * z_in)

        # Seamless channel sweep:
        #   0..22: Phase-contrast (with Z focus-in)
        #  22..33: Phase -> DAPI royal blue
        #  33..46: DAPI royal blue
        #  46..57: DAPI -> E-cadherin magenta
        #  57..69: E-cadherin magenta
        #  69..80: E-cadherin -> DAPI + E-cadherin multicolor composite
        #  80..95: Multicolor composite
        w_bf = 1.0 - smoothstep(22.0, 33.0, float(i))
        w_dapi_solo = smoothstep(22.0, 33.0, float(i)) * (1.0 - smoothstep(46.0, 57.0, float(i)))
        w_ecad_solo = smoothstep(46.0, 57.0, float(i)) * (1.0 - smoothstep(69.0, 80.0, float(i)))
        w_comp = smoothstep(69.0, 80.0, float(i))

        bf_rgb = None
        if w_bf > 0.0:
            bf_raw = snap_mode(sim, mode=0, exposure=55.0)
            bf_rgb = _format_phase_fixed(bf_raw, lo=16.0, hi=238.0)

        dapi_rgb = None
        if (w_dapi_solo + w_comp) > 0.0:
            nuc_raw = snap_mode(sim, mode=1, exposure=100.0)
            dapi_rgb = tint_linear(nuc_raw, LUT_DAPI, gain=1.08, floor=1.5, gamma=0.95)

        ecad_rgb = None
        if (w_ecad_solo + w_comp) > 0.0:
            mem_raw = snap_mode(sim, mode=2, exposure=100.0)
            ecad_rgb = tint_linear(mem_raw, LUT_MAGENTA, gain=1.28, floor=2.0, gamma=0.95)

        acc = np.zeros((512, 512, 3), dtype=np.float32)
        if w_bf > 0.0 and bf_rgb is not None:
            acc += bf_rgb.astype(np.float32) * w_bf
        if w_dapi_solo > 0.0 and dapi_rgb is not None:
            acc += dapi_rgb.astype(np.float32) * w_dapi_solo
        if w_ecad_solo > 0.0 and ecad_rgb is not None:
            acc += ecad_rgb.astype(np.float32) * w_ecad_solo
        if w_comp > 0.0 and dapi_rgb is not None and ecad_rgb is not None:
            acc += screen_merge(dapi_rgb, ecad_rgb).astype(np.float32) * w_comp

        frames.append(np.clip(acc, 0.0, 255.0).astype(np.uint8))

    return frames


# ── 11. wound_healing ────────────────────────────────────────────────────────

def movie_wound_healing(seed: int = 0) -> list[np.ndarray]:
    """10x SLM laser ablation + radial wound closure + DAPI/E-cadherin reveal."""
    from virtual_microscope.backends.wound_healing import setup_wound_healing

    stop_realtime_engine()
    core, sim = setup_wound_healing(
        n_cells=240,
        seed=seed,
        wound_width=0,
        confluent=True,
        migration_speed=4.4,
        realtime=False,
    )
    ablate_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.ellipse(ablate_mask, (256, 256), (78, 64), -12.0, 0.0, 360.0, 255, -1)

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i == 10:
            core.setSLMImage("SLM", ablate_mask)
            core.displaySLMImage("SLM")

        alpha = smoothstep(66.0, 82.0, float(i))
        if alpha < 1.0:
            core.setConfig("Channel", "phase-contrast")
            core.setExposure(55.0)
            bf_rgb = _format_phase_fixed(core.snap(), lo=16.0, hi=238.0)
        else:
            bf_rgb = None
        if alpha > 0.0:
            core.setConfig("Channel", "DAPI")
            core.setExposure(100.0)
            nuc_rgb = _lut_fixed(core.snap(), (40.0, 185.0, 255.0), lo=6.0, hi=238.0)
            core.setConfig("Channel", "membrane")
            core.setExposure(100.0)
            mem_rgb = _lut_fixed(core.snap(), (245.0, 45.0, 215.0), lo=7.0, hi=200.0)
            fluo_rgb = screen_merge(nuc_rgb, mem_rgb)
        else:
            fluo_rgb = None

        if alpha <= 0.0:
            frames.append(bf_rgb)
        elif alpha >= 1.0:
            frames.append(fluo_rgb)
        else:
            frames.append(crossfade(bf_rgb, fluo_rgb, alpha))

        sim.step(dt=0.55)

    return frames


# ── 12. yeast ────────────────────────────────────────────────────────────────

def movie_yeast(seed: int = 0) -> list[np.ndarray]:
    """100x S. cerevisiae microcolony budding: phase-contrast -> Calcofluor-White + GFP."""
    from virtual_microscope.backends.yeast import create_sim
    from virtual_microscope.backends.yeast.showcase import _apply_lut

    sim = create_sim(world_size=512, n_cells=160, seed=seed, internal_scale=4)
    sim.auto_step = False
    sim.current_objectiv = 100

    n_frames = 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        alpha = smoothstep(36.0, 54.0, float(i))

        if alpha < 1.0:
            bf = snap_mode(sim, mode=0, exposure=50.0)
            bf_rgb = to_rgb_gray(bf)
        else:
            bf_rgb = None

        if alpha > 0.0:
            cfw = snap_mode(sim, mode=1, exposure=55.0)
            gfp = snap_mode(sim, mode=2, exposure=55.0)
            cfw_rgb = _apply_lut(cfw, (100.0, 185.0, 255.0), highlight_boost=0.85)
            gfp_rgb = _apply_lut(gfp, (35.0, 235.0, 85.0), highlight_boost=0.30)
            fluo_rgb = np.maximum(cfw_rgb, gfp_rgb)
        else:
            fluo_rgb = None

        if alpha <= 0.0:
            frames.append(bf_rgb)
        elif alpha >= 1.0:
            frames.append(fluo_rgb)
        else:
            frames.append(crossfade(bf_rgb, fluo_rgb, alpha))

        sim.step(dt=0.26)

    return frames


# ── 13. zebrafish ────────────────────────────────────────────────────────────

def movie_zebrafish(seed: int = 0) -> list[np.ndarray]:
    """48 hpf zebrafish embryo: live beating myl7:mCherry heart + flk1:GFP vessels + flowing RBCs."""
    from virtual_microscope.backends.zebrafish import create_sim

    sim = create_sim(n_rbc=35, cardiac_freq=2.5, seed=seed, internal_scale=2)
    sim.focal_plane = 0.0

    n_frames = 96
    dt_s = 0.04  # 3.84 s total -> ~9.6 crisp systole/diastole heartbeats @ 2.5 Hz (10 frames/beat)
    frames: list[np.ndarray] = []

    for i in range(n_frames):
        # Gentle pan from head/heart across trunk vasculature while keeping beating heart framed
        pan_t = smoothstep(8.0, 88.0, float(i))
        sim.camera_offset = np.array([42.0 + 74.0 * pan_t, 0.0], dtype=float)

        # Channel choreography:
        #   0..22: pure translucent brightfield (anatomy + beating heart + flowing RBCs)
        #  22..40: smooth fade into BF + fluorescence overlay
        #  40..58: smooth fade into pure glowing flk1:GFP + myl7:mCherry fluorescence
        #  58..95: pure multicolor fluorescence with ongoing heartbeats & RBC flow
        fluo_in = smoothstep(22.0, 40.0, float(i))
        bf_out = smoothstep(42.0, 58.0, float(i))
        bf_weight = 1.0 - bf_out

        bf_rgb = None
        if bf_weight > 0.0:
            bf_raw = snap_mode(sim, mode=0, exposure=50.0)
            bf_rgb = to_rgb_gray(bf_raw)

        fluo_rgb = None
        if fluo_in > 0.0:
            gfp_raw = snap_mode(sim, mode=1, exposure=60.0)
            mch_raw = snap_mode(sim, mode=2, exposure=60.0)
            # Threshold low-level yolk autofluorescence during BF+GFP overlay so golden yolk stays pure amber
            gfp_lo = 28.0 * bf_weight + 4.0 * (1.0 - bf_weight)
            gfp_rgb = _lut_fixed(gfp_raw, (24.0, 255.0, 42.0), lo=gfp_lo, hi=250.0, gamma=0.90)
            mch_rgb = _lut_fixed(mch_raw, (255.0, 34.0, 72.0), lo=0.0, hi=250.0, gamma=0.88)
            fluo_rgb = screen_merge(gfp_rgb, mch_rgb)

        if fluo_in <= 0.0:
            frame = bf_rgb
        elif bf_weight <= 0.0:
            frame = fluo_rgb
        else:
            # Blend smoothly from pure BF -> dimmed BF + glowing fluo -> pure fluo
            bf_scale = bf_weight * (1.0 - 0.30 * fluo_in)
            frame = overlay_fluo_on_bf(bf_rgb, fluo_rgb, bf_weight=bf_scale, fluo_weight=fluo_in)

        frames.append(frame)
        sim.step(dt=dt_s)

    return frames


# ── Exported recipe registry ─────────────────────────────────────────────────

RECIPES = {
    "pollen_tube": movie_pollen_tube,
    "reaction_diffusion": movie_reaction_diffusion,
    "sperm": movie_sperm,
    "spheroid": movie_spheroid,
    "spt": movie_spt,
    "stress_granule": movie_stress_granule,
    "viability": movie_viability,
    "volvox": movie_volvox,
    "voronoi": movie_voronoi,
    "wound_healing": movie_wound_healing,
    "yeast": movie_yeast,
    "zebrafish": movie_zebrafish,
}
