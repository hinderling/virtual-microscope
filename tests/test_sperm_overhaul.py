"""Comprehensive physics, optics, device-control & stability tests for sperm overhaul."""

from __future__ import annotations

import time
import cv2
import numpy as np
import pytest

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.sperm import BACKEND_INFO, create_sim, setup_sperm
from virtual_microscope.backends.sperm.physics import (
    N_NODES,
    SUBPOP_CIRCULAR,
    SUBPOP_HYPERACTIVATED,
    SUBPOP_IMMOTILE,
    SUBPOP_PROGRESSIVE,
)


def _measure_casa_tracks(sim, n_steps: int = 24, dt: float = 0.5) -> dict[str, np.ndarray]:
    """Advance sim and compute WHO 6th-edition per-cell VCL, VSL, VAP, LIN, ALH."""
    pos = np.empty((n_steps + 1, sim.n_sperm, 2), dtype=np.float64)
    pos[0, :, 0] = sim._head_x
    pos[0, :, 1] = sim._head_y
    for k in range(1, n_steps + 1):
        sim.step(dt=dt)
        pos[k, :, 0] = sim._head_x
        pos[k, :, 1] = sim._head_y

    dt_sec = dt * 0.1
    total_sec = n_steps * dt_sec
    step_d = np.hypot(np.diff(pos[:, :, 0], axis=0), np.diff(pos[:, :, 1], axis=0))
    vcl = step_d.sum(axis=0) / total_sec
    vsl = np.hypot(pos[-1, :, 0] - pos[0, :, 0], pos[-1, :, 1] - pos[0, :, 1]) / total_sec
    lin = vsl / np.maximum(vcl, 1e-6)
    smooth = (pos[:-2] + pos[1:-1] + pos[2:]) / 3.0
    vap = np.hypot(
        np.diff(smooth[:, :, 0], axis=0), np.diff(smooth[:, :, 1], axis=0)
    ).sum(axis=0) / max((len(smooth) - 1) * dt_sec, 1e-6)
    alh = 2.0 * np.mean(
        np.hypot(pos[1:-1, :, 0] - smooth[:, :, 0], pos[1:-1, :, 1] - smooth[:, :, 1]),
        axis=0,
    )
    return {
        "vcl": vcl,
        "vsl": vsl,
        "vap": vap,
        "lin": lin,
        "alh": alh,
        "max_step": step_d.max(axis=0),
    }


def test_rft_subpopulations_and_who_casa_kinematics():
    """Verify all 4 WHO 6th-ed CASA subpopulations have distinct RFT kinematics."""
    sim = create_sim(n_sperm=64, seed=42)
    assert sim._tail_x.shape == (64, N_NODES)
    assert sim._tail_y.shape == (64, N_NODES)
    assert sim._tail_z.shape == (64, N_NODES)

    # Confirm all 4 classes populated
    for cls_id in (SUBPOP_PROGRESSIVE, SUBPOP_HYPERACTIVATED, SUBPOP_CIRCULAR, SUBPOP_IMMOTILE):
        assert int(np.sum(sim._subpop == cls_id)) >= 4

    # Warmup slightly then track
    sim.step(0.5)
    m = _measure_casa_tracks(sim, n_steps=26, dt=0.5)

    prog = sim._subpop == SUBPOP_PROGRESSIVE
    hyper = sim._subpop == SUBPOP_HYPERACTIVATED
    circ = sim._subpop == SUBPOP_CIRCULAR
    imm = sim._subpop == SUBPOP_IMMOTILE

    # WHO rapid progressive: strong forward progression (VSL > 25 um/s, LIN > 0.55)
    assert float(m["vsl"][prog].mean()) > 25.0
    assert float(m["lin"][prog].mean()) > 0.55
    assert float(sim._inst_bcf_hz[prog].mean()) > 10.0

    # Hyperactivated: higher VCL & ALH than progressive, lower LIN
    assert float(m["vcl"][hyper].mean()) > float(m["vcl"][prog].mean()) * 1.4
    assert float(m["alh"][hyper].mean()) > float(m["alh"][prog].mean()) * 1.8
    assert float(m["lin"][hyper].mean()) < 0.45

    # Non-progressive circular: active beat, significantly lower VSL & LIN than progressive
    assert float(sim._inst_bcf_hz[circ].mean()) > 8.0
    assert float(m["vsl"][circ].mean()) < float(m["vsl"][prog].mean()) * 0.65
    assert float(m["lin"][circ].mean()) < float(m["lin"][prog].mean()) - 0.15

    # Immotile / sluggish: minimal VSL & BCF
    assert float(m["vsl"][imm].mean()) < 6.0
    assert float(sim._inst_bcf_hz[imm].mean()) < 3.0

    # Ground-truth API fields populated cleanly
    state = sim.get_motility_state()
    assert len(state["head_positions"]) == 64
    assert len(state["head_z_um"]) == 64
    assert len(state["subpopulations"]) == 64
    summary = sim.get_casa_summary()
    assert summary["n_sperm"] == 64
    assert sum(summary["counts"].values()) == 64


def test_3d_head_roll_optical_flash_and_dapi_narrowing():
    """Rolling a sperm head from face-on (0) to edge-on (pi/2) narrows silhouette
    and intensifies luminous refractile flash in negative phase-contrast."""
    sim = create_sim(n_sperm=1, seed=11)
    sim.current_objectiv = 40
    sim._dof = sim._dof_table[40]
    sim._head_x[0] = 256.0
    sim._head_y[0] = 256.0
    sim._head_z[0] = 0.0
    sim._heading[0] = 0.0
    sim.focal_plane = 0.0
    sim.camera_offset = np.array([0.0, 0.0])
    sim._recompute_lab_tails()

    # Face-on (roll = 0)
    sim._roll_phase[0] = 0.0
    neg_face = sim._renderer.render_phase_contrast(sim, (192.0, 192.0), 4.0, (512, 512))
    dapi_face = sim._renderer.render_dapi(sim, (192.0, 192.0), 4.0, (512, 512))

    # Edge-on (roll = pi/2)
    sim._roll_phase[0] = 0.5 * np.pi
    neg_edge = sim._renderer.render_phase_contrast(sim, (192.0, 192.0), 4.0, (512, 512))
    dapi_edge = sim._renderer.render_dapi(sim, (192.0, 192.0), 4.0, (512, 512))

    # Head region around center (256, 256)
    roi = (slice(220, 292), slice(220, 292))
    # Edge-on flashes brighter in negative phase-contrast
    assert float(neg_edge[roi].max()) > float(neg_face[roi].max()) + 15.0
    # Edge-on DAPI nucleus has smaller bright footprint (narrowed in 3D!)
    area_face = int(np.sum(dapi_face[roi] > 70))
    area_edge = int(np.sum(dapi_edge[roi] > 70))
    assert area_face > 0 and area_edge > 0
    assert area_edge < area_face * 0.78


def test_zstage_focus_response_and_3d_chamber_confinement():
    """ZStage moves focus cleanly across z in [-10, +10] um with sharp peak at cell Z."""
    core, sim = setup_sperm(n_sperm=1, seed=19, realtime=False)
    try:
        sim.auto_step = False
        core.setState("Objective", 2)  # 40x (narrow DOF = 1.5 um)
        sim._head_x[0] = 256.0
        sim._head_y[0] = 256.0
        sim._head_z[0] = 5.5
        sim._heading[0] = 0.2
        sim._roll_phase[0] = 0.0
        sim._recompute_lab_tails()
        sim.camera_offset = np.array([0.0, 0.0])

        roi = (slice(216, 296), slice(216, 296))

        def _sharpness(z_um: float, ch: str) -> tuple[float, float]:
            core.setPosition("ZStage", z_um)
            core.setConfig("Channel", ch)
            core.setExposure(50.0 if ch == "brightfield" else 100.0)
            img = core.snap()[roi].astype(np.float32)
            # Denoised Tenengrad gradient energy (immune to single-pixel sCMOS read/hot noise)
            sm = cv2.GaussianBlur(img, (3, 3), 0.8)
            gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
            return float(np.mean(gx * gx + gy * gy)), float(np.percentile(img, 99.5))

        # Mode 0 (negative phase-contrast): sharp monotonic peak at z = +5.5 um
        s_in, pk_in = _sharpness(5.5, "brightfield")
        s_mid, _ = _sharpness(0.0, "brightfield")
        s_far, pk_far = _sharpness(-5.5, "brightfield")
        assert s_in > s_mid > s_far
        assert s_in > s_far * 10.0
        assert pk_in > pk_far + 40.0

        # Mode 1 (DAPI): sharp monotonic peak at z = +5.5 um
        d_in, dpk_in = _sharpness(5.5, "DAPI")
        d_mid, _ = _sharpness(0.0, "DAPI")
        d_far, dpk_far = _sharpness(-5.5, "DAPI")
        assert d_in > d_mid > d_far
        assert d_in > d_far * 6.0
        assert dpk_in > dpk_far + 25.0

        # Above vs below focus phase-halo contrast asymmetry (non-identical)
        sim.focal_plane = 5.5 - 3.0  # cell is +3.0 um above focal plane
        img_pos_dz = sim._renderer.render_phase_contrast(sim, (192.0, 192.0), 4.0, (512, 512))
        sim.focal_plane = 5.5 + 3.0  # cell is -3.0 um below focal plane
        img_neg_dz = sim._renderer.render_phase_contrast(sim, (192.0, 192.0), 4.0, (512, 512))
        assert float(np.mean(np.abs(img_pos_dz[roi].astype(np.float32) - img_neg_dz[roi].astype(np.float32)))) > 1.0
    finally:
        core.unloadAllDevices()


def test_temperature_q10_and_reversibility():
    """Temperature scales BCF & speed via Q10~2.1 (37C optimal, 20C sluggish, 4C immobilized)."""
    core, sim = setup_sperm(n_sperm=36, seed=7, realtime=False)
    try:
        sim.auto_step = False
        # Default initialized by sperm.cfg should be 37 C
        assert core.getStateLabel("Temperature") == "37"
        assert sim._get_temperature() == pytest.approx(37.0)

        for _ in range(4):
            sim.step(0.5)
        bcf_37 = float(sim._inst_bcf_hz.mean())
        spd_37 = float(sim._speed.mean())

        # Cool to 20 C -> Q10 = 2.1 -> ratio ~ 2.1^(-1.7) ~ 0.283
        core.setStateLabel("Temperature", "20")
        for _ in range(4):
            sim.step(0.5)
        bcf_20 = float(sim._inst_bcf_hz.mean())
        spd_20 = float(sim._speed.mean())
        ratio_20 = bcf_20 / max(bcf_37, 1e-6)
        assert 0.22 < ratio_20 < 0.36
        assert spd_20 < spd_37 * 0.72

        # Cold-immobilize at 4 C
        core.setStateLabel("Temperature", "4")
        for _ in range(4):
            sim.step(0.5)
        bcf_4 = float(sim._inst_bcf_hz.mean())
        spd_4 = float(sim._speed.mean())
        assert bcf_4 < 0.8
        assert spd_4 < spd_20 * 0.75

        # Reversible recovery back to 37 C
        core.setStateLabel("Temperature", "37")
        for _ in range(4):
            sim.step(0.5)
        bcf_rec = float(sim._inst_bcf_hz.mean())
        spd_rec = float(sim._speed.mean())
        assert bcf_rec == pytest.approx(bcf_37, rel=0.05)
        assert spd_rec > spd_37 * 0.80
    finally:
        core.unloadAllDevices()


def test_perfusion_viscosity_hyperactivation_and_washout_reversibility():
    """Perfusion Drug (methylcellulose), Drug_B (hyperactivator), Fix, and Wash work reversibly."""
    core, sim = setup_sperm(n_sperm=48, seed=13, realtime=False)
    try:
        sim.auto_step = False
        prog = sim._subpop == SUBPOP_PROGRESSIVE

        # Baseline (Off)
        for _ in range(4):
            sim.step(0.5)
        base = _measure_casa_tracks(sim, n_steps=16, dt=0.5)
        base_vcl = float(base["vcl"][prog].mean())
        base_lin = float(base["lin"][prog].mean())
        base_alh = float(base["alh"][prog].mean())

        # Drug = high-viscosity methylcellulose / immobilizer
        core.setStateLabel("Perfusion", "Drug")
        for _ in range(10):
            sim.step(0.5)
        assert sim._viscosity_rel > 5.0
        visc = _measure_casa_tracks(sim, n_steps=12, dt=0.5)
        assert float(visc["vcl"][prog].mean()) < base_vcl * 0.25
        assert float(visc["vsl"][prog].mean()) < 5.0

        # Wash back to baseline
        core.setStateLabel("Perfusion", "Wash")
        for _ in range(14):
            sim.step(0.5)
        assert sim._viscosity_rel < 1.25

        # Drug_B = capacitation bicarbonate-caffeine hyperactivator
        core.setStateLabel("Perfusion", "Drug_B")
        for _ in range(12):
            sim.step(0.5)
        assert sim._hyperact_drug > 0.85
        hyp = _measure_casa_tracks(sim, n_steps=18, dt=0.5)
        assert float(hyp["vcl"][prog].mean()) > base_vcl * 1.45
        assert float(hyp["alh"][prog].mean()) > base_alh * 1.60
        assert float(hyp["lin"][prog].mean()) < base_lin - 0.12

        # Washout restores baseline CASA motility cleanly
        core.setStateLabel("Perfusion", "Wash")
        for _ in range(16):
            sim.step(0.5)
        assert sim._hyperact_drug < 0.10
        rec = _measure_casa_tracks(sim, n_steps=16, dt=0.5)
        assert float(rec["vcl"][prog].mean()) == pytest.approx(base_vcl, rel=0.25)
        assert float(rec["lin"][prog].mean()) > base_lin - 0.12

        # Fix immobilizes completely
        core.setStateLabel("Perfusion", "Fix")
        sim.step(0.5)
        x0 = sim._head_x.copy()
        y0 = sim._head_y.copy()
        sim.step(0.5)
        assert np.allclose(sim._head_x, x0)
        assert np.allclose(sim._head_y, y0)
    finally:
        core.unloadAllDevices()


def test_200_step_steady_state_stability_and_smooth_walls():
    """200-step long run stays finite, inside chamber, with zero teleports or wall pileup."""
    sim = create_sim(n_sperm=40, seed=99)
    max_jump = 0.0
    prev_x = sim._head_x.copy()
    prev_y = sim._head_y.copy()

    for _ in range(200):
        sim.step(0.5)
        dx = sim._head_x - prev_x
        dy = sim._head_y - prev_y
        jump = float(np.max(np.hypot(dx, dy)))
        if jump > max_jump:
            max_jump = jump
        prev_x = sim._head_x.copy()
        prev_y = sim._head_y.copy()

        assert np.all(np.isfinite(sim._head_x))
        assert np.all(np.isfinite(sim._head_y))
        assert np.all(np.isfinite(sim._head_z))
        assert np.all(np.isfinite(sim._tail_x))
        assert np.all(np.isfinite(sim._tail_y))
        assert float(sim._head_x.min()) >= 6.0 and float(sim._head_x.max()) <= sim.width - 6.0
        assert float(sim._head_y.min()) >= 6.0 and float(sim._head_y.max()) <= sim.height - 6.0
        assert float(sim._head_z.min()) >= -10.0 and float(sim._head_z.max()) <= 10.0

    # Zero teleporting jumps (smooth continuous swimming)
    assert max_jump < 22.0
    # Healthy steady-state interior distribution (not trapped in corners)
    in_interior = (
        (sim._head_x > 40.0) & (sim._head_x < sim.width - 40.0)
        & (sim._head_y > 40.0) & (sim._head_y < sim.height - 40.0)
    )
    assert int(np.sum(in_interior)) >= int(0.45 * sim.n_sperm)


def test_modular_rig_optics_and_negative_phase_defaults():
    """Default mode 0 is crisp negative phase-contrast; MicroscopeRig supports all 4 modalities + DAPI."""
    sim = create_sim(n_sperm=36, seed=0)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table[20]

    # Default mode 0: CASA negative phase-contrast (charcoal bg ~48, bright heads > 180)
    sim.mode = 0
    neg = sim.snap_frame(exposure=50.0)
    assert neg.shape == (512, 512) and neg.dtype == np.uint8
    assert 34.0 <= float(np.median(neg)) <= 62.0
    assert float(neg.max()) >= 175.0

    # Mode 1: crisp Hoechst/DAPI nuclei on dark sCMOS floor
    sim.mode = 1
    dapi = sim.snap_frame(exposure=100.0)
    assert dapi.shape == (512, 512) and dapi.dtype == np.uint8
    assert float(np.median(dapi)) < 14.0
    assert float(dapi.max()) >= 110.0

    # MicroscopeRig full transmitted & spectral compatibility
    rig = MicroscopeRig.from_preset("inverted_widefield")
    try:
        rig.mount(sim, realtime=False)
        rig.core.setState("Objective", 1)
        bf = rig.snap_channel("Brightfield", exposure=50.0)
        ph = rig.snap_channel("Phase", exposure=50.0)
        dic = rig.snap_channel("DIC", exposure=50.0)
        df = rig.snap_channel("Darkfield", exposure=50.0)
        ep = rig.snap_channel("DAPI", exposure=80.0)

        assert float(bf.mean()) > float(df.mean()) + 40.0
        assert float(np.mean(np.abs(bf.astype(np.float32) - ph.astype(np.float32)))) > 8.0
        assert float(np.mean(np.abs(ph.astype(np.float32) - dic.astype(np.float32)))) > 5.0
        assert float(ep.max()) >= 80.0
    finally:
        rig.close()


def test_latency_and_wellplate_catchup_budget():
    """Laptop-ready latency: <= 50 ms/frame at 512x512 and < 0.5 s wellplate catch-up."""
    sim = create_sim(n_sperm=36, seed=0)
    sim.current_objectiv = 20
    sim._dof = sim._dof_table[20]

    # Warmup JIT & caches
    sim.step(0.5)
    sim.mode = 0
    _ = sim.snap_frame(exposure=50.0)
    sim.mode = 1
    _ = sim.snap_frame(exposure=100.0)

    t0 = time.perf_counter()
    sim.mode = 0
    for _ in range(10):
        sim.step(0.25)
        _ = sim.snap_frame(exposure=50.0)
    ms_m0 = (time.perf_counter() - t0) / 10.0 * 1000.0

    t0 = time.perf_counter()
    sim.mode = 1
    for _ in range(10):
        _ = sim.snap_frame(exposure=100.0)
    ms_m1 = (time.perf_counter() - t0) / 10.0 * 1000.0

    assert ms_m0 < 50.0, f"Mode 0 step+render too slow: {ms_m0:.1f} ms"
    assert ms_m1 < 50.0, f"Mode 1 render too slow: {ms_m1:.1f} ms"

    # Wellplate catch-up speed: 360 sperm across 4096x4096 for 40 steps
    wp_sim = create_sim(n_sperm=360, world_size=4096, seed=3)
    t0 = time.perf_counter()
    for _ in range(40):
        wp_sim.step(wp_sim.wellplate_step_dt)
    wp_sec = time.perf_counter() - t0
    assert wp_sec < 0.5, f"Wellplate catch-up too slow: {wp_sec:.3f} s"


def test_backend_info_documents_casa_and_controls():
    """BACKEND_INFO documents CASA metrics and ZStage/Temperature/Perfusion."""
    for metric in ("VCL", "VSL", "VAP", "ALH", "BCF", "LIN"):
        assert metric in BACKEND_INFO["experiment_guide"]
    assert set(BACKEND_INFO["extra_devices"]) == {"Perfusion", "Temperature"}
    for dev in ("ZStage", "Perfusion", "Temperature"):
        assert dev in BACKEND_INFO["device_effects"]
