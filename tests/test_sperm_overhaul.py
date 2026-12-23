"""Comprehensive physics, optics, device-control & stability tests for sperm overhaul."""

from __future__ import annotations

import time
import cv2
import numpy as np
import pytest

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.sperm import BACKEND_INFO, create_sim, setup_sperm
from virtual_microscope.backends.sperm import physics as ph
from virtual_microscope.backends.sperm.physics import (
    N_NODES,
    SUBPOP_CIRCULAR,
    SUBPOP_HYPERACTIVATED,
    SUBPOP_IMMOTILE,
    SUBPOP_PROGRESSIVE,
)


def _unwrap(sim, d):
    """Displacement on the periodic slide (cells that leave through the hidden seam re-enter)."""
    return d - sim._period * np.round(d / sim._period)


def _measure_casa_tracks(sim, n_steps: int = 24, dt: float = 0.5) -> dict[str, np.ndarray]:
    """Advance sim and compute WHO 6th-edition per-cell VCL, VSL, VAP, LIN, ALH."""
    pos = np.empty((n_steps + 1, sim.n_sperm, 2), dtype=np.float64)
    pos[0, :, 0] = sim._head_x
    pos[0, :, 1] = sim._head_y
    for k in range(1, n_steps + 1):
        sim.step(dt=dt)
        now = np.column_stack([sim._head_x, sim._head_y])
        pos[k] = pos[k - 1] + _unwrap(sim, now - pos[k - 1] % sim._period)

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


def test_subpopulations_and_who_casa_kinematics():
    """Verify all 4 WHO 6th-ed CASA subpopulations have distinct kinematics."""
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
        # Only the cell: granules floating at other depths come into focus on their own.
        sim._particles = sim._particles[:0]
        sim._cloud[:] = 0.0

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

        for _ in range(16):   # the beat follows the temperature with a delay
            sim.step(0.5)
        bcf_37 = float(sim._inst_bcf_hz.mean())
        spd_37 = float(sim._speed.mean())

        # Cool to 20 C -> Q10 = 2.1 -> ratio ~ 2.1^(-1.7) ~ 0.283
        core.setStateLabel("Temperature", "20")
        for _ in range(16):   # the beat follows the temperature with a delay
            sim.step(0.5)
        bcf_20 = float(sim._inst_bcf_hz.mean())
        spd_20 = float(sim._speed.mean())
        ratio_20 = bcf_20 / max(bcf_37, 1e-6)
        assert 0.22 < ratio_20 < 0.36
        assert spd_20 < spd_37 * 0.72

        # Cold-immobilize at 4 C
        core.setStateLabel("Temperature", "4")
        for _ in range(16):   # the beat follows the temperature with a delay
            sim.step(0.5)
        bcf_4 = float(sim._inst_bcf_hz.mean())
        spd_4 = float(sim._speed.mean())
        assert bcf_4 < 0.8
        assert spd_4 < spd_20 * 0.75

        # Reversible recovery back to 37 C
        core.setStateLabel("Temperature", "37")
        for _ in range(16):   # the beat follows the temperature with a delay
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
        for _ in range(24):
            sim.step(0.5)
        assert sim._viscosity_rel < 1.25

        # Drug_B = capacitation bicarbonate-caffeine hyperactivator
        core.setStateLabel("Perfusion", "Drug_B")
        for _ in range(20):
            sim.step(0.5)
        assert sim._hyperact_drug > 0.85
        hyp = _measure_casa_tracks(sim, n_steps=18, dt=0.5)
        assert float(hyp["vcl"][prog].mean()) > base_vcl * 1.45
        assert float(hyp["alh"][prog].mean()) > base_alh * 1.60
        assert float(hyp["lin"][prog].mean()) < base_lin - 0.12

        # Washout restores baseline CASA motility cleanly
        core.setStateLabel("Perfusion", "Wash")
        for _ in range(28):
            sim.step(0.5)
        assert sim._hyperact_drug < 0.10
        rec = _measure_casa_tracks(sim, n_steps=16, dt=0.5)
        assert float(rec["vcl"][prog].mean()) == pytest.approx(base_vcl, rel=0.25)
        assert float(rec["lin"][prog].mean()) > base_lin - 0.12

        # Fix stops the cells within a second, in the pose they had, and washing does not revive them
        core.setStateLabel("Perfusion", "Fix")
        for _ in range(20):
            sim.step(0.5)
        core.setStateLabel("Perfusion", "Wash")
        x0 = sim._head_x.copy()
        y0 = sim._head_y.copy()
        sim.step(0.5)
        assert np.allclose(sim._head_x, x0)
        assert np.allclose(sim._head_y, y0)
    finally:
        core.unloadAllDevices()


def test_200_step_steady_state_stability():
    """A long run stays finite, between the glasses, without teleports or crowding."""
    sim = create_sim(n_sperm=40, seed=99)
    prev = np.column_stack([sim._head_x, sim._head_y])
    max_jump = 0.0
    for _ in range(200):
        sim.step(0.5)
        now = np.column_stack([sim._head_x, sim._head_y])
        max_jump = max(max_jump, float(np.hypot(*_unwrap(sim, now - prev).T).max()))
        prev = now
        for a in (sim._head_x, sim._head_y, sim._head_z, sim._tail_x, sim._tail_y, sim._bodies, sim._particles):
            assert np.all(np.isfinite(a))
        assert now.min() >= 0.0 and now.max() <= sim._period
        assert np.abs(sim._head_z).max() < 10.0 and np.abs(sim._tail_z).max() < 10.0
    assert max_jump < 22.0
    # The seam of the periodic slide never enters the default field of view.
    assert sim._period > sim.width
    # Cells stay spread over the slide.
    counts, _, _ = np.histogram2d(sim._head_x, sim._head_y, bins=2, range=[[0, sim._period]] * 2)
    assert counts.min() >= 3


def test_motion_is_smooth_and_independent_of_step_size():
    """Nothing snaps: node steps are bounded by the beat; dt only sets how often one looks."""
    sim = create_sim(seed=9)
    prev, prev_d = sim._pts.copy(), None
    for _ in range(500):
        sim.step(0.05)                                   # 5 ms of sample time
        d = sim._pts - prev
        d[..., :2] = _unwrap(sim, d[..., :2])
        assert np.linalg.norm(d, axis=-1).max() < 6.0    # tip of a hyperactivated tail: ~5 um
        if prev_d is not None:
            assert np.linalg.norm((d - prev_d)[:, 1], axis=-1).max() < 1.2
        prev, prev_d = sim._pts.copy(), d

    fine, coarse = create_sim(seed=5), create_sim(seed=5)
    for _ in range(100):
        fine.step(0.1)
    for _ in range(10):
        coarse.step(1.0)
    gap = np.column_stack([fine._head_x - coarse._head_x, fine._head_y - coarse._head_y])
    assert np.hypot(*_unwrap(fine, gap).T).max() < 1.0


def test_swimmer_pushes_and_dents_a_leukocyte():
    """A head never swims through a round cell: it presses, dents it and shoves it aside."""
    sim = create_sim(seed=11)
    swimmer = int(np.flatnonzero(
        (sim._subpop == SUBPOP_PROGRESSIVE) & (sim._S[:, ph.SATT] == ph.FREE)
        & (sim._P[:, ph.PNK] == 0.0) & (sim._P[:, ph.PFL] == 0.0))[0])
    cell = int(np.flatnonzero(sim._bodies[:, ph.BKIND] == ph.BODY_ROUND_CELL)[0])
    # Clear the stage.
    far = np.hypot(sim._head_x - 336.0, sim._head_y - 336.0) < 120.0
    sim._head_x[far] = (sim._head_x[far] + 300.0) % sim._period
    near = np.hypot(sim._bodies[:, 0] - 336.0, sim._bodies[:, 1] - 336.0) < 120.0
    sim._bodies[near, 0] = (sim._bodies[near, 0] + 300.0) % sim._period
    sim._bodies[cell, :3] = 336.0, 336.0, 0.0
    sim._S[swimmer, [ph.SX, ph.SY, ph.SZ, ph.SPI, ph.STH]] = 318.0, 335.5, 0.0, 0.0, 0.0
    sim._P[swimmer, ph.PZP] = 0.0
    sim._bend[:] = 0.0
    sim._recompute_lab_tails()
    start = sim._bodies[cell, :2].copy()
    dent, closest = 0.0, 1e9
    for _ in range(160):
        sim.step(0.05)
        dent = max(dent, float(sim._dent[cell].max()))
        closest = min(closest, float(np.linalg.norm(sim._pts[swimmer, 1] - sim._bodies[cell, :3])))
    assert closest > 0.8 * sim._bodies[cell, ph.BR]
    assert dent > 0.1
    assert np.hypot(*(sim._bodies[cell, :2] - start)) > 0.5


def test_ground_truth_points_at_the_heads_in_the_image():
    """Reported pixel positions sit on bright heads, also after the stage moved far away."""
    sim = create_sim(seed=2)
    sim.current_objectiv, sim.mode = 20, 1
    for offset in ((0.0, 0.0), (-900.0, 430.0)):
        sim.camera_offset = np.array(offset)
        img = cv2.GaussianBlur(sim.snap_frame(exposure=100.0).astype(np.float32), (5, 5), 1.0)
        state = sim.get_motility_state()
        px = np.array(state["pixel_positions"])
        good = np.array(state["in_view"]) & (np.abs(sim._head_z) < 3.0)
        inner = np.all((px > 8) & (px < 504), axis=1) & good
        assert inner.sum() >= 3
        at = np.round(px[inner]).astype(int)
        assert np.mean(img[at[:, 1], at[:, 0]] > 30.0) > 0.9


def test_rendering_does_not_advance_the_sample():
    a, b = create_sim(seed=6), create_sim(seed=6)
    for _ in range(5):
        a.snap_frame(exposure=50.0)
        a.step(0.5)
        b.step(0.5)
    assert np.array_equal(a._S, b._S) and np.array_equal(a._particles, b._particles)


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
        phase = rig.snap_channel("Phase", exposure=50.0)
        dic = rig.snap_channel("DIC", exposure=50.0)
        df = rig.snap_channel("Darkfield", exposure=50.0)
        ep = rig.snap_channel("DAPI", exposure=80.0)

        assert float(bf.mean()) > float(df.mean()) + 40.0
        assert float(np.mean(np.abs(bf.astype(np.float32) - phase.astype(np.float32)))) > 8.0
        assert float(np.mean(np.abs(phase.astype(np.float32) - dic.astype(np.float32)))) > 5.0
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
