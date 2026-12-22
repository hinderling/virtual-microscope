"""Comprehensive biophysical, mechanical, optical, and pharmacological tests for cardio overhaul."""

from __future__ import annotations

import time
import cv2
import numpy as np
import pytest

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.cardio import create_sim, setup_cardio
import virtual_microscope.engine.simulation_bridge as bridge_mod
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


def _stop_live_engine() -> None:
    eng = getattr(bridge_mod.GLOBAL_BRIDGE, "_engine", None)
    if eng is not None:
        eng.stop()


def test_mechanical_contraction_and_sarcomere_shortening_coupled_to_systole():
    """Ca2+ systole drives continuum displacement, phase optical flow, and Z-disc shortening."""
    sim = create_sim(seed=0, arrhythmia_fraction=0.0)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = 4.0
    sim.mode = 0

    gt0 = sim.get_ground_truth()
    f_rest = sim.snap_frame(exposure=50.0, intensity=1.0)
    rest_sarc = gt0["mean_sarcomere_length_um"]
    assert gt0["max_displacement_um"] == pytest.approx(0.0, abs=1e-4)

    # Step across a systolic wave
    peak_disp = 0.0
    min_sarc = rest_sarc
    f_peak = f_rest
    for _ in range(28):
        sim.step(dt=0.20)
        gt = sim.get_ground_truth()
        if gt["max_displacement_um"] > peak_disp:
            peak_disp = gt["max_displacement_um"]
            f_peak = sim.snap_frame(exposure=50.0, intensity=1.0)
        if gt["mean_sarcomere_length_um"] < min_sarc:
            min_sarc = gt["mean_sarcomere_length_um"]

    # Genuine viscoelastic displacement (> 1.5 um = > 3 px at 20x)
    assert peak_disp > 1.5, f"Expected >1.5 um contraction displacement, got {peak_disp:.3f}"
    # Genuine systolic sarcomeric Z-disc shortening (at least 4% tissue-mean shortening)
    shortening_pct = (1.0 - min_sarc / rest_sarc) * 100.0
    assert shortening_pct > 4.0, f"Expected >4% sarcomere shortening, got {shortening_pct:.2f}%"

    # Phase-contrast optical flow between diastole and peak systole confirms visible tissue motion
    flow = cv2.calcOpticalFlowFarneback(f_rest, f_peak, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.hypot(flow[..., 0], flow[..., 1])
    mae = float(np.abs(f_peak.astype(np.float32) - f_rest.astype(np.float32)).mean())
    assert float(np.percentile(mag, 95)) > 2.0, f"Phase optical flow p95 too small: {np.percentile(mag, 95):.2f} px"
    assert mae > 5.0, f"Phase systole-vs-diastole MAE too small: {mae:.2f}"


def test_arrhythmia_flag_and_slm_optical_pacing_capture():
    """arrhythmia_fraction=0 disables ectopic focus; SLM optical pacing launches and captures waves."""
    sim_sync = create_sim(seed=1, arrhythmia_fraction=0.0)
    assert sim_sync._ectopic_active is False
    assert sim_sync.get_ground_truth()["n_arrhythmic"] == 0

    sim_arr = create_sim(seed=1, arrhythmia_fraction=0.15)
    assert sim_arr._ectopic_active is True
    assert sim_arr.get_ground_truth()["n_arrhythmic"] > 0

    # Place SLM optical pacing spot in lower-left quadrant far from primary pacemaker (16, 16)
    sim_arr.auto_step = False
    sim_arr.current_objectiv = 10
    sim_arr._dof = 6.0
    yy, xx = np.ogrid[:512, :512]
    slm_mask = ((xx - 128) ** 2 + (yy - 384) ** 2) <= (42 ** 2)
    sim_arr._handle_mask(slm_mask)
    assert sim_arr.get_ground_truth()["slm_active"] is True

    # After a short interval, illuminated ROI depolarizes directly (Ca2+ rises > 0.5 at ROI!)
    for _ in range(12):
        sim_arr.step(dt=0.10)
    roi_ca = float(sim_arr._ca_pde[44:52, 12:20].mean())
    assert roi_ca > 0.45, f"SLM illuminated ROI did not depolarize: mean Ca={roi_ca:.3f}"

    # Continued SLM pacing captures beats across the syncytium
    for _ in range(40):
        sim_arr.step(dt=0.25)
    gt = sim_arr.get_ground_truth()
    assert gt["slm_capture_fraction"] > 0.25, f"Expected SLM capture > 0.25, got {gt['slm_capture_fraction']}"

    # Clearing SLM mask cleanly disables stimulation
    sim_arr._handle_mask(None)
    assert sim_arr.get_ground_truth()["slm_active"] is False


def test_perfusion_pharmacology_blebbistatin_uncoupling_and_reversible_washout():
    """Isoproterenol boosts rate; blebbistatin uncouples twitch while Ca2+ keeps firing; Wash/Off recovers."""
    core, sim = setup_cardio(seed=2, arrhythmia_fraction=0.0)
    _stop_live_engine()
    sim.auto_step = False
    base_freq = sim.get_pacemaker_freq()

    # 1. Drug (isoproterenol): positive chronotropy + positive inotropy
    core.setProperty("Perfusion", "Label", "Drug")
    for _ in range(30):
        sim.step(dt=0.5)
    gt_iso = sim.get_ground_truth()
    assert gt_iso["drug"]["name"] == "isoproterenol"
    assert gt_iso["pacemaker_freq"] > base_freq * 1.35
    assert gt_iso["ec_coupling"] > 1.10

    # 2. Wash: reversible washout restores baseline frequency & EC coupling
    core.setProperty("Perfusion", "Label", "Wash")
    for _ in range(45):
        sim.step(dt=0.5)
    gt_wash = sim.get_ground_truth()
    assert "drug" not in gt_wash
    assert gt_wash["pacemaker_freq"] == pytest.approx(base_freq, rel=0.03)
    assert gt_wash["ec_coupling"] == pytest.approx(1.0, abs=0.02)

    # Measure baseline peak displacement during normal beating
    base_peak_disp = 0.0
    for _ in range(32):
        sim.step(dt=0.25)
        base_peak_disp = max(base_peak_disp, sim.get_ground_truth()["max_displacement_um"])
    assert base_peak_disp > 1.5

    # 3. Drug_B (blebbistatin): excitation-contraction uncoupling!
    # Ca2+ waves continue firing normally while mechanical displacement collapses > 85%
    core.setProperty("Perfusion", "Label", "Drug_B")
    for _ in range(40):
        sim.step(dt=0.5)
    bleb_peak_ca = 0.0
    bleb_peak_disp = 0.0
    for _ in range(32):
        sim.step(dt=0.25)
        gt_b = sim.get_ground_truth()
        bleb_peak_ca = max(bleb_peak_ca, float(sim._ca_pde.max()))
        bleb_peak_disp = max(bleb_peak_disp, gt_b["max_displacement_um"])
    assert bleb_peak_ca > 0.65, f"Ca2+ should keep firing under blebbistatin, got {bleb_peak_ca:.3f}"
    assert bleb_peak_disp < base_peak_disp * 0.15, (
        f"Blebbistatin failed to suppress mechanical twitch: {bleb_peak_disp:.3f} vs {base_peak_disp:.3f}"
    )

    # 4. Off: cleanly washes out blebbistatin & restores mechanical contraction
    core.setProperty("Perfusion", "Label", "Off")
    for _ in range(60):
        sim.step(dt=0.5)
    assert sim.get_ground_truth()["ec_coupling"] == pytest.approx(1.0, abs=0.02)
    rec_peak_disp = 0.0
    for _ in range(32):
        sim.step(dt=0.25)
        rec_peak_disp = max(rec_peak_disp, sim.get_ground_truth()["max_displacement_um"])
    assert rec_peak_disp > 1.5, f"Contraction failed to recover after washout: {rec_peak_disp:.3f}"

    # 5. Fix: freezes live tissue completely
    core.setProperty("Perfusion", "Label", "Fix")
    t_before = sim._time
    u_before = sim._u.copy()
    for _ in range(10):
        sim.step(dt=0.5)
    assert sim._time == pytest.approx(t_before)
    assert np.allclose(sim._u, u_before)


def test_temperature_q10_kinetics():
    """Temperature scales cardiac kinetics with Q10 ≈ 2.0 around 37°C and cold arrest at 4°C."""
    core, sim = setup_cardio(seed=3)
    _stop_live_engine()
    sim.auto_step = False

    core.setProperty("Temperature", "Label", "37")
    r37 = sim._temp_rate_factor()
    core.setProperty("Temperature", "Label", "28")
    r28 = sim._temp_rate_factor()
    core.setProperty("Temperature", "Label", "20")
    r20 = sim._temp_rate_factor()
    core.setProperty("Temperature", "Label", "4")
    r4 = sim._temp_rate_factor()

    assert r37 == pytest.approx(1.0, abs=0.02)
    # Q10 = 2.0: 37 -> 27 gives 0.50; 37 -> 28 gives 2**(-0.9) ≈ 0.536
    assert r28 == pytest.approx(2.0 ** (-0.9), rel=0.05)
    assert r20 < r28 < r37
    assert r4 <= 0.10


def test_200_step_steady_state_stability():
    """200 consecutive steps remain finite, bounded, and rhythmically oscillating."""
    sim = create_sim(seed=7, arrhythmia_fraction=0.12)
    sim.auto_step = False

    ca_trace = []
    disp_trace = []
    for _ in range(200):
        sim.step(dt=0.25)
        assert np.isfinite(sim._u).all()
        assert np.isfinite(sim._v).all()
        assert np.isfinite(sim._ca_pde).all()
        assert np.isfinite(sim._tension_pde).all()
        assert np.isfinite(sim._ux_pde).all()
        assert np.isfinite(sim._uy_pde).all()
        assert np.isfinite(sim._eps_par_pde).all()
        ca_trace.append(float(sim._ca_pde[32, 32]))
        disp_trace.append(sim.get_ground_truth()["max_displacement_um"])

    # Sustained beats over the last 100 steps (not flatlined or exploded)
    tail_ca = ca_trace[100:]
    tail_disp = disp_trace[100:]
    assert max(tail_ca) > 0.70 and min(tail_ca) < 0.25
    assert max(tail_disp) > 1.2 and max(tail_disp) < 7.0


def test_zstage_focus_response_and_cfg_wiring():
    """ZStage is wired in cardio.cfg and alters both fine-focus and large-defocus images."""
    core, sim = setup_cardio(seed=5)
    _stop_live_engine()
    sim.auto_step = False
    assert "ZStage" in core.getLoadedDevices()
    assert core.getFocusDevice() == "ZStage"

    core.setProperty("Objective", "Label", "20x")
    core.setConfig("Channel", "phase-contrast")
    for _ in range(12):
        sim.step(dt=0.1)

    core.setPosition("ZStage", 0.0)
    core.snapImage()
    f0 = core.getImage().astype(np.float32)

    # Fine axial sectioning shift within DOF (+/- 1.5 um)
    core.setPosition("ZStage", 1.5)
    core.snapImage()
    f_fine = core.getImage().astype(np.float32)

    # Large defocus outside DOF (+8.0 um) blurs high-frequency sarcomeres strongly
    core.setPosition("ZStage", 8.0)
    core.snapImage()
    f_far = core.getImage().astype(np.float32)

    assert float(np.abs(f_fine - f0).mean()) > 1.0, "Fine ZStage shift had no visible optical effect"
    # High-frequency optical sharpness (lightly denoised to isolate specimen blur from sCMOS read noise)
    sharp0 = float(cv2.Laplacian(cv2.GaussianBlur(f0, (3, 3), 0.7), cv2.CV_32F).std())
    sharp_far = float(cv2.Laplacian(cv2.GaussianBlur(f_far, (3, 3), 0.7), cv2.CV_32F).std())
    assert sharp_far < sharp0 * 0.40, f"Large defocus failed to blur image ({sharp_far:.1f} vs {sharp0:.1f})"


def test_native_optical_path_field_and_modular_rig():
    """_render_transmitted_fields returns live deforming OpticalPathField across all rig modalities."""
    sim = create_sim(seed=0, arrhythmia_fraction=0.0)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = 4.0

    f0 = sim._render_transmitted_fields()
    assert isinstance(f0, OpticalPathField)
    assert f0.opd.shape == (512, 512) and f0.opd.dtype == np.float32
    assert np.isfinite(f0.opd).all() and float(f0.opd.min()) >= 0.0
    assert float(f0.absorb.min()) >= 0.0 and float(f0.scatter.min()) >= 0.0

    for _ in range(18):
        sim.step(dt=0.2)
    f1 = sim._render_transmitted_fields()
    assert float(np.abs(f1.opd - f0.opd).mean()) > 0.02, "OpticalPathField did not deform with systole"

    rig = MicroscopeRig.from_preset("inverted_widefield")
    try:
        rig.mount(sim, realtime=False)
        rig.core.setProperty("Objective", "Label", "20x")
        bf = rig.snap_channel("Brightfield", exposure=50.0)
        ph = rig.snap_channel("Phase", exposure=50.0)
        dic = rig.snap_channel("DIC", exposure=50.0)
        df = rig.snap_channel("Darkfield", exposure=50.0)
        gfp = rig.snap_channel("GFP", exposure=55.0)
        cx = rig.snap_channel("mScarlet3", exposure=60.0)

        for img in (bf, ph, dic, df, gfp, cx):
            assert img.shape[:2] == (512, 512) and img.dtype == np.uint8
            assert np.isfinite(img).all()

        assert float(np.abs(ph.astype(float) - bf.astype(float)).mean()) > 8.0
        assert float(np.abs(dic.astype(float) - ph.astype(float)).mean()) > 8.0
        assert float(df.mean()) < float(bf.mean()) - 25.0
        assert float(gfp.max()) > 60.0
        assert float(cx.max()) > 60.0
    finally:
        rig.close()


def test_wellplate_catchup_latency_and_mirror_continuity():
    """Wellplate catch-up (< 0.5s) and mirror-tiled viewport panning remain smooth."""
    sim = create_sim(seed=4)
    sim.auto_step = False
    sim._mirror_tile = True

    # Warm-up 1 step so Numba JIT cache is loaded
    sim.step(0.05)

    # 200 catch-up steps at wellplate_step_dt=0.05 (10s of biological time) must take < 0.5s
    t0 = time.perf_counter()
    for _ in range(200):
        sim.step(sim.wellplate_step_dt)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Wellplate catch-up too slow: {elapsed:.3f}s"

    # Mirror-tiled pan across the 512 um boundary renders cleanly with no NaN or seam jump
    sim.current_objectiv = 20
    sim._dof = 4.0
    sim.mode = 0
    sim.camera_offset = np.array([255.0, 128.0])
    a = sim.snap_frame(exposure=50.0)
    sim.camera_offset = np.array([257.0, 128.0])
    b = sim.snap_frame(exposure=50.0)
    shift_mae = float(np.abs(a[:, 4:].astype(np.float32) - b[:, :-4].astype(np.float32)).mean())
    assert shift_mae < 15.0, f"Mirror-tile seam jump detected (MAE={shift_mae:.2f})"
