"""Round 2 structural rework tests for dictyostelium and zebrafish backends."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np
import pytest

import virtual_microscope.engine.simulation_bridge as bridge_mod
from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.dictyostelium import (
    BACKEND_INFO as DICTY_INFO,
    setup_dictyostelium,
)
from virtual_microscope.backends.zebrafish import (
    BACKEND_INFO as ZEBRA_INFO,
    setup_zebrafish,
)


def _stop_engine() -> None:
    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None:
        eng = getattr(bridge, "_engine", None)
        if eng is not None:
            eng.stop()


# ── Dictyostelium Round 2 Tests ──────────────────────────────────────────────


def test_dictyostelium_individual_amoebae_no_chunky_white_ribbons():
    """20x dark-field shows individually resolved dark-bodied bright-rimmed amoebae,
    fine high-frequency cellular structure, and zero clipped white ribbon blobs."""
    core, sim = setup_dictyostelium(n_cells=320, n_pacemakers=3, seed=0)
    try:
        sim.auto_step = False
        for _ in range(36):
            sim.step(dt=1.0)

        core.setState("Objective", 1)  # 20x
        core.setConfig("Channel", "dark-field")
        core.snapImage()
        img = core.getImage()

        assert img.shape == (512, 512)
        assert img.dtype == np.uint8
        assert np.isfinite(img).all()

        # Charcoal-gray agar substrate (not pitch black, not washed out)
        p20 = float(np.percentile(img, 20))
        p99 = float(np.percentile(img, 99))
        assert 32.0 <= p20 <= 78.0, f"Unexpected substrate level p20={p20:.1f}"
        assert p99 >= 135.0, f"Phase-contrast rims too dim: p99={p99:.1f}"

        # No chunky saturated solid-white ribbon blobs
        sat_frac = float(np.mean(img >= 242))
        assert sat_frac < 0.03, f"Excessive saturated white pixels: {sat_frac:.4f}"

        # High-frequency cellular detail (Laplacian energy of individual rims & granules)
        lap_std = float(cv2.Laplacian(img.astype(np.float32), cv2.CV_32F).std())
        assert lap_std > 18.0, f"Insufficient fine cellular edge detail: lap_std={lap_std:.2f}"
    finally:
        _stop_engine()


def test_dictyostelium_continuous_streaming_and_channels():
    """Verify smooth continuous streaming motion and distinct GFP & cAMP channels."""
    core, sim = setup_dictyostelium(n_cells=200, n_pacemakers=3, seed=7)
    try:
        sim.auto_step = False
        for _ in range(24):
            sim.step(dt=1.0)

        core.setState("Objective", 1)  # 20x
        core.setConfig("Channel", "dark-field")
        core.snapImage()
        f0 = core.getImage().astype(np.float32)

        sim.step(dt=0.5)
        core.snapImage()
        f1 = core.getImage().astype(np.float32)

        diff = float(np.mean(np.abs(f1 - f0)))
        assert 1.5 < diff < 45.0, f"Streaming step diff out of smooth range: {diff:.2f}"

        # GFP channel: bright individual amoebae over dark sCMOS background
        core.setConfig("Channel", "GFP")
        core.snapImage()
        gfp = core.getImage()
        assert float(np.percentile(gfp, 99.5)) > 110.0
        assert float(np.percentile(gfp, 10)) < 20.0

        # cAMP-reporter channel: active waves across field at 10x
        core.setState("Objective", 0)
        core.setConfig("Channel", "cAMP-reporter")
        core.snapImage()
        camp = core.getImage()
        assert float(np.percentile(camp, 99.0)) > 90.0
        assert float(camp.std()) > 15.0
    finally:
        _stop_engine()


def test_dictyostelium_slm_optogenetics_temperature_and_reset():
    """SLM bPAC illumination triggers local cAMP pulses & waves; Temperature modulates
    kinetics; ResetDevice cleanly re-seeds a fresh vegetative lawn."""
    core, sim = setup_dictyostelium(n_cells=1200, n_pacemakers=2, seed=11)
    try:
        sim.auto_step = False

        # 1. Temperature Q10 modulation
        core.setState("Temperature", 8)  # 10°C
        sim._read_temperature()
        rate_cold = sim._temp_rate_factor()
        core.setState("Temperature", 7)  # 22°C
        sim._read_temperature()
        rate_opt = sim._temp_rate_factor()
        assert rate_opt > rate_cold * 2.0, f"Expected Q10 speedup: opt={rate_opt}, cold={rate_cold}"

        # 2. SLM bPAC optogenetic pulse triggering
        slm_name = "SLM"
        w = core.getSLMWidth(slm_name)
        h = core.getSLMHeight(slm_name)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (w // 4, h // 4), max(12, w // 14), 255, -1)
        core.setSLMImage(slm_name, mask)
        core.displaySLMImage(slm_name)

        # Snap once so SLM mask is synced, then step
        core.setConfig("Channel", "cAMP-reporter")
        core.snapImage()
        for _ in range(5):
            sim.step(dt=1.0)
        gt_slm = sim.get_ground_truth()
        assert gt_slm["camp_max"] > 0.1, f"SLM did not deposit cAMP: {gt_slm}"

        # bPAC and the sensor sit inside the cells, so the lit cells light up,
        # not the empty agar between them
        core.snapImage()
        camp_img = core.getImage().astype(float)
        cells = sim.get_label_image() > 0
        yy, xx = np.mgrid[:512, :512]
        d = np.hypot(xx - w // 4, yy - h // 4)
        lit = float(camp_img[cells & (d < 30)].mean())
        agar = float(camp_img[~cells].mean())
        assert lit > 60.0, f"Lit cells not bright in cAMP-reporter: {lit:.1f}"
        assert lit > 4.0 * agar, f"Signal is not confined to cells: {lit:.1f} vs {agar:.1f}"

        # 3. ResetDevice restores fresh vegetative sample cleanly
        core.setState("Reset", 1)
        gt_reset = sim.get_ground_truth()
        assert gt_reset["time"] == 0.0
        assert gt_reset["step_count"] == 0
        assert gt_reset["camp_max"] == 0.0
        assert gt_reset["n_vegetative"] == sim.n_cells
        assert sim._slm_mask is None

        # Render after reset works cleanly
        core.setConfig("Channel", "dark-field")
        core.snapImage()
        after_reset = core.getImage()
        assert after_reset.shape == (512, 512) and after_reset.dtype == np.uint8
    finally:
        _stop_engine()


def test_dictyostelium_backend_info_documentation():
    """BACKEND_INFO clearly documents SLM, Temperature, Reset, and SIMPattern."""
    effects = DICTY_INFO["device_effects"]
    for dev in ("SLM", "Temperature", "Reset", "SIMPattern"):
        assert dev in effects and effects[dev].strip(), f"Missing device_effects[{dev!r}]"
    guide = DICTY_INFO["experiment_guide"].lower()
    assert "slm" in guide and "reset" in guide and "temperature" in guide


# ── Zebrafish Round 2 Tests ──────────────────────────────────────────────────


def test_zebrafish_photorealistic_rgb_brightfield_and_pixel_calibration():
    """Zebrafish brightfield renders true-RGB warm translucent 3D larval stereomicroscopy
    optics and reports exact pixel sizes without core monkey-patching."""
    core, sim = setup_zebrafish(n_rbc=30, cardiac_freq=2.5, seed=0)
    try:
        sim.auto_step = False
        # Clean pixel size via world_pixel_size_um=5.0 across objectives
        for obj_idx, expected_um in [(0, 5.0), (1, 2.5), (2, 1.25), (3, 0.625)]:
            core.setState("Objective", obj_idx)
            assert core.getPixelSizeUm() == pytest.approx(expected_um)

        core.setState("Objective", 0)  # 10x
        core.setConfig("Channel", "brightfield")
        core.snapImage()
        bf = core.getImage()

        assert bf.shape == (512, 512, 3), f"Expected RGB brightfield, got {bf.shape}"
        assert bf.dtype == np.uint8
        assert np.isfinite(bf).all()

        # Warm stereomicroscopy ivory background (R > G > B in upper empty medium)
        bg_patch = bf[20:80, 200:360].astype(np.float32)
        bg_rgb = bg_patch.mean(axis=(0, 1))
        assert bg_rgb[0] > bg_rgb[1] > bg_rgb[2], f"Background not warm ivory RGB: {bg_rgb}"
        assert 195.0 <= bg_rgb[0] <= 245.0

        # Warm golden-amber yolk sac interior (camera_offset=[75, 0] -> yolk center ~ x=241, y=324)
        yolk_patch = bf[295:350, 205:275].astype(np.float32)
        yolk_rgb = yolk_patch.mean(axis=(0, 1))
        assert yolk_rgb[0] > yolk_rgb[1] > yolk_rgb[2] + 12.0, (
            f"Yolk sac missing golden-amber warmth: {yolk_rgb}"
        )
        # Lipid droplet + meniscus optical richness (not flat uniform patch)
        assert float(yolk_patch.std()) > 16.0, f"Yolk lacks 3D refractive depth/droplets: std={yolk_patch.std():.2f}"

        # Strong anatomical dynamic range (dark pigmented eye/meniscus vs bright medium)
        assert float(bf.min()) < 35.0
        assert float(bf.max()) > 220.0
    finally:
        _stop_engine()


def test_zebrafish_fluo_channels_heart_beat_and_pharmacology():
    """Clean flk1:GFP vasculature, sequential beating myl7:mCherry heart, and
    reversible Temperature + Tricaine Anesthesia cardiac pharmacology."""
    core, sim = setup_zebrafish(n_rbc=30, cardiac_freq=2.5, seed=42)
    try:
        sim.auto_step = False

        # 1. Verify GFP vasculature and mCherry beating heart channels render brightly
        core.setConfig("Channel", "flk1-GFP")
        core.snapImage()
        gfp = core.getImage()
        assert gfp.shape == (512, 512, 3) and gfp.dtype == np.uint8
        assert float(np.percentile(gfp, 99.5)) > 120.0

        core.setConfig("Channel", "myl7-mCherry")
        core.snapImage()
        mch0 = core.getImage()
        assert mch0.shape == (512, 512, 3) and mch0.dtype == np.uint8
        assert float(np.percentile(mch0, 99.9)) > 110.0

        # 2. Verify sequential two-chamber cardiac oscillation & RBC advancement
        v_radii, a_radii = [], []
        rbc0 = sim._rbc_param.copy()
        for _ in range(12):
            sim.step(dt=0.04)
            vr, _ = sim._ventricle_state()
            ar, _ = sim._atrium_state()
            v_radii.append(vr)
            a_radii.append(ar)
        assert max(v_radii) - min(v_radii) > 2.0, "Ventricle not beating"
        assert max(a_radii) - min(a_radii) > 1.5, "Atrium not beating"
        assert not np.allclose(sim._rbc_param, rbc0), "RBCs not circulating"

        # 3. Temperature Q10 pharmacology (15°C slow -> 28°C baseline -> 37°C fast)
        core.setState("Temperature", 9)  # 28°C
        sim._read_temperature()
        hr_28 = sim.get_heart_rate()
        core.setState("Temperature", 6)  # 15°C
        sim._read_temperature()
        hr_15 = sim.get_heart_rate()
        core.setState("Temperature", 4)  # 37°C
        sim._read_temperature()
        hr_37 = sim.get_heart_rate()
        assert hr_15 < hr_28 * 0.55, f"Expected bradycardia at 15°C: {hr_15} vs {hr_28}"
        assert hr_37 > hr_28 * 1.55, f"Expected tachycardia at 37°C: {hr_37} vs {hr_28}"
        core.setState("Temperature", 9)
        sim._read_temperature()

        # 4. Tricaine Anesthesia bath perfusion & reversible recovery
        core.setState("Anesthesia", 1)  # 0.01% -> 50%
        sim._read_anesthesia()
        hr_01 = sim.get_heart_rate()
        core.setState("Anesthesia", 3)  # 0.04% -> 5%
        sim._read_anesthesia()
        hr_04 = sim.get_heart_rate()
        assert hr_01 == pytest.approx(hr_28 * 0.50, rel=0.05)
        assert hr_04 == pytest.approx(hr_28 * 0.05, rel=0.05)

        # Washout back to None restores 100% baseline heart rate
        core.setState("Anesthesia", 0)
        sim._read_anesthesia()
        assert sim.get_heart_rate() == pytest.approx(hr_28, rel=0.02)
    finally:
        _stop_engine()


def test_zebrafish_backend_info_documentation():
    """BACKEND_INFO documents Temperature and Anesthesia cardiac pharmacology."""
    effects = ZEBRA_INFO["device_effects"]
    assert "Temperature" in effects and "q10" in effects["Temperature"].lower()
    assert "Anesthesia" in effects and "tricaine" in effects["Anesthesia"].lower()
    guide = ZEBRA_INFO["experiment_guide"].lower()
    assert "temperature" in guide and "anesthesia" in guide and "tricaine" in guide


# ── Unified Modular Rig Smoke Test for Both Reworked Backends ────────────────


@pytest.mark.parametrize("backend_name", ["dictyostelium", "zebrafish"])
def test_modular_rig_transmitted_and_epi_for_reworked_backends(backend_name: str):
    """Both reworked backends work cleanly on the unified inverted_widefield rig."""
    import importlib

    mod = importlib.import_module(f"virtual_microscope.backends.{backend_name}")
    sim = mod.create_sim(seed=0)
    rig = MicroscopeRig.from_preset("inverted_widefield")
    try:
        rig.mount(sim, realtime=False)
        bf = rig.snap_channel("Brightfield", exposure=50.0)
        ph = rig.snap_channel("Phase", exposure=50.0)
        dic = rig.snap_channel("DIC", exposure=50.0)
        df = rig.snap_channel("Darkfield", exposure=50.0)
        for im in (bf, ph, dic, df):
            assert im.shape[:2] == (512, 512)
            assert im.dtype == np.uint8
            assert np.isfinite(im).all()
        gfp = rig.snap_channel("GFP", exposure=60.0)
        assert float(gfp.max()) >= 40.0
        rig.unmount()
    finally:
        rig.close()
