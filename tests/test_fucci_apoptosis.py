"""Tests for unified Homeostatic Cell-Cycle & Apoptosis Monolayer (`fucci`).

Verifies:
  1. 250-step homeostatic equilibrium at 37°C (ongoing mitoses continuously
     balanced by multi-step SYTOX-Blue+ apoptotic deaths & extrusions while
     n_alive / n_present stay tightly bounded).
  2. Multi-step apoptotic lifecycle (early FUCCI fade & phase-contrast blebs ->
     late SYTOX-Blue membrane permeabilization -> clean extrusion).
  3. Perfusion='Drug' (staurosporine) cytotoxic apoptosis surge with sharp rise
     in SYTOX-Blue fluorescence & apoptotic fraction.
  4. Perfusion='Drug_B' (CDK4/6 inhibitor) cytostatic G1 arrest without killing.
  5. Perfusion='Wash' recovery (dead corpse clearance & renewed proliferation).
  6. Temperature modulation (cool slows cycle; >= 42°C induces thermal apoptosis).
  7. Reset device restoration.
  8. Strict UniMMCore / FPbase / MicroscopeRig spectral orthogonality & laptop
     performance (<= 65 ms/frame mean at 512x512).
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.fucci import BACKEND_INFO, create_sim, setup_fucci
from virtual_microscope.pipeline.spectral import (
    SampleFluorophore,
    SpectralTransferEngine,
    get_fluorophore_spectrum,
)


def test_homeostatic_250_step_balance_divisions_and_apoptosis():
    """At baseline (37°C, Perfusion=Off), mitoses and SYTOX-Blue+ apoptotic
    deaths continuously balance each other over 250 steps with bounded density."""
    sim = create_sim(n_cells=135, seed=42)
    sim.state_devices["Temperature"] = {"state": "4", "label": "37"}
    sim.state_devices["Perfusion"] = {"state": "0", "label": "Off"}

    # Advance to t = 150 (settled into homeostatic equilibrium)
    n_alive_hist = []
    sytox_pos_hist = []
    for t in range(1, 151):
        sim.step(dt=1.0)
        if t >= 60 and t % 15 == 0:
            st = sim.get_fucci_state()
            n_alive_hist.append(st["n_alive"])
            sytox_pos_hist.append(st["n_sytox_positive"])

    st150 = sim.get_fucci_state()
    assert st150["n_present"] <= sim._fucci_max_cells
    assert sim.n_cells <= sim._fucci_max_cells + 5
    assert st150["total_divisions"] >= 40
    assert st150["total_apoptoses"] >= 25
    assert st150["total_extrusions"] >= 20
    assert max(sytox_pos_hist) >= 3, "Baseline homeostasis must produce visible SYTOX-Blue+ deaths"

    # Continue t = 150 -> 250: ongoing proliferation <-> apoptosis must stay active
    for _ in range(100):
        sim.step(dt=1.0)
    st250 = sim.get_fucci_state()
    d_div = st250["total_divisions"] - st150["total_divisions"]
    d_apo = st250["total_apoptoses"] - st150["total_apoptoses"]
    d_ext = st250["total_extrusions"] - st150["total_extrusions"]

    assert d_div >= 25, f"Expected active mitoses in t=150..250, got {d_div}"
    assert d_apo >= 20, f"Expected balancing apoptosis entries in t=150..250, got {d_apo}"
    assert d_ext >= 20, f"Expected balancing extrusions in t=150..250, got {d_ext}"
    assert st250["n_present"] <= sim._fucci_max_cells
    assert sim.n_cells <= sim._fucci_max_cells + 5
    assert 0.60 * sim._fucci_max_cells <= st250["n_alive"] <= sim._fucci_max_cells

    for phase_name in ("G1", "S", "G2", "M"):
        assert st250["phase_counts"][phase_name] > 0, (
            f"Phase {phase_name} vanished at t=250: {st250['phase_counts']}"
        )


def test_multistep_apoptosis_lifecycle_fucci_fade_and_sytox_uptake():
    """An apoptotic cell smoothly loses FUCCI fluorescence, lights up in
    SYTOX-Blue upon permeabilization, and extrudes cleanly after ~12-20 steps."""
    sim = create_sim(n_cells=60, seed=7)
    sim._fucci_division_on_m = False  # isolate a single cell's apoptosis trajectory

    # Pick a healthy G1 cell near the center with bright mCherry-Cdt1
    dists = np.hypot(sim.cell_centroids[:, 0] - 256.0, sim.cell_centroids[:, 1] - 256.0)
    target = int(np.argmin(dists))
    sim._apo_active[target] = False
    sim._apo_progress[target] = 0.0
    sim._fucci_phase[target] = 0
    sim._fucci_timer[target] = 20.0
    sim._apply_fucci_intensities()
    sim._invalidate_fucci_cache()

    cx, cy = float(sim.cell_centroids[target, 0]), float(sim.cell_centroids[target, 1])

    def _roi_peak(mode_id: int) -> float:
        sim.mode = mode_id
        img = sim.snap_frame(exposure=55.0)
        x0, x1 = max(0, int(round(cx)) - 14), min(512, int(round(cx)) + 15)
        y0, y1 = max(0, int(round(cy)) - 14), min(512, int(round(cy)) + 15)
        return float(img[y0:y1, x0:x1].max())

    cdt1_healthy = float(sim.nucleus_intensity[target])
    sytox_healthy = _roi_peak(sim._sytox_mode_id)
    assert cdt1_healthy > 0.45
    assert sytox_healthy < 20.0, f"Healthy cell should exclude SYTOX-Blue (got {sytox_healthy})"

    # Trigger multi-step apoptosis
    n_trig = sim.induce_apoptosis([target])
    assert n_trig == 1
    assert sim._apo_active[target]

    # Advance to mid/late apoptosis (~9 steps): FUCCI faded, SYTOX-Blue bright!
    for _ in range(9):
        sim.step(dt=1.0)
    assert sim.alive[target] and sim._apo_active[target]
    assert float(sim.nucleus_intensity[target]) < cdt1_healthy * 0.15
    sytox_late = _roi_peak(sim._sytox_mode_id)
    assert sytox_late > 110.0, f"Late-apoptotic cell must glow in SYTOX-Blue (got {sytox_late})"

    # Advance another 14 steps: cell finishes extrusion cleanly
    for _ in range(14):
        sim.step(dt=1.0)
    assert not sim.alive[target], "Apoptotic cell should extrude cleanly after ~12-20 steps"
    assert not sim._apo_active[target]


def test_perfusion_drug_apoptosis_surge_and_wash_recovery():
    """Perfusion='Drug' triggers a sharp SYTOX-Blue+ apoptosis surge;
    Perfusion='Wash' clears dead corpses and recovers proliferation."""
    core, sim = setup_fucci(n_cells=135, seed=11, realtime=False)
    # Confirm fucci.cfg initializes incubator at 37°C
    assert core.getStateLabel("Temperature") == "37"

    # Baseline warm-up
    for _ in range(30):
        sim.step(dt=1.0)
    st_base = sim.get_fucci_state()
    core.setConfig("Channel", "SYTOX-Blue")
    sytox_base = core.snap()
    mean_base = float(sytox_base.mean())
    frac_bright_base = float((sytox_base > 45).mean())

    # Apply cytotoxic drug (Perfusion='Drug', state 4)
    core.setStateLabel("Perfusion", "Drug")
    for _ in range(22):
        sim.step(dt=1.0)
    st_drug = sim.get_fucci_state()
    sytox_drug = core.snap()
    mean_drug = float(sytox_drug.mean())
    frac_bright_drug = float((sytox_drug > 45).mean())

    assert st_drug["drug_mode"] == "cytotoxic"
    assert st_drug["n_sytox_positive"] > st_base["n_sytox_positive"] + 25, (
        f"Expected sharp SYTOX+ surge: base={st_base['n_sytox_positive']}, drug={st_drug['n_sytox_positive']}"
    )
    assert st_drug["viability_fraction"] < st_base["viability_fraction"] - 0.30
    assert mean_drug > mean_base * 1.6
    assert frac_bright_drug > frac_bright_base * 3.0

    # Washout recovery (Perfusion='Wash', state 6)
    div_at_wash = st_drug["total_divisions"]
    alive_at_wash = st_drug["n_alive"]
    core.setStateLabel("Perfusion", "Wash")
    for _ in range(48):
        sim.step(dt=1.0)
    st_wash = sim.get_fucci_state()
    sytox_wash = core.snap()

    assert st_wash["n_sytox_positive"] < st_drug["n_sytox_positive"] * 0.25, (
        f"Wash should clear dead SYTOX+ corpses: {st_wash['n_sytox_positive']} vs {st_drug['n_sytox_positive']}"
    )
    assert float((sytox_wash > 45).mean()) < frac_bright_drug * 0.35
    assert st_wash["total_divisions"] > div_at_wash + 12, "Surviving cells must resume dividing after Wash"
    assert st_wash["n_alive"] > alive_at_wash + 15, (
        f"Live cell population should recover after Wash: {alive_at_wash} -> {st_wash['n_alive']}"
    )


def test_perfusion_drug_b_cytostatic_g1_arrest_without_killing():
    """Perfusion='Drug_B' (CDK4/6 inhibitor) arrests cells in G1 (mCherry-Cdt1+)
    without triggering cytotoxic apoptosis."""
    core, sim = setup_fucci(n_cells=120, seed=5, realtime=False)
    core.setStateLabel("Perfusion", "Drug_B")
    for _ in range(46):
        sim.step(dt=1.0)
    st = sim.get_fucci_state()

    assert st["drug_mode"] == "cytostatic_g1"
    assert st["viability_fraction"] > 0.94, f"Drug_B must be cytostatic, not cytotoxic: {st}"
    assert st["n_apoptotic"] <= 3
    g1_frac = st["phase_counts"]["G1"] / max(1, st["n_alive"])
    assert g1_frac > 0.90, f"Expected >90% G1 arrest under Drug_B, got {g1_frac:.2%}: {st['phase_counts']}"


def test_temperature_slow_cooling_and_thermal_apoptosis_and_reset():
    """Cool temperature slows cycle without killing; 42°C induces thermal
    apoptosis; Reset device restores a fresh homeostatic monolayer."""
    core_cool, sim_cool = setup_fucci(n_cells=100, seed=9, realtime=False)
    core_cool.setStateLabel("Temperature", "20")
    for _ in range(25):
        sim_cool.step(dt=1.0)
    st_cool = sim_cool.get_fucci_state()

    core_opt, sim_opt = setup_fucci(n_cells=100, seed=9, realtime=False)
    core_opt.setStateLabel("Temperature", "37")
    for _ in range(25):
        sim_opt.step(dt=1.0)
    st_opt = sim_opt.get_fucci_state()

    assert st_cool["total_divisions"] < st_opt["total_divisions"], (
        f"20°C should cycle slower than 37°C: {st_cool['total_divisions']} vs {st_opt['total_divisions']}"
    )
    assert st_cool["viability_fraction"] > 0.90

    # Heat shock >= 42°C induces thermal apoptosis
    core_opt.setStateLabel("Temperature", "42")
    for _ in range(25):
        sim_opt.step(dt=1.0)
    st_heat = sim_opt.get_fucci_state()
    assert st_heat["drug_mode"] == "thermal"
    assert st_heat["n_sytox_positive"] >= 20, f"Expected thermal apoptosis surge at 42°C: {st_heat}"
    assert st_heat["viability_fraction"] < 0.78

    # Reset restores fresh baseline monolayer cleanly and returns Reset to Idle (0)
    core_opt.setStateLabel("Temperature", "37")
    core_opt.setState("Reset", 1)
    assert core_opt.getState("Reset") == 0
    st_reset = sim_opt.get_fucci_state()
    assert st_reset["total_divisions"] == 0
    assert st_reset["total_extrusions"] == 0
    assert st_reset["viability_fraction"] > 0.90
    assert st_reset["n_present"] == 100


def test_unimmcore_fpbase_spectral_orthogonality_and_latency():
    """Verify all 5 cfg channels, FPbase spectral orthogonality of SYTOX-Blue
    vs FUCCI2/H2B, modular MicroscopeRig mounting, and <= 65 ms/frame latency."""
    core, sim = setup_fucci(n_cells=135, seed=42, realtime=False)

    expected_channels = {
        "phase-contrast",
        "mCherry-Cdt1",
        "mVenus-Geminin",
        "H2B-miRFP670",
        "SYTOX-Blue",
    }
    assert set(core.getAvailableConfigs("Channel")) == expected_channels
    assert set(BACKEND_INFO["channels"]) == expected_channels

    # Verify SYTOX-Blue preset hardware configuration & non-empty baseline signal
    core.setConfig("Channel", "SYTOX-Blue")
    assert core.getProperty("LED", "Label") == "UV"
    assert core.getProperty("Filter Wheel", "Label") == "SCFP2(434/474)"
    sytox_img = core.snap()
    assert sytox_img.shape == (512, 512) and sytox_img.dtype == np.uint8
    assert float(sytox_img.max()) > 90.0

    # Verify FPbase SampleFluorophore validity & spectral orthogonality
    fluors = sim.get_sample_fluorophores()
    keys = {sf.key for sf in fluors}
    assert {"cdt1", "geminin", "h2b", "sytox"}.issubset(keys)
    for sf in fluors:
        assert isinstance(sf, SampleFluorophore)
        assert get_fluorophore_spectrum(sf.fluorophore) is not None

    eng = SpectralTransferEngine()
    sytox_sf = next(sf for sf in fluors if sf.key == "sytox")
    assert eng.compute_pair_transfer("UV", "SCFP2(434/474)", sytox_sf.fluorophore) > 0.20
    for other_led, other_flt in [
        ("ORANGE", "mCherry(587/610)"),
        ("CYAN", "mVenus(515/527)"),
        ("RED", "miRFP670(642/670)"),
    ]:
        assert eng.compute_pair_transfer(other_led, other_flt, sytox_sf.fluorophore) < 1e-4

    # Modular MicroscopeRig spectral mixing smoke check
    rig = MicroscopeRig.from_preset("inverted_widefield")
    try:
        rig.mount(sim, realtime=False)
        dapi_like = rig.snap_channel("DAPI", exposure=60.0)
        assert dapi_like.shape == (512, 512) and dapi_like.dtype == np.uint8
        assert float(dapi_like.max()) > 50.0
        rig.unmount()
    finally:
        rig.close()

    # Laptop performance check: mean <= 65 ms/frame across all 5 channels at 512x512
    for _ in range(10):
        sim.step(dt=1.0)
    # Warm up FFT tile cache once
    sim.mode = sim._cdt1_mode_id
    _ = sim.snap_frame(exposure=50.0)

    mode_ids = [0, sim._cdt1_mode_id, sim._geminin_mode_id, sim._h2b_mode_id, sim._sytox_mode_id]
    times_ms = []
    for _ in range(4):
        sim.step(dt=1.0)
        for mid in mode_ids:
            sim.mode = mid
            t0 = time.perf_counter()
            frame = sim.snap_frame(exposure=50.0)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            assert frame.shape == (512, 512) and frame.dtype == np.uint8
    mean_ms = float(np.mean(times_ms))
    assert mean_ms <= 65.0, f"Mean 5-channel frame latency {mean_ms:.1f} ms exceeded 65 ms budget"
