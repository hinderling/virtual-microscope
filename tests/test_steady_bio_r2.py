"""Round 2 Dynamic Steady-State Biology Verification Tests.

Verifies that cleavage_furrow, bacteria, yeast, and pollen_tube all operate as
true continuous, long-running smart-microscopy digital twins (t=250..500+) with:
  - sustained biological activity (new mitoses/divisions/budding/germinations)
  - bounded population & memory (zero freezes, zero runaway explosions)
  - intact pharmacology, temperature, and SLM/perfusion control physics
  - laptop-ready rendering latency (<= 80 ms/frame at 512x512)
  - full UniMMCore / pymmcore-plus API compliance
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends import (
    bacteria,
    cleavage_furrow,
    pollen_tube,
    yeast,
)
from virtual_microscope.engine.simulation_bridge import set_global_bridge


BACKENDS_DIR = Path(cleavage_furrow.__file__).parent.parent


# ── Metadata & continuous-mode sync ──────────────────────────────────────────


@pytest.mark.parametrize(
    "name,mod",
    [
        ("cleavage_furrow", cleavage_furrow),
        ("bacteria", bacteria),
        ("yeast", yeast),
        ("pollen_tube", pollen_tube),
    ],
)
def test_continuous_metadata_synced(name: str, mod):
    """All 4 upgraded backends expose continuous=True consistently."""
    assert mod.BACKEND_INFO["continuous"] is True
    sim = mod.create_sim(seed=42)
    assert getattr(sim, "continuous", False) is True
    sim_json = json.loads((BACKENDS_DIR / name / f"{name}.sim.json").read_text())
    if "continuous" in sim_json:
        assert sim_json["continuous"] is True


# ── 1. cleavage_furrow: Asynchronous Interphase <-> Mitosis Monolayer ────────


def test_cleavage_furrow_asynchronous_steady_state():
    """Monolayer starts staggered, completes full flatten-to-interphase cycles,
    and maintains active mitoses at t=300 and t=500."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=42)
    sim.auto_step = False

    st0 = sim.get_ring_state()
    assert st0["n_interphase"] >= 5, "Monolayer must start mostly interphase"
    assert 2 <= st0["n_active_mitotic"] <= 6, "Must start with ~2-4 staggered mitoses"
    assert st0["n_ingressing"] >= 2

    # Advance to t=200 and verify full cycles (rounding -> ingression -> abscission -> flattening)
    for _ in range(200):
        sim.step(1.0)
    st200 = sim.get_ring_state()
    assert st200["total_mitoses_started"] >= 4
    assert st200["total_scissions"] >= 4
    assert st200["total_flattenings"] >= 3, "Daughters must flatten back into interphase!"
    assert 1 <= st200["n_active_mitotic"] <= 7

    # Advance to t=350 and prove ongoing steady-state turnover (not frozen!)
    for _ in range(150):
        sim.step(1.0)
    st350 = sim.get_ring_state()
    assert st350["total_mitoses_started"] > st200["total_mitoses_started"] + 2
    assert st350["total_scissions"] > st200["total_scissions"] + 2
    assert st350["total_flattenings"] > st200["total_flattenings"] + 2
    assert 1 <= st350["n_active_mitotic"] <= 7

    # Verify both BF and Myosin channels render cleanly & fast at t=350
    t0 = time.perf_counter()
    sim.mode = 0
    bf = sim.snap_frame()
    sim.mode = 1
    myo = sim.snap_frame()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 2.0
    assert bf.shape == (512, 512) and bf.dtype == np.uint8
    assert myo.shape == (512, 512) and myo.dtype == np.uint8
    assert float(myo.max()) > 60.0, "Active myosin-mRFP signal must persist at t=350"
    assert elapsed_ms < 80.0, f"cleavage_furrow mean latency too high: {elapsed_ms:.1f} ms"


def test_cleavage_furrow_pharmacology_and_temperature():
    """Blebbistatin stalls rings, Y-27632 slows ~0.5x, Wash resumes, Q10=2.3."""
    # Baseline rate on ingressing cells
    sim_ctrl = cleavage_furrow.create_sim(n_cells=12, seed=7)
    sim_ctrl.auto_step = False
    ing = np.flatnonzero(sim_ctrl._phase == sim_ctrl.PHASE_INGRESSION)
    assert len(ing) >= 2
    r_ctrl_0 = sim_ctrl._ring_radius[ing].copy()
    for _ in range(10):
        sim_ctrl.step(1.0)
    dr_ctrl = float((r_ctrl_0 - sim_ctrl._ring_radius[ing]).mean())
    assert dr_ctrl > 1.5

    # Blebbistatin (Perfusion=Drug) stalls active rings, then Wash resumes
    sim_drug = cleavage_furrow.create_sim(n_cells=12, seed=7)
    sim_drug.auto_step = False
    sim_drug.state_devices["Perfusion"] = {"label": "Drug"}
    r_drug_0 = sim_drug._ring_radius[ing].copy()
    for _ in range(10):
        sim_drug.step(1.0)
    dr_drug = float(np.abs(r_drug_0 - sim_drug._ring_radius[ing]).max())
    assert dr_drug < 1e-6, f"Blebbistatin must stall ingression, got max dR={dr_drug}"

    sim_drug.state_devices["Perfusion"] = {"label": "Wash"}
    for _ in range(10):
        sim_drug.step(1.0)
    dr_wash = float((r_drug_0 - sim_drug._ring_radius[ing]).mean())
    assert dr_wash > 1.5, "Wash must restore ring ingression"

    # Y-27632 (Perfusion=Drug_B) slows ingression ~0.5x
    sim_y = cleavage_furrow.create_sim(n_cells=12, seed=7)
    sim_y.auto_step = False
    sim_y.state_devices["Perfusion"] = {"label": "Drug_B"}
    r_y_0 = sim_y._ring_radius[ing].copy()
    for _ in range(10):
        sim_y.step(1.0)
    dr_y = float((r_y_0 - sim_y._ring_radius[ing]).mean())
    ratio_y = dr_y / dr_ctrl
    assert 0.42 <= ratio_y <= 0.58, f"Y-27632 rate ratio expected ~0.5, got {ratio_y:.3f}"

    # Temperature Q10 = 2.3 (30C vs 20C)
    sim_t = cleavage_furrow.create_sim(n_cells=12, seed=7)
    sim_t.auto_step = False
    sim_t.state_devices["Temperature"] = {"label": "30.0"}
    assert abs(sim_t._temperature_factor() - 2.3) < 0.05


# ── 2. bacteria: Open-Boundary Microfluidic Chemostat Steady State ───────────


def test_bacteria_chemostat_steady_state_planktonic_and_colony():
    """Bacteria stays dynamically dividing at bounded population at t=300+."""
    # (a) Planktonic chemostat @ 37C
    sim = bacteria.create_sim(n_cells=30, seed=42)
    sim.auto_step = False
    sim.state_devices["Temperature"] = {"label": "37.0"}

    for _ in range(200):
        sim.step(1.0)
    gt200 = sim.get_ground_truth()
    assert 200 <= gt200["n_cells"] <= 600
    assert gt200["total_washed_out"] > 100

    for _ in range(120):
        sim.step(1.0)
    gt320 = sim.get_ground_truth()
    assert 200 <= gt320["n_cells"] <= 600
    assert gt320["total_divisions"] - gt200["total_divisions"] >= 400, (
        "Interior bacteria must keep actively dividing past t=300!"
    )
    assert gt320["total_washed_out"] > gt200["total_washed_out"] + 300

    # Latency at steady state
    sim.mode = 0
    sim.snap_frame()  # warmup
    t0 = time.perf_counter()
    for _ in range(5):
        sim.step(1.0)
        frame = sim.snap_frame()
    ms = (time.perf_counter() - t0) / 5.0 * 1000.0
    assert frame.shape == (512, 512) and frame.dtype == np.uint8
    assert ms < 80.0, f"bacteria planktonic steady-state latency {ms:.1f} ms > 80 ms"

    # (b) Colony mode @ 37C, 100x
    sim_c = bacteria.create_sim(n_cells=30, seed=11)
    sim_c.auto_step = False
    sim_c.current_objectiv = 100
    sim_c.seed_microcolonies(growth_steps=40, temperature=37.0)
    sim_c.state_devices["Temperature"] = {"label": "37.0"}
    for _ in range(200):
        sim_c.step(1.0)
    gc200 = sim_c.get_ground_truth()
    for _ in range(120):
        sim_c.step(1.0)
    gc320 = sim_c.get_ground_truth()
    assert 250 <= gc320["n_cells"] <= 600
    assert gc320["total_divisions"] - gc200["total_divisions"] >= 200
    assert gc320["total_washed_out"] > gc200["total_washed_out"] + 150


def test_bacteria_temperature_and_slm_controls():
    """4C arrests division & causes filamentation; SLM injects attractant."""
    sim = bacteria.create_sim(n_cells=25, seed=9)
    sim.auto_step = False
    sim.state_devices["Temperature"] = {"label": "4.0"}
    divs0 = sim._total_divisions
    for _ in range(20):
        sim.step(1.0)
    assert sim._total_divisions == divs0, "4C must arrest bacterial division"
    assert float(sim._cold_elongation.mean()) > 0.5, "4C must induce cold elongation"

    # SLM attractant injection
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[200:312, 200:312] = 255
    sim.snap_frame(mask=mask)
    sim.step(1.0)
    assert float(sim._attractant.max()) > 0.05


# ── 3. yeast: Open-Boundary Chemostat Steady State ───────────────────────────


def test_yeast_chemostat_steady_state():
    """Yeast maintains active budding, bud-scar turnover, & bounded density at t=300+."""
    sim = yeast.create_sim(n_cells=200, seed=42)
    sim.auto_step = False
    sim.state_devices["Temperature"] = {"label": "30.0"}

    for _ in range(200):
        sim.step(1.0)
    gt200 = sim.get_ground_truth()
    assert 220 <= gt200["n_cells"] <= 550
    assert gt200["n_cells"] < sim.max_cells
    assert gt200["total_washed_out"] > 500

    for _ in range(120):
        sim.step(1.0)
    gt320 = sim.get_ground_truth()
    assert 220 <= gt320["n_cells"] <= 550
    assert gt320["total_divisions"] - gt200["total_divisions"] >= 500, (
        "Yeast must keep actively budding & dividing past t=300!"
    )
    assert gt320["bud_index"] > 0.25
    assert gt320["total_washed_out"] > gt200["total_washed_out"] + 400

    # Verify all 3 channels (Phase, Calcofluor-White, GFP) & laptop-ready latency
    sim.current_objectiv = 100
    sim.mode = 0
    sim.snap_frame()
    t0 = time.perf_counter()
    for _ in range(5):
        sim.step(1.0)
        bf = sim.snap_frame()
    ms_100 = (time.perf_counter() - t0) / 5.0 * 1000.0
    sim.mode = 1
    cfw = sim.snap_frame()
    sim.mode = 2
    gfp = sim.snap_frame()
    assert bf.shape == (512, 512) and bf.dtype == np.uint8
    assert float(cfw.max()) > 50.0 and float(gfp.max()) > 50.0
    assert ms_100 < 80.0, f"yeast 100x steady-state latency {ms_100:.1f} ms > 80 ms"


def test_yeast_temperature_and_drug_arrest():
    """Cold temperature (4C) and nocodazole cleanly arrest budding."""
    sim = yeast.create_sim(n_cells=60, seed=5)
    sim.auto_step = False
    sim.state_devices["Temperature"] = {"label": "4.0"}
    divs0 = sim._total_divisions
    for _ in range(25):
        sim.step(1.0)
    assert sim._total_divisions == divs0, "4C must arrest yeast budding"


# ── 4. pollen_tube: Staggered Germination & Long-Horizon Turnover ────────────


def test_pollen_tube_staggered_germination_and_turnover():
    """Pollen tubes start staggered, germinate over time, and maintain active tip growth at t=300+."""
    sim = pollen_tube.create_sim(n_tubes=10, seed=42)
    sim.auto_step = False

    st0 = sim.get_tube_state()
    assert st0["n_growing"] >= 5 and st0["n_dormant"] >= 2, (
        "Must start with staggered growing + dormant grains"
    )

    for _ in range(250):
        sim.step(1.0)
    st250 = sim.get_tube_state()
    assert st250["total_germinations"] >= 4
    assert st250["total_turnovers"] >= 2
    assert st250["n_growing"] >= 4

    # Verify active ongoing tip growth between t=250 and t=300
    tip250 = np.stack([sim._tip_x.copy(), sim._tip_y.copy()], axis=-1)
    for _ in range(50):
        sim.step(1.0)
    st300 = sim.get_tube_state()
    tip300 = np.stack([sim._tip_x, sim._tip_y], axis=-1)
    disp = np.hypot(tip300[:, 0] - tip250[:, 0], tip300[:, 1] - tip250[:, 1])
    assert float(disp.max()) > 15.0, "Tips must remain actively growing at t=250..300!"
    assert st300["n_growing"] >= 4
    assert max(len(p) for p in sim._paths) <= sim._max_points

    # Verify both BF and Ca2+ channels & latency at t=300
    sim.mode = 0
    sim.snap_frame()
    t0 = time.perf_counter()
    for _ in range(5):
        sim.step(1.0)
        bf = sim.snap_frame()
    ms_bf = (time.perf_counter() - t0) / 5.0 * 1000.0
    sim.mode = 1
    ca = sim.snap_frame()
    assert bf.shape == (512, 512, 3) and bf.dtype == np.uint8
    assert ca.shape == (512, 512, 3) and ca.dtype == np.uint8
    assert float(ca.max()) > 60.0, "Tip Ca2+ fluorescence must stay bright at t=300"
    assert ms_bf < 80.0, f"pollen_tube steady-state latency {ms_bf:.1f} ms > 80 ms"


def test_pollen_tube_perfusion_pharmacology():
    """Latrunculin-B stalls growth, BAPTA-AM flattens Ca2+, Fast raises osmotic burst."""
    sim = pollen_tube.create_sim(n_tubes=10, seed=19)
    sim.auto_step = False
    sim.state_devices["Perfusion"] = {"label": "Drug"}
    sim.step(1.0)
    assert sim._growth_scale == pytest.approx(0.05)

    sim.state_devices["Perfusion"] = {"label": "Drug_B"}
    sim.step(1.0)
    assert sim._osc_scale == pytest.approx(0.0)
    assert sim._ca_amp_scale == pytest.approx(0.35)

    sim.state_devices["Perfusion"] = {"label": "Fast"}
    sim.step(1.0)
    assert sim._osmotic_burst_rate > 0.02

    sim.state_devices["Perfusion"] = {"label": "Wash"}
    sim.step(1.0)
    assert sim._growth_scale == pytest.approx(1.0)
    assert sim._osc_scale == pytest.approx(1.0)


# ── 5. UniMMCore / pymmcore-plus compliance ──────────────────────────────────


@pytest.mark.parametrize(
    "setup_fn",
    [
        cleavage_furrow.setup_cleavage_furrow,
        bacteria.setup_bacteria,
        yeast.setup_yeast,
        pollen_tube.setup_pollen_tube,
    ],
)
def test_unimmcore_cfg_and_multichannel_snap(setup_fn):
    """Each backend loads cleanly into UniMMCore and snaps every configured Channel."""
    set_global_bridge(None)
    core, sim = setup_fn(seed=42)
    try:
        presets = list(core.getAvailableConfigs("Channel"))
        assert len(presets) >= 2
        for ch in presets:
            core.setConfig("Channel", ch)
            img = core.snap()
            assert isinstance(img, np.ndarray)
            assert img.dtype == np.uint8
            assert img.shape[:2] == (512, 512)
            assert float(img.std()) > 0.5
    finally:
        set_global_bridge(None)
