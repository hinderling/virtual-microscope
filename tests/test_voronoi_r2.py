"""Round 2 structural rework tests for wound_healing SLM ablation & 4 Voronoi backends."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np
import pytest


# ── 1. wound_healing: SLM laser ablation + repeatable closed-loop healing ────


def test_wound_healing_slm_laser_ablation_and_repeatable_healing():
    """Projecting arbitrary SLM masks cleanly laser-ablates cells, heals smoothly,
    and works repeatedly in a single continuous run via UniMMCore SLM API."""
    from virtual_microscope.backends.wound_healing import (
        BACKEND_INFO,
        setup_wound_healing,
    )

    assert "SLM" in BACKEND_INFO["extra_devices"]
    assert "ablat" in BACKEND_INFO["device_effects"]["SLM"].lower()
    assert "setslmimage" in BACKEND_INFO["experiment_guide"].lower()

    # Start confluent (wound_width=0 / confluent=True)
    core, sim = setup_wound_healing(
        n_cells=180, seed=17, confluent=True, migration_speed=3.6, realtime=False
    )
    assert sim.wound_region is None
    assert sim.get_wound_area() == 0.0
    n_start = int(sim.alive[: sim.n_cells].sum())
    assert n_start == 180

    # 1st SLM laser ablation: circular micro-wound at (190, 260)
    mask1 = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(mask1, (190, 260), 54, 255, -1)
    core.setSLMImage("SLM", mask1)
    core.displaySLMImage("SLM")

    # Idempotent at same timestamp: single ablation event, cells killed, gap opened
    assert len(sim.get_ablation_history()) == 1
    assert sim.wound_region is not None
    assert sim.wound_region[0] == "mask"
    area1 = sim.get_wound_area()
    assert area1 > 2000.0
    assert int(sim.alive[: sim.n_cells].sum()) < n_start

    # Snapping frames while stepping must NOT re-ablate migrating cells
    core.setConfig("Channel", "phase-contrast")
    frame_open = core.snap()
    assert frame_open.shape == (512, 512) and frame_open.dtype == np.uint8

    closed_1 = False
    for k in range(150):
        sim.step(dt=1.0)
        if k in (10, 30):
            _ = core.snap()  # ensure stale bridge SLM mask never kills advancing cells
        if sim.wound_region is None:
            closed_1 = True
            break
    assert closed_1, f"1st SLM micro-wound failed to close (area={sim.get_wound_area():.1f})"
    assert sim.get_wound_area() == 0.0

    # 2nd SLM laser ablation in the SAME continuous run: L-shaped cut at (330, 230)
    mask2 = np.zeros((512, 512), dtype=np.uint8)
    mask2[170:280, 295:355] = 255
    mask2[230:280, 295:405] = 255
    core.setSLMImage("SLM", mask2)
    core.displaySLMImage("SLM")

    assert len(sim.get_ablation_history()) == 2
    assert sim.wound_region is not None
    area2 = sim.get_wound_area()
    assert area2 > 2000.0

    closed_2 = False
    for _ in range(170):
        sim.step(dt=1.0)
        if sim.wound_region is None:
            closed_2 = True
            break
    assert closed_2, f"2nd SLM micro-wound failed to close (area={sim.get_wound_area():.1f})"
    assert sim.get_wound_area() == 0.0


def test_wound_healing_direct_apply_slm_mask_and_scratch_mode():
    """Direct sim.apply_slm_mask() and initial scratch-wound mode both work cleanly."""
    from virtual_microscope.backends.wound_healing import create_sim

    # Default initial scratch mode
    sim_s = create_sim(n_cells=160, seed=5, wound_width=120)
    assert sim_s.wound_region is not None
    assert sim_s.wound_region[0] == "rectangle"
    assert sim_s.get_wound_area() > 5000.0

    # Direct apply_slm_mask on confluent monolayer
    sim_c = create_sim(n_cells=160, seed=5, wound_width=0)
    assert sim_c.wound_region is None
    m = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(m, (256, 256), 50, 255, -1)
    res = sim_c.apply_slm_mask(m)
    assert res["n_killed"] > 0
    assert sim_c.get_wound_area() > 1500.0


# ── 2. viability: dense 20x monolayer + toxicity perfusion ──────────────────


def test_viability_dense_monolayer_and_cytotoxic_perfusion():
    """Viability defaults to a dense 20x monolayer with crisp Calcein/PI separation
    and responds smoothly to cytotoxic drug perfusion."""
    from virtual_microscope.backends.viability import BACKEND_INFO, setup_viability

    assert "Perfusion" in BACKEND_INFO["device_effects"]
    core, sim = setup_viability(seed=11, realtime=False)
    assert sim.n_cells >= 160, f"Expected dense 20x monolayer (>=160 cells), got {sim.n_cells}"

    st0 = sim.get_viability_state()
    assert 0.80 <= st0["live_fraction"] <= 0.95
    assert st0["n_dead"] > 0 and st0["n_alive"] > 120

    core.setConfig("Channel", "calcein-channel")
    cal0 = core.snap()
    core.setConfig("Channel", "pi-channel")
    pi0 = core.snap()
    assert cal0.shape == (512, 512) and pi0.shape == (512, 512)
    assert float(np.percentile(cal0, 95)) > 110.0
    assert float(pi0.max()) > 130.0

    # Cytotoxic drug perfusion (Perfusion=4 -> Drug) kills cells progressively
    core.setState("Perfusion", 4)
    for _ in range(20):
        sim.step(dt=1.0)
    st1 = sim.get_viability_state()
    assert st1["live_fraction"] < st0["live_fraction"] - 0.15


# ── 3. fucci: dense confluent monolayer + true homeostatic steady state ─────


def test_fucci_dense_homeostatic_steady_state_past_t200():
    """FUCCI maintains a dense asynchronous monolayer with continuous active
    divisions at t=200..300 instead of freezing dead at max_cells."""
    from virtual_microscope.backends.fucci import BACKEND_INFO, create_sim

    assert "homeosta" in BACKEND_INFO["description"].lower() or "homeosta" in BACKEND_INFO["experiment_guide"].lower()
    sim = create_sim(seed=42)
    assert sim.n_cells >= 120

    # Advance well past initial growth into homeostatic steady state (t = 200)
    for _ in range(200):
        sim.step(dt=1.0)
    st200 = sim.get_fucci_state()
    assert st200["n_alive"] <= sim._fucci_max_cells
    assert sim.n_cells <= sim._fucci_max_cells + 5
    assert st200["total_extrusions"] > 0

    # Advance t = 200 -> 300: divisions must keep happening continuously!
    for _ in range(100):
        sim.step(dt=1.0)
    st300 = sim.get_fucci_state()
    new_divisions = st300["total_divisions"] - st200["total_divisions"]
    new_extrusions = st300["total_extrusions"] - st200["total_extrusions"]
    assert new_divisions >= 25, f"Expected active divisions at t=200..300, got {new_divisions}"
    assert new_extrusions >= 20, f"Expected balancing extrusions at t=200..300, got {new_extrusions}"
    assert st300["n_alive"] <= sim._fucci_max_cells
    assert sim.n_cells <= sim._fucci_max_cells + 5
    # Asynchronous steady state: all 4 cell-cycle phases remain populated
    for phase_name in ("G1", "S", "G2", "M"):
        assert st300["phase_counts"][phase_name] > 0, (
            f"Phase {phase_name} vanished at t=300: {st300['phase_counts']}"
        )


# ── 4. fish: crisp 60x high-NA epifluorescence ──────────────────────────────


def test_fish_high_na_cytoplasm_nuclei_and_crisp_puncta():
    """FISH renders crisp high-NA DAPI nuclei, faint cytoplasmic silhouettes,
    and sharp 3D Z-focus-sensitive red/orange & green puncta."""
    from virtual_microscope.backends.fish import setup_fish

    core, sim = setup_fish(seed=7, realtime=False)
    gt = sim.get_fish_copy_numbers()
    assert gt["enabled"] and gt["n_cells"] == 40
    assert sum(len(s) for s in sim._fish_mrna_red) > 500
    assert sum(len(s) for s in sim._fish_mrna_green) > 500

    core.setState("Objective", 2)  # 40x high-NA view
    core.setConfig("Channel", "DAPI")
    dapi = core.snap()
    assert float(dapi.max()) > 160.0

    # In-focus FISH spots should be sharper (higher peak contrast) than defocused (+4 um)
    core.setConfig("Channel", "fish-channel")
    sim.focal_plane = float(sim.tissue_z)
    in_focus = core.snap().astype(np.float32)
    sim.focal_plane = float(sim.tissue_z + 4.5)
    defocused = core.snap().astype(np.float32)
    assert float(np.percentile(in_focus, 99.9)) > float(np.percentile(defocused, 99.9)) * 1.15


# ── 5. stress_granule: crisp 60x G3BP1 + guaranteed reversible recovery ─────


@pytest.mark.parametrize("trigger_mode", ["heat_shock", "arsenite_perfusion"])
def test_stress_granule_guaranteed_reversible_repeatable_cycles(trigger_mode: str):
    """Both heat shock (>=42 C -> 37 C) and arsenite perfusion (Drug -> Off)
    induce strong stress granule assembly and smoothly dissolve ALL granules
    back to 0 foci (diffuse G3BP1 baseline), repeatable across 2 full cycles."""
    from virtual_microscope.backends.stress_granule import (
        BACKEND_INFO,
        setup_stress_granule,
    )

    assert "42" in BACKEND_INFO["device_effects"]["Temperature"]
    assert "37" in BACKEND_INFO["device_effects"]["Temperature"]

    core, sim = setup_stress_granule(seed=13, realtime=False)
    assert sim.get_stress_granule_state()["total_foci"] == 0

    for cycle in range(2):
        if trigger_mode == "heat_shock":
            core.setStateLabel("Temperature", "42")
        else:
            core.setState("Perfusion", 4)  # Drug (arsenite)

        for _ in range(25):
            sim.step(dt=1.0)
        st_stressed = sim.get_stress_granule_state()
        assert st_stressed["stress_active"] is True
        assert st_stressed["total_foci"] > 100, (
            f"{trigger_mode} cycle {cycle + 1}: expected >100 foci, got {st_stressed['total_foci']}"
        )

        # Remove stress -> guaranteed complete smooth dissolution to 0 foci
        if trigger_mode == "heat_shock":
            core.setStateLabel("Temperature", "37")
        else:
            core.setState("Perfusion", 0)  # Off / washout

        for _ in range(32):
            sim.step(dt=1.0)
        st_rec = sim.get_stress_granule_state()
        assert st_rec["stress_active"] is False
        assert st_rec["total_foci"] == 0, (
            f"{trigger_mode} cycle {cycle + 1}: failed to dissolve to 0 foci (left={st_rec['total_foci']})"
        )


# ── 6. Showcase smoke tests for all 5 reworked backends ─────────────────────


@pytest.mark.parametrize(
    "backend",
    ["wound_healing", "viability", "fucci", "fish", "stress_granule"],
)
def test_reworked_showcases_return_four_512_rgb_panels(backend: str):
    import importlib

    mod = importlib.import_module(f"virtual_microscope.backends.{backend}.showcase")
    panels = mod.create_showcase_images(seed=0)
    assert len(panels) == 4
    for p in panels:
        assert p.shape == (512, 512, 3)
        assert p.dtype == np.uint8
        assert float(p.max()) > 50.0
