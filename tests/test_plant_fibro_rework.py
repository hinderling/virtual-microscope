"""Focused verification tests for Round 2 structural reworks:
  - plant_cell: living green Elodea leaf cells, continuous chloroplast cyclosis,
    chlorophyll autofluorescence, and reversible Perfusion osmotic plasmolysis
  - fibroblast: 40x Nomarski DIC optical synthesis, sculpted migrating spindles,
    live crawling with substrate-pinned F-actin (zero gliding), and Perfusion control
"""

from __future__ import annotations

import math
import os
import time

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

import virtual_microscope.engine.simulation_bridge as bridge_mod
from virtual_microscope.backends.fibroblast import (
    BACKEND_INFO as FIBRO_INFO,
    setup_fibroblast,
)
from virtual_microscope.backends.plant_cell import (
    BACKEND_INFO as PLANT_INFO,
    create_sim as create_plant_sim,
    setup_plant_cell,
)


def _stop_engine() -> None:
    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None and getattr(bridge, "_engine", None) is not None:
        bridge._engine.stop()


# ── plant_cell: Living Green Elodea Rework ───────────────────────────────────


class TestPlantCellElodeaRework:
    def test_cfg_channels_and_metadata(self):
        core, sim = setup_plant_cell(seed=7)
        _stop_engine()
        try:
            assert sim.staining == "elodea"
            channels = set(core.getAvailableConfigs("Channel"))
            assert channels == {"brightfield", "DAPI", "Calcofluor-White", "chlorophyll"}
            assert set(PLANT_INFO["channels"]) == channels
            assert "Perfusion" in PLANT_INFO["extra_devices"]
            assert "Perfusion" in PLANT_INFO["device_effects"]
            assert "Perfusion" in core.getLoadedDevices()
        finally:
            core.unloadAllDevices()

    def test_living_green_elodea_brightfield_and_chlorophyll_cyclosis(self):
        core, sim = setup_plant_cell(seed=3)
        _stop_engine()
        try:
            sim.auto_step = False
            # 1. Brightfield living green Elodea appearance (internal BGR)
            core.setConfig("Channel", "brightfield")
            bf0 = core.snap()
            assert bf0.shape == (512, 512, 3)
            assert bf0.dtype == np.uint8
            b, g, r = bf0[..., 0].astype(np.float32), bf0[..., 1].astype(np.float32), bf0[..., 2].astype(np.float32)
            # Living green chloroplasts have strong green dominance over blue (G - B > 35)
            green_px = (g - b > 35.0) & (g > r + 10.0)
            green_frac = float(green_px.mean())
            assert green_frac > 0.14, f"Expected lush green chloroplasts (>14% px), got {green_frac:.3f}"
            # Clear pale vacuoles remain luminous
            assert float(np.percentile(g, 80)) > 175.0

            # 2. Chlorophyll red autofluorescence channel
            core.setConfig("Channel", "chlorophyll")
            chl0 = core.snap()
            chl0_rep = core.snap()
            noise_mad = float(np.mean(np.abs(chl0.astype(np.float32) - chl0_rep.astype(np.float32))))
            assert float(chl0.max()) > 160.0

            # 3. Continuous cyclosis visibly moves chloroplasts across time
            for _ in range(8):
                sim.step(dt=1.0)
            chl1 = core.snap()
            move_mad = float(np.mean(np.abs(chl1.astype(np.float32) - chl0.astype(np.float32))))
            assert move_mad > noise_mad + 6.0, (
                f"Chloroplasts did not visibly stream in cyclosis (move_mad={move_mad:.2f}, noise={noise_mad:.2f})"
            )

            core.setConfig("Channel", "brightfield")
            bf1 = core.snap()
            bf_mad = float(np.mean(np.abs(bf1.astype(np.float32) - bf0.astype(np.float32))))
            assert bf_mad > 4.0, f"Brightfield chloroplasts did not visibly stream (bf_mad={bf_mad:.2f})"
            assert sim.get_ground_truth()["n_chloroplasts_visible"] >= 100
        finally:
            core.unloadAllDevices()

    def test_perfusion_reversible_osmotic_plasmolysis_and_fix(self):
        core, sim = setup_plant_cell(seed=5)
        _stop_engine()
        try:
            sim.auto_step = False
            core.setConfig("Channel", "brightfield")
            bf_turgid = core.snap()

            # Trigger hypertonic plasmolysis via Perfusion='Drug'
            core.setStateLabel("Perfusion", "Drug")
            for _ in range(24):
                sim.step(dt=1.0)
            gt_plasm = sim.get_ground_truth()
            assert gt_plasm["plasmolysis_level"] >= 0.80, f"Expected plasmolysis >= 0.80, got {gt_plasm}"
            bf_plasm = core.snap()
            plasm_diff = float(np.mean(np.abs(bf_plasm.astype(np.float32) - bf_turgid.astype(np.float32))))
            assert plasm_diff > 10.0, f"Plasmolysis produced too little visual change ({plasm_diff:.2f})"

            # Reversible deplasmolysis via Perfusion='Wash'
            core.setStateLabel("Perfusion", "Wash")
            for _ in range(28):
                sim.step(dt=1.0)
            gt_rec = sim.get_ground_truth()
            assert gt_rec["plasmolysis_level"] <= 0.02, f"Expected full deplasmolysis recovery, got {gt_rec}"

            # Also verify Drug -> Off cleanly deplasmolyzes back to steady state
            core.setStateLabel("Perfusion", "Drug")
            for _ in range(18):
                sim.step(dt=1.0)
            assert sim.get_ground_truth()["plasmolysis_level"] > 0.65
            core.setStateLabel("Perfusion", "Off")
            for _ in range(30):
                sim.step(dt=1.0)
            assert sim.get_ground_truth()["plasmolysis_level"] <= 0.02

            # Verify Perfusion='Fix' freezes cyclosis cleanly
            core.setStateLabel("Perfusion", "Fix")
            t_before = sim.get_ground_truth()["stream_time"]
            for _ in range(5):
                sim.step(dt=1.0)
            assert sim.get_ground_truth()["stream_time"] == pytest.approx(t_before)
        finally:
            core.unloadAllDevices()

    def test_backward_compatible_staining_and_salt_api(self):
        sim = create_plant_sim(staining="iodine", seed=11)
        sim.apply_salt(0.85)
        for _ in range(16):
            sim.step(dt=1.0)
        assert sim.get_ground_truth()["plasmolysis_level"] > 0.6
        sim.apply_water()
        for _ in range(30):
            sim.step(dt=1.0)
        assert sim.get_ground_truth()["plasmolysis_level"] < 0.05

    def test_plant_cell_frame_latency_budget(self):
        core, sim = setup_plant_cell(seed=0)
        _stop_engine()
        try:
            sim.auto_step = False
            for ch in ("brightfield", "chlorophyll"):
                core.setConfig("Channel", ch)
                core.snapImage()
                core.getImage()
                times = []
                for _ in range(8):
                    sim.step(dt=1.0)
                    t0 = time.perf_counter()
                    core.snapImage()
                    _ = core.getImage()
                    times.append((time.perf_counter() - t0) * 1000.0)
                mean_ms = sum(times) / len(times)
                assert mean_ms < 85.0, f"plant_cell {ch} too slow: {mean_ms:.1f} ms/frame"
        finally:
            core.unloadAllDevices()


# ── fibroblast: 40x Nomarski DIC & Live Crawling Rework ──────────────────────


class TestFibroblastDICRework:
    def test_dic_optics_and_relief_contrast(self):
        core, sim = setup_fibroblast(n_cells=18, seed=0)
        _stop_engine()
        try:
            sim.auto_step = False
            assert sim._default_transmitted_modality == "dic"
            assert "Nomarski DIC" in FIBRO_INFO["description"]
            assert "Perfusion" in FIBRO_INFO["device_effects"]

            core.setStateLabel("Objective", "20x")
            core.setConfig("Channel", "brightfield")
            dic = core.snap()
            assert dic.shape == (512, 512)
            assert dic.dtype == np.uint8

            # Clean neutral gray substrate median (~136-152) with strong bidirectional DIC relief!
            med = float(np.median(dic))
            p01 = float(np.percentile(dic, 0.5))
            p99 = float(np.percentile(dic, 99.5))
            assert 130.0 <= med <= 156.0, f"Unexpected DIC background median {med:.1f}"
            assert p01 < 88.0, f"DIC dark shadow relief too weak (p0.5={p01:.1f})"
            assert p99 > 196.0, f"DIC bright highlight relief too weak (p99.5={p99:.1f})"
        finally:
            core.unloadAllDevices()

    def test_continuous_crawling_with_substrate_pinned_stress_fibers(self):
        core, sim = setup_fibroblast(n_cells=12, seed=4)
        _stop_engine()
        try:
            sim.auto_step = False
            pos0 = [(c["cx"], c["cy"]) for c in sim._cells]
            # Snapshot world coordinates of every initial substrate-pinned stress fiber
            pinned0 = {
                (ci, id(f)): (f["p0_world"], f["p1_world"])
                for ci, c in enumerate(sim._cells)
                for f in c["fibers"]
                if "p0_world" in f
            }

            for _ in range(12):
                sim.step(dt=1.0)

            pos1 = [(c["cx"], c["cy"]) for c in sim._cells]
            disps = [math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(pos0, pos1)]
            mean_disp = float(np.mean(disps))
            assert mean_disp > 2.5, f"Fibroblasts did not visibly crawl (mean_disp={mean_disp:.2f} um)"

            # Every surviving initial fiber MUST remain strictly pinned at its immutable world coordinates!
            checked = 0
            for ci, c in enumerate(sim._cells):
                for f in c["fibers"]:
                    key = (ci, id(f))
                    if key in pinned0:
                        assert f["p0_world"] == pinned0[key][0], "Stress fiber p0_world glided!"
                        assert f["p1_world"] == pinned0[key][1], "Stress fiber p1_world glided!"
                        checked += 1
            assert checked > 0, "Expected surviving substrate-pinned fibers to verify zero gliding"

            # All 3 channels render cleanly after crawling & de novo focal adhesion nucleation
            for ch in ("brightfield", "DAPI", "phalloidin"):
                core.setConfig("Channel", ch)
                img = core.snap()
                assert img.shape == (512, 512)
                assert img.dtype == np.uint8
                assert float(img.max()) > 50.0
        finally:
            core.unloadAllDevices()

    def test_perfusion_drug_washout_and_fix(self):
        core, sim = setup_fibroblast(n_cells=10, seed=9)
        _stop_engine()
        try:
            sim.auto_step = False
            core.setStateLabel("Temperature", "37")
            core.setConfig("Channel", "phalloidin")
            act_base = core.snap()

            # Perfusion='Drug' delivers cytochalasin-D -> disrupts F-actin
            core.setStateLabel("Perfusion", "Drug")
            for _ in range(25):
                sim.step(dt=1.0)
            gt_drug = sim.get_ground_truth()
            assert "drug" in gt_drug and gt_drug["drug"]["effect"] > 0.65
            act_drug = core.snap()
            assert float(act_drug.mean()) < float(act_base.mean()) * 0.88

            # Perfusion='Wash' reverses drug effect
            core.setStateLabel("Perfusion", "Wash")
            for _ in range(30):
                sim.step(dt=1.0)
            eff_after = sim.get_ground_truth().get("drug", {}).get("effect", 0.0)
            assert eff_after < 0.20, f"Expected CytoD washout recovery, got effect={eff_after}"

            # Perfusion='Fix' freezes migration cleanly
            core.setStateLabel("Perfusion", "Fix")
            p_fix0 = [(c["cx"], c["cy"]) for c in sim._cells]
            for _ in range(5):
                sim.step(dt=1.0)
            p_fix1 = [(c["cx"], c["cy"]) for c in sim._cells]
            assert p_fix0 == p_fix1
        finally:
            core.unloadAllDevices()

    def test_fibroblast_frame_latency_budget(self):
        core, sim = setup_fibroblast(n_cells=12, seed=0)
        _stop_engine()
        try:
            sim.auto_step = False
            for ch in ("brightfield", "DAPI", "phalloidin"):
                core.setConfig("Channel", ch)
                core.snapImage()
                core.getImage()
                times = []
                for _ in range(8):
                    sim.step(dt=1.0)
                    t0 = time.perf_counter()
                    core.snapImage()
                    _ = core.getImage()
                    times.append((time.perf_counter() - t0) * 1000.0)
                mean_ms = sum(times) / len(times)
                assert mean_ms < 85.0, f"fibroblast {ch} too slow: {mean_ms:.1f} ms/frame"
        finally:
            core.unloadAllDevices()
