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

import cv2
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
            # 1. Living green Elodea in brightfield, true RGB like the other colour backends
            core.setConfig("Channel", "brightfield")
            bf0 = core.snap()
            assert bf0.shape == (512, 512, 3)
            assert bf0.dtype == np.uint8
            r, g, b = (bf0[..., c].astype(np.float32) for c in range(3))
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


class TestPlantCellLivingLeaf:
    """Behaviour a biologist would check by eye."""

    @staticmethod
    def _inside(sheet) -> float:
        """Smallest distance of any organelle centre to the membrane of its cell (>0 inside)."""
        worst = np.inf
        for c, outline in enumerate(sheet.p):
            for i in range(sheet.off[c], sheet.off[c + 1]):
                x, y = sheet.pos[i, :2]
                worst = min(worst, cv2.pointPolygonTest(outline.astype(np.float32), (float(x), float(y)), True))
        return worst

    def test_streaming_does_not_depend_on_the_time_step(self):
        travelled = []
        for dt in (0.1, 1.0):
            sim = create_plant_sim(seed=5)
            sheet = sim.upper
            start = sheet.pos.copy()
            for _ in range(round(12 / dt)):
                sim.step(dt)
            green = ~sheet.is_nucleus & sheet.alive[sheet.cell]
            travelled.append(np.linalg.norm(sheet.pos - start, axis=1)[green].mean())
        assert travelled[0] > 8.0, "cyclosis should be obvious within seconds"
        assert travelled[1] == pytest.approx(travelled[0], rel=0.12)

    def test_nothing_jumps_during_a_salt_and_water_cycle(self):
        sim = create_plant_sim(seed=4)
        sheet = sim.upper
        fastest_body = fastest_membrane = 0.0
        for i in range(400):
            if i == 5:
                sim.apply_salt()
            elif i == 220:
                sim.apply_water()
            pos, outline = sheet.pos.copy(), sheet.p.copy()
            sim.step(0.1)
            fastest_body = max(fastest_body, np.linalg.norm(sheet.pos - pos, axis=1).max())
            fastest_membrane = max(fastest_membrane, np.linalg.norm(sheet.p - outline, axis=2).max())
        # A chloroplast is ~10 units across: no body moves by its own radius in a frame
        assert fastest_body < 4.5
        assert fastest_membrane < 3.0

    def test_protoplast_leaves_the_corners_first_rounds_up_and_refills_the_cell(self):
        sim = create_plant_sim(seed=5)
        sheet = sim.upper
        assert sheet.membrane_gap().max() < 0.5
        sim.apply_salt(0.8)
        for _ in range(6):
            sim.step(1.0)
        gap, corner = sheet.membrane_gap()[sheet.alive], sim._upper_leaf.corner[sheet.alive]
        assert gap[corner > 0.6].mean() > 1.5 * gap[corner < 0.2].mean()
        assert sheet.hecht_length().max() > 3.0
        assert self._inside(sheet) > 0.0

        for _ in range(35):
            sim.step(1.0)
        solidity = [
            cv2.contourArea(o.astype(np.float32)) / cv2.contourArea(cv2.convexHull(o.astype(np.float32)))
            for o in sheet.p[sheet.alive]
        ]
        assert np.median(solidity) > 0.97, "late protoplasts are convex"
        strong = sheet.fill_fraction()[sheet.alive].mean()
        assert strong < 0.60
        assert sheet.fill_fraction()[~sheet.alive].min() > 0.98, "a dead cell does not plasmolyse"
        assert self._inside(sheet) > 0.0

        # Half the salt, a milder answer: students can titrate it
        sim.apply_salt(0.5)
        for _ in range(25):
            sim.step(1.0)
        mild = sheet.fill_fraction()[sheet.alive].mean()
        assert strong + 0.1 < mild < 0.9

        sim.apply_water()
        for _ in range(25):
            sim.step(1.0)
        assert sheet.fill_fraction().min() > 0.98
        assert sheet.membrane_gap().max() < 0.6

    def test_chloroplasts_in_one_plane_do_not_pass_through_each_other(self):
        sim = create_plant_sim(seed=8)
        for _ in range(20):
            sim.step(0.5)
        sheet = sim.upper
        deep = pairs = 0
        for c in np.where(sheet.alive)[0]:
            i = np.arange(sheet.off[c] + 1, sheet.off[c + 1])
            d = np.linalg.norm(sheet.pos[i, None] - sheet.pos[None, i], axis=2)
            reach = sheet.rad[i, None] + sheet.rad[None, i]
            flat = np.abs(sheet.nrm3[i, 2]) > 0.9
            level = np.abs(sheet.pos[i, None, 2] - sheet.pos[None, i, 2]) < 0.5
            both = np.triu(flat[:, None] & flat[None, :] & level, 1)
            pairs += int((both & (d < 1.3 * reach)).sum())
            deep += int((both & (d < 0.6 * reach)).sum())
        assert pairs > 20
        assert deep <= 0.05 * pairs

    def test_masks_match_the_pictures(self):
        sim = create_plant_sim(seed=2)
        sim.step(0.5)
        sim.current_objectiv = 20
        walls = sim._render_for_mode(2)[..., 0].astype(np.float32)
        cells = sim.get_label_mask("cells")
        assert walls[cells == 0].mean() > 2.0 * walls[cells > 0].mean()
        nuclei = sim.get_label_mask("nuclei") > 0
        dapi = sim._render_for_mode(1)[..., 0].astype(np.float32)
        assert dapi[nuclei].mean() > 3.0 * dapi[~nuclei].mean()
        # Students must be able to segment the walls with a plain Otsu threshold
        smooth = cv2.GaussianBlur(np.clip(walls, 0, 255).astype(np.uint8), (0, 0), 2)
        _, found = cv2.threshold(smooth, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        truth = cells == 0
        assert (truth & (found > 0)).sum() / (truth | (found > 0)).sum() > 0.6

        sim.apply_salt(0.8)
        for _ in range(25):
            sim.step(1.0)
        assert (sim.get_label_mask("protoplasts") > 0).sum() < 0.68 * (sim.get_label_mask("cells") > 0).sum()

    def test_zoomed_in_walls_show_no_map_pixels(self):
        from virtual_microscope.backends.plant_cell import optics

        # Slopes and parabolas come out exact, also between the samples of the map
        y, x = np.mgrid[0:40, 0:40].astype(np.float32)
        big = optics.enlarge(0.7 * x - 0.4 * y + 0.03 * x * x, 5.0, 6.0, 0.125, 200, 180)
        yy, xx = np.mgrid[0:200, 0:180] * 0.125 + np.array([6.0, 5.0])[:, None, None]
        np.testing.assert_allclose(big, 0.7 * xx - 0.4 * yy + 0.03 * xx * xx, atol=1e-3)
        # Periodic noise tiles go on over their edge
        tile = np.random.default_rng(0).normal(size=(16, 16)).astype(np.float32)
        np.testing.assert_allclose(
            optics.enlarge(tile, -4.0, 13.0, 0.25, 30, 30, True), optics.enlarge(tile, 12.0, -3.0, 0.25, 30, 30, True),
            atol=1e-5)

        # At 100x a map pixel covers 4 x 4 camera pixels: no pattern may repeat with it
        # (a plain cubic filter reaches 2.2 to 3.7 here, a clean picture about 1)
        for seed in (0, 3):
            sim = create_plant_sim(seed=seed)
            sim.current_objectiv = 100
            sim.camera_offset = np.array([-150.0, -90.0])
            view = sim._view()
            assert view.scale == pytest.approx(4 * sim._map_res)
            wall = sim._wall_field(view, 0, "log")[..., 1]
            for picture in (wall, wall.T):
                n = len(picture) // 4 * 4
                slope = np.gradient(picture[:n], axis=0) * np.hanning(n)[:, None]
                power = (np.abs(np.fft.rfft(slope, axis=0)) ** 2).mean(axis=1)
                k = n // 4
                around = np.median(np.r_[power[k - 14:k - 3], power[k + 4:k + 15]])
                assert power[k - 1:k + 2].max() < 1.6 * around

    def test_rendering_does_not_advance_the_leaf(self):
        a, b = create_plant_sim(seed=9), create_plant_sim(seed=9)
        for _ in range(6):
            for mode in range(4):
                a._render_for_mode(mode)
            a.step(0.5)
            b.step(0.5)
        np.testing.assert_array_equal(a.upper.pos, b.upper.pos)
        np.testing.assert_array_equal(a.upper.p, b.upper.p)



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
