"""Unit and integration tests for PlateSpec, WellPlateBridge, and load_wellplate."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest
import useq

from virtual_microscope import (
    PlateSpec,
    WellPlateBridge,
    list_wellplate_backends,
    load_wellplate,
)
from virtual_microscope.engine.wellplate import UNSUPPORTED_WELLPLATE_BACKENDS


class TestPlateSpec:
    """Geometry, naming, SDF, and useq / PyLabRobot adapters."""

    def test_builtin_96_well_matches_useq_plan(self):
        spec = PlateSpec.from_str("96-well")
        assert (spec.rows, spec.columns, spec.n_wells) == (8, 12, 96)
        assert spec.well_center("A1") == (0.0, 0.0)
        assert spec.well_center("B2") == (9000.0, -9000.0)
        assert spec.well_center("H12") == (11 * 9000.0, -7 * 9000.0)

        # Verify 1:1 exact alignment with useq.WellPlatePlan
        plan = useq.WellPlatePlan(
            plate="96-well",
            a1_center_xy=(0.0, 0.0),
            selected_wells=(slice(0, 3), slice(0, 4)),
        )
        for pos in plan:
            assert spec.well_center(pos.name) == pytest.approx((pos.x, pos.y))

    def test_useq_and_ibidi_presets(self):
        ibidi = PlateSpec.from_str("ibidi-8well")
        assert (ibidi.rows, ibidi.columns, ibidi.circular) == (2, 4, False)
        # Inside rounded square vs outside plastic
        assert ibidi.well_sdf(0.0, 0.0) < 0.0
        assert ibidi.well_sdf(6000.0, 0.0) > 0.0

        plan = useq.WellPlatePlan(plate="24-well", a1_center_xy=(1200.0, -500.0))
        coerced = PlateSpec.coerce(plan)
        assert (coerced.rows, coerced.columns) == (4, 6)
        assert coerced.well_center("A1") == pytest.approx((1200.0, -500.0))

    def test_pylabrobot_duck_typed_adapter(self):
        class _Loc:
            def __init__(self, x, y):
                self.x, self.y = x, y

        class _Well:
            def __init__(self, x, y, sx, sy, cs):
                self.location = _Loc(x, y)
                self._sx, self._sy = sx, sy
                self.cross_section_type = cs

            def get_size_x(self):
                return self._sx

            def get_size_y(self):
                return self._sy

        class _PLRPlate:
            name = "Greiner_384_wellplate_flat"
            num_items_x = 24
            num_items_y = 16
            _size_x = 127.76
            _size_y = 85.48

            def get_all_items(self):
                return [
                    _Well(12.13 + c * 4.5, 8.99 + r * 4.5, 3.3, 3.3, "RECTANGLE")
                    for r in range(16)
                    for c in range(24)
                ]

        spec = PlateSpec.coerce(_PLRPlate())
        assert (spec.rows, spec.columns) == (16, 24)
        assert spec.well_spacing_um == pytest.approx((4500.0, 4500.0))
        assert spec.well_size_um == pytest.approx((3300.0, 3300.0))
        assert spec.circular is False
        assert spec.plate_size_um == pytest.approx((127760.0, 85480.0))

    def test_unsupported_backends_rejected(self):
        avail = set(list_wellplate_backends())
        for bad in UNSUPPORTED_WELLPLATE_BACKENDS:
            assert bad not in avail
            with pytest.raises(ValueError, match="not supported"):
                WellPlateBridge(bad, plate="96-well")


class TestWellPlateBridge:
    """Lazy clock, LRU cache, multi-FOV tracking, well walls, and useq MDA."""

    def test_celegans_multi_fov_tracking_and_well_walls(self):
        core, plate = load_wellplate(
            "celegans",
            plate="24-well",
            well_conditions={"A2": {"speed": 2.0}},
            seed=42,
            realtime=False,
        )
        a1 = plate.get_well_sim("A1")
        assert a1.width >= 2048  # multi-FOV continuous world
        start = a1._head_pos.copy()

        # Closed-loop tracking across > 1 FOV inside well A1
        wx, wy = plate.well_center("A1")
        for _ in range(16):
            plate.step(1.0)
            dx = a1._head_pos[0] - a1.width / 2.0
            dy = a1._head_pos[1] - a1.height / 2.0
            core.setXYPosition(wx + dx, wy + dy)
            img = core.snap()
            assert img.shape == (512, 512) and img.dtype == np.uint8

        crawled = float(np.linalg.norm(a1._head_pos - start))
        assert crawled > 400.0

        # Curved well wall (r = 7810 um) shows bright meniscus + darker plastic outside
        core.setXYPosition(7810.0, 0.0)
        rim = core.snap()
        assert rim[:, :100].mean() > rim[:, -100:].mean() + 20.0

        # Inter-well plastic: active_well is None and no new well instantiated
        n_before = len(plate.cached_wells)
        core.setXYPosition(9650.0, 0.0)
        plastic = core.snap()
        assert plate.active_well is None
        assert len(plate.cached_wells) == n_before
        assert 50.0 < plastic.mean() < 110.0

        # Visiting A2 lazily instantiates it and catches it up to sim_time
        core.setXYPosition(*plate.well_center("A2"))
        _ = core.snap()
        assert plate.active_well == "A2"
        assert plate._cache["A2"].t_local == pytest.approx(plate.sim_time)

    def test_lazy_clock_lru_cache_and_useq_mda(self):
        core, plate = load_wellplate(
            "fucci",
            plate="96-well",
            max_cached_wells=4,
            seed=7,
            realtime=False,
        )
        plan = useq.WellPlatePlan(
            plate="96-well",
            a1_center_xy=(0.0, 0.0),
            selected_wells=(slice(0, 2), slice(0, 4)),  # 8 wells
        )
        seq = useq.MDASequence(
            stage_positions=plan,
            channels=[{"config": "phase-contrast", "exposure": 50.0}],
        )
        captured = []
        core.mda.events.frameReady.connect(lambda img, ev: captured.append(img.shape))
        core.mda.run(seq)

        assert len(captured) == 8
        assert len(plate.cached_wells) == 4  # LRU cap strictly enforced

        # Advance global clock (O(1)) — untouched cached wells do NOT advance yet
        plate.step(5.0)
        assert plate.sim_time == pytest.approx(5.0)
        b1_t_before = plate._cache["B1"].t_local
        assert b1_t_before == pytest.approx(0.0)

        # Snapping B4 catches up ONLY B4, leaving B1 untouched at t_local == 0
        core.setXYPosition(*plate.well_center("B4"))
        _ = core.snap()
        assert plate._cache["B4"].t_local == pytest.approx(5.0)
        assert plate._cache["B1"].t_local == pytest.approx(0.0)

        # Fluorescence well rim cleanly drops to dark floor outside the circular well
        wx, wy = plate.well_center("B4")
        core.setXYPosition(wx + 3180.0, wy)
        core.setConfig("Channel", "mVenus-Geminin")
        rim_fl = core.snap()
        assert rim_fl[:, :180].max() > 40
        assert rim_fl[:, -150:].mean() < 10.0

    def test_erk_ktr_on_ibidi_8well_and_reset(self):
        core, plate = load_wellplate(
            "erk_ktr",
            plate="ibidi-8well",
            well_conditions=lambda w, r, c: {"n_cells": 15 + 5 * c},
            seed=0,
            realtime=False,
        )
        core.setXYPosition(*plate.well_center("B2"))
        assert plate.active_well == "B2"
        img = core.snap()
        assert img.shape == (512, 512)

        plate.step(3.0)
        plate.reset_simulation(seed=99)
        assert plate.sim_time == 0.0
        assert plate.cached_wells == ["A1"]


class TestWellPlateEcologyAndStability:
    """Regression suite covering P0 stability/catch-up and P1 tiling/wall-collision fixes."""

    def test_fucci_bounded_catchup_defaults_and_single_hook(self):
        import time

        core, plate = load_wellplate("fucci", plate="96-well", seed=11, realtime=False)
        a1 = plate.get_well_sim("A1", catch_up=False)
        # No double-hook on A1, and create_sim default durations (30/15/10/8) forwarded
        assert len(a1._step_hooks) == 1
        assert len(a1._divide_hooks) == 1
        assert a1._fucci_durations == {0: 30, 1: 15, 2: 10, 3: 8}

        plate.step(600.0)
        t0 = time.perf_counter()
        a1 = plate.get_well_sim("A1", catch_up=True)
        elapsed_600 = time.perf_counter() - t0
        assert elapsed_600 < 2.0
        assert int(a1.alive[:a1.n_cells].sum()) <= a1._fucci_max_cells
        assert a1.n_cells <= a1._fucci_max_cells + 5

        # 3600s cold well also completes fast and stays strictly bounded
        plate.step(3000.0)
        t1 = time.perf_counter()
        b2 = plate.get_well_sim("B2", catch_up=True)
        elapsed_3600 = time.perf_counter() - t1
        assert elapsed_3600 < 2.0
        assert int(b2.alive[:b2.n_cells].sum()) <= b2._fucci_max_cells

    def test_yeast_cleavage_furrow_pollen_tube_unfrozen(self):
        # Yeast advances and has scaled max_cells headroom
        p_y = WellPlateBridge("yeast", plate="96-well", seed=1)
        y_sim = p_y.get_well_sim("A1", catch_up=False)
        n0 = y_sim.n_cells
        assert y_sim.max_cells >= int(n0 * 3.0)
        p_y.step(40.0)
        p_y.get_well_sim("A1", catch_up=True)
        assert y_sim._time >= 39.0
        assert y_sim.n_cells > n0

        # Cleavage furrow advances (ring radii shrink)
        p_cf = WellPlateBridge("cleavage_furrow", plate="96-well", seed=2)
        cf_sim = p_cf.get_well_sim("A1", catch_up=False)
        assert cf_sim.width >= 1024
        r0 = float(cf_sim._ring_radius.mean())
        p_cf.step(15.0)
        p_cf.get_well_sim("A1", catch_up=True)
        assert float(cf_sim._ring_radius.mean()) < r0 - 1.0

        # Pollen tube advances (tips extend and arc lengths grow)
        p_pt = WellPlateBridge("pollen_tube", plate="96-well", seed=3)
        pt_sim = p_pt.get_well_sim("A1", catch_up=False)
        assert pt_sim.width >= 1024
        tip0 = pt_sim._tip_x.copy()
        p_pt.step(10.0)
        p_pt.get_well_sim("A1", catch_up=True)
        assert pt_sim._step_count > 0
        assert float(np.abs(pt_sim._tip_x - tip0).mean()) > 0.5

    def test_wound_healing_has_initial_wound_and_closes_cleanly(self):
        # On wellplate: wound is cut automatically and n_cells is scaled for 1024x1024
        plate = WellPlateBridge("wound_healing", plate="96-well", seed=5)
        sim = plate.get_well_sim("A1", catch_up=False)
        assert sim.width == 1024
        assert sim.n_cells >= 250
        assert sim.wound_region is not None
        assert sim._wound_mask is not None
        assert sim._wound_phantoms is not None and len(sim._wound_phantoms) > 0

        # Direct 512x512 wound closure at physiological 37 C: phantoms cull cleanly & wound_region clears
        from virtual_microscope.backends.wound_healing import create_sim as create_wound_sim

        wsim = create_wound_sim(n_cells=100, seed=42, wound_width=120)
        for _ in range(5):
            wsim.step(dt=1.0)
        wsim.create_wound(shape="rectangle", center=(256, 256), size=(120, 512), jagged=0.5)
        assert wsim.wound_region is not None
        assert wsim._wound_phantoms is not None and len(wsim._wound_phantoms) > 0
        for _ in range(200):
            wsim.step(dt=1.0)
            if wsim.wound_region is None:
                break
        assert wsim.wound_region is None
        assert wsim._wound_mask is None
        assert wsim._wound_phantoms is None
        assert wsim.get_wound_area() == 0.0
        # Verify cells do NOT pile up on the centerline after closure
        for _ in range(40):
            wsim.step(dt=1.0)
        alive_x = wsim.centers[:wsim.n_cells][wsim.alive[:wsim.n_cells], 0]
        center_frac = float(np.mean(np.abs(alive_x - 256.0) < 60.0))
        assert center_frac < 0.36, f"Post-closure centerline pile-up detected ({center_frac:.2%})"

    def test_fast_catchup_no_ui_stall_and_mito_clock_sync(self):
        import time

        for backend in ("calcium", "reaction_diffusion", "viability", "stress_granule", "lipid_droplet", "wound_healing"):
            plate = WellPlateBridge(backend, plate="96-well", seed=7)
            plate.step(600.0)
            t0 = time.perf_counter()
            sim = plate.get_well_sim("A1", catch_up=True)
            dt_wall = time.perf_counter() - t0
            assert dt_wall < 1.0, f"{backend} 600s catch-up took {dt_wall:.2f}s (> 1.0s)"
            assert sim._time > 0.0

        # Mito clock stays synced across 600s and 3600s catch-up
        p_mito = WellPlateBridge("mito", plate="96-well", seed=7)
        p_mito.step(600.0)
        msim = p_mito.get_well_sim("A1", catch_up=True)
        assert msim._time == pytest.approx(600.0, rel=0.05)

    def test_spheroid_bounded_growth_and_shed_cells(self):
        plate = WellPlateBridge("spheroid", plate="96-well", seed=4)
        sim = plate.get_well_sim("A1", catch_up=False)
        sim.enable_growth(growth_rate=2.0)
        for _ in range(300):
            sim.step(dt=1.0)
        assert sim.radius <= sim._max_radius + 1e-6
        assert len(sim._cell_x) <= sim._max_cells
        if len(sim._shed_x) > 0:
            assert float(sim._shed_x.min()) >= 0.0
            assert float(sim._shed_x.max()) <= sim.width
            assert float(sim._shed_y.min()) >= 0.0
            assert float(sim._shed_y.max()) <= sim.height

    def test_no_dark_photobleaching_during_unobserved_catchup(self):
        # Mito: unobserved catch-up must preserve tubule brightness
        p_mito = WellPlateBridge("mito", plate="96-well", seed=10)
        msim = p_mito.get_well_sim("A1", catch_up=False)
        b_before = float(np.mean([t["brightness"] for t in msim._tubules if t["alive"]]))
        p_mito.step(600.0)
        p_mito.get_well_sim("A1", catch_up=True)
        b_after = float(np.mean([t["brightness"] for t in msim._tubules if t["alive"]]))
        assert b_after >= b_before * 0.90

        # Direct mito.step() outside catch-up still photobleaches
        for _ in range(15):
            msim.step(5.0)
        b_direct = float(np.mean([t["brightness"] for t in msim._tubules if t["alive"]]))
        assert b_direct < b_after * 0.85

        # SPT: unobserved catch-up must NOT irreversibly bleach fluorophores
        p_spt = WellPlateBridge("spt", plate="96-well", seed=10)
        ssim = p_spt.get_well_sim("A1", catch_up=False)
        assert int(ssim._bleached.sum()) == 0
        p_spt.step(600.0)
        p_spt.get_well_sim("A1", catch_up=True)
        assert int(ssim._bleached.sum()) == 0

        # Direct spt.step() outside catch-up still bleaches
        for _ in range(200):
            ssim.step(1.0)
        assert int(ssim._bleached.sum()) > 0

    def test_erk_ktr_single_physical_wall_and_full_well_coverage(self):
        core, plate = load_wellplate("erk_ktr", plate="96-well", seed=3, realtime=False)
        sim = plate.get_well_sim("A1", catch_up=False)
        assert sim.well_size == pytest.approx(6400.0)
        assert sim.renderer.draw_walls is False
        assert sim.n_cells <= 480

        # Cells span far beyond the old 1024 um inner wall cap
        rel = sim.centers - sim.wells[0]
        radii = np.hypot(rel[:, 0], rel[:, 1])
        assert float(radii.max()) > 2200.0
        assert float(radii.max()) < 3200.0

        # At old r=1024 um boundary, NO artificial inner plastic wall exists
        wx, wy = plate.well_center("A1")
        core.setXYPosition(wx + 1024.0, wy)
        img_mid = core.snap()
        # Uniform phase-contrast glass background (~125-155), NOT dark plastic wall (~82)
        assert float(np.median(img_mid)) > 110.0

        # At true PlateSpec wall (r=3200 um), single outer plastic wall is visible
        core.setXYPosition(wx + 3200.0, wy)
        img_rim = core.snap()
        assert img_rim[:, :100].mean() > img_rim[:, -100:].mean() + 20.0

    def test_tiling_monolayers_pan_at_10x_and_zero_seam_jump_at_20x(self):
        for backend in ("voronoi", "calcium", "cardio", "reaction_diffusion"):
            core, plate = load_wellplate(backend, plate="96-well", seed=9, realtime=False)
            wx, wy = plate.well_center("A1")

            # 10x panning across 1000 um MUST NOT be frozen
            core.setXYPosition(wx, wy)
            f0 = core.snap()
            core.setXYPosition(wx + 1000.0, wy + 300.0)
            f1 = core.snap()
            diff_10x = float(np.abs(f0.astype(np.float32) - f1.astype(np.float32)).mean())
            assert diff_10x > 5.0, f"{backend} frozen at 10x (diff={diff_10x:.2f})"

            # 20x small step across old 256 um wrap boundary must be smooth (no teleport jump)
            if "Objective" in core.getLoadedDevices():
                core.setProperty("Objective", "Label", "20x")
            core.setXYPosition(wx + 255.0, wy)
            a = core.snap()
            core.setXYPosition(wx + 257.0, wy)
            b = core.snap()
            # 2 um shift at 20x (0.5 um/px) == 4 px horizontal shift -> overlapping strips match closely
            shift_mae = float(np.abs(a[:, 4:].astype(np.float32) - b[:, :-4].astype(np.float32)).mean())
            assert shift_mae < 18.0, f"{backend} had seam jump across 256 um at 20x (MAE={shift_mae:.2f})"

    def test_spt_px_um_offset_and_neuron_scaling(self):
        # SPT: world_pixel_size_um=0.1 -> well center aligns to world center (64, 64)
        p_spt = WellPlateBridge("spt", plate="96-well", seed=4)
        ssim = p_spt.get_well_sim("A1", catch_up=False)
        wx, wy = p_spt.well_center("A1")
        p_spt.set_stage(wx, wy)
        p_spt._apply_local_camera_offset(ssim, "A1")
        cx_w = float(ssim.camera_offset[0]) + ssim.viewport_width / 2.0
        cy_w = float(ssim.camera_offset[1]) + ssim.viewport_height / 2.0
        assert cx_w == pytest.approx(ssim.width / 2.0)
        assert cy_w == pytest.approx(ssim.height / 2.0)

        # Panning by +2.0 um shifts world center by +20.0 world px (not +2.0!)
        p_spt.set_stage(wx + 2.0, wy - 1.5)
        p_spt._apply_local_camera_offset(ssim, "A1")
        cx_w2 = float(ssim.camera_offset[0]) + ssim.viewport_width / 2.0
        cy_w2 = float(ssim.camera_offset[1]) + ssim.viewport_height / 2.0
        assert cx_w2 == pytest.approx(ssim.width / 2.0 + 20.0)
        assert cy_w2 == pytest.approx(ssim.height / 2.0 - 15.0)

        # Neuron scales n_neurons for expanded 1024x1024 world
        p_neu = WellPlateBridge("neuron", plate="96-well", seed=4)
        nsim = p_neu.get_well_sim("A1", catch_up=False)
        assert nsim.width == 1024
        assert len(nsim.neurons) > 8

    def test_motile_backends_strictly_inside_plate_well_sdf(self):
        # 1. C. elegans on 1536-well (1630 um rounded-square) & 96-well (6400 um circle)
        for plate_name in ("1536-well", "96-well"):
            p = WellPlateBridge("celegans", plate=plate_name, seed=12)
            sim = p.get_well_sim("A1", catch_up=False)
            assert sim.width <= int(min(p.plate.well_size_um))
            # Push worm toward a corner and step vigorously
            sim._head_pos[:] = [sim.width * 0.9, sim.height * 0.9]
            sim._bias_pos[:] = sim._head_pos.copy()
            sim._heading = np.pi / 4.0
            for _ in range(40):
                sim.step(1.0)
                ldx = sim._head_pos[0] - sim.width / 2.0
                ldy = sim._head_pos[1] - sim.height / 2.0
                assert float(p.plate.well_sdf(ldx, ldy)) < 0.0

        # 2. Bacteria on 1536-well (1024 world fits rounded-square; test with custom small 600 um circle too!)
        small_circle = PlateSpec(
            name="micro-circle",
            rows=2, columns=2,
            well_spacing_um=(1000.0, 1000.0),
            well_size_um=(600.0, 600.0),
            circular=True,
        )
        for backend in ("bacteria", "sperm", "optogenetic", "volvox", "dictyostelium", "yeast", "pollen_tube"):
            p = WellPlateBridge(backend, plate=small_circle, seed=13)
            sim = p.get_well_sim("A1", catch_up=False)
            for _ in range(25):
                sim.step(0.5 if backend != "optogenetic" else 0.05)

            # Extract entity positions relative to world center (um)
            cx0, cy0 = sim.width / 2.0, sim.height / 2.0
            if backend == "bacteria":
                xs, ys = sim.x[sim.alive] - cx0, sim.y[sim.alive] - cy0
            elif backend == "sperm":
                xs, ys = sim._head_x - cx0, sim._head_y - cy0
            elif backend == "optogenetic":
                xs, ys = sim.centers[:, 0] - cx0, sim.centers[:, 1] - cy0
            elif backend == "volvox":
                xs = np.array([sim.colony_pos[0] - cx0])
                ys = np.array([sim.colony_pos[1] - cy0])
            elif backend == "dictyostelium":
                xs, ys = sim._cell_x - cx0, sim._cell_y - cy0
            elif backend == "yeast":
                n = sim.n_cells
                xs, ys = sim.x[:n] - cx0, sim.y[:n] - cy0
            elif backend == "pollen_tube":
                xs, ys = sim._tip_x - cx0, sim._tip_y - cy0

            sdfs = p.plate.well_sdf(xs, ys)
            assert float(np.max(sdfs)) < 0.0, (
                f"{backend} escaped well SDF! max sdf = {float(np.max(sdfs)):.2f}"
            )
