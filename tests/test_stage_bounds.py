"""Tests for XY stage travel bounds vs. achievable FOV panning across backends."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends import load_backend
from virtual_microscope.engine.rig import MicroscopeRig
import virtual_microscope.engine.simulation_bridge as bridge_mod
from virtual_microscope.engine.wellplate import load_wellplate


def _stop_engine() -> None:
    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None and getattr(bridge, "_engine", None) is not None:
        bridge._engine.stop()


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


# ── 1. Tiling monolayers pan seamlessly at 10x ───────────────────────────────


@pytest.mark.parametrize(
    "backend_name",
    ["lipid_droplet", "voronoi", "fucci", "calcium", "cardio", "reaction_diffusion"],
)
def test_tiling_monolayers_pan_at_10x(backend_name: str):
    """Mirror- and toroidal-tiling monolayers pan smoothly at 10x without clamping."""
    core, sim = load_backend(backend_name)
    _stop_engine()
    if hasattr(sim, "auto_step"):
        sim.auto_step = False

    if getattr(sim, "wellplate_tiling", None) == "mirror":
        assert getattr(sim, "_mirror_tile", False) is True

    bridge = bridge_mod.GLOBAL_BRIDGE
    assert bridge is not None
    assert bridge.get_stage_limits() is None

    core.setXYPosition(0.0, 0.0)
    f0 = core.snap()
    f0_repeat = core.snap()
    noise_mad = _mad(f0, f0_repeat)

    core.setXYPosition(100.0, 100.0)
    assert core.getXYPosition() == pytest.approx((100.0, 100.0))
    f1 = core.snap()
    move_mad = _mad(f0, f1)

    assert move_mad > noise_mad + 3.0, (
        f"{backend_name} at 10x did not visibly pan: "
        f"move_mad={move_mad:.2f}, noise_mad={noise_mad:.2f}"
    )


# ── 2. Clamped finite worlds never lie about stage position ──────────────────


@pytest.mark.parametrize(
    "backend_name",
    ["wound_healing", "yeast", "mito", "neuron", "fibroblast", "dictyostelium"],
)
def test_finite_clamped_worlds_stage_bounds_10x_and_20x(backend_name: str):
    """Finite 512x512 clamped worlds pin XY at 10x and open travel at 20x."""
    core, sim = load_backend(backend_name)
    _stop_engine()
    if hasattr(sim, "auto_step"):
        sim.auto_step = False

    bridge = bridge_mod.GLOBAL_BRIDGE
    assert bridge is not None
    assert bridge.get_stage_limits() == ((0.0, 0.0), (0.0, 0.0))

    # At 10x (FOV == full 512x512 world), requested pan clamps to (0, 0)
    core.setXYPosition(100.0, 100.0)
    assert core.getXYPosition() == pytest.approx((0.0, 0.0))

    # Switching to 20x (FOV == 256) opens ±128 um travel
    core.setStateLabel("Objective", "20x")
    assert bridge.get_stage_limits() == ((-128.0, 128.0), (-128.0, 128.0))

    core.setXYPosition(0.0, 0.0)
    g0 = core.snap()
    g0_repeat = core.snap()
    noise_mad = _mad(g0, g0_repeat)

    core.setXYPosition(100.0, -80.0)
    assert core.getXYPosition() == pytest.approx((100.0, -80.0))
    g1 = core.snap()
    move_mad = _mad(g0, g1)
    assert move_mad > noise_mad + 2.0, (
        f"{backend_name} at 20x did not visibly pan: "
        f"move_mad={move_mad:.2f}, noise_mad={noise_mad:.2f}"
    )

    # Beyond-edge request clamps cleanly to ±128
    core.setXYPosition(300.0, -300.0)
    assert core.getXYPosition() == pytest.approx((128.0, -128.0))

    # Switching back to 10x re-clamps position to (0, 0) and emits event
    emitted: list[tuple[str, float, float]] = []
    cb = lambda label, x, y: emitted.append((label, float(x), float(y)))
    core.events.XYStagePositionChanged.connect(cb)
    try:
        core.setStateLabel("Objective", "10x")
    finally:
        core.events.XYStagePositionChanged.disconnect(cb)

    assert core.getXYPosition() == pytest.approx((0.0, 0.0))
    assert any(
        abs(x) < 1e-6 and abs(y) < 1e-6 for _, x, y in emitted
    ), f"Expected XYStagePositionChanged back to (0, 0), got {emitted}"


def test_asymmetric_clamped_world_zebrafish_x_moves_y_clamps():
    """Zebrafish (1024x512) allows ±256 um X pan at 10x while pinning Y to 0."""
    core, sim = load_backend("zebrafish")
    _stop_engine()
    if hasattr(sim, "auto_step"):
        sim.auto_step = False

    bridge = bridge_mod.GLOBAL_BRIDGE
    assert bridge is not None
    assert bridge.get_stage_limits() == ((-256.0, 256.0), (0.0, 0.0))

    core.setXYPosition(0.0, 0.0)
    f0 = core.snap()
    noise_mad = _mad(f0, core.snap())

    core.setXYPosition(120.0, 150.0)
    assert core.getXYPosition() == pytest.approx((120.0, 0.0))
    f1 = core.snap()
    assert _mad(f0, f1) > noise_mad + 1.5

    # X clamps at ±256
    core.setXYPosition(500.0, -50.0)
    assert core.getXYPosition() == pytest.approx((256.0, 0.0))


# ── 3. Free-panning finite worlds & explicit stage_limits ────────────────────


@pytest.mark.parametrize("backend_name", ["blood_smear", "organoid", "histology"])
def test_free_panning_worlds_pan_at_10x(backend_name: str):
    """Unclamped slide/organoid renderers allow free XY panning at 10x."""
    core, sim = load_backend(backend_name)
    _stop_engine()
    if hasattr(sim, "auto_step"):
        sim.auto_step = False

    bridge = bridge_mod.GLOBAL_BRIDGE
    assert bridge is not None
    assert bridge.get_stage_limits() is None

    core.setXYPosition(0.0, 0.0)
    f0 = core.snap()
    noise_mad = _mad(f0, core.snap())

    core.setXYPosition(100.0, 100.0)
    assert core.getXYPosition() == pytest.approx((100.0, 100.0))
    f1 = core.snap()
    assert _mad(f0, f1) > noise_mad + 3.0


def test_explicit_stage_limits_erk_ktr():
    """Backends exposing sim.stage_limits (erk_ktr) clamp stage reads to those limits."""
    core, sim = load_backend("erk_ktr")
    _stop_engine()

    (x_min, x_max), (y_min, y_max) = sim.stage_limits
    core.setXYPosition(100.0, 200.0)
    assert core.getXYPosition() == pytest.approx((100.0, 200.0))

    core.setXYPosition(x_max + 5000.0, y_min - 5000.0)
    assert core.getXYPosition() == pytest.approx((x_max, y_min))


# ── 4. MicroscopeRig hot-swap clamping ───────────────────────────────────────


def test_rig_mount_clamped_vs_tiling_sample():
    """MicroscopeRig enforces stage bounds per mounted sample without cross-talk."""
    from virtual_microscope.backends.voronoi import create_sim as create_voronoi
    from virtual_microscope.backends.wound_healing import create_sim as create_wound

    with MicroscopeRig.from_preset("inverted_widefield") as rig:
        core = rig.mount(create_wound(seed=3), realtime=False)
        core.setXYPosition(80.0, -60.0)
        assert core.getXYPosition() == pytest.approx((0.0, 0.0))

        # Switching to 20x unlocks panning on wound_healing
        core.setStateLabel("Objective", "20x")
        core.setXYPosition(80.0, -60.0)
        assert core.getXYPosition() == pytest.approx((80.0, -60.0))

        # Hot-swapping to tiling voronoi at 10x allows unbounded panning
        core.setStateLabel("Objective", "10x")
        assert core.getXYPosition() == pytest.approx((0.0, 0.0))
        rig.mount(create_voronoi(seed=5), realtime=False)
        core.setXYPosition(150.0, -120.0)
        assert core.getXYPosition() == pytest.approx((150.0, -120.0))


# ── 5. WellPlateBridge multi-well coordinates remain unmodified ──────────────


@pytest.mark.parametrize("backend_name", ["voronoi", "yeast"])
def test_wellplate_bridge_stage_coordinates_unmodified(backend_name: str):
    """WellPlateBridge moves freely across millimeter plate coordinates (e.g. well B2)."""
    core, plate_bridge = load_wellplate(
        backend_name, plate="96-well", realtime=False, seed=0
    )
    assert plate_bridge.get_stage_limits() is None

    b2_x, b2_y = plate_bridge.well_center("B2")
    assert (b2_x, b2_y) == pytest.approx((9000.0, -9000.0))

    core.setXYPosition(b2_x, b2_y)
    assert core.getXYPosition() == pytest.approx((9000.0, -9000.0))
    assert plate_bridge.active_well == "B2"

    img = core.snap()
    assert isinstance(img, np.ndarray) and img.shape[:2] == (512, 512)
