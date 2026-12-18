"""Tests for Live-mode exposure deadlock fix and UniMMCore GUI compatibility shims."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest
from pymmcore_plus.experimental.unicore import UniMMCore

from virtual_microscope._init_standard import _install_unicore_gui_shims, load_cfg
from virtual_microscope.backends import load_backend
import virtual_microscope.backends.lipid_droplet as lipid_droplet_mod
from virtual_microscope.engine.rig import MicroscopeRig
import virtual_microscope.engine.simulation_bridge as bridge_module
from virtual_microscope.engine.simulation_bridge import SimulationBridge, set_global_bridge
from virtual_microscope.engine.wellplate import load_wellplate


def _stop_global_engine() -> None:
    bridge = bridge_module.GLOBAL_BRIDGE
    if bridge is not None:
        engine = getattr(bridge, "_engine", None)
        if engine is not None:
            engine.stop()


@pytest.fixture
def lipid_core():
    """Load lipid_droplet via load_cfg with realtime disabled for fast deterministic tests."""
    sim = lipid_droplet_mod.create_sim(n_cells=10, seed=42)
    cfg = Path(lipid_droplet_mod.__file__).parent / "lipid_droplet.cfg"
    core = load_cfg(sim, cfg, realtime=False)
    try:
        yield core
    finally:
        try:
            if core.isSequenceRunning():
                core.stopSequenceAcquisition()
        except Exception:
            pass
        _stop_global_engine()


def _run_reentrant_exposure_restart(core: UniMMCore, new_exposure: float = 100.0) -> list[tuple[str, float]]:
    """Run setExposure while Live is active and an exposureChanged listener restarts Live."""
    events: list[tuple[str, float]] = []
    errors: list[BaseException] = []

    def _on_exposure_changed(cam_label: str, exp: float) -> None:
        events.append((cam_label, float(exp)))
        # Mirror napari-micromanager CoreViewerLink._restart_live()
        if core.isSequenceRunning():
            core.stopSequenceAcquisition()
            core.startContinuousSequenceAcquisition(0)

    core.events.exposureChanged.connect(_on_exposure_changed)
    try:
        core.startContinuousSequenceAcquisition(0)
        # Wait briefly until at least one frame has entered the live loop
        deadline = time.perf_counter() + 1.5
        while core.getRemainingImageCount() == 0 and time.perf_counter() < deadline:
            time.sleep(0.01)

        def _worker() -> None:
            try:
                core.setExposure(new_exposure)
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        t0 = time.perf_counter()
        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        worker.join(timeout=2.0)
        elapsed = time.perf_counter() - t0

        assert not worker.is_alive(), (
            f"DEADLOCK: core.setExposure({new_exposure}) hung for > 2s "
            "when exposureChanged listener restarted continuous acquisition"
        )
        assert not errors, f"Unexpected exception during setExposure: {errors!r}"
        assert elapsed < 2.0
        assert core.getExposure() == pytest.approx(new_exposure)
        assert core.isSequenceRunning()
        return events
    finally:
        try:
            core.events.exposureChanged.disconnect(_on_exposure_changed)
        except Exception:
            pass
        try:
            if core.isSequenceRunning():
                core.stopSequenceAcquisition()
        except Exception:
            pass


def test_live_reentrant_set_exposure_no_deadlock(lipid_core: UniMMCore) -> None:
    """Changing exposure during Live mode with a restart listener must not deadlock."""
    events = _run_reentrant_exposure_restart(lipid_core, new_exposure=100.0)
    assert events == [("Camera", 100.0)]


def test_live_reentrant_set_exposure_standalone_unicore() -> None:
    """Standalone UniMMCore (without load_cfg shims) must also emit post-lock without deadlocking."""
    sim = lipid_droplet_mod.create_sim(n_cells=8, seed=7)
    bridge = SimulationBridge(sim)
    set_global_bridge(bridge)
    cfg = Path(lipid_droplet_mod.__file__).parent / "lipid_droplet.cfg"
    core = UniMMCore()
    core.loadSystemConfiguration(str(cfg))
    try:
        events = _run_reentrant_exposure_restart(core, new_exposure=75.0)
        assert events == [("Camera", 75.0)]
    finally:
        try:
            if core.isSequenceRunning():
                core.stopSequenceAcquisition()
        except Exception:
            pass


def test_gui_shims_idempotent_no_double_exposure_emit(lipid_core: UniMMCore) -> None:
    """Calling _install_unicore_gui_shims twice must not double-emit exposureChanged."""
    _install_unicore_gui_shims(lipid_core)
    received: list[tuple[str, float]] = []
    lipid_core.events.exposureChanged.connect(lambda cam, exp: received.append((cam, float(exp))))
    lipid_core.setExposure(42.0)
    assert received == [("Camera", 42.0)]


def test_core_role_set_property(lipid_core: UniMMCore) -> None:
    """setProperty('Core', role, dev) must route Python devices cleanly."""
    lipid_core.setProperty("Core", "XYStage", "XYStage")
    lipid_core.setProperty("Core", "Focus", "ZStage")
    lipid_core.setProperty("Core", "Camera", "Camera")
    lipid_core.setProperty("Core", "Shutter", "Shutter")

    assert lipid_core.getXYStageDevice() == "XYStage"
    assert lipid_core.getFocusDevice() == "ZStage"
    assert lipid_core.getCameraDevice() == "Camera"
    assert lipid_core.getShutterDevice() == "Shutter"

    assert lipid_core.getProperty("Core", "XYStage") == "XYStage"
    assert lipid_core.getProperty("Core", "Focus") == "ZStage"
    assert lipid_core.getPropertyFromCache("Core", "XYStage") == "XYStage"
    assert lipid_core.getPropertyFromCache("Core", "Focus") == "ZStage"


def test_property_changed_listener_sees_fresh_cache_during_set_config(
    lipid_core: UniMMCore,
) -> None:
    """Listeners fired during setConfig must see updated values in getPropertyFromCache."""
    observed: list[tuple[str, str, object, object, str]] = []

    def _on_prop_changed(dev: str, prop: str, val: object) -> None:
        cached_val = lipid_core.getPropertyFromCache(dev, prop)
        cached_cfg = lipid_core.getCurrentConfigFromCache("Channel")
        observed.append((dev, prop, val, cached_val, cached_cfg))

    lipid_core.events.propertyChanged.connect(_on_prop_changed)
    try:
        lipid_core.setConfig("Channel", "DAPI")
        assert observed, "Expected propertyChanged events during setConfig('Channel', 'DAPI')"
        for dev, prop, val, cached_val, _ in observed:
            assert str(cached_val) == str(val), (
                f"Stale cache inside propertyChanged for {dev}.{prop}: "
                f"emitted={val!r}, cached={cached_val!r}"
            )
        # Every event fires atomically after all preset props apply (no <no match> flicker)
        assert all(cfg == "DAPI" for *_, cfg in observed)

        observed.clear()
        lipid_core.setConfig("Channel", "phase-contrast")
        assert observed
        for dev, prop, val, cached_val, _ in observed:
            assert str(cached_val) == str(val)
        assert all(cfg == "phase-contrast" for *_, cfg in observed)
    finally:
        lipid_core.events.propertyChanged.disconnect(_on_prop_changed)


def test_set_shutter_open_emits_real_shutter_label(lipid_core: UniMMCore) -> None:
    """setShutterOpen(False) must never emit propertyChanged with an empty device label."""
    emitted: list[tuple[str, str, object]] = []
    cb = lambda dev, prop, val: emitted.append((dev, prop, val))
    lipid_core.events.propertyChanged.connect(cb)
    try:
        lipid_core.setShutterOpen(True)
        lipid_core.setShutterOpen(False)
        assert emitted
        assert all(dev != "" for dev, _, _ in emitted), f"Empty shutter label emitted: {emitted}"
    finally:
        lipid_core.events.propertyChanged.disconnect(cb)


def test_set_property_cache_rollback_on_error(lipid_core: UniMMCore) -> None:
    """Failed setProperty on a Python device must restore the previous cached value."""
    before_label = lipid_core.getPropertyFromCache("LED", "Label")
    before_state = lipid_core.getPropertyFromCache("LED", "State")
    with pytest.raises(Exception):
        lipid_core.setProperty("LED", "Label", "NOT_A_REAL_LED_LABEL")
    assert lipid_core.getPropertyFromCache("LED", "Label") == before_label
    assert lipid_core.getPropertyFromCache("LED", "State") == before_state


def test_load_backend_lipid_droplet_has_initial_channel() -> None:
    """load_backend('lipid_droplet') must start with a valid matched Channel preset."""
    core, _sim = load_backend("lipid_droplet", n_cells=10, seed=42)
    try:
        assert core.getCurrentConfig("Channel") == "phase-contrast"
        assert core.getCurrentConfigFromCache("Channel") == "phase-contrast"
    finally:
        _stop_global_engine()


def test_rig_and_wellplate_install_gui_shims() -> None:
    """MicroscopeRig and load_wellplate must both install the UniMMCore GUI shims."""
    with MicroscopeRig.from_preset("inverted_widefield") as rig:
        assert getattr(rig.core, "_vm_gui_shims_installed", False)
        rig.core.setProperty("Core", "XYStage", "XYStage")
        rig.core.setProperty("Core", "Focus", "ZStage")
        assert rig.core.getCurrentConfig("Channel") == "Brightfield"

    core, _plate = load_wellplate("lipid_droplet", plate="6-well", realtime=False, seed=0)
    try:
        assert getattr(core, "_vm_gui_shims_installed", False)
        core.setProperty("Core", "XYStage", "XYStage")
        core.setProperty("Core", "Focus", "ZStage")
        assert core.getCurrentConfig("Channel") == "phase-contrast"
    finally:
        _stop_global_engine()
