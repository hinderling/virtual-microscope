"""Automated contract tests enforcing consistency across all 34 backends.

Catches metadata, ``.cfg``, ``.sim.json``, fluorophore, reset-device,
wellplate-support, and stale-reference drift on every test run.

Sims are instantiated once per module via a lightweight cache so the full
suite across all 34 backends runs in ~10–15 seconds without snapping heavy
3D frames.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import pytest
from pymmcore_plus.experimental.unicore import UniMMCore

import virtual_microscope
import virtual_microscope.engine.simulation_bridge as bridge_mod
from virtual_microscope.backends import list_backends
from virtual_microscope.devices.state import ResetDevice
from virtual_microscope.engine.simulation_bridge import SimulationBridge, set_global_bridge
from virtual_microscope.engine.wellplate import (
    UNSUPPORTED_WELLPLATE_BACKENDS,
    list_wellplate_backends,
)
from virtual_microscope.pipeline.spectral import (
    SampleFluorophore,
    get_fluorophore_spectrum,
)

# ── Constants & canonical definitions ────────────────────────────────────────

ALL_BACKENDS: list[str] = list_backends()
PKG_ROOT = Path(virtual_microscope.__file__).parent
BACKENDS_DIR = PKG_ROOT / "backends"

REQUIRED_BACKEND_INFO_KEYS: frozenset[str] = frozenset(
    {
        "description",
        "channels",
        "continuous",
        "extra_devices",
        "specimen",
        "modality",
        "instrument_class",
        "experiment_guide",
        "device_effects",
        "key_parameters",
    }
)

VALID_INSTRUMENT_CLASSES: frozenset[str] = frozenset(
    {
        "compound_microscope",
        "plate_reader",
        "gel_doc",
        "colony_counter",
    }
)

# Canonical set of standard core microscope devices. Any device declared in a
# backend's .cfg outside this set MUST be listed in BACKEND_INFO["extra_devices"].
STANDARD_CORE_DEVICES: frozenset[str] = frozenset(
    {
        "SimServer",
        "Camera",
        "XYStage",
        "ZStage",
        "Objective",
        "LED",
        "EpiLED",
        "TransmittedLED",
        "Filter Wheel",
        "Condenser",
        "Shutter",
    }
)

VORONOI_EXTENSION_BACKENDS: tuple[str, ...] = (
    "fucci",
    "fish",
    "lipid_droplet",
    "stress_granule",
    "viability",
    "wound_healing",
)

DELETED_BACKEND_IDENTIFIERS: tuple[str, ...] = (
    "flow_cytometry",
    "FlowCytometry",
    "malaria",
    "lysosome",
    "hematocytometer",
    "spectrograph",
)


# ── Helpers & module-level caches ────────────────────────────────────────────

_SIM_CACHE: dict[str, Any] = {}
_CFG_CACHE: dict[str, dict[str, Any]] = {}


def _import_backend(name: str):
    return importlib.import_module(f"virtual_microscope.backends.{name}")


def _get_cached_sim(name: str):
    """Instantiate each backend's default sim at most once per module."""
    if name not in _SIM_CACHE:
        mod = _import_backend(name)
        _SIM_CACHE[name] = mod.create_sim()
    return _SIM_CACHE[name]


def _parse_cfg(name: str) -> dict[str, Any]:
    """Parse devices, Channel presets, and Core properties from <name>.cfg."""
    if name in _CFG_CACHE:
        return _CFG_CACHE[name]

    cfg_path = BACKENDS_DIR / name / f"{name}.cfg"
    devices: list[str] = []
    channels: list[str] = []
    core_props: dict[str, str] = {}

    for raw in cfg_path.read_text().splitlines():
        line = raw.strip()
        if line.startswith("#py "):
            line = line[4:].strip()
        elif not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if parts[0] in ("Device", "pyDevice") and len(parts) >= 2:
            devices.append(parts[1])
        elif parts[0] == "ConfigGroup" and len(parts) >= 3 and parts[1] == "Channel":
            if parts[2] not in channels:
                channels.append(parts[2])
        elif parts[0] == "Property" and len(parts) >= 4 and parts[1] == "Core":
            core_props[parts[2]] = parts[3]

    parsed = {
        "path": cfg_path,
        "devices": devices,
        "extra_devices": [d for d in devices if d not in STANDARD_CORE_DEVICES],
        "channels": channels,
        "core_props": core_props,
    }
    _CFG_CACHE[name] = parsed
    return parsed


class _LightweightStubSim:
    """Minimal sim stand-in so UniMMCore can validate .cfg loading in milliseconds."""

    def __init__(self) -> None:
        self.state_devices: dict[str, Any] = {}
        self.width = 512
        self.height = 512
        self.viewport_width = 512
        self.viewport_height = 512

    def update_state(self, *args: Any, **kwargs: Any) -> None:
        pass


# ── 1. Required files & .sim.json validity ───────────────────────────────────


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_required_backend_files_exist(backend: str):
    """Every backend ships __init__.py, <name>.cfg, <name>.sim.json, showcase.py,
    and either a local sim.py or a shared base sim class."""
    bdir = BACKENDS_DIR / backend
    assert (bdir / "__init__.py").is_file(), f"{backend}: missing __init__.py"
    assert (bdir / f"{backend}.cfg").is_file(), f"{backend}: missing {backend}.cfg"
    assert (bdir / f"{backend}.sim.json").is_file(), f"{backend}: missing {backend}.sim.json"
    assert (bdir / "showcase.py").is_file(), f"{backend}: missing showcase.py"

    mod = _import_backend(backend)
    assert callable(getattr(mod, "create_sim", None)), f"{backend}: missing create_sim()"
    assert callable(getattr(mod, f"setup_{backend}", None)), (
        f"{backend}: missing setup_{backend}()"
    )

    if not (bdir / "sim.py").is_file():
        sim = _get_cached_sim(backend)
        sim_mod = type(sim).__module__
        assert sim_mod.startswith("virtual_microscope.sims."), (
            f"{backend}: missing sim.py and sim class {type(sim).__name__} is not "
            f"from a shared base in virtual_microscope.sims.* (got {sim_mod})"
        )


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_sim_json_valid_for_create_sim(backend: str):
    """<name>.sim.json parses as a dict whose keys are accepted by create_sim()."""
    sim_json_path = BACKENDS_DIR / backend / f"{backend}.sim.json"
    data = json.loads(sim_json_path.read_text())
    assert isinstance(data, dict), f"{backend}.sim.json must be a JSON object"

    mod = _import_backend(backend)
    sig = inspect.signature(mod.create_sim)
    accepts_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not accepts_varkw:
        unknown = set(data) - set(sig.parameters)
        assert not unknown, (
            f"{backend}.sim.json has keys not accepted by create_sim(): {unknown}"
        )


# ── 2. BACKEND_INFO schema & sync with sim + .cfg ────────────────────────────


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_backend_info_schema_completeness(backend: str):
    """BACKEND_INFO has all required keys with valid, non-empty types/values."""
    info = getattr(_import_backend(backend), "BACKEND_INFO", None)
    assert isinstance(info, dict), f"{backend}: BACKEND_INFO missing or not a dict"

    missing = REQUIRED_BACKEND_INFO_KEYS - set(info)
    assert not missing, f"{backend}: BACKEND_INFO missing required keys: {sorted(missing)}"

    for str_key in ("description", "specimen", "modality", "instrument_class", "experiment_guide"):
        val = info[str_key]
        assert isinstance(val, str) and val.strip(), (
            f"{backend}: BACKEND_INFO[{str_key!r}] must be a non-empty string"
        )

    assert info["instrument_class"] in VALID_INSTRUMENT_CLASSES, (
        f"{backend}: unknown instrument_class {info['instrument_class']!r}"
    )
    assert isinstance(info["continuous"], bool), (
        f"{backend}: BACKEND_INFO['continuous'] must be bool"
    )

    channels = info["channels"]
    assert isinstance(channels, list) and len(channels) > 0, (
        f"{backend}: BACKEND_INFO['channels'] must be a non-empty list"
    )
    assert all(isinstance(c, str) and c.strip() for c in channels), (
        f"{backend}: BACKEND_INFO['channels'] must contain non-empty strings"
    )

    extra = info["extra_devices"]
    assert isinstance(extra, list), f"{backend}: BACKEND_INFO['extra_devices'] must be a list"
    assert all(isinstance(d, str) and d.strip() for d in extra), (
        f"{backend}: BACKEND_INFO['extra_devices'] must contain non-empty strings"
    )

    de = info["device_effects"]
    assert isinstance(de, dict), f"{backend}: BACKEND_INFO['device_effects'] must be a dict"
    for k, v in de.items():
        assert isinstance(k, str) and k.strip(), f"{backend}: blank device_effects key"
        assert isinstance(v, str) and v.strip(), (
            f"{backend}: device_effects[{k!r}] must be a non-empty string"
        )

    kp = info["key_parameters"]
    assert isinstance(kp, dict) and len(kp) > 0, (
        f"{backend}: BACKEND_INFO['key_parameters'] must be a non-empty dict"
    )
    for k, v in kp.items():
        assert isinstance(k, str) and k.strip(), f"{backend}: blank key_parameters key"
        assert isinstance(v, str) and v.strip(), (
            f"{backend}: key_parameters[{k!r}] must be a non-empty string"
        )


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_backend_info_matches_sim_attributes(backend: str):
    """BACKEND_INFO instrument_class and continuous match the live create_sim() object."""
    info = _import_backend(backend).BACKEND_INFO
    sim = _get_cached_sim(backend)

    assert info["instrument_class"] == getattr(sim, "instrument_class", None), (
        f"{backend}: BACKEND_INFO['instrument_class']={info['instrument_class']!r} != "
        f"sim.instrument_class={getattr(sim, 'instrument_class', None)!r}"
    )
    assert info["continuous"] == bool(getattr(sim, "continuous", False)), (
        f"{backend}: BACKEND_INFO['continuous']={info['continuous']!r} != "
        f"bool(sim.continuous)={bool(getattr(sim, 'continuous', False))!r}"
    )


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_backend_info_matches_cfg(backend: str):
    """BACKEND_INFO channels, extra_devices, and device_effects keys match <name>.cfg."""
    info = _import_backend(backend).BACKEND_INFO
    cfg = _parse_cfg(backend)

    assert set(info["channels"]) == set(cfg["channels"]), (
        f"{backend}: BACKEND_INFO['channels']={info['channels']} != "
        f"cfg Channel presets={cfg['channels']}"
    )
    assert set(info["extra_devices"]) == set(cfg["extra_devices"]), (
        f"{backend}: BACKEND_INFO['extra_devices']={info['extra_devices']} != "
        f"cfg non-core devices={cfg['extra_devices']}"
    )
    cfg_dev_set = set(cfg["devices"])
    bad_effects = [k for k in info["device_effects"] if k not in cfg_dev_set]
    assert not bad_effects, (
        f"{backend}: device_effects keys not loaded in .cfg: {bad_effects} "
        f"(loaded: {cfg['devices']})"
    )


# ── 3. .cfg Core properties (ChannelGroup & AutoShutter) ─────────────────────


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_cfg_core_channel_group_and_autoshutter(backend: str):
    """Every .cfg sets Core,ChannelGroup,Channel and Core,AutoShutter,1 and loads cleanly."""
    cfg = _parse_cfg(backend)
    assert cfg["core_props"].get("ChannelGroup") == "Channel", (
        f"{backend}.cfg missing Property,Core,ChannelGroup,Channel"
    )
    assert cfg["core_props"].get("AutoShutter") == "1", (
        f"{backend}.cfg missing Property,Core,AutoShutter,1"
    )

    prev_bridge = bridge_mod.GLOBAL_BRIDGE
    core = UniMMCore()
    try:
        set_global_bridge(SimulationBridge(_LightweightStubSim()))
        core.loadSystemConfiguration(str(cfg["path"]))
        assert core.getChannelGroup() == "Channel", (
            f"{backend}: core.getChannelGroup() == {core.getChannelGroup()!r}"
        )
        assert core.getAutoShutter() is True, (
            f"{backend}: core.getAutoShutter() == {core.getAutoShutter()!r}"
        )
    finally:
        core.unloadAllDevices()
        bridge_mod.GLOBAL_BRIDGE = prev_bridge


# ── 4. Compound-microscope fluorophores & supports_transmitted ───────────────


@pytest.mark.parametrize(
    "backend",
    [b for b in ALL_BACKENDS if _import_backend(b).BACKEND_INFO.get("instrument_class") == "compound_microscope"],
)
def test_compound_microscope_fluorophores_and_transmitted(backend: str):
    """Every compound_microscope backend exposes valid FPbase SampleFluorophore
    entries and a bool supports_transmitted attribute."""
    sim = _get_cached_sim(backend)
    assert getattr(sim, "instrument_class", None) == "compound_microscope"

    assert isinstance(getattr(sim, "supports_transmitted", None), bool), (
        f"{backend}: compound_microscope sim must define bool supports_transmitted"
    )

    assert callable(getattr(sim, "get_sample_fluorophores", None)), (
        f"{backend}: compound_microscope sim must implement get_sample_fluorophores()"
    )
    fluorophores = sim.get_sample_fluorophores()
    assert len(fluorophores) > 0, (
        f"{backend}: get_sample_fluorophores() returned empty sequence"
    )
    for entry in fluorophores:
        assert isinstance(entry, SampleFluorophore), (
            f"{backend}: expected SampleFluorophore, got {type(entry).__name__}"
        )
        spec = get_fluorophore_spectrum(entry.fluorophore)
        assert spec is not None, (
            f"{backend}: fluorophore {entry.fluorophore!r} not found in FPbase registry"
        )


# ── 5. Voronoi-extension backends active straight out of create_sim() ────────


@pytest.mark.parametrize("backend", VORONOI_EXTENSION_BACKENDS)
def test_voronoi_extensions_active_from_create_sim(backend: str):
    """Voronoi-extension backends must have their reporters/wound active straight
    out of create_sim() (not deferred to setup_*)."""
    sim = _get_cached_sim(backend)
    extra_names = {
        ch.get("name") for ch in getattr(sim, "_extra_channels", {}).values()
    }

    if backend == "fucci":
        assert {"mVenus-Geminin", "mCherry-Cdt1", "H2B-miRFP670"}.issubset(extra_names)
        assert len(getattr(sim, "_step_hooks", [])) >= 1
    elif backend == "fish":
        assert {"fish", "fish-green"}.issubset(extra_names)
    elif backend == "lipid_droplet":
        assert "bodipy" in extra_names
        assert len(getattr(sim, "_step_hooks", [])) >= 1
    elif backend == "stress_granule":
        assert "granule" in extra_names
        assert len(getattr(sim, "_step_hooks", [])) >= 1
    elif backend == "viability":
        assert {"calcein", "pi"}.issubset(extra_names)
    elif backend == "wound_healing":
        assert getattr(sim, "wound_region", None) is not None
        assert getattr(sim, "_wound_mask", None) is not None
        assert sim.get_wound_area() > 0.0


# ── 6. Reset device & class-level reset methods ──────────────────────────────


@pytest.mark.parametrize(
    "backend",
    [b for b in ALL_BACKENDS if "Reset" in _parse_cfg(b)["devices"]],
)
def test_reset_cfg_backends_define_class_reset(backend: str):
    """Every backend whose .cfg loads Reset must define reset_sample or reset
    directly on its sim class (not monkey-patched only in setup_*)."""
    sim = _get_cached_sim(backend)
    sim_cls = type(sim)
    has_cls_reset = callable(getattr(sim_cls, "reset_sample", None)) or callable(
        getattr(sim_cls, "reset", None)
    )
    assert has_cls_reset, (
        f"{backend}: .cfg loads Reset, so {sim_cls.__name__} must define "
        f"reset_sample() or reset() on the class itself"
    )


def test_reset_device_snaps_back_to_zero_for_consecutive_resets():
    """ResetDevice must fire on 0->1 and snap back to state 0 so consecutive
    core.setState('Reset', 1) calls each invoke sim.reset_sample()."""

    class _CountingResetSim:
        def __init__(self) -> None:
            self.resets = 0
            self.state_devices: dict[str, Any] = {}

        def reset_sample(self) -> None:
            self.resets += 1

        def update_state(self, *args: Any, **kwargs: Any) -> None:
            pass

    sim = _CountingResetSim()
    prev_bridge = bridge_mod.GLOBAL_BRIDGE
    core = UniMMCore()
    try:
        set_global_bridge(SimulationBridge(sim))
        core.loadPyDevice("Reset", ResetDevice())
        core.initializeAllDevices()

        assert core.getState("Reset") == 0
        assert core.getStateLabel("Reset") == "Idle"

        core.setState("Reset", 1)
        assert sim.resets == 1
        assert core.getState("Reset") == 0
        assert core.getStateLabel("Reset") == "Idle"

        core.setState("Reset", 1)
        assert sim.resets == 2
        assert core.getState("Reset") == 0
        assert core.getStateLabel("Reset") == "Idle"
    finally:
        core.unloadAllDevices()
        bridge_mod.GLOBAL_BRIDGE = prev_bridge


# ── 7. Wellplate declarative compatibility ───────────────────────────────────


def test_unsupported_wellplate_backends_matches_declarative_metadata():
    """UNSUPPORTED_WELLPLATE_BACKENDS matches declarative wellplate_supported /
    instrument_class across all 34 backends."""
    expected_unsupported: set[str] = set()
    for name in ALL_BACKENDS:
        info = _import_backend(name).BACKEND_INFO
        sim = _get_cached_sim(name)
        sim_cls = type(sim)

        ic = getattr(sim, "instrument_class", info.get("instrument_class"))
        wp_info = info.get("wellplate_supported", True)
        wp_sim = getattr(sim, "wellplate_supported", True)
        wp_cls = getattr(sim_cls, "wellplate_supported", True)

        assert wp_sim == wp_cls, (
            f"{name}: instance wellplate_supported ({wp_sim}) != class ({wp_cls})"
        )
        if ic != "compound_microscope" or wp_info is False or wp_sim is False:
            expected_unsupported.add(name)

    assert set(UNSUPPORTED_WELLPLATE_BACKENDS) == expected_unsupported
    assert set(list_wellplate_backends()) == set(ALL_BACKENDS) - expected_unsupported


# ── 8. No stale references to deleted backends ───────────────────────────────


def test_no_stale_deleted_backend_references():
    """No stale references to deleted backends in base/, devices/, engine/,
    pipeline/, or any BACKEND_INFO dictionary."""
    hits: list[str] = []

    for sub in ("base", "devices", "engine", "pipeline"):
        sub_dir = PKG_ROOT / sub
        if not sub_dir.exists():
            continue
        for py_file in sorted(sub_dir.rglob("*.py")):
            text = py_file.read_text(errors="ignore")
            for ident in DELETED_BACKEND_IDENTIFIERS:
                if ident in text:
                    rel = py_file.relative_to(PKG_ROOT)
                    hits.append(f"{rel}: contains {ident!r}")

    for name in ALL_BACKENDS:
        info_repr = repr(_import_backend(name).BACKEND_INFO)
        for ident in DELETED_BACKEND_IDENTIFIERS:
            if ident in info_repr:
                hits.append(f"backends/{name}/__init__.py BACKEND_INFO: contains {ident!r}")

    assert not hits, "Stale deleted-backend references found:\n" + "\n".join(hits)
