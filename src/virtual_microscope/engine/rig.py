"""MicroscopeRig — Modular, sample-independent hardware microscope controller.

Decouples physical microscope hardware (defined in reusable Micro-Manager
``.cfg`` files under ``virtual_microscope/rigs/``) from biological simulation
samples. Multiple ``MicroscopeRig`` instances can coexist simultaneously in the
same Python process with fully independent stages, Z-focus, cameras, LEDs,
filter wheels, condensers, SLMs, and mounted samples.

Example::

    from virtual_microscope.engine.rig import MicroscopeRig, list_rig_presets
    from virtual_microscope.backends.bacteria import create_sim as create_bacteria

    rig = MicroscopeRig.from_preset("inverted_widefield")
    blank = rig.snap_channel("Brightfield")  # empty stage works cleanly

    sim = create_bacteria(n_cells=40, seed=42)
    core = rig.mount(sim)
    bf = rig.snap_channel("Brightfield")
    gfp = rig.snap_channel("GFP")

    rig.unmount()
    rig.close()
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from pathlib import Path
from typing import Any
import uuid
import weakref

import numpy as np
from pymmcore_plus import DeviceType
from pymmcore_plus.experimental.unicore import UniMMCore

from virtual_microscope.engine.simulation_bridge import (
    BRIDGE_REGISTRY,
    SimulationBridge,
    use_loading_bridge,
)

logger = logging.getLogger(__name__)

RIGS_DIR: Path = Path(__file__).resolve().parent.parent / "rigs"

_OBJ_LABEL_FACTORS: dict[str, int] = {
    "10x": 1,
    "20x": 2,
    "40x": 4,
    "100x": 8,
}
_OBJ_STATE_FACTORS: dict[int, int] = {0: 1, 1: 2, 2: 4, 3: 8}


def list_rig_presets() -> list[str]:
    """Return sorted names of built-in hardware rig presets in ``rigs/``."""
    if not RIGS_DIR.is_dir():
        return []
    return sorted(p.stem for p in RIGS_DIR.glob("*.cfg"))


def get_rig_cfg_path(name: str) -> Path:
    """Resolve a built-in rig preset name (with or without ``.cfg``) to its path."""
    stem = name[:-4] if name.endswith(".cfg") else name
    cfg_path = RIGS_DIR / f"{stem}.cfg"
    if not cfg_path.is_file():
        available = list_rig_presets()
        raise ValueError(
            f"Unknown microscope rig preset {name!r}. "
            f"Available presets: {available}"
        )
    return cfg_path


@dataclass(frozen=True)
class RigCapabilities:
    """Structured summary of a hardware rig's optical and mechanical capabilities.

    Supports both attribute access (``caps.has_slm``) and dict-style lookup
    (``caps["has_slm"]``, ``caps.to_dict()``) for ergonomic integration with
    compatibility checks and experiment planners.
    """

    has_epi: bool
    has_transmitted: bool
    has_filter_wheel: bool
    has_slm: bool
    has_xy: bool
    has_z: bool
    has_shutter: bool
    has_temperature: bool
    has_perfusion: bool
    has_fluidics: bool
    condenser_modes: tuple[str, ...]
    epi_lines: tuple[str, ...]
    filters: tuple[str, ...]
    objectives: tuple[str, ...]
    channels: tuple[str, ...]
    device_names: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict representation of the capabilities."""
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.__dataclass_fields__

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return self.__dataclass_fields__.keys()

    def items(self):
        return self.to_dict().items()


def _install_dynamic_pixel_size(core: UniMMCore, bridge: SimulationBridge) -> None:
    """Install ``core.getPixelSizeUm()`` reading calibration from the mounted sample."""

    def _get_pixel_size_um(cached: bool = False) -> float:
        sim = bridge.sim
        world_px_um = float(getattr(sim, "world_pixel_size_um", 1.0)) if sim is not None else 1.0
        try:
            label = core.getStateLabel("Objective")
            if label in _OBJ_LABEL_FACTORS:
                return world_px_um / _OBJ_LABEL_FACTORS[label]
            obj_state = core.getState("Objective")
            return world_px_um / _OBJ_STATE_FACTORS.get(obj_state, 1)
        except Exception:
            return world_px_um

    core.getPixelSizeUm = _get_pixel_size_um  # type: ignore[method-assign]


class MicroscopeRig:
    """Self-contained virtual microscope hardware rig with hot-swappable samples.

    Each ``MicroscopeRig`` owns a private ``UniMMCore`` and a private rig-scoped
    ``SimulationBridge``; its devices never interfere with ``GLOBAL_BRIDGE`` or
    with other ``MicroscopeRig`` instances in the same process.
    """

    def __init__(
        self,
        core: UniMMCore,
        bridge: SimulationBridge,
        cfg_path: Path,
        *,
        name: str | None = None,
        registry_id: str | None = None,
    ) -> None:
        self._core = core
        self._bridge = bridge
        self._cfg_path = Path(cfg_path).resolve()
        self._name = name or self._cfg_path.stem
        self._registry_id = registry_id or f"{self._name}:{uuid.uuid4().hex[:8]}"
        self._closed = False
        BRIDGE_REGISTRY[self._registry_id] = bridge

    @classmethod
    def from_cfg(
        cls,
        cfg_path: str | Path,
        *,
        name: str | None = None,
    ) -> "MicroscopeRig":
        """Load a microscope hardware rig from a Micro-Manager ``.cfg`` file."""
        resolved = Path(cfg_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Hardware rig config not found: {resolved}")

        bridge = SimulationBridge(microscope_sim=None)
        core = UniMMCore()
        with use_loading_bridge(bridge):
            core.loadSystemConfiguration(str(resolved))

        bridge._core_ref = weakref.ref(core)
        _install_dynamic_pixel_size(core, bridge)

        return cls(core=core, bridge=bridge, cfg_path=resolved, name=name)

    @classmethod
    def from_preset(cls, name: str) -> "MicroscopeRig":
        """Load one of the standard built-in hardware rigs from ``rigs/``."""
        cfg_path = get_rig_cfg_path(name)
        return cls.from_cfg(cfg_path, name=cfg_path.stem)

    # ── Introspection properties ─────────────────────────────────────────

    @property
    def core(self) -> UniMMCore:
        """The rig's private ``UniMMCore`` instance."""
        return self._core

    @property
    def bridge(self) -> SimulationBridge:
        """The rig's private rig-scoped ``SimulationBridge``."""
        return self._bridge

    @property
    def sample(self) -> Any | None:
        """Currently mounted simulation sample, or ``None`` if stage is empty."""
        return self._bridge.sim

    @property
    def cfg_path(self) -> Path:
        """Path to the hardware ``.cfg`` file this rig was loaded from."""
        return self._cfg_path

    @property
    def name(self) -> str:
        """Human-readable rig name (preset stem or custom name)."""
        return self._name

    @property
    def devices(self) -> dict[str, str]:
        """Mapping of loaded device label -> Micro-Manager device type name."""
        result: dict[str, str] = {}
        for label in self._core.getLoadedDevices():
            if label == "Core":
                continue
            try:
                dtype = self._core.getDeviceType(label)
                type_name = getattr(dtype, "name", str(dtype))
            except Exception:
                type_name = "Unknown"
            result[label] = type_name
        return result

    @property
    def channels(self) -> list[str]:
        """Available presets in the active channel config group."""
        group = self._get_channel_group()
        if not group:
            return []
        try:
            return list(self._core.getAvailableConfigs(group))
        except Exception:
            return []

    @property
    def capabilities(self) -> RigCapabilities:
        """Structured hardware capability summary for this rig."""
        loaded = set(self.devices.keys())

        def _allowed_labels(dev_name: str) -> tuple[str, ...]:
            if dev_name not in loaded:
                return ()
            try:
                return tuple(self._core.getAllowedPropertyValues(dev_name, "Label"))
            except Exception:
                return ()

        epi_labels = _allowed_labels("EpiLED")
        legacy_led_labels = _allowed_labels("LED")
        trans_labels = _allowed_labels("TransmittedLED")

        if epi_labels:
            epi_lines = tuple(lbl for lbl in epi_labels if lbl != "Off")
        elif legacy_led_labels:
            epi_lines = tuple(
                lbl for lbl in legacy_led_labels if lbl not in ("Off", "WHITE")
            )
        else:
            epi_lines = ()

        has_epi = bool(epi_lines)
        has_transmitted = bool(
            any(lbl != "Off" for lbl in trans_labels)
            or "WHITE" in legacy_led_labels
        )

        slm_device = ""
        try:
            slm_device = self._core.getSLMDevice() or ""
        except Exception:
            pass
        has_slm = bool(slm_device) or any(
            self._safe_device_type(d) == DeviceType.SLM for d in loaded
        )

        has_xy = bool(self._safe_core_device("getXYStageDevice"))
        has_z = bool(self._safe_core_device("getFocusDevice"))
        has_shutter = bool(self._safe_core_device("getShutterDevice"))

        return RigCapabilities(
            has_epi=has_epi,
            has_transmitted=has_transmitted,
            has_filter_wheel="Filter Wheel" in loaded,
            has_slm=has_slm,
            has_xy=has_xy,
            has_z=has_z,
            has_shutter=has_shutter,
            has_temperature="Temperature" in loaded,
            has_perfusion="Perfusion" in loaded,
            has_fluidics="Fluidics" in loaded,
            condenser_modes=_allowed_labels("Condenser"),
            epi_lines=epi_lines,
            filters=_allowed_labels("Filter Wheel"),
            objectives=_allowed_labels("Objective"),
            channels=tuple(self.channels),
            device_names=tuple(sorted(loaded)),
        )

    # ── Sample mounting / hot-swapping ───────────────────────────────────

    def mount(
        self,
        sample: Any,
        *,
        realtime: bool = False,
        time_scale: float = 1.0,
        tick_hz: int = 10,
        idle_timeout: float = 30.0,
    ) -> UniMMCore:
        """Mount (or hot-swap) a biological sample onto this hardware rig.

        Hardware state (XY stage position, Z focus, objective, illumination,
        filter wheel, condenser, temperature, perfusion) is preserved across
        sample swaps and synced onto the newly mounted ``sample``.

        If ``sample`` defines an ``on_mount(rig)`` hook, it is called after
        hardware synchronization completes.

        Returns the rig's ``UniMMCore`` instance for immediate imaging.
        """
        if self._closed:
            raise RuntimeError("Cannot mount a sample onto a closed MicroscopeRig.")

        # Notify previous sample if it defines an unmount hook
        prev_sample = self._bridge.sim
        if prev_sample is not None and prev_sample is not sample:
            on_unmount = getattr(prev_sample, "on_unmount", None)
            if callable(on_unmount):
                on_unmount(self)

        # Ensure bridge has the exact current XY/Z positions from hardware devices
        if self._safe_core_device("getXYStageDevice"):
            try:
                x, y = self._core.getXYPosition()
                self._bridge._stage_xy = (float(x), float(y))
            except Exception:
                pass
        if self._safe_core_device("getFocusDevice"):
            try:
                z = self._core.getPosition()
                self._bridge._focus_z = float(z)
            except Exception:
                pass

        # Attach sample and sync all hardware state onto it
        self._bridge.attach_sample(
            sample,
            realtime=realtime,
            time_scale=time_scale,
            tick_hz=tick_hz,
            idle_timeout=idle_timeout,
        )

        # Sync Camera ROI safety if new sample has a smaller viewport
        self._sync_camera_for_sample(sample)

        try:
            self._core.updateSystemStateCache()
        except Exception:
            pass

        # Optional sample lifecycle hook
        on_mount = getattr(sample, "on_mount", None)
        if callable(on_mount):
            on_mount(self)

        return self._core

    def unmount(self) -> Any:
        """Detach and return the currently mounted sample, leaving the rig intact."""
        current = self._bridge.sim
        if current is not None:
            on_unmount = getattr(current, "on_unmount", None)
            if callable(on_unmount):
                on_unmount(self)
        return self._bridge.detach_sample()

    # ── Convenience acquisition ──────────────────────────────────────────

    def snap_channel(
        self,
        channel_name: str,
        exposure: float | None = None,
    ) -> np.ndarray:
        """Select a ``Channel`` preset, optionally set exposure, snap, and return image."""
        if self._closed:
            raise RuntimeError("Cannot snap from a closed MicroscopeRig.")
        group = self._get_channel_group()
        available = self.channels
        if not group or channel_name not in available:
            raise ValueError(
                f"Channel {channel_name!r} is not defined on rig {self._name!r}. "
                f"Available channels: {available}"
            )
        self._core.setConfig(group, channel_name)
        if exposure is not None:
            self._core.setExposure(float(exposure))
        self._core.snapImage()
        return self._core.getImage()

    # ── Cleanup / context manager ────────────────────────────────────────

    def close(self) -> None:
        """Stop any RealtimeEngine, detach sample, and unload rig devices."""
        if self._closed:
            return
        self._closed = True
        try:
            self.unmount()
        finally:
            BRIDGE_REGISTRY.pop(self._registry_id, None)
            try:
                self._core.unloadAllDevices()
            except Exception:
                logger.debug("close(): unloadAllDevices failed", exc_info=True)

    def __enter__(self) -> "MicroscopeRig":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __repr__(self) -> str:
        sample_name = type(self.sample).__name__ if self.sample is not None else "empty"
        return (
            f"MicroscopeRig(name={self._name!r}, sample={sample_name}, "
            f"channels={len(self.channels)})"
        )

    # ── Internal helpers ─────────────────────────────────────────────────

    def _get_channel_group(self) -> str:
        try:
            group = self._core.getChannelGroup()
            if group:
                return group
        except Exception:
            pass
        try:
            groups = self._core.getAvailableConfigGroups()
            if "Channel" in groups:
                return "Channel"
        except Exception:
            pass
        return ""

    def _safe_core_device(self, getter_name: str) -> str:
        try:
            return getattr(self._core, getter_name)() or ""
        except Exception:
            return ""

    def _safe_device_type(self, label: str) -> DeviceType | None:
        try:
            return self._core.getDeviceType(label)
        except Exception:
            return None

    def _sync_camera_for_sample(self, sample: Any) -> None:
        """Ensure Camera ROI stays within bounds of the newly mounted sample."""
        cam_label = self._safe_core_device("getCameraDevice")
        if not cam_label:
            return
        vw = int(getattr(sample, "viewport_width", 512))
        vh = int(getattr(sample, "viewport_height", 512))
        try:
            x, y, w, h = self._core.getROI()
            if x + w > vw or y + h > vh:
                self._core.clearROI()
        except Exception:
            pass
