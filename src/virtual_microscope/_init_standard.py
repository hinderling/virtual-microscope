"""Standard device stack initializer — shared by all programmatic setup_* functions.

The single entry point is ``load_cfg(sim, cfg_path)`` which:
  1. Wires the simulation into the global bridge
  2. Loads the backend .cfg (devices, channels, everything)
  3. Installs pixel-size helper
  4. Optionally auto-starts the RealtimeEngine for continuous sims

Usage:
    from virtual_microscope._init_standard import load_cfg
    core = load_cfg(sim, Path(__file__).parent / "bacteria.cfg")
"""

import logging
from pathlib import Path
from typing import Any

from pymmcore_plus.experimental.unicore import StateDevice, UniMMCore

import virtual_microscope.engine.simulation_bridge as bridge_module
from virtual_microscope.engine.simulation_bridge import SimulationBridge, set_global_bridge

logger = logging.getLogger(__name__)


_CORE_ROLE_SETTERS: dict[str, str] = {
    "XYStage": "setXYStageDevice",
    "Focus": "setFocusDevice",
    "Camera": "setCameraDevice",
    "Shutter": "setShutterDevice",
    "SLM": "setSLMDevice",
    "ChannelGroup": "setChannelGroup",
}

_CORE_ROLE_GETTERS: dict[str, str] = {
    "XYStage": "getXYStageDevice",
    "Focus": "getFocusDevice",
    "Camera": "getCameraDevice",
    "Shutter": "getShutterDevice",
    "SLM": "getSLMDevice",
    "ChannelGroup": "getChannelGroup",
}

_PREFERRED_INITIAL_CHANNELS: tuple[str, ...] = (
    "phase-contrast",
    "brightfield",
    "Brightfield",
    "DIC",
    "BF",
)


def _install_unicore_gui_shims(core: UniMMCore) -> None:
    """Install idempotent compatibility shims on ``UniMMCore`` for GUI clients.

    Works around three ``pymmcore-plus`` ``UniMMCore`` issues encountered in
    ``napari-micromanager`` / ``pymmcore-widgets`` (and remains safe/no-op on
    newer ``pymmcore-plus`` versions that fix any of them upstream):

    1. Route ``setProperty("Core", role, dev)`` (and corresponding getters) for
       ``XYStage``, ``Focus``, ``Camera``, ``Shutter``, ``SLM``, and
       ``ChannelGroup`` to their dedicated ``UniMMCore`` methods.
    2. Pre-update ``core._state_cache`` for Python devices (syncing ``State``
       and ``Label`` on ``StateDevice``s, with rollback on error) BEFORE
       ``dev.set_property_value`` emits ``propertyChanged`` so widgets like
       ``PresetsWidget`` / ``ChannelWidget`` read the fresh cached state instead
       of displaying ``<no match>``.
    3. Emit ``exposureChanged`` cleanly AFTER ``UniMMCore.setExposure`` exits
       ``with cam:`` so re-entrant listeners (e.g. ``CoreViewerLink._restart_live``)
       cannot deadlock trying to re-acquire the camera lock, while suppressing
       double emission if upstream ``pymmcore-plus`` already emits it.
    """
    if getattr(core, "_vm_gui_shims_installed", False):
        return

    _orig_set_property = core.setProperty
    _orig_get_property = core.getProperty
    _orig_get_property_from_cache = core.getPropertyFromCache
    _orig_set_state = core.setState
    _orig_set_state_label = core.setStateLabel
    _orig_set_exposure = core.setExposure
    _orig_set_config = core.setConfig
    _orig_set_shutter_open = core.setShutterOpen

    _MISSING = object()

    def _preupdate_cache(
        updates: dict[tuple[str, str], Any],
    ) -> dict[tuple[str, str], Any]:
        cache = getattr(core, "_state_cache", None)
        if cache is None:
            return {}
        previous: dict[tuple[str, str], Any] = {}
        for key, new_val in updates.items():
            previous[key] = cache.get(key, _MISSING)
            cache[key] = new_val
        return previous

    def _rollback_cache(previous: dict[tuple[str, str], Any]) -> None:
        cache = getattr(core, "_state_cache", None)
        if cache is None:
            return
        for key, old_val in previous.items():
            if old_val is _MISSING:
                cache.pop(key, None)
            else:
                cache[key] = old_val

    def _get_property(label: str, propName: str) -> Any:
        if label == "Core":
            getter_name = _CORE_ROLE_GETTERS.get(propName)
            if getter_name is not None:
                return getattr(core, getter_name)()
        return _orig_get_property(label, propName)

    def _get_property_from_cache(deviceLabel: str, propName: str) -> Any:
        if deviceLabel == "Core":
            getter_name = _CORE_ROLE_GETTERS.get(propName)
            if getter_name is not None:
                return getattr(core, getter_name)()
        return _orig_get_property_from_cache(deviceLabel, propName)

    def _set_property(
        label: str, propName: str, propValue: bool | float | int | str
    ) -> None:
        if label == "Core":
            setter_name = _CORE_ROLE_SETTERS.get(propName)
            if setter_name is not None:
                getattr(core, setter_name)(str(propValue))
                return

        pydevices = getattr(core, "_pydevices", None)
        if pydevices is None or label not in pydevices:
            _orig_set_property(label, propName, propValue)
            return

        dev = pydevices[label]
        updates: dict[tuple[str, str], Any] = {(label, propName): propValue}
        if isinstance(dev, StateDevice):
            if propName == "Label":
                label_to_state = getattr(dev, "_label_to_state", None)
                if label_to_state is not None and str(propValue) in label_to_state:
                    updates[(label, "State")] = label_to_state[str(propValue)]
            elif propName == "State":
                state_to_label = getattr(dev, "_state_to_label", None)
                if state_to_label is not None:
                    try:
                        state_int = int(propValue)
                    except (TypeError, ValueError):
                        state_int = None
                    if state_int is not None and state_int in state_to_label:
                        updates[(label, "Label")] = state_to_label[state_int]

        previous = _preupdate_cache(updates)
        try:
            _orig_set_property(label, propName, propValue)
        except Exception:
            _rollback_cache(previous)
            raise

    def _set_state(stateDeviceLabel: str, state: int) -> None:
        pydevices = getattr(core, "_pydevices", None)
        if pydevices is None or stateDeviceLabel not in pydevices:
            _orig_set_state(stateDeviceLabel, state)
            return

        dev = pydevices[stateDeviceLabel]
        updates: dict[tuple[str, str], Any] = {(stateDeviceLabel, "State"): int(state)}
        state_to_label = getattr(dev, "_state_to_label", None)
        if state_to_label is not None and int(state) in state_to_label:
            updates[(stateDeviceLabel, "Label")] = state_to_label[int(state)]

        previous = _preupdate_cache(updates)
        try:
            _orig_set_state(stateDeviceLabel, state)
        except Exception:
            _rollback_cache(previous)
            raise

    def _set_state_label(stateDeviceLabel: str, stateLabel: str) -> None:
        pydevices = getattr(core, "_pydevices", None)
        if pydevices is None or stateDeviceLabel not in pydevices:
            _orig_set_state_label(stateDeviceLabel, stateLabel)
            return

        dev = pydevices[stateDeviceLabel]
        updates: dict[tuple[str, str], Any] = {(stateDeviceLabel, "Label"): stateLabel}
        label_to_state = getattr(dev, "_label_to_state", None)
        if label_to_state is not None and stateLabel in label_to_state:
            updates[(stateDeviceLabel, "State")] = label_to_state[stateLabel]

        previous = _preupdate_cache(updates)
        try:
            _orig_set_state_label(stateDeviceLabel, stateLabel)
        except Exception:
            _rollback_cache(previous)
            raise

    def _set_exposure(*args: Any) -> None:
        if len(args) == 1:
            label = core.getCameraDevice()
            exp_val = float(args[0])
        elif len(args) == 2:
            label = str(args[0])
            exp_val = float(args[1])
        else:
            _orig_set_exposure(*args)
            return

        pydevices = getattr(core, "_pydevices", None)
        if pydevices is None or not label or label not in pydevices:
            _orig_set_exposure(*args)
            return

        cam = pydevices[label]
        emitted = False

        def _mark_emitted(*_a: Any) -> None:
            nonlocal emitted
            emitted = True

        core.events.exposureChanged.connect(_mark_emitted)
        has_ext_flag = hasattr(cam, "_external_exposure_emit")
        prev_ext = getattr(cam, "_external_exposure_emit", False)
        if has_ext_flag:
            cam._external_exposure_emit = True
        try:
            _orig_set_exposure(*args)
        finally:
            if has_ext_flag:
                cam._external_exposure_emit = prev_ext
            try:
                core.events.exposureChanged.disconnect(_mark_emitted)
            except Exception:
                pass

        if not emitted:
            core.events.exposureChanged.emit(label, exp_val)

    def _set_config(groupName: str, configName: str) -> None:
        """Apply multi-property Python presets atomically before emitting signals.

        Prevents intermediate half-applied ``propertyChanged`` events (e.g.
        ``LED`` updated before ``Filter Wheel``) from making ``PresetsWidget``
        flash ``<no match>`` and hijack the channel via unblocked ``removeItem``,
        and ensures ``configSet`` fires only once all properties are applied.
        """
        py_preset = (
            getattr(core, "_py_config_groups", {})
            .get(groupName, {})
            .get(configName)
        )
        if not py_preset or len(py_preset) <= 1:
            _orig_set_config(groupName, configName)
            return

        with (
            core.events.propertyChanged.blocked(),
            core.events.configSet.blocked(),
        ):
            _orig_set_config(groupName, configName)

        # Refresh cache and emit consistent post-apply propertyChanged + configSet
        for (dev, prop), val in py_preset.items():
            try:
                actual = core.getProperty(dev, prop)
            except Exception:
                actual = val
            core.events.propertyChanged.emit(dev, prop, actual)
        core.events.configSet.emit(groupName, configName)

    def _set_shutter_open(*args: Any) -> None:
        """Resolve Python shutter label before delegating (compat for pymmcore-plus <=0.17)."""
        if len(args) == 1:
            label = core.getShutterDevice()
            if not label:
                return
            _orig_set_shutter_open(label, args[0])
            return
        _orig_set_shutter_open(*args)

    core.getProperty = _get_property  # type: ignore[method-assign]
    core.getPropertyFromCache = _get_property_from_cache  # type: ignore[method-assign]
    core.setProperty = _set_property  # type: ignore[method-assign]
    core.setState = _set_state  # type: ignore[method-assign]
    core.setStateLabel = _set_state_label  # type: ignore[method-assign]
    core.setExposure = _set_exposure  # type: ignore[method-assign]
    core.setConfig = _set_config  # type: ignore[method-assign]
    core.setShutterOpen = _set_shutter_open  # type: ignore[method-assign]
    core._vm_gui_shims_installed = True  # type: ignore[attr-defined]


def _ensure_initial_channel(core: UniMMCore) -> None:
    """Apply a valid initial ``Channel`` preset when startup devices don't match one."""
    try:
        groups = core.getAvailableConfigGroups()
    except Exception:
        return
    if "Channel" not in groups:
        return
    try:
        if core.getCurrentConfig("Channel"):
            return
        available = list(core.getAvailableConfigs("Channel"))
    except Exception:
        return
    if not available:
        return

    chosen: str | None = None
    for candidate in _PREFERRED_INITIAL_CHANNELS:
        if candidate in available:
            chosen = candidate
            break
    if chosen is None:
        lower_map = {name.lower(): name for name in available}
        for candidate in _PREFERRED_INITIAL_CHANNELS:
            if candidate.lower() in lower_map:
                chosen = lower_map[candidate.lower()]
                break
    if chosen is None:
        chosen = available[0]

    try:
        core.setConfig("Channel", chosen)
    except Exception:
        logger.debug("Failed to apply initial Channel preset %r", chosen, exc_info=True)


_OBJ_LABEL_FACTORS: dict[str, int] = {
    "10x": 1,
    "20x": 2,
    "40x": 4,
    "100x": 8,
}
_OBJ_STATE_FACTORS: dict[int, int] = {0: 1, 1: 2, 2: 4, 3: 8}


def _install_pixel_size(core: UniMMCore, sim=None, *, bridge=None) -> None:
    """Install getPixelSizeUm() returning correct um/camera-px for current objective.

    Camera always outputs 512x512 px regardless of objective.
    FOV in world px: 10x=512, 20x=256, 40x=128, 100x=64.

    Uses the label-aware mapping ``_OBJ_LABEL_FACTORS`` (falling back to
    ``_OBJ_STATE_FACTORS`` if the objective label is unknown).  When
    ``bridge`` is supplied, ``world_pixel_size_um`` is read dynamically from
    ``bridge.sim`` so hot-swapping samples updates pixel calibration cleanly.
    """
    def _get_pixel_size_um(cached: bool = False) -> float:
        target = bridge.sim if bridge is not None else sim
        world_px_um = (
            float(getattr(target, "world_pixel_size_um", 1.0))
            if target is not None
            else 1.0
        )
        try:
            label = core.getStateLabel("Objective")
            if label in _OBJ_LABEL_FACTORS:
                return world_px_um / _OBJ_LABEL_FACTORS[label]
            obj_state = core.getState("Objective")
            return world_px_um / _OBJ_STATE_FACTORS.get(obj_state, 1)
        except Exception:
            return world_px_um

    core.getPixelSizeUm = _get_pixel_size_um  # type: ignore[method-assign]


def load_cfg(sim, cfg_path: Path, *,
             factory=None,
             factory_kwargs: dict | None = None,
             realtime: bool | None = None,
             time_scale: float = 1.0,
             tick_hz: int = 10,
             idle_timeout: float = 30.0) -> UniMMCore:
    """Load a backend .cfg after pre-creating the simulation with custom params.

    This is the single entry point for programmatic setup_*() calls.
    The .cfg is the sole source of truth for devices and channel definitions.

    Args:
        sim: Simulation backend instance (already created with custom params).
        cfg_path: Path to the backend's .cfg file.
        factory: Optional callable(**kwargs) that creates a new sim instance.
            Used by ``NewExperimentDevice`` for hard-reset (recreate).
        factory_kwargs: Dict of keyword arguments used to create the current
            sim.  Stored so ``recreate_simulation()`` can reproduce it.
        realtime: Whether to auto-start the RealtimeEngine.  ``None`` (default)
            auto-detects from ``sim.continuous``.  ``True`` forces it on,
            ``False`` forces it off.
        time_scale: Simulation time multiplier (1.0 = real-time).
        tick_hz: Background tick rate (steps/second).
        idle_timeout: Seconds without snaps before the engine auto-pauses
            (0 = never pause).

    Returns:
        Configured UniMMCore instance.
    """
    bridge = SimulationBridge(sim, factory=factory)
    if factory_kwargs:
        bridge._factory_kwargs = factory_kwargs
    set_global_bridge(bridge)
    core = UniMMCore()
    core.loadSystemConfiguration(str(cfg_path))
    import weakref
    bridge._core_ref = weakref.ref(core)
    _install_unicore_gui_shims(core)
    _install_pixel_size(core, sim)
    _ensure_initial_channel(core)

    # Auto-start real-time engine for continuous sims
    should_start = realtime if realtime is not None else getattr(sim, 'continuous', False)
    if should_start and hasattr(sim, 'step'):
        from virtual_microscope.engine.realtime import RealtimeEngine
        # Pre-warm the numba-JIT'd physics step BEFORE the RealtimeEngine
        # starts. The engine's background loop calls step() under a shared
        # lock on every tick, so it would JIT-compile step() within ~0.1s
        # of start() regardless -- but if that multi-second compile runs on
        # the engine thread it holds the lock, stalling the first batch of
        # snap_frame() calls (an MDA acquisition then sees its opening
        # frames blocked for several seconds, delivered in a burst).
        # Compiling here -- on the calling thread, before the engine exists
        # -- moves that unavoidable cost to setup so the lock is free when
        # the first snap arrives. Zero net cost: the engine compiles step()
        # anyway. The renderer JIT is deliberately NOT pre-warmed: it only
        # compiles when something snaps, so forcing it here would burn
        # compute on virtual microscopes that are created but never imaged.
        # The first real snap pays the renderer JIT (~1-2s for frame 0),
        # which is acceptable -- it's a slow first frame, not a stall.
        try:
            sim.step(0.0)
        except Exception:
            logger.debug("step() pre-warm failed (non-fatal)", exc_info=True)

        engine = RealtimeEngine(sim, time_scale=time_scale,
                                tick_hz=tick_hz, idle_timeout=idle_timeout,
                                bridge=bridge)
        engine.patch_snap_frame()
        engine.start()
        bridge._engine = engine
        logger.info("RealtimeEngine auto-started for %s (tick_hz=%d, idle_timeout=%.0fs)",
                    type(sim).__name__, tick_hz, idle_timeout)

    return core
