"""SimulationBridge — connects pymmcore device adapters to simulation backends.

The bridge is a singleton (GLOBAL_BRIDGE) that all device adapters reference.
Swap it to swap the entire simulated sample without reloading devices.

All simulation backends must implement:
  - snap_frame(mask=None, exposure=1.0, intensity=1.0) -> np.ndarray
  - camera_offset: np.ndarray  (x, y) rendering origin
  - state_devices: dict        {name: {state, label}}
  - set_focal_plane(z: float)
  - viewport_width, viewport_height: int
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import logging
import threading
import weakref
from typing import Iterator, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Singleton — legacy device adapters read GLOBAL_BRIDGE when not bound to a rig.
GLOBAL_BRIDGE = None

# Rig-scoped bridge contextvar: set during MicroscopeRig.from_cfg() while
# UniMMCore.loadSystemConfiguration() instantiates devices on the loading thread.
# Every device captures get_loading_bridge() in __init__(); when None (legacy
# load_cfg() or direct loadSystemConfiguration()), devices fall back to GLOBAL_BRIDGE.
_LOADING_BRIDGE: contextvars.ContextVar[Optional["SimulationBridge"]] = (
    contextvars.ContextVar("_LOADING_BRIDGE", default=None)
)

# Registry of active rig-scoped bridges (keyed by rig id / name).
BRIDGE_REGISTRY: dict[str, "SimulationBridge"] = {}


def get_loading_bridge() -> Optional["SimulationBridge"]:
    """Return the SimulationBridge currently being bound during .cfg loading, or None."""
    return _LOADING_BRIDGE.get()


@contextlib.contextmanager
def use_loading_bridge(bridge: "SimulationBridge") -> Iterator["SimulationBridge"]:
    """Bind all devices instantiated within this block to ``bridge``."""
    token = _LOADING_BRIDGE.set(bridge)
    try:
        yield bridge
    finally:
        _LOADING_BRIDGE.reset(token)


def resolve_bridge(bound_bridge: Optional["SimulationBridge"]) -> Optional["SimulationBridge"]:
    """Resolve a device's bridge: rig-scoped first, then legacy GLOBAL_BRIDGE."""
    return bound_bridge if bound_bridge is not None else GLOBAL_BRIDGE

# Event set by SimServer.initialize() when GLOBAL_BRIDGE is ready.
# State devices wait on this during their own initialize() so they can push
# initial state to the bridge even when initializeAllDevices() runs in parallel.
bridge_ready = threading.Event()


class BudgetExceededError(RuntimeError):
    """Raised by ``SimulationBridge.snap()`` when the cumulative exposure
    or bleach budget has been exceeded.

    Subclass of RuntimeError so existing test scenarios (which never set
    a budget) keep passing — only scenarios that opt in via
    ``set_dose_budget()`` ever see this raised. Mandal 2025
    sleepwalking-mode prevention: the simulator stops the agent before
    they bleach the sample beyond recovery.
    """


class SimulationBridge:
    """Bridge between pymmcore device adapters and simulation backends.

    Acts as a duck-typed façade: any sim with snap_frame(), set_focal_plane(),
    camera_offset, state_devices, viewport_width/height is compatible.
    """

    # Half-width of the base 10x render in µm (512 px at 1 µm/px).
    _BASE_HALF = 256

    # Backends whose viewport renderers intentionally pan unclamped beyond
    # [0, width] x [0, height] (showing clean medium/glass around the specimen).
    # New backends can declare ``free_pan = True`` directly on their Sim class.
    _FREE_PAN_SIM_CLASSES: frozenset[str] = frozenset({
        "BacteriaSim",
        "BloodSmearSim",
        "HistologySim",
        "OrganoidSim",
        "ScatteredCellSim",
        "SpheroidSim",
        "SPTSim",
        "VolvoxSim",
    })

    def __init__(self, microscope_sim=None, factory=None) -> None:
        self._sim = microscope_sim
        self._current_slm_mask = None
        self._engine = None  # RealtimeEngine, set by load_cfg / SimServer / attach_sample
        self._slm_processor = None  # lazy-init SLMProcessor
        self._factory = factory  # callable(**kw) -> new sim instance
        self._factory_kwargs: dict = {}  # params used to create current sim

        # Rig-level hardware state cache — persisted across unmounted state and
        # hot-swapped samples so stage XY, Z focus, objective, illumination, and
        # contrast settings stay intact when mounting/unmounting samples.
        self._state_devices: dict[str, dict] = {}
        self._has_legacy_led: bool = False
        self._stage_xy: tuple[float, float] = (0.0, 0.0)
        self._stage_device_ref = None  # weakref to bound SimStageDevice, if any
        self._focus_z: float = 0.0
        self._default_viewport: tuple[int, int] = (512, 512)
        self._empty_rng = np.random.default_rng(0)

        if self._sim is not None:
            try:
                self._sim._rig_bridge = self
            except Exception:
                pass

        # Bleach / exposure budget watchdog (Mandal 2025 sleepwalking-mode
        # prevention). Defaults are infinity so existing scenarios keep
        # passing byte-equivalent. Scenarios opt in by calling
        # ``set_dose_budget(exposure_ms=…, bleach_dose=…)`` after sim
        # creation. On exceed: raises BudgetExceededError. Counters are
        # surfaced as Camera virtual properties for agent visibility.
        self._cum_exposure_ms: float = 0.0
        self._cum_bleach_dose: float = 0.0
        self._budget_exposure_ms: float = float("inf")
        self._budget_bleach_dose: float = float("inf")
        # Per-frame deltas — populated on every snap() so agents can
        # query the dose contributed by THE LAST frame (Mahecic 2022,
        # Jackson 2009 event-driven scoring).
        self._last_frame_exposure_ms: float = 0.0
        self._last_frame_bleach_dose: float = 0.0
        self._last_frame_coverage: float = 1.0
        # One-shot pixel-acquisition mask (Ye 2025 sparse scanning).
        # When set, the next ``snap()`` consumes it: zeros unselected
        # pixels in the output AND scales dose accounting by coverage.
        # Cleared after each snap — re-arm by calling
        # ``set_pixel_mask`` again. Mirrors the Reset device pattern.
        self._next_pixel_mask: Optional[np.ndarray] = None
        self._budget_on_exceed: str = "raise"  # "raise" | "warn"
        # Stim-step dose: per-bridge-step bleach charge when the SLM
        # mask is active (Vicidomini 2018 STED bleach budgeting; Mahecic
        # 2022 event-driven dose accounting). Defaults to 0.0 — every
        # MPC scenario before this mechanic shipped (ch624 / ch628 /
        # ch629) treats bridge.step as bleach-free, which is the
        # current contract. Scenarios opt in by calling
        # ``set_stim_step_dose(d)`` and counters charge ``d × dt`` per
        # step where SLM is active.
        self._stim_step_dose: float = 0.0
        self._last_step_bleach_dose: float = 0.0
        # Sample drift on light-sheet alignment axes (McDole 2018 active
        # imaging). When non-zero, a hidden drift vector accumulates per
        # bridge.step and per snap, additively biasing the effective
        # LightSheetY / LightSheetTiltX / LightSheetTiltY offsets so the
        # alignment optimum walks under the agent's feet between snaps.
        # Defaults to 0.0 = no drift (backwards-compatible; ch664/665
        # remain byte-equivalent).
        self._drift_dy_per_step: float = 0.0
        self._drift_dtx_per_step: float = 0.0
        self._drift_dty_per_step: float = 0.0
        self._cum_drift_dy: float = 0.0
        self._cum_drift_dtx: float = 0.0
        self._cum_drift_dty: float = 0.0

    @property
    def sim(self):
        """Direct access to the underlying simulation object."""
        return self._sim

    def set_pixel_mask(self, mask: Optional[np.ndarray]) -> None:
        """Arm a one-shot pixel-acquisition mask for the *next* snap.

        Maps to Ye 2025 (uncertainty-driven adaptive scanning) /
        Jackson 2009 / Kandel 2023 sparse-scanning archetypes. When
        the next ``snap()`` runs, it zeros pixels not selected by the
        mask AND scales dose accounting by coverage so a 25%-coverage
        frame charges 25% of the bleach dose. Mask is consumed and
        cleared on that snap; pass ``None`` (or just take another
        snap) to disarm.

        ``mask`` must be a 2D boolean (or 0/1) array matching the
        camera viewport shape. Shape mismatch raises ValueError on
        the next snap().
        """
        self._next_pixel_mask = mask

    def _snap_empty_stage(
        self,
        exposure: float,
        brightness: float,
        gain: float = 1.0,
    ) -> np.ndarray:
        """Render a realistic blank frame when no sample is mounted on the stage.

        - If top TransmittedLED (or legacy WHITE LED) is ON and condenser is not
          Darkfield: bright Köhler-illuminated blank glass field with subtle
          radial vignetting and camera noise.
        - If Condenser is Darkfield, or only EpiLED is ON, or all illumination is
          OFF (or shutter closed): dark sCMOS read-noise floor.
        """
        h, w = self._default_viewport
        trans = self._state_devices.get("TransmittedLED", {})
        epi = self._state_devices.get("EpiLED", {})
        condenser = self._state_devices.get("Condenser", {}).get("label", "Brightfield")

        trans_label = trans.get("label", "Off")
        trans_on = trans_label not in ("Off", "", None)
        trans_power = float(trans.get("power", 100.0)) / 100.0 if trans_on else 0.0

        if not trans_on and self._has_legacy_led:
            legacy_label = self._state_devices.get("LED", {}).get("label", "Off")
            if legacy_label == "WHITE":
                trans_on = True
                trans_power = 1.0

        epi_label = epi.get("label", "Off")
        epi_on = epi_label not in ("Off", "", None)
        epi_power = float(epi.get("power", 100.0)) / 100.0 if epi_on else 0.0

        exp_scale = max(0.0, float(exposure)) / 50.0
        eff_bright = max(0.0, float(brightness))

        if trans_on and trans_power > 0.0 and eff_bright > 0.0 and condenser != "Darkfield":
            # Realistic vignetted blank Köhler brightfield lamp field
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
            r2 = ((xx - cx) / max(cx, 1.0)) ** 2 + ((yy - cy) / max(cy, 1.0)) ** 2
            vignette = np.clip(1.0 - 0.14 * r2, 0.65, 1.0)
            base_level = 205.0 * exp_scale * eff_bright * trans_power
            frame = base_level * vignette
            noise = self._empty_rng.normal(0.0, 1.5, size=(h, w)).astype(np.float32)
            frame = frame + noise
        else:
            # Empty stage in epi-fluorescence, darkfield, or lights-off:
            # dark sCMOS read-noise floor + tiny glass autofluorescence if epi ON.
            dark_floor = 5.0
            if epi_on and epi_power > 0.0 and eff_bright > 0.0:
                dark_floor += 2.0 * epi_power * eff_bright * min(exp_scale, 4.0)
            elif trans_on and condenser == "Darkfield" and eff_bright > 0.0:
                dark_floor += 3.0 * trans_power * eff_bright * min(exp_scale, 4.0)
            noise = self._empty_rng.normal(0.0, 1.8, size=(h, w)).astype(np.float32)
            frame = np.full((h, w), dark_floor, dtype=np.float32) + noise

        if gain != 1.0:
            frame = frame * float(gain)
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)

    def snap(self, exposure: float, brightness: float, gain: float = 1.0,
             pixel_mask: Optional[np.ndarray] = None,
             **kwargs) -> np.ndarray:
        # Advance hidden sample drift before the snap renders, so the
        # snapped frame reflects the post-drift effective alignment.
        self._advance_drift(n_steps=1.0)
        if self._sim is None:
            img = self._snap_empty_stage(
                exposure=exposure, brightness=brightness, gain=gain
            )
            gain = 1.0  # already applied inside _snap_empty_stage
        else:
            slm_mask = self.get_slm_mask()
            img = self._sim.snap_frame(mask=slm_mask, exposure=exposure,
                                       intensity=brightness, **kwargs)
        # Pull the bridge-armed pixel_mask if no kwarg was passed.
        # One-shot semantics: clear after consumption.
        if pixel_mask is None and self._next_pixel_mask is not None:
            pixel_mask = self._next_pixel_mask
            self._next_pixel_mask = None
        # Analog gain: amplifies signal AND noise (electronic amplification).
        if gain != 1.0:
            # Saturate at the full well of the frame's own type: plate reader wells are uint16.
            if np.issubdtype(img.dtype, np.integer):
                top = np.iinfo(img.dtype).max
                img = np.clip(img.astype(np.float32) * gain, 0, top).astype(img.dtype)
            else:
                img = img * float(gain)

        # Pixel-uncertainty / sparse-scanning support (Ye 2025, Jackson
        # 2009, Kandel 2023). When pixel_mask is provided, unselected
        # pixels are zeroed in the output AND dose accounting scales
        # by coverage so 25%-coverage frames cost 25% of the bleach.
        coverage = 1.0
        if pixel_mask is not None:
            pm = np.asarray(pixel_mask)
            if pm.shape[:2] != img.shape[:2]:
                raise ValueError(
                    f"pixel_mask shape {pm.shape} does not match "
                    f"frame shape {img.shape}")
            pm_bool = pm.astype(bool)
            coverage = float(pm_bool.mean())
            # Zero unselected pixels in the output (uint8-friendly).
            if img.ndim == 3 and pm_bool.ndim == 2:
                pm_bool = pm_bool[:, :, None]
            img = np.where(pm_bool, img, 0).astype(img.dtype)
        self._last_frame_coverage = coverage

        # Dose-budget watchdog. Increment cumulative counters and check
        # against the published budgets. Cheap when budgets are inf
        # (the default) — just two float adds + two finite-comparisons.
        # Coverage scaling: a 25%-coverage frame contributes 25% of the
        # exposure-time + bleach-dose accounting.
        eff_exposure = float(exposure) * coverage
        self._cum_exposure_ms += eff_exposure
        self._last_frame_exposure_ms = eff_exposure
        # Estimated bleach dose: exposure × brightness × per-pipeline
        # photobleach_rate × per-fluorophore bleach_kx. Pulls from the
        # active mode's pipeline if present; otherwise approximates
        # as exposure × brightness. Per-fluorophore kx (Weigert 2018 /
        # Durand 2018) is fetched via sim._active_fluorophore() —
        # mRFP1 bleaches 2× EGFP, DAPI 0.3× — so dose accounting
        # tracks the realistic per-channel cost rather than treating
        # all fluorophores as equally bleach-prone.
        try:
            mode = getattr(self._sim, "mode", 0)
            pipe = self._sim._pipeline.get(mode) if hasattr(self._sim, "_pipeline") else None
            rate = float(getattr(pipe, "photobleach_rate", 0.0)) if pipe else 0.0
        except Exception:
            rate = 0.0
        try:
            fluor = (self._sim._active_fluorophore()
                     if hasattr(self._sim, "_active_fluorophore") else None)
            kx = float(fluor.bleach_kx) if fluor is not None else 1.0
        except Exception:
            kx = 1.0
        frame_bleach = eff_exposure * float(brightness) * max(rate, 1e-6) * kx
        self._cum_bleach_dose += frame_bleach
        self._last_frame_bleach_dose = frame_bleach

        if (self._cum_exposure_ms > self._budget_exposure_ms or
                self._cum_bleach_dose > self._budget_bleach_dose):
            msg = (f"Dose budget exceeded: cum_exposure_ms="
                   f"{self._cum_exposure_ms:.1f} (limit "
                   f"{self._budget_exposure_ms:.1f}), cum_bleach_dose="
                   f"{self._cum_bleach_dose:.4f} (limit "
                   f"{self._budget_bleach_dose:.4f}). Mandal 2025 "
                   f"sleepwalking-mode prevention.")
            if self._budget_on_exceed == "raise":
                raise BudgetExceededError(msg)
            elif self._budget_on_exceed == "warn":
                import warnings
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

        return img

    def set_dose_budget(self, exposure_ms: float = float("inf"),
                         bleach_dose: float = float("inf"),
                         on_exceed: str = "raise") -> None:
        """Set cumulative-snap budgets enforced by ``snap()``.

        Defaults to infinity = no enforcement (backwards-compatible).
        Scenarios opt in by calling this after sim creation:

            bridge.set_dose_budget(exposure_ms=5000, bleach_dose=0.5)

        ``on_exceed``:
          - ``"raise"`` (default): raise BudgetExceededError on next snap
          - ``"warn"``: issue a RuntimeWarning, allow the snap

        Resets the cumulative counters to 0 — call once at scenario start.
        """
        self._budget_exposure_ms = float(exposure_ms)
        self._budget_bleach_dose = float(bleach_dose)
        self._budget_on_exceed = on_exceed
        self._cum_exposure_ms = 0.0
        self._cum_bleach_dose = 0.0
        self._last_frame_exposure_ms = 0.0
        self._last_frame_bleach_dose = 0.0
        self._last_step_bleach_dose = 0.0

    def set_sample_drift_rate(self, dy: float = 0.0,
                              dtx: float = 0.0,
                              dty: float = 0.0) -> None:
        """Configure hidden sample drift on the LightSheet alignment axes.

        Drift accumulates one step per ``snap()``, additively biasing
        the effective LightSheetY / LightSheetTiltX / LightSheetTiltY
        offsets so the alignment optimum walks under the agent's feet
        between snaps (McDole 2018 mouse-embryo adaptive imaging —
        the "optimum moves while you image" abstraction). Each snap
        is the unit of drift progress; non-snap clock-time does not
        advance drift (the agent-facing ``bridge.step`` RPC was
        retired separately).

        Drift values are normalised offset-units per simulation step
        (matching the LightSheet device offset space [-1, +1]); a
        rate of 0.05 dy means after 20 steps the effective Y-offset
        has drifted by +1.0 (one full quantised step).

        Resets cumulative counters to 0. Call once at scenario start
        AFTER device initialisation (in generate(), pre-serve).

        Defaults to 0.0 = no drift (backwards-compat: ch664/665
        snaps remain byte-equivalent).
        """
        self._drift_dy_per_step = float(dy)
        self._drift_dtx_per_step = float(dtx)
        self._drift_dty_per_step = float(dty)
        self._cum_drift_dy = 0.0
        self._cum_drift_dtx = 0.0
        self._cum_drift_dty = 0.0

    def _advance_drift(self, n_steps: float = 1.0) -> None:
        """Advance the cumulative drift on each axis by n_steps."""
        if (self._drift_dy_per_step == 0.0
                and self._drift_dtx_per_step == 0.0
                and self._drift_dty_per_step == 0.0):
            return  # identity short-circuit
        self._cum_drift_dy += self._drift_dy_per_step * n_steps
        self._cum_drift_dtx += self._drift_dtx_per_step * n_steps
        self._cum_drift_dty += self._drift_dty_per_step * n_steps

    def get_effective_lightsheet_offsets(self) -> tuple:
        """Return (dy, dtx, dty) = device offset + cumulative drift.

        Used by the renderer hook in SimBase via ``_active_lightsheet_
        offsets``; backwards-compatible (returns zeros if no drift +
        no devices).
        """
        sim = self._sim
        if sim is None or not hasattr(sim, "_active_lightsheet_offsets"):
            return (self._cum_drift_dy, self._cum_drift_dtx,
                    self._cum_drift_dty)
        device_dy, device_dtx, device_dty = sim._active_lightsheet_offsets()
        return (device_dy + self._cum_drift_dy,
                device_dtx + self._cum_drift_dtx,
                device_dty + self._cum_drift_dty)

    def set_stim_step_dose(self, dose_per_step: float) -> None:
        """Vestigial config setter — kept so old scenarios that call it
        during ``generate()`` don't crash on import. The corresponding
        per-step bleach charging path was removed when the agent-facing
        ``bridge.step`` RPC was retired (transferability fix). New
        scenarios should not rely on this; per-step stim cost belongs on
        a proper illumination device.
        """
        self._stim_step_dose = float(dose_per_step)

    def _slm_active(self) -> bool:
        """True iff the current SLM mask has any non-zero pixel."""
        mask = getattr(self, "_current_slm_mask", None)
        if mask is None:
            return False
        try:
            return bool(np.any(mask))
        except Exception:
            return False

    def _enforce_budget_gate(self) -> None:
        """Re-use the same budget-exceed gate as ``snap()`` for
        stim-step dose accounting. Identity when budgets are inf."""
        if (self._cum_exposure_ms > self._budget_exposure_ms or
                self._cum_bleach_dose > self._budget_bleach_dose):
            msg = (f"Dose budget exceeded (stim-step): "
                   f"cum_bleach_dose={self._cum_bleach_dose:.4f} "
                   f"(limit {self._budget_bleach_dose:.4f}). "
                   f"Mandal 2025 sleepwalking-mode prevention.")
            if self._budget_on_exceed == "raise":
                raise BudgetExceededError(msg)
            elif self._budget_on_exceed == "warn":
                import warnings
                warnings.warn(msg, RuntimeWarning, stacklevel=3)

    def _resolve_active_objective(self) -> int:
        """Resolve active objective magnification from rig state devices or sim."""
        sim = self._sim
        obj_state = self._state_devices.get("Objective")
        if obj_state is None and sim is not None:
            sim_sd = getattr(sim, "state_devices", None)
            if isinstance(sim_sd, dict):
                obj_state = sim_sd.get("Objective")
        if isinstance(obj_state, dict):
            lbl = obj_state.get("Label") or obj_state.get("label")
            if lbl:
                obj_dict = getattr(sim, "_objectif_dict", None) if sim is not None else None
                if isinstance(obj_dict, dict) and lbl in obj_dict:
                    return int(obj_dict[lbl])
                try:
                    return int(round(float(str(lbl).strip().rstrip("xX"))))
                except (ValueError, TypeError):
                    pass
        if sim is not None:
            return int(getattr(sim, "current_objectiv", getattr(sim, "current_objective", 10)))
        return 10

    def get_stage_limits(self) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
        """Return achievable XY stage travel ``((x_min, x_max), (y_min, y_max))``
        for the mounted sample and active objective, or ``None`` if unbounded.

        Subclasses that manage their own multi-well/multi-field stage coordinates
        (e.g. ``WellPlateBridge``) override ``set_stage`` and remain unclamped.
        """
        if type(self).set_stage is not SimulationBridge.set_stage:
            return None
        sim = self._sim
        if sim is None or not hasattr(sim, "camera_offset"):
            return None
        if (
            getattr(sim, "_mirror_tile", False)
            or getattr(sim, "wellplate_tiling", "none") in ("mirror", "toroidal")
            or getattr(sim, "free_pan", False)
            or type(sim).__name__ in self._FREE_PAN_SIM_CLASSES
        ):
            return None
        explicit = getattr(sim, "stage_limits", None)
        if explicit is not None:
            return explicit
        obj = self._resolve_active_objective()
        pan_fn = getattr(sim, "_fov_pan_limits", None)
        if callable(pan_fn):
            return pan_fn(objective=obj)
        w = getattr(sim, "width", getattr(sim, "world_size", None))
        h = getattr(sim, "height", getattr(sim, "world_size", None))
        if w is None or h is None:
            return None
        fov_map = getattr(sim, "_FOV_MAP", {100: 64, 40: 128, 20: 256})
        fov_world = float(fov_map.get(obj, min(512, w)))
        max_x = max(0.0, (float(w) - fov_world) * 0.5)
        max_y = max(0.0, (float(h) - fov_world) * 0.5)
        return ((-max_x, max_x), (-max_y, max_y))

    def clamp_stage(self, x: float, y: float) -> tuple[float, float]:
        """Clamp requested stage position ``(x, y)`` to achievable FOV travel bounds."""
        fx, fy = float(x), float(y)
        limits = self.get_stage_limits()
        if limits is None:
            return (fx, fy)
        (x_min, x_max), (y_min, y_max) = limits
        cx = min(max(fx, float(x_min)), float(x_max))
        cy = min(max(fy, float(y_min)), float(y_max))
        return (cx, cy)

    def _sync_stage_device_position(self, x: float, y: float) -> None:
        """Sync clamped coordinates back to any bound SimStageDevice and emit UI event."""
        ref = self._stage_device_ref
        dev = ref() if ref is not None else None
        if dev is None:
            return
        if dev.position != (x, y):
            dev.position = (x, y)
            core = getattr(dev, "core", None)
            if core is not None:
                try:
                    core.events.XYStagePositionChanged.emit(dev.get_label(), x, y)
                except Exception:
                    pass

    def set_stage(self, x: float, y: float) -> tuple[float, float]:
        """Stage position relative to world center; convert to rendering origin.

        (0, 0) centres the viewport on the world.  The stage coordinate
        is added to the world centre so positive values pan right/down.
        Clamps to achievable FOV travel limits on finite clamped worlds and
        returns the effective ``(x, y)`` position.
        """
        cx, cy = self.clamp_stage(x, y)
        self._stage_xy = (cx, cy)
        sim = self._sim
        if sim is None:
            return (cx, cy)
        w = getattr(sim, "width", getattr(sim, "world_size", None))
        h = getattr(sim, "height", getattr(sim, "world_size", None))
        if w is None or h is None or not hasattr(sim, "camera_offset"):
            return (cx, cy)
        world_cx = w / 2.0
        world_cy = h / 2.0
        sim.camera_offset = np.array([
            world_cx + cx - self._BASE_HALF,
            world_cy + cy - self._BASE_HALF,
        ])
        return (cx, cy)

    def set_focus(self, z: float) -> None:
        self._focus_z = float(z)
        if self._sim is not None:
            setter = getattr(self._sim, "set_focal_plane", None)
            if callable(setter):
                setter(z)
            elif hasattr(self._sim, "focal_plane"):
                self._sim.focal_plane = float(z)

    def _synthesize_legacy_led(self) -> Optional[dict]:
        """Synthesize a legacy 'LED' entry from EpiLED + TransmittedLED.

        Only active on rigs that do NOT have a real legacy LEDDevice.
        Allows unmodified backends whose _update_mode() reads state_devices['LED']
        to work seamlessly on dual-illuminator rigs, while upgraded backends can
        read EpiLED / TransmittedLED directly.
        """
        if self._has_legacy_led:
            return None
        if "EpiLED" not in self._state_devices and "TransmittedLED" not in self._state_devices:
            return None
        epi_lbl = self._state_devices.get("EpiLED", {}).get("label", "Off")
        trans_lbl = self._state_devices.get("TransmittedLED", {}).get("label", "Off")
        if epi_lbl and epi_lbl != "Off":
            synth_label = epi_lbl
        elif trans_lbl and trans_lbl != "Off":
            synth_label = "WHITE"
        else:
            synth_label = "Off"
        entry = {"state": "0", "label": synth_label, "synthesized": True}
        self._state_devices["LED"] = entry
        return entry

    def update_state(self, dict_state: dict) -> None:
        if "LED" in dict_state and not dict_state["LED"].get("synthesized"):
            self._has_legacy_led = True
        self._state_devices.update(dict_state)

        synth_led = None
        if not self._has_legacy_led and (
            "EpiLED" in dict_state or "TransmittedLED" in dict_state
        ):
            synth_led = self._synthesize_legacy_led()

        if self._sim is None:
            return

        if hasattr(self._sim, "state_devices") and isinstance(self._sim.state_devices, dict):
            self._sim.state_devices.update(dict_state)
            if synth_led is not None:
                self._sim.state_devices["LED"] = dict(synth_led)

        if "Objective" in dict_state:
            obj_hook = getattr(self._sim, "_update_objectif", None)
            if callable(obj_hook):
                try:
                    obj_hook()
                except Exception:
                    logger.debug("update_state: _update_objectif() failed", exc_info=True)
            # Re-clamp stage XY if switching to a wider-FOV objective tightened bounds
            cx, cy = self.clamp_stage(*self._stage_xy)
            if (cx, cy) != self._stage_xy:
                self.set_stage(cx, cy)
                self._sync_stage_device_position(cx, cy)

        # Modality change must invalidate any cached render — voronoi-
        # family backends pre-render at sim init and would otherwise
        # serve stale frames after a modality switch. Other state
        # devices (Filter Wheel, Channel, Objective) keep their existing
        # behavior because they only affect the render path through
        # `_apply_pipeline` which fires per-snap.
        if ("Modality" in dict_state or "Condenser" in dict_state
                or "DeformableMirror" in dict_state
                or "RotationStage" in dict_state
                or "STEDDepletion" in dict_state
                or "LightSheetY" in dict_state
                or "LightSheetTiltX" in dict_state
                or "LightSheetTiltY" in dict_state):
            invalidate = getattr(self._sim, "_invalidate_render_cache", None)
            if callable(invalidate):
                invalidate()

    @property
    def slm_processor(self):
        """Lazily-initialized SLMProcessor for centralized mask handling."""
        if self._slm_processor is None:
            from virtual_microscope.engine.slm_processor import SLMProcessor
            sim = self._sim
            if sim is not None:
                w = getattr(sim, 'width', getattr(sim, 'world_size', 512))
                h = getattr(sim, 'height', getattr(sim, 'world_size', 512))
            else:
                h, w = self._default_viewport
            self._slm_processor = SLMProcessor(w, h, fov_map=getattr(sim, "_FOV_MAP", None))
        return self._slm_processor

    def set_slm_mask(self, mask: Optional[np.ndarray]) -> None:
        """Called by SLM device when pattern changes.

        Updates the SLM processor's stimulation field and also propagates
        to the sim's ``_stim_mask`` so that background-thread step() calls
        (RealtimeEngine) pick up the mask immediately.
        """
        self._current_slm_mask = mask

        if self._sim is None:
            return

        # Update SLM processor
        if mask is not None:
            sim = self._sim
            cam_offset = getattr(sim, "camera_offset", np.array([0.0, 0.0]))
            vw = getattr(sim, "viewport_width", self._default_viewport[1])
            vh = getattr(sim, "viewport_height", self._default_viewport[0])
            self.slm_processor.update_mask(
                mask,
                camera_offset=cam_offset,
                objective_mag=getattr(sim, 'current_objectiv', 10),
                viewport_width=vw,
                viewport_height=vh,
            )

        # Hand the pattern to the sim's own _handle_mask() in camera space, exactly as
        # snap_frame(mask=...) does, so that both ways light the same place.  Sims without
        # that hook get the pattern projected onto the world.
        if mask is None:
            if hasattr(self._sim, '_stim_mask'):
                self._sim._stim_mask = None
        else:
            handler = getattr(self._sim, '_handle_mask', None)
            if callable(handler):
                handler(mask)
            elif hasattr(self._sim, '_stim_mask'):
                self._sim._stim_mask = self.slm_processor.raw_mask

    def get_slm_mask(self) -> np.ndarray:
        """Called by camera device when capturing."""
        if self._current_slm_mask is not None:
            return self._current_slm_mask
        # Default: no stimulation
        if self._sim is not None:
            h = getattr(self._sim, "viewport_height", self._default_viewport[0])
            w = getattr(self._sim, "viewport_width", self._default_viewport[1])
        else:
            h, w = self._default_viewport
        return np.zeros((h, w), dtype=bool)

    # ── Sample hot-swapping (MicroscopeRig lifecycle) ──

    def attach_sample(
        self,
        sim,
        *,
        realtime: bool = False,
        time_scale: float = 1.0,
        tick_hz: float | None = None,
        idle_timeout: float = 30.0,
    ) -> None:
        """Mount a biological simulation onto this bridge without reloading devices.

        Stops any running RealtimeEngine on the previous sample, attaches ``sim``,
        syncs all rig hardware state (state_devices, stage XY, focus Z, SLM mask)
        onto ``sim``, and sets ``sim._rig_bridge = self``.
        """
        if sim is None:
            raise ValueError("Cannot attach None; use detach_sample() to unmount.")

        # Stop any engine running on the previous sample
        if self._engine is not None:
            self._engine.stop()
            self._engine = None

        old_sim = self._sim
        if old_sim is not None and getattr(old_sim, "_rig_bridge", None) is self:
            old_sim._rig_bridge = None

        self._sim = sim
        self._slm_processor = None  # rebuild for new sim world dimensions
        try:
            sim._rig_bridge = self
        except Exception:
            pass

        # Sync all existing rig state_devices onto the newly mounted sample
        # (clear first so devices from a previously mounted rig do not leak across rigs)
        if hasattr(sim, "state_devices") and isinstance(sim.state_devices, dict):
            sim.state_devices.clear()
            sim.state_devices.update(copy.deepcopy(self._state_devices))
            if not self._has_legacy_led:
                synth = self._synthesize_legacy_led()
                if synth is not None:
                    sim.state_devices["LED"] = dict(synth)

        # Refresh objective and mode on SimBase-style sims before syncing stage bounds
        for hook_name in ("_update_objectif", "_update_mode"):
            hook = getattr(sim, hook_name, None)
            if callable(hook):
                try:
                    hook()
                except Exception:
                    logger.debug("attach_sample: %s() failed", hook_name, exc_info=True)

        # Sync stage XY and Z focal plane from the rig's current mechanical state
        cx, cy = self.set_stage(*self._stage_xy)
        self._sync_stage_device_position(cx, cy)
        self.set_focus(self._focus_z)

        # Re-apply any active SLM mask to the new sample
        if self._current_slm_mask is not None:
            self.set_slm_mask(self._current_slm_mask)

        # Optionally start RealtimeEngine for continuous sims
        if realtime and hasattr(sim, "step"):
            from virtual_microscope.engine.realtime import RealtimeEngine
            try:
                sim.step(0.0)
            except Exception:
                logger.debug("attach_sample: step(0.0) pre-warm failed", exc_info=True)
            engine = RealtimeEngine(
                sim,
                time_scale=time_scale,
                tick_hz=tick_hz,
                idle_timeout=idle_timeout,
                bridge=self,
            )
            engine.patch_snap_frame()
            engine.start()
            self._engine = engine

    def detach_sample(self):
        """Unmount the current sample, stopping any RealtimeEngine and leaving the rig intact.

        Returns the previously mounted simulation object (or None if stage was empty).
        """
        if self._engine is not None:
            self._engine.stop()
            self._engine = None

        old_sim = self._sim
        if old_sim is not None and getattr(old_sim, "_rig_bridge", None) is self:
            old_sim._rig_bridge = None

        self._sim = None
        self._slm_processor = None
        return old_sim

    # ── Experiment lifecycle ──

    def reset_simulation(self, seed: int | None = None) -> None:
        """Soft reset: call sim.reset(seed) and clear SLM state.

        Keeps the same sim instance — just resets internal state.
        """
        if self._sim is not None:
            reset_fn = getattr(self._sim, "reset", None)
            if callable(reset_fn):
                reset_fn(seed)
        if self._slm_processor is not None:
            self._slm_processor.reset()
        self._current_slm_mask = None

    def recreate_simulation(self, seed: int | None = None) -> None:
        """Hard reset: create a new sim via factory, transfer device state.

        Requires ``factory`` to have been passed at construction.
        """
        if self._factory is None:
            # Fallback to soft reset if no factory
            self.reset_simulation(seed)
            return

        # Build new sim with same params + updated seed
        kwargs = dict(self._factory_kwargs)
        if seed is not None:
            kwargs['seed'] = seed
        new_sim = self._factory(**kwargs)

        # Transfer device state and camera (guarded for standalone non-microscope sims)
        if self._sim is not None:
            old_sd = getattr(self._sim, "state_devices", None)
            if isinstance(old_sd, dict) and hasattr(new_sim, "state_devices"):
                new_sim.state_devices = dict(old_sd)
            old_offset = getattr(self._sim, "camera_offset", None)
            if old_offset is not None and hasattr(new_sim, "camera_offset"):
                new_sim.camera_offset = copy.copy(old_offset)
            if hasattr(self._sim, "focal_plane"):
                if hasattr(new_sim, "focal_plane"):
                    new_sim.focal_plane = self._sim.focal_plane
                else:
                    setter = getattr(new_sim, "set_focal_plane", None)
                    if callable(setter):
                        setter(self._sim.focal_plane)
        else:
            if hasattr(new_sim, "state_devices") and isinstance(new_sim.state_devices, dict):
                new_sim.state_devices.update(copy.deepcopy(self._state_devices))

        # Swap sim reference
        self._sim = new_sim
        try:
            new_sim._rig_bridge = self
        except Exception:
            pass

        # Update engine's sim reference if running
        if self._engine is not None:
            self._engine._sim = new_sim
            # Re-patch snap_frame
            self._engine.patch_snap_frame()

        # Reset SLM state
        if self._slm_processor is not None:
            self._slm_processor.reset()
        self._current_slm_mask = None


def set_global_bridge(bridge: SimulationBridge) -> None:
    """Replace the global bridge, stopping any running engine on the old one.

    Use this instead of assigning ``GLOBAL_BRIDGE`` directly so that
    a running RealtimeEngine is properly shut down before the sim reference
    becomes stale.
    """
    global GLOBAL_BRIDGE
    old = GLOBAL_BRIDGE
    if old is not None and hasattr(old, '_engine') and old._engine is not None:
        old._engine.stop()
        old._engine = None
    GLOBAL_BRIDGE = bridge
    bridge_ready.set()
