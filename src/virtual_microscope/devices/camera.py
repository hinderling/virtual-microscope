import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Callable, Optional

from pymmcore_plus import PropertyType
import numpy as np
from numpy.typing import DTypeLike
from pymmcore_plus.experimental.unicore import CameraDevice, UniMMCore
from pymmcore_plus.experimental.unicore import pymm_property
import virtual_microscope.engine.simulation_bridge as bridge_module

class SimCameraDevice(CameraDevice):
    """Virtual camera device for pymmcore backed by SimulationBridge."""
    _exposure: float = 50.0
    _brightness: float = 1.0
    _gain: float = 1.0
    _binning: int = 2 # default 2x2
    _mask: Optional[np.ndarray] = None
    _pixel_mask: Optional[np.ndarray] = None
    # Region of interest as (x, y, width, height); None == full sensor.
    _roi: Optional[tuple[int, int, int, int]] = None

    def __init__(self) -> None:

        super().__init__()
        self._bridge = bridge_module.get_loading_bridge()
        self.bridge = self._bridge if self._bridge is not None else bridge_module.GLOBAL_BRIDGE
        self._mask = None
        self._in_context: bool = False
        self._external_exposure_emit: bool = False
        self._pending_exposure_emit: Optional[tuple[str, float]] = None
        # change limits of binning
        self.set_property_limits("Binning", (0, 20))

    def __enter__(self):
        super().__enter__()
        self._in_context = True
        return self

    def __exit__(self, *args) -> None:
        pending = self._pending_exposure_emit
        self._pending_exposure_emit = None
        self._in_context = False
        super().__exit__(*args)
        if pending is not None and (not args or args[0] is None):
            self.core.events.exposureChanged.emit(*pending)

    def _get_bridge(self):
        """Return rig-scoped bridge if bound at load time, else current GLOBAL_BRIDGE."""
        if self._bridge is not None:
            return self._bridge
        return bridge_module.GLOBAL_BRIDGE

    def get_exposure(self) -> float:
        return self._exposure

    def set_exposure(self, exposure: float) -> None:
        self._exposure = float(exposure)
        if self._external_exposure_emit:
            return
        if self._in_context:
            # Defer emission until __exit__ releases self._lock so listeners
            # (e.g. napari-micromanager's _restart_live calling
            # stopSequenceAcquisition + startContinuousSequenceAcquisition)
            # never deadlock trying to re-acquire the camera lock.
            self._pending_exposure_emit = (self.get_label(), self._exposure)
        elif getattr(self, "_core_proxy_", None) is not None:
            self.core.events.exposureChanged.emit(self.get_label(), self._exposure)

    def _sensor_hw(self) -> tuple[int, int]:
        """Full (height, width) of the simulated sensor, ignoring any ROI."""
        bridge = self._get_bridge()
        if bridge is None or bridge._sim is None:
            if bridge is not None:
                return getattr(bridge, "_default_viewport", (512, 512))
            return 512, 512  # Default fallback dimensions
        sim = bridge._sim
        return sim.viewport_height, sim.viewport_width

    def _is_rgb(self) -> bool:
        bridge = self._get_bridge()
        return bool(
            bridge is not None
            and bridge._sim is not None
            and getattr(bridge._sim, 'rgb_mode', False)
        )

    def shape(self) -> tuple[int, ...]:
        """Frame shape — ROI-cropped (h, w[, 3]) when an ROI is active."""
        if self._roi is not None:
            _, _, w, h = self._roi
        else:
            h, w = self._sensor_hw()
        return (h, w, 3) if self._is_rgb() else (h, w)

    def dtype(self) -> DTypeLike:
        bridge = self._get_bridge()
        if bridge is not None and bridge._sim is not None:
            return getattr(bridge._sim, 'pixel_dtype', np.uint8)
        return np.uint8

    def set_mask(self, mask: Optional[np.ndarray]) -> None:
        self._mask = mask

    def set_pixel_mask(self, mask: Optional[np.ndarray]) -> None:
        """Arm a one-shot pixel-acquisition mask for the *next* snap.

        Consumed on the next ``start_sequence()`` snap and cleared, so
        subsequent snaps return to full coverage unless re-armed —
        mirrors the Reset device's edge-trigger semantics. Pass
        ``None`` to disarm before triggering.

        ``mask`` must be a 2D boolean (or 0/1) array matching the
        camera's viewport shape; ``True``/``1`` selects pixels, the
        rest are zeroed in the output and excluded from dose
        accounting (a 25%-coverage mask charges 25% of the bleach
        dose). Maps to Ye 2025 (uncertainty-driven adaptive
        scanning), Jackson 2009, Kandel 2023 sparse-scanning archetypes.
        """
        self._pixel_mask = mask

    # Minimum interval between frames (seconds) to avoid starving the Qt main
    # thread.  The rendering holds the GIL, so without a gap the UI freezes.
    _MIN_FRAME_INTERVAL: float = 0.025  # ~40 FPS max

    def start_sequence(
        self,
        n: int | None,
        get_buffer: Callable[[Sequence[int], DTypeLike], np.ndarray],
    ) -> Iterator[Mapping]:

        count = 0
        while n is None or count < n:
            t0 = time.perf_counter()
            bridge = self._get_bridge()
            self._mask = bridge.get_slm_mask() # type: ignore
            # One-shot pixel_mask: consumed on this snap, then cleared
            # so subsequent snaps return to full coverage unless the
            # agent re-arms the mask. Mirrors the Reset device pattern.
            pm = self._pixel_mask
            self._pixel_mask = None
            # Honor Shutter when AutoShutter is disabled: a closed shutter
            # blocks illumination (effective intensity = 0.0 -> dark frame).
            eff_brightness = self._brightness
            core_obj = None
            try:
                core_ref = getattr(bridge, "_core_ref", None)
                core_obj = core_ref() if core_ref is not None else None
                if (core_obj is not None
                        and core_obj.getShutterDevice()
                        and not core_obj.getAutoShutter()
                        and not core_obj.getShutterOpen()):
                    eff_brightness = 0.0
            except Exception:
                pass
            surf = bridge.snap(brightness=eff_brightness, exposure=self._exposure,
                               gain=self._gain, pixel_mask=pm)  # type: ignore

            # Digital ROI: crop the rendered full-frame to the requested
            # region. The sim always renders its full viewport; the ROI is
            # purely a readout crop, so this works for every backend.
            if self._roi is not None:
                x, y, w, h = self._roi
                surf = surf[y:y + h, x:x + w]

            buf = get_buffer(surf.shape, surf.dtype)
            buf[:] = surf

            yield {
                "data": buf,
                "timestamp": time.time()
                }
            count += 1

            # Throttle between frames: respect exposure time while ensuring a
            # minimum gap so the Qt main thread always gets GIL time.
            if n is None or count < n:
                exposure_s = max(0.0, float(self._exposure) / 1000.0)
                target_interval = max(exposure_s, self._MIN_FRAME_INTERVAL)
                elapsed = time.perf_counter() - t0
                remaining = target_interval - elapsed
                if remaining > 0:
                    stop_ev = (
                        getattr(core_obj, "_stop_event", None)
                        if core_obj is not None
                        else None
                    )
                    if stop_ev is not None:
                        if stop_ev.wait(remaining):
                            break
                    else:
                        time.sleep(remaining)
                else:
                    # Render took longer than target_interval; still yield GIL briefly
                    time.sleep(0.005)

    # define property brightness
    @pymm_property(
        limits=(0.0,100.0),
        sequence_max_length=100,
        name="brightness",
        property_type=PropertyType.Float
    )
    def brightness(self) -> float:
        """
        Get the brightness of the virtual camera.
        """
        return self._brightness

    # setter methods
    @brightness.setter
    def brightness(self, value: float) -> None:
        """
        Send the values to the virtual hardware to update the brightness.
        """
        self._brightness = value

    @brightness.sequence_loader
    def _load_brightness_sequence(self, sequence: Sequence[float]) -> None:
        pass

    @brightness.sequence_starter
    def _start_brightness_sequence(self) -> None:
        pass

    @pymm_property(
        limits=(1.0, 32.0),
        sequence_max_length=100,
        name="Gain",
        property_type=PropertyType.Float,
    )
    def gain(self) -> float:
        """Analog gain multiplier (1.0 = no amplification, 32.0 = max).

        Higher gain amplifies the signal but also amplifies noise,
        reducing the effective dynamic range. Use higher gain for dim
        samples when increasing exposure is not possible (e.g. fast
        timelapse, motion blur concerns, photobleaching-sensitive).
        """
        return self._gain

    @gain.setter
    def gain(self, value: float) -> None:
        self._gain = max(1.0, min(32.0, value))

    def get_binning(self) -> int:
        """
        Return the current binning of the virtual camera.
        """
        return self._binning

    def set_binning(self, binning: int) -> None:
        """
        Set the current binning of the virtual camera.
        """
        self._binning = binning

    # ROI support ------------------------------------------------------
    #
    # The sim always renders its full viewport; ROI is applied as a
    # digital crop of the finished frame in start_sequence(). This gives
    # every backend real ROI support for free. Implementing set_roi also
    # fixes a teardown bug: pymmcore-plus's MDAEngine snapshots the ROI at
    # sequence start and restores it via setROI() in teardown_sequence().
    # The unicore CameraDevice base raises NotImplementedError from
    # set_roi, and that exception propagates out of MDARunner._finish_run
    # *before* it emits sequenceFinished -- silently stranding listeners
    # (e.g. napari-micromanager's _mda_running flag stays True, freezing
    # the snap preview after a run).

    def get_roi(self) -> tuple[int, int, int, int]:
        """Return the current ROI as (x, y, width, height)."""
        if self._roi is not None:
            return self._roi
        h, w = self._sensor_hw()
        return (0, 0, w, h)

    def set_roi(self, x: int, y: int, width: int, height: int) -> None:
        """Set a rectangular ROI; frames are cropped to it on readout."""
        x, y, width, height = int(x), int(y), int(width), int(height)
        sh, sw = self._sensor_hw()
        if x == 0 and y == 0 and width == sw and height == sh:
            self._roi = None  # full frame -> no crop
            return
        if (width <= 0 or height <= 0 or x < 0 or y < 0
                or x + width > sw or y + height > sh):
            raise ValueError(
                f"ROI ({x}, {y}, {width}, {height}) is out of bounds for a "
                f"{sw}x{sh} sensor."
            )
        self._roi = (x, y, width, height)

    def clear_roi(self) -> None:
        """Reset the ROI to the full sensor frame."""
        self._roi = None