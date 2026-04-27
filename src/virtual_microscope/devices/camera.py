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
    """
    pymmcore_camera_sim.py

    A virtual camera device for pymmcore that generates images using the microscope_sim.py simulation.
    """
    _exposure: float = 50.0
    _brightness: float = 1.0
    _gain: float = 1.0
    _binning: int = 2 # default 2x2
    _mask: Optional[np.ndarray] = None
    _pixel_mask: Optional[np.ndarray] = None
    _led_channel: str = None
    _filter_wheel_channel: str = None

    def __init__(self) -> None:

        super().__init__()
        self.bridge = bridge_module.GLOBAL_BRIDGE
        self._mask = None
        # change limits of binning
        self.set_property_limits("Binning", (0, 20))

    def _get_bridge(self):
        """Always use the current global bridge (may be swapped at runtime)."""
        return bridge_module.GLOBAL_BRIDGE

    def get_exposure(self) -> float:
        return self._exposure

    def set_exposure(self, exposure: float) -> None:
        self._exposure = exposure
        self.core.events.exposureChanged.emit(self.get_label(), exposure)

    def shape(self) -> tuple[int, ...]:
        bridge = self._get_bridge()
        if bridge is None:
            return 512, 512  # Default fallback dimensions
        sim = bridge._sim
        h, w = sim.viewport_height, sim.viewport_width
        if getattr(sim, 'rgb_mode', False):
            return h, w, 3
        return h, w

    def dtype(self) -> DTypeLike:
        bridge = self._get_bridge()
        if bridge is not None:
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
    _MIN_FRAME_INTERVAL: float = 0.08  # ~12 FPS max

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
            surf = bridge.snap(brightness=self._brightness, exposure=self._exposure,
                               gain=self._gain, pixel_mask=pm)  # type: ignore

            buf = get_buffer(surf.shape, self.dtype())
            buf[:] = surf

            yield {
                "data": buf,
                "timestamp": time.time()
                }
            count += 1

            # Throttle: ensure minimum interval so the main thread gets GIL time
            elapsed = time.perf_counter() - t0
            remaining = self._MIN_FRAME_INTERVAL - elapsed
            if remaining > 0:
                time.sleep(remaining)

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