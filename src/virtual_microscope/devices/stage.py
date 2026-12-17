import weakref

from pymmcore_plus.experimental.unicore import XYStageDevice
import virtual_microscope.engine.simulation_bridge as bridge_module


class SimStageDevice(XYStageDevice):


    def __init__(self) -> None:
        super().__init__()
        self.origin: tuple[float, float] = (0.0 , 0.0)
        self.position: tuple[float, float] = (0.0 , 0.0)
        self._bridge = bridge_module.get_loading_bridge()
        self.bridge = self._bridge if self._bridge is not None else bridge_module.GLOBAL_BRIDGE
        if self.bridge is not None and hasattr(self.bridge, "_stage_device_ref"):
            self.bridge._stage_device_ref = weakref.ref(self)

    def home(self) -> None:
        """
        Move to its home position
        """
        fx, fy = 0.0, 0.0
        bridge = self._get_bridge()
        if bridge is not None:
            actual = bridge.set_stage(0.0, 0.0)
            if actual is not None:
                fx, fy = float(actual[0]), float(actual[1])
        self.position = (fx, fy)
        core = getattr(self, "core", None)
        if core is not None:
            try:
                core.events.XYStagePositionChanged.emit(self.get_label(), fx, fy)
            except Exception:
                pass

    def stop(self) -> None:
        """
        Stop the movement of the stage
        """
        return

    def _get_bridge(self):
        """Return rig-scoped bridge if bound at load time, else current GLOBAL_BRIDGE."""
        if self._bridge is not None:
            return self._bridge
        return bridge_module.GLOBAL_BRIDGE

    @property
    def stage_limits(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Achievable ``((x_min, x_max), (y_min, y_max))`` travel bounds (µm), or ``None`` if unbounded."""
        bridge = self._get_bridge()
        if bridge is not None and hasattr(bridge, "get_stage_limits"):
            return bridge.get_stage_limits()
        return None

    def set_position_um(self, x: float, y: float) -> None:
        """
        Set the stage position using microns, clamped to the sample's achievable FOV bounds.
        """
        fx, fy = float(x), float(y)
        bridge = self._get_bridge()
        if bridge is not None:
            if hasattr(bridge, "_stage_device_ref"):
                bridge._stage_device_ref = weakref.ref(self)
            actual = bridge.set_stage(fx, fy)
            if actual is not None:
                fx, fy = float(actual[0]), float(actual[1])
        self.position = (fx, fy)
        self.core.events.XYStagePositionChanged.emit(self.get_label(), fx, fy)

    def get_position_um(self) -> tuple[float, float]:
        """
        Return a float pair representing the current stage position
        """
        bridge = self._get_bridge()
        if bridge is not None and hasattr(bridge, "clamp_stage"):
            cx, cy = bridge.clamp_stage(*self.position)
            if (cx, cy) != self.position:
                self.position = (cx, cy)
        return self.position


    def set_origin_x(self) -> None:
        """
        Set the x coordinate of the stage origin
        """
        px, py = self.position
        self.origin = (px, self.origin[1])
        self.position = (0.0, py)


    def set_origin_y(self) -> None:
        """
        Set the y coordinate of the stage origin
        """
        px, py = self.position
        self.origin = (self.origin[0], py)
        self.position = (px, 0.0)
