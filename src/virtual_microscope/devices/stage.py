from pymmcore_plus.experimental.unicore import XYStageDevice
import virtual_microscope.engine.simulation_bridge as bridge_module


class SimStageDevice(XYStageDevice):


    def __init__(self) -> None:
        super().__init__()
        #self._x = 0.0
        #self._y = 0.0
        self.origin: tuple[float, float] = (0.0 , 0.0)
        self.position: tuple[float, float] = (0.0 , 0.0)
        # verify the microscope simulation exists
        #if microscope_sim is None:
        #    raise ValueError("microscope_sim must be provided.")
        self._bridge = bridge_module.get_loading_bridge()
        self.bridge = self._bridge if self._bridge is not None else bridge_module.GLOBAL_BRIDGE

    def home(self) -> None:
        """
        Move to its home position
        """
        self.position = (0.0, 0.0)
        bridge = self._get_bridge()
        if bridge is not None:
            bridge.set_stage(0.0, 0.0)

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

    def set_position_um(self, x: float, y: float) -> None:
        """
        Set the stage position using microns
        """
        self.position = (x, y)

        bridge = self._get_bridge()
        if bridge is not None:
            bridge.set_stage(x, y)
        self.core.events.XYStagePositionChanged.emit(self.get_label(), x, y) # emit

    def get_position_um(self) -> tuple[float, float]:
        """
        Return a float representing the current stage position
        """
        return self.position


    def set_origin_x(self) -> None:
        """
        Set the x coordinate of the stage origin
        """
        px, py = self.position
        self.origin = (px, self.origin[1])
        self.position = (0.0, py)
        #self._x = 0.0


    def set_origin_y(self) -> None:
        """
        Set the y coordinate of the stage origin
        """
        px, py = self.position
        self.origin = (self.origin[0], py)
        self.position = (px, 0.0)
        #self._y = 0.0

    #def update_camera_offset(self) -> None:
    #    """
    #    This method updates the camera offset of the virtual microscope
    #    """
        #self._microscope_sim.camera_offset = (self._x, self._y)
    #    self.bridge.set_stage(self._x, self._y)
