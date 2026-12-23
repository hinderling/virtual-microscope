"""Devices that only the plate reader has."""

from __future__ import annotations

from virtual_microscope.devices.state import GenericStateDevice


class PlateReaderChannelDevice(GenericStateDevice):
    """Detector in use: photometer at the reading or reference wavelength, or the camera."""

    MODES = {0: "primary", 1: "reference", 2: "photo"}

    def __init__(self) -> None:
        super().__init__("Channel", self.MODES)


class AssayDevice(GenericStateDevice):
    """Controls the course of the assay.

    Run: normal speed.  Fast-forward: 8 times faster.  Restart: play the assay from the first drop.
    Endpoint: show the finished plate.
    """

    MODES = {0: "Run", 1: "Fast-forward", 2: "Restart", 3: "Endpoint"}

    def __init__(self) -> None:
        super().__init__("Assay", self.MODES)
