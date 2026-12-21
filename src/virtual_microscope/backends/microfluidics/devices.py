"""Independent inlet syringe-pump state devices for two-pump Y-junction microfluidics."""

from __future__ import annotations

from virtual_microscope.devices.state import GenericStateDevice

# Discrete flow-rate presets (relative volumetric flux Q in dimensionless units).
# Span gives a 7x total-flow Péclet range (Slow+Slow=1.2 vs Fast+Fast=8.4) and
# strong asymmetric stream-steering ratios (Slow:Fast = 0.6:4.2 -> 12.5% / 87.5%,
# Slow:Medium = 25% / 75%, Off:any = 0% / 100%).
PUMP_MODES: dict[int, str] = {
    0: "Off",
    1: "Slow",
    2: "Medium",
    3: "Fast",
}

PUMP_FLOW_RATES: dict[str, float] = {
    "Off": 0.0,
    "Slow": 0.6,
    "Medium": 1.8,
    "Fast": 4.2,
}


class _InletPumpDevice(GenericStateDevice):
    """Base microfluidic syringe-pump state device with 4 flow presets."""

    MODES: dict[int, str] = PUMP_MODES
    FLOW_RATES: dict[str, float] = PUMP_FLOW_RATES
    DEFAULT_STATE: int = 2  # "Medium" — live balanced laminar co-flow on startup

    def __init__(self, name: str) -> None:
        super().__init__(name, self.MODES)
        self.set_state(self.DEFAULT_STATE)

    @classmethod
    def parse_flow_rate(cls, label: str | None) -> float:
        if not label:
            return 0.0
        return float(cls.FLOW_RATES.get(str(label), 0.0))

    def update_microscope_simulation(self) -> None:
        bridge = self._get_bridge()
        if bridge is not None:
            lbl = self._current_label or "Off"
            bridge.update_state({
                self._name: {
                    "state": str(self._current_state),
                    "label": lbl,
                    "flow_rate": self.parse_flow_rate(lbl),
                }
            })


class TopInletPumpDevice(_InletPumpDevice):
    """Upper Y-junction inlet pump delivering clear buffer (C = 0).

    States: 0=Off, 1=Slow, 2=Medium (default), 3=Fast.
    Increasing PumpTop relative to PumpBottom shifts the laminar
    chemoattractant interface downward toward the bottom channel wall.
    """

    def __init__(self) -> None:
        super().__init__("PumpTop")


class BottomInletPumpDevice(_InletPumpDevice):
    """Lower Y-junction inlet pump delivering fluorescein chemoattractant (C = 1).

    States: 0=Off, 1=Slow, 2=Medium (default), 3=Fast.
    Increasing PumpBottom relative to PumpTop shifts the laminar
    chemoattractant stream upward across the observation chamber.
    """

    def __init__(self) -> None:
        super().__init__("PumpBottom")
