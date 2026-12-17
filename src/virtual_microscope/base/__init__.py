"""Base classes for virtual microscope simulation backends."""

from virtual_microscope.base.sim_base import (
    ModularOpticsMixin,
    SimBase,
    ViewportBounds,
)

__all__ = ["ModularOpticsMixin", "SimBase", "ViewportBounds"]
