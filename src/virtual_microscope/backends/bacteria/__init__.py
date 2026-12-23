"""bacteria backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Continuous open-boundary microfluidic chemostat simulation of rod-shaped "
        "E. coli bacteria with smooth exponential elongation, septal pinching and "
        "seamless division. Swimmers run in gentle curves and turn through each "
        "tumble; in microcolonies growing rods push each other into aligned patches. "
        "Surplus cells leave with the medium: swimmers drift out of the field, colony "
        "cells peel off the rim and are carried away, while the rest keep dividing "
        "indefinitely. Supports SLM optogenetic stimulation / phototaxis and "
        "Temperature control."
    ),
    "channels": ["phase-contrast", "GFP", "DAPI"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "DeformableMirror"],
    "specimen": "E. coli (rod-shaped bacteria in microfluidic chemostat)",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Run long-horizon timelapses in continuous chemostat steady state: "
        "bacteria grow, pinch septa, and divide indefinitely while peripheral "
        "cells wash out across the open microfluidic boundary to maintain a "
        "stable population density. Use phase-contrast (mode 0) for rod "
        "morphology and septa, GFP (mode 1) for cytoplasmic reporter expression, "
        "and DAPI (mode 2) for bi-lobed nucleoid segregation. Apply SLM masks "
        "for localized attractant injection or phototaxis, and vary Temperature "
        "(4°C cold arrest + filamentation, 37°C optimal rapid division, 42°C "
        "heat shock) to probe growth kinetics."
    ),
    "device_effects": {
        "SLM": (
            "Injects localized chemoattractant in illuminated ROI (or reduces "
            "motility speed under phototaxis mode), enabling closed-loop "
            "optogenetic trapping and patterning."
        ),
        "Temperature": (
            "Q10 = 2.0 growth scaling centered at 37°C optimal division; "
            "<=8°C (incl. 4°C) arrests division and induces curved cold "
            "filamentation; >=42°C triggers heat-shock slowdown."
        ),
    },
    "key_parameters": {
        "n_cells": "Initial cell count (default 30)",
        "world_size": "World size in pixels (default 512)",
        "chemostat_mode": "Open-boundary microfluidic washout steady state (default True)",
    },
}

from pathlib import Path

from virtual_microscope.backends.bacteria.sim import BacteriaSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=150, seed=42, world_size=512, internal_scale=4, **kwargs) -> BacteriaSim:
    """Create a bacteria simulation."""
    return BacteriaSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_cells=n_cells,
        seed=seed,
        internal_scale=internal_scale,
        **kwargs,
    )


def setup_bacteria(n_cells=150, seed=42, world_size=512, internal_scale=4, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells, seed=seed, world_size=world_size,
        internal_scale=internal_scale, **kwargs,
    )
    core = load_cfg(sim, Path(__file__).parent / "bacteria.cfg")
    return core, sim
