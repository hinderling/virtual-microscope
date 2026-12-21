"""yeast backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Continuous open-boundary microfluidic chemostat simulation of budding "
        "yeast (S. cerevisiae) with Calcofluor-White chitin cell-wall / bud-scar "
        "staining and cytoplasmic GFP reporter (with vacuolar exclusion voids). "
        "Peripheral cells wash out smoothly across the outer boundary so interior "
        "mother-daughter budding, bud scar accumulation, and fluorescence dynamics "
        "continue at steady density indefinitely."
    ),
    "channels": ["phase-contrast", "Calcofluor-White", "GFP-reporter"],
    "continuous": True,
    "extra_devices": ["Temperature", "DeformableMirror", "OffAxisLED"],
    "specimen": "Saccharomyces cerevisiae (budding yeast in microfluidic chemostat)",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Run continuous long-horizon budding timelapses in steady-state chemostat "
        "mode: interior microcolonies cycle smoothly through G1 -> S nascent bud "
        "-> G2 teardrop -> M hourglass scission while peripheral cells wash out "
        "across the open boundary to maintain stable density. Track replicative "
        "bud-scar accumulation in Calcofluor-White (mode 1), cytoplasmic GFP with "
        "vacuolar voids (mode 2), and morphology in phase-contrast (mode 0). "
        "Modulate Temperature (optimal 30°C, cold arrest <8°C, lethal >=42°C) or "
        "apply phase-specific arrest drugs (nocodazole, hydroxyurea, alpha_factor)."
    ),
    "device_effects": {
        "Temperature": (
            "Cell-cycle rate peaks at 30°C (Q10=2.0 from 8-30°C); <8°C arrests "
            "budding cleanly; >=42°C triggers lethal heat shock."
        ),
    },
    "key_parameters": {
        "n_cells": "Initial cell count (default 200)",
        "world_size": "World size in pixels (default 512)",
        "division_time": "Mean division time in steps (default 15.0)",
        "chemostat_mode": "Open-boundary microfluidic washout steady state (default True)",
        "continuous": "Run continuous realtime chemostat mode (default True)",
    },
}

from pathlib import Path

from virtual_microscope.backends.yeast.sim import YeastSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    world_size=512, n_cells=200, seed=42, internal_scale=4, division_time=15.0, **kwargs
) -> YeastSim:
    """Create a yeast simulation."""
    return YeastSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_cells=n_cells,
        seed=seed,
        internal_scale=internal_scale,
        division_time=division_time,
        **kwargs,
    )


def setup_yeast(
    world_size=512, n_cells=200, seed=42, internal_scale=4, division_time=15.0, **kwargs
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        world_size=world_size, n_cells=n_cells, seed=seed,
        internal_scale=internal_scale, division_time=division_time, **kwargs,
    )
    core = load_cfg(sim, Path(__file__).parent / "yeast.cfg")
    return core, sim
