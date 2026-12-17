"""optogenetic backend — polarized migrating fibroblasts with SLM stimulation."""

BACKEND_INFO = {
    "description": (
        "Simulates polarized migrating fibroblasts with optogenetic PA-Rac1-like SLM "
        "stimulation driving directional protrusion, re-polarization, and crawling "
        "migration with tethered rear-tail retraction."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM"],
    "specimen": "Polarized migrating fibroblasts with PA-Rac1 optogenetic actuator",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Adherent fibroblasts exhibit front-rear polarity with broad ruffling "
        "lamellipodia, ovoid nuclei with nucleoli, perinuclear granules, and "
        "contractile trailing tails. Draw SLM illumination masks to locally "
        "activate Rac1 protrusion, steer cell polarity, and induce directed "
        "crawling migration."
    ),
    "device_effects": {
        "SLM": "Locally activates PA-Rac1 protrusion in illuminated cell margins, steering polarity and crawling motility",
    },
    "key_parameters": {
        "n_cells": "Number of cells (default 30)",
        "world_size": "World size in pixels (default 600)",
        "base_radius": "Base cell soma scale in pixels (default 20)",
    },
}

from pathlib import Path

from virtual_microscope.sims.cell.sim import ScatteredCellSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=30, world_size=600, base_radius=20.0, seed=0, **kwargs) -> ScatteredCellSim:
    """Create an optogenetic cell-motility simulation."""
    return ScatteredCellSim(
        width=world_size,
        height=world_size,
        n_cells=n_cells,
        cell_type="optogenetic",
        base_radius=base_radius,
        seed=seed,
    )


def setup_optogenetic(n_cells=30, seed=0, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "optogenetic.cfg")
    return core, sim
