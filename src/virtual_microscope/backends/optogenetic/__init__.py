"""optogenetic backend: crawling fibroblasts steered with light through the SLM."""

BACKEND_INFO = {
    "description": (
        "Crawling fibroblasts whose shape emerges from a phase field, wave-pinning "
        "Rac and adhesions fixed to the glass. They ruffle, drag tails that stick and "
        "snap back, push each other aside, divide and die. Light from the SLM "
        "activates Rac (PA-Rac1): the lit edge protrudes and the rest of the cell "
        "lets go and follows."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM"],
    "specimen": "Migrating fibroblasts with the light-activated Rac1 switch PA-Rac1",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch the thin, ruffling front, the lagging nucleus and the retraction "
        "fibres that stay on the glass; one cell is dividing when the lamp goes on. "
        "Then draw light with the SLM: a spot on one edge turns a cell within "
        "seconds, and a spot kept just ahead of each nucleus (segment DAPI, shift, "
        "project, repeat) steers the whole dish. Light in the middle of a cell or on "
        "a rounded one does little - find out why."
    ),
    "device_effects": {
        "SLM": (
            "Activates Rac where light falls: the lit edge protrudes, the dark rest "
            "of the cell contracts and lets go. Stays on until the pattern changes"
        ),
    },
    "key_parameters": {
        "n_cells": "Number of cells (default 30)",
        "world_size": "World size in pixels (default 600)",
        "base_radius": "Cell size: radius in pixels of a small spread cell (default 20)",
    },
}

from pathlib import Path

from virtual_microscope.sims.cell.sim import ScatteredCellSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=30, world_size=600, base_radius=20.0, seed=0, **kwargs) -> ScatteredCellSim:
    """Create the dish.  ``cell_type="normal"`` gives the control without the light switch."""
    return ScatteredCellSim(
        width=world_size,
        height=world_size,
        n_cells=n_cells,
        cell_type=kwargs.get("cell_type", "optogenetic"),
        base_radius=base_radius,
        seed=seed,
    )


def setup_optogenetic(n_cells=30, seed=0, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "optogenetic.cfg")
    return core, sim
