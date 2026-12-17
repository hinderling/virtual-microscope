"""wound_healing backend for virtual-microscope (WoundHealingSim scratch-wound assay)."""

BACKEND_INFO = {
    "description": "Simulates a scratch-wound healing assay with migrating epithelial cells. Supports SLM, temperature, perfusion, and electrode for wound closure studies.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Electrode", "Fluidics", "Reset", "Modality", "DeformableMirror", "SIMPattern", "RotationStage"],
    "specimen": "Epithelial monolayer (scratch-wound assay)",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Simulates a classic scratch-wound healing assay. Cells are seeded as a "
        "confluent monolayer, then a vertical scratch wound is created. Track "
        "wound closure over time with phase-contrast time-lapse. Use the "
        "Electrode device to apply an electric field for galvanotaxis. "
        "Temperature and perfusion control cell migration speed."
    ),
    "device_effects": {
        "SLM": "Optogenetic stimulation increases migration speed of illuminated cells",
        "Temperature": "Higher temperature increases migration speed",
        "Perfusion": "Drug mode can inhibit migration",
        "Electrode": "Applies directional electric field for galvanotaxis — cells migrate toward cathode",
    },
    "key_parameters": {
        "n_cells": "Cell count (default 100)",
        "wound_width": "Scratch width in pixels (default 120)",
        "migration_speed": "Base migration speed (default 2.0)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.wound_healing.sim import (
    WoundHealingSim,
    _patch_create_wound,
    _patch_render_for_wound,
    _wound_realism_overlay,
)


def create_sim(
    n_cells=100,
    seed=42,
    wound_width=120,
    migration_speed=2.0,
    width=512,
    height=512,
    internal_scale=4,
) -> WoundHealingSim:
    """Create a WoundHealingSim configured for realistic scratch-wound healing."""
    sim = WoundHealingSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.3,
        internal_scale=internal_scale,
    )
    sim.migration_speed = migration_speed
    sim._wound_init_kwargs = {
        "wound_width": wound_width,
        "migration_speed": migration_speed,
    }
    sim._wound_init_params = {
        "n_cells": n_cells,
        "seed": seed,
        "wound_width": wound_width,
        "migration_speed": migration_speed,
    }
    sim.initialize_wound(wound_width=wound_width, equilibrate_steps=5)
    return sim


def setup_wound_healing(
    n_cells=100,
    seed=42,
    wound_width=120,
    migration_speed=2.0,
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells,
        seed=seed,
        wound_width=wound_width,
        migration_speed=migration_speed,
    )
    core = load_cfg(sim, Path(__file__).parent / "wound_healing.cfg")
    return core, sim
