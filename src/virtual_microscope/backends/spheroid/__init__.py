"""spheroid backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates a multicellular tumour spheroid cross-section with necrotic core and quiescent rim. Features Calcein-AM (live) and propidium-iodide (dead) viability staining.",
    "channels": ["brightfield", "Calcein-AM", "propidium-iodide"],
    "continuous": True,
    "extra_devices": [],
    "specimen": "Multicellular tumour spheroid (MTS)",
    "modality": "Brightfield + epifluorescence",
    "experiment_guide": (
        "View a cross-section of a multicellular tumour spheroid with a necrotic "
        "core, quiescent rim, and proliferating outer shell. Calcein-AM labels "
        "live cells green; propidium iodide labels dead cells red. Track spheroid "
        "growth and viability gradients over time. Useful for training spheroid "
        "segmentation and viability analysis."
    ),
    "device_effects": {},
    "key_parameters": {
        "radius": "Spheroid radius in pixels (default 80)",
        "n_cells": "Total number of cells (default 2000)",
        "necrotic_fraction": "Fraction of necrotic core (default 0.45)",
    },
}

from pathlib import Path

from virtual_microscope.backends.spheroid.sim import SpheroidSim
from virtual_microscope._init_standard import load_cfg


def create_sim(radius=80, n_cells=2000, necrotic_fraction=0.45, quiescent_fraction=0.20, seed=42, internal_scale=4) -> SpheroidSim:
    """Create a spheroid simulation."""
    return SpheroidSim(
        radius=radius,
        n_cells=n_cells,
        necrotic_fraction=necrotic_fraction,
        quiescent_fraction=quiescent_fraction,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_spheroid(radius=80, n_cells=2000, necrotic_fraction=0.45, quiescent_fraction=0.20, seed=42, internal_scale=4):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(radius=radius, n_cells=n_cells, necrotic_fraction=necrotic_fraction, quiescent_fraction=quiescent_fraction, seed=seed, internal_scale=internal_scale)
    core = load_cfg(sim, Path(__file__).parent / "spheroid.cfg")

    # Capture init params and bind reset_sample for the Reset device
    sim._spheroid_init_params = dict(
        radius=radius, n_cells=n_cells,
        necrotic_fraction=necrotic_fraction,
        quiescent_fraction=quiescent_fraction,
        seed=seed, internal_scale=internal_scale,
    )

    def reset_sample(seed_override=None):
        # Re-initialise this sim in place from the captured params,
        # so any drug-killed cells revive and growth/drug state reset.
        params = dict(sim._spheroid_init_params)
        if seed_override is not None:
            params["seed"] = seed_override
        sim.__init__(**params)
    sim.reset_sample = reset_sample
    return core, sim
