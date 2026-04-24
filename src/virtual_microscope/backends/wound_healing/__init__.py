"""wound_healing backend for virtual-microscope (DynamicVoronoiSim with wound)."""

BACKEND_INFO = {
    "description": "Simulates a scratch-wound healing assay with migrating epithelial cells. Supports SLM, temperature, perfusion, and electrode for wound closure studies.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Electrode"],
    "specimen": "Epithelial monolayer (scratch-wound assay)",
    "modality": "Phase-contrast + epifluorescence",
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

from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=100, seed=42, wound_width=120, migration_speed=2.0, width=512, height=512, internal_scale=4) -> DynamicVoronoiSim:
    """Create a DynamicVoronoiSim for wound healing assay."""
    sim = DynamicVoronoiSim(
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
    return sim


def setup_wound_healing(n_cells=100, seed=42, wound_width=120, migration_speed=2.0, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, wound_width=wound_width, migration_speed=migration_speed)
    core = load_cfg(sim, Path(__file__).parent / "wound_healing.cfg")

    # Capture init params on the sim so reset_sample() can rebuild
    # the same starting state when triggered by the Reset device.
    sim._wound_init_params = {
        "n_cells": n_cells, "seed": seed,
        "wound_width": wound_width, "migration_speed": migration_speed,
    }

    sim.migration_speed = migration_speed
    # Pre-equilibrate tissue (without wound)
    for _ in range(5):
        sim.step(dt=1.0)
    # Snapshot the post-equilibration / pre-wound state so reset_sample
    # can restore it before re-cutting the same wound.
    sim._wound_init_state = {
        "centers": sim.centers.copy(),
        "alive": sim.alive.copy(),
    }
    # Now cut the initial wound
    sim.create_wound(
        shape="rectangle",
        center=(512 // 2, 512 // 2),
        size=(wound_width, 512),
        jagged=0.5,
    )
    sim._bf_full = None
    sim._nuc_full = None
    sim._mem_full = None

    # Bind a reset_sample() bound method so the Reset state device can
    # call sim.reset_sample() to rebuild the scratch from the snapshot —
    # analogous to moving to a new region of the well plate.  We
    # restore the saved (post-equilibration, pre-step) cell positions
    # and revivify every cell, then re-cut the wound.
    def reset_sample(seed_override=None):
        snap = sim._wound_init_state
        sim.centers[:] = snap["centers"]
        sim.alive[:] = snap["alive"]
        if hasattr(sim, "_renderable"):
            sim._renderable[:] = True
        if hasattr(sim, "apoptosis_stage"):
            sim.apoptosis_stage[:] = 0
        sim._wound_mask = None
        sim.create_wound(
            shape="rectangle",
            center=(512 // 2, 512 // 2),
            size=(wound_width, 512),
            jagged=0.5,
        )
        sim._bf_full = None
        sim._nuc_full = None
        sim._mem_full = None
    sim.reset_sample = reset_sample
    return core, sim
