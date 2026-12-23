"""spheroid backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Living three-dimensional tumour spheroid: cells divide in the oxygenated rim, creep inwards, "
        "die in the necrotic core and shed from the surface. Live/dead staining with Calcein-AM and "
        "propidium iodide; focus through the volume with the z-stage."
    ),
    "channels": ["brightfield", "Calcein-AM", "propidium-iodide"],
    "continuous": True,
    "extra_devices": ["Temperature", "Reset", "RotationStage", "LightSheetY", "LightSheetTiltX", "LightSheetTiltY"],
    "specimen": "Multicellular tumour spheroid (MTS)",
    "modality": "Brightfield + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Focus through the ball from its lower cap (z about -75 um) to the equator (z = 0): the cap is a "
        "crisp carpet of living cells, the equator a green ring around a dark core, and the image fades "
        "and blurs with depth because the light has to cross more tissue. Calcein-AM labels living cells, "
        "propidium iodide the condensed nuclei of dead ones. Watch the rim at 40x: cells round up, line up "
        "their chromosomes and divide within a minute, while dying cells bleb and drop off. Add a drug "
        "with sim.apply_drug('doxorubicin') (red by itself, reaches only the outer cells), 'cisplatin' "
        "(hits dividing cells) or 'staurosporine' (kills all layers) and measure how the live rim shrinks. "
        "Useful for spheroid and cell segmentation, viability gradients and z-stack analysis; "
        "sim.get_ground_truth(), sim.get_section_labels() and sim.get_z_profile() give the true answer."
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
    return core, sim
