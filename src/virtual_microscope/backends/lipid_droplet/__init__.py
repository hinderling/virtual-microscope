"""lipid_droplet backend for virtual-microscope: hepatocytes that store and burn fat.

A living, confluent hepatocyte monolayer with neutral-lipid droplets in phase contrast,
BODIPY 493/503, DAPI and a membrane marker.  Droplets are spheres that tremble, crowd,
dent the nucleus and drain into each other; oleic acid fills the cells, forskolin
empties them.
"""

BACKEND_INFO = {
    "description": (
        "A living hepatocyte monolayer that stores and burns fat. Lipid droplets are solid spheres in three "
        "dimensions: they tremble, crowd, dent the nucleus and drain into each other, next to bile canaliculi, "
        "mitochondria, binucleate cells and the odd dead cell. Lean and steatotic cells sit side by side, and "
        "drugs fill or empty them within a minute."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane", "bodipy-channel"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Hepatocytes with intracellular lipid droplets",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch hepatocytes store and burn fat. Some cells are lean, others steatotic "
        "(fatty) with crowds of droplets that touch, drain into each other and dent "
        "the nucleus. Switch Perfusion to Drug (oleic acid) and droplets light up and "
        "swell within a minute; Drug_B (forskolin) melts them away again. In phase "
        "contrast turn the focus: the bright beads with a dark rim invert. Segment "
        "droplets in the BODIPY channel, nuclei in DAPI and cells in the membrane "
        "channel, and compare with sim.label_images()."
    ),
    "device_effects": {
        "Temperature": "Higher temperature speeds up lipid metabolism and all movement; 4 °C nearly stops them",
        "Perfusion": "Drug = oleic acid (droplets appear and grow), Drug_B = forskolin (droplets shrink), Wash = medium, Fix = stops the sample",
    },
    "key_parameters": {
        "n_cells": "Number of hepatocytes (default 25)",
        "steatotic_fraction": "Fraction of steatotic cells (default 0.4)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.lipid_droplet.sim import LipidDropletSim


def create_sim(
    n_cells=25,
    seed=42,
    steatotic_fraction=0.4,
    normal_n_range=(1, 5),
    steatotic_n_range=(15, 40),
    radius_range=(3.0, 8.0),
    macrovesicular_fraction=0.15,
    width=512,
    height=512,
    internal_scale=4,
) -> LipidDropletSim:
    """Create a hepatocyte culture with lipid droplets.

    ``steatotic_fraction`` of the cells are fatty and hold ``steatotic_n_range`` droplets,
    the others ``normal_n_range``; ``radius_range`` is their typical radius in px and
    ``macrovesicular_fraction`` the share of fatty cells dominated by a few giant droplets.
    """
    sim = LipidDropletSim(
        n_cells=n_cells, width=width, height=height, viewport_width=512, viewport_height=512,
        seed=seed, internal_scale=internal_scale,
    )
    sim.enable_lipid_droplets(
        normal_n_range=normal_n_range, steatotic_n_range=steatotic_n_range, steatotic_fraction=steatotic_fraction,
        radius_range=radius_range, macrovesicular_fraction=macrovesicular_fraction,
    )
    return sim


def setup_lipid_droplet(
    n_cells=25,
    seed=42,
    steatotic_fraction=0.4,
    normal_n_range=(1, 5),
    steatotic_n_range=(15, 40),
    radius_range=(3.0, 8.0),
    macrovesicular_fraction=0.15,
    **kwargs,
):
    """Load the culture into a microscope core; the .cfg defines devices and channels."""
    sim = create_sim(
        n_cells=n_cells, seed=seed, steatotic_fraction=steatotic_fraction, normal_n_range=normal_n_range,
        steatotic_n_range=steatotic_n_range, radius_range=radius_range, macrovesicular_fraction=macrovesicular_fraction,
    )
    core = load_cfg(sim, Path(__file__).parent / "lipid_droplet.cfg")
    return core, sim
