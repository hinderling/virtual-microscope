"""stress_granule backend: crawling G3BP1-GFP cells whose stress granules condense and dissolve."""

BACKEND_INFO = {
    "description": (
        "Spread, crawling cells that express the stress granule protein G3BP1-GFP. Without "
        "stress the protein is dissolved: a soft glow that is brightest where the cell is thick, "
        "with a dark nucleus and dark vesicles. Under arsenite, heat or light it condenses into "
        "many small droplets that jiggle, ride along microtubules, touch, fuse and round up while "
        "the glow between them fades, and it dissolves again after washout."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane", "granule-channel"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Adherent human cells with G3BP1-GFP stress granule reporter",
    "modality": "Phase contrast + widefield epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Start in 'granule-channel' at 20x or 40x and watch one full cycle in about a minute and a "
        "half. At 37 C without drug the G3BP1-GFP is diffuse; now and then one or two cells show a "
        "short spontaneous episode. Trigger assembly with (1) heat shock: Temperature >= 42 C; "
        "(2) arsenite: Perfusion='Drug' (state 4) or 'Drug_B' (state 5), or Fluidics='drug_A'/"
        "'drug_B'; (3) light: project an SLM mask, only illuminated cells respond; or (4) "
        "sim.set_stress_granule_active(True). First specks appear after about 10 s, by 30 s there "
        "are dozens per cell, and then their number falls while their size grows, because they fuse "
        "and compete for the same protein. Measure this together with the falling intensity of the "
        "cytosol. Return to 37 C and wash (Perfusion 'Off'/'Medium'/'Wash', Fluidics 'buffer'/"
        "'wash') and everything dissolves within 20-30 s; the cycle can be repeated. Cells differ in "
        "expression level and in how early they respond. sim.get_stress_granule_state() returns "
        "counts, sim.get_granules() positions and radii, and sim.get_label_masks() cell, nucleus "
        "and granule labels of the current view to score a segmentation."
    ),
    "device_effects": {
        "Temperature": "Heat shock (>=42 C) makes G3BP1 condense into granules; back at 37 C they dissolve. In the cold all movement slows down",
        "Perfusion": "States 'Drug' (4) / 'Drug_B' (5) deliver arsenite, which induces assembly; 'Off' (0) / 'Medium' (1) / 'Wash' (6) wash it out and the granules dissolve; 'Fix' (8) stops all movement",
        "Fluidics": "Reagents 'drug_A'/'drug_B' induce assembly; 'buffer'/'wash' lets the granules dissolve",
        "SLM": "Light induces granules only where the mask hits a cell; they dissolve once the mask is cleared",
    },
    "key_parameters": {
        "n_cells": "Number of cells in the 512 x 512 um field (default 40)",
        "formation_rate": "How fast granules nucleate and grow (default 0.42)",
        "dissolution_rate": "How fast they dissolve after washout (default 0.09)",
        "max_foci_per_cell": "Most granules in one cell (default 36)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.stress_granule.sim import StressGranuleSim


def create_sim(
    n_cells=40,
    seed=42,
    foci_radius_range=(2.0, 4.0),
    max_foci_per_cell=36,
    formation_rate=0.42,
    dissolution_rate=0.09,
    heterogeneity=0.32,
    width=512,
    height=512,
    internal_scale=4,
) -> StressGranuleSim:
    """Create the simulation without a microscope around it."""
    return StressGranuleSim(
        n_cells=n_cells,
        width=width,
        height=height,
        seed=seed,
        internal_scale=internal_scale,
        foci_radius_range=foci_radius_range,
        max_foci_per_cell=max_foci_per_cell,
        formation_rate=formation_rate,
        dissolution_rate=dissolution_rate,
        heterogeneity=heterogeneity,
    )


def setup_stress_granule(
    n_cells=40,
    seed=42,
    foci_radius_range=(2.0, 4.0),
    max_foci_per_cell=36,
    formation_rate=0.42,
    dissolution_rate=0.09,
    heterogeneity=0.32,
    **kwargs,
):
    """Create the simulation and a microscope core with the devices of stress_granule.cfg."""
    sim = create_sim(
        n_cells=n_cells,
        seed=seed,
        foci_radius_range=foci_radius_range,
        max_foci_per_cell=max_foci_per_cell,
        formation_rate=formation_rate,
        dissolution_rate=dissolution_rate,
        heterogeneity=heterogeneity,
    )
    core = load_cfg(
        sim,
        Path(__file__).parent / "stress_granule.cfg",
        realtime=kwargs.get("realtime"),
    )
    return core, sim
