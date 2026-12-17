"""fish backend for virtual-microscope (FishSim + clinical HER2/CEP17 FISH probes)."""

BACKEND_INFO = {
    "description": "Simulates fluorescence in situ hybridisation (FISH) with punctate probe signals in nuclei. Supports gene amplification and deletion with temperature, perfusion, and electrode.",
    "channels": ["phase-contrast", "DAPI", "membrane", "fish-channel", "fish-green-channel"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Electrode", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Tissue section with FISH probes",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Examine fluorescence in situ hybridisation (FISH) signals in an "
        "epithelial tissue section. Each nucleus contains punctate probe signals "
        "indicating gene copy number. A fraction of cells show amplification "
        "(extra copies forming tight HSR clusters) or deletion (fewer copies). "
        "Useful for training HER2-FISH scoring algorithms."
    ),
    "device_effects": {
        "Temperature": "No biological effect (static specimen); adjusts thermal noise",
        "Perfusion": "No biological effect on fixed tissue",
        "Electrode": "No biological effect on fixed tissue",
    },
    "key_parameters": {
        "n_cells": "Number of cells in the tissue section (default 40)",
        "locus_copies": "Normal gene copy number (default 2)",
        "amplified_fraction": "Fraction of cells with gene amplification (default 0.15)",
    },
}

from pathlib import Path

from virtual_microscope.backends.fish.sim import FishSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    n_cells=40,
    seed=42,
    locus_copies=2,
    amplified_fraction=0.15,
    deleted_fraction=0.10,
    amplified_copies_range=(5, 10),
    width=512,
    height=512,
    internal_scale=4,
) -> FishSim:
    """Create a FishSim for clinical interphase FISH probe imaging."""
    sim = FishSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.6,
        nucleus_fraction=0.32,
        internal_scale=internal_scale,
        textured_nuclei=True,
    )
    sim._fish_init_kwargs = {
        "locus_copies": locus_copies,
        "amplified_fraction": amplified_fraction,
        "deleted_fraction": deleted_fraction,
        "amplified_copies_range": amplified_copies_range,
    }
    sim.enable_fish_probes(
        core=None,
        locus_copies=locus_copies,
        amplified_fraction=amplified_fraction,
        deleted_fraction=deleted_fraction,
        amplified_copies_range=amplified_copies_range,
        probe_intensity=235.0,
        probe_intensity_std=16.0,
        fwhm_world_px=1.25,
        cluster_amplified=True,
    )
    return sim


def setup_fish(
    n_cells=40,
    seed=42,
    locus_copies=2,
    amplified_fraction=0.15,
    deleted_fraction=0.10,
    amplified_copies_range=(5, 10),
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells,
        seed=seed,
        locus_copies=locus_copies,
        amplified_fraction=amplified_fraction,
        deleted_fraction=deleted_fraction,
        amplified_copies_range=amplified_copies_range,
    )
    core = load_cfg(sim, Path(__file__).parent / "fish.cfg")
    return core, sim
