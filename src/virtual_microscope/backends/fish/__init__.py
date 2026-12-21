"""fish backend for virtual-microscope (FishSim + 60x high-NA smFISH / interphase FISH)."""

BACKEND_INFO = {
    "description": (
        "Simulates crisp 60x high-NA dual-color fluorescence in situ hybridisation "
        "(smFISH / interphase FISH): sharp DAPI nuclear chromatin & dark nucleoli, "
        "faint textured adherent cytoplasmic cell silhouettes, and ultra-crisp "
        "diffraction-limited red/orange & green mRNA and nuclear probe puncta with "
        "3D Z-focus and cell-to-cell transcriptional bursting / gene amplification."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane", "fish-channel", "fish-green-channel"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Electrode", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Fixed adherent epithelial cells with dual-color smFISH / interphase FISH probes",
    "modality": "Phase-contrast + high-NA epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Examine high-NA dual-color FISH and single-molecule mRNA puncta in fixed "
        "adherent cells. DAPI ('DAPI') reveals crisp chromatin-textured nuclei with "
        "dark nucleoli; 'fish-channel' (red/orange) and 'fish-green-channel' (green) "
        "reveal ultra-crisp diffraction-limited nuclear transcription/gene-copy foci "
        "plus cytoplasmic mRNA puncta over faint textured cytoplasmic silhouettes. "
        "Use 40x objective and Z-stage focus sweeps to resolve 3D spot planes, and "
        "query sim.get_fish_copy_numbers() for ground-truth gene copy / amplification counts."
    ),
    "device_effects": {
        "Temperature": "No biological effect (fixed specimen); mildly modulates sCMOS thermal/dark noise",
        "Perfusion": "No biological effect on fixed tissue",
        "Electrode": "No biological effect on fixed tissue",
    },
    "key_parameters": {
        "n_cells": "Number of adherent cells in the world (default 40)",
        "locus_copies": "Normal diploid nuclear gene copy number (default 2)",
        "amplified_fraction": "Fraction of cells with gene amplification / transcriptional bursting (default 0.20)",
    },
}

from pathlib import Path

from virtual_microscope.backends.fish.sim import FishSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    n_cells=40,
    seed=42,
    locus_copies=2,
    amplified_fraction=0.20,
    deleted_fraction=0.10,
    amplified_copies_range=(5, 10),
    width=512,
    height=512,
    internal_scale=4,
) -> FishSim:
    """Create a FishSim for crisp 60x high-NA dual-color FISH & smFISH imaging."""
    sim = FishSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.6,
        nucleus_fraction=0.35,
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
        probe_intensity=242.0,
        probe_intensity_std=16.0,
        fwhm_world_px=0.50,
        cluster_amplified=True,
    )
    return sim


def setup_fish(
    n_cells=40,
    seed=42,
    locus_copies=2,
    amplified_fraction=0.20,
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
    core = load_cfg(
        sim,
        Path(__file__).parent / "fish.cfg",
        realtime=kwargs.get("realtime"),
    )
    return core, sim
