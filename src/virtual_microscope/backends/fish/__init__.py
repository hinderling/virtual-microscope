"""fish backend for virtual-microscope: two-colour smFISH in fixed adherent cells."""

BACKEND_INFO = {
    "description": (
        "Fixed, spread cells hybridised with two smFISH probe sets, rendered in 3-D through a "
        "physical widefield PSF: every mRNA is a diffraction-limited spot at its own height that "
        "opens into rings when it leaves focus, active genes are the few brighter dots inside the "
        "nucleus, and lipofuscin, stuck probe and precipitate are there to be told apart from "
        "signal. Expression varies from cells with none to cells with hundreds of transcripts; "
        "the count of every cell is known exactly."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane", "fish-channel", "fish-green-channel"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Electrode", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Fixed adherent epithelial cells hybridised with two-colour smFISH probes",
    "modality": "Phase-contrast + high-NA epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Count single mRNAs per cell. Segment nuclei in 'DAPI' and cells in 'membrane', then detect "
        "spots in 'fish-channel' (a bursty gene that is amplified in some cells) and "
        "'fish-green-channel' (an evenly expressed housekeeping gene). Focus through the cell at "
        "40x or 100x: one plane shows only part of the molecules, so take a z-stack and project it. "
        "Look for 1-10 bright transcription sites in the nucleus and divide their brightness by that "
        "of a single mRNA to get the number of nascent transcripts. Mitotic cells are round, have no "
        "transcription sites and keep RNA off their chromosomes. Spots seen in both colours are "
        "lipofuscin or precipitate: false positives. Set Fluidics='wash' to strip the probes (the "
        "no-probe control: what remains is background) and 'probe' to hybridise again. Compare with "
        "sim.get_fish_copy_numbers(), sim.get_spots() and sim.get_label_image()."
    ),
    "device_effects": {
        "Fluidics": "'wash' strips the FISH probes within ~20 s, 'probe' hybridises them again; 'buffer' and the others leave the slide as it is",
        "Perfusion": "'Wash' and 'Probe' act like the Fluidics positions; drugs and flow do nothing to fixed cells",
        "Modality": "'confocal' and 'lattice_lightsheet' reject out-of-focus light, 'sted_burst' also sharpens the spots",
        "DeformableMirror": "Zernike aberrations: spots turn into streaks, crosses and comets",
        "Temperature": "No biological effect (fixed specimen); a warm camera is slightly noisier",
        "Electrode": "No effect on fixed cells",
    },
    "key_parameters": {
        "n_cells": "Number of adherent cells in the world (default 40)",
        "locus_copies": "Normal gene copy number per nucleus (default 2)",
        "amplified_fraction": "Fraction of cells with extra copies of the red gene (default 0.20)",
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
    """Create a :class:`FishSim`. The same seed always gives the same slide."""
    return FishSim(
        n_cells=n_cells,
        width=width,
        height=height,
        seed=seed,
        internal_scale=internal_scale,
        locus_copies=locus_copies,
        amplified_fraction=amplified_fraction,
        deleted_fraction=deleted_fraction,
        amplified_copies_range=amplified_copies_range,
    )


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
