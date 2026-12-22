"""mito backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates a multi-cell 60x confocal field (3-5 neighboring spread mammalian cells) with branching perinuclear mitochondrial networks dual-stained with MitoTracker Green and TMRM membrane-potential dye, DAPI nuclei, continuous homeostatic fission/fusion steady state, and reversible CCCP depolarization & fragmentation.",
    "channels": ["brightfield", "DAPI", "MitoTracker", "TMRM"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Multi-cell monolayer of spread mammalian cells with MitoTracker Green + TMRM mitochondria and DAPI nuclei",
    "modality": "Phase-contrast brightfield + multi-channel 60x confocal/epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Image 3-5 neighboring spread mammalian cells harboring dense branching perinuclear "
        "mitochondrial networks wrapped around dark oval nuclear voids. Acquire MitoTracker Green "
        "(structural mitochondrial mass) and TMRM (Nernstian membrane potential Δψm) alongside "
        "DAPI nuclei and phase-contrast brightfield. At baseline, balanced fission, fusion, and "
        "sinuous cytoskeletal motility maintain a continuous steady-state reticulum indefinitely. "
        "Switch Perfusion to Drug (CCCP) to depolarize TMRM and progressively fragment tubules "
        "into swollen beads/puncta; switch Perfusion to Wash or Off to cleanly re-fuse the tubular "
        "network and restore TMRM membrane potential back to steady state."
    ),
    "device_effects": {
        "Perfusion": "Drug applies CCCP uncoupler (depolarizes TMRM & fragments tubules); Drug_B applies oligomycin; Wash/Off washes out drug and triggers tubular re-fusion & Δψm recovery; Fix arrests live dynamics",
        "Temperature": "Modulates fission, fusion, and cytoskeletal motility rates with Q10≈2 kinetics (optimal 37°C)",
        "Modality": "Switches optical resolution between widefield_scout, confocal (0.7x PSF), and sted_burst (0.25x PSF on MitoTracker)",
        "DeformableMirror": "Applies Zernike optical aberrations or adaptive optics correction",
        "SIMPattern": "Applies structured illumination excitation stripes for super-resolution imaging",
    },
    "key_parameters": {
        "n_tubules": "Initial total mitochondrial tubules across the multi-cell field (default 380)",
        "fragmentation": "Baseline fragmentation level 0–1 (default 0.0)",
        "fission_rate": "Baseline fission probability per step (default 0.03)",
        "fusion_rate": "Baseline fusion probability per step (default 0.03)",
        "n_cells": "Number of full interior spread cells in the field (default 3, range 3–5)",
    },
}

from pathlib import Path

from virtual_microscope.backends.mito.sim import MitoSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    world_size=512,
    n_tubules=520,
    fragmentation=0.0,
    fission_rate=0.03,
    fusion_rate=0.03,
    n_cells=3,
    seed=42,
    fixed_dt=1.0,
    internal_scale=4,
) -> MitoSim:
    """Create a multi-cell mitochondria simulation."""
    return MitoSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_tubules=n_tubules,
        fragmentation=fragmentation,
        fission_rate=fission_rate,
        fusion_rate=fusion_rate,
        n_cells=n_cells,
        seed=seed,
        fixed_dt=fixed_dt,
        internal_scale=internal_scale,
    )


def setup_mito(
    world_size=512,
    n_tubules=520,
    fragmentation=0.0,
    fission_rate=0.03,
    fusion_rate=0.03,
    n_cells=3,
    seed=42,
    fixed_dt=1.0,
    internal_scale=4,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        world_size=world_size,
        n_tubules=n_tubules,
        fragmentation=fragmentation,
        fission_rate=fission_rate,
        fusion_rate=fusion_rate,
        n_cells=n_cells,
        seed=seed,
        fixed_dt=fixed_dt,
        internal_scale=internal_scale,
    )
    core = load_cfg(sim, Path(__file__).parent / "mito.cfg")
    return core, sim
