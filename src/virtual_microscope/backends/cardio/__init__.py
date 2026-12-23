"""cardio backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Confluent human iPSC-derived cardiomyocyte culture, beating in real time: every cell "
        "is its own excitable unit, coupled to the neighbours it actually touches, so waves "
        "start at a pacemaker cell and spread across the dish cell by cell. Each myocyte pulls "
        "along its own axis and the whole elastic sheet deforms, dragging quiet neighbours, "
        "stromal cells and debris with it. GCaMP6f calcium, Cx43-mScarlet3 gap junctions and "
        "true Zernike phase contrast, with optical pacing, Q10 temperature and perfusion."
    ),
    "channels": ["phase-contrast", "GCaMP", "cell-junctions"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "RotationStage", "DeformableMirror", "SIMPattern"],
    "specimen": "iPSC-derived cardiomyocytes",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Time runs in seconds: at the default 1 Hz the layer beats once a second and a wave "
        "needs about a quarter of a second to cross the 10x field. Phase-contrast (and "
        "DIC/Brightfield/Darkfield on a modular rig) shows myofibril bundles with Z-line "
        "striation that shortens in systole -- plain at 40x in the better-differentiated "
        "cells, absent in the immature ones -- oval and binucleate nuclei with nucleoli, "
        "wide flat stromal cells that the myocytes grow over, gaps in the layer, and dead "
        "cells and debris that ride along with every beat. GCaMP6f shows the wave arrive cell by cell "
        "with a fast rise and a slow decay, spontaneous local release in leaky cells between "
        "beats, and the odd ectopic run; cell-junctions resolves the Cx43 plaques that carry "
        "it. Watch for beat-to-beat variation and for a quiet cell that stays dark. "
        "Use SLM to pace optically (lit myocytes fire at 1.7 Hz and capture the dish), "
        "Perfusion for isoproterenol (Drug: faster, stronger), blebbistatin (Drug_B: the "
        "twitch stops while calcium keeps cycling), verapamil, lidocaine (slower conduction) "
        "or caffeine, with reversible Wash/Off and Fix; Temperature for Q10 ≈ 2 chronotropy "
        "(the medium takes a few seconds to follow); ZStage to focus through the layer."
    ),
    "device_effects": {
        "SLM": "Lit myocytes become a 1.7 Hz pacemaker and launch waves that capture the dish",
        "Temperature": "Beat rate and kinetics follow the set temperature (Q10 ≈ 2 around 37°C), with a few seconds of lag",
        "Perfusion": (
            "Drug: isoproterenol (+50% rate, +inotropy, leakier stores); "
            "Drug_B: blebbistatin (the twitch stops, the calcium transient does not); "
            "also verapamil, lidocaine and caffeine; "
            "Wash/Off: reversible washout; Fix: the layer stops moving over about a second"
        ),
        "ZStage": "Focus through the layer: substrate-level myofibrils, nuclei, and granules and debris above",
    },
    "key_parameters": {
        "n_cells": "Number of cells in the dish, myocytes and stroma together (default 300)",
        "normal_freq": "Pacemaker rate in Hz, i.e. beats per second (default 1.0)",
        "arrhythmia_fraction": "Size of the ectopic focus; 0 disables ectopic firing (default 0.12)",
    },
}

from pathlib import Path

from virtual_microscope.backends.cardio.sim import CardioSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    grid_size=512,
    n_cells=300,
    normal_freq=1.0,
    arrhythmia_freq=1.8,
    arrhythmia_fraction=0.12,
    coupling_strength=2.0,
    seed=42,
    internal_scale=4,
) -> CardioSim:
    """Create a mechanically coupled cardiomyocyte syncytium simulation."""
    return CardioSim(
        grid_size=grid_size,
        viewport_width=512,
        viewport_height=512,
        n_cells=n_cells,
        normal_freq=normal_freq,
        arrhythmia_freq=arrhythmia_freq,
        arrhythmia_fraction=arrhythmia_fraction,
        coupling_strength=coupling_strength,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_cardio(
    grid_size=512,
    n_cells=300,
    normal_freq=1.0,
    arrhythmia_freq=1.8,
    arrhythmia_fraction=0.12,
    coupling_strength=2.0,
    seed=42,
    internal_scale=4,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        grid_size=grid_size,
        n_cells=n_cells,
        normal_freq=normal_freq,
        arrhythmia_freq=arrhythmia_freq,
        arrhythmia_fraction=arrhythmia_fraction,
        coupling_strength=coupling_strength,
        seed=seed,
        internal_scale=internal_scale,
    )
    # A twitch takes a quarter of a second: tick often enough to show it as one smooth motion
    core = load_cfg(sim, Path(__file__).parent / "cardio.cfg", tick_hz=30)
    core.setState("Temperature", 4)  # 37°C
    return core, sim
