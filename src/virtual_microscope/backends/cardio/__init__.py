"""cardio backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Mechanically coupled beating human iPSC-derived cardiomyocyte syncytium "
        "with anisotropic Aliev-Panfilov cardiac wave propagation, live 2D viscoelastic "
        "tissue contraction & Z-disc sarcomere shortening, GCaMP6f Ca2+ transients, "
        "discrete Cx43 intercalated discs, SLM optical pacing, Temperature Q10, and Perfusion pharmacology."
    ),
    "channels": ["phase-contrast", "GCaMP", "cell-junctions"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "RotationStage", "DeformableMirror", "SIMPattern"],
    "specimen": "iPSC-derived cardiomyocytes",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Observe a mechanically coupled beating monolayer of elongated, branching "
        "iPSC-derived cardiomyocytes. Phase-contrast (and DIC/Brightfield/Darkfield via "
        "OpticalPathField) reveals swirling myofibrillar streams, crisp transverse Z-disc "
        "striations that visibly shorten during systole, oval/binucleate nuclei with dark "
        "nucleoli, and propagating elastic contraction waves pulling adjacent cells. "
        "GCaMP6f tracks smooth anisotropic Ca2+ waves with oval nuclear exclusions, while "
        "cell-junctions resolves discrete punctate Cx43 intercalated disc plaques. "
        "Use SLM to optically pace and capture arrhythmic ectopic foci, Perfusion to deliver "
        "isoproterenol (Drug: +rate/+inotropy) or blebbistatin (Drug_B: uncouples mechanical "
        "contraction while Ca2+ keeps firing) with reversible Wash/Off recovery, Temperature "
        "for Q10 ≈ 2.0 chronotropy, and ZStage for fine axial focus sectioning."
    ),
    "device_effects": {
        "SLM": "Optogenetically depolarizes illuminated excitable cells, launching waves that capture and override arrhythmia",
        "Temperature": "Beat frequency and conduction kinetics scale with temperature (Q10 ≈ 2.0 around 37°C)",
        "Perfusion": (
            "Drug: isoproterenol (+50% rate, +inotropy); "
            "Drug_B: blebbistatin (uncouples mechanical twitch while Ca2+ waves continue); "
            "Wash/Off: reversible washout; Fix: freezes live tissue"
        ),
        "ZStage": "Fine axial sectioning across basal myofibrils, mid-plane nuclei/sarcomeres, and apical granules",
    },
    "key_parameters": {
        "n_cells": "Number of cardiomyocytes (default 300)",
        "normal_freq": "Primary pacemaker frequency in Hz (default 1.0)",
        "arrhythmia_fraction": "Fraction of cells near ectopic focus; 0 disables ectopic firing (default 0.12)",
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
