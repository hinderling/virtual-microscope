"""fucci backend for virtual-microscope (FucciSim + FUCCI reporter)."""

BACKEND_INFO = {
    "description": "Simulates 3-color FUCCI2 cell-cycle reporter with mCherry-Cdt1 (G1), mVenus-Geminin (S/G2/M), and far-red H2B-miRFP670 chromatin/mitosis dynamics. Features continuous prophase-to-telophase chromosome segregation, configurable phase durations, temperature, and perfusion.",
    "channels": ["phase-contrast", "mCherry-Cdt1", "mVenus-Geminin", "H2B-miRFP670"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Epithelial cells with FUCCI2 + H2B-miRFP670 chromatin reporter",
    "modality": "Phase-contrast + 3-color epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Track cell-cycle progression and continuous mitotic chromatin dynamics "
        "using the 3-color FUCCI2 + H2B-miRFP670 reporter. G1-phase cells express "
        "mCherry-Cdt1 (red), S/G2/M cells express mVenus-Geminin (green), and "
        "far-red H2B-miRFP670 labels chromatin continuously across interphase "
        "and prophase -> metaphase -> anaphase -> telophase division. "
        "Temperature accelerates or slows cell-cycle progression; perfusion can "
        "deliver cell-cycle inhibitors (e.g. thymidine S-block, nocodazole M-block)."
    ),
    "device_effects": {
        "Temperature": "Higher temperature accelerates cell-cycle progression",
        "Perfusion": "Delivers cell-cycle inhibitors (e.g. thymidine block, nocodazole)",
    },
    "key_parameters": {
        "n_cells": "Initial cell count (default 60)",
        "g1_duration": "G1 phase duration in steps (default 30)",
        "s_duration": "S phase duration in steps (default 15)",
    },
}

from pathlib import Path

from virtual_microscope.backends.fucci.sim import FucciSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=60, seed=42, g1_duration=30, s_duration=15, g2_duration=10, m_duration=8, division_on_m=True, width=512, height=512, internal_scale=4) -> FucciSim:
    """Create a FucciSim for FUCCI cell cycle imaging."""
    sim = FucciSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.39,
        internal_scale=internal_scale,
        textured_nuclei=True,
    )
    sim._fucci_init_kwargs = dict(
        g1_duration=g1_duration,
        s_duration=s_duration,
        g2_duration=g2_duration,
        m_duration=m_duration,
        division_on_m=division_on_m,
    )
    sim.enable_fucci_reporter(
        g1_duration=g1_duration,
        s_duration=s_duration,
        g2_duration=g2_duration,
        m_duration=m_duration,
        division_on_m=division_on_m,
        core=None,
    )
    return sim


def setup_fucci(n_cells=60, seed=42, g1_duration=30, s_duration=15, g2_duration=10, m_duration=8, division_on_m=True, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, g1_duration=g1_duration, s_duration=s_duration, g2_duration=g2_duration, m_duration=m_duration, division_on_m=division_on_m)
    core = load_cfg(sim, Path(__file__).parent / "fucci.cfg")
    return core, sim
