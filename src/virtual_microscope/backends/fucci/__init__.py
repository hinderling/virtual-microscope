"""fucci backend for virtual-microscope (FucciSim + 3-color FUCCI2 + H2B-miRFP670)."""

BACKEND_INFO = {
    "description": (
        "Simulates a dense confluent epithelial monolayer with 3-color FUCCI2 "
        "(mCherry-Cdt1 G1 red, mVenus-Geminin S/G2/M green, golden-amber G1/S) "
        "and constitutive H2B-miRFP670 chromatin/mitosis dynamics in true "
        "homeostatic dynamic steady state (ongoing mitoses balanced by physiological "
        "crowding-induced cell extrusion)."
    ),
    "channels": ["phase-contrast", "mCherry-Cdt1", "mVenus-Geminin", "H2B-miRFP670"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Dense confluent epithelial monolayer with FUCCI2 + H2B-miRFP670 chromatin reporter",
    "modality": "Phase-contrast + 3-color epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Track continuous asynchronous cell-cycle progression and mitotic "
        "chromatin segregation in a dense confluent monolayer using 3-color "
        "FUCCI2 + H2B-miRFP670. G1-phase cells express mCherry-Cdt1 (red), "
        "early-S cells co-express both (golden-amber), S/G2 cells express "
        "mVenus-Geminin (green), and H2B-miRFP670 labels chromatin continuously "
        "across interphase and prophase -> metaphase -> anaphase -> telophase. "
        "At confluence, physiological crowding-induced cell extrusion balances "
        "ongoing mitoses so the tissue maintains a dynamic homeostatic steady "
        "state indefinitely without freezing. Use Temperature to scale cycle "
        "rate, Perfusion='Drug' (state 4) for thymidine S-phase block, "
        "Perfusion='Drug_B' (state 5) for nocodazole metaphase arrest, and "
        "Perfusion='Off'/'Medium'/'Wash' to release arrest. Query "
        "sim.get_fucci_state() for phase counts, total_divisions, and total_extrusions."
    ),
    "device_effects": {
        "Temperature": "Scales cell-cycle progression rate (Q10 ~ 2.0, optimal 37°C)",
        "Perfusion": "State 'Drug' (4) induces thymidine S-phase block; 'Drug_B' (5) induces nocodazole M-phase metaphase arrest; 'Off'/'Medium'/'Wash' releases arrest",
    },
    "key_parameters": {
        "n_cells": "Initial dense monolayer cell count (default 135)",
        "g1_duration": "G1 phase duration in steps (default 30)",
        "s_duration": "S phase duration in steps (default 15)",
        "g2_duration": "G2 phase duration in steps (default 10)",
        "m_duration": "M phase duration in steps (default 8)",
    },
}

from pathlib import Path

from virtual_microscope.backends.fucci.sim import FucciSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=135, seed=42, g1_duration=30, s_duration=15, g2_duration=10, m_duration=8, division_on_m=True, width=512, height=512, internal_scale=4) -> FucciSim:
    """Create a FucciSim for dense confluent FUCCI2 + H2B-miRFP670 imaging."""
    sim = FucciSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.45,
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


def setup_fucci(n_cells=135, seed=42, g1_duration=30, s_duration=15, g2_duration=10, m_duration=8, division_on_m=True, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, g1_duration=g1_duration, s_duration=s_duration, g2_duration=g2_duration, m_duration=m_duration, division_on_m=division_on_m)
    core = load_cfg(
        sim,
        Path(__file__).parent / "fucci.cfg",
        realtime=kwargs.get("realtime"),
    )
    return core, sim
