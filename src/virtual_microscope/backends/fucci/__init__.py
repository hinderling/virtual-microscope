"""fucci backend for virtual-microscope (Homeostatic FUCCI2 + H2B + SYTOX-Blue Monolayer)."""

BACKEND_INFO = {
    "description": (
        "Simulates a homeostatic proliferating & apoptosing epithelial monolayer "
        "with 4-color live-cell fluorescence: FUCCI2 cell-cycle reporters "
        "(mCherry-Cdt1 G1 red, mVenus-Geminin S/G2/M green, golden-amber G1/S), "
        "constitutive H2B-miRFP670 chromatin (mitotic chromosome segregation & "
        "apoptotic pyknosis/karyorrhexis), and orthogonal SYTOX-Blue dead-cell "
        "viability staining. At physiological baseline (37°C, Perfusion=Off), "
        "ongoing mitoses continuously balance multi-step apoptotic turnover "
        "(surface blebbing -> chromatin condensation -> SYTOX-Blue permeabilization "
        "-> extrusion) to sustain a tight homeostatic steady state indefinitely."
    ),
    "channels": [
        "phase-contrast",
        "mCherry-Cdt1",
        "mVenus-Geminin",
        "H2B-miRFP670",
        "SYTOX-Blue",
    ],
    "continuous": True,
    "extra_devices": [
        "Temperature",
        "Perfusion",
        "Fluidics",
        "Reset",
        "Modality",
        "DeformableMirror",
        "SIMPattern",
    ],
    "specimen": (
        "Homeostatic confluent epithelial monolayer with FUCCI2 + H2B-miRFP670 "
        "chromatin + SYTOX-Blue apoptotic viability stain"
    ),
    "modality": "Phase-contrast + 4-color epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Image continuous proliferation <-> apoptosis homeostasis and cytotoxic "
        "pharmacology in a dense epithelial monolayer across 5 channels: "
        "phase-contrast (cobblestone sheet with smooth mitotic rounding halos "
        "and refractile apoptotic surface blebs), mCherry-Cdt1 (red G1), "
        "mVenus-Geminin (green S/G2/M, golden-amber early-S overlap), "
        "H2B-miRFP670 (far-red chromatin across interphase, mitosis, and "
        "apoptotic pyknosis), and SYTOX-Blue (UV/SCFP2 dead-cell nuclear stain "
        "excluded from live cells and bright in permeabilized late-apoptotic "
        "pyknotic/fragmented nuclei). At 37°C baseline, ongoing mitotic divisions "
        "continuously balance multi-step apoptotic deaths and extrusions. "
        "Apply Perfusion='Drug' (state 4, staurosporine) to arrest G1/S entry "
        "and trigger a dramatic SYTOX-Blue+ apoptosis surge; Perfusion='Drug_B' "
        "(state 5, CDK4/6 inhibitor palbociclib) for cytostatic G1 arrest "
        "(mCherry-Cdt1+) without killing cells; Perfusion='Wash'/'Off' to clear "
        "drug and dead corpses so surviving cells proliferate back to confluence; "
        "Temperature >= 42°C for thermal apoptosis (low temp slows cell cycle); "
        "and Reset='Trigger' to restore a fresh monolayer. Query "
        "sim.get_fucci_state() for phase counts, n_alive, n_apoptotic, "
        "n_sytox_positive, total_divisions, total_apoptoses, and total_extrusions."
    ),
    "device_effects": {
        "Temperature": "37°C optimal homeostasis; low temp slows cycle (Q10 ~ 2.0); >= 42°C induces thermal apoptosis",
        "Perfusion": "'Drug' (4) induces staurosporine cytotoxicity & SYTOX-Blue+ apoptosis surge; 'Drug_B' (5) induces cytostatic G1 arrest (CDK4/6i) without killing; 'Wash'/'Off' clears drug for proliferation recovery",
        "Fluidics": "'drug_A' delivers cytotoxic apoptosis inducer after dead-volume delay; 'drug_B' delivers cytostatic G1 inhibitor; 'buffer' washes out",
        "Reset": "Triggering Reset restores a fresh confluent homeostatic baseline monolayer",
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
