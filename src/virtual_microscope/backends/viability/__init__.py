"""viability backend for virtual-microscope (ViabilitySim + dense 20x Calcein-AM / EthD-1 staining)."""

BACKEND_INFO = {
    "description": (
        "Simulates a dense 20x epithelial monolayer with Live/Dead viability "
        "staining: Calcein-AM (live green cytoplasm with perinuclear heterogeneity "
        "and crisp intercellular borders) and Ethidium homodimer-1 / PI (compact "
        "glowing red-orange dead nuclei). Supports cytotoxic drug perfusion and "
        "thermal cytotoxicity."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane", "calcein-channel", "pi-channel"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Fluidics", "Reset", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Dense 20x epithelial monolayer with Calcein-AM / EthD-1 live/dead staining",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Assess cell viability in a dense 20x epithelial monolayer using "
        "Calcein-AM ('calcein-channel', live emerald-green cytoplasm) and "
        "Ethidium homodimer-1 / PI ('pi-channel', compact glowing red-orange "
        "dead nuclei). Start at baseline viability (default live_fraction=0.88), "
        "then induce dose/time-dependent cytotoxicity via Perfusion ('Drug' state 4 "
        "or 'Drug_B' state 5), Fluidics ('drug_A'/'drug_B'), thermal stress "
        "(Temperature >= 45 C), or sim.set_cytotoxic_drug(True, hazard_rate=0.08). "
        "Switch Perfusion back to 'Off'/'Medium'/'Wash' to halt ongoing killing, "
        "and query sim.get_viability_state() for ground-truth live/dead/dying counts."
    ),
    "device_effects": {
        "Temperature": "Physiological 37 C preserves viability; extreme heat (>=45 C) induces progressive cell death",
        "Perfusion": "States 'Drug' (4) and 'Drug_B' (5) perfuse cytotoxic agents causing Calcein leakage and PI nuclear uptake; 'Off'/'Medium'/'Wash' halts toxicity",
        "Fluidics": "Reagents 'drug_A'/'drug_B' deliver cytotoxic stress; 'buffer'/'wash' clears drug",
    },
    "key_parameters": {
        "n_cells": "Number of cells in the dense 20x monolayer (default 190)",
        "live_fraction": "Initial fraction of live cells at baseline (default 0.88)",
    },
}

from pathlib import Path

from virtual_microscope.backends.viability.sim import ViabilitySim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=190, seed=42, live_fraction=0.88, width=512, height=512, internal_scale=4) -> ViabilitySim:
    """Create a ViabilitySim for dense 20x Calcein-AM / EthD-1 viability staining."""
    sim = ViabilitySim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.72,
        nucleus_fraction=0.33,
        internal_scale=internal_scale,
        textured_nuclei=True,
    )
    sim._viab_init_kwargs = {
        "live_fraction": live_fraction,
        "rng_seed": seed + 1000,
    }
    sim.enable_viability_staining(
        core=None,
        live_fraction=live_fraction,
        calcein_intensity=130.0,
        pi_intensity=160.0,
        calcein_dead_fraction=0.05,
        rng_seed=seed + 1000,
    )
    return sim


def setup_viability(n_cells=190, seed=42, live_fraction=0.88, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, live_fraction=live_fraction)
    core = load_cfg(
        sim,
        Path(__file__).parent / "viability.cfg",
        realtime=kwargs.get("realtime"),
    )
    return core, sim
