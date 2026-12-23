"""dictyostelium backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Simulates Dictyostelium discoideum collective chemotaxis with individually "
        "resolved streaming amoebae, fine branching dendritic rivulets, granular "
        "cobblestone aggregation mounds, cAMP wave relay, bPAC SLM optogenetics, "
        "and temperature control."
    ),
    "channels": ["dark-field", "GFP", "cAMP-reporter"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "SIMPattern", "Reset"],
    "specimen": "Dictyostelium discoideum (social amoeba)",
    "modality": "Dark-field / phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch hundreds of individually resolved Dictyostelium amoebae stream head-to-tail "
        "along fine branching dendritic rivulets toward granular aggregation mounds. "
        "Pacemaker centers emit periodic cAMP pulses relayed outward as concentric/spiral "
        "waves (visible in cAMP-reporter). Trigger artificial bPAC cAMP pulses and redirect "
        "chemotaxis by projecting a binary mask onto the SLM (core.setSLMImage + "
        "core.displaySLMImage). Adjust Temperature (Q10=2.0 around 22°C) to accelerate or "
        "slow relay and streaming kinetics, or trigger Reset (core.setState('Reset', 1)) to "
        "re-seed a fresh vegetative amoeba lawn with new pacemaker positions."
    ),
    "device_effects": {
        "SLM": (
            "Optogenetic bPAC stimulation: projecting an illuminated mask via "
            "setSLMImage + displaySLMImage deposits local cAMP, launches outward "
            "cAMP waves from the illuminated region, and redirects nearby streaming amoebae"
        ),
        "Temperature": (
            "Q10=2.0 kinetics around 22°C (10°C cold slowdown, 22°C optimal, >30°C heat "
            "suppression); scales cAMP relay frequency and chemotactic streaming speed"
        ),
        "Reset": (
            "One-shot reset (setState('Reset', 1) / 'Trigger'): clears cAMP field and "
            "re-initializes a fresh vegetative amoeba lawn with new pacemakers"
        ),
        "SIMPattern": "Structured illumination pattern state for optical super-resolution acquisition",
    },
    "key_parameters": {
        "n_cells": "Number of simulated amoeba agents (default 1700)",
        "n_pacemakers": "Number of pacemaker aggregation centers (default 3)",
        "relay_radius": "cAMP cell-to-cell relay radius in world pixels (default 40)",
    },
}

from pathlib import Path

from virtual_microscope.backends.dictyostelium.sim import DictyosteliumSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=1700, n_pacemakers=3, seed=42, world_size=512, relay_radius=40.0, pulse_period=10, camp_reporter_gain=1.0) -> DictyosteliumSim:
    """Create a Dictyostelium simulation."""
    return DictyosteliumSim(
        n_cells=n_cells,
        n_pacemakers=n_pacemakers,
        seed=seed,
        world_size=world_size,
        relay_radius=relay_radius,
        pulse_period=pulse_period,
        camp_reporter_gain=camp_reporter_gain,
    )


def setup_dictyostelium(n_cells=1700, n_pacemakers=3, seed=42, world_size=512, relay_radius=40.0, pulse_period=10, camp_reporter_gain=1.0):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, n_pacemakers=n_pacemakers, seed=seed, world_size=world_size, relay_radius=relay_radius, pulse_period=pulse_period, camp_reporter_gain=camp_reporter_gain)
    core = load_cfg(sim, Path(__file__).parent / "dictyostelium.cfg")
    return core, sim
