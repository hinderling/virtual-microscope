"""cleavage_furrow backend for virtual-microscope.

Actomyosin contractile-ring cytokinesis — dividing cells with
ingressing cleavage furrow.  v1: ring-closure dynamics + Perfusion
drug coupling (blebbistatin / Y-27632) + Temperature Q10.
"""

from pathlib import Path

from virtual_microscope.backends.cleavage_furrow.sim import CleavageFurrowSim
from virtual_microscope._init_standard import load_cfg


BACKEND_INFO = {
    "description": (
        "12 dividing cells starting at anaphase + 1 frame.  Each cell "
        "has an equatorial actomyosin contractile ring that constricts "
        "at ~0.3 px/step (modelling 2-4 um/min ingression per Mabuchi "
        "1994 / Carvalho 2009).  BF channel shows phase-contrast dividing "
        "cells pinching smoothly into organic dumbbells with bright phase "
        "halos, granular cytoplasm, and reforming daughter nuclei; "
        "myosin-mRFP channel shows a faint cortical myosin rim and a bright "
        "contractile ring whose intensity peaks mid-ingression then fades "
        "at scission (Schroeder 1968)."
    ),
    "channels": ["brightfield", "myosin"],
    "continuous": True,
    "extra_devices": ["Perfusion", "Temperature"],
    "specimen": "Dividing cells in cytokinesis (post-anaphase)",
    "modality": "Brightfield + myosin-mRFP fluorescence",
    "experiment_guide": (
        "Acquire a 60-frame timelapse at 10x or 20x.  Detect rings "
        "per frame (myosin channel — bright thin ring per cell — is "
        "the cleanest readout); link nearest-neighbour and fit a "
        "circle/ellipse to read the ring radius.  Per-cell quantities:\n"
        "  - ingression rate dR/dt (px/step) from the ring-radius "
        "    timeseries\n"
        "  - time-to-scission (ring radius < 10% R_equator)\n"
        "  - drug response: 100% rate suppression under Perfusion=Drug "
        "    (blebbistatin); ~50% reduction under Drug_B (Y-27632).\n"
        "  - Q10 ~ 2.3 on rate when Temperature is varied."
    ),
    "device_effects": {
        "Perfusion=Drug": (
            "Blebbistatin (myosin II inhibitor): ingression rate -> 0. "
            "Rings stall in place; cells do not complete cytokinesis."
        ),
        "Perfusion=Drug_B": (
            "Y-27632 (ROCK inhibitor): ingression rate scaled to 0.5x. "
            "Cells still divide but more slowly."
        ),
        "Perfusion=Wash": "Drug cleared; ingression resumes.",
        "Temperature": (
            "Q10 = 2.3, reference 20 deg C (room temp / device default). "
            "T=30 -> 2.3x base rate; T=10 -> 0.43x base rate.  Mesophilic "
            "actomyosin."
        ),
    },
    "key_parameters": {
        "n_cells": "Number of dividing cells (default 12)",
        "base_ingression_rate_px": "Mean ring-closure rate per step in world px (default 0.30)",
        "ingression_rate_jitter": "Per-cell rate spread (default 0.08)",
        "ring_initial_fraction": "ring_radius/R_equator at t=0 (default 0.95)",
        "scission_fraction": "ring_radius/R_equator threshold for completion (default 0.10)",
        "myosin_peak_fraction": "Fraction at which myosin signal peaks (default 0.50)",
        "q10": "Temperature Q10 on rate (default 2.3)",
        "ref_temperature_c": "Reference temperature for Q10 (default 20)",
        "seed": "RNG seed",
    },
}


def create_sim(n_cells: int = 12, seed: int = 42, **kwargs) -> CleavageFurrowSim:
    """Create a cleavage-furrow simulation."""
    return CleavageFurrowSim(n_cells=n_cells, seed=seed, **kwargs)


def setup_cleavage_furrow(n_cells: int = 12, seed: int = 42, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    sim = create_sim(n_cells=n_cells, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "cleavage_furrow.cfg")
    return core, sim
