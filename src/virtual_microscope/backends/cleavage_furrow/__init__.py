"""cleavage_furrow backend for virtual-microscope.

Continuous asynchronous interphase <-> mitosis homeostatic epithelial monolayer
with actomyosin contractile-ring cytokinesis, Perfusion drug coupling
(blebbistatin / Y-27632), and Temperature Q10 scaling.
"""

from pathlib import Path

from virtual_microscope.backends.cleavage_furrow.sim import CleavageFurrowSim
from virtual_microscope._init_standard import load_cfg


BACKEND_INFO = {
    "description": (
        "Confluent, mechanically coupled epithelial monolayer with ~2-5 asynchronous mitoses at "
        "all times.  Neighbours creep in when a cell rounds up and are pushed back out when its "
        "daughters respread; round cells that meet flatten against each other.  Each division "
        "runs through rounding (NEBD, chromosomes congressing one by one, a metaphase plate that "
        "rocks, retraction fibres) -> anaphase, with a broad equatorial myosin band that narrows "
        "into the contractile ring (~0.30 px/step at 20 deg C, modelling 2-4 um/min per Mabuchi "
        "1994 / Carvalho 2009) and blebbing poles -> abscission (intercellular bridge / Flemming "
        "body, cut on one side, remnant kept by one daughter) -> respreading and regrowth of both"
        " daughters.  Crowding-induced extrusion (Eisenhoffer 2012) keeps the cell number "
        "constant; shed cells bleb, let go and drift off.  Vesicles run along microtubules, "
        "mitochondria wriggle, and nuclei, nucleoli and round cells each have their own focus.  "
        "Myosin-mRFP shows junctional belts, stress fibres, a bright mitotic cortex, and a "
        "contractile ring peaking mid-ingression (Schroeder 1968)."
    ),
    "channels": ["brightfield", "myosin"],
    "continuous": True,
    "extra_devices": ["Perfusion", "Temperature"],
    "specimen": "Living epithelial monolayer with asynchronous mitotic cytokinesis",
    "modality": "Nomarski DIC + myosin-mRFP fluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Event-triggered smart-microscopy cytokinesis workflow:\n"
        "  1. Monitor the confluent monolayer continuously at low magnification "
        "     (10x) in brightfield or low-exposure myosin-mRFP to detect newly "
        "     rounding prophase/metaphase cells (strong DIC relief + rising "
        "     cortical myosin-mRFP).\n"
        "  2. Trigger high-magnification (20x/40x) fast timelapse acquisition on "
        "     detected mitotic events to track equatorial ring constriction "
        "     (dR/dt in px/step), time-to-scission (ring < 10% R_equator), "
        "     abscission midbody thinning, and post-mitotic daughter flattening "
        "     back into the interphase monolayer.\n"
        "  3. Pharmacology & temperature perturbations:\n"
        "     - Perfusion=Drug (blebbistatin): stalls contractile ring ingression "
        "       (100% rate suppression) while the chromosomes still part; stress fibres dissolve.\n"
        "     - Perfusion=Drug_B (Y-27632): reduces ingression rate to 0.5x.\n"
        "     - Perfusion=Wash: clears drug so stalled rings resume constriction.\n"
        "     - Temperature: Q10 = 2.3 (ref 20 deg C) scales ingression & mitotic speed."
    ),
    "device_effects": {
        "Perfusion": (
            "Drug (blebbistatin, myosin II inhibitor): ingression rate -> 0 (active rings stall, stress "
            "fibres and blebs fade, chromosomes still segregate); "
            "Drug_B (Y-27632, ROCK inhibitor): ingression rate scaled to 0.5x; "
            "Wash: drug cleared and stalled rings resume smooth ingression.  Any flow carries "
            "floating debris along."
        ),
        "Temperature": (
            "Q10 = 2.3, reference 20 deg C (room temp / device default). "
            "T=30 -> 2.3x base rate; T=10 -> 0.43x base rate. Scales mitotic "
            "rounding, ring closure, abscission, and daughter flattening."
        ),
    },
    "key_parameters": {
        "n_cells": "Number of asynchronously cycling mitotic slots in monolayer (default 12)",
        "base_ingression_rate_px": "Mean ring-closure rate per step in world px (default 0.30)",
        "ingression_rate_jitter": "Per-cell rate spread (default 0.08)",
        "ring_initial_fraction": "ring_radius/R_equator at anaphase onset (default 0.95)",
        "scission_fraction": "ring_radius/R_equator threshold for abscission (default 0.10)",
        "myosin_peak_fraction": "Fraction at which myosin ring signal peaks (default 0.50)",
        "q10": "Temperature Q10 on rate (default 2.3)",
        "ref_temperature_c": "Reference temperature for Q10 (default 20)",
        "continuous": "Run continuous homeostatic monolayer mode (default True)",
        "seed": "RNG seed",
    },
}


def create_sim(n_cells: int = 12, seed: int = 42, **kwargs) -> CleavageFurrowSim:
    """Create a continuous asynchronous cleavage-furrow monolayer simulation."""
    return CleavageFurrowSim(n_cells=n_cells, seed=seed, **kwargs)


def setup_cleavage_furrow(n_cells: int = 12, seed: int = 42, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    sim = create_sim(n_cells=n_cells, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "cleavage_furrow.cfg")
    return core, sim
