"""stress_granule backend for virtual-microscope (StressGranuleSim + crisp 60x G3BP1-GFP)."""

BACKEND_INFO = {
    "description": (
        "Simulates crisp 60x high-NA G3BP1-GFP stress granule assembly and "
        "guaranteed reversible dissolution in adherent epithelial cells: sharp "
        "DAPI nuclei with clear dark nucleoli, well-defined polygonal cytoplasmic "
        "G3BP1 silhouettes, and crisp bright irregular cytoplasmic condensates."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane", "granule-channel"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Adherent epithelial cells with G3BP1-GFP stress granule reporter",
    "modality": "Phase-contrast + high-NA epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Observe fully reversible, repeatable G3BP1-GFP stress granule assembly "
        "and dissolution. At baseline (37 C, Perfusion='Off'/'Medium'), G3BP1-GFP "
        "is smoothly diffuse throughout the polygonal cytoplasm with sharp oval "
        "nuclear exclusion (0 foci). Trigger stress granule assembly via: "
        "(1) Heat shock: set Temperature >= 42 C (e.g., 42 C or 43 C); "
        "(2) Arsenite / oxidative perfusion: set Perfusion='Drug' (state 4) or 'Drug_B' (state 5), "
        "or Fluidics='drug_A'/'drug_B'; "
        "(3) Localised optogenetic stress: project a non-zero SLM mask; or "
        "(4) Programmatically via sim.set_stress_granule_active(True). "
        "To trigger full smooth recovery back to diffuse baseline (0 foci), "
        "return Temperature to 37 C and/or wash out Perfusion ('Off'/'Medium'/'Wash') "
        "or Fluidics ('buffer'/'wash') and step ~20-30 time units. The stress -> "
        "recovery cycle is 100% repeatable. Query sim.get_stress_granule_state() "
        "for live foci counts and stressed-cell fraction."
    ),
    "device_effects": {
        "Temperature": "Heat shock (>=42 C) induces rapid stress granule assembly; returning to <=37 C smoothly dissolves all granules back to diffuse baseline",
        "Perfusion": "States 'Drug' (4) / 'Drug_B' (5) deliver arsenite/oxidative stressors inducing assembly; 'Off' (0) / 'Medium' (1) / 'Wash' (2) washes out stressor for full baseline recovery",
        "Fluidics": "Reagents 'drug_A'/'drug_B' induce assembly; 'buffer'/'wash' triggers full reversible dissolution",
        "SLM": "Triggers localised stress granule assembly strictly in illuminated cells; clearing mask allows local recovery",
    },
    "key_parameters": {
        "n_cells": "Number of cells (default 40)",
        "formation_rate": "Stress granule formation rate (default 0.42)",
        "dissolution_rate": "Stress granule dissolution rate on washout/37C recovery (default 0.09)",
        "max_foci_per_cell": "Saturation cap per cell (default 28)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.stress_granule.sim import StressGranuleSim


def create_sim(
    n_cells=40,
    seed=42,
    foci_radius_range=(2.0, 4.0),
    max_foci_per_cell=28,
    formation_rate=0.42,
    dissolution_rate=0.09,
    heterogeneity=0.32,
    width=512,
    height=512,
    internal_scale=4,
) -> StressGranuleSim:
    """Create a StressGranuleSim for crisp 60x G3BP1-GFP stress granule imaging."""
    sim = StressGranuleSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.65,
        nucleus_fraction=0.33,
        internal_scale=internal_scale,
        textured_nuclei=True,
    )
    sim._sg_init_kwargs = {
        "foci_radius_range": foci_radius_range,
        "max_foci_per_cell": max_foci_per_cell,
        "formation_rate": formation_rate,
        "dissolution_rate": dissolution_rate,
        "heterogeneity": heterogeneity,
    }
    sim.enable_stress_granules(
        core=None,
        foci_radius_range=foci_radius_range,
        max_foci_per_cell=max_foci_per_cell,
        formation_rate=formation_rate,
        dissolution_rate=dissolution_rate,
        heterogeneity=heterogeneity,
        baseline_foci=0,
    )
    return sim


def setup_stress_granule(
    n_cells=40,
    seed=42,
    foci_radius_range=(2.0, 4.0),
    max_foci_per_cell=28,
    formation_rate=0.42,
    dissolution_rate=0.09,
    heterogeneity=0.32,
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells,
        seed=seed,
        foci_radius_range=foci_radius_range,
        max_foci_per_cell=max_foci_per_cell,
        formation_rate=formation_rate,
        dissolution_rate=dissolution_rate,
        heterogeneity=heterogeneity,
    )
    core = load_cfg(
        sim,
        Path(__file__).parent / "stress_granule.cfg",
        realtime=kwargs.get("realtime"),
    )
    return core, sim
