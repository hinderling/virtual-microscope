"""stress_granule backend for virtual-microscope (StressGranuleSim + G3BP1-GFP).

Simulates stress granule formation and dissolution in an organic epithelial
monolayer expressing G3BP1-GFP, with:
  - Diffuse cytoplasmic G3BP1-GFP confined to organic warped cell polygons,
    thin dark intercellular seams, cell-to-cell lognormal expression variation,
    fine multi-scale cytoplasmic granularity, and soft elliptical nuclear
    exclusion matching the DAPI channel.
  - Heterogeneous biomolecular condensate foci (tiny sub-resolution puncta to
    irregular/lobed fused perinuclear macro-granules) with diffraction-limited
    PSF + widefield glow halo and viewport-scale sCMOS noise + column FPN.
  - Working stress triggers via Perfusion (Drug), Fluidics (drug_A/drug_B),
    Temperature (heat shock ≥ 42 °C), SLM (localised optogenetic stress),
    and programmatic ``set_stress_granule_active()``.
"""

BACKEND_INFO = {
    "description": "Simulates stress granule formation and dissolution with G3BP1-GFP foci. Supports SLM stimulation, temperature, and perfusion for stress induction.",
    "channels": ["phase-contrast", "DAPI", "membrane", "granule-channel"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Epithelial cells with G3BP1-GFP stress granule reporter",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch stress granule formation and dissolution in response to cellular "
        "stress. G3BP1-GFP foci appear under heat shock, oxidative stress, or "
        "SLM-triggered optogenetic stress. Track foci count and size over time. "
        "Temperature induces heat-shock stress; perfusion delivers arsenite or "
        "other stressors."
    ),
    "device_effects": {
        "SLM": "Triggers localised stress response in illuminated cells, inducing granule formation",
        "Temperature": "Heat shock (≥43°C) induces rapid stress granule assembly",
        "Perfusion": "Delivers chemical stressors (arsenite, thapsigargin) that trigger granule formation",
    },
    "key_parameters": {
        "n_cells": "Number of cells (default 30)",
        "formation_rate": "Stress granule formation rate (default 0.35)",
        "dissolution_rate": "Stress granule dissolution rate (default 0.08)",
        "max_foci_per_cell": "Saturation cap (default 25; literature 5-30 SG/cell)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.stress_granule.sim import StressGranuleSim


def create_sim(
    n_cells=30,
    seed=42,
    foci_radius_range=(2.0, 4.0),
    max_foci_per_cell=25,
    formation_rate=0.35,
    dissolution_rate=0.08,
    heterogeneity=0.35,
    width=512,
    height=512,
    internal_scale=4,
) -> StressGranuleSim:
    """Create a StressGranuleSim for stress granule imaging."""
    sim = StressGranuleSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.30,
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
    n_cells=30,
    seed=42,
    foci_radius_range=(2.0, 4.0),
    max_foci_per_cell=25,
    formation_rate=0.35,
    dissolution_rate=0.08,
    heterogeneity=0.35,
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
