"""organoid backend for virtual-microscope.

Living intestinal organoids in Matrigel: a closed epithelium of individual cells that divide in
the crypts, are shed into the lumen, bud, swell and collapse, imaged as true optical sections
through a three-dimensional volume.
"""

BACKEND_INFO = {
    "description": (
        "Living intestinal organoids in a Matrigel dome. Crypts bud and elongate, crypt cells divide at "
        "the lumen side of the wall, old villus cells are shed into the dark lumen content. Focus through "
        "the volume from pole to pole; E-cadherin marks cell junctions, DAPI the nuclei."
    ),
    "channels": ["brightfield", "DAPI", "E-cadherin"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Reset", "RotationStage", "LightSheetY", "LightSheetTiltX", "LightSheetTiltY"],
    "specimen": "Mouse small-intestinal organoids in Matrigel",
    "modality": "Brightfield + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Start at 10x in brightfield: one organoid, its neighbours at other heights, and debris in the gel. "
        "Focus from -100 to +100 um to see the wall change from cobblestones (pole) to a ring of columns "
        "(equator). At 40x the field opens on a crypt: watch nuclei rise to the lumen side, divide and return "
        "(DAPI), and cells being squeezed out into the lumen (E-cadherin). Perfuse Drug (forskolin) to swell "
        "the lumen, then Wash and count the new crypts. Exercises: segment and count nuclei per plane, measure "
        "swelling curves, reconstruct the volume from a z-stack."
    ),
    "device_effects": {
        "Perfusion": (
            "Drug = forskolin: the lumen swells within about 30 s and the wall gets thin; after wash-out it "
            "collapses and folds out new crypts. Drug_B = inflammatory cytokine: villus cells die and are shed. "
            "Fix = life stops until Reset"
        ),
        "Temperature": "Pace of life (twice as fast at 37 C as at 20 C); 42 C kills cells; at 4 C the gel melts and the organoids sink",
    },
    "key_parameters": {
        "outer_radius": "Organoid outer radius in um (default 120)",
        "n_cells": "Requested cell number; sets the cell width within its natural range (default 400)",
        "n_buds": "Crypts that have already grown out at the start; 0 = young cyst about to bud (default 0)",
    },
}

from pathlib import Path

from virtual_microscope.backends.organoid.sim import OrganoidSim
from virtual_microscope._init_standard import load_cfg


def create_sim(outer_radius=120, wall_thickness=20, n_cells=400, n_buds=0,
               seed=42, internal_scale=4, lumen_opacity=0.6) -> OrganoidSim:
    """Create a living 3D organoid culture.

    Lengths are um (= world pixels at 10x).  ``n_cells`` only selects the preferred cell width
    within its natural range; the real, changing number is in ``get_ground_truth()``.
    """
    return OrganoidSim(
        outer_radius=outer_radius,
        wall_thickness=wall_thickness,
        n_cells=n_cells,
        n_buds=n_buds,
        seed=seed,
        internal_scale=internal_scale,
        lumen_opacity=lumen_opacity,
    )


def setup_organoid(outer_radius=120, wall_thickness=20, n_cells=400, n_buds=0,
                   seed=42, internal_scale=4, lumen_opacity=0.6):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        outer_radius=outer_radius,
        wall_thickness=wall_thickness,
        n_cells=n_cells,
        n_buds=n_buds,
        seed=seed,
        internal_scale=internal_scale,
        lumen_opacity=lumen_opacity,
    )
    core = load_cfg(sim, Path(__file__).parent / "organoid.cfg")
    return core, sim
