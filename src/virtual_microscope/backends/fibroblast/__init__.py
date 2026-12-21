"""fibroblast backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Simulates live migrating adherent fibroblasts rendered with 40x Nomarski DIC "
        "transmitted optics, prominent oval nuclei with raised 3D nucleoli, dense "
        "glistening perinuclear vesicles, ruffled fan-shaped lamellipodia, radiating "
        "filopodia, and substrate-anchored F-actin stress fibers with focal adhesions. "
        "Supports continuous crawling, temperature, perfusion drug delivery/washout, "
        "and uniaxial mechanical stretch."
    ),
    "channels": ["brightfield", "DAPI", "phalloidin"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Stretch", "DeformableMirror", "RotationStage", "SIMPattern"],
    "specimen": "Live migrating adherent fibroblasts (primary / NIH-3T3)",
    "modality": "Nomarski DIC transmitted light + epifluorescence (DAPI, phalloidin)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Observe live spindle-shaped fibroblasts crawling continuously across glass "
        "in 40x Nomarski DIC (brightfield channel): notice directional bas-relief "
        "shading across broad ruffled lamellipodia, radiating filopodia, smooth oval "
        "nuclei with sharp spherical nucleoli, and dense glistening perinuclear "
        "vesicles. Switch to DAPI (nuclei with chromatin mottling and dark nucleolar "
        "voids) and phalloidin (substrate-pinned F-actin stress fibers and focal "
        "adhesions assembling at the leading edge and disassembling in place at the "
        "retracting rear). Set Perfusion='Drug' (cytochalasin-D) or 'Drug_B' "
        "(latrunculin-A) to depolymerize F-actin, collapse lamellipodia, and halt "
        "migration, then switch Perfusion='Wash' or 'Off' for reversible recovery; "
        "use Perfusion='Fix' to freeze live dynamics. Apply uniaxial Stretch (5%-20%) "
        "to induce perpendicular stress-fiber reorientation, and modulate Temperature "
        "(4-42 C) to speed up, slow down, or cold-shock cytoskeletal remodeling and crawling."
    ),
    "device_effects": {
        "Temperature": "Modulates crawling velocity, lamellipodial ruffling, and actin remodeling rate; cold (<=10 C) stalls migration and partially depolymerizes F-actin",
        "Perfusion": "Perfusion='Drug' delivers cytochalasin-D and 'Drug_B' delivers latrunculin-A (dissolving stress fibers, collapsing lamellipodia, halting migration); 'Wash' or 'Off' washes out drug for full recovery; 'Fix' freezes live motion and remodeling",
        "Stretch": "Applies uniaxial mechanical strain (5%-20%), disassembling misaligned fibers in place and assembling new perpendicular stress fibers & focal adhesions",
        "DeformableMirror": "Applies Zernike wavefront aberrations/corrections to the optical PSF",
        "RotationStage": "Rotates the specimen field of view",
        "SIMPattern": "Applies structured illumination excitation patterns",
    },
    "key_parameters": {
        "n_cells": "Number of migrating fibroblasts (default 12)",
        "world_size": "World size in pixels (default 512)",
    },
}

from pathlib import Path

from virtual_microscope.backends.fibroblast.sim import FibroblastSim
from virtual_microscope._init_standard import load_cfg


def create_sim(world_size=512, n_cells=12, seed=42, internal_scale=4) -> FibroblastSim:
    """Create a live migrating fibroblast simulation."""
    return FibroblastSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_cells=n_cells,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_fibroblast(world_size=512, n_cells=12, seed=42, internal_scale=4):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(world_size=world_size, n_cells=n_cells, seed=seed, internal_scale=internal_scale)
    core = load_cfg(sim, Path(__file__).parent / "fibroblast.cfg")
    return core, sim
