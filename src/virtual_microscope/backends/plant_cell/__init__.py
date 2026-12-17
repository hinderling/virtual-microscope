"""plant_cell backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates rectangular plant cells with cell walls, chloroplasts, and vacuoles. Features iodine staining with DAPI and Calcofluor-White channels.",
    "channels": ["iodine-stain", "DAPI", "Calcofluor-White"],
    "continuous": True,
    "extra_devices": [],
    "specimen": "Plant tissue (e.g. onion epidermis, Elodea leaf)",
    "modality": "Brightfield (iodine) + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "View rectangular plant cells with rigid cell walls, chloroplasts, and "
        "central vacuoles. Iodine staining highlights starch granules; "
        "Calcofluor-White labels cell walls; DAPI labels nuclei. Useful for "
        "teaching plant cell anatomy and training cell-wall segmentation "
        "algorithms."
    ),
    "device_effects": {},
    "key_parameters": {
        "world_size": "World size in pixels (default 512)",
        "cell_length_range": "Cell length range in px (default (150, 250))",
        "wall_thickness": "Cell wall thickness in px (default 7.0)",
    },
}

from pathlib import Path

from virtual_microscope.backends.plant_cell.sim import PlantCellSim
from virtual_microscope._init_standard import load_cfg


def create_sim(world_size=512, cell_length_range=(150, 250), cell_width_range=(30, 50), wall_thickness=7.0, staining="iodine", seed=42, internal_scale=4) -> PlantCellSim:
    """Create a plant cell simulation."""
    return PlantCellSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        cell_length_range=cell_length_range,
        cell_width_range=cell_width_range,
        wall_thickness=wall_thickness,
        staining=staining,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_plant_cell(world_size=512, cell_length_range=(150, 250), cell_width_range=(30, 50), wall_thickness=7.0, staining="iodine", seed=42, internal_scale=4):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(world_size=world_size, cell_length_range=cell_length_range, cell_width_range=cell_width_range, wall_thickness=wall_thickness, staining=staining, seed=seed, internal_scale=internal_scale)
    core = load_cfg(sim, Path(__file__).parent / "plant_cell.cfg")
    return core, sim
