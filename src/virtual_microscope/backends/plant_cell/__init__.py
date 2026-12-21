"""plant_cell backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Simulates living green Elodea / leaf mesophyll plant tissue with translucent "
        "double-contoured cellulose cell walls, clear central vacuoles, dozens of "
        "textured discoid chloroplasts undergoing continuous cyclosis (cytoplasmic "
        "streaming), and reversible hypertonic osmotic plasmolysis via perfusion."
    ),
    "channels": ["brightfield", "DAPI", "Calcofluor-White", "chlorophyll"],
    "continuous": True,
    "extra_devices": ["Perfusion"],
    "specimen": "Living Elodea leaf mesophyll tissue (aquatic plant cells)",
    "modality": "Brightfield RGB + epifluorescence (DAPI, Calcofluor-White, chlorophyll autofluorescence)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Observe living green Elodea leaf cells in brightfield as dozens of discoid "
        "chloroplasts stream continuously around each cell's cortical periphery "
        "(cyclosis) surrounding the clear central vacuole. Switch to the chlorophyll "
        "channel to track red chloroplast autofluorescence, Calcofluor-White to "
        "visualize the rigid polygonal cellulose cell walls, and DAPI for peripheral "
        "nuclei. Trigger reversible hypertonic osmotic plasmolysis by setting the "
        "Perfusion device to 'Drug': protoplasts smoothly retract inward away from "
        "the rigid walls, chloroplasts cluster tightly inside the shrunken protoplast, "
        "cyclosis slows, and fine Hechtian strands become visible. Switch Perfusion "
        "to 'Wash' or 'Off' to flush with freshwater and observe full deplasmolysis "
        "recovery back to peripheral streaming steady state."
    ),
    "device_effects": {
        "Perfusion": (
            "Perfusion='Drug' delivers hypertonic saline/sucrose inducing osmotic "
            "plasmolysis (protoplasts shrink inward, chloroplasts cluster, Hechtian "
            "strands stretch to the wall, cyclosis slows); Perfusion='Wash' or 'Off' "
            "flushes with freshwater to deplasmolyze cells back to turgid peripheral "
            "streaming; Perfusion='Fix' freezes streaming and osmotic dynamics."
        ),
    },
    "key_parameters": {
        "world_size": "World size in pixels (default 512)",
        "cell_length_range": "Cell length range in px (default (135, 195))",
        "cell_width_range": "Cell width range in px (default (68, 92))",
        "wall_thickness": "Cell wall thickness in px (default 8.5)",
        "staining": "Tissue contrast mode: 'elodea' (default living green leaf), 'iodine', 'toluidine', or 'unstained'",
    },
}

from pathlib import Path

from virtual_microscope.backends.plant_cell.sim import PlantCellSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    world_size=512,
    cell_length_range=(135, 195),
    cell_width_range=(68, 92),
    wall_thickness=8.5,
    staining="elodea",
    seed=42,
    internal_scale=4,
) -> PlantCellSim:
    """Create a living Elodea plant cell simulation."""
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


def setup_plant_cell(
    world_size=512,
    cell_length_range=(135, 195),
    cell_width_range=(68, 92),
    wall_thickness=8.5,
    staining="elodea",
    seed=42,
    internal_scale=4,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        world_size=world_size,
        cell_length_range=cell_length_range,
        cell_width_range=cell_width_range,
        wall_thickness=wall_thickness,
        staining=staining,
        seed=seed,
        internal_scale=internal_scale,
    )
    core = load_cfg(sim, Path(__file__).parent / "plant_cell.cfg")
    return core, sim
