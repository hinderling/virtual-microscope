"""plant_cell backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Living leaf of the waterweed Elodea, two cell layers thick, as on the "
        "classic classroom slide: brick-like cells in files, lens-shaped "
        "chloroplasts that stream along the walls and through strands across the "
        "vacuole (cyclosis), a faint nucleus, diatoms, bacteria and air bubbles in "
        "the mount, and reversible plasmolysis in salt water."
    ),
    "channels": ["brightfield", "DAPI", "Calcofluor-White", "chlorophyll"],
    "continuous": True,
    "extra_devices": ["Perfusion"],
    "specimen": "Living Elodea leaf (aquatic plant cells)",
    "modality": "Brightfield RGB + epifluorescence (DAPI, Calcofluor-White, chlorophyll autofluorescence)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch the chloroplasts in brightfield: seen from the face they are discs "
        "with visible grana, seen from the side they are slim lenses pressed along "
        "the walls. They stream at different speeds, squeeze past each other and "
        "pile up; some ride on thin strands through the vacuole. Turn the focus to "
        "find the second cell layer below. The chlorophyll channel shows the red "
        "autofluorescence of the chloroplasts, Calcofluor-White the cellulose "
        "walls, DAPI the nuclei. Set the Perfusion device to 'Drug' (salt water): "
        "within seconds the protoplast lets go of the wall, first in the corners, "
        "turns concave, then rounds up, still tied to the wall by thin Hechtian "
        "strands. A brown, dead cell does not react. 'Wash' or 'Off' brings back "
        "pond water: the protoplasts swell until they fill their cells again. "
        "Exercises: segment the walls or the chloroplasts, measure streaming speed "
        "with a kymograph, plot protoplast area over time."
    ),
    "device_effects": {
        "Perfusion": (
            "Perfusion='Drug' delivers salt water: the protoplasts shrink away from "
            "the wall, chloroplasts crowd together, Hechtian strands stretch, "
            "streaming slows; 'Drug_B' does the same more weakly; 'Wash' (fast) or "
            "'Off' returns pond water and the cells swell back; 'Fix' stops all "
            "movement."
        ),
    },
    "key_parameters": {
        "world_size": "World size in pixels (default 512)",
        "cell_length_range": "Length range of the upper cells in px (default (135, 195))",
        "cell_width_range": "Width range of the upper cells in px (default (68, 92))",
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
