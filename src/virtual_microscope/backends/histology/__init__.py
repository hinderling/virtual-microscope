"""histology backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "One continuous H&E slide of colon wall, several millimetres wide: crypts, immune cells, muscle, collagen, vessels, ganglia and fat, or an adenoma or carcinoma in their place. Hematoxylin and eosin are also available as separate channels.",
    "channels": ["H-and-E", "hematoxylin", "eosin"],
    "continuous": False,
    "extra_devices": [],
    "specimen": "H&E-stained tissue section",
    "modality": "Brightfield histopathology (RGB output)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "A fixed, stained section of the large bowel. Start at 10x and drive the stage: from the gut lumen "
        "down through the crypts, the muscularis mucosae and the submucosa with its vessels and fat. Then go to "
        "40x, turn the focus through the 4 um section and look for plasma cells, eosinophils and mitoses. "
        "Compare grades 0 to 3 to see glands lose their order. The hematoxylin channel is a good start for a "
        "nucleus segmentation; get_nuclei_labels() and get_gland_mask() give the matching masks. Fold lines, "
        "knife scores, dust and an air bubble are part of the slide, as in real life."
    ),
    "device_effects": {},
    "key_parameters": {
        "tissue_type": "Where the stage is parked: 'glandular' (default), 'epithelium', 'connective', 'adipose', 'mixed'",
        "grade": "0 normal mucosa (default), 1 adenoma, 2 moderately and 3 poorly differentiated carcinoma",
        "n_nuclei": "Cellularity of the connective tissue (default 200; more is a denser infiltrate)",
        "seed": "Another seed is another patient and another staining batch (default 42)",
    },
}

from pathlib import Path

from virtual_microscope.backends.histology.sim import HistologySim
from virtual_microscope._init_standard import load_cfg


def create_sim(tissue_type="glandular", world_size=512, n_nuclei=200, seed=42, internal_scale=4, grade=0) -> HistologySim:
    """Create a histology simulation (see :class:`HistologySim` for the parameters)."""
    return HistologySim(
        tissue_type=tissue_type,
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_nuclei=n_nuclei,
        seed=seed,
        internal_scale=internal_scale,
        grade=grade,
    )


def setup_histology(tissue_type="glandular", world_size=512, n_nuclei=200, seed=42, internal_scale=4, grade=0):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(tissue_type=tissue_type, world_size=world_size, n_nuclei=n_nuclei, seed=seed, internal_scale=internal_scale, grade=grade)
    core = load_cfg(sim, Path(__file__).parent / "histology.cfg")
    return core, sim
