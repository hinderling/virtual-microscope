"""blood_smear backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Stained peripheral blood smear with soft red cells that press against each other, white cells with lobed or folded nuclei, platelets, stain grains and drying artefacts. The slide is endless: thick end to the left, feather edge to the right. Supports abnormal morphologies and rouleaux.",
    "channels": ["wright-giemsa", "nuclei-aid", "membrane-aid"],
    "continuous": False,
    "extra_devices": [],
    "specimen": "Peripheral blood smear (Wright-Giemsa stain)",
    "modality": "Brightfield histology (RGB output)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "A fixed, stained peripheral blood smear. Scan at 10x for the monolayer "
        "where red cells just touch, switch to 100x and count a white-cell "
        "differential (neutrophils, lymphocytes, monocytes, eosinophils, rare "
        "basophils). Drive left into the thick end with its stacked red cells, or "
        "right to the feather edge, where cells dry flat and large white cells "
        "collect. Focus up and down: cell edges flip between bright and dark, and "
        "stain grains come into focus above the cells. The nuclei-aid and "
        "membrane-aid channels are easy targets for a first segmentation; "
        "sim.get_label_image() and sim.get_visible_cells() give the matching "
        "ground truth for the current view, sim.get_ground_truth() the counts of "
        "the start field at 10x."
    ),
    "device_effects": {},
    "key_parameters": {
        "n_rbc": "Red blood cells in the start field (default 1150)",
        "n_wbc": "White blood cells in the start field (default 15)",
        "abnormal_rbc": "Dict of abnormality fractions (sickle, target, spherocyte, elliptocyte, schistocyte, polychromatic, howell_jolly, basophilic_stippling, echinocyte, teardrop, stomatocyte)",
        "rouleaux_fraction": "Fraction of RBCs in rouleaux stacks (default 0.0)",
    },
}

from pathlib import Path

from virtual_microscope.backends.blood_smear.sim import BloodSmearSim
from virtual_microscope._init_standard import load_cfg


def create_sim(world_size=512, n_rbc=1150, n_wbc=15, n_platelets=60,
               abnormal_rbc=None, rouleaux_fraction=0.0,
               seed=42, internal_scale=4) -> BloodSmearSim:
    """Create a blood smear simulation."""
    return BloodSmearSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_rbc=n_rbc,
        n_wbc=n_wbc,
        n_platelets=n_platelets,
        seed=seed,
        abnormal_rbc=abnormal_rbc or {},
        rouleaux_fraction=rouleaux_fraction,
        internal_scale=internal_scale,
    )


def setup_blood_smear(world_size=512, n_rbc=1150, n_wbc=15,
                                 n_platelets=60, abnormal_rbc=None,
                                 rouleaux_fraction=0.0,
                                 seed=42, internal_scale=4):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        world_size=world_size, n_rbc=n_rbc, n_wbc=n_wbc,
        n_platelets=n_platelets, abnormal_rbc=abnormal_rbc,
        rouleaux_fraction=rouleaux_fraction,
        seed=seed, internal_scale=internal_scale,
    )
    core = load_cfg(sim, Path(__file__).parent / "blood_smear.cfg")
    return core, sim
