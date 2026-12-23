"""fibroblast backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Simulates a living culture of fibroblasts from one mechanical model per cell: a contractile "
        "membrane pinned to focal adhesions that stay fixed on the glass. A branched actin network "
        "grows at the leading edge and pushes it forward, or slides back and folds into ruffles. New "
        "adhesions form behind the edge, some mature, stress fibers assemble between them along the "
        "direction of travel and dissolve when an anchor is lost, and thin tails stretch, detach and "
        "retract. Neighbours slide thin margins over each other but not their bodies. Cells divide "
        "(rounding on retraction fibers, metaphase plate, contractile ring, respreading daughters), "
        "now and then one dies, blebs and floats off, and newcomers crawl in. Time is compressed. "
        "Rendered in Nomarski DIC with DAPI and phalloidin fluorescence, with debris on the glass, "
        "out-of-focus floaters and dust on the optics. Actin drugs, temperature and uniaxial stretch "
        "act by changing the assembly, turnover and contraction rates."
    ),
    "channels": ["brightfield", "DAPI", "phalloidin"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Stretch", "DeformableMirror", "RotationStage", "SIMPattern"],
    "specimen": "Live migrating adherent fibroblasts (primary / NIH-3T3)",
    "modality": "Nomarski DIC transmitted light + epifluorescence (DAPI, phalloidin)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch fibroblasts crawl in Nomarski DIC (brightfield): flat ruffling lamellipodia, "
        "granular bodies around the nucleus, concave flanks hung between adhesions, and tails "
        "that thin out and let go. Switch to phalloidin and follow single stress fibers: their "
        "ends stay on focal adhesions fixed to the glass while the cell moves over them, and "
        "fibers fade and are replaced rather than being carried along; after a turn the old set fades "
        "while a new one forms along the new course. From 20x up, the bright ragged band at the front is the "
        "branched network: it drives the edge forward and thickens where a resting edge starts to move. DAPI shows nuclei with "
        "chromatin texture and dark nucleoli at different depths. A cell is always about to divide: "
        "follow the chromosomes in DAPI from rosette to plate to two sets, and count mitotic cells. "
        "Nocodazole arrests cells in metaphase; without actin or myosin the ring fails and cells "
        "become binucleate. Ground truth lists every cell by id, with mother, phase and nuclei. "
        "Set Perfusion='Drug' "
        "(cytochalasin-D) or 'Drug_B' (latrunculin-A) to dissolve F-actin and pull cells back "
        "onto their last adhesions, then 'Wash' or 'Off' to watch them respread; 'Fix' freezes "
        "the specimen. From Python, sim.apply_drug('blebbistatin') or 'y27632' dissolves stress "
        "fibers and gives branched cells with long tails. Apply Stretch (5%-20%) and measure how "
        "fibers reorient perpendicular to the strain by turnover, and compare 37 C with the cold."
    ),
    "device_effects": {
        "Temperature": "Scales crawling, ruffling and cytoskeletal turnover; cold (<=10 C) stalls migration and partially depolymerizes F-actin",
        "Perfusion": "'Drug' delivers cytochalasin-D and 'Drug_B' latrunculin-A (stress fibers dissolve, lamellipodia stop, cells shrink back between their last adhesions); 'Wash' or 'Off' lets cells recover; 'Fix' freezes all motion",
        "Stretch": "Uniaxial strain (5%-20%) destabilizes adhesions and fibers along the strain axis; new ones assemble perpendicular to it",
        "DeformableMirror": "Applies Zernike wavefront aberrations/corrections to the optical PSF",
        "RotationStage": "Rotates the specimen field of view",
        "SIMPattern": "Applies structured illumination excitation patterns",
    },
    "key_parameters": {
        "n_cells": "Number of migrating fibroblasts (default 18; they divide, die, leave and arrive)",
        "world_size": "World size in pixels (default 512)",
    },
}

from pathlib import Path

from virtual_microscope.backends.fibroblast.sim import FibroblastSim
from virtual_microscope._init_standard import load_cfg


def create_sim(world_size=512, n_cells=18, seed=42, internal_scale=4) -> FibroblastSim:
    """Create a live migrating fibroblast simulation."""
    return FibroblastSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_cells=n_cells,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_fibroblast(world_size=512, n_cells=18, seed=42, internal_scale=4):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(world_size=world_size, n_cells=n_cells, seed=seed, internal_scale=internal_scale)
    core = load_cfg(sim, Path(__file__).parent / "fibroblast.cfg")
    return core, sim
