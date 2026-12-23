"""mito backend for virtual-microscope."""

BACKEND_INFO = {
    "description": 'A living mitochondrial network in three to five spread cells on glass: sausage-shaped tubules of varying caliber that lie along the microtubules, bend and slide in the stirred cytoplasm, press against each other, pull thin tubules out, fuse tip to tip or tip to side and divide at a visible neck. MitoTracker Green reports matrix mass, TMRM the membrane potential of every single mitochondrion, DAPI the nuclei, and phase contrast the cells with their vesicles and droplets. An uncoupler swells and beads the network and takes the potential away; the washout knits it back.',
    "channels": ["brightfield", "DAPI", "MitoTracker", "TMRM"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Spread mammalian cells (COS-7 / U2OS like) with MitoTracker Green + TMRM mitochondria, DAPI nuclei and refractile cytoplasm",
    "modality": "Phase contrast plus three-channel 60x fluorescence, live",
    "instrument_class": "compound_microscope",
    "experiment_guide": 'Open on the dual-stained field: perinuclear mitochondria are dense and partly out of focus, the peripheral ones lie flat, sharp and well separated along the microtubules. Fusion and fission happen somewhere in the field every few seconds, so a time lapse of a minute already shows both; tubules are pulled out behind a motor and either retract or fuse, and single mitochondria flicker in TMRM while keeping their MitoTracker signal. Compare the two channels to tell mass from potential. Switch Perfusion to Drug (CCCP): the potential collapses, the dye it held glows briefly in the cytosol and leaves the cell, and the network beads up into swollen spheres and rings within a minute. Drug_B (oligomycin) is milder. Wash or Off brings the potential back and the cell goes through a fusion-dominant phase that re-knits the reticulum. Fix freezes the sample for a still. The ground truth carries per-cell outlines, nuclei, event positions and a per-mitochondrion label mask, so segmentation and tracking exercises can be scored.',
    "device_effects": {
        'Perfusion': 'Drug perfuses CCCP (potential collapses, tubules swell and bead up, TMRM redistributes into the cytosol and leaves the cell); Drug_B perfuses oligomycin (milder, partial); Wash/Off washes the drug out, the potential returns and a fusion-dominant phase re-knits the network; Fix arrests all motion',
        'Temperature': 'Q10 ~ 2 on motor runs, fission, fusion and the stirring of the cytoplasm (37 C is the reference)',
        'Modality': 'widefield_scout shows the out-of-focus haze of the whole cell, confocal sections it away, sted_burst sharpens MitoTracker at the cost of fast bleaching',
        'DeformableMirror': 'Zernike aberrations or their correction',
        'SIMPattern': 'Structured illumination stripes',
    },
    "key_parameters": {
        'n_tubules': 'Mitochondria in the field at the start, scaled with the world area (default 520)',
        'fragmentation': 'Fraction that starts as short pieces rather than tubules, 0-1 (default 0.0)',
        'fission_rate': 'Multiplier on the baseline rate of neck formation (default 0.03 = x1)',
        'fusion_rate': 'Multiplier on the baseline rate of tip docking (default 0.03 = x1)',
        'n_cells': 'Cells fully inside the field; their neighbours reach in from outside (default 3)',
    },
}

from pathlib import Path

from virtual_microscope.backends.mito.sim import MitoSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    world_size=512,
    n_tubules=520,
    fragmentation=0.0,
    fission_rate=0.03,
    fusion_rate=0.03,
    n_cells=3,
    seed=42,
    fixed_dt=1.0,
    internal_scale=4,
) -> MitoSim:
    """Create a multi-cell mitochondria simulation."""
    return MitoSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_tubules=n_tubules,
        fragmentation=fragmentation,
        fission_rate=fission_rate,
        fusion_rate=fusion_rate,
        n_cells=n_cells,
        seed=seed,
        fixed_dt=fixed_dt,
        internal_scale=internal_scale,
    )


def setup_mito(
    world_size=512,
    n_tubules=520,
    fragmentation=0.0,
    fission_rate=0.03,
    fusion_rate=0.03,
    n_cells=3,
    seed=42,
    fixed_dt=1.0,
    internal_scale=4,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        world_size=world_size,
        n_tubules=n_tubules,
        fragmentation=fragmentation,
        fission_rate=fission_rate,
        fusion_rate=fusion_rate,
        n_cells=n_cells,
        seed=seed,
        fixed_dt=fixed_dt,
        internal_scale=internal_scale,
    )
    core = load_cfg(sim, Path(__file__).parent / "mito.cfg")
    return core, sim
