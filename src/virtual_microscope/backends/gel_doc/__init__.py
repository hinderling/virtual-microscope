"""gel_doc backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "A gel documentation box with a real-looking gel in it. The default is an agarose DNA "
        "gel on a UV transilluminator, seen live while it runs: bands leave ragged wells, "
        "separate, smile, bow around air bubbles and slowly diffuse, tracking dye casts a shadow "
        "and the stain drains from the bottom. Also a chemiluminescent Western blot whose light "
        "comes up and burns out, and a Coomassie SDS-PAGE gel that is run, stained and destained."
    ),
    "channels": ["gel-image"],
    "continuous": True,
    "extra_devices": ["Reset"],
    "specimen": "Electrophoresis gel (monochrome UV/SYBR DNA agarose, Western blot, or Coomassie SDS-PAGE)",
    "modality": "Gel documentation (UV transillumination / chemiluminescence / white-light)",
    "instrument_class": "gel_doc",
    "experiment_guide": (
        "The DNA gel opens in the middle of its run and finishes within a minute; press Reset (or "
        "call start_electrophoresis()) to load it again and watch it run from the wells. Size "
        "unknown fragments against the ladder, lane by lane: the gel smiles, so compare with the "
        "nearest ladder lane. Quantify bands by background-corrected volume, and lower the "
        "exposure first: white bands are saturated. On a blot, Reset adds fresh substrate; "
        "image early, because the strongest bands use it up first. get_ground_truth()['bands'] "
        "lists every band with its loaded amount and its position in the present view. Zoom in "
        "with the Objective and move the XYStage to inspect single lanes."
    ),
    "device_effects": {
        "Objective": "Switches imaging magnification (10x full gel overview, 20x/40x zoomed lane detail)",
        "XYStage": "Moves the tray under the camera to look around when zoomed in; at 10x the whole gel is in view and the stage stays centred",
        "Reset": "Loads the gel again and starts the run from the wells (blot: adds fresh ECL substrate)",
    },
    "key_parameters": {
        "n_lanes": "Number of gel lanes (default 10 for DNA agarose, 8 for Western/Coomassie)",
        "gel_type": "Gel type: 'dna'/'agarose' (default monochrome UV/SYBR), 'western', or 'coomassie'",
        "experiment": "Preset name ('dna_default', 'pcr', 'restriction_digest', 'cloning', 'rt_pcr', 'apoptosis', 'signaling', 'expression', 'dose_response') or custom dict",
        "migration_progress": "How far the run has gone at the start, 0.02 to 1 (default 0.42 for DNA, otherwise 1 = finished)",
        "migration_speed": "Run progress per second (default 0.014: about 70 s from well to end)",
    },
}

from virtual_microscope.backends.gel_doc.sim import GelDocSim


def create_sim(
    n_lanes: int = 10,
    gel_type: str = "dna",
    seed: int = 42,
    experiment=None,
    ladder=None,
    **kwargs,
) -> GelDocSim:
    """Create a gel doc simulation."""
    return GelDocSim(
        n_lanes=n_lanes,
        gel_type=gel_type,
        experiment=experiment,
        ladder=ladder,
        seed=seed,
        **kwargs,
    )


def setup_gel_doc(
    n_lanes: int = 10,
    gel_type: str = "dna",
    seed: int = 42,
    experiment=None,
    ladder=None,
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    from pathlib import Path
    from virtual_microscope._init_standard import load_cfg

    sim = create_sim(
        n_lanes=n_lanes,
        gel_type=gel_type,
        seed=seed,
        experiment=experiment,
        ladder=ladder,
        **kwargs,
    )
    core = load_cfg(sim, Path(__file__).parent / "gel_doc.cfg")
    return core, sim
