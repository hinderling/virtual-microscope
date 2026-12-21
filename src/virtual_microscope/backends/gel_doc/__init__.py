"""gel_doc backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates a monochrome UV/SYBR agarose DNA gel, chemiluminescent Western blot, and Coomassie SDS-PAGE gel documentation system. Renders crisp multi-lane band patterns with beveled wells, DNA ladders, dynamic-range sample bands, and authentic dark camera grain.",
    "channels": ["gel-image"],
    "continuous": False,
    "extra_devices": [],
    "specimen": "Electrophoresis gel (monochrome UV/SYBR DNA agarose, Western blot, or Coomassie SDS-PAGE)",
    "modality": "Gel documentation (UV transillumination / chemiluminescence / white-light)",
    "instrument_class": "gel_doc",
    "experiment_guide": (
        "Capture crisp gel electrophoresis documentation images across monochrome UV/SYBR "
        "agarose DNA gels (default), chemiluminescent Western blots, and Coomassie SDS-PAGE "
        "protein gels. Measure DNA fragment sizes against the 1 kb Plus ladder, compare band "
        "intensities across lanes, inspect live migration with start_electrophoresis()/step(), "
        "and adjust camera exposure, focus, or objective zoom."
    ),
    "device_effects": {
        "Objective": "Switches imaging magnification (10x full gel overview, 20x/40x zoomed lane detail)",
    },
    "key_parameters": {
        "n_lanes": "Number of gel lanes (default 10 for DNA agarose, 8 for Western/Coomassie)",
        "gel_type": "Gel type: 'dna'/'agarose' (default monochrome UV/SYBR), 'western', or 'coomassie'",
        "experiment": "Preset name ('dna_default', 'pcr', 'restriction_digest', 'cloning', 'rt_pcr', 'apoptosis', 'signaling', 'expression', 'dose_response') or custom dict",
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
    )
    core = load_cfg(sim, Path(__file__).parent / "gel_doc.cfg")
    return core, sim
