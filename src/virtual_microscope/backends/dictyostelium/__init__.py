"""dictyostelium backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "A lawn of starving Dictyostelium discoideum amoebae that aggregates while you watch. "
        "Every cell is simulated: it crawls with splitting pseudopods, deforms and climbs over its "
        "neighbours, relays cAMP pulses and follows them. Waves, branching head-to-tail streams, "
        "rotating mounds and migrating slugs that leave a slime trail emerge from that, and fresh "
        "amoebae wander in afterwards. bPAC optogenetics (SLM) and temperature control."
    ),
    "channels": ["dark-field", "GFP", "cAMP-reporter"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "SIMPattern", "Reset"],
    "specimen": "Dictyostelium discoideum (social amoeba)",
    "modality": "Dark-field / phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Start at 10x in the cAMP-reporter channel: within seconds, waves of cAMP spread from "
        "pacemaker cells, and cells round up briefly as a wave hits them. Switch to dark-field: "
        "after about 20 s the amoebae line up head-to-tail in branching streams, after about 40 s "
        "they pile up in rotating mounds, and from about 80 s on most mounds grow a tip and stretch "
        "into slugs that crawl away, while a few stay where they are. Zoom to 40x on the open lawn to see pseudopods split, contractile vacuoles "
        "fill and empty, and vesicles jostle. Things to try: segment and track single cells before "
        "they stream (sim.get_label_image() returns the true instance mask of the current view); "
        "measure wave speed and period in the cAMP channel; project a spot onto the SLM "
        "(core.setSLMImage + core.displaySLMImage) to make the lit cells release cAMP and create an "
        "aggregation centre of your own; compare slug size and speed; compare Temperature settings "
        "(22°C is optimal); trigger "
        "Reset (core.setState('Reset', 1)) for a fresh lawn. Time is strongly compressed: a real "
        "aggregation takes 6-10 hours, with a wave every ~6 minutes."
    ),
    "device_effects": {
        "SLM": (
            "Optogenetic bPAC stimulation: cells under the mask projected via setSLMImage + "
            "displaySLMImage produce and release cAMP. This starts waves at the lit spot and "
            "attracts the cells around it; empty agar does not respond"
        ),
        "Temperature": (
            "Q10=2.0 kinetics around 22°C (10°C cold slowdown, 22°C optimal, >30°C heat "
            "suppression); crawling, signalling and development speed up or slow down together, "
            "within a few seconds of the change"
        ),
        "Reset": (
            "One-shot reset (setState('Reset', 1) / 'Trigger'): fresh lawn of single amoebae on "
            "clean agar with new pacemakers and no cAMP"
        ),
        "SIMPattern": "Structured illumination pattern state for optical super-resolution acquisition",
    },
    "key_parameters": {
        "n_cells": "Number of amoebae in and around the field of view (default 1700)",
        "n_pacemakers": "Number of pacemaker cells that start the first waves (default 3)",
        "relay_radius": "Reach of the cAMP relay between cells in world pixels (default 40)",
    },
}

from pathlib import Path

from virtual_microscope.backends.dictyostelium.sim import DictyosteliumSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=1700, n_pacemakers=3, seed=42, world_size=512, relay_radius=40.0, pulse_period=10, camp_reporter_gain=1.0) -> DictyosteliumSim:
    """Create a Dictyostelium simulation."""
    return DictyosteliumSim(
        n_cells=n_cells,
        n_pacemakers=n_pacemakers,
        seed=seed,
        world_size=world_size,
        relay_radius=relay_radius,
        pulse_period=pulse_period,
        camp_reporter_gain=camp_reporter_gain,
    )


def setup_dictyostelium(n_cells=1700, n_pacemakers=3, seed=42, world_size=512, relay_radius=40.0, pulse_period=10, camp_reporter_gain=1.0):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, n_pacemakers=n_pacemakers, seed=seed, world_size=world_size, relay_radius=relay_radius, pulse_period=pulse_period, camp_reporter_gain=camp_reporter_gain)
    core = load_cfg(sim, Path(__file__).parent / "dictyostelium.cfg")
    return core, sim
