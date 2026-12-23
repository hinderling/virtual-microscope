"""volvox backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "A drop of pond water with living Volvox carteri spheroids: transparent balls of about a thousand "
        "flagellated cells that swim, roll, bump into each other, raise the next generation inside and hatch. "
        "Every cell is imaged at its own depth, so focusing up and down sections through the spheroid."
    ),
    "channels": ["brightfield", "chlorophyll", "pherophorin"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "RotationStage", "LightSheetY", "LightSheetTiltX", "LightSheetTiltY"],
    "specimen": "Volvox carteri (colonial green alga)",
    "modality": "Brightfield + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Start at 10x: one spheroid sits in the middle, a mother that is about to hatch and one whose embryos are "
        "dividing are nearby (first release after about 20 s, the central one after about 50 s). At 20x focus through "
        "a spheroid with the Z stage: upper cell layer, equator with flagella and juveniles, lower layer. At 40x follow "
        "the embryos: cleavage, inversion (they turn themselves inside out) and growth. Project a spot of light with "
        "the SLM and the spheroids turn and swim towards it. After the release of her daughters a mother bleaches, "
        "sinks and falls apart. Chlorophyll shows the chloroplasts, pherophorin the honeycomb of matrix compartments "
        "around the cells. Exercises: segment and track the spheroids (sim.get_label_image(), sim.get_colonies()), "
        "count somatic cells in a focus stack, measure swimming speed against temperature or the turning rate towards light."
    ),
    "device_effects": {
        "SLM": "Light pattern that attracts the spheroids (phototaxis); light from all sides does not steer",
        "Temperature": "Speed of swimming, spinning and growth (optimum about 32 C, nearly still below 8 C and above 38 C)",
        "RotationStage": "Turns every spheroid about the vertical image axis: the same animals seen from the side",
    },
    "key_parameters": {
        "n_somatic": "Number of somatic cells per spheroid (default 900)",
        "n_gonidia": "Average number of daughters per spheroid (default 6)",
        "colony_radius": "Radius of the central spheroid in um = world pixels (default 70)",
        "swim_speed": "Swimming speed in um/s (default 8.0)",
        "rotation_speed": "Spin about the swimming axis in rad/s (default 0.3)",
    },
}

from pathlib import Path

from virtual_microscope.backends.volvox.sim import VolvoxSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_somatic=900, n_gonidia=6, colony_radius=70.0, swim_speed=8.0, rotation_speed=0.30, seed=42, internal_scale=1) -> VolvoxSim:
    """Create a Volvox carteri 3D simulation."""
    return VolvoxSim(
        n_somatic=n_somatic,
        n_gonidia=n_gonidia,
        colony_radius=colony_radius,
        swim_speed=swim_speed,
        rotation_speed=rotation_speed,
        world_size=512,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_volvox(n_somatic=900, n_gonidia=6, colony_radius=70.0, swim_speed=8.0, rotation_speed=0.30, seed=42, internal_scale=1):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_somatic=n_somatic, n_gonidia=n_gonidia, colony_radius=colony_radius, swim_speed=swim_speed, rotation_speed=rotation_speed, seed=seed, internal_scale=internal_scale)
    core = load_cfg(sim, Path(__file__).parent / "volvox.cfg")
    return core, sim
