"""volvox backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates a swimming Volvox carteri colony with 3D spherical somatic cells and internal daughter colonies (gonidia). Features SLM phototaxis control with chlorophyll autofluorescence and pherophorin ECM honeycomb channels.",
    "channels": ["brightfield", "chlorophyll", "pherophorin"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "RotationStage", "LightSheetY", "LightSheetTiltX", "LightSheetTiltY"],
    "specimen": "Volvox carteri (colonial green alga)",
    "modality": "Brightfield / DIC + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch a Volvox carteri colony swim and roll in 3D. Somatic cells on the "
        "surface beat flagella for locomotion; large internal gonidia / daughter "
        "colonies sit suspended at distinct 3D Z depths inside the translucent "
        "gelatinous sphere. Chlorophyll autofluorescence labels cup-shaped "
        "chloroplasts and dense daughter colonies; pherophorin marks the "
        "extracellular matrix boundary shell and honeycomb compartment lattice. "
        "SLM phototaxis steers the colony toward light."
    ),
    "device_effects": {
        "SLM": "Directional light cue that steers phototactic swimming toward illuminated region",
        "Temperature": "Affects flagellar beat frequency and swimming speed",
    },
    "key_parameters": {
        "n_somatic": "Number of somatic cells (default 300)",
        "n_gonidia": "Number of internal daughter colonies / gonidia (default 6)",
        "colony_radius": "Colony radius in pixels (default 60)",
        "swim_speed": "Swimming speed in px/step (default 3.0)",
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
