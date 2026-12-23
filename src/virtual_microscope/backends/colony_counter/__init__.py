"""colony_counter backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "A Petri dish of bacterial colonies photographed from above while it incubates. Colonies creep over the "
        "agar, compete for food, flatten against each other and merge; blue-white (lacZ) colour develops later than "
        "the colonies. Spread, streak and lawn (disc diffusion) plates, optional GFP."
    ),
    "channels": ["plate-image", "blue-channel", "gfp-channel"],
    "continuous": True,
    "extra_devices": ["Channel"],
    "specimen": "Bacterial colony plate (agar)",
    "modality": "Brightfield plate imaging",
    "instrument_class": "colony_counter",
    "experiment_guide": (
        "The plate opens after 16 h at 37 C with pinprick colonies; a minute later a day has passed, lonely colonies "
        "are big, crowded ones small, and neighbours have met. Count colonies (when is the best time to do it?), "
        "separate touching ones, score blue and white (the blue channel makes every pale colony stand out from the "
        "yellow agar), or measure growth curves. Look out for satellites around resistant colonies, late pinpricks, "
        "and now and then a mould that is not yours to count. Ground truth follows what is visible right now. "
        "dynamic=False gives a finished plate; plate_type='lawn' with zone_discs is a Kirby-Bauer test."
    ),
    "device_effects": {},
    "key_parameters": {
        "n_colonies": "Number of colonies (default 200)",
        "plate_type": "Plate type: 'spread', 'streak' or 'lawn' (default 'spread')",
        "staining": "Optional staining: 'blue-white', 'gfp', or None",
        "dynamic": "Keep growing in real time (default True); False = finished plate after 24 h",
        "growth_rate": "Speed of the incubation clock (default 0.1, about a quarter of an hour per second)",
        "satellite_fraction": "Fraction of colonies with a ring of satellites (default 0.03)",
        "zone_discs": "Antibiotic discs: list of {x, y, radius, antibiotic}",
    },
}

from virtual_microscope.backends.colony_counter.sim import ColonySim


def create_sim(n_colonies=200, plate_type="spread", seed=42, distribution="random", staining=None, blue_fraction=0.3, colony_size_range=(3, 15), satellite_fraction=0.03, dynamic=True, growth_rate=0.1, max_colony_radius=20.0, zone_discs=None) -> ColonySim:
    """Create a colony counter simulation."""
    return ColonySim(
        n_colonies=n_colonies,
        plate_type=plate_type,
        distribution=distribution,
        staining=staining,
        blue_fraction=blue_fraction,
        zone_discs=zone_discs,
        colony_size_range=colony_size_range,
        satellite_fraction=satellite_fraction,
        dynamic=dynamic,
        growth_rate=growth_rate,
        max_colony_radius=max_colony_radius,
        seed=seed,
    )


def setup_colony_counter(n_colonies=200, plate_type="spread", seed=42, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    from pathlib import Path
    from virtual_microscope._init_standard import load_cfg

    sim = create_sim(n_colonies=n_colonies, plate_type=plate_type, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "colony_counter.cfg")
    return core, sim
