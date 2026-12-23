"""celegans backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "A corner of a C. elegans plate: adults, larvae and eggs on agar with a bacterial lawn. Worms crawl in their own tracks, back up, make omega turns, bump into and climb over each other, pump, feed and lay eggs; embryos cleave, fold, twitch and hatch. myo-2::GFP marks the pharynx, myo-3::mCherry the body-wall muscle.",
    "channels": ["DIC", "GFP-pharynx", "mCherry-body"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion"],
    "specimen": "C. elegans (nematode worm)",
    "modality": "DIC + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Follow the adult in the middle of the plate with the stage: it leaves the "
        "field within seconds. At 10x watch crawling, reversals, omega turns, "
        "encounters and the tracks left in the lawn; an egg hatches within the "
        "first 20 s. At 40x and 100x focus through the pharynx with its pumping "
        "bulbs, the gut granules, the oocytes and the embryos in the uterus. "
        "GFP-pharynx gives two bright bulbs per animal that are easy to segment "
        "and track, mCherry-body the muscle cells along the body. Perfuse "
        "levamisole (short, stiff), aldicarb (the same, slowly) or ivermectin "
        "(limp, straight) and compare the paralysis. Animals are drawn at about a "
        "quarter of their real size so that a whole adult fits the 10x field."
    ),
    "device_effects": {
        "Temperature": "Crawling, pumping and development speed up with warmth and slow down in the cold; above 25 °C heat stress slows the worms again",
        "Perfusion": "Drug: levamisole, Drug_B: aldicarb (ivermectin via apply_drug) paralyse the worms, each with its own posture; Wash: gradual recovery; Fix: everything stops",
    },
    "key_parameters": {
        "worm_length": "Worm body length in pixels (default 250)",
        "worm_width": "Worm body width in pixels (default 18)",
        "speed": "Crawling speed in px/s (default 40)",
        "n_adults": "Adults on the plate (default: by plate size, 6 on 2048 px)",
        "n_larvae": "Larvae on the plate (default: by plate size, 9 on 2048 px)",
        "n_eggs": "Laid eggs on the plate (default: by plate size, 26 on 2048 px)",
    },
}

from pathlib import Path

from virtual_microscope.backends.celegans.sim import CelegansSim
from virtual_microscope._init_standard import load_cfg


def create_sim(world_size=2048, worm_length=250.0, worm_width=18.0, speed=40.0, seed=42, fixed_dt=1.0,
               n_adults=None, n_larvae=None, n_eggs=None) -> CelegansSim:
    """Create a C. elegans simulation."""
    return CelegansSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        worm_length=worm_length,
        worm_width=worm_width,
        speed=speed,
        seed=seed,
        fixed_dt=fixed_dt,
        n_adults=n_adults,
        n_larvae=n_larvae,
        n_eggs=n_eggs,
    )


def setup_celegans(world_size=2048, worm_length=250.0, worm_width=18.0, speed=40.0, seed=42, fixed_dt=1.0,
                   n_adults=None, n_larvae=None, n_eggs=None):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(world_size=world_size, worm_length=worm_length, worm_width=worm_width, speed=speed, seed=seed, fixed_dt=fixed_dt,
                     n_adults=n_adults, n_larvae=n_larvae, n_eggs=n_eggs)
    core = load_cfg(sim, Path(__file__).parent / "celegans.cfg")
    return core, sim
