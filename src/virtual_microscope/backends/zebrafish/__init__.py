"""zebrafish backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "A living zebrafish larva (Danio rerio, about 4 days old) on its side in clear agarose. "
        "Brightfield shows a real translucent animal: two-chambered heart with single blood cells "
        "streaming through it, gills, ear with its two stones, bubbly notochord, muscle blocks, gut "
        "with peristaltic waves, black-rimmed swim bladder, amber yolk and branched pigment cells. "
        "flk1:GFP labels every blood vessel from the brain web to the braided tail vein, "
        "myl7:mCherry the beating heart muscle. The larva gulps, turns its eyes, sculls with its "
        "pectoral fin and flicks its tail."
    ),
    "channels": ["brightfield", "flk1-GFP", "myl7-mCherry"],
    "continuous": True,
    "extra_devices": ["Temperature", "Anesthesia", "RotationStage", "LightSheetY", "LightSheetTiltX", "LightSheetTiltY"],
    "specimen": "Zebrafish larva (Danio rerio, about 4 dpf)",
    "modality": "Translucent brightfield (RGB) + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Start at 10x: heart, blood flow and gulping mouth are all in view. Go to 40x on the heart and "
        "watch atrium and ventricle take turns, the ventricle wall thicken as it squeezes, and blood "
        "cells jump forward with every beat; a kymograph along the dorsal aorta shows the pulse as a "
        "staircase. Measure the heart rate (~150 bpm at 28°C) from the area of the ventricle in "
        "myl7-mCherry, or count blood cells per second in one intersegmental vessel. Focus up and down "
        "to separate the vessels of the near and the far side in flk1-GFP. Change Temperature (Q10=2.0 "
        "around 28°C; e.g. 15°C slows the heart ~2.5x, 37°C speeds it up ~1.9x) or add Tricaine "
        "(MS-222) anesthesia ('None'=100%, '0.01%'=50%, '0.02%'=20%, '0.04%'=5% heart rate; voluntary "
        "movements stop first, everything returns after washing out with 'None'). Changes take a few "
        "seconds to reach the animal. set_pericardial_edema() and set_isv_defects() give the classic "
        "toxicity phenotypes; get_heart_outlines() and get_blood_cells() return ground truth."
    ),
    "device_effects": {
        "Temperature": (
            "Q10=2.0 for heart rate, blood flow and gut movement around 28°C (~150 bpm); the larva "
            "follows the bath within ~10 s, so cooling slows the heart smoothly and reversibly"
        ),
        "Anesthesia": (
            "Tricaine (MS-222) in the bath: state 0 ('None') = 100% heart rate, state 1 ('0.01%') = 50%, "
            "state 2 ('0.02%') = 20%, state 3 ('0.04%') = 5% with a weak beat; swimming, eye and jaw "
            "movements disappear first; reversible within seconds after returning to 'None'"
        ),
        "RotationStage": "Rotates the larva in-plane around the centre of the field",
        "LightSheetY": "Translates optional light-sheet illumination plane along Y across the larva",
        "LightSheetTiltX": "Tilts light-sheet plane along X for multi-angle optical sectioning",
        "LightSheetTiltY": "Tilts light-sheet plane along Y for multi-angle optical sectioning",
    },
    "key_parameters": {
        "n_rbc": "Number of circulating red blood cells (default 900)",
        "cardiac_freq": "Heart rate in Hz at 28°C (default 2.5 Hz = 150 bpm)",
    },
}

from pathlib import Path

from virtual_microscope.backends.zebrafish.sim import ZebrafishSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_rbc=900, cardiac_freq=2.5, seed=42, internal_scale=2) -> ZebrafishSim:
    """Create a zebrafish simulation."""
    return ZebrafishSim(n_rbc=n_rbc, cardiac_freq=cardiac_freq, seed=seed, internal_scale=internal_scale)


def setup_zebrafish(n_rbc=900, cardiac_freq=2.5, seed=42, internal_scale=2):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_rbc=n_rbc, cardiac_freq=cardiac_freq, seed=seed, internal_scale=internal_scale)
    # 2.5 heartbeats per second need more than the usual 10 updates per second to look alive
    core = load_cfg(sim, Path(__file__).parent / "zebrafish.cfg", tick_hz=30)
    core.setState("Temperature", 9)  # 28°C optimal
    return core, sim
