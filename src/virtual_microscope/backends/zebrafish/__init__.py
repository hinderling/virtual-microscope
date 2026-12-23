"""zebrafish backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Simulates a 48 hpf zebrafish embryo (Danio rerio) with photorealistic translucent "
        "3D brightfield stereomicroscopy optics (refractile golden-amber yolk sac with lipid "
        "droplets, chevron somites, stacked-vacuole notochord, sculpted head/eye/otic vesicle, "
        "dendritic melanophores), sequential beating two-chamber myl7:mCherry heart, pulsatile "
        "arterial RBC flow, and flk1:GFP vascular endothelium."
    ),
    "channels": ["brightfield", "flk1-GFP", "myl7-mCherry"],
    "continuous": True,
    "extra_devices": ["Temperature", "Anesthesia", "RotationStage", "LightSheetY", "LightSheetTiltX", "LightSheetTiltY"],
    "specimen": "Zebrafish embryo (Danio rerio, 48 hpf)",
    "modality": "Translucent brightfield (RGB) + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Image a living 48 hpf transgenic Tg(flk1:GFP; myl7:mCherry) zebrafish larva in "
        "lateral view. Brightfield reveals translucent 3D anatomy (refractile golden yolk sac, "
        "chevron myotomes, vacuolated notochord, pigmented eye & otic vesicle, fin fold, and "
        "flowing erythrocytes). flk1-GFP labels cranial/trunk vessels (DA, PCV, ISVs, DLAV) and "
        "myl7-mCherry marks the beating two-chamber heart (~150 bpm at 28°C). Modulate cardiac "
        "rate and pulsatile blood flow via Temperature (Q10=2.0 around 28°C optimal; e.g. 15°C "
        "slows heart rate ~2.5x, 37°C accelerates ~1.9x) or Tricaine MS-222 Anesthesia perfusion "
        "('None'=100%, '0.01%'=50%, '0.02%'=20%, '0.04%'=5% near arrest; fully reversible back to "
        "'None'). Programmatic toxicology assays also support set_pericardial_edema() and "
        "set_isv_defects()."
    ),
    "device_effects": {
        "Temperature": (
            "Q10=2.0 cardiac & hemodynamic kinetics centered at 28°C optimal (~150 bpm); "
            "cooling (10–20°C) produces reversible bradycardia and slower RBC flow, while "
            "warming (30–37°C) accelerates heart rate and systolic arterial surge"
        ),
        "Anesthesia": (
            "Tricaine (MS-222) bath perfusion pharmacology: state 0 ('None') = 100% baseline HR, "
            "state 1 ('0.01%') = 50% light bradycardia, state 2 ('0.02%') = 20% strong bradycardia, "
            "state 3 ('0.04%') = 5% deep anesthesia / near cardiac arrest; returning to 'None' "
            "reversibly restores full heartbeat and circulation"
        ),
        "RotationStage": "Rotates embryo orientation in-plane around the FOV center for lateral/oblique alignment",
        "LightSheetY": "Translates optional light-sheet illumination plane along Y across the embryo",
        "LightSheetTiltX": "Tilts light-sheet plane along X for multi-angle optical sectioning",
        "LightSheetTiltY": "Tilts light-sheet plane along Y for multi-angle optical sectioning",
    },
    "key_parameters": {
        "n_rbc": "Number of circulating red blood cells (default 30)",
        "cardiac_freq": "Baseline cardiac beating frequency in Hz at 28°C (default 2.5 Hz = 150 bpm)",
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
    core = load_cfg(sim, Path(__file__).parent / "zebrafish.cfg")
    core.setState("Temperature", 9)  # 28°C optimal
    return core, sim
