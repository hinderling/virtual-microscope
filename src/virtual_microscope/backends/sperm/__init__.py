"""sperm backend for virtual-microscope.

Free-swimming sperm cells with oval head + flagellar tail; CASA
(Computer-Assisted Sperm Analysis) workflow. v1 stub — basic free-swim
with traveling tail wave; hyperactivation / acrosome reaction / Membrane
channel are v2+ extensions.
"""

BACKEND_INFO = {
    "description": (
        "Free-swimming sperm cells (~30 per FOV) with oval heads and "
        "flagellar tails. Tail beats at ~6 Hz with traveling sine wave; "
        "heads move forward at 30-60 µm/s with slight curvilinear bias. "
        "Workflow: CASA — measure VSL / VAP / VCL / LIN / WOB."
    ),
    "channels": ["brightfield", "DAPI"],
    "continuous": True,
    "extra_devices": [],
    "specimen": "Motile mammalian sperm (free-swimming preparation)",
    "modality": "Brightfield + epifluorescence (chromatin stain)",
    "experiment_guide": (
        "Acquire a 30-100 frame timelapse at 10× or 20×, ~100ms per "
        "frame. Detect head centroids per frame, link nearest-neighbor "
        "across frames, compute per-track:\n"
        "  - VSL = displacement(start→end) / total time\n"
        "  - VCL = sum of step distances / total time\n"
        "  - VAP = sum of smoothed-path step distances / total time\n"
        "  - LIN = VSL / VCL  (1.0 = perfectly straight)\n"
        "  - WOB = VAP / VCL  (close to 1.0 = smooth path)\n"
        "Per WHO 6th ed thresholds: progressively-motile sperm have "
        "VSL > 25 µm/s and LIN > 0.5."
    ),
    "device_effects": {},
    "key_parameters": {
        "n_sperm": "Number of sperm cells (default 30)",
        "head_length_px": "Head major axis in world px (default 6)",
        "head_width_px": "Head minor axis in world px (default 3)",
        "tail_length_px": "Flagellar tail length in world px (default 30)",
        "beat_frequency_hz": "Flagellar beat rate (default 6 Hz)",
        "forward_speed_range_px": (
            "Per-cell forward velocity range in world px / step "
            "(default 3–6)"
        ),
        "head_wobble_rad": "Per-step heading jitter (default 0.15 rad)",
        "seed": "RNG seed",
    },
}

from pathlib import Path

from virtual_microscope.backends.sperm.sim import SpermSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_sperm=30, seed=42, **kwargs) -> SpermSim:
    """Create a sperm simulation."""
    return SpermSim(n_sperm=n_sperm, seed=seed, **kwargs)


def setup_sperm(n_sperm=30, seed=42, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    sim = create_sim(n_sperm=n_sperm, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "sperm.cfg")
    return core, sim
