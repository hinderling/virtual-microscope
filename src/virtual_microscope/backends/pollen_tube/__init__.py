"""pollen_tube backend for virtual-microscope.

Apical tip-growth backend — germinating pollen tubes with oscillatory
extension rate and tip-focused Ca2+ gradient.  Models lily / Arabidopsis
pollen germination assays (Pierson 1996, Holdaway-Clarke 1997, Cardenas
2008).  v1: free growth + oscillation + Perfusion drug coupling
(latrunculin-B, BAPTA-AM).
"""

from pathlib import Path

from virtual_microscope.backends.pollen_tube.sim import PollenTubeSim
from virtual_microscope._init_standard import load_cfg


BACKEND_INFO = {
    "description": (
        "8-15 germinating pollen tubes growing from grains at the left "
        "edge of the FOV.  Each tube extends along its heading at an "
        "oscillatory rate (period ~25 steps, amplitude +/-55%); tip "
        "[Ca2+] oscillates at the same period and leads growth by ~90 "
        "deg.  Latrunculin-B (Perfusion=Drug) stalls growth; BAPTA-AM "
        "(Perfusion=Drug_B) flattens the Ca2+ oscillation and dims the "
        "tip gradient."
    ),
    "channels": ["brightfield", "calcium"],
    "continuous": True,
    "extra_devices": ["Perfusion"],
    "specimen": "Germinating pollen tubes (in vitro tip-growth assay)",
    "modality": "Brightfield + GCaMP-like tip Ca2+ fluorescence",
    "experiment_guide": (
        "Acquire a 30-100 frame timelapse at 10x or 20x.  Detect tip "
        "positions per frame (calcium channel — bright Gaussian at tip — "
        "is the clean readout); link nearest-neighbour to track each tube. "
        "Per-tube quantities of interest:\n"
        "  - extension rate dL/dt (px/step)\n"
        "  - oscillation period (autocorrelation of dL/dt or tip-Ca peak)\n"
        "  - tip Ca2+ peak vs shaft baseline (gradient strength)\n"
        "  - drug response: % growth-rate reduction under Perfusion=Drug, "
        "    oscillation suppression under Perfusion=Drug_B."
    ),
    "device_effects": {
        "Perfusion=Drug": (
            "Latrunculin-B: tip extension scales to 0.05x base rate "
            "(near-stall).  Oscillation persists in growth-rate signal."
        ),
        "Perfusion=Drug_B": (
            "BAPTA-AM: tip Ca2+ gradient flattens (oscillation amp -> 0, "
            "peak intensity -> 0.35x base).  Growth continues."
        ),
        "Perfusion=Off|Slow|Medium|Fast|Wash": "Drug cleared / not active.",
    },
    "key_parameters": {
        "n_tubes": "Number of pollen tubes (default 10)",
        "base_growth_rate_px": "Mean tip extension per step in world px (default 1.4)",
        "oscillation_period_steps": "Cycle period (default 25)",
        "oscillation_amplitude": "+/- fraction of base rate (default 0.55)",
        "tube_width_px": "Tube diameter in world px (default 7.5)",
        "ca_decay_length_px": "Tip-gradient e-folding distance (default 12)",
        "ca_phase_lead": "Tip-Ca leads growth by this radians (default pi/2)",
        "seed": "RNG seed",
    },
}


def create_sim(n_tubes: int = 10, seed: int = 42, **kwargs) -> PollenTubeSim:
    """Create a pollen-tube simulation."""
    return PollenTubeSim(n_tubes=n_tubes, seed=seed, **kwargs)


def setup_pollen_tube(n_tubes: int = 10, seed: int = 42, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    sim = create_sim(n_tubes=n_tubes, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "pollen_tube.cfg")
    return core, sim
