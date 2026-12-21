"""pollen_tube backend for virtual-microscope.

Continuous staggered-germination apical tip-growth backend — pollen grains
germinate asynchronously with oscillatory extension rate, tip-focused Ca2+
gradient, cytoplasmic reverse-fountain organelle streaming, and realistic
long-horizon tube senescence / osmotic burst turnover.
"""

from pathlib import Path

from virtual_microscope.backends.pollen_tube.sim import PollenTubeSim
from virtual_microscope._init_standard import load_cfg


BACKEND_INFO = {
    "description": (
        "Continuous staggered-germination pollen tube assay (~10 cycling pollen "
        "grains plus dormant ungerminated grains on agar). Dormant grains "
        "germinate asynchronously over time while growing tubes extend along "
        "undulating headings at an oscillatory rate (period ~25 steps, amplitude "
        "+/-55%) with reverse-fountain cytoplasmic streaming, callose plugs, and "
        "tip-focused [Ca2+] leading growth by ~90 deg. Mature tubes that exit "
        "off-screen or undergo osmotic tip burst smoothly senesce and turn over "
        "as dormant grains germinate, sustaining active tip growth indefinitely."
    ),
    "channels": ["brightfield", "calcium"],
    "continuous": True,
    "extra_devices": ["Perfusion"],
    "specimen": "Germinating pollen tubes (continuous in vitro tip-growth assay)",
    "modality": "Brightfield (DIC / oblique) + GCaMP-like tip Ca2+ fluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Run continuous timelapses at 10x or 20x across short or long horizons "
        "(30-300+ steps). Detect active tips per frame in the calcium channel "
        "(bright oscillating apical dome) and link nearest-neighbour trajectories "
        "to quantify:\n"
        "  - oscillatory extension rate dL/dt (px/step) and cycle period\n"
        "  - tip Ca2+ phase lead (~90 deg ahead of growth rate) and gradient decay\n"
        "  - staggered germination onset timing and mature tube burst/turnover\n"
        "  - pharmacology via Perfusion: Drug (latrunculin-B) stalls extension, "
        "    Drug_B (BAPTA-AM) flattens tip Ca2+ oscillations, Fast accelerates "
        "    hypo-osmotic tip burst & turnover, Wash restores baseline growth."
    ),
    "device_effects": {
        "Perfusion": (
            "Drug (latrunculin-B): tip extension scales to 0.05x base rate (near-stall); "
            "Drug_B (BAPTA-AM): tip Ca2+ gradient flattens (oscillation amp -> 0, peak -> 0.35x); "
            "Fast (hypo-osmotic flow): elevates osmotic tip-burst rate & turnover on mature tubes; "
            "Off/Slow/Medium/Wash: drug cleared / baseline physiological growth."
        ),
    },
    "key_parameters": {
        "n_tubes": "Number of cycling pollen tube slots (default 10)",
        "base_growth_rate_px": "Mean tip extension per step in world px (default 1.4)",
        "oscillation_period_steps": "Cycle period (default 25)",
        "oscillation_amplitude": "+/- fraction of base rate (default 0.55)",
        "tube_width_px": "Tube diameter in world px (default 7.5)",
        "ca_decay_length_px": "Tip-gradient e-folding distance (default 12)",
        "ca_phase_lead": "Tip-Ca leads growth by this radians (default pi/2)",
        "continuous": "Run continuous staggered-germination & turnover mode (default True)",
        "seed": "RNG seed",
    },
}


def create_sim(n_tubes: int = 10, seed: int = 42, **kwargs) -> PollenTubeSim:
    """Create a continuous pollen-tube simulation."""
    return PollenTubeSim(n_tubes=n_tubes, seed=seed, **kwargs)


def setup_pollen_tube(n_tubes: int = 10, seed: int = 42, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    sim = create_sim(n_tubes=n_tubes, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "pollen_tube.cfg")
    return core, sim
