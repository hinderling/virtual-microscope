"""pollen_tube backend for virtual-microscope.

A live germination culture: grains hydrate and germinate one after the other, tubes grow
at the tip in pulses, stream, meet, deflect, form callose plugs, burst or stop, and are
replaced by fresh grains.  See :mod:`growth` for the biology and :mod:`render` for the optics.
"""

from pathlib import Path

from virtual_microscope.backends.pollen_tube.sim import PollenTubeSim
from virtual_microscope._init_standard import load_cfg


BACKEND_INFO = {
    "description": (
        "Live in vitro germination culture of pollen in a drop of medium: about 10 grains "
        "that cycle through hydration, germination, growth and death, among folded, hollow "
        "and burst grains that never germinate. Tubes meander and extend only at the tip, "
        "in pulses (period ~25 steps, +/-55%), while the older wall stays put. Organelles "
        "stream in a reverse fountain behind the clear zone, the vegetative nucleus and "
        "generative cell follow the tip, and callose plugs seal off the emptied old part. Tips that meet "
        "a tube or a grain are deflected and slide along it, or climb over it. The "
        "tip-focused Ca2+ gradient pulses with growth and lags it slightly. Spent tubes "
        "stop or burst, spill their cytoplasm, float off and are replaced by new grains."
    ),
    "channels": ["brightfield", "calcium"],
    "continuous": True,
    "extra_devices": ["Perfusion"],
    "specimen": "Germinating pollen tubes (continuous in vitro tip-growth assay)",
    "modality": "Brightfield (DIC / oblique) + GCaMP-like tip Ca2+ fluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Run continuous timelapses at 10x or 20x (30-300+ steps), zoom in to 40x or 100x "
        "for streaming and the clear zone. In the calcium channel a threshold finds the "
        "active tips; link them over time to quantify:\n"
        "  - the pulsing extension rate dL/dt (px/step) and its period\n"
        "  - the phase of tip Ca2+ relative to growth (it lags by ~0.1 period) and the "
        "decay length of the gradient\n"
        "  - germination: Ca2+ marks the pore ~14 steps before the tube emerges\n"
        "  - streaming, from kymographs along a tube in brightfield at 40x\n"
        "  - encounters: which tips slide along an obstacle, which climb over it\n"
        "  - pharmacology via Perfusion: apply Drug, Drug_B or Fast, then Wash."
    ),
    "device_effects": {
        "Perfusion": (
            "Effects set in and wash out over ~10-20 steps. "
            "Drug (latrunculin B): growth stalls at 0.05x, pulses and Ca2+ gradient fade, organelles "
            "invade the clear zone and the tip swells; after a wash the tube grows on and leaves a bulge; "
            "Drug_B (BAPTA-AM): Ca2+ gradient drops to 0.35x, pulses stop, growth creeps at 0.22x; "
            "Fast (hypo-osmotic flow): tips swell slightly and burst often, spilling cytoplasm; "
            "Off/Slow/Medium/Wash: normal growth."
        ),
    },
    "key_parameters": {
        "n_tubes": "Number of cycling pollen tube slots (default 10)",
        "base_growth_rate_px": "Mean tip extension per step in world px (default 1.4)",
        "oscillation_period_steps": "Cycle period (default 25)",
        "oscillation_amplitude": "+/- fraction of base rate (default 0.55)",
        "tube_width_px": "Tube diameter in world px (default 7.5)",
        "ca_decay_length_px": "Tip-gradient e-folding distance (default 12)",
        "ca_phase_lead": "Phase of tip Ca relative to growth in radians, negative = lag (default -0.65)",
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
