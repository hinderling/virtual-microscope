"""spt backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Single fluorescent molecules on living cells under a 100x/1.49 TIRF microscope: free, corral-confined and motor-driven motion with known ground truth, blinking, single-step photobleaching and replenishment, vesicle fusion, moving cell edges, fiducial beads and stage drift.",
    "channels": ["widefield", "TIRF"],
    "continuous": True,
    "extra_devices": ["Illumination"],
    "specimen": "GFP-tagged membrane protein at single-molecule density in spread cells on glass",
    "modality": "100x TIRF + widefield epifluorescence, sCMOS camera (grayscale)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Opens at 100x in TIRF on a cell with trackable single molecules. Record a movie, detect the spots, "
        "link them, and tell three kinds of motion apart by their mean squared displacement: free diffusion "
        "(straight line), confinement in a corral (levels off) and transport along microtubules (curves up). "
        "A maximum projection over 10 s already shows clouds, tight dots and tracks. Then look closer: count "
        "bleaching steps to find dimers, watch vesicles fuse at the cell edge with a flash, use the bright "
        "immobile beads to correct the slow stage drift, lengthen the exposure to see motion blur, double the "
        "laser intensity for brighter but shorter-lived molecules. Switch Illumination to Widefield to see "
        "why TIRF is needed, or go down to 10x to find the cells around: most are untransfected, a few "
        "express so much that single molecules can no longer be told apart."
    ),
    "device_effects": {
        "Illumination": "Switches between TIRF (evanescent field, only the lowest ~0.1 µm of the cell lights up) and Widefield (the whole cell body adds out-of-focus haze)",
        "Objective": "100x/1.49 for single-molecule TIRF, 40x for the whole cell, 20x and 10x (too low an aperture for total reflection) to survey the culture",
    },
    "key_parameters": {
        "n_free": "Freely diffusing molecules on the tracked cell (default 105)",
        "n_confined": "Molecules confined to membrane corrals (default 60)",
        "n_directed": "Vesicles transported along microtubules (default 30)",
        "D_free": "Free diffusion coefficient in µm²/s (default 0.1)",
        "bleach_rate": "Photobleaching rate per fluorophore in s⁻¹ at normal laser power (default 0.002)",
        "replenish_rate": "Rate at which bleached molecules are replaced in s⁻¹ (default auto-balanced 3x bleach_rate)",
    },
}

from pathlib import Path

from virtual_microscope.backends.spt.sim import SPTSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    n_free=105,
    n_confined=60,
    n_directed=30,
    D_free=0.1,
    D_confined=0.01,
    D_directed=0.004,
    confinement_radius=0.5,
    directed_speed=0.5,
    blink_rate=0.05,
    recovery_rate=0.30,
    bleach_rate=0.002,
    replenish_rate=None,
    seed=42,
) -> SPTSim:
    """Create a cell culture whose central cell carries trackable single molecules."""
    return SPTSim(
        n_free=n_free,
        n_confined=n_confined,
        n_directed=n_directed,
        D_free=D_free,
        D_confined=D_confined,
        D_directed=D_directed,
        confinement_radius=confinement_radius,
        directed_speed=directed_speed,
        blink_rate=blink_rate,
        recovery_rate=recovery_rate,
        bleach_rate=bleach_rate,
        replenish_rate=replenish_rate,
        seed=seed,
    )


def setup_spt(
    n_free=105,
    n_confined=60,
    n_directed=30,
    D_free=0.1,
    D_confined=0.01,
    D_directed=0.004,
    confinement_radius=0.5,
    directed_speed=0.5,
    blink_rate=0.05,
    recovery_rate=0.30,
    bleach_rate=0.002,
    replenish_rate=None,
    seed=42,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_free=n_free,
        n_confined=n_confined,
        n_directed=n_directed,
        D_free=D_free,
        D_confined=D_confined,
        D_directed=D_directed,
        confinement_radius=confinement_radius,
        directed_speed=directed_speed,
        blink_rate=blink_rate,
        recovery_rate=recovery_rate,
        bleach_rate=bleach_rate,
        replenish_rate=replenish_rate,
        seed=seed,
    )
    core = load_cfg(sim, Path(__file__).parent / "spt.cfg")
    core.setConfig("Channel", "TIRF")
    core.setStateLabel("Objective", "100x")   # single molecules need the high-aperture lens
    return core, sim
