"""spt backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates 100x high-NA TIRF and widefield EMCCD/sCMOS single-particle tracking with free, confined, and directed diffusion modes, blinking, photobleaching, and continuous steady-state emitter replenishment.",
    "channels": ["widefield", "TIRF"],
    "continuous": True,
    "extra_devices": ["Illumination"],
    "specimen": "Single fluorescent membrane proteins / nanoparticles under 100x TIRF",
    "modality": "100x TIRF + widefield EMCCD/sCMOS epifluorescence (grayscale)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Track single fluorescent molecules undergoing free Brownian diffusion, corral-confined "
        "diffusion, or directed cytoskeletal transport on an authentic 100x TIRF EMCCD/sCMOS "
        "camera. Molecules exhibit uneven Gaussian TIRF excitation, realistic shot+read noise "
        "floor, wide brightness dynamic range, stochastic blinking, photobleaching, and continuous "
        "steady-state binding/entry replenishment so emitter density stays realistic indefinitely. "
        "Toggle Illumination between Widefield and TIRF to compare optical sectioning."
    ),
    "device_effects": {
        "Illumination": "Switches optical path between Widefield epifluorescence (hazy cytosolic bokeh) and evanescent-wave TIRF (crisp surface-proximal molecules)",
        "Objective": "Switches magnification between 40x full-membrane overview and 100x single-molecule TIRF",
    },
    "key_parameters": {
        "n_free": "Free-diffusion molecules (default 105)",
        "n_confined": "Confined-diffusion molecules (default 60)",
        "n_directed": "Directed-transport molecules (default 30)",
        "D_free": "Free diffusion coefficient in µm²/s (default 0.1)",
        "bleach_rate": "Single-step photobleaching rate in s⁻¹ (default 0.002)",
        "replenish_rate": "Steady-state binding/entry replenishment rate in s⁻¹ (default auto-balanced 3x bleach_rate)",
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
    """Create an SPT simulation."""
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
    return core, sim
