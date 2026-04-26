"""spectrophotometer backend for virtual-microscope.

Simulates a UV-Vis spectrophotometer with a 6-cuvette rack, time-evolving
absorbance for enzyme-kinetics studies (NADH consumption is the canonical
example), and two render modes:
  - mode 0 (rack):     RGB cuvette-rack visualisation (colour shifts with
                       NADH concentration)
  - mode 1 (spectrum): grayscale heatmap, rows = cuvettes,
                       cols = wavelength 300-700 nm, intensity = absorbance

The agent reads quantitative absorbance values from the spectrum heatmap
and fits Michaelis-Menten kinetics. Each `snap()` advances the simulation
by one time step (default 30 s) — this is a TIME-EVOLVING backend, not a
snapshot one.
"""

BACKEND_INFO = {
    "description": (
        "UV-Vis spectrophotometer with a 6-cuvette rack and time-evolving "
        "enzyme kinetics (NADH consumption). Two channels: rack visualisation "
        "and spectral heatmap (300-700 nm)."
    ),
    "channels": ["rack", "spectrum"],
    "continuous": True,
    "extra_devices": [],
    "specimen": "Cuvette rack (6 cuvettes, biochemical reactions)",
    "modality": "UV-Vis spectroscopy",
    "experiment_guide": (
        "Spectrophotometric enzyme kinetics. The rack holds 6 cuvettes — "
        "typically 1 control + 5 substrate concentrations. Each snap "
        "advances 30 s of reaction time; NADH absorbance at 340 nm "
        "decreases per Michaelis-Menten kinetics. The agent reads A340 "
        "from the spectrum heatmap and fits v0 vs [S] to extract "
        "Vmax and Km."
    ),
    "device_effects": {},
    "key_parameters": {
        "experiment": (
            "Experiment preset: 'enzyme_kinetics' (default), or a dict "
            "with 'compounds' / 'vmax' / 'km' fields."
        ),
        "seed": "RNG seed for reproducible noise.",
        "dt_per_snap_s": "Sim time advanced per snap (default 30 s).",
    },
}

from virtual_microscope.backends.spectrophotometer.sim import (  # noqa: E402
    SpectrophotometerSim,
)


def create_sim(experiment="enzyme_kinetics", seed=42, dt_per_snap_s=30.0,
               **kwargs) -> SpectrophotometerSim:
    """Create a spectrophotometer simulation."""
    return SpectrophotometerSim(
        experiment=experiment, seed=seed, dt_per_snap_s=dt_per_snap_s, **kwargs
    )


def setup_spectrophotometer(experiment="enzyme_kinetics", seed=42,
                             dt_per_snap_s=30.0, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    from pathlib import Path
    from virtual_microscope._init_standard import load_cfg

    sim = create_sim(experiment=experiment, seed=seed,
                     dt_per_snap_s=dt_per_snap_s, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "spectrophotometer.cfg")
    return core, sim
