"""sperm backend for virtual-microscope.

Elastohydrodynamic 3D CASA (Computer-Assisted Sperm Analysis) negative
phase-contrast + Hoechst/DAPI microscopy simulator of motile mammalian
spermatozoa in a 20 um wet-mount counting chamber.

Features:
  - 24-node flexible flagellum (stiff midpiece -> principal piece -> end piece)
    with Gray-Hancock Resistive Force Theory (RFT) coupled thrust, ALH, yaw,
    and 3D helical head roll (periodic narrowing + luminous refractile flash).
  - WHO 6th-edition CASA subpopulations: rapid progressive, hyperactivated
    (high-amplitude asymmetric whip / figure-8), non-progressive circular,
    and immotile/sluggish (Brownian drift).
  - Continuous 3D Z-plane swimming in z in [-10, +10] um with Z-dependent PSF
    defocus and phase-halo contrast inversion controlled by ZStage.
  - Interactive Temperature (Q10 ~ 2.1, 37 C optimal, 20 C sluggish, 4 C
    cold-immobilized, reversible) and Perfusion (Drug = methylcellulose
    viscosity/immobilizer, Drug_B = capacitation bicarbonate-caffeine
    hyperactivator, Wash/Off = reversible return to baseline).
"""

BACKEND_INFO = {
    "description": (
        "Motile mammalian spermatozoa (~36 per 512x512 chamber) in a 20 um "
        "wet-mount CASA negative phase-contrast + Hoechst/DAPI counting chamber. "
        "Coupled 24-node elastohydrodynamic Resistive Force Theory (RFT) "
        "flagellar swimming generates physical forward thrust (VSL/VCL), "
        "lateral head displacement (ALH), 3D helical head-roll optical flashes, "
        "and WHO 6th-edition CASA subpopulations (rapid progressive, "
        "hyperactivated, non-progressive circular, and immotile/sluggish)."
    ),
    "channels": ["brightfield", "DAPI"],
    "continuous": True,
    "extra_devices": ["Perfusion", "Temperature"],
    "specimen": "Motile mammalian spermatozoa (20 um CASA wet-mount chamber)",
    "modality": "Negative phase-contrast CASA + epifluorescence (Hoechst/DAPI chromatin)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Acquire a 30-100 frame timelapse at 10x or 20x (dt=0.25-1.0, ~25-100 ms/frame) "
        "at 37 C. Detect luminous pyriform heads (or DAPI posterior nuclei), link "
        "nearest-neighbor tracks, and compute canonical WHO 6th-edition CASA metrics:\n"
        "  - VCL (curvilinear velocity): total point-to-point path length / time (um/s)\n"
        "  - VSL (straight-line velocity): start-to-end net displacement / time (um/s)\n"
        "  - VAP (average path velocity): smoothed-path length / time (um/s)\n"
        "  - ALH (amplitude of lateral head displacement): lateral sway about VAP (um)\n"
        "  - BCF (beat-cross frequency): flagellar beat crossing rate (Hz)\n"
        "  - LIN (linearity): VSL / VCL (rapid progressive > 0.55; hyperactivated < 0.45)\n"
        "Use ZStage (-10 to +10 um) to rack focus across swimming depths, Temperature "
        "(4/20/37 C) to measure Q10~2.1 motility kinetics, and Perfusion (Drug = "
        "high-viscosity methylcellulose, Drug_B = capacitation hyperactivator, "
        "Wash/Off = reversible recovery)."
    ),
    "device_effects": {
        "ZStage": (
            "Moves the focal plane across the 20 um counting chamber (z in [-10, +10] um), "
            "bringing swimmers at different depths into sharp focus with Z-dependent PSF "
            "defocus and phase-halo contrast inversion."
        ),
        "Temperature": (
            "Q10 ~ 2.1 scaling on flagellar beat-cross frequency (BCF) and progressive "
            "velocity: 37 C optimal mammalian motility, 20 C sluggish, 4 C cold-immobilized "
            "(fully reversible upon warming)."
        ),
        "Perfusion": (
            "Drug = high-viscosity methylcellulose immobilizer (damps beat amplitude and "
            "stalls progression); Drug_B = capacitation bicarbonate-caffeine hyperactivator "
            "(triggers vigorous high-amplitude asymmetric whip-like hyperactivated motility, "
            "high VCL/ALH and low LIN); Wash/Off = reversible return to baseline CASA "
            "motility; Fix = chemical immobilization."
        ),
    },
    "key_parameters": {
        "n_sperm": "Number of spermatozoa in the world (default 36)",
        "head_length_px": "Pyriform head major axis in world px / um (default 8.4)",
        "head_width_px": "Pyriform head face-on minor axis in world px / um (default 4.9)",
        "tail_length_px": "24-node elastohydrodynamic flagellum length in world px / um (default 48.0)",
        "beat_frequency_hz": "Baseline flagellar beat frequency at 37 C in Hz (default 13.5)",
        "wave_wavelength_px": "Baseline flagellar spatial wavelength in world px (default 28.0)",
        "subpop_fractions": "WHO CASA class weights (progressive, hyperactivated, circular, immotile)",
        "seed": "RNG seed",
    },
}

from pathlib import Path

from virtual_microscope.backends.sperm.sim import SpermSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_sperm=36, seed=42, **kwargs) -> SpermSim:
    """Create a sperm CASA simulation."""
    return SpermSim(n_sperm=n_sperm, seed=seed, **kwargs)


def setup_sperm(n_sperm=36, seed=42, realtime=None, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    sim = create_sim(n_sperm=n_sperm, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "sperm.cfg", realtime=realtime)
    return core, sim
