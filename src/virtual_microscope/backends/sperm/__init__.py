"""sperm backend: a drop of semen under a CASA (computer-assisted sperm analysis) microscope.

Swimmers, dead and misshapen cells, a clump, leukocytes, a shed epithelial cell and fine debris in a
20 um deep film, in negative phase contrast and Hoechst/DAPI.

  physics.py   3D swimming (flat head and beat plane roll together), contacts, adhesion, drift
  specimen.py  who is in the drop and what each cell looks like
  optics.py    what the objective makes of a point at a given depth
  render.py    camera images from the state
  sim.py       the simulation object: devices, imaging hooks, ground truth
"""

BACKEND_INFO = {
    "description": (
        "Live human-like semen in a 20 um deep wet mount, seen by a CASA microscope: about 55 sperm "
        "per 512x512 um field in negative phase contrast and Hoechst/DAPI. Heads roll and flash, "
        "tails beat in 3D and run through focus. Progressive, hyperactivated, circling and immotile "
        "cells mix with misshapen ones (coiled, bent, double-headed, headless), a clump with glued "
        "cells tugging at it, leukocytes, an epithelial cell on the glass and drifting debris. Cells "
        "collide, push and dent each other; the slide continues in every direction."
    ),
    "channels": ["brightfield", "DAPI"],
    "continuous": True,
    "extra_devices": ["Perfusion", "Temperature"],
    "specimen": "Motile human-like spermatozoa (semen in a 20 um CASA wet-mount chamber)",
    "modality": "Negative phase-contrast CASA + epifluorescence (Hoechst/DAPI chromatin)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "One step (dt=1) is 0.1 s of sample time, so the live view is a tenfold slow motion. Acquire "
        "a 30-100 frame timelapse at 10x or 20x (dt=0.25-0.5, 25-50 ms/frame) at 37 C. Detect the "
        "bright heads (or the DAPI nuclei), link nearest-neighbour tracks and compute the WHO "
        "6th-edition CASA metrics:\n"
        "  - VCL (curvilinear velocity): total point-to-point path length / time (um/s)\n"
        "  - VSL (straight-line velocity): start-to-end net displacement / time (um/s)\n"
        "  - VAP (average path velocity): smoothed-path length / time (um/s)\n"
        "  - ALH (amplitude of lateral head displacement): lateral sway about VAP (um)\n"
        "  - BCF (beat-cross frequency): flagellar beat crossing rate (Hz)\n"
        "  - LIN (linearity): VSL / VCL (rapid progressive > 0.55; hyperactivated < 0.5)\n"
        "Then try what makes real CASA hard: tell round cells and loose heads from sperm (DAPI "
        "helps: leukocytes have lobed or large nuclei), keep identities through crossings, and deal "
        "with cells that leave the focal plane. sim.get_motility_state() gives the truth, with "
        "pixel_positions and cell_ids for the current view. Compare with 20 C, with Perfusion=Drug "
        "(viscous medium) and Drug_B (hyperactivation), or follow one cell with the stage."
    ),
    "device_effects": {
        "ZStage": (
            "Moves the focal plane through the 20 um film (z in [-10, +10] um). Swimmers keep to "
            "layers near the middle; the epithelial cell, dirt and some dead cells lie on the glass "
            "at -10. Defocused heads turn into rings and finally reverse their contrast."
        ),
        "Temperature": (
            "Sets the beat rate (Q10 ~ 2.1) and with it swimming speed: fast at 37 C, sluggish at "
            "20 C, almost still at 4 C, reversible. Above 40 C motility suffers."
        ),
        "Perfusion": (
            "Drug = methylcellulose: viscous medium, slow beat, no rolling, little progress. Drug_B = "
            "bicarbonate/caffeine: hyperactivation, deep one-sided whips and star-shaped tracks (high "
            "VCL and ALH, low LIN). Both act gradually and wash out with Wash/Off. Fix = aldehyde: "
            "cells stiffen within a second in the pose they had, for good."
        ),
    },
    "key_parameters": {
        "n_sperm": "Number of sperm on the simulated 672x672 um patch (default 96, about 55 per 10x field)",
        "head_length_px": "Mean head length in um (default 8.2)",
        "head_width_px": "Mean head width seen face-on in um (default 4.5)",
        "tail_length_px": "Mean flagellum length in um (default 54)",
        "beat_frequency_hz": "Mean flagellar beat frequency at 37 C in Hz (default 13.5)",
        "wave_wavelength_px": "Wavelength of the flagellar wave in um (default 42)",
        "subpop_fractions": "Weights of the classes (progressive, hyperactivated, circular, immotile)",
        "seed": "RNG seed",
    },
}

from pathlib import Path

from virtual_microscope.backends.sperm.sim import SpermSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_sperm=96, seed=42, **kwargs) -> SpermSim:
    """Create a sperm CASA simulation."""
    return SpermSim(n_sperm=n_sperm, seed=seed, **kwargs)


def setup_sperm(n_sperm=96, seed=42, realtime=None, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices."""
    sim = create_sim(n_sperm=n_sperm, seed=seed, **kwargs)
    core = load_cfg(sim, Path(__file__).parent / "sperm.cfg", realtime=realtime)
    return core, sim
