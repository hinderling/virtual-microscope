"""bacteria backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "E. coli in a shallow flow chamber: microcolonies grow on the glass while swimmers "
        "run and tumble at all heights above them. Every cell is an elastic rod that "
        "elongates, pinches a septum and splits; neighbours push, bend and line each other "
        "up, and crowded colonies buckle into a second layer. Swimmers land and found new "
        "colonies, others let go and leave with the medium, now and then a cell bursts and "
        "leaves an empty ghost, so the culture keeps dividing indefinitely. Phase contrast "
        "and fluorescence are computed with wave optics from one 3D sample: halos, "
        "defocus rings and floating debris follow the focus. Supports SLM stimulation / "
        "phototaxis, antibiotic disks and Temperature control."
    ),
    "channels": ["phase-contrast", "GFP", "DAPI"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "DeformableMirror"],
    "specimen": "E. coli (rod-shaped bacteria in microfluidic chemostat)",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Run long timelapses in steady state: at 37°C the culture doubles about every "
        "20 s, at the 20°C it starts with every minute. Use phase-contrast (mode 0) for rod "
        "shape, septa and ghosts, GFP (mode 1) for the uneven expression of a cytoplasmic "
        "reporter (easiest to segment), and DAPI (mode 2) to watch nucleoids separate "
        "before division. Turn the focus to find swimmers above the glass. Apply SLM masks "
        "for localized attractant injection or phototaxis. Vary Temperature: 4°C stops "
        "division but not growth, so cells become long bent filaments that are cut back to "
        "normal length after rewarming; 42°C slows everything down."
    ),
    "device_effects": {
        "SLM": (
            "Injects localized chemoattractant in illuminated ROI (or reduces "
            "motility speed under phototaxis mode), enabling closed-loop "
            "optogenetic trapping and patterning."
        ),
        "Temperature": (
            "Q10 = 2.0 growth scaling centered at 37°C optimal division; "
            "<=8°C (incl. 4°C) arrests division and induces curved cold "
            "filamentation; >=42°C triggers heat-shock slowdown."
        ),
    },
    "key_parameters": {
        "n_cells": "Initial cell count (default 150)",
        "attached_fraction": "Share of cells that start in colonies on the glass, the rest swims (default 0.65)",
        "world_size": "World size in µm (default 512)",
        "chemostat_mode": "Open-boundary microfluidic washout steady state (default True)",
    },
}

from pathlib import Path

from virtual_microscope.backends.bacteria.sim import BacteriaSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=150, seed=42, world_size=512, internal_scale=4, **kwargs) -> BacteriaSim:
    """Create a bacteria simulation."""
    return BacteriaSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_cells=n_cells,
        seed=seed,
        internal_scale=internal_scale,
        **kwargs,
    )


def setup_bacteria(n_cells=150, seed=42, world_size=512, internal_scale=4, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells, seed=seed, world_size=world_size,
        internal_scale=internal_scale, **kwargs,
    )
    core = load_cfg(sim, Path(__file__).parent / "bacteria.cfg")
    return core, sim
