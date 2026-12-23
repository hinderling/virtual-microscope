"""yeast backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Living microcolonies of budding yeast (S. cerevisiae) growing on glass in a "
        "perfused chamber. Buds appear as a pimple, swell, receive their nucleus "
        "through the neck and separate from the mother; growing colonies push, tilt "
        "and squeeze their cells, and the medium stream carries loosely held cells "
        "away, so growth continues at a steady density. Wave-optical phase contrast "
        "with vacuoles, dancing granules and real focus behaviour, Calcofluor-White "
        "for cell wall and bud scars, and a cytosolic GFP reporter."
    ),
    "channels": ["phase-contrast", "Calcofluor-White", "GFP-reporter"],
    "continuous": True,
    "extra_devices": ["Temperature", "DeformableMirror", "OffAxisLED"],
    "specimen": "Saccharomyces cerevisiae (budding yeast in microfluidic chemostat)",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Buds emerge and divide within the first seconds; one cycle takes about 15 s "
        "at 30°C and 30 s at the 20°C at which the rig starts. Phase-contrast (mode "
        "0): follow a bud from pimple to daughter, watch vacuoles fuse and split, "
        "turn the focus knob to see halos invert, tell dead cells (grainy, no "
        "vacuole) from living ones. Calcofluor-White (mode 1): count bud scars to "
        "estimate how often a cell has divided, focus up to see scars face-on; dead "
        "cells fill with dye. GFP-reporter (mode 2): cytosol with a bright nucleus "
        "and dark vacuole, good for segmentation, tracking and single-cell "
        "intensity. Compare against the ground truth, which counts the attached "
        "cells. Try nocodazole or hydroxyurea (large-budded arrest, nucleus "
        "undivided at the neck), alpha_factor (unbudded cells grow mating "
        "projections), cold (<8°C, growth stops) and heat (>=42°C, cells die one "
        "after another)."
    ),
    "device_effects": {
        "Temperature": (
            "Cell-cycle rate peaks at 30°C (Q10=2.0 from 8-30°C) and drops above 37°C; "
            "<8°C growth and budding stop; >=42°C is lethal within seconds."
        ),
    },
    "key_parameters": {
        "n_cells": "Initial cell count (default 200)",
        "world_size": "World size in pixels (default 512)",
        "division_time": "Mean division time at 30°C in time units (default 15.0)",
        "chemostat_mode": "Medium stream that carries loose cells away (default True)",
        "continuous": "Run continuous realtime chemostat mode (default True)",
    },
}

from pathlib import Path

from virtual_microscope.backends.yeast.sim import YeastSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    world_size=512, n_cells=200, seed=42, internal_scale=4, division_time=15.0, **kwargs
) -> YeastSim:
    """Create a yeast simulation."""
    return YeastSim(
        world_size=world_size,
        viewport_width=512,
        viewport_height=512,
        n_cells=n_cells,
        seed=seed,
        internal_scale=internal_scale,
        division_time=division_time,
        **kwargs,
    )


def setup_yeast(
    world_size=512, n_cells=200, seed=42, internal_scale=4, division_time=15.0, **kwargs
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        world_size=world_size, n_cells=n_cells, seed=seed,
        internal_scale=internal_scale, division_time=division_time, **kwargs,
    )
    core = load_cfg(sim, Path(__file__).parent / "yeast.cfg")
    return core, sim
