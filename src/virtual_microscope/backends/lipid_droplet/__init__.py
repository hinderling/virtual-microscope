"""lipid_droplet backend for virtual-microscope (LipidDropletSim + BODIPY 493/503).

Simulates a confluent hepatocyte monolayer with intracellular neutral-lipid
droplets stained with BODIPY 493/503, DAPI nuclei, membrane junctions, and
phase-contrast morphology with subtle refractile droplet imprints.
"""

BACKEND_INFO = {
    "description": "Simulates intracellular lipid droplets stained with BODIPY for hepatic steatosis studies. Features steatotic and normal cell populations with temperature and perfusion.",
    "channels": ["phase-contrast", "DAPI", "membrane", "bodipy-channel"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Fluidics", "Modality", "DeformableMirror", "SIMPattern"],
    "specimen": "Hepatocytes with intracellular lipid droplets",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Observe intracellular lipid droplets stained with BODIPY in a hepatocyte "
        "monolayer. A configurable fraction of cells are steatotic (fatty) with "
        "abundant large droplets. Track lipid accumulation over time. Temperature "
        "affects metabolic rate; perfusion delivers lipogenic or lipolytic drugs."
    ),
    "device_effects": {
        "Temperature": "Higher temperature increases lipid metabolism rate",
        "Perfusion": "Delivers oleic acid (lipogenic) or forskolin (lipolytic) to modulate steatosis",
    },
    "key_parameters": {
        "n_cells": "Number of hepatocytes (default 25)",
        "steatotic_fraction": "Fraction of steatotic cells (default 0.4)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.lipid_droplet.sim import LipidDropletSim


def create_sim(
    n_cells=25,
    seed=42,
    steatotic_fraction=0.4,
    normal_n_range=(1, 5),
    steatotic_n_range=(15, 40),
    radius_range=(3.0, 8.0),
    macrovesicular_fraction=0.15,
    width=512,
    height=512,
    internal_scale=4,
) -> LipidDropletSim:
    """Create a LipidDropletSim for lipid droplet imaging."""
    sim = LipidDropletSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.3,
        internal_scale=internal_scale,
        textured_nuclei=True,
        random_motility=0.04,
    )
    sim._ld_init_kwargs = {
        "steatotic_fraction": steatotic_fraction,
        "normal_n_range": normal_n_range,
        "steatotic_n_range": steatotic_n_range,
        "radius_range": radius_range,
        "macrovesicular_fraction": macrovesicular_fraction,
    }
    sim.enable_lipid_droplets(
        core=None,
        normal_n_range=normal_n_range,
        steatotic_n_range=steatotic_n_range,
        steatotic_fraction=steatotic_fraction,
        radius_range=radius_range,
        intensity_mean=155.0,
        intensity_std=42.0,
        macrovesicular_fraction=macrovesicular_fraction,
    )
    return sim


def _install_realistic_bodipy_render(sim: LipidDropletSim) -> None:
    """Ensure ``sim`` uses LipidDropletSim's native 3D BODIPY 493/503 renderer.

    Kept as a lightweight compatibility entry point — the full 3D spherical
    droplet renderer, nuclear exclusion, diffuse cytoplasm, two-scale bloom,
    and viewport-scale sCMOS sensor noise now live natively in
    ``LipidDropletSim``.
    """
    if not hasattr(sim, "_ld_cells") or getattr(sim, "_ld_mode_id", None) is None:
        return
    sim._render_hooks[sim._ld_mode_id] = sim._render_lipid_droplets_full
    if getattr(sim, "_ld_dirty", False) or sim._extra_channels[sim._ld_mode_id]["image"] is None:
        sim._extra_channels[sim._ld_mode_id]["image"] = sim._render_lipid_droplets_full()
        sim._ld_dirty = False


def setup_lipid_droplet(
    n_cells=25,
    seed=42,
    steatotic_fraction=0.4,
    normal_n_range=(1, 5),
    steatotic_n_range=(15, 40),
    radius_range=(3.0, 8.0),
    macrovesicular_fraction=0.15,
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels.

    ``macrovesicular_fraction`` defaults to 0.15: steatotic hepatocytes exhibit
    a realistic mix of abundant micro-vesicular puncta, intermediate droplets,
    and coalescing macro-vesicular globules.
    """
    sim = create_sim(
        n_cells=n_cells,
        seed=seed,
        steatotic_fraction=steatotic_fraction,
        normal_n_range=normal_n_range,
        steatotic_n_range=steatotic_n_range,
        radius_range=radius_range,
        macrovesicular_fraction=macrovesicular_fraction,
    )
    core = load_cfg(sim, Path(__file__).parent / "lipid_droplet.cfg")
    return core, sim
