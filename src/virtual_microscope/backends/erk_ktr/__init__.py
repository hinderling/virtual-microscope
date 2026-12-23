"""erk_ktr backend — multi-well optoFGFR + ERK-KTR translocation biosensor."""

BACKEND_INFO = {
    "description": (
        "Simulates a multi-well culture of crawling cells expressing the optoFGFR "
        "optogenetic actuator (mVenus), an ERK-KTR nuclear-to-cytosolic "
        "translocation biosensor (mScarlet3), and an H2B nuclear marker (miRFP670), "
        "with a projected CyanStim SLM light path for closed-loop feedback control."
    ),
    "channels": ["phase-contrast", "miRFP", "mVenus", "mScarlet", "CyanStim"],
    "continuous": True,
    "extra_devices": ["SLM", "NewExperiment"],
    "specimen": "Multi-well adherent cells with optoFGFR + ERK-KTR translocation reporter",
    "modality": "Phase-contrast + 3-channel epifluorescence + SLM projection",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Cells crawl inside rounded-square wells: thin lamellipodia protrude and "
        "ruffle, adhesions stay fixed on the substrate, tails stretch, detach and "
        "leave retraction fibres, and contact makes cells turn away. Segment nuclei in miRFP (H2B-miRFP670), read out "
        "pathway activity via the cytoplasm-to-nucleus (C/N) ratio of ERK-KTR "
        "in mScarlet (bright nuclei when resting, exporting to the cytoplasm "
        "after stimulation), inspect optoFGFR expression in mVenus, and deliver "
        "spatially patterned blue light pulses through the SLM in the CyanStim "
        "channel. Use sim.well_positions to visit multiple wells and "
        "sim.slm_affine for DMD calibration exercises."
    ),
    "device_effects": {
        "SLM": (
            "Delivers patterned blue stimulation light in the CyanStim channel, "
            "activating optoFGFR to trigger ERK-KTR nuclear export and directed "
            "protrusion/migration"
        ),
        "NewExperiment": "Resets or recreates the cell population with a fresh deterministic seed",
    },
    "key_parameters": {
        "n_cells": "Cell density per 10x field of view (default 20)",
        "n_wells": "Number of wells or (nx, ny) grid (default 2)",
        "well_size": "Side length of each rounded-square well in um (default 2048)",
        "base_radius": "Mean cell radius in um (default 20)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from .analysis import (
    cn_ratio,
    detect_nuclei,
    letter_mask,
    link_tracks,
    measure_activity,
    overlay,
)
from .sim import OptoCellSim, OptoErkSim

__all__ = [
    "BACKEND_INFO",
    "OptoErkSim",
    "OptoCellSim",
    "create_sim",
    "setup_erk_ktr",
    "detect_nuclei",
    "cn_ratio",
    "measure_activity",
    "link_tracks",
    "overlay",
    "letter_mask",
]


def create_sim(
    n_cells: int = 45,
    well_size: float = 2048.0,
    n_wells: int | tuple[int, int] = 2,
    well_gap: float = 256.0,
    corner_radius: float = 256.0,
    base_radius: float = 20.0,
    seed: int = 0,
    max_cells_per_well: int | None = None,
    turnover: float = 1.0,
    **kwargs,
) -> OptoErkSim:
    """Create a multi-well optoFGFR + ERK-KTR simulation."""
    return OptoErkSim(
        n_cells=n_cells,
        well_size=well_size,
        n_wells=n_wells,
        well_gap=well_gap,
        corner_radius=corner_radius,
        base_radius=base_radius,
        seed=seed,
        max_cells_per_well=max_cells_per_well,
        turnover=turnover,
    )


def setup_erk_ktr(
    n_cells: int = 45,
    well_size: float = 2048.0,
    n_wells: int | tuple[int, int] = 2,
    base_radius: float = 20.0,
    seed: int = 0,
    turnover: float = 1.0,
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    params = dict(
        n_cells=n_cells,
        well_size=well_size,
        n_wells=n_wells,
        base_radius=base_radius,
        seed=seed,
        turnover=turnover,
    )
    sim = create_sim(**params, **kwargs)
    core = load_cfg(
        sim,
        Path(__file__).parent / "erk_ktr.cfg",
        factory=create_sim,
        factory_kwargs=params,
    )
    return core, sim
