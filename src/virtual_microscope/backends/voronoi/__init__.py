"""voronoi backend: a living epithelial monolayer (MDCK-like) in phase contrast and fluorescence."""

BACKEND_INFO = {
    "description": (
        "A living epithelial monolayer (MDCK-like). Cells of different size and age tile the dish along curved, "
        "fluctuating junctions, crawl, exchange neighbours, round up and divide, and are squeezed out and die where "
        "it gets crowded. Provides phase-contrast, DAPI nuclear, and E-cadherin membrane channels."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["Temperature", "Perfusion", "Fluidics", "Electrode", "Modality", "DeformableMirror", "OffAxisLED", "RotationStage", "SIMPattern", "STEDDepletion"],
    "specimen": "Confluent epithelial monolayer (MDCK-like, E-cadherin-mScarlet3, DAPI/Hoechst)",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Start in phase-contrast at 10x and look for bright round cells: they are in mitosis. Center one, go to 20x or "
        "40x and follow it through metaphase, anaphase and cleavage; the whole division takes about a minute. Switch "
        "to DAPI for the chromosomes and to membrane for the new junction. A cell that shrinks while its neighbours "
        "form a rosette is being extruded; its remains float off above the focal plane. Segment the nuclei (DAPI) or "
        "the cells (membrane) and compare with sim.get_label_image(). Perfusion 'Drug' removes calcium: the cadherin "
        "junctions open and cells round up, 'Wash' lets them close again. 'Drug_B' (nocodazole) traps cells in mitosis."
    ),
    "device_effects": {
        "Temperature": "37°C is optimal; cooling slows crawling, growth and mitosis (Q10 ~ 2.6), 4°C nearly stops them; 42°C kills cells, which are extruded",
        "Perfusion": "'Drug' (EGTA) removes calcium: E-cadherin junctions dissolve, cells contract and gaps open, reversible with 'Wash'/'Off'; 'Drug_B' (nocodazole) arrests cells in mitosis; 'Fix' fixes the sample for good; any flow carries floating debris away",
        "Fluidics": "'drug_A' (EGTA) and 'drug_B' (nocodazole) act like the perfusion drugs after a dead-volume delay; 'wash' removes them; 'fix' fixes the sample for good",
        "Electrode": "Galvanotaxis: the whole sheet drifts towards the cathode",
    },
    "key_parameters": {
        "n_cells": "Number of cells the sheet is balanced at; fewer cells are larger (default 200)",
        "jitter": "Heterogeneity of cell size and local density, 0-1 (default 0.7)",
        "nucleus_fraction": "Relative size of the nuclei (default 0.3)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.voronoi.sim import LivingEpitheliumSim


def create_sim(n_cells=200, width=512, height=512, seed=42, jitter=0.7,
                nucleus_fraction=0.3, internal_scale=4,
                twin_stain_mode=False) -> LivingEpitheliumSim:
    """Create a living epithelial monolayer.

    ``n_cells`` is the number of cells at which divisions and extrusions balance.  Pass
    ``twin_stain_mode=True`` to stain the nuclei in the membrane channel as well: both channels
    then show the same structures, so any shift between them is chromatic aberration."""
    return LivingEpitheliumSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=jitter,
        nucleus_fraction=nucleus_fraction,
        internal_scale=internal_scale,
        twin_stain_mode=twin_stain_mode,
    )


def setup_voronoi(n_cells=200, width=512, height=512, seed=42, jitter=0.7,
                   nucleus_fraction=0.3, internal_scale=4,
                   twin_stain_mode=False, realtime=None):
    """Programmatic setup — .cfg is single source of truth for
    devices/channels. The sheet lives in real time unless ``realtime=False``;
    then it only moves when ``sim.step(dt)`` is called."""
    sim = create_sim(n_cells=n_cells, width=width, height=height, seed=seed,
                      jitter=jitter, nucleus_fraction=nucleus_fraction,
                      internal_scale=internal_scale,
                      twin_stain_mode=twin_stain_mode)
    core = load_cfg(sim, Path(__file__).parent / "voronoi.cfg", realtime=realtime)
    return core, sim
