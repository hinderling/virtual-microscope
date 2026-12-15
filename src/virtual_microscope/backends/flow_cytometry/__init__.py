"""flow_cytometry backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates an imaging flow cytometer with hydrodynamically focused human blood leukocytes flowing through a microfluidic sheath-flow channel in brightfield and FITC/PE epifluorescence, while collecting FSC/SSC/FL1/FL2 event data.",
    "channels": ["scatter", "FITC", "PE"],
    "continuous": False,
    "extra_devices": [],
    "specimen": "Suspended blood leukocytes in microfluidic sheath flow (lymphocytes, monocytes, granulocytes, doublets, debris)",
    "modality": "Imaging flow cytometry (brightfield + FITC/PE epifluorescence)",
    "experiment_guide": (
        "Simulates an imaging flow cytometer acquiring multi-population blood "
        "leukocytes flowing through a glass/PDMS microfluidic channel. Each snap "
        "images a hydrodynamically focused batch of cells in brightfield (size=FSC, "
        "granularity=SSC, population-specific nuclear morphology) or epifluorescence "
        "(CD3-FITC surface staining on T lymphocytes, CD14-PE on monocytes) while "
        "accumulating FSC-A/FSC-H/SSC/FL1/FL2 event measurements with realistic "
        "spillover and doublets for gating and clustering."
    ),
    "device_effects": {},
    "key_parameters": {
        "n_total": "Total events to acquire (default 10000)",
        "events_per_snap": "Events added per snap (default 100)",
    },
}

from virtual_microscope.backends.flow_cytometry.sim import FlowCytometrySim


def create_sim(n_total=10000, events_per_snap=100, seed=42) -> FlowCytometrySim:
    """Create a flow cytometry simulation."""
    return FlowCytometrySim(n_total=n_total, events_per_snap=events_per_snap, seed=seed)


def setup_flow_cytometry(n_total=10000, events_per_snap=100, seed=42):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    from pathlib import Path
    from virtual_microscope._init_standard import load_cfg

    sim = create_sim(n_total=n_total, events_per_snap=events_per_snap, seed=seed)
    core = load_cfg(sim, Path(__file__).parent / "flow_cytometry.cfg")
    return core, sim
