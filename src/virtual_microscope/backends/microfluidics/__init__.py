"""microfluidics backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Two-pump PDMS Y-junction microfluidic chemotaxis simulator with a live 2D "
        "Stokes/Poiseuille advection-diffusion PDE and gradient-sensing amoeboid cells. "
        "PumpTop delivers clear buffer (C=0) and PumpBottom delivers fluorescein-tagged "
        "chemoattractant (C=1); adjusting their ratio steers the laminar interface and "
        "directs cell migration, while stopping both pumps triggers pure Fickian diffusion. "
        "The neutrophils crawl with a thin lamella and pseudopods in front and a contracting "
        "tail, squeeze past each other and push red blood cells aside; new ones float in, "
        "sink, stick and spread, and strong flow tears some off. The chip looks cast by hand and "
        "used: ragged, leaning PDMS walls, residue in the corners, trapped air that shrinks "
        "slowly, and other flaws at each stage position (an unbonded patch, a cut, dust, a "
        "fingerprint); each seed is another chip."
    ),
    "channels": ["phase-contrast", "DAPI", "fluorescein"],
    "continuous": True,
    "extra_devices": ["Temperature", "PumpTop", "PumpBottom"],
    "specimen": "Chemotactic amoeboid cells in a two-inlet PDMS Y-junction microfluidic chip",
    "modality": "Phase-contrast + epifluorescence (DAPI + fluorescein)",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Control two independent inlet syringe pumps (PumpTop = clear buffer, PumpBottom = "
        "green fluorescein chemoattractant; states: Off, Slow, Medium, Fast) to sculpt the 2D"
        " laminar concentration gradient inside the PDMS Y-junction chip. Equal flow "
        "(Medium/Medium) centers the laminar boundary at the midline, broadening downstream "
        "by transverse diffusion. Raising PumpBottom relative to PumpTop shifts the "
        "chemoattractant stream upward, and cells at its edge gradually turn and crawl into "
        "it; reversing the ratio drives downward migration. The flow follows a pump change "
        "within a few seconds (compliance of tubing and PDMS). Cells far from the interface "
        "sense no gradient and wander at random. Higher total flow (Fast/Fast) sharpens the "
        "boundary (high Péclet number), whereas stopping both pumps (Off/Off) lets the flow "
        "run down, so remaining dye diffuses flat by Fick's 2nd law, cells transition to "
        "unbiased random exploration, and floating bodies sink or only show Brownian motion. "
        "Fast flow also washes weakly attached cells off the glass. For segmentation: DAPI "
        "separates neutrophils (lobed nuclei) from red blood cells and debris, which have none. "
        "Move the stage up or down to inspect the PDMS on both sides of the channel."
    ),
    "device_effects": {
        "Temperature": "Scales chemotactic crawling motility (Q10 ~ 1.6) and molecular diffusion",
        "PumpTop": "Upper inlet buffer pump (Off/Slow/Medium/Fast); higher rate pushes the chemoattractant interface downward",
        "PumpBottom": "Lower inlet fluorescein-chemoattractant pump (Off/Slow/Medium/Fast); higher rate shifts the green stream upward",
    },
    "key_parameters": {
        "n_cells": "Number of chemotactic cells; about 30 are on the glass, the others arrive or drift by (default 36)",
        "channel_width": "Main observation chamber height in pixels (default 152)",
        "pump_top": "Initial PumpTop state: Off, Slow, Medium, Fast (default Medium)",
        "pump_bottom": "Initial PumpBottom state: Off, Slow, Medium, Fast (default Medium)",
        "diffusion_coeff": "Fluorescein molecular diffusivity in px²/s (default 24.0)",
        "chemotaxis_strength": "Receptor-occupancy chemotactic steering gain (default 1.0)",
    },
}

from pathlib import Path

from virtual_microscope.backends.microfluidics.sim import MicrofluidicsSim
from virtual_microscope._init_standard import load_cfg


def create_sim(
    n_cells: int = 36,
    channel_width: int = 152,
    flow_speed: float = 3.0,
    n_traps: int = 0,
    gradient: bool = True,
    pump_top: str | float = "Medium",
    pump_bottom: str | float = "Medium",
    diffusion_coeff: float = 24.0,
    chemotaxis_strength: float = 1.0,
    seed: int = 42,
    internal_scale: int = 4,
) -> MicrofluidicsSim:
    """Create a two-pump Y-junction laminar chemotaxis microfluidics simulation."""
    return MicrofluidicsSim(
        n_cells=n_cells,
        channel_width=channel_width,
        flow_speed=flow_speed,
        n_traps=n_traps,
        gradient=gradient,
        pump_top=pump_top,
        pump_bottom=pump_bottom,
        diffusion_coeff=diffusion_coeff,
        chemotaxis_strength=chemotaxis_strength,
        world_size=512,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_microfluidics(
    n_cells: int = 36,
    channel_width: int = 152,
    flow_speed: float = 3.0,
    n_traps: int = 0,
    gradient: bool = True,
    pump_top: str | float = "Medium",
    pump_bottom: str | float = "Medium",
    diffusion_coeff: float = 24.0,
    chemotaxis_strength: float = 1.0,
    seed: int = 42,
    internal_scale: int = 4,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells,
        channel_width=channel_width,
        flow_speed=flow_speed,
        n_traps=n_traps,
        gradient=gradient,
        pump_top=pump_top,
        pump_bottom=pump_bottom,
        diffusion_coeff=diffusion_coeff,
        chemotaxis_strength=chemotaxis_strength,
        seed=seed,
        internal_scale=internal_scale,
    )
    core = load_cfg(sim, Path(__file__).parent / "microfluidics.cfg")
    # Sync initial pump labels to UniMMCore if non-default labels were requested
    if isinstance(pump_top, str) and pump_top != "Medium":
        core.setStateLabel("PumpTop", pump_top)
    if isinstance(pump_bottom, str) and pump_bottom != "Medium":
        core.setStateLabel("PumpBottom", pump_bottom)
    return core, sim
