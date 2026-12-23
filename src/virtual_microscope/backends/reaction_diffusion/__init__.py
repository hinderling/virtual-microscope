"""reaction_diffusion backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Min protein waves on a supported lipid bilayer: MinD (U) paints the membrane, bands of MinE (V) sweep "
        "through and strip it. Gray-Scott reaction-diffusion with adjustable feed/kill rates (F, K) on a real, "
        "patchy membrane: holes, a scratch, second-layer islands, stuck vesicles and drifting debris."
    ),
    "channels": ["both-species", "activator-U", "inhibitor-V"],
    "continuous": True,
    "extra_devices": ["SLM", "SLM-Mode", "Temperature", "SIMPattern"],
    "specimen": "MinD/MinE proteins on a supported lipid bilayer (Gray–Scott reaction–diffusion)",
    "modality": "TIRF fluorescence (MinD-GFP, MinE-mScarlet) and label-free interference reflection",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Watch waves of MinE chase MinD across the membrane: they curl into spirals, annihilate where they meet "
        "and bend around holes in the bilayer. Measure wave speed, period and wavelength from a kymograph. "
        "Other presets give spots that divide, stripes and labyrinths; choose your own feed and kill rates (F, K) "
        "to map which rates give which pattern. Draw with the SLM: 'excite' starts a pattern where the light "
        "falls, 'inhibit' erases it. Warm the stage and the waves become faster and more closely spaced; at 4 °C "
        "they stall. Segment the MinE bands in 'inhibitor-V' and compare with get_wave_mask()."
    ),
    "device_effects": {
        "SLM": "Changes the local reaction rates where the light falls; the effect fades within seconds",
        "SLM-Mode": "excite: more feed and released MinE start a pattern; inhibit: higher kill rate erases it",
        "Temperature": "Warm: faster, tighter waves. Cold: slow and broad; below about 9 °C the lipid gels and they stall",
    },
    "key_parameters": {
        "grid_size": "Side of the simulated area in µm (default 640: larger than the 10x view, so nothing repeats in a frame)",
        "preset": "'waves' (default), 'spirals', 'spots', 'stripes', 'mitosis', 'coral', 'labyrinth'",
        "F": "Feed rate: how fast MinD refills the membrane (default depends on preset)",
        "K": "Kill rate: how fast MinE falls off (default depends on preset)",
        "steps_per_snap": "Model time per simulated second, i.e. playback speed (default depends on preset)",
    },
}

from pathlib import Path

from virtual_microscope.backends.reaction_diffusion.sim import ReactionDiffusionSim
from virtual_microscope._init_standard import load_cfg


def create_sim(grid_size=640, preset="waves", F=None, K=None, steps_per_snap=None, seed=42) -> ReactionDiffusionSim:
    """Create a simulated bilayer with Min proteins (see ``BACKEND_INFO`` for the parameters)."""
    return ReactionDiffusionSim(
        grid_size=grid_size,
        viewport_width=512,
        viewport_height=512,
        preset=preset,
        F=F,
        K=K,
        steps_per_snap=steps_per_snap,
        seed=seed,
    )


def setup_reaction_diffusion(grid_size=640, preset="waves", F=None, K=None, steps_per_snap=None, seed=42):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(grid_size=grid_size, preset=preset, F=F, K=K, steps_per_snap=steps_per_snap, seed=seed)
    core = load_cfg(sim, Path(__file__).parent / "reaction_diffusion.cfg")
    return core, sim

