"""wound_healing backend for virtual-microscope (WoundHealingSim scratch-wound & SLM laser-ablation assay)."""

BACKEND_INFO = {
    "description": (
        "Simulates an epithelial scratch-wound and repeatable SLM laser-ablation "
        "healing assay in a sheet of soft, deformable cells. Wounded edges first "
        "recoil, then extend ruffling lamellipodia; leader cells pull their "
        "followers forward and new junctions form where fronts meet. Cells round "
        "up and divide throughout, and crowded ones are squeezed out. Projecting "
        "any non-zero mask on the SLM lyses the cells below it into drifting "
        "debris and opens a wound of arbitrary shape."
    ),
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Electrode", "Fluidics", "Reset", "Modality", "DeformableMirror", "SIMPattern", "RotationStage"],
    "specimen": "Epithelial monolayer (scratch-wound & SLM laser-ablation assay)",
    "modality": "Phase-contrast + epifluorescence",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Simulates a dense epithelial monolayer supporting both classic vertical "
        "scratch-wound assays and closed-loop SLM laser micro-ablation. Start "
        "either pre-scratched (default wound_width=120) or confluent (wound_width=0 "
        "or confluent=True). To perform SLM laser ablation anywhere in the FOV "
        "(including repeatedly after an earlier wound has healed): build a 512x512 "
        "uint8 mask (nonzero = ablated region), call core.setSLMImage('SLM', mask) "
        "and core.displaySLMImage('SLM') (or sim.apply_slm_mask(mask)), then step "
        "and snap phase-contrast / DAPI / membrane frames to watch the edge "
        "recoil, spread and close the gap. sim.get_wound_area() returns the bare "
        "area in px^2. The rig starts at 37 C, where a default scratch closes "
        "within about 100 steps; at 20 C it takes three times as long. Grooves "
        "that the pipette tip left in the plastic can serve as landmarks. Use "
        "Electrode for galvanotaxis, "
        "Temperature to scale all rates, and Perfusion or Fluidics to modulate "
        "motility."
    ),
    "device_effects": {
        "SLM": (
            "Laser micro-ablation: projecting a non-zero 512x512 uint8 mask via "
            "core.setSLMImage('SLM', mask) + core.displaySLMImage('SLM') cleanly "
            "ablates overlapping cells into transient lysed debris and opens a fresh "
            "micro-wound of any user-drawn shape (repeatable after closure)."
        ),
        "Temperature": "Higher temperature increases collective migration speed (Q10 ~ 2.0, optimal 37°C)",
        "Perfusion": "Drug mode stimulates migration (about 1.4x); Medium/Wash restores normal motility",
        "Fluidics": "drug_A stimulates (about 1.6x) and drug_B inhibits (about 0.6x) migration",
        "Electrode": "Applies directional electric field for galvanotaxis — cells migrate toward cathode",
    },
    "key_parameters": {
        "n_cells": "Initial monolayer cell count (default 180)",
        "wound_width": "Initial vertical scratch width in pixels (default 120; set 0 for confluent start)",
        "confluent": "If True, start with an intact confluent monolayer ready for SLM laser ablation (default False)",
        "migration_speed": "Base collective migration speed (default 2.4)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.wound_healing.sim import WoundHealingSim


def create_sim(
    n_cells=180,
    seed=42,
    wound_width=120,
    migration_speed=2.4,
    confluent=False,
    width=512,
    height=512,
    internal_scale=4,
) -> WoundHealingSim:
    """Create a WoundHealingSim configured for scratch-wound & SLM laser-ablation assays."""
    sim = WoundHealingSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.31,
        internal_scale=internal_scale,
    )
    sim.migration_speed = migration_speed
    sim.enable_galvanotaxis()       # acts only while the Electrode is switched on
    eff_wound_width = 0 if confluent else wound_width
    sim._wound_init_kwargs = {
        "wound_width": eff_wound_width,
        "migration_speed": migration_speed,
        "confluent": bool(confluent),
    }
    sim._wound_init_params = {
        "n_cells": n_cells,
        "seed": seed,
        "wound_width": eff_wound_width,
        "migration_speed": migration_speed,
        "confluent": bool(confluent),
    }
    sim.initialize_wound(wound_width=eff_wound_width, equilibrate_steps=5)
    return sim


def setup_wound_healing(
    n_cells=180,
    seed=42,
    wound_width=120,
    migration_speed=2.4,
    confluent=False,
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells,
        seed=seed,
        wound_width=wound_width,
        migration_speed=migration_speed,
        confluent=confluent,
    )
    core = load_cfg(
        sim,
        Path(__file__).parent / "wound_healing.cfg",
        realtime=kwargs.get("realtime"),
    )
    return core, sim
