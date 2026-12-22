"""neuron backend for virtual-microscope (DIV 14 primary hippocampal neuronal culture)."""

BACKEND_INFO = {
    "description": (
        "Simulates living DIV 14 primary hippocampal neurons cultured over a flat "
        "protoplasmic astrocyte feeder carpet. Combines native physical transmitted "
        "optics (Phase-Contrast, DIC, Brightfield, Darkfield) with MAP2-GFP/GCaMP6f "
        "calcium imaging, synaptophysin presynaptic boutons, bidirectional kinesin/dynein "
        "axonal & dendritic vesicular transport, ChR2 SLM optogenetics, and reversible "
        "TTX / Bicuculline pharmacology."
    ),
    "channels": ["phase-contrast", "MAP2-GFP", "synaptophysin"],
    "continuous": True,
    "extra_devices": [
        "Temperature",
        "Perfusion",
        "SLM",
        "Modality",
        "DeformableMirror",
        "SIMPattern",
    ],
    "specimen": "DIV 14 primary hippocampal neurons over an astrocyte feeder monolayer",
    "modality": "Phase-contrast / DIC + 2-channel epifluorescence + SLM ChR2 optogenetics",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "Observe plump pyramidal, multipolar, and bipolar hippocampal neurons with "
        "translucent oval nuclei, prominent 3D nucleoli, tapering spiny dendrites, and "
        "crisscrossing axonal fascicles resting over a flat cobblestone astrocyte carpet. "
        "Switch between phase-contrast (or Brightfield/DIC/Darkfield on MicroscopeRig) "
        "and 2-channel fluorescence: MAP2-GFP/GCaMP6f shows dendritic arbors, motile "
        "spines, and propagating back-propagating action potential (bAP) Ca2+ waves "
        "(strictly preserving dark ovoid nuclear exclusion), while synaptophysin reveals "
        "presynaptic boutons apposed to spines alongside live bidirectional axonal "
        "vesicular transport. Project a uint8 mask onto the SLM (core.setSLMImage + "
        "core.displaySLMImage) to optically depolarize targeted ChR2 neurons and evoke "
        "downstream synaptic cascades. Use Perfusion='Drug' (TTX) to silence spiking "
        "while vesicular transport continues, Perfusion='Drug_B' (Bicuculline) to block "
        "GABA_A inhibition and evoke synchronized high-amplitude network bursts, and "
        "Perfusion='Wash' or 'Off' to recover spontaneous firing."
    ),
    "device_effects": {
        "SLM": (
            "ChR2 optogenetic stimulation: illuminating a neuron's soma or proximal "
            "hillock optically depolarizes it, evoking an immediate GCaMP6f Ca2+ flash, "
            "a propagating dendritic bAP wave, and a downstream synaptic cascade across "
            "connected postsynaptic neurons"
        ),
        "Perfusion": (
            "'Drug' delivers TTX (Na+ channel blocker — silences action potentials while "
            "axonal vesicular transport continues); 'Drug_B' delivers Bicuculline (GABA_A "
            "antagonist — evokes synchronized high-amplitude network bursts); 'Wash' or "
            "'Off' restores spontaneous activity; 'Fix' freezes all dynamics"
        ),
        "Temperature": (
            "Q10 (~2.4) kinetic scaling of spiking rate, GCaMP6f decay, dendritic spine "
            "motility, and bidirectional kinesin/dynein vesicular transport speed"
        ),
        "Modality": "Switches optical PSF and bleaching profile (widefield_scout, confocal, sted_burst)",
        "DeformableMirror": "Applies adaptive optics wavefront correction to sharpen diffraction-limited boutons and spines",
        "SIMPattern": "Enables structured illumination super-resolution reconstruction of spines and presynaptic puncta",
    },
    "key_parameters": {
        "n_neurons": "Number of hippocampal neurons in the dish (default 8)",
        "world_size": "World size in pixels (default 512)",
        "seed": "Deterministic random seed (default 42)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.neuron.sim import NeuronSim


def create_sim(n_neurons=8, world_size=512, seed=42, internal_scale=4) -> NeuronSim:
    """Create a living primary hippocampal neuron simulation."""
    return NeuronSim(
        n_neurons=n_neurons,
        world_size=world_size,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_neuron(n_neurons=8, world_size=512, seed=42, internal_scale=4):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_neurons=n_neurons,
        world_size=world_size,
        seed=seed,
        internal_scale=internal_scale,
    )
    core = load_cfg(sim, Path(__file__).parent / "neuron.cfg")
    return core, sim
